"""Fused Triton GPU Kernels & Vectorized Zero-Sort / Zero-Sync Solvers for `ScarField v11.2`.

Provides genuine hardware-fused GPU kernels (`@triton.jit`, `100%` `@torch.no_grad()`, Zero-Sync,
Zero-Gaussian, IEEE-754 `2^E` bit-exact across `1e-45 .. +-FLT_MAX`, `sm_75` T4 `FP16` & `<= 64 KB/SM`
safe, and `sm >= 8.0` Ampere/Ada/Hopper/Blackwell `BF16` native) with bit-compatible fallbacks:
  1. `conway_sloane_e8_cuda_fast`:
       - Exact `O(8)` Conway-Sloane `D_8` + `D_8 + 1/2` spinor + `0x00` vacuum + `H_8` outer-shell
         Gosset `E_8` encoder/dequantizer in GPU registers (`OUT_IS_BF16` for `sm>=8.0` / clamped `FP16`
         for `sm<8.0`).
  2. `triton_saddle_probe_uv_bwd` & `triton_squash_uv_norm_2e_bwd` (`P0.1`):
       - Single-launch fused outer-product + `2^E` tangent projection + `inv_1p` + `2^{e_tot}` rescaling
         with `0 B` intermediate `[N, 2, D, rb]` allocations.
  3. `riemannian_muon_2d_step_triton` (`P0.2`):
       - Tiled `BLOCK_I <= 512` (`sm<8.0`) / `1024` (`sm>=8.0`) supporting `in_dim` up to `4096` with
         `_cuda_tc_dtype` + `_cuda_tc_gemm_f32` Newton-Schulz steps.
  4. `triton_jacobi_eigh_sym`, `triton_qr_mgs2_k64`, `triton_qr_factorize_k64`,
     `triton_one_sided_jacobi_svd_k64`, `triton_unit_tril_inv_k64` (`P1.1`):
       - Zero-Sync CUDA small-matrix linear algebra (`0` `torch.linalg.*`, `0` cuSOLVER `devInfo` syncs).
  5. `triton_cayley_woodbury_step` & `triton_cayley_woodbury_deriv_step` (`P1.2` + `P2.2`):
       - Fused rank-`2r` (`1 <= r <= 16`) Cayley-Woodbury step & scale/gate derivative with static-grid
         Zero-Sync `step_mask` early-exit (`0` `torch.nonzero`, `100%` CUDA-Graph compatible).
  6. `tsallis15_spherical_cap_probs_fast` (`2 <= V <= 4096`), `multiscale_wave_superpose_fast`,
     `triton_unit_rows_2e_fwd`, `triton_unit_rows_2e_bwd`, `triton_riemannian_exp_retract_2d`,
     and `triton_c1_cap_post_dot_2e` (`P2.1`).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON: bool = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

_TRITON_AVAILABLE: bool = HAS_TRITON
_FLT32_MAX: float = 3.4028234663852886e38
_FP16_MAX: float = 65504.0

_CUDA_SM80_CACHE: dict[Optional[int], bool] = {}
_CUDA_TC_DTYPE_CACHE: dict[Optional[int], torch.dtype] = {}
_DUMMY_DEV_CACHE: dict[Tuple[str, Optional[int], torch.dtype], torch.Tensor] = {}


def _cuda_is_sm80_plus(dev: torch.device) -> bool:
    """Returns `True` on Ampere+ (`sm >= 8.0`) and `False` on Volta/Turing (`sm < 8.0`) (`0` syncs)."""
    idx = dev.index
    cached = _CUDA_SM80_CACHE.get(idx)
    if cached is not None:
        return cached
    major: int = torch.cuda.get_device_capability(dev)[0]
    res: bool = major >= 8
    _CUDA_SM80_CACHE[idx] = res
    return res


def _cuda_tc_dtype(dev: torch.device) -> torch.dtype:
    """Returns `torch.bfloat16` on `sm >= 8.0` and `torch.float16` on `sm < 8.0` (`0` syncs)."""
    idx = dev.index
    cached = _CUDA_TC_DTYPE_CACHE.get(idx)
    if cached is not None:
        return cached
    dt = torch.bfloat16 if _cuda_is_sm80_plus(dev) else torch.float16
    _CUDA_TC_DTYPE_CACHE[idx] = dt
    return dt


def _get_dummy_1(dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (dev.type, dev.index, dtype)
    buf = _DUMMY_DEV_CACHE.get(key)
    if buf is None or buf.device != dev:
        buf = torch.zeros((1,), dtype=dtype, device=dev)
        _DUMMY_DEV_CACHE[key] = buf
    return buf


def _as_f32_c(x: torch.Tensor) -> torch.Tensor:
    xt = x.detach() if x.requires_grad else x
    if xt.dtype != torch.float32:
        xt = xt.float()
    return xt if xt.is_contiguous() else xt.contiguous()


def _as_dev_dtype_c(x: torch.Tensor, dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
    xt = x.detach() if x.requires_grad else x
    if xt.device != dev or xt.dtype != dtype:
        xt = xt.to(device=dev, dtype=dtype)
    return xt if xt.is_contiguous() else xt.contiguous()


def _next_pow2_int(n: int, min_val: int = 16) -> int:
    if n <= min_val:
        return min_val
    return 1 << (n - 1).bit_length()


def _build_e8_index_luts_np() -> Tuple[np.ndarray, np.ndarray]:
    """Builds the exact `64 B` `D8_PAIR_LUT[8, 8]` & `256 B` `SPINOR_EVEN_LUT[256]` matching `c_kernels.c`."""
    d8_pair = np.zeros((8, 8), dtype=np.int32)
    pair_idx = 0
    for i in range(8):
        for j in range(i + 1, 8):
            d8_pair[i, j] = pair_idx
            d8_pair[j, i] = pair_idx
            pair_idx += 1

    spinor_lut = np.zeros((256,), dtype=np.int32)
    code = 113
    for m in range(256):
        neg_cnt = 8 - bin(m).count("1")
        if (neg_cnt % 2) == 0:
            spinor_lut[m] = code
            code += 1
    assert code == 241
    return d8_pair, spinor_lut


_D8_PAIR_NP, _SPINOR_EVEN_NP = _build_e8_index_luts_np()
_DEVICE_LUT_CACHE: dict[Tuple[str, Optional[int]], Tuple[torch.Tensor, torch.Tensor]] = {}
_E8_AUX_CACHE: dict[Tuple[str, Optional[int]], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_device_e8_luts(dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (dev.type, dev.index)
    cached = _DEVICE_LUT_CACHE.get(key)
    if cached is None:
        d8_pair = torch.zeros((8, 8), dtype=torch.int32, device=dev)
        ij = torch.triu_indices(8, 8, offset=1, device=dev)
        p_vals = torch.arange(28, dtype=torch.int32, device=dev)
        d8_pair[ij[0], ij[1]] = p_vals
        d8_pair[ij[1], ij[0]] = p_vals
        d8_t = d8_pair.reshape(-1).contiguous()

        m_idx = torch.arange(256, dtype=torch.int32, device=dev)
        bits = (m_idx.unsqueeze(1) >> torch.arange(8, dtype=torch.int32, device=dev)) & 1
        even_mask = (bits.sum(dim=1) & 1) == 0
        codes = 112 + torch.cumsum(even_mask.to(torch.int32), dim=0)
        sp_t = torch.where(even_mask, codes, torch.zeros_like(codes)).contiguous()

        cached = (d8_t, sp_t)
        _DEVICE_LUT_CACHE[key] = cached
    return cached


def _get_device_e8_aux(dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (dev.type, dev.index)
    cached = _E8_AUX_CACHE.get(key)
    if cached is None:
        h = torch.ones((1, 1), dtype=torch.float32, device=dev)
        for _ in range(3):
            h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
        h8_t = h.T.contiguous()
        idx8 = torch.arange(8, device=dev, dtype=torch.int32).unsqueeze(0).contiguous()
        shifts = torch.arange(7, -1, -1, device=dev, dtype=torch.int32).contiguous()
        h_r_base = torch.arange(242, 256, 2, device=dev, dtype=torch.int64).contiguous()
        cached = (h8_t, idx8, shifts, h_r_base)
        _E8_AUX_CACHE[key] = cached
    return cached


# ===========================================================================
# Fused `@triton.jit` Kernels (Guarded by `if HAS_TRITON:`)
# ===========================================================================

if HAS_TRITON:

    # -----------------------------------------------------------------------
    # Common Exact IEEE-754 `2^E` Bit-Exponent Device Primitives (`0` ULP)
    # -----------------------------------------------------------------------

    @triton.jit
    def _triton_extract_exp_from_abs_bits(abs_b):
        u_zero = tl.zeros([], dtype=tl.uint32)
        u_one = tl.full([], 1, dtype=tl.uint32)
        ab = abs_b + u_zero
        is_invalid = (ab == u_zero) | (ab >= 0x7F800000)
        is_norm = (ab >= 0x00800000) & (~is_invalid)
        safe_sub = tl.where(ab > u_zero, ab, u_one).to(tl.float32).to(tl.uint32, bitcast=True)
        e_norm = (ab >> 23).to(tl.int32) - 127
        e_sub = (safe_sub >> 23).to(tl.int32) - 276
        return tl.where(is_invalid, 0, tl.where(is_norm, e_norm, e_sub))

    @triton.jit
    def _triton_ldexp_f32_core(
        x_val,
        shift_val,
        CLAMP_FMAX: tl.constexpr,
        PRESERVE_NF: tl.constexpr,
    ):
        u_zero = tl.zeros([], dtype=tl.uint32)
        u_one = tl.full([], 1, dtype=tl.uint32)
        x_t = x_val + tl.zeros([], dtype=tl.float32)
        sh_t = shift_val + tl.zeros([], dtype=tl.int32)

        b = x_t.to(tl.uint32, bitcast=True)
        sign_bit = b & 0x80000000
        abs_b = b & 0x7FFFFFFF
        is_zero = abs_b == u_zero
        is_nf = abs_b >= 0x7F800000
        is_spec = is_zero | is_nf
        is_norm = (abs_b >= 0x00800000) & (~is_spec)

        sub_bits = tl.where(abs_b > u_zero, abs_b, u_one).to(tl.float32).to(tl.uint32, bitcast=True)
        e_in = tl.where(is_norm, (abs_b >> 23).to(tl.int32) - 127, (sub_bits >> 23).to(tl.int32) - 276)
        mant = tl.where(is_norm, abs_b & 0x007FFFFF, sub_bits & 0x007FFFFF)

        new_be = e_in + sh_t + 127
        if CLAMP_FMAX:
            ov_bits = sign_bit | tl.full([], 0x7F7FFFFF, dtype=tl.uint32)
        else:
            ov_bits = sign_bit | tl.full([], 0x7F800000, dtype=tl.uint32)

        be_clamped = tl.minimum(tl.maximum(new_be, 1), 254).to(tl.uint32)
        nm_bits = sign_bit | (be_clamped << 23) | mant

        full_m = tl.full([], 0x00800000, dtype=tl.uint32) | mant
        rsh = tl.minimum(tl.maximum(1 - new_be, 1), 24).to(tl.uint32)
        q_sub = full_m >> rsh
        half_b = u_one << (rsh - u_one)
        rem = full_m & ((u_one << rsh) - u_one)
        round_up = (rem > half_b) | ((rem == half_b) & ((q_sub & u_one) != u_zero))
        q_sub = q_sub + tl.where(round_up, u_one, u_zero)
        sb_bits = sign_bit | q_sub

        fin_bits = tl.where(
            new_be >= 255,
            ov_bits,
            tl.where(new_be >= 1, nm_bits, tl.where(new_be > -24, sb_bits, sign_bit)),
        )
        if PRESERVE_NF:
            spec_bits = b
        else:
            spec_bits = tl.where(is_zero, b, u_zero)
        out_bits = tl.where(is_spec, spec_bits, fin_bits)
        return out_bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _triton_scale_f32_by_exp(x_val, shift_val):
        return _triton_ldexp_f32_core(x_val, shift_val, True, False)

    @triton.jit
    def _triton_scale_f32_by_exp_noclamp(x_val, shift_val):
        return _triton_ldexp_f32_core(x_val, shift_val, False, False)

    @triton.jit
    def _triton_scale_f32_preserve_nf(x_val, shift_val, CLAMP_FMAX: tl.constexpr):
        return _triton_ldexp_f32_core(x_val, shift_val, CLAMP_FMAX, True)

    @triton.jit
    def _triton_clamp_preserve_nan(x_val, fmax_val):
        xt = x_val + tl.zeros([], dtype=tl.float32)
        clamped = tl.minimum(tl.maximum(xt, -fmax_val), fmax_val)
        return tl.where(xt != xt, xt, clamped)

    @triton.jit
    def _triton_pow2_scales_from_amax(amax):
        am = amax + tl.zeros([], dtype=tl.float32)
        is_z = am == 0.0
        is_sub = (am > 0.0) & (am < 1.17549435e-38)
        boost = tl.where(is_sub, 18446744073709551616.0, 1.0)
        amax_n = am * boost
        bits = amax_n.to(tl.uint32, bitcast=True)
        exp_bits = ((bits >> 23) & 0xFF).to(tl.int32)
        valid = (amax_n > 0.0) & (exp_bits > 0) & (exp_bits < 255)
        e_shift = tl.where(valid, 127 - exp_bits, 0)
        e1 = e_shift >> 1
        e2 = e_shift - e1
        s1 = (((127 + e1).to(tl.int32) << 23).to(tl.uint32)).to(tl.float32, bitcast=True) * boost
        s2 = (((127 + e2).to(tl.int32) << 23).to(tl.uint32)).to(tl.float32, bitcast=True)
        return s1, s2, is_z, e_shift, is_sub

    @triton.jit
    def _triton_pow2_scales_row(v_vec, m_vec):
        av = tl.where(m_vec, tl.abs(v_vec), 0.0)
        amax = tl.max(av, axis=0)
        return _triton_pow2_scales_from_amax(amax)

    @triton.jit
    def _triton_unit_norm_row(v_vec, m_vec):
        s1, s2, is_z, _, _ = _triton_pow2_scales_row(v_vec, m_vec)
        vs = (v_vec * s1) * s2
        nrm_s = tl.maximum(tl.sqrt(tl.sum(vs * vs, axis=0)), 1e-8)
        return tl.where(m_vec & (~is_z), vs / nrm_s, 0.0)

    @triton.jit
    def _triton_scale_by_exp_2step(x_val, exp_s):
        es = exp_s + tl.zeros([], dtype=tl.int32)
        too_small = es < -250
        sc_exp = tl.maximum(tl.minimum(es, 250), -250)
        e1 = sc_exp >> 1
        e2 = sc_exp - e1
        s1 = (((127 + e1).to(tl.int32) << 23).to(tl.uint32)).to(tl.float32, bitcast=True)
        s2 = (((127 + e2).to(tl.int32) << 23).to(tl.uint32)).to(tl.float32, bitcast=True)
        s1 = tl.where(too_small, 0.0, s1)
        return (x_val * s1) * s2

    # -----------------------------------------------------------------------
    # 1. Conway-Sloane Gosset `E_8` Encoder / Dequantizer (`P0.2` T4 FP16/BF16)
    # -----------------------------------------------------------------------

    @triton.jit
    def _conway_sloane_e8_triton_kernel(
        x_ptr,
        lut_ptr,
        d8_pair_ptr,
        spinor_lut_ptr,
        codes_ptr,
        deq_f32_ptr,
        deq_tc_ptr,
        n_blocks,
        WRITE_CODES: tl.constexpr,
        WRITE_F32: tl.constexpr,
        WRITE_TC: tl.constexpr,
        OUT_IS_BF16: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b_idx = pid * BLOCK_B + tl.arange(0, BLOCK_B)
        b_mask = b_idx < n_blocks
        base = b_idx * 8

        x0 = tl.load(x_ptr + base + 0, mask=b_mask, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + base + 1, mask=b_mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + base + 2, mask=b_mask, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + base + 3, mask=b_mask, other=0.0).to(tl.float32)
        x4 = tl.load(x_ptr + base + 4, mask=b_mask, other=0.0).to(tl.float32)
        x5 = tl.load(x_ptr + base + 5, mask=b_mask, other=0.0).to(tl.float32)
        x6 = tl.load(x_ptr + base + 6, mask=b_mask, other=0.0).to(tl.float32)
        x7 = tl.load(x_ptr + base + 7, mask=b_mask, other=0.0).to(tl.float32)

        a0 = tl.abs(x0)
        a1 = tl.abs(x1)
        a2 = tl.abs(x2)
        a3 = tl.abs(x3)
        a4 = tl.abs(x4)
        a5 = tl.abs(x5)
        a6 = tl.abs(x6)
        a7 = tl.abs(x7)

        sum_abs = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7

        p0 = tl.where(x0 > 0.0, 1, 0)
        p1 = tl.where(x1 > 0.0, 1, 0)
        p2 = tl.where(x2 > 0.0, 1, 0)
        p3 = tl.where(x3 > 0.0, 1, 0)
        p4 = tl.where(x4 > 0.0, 1, 0)
        p5 = tl.where(x5 > 0.0, 1, 0)
        p6 = tl.where(x6 > 0.0, 1, 0)
        p7 = tl.where(x7 > 0.0, 1, 0)

        rk0 = tl.where(p0 != 0, 0, 15)
        rk1 = tl.where(p1 != 0, 1, 14)
        rk2 = tl.where(p2 != 0, 2, 13)
        rk3 = tl.where(p3 != 0, 3, 12)
        rk4 = tl.where(p4 != 0, 4, 11)
        rk5 = tl.where(p5 != 0, 5, 10)
        rk6 = tl.where(p6 != 0, 6, 9)
        rk7 = tl.where(p7 != 0, 7, 8)

        max1 = a0
        idx_max1 = tl.zeros([BLOCK_B], dtype=tl.int32)
        max2 = tl.full([BLOCK_B], -1.0, dtype=tl.float32)
        idx_max2 = tl.full([BLOCK_B], 1, dtype=tl.int32)
        min1 = a0
        idx_min = tl.zeros([BLOCK_B], dtype=tl.int32)
        min_rk = rk0

        # k = 1
        c_gt1 = a1 > max1
        c_gt2 = (~c_gt1) & (a1 > max2)
        max2 = tl.where(c_gt1, max1, tl.where(c_gt2, a1, max2))
        idx_max2 = tl.where(c_gt1, idx_max1, tl.where(c_gt2, 1, idx_max2))
        max1 = tl.where(c_gt1, a1, max1)
        idx_max1 = tl.where(c_gt1, 1, idx_max1)
        c_lt = (a1 < min1) | ((a1 == min1) & (rk1 < min_rk))
        min1 = tl.where(c_lt, a1, min1)
        idx_min = tl.where(c_lt, 1, idx_min)
        min_rk = tl.where(c_lt, rk1, min_rk)

        # k = 2
        c_gt1 = a2 > max1
        c_gt2 = (~c_gt1) & (a2 > max2)
        max2 = tl.where(c_gt1, max1, tl.where(c_gt2, a2, max2))
        idx_max2 = tl.where(c_gt1, idx_max1, tl.where(c_gt2, 2, idx_max2))
        max1 = tl.where(c_gt1, a2, max1)
        idx_max1 = tl.where(c_gt1, 2, idx_max1)
        c_lt = (a2 < min1) | ((a2 == min1) & (rk2 < min_rk))
        min1 = tl.where(c_lt, a2, min1)
        idx_min = tl.where(c_lt, 2, idx_min)
        min_rk = tl.where(c_lt, rk2, min_rk)

        # k = 3
        c_gt1 = a3 > max1
        c_gt2 = (~c_gt1) & (a3 > max2)
        max2 = tl.where(c_gt1, max1, tl.where(c_gt2, a3, max2))
        idx_max2 = tl.where(c_gt1, idx_max1, tl.where(c_gt2, 3, idx_max2))
        max1 = tl.where(c_gt1, a3, max1)
        idx_max1 = tl.where(c_gt1, 3, idx_max1)
        c_lt = (a3 < min1) | ((a3 == min1) & (rk3 < min_rk))
        min1 = tl.where(c_lt, a3, min1)
        idx_min = tl.where(c_lt, 3, idx_min)
        min_rk = tl.where(c_lt, rk3, min_rk)

        # k = 4
        c_gt1 = a4 > max1
        c_gt2 = (~c_gt1) & (a4 > max2)
        max2 = tl.where(c_gt1, max1, tl.where(c_gt2, a4, max2))
        idx_max2 = tl.where(c_gt1, idx_max1, tl.where(c_gt2, 4, idx_max2))
        max1 = tl.where(c_gt1, a4, max1)
        idx_max1 = tl.where(c_gt1, 4, idx_max1)
        c_lt = (a4 < min1) | ((a4 == min1) & (rk4 < min_rk))
        min1 = tl.where(c_lt, a4, min1)
        idx_min = tl.where(c_lt, 4, idx_min)
        min_rk = tl.where(c_lt, rk4, min_rk)

        # k = 5
        c_gt1 = a5 > max1
        c_gt2 = (~c_gt1) & (a5 > max2)
        max2 = tl.where(c_gt1, max1, tl.where(c_gt2, a5, max2))
        idx_max2 = tl.where(c_gt1, idx_max1, tl.where(c_gt2, 5, idx_max2))
        max1 = tl.where(c_gt1, a5, max1)
        idx_max1 = tl.where(c_gt1, 5, idx_max1)
        c_lt = (a5 < min1) | ((a5 == min1) & (rk5 < min_rk))
        min1 = tl.where(c_lt, a5, min1)
        idx_min = tl.where(c_lt, 5, idx_min)
        min_rk = tl.where(c_lt, rk5, min_rk)

        # k = 6
        c_gt1 = a6 > max1
        c_gt2 = (~c_gt1) & (a6 > max2)
        max2 = tl.where(c_gt1, max1, tl.where(c_gt2, a6, max2))
        idx_max2 = tl.where(c_gt1, idx_max1, tl.where(c_gt2, 6, idx_max2))
        max1 = tl.where(c_gt1, a6, max1)
        idx_max1 = tl.where(c_gt1, 6, idx_max1)
        c_lt = (a6 < min1) | ((a6 == min1) & (rk6 < min_rk))
        min1 = tl.where(c_lt, a6, min1)
        idx_min = tl.where(c_lt, 6, idx_min)
        min_rk = tl.where(c_lt, rk6, min_rk)

        # k = 7
        c_gt1 = a7 > max1
        c_gt2 = (~c_gt1) & (a7 > max2)
        max2 = tl.where(c_gt1, max1, tl.where(c_gt2, a7, max2))
        idx_max2 = tl.where(c_gt1, idx_max1, tl.where(c_gt2, 7, idx_max2))
        max1 = tl.where(c_gt1, a7, max1)
        idx_max1 = tl.where(c_gt1, 7, idx_max1)
        c_lt = (a7 < min1) | ((a7 == min1) & (rk7 < min_rk))
        min1 = tl.where(c_lt, a7, min1)
        idx_min = tl.where(c_lt, 7, idx_min)

        m8 = (p0 << 7) | (p1 << 6) | (p2 << 5) | (p3 << 4) | (p4 << 3) | (p5 << 2) | (p6 << 1) | p7
        neg_cnt = 8 - (p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7)

        best_s = tl.zeros([BLOCK_B], dtype=tl.float32)
        best_c = tl.zeros([BLOCK_B], dtype=tl.int32)

        # 1. D8 integer roots (1..112)
        s_d8 = 2.0 * (max1 + max2) - 4.0
        i_lo = tl.minimum(idx_max1, idx_max2)
        j_hi = tl.maximum(idx_max1, idx_max2)
        si = (m8 >> (7 - i_lo)) & 1
        sj = (m8 >> (7 - j_hi)) & 1
        pair_id = tl.load(d8_pair_ptr + i_lo * 8 + j_hi)
        c_d8 = 1 + 4 * pair_id + 2 * si + sj
        win_d8 = s_d8 > best_s
        best_s = tl.where(win_d8, s_d8, best_s)
        best_c = tl.where(win_d8, c_d8, best_c)

        # 2. Even-parity spinor roots (113..240)
        is_odd = (neg_cnt & 1) != 0
        s_sp = sum_abs - tl.where(is_odd, 2.0 * min1, 0.0) - 4.0
        m_even = tl.where(is_odd, m8 ^ (1 << (7 - idx_min)), m8)
        c_sp = tl.load(spinor_lut_ptr + m_even)
        win_sp = s_sp > best_s
        best_s = tl.where(win_sp, s_sp, best_s)
        best_c = tl.where(win_sp, c_sp, best_c)

        # 3. 8-point Walsh-Hadamard outer shell (241..255)
        u0 = x0 + x1
        u1 = x0 - x1
        u2 = x2 + x3
        u3 = x2 - x3
        u4 = x4 + x5
        u5 = x4 - x5
        u6 = x6 + x7
        u7 = x6 - x7

        v0 = u0 + u2
        v1 = u1 + u3
        v2 = u0 - u2
        v3 = u1 - u3
        v4 = u4 + u6
        v5 = u5 + u7
        v6 = u4 - u6
        v7 = u5 - u7

        z0 = v0 + v4
        z1 = v1 + v5
        z2 = v2 + v6
        z3 = v3 + v7
        z4 = v0 - v4
        z5 = v1 - v5
        z6 = v2 - v6
        z7 = v3 - v7

        s_h0 = 1.5 * z0 - 9.0
        win_h = s_h0 > best_s
        best_s = tl.where(win_h, s_h0, best_s)
        best_c = tl.where(win_h, 241, best_c)

        s_h1 = 1.5 * tl.abs(z1) - 9.0
        c_h1 = 242 + tl.where(z1 < 0.0, 1, 0)
        win_h = s_h1 > best_s
        best_s = tl.where(win_h, s_h1, best_s)
        best_c = tl.where(win_h, c_h1, best_c)

        s_h2 = 1.5 * tl.abs(z2) - 9.0
        c_h2 = 244 + tl.where(z2 < 0.0, 1, 0)
        win_h = s_h2 > best_s
        best_s = tl.where(win_h, s_h2, best_s)
        best_c = tl.where(win_h, c_h2, best_c)

        s_h3 = 1.5 * tl.abs(z3) - 9.0
        c_h3 = 246 + tl.where(z3 < 0.0, 1, 0)
        win_h = s_h3 > best_s
        best_s = tl.where(win_h, s_h3, best_s)
        best_c = tl.where(win_h, c_h3, best_c)

        s_h4 = 1.5 * tl.abs(z4) - 9.0
        c_h4 = 248 + tl.where(z4 < 0.0, 1, 0)
        win_h = s_h4 > best_s
        best_s = tl.where(win_h, s_h4, best_s)
        best_c = tl.where(win_h, c_h4, best_c)

        s_h5 = 1.5 * tl.abs(z5) - 9.0
        c_h5 = 250 + tl.where(z5 < 0.0, 1, 0)
        win_h = s_h5 > best_s
        best_s = tl.where(win_h, s_h5, best_s)
        best_c = tl.where(win_h, c_h5, best_c)

        s_h6 = 1.5 * tl.abs(z6) - 9.0
        c_h6 = 252 + tl.where(z6 < 0.0, 1, 0)
        win_h = s_h6 > best_s
        best_s = tl.where(win_h, s_h6, best_s)
        best_c = tl.where(win_h, c_h6, best_c)

        s_h7 = 1.5 * tl.abs(z7) - 9.0
        c_h7 = 254 + tl.where(z7 < 0.0, 1, 0)
        win_h = s_h7 > best_s
        best_s = tl.where(win_h, s_h7, best_s)
        best_c = tl.where(win_h, c_h7, best_c)

        if WRITE_CODES:
            tl.store(codes_ptr + b_idx, best_c.to(tl.uint8), mask=b_mask)

        if WRITE_F32 or WRITE_TC:
            lut_off = best_c * 8
            for d in tl.static_range(0, 8):
                val = tl.load(lut_ptr + lut_off + d, mask=b_mask, other=0.0)
                if WRITE_F32:
                    tl.store(deq_f32_ptr + base + d, val, mask=b_mask)
                if WRITE_TC:
                    if OUT_IS_BF16:
                        tl.store(deq_tc_ptr + base + d, val.to(tl.bfloat16), mask=b_mask)
                    else:
                        val_c = tl.minimum(tl.maximum(val, -65504.0), 65504.0)
                        tl.store(deq_tc_ptr + base + d, val_c.to(tl.float16), mask=b_mask)

    # -----------------------------------------------------------------------
    # 2. Tsallis-1.5 Spherical-Cap Zero-Sort Projection (`2 <= v_dim <= 4096`)
    # -----------------------------------------------------------------------

    @triton.jit
    def _tsallis15_cap_fwd_triton_kernel(
        z_ptr,
        probs_ptr,
        lam_ptr,
        stride_z,
        v_dim,
        BLOCK_V: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_base = row * stride_z

        if SINGLE_TILE:
            cols = tl.arange(0, BLOCK_V)
            c_mask = cols < v_dim
            z = tl.load(z_ptr + row_base + cols, mask=c_mask, other=-float("inf")).to(tl.float32)
            z_max = tl.max(z, axis=0)
            zs = tl.where(c_mask, z - z_max, -1.0e30)
            lo = tl.full([], -2.0, dtype=tl.float32)
            hi = tl.zeros([], dtype=tl.float32)
            lam = tl.full([], -2.0, dtype=tl.float32)

            for _ in tl.static_range(0, 11):
                diff = tl.maximum(zs - lam, 0.0)
                f_val = 0.25 * tl.sum(diff * diff, axis=0) - 1.0
                lo = tl.where(f_val >= 0.0, lam, lo)
                hi = tl.where(f_val <= 0.0, lam, hi)
                df = -0.5 * tl.sum(diff, axis=0)
                nw = lam - f_val / tl.minimum(df, -1.0e-8)
                lam = tl.where((nw >= lo) & (nw <= hi), nw, 0.5 * (lo + hi))

            u_v = tl.maximum(0.5 * (zs - lam), 0.0)
            p_v = tl.where(c_mask, u_v * u_v, 0.0)
            p_sum = tl.maximum(tl.sum(p_v, axis=0), 1.0e-12)
            p_v = p_v / p_sum

            tl.store(probs_ptr + row_base + cols, p_v, mask=c_mask)
            tl.store(lam_ptr + row, lam + z_max)
        else:
            z_max = tl.full([], -float("inf"), dtype=tl.float32)
            for c0 in range(0, v_dim, BLOCK_V):
                cols = c0 + tl.arange(0, BLOCK_V)
                c_mask = cols < v_dim
                zt = tl.load(z_ptr + row_base + cols, mask=c_mask, other=-float("inf")).to(tl.float32)
                z_max = tl.maximum(z_max, tl.max(zt, axis=0))

            lo = tl.full([], -2.0, dtype=tl.float32)
            hi = tl.zeros([], dtype=tl.float32)
            lam = tl.full([], -2.0, dtype=tl.float32)
            for _ in tl.static_range(0, 11):
                sum_d2 = tl.zeros([], dtype=tl.float32)
                sum_d1 = tl.zeros([], dtype=tl.float32)
                for c0 in range(0, v_dim, BLOCK_V):
                    cols = c0 + tl.arange(0, BLOCK_V)
                    c_mask = cols < v_dim
                    zt = tl.load(z_ptr + row_base + cols, mask=c_mask, other=-float("inf")).to(tl.float32)
                    zs = tl.where(c_mask, zt - z_max, -1.0e30)
                    diff = tl.maximum(zs - lam, 0.0)
                    sum_d2 += tl.sum(diff * diff, axis=0)
                    sum_d1 += tl.sum(diff, axis=0)
                f_val = 0.25 * sum_d2 - 1.0
                lo = tl.where(f_val >= 0.0, lam, lo)
                hi = tl.where(f_val <= 0.0, lam, hi)
                df = -0.5 * sum_d1
                nw = lam - f_val / tl.minimum(df, -1.0e-8)
                lam = tl.where((nw >= lo) & (nw <= hi), nw, 0.5 * (lo + hi))

            p_sum = tl.zeros([], dtype=tl.float32)
            for c0 in range(0, v_dim, BLOCK_V):
                cols = c0 + tl.arange(0, BLOCK_V)
                c_mask = cols < v_dim
                zt = tl.load(z_ptr + row_base + cols, mask=c_mask, other=-float("inf")).to(tl.float32)
                zs = tl.where(c_mask, zt - z_max, -1.0e30)
                u_v = tl.maximum(0.5 * (zs - lam), 0.0)
                p_v = tl.where(c_mask, u_v * u_v, 0.0)
                p_sum += tl.sum(p_v, axis=0)
            p_sum = tl.maximum(p_sum, 1.0e-12)

            for c0 in range(0, v_dim, BLOCK_V):
                cols = c0 + tl.arange(0, BLOCK_V)
                c_mask = cols < v_dim
                zt = tl.load(z_ptr + row_base + cols, mask=c_mask, other=-float("inf")).to(tl.float32)
                zs = tl.where(c_mask, zt - z_max, -1.0e30)
                u_v = tl.maximum(0.5 * (zs - lam), 0.0)
                p_v = tl.where(c_mask, (u_v * u_v) / p_sum, 0.0)
                tl.store(probs_ptr + row_base + cols, p_v, mask=c_mask)
            tl.store(lam_ptr + row, lam + z_max)

    # -----------------------------------------------------------------------
    # 3. Causal Multi-Scale Wave Superposition (`P2.1`, up to 12 lags, 1 pass)
    # -----------------------------------------------------------------------

    @triton.jit
    def _wrap_src_col(d_offs, shift_mod: tl.constexpr, wrap_mod: tl.constexpr, USE_SUB_WRAP: tl.constexpr):
        if USE_SUB_WRAP:
            blk_base = (d_offs // wrap_mod) * wrap_mod
            sub_d = d_offs - blk_base
            diff = sub_d - shift_mod
            out_col = blk_base + tl.where(diff < 0, diff + wrap_mod, diff)
        else:
            diff = d_offs - shift_mod
            out_col = tl.where(diff < 0, diff + wrap_mod, diff)
        return out_col

    @triton.jit
    def _multiscale_wave_superpose_triton_kernel(
        ids_ptr,
        poles_ptr,
        weights_ptr,
        out_ptr,
        bsz,
        seq_len,
        dim,
        n_poles,
        N_LAGS: tl.constexpr,
        USE_SUB_WRAP: tl.constexpr,
        WRAP_MOD: tl.constexpr,
        LAG_1: tl.constexpr,
        SH_1: tl.constexpr,
        W_1: tl.constexpr,
        LAG_2: tl.constexpr,
        SH_2: tl.constexpr,
        W_2: tl.constexpr,
        LAG_3: tl.constexpr,
        SH_3: tl.constexpr,
        W_3: tl.constexpr,
        LAG_4: tl.constexpr,
        SH_4: tl.constexpr,
        W_4: tl.constexpr,
        LAG_5: tl.constexpr,
        SH_5: tl.constexpr,
        W_5: tl.constexpr,
        LAG_6: tl.constexpr,
        SH_6: tl.constexpr,
        W_6: tl.constexpr,
        LAG_7: tl.constexpr,
        SH_7: tl.constexpr,
        W_7: tl.constexpr,
        LAG_8: tl.constexpr,
        SH_8: tl.constexpr,
        W_8: tl.constexpr,
        LAG_9: tl.constexpr,
        SH_9: tl.constexpr,
        W_9: tl.constexpr,
        LAG_10: tl.constexpr,
        SH_10: tl.constexpr,
        W_10: tl.constexpr,
        LAG_11: tl.constexpr,
        SH_11: tl.constexpr,
        W_11: tl.constexpr,
        LAG_12: tl.constexpr,
        SH_12: tl.constexpr,
        W_12: tl.constexpr,
        BLOCK_BT: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bt = tl.program_id(0)
        pid_d = tl.program_id(1)

        bt_offs = pid_bt * BLOCK_BT + tl.arange(0, BLOCK_BT)
        n_bt = bsz * seq_len
        bt_mask = bt_offs < n_bt
        b_idx = bt_offs // seq_len
        t_idx = bt_offs - b_idx * seq_len

        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < dim
        mask_2d = bt_mask[:, None] & d_mask[None, :]

        w0 = tl.load(weights_ptr + 0).to(tl.float32)
        id0 = tl.load(ids_ptr + bt_offs, mask=bt_mask, other=0).to(tl.int64)
        id0 = tl.minimum(tl.maximum(id0, 0), n_poles - 1)
        acc = w0 * tl.load(poles_ptr + id0[:, None] * dim + d_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)

        if N_LAGS >= 1:
            m_k = bt_mask & (t_idx >= LAG_1)
            idk = tl.load(ids_ptr + b_idx * seq_len + (t_idx - LAG_1), mask=m_k, other=0).to(tl.int64)
            idk = tl.minimum(tl.maximum(idk, 0), n_poles - 1)
            sd = _wrap_src_col(d_offs, SH_1, WRAP_MOD, USE_SUB_WRAP)
            wk = tl.load(weights_ptr + W_1).to(tl.float32)
            pk = tl.load(poles_ptr + idk[:, None] * dim + sd[None, :], mask=m_k[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            acc += wk * pk

        if N_LAGS >= 2:
            m_k = bt_mask & (t_idx >= LAG_2)
            idk = tl.load(ids_ptr + b_idx * seq_len + (t_idx - LAG_2), mask=m_k, other=0).to(tl.int64)
            idk = tl.minimum(tl.maximum(idk, 0), n_poles - 1)
            sd = _wrap_src_col(d_offs, SH_2, WRAP_MOD, USE_SUB_WRAP)
            wk = tl.load(weights_ptr + W_2).to(tl.float32)
            pk = tl.load(poles_ptr + idk[:, None] * dim + sd[None, :], mask=m_k[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            acc += wk * pk

        if N_LAGS >= 3:
            m_k = bt_mask & (t_idx >= LAG_3)
            idk = tl.load(ids_ptr + b_idx * seq_len + (t_idx - LAG_3), mask=m_k, other=0).to(tl.int64)
            idk = tl.minimum(tl.maximum(idk, 0), n_poles - 1)
            sd = _wrap_src_col(d_offs, SH_3, WRAP_MOD, USE_SUB_WRAP)
            wk = tl.load(weights_ptr + W_3).to(tl.float32)
            pk = tl.load(poles_ptr + idk[:, None] * dim + sd[None, :], mask=m_k[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            acc += wk * pk

        if N_LAGS >= 4:
            m_k = bt_mask & (t_idx >= LAG_4)
            idk = tl.load(ids_ptr + b_idx * seq_len + (t_idx - LAG_4), mask=m_k, other=0).to(tl.int64)
            idk = tl.minimum(tl.maximum(idk, 0), n_poles - 1)
            sd = _wrap_src_col(d_offs, SH_4, WRAP_MOD, USE_SUB_WRAP)
            wk = tl.load(weights_ptr + W_4).to(tl.float32)
            pk = tl.load(poles_ptr + idk[:, None] * dim + sd[None, :], mask=m_k[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            acc += wk * pk

        if N_LAGS >= 5:
            m_k = bt_mask & (t_idx >= LAG_5)
            idk = tl.load(ids_ptr + b_idx * seq_len + (t_idx - LAG_5), mask=m_k, other=0).to(tl.int64)
            idk = tl.minimum(tl.maximum(idk, 0), n_poles - 1)
            sd = _wrap_src_col(d_offs, SH_5, WRAP_MOD, USE_SUB_WRAP)
            wk = tl.load(weights_ptr + W_5).to(tl.float32)
            pk = tl.load(poles_ptr + idk[:, None] * dim + sd[None, :], mask=m_k[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            acc += wk * pk

        if N_LAGS >= 6:
            m_k = bt_mask & (t_idx >= LAG_6)
            idk = tl.load(ids_ptr + b_idx * seq_len + (t_idx - LAG_6), mask=m_k, other=0).to(tl.int64)
            idk = tl.minimum(tl.maximum(idk, 0), n_poles - 1)
            sd = _wrap_src_col(d_offs, SH_6, WRAP_MOD, USE_SUB_WRAP)
            wk = tl.load(weights_ptr + W_6).to(tl.float32)
            pk = tl.load(poles_ptr + idk[:, None] * dim + sd[None, :], mask=m_k[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            acc += wk * pk

        if N_LAGS >= 7:
            m_k = bt_mask & (t_idx >= LAG_7)
            idk = tl.load(ids_ptr + b_idx * seq_len + (t_idx - LAG_7), mask=m_k, other=0).to(tl.int64)
            idk = tl.minimum(tl.maximum(idk, 0), n_poles - 1)
            sd = _wrap_src_col(d_offs, SH_7, WRAP_MOD, USE_SUB_WRAP)
            wk = tl.load(weights_ptr + W_7).to(tl.float32)
            pk = tl.load(poles_ptr + idk[:, None] * dim + sd[None, :], mask=m_k[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            acc += wk * pk

        if N_LAGS >= 8:
            m_k = bt_mask & (t_idx >= LAG_8)
            idk = tl.load(ids_ptr + b_idx * seq_len + (t_idx - LAG_8), mask=m_k, other=0).to(tl.int64)
            idk = tl.minimum(tl.maximum(idk, 0), n_poles - 1)
            sd = _wrap_src_col(d_offs, SH_8, WRAP_MOD, USE_SUB_WRAP)
            wk = tl.load(weights_ptr + W_8).to(tl.float32)
            pk = tl.load(poles_ptr + idk[:, None] * dim + sd[None, :], mask=m_k[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            acc += wk * pk

        if N_LAGS >= 9:
            m_k = bt_mask & (t_idx >= LAG_9)
            idk = tl.load(ids_ptr + b_idx * seq_len + (t_idx - LAG_9), mask=m_k, other=0).to(tl.int64)
            idk = tl.minimum(tl.maximum(idk, 0), n_poles - 1)
            sd = _wrap_src_col(d_offs, SH_9, WRAP_MOD, USE_SUB_WRAP)
            wk = tl.load(weights_ptr + W_9).to(tl.float32)
            pk = tl.load(poles_ptr + idk[:, None] * dim + sd[None, :], mask=m_k[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            acc += wk * pk

        if N_LAGS >= 10:
            m_k = bt_mask & (t_idx >= LAG_10)
            idk = tl.load(ids_ptr + b_idx * seq_len + (t_idx - LAG_10), mask=m_k, other=0).to(tl.int64)
            idk = tl.minimum(tl.maximum(idk, 0), n_poles - 1)
            sd = _wrap_src_col(d_offs, SH_10, WRAP_MOD, USE_SUB_WRAP)
            wk = tl.load(weights_ptr + W_10).to(tl.float32)
            pk = tl.load(poles_ptr + idk[:, None] * dim + sd[None, :], mask=m_k[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            acc += wk * pk

        if N_LAGS >= 11:
            m_k = bt_mask & (t_idx >= LAG_11)
            idk = tl.load(ids_ptr + b_idx * seq_len + (t_idx - LAG_11), mask=m_k, other=0).to(tl.int64)
            idk = tl.minimum(tl.maximum(idk, 0), n_poles - 1)
            sd = _wrap_src_col(d_offs, SH_11, WRAP_MOD, USE_SUB_WRAP)
            wk = tl.load(weights_ptr + W_11).to(tl.float32)
            pk = tl.load(poles_ptr + idk[:, None] * dim + sd[None, :], mask=m_k[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            acc += wk * pk

        if N_LAGS >= 12:
            m_k = bt_mask & (t_idx >= LAG_12)
            idk = tl.load(ids_ptr + b_idx * seq_len + (t_idx - LAG_12), mask=m_k, other=0).to(tl.int64)
            idk = tl.minimum(tl.maximum(idk, 0), n_poles - 1)
            sd = _wrap_src_col(d_offs, SH_12, WRAP_MOD, USE_SUB_WRAP)
            wk = tl.load(weights_ptr + W_12).to(tl.float32)
            pk = tl.load(poles_ptr + idk[:, None] * dim + sd[None, :], mask=m_k[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            acc += wk * pk

        tl.store(out_ptr + bt_offs[:, None] * dim + d_offs[None, :], acc, mask=mask_2d)

    # -----------------------------------------------------------------------
    # 4. Riemannian Muon Pre-NS & Post-Retract (`P0.2` T4 `BLOCK_I<=512` & `FP16`)
    # -----------------------------------------------------------------------

    @triton.jit
    def _triton_load_finite_f32(ptr, mask):
        raw = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        ab = raw.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
        return tl.where(mask & (ab < 0x7F800000), raw, 0.0)

    @triton.jit
    def _muon_pre_ns_triton_kernel(
        p_ptr,
        g_ptr,
        buf_ptr,
        v_tc_ptr,
        row_nrm_s_ptr,
        row_exp_ptr,
        in_dim,
        mom,
        OUT_IS_BF16: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_base = row * in_dim

        if SINGLE_TILE:
            cols = tl.arange(0, BLOCK_I)
            c_mask = cols < in_dim
            off = row_base + cols

            p_v = _triton_load_finite_f32(p_ptr + off, c_mask)
            g_v = _triton_load_finite_f32(g_ptr + off, c_mask)
            b_v = _triton_load_finite_f32(buf_ptr + off, c_mask)

            w_u = _triton_unit_norm_row(p_v, c_mask)

            s1_g, s2_g, is_zg, e_shift_g, is_sub_g = _triton_pow2_scales_row(g_v, c_mask)
            g_s = tl.where(c_mask & (~is_zg), (g_v * s1_g) * s2_g, 0.0)
            e_g = -(e_shift_g + tl.where(is_sub_g, 64, 0))

            s1_b, s2_b, is_zb, e_shift_b, is_sub_b = _triton_pow2_scales_row(b_v, c_mask)
            b_s = tl.where(c_mask & (~is_zb), (b_v * s1_b) * s2_b, 0.0)
            e_b = -(e_shift_b + tl.where(is_sub_b, 64, 0))

            e_work = tl.where(is_zg, e_b, tl.where(is_zb, e_g, tl.maximum(e_g, e_b)))
            g_w = tl.where(c_mask & (~is_zg), _triton_scale_by_exp_2step(g_s, e_g - e_work), 0.0)
            b_w = tl.where(c_mask & (~is_zb), _triton_scale_by_exp_2step(b_s, e_b - e_work), 0.0)

            dot_gw = tl.sum(g_w * w_u, axis=0)
            g_perp_w = tl.where(c_mask, g_w - dot_gw * w_u, 0.0)

            b_new_w = mom * b_w + g_perp_w
            dot_bw = tl.sum(b_new_w * w_u, axis=0)
            b_perp_w = tl.where(c_mask, b_new_w - dot_bw * w_u, 0.0)
            b_perp_out = tl.where(
                c_mask & (~(is_zg & is_zb)),
                tl.minimum(tl.maximum(_triton_scale_by_exp_2step(b_perp_w, e_work), -3.4028234e38), 3.4028234e38),
                0.0,
            )
            tl.store(buf_ptr + off, b_perp_out, mask=c_mask)

            v_w = g_perp_w + mom * b_perp_w
            s1_v, s2_v, is_zv, e_shift_v, is_sub_v = _triton_pow2_scales_row(v_w, c_mask)
            v_s = tl.where(c_mask & (~is_zv), (v_w * s1_v) * s2_v, 0.0)
            if OUT_IS_BF16:
                tl.store(v_tc_ptr + off, v_s.to(tl.bfloat16), mask=c_mask)
            else:
                v_c = tl.minimum(tl.maximum(v_s, -65504.0), 65504.0)
                tl.store(v_tc_ptr + off, v_c.to(tl.float16), mask=c_mask)
            row_nrm_s = tl.where(is_zv, 0.0, tl.sqrt(tl.sum(v_s * v_s, axis=0)))
            e_vw = -(e_shift_v + tl.where(is_sub_v, 64, 0))
            row_exp = e_work + e_vw
            tl.store(row_nrm_s_ptr + row, row_nrm_s)
            tl.store(row_exp_ptr + row, row_exp.to(tl.int32))
        else:
            amax_p = tl.zeros([], dtype=tl.float32)
            amax_g = tl.zeros([], dtype=tl.float32)
            amax_b = tl.zeros([], dtype=tl.float32)
            for c0 in range(0, in_dim, BLOCK_I):
                cols = c0 + tl.arange(0, BLOCK_I)
                c_mask = cols < in_dim
                off = row_base + cols
                pv = _triton_load_finite_f32(p_ptr + off, c_mask)
                gv = _triton_load_finite_f32(g_ptr + off, c_mask)
                bv = _triton_load_finite_f32(buf_ptr + off, c_mask)
                amax_p = tl.maximum(amax_p, tl.max(tl.abs(pv), axis=0))
                amax_g = tl.maximum(amax_g, tl.max(tl.abs(gv), axis=0))
                amax_b = tl.maximum(amax_b, tl.max(tl.abs(bv), axis=0))

            s1_p, s2_p, is_zp, _, _ = _triton_pow2_scales_from_amax(amax_p)
            s1_g, s2_g, is_zg, e_shift_g, is_sub_g = _triton_pow2_scales_from_amax(amax_g)
            e_g = -(e_shift_g + tl.where(is_sub_g, 64, 0))
            s1_b, s2_b, is_zb, e_shift_b, is_sub_b = _triton_pow2_scales_from_amax(amax_b)
            e_b = -(e_shift_b + tl.where(is_sub_b, 64, 0))
            e_work = tl.where(is_zg, e_b, tl.where(is_zb, e_g, tl.maximum(e_g, e_b)))

            sum_ps2 = tl.zeros([], dtype=tl.float32)
            for c0 in range(0, in_dim, BLOCK_I):
                cols = c0 + tl.arange(0, BLOCK_I)
                c_mask = cols < in_dim
                pv = _triton_load_finite_f32(p_ptr + row_base + cols, c_mask)
                ps = tl.where(c_mask & (~is_zp), (pv * s1_p) * s2_p, 0.0)
                sum_ps2 += tl.sum(ps * ps, axis=0)
            inv_nrm_p = tl.where(is_zp, 0.0, 1.0 / tl.maximum(tl.sqrt(sum_ps2), 1.0e-8))

            dot_gw = tl.zeros([], dtype=tl.float32)
            for c0 in range(0, in_dim, BLOCK_I):
                cols = c0 + tl.arange(0, BLOCK_I)
                c_mask = cols < in_dim
                off = row_base + cols
                pv = _triton_load_finite_f32(p_ptr + off, c_mask)
                gv = _triton_load_finite_f32(g_ptr + off, c_mask)
                wu = tl.where(c_mask, ((pv * s1_p) * s2_p) * inv_nrm_p, 0.0)
                gs = tl.where(c_mask & (~is_zg), (gv * s1_g) * s2_g, 0.0)
                gw = tl.where(c_mask & (~is_zg), _triton_scale_by_exp_2step(gs, e_g - e_work), 0.0)
                dot_gw += tl.sum(gw * wu, axis=0)

            dot_bnew = tl.zeros([], dtype=tl.float32)
            for c0 in range(0, in_dim, BLOCK_I):
                cols = c0 + tl.arange(0, BLOCK_I)
                c_mask = cols < in_dim
                off = row_base + cols
                pv = _triton_load_finite_f32(p_ptr + off, c_mask)
                gv = _triton_load_finite_f32(g_ptr + off, c_mask)
                bv = _triton_load_finite_f32(buf_ptr + off, c_mask)
                wu = tl.where(c_mask, ((pv * s1_p) * s2_p) * inv_nrm_p, 0.0)
                gs = tl.where(c_mask & (~is_zg), (gv * s1_g) * s2_g, 0.0)
                bs = tl.where(c_mask & (~is_zb), (bv * s1_b) * s2_b, 0.0)
                gw = tl.where(c_mask & (~is_zg), _triton_scale_by_exp_2step(gs, e_g - e_work), 0.0)
                bw = tl.where(c_mask & (~is_zb), _triton_scale_by_exp_2step(bs, e_b - e_work), 0.0)
                gp = gw - dot_gw * wu
                bn = mom * bw + gp
                dot_bnew += tl.sum(tl.where(c_mask, bn * wu, 0.0), axis=0)

            amax_v = tl.zeros([], dtype=tl.float32)
            for c0 in range(0, in_dim, BLOCK_I):
                cols = c0 + tl.arange(0, BLOCK_I)
                c_mask = cols < in_dim
                off = row_base + cols
                pv = _triton_load_finite_f32(p_ptr + off, c_mask)
                gv = _triton_load_finite_f32(g_ptr + off, c_mask)
                bv = _triton_load_finite_f32(buf_ptr + off, c_mask)
                wu = tl.where(c_mask, ((pv * s1_p) * s2_p) * inv_nrm_p, 0.0)
                gs = tl.where(c_mask & (~is_zg), (gv * s1_g) * s2_g, 0.0)
                bs = tl.where(c_mask & (~is_zb), (bv * s1_b) * s2_b, 0.0)
                gw = tl.where(c_mask & (~is_zg), _triton_scale_by_exp_2step(gs, e_g - e_work), 0.0)
                bw = tl.where(c_mask & (~is_zb), _triton_scale_by_exp_2step(bs, e_b - e_work), 0.0)
                gp = tl.where(c_mask, gw - dot_gw * wu, 0.0)
                bn = mom * bw + gp
                bp = tl.where(c_mask, bn - dot_bnew * wu, 0.0)
                vw = gp + mom * bp
                amax_v = tl.maximum(amax_v, tl.max(tl.where(c_mask, tl.abs(vw), 0.0), axis=0))

            s1_v, s2_v, is_zv, e_shift_v, is_sub_v = _triton_pow2_scales_from_amax(amax_v)
            sum_vs2 = tl.zeros([], dtype=tl.float32)
            for c0 in range(0, in_dim, BLOCK_I):
                cols = c0 + tl.arange(0, BLOCK_I)
                c_mask = cols < in_dim
                off = row_base + cols
                pv = _triton_load_finite_f32(p_ptr + off, c_mask)
                gv = _triton_load_finite_f32(g_ptr + off, c_mask)
                bv = _triton_load_finite_f32(buf_ptr + off, c_mask)
                wu = tl.where(c_mask, ((pv * s1_p) * s2_p) * inv_nrm_p, 0.0)
                gs = tl.where(c_mask & (~is_zg), (gv * s1_g) * s2_g, 0.0)
                bs = tl.where(c_mask & (~is_zb), (bv * s1_b) * s2_b, 0.0)
                gw = tl.where(c_mask & (~is_zg), _triton_scale_by_exp_2step(gs, e_g - e_work), 0.0)
                bw = tl.where(c_mask & (~is_zb), _triton_scale_by_exp_2step(bs, e_b - e_work), 0.0)
                gp = tl.where(c_mask, gw - dot_gw * wu, 0.0)
                bn = mom * bw + gp
                bp = tl.where(c_mask, bn - dot_bnew * wu, 0.0)
                b_out = tl.where(
                    c_mask & (~(is_zg & is_zb)),
                    tl.minimum(tl.maximum(_triton_scale_by_exp_2step(bp, e_work), -3.4028234e38), 3.4028234e38),
                    0.0,
                )
                tl.store(buf_ptr + off, b_out, mask=c_mask)

                vw = gp + mom * bp
                vs = tl.where(c_mask & (~is_zv), (vw * s1_v) * s2_v, 0.0)
                sum_vs2 += tl.sum(vs * vs, axis=0)
                if OUT_IS_BF16:
                    tl.store(v_tc_ptr + off, vs.to(tl.bfloat16), mask=c_mask)
                else:
                    vc = tl.minimum(tl.maximum(vs, -65504.0), 65504.0)
                    tl.store(v_tc_ptr + off, vc.to(tl.float16), mask=c_mask)

            row_nrm_s = tl.where(is_zv, 0.0, tl.sqrt(sum_vs2))
            e_vw = -(e_shift_v + tl.where(is_sub_v, 64, 0))
            tl.store(row_nrm_s_ptr + row, row_nrm_s)
            tl.store(row_exp_ptr + row, (e_work + e_vw).to(tl.int32))

    @triton.jit
    def _muon_post_retract_triton_kernel(
        p_ptr,
        u_ptr,
        in_dim,
        lr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_base = row * in_dim

        if SINGLE_TILE:
            cols = tl.arange(0, BLOCK_I)
            c_mask = cols < in_dim
            off = row_base + cols

            p_v = _triton_load_finite_f32(p_ptr + off, c_mask)
            u_v = _triton_load_finite_f32(u_ptr + off, c_mask)

            w_u = _triton_unit_norm_row(p_v, c_mask)
            dot_uw = tl.sum(u_v * w_u, axis=0)
            u_perp = tl.where(c_mask, u_v - dot_uw * w_u, 0.0)
            u_hat = _triton_unit_norm_row(u_perp, c_mask)

            w_next = tl.where(c_mask, w_u - lr * u_hat, 0.0)
            tl.store(p_ptr + off, _triton_unit_norm_row(w_next, c_mask), mask=c_mask)
        else:
            amax_p = tl.zeros([], dtype=tl.float32)
            for c0 in range(0, in_dim, BLOCK_I):
                cols = c0 + tl.arange(0, BLOCK_I)
                c_mask = cols < in_dim
                pv = _triton_load_finite_f32(p_ptr + row_base + cols, c_mask)
                amax_p = tl.maximum(amax_p, tl.max(tl.abs(pv), axis=0))
            s1_p, s2_p, is_zp, _, _ = _triton_pow2_scales_from_amax(amax_p)
            sum_ps2 = tl.zeros([], dtype=tl.float32)
            for c0 in range(0, in_dim, BLOCK_I):
                cols = c0 + tl.arange(0, BLOCK_I)
                c_mask = cols < in_dim
                pv = _triton_load_finite_f32(p_ptr + row_base + cols, c_mask)
                ps = tl.where(c_mask & (~is_zp), (pv * s1_p) * s2_p, 0.0)
                sum_ps2 += tl.sum(ps * ps, axis=0)
            inv_nrm_p = tl.where(is_zp, 0.0, 1.0 / tl.maximum(tl.sqrt(sum_ps2), 1.0e-8))

            dot_uw = tl.zeros([], dtype=tl.float32)
            for c0 in range(0, in_dim, BLOCK_I):
                cols = c0 + tl.arange(0, BLOCK_I)
                c_mask = cols < in_dim
                off = row_base + cols
                pv = _triton_load_finite_f32(p_ptr + off, c_mask)
                uv = _triton_load_finite_f32(u_ptr + off, c_mask)
                wu = tl.where(c_mask, ((pv * s1_p) * s2_p) * inv_nrm_p, 0.0)
                dot_uw += tl.sum(uv * wu, axis=0)

            amax_up = tl.zeros([], dtype=tl.float32)
            for c0 in range(0, in_dim, BLOCK_I):
                cols = c0 + tl.arange(0, BLOCK_I)
                c_mask = cols < in_dim
                off = row_base + cols
                pv = _triton_load_finite_f32(p_ptr + off, c_mask)
                uv = _triton_load_finite_f32(u_ptr + off, c_mask)
                wu = tl.where(c_mask, ((pv * s1_p) * s2_p) * inv_nrm_p, 0.0)
                up = tl.where(c_mask, uv - dot_uw * wu, 0.0)
                amax_up = tl.maximum(amax_up, tl.max(tl.abs(up), axis=0))
            s1_u, s2_u, is_zu, _, _ = _triton_pow2_scales_from_amax(amax_up)
            sum_us2 = tl.zeros([], dtype=tl.float32)
            for c0 in range(0, in_dim, BLOCK_I):
                cols = c0 + tl.arange(0, BLOCK_I)
                c_mask = cols < in_dim
                off = row_base + cols
                pv = _triton_load_finite_f32(p_ptr + off, c_mask)
                uv = _triton_load_finite_f32(u_ptr + off, c_mask)
                wu = tl.where(c_mask, ((pv * s1_p) * s2_p) * inv_nrm_p, 0.0)
                up = tl.where(c_mask & (~is_zu), ((uv - dot_uw * wu) * s1_u) * s2_u, 0.0)
                sum_us2 += tl.sum(up * up, axis=0)
            inv_nrm_u = tl.where(is_zu, 0.0, 1.0 / tl.maximum(tl.sqrt(sum_us2), 1.0e-8))

            amax_wn = tl.zeros([], dtype=tl.float32)
            for c0 in range(0, in_dim, BLOCK_I):
                cols = c0 + tl.arange(0, BLOCK_I)
                c_mask = cols < in_dim
                off = row_base + cols
                pv = _triton_load_finite_f32(p_ptr + off, c_mask)
                uv = _triton_load_finite_f32(u_ptr + off, c_mask)
                wu = tl.where(c_mask, ((pv * s1_p) * s2_p) * inv_nrm_p, 0.0)
                uh = tl.where(c_mask, (((uv - dot_uw * wu) * s1_u) * s2_u) * inv_nrm_u, 0.0)
                wn = tl.where(c_mask, wu - lr * uh, 0.0)
                amax_wn = tl.maximum(amax_wn, tl.max(tl.abs(wn), axis=0))
            s1_w, s2_w, is_zw, _, _ = _triton_pow2_scales_from_amax(amax_wn)
            sum_ws2 = tl.zeros([], dtype=tl.float32)
            for c0 in range(0, in_dim, BLOCK_I):
                cols = c0 + tl.arange(0, BLOCK_I)
                c_mask = cols < in_dim
                off = row_base + cols
                pv = _triton_load_finite_f32(p_ptr + off, c_mask)
                uv = _triton_load_finite_f32(u_ptr + off, c_mask)
                wu = tl.where(c_mask, ((pv * s1_p) * s2_p) * inv_nrm_p, 0.0)
                uh = tl.where(c_mask, (((uv - dot_uw * wu) * s1_u) * s2_u) * inv_nrm_u, 0.0)
                ws = tl.where(c_mask & (~is_zw), ((wu - lr * uh) * s1_w) * s2_w, 0.0)
                sum_ws2 += tl.sum(ws * ws, axis=0)
            inv_nrm_w = tl.where(is_zw, 0.0, 1.0 / tl.maximum(tl.sqrt(sum_ws2), 1.0e-8))

            for c0 in range(0, in_dim, BLOCK_I):
                cols = c0 + tl.arange(0, BLOCK_I)
                c_mask = cols < in_dim
                off = row_base + cols
                pv = _triton_load_finite_f32(p_ptr + off, c_mask)
                uv = _triton_load_finite_f32(u_ptr + off, c_mask)
                wu = tl.where(c_mask, ((pv * s1_p) * s2_p) * inv_nrm_p, 0.0)
                uh = tl.where(c_mask, (((uv - dot_uw * wu) * s1_u) * s2_u) * inv_nrm_u, 0.0)
                ws = tl.where(c_mask & (~is_zw), (((wu - lr * uh) * s1_w) * s2_w) * inv_nrm_w, 0.0)
                tl.store(p_ptr + off, ws, mask=c_mask)

    # -----------------------------------------------------------------------
    # 5. `P0.1` Fused `squash_uv_norm_2e_bwd` & `saddle_probe_uv_bwd` Kernels
    # -----------------------------------------------------------------------

    @triton.jit
    def _squash_uv_norm_2e_bwd_triton_kernel(
        gu_ptr,
        gv_ptr,
        uv_base_ptr,
        inv_1p_ptr,
        e_tot_ptr,
        iz_tot_ptr,
        out_raw_ptr,
        n_rows,
        d_dim,
        rb,
        fmax_out,
        HAS_SCALE: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        gid = tl.program_id(0)
        two_rb = 2 * rb
        n_idx = gid // two_rb
        rem = gid - n_idx * two_rb
        side = tl.where(rem >= rb, 1, 0)
        r_i = tl.where(side != 0, rem - rb, rem)

        uv_line_base = (n_idx * 2 + side) * d_dim * rb + r_i
        g_line_base = n_idx * d_dim * rb + r_i

        u_zero = tl.zeros([], dtype=tl.uint32)
        if HAS_SCALE:
            iz_n = tl.load(iz_tot_ptr + n_idx).to(tl.int32)
            e_ext = tl.load(e_tot_ptr + n_idx).to(tl.int32)
        else:
            iz_n = tl.zeros([], dtype=tl.int32)
            e_ext = tl.zeros([], dtype=tl.int32)

        inv1p_v = tl.load(inv_1p_ptr + gid).to(tl.float32)

        if SINGLE_TILE:
            d_offs = tl.arange(0, BLOCK_D)
            d_mask = d_offs < d_dim
            if iz_n != 0:
                tl.store(out_raw_ptr + uv_line_base + d_offs * rb, 0.0, mask=d_mask)
            else:
                g_u = tl.load(gu_ptr + g_line_base + d_offs * rb, mask=d_mask & (side == 0), other=0.0).to(tl.float32)
                g_v = tl.load(gv_ptr + g_line_base + d_offs * rb, mask=d_mask & (side != 0), other=0.0).to(tl.float32)
                gv = tl.where(side == 0, g_u, g_v)
                ab = gv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                is_fin = d_mask & (ab < 0x7F800000)
                max_ab = tl.max(tl.where(is_fin, ab, u_zero), axis=0)
                e_g = _triton_extract_exp_from_abs_bits(max_ab)
                need_g = (e_g > 40) | (e_g < -40)
                eff_e = tl.where(need_g, e_g, 0)
                gfin = tl.where(is_fin, gv, 0.0)
                gs = tl.where(need_g, _triton_scale_f32_by_exp(gfin, -eff_e), gfin)

                uv_v = tl.load(uv_base_ptr + uv_line_base + d_offs * rb, mask=d_mask, other=0.0).to(tl.float32)
                dot_s = tl.sum(uv_v * gs, axis=0)
                raw_s = inv1p_v * (gs - dot_s * uv_v)
                total_out_e = eff_e + e_ext
                raw_u = tl.where(total_out_e != 0, _triton_scale_f32_by_exp(raw_s, total_out_e), raw_s)
                out_v = tl.where(max_ab == u_zero, 0.0, tl.minimum(tl.maximum(raw_u, -fmax_out), fmax_out))
                tl.store(out_raw_ptr + uv_line_base + d_offs * rb, out_v, mask=d_mask)
        else:
            if iz_n != 0:
                for d0 in range(0, d_dim, BLOCK_D):
                    d_offs = d0 + tl.arange(0, BLOCK_D)
                    d_mask = d_offs < d_dim
                    tl.store(out_raw_ptr + uv_line_base + d_offs * rb, 0.0, mask=d_mask)
            else:
                max_ab = u_zero
                for d0 in range(0, d_dim, BLOCK_D):
                    d_offs = d0 + tl.arange(0, BLOCK_D)
                    d_mask = d_offs < d_dim
                    g_u = tl.load(gu_ptr + g_line_base + d_offs * rb, mask=d_mask & (side == 0), other=0.0).to(tl.float32)
                    g_v = tl.load(gv_ptr + g_line_base + d_offs * rb, mask=d_mask & (side != 0), other=0.0).to(tl.float32)
                    gv = tl.where(side == 0, g_u, g_v)
                    ab = gv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                    max_ab = tl.maximum(max_ab, tl.max(tl.where(d_mask & (ab < 0x7F800000), ab, u_zero), axis=0))
                if max_ab == u_zero:
                    for d0 in range(0, d_dim, BLOCK_D):
                        d_offs = d0 + tl.arange(0, BLOCK_D)
                        d_mask = d_offs < d_dim
                        tl.store(out_raw_ptr + uv_line_base + d_offs * rb, 0.0, mask=d_mask)
                else:
                    e_g = _triton_extract_exp_from_abs_bits(max_ab)
                    need_g = (e_g > 40) | (e_g < -40)
                    eff_e = tl.where(need_g, e_g, 0)
                    dot_s = tl.zeros([], dtype=tl.float32)
                    for d0 in range(0, d_dim, BLOCK_D):
                        d_offs = d0 + tl.arange(0, BLOCK_D)
                        d_mask = d_offs < d_dim
                        g_u = tl.load(gu_ptr + g_line_base + d_offs * rb, mask=d_mask & (side == 0), other=0.0).to(tl.float32)
                        g_v = tl.load(gv_ptr + g_line_base + d_offs * rb, mask=d_mask & (side != 0), other=0.0).to(tl.float32)
                        gv = tl.where(side == 0, g_u, g_v)
                        ab = gv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                        gfin = tl.where(d_mask & (ab < 0x7F800000), gv, 0.0)
                        gs = tl.where(need_g, _triton_scale_f32_by_exp(gfin, -eff_e), gfin)
                        uv_v = tl.load(uv_base_ptr + uv_line_base + d_offs * rb, mask=d_mask, other=0.0).to(tl.float32)
                        dot_s += tl.sum(uv_v * gs, axis=0)

                    total_out_e = eff_e + e_ext
                    for d0 in range(0, d_dim, BLOCK_D):
                        d_offs = d0 + tl.arange(0, BLOCK_D)
                        d_mask = d_offs < d_dim
                        g_u = tl.load(gu_ptr + g_line_base + d_offs * rb, mask=d_mask & (side == 0), other=0.0).to(tl.float32)
                        g_v = tl.load(gv_ptr + g_line_base + d_offs * rb, mask=d_mask & (side != 0), other=0.0).to(tl.float32)
                        gv = tl.where(side == 0, g_u, g_v)
                        ab = gv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                        gfin = tl.where(d_mask & (ab < 0x7F800000), gv, 0.0)
                        gs = tl.where(need_g, _triton_scale_f32_by_exp(gfin, -eff_e), gfin)
                        uv_v = tl.load(uv_base_ptr + uv_line_base + d_offs * rb, mask=d_mask, other=0.0).to(tl.float32)
                        raw_s = inv1p_v * (gs - dot_s * uv_v)
                        raw_u = tl.where(total_out_e != 0, _triton_scale_f32_by_exp(raw_s, total_out_e), raw_s)
                        out_v = tl.minimum(tl.maximum(raw_u, -fmax_out), fmax_out)
                        tl.store(out_raw_ptr + uv_line_base + d_offs * rb, out_v, mask=d_mask)

    @triton.jit
    def _saddle_probe_project_side(
        gs_vec,
        hs_vec,
        uv_vec,
        c_g,
        c_h,
        inv1p_v,
        e_ext,
        fmax_out,
        d_mask,
    ):
        u_zero = tl.zeros([], dtype=tl.uint32)
        gv = c_g * gs_vec + c_h * hs_vec
        ab = gv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
        is_fin = d_mask & (ab < 0x7F800000)
        max_ab = tl.max(tl.where(is_fin, ab, u_zero), axis=0)
        e_g = _triton_extract_exp_from_abs_bits(max_ab)
        need_g = (e_g > 40) | (e_g < -40)
        eff_e = tl.where(need_g, e_g, 0)
        gfin = tl.where(is_fin, gv, 0.0)
        g_sc = tl.where(need_g, _triton_scale_f32_by_exp(gfin, -eff_e), gfin)
        dot_s = tl.sum(uv_vec * g_sc, axis=0)
        raw_s = inv1p_v * (g_sc - dot_s * uv_vec)
        total_out_e = eff_e + e_ext
        raw_u = tl.where(total_out_e != 0, _triton_scale_f32_by_exp(raw_s, total_out_e), raw_s)
        clamped = tl.minimum(tl.maximum(raw_u, -fmax_out), fmax_out)
        return tl.where(d_mask & (max_ab != u_zero), clamped, 0.0)

    @triton.jit
    def _saddle_probe_uv_bwd_triton_kernel(
        h_ptr,
        g_ptr,
        dots_ptr,
        dt_ptr,
        uv_base_ptr,
        inv_1p_ptr,
        e_tot_ptr,
        iz_tot_ptr,
        out_raw_ptr,
        n_rows,
        d_dim,
        rb,
        dt_const,
        fmax_out,
        DT_MODE: tl.constexpr,
        PRE_SCALED: tl.constexpr,
        HAS_INV1P: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        u_zero = tl.zeros([], dtype=tl.uint32)
        n_idx = tl.program_id(0)
        r_i = tl.program_id(1)
        two_rb = 2 * rb
        u_base_off = (n_idx * 2 + 0) * d_dim * rb + r_i
        v_base_off = (n_idx * 2 + 1) * d_dim * rb + r_i
        nd_off = n_idx * d_dim

        if PRE_SCALED:
            iz_n = tl.load(iz_tot_ptr + n_idx).to(tl.int32)
        else:
            iz_n = tl.zeros([], dtype=tl.int32)

        if DT_MODE == 0:
            dtn_raw = dt_const + tl.zeros([], dtype=tl.float32)
        elif DT_MODE == 1:
            dtn_raw = tl.load(dt_ptr + 0).to(tl.float32)
        else:
            dtn_raw = tl.load(dt_ptr + n_idx).to(tl.float32)
        ab_dt = dtn_raw.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
        dtn = tl.where(ab_dt < 0x7F800000, dtn_raw, 0.0)
        skip_row = (iz_n != 0) | (dtn == 0.0)

        if SINGLE_TILE:
            d_offs = tl.arange(0, BLOCK_D)
            d_mask = d_offs < d_dim
            if skip_row:
                tl.store(out_raw_ptr + u_base_off + d_offs * rb, 0.0, mask=d_mask)
                tl.store(out_raw_ptr + v_base_off + d_offs * rb, 0.0, mask=d_mask)
            else:
                h_in = tl.load(h_ptr + nd_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                g_in = tl.load(g_ptr + nd_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                u_in = _triton_load_finite_f32(uv_base_ptr + u_base_off + d_offs * rb, d_mask)
                v_in = _triton_load_finite_f32(uv_base_ptr + v_base_off + d_offs * rb, d_mask)

                if HAS_INV1P:
                    u_vec = u_in
                    v_vec = v_in
                    inv1p_u = tl.load(inv_1p_ptr + n_idx * two_rb + r_i).to(tl.float32)
                    inv1p_v = tl.load(inv_1p_ptr + n_idx * two_rb + rb + r_i).to(tl.float32)
                    e_inv_u = tl.zeros([], dtype=tl.int32)
                    e_inv_v = tl.zeros([], dtype=tl.int32)
                else:
                    ab_u = u_in.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                    ab_v = v_in.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                    max_u = tl.max(tl.where(d_mask, ab_u, u_zero), axis=0)
                    max_v = tl.max(tl.where(d_mask, ab_v, u_zero), axis=0)
                    eu_w = _triton_extract_exp_from_abs_bits(max_u)
                    ev_w = _triton_extract_exp_from_abs_bits(max_v)
                    dn_u = (max_u != u_zero) & (eu_w > 0)
                    dn_v = (max_v != u_zero) & (ev_w > 0)
                    ew_u_pos = tl.where(dn_u, eu_w, 0)
                    ew_v_pos = tl.where(dn_v, ev_w, 0)
                    wu_s = tl.where(dn_u, _triton_scale_f32_by_exp(u_in, -ew_u_pos), u_in)
                    wv_s = tl.where(dn_v, _triton_scale_f32_by_exp(v_in, -ew_v_pos), v_in)
                    one_u = tl.where(dn_u, _triton_scale_f32_by_exp(1.0, -ew_u_pos), 1.0)
                    one_v = tl.where(dn_v, _triton_scale_f32_by_exp(1.0, -ew_v_pos), 1.0)
                    inv1p_u = tl.rsqrt(one_u * one_u + tl.sum(wu_s * wu_s, axis=0))
                    inv1p_v = tl.rsqrt(one_v * one_v + tl.sum(wv_s * wv_s, axis=0))
                    u_vec = wu_s * inv1p_u
                    v_vec = wv_s * inv1p_v
                    e_inv_u = -ew_u_pos
                    e_inv_v = -ew_v_pos

                if PRE_SCALED:
                    d_off = n_idx * 2 * two_rb
                    ut_h = tl.load(dots_ptr + d_off + r_i).to(tl.float32)
                    vt_h = tl.load(dots_ptr + d_off + rb + r_i).to(tl.float32)
                    ut_g = tl.load(dots_ptr + d_off + two_rb + r_i).to(tl.float32)
                    vt_g = tl.load(dots_ptr + d_off + two_rb + rb + r_i).to(tl.float32)
                    e_ext = tl.load(e_tot_ptr + n_idx).to(tl.int32)
                    out_u = _saddle_probe_project_side(
                        g_in, h_in, u_vec, -dtn * vt_h, dtn * vt_g, inv1p_u, e_ext + e_inv_u, fmax_out, d_mask
                    )
                    out_v = _saddle_probe_project_side(
                        g_in, h_in, v_vec, dtn * ut_h, -dtn * ut_g, inv1p_v, e_ext + e_inv_v, fmax_out, d_mask
                    )
                    tl.store(out_raw_ptr + u_base_off + d_offs * rb, out_u, mask=d_mask)
                    tl.store(out_raw_ptr + v_base_off + d_offs * rb, out_v, mask=d_mask)
                else:
                    ab_h = h_in.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                    ab_g = g_in.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                    hf_v = tl.where(d_mask & (ab_h < 0x7F800000), h_in, 0.0)
                    gf_v = tl.where(d_mask & (ab_g < 0x7F800000), g_in, 0.0)
                    max_h = tl.max(tl.where(d_mask & (ab_h < 0x7F800000), ab_h, u_zero), axis=0)
                    max_g = tl.max(tl.where(d_mask & (ab_g < 0x7F800000), ab_g, u_zero), axis=0)
                    if (max_h == u_zero) | (max_g == u_zero):
                        tl.store(out_raw_ptr + u_base_off + d_offs * rb, 0.0, mask=d_mask)
                        tl.store(out_raw_ptr + v_base_off + d_offs * rb, 0.0, mask=d_mask)
                    else:
                        amax_h = max_h.to(tl.float32, bitcast=True)
                        amax_g = max_g.to(tl.float32, bitcast=True)
                        e_h = _triton_extract_exp_from_abs_bits(max_h)
                        e_g = _triton_extract_exp_from_abs_bits(max_g)
                        need_h = (amax_h > 1.0e12) | ((amax_h > 0.0) & (amax_h < 1.0e-12))
                        need_g = (amax_g > 1.0e12) | ((amax_g > 0.0) & (amax_g < 1.0e-12))
                        eh_eff = tl.where(need_h, e_h, 0)
                        eg_eff = tl.where(need_g, e_g, 0)
                        hs_vec = tl.where(need_h, _triton_scale_f32_by_exp(hf_v, -eh_eff), hf_v)
                        gs_vec = tl.where(need_g, _triton_scale_f32_by_exp(gf_v, -eg_eff), gf_v)
                        ut_h = tl.sum(hs_vec * u_vec, axis=0)
                        vt_h = tl.sum(hs_vec * v_vec, axis=0)
                        ut_g = tl.sum(gs_vec * u_vec, axis=0)
                        vt_g = tl.sum(gs_vec * v_vec, axis=0)
                        e_ext = eh_eff + eg_eff
                        out_u = _saddle_probe_project_side(
                            gs_vec, hs_vec, u_vec, -dtn * vt_h, dtn * vt_g, inv1p_u, e_ext + e_inv_u, fmax_out, d_mask
                        )
                        out_v = _saddle_probe_project_side(
                            gs_vec, hs_vec, v_vec, dtn * ut_h, -dtn * ut_g, inv1p_v, e_ext + e_inv_v, fmax_out, d_mask
                        )
                        tl.store(out_raw_ptr + u_base_off + d_offs * rb, out_u, mask=d_mask)
                        tl.store(out_raw_ptr + v_base_off + d_offs * rb, out_v, mask=d_mask)
        else:
            if skip_row:
                for d0 in range(0, d_dim, BLOCK_D):
                    d_offs = d0 + tl.arange(0, BLOCK_D)
                    d_mask = d_offs < d_dim
                    tl.store(out_raw_ptr + u_base_off + d_offs * rb, 0.0, mask=d_mask)
                    tl.store(out_raw_ptr + v_base_off + d_offs * rb, 0.0, mask=d_mask)
            else:
                if HAS_INV1P:
                    dn_u = tl.zeros([], dtype=tl.int32) != 0
                    dn_v = tl.zeros([], dtype=tl.int32) != 0
                    ew_u_pos = tl.zeros([], dtype=tl.int32)
                    ew_v_pos = tl.zeros([], dtype=tl.int32)
                    inv1p_u = tl.load(inv_1p_ptr + n_idx * two_rb + r_i).to(tl.float32)
                    inv1p_v = tl.load(inv_1p_ptr + n_idx * two_rb + rb + r_i).to(tl.float32)
                    e_inv_u = tl.zeros([], dtype=tl.int32)
                    e_inv_v = tl.zeros([], dtype=tl.int32)
                else:
                    max_u = u_zero
                    max_v = u_zero
                    for d0 in range(0, d_dim, BLOCK_D):
                        d_offs = d0 + tl.arange(0, BLOCK_D)
                        d_mask = d_offs < d_dim
                        u_in = _triton_load_finite_f32(uv_base_ptr + u_base_off + d_offs * rb, d_mask)
                        v_in = _triton_load_finite_f32(uv_base_ptr + v_base_off + d_offs * rb, d_mask)
                        ab_u = u_in.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                        ab_v = v_in.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                        max_u = tl.maximum(max_u, tl.max(tl.where(d_mask, ab_u, u_zero), axis=0))
                        max_v = tl.maximum(max_v, tl.max(tl.where(d_mask, ab_v, u_zero), axis=0))
                    eu_w = _triton_extract_exp_from_abs_bits(max_u)
                    ev_w = _triton_extract_exp_from_abs_bits(max_v)
                    dn_u = (max_u != u_zero) & (eu_w > 0)
                    dn_v = (max_v != u_zero) & (ev_w > 0)
                    ew_u_pos = tl.where(dn_u, eu_w, 0)
                    ew_v_pos = tl.where(dn_v, ev_w, 0)
                    sum_wu2 = tl.zeros([], dtype=tl.float32)
                    sum_wv2 = tl.zeros([], dtype=tl.float32)
                    for d0 in range(0, d_dim, BLOCK_D):
                        d_offs = d0 + tl.arange(0, BLOCK_D)
                        d_mask = d_offs < d_dim
                        u_in = _triton_load_finite_f32(uv_base_ptr + u_base_off + d_offs * rb, d_mask)
                        v_in = _triton_load_finite_f32(uv_base_ptr + v_base_off + d_offs * rb, d_mask)
                        wu_s = tl.where(dn_u, _triton_scale_f32_by_exp(u_in, -ew_u_pos), u_in)
                        wv_s = tl.where(dn_v, _triton_scale_f32_by_exp(v_in, -ew_v_pos), v_in)
                        sum_wu2 += tl.sum(wu_s * wu_s, axis=0)
                        sum_wv2 += tl.sum(wv_s * wv_s, axis=0)
                    one_u = tl.where(dn_u, _triton_scale_f32_by_exp(1.0, -ew_u_pos), 1.0)
                    one_v = tl.where(dn_v, _triton_scale_f32_by_exp(1.0, -ew_v_pos), 1.0)
                    inv1p_u = tl.rsqrt(one_u * one_u + sum_wu2)
                    inv1p_v = tl.rsqrt(one_v * one_v + sum_wv2)
                    e_inv_u = -ew_u_pos
                    e_inv_v = -ew_v_pos

                if PRE_SCALED:
                    hg_zero = tl.zeros([], dtype=tl.int32) != 0
                    need_h = tl.zeros([], dtype=tl.int32) != 0
                    need_g = tl.zeros([], dtype=tl.int32) != 0
                    eh_eff = tl.zeros([], dtype=tl.int32)
                    eg_eff = tl.zeros([], dtype=tl.int32)
                    d_off = n_idx * 2 * two_rb
                    ut_h = tl.load(dots_ptr + d_off + r_i).to(tl.float32)
                    vt_h = tl.load(dots_ptr + d_off + rb + r_i).to(tl.float32)
                    ut_g = tl.load(dots_ptr + d_off + two_rb + r_i).to(tl.float32)
                    vt_g = tl.load(dots_ptr + d_off + two_rb + rb + r_i).to(tl.float32)
                    e_ext = tl.load(e_tot_ptr + n_idx).to(tl.int32)
                else:
                    max_h = u_zero
                    max_g = u_zero
                    for d0 in range(0, d_dim, BLOCK_D):
                        d_offs = d0 + tl.arange(0, BLOCK_D)
                        d_mask = d_offs < d_dim
                        hi = tl.load(h_ptr + nd_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        gi = tl.load(g_ptr + nd_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        abh = hi.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                        abg = gi.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                        max_h = tl.maximum(max_h, tl.max(tl.where(d_mask & (abh < 0x7F800000), abh, u_zero), axis=0))
                        max_g = tl.maximum(max_g, tl.max(tl.where(d_mask & (abg < 0x7F800000), abg, u_zero), axis=0))
                    hg_zero = (max_h == u_zero) | (max_g == u_zero)
                    amax_h = max_h.to(tl.float32, bitcast=True)
                    amax_g = max_g.to(tl.float32, bitcast=True)
                    e_h = _triton_extract_exp_from_abs_bits(max_h)
                    e_g = _triton_extract_exp_from_abs_bits(max_g)
                    need_h = (~hg_zero) & ((amax_h > 1.0e12) | ((amax_h > 0.0) & (amax_h < 1.0e-12)))
                    need_g = (~hg_zero) & ((amax_g > 1.0e12) | ((amax_g > 0.0) & (amax_g < 1.0e-12)))
                    eh_eff = tl.where(need_h, e_h, 0)
                    eg_eff = tl.where(need_g, e_g, 0)
                    ut_h = tl.zeros([], dtype=tl.float32)
                    vt_h = tl.zeros([], dtype=tl.float32)
                    ut_g = tl.zeros([], dtype=tl.float32)
                    vt_g = tl.zeros([], dtype=tl.float32)
                    if ~hg_zero:
                        for d0 in range(0, d_dim, BLOCK_D):
                            d_offs = d0 + tl.arange(0, BLOCK_D)
                            d_mask = d_offs < d_dim
                            hf_v = _triton_load_finite_f32(h_ptr + nd_off + d_offs, d_mask)
                            gf_v = _triton_load_finite_f32(g_ptr + nd_off + d_offs, d_mask)
                            hs_v = tl.where(need_h, _triton_scale_f32_by_exp(hf_v, -eh_eff), hf_v)
                            gs_v = tl.where(need_g, _triton_scale_f32_by_exp(gf_v, -eg_eff), gf_v)
                            u_in = _triton_load_finite_f32(uv_base_ptr + u_base_off + d_offs * rb, d_mask)
                            v_in = _triton_load_finite_f32(uv_base_ptr + v_base_off + d_offs * rb, d_mask)
                            if HAS_INV1P:
                                uv_u = u_in
                                uv_v = v_in
                            else:
                                uv_u = tl.where(dn_u, _triton_scale_f32_by_exp(u_in, -ew_u_pos), u_in) * inv1p_u
                                uv_v = tl.where(dn_v, _triton_scale_f32_by_exp(v_in, -ew_v_pos), v_in) * inv1p_v
                            ut_h += tl.sum(hs_v * uv_u, axis=0)
                            vt_h += tl.sum(hs_v * uv_v, axis=0)
                            ut_g += tl.sum(gs_v * uv_u, axis=0)
                            vt_g += tl.sum(gs_v * uv_v, axis=0)
                    e_ext = eh_eff + eg_eff

                if hg_zero:
                    for d0 in range(0, d_dim, BLOCK_D):
                        d_offs = d0 + tl.arange(0, BLOCK_D)
                        d_mask = d_offs < d_dim
                        tl.store(out_raw_ptr + u_base_off + d_offs * rb, 0.0, mask=d_mask)
                        tl.store(out_raw_ptr + v_base_off + d_offs * rb, 0.0, mask=d_mask)
                else:
                    cg_u = -dtn * vt_h
                    ch_u = dtn * vt_g
                    cg_v = dtn * ut_h
                    ch_v = -dtn * ut_g

                    max_gu = u_zero
                    max_gv = u_zero
                    for d0 in range(0, d_dim, BLOCK_D):
                        d_offs = d0 + tl.arange(0, BLOCK_D)
                        d_mask = d_offs < d_dim
                        if PRE_SCALED:
                            hs_v = tl.load(h_ptr + nd_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                            gs_v = tl.load(g_ptr + nd_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        else:
                            hf_v = _triton_load_finite_f32(h_ptr + nd_off + d_offs, d_mask)
                            gf_v = _triton_load_finite_f32(g_ptr + nd_off + d_offs, d_mask)
                            hs_v = tl.where(need_h, _triton_scale_f32_by_exp(hf_v, -eh_eff), hf_v)
                            gs_v = tl.where(need_g, _triton_scale_f32_by_exp(gf_v, -eg_eff), gf_v)
                        gu_v = cg_u * gs_v + ch_u * hs_v
                        gv_v = cg_v * gs_v + ch_v * hs_v
                        abu = gu_v.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                        abv = gv_v.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                        max_gu = tl.maximum(max_gu, tl.max(tl.where(d_mask & (abu < 0x7F800000), abu, u_zero), axis=0))
                        max_gv = tl.maximum(max_gv, tl.max(tl.where(d_mask & (abv < 0x7F800000), abv, u_zero), axis=0))

                    egu = _triton_extract_exp_from_abs_bits(max_gu)
                    egv = _triton_extract_exp_from_abs_bits(max_gv)
                    need_gu = (egu > 40) | (egu < -40)
                    need_gv = (egv > 40) | (egv < -40)
                    eff_eu = tl.where(need_gu, egu, 0)
                    eff_ev = tl.where(need_gv, egv, 0)

                    dot_su = tl.zeros([], dtype=tl.float32)
                    dot_sv = tl.zeros([], dtype=tl.float32)
                    for d0 in range(0, d_dim, BLOCK_D):
                        d_offs = d0 + tl.arange(0, BLOCK_D)
                        d_mask = d_offs < d_dim
                        if PRE_SCALED:
                            hs_v = tl.load(h_ptr + nd_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                            gs_v = tl.load(g_ptr + nd_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        else:
                            hf_v = _triton_load_finite_f32(h_ptr + nd_off + d_offs, d_mask)
                            gf_v = _triton_load_finite_f32(g_ptr + nd_off + d_offs, d_mask)
                            hs_v = tl.where(need_h, _triton_scale_f32_by_exp(hf_v, -eh_eff), hf_v)
                            gs_v = tl.where(need_g, _triton_scale_f32_by_exp(gf_v, -eg_eff), gf_v)
                        gu_v = cg_u * gs_v + ch_u * hs_v
                        gv_v = cg_v * gs_v + ch_v * hs_v
                        abu = gu_v.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                        abv = gv_v.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                        gu_f = tl.where(d_mask & (abu < 0x7F800000), gu_v, 0.0)
                        gv_f = tl.where(d_mask & (abv < 0x7F800000), gv_v, 0.0)
                        gu_s = tl.where(need_gu, _triton_scale_f32_by_exp(gu_f, -eff_eu), gu_f)
                        gv_s = tl.where(need_gv, _triton_scale_f32_by_exp(gv_f, -eff_ev), gv_f)
                        u_in = _triton_load_finite_f32(uv_base_ptr + u_base_off + d_offs * rb, d_mask)
                        v_in = _triton_load_finite_f32(uv_base_ptr + v_base_off + d_offs * rb, d_mask)
                        if HAS_INV1P:
                            uv_u = u_in
                            uv_v = v_in
                        else:
                            uv_u = tl.where(dn_u, _triton_scale_f32_by_exp(u_in, -ew_u_pos), u_in) * inv1p_u
                            uv_v = tl.where(dn_v, _triton_scale_f32_by_exp(v_in, -ew_v_pos), v_in) * inv1p_v
                        dot_su += tl.sum(uv_u * gu_s, axis=0)
                        dot_sv += tl.sum(uv_v * gv_s, axis=0)

                    tot_eu = eff_eu + e_ext + e_inv_u
                    tot_ev = eff_ev + e_ext + e_inv_v
                    for d0 in range(0, d_dim, BLOCK_D):
                        d_offs = d0 + tl.arange(0, BLOCK_D)
                        d_mask = d_offs < d_dim
                        if PRE_SCALED:
                            hs_v = tl.load(h_ptr + nd_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                            gs_v = tl.load(g_ptr + nd_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        else:
                            hf_v = _triton_load_finite_f32(h_ptr + nd_off + d_offs, d_mask)
                            gf_v = _triton_load_finite_f32(g_ptr + nd_off + d_offs, d_mask)
                            hs_v = tl.where(need_h, _triton_scale_f32_by_exp(hf_v, -eh_eff), hf_v)
                            gs_v = tl.where(need_g, _triton_scale_f32_by_exp(gf_v, -eg_eff), gf_v)
                        gu_v = cg_u * gs_v + ch_u * hs_v
                        gv_v = cg_v * gs_v + ch_v * hs_v
                        abu = gu_v.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                        abv = gv_v.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                        gu_f = tl.where(d_mask & (abu < 0x7F800000), gu_v, 0.0)
                        gv_f = tl.where(d_mask & (abv < 0x7F800000), gv_v, 0.0)
                        gu_s = tl.where(need_gu, _triton_scale_f32_by_exp(gu_f, -eff_eu), gu_f)
                        gv_s = tl.where(need_gv, _triton_scale_f32_by_exp(gv_f, -eff_ev), gv_f)
                        u_in = _triton_load_finite_f32(uv_base_ptr + u_base_off + d_offs * rb, d_mask)
                        v_in = _triton_load_finite_f32(uv_base_ptr + v_base_off + d_offs * rb, d_mask)
                        if HAS_INV1P:
                            uv_u = u_in
                            uv_v = v_in
                        else:
                            uv_u = tl.where(dn_u, _triton_scale_f32_by_exp(u_in, -ew_u_pos), u_in) * inv1p_u
                            uv_v = tl.where(dn_v, _triton_scale_f32_by_exp(v_in, -ew_v_pos), v_in) * inv1p_v

                        raw_su = inv1p_u * (gu_s - dot_su * uv_u)
                        raw_sv = inv1p_v * (gv_s - dot_sv * uv_v)
                        ru = tl.where(tot_eu != 0, _triton_scale_f32_by_exp(raw_su, tot_eu), raw_su)
                        rv = tl.where(tot_ev != 0, _triton_scale_f32_by_exp(raw_sv, tot_ev), raw_sv)
                        ou = tl.where(max_gu == u_zero, 0.0, tl.minimum(tl.maximum(ru, -fmax_out), fmax_out))
                        ov = tl.where(max_gv == u_zero, 0.0, tl.minimum(tl.maximum(rv, -fmax_out), fmax_out))
                        tl.store(out_raw_ptr + u_base_off + d_offs * rb, ou, mask=d_mask)
                        tl.store(out_raw_ptr + v_base_off + d_offs * rb, ov, mask=d_mask)

    # -----------------------------------------------------------------------
    # 6. `P1.1a` Zero-Sync Cyclic Jacobi Symmetric Eigensolver (`1 <= k <= 64`)
    # -----------------------------------------------------------------------

    @triton.jit
    def _jacobi_eigh_sym_k64_triton_kernel(
        gram_ptr,
        evals_ptr,
        evecs_ptr,
        k_dim,
        n_sweeps,
        K_PAD: tl.constexpr,
    ):
        u_zero = tl.zeros([], dtype=tl.uint32)
        b_id = tl.program_id(0)
        offs = tl.arange(0, K_PAD)
        r_idx = offs[:, None]
        c_idx = offs[None, :]
        in_mask = (r_idx < k_dim) & (c_idx < k_dim)
        g_base = gram_ptr + b_id * k_dim * k_dim

        v_rc = tl.load(g_base + r_idx * k_dim + c_idx, mask=in_mask, other=0.0).to(tl.float32)
        v_cr = tl.load(g_base + c_idx * k_dim + r_idx, mask=in_mask, other=0.0).to(tl.float32)
        abr = v_rc.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
        abc = v_cr.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
        fr = tl.where(in_mask & (abr < 0x7F800000), v_rc, 0.0)
        fc = tl.where(in_mask & (abc < 0x7F800000), v_cr, 0.0)
        sym_in = 0.5 * (fr + fc)
        abs_sym = sym_in.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
        max_ab = tl.max(tl.max(tl.where(in_mask & (abs_sym < 0x7F800000), abs_sym, u_zero), axis=1), axis=0)
        e_a = _triton_extract_exp_from_abs_bits(max_ab)

        a_mat = tl.where(in_mask & (max_ab != u_zero), _triton_scale_f32_by_exp(sym_in, -e_a), 0.0)
        v_mat = tl.where(r_idx == c_idx, 1.0, 0.0)

        k_even = k_dim + (k_dim & 1)
        m_rounds = tl.maximum(k_even - 1, 0)

        if (k_dim > 1) & (max_ab != u_zero):
            for _ in range(n_sweeps):
                for rd in range(m_rounds):
                    partner_mid = (2 * rd + m_rounds - offs) % m_rounds
                    partner = tl.where(
                        offs >= k_even,
                        offs,
                        tl.where(offs == m_rounds, rd, tl.where(offs == rd, m_rounds, partner_mid)),
                    )
                    diag = tl.sum(tl.where(r_idx == c_idx, a_mat, 0.0), axis=1)
                    a_ii = diag
                    a_uu = tl.sum(tl.where(c_idx == partner[:, None], diag[None, :], 0.0), axis=1)
                    a_iu = tl.sum(tl.where(c_idx == partner[:, None], a_mat, 0.0), axis=1)

                    is_first = offs < partner
                    p_i = tl.minimum(offs, partner)
                    q_i = tl.maximum(offs, partner)
                    app = tl.where(is_first, a_ii, a_uu)
                    aqq = tl.where(is_first, a_uu, a_ii)
                    apq = a_iu

                    active = (p_i < k_dim) & (q_i < k_dim) & (p_i < q_i) & (tl.abs(apq) > 1.0e-12)
                    safe_apq = tl.where(active, apq, 1.0)
                    tau = (aqq - app) / (2.0 * safe_apq)
                    sgn_tau = tl.where(tau >= 0.0, 1.0, -1.0)
                    t_val = tl.where(active, sgn_tau / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau)), 0.0)
                    c_val = tl.rsqrt(1.0 + t_val * t_val)
                    s_val = t_val * c_val

                    off_diag_s = tl.where(c_idx > partner[None, :], s_val[None, :], -s_val[None, :])
                    g_rot = tl.where(
                        r_idx == c_idx,
                        c_val[None, :],
                        tl.where(r_idx == partner[None, :], off_diag_s, 0.0),
                    )
                    ag = tl.dot(a_mat, g_rot, input_precision="ieee")
                    a_next = tl.dot(tl.trans(g_rot), ag, input_precision="ieee")
                    a_mat = 0.5 * (a_next + tl.trans(a_next))
                    v_mat = tl.dot(v_mat, g_rot, input_precision="ieee")

        diag_final = tl.sum(tl.where(r_idx == c_idx, a_mat, 0.0), axis=1)
        evals_out = tl.where(max_ab == u_zero, 0.0, _triton_scale_f32_by_exp(diag_final, e_a))
        tl.store(evals_ptr + b_id * k_dim + offs, evals_out, mask=offs < k_dim)
        tl.store(evecs_ptr + b_id * k_dim * k_dim + r_idx * k_dim + c_idx, v_mat, mask=in_mask)

    # -----------------------------------------------------------------------
    # 7. `P1.1b` Zero-Sync 3-Pass MGS QR (`1 <= cols <= 64`, `rows >= cols`)
    # -----------------------------------------------------------------------

    @triton.jit
    def _qr_mgs_ortho_single_tile(q_base, qj_in, r_offs, r_mask, cols, j_col, pass0_thresh):
        init_nrm = tl.sqrt(tl.sum(qj_in * qj_in, axis=0))
        ok_b = init_nrm > 1.0e-12
        ok_i = tl.where(ok_b, 1, 0)
        qj = tl.where(ok_b & r_mask, qj_in / tl.where(ok_b, init_nrm, 1.0), 0.0)
        if (ok_i != 0) & (j_col > 0):
            for pass_i in range(3):
                if ok_i != 0:
                    for i_col in range(j_col):
                        qi = tl.load(q_base + r_offs * cols + i_col, mask=r_mask, other=0.0).to(tl.float32)
                        dot_ij = tl.sum(qj * qi, axis=0)
                        qj = tl.where(r_mask, qj - dot_ij * qi, 0.0)
                    nrm = tl.sqrt(tl.sum(qj * qj, axis=0))
                    thr = tl.where(pass_i == 0, pass0_thresh, 1.0e-3)
                    pass_ok = nrm > thr
                    ok_i = tl.where(pass_ok, 1, 0)
                    qj = tl.where(pass_ok & r_mask, qj / tl.where(pass_ok, nrm, 1.0), 0.0)
        return qj, ok_i

    @triton.jit
    def _qr_mgs_ortho_multi_tile(q_base, rows, cols, j_col, pass0_thresh, BLOCK_R: tl.constexpr):
        sum_sq0 = tl.zeros([], dtype=tl.float32)
        for r0 in range(0, rows, BLOCK_R):
            ro = r0 + tl.arange(0, BLOCK_R)
            rm = ro < rows
            qv = tl.load(q_base + ro * cols + j_col, mask=rm, other=0.0).to(tl.float32)
            sum_sq0 += tl.sum(qv * qv, axis=0)
        init_nrm = tl.sqrt(sum_sq0)
        ok_i = tl.where(init_nrm > 1.0e-12, 1, 0)
        if ok_i != 0:
            inv_init = 1.0 / init_nrm
            for r0 in range(0, rows, BLOCK_R):
                ro = r0 + tl.arange(0, BLOCK_R)
                rm = ro < rows
                qv = tl.load(q_base + ro * cols + j_col, mask=rm, other=0.0).to(tl.float32)
                tl.store(q_base + ro * cols + j_col, qv * inv_init, mask=rm)
            tl.debug_barrier()
            if j_col > 0:
                for pass_i in range(3):
                    if ok_i != 0:
                        for i_col in range(j_col):
                            dot_ij = tl.zeros([], dtype=tl.float32)
                            for r0 in range(0, rows, BLOCK_R):
                                ro = r0 + tl.arange(0, BLOCK_R)
                                rm = ro < rows
                                qj_t = tl.load(q_base + ro * cols + j_col, mask=rm, other=0.0).to(tl.float32)
                                qi_t = tl.load(q_base + ro * cols + i_col, mask=rm, other=0.0).to(tl.float32)
                                dot_ij += tl.sum(qj_t * qi_t, axis=0)
                            for r0 in range(0, rows, BLOCK_R):
                                ro = r0 + tl.arange(0, BLOCK_R)
                                rm = ro < rows
                                qj_t = tl.load(q_base + ro * cols + j_col, mask=rm, other=0.0).to(tl.float32)
                                qi_t = tl.load(q_base + ro * cols + i_col, mask=rm, other=0.0).to(tl.float32)
                                tl.store(q_base + ro * cols + j_col, qj_t - dot_ij * qi_t, mask=rm)
                            tl.debug_barrier()

                        sum_sq = tl.zeros([], dtype=tl.float32)
                        for r0 in range(0, rows, BLOCK_R):
                            ro = r0 + tl.arange(0, BLOCK_R)
                            rm = ro < rows
                            qv = tl.load(q_base + ro * cols + j_col, mask=rm, other=0.0).to(tl.float32)
                            sum_sq += tl.sum(qv * qv, axis=0)
                        nrm = tl.sqrt(sum_sq)
                        thr = tl.where(pass_i == 0, pass0_thresh, 1.0e-3)
                        if nrm > thr:
                            inv_nrm = 1.0 / nrm
                            for r0 in range(0, rows, BLOCK_R):
                                ro = r0 + tl.arange(0, BLOCK_R)
                                rm = ro < rows
                                qv = tl.load(q_base + ro * cols + j_col, mask=rm, other=0.0).to(tl.float32)
                                tl.store(q_base + ro * cols + j_col, qv * inv_nrm, mask=rm)
                            tl.debug_barrier()
                        else:
                            ok_i = tl.zeros([], dtype=tl.int32)
        return ok_i

    @triton.jit
    def _qr_mgs2_k64_triton_kernel(
        mat_ptr,
        fb_ptr,
        q_out_ptr,
        r_out_ptr,
        rows,
        cols,
        HAS_FB: tl.constexpr,
        WRITE_R: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        u_zero = tl.zeros([], dtype=tl.uint32)
        z_i32 = tl.zeros([], dtype=tl.int32)
        b_id = tl.program_id(0)
        mat_stride = rows * cols
        m_base = mat_ptr + b_id * mat_stride
        fb_base = fb_ptr + b_id * mat_stride
        q_base = q_out_ptr + b_id * mat_stride
        r_base = r_out_ptr + b_id * cols * cols
        dn = tl.maximum(2, rows + z_i32).to(tl.float32)
        two_pi = 6.283185307179586

        if SINGLE_TILE:
            r_offs = tl.arange(0, BLOCK_R)
            r_mask = r_offs < rows
            row_energy = tl.zeros([BLOCK_R], dtype=tl.float32)

            for j in range(cols):
                mv = tl.load(m_base + r_offs * cols + j, mask=r_mask, other=0.0).to(tl.float32)
                ab = mv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                m_fin = r_mask & (ab < 0x7F800000)
                max_ab = tl.max(tl.where(m_fin, ab, u_zero), axis=0)
                e_col = _triton_extract_exp_from_abs_bits(max_ab)
                m_sc = tl.where(m_fin & (max_ab != u_zero), _triton_scale_f32_by_exp(mv, -e_col), 0.0)

                qj, ok_i = _qr_mgs_ortho_single_tile(q_base, m_sc, r_offs, r_mask, cols, j, 1.0e-6)

                if HAS_FB:
                    if ok_i == 0:
                        for fb_try in range(cols):
                            if ok_i == 0:
                                fb_col = (j + fb_try) % cols
                                fv = tl.load(fb_base + r_offs * cols + fb_col, mask=r_mask, other=0.0).to(tl.float32)
                                abf = fv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                                f_fin = r_mask & (abf < 0x7F800000)
                                max_fb = tl.max(tl.where(f_fin, abf, u_zero), axis=0)
                                if max_fb != u_zero:
                                    e_fb = _triton_extract_exp_from_abs_bits(max_fb)
                                    f_sc = tl.where(f_fin, _triton_scale_f32_by_exp(fv, -e_fb), 0.0)
                                    qj, ok_i = _qr_mgs_ortho_single_tile(q_base, f_sc, r_offs, r_mask, cols, j, 1.0e-5)

                if ok_i == 0:
                    for attempt in range(4):
                        if ok_i == 0:
                            seed_eff = (199 + attempt * 37) + z_i32
                            mod_rows = tl.maximum(3, rows - 1 + z_i32)
                            m_chirp = ((seed_eff * 7 + 1) % mod_rows).to(tl.float32) + 0.3819660113 * (
                                ((seed_eff * 13 + 3) % 17 + 1).to(tl.float32)
                            )
                            j_f = (j + z_i32).to(tl.float32)
                            ph = ((j_f + 1.0) * 1.61803398875 + seed_eff.to(tl.float32) * 0.7548776662) * two_pi
                            fr = r_offs.to(tl.float32) + 0.5
                            ang = (two_pi / dn) * ((j_f + 0.5) * fr + m_chirp * (fr * fr) / dn)
                            chirp_v = tl.where(r_mask, tl.cos(ang + ph) + tl.sin(ang - ph), 0.0)
                            qj, ok_i = _qr_mgs_ortho_single_tile(q_base, chirp_v, r_offs, r_mask, cols, j, 1.0e-5)

                if (ok_i == 0) & (j < rows):
                    e_masked = tl.where(r_mask, row_energy, 1.0e30)
                    min_e = tl.min(e_masked, axis=0)
                    cand_r = tl.where(r_mask & (row_energy <= min_e + 1.0e-7), r_offs, rows)
                    best_r = tl.min(cand_r, axis=0)
                    best_r = tl.where(best_r < rows, best_r, 0)
                    e_vec = tl.where(r_offs == best_r, 1.0, 0.0)
                    qj, _ = _qr_mgs_ortho_single_tile(q_base, e_vec, r_offs, r_mask, cols, j, 1.0e-7)

                tl.store(q_base + r_offs * cols + j, qj, mask=r_mask)
                row_energy = tl.where(r_mask, row_energy + qj * qj, row_energy)
                tl.debug_barrier()

                if WRITE_R:
                    for i_col in range(cols):
                        if i_col <= j:
                            if max_ab == u_zero:
                                tl.store(r_base + i_col * cols + j, 0.0)
                            else:
                                qi = tl.load(q_base + r_offs * cols + i_col, mask=r_mask, other=0.0).to(tl.float32)
                                r_sc = tl.sum(qi * m_sc, axis=0)
                                r_val = _triton_scale_f32_by_exp(r_sc, e_col)
                                tl.store(r_base + i_col * cols + j, r_val)
                        else:
                            tl.store(r_base + i_col * cols + j, 0.0)
        else:
            for j in range(cols):
                max_ab = u_zero
                for r0 in range(0, rows, BLOCK_R):
                    ro = r0 + tl.arange(0, BLOCK_R)
                    rm = ro < rows
                    mv = tl.load(m_base + ro * cols + j, mask=rm, other=0.0).to(tl.float32)
                    ab = mv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                    max_ab = tl.maximum(max_ab, tl.max(tl.where(rm & (ab < 0x7F800000), ab, u_zero), axis=0))
                e_col = _triton_extract_exp_from_abs_bits(max_ab)
                for r0 in range(0, rows, BLOCK_R):
                    ro = r0 + tl.arange(0, BLOCK_R)
                    rm = ro < rows
                    mv = tl.load(m_base + ro * cols + j, mask=rm, other=0.0).to(tl.float32)
                    ab = mv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                    sc = tl.where(rm & (ab < 0x7F800000) & (max_ab != u_zero), _triton_scale_f32_by_exp(mv, -e_col), 0.0)
                    tl.store(q_base + ro * cols + j, sc, mask=rm)
                tl.debug_barrier()

                ok_i = _qr_mgs_ortho_multi_tile(q_base, rows, cols, j, 1.0e-6, BLOCK_R)

                if HAS_FB:
                    if ok_i == 0:
                        for fb_try in range(cols):
                            if ok_i == 0:
                                fb_col = (j + fb_try) % cols
                                max_fb = u_zero
                                for r0 in range(0, rows, BLOCK_R):
                                    ro = r0 + tl.arange(0, BLOCK_R)
                                    rm = ro < rows
                                    fv = tl.load(fb_base + ro * cols + fb_col, mask=rm, other=0.0).to(tl.float32)
                                    abf = fv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                                    max_fb = tl.maximum(
                                        max_fb, tl.max(tl.where(rm & (abf < 0x7F800000), abf, u_zero), axis=0)
                                    )
                                if max_fb != u_zero:
                                    e_fb = _triton_extract_exp_from_abs_bits(max_fb)
                                    for r0 in range(0, rows, BLOCK_R):
                                        ro = r0 + tl.arange(0, BLOCK_R)
                                        rm = ro < rows
                                        fv = tl.load(fb_base + ro * cols + fb_col, mask=rm, other=0.0).to(tl.float32)
                                        abf = fv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                                        f_sc = tl.where(rm & (abf < 0x7F800000), _triton_scale_f32_by_exp(fv, -e_fb), 0.0)
                                        tl.store(q_base + ro * cols + j, f_sc, mask=rm)
                                    tl.debug_barrier()
                                    ok_i = _qr_mgs_ortho_multi_tile(q_base, rows, cols, j, 1.0e-5, BLOCK_R)

                if ok_i == 0:
                    for attempt in range(4):
                        if ok_i == 0:
                            seed_eff = (199 + attempt * 37) + z_i32
                            mod_rows = tl.maximum(3, rows - 1 + z_i32)
                            m_chirp = ((seed_eff * 7 + 1) % mod_rows).to(tl.float32) + 0.3819660113 * (
                                ((seed_eff * 13 + 3) % 17 + 1).to(tl.float32)
                            )
                            j_f = (j + z_i32).to(tl.float32)
                            ph = ((j_f + 1.0) * 1.61803398875 + seed_eff.to(tl.float32) * 0.7548776662) * two_pi
                            for r0 in range(0, rows, BLOCK_R):
                                ro = r0 + tl.arange(0, BLOCK_R)
                                rm = ro < rows
                                fr = ro.to(tl.float32) + 0.5
                                ang = (two_pi / dn) * ((j_f + 0.5) * fr + m_chirp * (fr * fr) / dn)
                                tl.store(q_base + ro * cols + j, tl.cos(ang + ph) + tl.sin(ang - ph), mask=rm)
                            tl.debug_barrier()
                            ok_i = _qr_mgs_ortho_multi_tile(q_base, rows, cols, j, 1.0e-5, BLOCK_R)

                if (ok_i == 0) & (j < rows):
                    min_e = tl.full([], 1.0e30, dtype=tl.float32)
                    best_r = rows + z_i32
                    for r0 in range(0, rows, BLOCK_R):
                        ro = r0 + tl.arange(0, BLOCK_R)
                        rm = ro < rows
                        e_tile = tl.zeros([BLOCK_R], dtype=tl.float32)
                        for i_col in range(j):
                            qi_t = tl.load(q_base + ro * cols + i_col, mask=rm, other=0.0).to(tl.float32)
                            e_tile += qi_t * qi_t
                        e_m = tl.where(rm, e_tile, 1.0e30)
                        t_min = tl.min(e_m, axis=0)
                        strictly_better = t_min < min_e - 1.0e-7
                        tied_better = (~strictly_better) & (t_min <= min_e + 1.0e-7)
                        cand_strict = tl.min(tl.where(rm & (e_tile <= t_min + 1.0e-7), ro, rows), axis=0)
                        cand_tied = tl.min(tl.where(rm & (e_tile <= min_e + 1.0e-7), ro, rows), axis=0)
                        best_r = tl.where(
                            strictly_better,
                            cand_strict,
                            tl.where(tied_better, tl.minimum(best_r, cand_tied), best_r),
                        )
                        min_e = tl.where(strictly_better, t_min, min_e)
                    best_r = tl.where(best_r < rows, best_r, 0)
                    for r0 in range(0, rows, BLOCK_R):
                        ro = r0 + tl.arange(0, BLOCK_R)
                        rm = ro < rows
                        tl.store(q_base + ro * cols + j, tl.where(ro == best_r, 1.0, 0.0), mask=rm)
                    tl.debug_barrier()
                    _qr_mgs_ortho_multi_tile(q_base, rows, cols, j, 1.0e-7, BLOCK_R)

    # -----------------------------------------------------------------------
    # 8. `P1.1c` Zero-Sync One-Sided Hestenes-Jacobi SVD (`1 <= n <= 128`)
    # -----------------------------------------------------------------------

    @triton.jit
    def _one_sided_jacobi_svd_triton_kernel(
        r0_ptr,
        b_work_ptr,
        v_work_ptr,
        v_out_ptr,
        r_rows,
        n_cols,
        n_pad,
        n_sweeps,
        R_PAD: tl.constexpr,
        N_PAD_POW2: tl.constexpr,
        HALF_PAD: tl.constexpr,
        SINGLE_R_TILE: tl.constexpr,
    ):
        u_zero = tl.zeros([], dtype=tl.uint32)
        c_offs = tl.arange(0, N_PAD_POW2)
        c_in = c_offs < n_cols
        c_pad_m = c_offs < n_pad

        max_ab_b = u_zero
        for r0 in range(0, r_rows, R_PAD):
            r_offs = r0 + tl.arange(0, R_PAD)
            rm = (r_offs[:, None] < r_rows) & c_in[None, :]
            rv = tl.load(r0_ptr + r_offs[:, None] * n_cols + c_offs[None, :], mask=rm, other=0.0).to(tl.float32)
            ab = rv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
            t_max = tl.max(tl.max(tl.where(rm & (ab < 0x7F800000), ab, u_zero), axis=1), axis=0)
            max_ab_b = tl.maximum(max_ab_b, t_max)
        e_b = _triton_extract_exp_from_abs_bits(max_ab_b)

        for r0 in range(0, r_rows, R_PAD):
            r_offs = r0 + tl.arange(0, R_PAD)
            rm_in = (r_offs[:, None] < r_rows) & c_in[None, :]
            rm_out = (r_offs[:, None] < r_rows) & c_pad_m[None, :]
            rv = tl.load(r0_ptr + r_offs[:, None] * n_cols + c_offs[None, :], mask=rm_in, other=0.0).to(tl.float32)
            ab = rv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
            bs = tl.where(rm_in & (ab < 0x7F800000) & (max_ab_b != u_zero), _triton_scale_f32_by_exp(rv, -e_b), 0.0)
            tl.store(b_work_ptr + r_offs[:, None] * n_pad + c_offs[None, :], bs, mask=rm_out)

        v_r = tl.arange(0, N_PAD_POW2)[:, None]
        v_c = c_offs[None, :]
        vm_out = (v_r < n_pad) & (v_c < n_pad)
        tl.store(v_work_ptr + v_r * n_pad + v_c, tl.where(v_r == v_c, 1.0, 0.0), mask=vm_out)
        tl.debug_barrier()

        half_n = n_pad >> 1
        m_rounds = tl.maximum(n_pad - 1, 0)
        j_offs = tl.arange(0, HALF_PAD)
        j_valid = j_offs < half_n

        if (n_cols > 1) & (max_ab_b != u_zero):
            for _ in range(n_sweeps):
                for rd in range(m_rounds):
                    p_raw = tl.where(j_offs == 0, 0, 1 + ((j_offs - 1 + m_rounds - rd) % m_rounds))
                    q_raw = tl.where(
                        j_offs == 0,
                        1 + ((m_rounds - 1 - rd) % m_rounds),
                        1 + ((2 * m_rounds - j_offs - 1 - rd) % m_rounds),
                    )
                    p_j = tl.where(j_valid, tl.minimum(p_raw, q_raw), 0)
                    q_j = tl.where(j_valid, tl.maximum(p_raw, q_raw), 0)
                    pair_in_range = j_valid & (p_j < n_cols) & (q_j < n_cols) & (p_j < q_j)

                    if SINGLE_R_TILE:
                        ro = tl.arange(0, R_PAD)
                        rm_j = (ro[:, None] < r_rows) & pair_in_range[None, :]
                        bp = tl.load(b_work_ptr + ro[:, None] * n_pad + p_j[None, :], mask=rm_j, other=0.0).to(tl.float32)
                        bq = tl.load(b_work_ptr + ro[:, None] * n_pad + q_j[None, :], mask=rm_j, other=0.0).to(tl.float32)
                        abp = bp.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                        abq = bq.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                        p_max = tl.maximum(
                            tl.max(tl.where(rm_j & (abp < 0x7F800000), abp, u_zero), axis=0),
                            tl.max(tl.where(rm_j & (abq < 0x7F800000), abq, u_zero), axis=0),
                        )
                        e_p = _triton_extract_exp_from_abs_bits(p_max)
                        bp_s = tl.where(rm_j & (p_max != u_zero)[None, :], _triton_scale_f32_by_exp(bp, -e_p[None, :]), 0.0)
                        bq_s = tl.where(rm_j & (p_max != u_zero)[None, :], _triton_scale_f32_by_exp(bq, -e_p[None, :]), 0.0)
                        alpha = tl.sum(bp_s * bp_s, axis=0)
                        beta = tl.sum(bq_s * bq_s, axis=0)
                        gamma = tl.sum(bp_s * bq_s, axis=0)

                        rot_need = pair_in_range & (p_max != u_zero) & (
                            tl.abs(gamma) > 1.0e-7 * tl.maximum(tl.sqrt(alpha * beta), 1.0e-38)
                        )
                        safe_g = tl.where(rot_need, gamma, 1.0)
                        tau = (beta - alpha) / (2.0 * safe_g)
                        sgn_tau = tl.where(tau >= 0.0, 1.0, -1.0)
                        t_v = tl.where(rot_need, sgn_tau / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau)), 0.0)
                        c_v = tl.rsqrt(1.0 + t_v * t_v)
                        s_v = t_v * c_v

                        bp_new = c_v[None, :] * bp - s_v[None, :] * bq
                        bq_new = s_v[None, :] * bp + c_v[None, :] * bq
                        tl.store(b_work_ptr + ro[:, None] * n_pad + p_j[None, :], bp_new, mask=rm_j)
                        tl.store(b_work_ptr + ro[:, None] * n_pad + q_j[None, :], bq_new, mask=rm_j)
                    else:
                        p_max = tl.zeros([HALF_PAD], dtype=tl.uint32)
                        for r0 in range(0, r_rows, R_PAD):
                            ro = r0 + tl.arange(0, R_PAD)
                            rm_j = (ro[:, None] < r_rows) & pair_in_range[None, :]
                            bp = tl.load(b_work_ptr + ro[:, None] * n_pad + p_j[None, :], mask=rm_j, other=0.0).to(tl.float32)
                            bq = tl.load(b_work_ptr + ro[:, None] * n_pad + q_j[None, :], mask=rm_j, other=0.0).to(tl.float32)
                            abp = bp.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                            abq = bq.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                            p_max = tl.maximum(p_max, tl.max(tl.where(rm_j & (abp < 0x7F800000), abp, u_zero), axis=0))
                            p_max = tl.maximum(p_max, tl.max(tl.where(rm_j & (abq < 0x7F800000), abq, u_zero), axis=0))
                        e_p = _triton_extract_exp_from_abs_bits(p_max)
                        alpha = tl.zeros([HALF_PAD], dtype=tl.float32)
                        beta = tl.zeros([HALF_PAD], dtype=tl.float32)
                        gamma = tl.zeros([HALF_PAD], dtype=tl.float32)
                        for r0 in range(0, r_rows, R_PAD):
                            ro = r0 + tl.arange(0, R_PAD)
                            rm_j = (ro[:, None] < r_rows) & pair_in_range[None, :]
                            bp = tl.load(b_work_ptr + ro[:, None] * n_pad + p_j[None, :], mask=rm_j, other=0.0).to(tl.float32)
                            bq = tl.load(b_work_ptr + ro[:, None] * n_pad + q_j[None, :], mask=rm_j, other=0.0).to(tl.float32)
                            bp_s = tl.where(rm_j & (p_max != u_zero)[None, :], _triton_scale_f32_by_exp(bp, -e_p[None, :]), 0.0)
                            bq_s = tl.where(rm_j & (p_max != u_zero)[None, :], _triton_scale_f32_by_exp(bq, -e_p[None, :]), 0.0)
                            alpha += tl.sum(bp_s * bp_s, axis=0)
                            beta += tl.sum(bq_s * bq_s, axis=0)
                            gamma += tl.sum(bp_s * bq_s, axis=0)
                        rot_need = pair_in_range & (p_max != u_zero) & (
                            tl.abs(gamma) > 1.0e-7 * tl.maximum(tl.sqrt(alpha * beta), 1.0e-38)
                        )
                        safe_g = tl.where(rot_need, gamma, 1.0)
                        tau = (beta - alpha) / (2.0 * safe_g)
                        sgn_tau = tl.where(tau >= 0.0, 1.0, -1.0)
                        t_v = tl.where(rot_need, sgn_tau / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau)), 0.0)
                        c_v = tl.rsqrt(1.0 + t_v * t_v)
                        s_v = t_v * c_v
                        for r0 in range(0, r_rows, R_PAD):
                            ro = r0 + tl.arange(0, R_PAD)
                            rm_j = (ro[:, None] < r_rows) & pair_in_range[None, :]
                            bp = tl.load(b_work_ptr + ro[:, None] * n_pad + p_j[None, :], mask=rm_j, other=0.0).to(tl.float32)
                            bq = tl.load(b_work_ptr + ro[:, None] * n_pad + q_j[None, :], mask=rm_j, other=0.0).to(tl.float32)
                            tl.store(b_work_ptr + ro[:, None] * n_pad + p_j[None, :], c_v[None, :] * bp - s_v[None, :] * bq, mask=rm_j)
                            tl.store(b_work_ptr + ro[:, None] * n_pad + q_j[None, :], s_v[None, :] * bp + c_v[None, :] * bq, mask=rm_j)

                    vo = tl.arange(0, N_PAD_POW2)
                    vm_j = (vo[:, None] < n_cols) & pair_in_range[None, :]
                    vp = tl.load(v_work_ptr + vo[:, None] * n_pad + p_j[None, :], mask=vm_j, other=0.0).to(tl.float32)
                    vq = tl.load(v_work_ptr + vo[:, None] * n_pad + q_j[None, :], mask=vm_j, other=0.0).to(tl.float32)
                    tl.store(v_work_ptr + vo[:, None] * n_pad + p_j[None, :], c_v[None, :] * vp - s_v[None, :] * vq, mask=vm_j)
                    tl.store(v_work_ptr + vo[:, None] * n_pad + q_j[None, :], s_v[None, :] * vp + c_v[None, :] * vq, mask=vm_j)
                    tl.debug_barrier()

        vm_final = (v_r < n_cols) & (v_c < n_cols)
        vf = tl.load(v_work_ptr + v_r * n_pad + v_c, mask=vm_final, other=0.0).to(tl.float32)
        tl.store(v_out_ptr + v_r * n_cols + v_c, vf, mask=vm_final)

    # -----------------------------------------------------------------------
    # 9. `P1.1d` Zero-Sync Unit Lower-Triangular Inverse (`1 <= k <= 64`)
    # -----------------------------------------------------------------------

    @triton.jit
    def _unit_tril_inv_k64_triton_kernel(
        l_ptr,
        t_out_ptr,
        k_dim,
        K_PAD: tl.constexpr,
    ):
        b_id = tl.program_id(0)
        offs = tl.arange(0, K_PAD)
        r_idx = offs[:, None]
        c_idx = offs[None, :]
        in_mask = (r_idx < k_dim) & (c_idx < k_dim)
        strict_tril = in_mask & (r_idx > c_idx)

        l_strict = tl.load(l_ptr + b_id * k_dim * k_dim + r_idx * k_dim + c_idx, mask=strict_tril, other=0.0).to(
            tl.float32
        )
        t_mat = tl.where(r_idx == c_idx, 1.0, 0.0)

        for r in range(1, k_dim):
            l_row = tl.sum(tl.where(r_idx == r, l_strict, 0.0), axis=0)
            upd_row = -tl.sum(l_row[:, None] * t_mat, axis=0)
            new_row = tl.where(offs == r, 1.0, 0.0) + upd_row
            t_mat = tl.where(r_idx == r, new_row[None, :], t_mat)

        t_clean = tl.where(r_idx < c_idx, 0.0, t_mat)
        tl.store(t_out_ptr + b_id * k_dim * k_dim + r_idx * k_dim + c_idx, t_clean, mask=in_mask)

    # -----------------------------------------------------------------------
    # 10. `P1.2` + `P2.2` Fused Cayley Woodbury Step & Deriv (`1 <= r <= 16`)
    # -----------------------------------------------------------------------

    @triton.jit
    def _cayley_woodbury_triton_kernel(
        x_ptr,
        u_ptr,
        v_ptr,
        dt_ptr,
        mask_ptr,
        y_ptr,
        dy_ptr,
        d_dim,
        r_rank,
        dt_const,
        DT_MODE: tl.constexpr,
        MASK_MODE: tl.constexpr,
        UV_SHARED: tl.constexpr,
        COMPUTE_DERIV: tl.constexpr,
        SINGLE_D_TILE: tl.constexpr,
        BLOCK_D: tl.constexpr,
        M_DOT: tl.constexpr,
    ):
        u_zero = tl.zeros([], dtype=tl.uint32)
        n_idx = tl.program_id(0)
        row_d = n_idx * d_dim
        if UV_SHARED:
            row_dr = tl.zeros([], dtype=tl.int32)
        else:
            row_dr = n_idx * d_dim * r_rank
        m_dim = 2 * r_rank

        if DT_MODE == 0:
            dt_v = dt_const + tl.zeros([], dtype=tl.float32)
        elif DT_MODE == 1:
            dt_v = tl.load(dt_ptr + 0).to(tl.float32)
        else:
            dt_v = tl.load(dt_ptr + n_idx).to(tl.float32)

        if MASK_MODE == 0:
            mask_v = tl.full([], 1.0, dtype=tl.float32)
        elif MASK_MODE == 1:
            mask_v = tl.load(mask_ptr + 0).to(tl.float32)
        else:
            mask_v = tl.load(mask_ptr + n_idx).to(tl.float32)

        ab_dt = dt_v.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
        ab_mk = mask_v.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
        dt_clean = tl.where(ab_dt < 0x7F800000, dt_v, 0.0)
        mk_clean = tl.where(ab_mk < 0x7F800000, mask_v, 0.0)
        eff_dt = dt_clean * mk_clean

        is_skipped = tl.abs(eff_dt) == 0.0

        # Static-grid Zero-Sync early exit (`0` `torch.nonzero`, `100%` CUDA-Graph safe; `u, v` never read!)
        if is_skipped:
            for d0 in range(0, d_dim, BLOCK_D):
                d_offs = d0 + tl.arange(0, BLOCK_D)
                d_mask = d_offs < d_dim
                xv = tl.load(x_ptr + row_d + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                abx_s = xv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                tl.store(y_ptr + row_d + d_offs, tl.where(d_mask & (abx_s < 0x7F800000), xv, 0.0), mask=d_mask)
                if COMPUTE_DERIV:
                    tl.store(dy_ptr + row_d + d_offs, 0.0, mask=d_mask)
        else:
            alpha = 0.5 * eff_dt
            offs_m = tl.arange(0, M_DOT)
            rows_m = offs_m[:, None]
            cols_m = offs_m[None, :]
            is_u_col = offs_m < r_rank
            is_v_col = (offs_m >= r_rank) & (offs_m < m_dim)
            uv_col_valid = offs_m < m_dim
            uv_local_r = tl.where(is_u_col, offs_m, tl.where(is_v_col, offs_m - r_rank, 0))

            if SINGLE_D_TILE:
                d_offs = tl.arange(0, BLOCK_D)
                d_mask = d_offs < d_dim
                xv_raw = tl.load(x_ptr + row_d + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                abx = xv_raw.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                x_fin = d_mask & (abx < 0x7F800000)
                x_clean = tl.where(x_fin, xv_raw, 0.0)
                max_ab_x = tl.max(tl.where(x_fin, abx, u_zero), axis=0)

                u_mask_2d = d_mask[:, None] & is_u_col[None, :]
                v_mask_2d = d_mask[:, None] & is_v_col[None, :]
                uv_idx_2d = row_dr + d_offs[:, None] * r_rank + uv_local_r[None, :]
                u_part = tl.load(u_ptr + uv_idx_2d, mask=u_mask_2d, other=0.0).to(tl.float32)
                v_part = tl.load(v_ptr + uv_idx_2d, mask=v_mask_2d, other=0.0).to(tl.float32)
                uv_raw = tl.where(is_u_col[None, :], u_part, v_part)
                ab_uv = uv_raw.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                uv_fin = d_mask[:, None] & uv_col_valid[None, :] & (ab_uv < 0x7F800000)
                max_ab_uv = tl.max(tl.max(tl.where(uv_fin, ab_uv, u_zero), axis=1), axis=0)

                e_x = _triton_extract_exp_from_abs_bits(max_ab_x)
                need_x = (max_ab_x != u_zero) & ((e_x > 40) | (e_x < -40))
                eff_ex = tl.where(need_x, e_x, 0)
                x_sc = tl.where(need_x, _triton_scale_f32_by_exp(x_clean, -eff_ex), x_clean)

                e_uv = _triton_extract_exp_from_abs_bits(max_ab_uv)
                need_uv = (max_ab_uv != u_zero) & ((e_uv > 10) | (e_uv < -10))
                eff_euv = tl.where(need_uv, e_uv, 0)
                uv_clean = tl.where(uv_fin, uv_raw, 0.0)
                uv_sc = tl.where(need_uv, _triton_scale_f32_by_exp(uv_clean, -eff_euv), uv_clean)

                g_gram = tl.dot(tl.trans(uv_sc), uv_sc, input_precision="ieee")
                uvt_x = tl.sum(uv_sc * x_sc[:, None], axis=0)
            else:
                max_ab_x = u_zero
                max_ab_uv = u_zero
                for d0 in range(0, d_dim, BLOCK_D):
                    d_offs = d0 + tl.arange(0, BLOCK_D)
                    d_mask = d_offs < d_dim
                    xv_raw = tl.load(x_ptr + row_d + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                    abx = xv_raw.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                    max_ab_x = tl.maximum(max_ab_x, tl.max(tl.where(d_mask & (abx < 0x7F800000), abx, u_zero), axis=0))

                    u_mask_2d = d_mask[:, None] & is_u_col[None, :]
                    v_mask_2d = d_mask[:, None] & is_v_col[None, :]
                    uv_idx_2d = row_dr + d_offs[:, None] * r_rank + uv_local_r[None, :]
                    u_part = tl.load(u_ptr + uv_idx_2d, mask=u_mask_2d, other=0.0).to(tl.float32)
                    v_part = tl.load(v_ptr + uv_idx_2d, mask=v_mask_2d, other=0.0).to(tl.float32)
                    uv_raw = tl.where(is_u_col[None, :], u_part, v_part)
                    ab_uv = uv_raw.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                    uv_fin = d_mask[:, None] & uv_col_valid[None, :] & (ab_uv < 0x7F800000)
                    t_uv = tl.max(tl.max(tl.where(uv_fin, ab_uv, u_zero), axis=1), axis=0)
                    max_ab_uv = tl.maximum(max_ab_uv, t_uv)

                e_x = _triton_extract_exp_from_abs_bits(max_ab_x)
                need_x = (max_ab_x != u_zero) & ((e_x > 40) | (e_x < -40))
                eff_ex = tl.where(need_x, e_x, 0)
                e_uv = _triton_extract_exp_from_abs_bits(max_ab_uv)
                need_uv = (max_ab_uv != u_zero) & ((e_uv > 10) | (e_uv < -10))
                eff_euv = tl.where(need_uv, e_uv, 0)

                g_gram = tl.zeros([M_DOT, M_DOT], dtype=tl.float32)
                uvt_x = tl.zeros([M_DOT], dtype=tl.float32)
                if (max_ab_x != u_zero) & (max_ab_uv != u_zero):
                    for d0 in range(0, d_dim, BLOCK_D):
                        d_offs = d0 + tl.arange(0, BLOCK_D)
                        d_mask = d_offs < d_dim
                        xv_raw = tl.load(x_ptr + row_d + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        abx = xv_raw.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                        xc = tl.where(d_mask & (abx < 0x7F800000), xv_raw, 0.0)
                        xs = tl.where(need_x, _triton_scale_f32_by_exp(xc, -eff_ex), xc)

                        u_mask_2d = d_mask[:, None] & is_u_col[None, :]
                        v_mask_2d = d_mask[:, None] & is_v_col[None, :]
                        uv_idx_2d = row_dr + d_offs[:, None] * r_rank + uv_local_r[None, :]
                        u_part = tl.load(u_ptr + uv_idx_2d, mask=u_mask_2d, other=0.0).to(tl.float32)
                        v_part = tl.load(v_ptr + uv_idx_2d, mask=v_mask_2d, other=0.0).to(tl.float32)
                        uv_raw = tl.where(is_u_col[None, :], u_part, v_part)
                        ab_uv = uv_raw.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                        uv_fin = d_mask[:, None] & uv_col_valid[None, :] & (ab_uv < 0x7F800000)
                        uv_c = tl.where(uv_fin, uv_raw, 0.0)
                        uv_s = tl.where(need_uv, _triton_scale_f32_by_exp(uv_c, -eff_euv), uv_c)
                        g_gram += tl.dot(tl.trans(uv_s), uv_s, input_precision="ieee")
                        uvt_x += tl.sum(uv_s * xs[:, None], axis=0)

            if (max_ab_x == u_zero) | (max_ab_uv == u_zero):
                for d0 in range(0, d_dim, BLOCK_D):
                    d_offs = d0 + tl.arange(0, BLOCK_D)
                    d_mask = d_offs < d_dim
                    xv_raw = tl.load(x_ptr + row_d + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                    abx = xv_raw.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                    y_passthru = tl.where(d_mask & (max_ab_x != u_zero) & (abx < 0x7F800000), xv_raw, 0.0)
                    tl.store(y_ptr + row_d + d_offs, y_passthru, mask=d_mask)
                    if COMPUTE_DERIV:
                        tl.store(dy_ptr + row_d + d_offs, 0.0, mask=d_mask)
            else:
                # Compute `2^E`-safe `(diag_val, alpha_eff, e_k_shift)` with `alpha == 0.0` protection
                ab_a = tl.abs(alpha).to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                alpha_nz = ab_a > u_zero
                e_a = _triton_extract_exp_from_abs_bits(ab_a)
                alpha_s = tl.where(alpha_nz, _triton_scale_f32_by_exp_noclamp(alpha, -e_a), 0.0)
                use_ek = need_uv & alpha_nz
                e_k = tl.where(use_ek, e_a + 2 * eff_euv, 0)
                diag_scaled = tl.where(
                    e_k <= 0,
                    1.0,
                    tl.where(e_k >= 127, 0.0, _triton_scale_f32_by_exp(1.0, -e_k)),
                )
                alpha_scaled = tl.where(e_k <= 0, _triton_scale_f32_by_exp(alpha_s, e_k), alpha_s)
                diag_val = tl.where(use_ek, diag_scaled, 1.0)
                alpha_eff = tl.where(use_ek, alpha_scaled, tl.where(alpha_nz, alpha, 0.0))
                e_k_shift = tl.where(use_ek & (e_k > 0), e_k, 0)
                two_alpha_uv = 2.0 * alpha_eff

                # Form `M = diag_val * I + alpha_eff * Q^T P` (`m x m` inside `[M_DOT, M_DOT]`)
                swap_r = tl.where(offs_m < r_rank, offs_m + r_rank, tl.where(offs_m < m_dim, offs_m - r_rank, offs_m))
                p_swap = tl.where((rows_m < m_dim) & (cols_m == swap_r[:, None]), 1.0, 0.0)
                g_sr = tl.dot(p_swap, g_gram, input_precision="ieee")
                col_sgn = tl.where(cols_m < r_rank, 1.0, tl.where(cols_m < m_dim, -1.0, 0.0))
                qtp = g_sr * col_sgn
                m_valid = (rows_m < m_dim) & (cols_m < m_dim)
                m_raw = tl.where(rows_m == cols_m, tl.where(rows_m < m_dim, diag_val, 1.0), 0.0) + tl.where(
                    m_valid, alpha_eff * qtp, 0.0
                )

                ab_m = m_raw.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                max_ab_m = tl.max(tl.max(tl.where(m_valid & (ab_m < 0x7F800000), ab_m, u_zero), axis=1), axis=0)
                e_m = _triton_extract_exp_from_abs_bits(max_ab_m)
                m_mat = tl.where(
                    m_valid,
                    tl.where(max_ab_m == u_zero, 0.0, _triton_scale_f32_by_exp(m_raw, -e_m)),
                    tl.where(rows_m == cols_m, 1.0, 0.0),
                )
                inv_mat = tl.where(rows_m == cols_m, 1.0, 0.0)
                col_perm = offs_m
                piv_tol = tl.where(diag_val == 0.0, 1.0e-5, 1.0e-30)

                # Complete-pivoted Gauss-Jordan inversion on `m_dim <= 32` in registers
                for k_step in range(m_dim):
                    trail = (rows_m >= k_step) & (rows_m < m_dim) & (cols_m >= k_step) & (cols_m < m_dim)
                    abs_m = tl.where(trail, tl.abs(m_mat), -1.0)
                    col_max = tl.max(abs_m, axis=0)
                    piv_max = tl.max(col_max, axis=0)
                    piv_c = tl.min(
                        tl.where((offs_m >= k_step) & (offs_m < m_dim) & (col_max == piv_max), offs_m, M_DOT), axis=0
                    )
                    piv_c = tl.where(piv_c < m_dim, piv_c, k_step)

                    col_pc = tl.max(tl.where(cols_m == piv_c, abs_m, -1.0), axis=1)
                    piv_r = tl.min(
                        tl.where((offs_m >= k_step) & (offs_m < m_dim) & (col_pc == piv_max), offs_m, M_DOT), axis=0
                    )
                    piv_r = tl.where(piv_r < m_dim, piv_r, k_step)

                    rk_m = tl.sum(tl.where(rows_m == k_step, m_mat, 0.0), axis=0)
                    rp_m = tl.sum(tl.where(rows_m == piv_r, m_mat, 0.0), axis=0)
                    m_mat = tl.where(rows_m == k_step, rp_m[None, :], tl.where(rows_m == piv_r, rk_m[None, :], m_mat))
                    rk_i = tl.sum(tl.where(rows_m == k_step, inv_mat, 0.0), axis=0)
                    rp_i = tl.sum(tl.where(rows_m == piv_r, inv_mat, 0.0), axis=0)
                    inv_mat = tl.where(rows_m == k_step, rp_i[None, :], tl.where(rows_m == piv_r, rk_i[None, :], inv_mat))

                    ck_m = tl.sum(tl.where(cols_m == k_step, m_mat, 0.0), axis=1)
                    cp_m = tl.sum(tl.where(cols_m == piv_c, m_mat, 0.0), axis=1)
                    m_mat = tl.where(cols_m == k_step, cp_m[:, None], tl.where(cols_m == piv_c, ck_m[:, None], m_mat))
                    perm_k = tl.sum(tl.where(offs_m == k_step, col_perm, 0), axis=0)
                    perm_p = tl.sum(tl.where(offs_m == piv_c, col_perm, 0), axis=0)
                    col_perm = tl.where(offs_m == k_step, perm_p, tl.where(offs_m == piv_c, perm_k, col_perm))

                    piv_row_m = tl.sum(tl.where(rows_m == k_step, m_mat, 0.0), axis=0)
                    piv_row_i = tl.sum(tl.where(rows_m == k_step, inv_mat, 0.0), axis=0)
                    piv_val = tl.sum(tl.where(offs_m == k_step, piv_row_m, 0.0), axis=0)
                    piv_ok = tl.abs(piv_val) > piv_tol
                    inv_piv = tl.where(piv_ok, 1.0 / tl.where(piv_ok, piv_val, 1.0), 0.0)

                    norm_row_m = piv_row_m * inv_piv
                    norm_row_i = tl.where(piv_ok, piv_row_i * inv_piv, 0.0)
                    col_fac = tl.sum(tl.where(cols_m == k_step, m_mat, 0.0), axis=1)
                    m_mat = tl.where(
                        rows_m == k_step,
                        norm_row_m[None, :],
                        tl.where(piv_ok, m_mat - col_fac[:, None] * norm_row_m[None, :], m_mat),
                    )
                    inv_mat = tl.where(
                        rows_m == k_step,
                        norm_row_i[None, :],
                        tl.where(piv_ok, inv_mat - col_fac[:, None] * norm_row_i[None, :], inv_mat),
                    )

                p_unperm = tl.where((rows_m < m_dim) & (cols_m < m_dim) & (rows_m == col_perm[None, :]), 1.0, 0.0)
                m_inv_s = tl.dot(p_unperm, inv_mat, input_precision="ieee")

                qt_x = tl.sum(p_swap * uvt_x[None, :], axis=1)
                ab_b = qt_x.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                max_ab_b = tl.max(tl.where((offs_m < m_dim) & (ab_b < 0x7F800000), ab_b, u_zero), axis=0)
                e_b = _triton_extract_exp_from_abs_bits(max_ab_b)
                qt_x_s = tl.where(
                    (offs_m < m_dim) & (max_ab_b != u_zero),
                    _triton_scale_f32_by_exp(qt_x, -e_b),
                    0.0,
                )
                w_s = tl.sum(m_inv_s * qt_x_s[None, :], axis=1)
                w_vec = tl.where(
                    (offs_m < m_dim) & (max_ab_b != u_zero) & (max_ab_m != u_zero),
                    _triton_scale_f32_by_exp(w_s, e_b - e_m),
                    0.0,
                )
                wp_sgn = tl.where(offs_m < r_rank, 1.0, tl.where(offs_m < m_dim, -1.0, 0.0))
                wp_vec = w_vec * wp_sgn
                coeff_y = -two_alpha_uv * wp_vec

                if COMPUTE_DERIV:
                    # Exact `(I + (eff_dt/2) Omega)^{-1}(y - x) = eff_dt * dy/d(eff_dt)` (`0` extra D-pass!)
                    ab_ws = w_s.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                    max_ab_ws = tl.max(tl.where((offs_m < m_dim) & (ab_ws < 0x7F800000), ab_ws, u_zero), axis=0)
                    e_ws = _triton_extract_exp_from_abs_bits(max_ab_ws)
                    w_ss = tl.where(
                        (offs_m < m_dim) & (max_ab_ws != u_zero),
                        _triton_scale_f32_by_exp(w_s, -e_ws),
                        0.0,
                    )
                    u2_s = tl.sum(m_inv_s * w_ss[None, :], axis=1)
                    dy_valid = (max_ab_b != u_zero) & (max_ab_m != u_zero) & (max_ab_ws != u_zero)
                    coeff_dy_s = tl.where((offs_m < m_dim) & dy_valid, -two_alpha_uv * u2_s * wp_sgn, 0.0)
                    e_dy_tot = eff_ex - e_k_shift + (e_b - e_m) + (e_ws - e_m)
                else:
                    coeff_dy_s = coeff_y
                    e_dy_tot = tl.zeros([], dtype=tl.int32)
                    dy_valid = tl.zeros([], dtype=tl.int32) != 0

                if SINGLE_D_TILE:
                    ys = x_sc + tl.sum(uv_sc * coeff_y[None, :], axis=1)
                    y_out = tl.where(need_x, _triton_scale_f32_by_exp(ys, eff_ex), ys)
                    tl.store(y_ptr + row_d + d_offs, y_out, mask=d_mask)
                    if COMPUTE_DERIV:
                        dys = tl.sum(uv_sc * coeff_dy_s[None, :], axis=1)
                        dy_out = tl.where(
                            dy_valid,
                            tl.where(e_dy_tot != 0, _triton_scale_f32_by_exp(dys, e_dy_tot), dys),
                            0.0,
                        )
                        tl.store(dy_ptr + row_d + d_offs, dy_out, mask=d_mask)
                else:
                    for d0 in range(0, d_dim, BLOCK_D):
                        d_offs = d0 + tl.arange(0, BLOCK_D)
                        d_mask = d_offs < d_dim
                        xv_raw = tl.load(x_ptr + row_d + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        abx = xv_raw.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                        xc = tl.where(d_mask & (abx < 0x7F800000), xv_raw, 0.0)
                        xs = tl.where(need_x, _triton_scale_f32_by_exp(xc, -eff_ex), xc)

                        u_mask_2d = d_mask[:, None] & is_u_col[None, :]
                        v_mask_2d = d_mask[:, None] & is_v_col[None, :]
                        uv_idx_2d = row_dr + d_offs[:, None] * r_rank + uv_local_r[None, :]
                        u_part = tl.load(u_ptr + uv_idx_2d, mask=u_mask_2d, other=0.0).to(tl.float32)
                        v_part = tl.load(v_ptr + uv_idx_2d, mask=v_mask_2d, other=0.0).to(tl.float32)
                        uv_raw = tl.where(is_u_col[None, :], u_part, v_part)
                        ab_uv = uv_raw.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                        uv_fin = d_mask[:, None] & uv_col_valid[None, :] & (ab_uv < 0x7F800000)
                        uv_c = tl.where(uv_fin, uv_raw, 0.0)
                        uv_s = tl.where(need_uv, _triton_scale_f32_by_exp(uv_c, -eff_euv), uv_c)

                        ys = xs + tl.sum(uv_s * coeff_y[None, :], axis=1)
                        y_out = tl.where(need_x, _triton_scale_f32_by_exp(ys, eff_ex), ys)
                        tl.store(y_ptr + row_d + d_offs, y_out, mask=d_mask)
                        if COMPUTE_DERIV:
                            dys = tl.sum(uv_s * coeff_dy_s[None, :], axis=1)
                            dy_out = tl.where(
                                dy_valid,
                                tl.where(e_dy_tot != 0, _triton_scale_f32_by_exp(dys, e_dy_tot), dys),
                                0.0,
                            )
                            tl.store(dy_ptr + row_d + d_offs, dy_out, mask=d_mask)

    # -----------------------------------------------------------------------
    # 11. `P2.1` `unit_rows_2e_fwd`, `unit_rows_2e_bwd`, `riemannian_exp_retract_2d`, `c1_cap_post_dot_2e`
    # -----------------------------------------------------------------------

    @triton.jit
    def _unit_rows_2e_fwd_triton_kernel(
        x_ptr,
        u_out_ptr,
        nrm_out_ptr,
        d_dim,
        eps,
        fmax_out,
        WRITE_NORM: tl.constexpr,
        SANITIZE_NF: tl.constexpr,
        ZERO_NORM_EPS: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        u_zero = tl.zeros([], dtype=tl.uint32)
        row = tl.program_id(0)
        row_base = row * d_dim

        if SINGLE_TILE:
            cols = tl.arange(0, BLOCK_D)
            c_mask = cols < d_dim
            v_in = tl.load(x_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
            ab = v_in.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
            is_fin = c_mask & (ab < 0x7F800000)
            is_nf = c_mask & (ab >= 0x7F800000)
            max_ab = tl.max(tl.where(is_fin, ab, u_zero), axis=0)
            has_nf = tl.max(tl.where(is_nf, 1, 0), axis=0)
            e_max = _triton_extract_exp_from_abs_bits(max_ab)

            if SANITIZE_NF:
                zero_exit = max_ab == u_zero
            else:
                zero_exit = (max_ab == u_zero) & (has_nf == 0)

            if zero_exit:
                tl.store(u_out_ptr + row_base + cols, 0.0, mask=c_mask)
                if WRITE_NORM:
                    if ZERO_NORM_EPS:
                        tl.store(nrm_out_ptr + row, eps)
                    else:
                        tl.store(nrm_out_ptr + row, 0.0)
            else:
                if SANITIZE_NF:
                    vs = tl.where(c_mask, _triton_scale_f32_by_exp(v_in, -e_max), 0.0)
                    nrm_s = tl.sqrt(tl.sum(vs * vs, axis=0))
                    denom = tl.maximum(nrm_s, eps)
                else:
                    vs = tl.where(c_mask, _triton_scale_f32_preserve_nf(v_in, -e_max, False), 0.0)
                    nrm_s = tl.sqrt(tl.sum(vs * vs, axis=0))
                    denom = tl.where(has_nf != 0, nrm_s, tl.maximum(nrm_s, eps))
                u_v = vs / denom
                tl.store(u_out_ptr + row_base + cols, u_v, mask=c_mask)
                if WRITE_NORM:
                    if SANITIZE_NF:
                        nrm_full = _triton_scale_f32_by_exp(nrm_s, e_max)
                    else:
                        nrm_full = tl.where(
                            has_nf != 0,
                            _triton_scale_f32_preserve_nf(nrm_s, e_max, True),
                            _triton_scale_f32_by_exp(nrm_s, e_max),
                        )
                    tl.store(nrm_out_ptr + row, _triton_clamp_preserve_nan(nrm_full, fmax_out))
        else:
            max_ab = u_zero
            has_nf = tl.zeros([], dtype=tl.int32)
            for c0 in range(0, d_dim, BLOCK_D):
                cols = c0 + tl.arange(0, BLOCK_D)
                c_mask = cols < d_dim
                v_in = tl.load(x_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                ab = v_in.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                max_ab = tl.maximum(max_ab, tl.max(tl.where(c_mask & (ab < 0x7F800000), ab, u_zero), axis=0))
                has_nf = tl.maximum(has_nf, tl.max(tl.where(c_mask & (ab >= 0x7F800000), 1, 0), axis=0))
            e_max = _triton_extract_exp_from_abs_bits(max_ab)

            if SANITIZE_NF:
                zero_exit = max_ab == u_zero
            else:
                zero_exit = (max_ab == u_zero) & (has_nf == 0)

            if zero_exit:
                for c0 in range(0, d_dim, BLOCK_D):
                    cols = c0 + tl.arange(0, BLOCK_D)
                    c_mask = cols < d_dim
                    tl.store(u_out_ptr + row_base + cols, 0.0, mask=c_mask)
                if WRITE_NORM:
                    if ZERO_NORM_EPS:
                        tl.store(nrm_out_ptr + row, eps)
                    else:
                        tl.store(nrm_out_ptr + row, 0.0)
            else:
                sum_sq = tl.zeros([], dtype=tl.float32)
                for c0 in range(0, d_dim, BLOCK_D):
                    cols = c0 + tl.arange(0, BLOCK_D)
                    c_mask = cols < d_dim
                    v_in = tl.load(x_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                    if SANITIZE_NF:
                        vs = tl.where(c_mask, _triton_scale_f32_by_exp(v_in, -e_max), 0.0)
                    else:
                        vs = tl.where(c_mask, _triton_scale_f32_preserve_nf(v_in, -e_max, False), 0.0)
                    sum_sq += tl.sum(vs * vs, axis=0)
                nrm_s = tl.sqrt(sum_sq)
                if SANITIZE_NF:
                    denom = tl.maximum(nrm_s, eps)
                else:
                    denom = tl.where(has_nf != 0, nrm_s, tl.maximum(nrm_s, eps))
                for c0 in range(0, d_dim, BLOCK_D):
                    cols = c0 + tl.arange(0, BLOCK_D)
                    c_mask = cols < d_dim
                    v_in = tl.load(x_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                    if SANITIZE_NF:
                        vs = tl.where(c_mask, _triton_scale_f32_by_exp(v_in, -e_max), 0.0)
                    else:
                        vs = tl.where(c_mask, _triton_scale_f32_preserve_nf(v_in, -e_max, False), 0.0)
                    tl.store(u_out_ptr + row_base + cols, vs / denom, mask=c_mask)
                if WRITE_NORM:
                    if SANITIZE_NF:
                        nrm_full = _triton_scale_f32_by_exp(nrm_s, e_max)
                    else:
                        nrm_full = tl.where(
                            has_nf != 0,
                            _triton_scale_f32_preserve_nf(nrm_s, e_max, True),
                            _triton_scale_f32_by_exp(nrm_s, e_max),
                        )
                    tl.store(nrm_out_ptr + row, _triton_clamp_preserve_nan(nrm_full, fmax_out))

    @triton.jit
    def _unit_rows_2e_bwd_triton_kernel(
        x_ptr,
        gu_ptr,
        grad_out_ptr,
        g_exp_ptr,
        d_dim,
        eps,
        fmax_out,
        HAS_G_EXP: tl.constexpr,
        SANITIZE_X: tl.constexpr,
        G_EXP_PER_ROW: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        u_zero = tl.zeros([], dtype=tl.uint32)
        row = tl.program_id(0)
        row_base = row * d_dim
        nan_const = tl.full([], 0x7FC00000, dtype=tl.uint32).to(tl.float32, bitcast=True)

        if HAS_G_EXP:
            if G_EXP_PER_ROW:
                g_exp_v = tl.load(g_exp_ptr + row).to(tl.int32)
            else:
                g_exp_v = tl.load(g_exp_ptr + 0).to(tl.int32)
        else:
            g_exp_v = tl.zeros([], dtype=tl.int32)

        if SINGLE_TILE:
            cols = tl.arange(0, BLOCK_D)
            c_mask = cols < d_dim
            xv = tl.load(x_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
            gv = tl.load(gu_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
            abx = xv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
            abg = gv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
            max_x = tl.max(tl.where(c_mask & (abx < 0x7F800000), abx, u_zero), axis=0)
            max_g = tl.max(tl.where(c_mask & (abg < 0x7F800000), abg, u_zero), axis=0)
            has_nf_x = tl.max(tl.where(c_mask & (abx >= 0x7F800000), 1, 0), axis=0)
            has_nf_g = tl.max(tl.where(c_mask & (abg >= 0x7F800000), 1, 0), axis=0)

            if SANITIZE_X:
                zero_exit = (max_x == u_zero) | ((max_g == u_zero) & (has_nf_g == 0))
                nan_exit = tl.zeros([], dtype=tl.int32) != 0
            else:
                zero_exit = ((max_x == u_zero) & (has_nf_x == 0)) | ((max_g == u_zero) & (has_nf_g == 0))
                nan_exit = (~zero_exit) & ((has_nf_x != 0) | (has_nf_g != 0))

            if zero_exit:
                tl.store(grad_out_ptr + row_base + cols, 0.0, mask=c_mask)
            elif nan_exit:
                tl.store(grad_out_ptr + row_base + cols, nan_const, mask=c_mask)
            else:
                e_x = _triton_extract_exp_from_abs_bits(max_x)
                e_g = _triton_extract_exp_from_abs_bits(max_g)
                if SANITIZE_X:
                    xs = tl.where(c_mask, _triton_scale_f32_by_exp(xv, -e_x), 0.0)
                else:
                    xs = tl.where(c_mask, _triton_scale_f32_preserve_nf(xv, -e_x, False), 0.0)
                gs = tl.where(c_mask, _triton_scale_f32_preserve_nf(gv, -e_g, False), 0.0)
                s_xx = tl.sum(xs * xs, axis=0)
                s_gx = tl.sum(gs * xs, axis=0)

                nrm_s = tl.maximum(tl.sqrt(s_xx), eps)
                inv_nrm = 1.0 / nrm_s
                dot_gu_over_nrm = s_gx / tl.maximum(s_xx, eps * eps)
                delta_e = e_g + g_exp_v - e_x

                tang_s = (gs - dot_gu_over_nrm * xs) * inv_nrm
                out_v = _triton_scale_f32_preserve_nf(tang_s, delta_e, True)
                tl.store(grad_out_ptr + row_base + cols, _triton_clamp_preserve_nan(out_v, fmax_out), mask=c_mask)
        else:
            max_x = u_zero
            max_g = u_zero
            has_nf_x = tl.zeros([], dtype=tl.int32)
            has_nf_g = tl.zeros([], dtype=tl.int32)
            for c0 in range(0, d_dim, BLOCK_D):
                cols = c0 + tl.arange(0, BLOCK_D)
                c_mask = cols < d_dim
                xv = tl.load(x_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                gv = tl.load(gu_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                abx = xv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                abg = gv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                max_x = tl.maximum(max_x, tl.max(tl.where(c_mask & (abx < 0x7F800000), abx, u_zero), axis=0))
                max_g = tl.maximum(max_g, tl.max(tl.where(c_mask & (abg < 0x7F800000), abg, u_zero), axis=0))
                has_nf_x = tl.maximum(has_nf_x, tl.max(tl.where(c_mask & (abx >= 0x7F800000), 1, 0), axis=0))
                has_nf_g = tl.maximum(has_nf_g, tl.max(tl.where(c_mask & (abg >= 0x7F800000), 1, 0), axis=0))

            if SANITIZE_X:
                zero_exit = (max_x == u_zero) | ((max_g == u_zero) & (has_nf_g == 0))
                nan_exit = tl.zeros([], dtype=tl.int32) != 0
            else:
                zero_exit = ((max_x == u_zero) & (has_nf_x == 0)) | ((max_g == u_zero) & (has_nf_g == 0))
                nan_exit = (~zero_exit) & ((has_nf_x != 0) | (has_nf_g != 0))

            if zero_exit:
                for c0 in range(0, d_dim, BLOCK_D):
                    cols = c0 + tl.arange(0, BLOCK_D)
                    c_mask = cols < d_dim
                    tl.store(grad_out_ptr + row_base + cols, 0.0, mask=c_mask)
            elif nan_exit:
                for c0 in range(0, d_dim, BLOCK_D):
                    cols = c0 + tl.arange(0, BLOCK_D)
                    c_mask = cols < d_dim
                    tl.store(grad_out_ptr + row_base + cols, nan_const, mask=c_mask)
            else:
                e_x = _triton_extract_exp_from_abs_bits(max_x)
                e_g = _triton_extract_exp_from_abs_bits(max_g)
                s_xx = tl.zeros([], dtype=tl.float32)
                s_gx = tl.zeros([], dtype=tl.float32)
                for c0 in range(0, d_dim, BLOCK_D):
                    cols = c0 + tl.arange(0, BLOCK_D)
                    c_mask = cols < d_dim
                    xv = tl.load(x_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                    gv = tl.load(gu_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                    if SANITIZE_X:
                        xs = tl.where(c_mask, _triton_scale_f32_by_exp(xv, -e_x), 0.0)
                    else:
                        xs = tl.where(c_mask, _triton_scale_f32_preserve_nf(xv, -e_x, False), 0.0)
                    gs = tl.where(c_mask, _triton_scale_f32_preserve_nf(gv, -e_g, False), 0.0)
                    s_xx += tl.sum(xs * xs, axis=0)
                    s_gx += tl.sum(gs * xs, axis=0)

                nrm_s = tl.maximum(tl.sqrt(s_xx), eps)
                inv_nrm = 1.0 / nrm_s
                dot_gu_over_nrm = s_gx / tl.maximum(s_xx, eps * eps)
                delta_e = e_g + g_exp_v - e_x

                for c0 in range(0, d_dim, BLOCK_D):
                    cols = c0 + tl.arange(0, BLOCK_D)
                    c_mask = cols < d_dim
                    xv = tl.load(x_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                    gv = tl.load(gu_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                    if SANITIZE_X:
                        xs = tl.where(c_mask, _triton_scale_f32_by_exp(xv, -e_x), 0.0)
                    else:
                        xs = tl.where(c_mask, _triton_scale_f32_preserve_nf(xv, -e_x, False), 0.0)
                    gs = tl.where(c_mask, _triton_scale_f32_preserve_nf(gv, -e_g, False), 0.0)
                    tang_s = (gs - dot_gu_over_nrm * xs) * inv_nrm
                    out_v = _triton_scale_f32_preserve_nf(tang_s, delta_e, True)
                    tl.store(grad_out_ptr + row_base + cols, _triton_clamp_preserve_nan(out_v, fmax_out), mask=c_mask)

    @triton.jit
    def _riemannian_exp_retract_triton_kernel(
        w0_ptr,
        delta_ptr,
        w_out_ptr,
        dt_ptr,
        d_dim,
        dt_const,
        eps,
        DT_IS_PTR: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        u_zero = tl.zeros([], dtype=tl.uint32)
        row = tl.program_id(0)
        row_base = row * d_dim

        if DT_IS_PTR:
            dt_val = tl.load(dt_ptr + 0).to(tl.float32)
        else:
            dt_val = dt_const + tl.zeros([], dtype=tl.float32)
        dt_bits = dt_val.to(tl.uint32, bitcast=True)
        dt_abs = dt_bits & 0x7FFFFFFF
        dt_nz = (dt_abs > u_zero) & (dt_abs < 0x7F800000)
        e_dt = _triton_extract_exp_from_abs_bits(dt_abs)
        dt_s = tl.where(dt_nz, _triton_scale_f32_by_exp_noclamp(dt_val, -e_dt), 0.0)

        if SINGLE_TILE:
            cols = tl.arange(0, BLOCK_D)
            c_mask = cols < d_dim
            wv = tl.load(w0_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
            dv = tl.load(delta_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
            abw = wv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
            abd = dv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
            max_w = tl.max(tl.where(c_mask & (abw < 0x7F800000), abw, u_zero), axis=0)
            max_d = tl.max(tl.where(c_mask & (abd < 0x7F800000), abd, u_zero), axis=0)
            e_w = _triton_extract_exp_from_abs_bits(max_w)
            e_d = _triton_extract_exp_from_abs_bits(max_d)

            ws = tl.where(c_mask & (max_w != u_zero), _triton_scale_f32_by_exp(wv, -e_w), 0.0)
            s_ww = tl.sum(ws * ws, axis=0)
            inv_nw = tl.where(max_w == u_zero, 0.0, 1.0 / tl.maximum(tl.sqrt(s_ww), eps))
            u0 = ws * inv_nw

            if (max_d == u_zero) | (~dt_nz):
                tl.store(w_out_ptr + row_base + cols, u0, mask=c_mask)
            else:
                ds = tl.where(c_mask, _triton_scale_f32_by_exp(dv, -e_d) * dt_s, 0.0)
                dot_du = tl.sum(ds * u0, axis=0)
                dtan = tl.where(c_mask, ds - dot_du * u0, 0.0)
                abt = dtan.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                max_t = tl.max(tl.where(c_mask & (abt < 0x7F800000), abt, u_zero), axis=0)
                e_t = _triton_extract_exp_from_abs_bits(max_t)
                d_ss = tl.where(c_mask & (max_t != u_zero), _triton_scale_f32_by_exp(dtan, -e_t), 0.0)
                theta_ss = tl.sqrt(tl.sum(d_ss * d_ss, axis=0))
                if (max_t == u_zero) | (theta_ss == 0.0):
                    tl.store(w_out_ptr + row_base + cols, u0, mask=c_mask)
                else:
                    e_theta = e_d + e_dt + e_t
                    theta_raw = _triton_scale_f32_by_exp_noclamp(theta_ss, e_theta)
                    ab_tr = theta_raw.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                    over_theta = (ab_tr >= 0x7F800000) | (theta_raw > 1.0e30)
                    theta_1 = _triton_scale_f32_by_exp(theta_ss, tl.minimum(tl.maximum(e_t, -126), 20))
                    theta_trig = tl.where(over_theta, theta_1, theta_raw)
                    small = (~over_theta) & (theta_raw <= 1.0e-4)
                    cos_c = tl.cos(theta_trig)
                    sin_over_ss = tl.where(
                        small,
                        (1.0 - (theta_trig * theta_trig) / 6.0) * _triton_scale_f32_by_exp(1.0, e_theta),
                        tl.sin(theta_trig) / theta_ss,
                    )

                    w_e = tl.where(c_mask, cos_c * u0 + sin_over_ss * d_ss, 0.0)
                    abo = w_e.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                    max_out = tl.max(tl.where(c_mask & (abo < 0x7F800000), abo, u_zero), axis=0)
                    e_out = _triton_extract_exp_from_abs_bits(max_out)
                    w_es = tl.where(c_mask & (max_out != u_zero), _triton_scale_f32_by_exp(w_e, -e_out), 0.0)
                    inv_no = 1.0 / tl.maximum(tl.sqrt(tl.sum(w_es * w_es, axis=0)), eps)
                    tl.store(w_out_ptr + row_base + cols, w_es * inv_no, mask=c_mask)
        else:
            max_w = u_zero
            max_d = u_zero
            for c0 in range(0, d_dim, BLOCK_D):
                cols = c0 + tl.arange(0, BLOCK_D)
                c_mask = cols < d_dim
                wv = tl.load(w0_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                dv = tl.load(delta_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                abw = wv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                abd = dv.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                max_w = tl.maximum(max_w, tl.max(tl.where(c_mask & (abw < 0x7F800000), abw, u_zero), axis=0))
                max_d = tl.maximum(max_d, tl.max(tl.where(c_mask & (abd < 0x7F800000), abd, u_zero), axis=0))
            e_w = _triton_extract_exp_from_abs_bits(max_w)
            e_d = _triton_extract_exp_from_abs_bits(max_d)

            s_ww = tl.zeros([], dtype=tl.float32)
            for c0 in range(0, d_dim, BLOCK_D):
                cols = c0 + tl.arange(0, BLOCK_D)
                c_mask = cols < d_dim
                wv = tl.load(w0_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                ws = tl.where(c_mask & (max_w != u_zero), _triton_scale_f32_by_exp(wv, -e_w), 0.0)
                s_ww += tl.sum(ws * ws, axis=0)
            inv_nw = tl.where(max_w == u_zero, 0.0, 1.0 / tl.maximum(tl.sqrt(s_ww), eps))

            if (max_d == u_zero) | (~dt_nz):
                for c0 in range(0, d_dim, BLOCK_D):
                    cols = c0 + tl.arange(0, BLOCK_D)
                    c_mask = cols < d_dim
                    wv = tl.load(w0_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                    ws = tl.where(c_mask & (max_w != u_zero), _triton_scale_f32_by_exp(wv, -e_w), 0.0)
                    tl.store(w_out_ptr + row_base + cols, ws * inv_nw, mask=c_mask)
            else:
                dot_du = tl.zeros([], dtype=tl.float32)
                for c0 in range(0, d_dim, BLOCK_D):
                    cols = c0 + tl.arange(0, BLOCK_D)
                    c_mask = cols < d_dim
                    wv = tl.load(w0_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                    dv = tl.load(delta_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                    u0 = tl.where(c_mask & (max_w != u_zero), _triton_scale_f32_by_exp(wv, -e_w) * inv_nw, 0.0)
                    ds = tl.where(c_mask, _triton_scale_f32_by_exp(dv, -e_d) * dt_s, 0.0)
                    dot_du += tl.sum(ds * u0, axis=0)

                max_t = u_zero
                for c0 in range(0, d_dim, BLOCK_D):
                    cols = c0 + tl.arange(0, BLOCK_D)
                    c_mask = cols < d_dim
                    wv = tl.load(w0_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                    dv = tl.load(delta_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                    u0 = tl.where(c_mask & (max_w != u_zero), _triton_scale_f32_by_exp(wv, -e_w) * inv_nw, 0.0)
                    ds = tl.where(c_mask, _triton_scale_f32_by_exp(dv, -e_d) * dt_s, 0.0)
                    dtan = tl.where(c_mask, ds - dot_du * u0, 0.0)
                    abt = dtan.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                    max_t = tl.maximum(max_t, tl.max(tl.where(c_mask & (abt < 0x7F800000), abt, u_zero), axis=0))

                e_t = _triton_extract_exp_from_abs_bits(max_t)
                sum_tt = tl.zeros([], dtype=tl.float32)
                if max_t != u_zero:
                    for c0 in range(0, d_dim, BLOCK_D):
                        cols = c0 + tl.arange(0, BLOCK_D)
                        c_mask = cols < d_dim
                        wv = tl.load(w0_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                        dv = tl.load(delta_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                        u0 = tl.where(c_mask & (max_w != u_zero), _triton_scale_f32_by_exp(wv, -e_w) * inv_nw, 0.0)
                        ds = tl.where(c_mask, _triton_scale_f32_by_exp(dv, -e_d) * dt_s, 0.0)
                        dtan = tl.where(c_mask, ds - dot_du * u0, 0.0)
                        d_ss = tl.where(c_mask, _triton_scale_f32_by_exp(dtan, -e_t), 0.0)
                        sum_tt += tl.sum(d_ss * d_ss, axis=0)
                theta_ss = tl.sqrt(sum_tt)

                if (max_t == u_zero) | (theta_ss == 0.0):
                    for c0 in range(0, d_dim, BLOCK_D):
                        cols = c0 + tl.arange(0, BLOCK_D)
                        c_mask = cols < d_dim
                        wv = tl.load(w0_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                        ws = tl.where(c_mask & (max_w != u_zero), _triton_scale_f32_by_exp(wv, -e_w), 0.0)
                        tl.store(w_out_ptr + row_base + cols, ws * inv_nw, mask=c_mask)
                else:
                    e_theta = e_d + e_dt + e_t
                    theta_raw = _triton_scale_f32_by_exp_noclamp(theta_ss, e_theta)
                    ab_tr = theta_raw.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                    over_theta = (ab_tr >= 0x7F800000) | (theta_raw > 1.0e30)
                    theta_1 = _triton_scale_f32_by_exp(theta_ss, tl.minimum(tl.maximum(e_t, -126), 20))
                    theta_trig = tl.where(over_theta, theta_1, theta_raw)
                    small = (~over_theta) & (theta_raw <= 1.0e-4)
                    cos_c = tl.cos(theta_trig)
                    sin_over_ss = tl.where(
                        small,
                        (1.0 - (theta_trig * theta_trig) / 6.0) * _triton_scale_f32_by_exp(1.0, e_theta),
                        tl.sin(theta_trig) / theta_ss,
                    )

                    max_out = u_zero
                    for c0 in range(0, d_dim, BLOCK_D):
                        cols = c0 + tl.arange(0, BLOCK_D)
                        c_mask = cols < d_dim
                        wv = tl.load(w0_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                        dv = tl.load(delta_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                        u0 = tl.where(c_mask & (max_w != u_zero), _triton_scale_f32_by_exp(wv, -e_w) * inv_nw, 0.0)
                        ds = tl.where(c_mask, _triton_scale_f32_by_exp(dv, -e_d) * dt_s, 0.0)
                        dtan = tl.where(c_mask, ds - dot_du * u0, 0.0)
                        d_ss = tl.where(c_mask, _triton_scale_f32_by_exp(dtan, -e_t), 0.0)
                        w_e = tl.where(c_mask, cos_c * u0 + sin_over_ss * d_ss, 0.0)
                        abo = w_e.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
                        max_out = tl.maximum(max_out, tl.max(tl.where(c_mask & (abo < 0x7F800000), abo, u_zero), axis=0))
                    e_out = _triton_extract_exp_from_abs_bits(max_out)

                    sum_oo = tl.zeros([], dtype=tl.float32)
                    for c0 in range(0, d_dim, BLOCK_D):
                        cols = c0 + tl.arange(0, BLOCK_D)
                        c_mask = cols < d_dim
                        wv = tl.load(w0_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                        dv = tl.load(delta_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                        u0 = tl.where(c_mask & (max_w != u_zero), _triton_scale_f32_by_exp(wv, -e_w) * inv_nw, 0.0)
                        ds = tl.where(c_mask, _triton_scale_f32_by_exp(dv, -e_d) * dt_s, 0.0)
                        dtan = tl.where(c_mask, ds - dot_du * u0, 0.0)
                        d_ss = tl.where(c_mask, _triton_scale_f32_by_exp(dtan, -e_t), 0.0)
                        w_e = tl.where(c_mask, cos_c * u0 + sin_over_ss * d_ss, 0.0)
                        w_es = tl.where(c_mask & (max_out != u_zero), _triton_scale_f32_by_exp(w_e, -e_out), 0.0)
                        sum_oo += tl.sum(w_es * w_es, axis=0)
                    inv_no = 1.0 / tl.maximum(tl.sqrt(sum_oo), eps)

                    for c0 in range(0, d_dim, BLOCK_D):
                        cols = c0 + tl.arange(0, BLOCK_D)
                        c_mask = cols < d_dim
                        wv = tl.load(w0_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                        dv = tl.load(delta_ptr + row_base + cols, mask=c_mask, other=0.0).to(tl.float32)
                        u0 = tl.where(c_mask & (max_w != u_zero), _triton_scale_f32_by_exp(wv, -e_w) * inv_nw, 0.0)
                        ds = tl.where(c_mask, _triton_scale_f32_by_exp(dv, -e_d) * dt_s, 0.0)
                        dtan = tl.where(c_mask, ds - dot_du * u0, 0.0)
                        d_ss = tl.where(c_mask, _triton_scale_f32_by_exp(dtan, -e_t), 0.0)
                        w_e = tl.where(c_mask, cos_c * u0 + sin_over_ss * d_ss, 0.0)
                        w_es = tl.where(c_mask & (max_out != u_zero), _triton_scale_f32_by_exp(w_e, -e_out), 0.0)
                        tl.store(w_out_ptr + row_base + cols, w_es * inv_no, mask=c_mask)

    @triton.jit
    def _c1_cap_post_dot_2e_triton_kernel(
        cos_sim_ptr,
        e_hc_ptr,
        iz_hc_ptr,
        kappa_ptr,
        gates_ptr,
        pos_m_ptr,
        w_m_ptr,
        denom_m_ptr,
        e_m_ptr,
        pos_f_ptr,
        total_elems,
        m_cols,
        BLOCK_E: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_E + tl.arange(0, BLOCK_E)
        e_mask = offs < total_elems

        r_idx = offs // m_cols
        c_idx = offs - r_idx * m_cols

        iz_r = tl.load(iz_hc_ptr + r_idx, mask=e_mask, other=1)
        cs_raw = tl.load(cos_sim_ptr + offs, mask=e_mask, other=0.0).to(tl.float32)
        cs = tl.where(iz_r != 0, 0.0, cs_raw)
        eh = tl.load(e_hc_ptr + r_idx, mask=e_mask, other=0).to(tl.int32)
        e_frame = tl.maximum(eh, 0)
        kap = tl.load(kappa_ptr + c_idx, mask=e_mask, other=0.0).to(tl.float32)

        cos_sim_f = tl.where(eh <= 0, _triton_scale_f32_preserve_nf(cs, eh, False), cs)
        kap_f = _triton_scale_f32_preserve_nf(kap, -e_frame, False)
        delta_f = cos_sim_f - kap_f
        pos_f = tl.where(delta_f > 0.0, delta_f, 0.0)

        w_base = 1.0 - kap
        w_clamped = tl.maximum(w_base, 0.08)

        ab_p = pos_f.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
        e_pos_loc = tl.where((pos_f > 0.0) & (ab_p < 0x7F800000), _triton_extract_exp_from_abs_bits(ab_p), 0)
        e_pos_tot = tl.where(pos_f > 0.0, e_pos_loc + e_frame, 0)
        e_m = tl.maximum(e_pos_tot, 0)

        pos_m = tl.where(pos_f > 0.0, _triton_scale_f32_preserve_nf(pos_f, e_frame - e_m, False), 0.0)
        w_m = _triton_scale_f32_preserve_nf(w_clamped, -e_m, False)
        pos2_m = pos_m * pos_m
        denom_m = w_m * w_m + pos2_m
        gate = tl.where(pos_f > 0.0, pos2_m / tl.maximum(denom_m, 1.0e-30), 0.0)

        tl.store(gates_ptr + offs, gate, mask=e_mask)
        tl.store(pos_m_ptr + offs, pos_m, mask=e_mask)
        tl.store(w_m_ptr + offs, w_m, mask=e_mask)
        tl.store(denom_m_ptr + offs, denom_m, mask=e_mask)
        tl.store(e_m_ptr + offs, e_m.to(tl.int32), mask=e_mask)
        tl.store(pos_f_ptr + offs, pos_f, mask=e_mask)


# ===========================================================================
# Public `@torch.no_grad()` Wrappers & Zero-Sync Fallbacks
# ===========================================================================


@torch.no_grad()
def conway_sloane_e8_cuda_fast(
    w_rot_scaled: torch.Tensor,
    lut_e8: torch.Tensor,
    need_codes: bool = False,
    need_dequant_f32: bool = True,
    need_dequant_bf16: bool = False,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Runs fused Conway-Sloane `O(8)` Gosset `E_8` encoding/dequantization (`sm>=8.0` BF16 / `sm<8.0` FP16!)."""
    out_f, in_f = w_rot_scaled.shape
    n_blocks: int = (out_f * in_f) // 8
    dev = w_rot_scaled.device
    tc_dt = _cuda_tc_dtype(dev) if dev.type == "cuda" else torch.bfloat16
    if n_blocks == 0:
        return (
            torch.empty((out_f, in_f // 8), dtype=torch.uint8, device=dev) if need_codes else None,
            torch.empty((out_f, in_f), dtype=torch.float32, device=dev) if need_dequant_f32 else None,
            torch.empty((out_f, in_f), dtype=tc_dt, device=dev) if need_dequant_bf16 else None,
        )

    if HAS_TRITON and dev.type == "cuda":
        x_c = _as_f32_c(w_rot_scaled)
        lut_c = _as_dev_dtype_c(lut_e8, dev, torch.float32)
        d8_pair_t, spinor_lut_t = _get_device_e8_luts(dev)
        out_is_bf16: bool = tc_dt == torch.bfloat16

        codes_out = (
            torch.empty((out_f, in_f // 8), dtype=torch.uint8, device=dev)
            if need_codes
            else _get_dummy_1(dev, torch.uint8)
        )
        deq_f32 = (
            torch.empty((out_f, in_f), dtype=torch.float32, device=dev)
            if need_dequant_f32
            else _get_dummy_1(dev, torch.float32)
        )
        deq_tc = (
            torch.empty((out_f, in_f), dtype=tc_dt, device=dev)
            if need_dequant_bf16
            else _get_dummy_1(dev, tc_dt)
        )

        block_b = 256
        grid = ((n_blocks + block_b - 1) // block_b,)
        _conway_sloane_e8_triton_kernel[grid](
            x_c,
            lut_c,
            d8_pair_t,
            spinor_lut_t,
            codes_out,
            deq_f32,
            deq_tc,
            n_blocks,
            WRITE_CODES=need_codes,
            WRITE_F32=need_dequant_f32,
            WRITE_TC=need_dequant_bf16,
            OUT_IS_BF16=out_is_bf16,
            BLOCK_B=block_b,
        )
        return (
            codes_out if need_codes else None,
            deq_f32 if need_dequant_f32 else None,
            deq_tc if need_dequant_bf16 else None,
        )

    # Pure PyTorch vectorized Conway-Sloane fallback (`O(8)` without `[N, 256]` matmul)
    x8 = w_rot_scaled.detach().float().reshape(n_blocks, 8)
    ax = x8.abs()
    sum_abs = ax.sum(dim=-1)
    top2_vals, top2_idx = torch.topk(ax, k=2, dim=-1, largest=True, sorted=True)
    d8_pair_t, spinor_lut_t = _get_device_e8_luts(dev)
    h8_t, idx8, shifts, h_r_base = _get_device_e8_aux(dev)
    pos_bits = (x8 > 0.0).to(torch.int32)
    rank_k = torch.where(pos_bits != 0, idx8, 15 - idx8)
    min1_val_2d = ax.amin(dim=-1, keepdim=True)
    min1_val = min1_val_2d.squeeze(-1)
    tied_rk = torch.where(ax == min1_val_2d, rank_k, 99)
    min1_idx = tied_rk.argmin(dim=-1)

    m8 = (pos_bits << shifts).sum(dim=-1)
    neg_cnt = 8 - pos_bits.sum(dim=-1)

    best_s = torch.zeros(n_blocks, dtype=torch.float32, device=dev)
    best_c = torch.zeros(n_blocks, dtype=torch.int64, device=dev)

    s_d8 = 2.0 * (top2_vals[:, 0] + top2_vals[:, 1]) - 4.0
    i_lo = torch.minimum(top2_idx[:, 0], top2_idx[:, 1])
    j_hi = torch.maximum(top2_idx[:, 0], top2_idx[:, 1])
    si = ((m8 >> (7 - i_lo.to(torch.int32))) & 1).long()
    sj = ((m8 >> (7 - j_hi.to(torch.int32))) & 1).long()
    pair_id = d8_pair_t[i_lo * 8 + j_hi].long()
    c_d8 = 1 + 4 * pair_id + 2 * si + sj
    w1 = s_d8 > best_s
    best_s = torch.where(w1, s_d8, best_s)
    best_c = torch.where(w1, c_d8, best_c)

    is_odd = (neg_cnt & 1) != 0
    s_sp = sum_abs - torch.where(is_odd, 2.0 * min1_val, 0.0) - 4.0
    m_even = torch.where(is_odd, m8 ^ (1 << (7 - min1_idx.to(torch.int32))), m8).long()
    c_sp = spinor_lut_t[m_even].long()
    w2 = s_sp > best_s
    best_s = torch.where(w2, s_sp, best_s)
    best_c = torch.where(w2, c_sp, best_c)

    z = x8 @ h8_t
    s_h0 = 1.5 * z[:, 0] - 9.0
    wh0 = s_h0 > best_s
    best_s = torch.where(wh0, s_h0, best_s)
    best_c = torch.where(wh0, 241, best_c)

    z_tail = z[:, 1:]
    s_tail = 1.5 * z_tail.abs() - 9.0
    best_r = s_tail.argmax(dim=-1)
    r_idx = best_r.unsqueeze(1)
    s_ht = s_tail.gather(1, r_idx).squeeze(1)
    z_best = z_tail.gather(1, r_idx).squeeze(1)
    c_ht = h_r_base[best_r] + (z_best < 0.0).long()
    wht = s_ht > best_s
    best_s = torch.where(wht, s_ht, best_s)
    best_c = torch.where(wht, c_ht, best_c)

    lut_d = (
        lut_e8
        if (lut_e8.device == dev and lut_e8.dtype == torch.float32)
        else lut_e8.to(device=dev, dtype=torch.float32)
    )
    codes_2d = best_c.to(torch.uint8).reshape(out_f, in_f // 8) if need_codes else None
    deq_f32 = lut_d[best_c].reshape(out_f, in_f) if (need_dequant_f32 or need_dequant_bf16) else None
    if need_dequant_bf16 and deq_f32 is not None:
        deq_tc_out = (
            deq_f32.clamp(-_FP16_MAX, _FP16_MAX).to(torch.float16)
            if tc_dt == torch.float16
            else deq_f32.to(torch.bfloat16)
        )
    else:
        deq_tc_out = None
    if not need_dequant_f32:
        deq_f32 = None
    return codes_2d, deq_f32, deq_tc_out


@torch.no_grad()
def tsallis15_spherical_cap_probs_fast(scores: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-sort `Tsallis-1.5` spherical-cap projection (single-CTA Triton on CUDA for `2 <= V <= 4096`)."""
    if scores.ndim == 0:
        raise ValueError("scores must have at least 1 dimension")
    orig_dtype = scores.dtype
    v_dim: int = int(scores.shape[-1])
    if scores.numel() == 0 or v_dim == 0:
        return (
            torch.empty_like(scores),
            scores.new_empty((*scores.shape[:-1], 1)),
        )
    if HAS_TRITON and scores.device.type == "cuda" and 2 <= v_dim <= 4096:
        z_2d = scores.detach().float().contiguous().reshape(-1, v_dim)
        n_rows: int = int(z_2d.shape[0])
        probs_2d = torch.empty_like(z_2d)
        lam_1d = torch.empty((n_rows,), dtype=torch.float32, device=scores.device)
        max_bv: int = 4096 if _cuda_is_sm80_plus(scores.device) else 1024
        p2_v: int = _next_pow2_int(v_dim, min_val=16)
        block_v: int = min(p2_v, max_bv)
        single_tile: bool = v_dim <= block_v
        n_warps: int = 1 if block_v <= 64 else (2 if block_v <= 256 else (4 if block_v <= 1024 else 8))
        _tsallis15_cap_fwd_triton_kernel[(n_rows,)](
            z_2d,
            probs_2d,
            lam_1d,
            z_2d.stride(0),
            v_dim,
            BLOCK_V=block_v,
            SINGLE_TILE=single_tile,
            num_warps=n_warps,
        )
        return (
            probs_2d.reshape(scores.shape).to(orig_dtype),
            lam_1d.reshape(*scores.shape[:-1], 1).to(orig_dtype),
        )

    zf = scores.float()
    z_max = zf.amax(dim=-1, keepdim=True)
    zs = zf - z_max
    lo = torch.full_like(z_max, -2.0)
    hi = torch.zeros_like(z_max)
    lam = lo.clone()
    for _ in range(11):
        diff = (zs - lam).clamp(min=0.0)
        f_val = 0.25 * (diff * diff).sum(dim=-1, keepdim=True) - 1.0
        lo = torch.where(f_val >= 0.0, lam, lo)
        hi = torch.where(f_val <= 0.0, lam, hi)
        df = -0.5 * diff.sum(dim=-1, keepdim=True)
        nw = lam - f_val / df.clamp(max=-1e-8)
        lam = torch.where((nw >= lo) & (nw <= hi), nw, 0.5 * (lo + hi))

    u = (0.5 * (zs - lam)).clamp(min=0.0)
    probs = u * u
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return probs.to(orig_dtype), (lam + z_max).to(orig_dtype)


@torch.no_grad()
def multiscale_wave_superpose_fast(
    ids: torch.Tensor,
    poles_unit: torch.Tensor,
    ngram_weights: torch.Tensor,
    wave_lags: Sequence[int],
    wrap_dim: int = 0,
) -> torch.Tensor:
    """Single-pass fused `@triton.jit` causal multi-scale wave superposition (`0` `[B, T, D]` HBM loops!)."""
    bsz: int = int(ids.shape[0])
    seq_len: int = int(ids.shape[1])
    n_poles: int = int(poles_unit.shape[0])
    dim: int = int(poles_unit.shape[-1])
    out_dtype = torch.promote_types(ngram_weights.dtype, poles_unit.dtype)
    w_numel: int = int(ngram_weights.numel())
    if bsz == 0 or seq_len == 0 or dim == 0:
        return torch.empty((bsz, seq_len, dim), dtype=out_dtype, device=poles_unit.device)
    if w_numel == 0:
        return torch.zeros((bsz, seq_len, dim), dtype=out_dtype, device=poles_unit.device)

    lags_tup = tuple(int(x) for x in wave_lags)
    is_default_3: bool = lags_tup == (1, 2, 3)
    use_sub_wrap: bool = wrap_dim > 0 and wrap_dim < dim and (dim % wrap_dim == 0)

    if HAS_TRITON and ids.device.type == "cuda" and len(lags_tup) <= 12 and n_poles > 0:
        wrap_mod: int = int(wrap_dim) if use_sub_wrap else dim
        active_lags = []
        active_shifts = []
        active_w_idx = []
        for idx, lag in enumerate(lags_tup, start=1):
            if 0 < lag < seq_len and idx < w_numel:
                sh_raw = (idx * 2) if is_default_3 else (lag * 2)
                active_lags.append(lag)
                active_shifts.append(sh_raw % wrap_mod)
                active_w_idx.append(idx)

        n_act: int = len(active_lags)
        w_f32 = _as_dev_dtype_c(ngram_weights, ids.device, torch.float32).reshape(-1)
        padded_lags = active_lags + [1] * (12 - n_act)
        padded_shifts = active_shifts + [0] * (12 - n_act)
        padded_w_idx = active_w_idx + [0] * (12 - n_act)
        ids_c = ids.contiguous()
        poles_c = _as_dev_dtype_c(poles_unit, ids.device, torch.float32)
        out_f32 = torch.empty((bsz, seq_len, dim), dtype=torch.float32, device=ids.device)

        block_bt = 8
        block_d = min(128, _next_pow2_int(dim, min_val=16))
        grid = ((bsz * seq_len + block_bt - 1) // block_bt, (dim + block_d - 1) // block_d)
        _multiscale_wave_superpose_triton_kernel[grid](
            ids_c,
            poles_c,
            w_f32,
            out_f32,
            bsz,
            seq_len,
            dim,
            n_poles,
            N_LAGS=n_act,
            USE_SUB_WRAP=use_sub_wrap,
            WRAP_MOD=wrap_mod,
            LAG_1=padded_lags[0],
            SH_1=padded_shifts[0],
            W_1=padded_w_idx[0],
            LAG_2=padded_lags[1],
            SH_2=padded_shifts[1],
            W_2=padded_w_idx[1],
            LAG_3=padded_lags[2],
            SH_3=padded_shifts[2],
            W_3=padded_w_idx[2],
            LAG_4=padded_lags[3],
            SH_4=padded_shifts[3],
            W_4=padded_w_idx[3],
            LAG_5=padded_lags[4],
            SH_5=padded_shifts[4],
            W_5=padded_w_idx[4],
            LAG_6=padded_lags[5],
            SH_6=padded_shifts[5],
            W_6=padded_w_idx[5],
            LAG_7=padded_lags[6],
            SH_7=padded_shifts[6],
            W_7=padded_w_idx[6],
            LAG_8=padded_lags[7],
            SH_8=padded_shifts[7],
            W_8=padded_w_idx[7],
            LAG_9=padded_lags[8],
            SH_9=padded_shifts[8],
            W_9=padded_w_idx[8],
            LAG_10=padded_lags[9],
            SH_10=padded_shifts[9],
            W_10=padded_w_idx[9],
            LAG_11=padded_lags[10],
            SH_11=padded_shifts[10],
            W_11=padded_w_idx[10],
            LAG_12=padded_lags[11],
            SH_12=padded_shifts[11],
            W_12=padded_w_idx[11],
            BLOCK_BT=block_bt,
            BLOCK_D=block_d,
        )
        return out_f32.to(out_dtype)

    w_flat = ngram_weights.reshape(-1)
    acc = w_flat[0] * poles_unit[ids]
    for idx, lag in enumerate(lags_tup, start=1):
        if seq_len <= lag or lag <= 0 or idx >= w_numel:
            continue
        shift_ch = (idx * 2) if is_default_3 else (lag * 2)
        if use_sub_wrap:
            p_rot = torch.roll(poles_unit.view(poles_unit.shape[0], -1, wrap_dim), shifts=shift_ch, dims=-1).reshape_as(
                poles_unit
            )
        else:
            p_rot = torch.roll(poles_unit, shifts=shift_ch, dims=-1)
        acc[:, lag:, :] = acc[:, lag:, :] + w_flat[idx] * p_rot[ids[:, :-lag]]
    return acc


@torch.no_grad()
def riemannian_muon_2d_step_triton(
    p: torch.Tensor,
    g: torch.Tensor,
    buf: torch.Tensor,
    lr: float,
    mom: float,
    ns_steps: int = 5,
) -> bool:
    """Fused `@triton.jit` RiemannianMuon 2D step (`sm_75` `BLOCK_I<=512` & `FP16`/`BF16` TC safe!)."""
    if not (HAS_TRITON and p.device.type == "cuda" and p.ndim == 2 and p.dtype == torch.float32):
        return False
    out_dim: int = int(p.shape[0])
    in_dim: int = int(p.shape[1])
    if in_dim < 4 or in_dim > 4096 or out_dim * in_dim < 16384:
        return False
    if not (p.is_contiguous() and g.is_contiguous() and buf.is_contiguous()):
        return False

    dev = p.device
    tc_dt = _cuda_tc_dtype(dev)
    out_is_bf16: bool = tc_dt == torch.bfloat16
    max_block_i: int = 1024 if out_is_bf16 else 512
    p2_i: int = _next_pow2_int(in_dim, min_val=16)
    block_i: int = min(p2_i, max_block_i)
    single_tile: bool = in_dim <= block_i
    n_warps: int = 2 if block_i <= 128 else 4

    v_tc = torch.empty((out_dim, in_dim), dtype=tc_dt, device=dev)
    row_nrm_s = torch.empty((out_dim,), dtype=torch.float32, device=dev)
    row_exp = torch.empty((out_dim,), dtype=torch.int32, device=dev)

    _muon_pre_ns_triton_kernel[(out_dim,)](
        p,
        g,
        buf,
        v_tc,
        row_nrm_s,
        row_exp,
        in_dim,
        float(mom),
        OUT_IS_BF16=out_is_bf16,
        SINGLE_TILE=single_tile,
        BLOCK_I=block_i,
        num_warps=n_warps,
    )

    from scar_field.e8_lattice import _cuda_tc_gemm_f32

    a_ns, b_ns, c_ns = (3.4445, -4.7750, 2.0315)
    nz = row_nrm_s > 0.0
    has_nz = nz.any()
    mat_exp = torch.where(nz, row_exp, torch.full_like(row_exp, -1000)).max()
    rel_exp_raw = row_exp - mat_exp
    active_row = nz & (rel_exp_raw >= -250)
    rel_exp = rel_exp_raw.clamp(min=-250, max=0)
    re1 = torch.div(rel_exp, 2, rounding_mode="floor")
    re2 = rel_exp - re1
    rs1 = torch.where(active_row, ((127 + re1).clamp(1, 254).to(torch.int32) << 23).view(torch.float32), 0.0)
    rs2 = ((127 + re2).clamp(1, 254).to(torch.int32) << 23).view(torch.float32)
    row_nrm_rel = torch.where(active_row, (row_nrm_s * rs1) * rs2, torch.zeros_like(row_nrm_s))
    frob_s = torch.sqrt((row_nrm_rel * row_nrm_rel).sum().clamp(min=1e-16))
    xb_f32 = ((v_tc.float() * rs1.unsqueeze(1)) * rs2.unsqueeze(1)) / frob_s
    xb_base = torch.where(has_nz, xb_f32, torch.zeros_like(xb_f32))

    transposed: bool = out_dim > in_dim
    xb = xb_base.T.contiguous() if transposed else xb_base
    for _ in range(int(ns_steps)):
        xx_t = _cuda_tc_gemm_f32(xb, xb.T, a_is_2e_scaled=True, b_is_bounded=True)
        xx_t2 = _cuda_tc_gemm_f32(xx_t, xx_t, a_is_2e_scaled=True, b_is_bounded=True)
        b_mat = b_ns * xx_t + c_ns * xx_t2
        xb = a_ns * xb + _cuda_tc_gemm_f32(b_mat, xb, a_is_2e_scaled=True, b_is_bounded=True)
    u_tc = (
        (xb.T.contiguous() if transposed else xb.contiguous()).clamp(-_FP16_MAX, _FP16_MAX).to(tc_dt)
        if not out_is_bf16
        else (xb.T.contiguous() if transposed else xb.contiguous()).to(tc_dt)
    )

    _muon_post_retract_triton_kernel[(out_dim,)](
        p,
        u_tc,
        in_dim,
        float(lr),
        SINGLE_TILE=single_tile,
        BLOCK_I=block_i,
        num_warps=n_warps,
    )
    return True


# ---------------------------------------------------------------------------
# `P0.1` Fused Saddle-Probe & Squash-UV Backward Wrappers
# ---------------------------------------------------------------------------


@torch.no_grad()
def triton_squash_uv_norm_2e_bwd(
    gu_s: torch.Tensor,
    gv_s: torch.Tensor,
    uv_base: torch.Tensor,
    inv_1p: torch.Tensor,
    e_tot: Optional[torch.Tensor] = None,
    iz_tot: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Fused 1-launch `@triton.jit` backward of `squash_uv_norm_2e` (`0 B` `[N, 2, D, rb]` intermediates!)."""
    if not (HAS_TRITON and gu_s.device.type == "cuda"):
        return None
    n_rows: int = int(gu_s.shape[0])
    d_dim: int = int(gu_s.shape[1])
    rb: int = int(gu_s.shape[2])
    dev = gu_s.device
    if gu_s.numel() == 0 or n_rows == 0 or d_dim == 0 or rb == 0:
        return torch.zeros((n_rows, 2, d_dim, rb), dtype=torch.float32, device=dev)

    guf = _as_f32_c(gu_s)
    gvf = _as_dev_dtype_c(gv_s, dev, torch.float32)
    uvf = _as_dev_dtype_c(uv_base, dev, torch.float32)
    invf = _as_dev_dtype_c(inv_1p, dev, torch.float32)
    has_sc: bool = (e_tot is not None) and (iz_tot is not None)
    if has_sc:
        assert e_tot is not None and iz_tot is not None
        et_buf = _as_dev_dtype_c(e_tot, dev, torch.int32).reshape(n_rows)
        iz_buf = _as_dev_dtype_c(iz_tot, dev, torch.uint8).reshape(n_rows)
    else:
        et_buf = _get_dummy_1(dev, torch.int32)
        iz_buf = _get_dummy_1(dev, torch.uint8)

    out_raw = torch.empty((n_rows, 2, d_dim, rb), dtype=torch.float32, device=dev)
    max_bd: int = 1024 if _cuda_is_sm80_plus(dev) else 512
    p2_d: int = _next_pow2_int(d_dim, min_val=16)
    block_d: int = min(p2_d, max_bd)
    single_tile: bool = d_dim <= block_d
    n_warps: int = 2 if block_d <= 128 else 4
    total_lines: int = n_rows * 2 * rb

    _squash_uv_norm_2e_bwd_triton_kernel[(total_lines,)](
        guf.reshape(-1),
        gvf.reshape(-1),
        uvf.reshape(-1),
        invf.reshape(-1),
        et_buf,
        iz_buf,
        out_raw.reshape(-1),
        n_rows,
        d_dim,
        rb,
        float(_FLT32_MAX),
        HAS_SCALE=has_sc,
        SINGLE_TILE=single_tile,
        BLOCK_D=block_d,
        num_warps=n_warps,
    )
    return out_raw


@torch.no_grad()
def triton_saddle_probe_uv_bwd(
    h_rep: torch.Tensor,
    g_rep: torch.Tensor,
    dt_all: Union[float, torch.Tensor],
    uv_base: torch.Tensor,
    inv_1p: Optional[torch.Tensor] = None,
    dots: Optional[torch.Tensor] = None,
    e_tot: Optional[torch.Tensor] = None,
    iz_tot: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Fused 1-launch `@triton.jit` saddle-probe UV adjoint (`0 B` `[N, 2, D, rb]` intermediates!).

    Supports both:
      - Direct 4-arg call `triton_saddle_probe_uv_bwd(h_rep, g_rep, dt_all, uv_raw)` where `inv_1p is None`:
        interprets `uv_base` as raw un-squashed `uv_raw` (`[N, 2, D, rb]`) and fuses `2^E`-safe squashing
        `(uv_raw / sqrt(1 + ||uv_raw||_2^2), 1 / sqrt(1 + ||uv_raw||_2^2))`, `2^E` row scaling, inner products
        `dots`, outer products, tangent pullback, and `2^{e_tot}` unscaling in 1 launch (`0` cancellation up to `±FLT_MAX`).
      - Pre-squashed/pre-scaled dispatch from `msl_saddle_probe_uv_bwd` passing `uv_base, inv_1p, dots, e_tot, iz_tot`.
    """
    if not (HAS_TRITON and h_rep.device.type == "cuda"):
        return None
    if uv_base.ndim != 4:
        return None
    n_rows: int = int(h_rep.shape[0])
    d_dim: int = int(h_rep.shape[1])
    rb: int = int(uv_base.shape[-1])
    dev = h_rep.device
    if n_rows == 0 or d_dim == 0 or rb == 0:
        return torch.zeros((n_rows, 2, d_dim, rb), dtype=torch.float32, device=dev)

    hf_c = _as_f32_c(h_rep)
    gf_c = _as_dev_dtype_c(g_rep, dev, torch.float32)
    uv_c = _as_dev_dtype_c(uv_base, dev, torch.float32)

    if isinstance(dt_all, torch.Tensor):
        dt_t = _as_dev_dtype_c(dt_all, dev, torch.float32)
        if dt_t.numel() == 1:
            dt_mode = 1
            dt_const = 0.0
            dt_ptr = dt_t.reshape(1)
        elif dt_t.numel() == n_rows:
            dt_mode = 2
            dt_const = 0.0
            dt_ptr = dt_t.reshape(n_rows)
        else:
            return None
    else:
        dt_mode = 0
        dt_const = float(dt_all)
        dt_ptr = _get_dummy_1(dev, torch.float32)

    pre_scaled: bool = (dots is not None) and (e_tot is not None) and (iz_tot is not None)
    if pre_scaled:
        assert dots is not None and e_tot is not None and iz_tot is not None
        dots_buf = _as_dev_dtype_c(dots, dev, torch.float32).reshape(-1)
        et_buf = _as_dev_dtype_c(e_tot, dev, torch.int32).reshape(n_rows)
        iz_buf = _as_dev_dtype_c(iz_tot, dev, torch.uint8).reshape(n_rows)
    else:
        dots_buf = _get_dummy_1(dev, torch.float32)
        et_buf = _get_dummy_1(dev, torch.int32)
        iz_buf = _get_dummy_1(dev, torch.uint8)

    has_inv1p: bool = inv_1p is not None
    inv_buf = (
        _as_dev_dtype_c(inv_1p, dev, torch.float32).reshape(-1)
        if inv_1p is not None
        else _get_dummy_1(dev, torch.float32)
    )

    out_raw = torch.empty((n_rows, 2, d_dim, rb), dtype=torch.float32, device=dev)
    max_bd: int = 1024 if _cuda_is_sm80_plus(dev) else 512
    p2_d: int = _next_pow2_int(d_dim, min_val=16)
    block_d: int = min(p2_d, max_bd)
    single_tile: bool = d_dim <= block_d
    n_warps: int = 2 if block_d <= 128 else 4

    _saddle_probe_uv_bwd_triton_kernel[(n_rows, rb)](
        hf_c.reshape(-1),
        gf_c.reshape(-1),
        dots_buf,
        dt_ptr,
        uv_c.reshape(-1),
        inv_buf,
        et_buf,
        iz_buf,
        out_raw.reshape(-1),
        n_rows,
        d_dim,
        rb,
        dt_const,
        float(_FLT32_MAX),
        DT_MODE=dt_mode,
        PRE_SCALED=pre_scaled,
        HAS_INV1P=has_inv1p,
        SINGLE_TILE=single_tile,
        BLOCK_D=block_d,
        num_warps=n_warps,
    )
    return out_raw


# ---------------------------------------------------------------------------
# `P1.1` Zero-Sync CUDA LinAlg Wrappers (`0` `torch.linalg.*`, `0` cuSOLVER syncs)
# ---------------------------------------------------------------------------


@torch.no_grad()
def triton_jacobi_eigh_sym(
    gram: torch.Tensor,
    n_sweeps: int = 10,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Single-launch `@triton.jit` cyclic Jacobi symmetric eigensolver (`1 <= k <= 64`, `0` cuSOLVER syncs)."""
    if not (HAS_TRITON and gram.device.type == "cuda" and gram.ndim >= 2):
        return None
    k_dim: int = int(gram.shape[-1])
    if int(gram.shape[-2]) != k_dim or k_dim < 1 or k_dim > 64:
        return None
    orig_dtype = gram.dtype
    dev = gram.device
    if gram.numel() == 0:
        return torch.empty((*gram.shape[:-2], 0), dtype=orig_dtype, device=dev), torch.empty_like(gram)

    sweeps: int = int(n_sweeps) if int(n_sweeps) > 0 else (10 if k_dim <= 32 else 12)
    gf = _as_f32_c(gram)
    b_cnt: int = int(gf.numel() // (k_dim * k_dim))
    evals_raw = torch.empty((b_cnt, k_dim), dtype=torch.float32, device=dev)
    evecs_raw = torch.empty((b_cnt, k_dim, k_dim), dtype=torch.float32, device=dev)

    k_even: int = k_dim + (k_dim & 1)
    k_pad: int = _next_pow2_int(k_even, min_val=16)
    n_warps: int = 2 if k_pad <= 16 else 4

    _jacobi_eigh_sym_k64_triton_kernel[(b_cnt,)](
        gf.reshape(b_cnt, k_dim, k_dim),
        evals_raw,
        evecs_raw,
        k_dim,
        sweeps,
        K_PAD=k_pad,
        num_warps=n_warps,
    )
    order = torch.argsort(evals_raw, dim=-1, descending=True)
    evals_desc = torch.gather(evals_raw, -1, order)
    evecs_desc = torch.gather(evecs_raw, -1, order.unsqueeze(-2).expand(b_cnt, k_dim, k_dim))
    lead = gram.shape[:-2]
    return evals_desc.reshape(*lead, k_dim).to(orig_dtype), evecs_desc.reshape(*lead, k_dim, k_dim).to(orig_dtype)


@torch.no_grad()
def triton_qr_mgs2_k64(
    z: torch.Tensor,
    fb_cols: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Single-launch `@triton.jit` `2^E` MGS column orthonormalization (`1 <= k <= 64, m >= k`, `0` syncs)."""
    if not (HAS_TRITON and z.device.type == "cuda" and z.ndim >= 2):
        return None
    rows: int = int(z.shape[-2])
    cols: int = int(z.shape[-1])
    if rows < cols or cols < 1 or cols > 64:
        return None
    if z.numel() == 0:
        return z.clone()

    orig_dtype = z.dtype
    dev = z.device
    mf = _as_f32_c(z)
    b_cnt: int = int(mf.numel() // (rows * cols))
    q_out = torch.empty((b_cnt, rows, cols), dtype=torch.float32, device=dev)
    has_fb: bool = fb_cols is not None
    fb_buf = (
        _as_dev_dtype_c(fb_cols, dev, torch.float32).reshape(b_cnt, rows, cols)
        if fb_cols is not None
        else _get_dummy_1(dev, torch.float32)
    )
    dummy_r = _get_dummy_1(dev, torch.float32)

    max_br: int = 1024 if _cuda_is_sm80_plus(dev) else 512
    p2_r: int = _next_pow2_int(rows, min_val=16)
    block_r: int = min(p2_r, max_br)
    single_tile: bool = rows <= block_r
    n_warps: int = 2 if block_r <= 128 else 4

    _qr_mgs2_k64_triton_kernel[(b_cnt,)](
        mf.reshape(b_cnt, rows, cols),
        fb_buf,
        q_out,
        dummy_r,
        rows,
        cols,
        HAS_FB=has_fb,
        WRITE_R=False,
        SINGLE_TILE=single_tile,
        BLOCK_R=block_r,
        num_warps=n_warps,
    )
    return q_out.reshape(z.shape).to(orig_dtype)


@torch.no_grad()
def triton_qr_factorize_k64(
    mat: torch.Tensor,
    mode: str = "reduced",
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused `@triton.jit` `2^E`-scaled QR factorization (`1 <= k <= 64, m >= k`, `mode in ('reduced', 'q', 'r')`)."""
    if not (HAS_TRITON and mat.device.type == "cuda" and mat.ndim >= 2):
        return None
    if mode not in ("reduced", "q", "r"):
        return None
    rows: int = int(mat.shape[-2])
    cols: int = int(mat.shape[-1])
    if rows < cols or cols < 1 or cols > 64:
        return None

    orig_dtype = mat.dtype
    dev = mat.device
    lead = mat.shape[:-2]
    if mat.numel() == 0:
        if mode == "q":
            return torch.eye(rows, cols, dtype=orig_dtype, device=dev), torch.empty((0,), dtype=orig_dtype, device=dev)
        if mode == "r":
            return torch.empty((0,), dtype=orig_dtype, device=dev), torch.zeros(
                (*lead, cols, cols), dtype=orig_dtype, device=dev
            )
        return (
            torch.eye(rows, cols, dtype=orig_dtype, device=dev),
            torch.zeros((*lead, cols, cols), dtype=orig_dtype, device=dev),
        )

    if mode == "q":
        q_only = triton_qr_mgs2_k64(mat)
        if q_only is None:
            return None
        return q_only, torch.empty((0,), dtype=orig_dtype, device=dev)

    mf = _as_f32_c(mat)
    b_cnt: int = int(mf.numel() // (rows * cols))
    q_out = torch.empty((b_cnt, rows, cols), dtype=torch.float32, device=dev)
    dummy_fb = _get_dummy_1(dev, torch.float32)

    max_br: int = 1024 if _cuda_is_sm80_plus(dev) else 512
    p2_r: int = _next_pow2_int(rows, min_val=16)
    block_r: int = min(p2_r, max_br)
    single_tile: bool = rows <= block_r
    n_warps: int = 2 if block_r <= 128 else 4

    if single_tile:
        r_out = torch.empty((b_cnt, cols, cols), dtype=torch.float32, device=dev)
        _qr_mgs2_k64_triton_kernel[(b_cnt,)](
            mf.reshape(b_cnt, rows, cols),
            dummy_fb,
            q_out,
            r_out,
            rows,
            cols,
            HAS_FB=False,
            WRITE_R=True,
            SINGLE_TILE=True,
            BLOCK_R=block_r,
            num_warps=n_warps,
        )
        if mode == "r":
            return torch.empty((0,), dtype=orig_dtype, device=dev), r_out.reshape(*lead, cols, cols).to(orig_dtype)
        return q_out.reshape(*lead, rows, cols).to(orig_dtype), r_out.reshape(*lead, cols, cols).to(orig_dtype)

    _qr_mgs2_k64_triton_kernel[(b_cnt,)](
        mf.reshape(b_cnt, rows, cols),
        dummy_fb,
        q_out,
        dummy_fb,
        rows,
        cols,
        HAS_FB=False,
        WRITE_R=False,
        SINGLE_TILE=False,
        BLOCK_R=block_r,
        num_warps=n_warps,
    )
    m_3d = mf.reshape(b_cnt, rows, cols)
    m_fin = torch.where(torch.isfinite(m_3d), m_3d, torch.zeros_like(m_3d))
    amax_c = m_fin.abs().amax(dim=-2, keepdim=True)
    iz_c = amax_c == 0.0
    is_sub = (amax_c > 0.0) & (amax_c < 1.17549435e-38)
    boost = torch.where(is_sub, 18446744073709551616.0, 1.0)
    amax_n = (amax_c * boost).contiguous()
    exp_bits = (amax_n.view(torch.int32) >> 23) & 0xFF
    valid = (amax_n > 0.0) & (exp_bits > 0) & (exp_bits < 255)
    e_col = torch.where(valid, exp_bits - 127 - torch.where(is_sub, 64, 0), 0).to(torch.int32)
    neg_e1 = torch.div(-e_col, 2, rounding_mode="floor")
    neg_e2 = -e_col - neg_e1
    s1_in = ((127 + neg_e1).clamp(1, 254).to(torch.int32) << 23).view(torch.float32)
    s2_in = ((127 + neg_e2).clamp(1, 254).to(torch.int32) << 23).view(torch.float32)
    m_col_sc = torch.where(iz_c, torch.zeros_like(m_fin), (m_fin * s1_in) * s2_in)
    r_sc = torch.triu(torch.bmm(q_out.transpose(-2, -1), m_col_sc))
    pos_e1 = torch.div(e_col, 2, rounding_mode="floor")
    pos_e2 = e_col - pos_e1
    s1_out = ((127 + pos_e1).clamp(1, 254).to(torch.int32) << 23).view(torch.float32)
    s2_out = ((127 + pos_e2).clamp(1, 254).to(torch.int32) << 23).view(torch.float32)
    r_out_m = torch.where(iz_c, torch.zeros_like(r_sc), ((r_sc * s1_out) * s2_out)).clamp(-_FLT32_MAX, _FLT32_MAX)
    if mode == "r":
        return torch.empty((0,), dtype=orig_dtype, device=dev), r_out_m.reshape(*lead, cols, cols).to(orig_dtype)
    return q_out.reshape(*lead, rows, cols).to(orig_dtype), r_out_m.reshape(*lead, cols, cols).to(orig_dtype)


@torch.no_grad()
def triton_one_sided_jacobi_svd_k64(
    r0: torch.Tensor,
    n_sweeps: int = 12,
) -> Optional[torch.Tensor]:
    """Single-launch `@triton.jit` One-Sided Hestenes-Jacobi right singular basis `v_raw` (`1 <= n <= 128`)."""
    if not (HAS_TRITON and r0.device.type == "cuda" and r0.ndim == 2):
        return None
    r_rows: int = int(r0.shape[0])
    n_cols: int = int(r0.shape[1])
    if r_rows < 1 or n_cols < 1 or n_cols > 128:
        return None

    orig_dtype = r0.dtype
    dev = r0.device
    if n_cols == 1:
        return torch.ones((1, 1), dtype=orig_dtype, device=dev)

    sweeps: int = int(n_sweeps) if int(n_sweeps) > 0 else (8 if n_cols <= 16 else (12 if n_cols <= 64 else 14))
    rf = _as_f32_c(r0)
    n_pad: int = n_cols + (n_cols & 1)
    half_n: int = n_pad // 2

    r_pad: int = min(128, _next_pow2_int(r_rows, min_val=16))
    n_pad_pow2: int = _next_pow2_int(n_pad, min_val=16)
    half_pad: int = _next_pow2_int(half_n, min_val=4)
    single_r_tile: bool = r_rows <= r_pad
    n_warps: int = 4 if (r_pad * half_pad <= 2048) else 8

    b_work = torch.empty((r_rows, n_pad), dtype=torch.float32, device=dev)
    v_work = torch.empty((n_pad, n_pad), dtype=torch.float32, device=dev)
    v_out = torch.empty((n_cols, n_cols), dtype=torch.float32, device=dev)

    _one_sided_jacobi_svd_triton_kernel[(1,)](
        rf,
        b_work,
        v_work,
        v_out,
        r_rows,
        n_cols,
        n_pad,
        sweeps,
        R_PAD=r_pad,
        N_PAD_POW2=n_pad_pow2,
        HALF_PAD=half_pad,
        SINGLE_R_TILE=single_r_tile,
        num_warps=n_warps,
    )
    return v_out.to(orig_dtype)


@torch.no_grad()
def triton_unit_tril_inv_k64(
    l_mat: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Single-launch `@triton.jit` exact `(I + tril(l_mat, -1))^{-1}` (`1 <= k <= 64`, 2D/3D/ND)."""
    if not (HAS_TRITON and l_mat.device.type == "cuda" and l_mat.ndim >= 2):
        return None
    k_dim: int = int(l_mat.shape[-1])
    if int(l_mat.shape[-2]) != k_dim or k_dim < 1 or k_dim > 64:
        return None
    if l_mat.numel() == 0:
        return l_mat.clone()
    orig_dtype = l_mat.dtype
    dev = l_mat.device
    if k_dim == 1:
        return torch.ones_like(l_mat)

    lf = _as_f32_c(l_mat)
    b_cnt: int = int(lf.numel() // (k_dim * k_dim))
    out = torch.empty((b_cnt, k_dim, k_dim), dtype=torch.float32, device=dev)
    k_pad: int = _next_pow2_int(k_dim, min_val=16)
    n_warps: int = 2 if k_pad <= 16 else 4

    _unit_tril_inv_k64_triton_kernel[(b_cnt,)](
        lf.reshape(b_cnt, k_dim, k_dim),
        out,
        k_dim,
        K_PAD=k_pad,
        num_warps=n_warps,
    )
    return out.reshape(l_mat.shape).to(orig_dtype)


# ---------------------------------------------------------------------------
# `P1.2` + `P2.2` Fused Cayley Woodbury Step & Derivative Wrappers (`r <= 16`)
# ---------------------------------------------------------------------------


def _launch_cayley_woodbury_triton(
    x: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    dt: Union[float, torch.Tensor],
    step_mask: Optional[torch.Tensor],
    compute_deriv: bool,
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    if not (HAS_TRITON and x.device.type == "cuda" and u.ndim >= 2 and v.ndim >= 2):
        return None
    r_rank: int = int(u.shape[-1])
    if r_rank < 1 or r_rank > 16 or x.numel() == 0 or int(v.shape[-1]) != r_rank:
        return None
    d_dim: int = int(x.shape[-1])
    n_rows: int = int(x.numel() // d_dim) if d_dim > 0 else 0
    if d_dim == 0 or n_rows == 0:
        return None

    orig_dtype = x.dtype
    dev = x.device
    xf = _as_f32_c(x)
    target_uv_shape = (*x.shape, r_rank)
    uv_shared: bool = (u.shape == (d_dim, r_rank)) and (v.shape == (d_dim, r_rank))
    if uv_shared:
        uf = _as_dev_dtype_c(u, dev, torch.float32)
        vf = _as_dev_dtype_c(v, dev, torch.float32)
    else:
        u_exp = u.expand(target_uv_shape) if u.shape != target_uv_shape else u
        v_exp = v.expand(target_uv_shape) if v.shape != target_uv_shape else v
        uf = _as_dev_dtype_c(u_exp, dev, torch.float32)
        vf = _as_dev_dtype_c(v_exp, dev, torch.float32)

    lead_shape = x.shape[:-1]
    if isinstance(dt, torch.Tensor):
        dt_t = dt.detach().to(device=dev, dtype=torch.float32)
        if dt_t.numel() == 1:
            dt_mode = 1
            dt_const = 0.0
            dt_ptr = dt_t.contiguous().reshape(1)
        elif dt_t.numel() == n_rows:
            dt_mode = 2
            dt_const = 0.0
            dt_ptr = dt_t.contiguous().reshape(n_rows)
        else:
            if dt_t.ndim == x.ndim and dt_t.shape[-1] == 1:
                dt_t = dt_t.squeeze(-1)
            dt_ptr = dt_t.expand(lead_shape).contiguous().reshape(n_rows)
            dt_mode = 2
            dt_const = 0.0
    else:
        dt_mode = 0
        dt_const = float(dt)
        dt_ptr = _get_dummy_1(dev, torch.float32)

    if step_mask is not None:
        mk_t = step_mask.detach().to(device=dev, dtype=torch.float32)
        if mk_t.numel() == 1:
            mask_mode = 1
            mask_ptr = mk_t.contiguous().reshape(1)
        elif mk_t.numel() == n_rows:
            mask_mode = 2
            mask_ptr = mk_t.contiguous().reshape(n_rows)
        else:
            if mk_t.ndim == x.ndim and mk_t.shape[-1] == 1:
                mk_t = mk_t.squeeze(-1)
            mask_ptr = mk_t.expand(lead_shape).contiguous().reshape(n_rows)
            mask_mode = 2
    else:
        mask_mode = 0
        mask_ptr = _get_dummy_1(dev, torch.float32)

    y_out = torch.empty(x.shape, dtype=torch.float32, device=dev)
    dy_out = (
        torch.empty(x.shape, dtype=torch.float32, device=dev)
        if compute_deriv
        else _get_dummy_1(dev, torch.float32)
    )

    m_dot: int = 16 if (2 * r_rank <= 16) else 32
    p2_d: int = _next_pow2_int(d_dim, min_val=16)
    block_d: int = min(p2_d, 64)
    single_d_tile: bool = d_dim <= block_d
    n_warps: int = 2 if (block_d <= 32 and m_dot <= 16) else 4

    _cayley_woodbury_triton_kernel[(n_rows,)](
        xf.reshape(n_rows, d_dim),
        uf.reshape(d_dim, r_rank) if uv_shared else uf.reshape(n_rows, d_dim, r_rank),
        vf.reshape(d_dim, r_rank) if uv_shared else vf.reshape(n_rows, d_dim, r_rank),
        dt_ptr,
        mask_ptr,
        y_out.reshape(n_rows, d_dim),
        dy_out.reshape(n_rows, d_dim) if compute_deriv else dy_out,
        d_dim,
        r_rank,
        dt_const,
        DT_MODE=dt_mode,
        MASK_MODE=mask_mode,
        UV_SHARED=uv_shared,
        COMPUTE_DERIV=compute_deriv,
        SINGLE_D_TILE=single_d_tile,
        BLOCK_D=block_d,
        M_DOT=m_dot,
        num_warps=n_warps,
    )
    y_ret = y_out.to(orig_dtype)
    dy_ret = dy_out.to(orig_dtype) if compute_deriv else None
    return y_ret, dy_ret


@torch.no_grad()
def triton_cayley_woodbury_step(
    x: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    dt: Union[float, torch.Tensor],
    step_mask: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Fused 1-launch `@triton.jit` rank-`2r` Cayley Woodbury step (`1 <= r <= 16`) with Zero-Sync `step_mask` skip."""
    res = _launch_cayley_woodbury_triton(x, u, v, dt, step_mask, compute_deriv=False)
    if res is None:
        return None
    return res[0]


@torch.no_grad()
def triton_cayley_woodbury_deriv_step(
    x: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    dt: Union[float, torch.Tensor],
    step_mask: Optional[torch.Tensor] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused 1-launch `@triton.jit` rank-`2r` Cayley Woodbury step + scale/gate derivative `(y, dy)` (`1 <= r <= 16`)."""
    res = _launch_cayley_woodbury_triton(x, u, v, dt, step_mask, compute_deriv=True)
    if res is None or res[1] is None:
        return None
    return res[0], res[1]


# ---------------------------------------------------------------------------
# `P2.1` `2^E` Unit-Row, Riemannian Exp-Retract & `C^1` Cap Wrappers
# ---------------------------------------------------------------------------


@torch.no_grad()
def triton_unit_rows_2e_fwd(
    x: torch.Tensor,
    eps: float = 1e-12,
    sanitize_nonfinite: bool = True,
    zero_norm_eps: bool = False,
    write_norm: bool = True,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Single-launch `@triton.jit` Sterbenz-Dekker `2^E` row unit-sphere projection `(unit_x, norm_x)`."""
    if not (HAS_TRITON and x.device.type == "cuda" and x.ndim >= 1):
        return None
    orig_dtype = x.dtype
    if orig_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    if x.numel() == 0:
        return x.clone(), x.new_empty((*x.shape[:-1], 1))

    xf = _as_f32_c(x)
    dev = xf.device
    d_dim: int = int(xf.shape[-1])
    n_rows: int = int(xf.numel() // d_dim)
    lead = x.shape[:-1]
    u_out = torch.empty(x.shape, dtype=torch.float32, device=dev)
    nrm_out = (
        torch.empty((*lead, 1), dtype=torch.float32, device=dev)
        if write_norm
        else _get_dummy_1(dev, torch.float32)
    )

    fmax = float(torch.finfo(orig_dtype).max)
    max_bd: int = 1024 if _cuda_is_sm80_plus(dev) else 512
    p2_d: int = _next_pow2_int(d_dim, min_val=16)
    block_d: int = min(p2_d, max_bd)
    single_tile: bool = d_dim <= block_d
    n_warps: int = 2 if block_d <= 128 else 4

    _unit_rows_2e_fwd_triton_kernel[(n_rows,)](
        xf.reshape(n_rows, d_dim),
        u_out.reshape(n_rows, d_dim),
        nrm_out.reshape(n_rows) if write_norm else nrm_out,
        d_dim,
        float(eps),
        fmax,
        WRITE_NORM=write_norm,
        SANITIZE_NF=sanitize_nonfinite,
        ZERO_NORM_EPS=zero_norm_eps,
        SINGLE_TILE=single_tile,
        BLOCK_D=block_d,
        num_warps=n_warps,
    )
    if orig_dtype == torch.float32:
        return u_out, nrm_out
    return u_out.to(orig_dtype), (nrm_out.to(orig_dtype) if write_norm else nrm_out)


@torch.no_grad()
def triton_unit_rows_2e_bwd(
    x: torch.Tensor,
    g_u: torch.Tensor,
    eps: float = 1e-12,
    g_exp: Optional[torch.Tensor] = None,
    sanitize_nonfinite: bool = False,
) -> Optional[torch.Tensor]:
    """Single-launch `@triton.jit` Sterbenz-Dekker `2^E` degree-(-1) Riemannian sphere tangent pullback."""
    if not (HAS_TRITON and x.device.type == "cuda" and x.ndim >= 1):
        return None
    orig_dtype = x.dtype
    if orig_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    if x.numel() == 0:
        return torch.zeros_like(x)

    xf = _as_f32_c(x)
    dev = xf.device
    gf = _as_dev_dtype_c(g_u, dev, torch.float32)
    d_dim: int = int(xf.shape[-1])
    n_rows: int = int(xf.numel() // d_dim)
    out_flat = torch.empty((n_rows, d_dim), dtype=torch.float32, device=dev)

    has_ge: bool = g_exp is not None
    if g_exp is not None:
        ge_t = _as_dev_dtype_c(g_exp, dev, torch.int32)
        if ge_t.numel() == 1:
            ge_buf = ge_t.reshape(1)
            ge_per_row = False
        else:
            lead_shape = (*x.shape[:-1], 1)
            if ge_t.ndim == x.ndim - 1 and ge_t.shape == x.shape[:-1]:
                ge_buf = ge_t.reshape(n_rows)
            elif ge_t.shape == (n_rows,) or ge_t.shape == (n_rows, 1):
                ge_buf = ge_t.reshape(n_rows)
            else:
                ge_buf = ge_t.expand(lead_shape).contiguous().reshape(n_rows)
            ge_per_row = n_rows > 1
    else:
        ge_buf = _get_dummy_1(dev, torch.int32)
        ge_per_row = False

    fmax = float(torch.finfo(orig_dtype).max)
    max_bd: int = 1024 if _cuda_is_sm80_plus(dev) else 512
    p2_d: int = _next_pow2_int(d_dim, min_val=16)
    block_d: int = min(p2_d, max_bd)
    single_tile: bool = d_dim <= block_d
    n_warps: int = 2 if block_d <= 128 else 4

    _unit_rows_2e_bwd_triton_kernel[(n_rows,)](
        xf.reshape(n_rows, d_dim),
        gf.reshape(n_rows, d_dim),
        out_flat,
        ge_buf,
        d_dim,
        float(eps),
        fmax,
        HAS_G_EXP=has_ge,
        SANITIZE_X=sanitize_nonfinite,
        G_EXP_PER_ROW=ge_per_row,
        SINGLE_TILE=single_tile,
        BLOCK_D=block_d,
        num_warps=n_warps,
    )
    out = out_flat.reshape(x.shape)
    return out if orig_dtype == torch.float32 else out.to(orig_dtype)


@torch.no_grad()
def triton_riemannian_exp_retract_2d(
    w: torch.Tensor,
    g: torch.Tensor,
    dt: Union[float, torch.Tensor] = 1.0,
    eps: float = 1e-7,
) -> Optional[torch.Tensor]:
    """Single-launch `@triton.jit` FTZ-safe Riemannian exponential retraction `Exp_{u_0}(dt * g)` onto `S^{D-1}`."""
    if not (HAS_TRITON and w.device.type == "cuda" and w.ndim >= 1):
        return None
    orig_dtype = w.dtype
    if orig_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    if w.numel() == 0:
        return w.clone()

    dev = w.device
    wf = _as_f32_c(w)
    gf = _as_dev_dtype_c(g, dev, torch.float32)
    if wf.shape != gf.shape:
        wf_b, gf_b = torch.broadcast_tensors(wf, gf)
        wf = wf_b.contiguous()
        gf = gf_b.contiguous()
    out_shape = wf.shape
    d_dim: int = int(wf.shape[-1])
    n_rows: int = int(wf.numel() // d_dim)

    if isinstance(dt, torch.Tensor):
        if dt.numel() != 1:
            return None
        dt_is_ptr = True
        dt_const = 0.0
        dt_ptr = _as_dev_dtype_c(dt, dev, torch.float32).reshape(1)
    else:
        dt_is_ptr = False
        dt_const = float(dt)
        dt_ptr = _get_dummy_1(dev, torch.float32)

    out_flat = torch.empty((n_rows, d_dim), dtype=torch.float32, device=dev)
    max_bd: int = 1024 if _cuda_is_sm80_plus(dev) else 512
    p2_d: int = _next_pow2_int(d_dim, min_val=16)
    block_d: int = min(p2_d, max_bd)
    single_tile: bool = d_dim <= block_d
    n_warps: int = 2 if block_d <= 128 else 4

    _riemannian_exp_retract_triton_kernel[(n_rows,)](
        wf.reshape(n_rows, d_dim),
        gf.reshape(n_rows, d_dim),
        out_flat,
        dt_ptr,
        d_dim,
        dt_const,
        float(eps),
        DT_IS_PTR=dt_is_ptr,
        SINGLE_TILE=single_tile,
        BLOCK_D=block_d,
        num_warps=n_warps,
    )
    out = out_flat.reshape(out_shape)
    return out if orig_dtype == torch.float32 else out.to(orig_dtype)


@torch.no_grad()
def triton_c1_cap_post_dot_2e(
    cos_sim_s: torch.Tensor,
    e_hc: torch.Tensor,
    iz_hc: torch.Tensor,
    kappa: torch.Tensor,
) -> Optional[
    Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]
]:
    """Single-launch `@triton.jit` post-GEMM `2^E` spherical cap gating (`gates, pos_m, w_m, denom_m, e_m, pos_f, w_base`)."""
    if not (HAS_TRITON and cos_sim_s.device.type == "cuda" and cos_sim_s.ndim == 2):
        return None
    if cos_sim_s.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    n_r: int = int(cos_sim_s.shape[0])
    m_c: int = int(cos_sim_s.shape[1])
    dev = cos_sim_s.device
    if cos_sim_s.numel() == 0:
        z_nm = torch.zeros((n_r, m_c), dtype=torch.float32, device=dev)
        z_i = torch.zeros((n_r, m_c), dtype=torch.int32, device=dev)
        w_base_0 = 1.0 - _as_dev_dtype_c(kappa, dev, torch.float32).reshape(1, m_c)
        return z_nm, z_nm.clone(), z_nm.clone(), z_nm.clone(), z_i, z_nm.clone(), w_base_0

    cs_c = _as_f32_c(cos_sim_s)
    eh_c = _as_dev_dtype_c(e_hc, dev, torch.int32).reshape(n_r)
    iz_c = _as_dev_dtype_c(iz_hc, dev, torch.uint8).reshape(n_r)
    kap_c = _as_dev_dtype_c(kappa, dev, torch.float32).reshape(m_c)

    gates = torch.empty((n_r, m_c), dtype=torch.float32, device=dev)
    pos_m = torch.empty((n_r, m_c), dtype=torch.float32, device=dev)
    w_m = torch.empty((n_r, m_c), dtype=torch.float32, device=dev)
    denom_m = torch.empty((n_r, m_c), dtype=torch.float32, device=dev)
    e_m = torch.empty((n_r, m_c), dtype=torch.int32, device=dev)
    pos_f = torch.empty((n_r, m_c), dtype=torch.float32, device=dev)
    w_base = 1.0 - kap_c.unsqueeze(0)

    total_elems: int = n_r * m_c
    block_e = 256
    grid = ((total_elems + block_e - 1) // block_e,)
    _c1_cap_post_dot_2e_triton_kernel[grid](
        cs_c.reshape(total_elems),
        eh_c,
        iz_c,
        kap_c,
        gates.reshape(total_elems),
        pos_m.reshape(total_elems),
        w_m.reshape(total_elems),
        denom_m.reshape(total_elems),
        e_m.reshape(total_elems),
        pos_f.reshape(total_elems),
        total_elems,
        m_c,
        BLOCK_E=block_e,
    )
    return gates, pos_m, w_m, denom_m, e_m, pos_f, w_base

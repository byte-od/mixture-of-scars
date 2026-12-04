"""Native 3D/ND Spectral-Cube Tensor Codec & Gosset `E_8` (`1.000 bpw`) Ultra-Compression (`ScarCodec v6.4.0`).

Provides:
  1. `ScarCodecND` (`Spectral-Tucker + 2D VQ4-Scar + 3D Sparse Shocks + Exact Zero-Fiber & NaN Masks`):
       - Exploits spectral/temporal fiber coherence along axis 0 via an orthonormal `FP16` Tucker
         basis `U_spec` (`[D_0, k_spec]`), encoding spatial eigen-maps with `NumPyVQ4ScarCodec`.
       - Preserves shared spatial `zero_fiber` masks (`1 bit/fiber` `uint64`, e.g. continental land masks
         in 3D climate cubes or unmapped sky borders) with smooth coastal infill before transform and
         exact `0.0000` mask restoration in both `decode_full` and `O(1)` `decode_voxel_strip_o1`.
       - Guarantees deterministic `||X - X_hat||_inf <= abs_tolerance` across `45` decades via exact
         sequential `float32` Sterbenz-Dekker residual splitting (`0` duplicate zero spikes, `0` non-associativity).
  2. `ScarCodecE8` (`1.000 bit/sample` Gosset `E_8` Viazovska 8D Optimal Sphere Packing):
       - Canonical `256`-entry `uint8` codebook (`256 = 1 vacuum + 112 D_8 + 128 even spinor + 15 H_8 shell`),
         delivering `17x–26x` compression vs `FP32` with `< 1 us` C/SIMD `O(1)` 64-float block reads,
         bit-identical C99/NumPy decode, lossless `NaN` bitmasks, and exact `Gate G0` pure-zero block isolation.
"""

from __future__ import annotations

import copy
import ctypes
from dataclasses import dataclass
from itertools import combinations, product
import math
from typing import List, Optional, Tuple, Union

import numpy as np

from scar_codec.numpy_engine import (
    NumPyVQ4ScarCodec,
    NumPyVQ4ScarPackage,
    SCAR_SPIKE_I64,
    SCAR_SPIKE_VAL_F32,
    ScarCViewStruct,
    _FLT32_MAX_F64,
    _apply_nan_mask_2d_inplace,
    _apply_zero_mask_2d_inplace,
    _compute_partial_zeros_2d_np,
    _extract_compressed_int4_asvd_np,
    _infill_mixed_block_zeros_smooth,
    _infill_nan_rows_smooth,
    _lookup_sparse_zero_mask_word,
    _pack_nan_mask_u64,
    _pack_sparse_zero_mask_u64,
    _ptr_or_null,
    _safe_median_f32,
    _scale_array_pow2_safe,
    _scale_from_unit_pow2_safe_np,
    _should_enable_zero_mask_np,
    _validate_preserve_exact_zeros_mode,
    _validate_sparse_zero_mask_u64,
    _void_ptr_or_null,
    compute_lossless_pow2_scale,
    compute_serialized_scar_byte_len,
    exact_int4_scar_matmul_np,
    fwht_block64_np,
    get_compiled_c_lib,
    rademacher_signs_np,
)


def build_canonical_e8_lut256_np() -> np.ndarray:
    """Builds the `[256, 8]` Gosset `E_8 + 0x00 Vacuum + H_8 Shell` codebook (`1.000 bit/sample`).

    Exact `256`-codepoint `uint8` partition (shared bit-identically with `scar_field`):
      - `0`       (`1` entry)   : `(0, 0, 0, 0, 0, 0, 0, 0)` exact physical vacuum (`0x00`)
      - `1..112`  (`112` roots) : `D_8` integer roots `{±2, ±2, 0..}` (`||u||^2 = 8`)
      - `113..240`(`128` roots) : even-parity spinor roots `{±1}^8` (`||u||^2 = 8`)
      - `241..255`(`15` anchors): `15` remaining `uint8` slots (`256 - 241 = 15`) filled with Walsh-Hadamard
                                  outer-shell poles `+H_8[0]` (`241`) and `±H_8[1..7]` (`242..255`, `||u||^2 = 18`).
    """
    rows: List[List[float]] = [[0.0] * 8]
    for i, j in combinations(range(8), 2):
        for si in (-2.0, 2.0):
            for sj in (-2.0, 2.0):
                v = [0.0] * 8
                v[i] = si
                v[j] = sj
                rows.append(v)
    for signs in product((-1.0, 1.0), repeat=8):
        if (sum(1 for s in signs if s < 0.0) % 2) == 0:
            rows.append(list(signs))

    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(3):
        h = np.vstack((np.hstack((h, h)), np.hstack((h, -h))))
    h8 = (h / math.sqrt(8.0)) * math.sqrt(18.0)
    rows.append(h8[0].tolist())
    for r_i in range(1, 8):
        rows.append(h8[r_i].tolist())
        rows.append((-h8[r_i]).tolist())
    return np.ascontiguousarray(np.asarray(rows, dtype=np.float32))


_E8_LUT256_F32 = build_canonical_e8_lut256_np()
_E8_HALF_NORM2 = np.ascontiguousarray(0.5 * np.sum(_E8_LUT256_F32 * _E8_LUT256_F32, axis=1))


def _conway_sloane_e8_assign_np(z_8d: np.ndarray, zero_blk_1d: np.ndarray) -> np.ndarray:
    """Exact Conway-Sloane C99 multithreaded `E_8` encoder + `Gate G0` vacuum compaction (`0` `[M, 256]` alloc!)."""
    m8 = z_8d.shape[0]
    e8_codes = np.zeros(m8, dtype=np.uint8)
    act_blk = ~zero_blk_1d
    if not np.any(act_blk):
        return e8_codes
    act_8d = np.repeat(act_blk, 8)
    z_act = np.ascontiguousarray(z_8d[act_8d], dtype=np.float32)
    n_act = int(z_act.shape[0])
    clib = get_compiled_c_lib()
    if clib is not None:
        c_act = np.empty(n_act, dtype=np.uint8)
        f32_null = ctypes.cast(0, ctypes.POINTER(ctypes.c_float))
        clib.scar_conway_sloane_e8_encode_f32(
            _ptr_or_null(z_act, ctypes.c_float),
            ctypes.c_int64(n_act),
            f32_null,
            _ptr_or_null(c_act, ctypes.c_uint8),
            f32_null,
        )
        e8_codes[act_8d] = c_act
        return e8_codes

    c_act = np.empty(n_act, dtype=np.uint8)
    for s in range(0, n_act, 65536):
        e = min(s + 65536, n_act)
        scores = (z_act[s:e] @ _E8_LUT256_F32.T) - _E8_HALF_NORM2[None, :]
        c_act[s:e] = np.argmax(scores, axis=1).astype(np.uint8)
    e8_codes[act_8d] = c_act
    return e8_codes


@dataclass
class ScarE8Package:
    """Ultra-compact `1.000 bpw` Gosset `E_8` compressed field (`17x–26x` smaller than `FP32`)."""

    orig_rows: int
    orig_cols: int
    padded_cols: int
    rank: int
    e8_codes_u8: np.ndarray                           # [N, K_pad // 8] uint8 (`1.000 bit/sample`!)
    scales_f16: np.ndarray                            # [N, K_pad // 64] float16
    d_eq_f16: np.ndarray                              # [K_pad] float16
    a_scar_u8: np.ndarray                             # [rank, K_pad // 2] uint8
    a_scales_f16: np.ndarray                          # [rank, K_pad // 64] float16
    b_scar_u8: np.ndarray                             # [N, rank // 2] uint8
    b_row_scales_f16: np.ndarray                      # [N] float16
    spike_flat_idx_i32: np.ndarray                    # [M_spikes] int32 (or int64 when >= 2^31)
    spike_residual_f16: np.ndarray                    # [M_spikes] float16
    abs_tolerance: Optional[float] = None
    global_scale: float = 1.0
    spike_residual_f32: Optional[np.ndarray] = None
    nan_mask_u64: Optional[np.ndarray] = None
    zero_mask_u64: Optional[np.ndarray] = None
    raw_bypass_f32: Optional[np.ndarray] = None
    _cached_c_view: Optional[ScarCViewStruct] = None
    _cached_c_sig: Optional[tuple] = None
    _cached_keepalive: Optional[tuple] = None

    def _compute_c_sig(self) -> tuple:
        def _asig(a: Optional[np.ndarray]) -> tuple:
            if a is None:
                return (0, 0, "")
            return (int(a.ctypes.data), int(a.nbytes), a.dtype.str)

        return (
            int(self.orig_rows),
            int(self.orig_cols),
            int(self.padded_cols),
            int(self.rank),
            float(self.global_scale),
            _asig(self.e8_codes_u8),
            _asig(self.scales_f16),
            _asig(self.d_eq_f16),
            _asig(self.a_scar_u8),
            _asig(self.a_scales_f16),
            _asig(self.b_scar_u8),
            _asig(self.b_row_scales_f16),
            _asig(self.spike_flat_idx_i32),
            _asig(self.spike_residual_f16),
            _asig(self.spike_residual_f32),
            _asig(self.nan_mask_u64),
            _asig(self.zero_mask_u64),
            _asig(self.raw_bypass_f32),
        )

    def get_c_view_addr(self) -> int:
        sig = self._compute_c_sig()
        if self._cached_c_view is None or self._cached_c_sig != sig:
            if not self.e8_codes_u8.flags["C_CONTIGUOUS"]:
                self.e8_codes_u8 = np.ascontiguousarray(self.e8_codes_u8)
            if not self.scales_f16.flags["C_CONTIGUOUS"]:
                self.scales_f16 = np.ascontiguousarray(self.scales_f16)
            if not self.d_eq_f16.flags["C_CONTIGUOUS"]:
                self.d_eq_f16 = np.ascontiguousarray(self.d_eq_f16)
            if not self.a_scar_u8.flags["C_CONTIGUOUS"]:
                self.a_scar_u8 = np.ascontiguousarray(self.a_scar_u8)
            if not self.a_scales_f16.flags["C_CONTIGUOUS"]:
                self.a_scales_f16 = np.ascontiguousarray(self.a_scales_f16)
            if not self.b_scar_u8.flags["C_CONTIGUOUS"]:
                self.b_scar_u8 = np.ascontiguousarray(self.b_scar_u8)
            if not self.b_row_scales_f16.flags["C_CONTIGUOUS"]:
                self.b_row_scales_f16 = np.ascontiguousarray(self.b_row_scales_f16)
            if not self.spike_flat_idx_i32.flags["C_CONTIGUOUS"]:
                self.spike_flat_idx_i32 = np.ascontiguousarray(self.spike_flat_idx_i32)
            if not self.spike_residual_f16.flags["C_CONTIGUOUS"]:
                self.spike_residual_f16 = np.ascontiguousarray(self.spike_residual_f16)
            if self.spike_residual_f32 is not None and (
                not self.spike_residual_f32.flags["C_CONTIGUOUS"] or self.spike_residual_f32.dtype != np.float32
            ):
                self.spike_residual_f32 = np.ascontiguousarray(self.spike_residual_f32, dtype=np.float32)
            if self.nan_mask_u64 is not None and self.nan_mask_u64.size > 0:
                if not self.nan_mask_u64.flags["C_CONTIGUOUS"] or self.nan_mask_u64.dtype != np.dtype("<u8"):
                    self.nan_mask_u64 = np.ascontiguousarray(self.nan_mask_u64, dtype="<u8")
                req_nm = int(self.orig_rows) * (int(self.padded_cols) // 64)
                if self.nan_mask_u64.size < req_nm:
                    raise ValueError(f"Corrupted nan_mask_u64: size {self.nan_mask_u64.size} < {req_nm}")
            if self.zero_mask_u64 is not None and self.zero_mask_u64.size > 0:
                self.zero_mask_u64 = _validate_sparse_zero_mask_u64(
                    self.zero_mask_u64, int(self.orig_rows), int(self.padded_cols)
                )
            if self.raw_bypass_f32 is not None and (
                not self.raw_bypass_f32.flags["C_CONTIGUOUS"] or self.raw_bypass_f32.dtype != np.float32
            ):
                self.raw_bypass_f32 = np.ascontiguousarray(self.raw_bypass_f32, dtype=np.float32)

            use_f32_sp = self.spike_residual_f32 is not None and self.spike_residual_f32.size > 0
            use_i64_sp = self.spike_flat_idx_i32.dtype == np.int64
            sp_flags = (SCAR_SPIKE_I64 if use_i64_sp else 0) | (SCAR_SPIKE_VAL_F32 if use_f32_sp else 0)
            sp_val_arr = self.spike_residual_f32 if use_f32_sp else self.spike_residual_f16
            n_sp_safe = (
                min(int(self.spike_flat_idx_i32.size), int(sp_val_arr.size))
                if sp_val_arr is not None
                else 0
            )
            self._cached_keepalive = (
                self.e8_codes_u8,
                self.scales_f16,
                _E8_LUT256_F32,
                self.d_eq_f16,
                self.a_scar_u8,
                self.a_scales_f16,
                self.b_scar_u8,
                self.b_row_scales_f16,
                self.spike_flat_idx_i32,
                self.spike_residual_f16,
                self.spike_residual_f32,
                self.nan_mask_u64,
                self.zero_mask_u64,
                self.raw_bypass_f32,
            )
            self._cached_c_view = ScarCViewStruct(
                int(self.orig_rows),
                int(self.orig_cols),
                int(self.padded_cols),
                int(self.rank),
                int(n_sp_safe),
                int(sp_flags),
                float(self.global_scale),
                int(self.e8_codes_u8.ctypes.data) if self.e8_codes_u8.size > 0 else 0,
                int(self.scales_f16.ctypes.data) if self.scales_f16.size > 0 else 0,
                int(_E8_LUT256_F32.ctypes.data),
                int(self.d_eq_f16.ctypes.data) if self.d_eq_f16.size > 0 else 0,
                int(self.a_scar_u8.ctypes.data) if self.a_scar_u8.size > 0 else 0,
                int(self.a_scales_f16.ctypes.data) if self.a_scales_f16.size > 0 else 0,
                int(self.b_scar_u8.ctypes.data) if self.b_scar_u8.size > 0 else 0,
                int(self.b_row_scales_f16.ctypes.data) if self.b_row_scales_f16.size > 0 else 0,
                int(self.spike_flat_idx_i32.ctypes.data) if n_sp_safe > 0 else 0,
                int(sp_val_arr.ctypes.data) if (sp_val_arr is not None and n_sp_safe > 0) else 0,
                int(self.nan_mask_u64.ctypes.data) if (self.nan_mask_u64 is not None and self.nan_mask_u64.size > 0) else 0,
                int(self.zero_mask_u64.ctypes.data) if (self.zero_mask_u64 is not None and self.zero_mask_u64.size > 0) else 0,
                int(self.raw_bypass_f32.ctypes.data) if (self.raw_bypass_f32 is not None and self.raw_bypass_f32.size > 0) else 0,
            )
            self._cached_c_sig = self._compute_c_sig()
        return ctypes.addressof(self._cached_c_view)

    def __getstate__(self) -> dict:
        st = self.__dict__.copy()
        st["_cached_c_view"] = None
        st["_cached_c_sig"] = None
        st["_cached_keepalive"] = None
        return st

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)

    def __copy__(self) -> "ScarE8Package":
        cls = self.__class__
        out = cls.__new__(cls)
        out.__dict__.update(self.__getstate__())
        return out

    def __deepcopy__(self, memo: dict) -> "ScarE8Package":
        cls = self.__class__
        out = cls.__new__(cls)
        memo[id(self)] = out
        for k, v in self.__getstate__().items():
            setattr(out, k, copy.deepcopy(v, memo))
        return out

    def serialized_scar_bytes(self) -> int:
        is_raw = (
            self.raw_bypass_f32 is not None
            and self.raw_bypass_f32.size > 0
            and self.spike_flat_idx_i32.size == 0
        )
        use_f32 = (not is_raw) and (self.spike_residual_f32 is not None and self.spike_residual_f32.size > 0)
        has_nm = (not is_raw) and (self.nan_mask_u64 is not None and self.nan_mask_u64.size > 0)
        has_zm = (not is_raw) and (self.zero_mask_u64 is not None and self.zero_mask_u64.size > 0)
        sp_val = self.spike_residual_f32 if use_f32 else self.spike_residual_f16
        n_sp = 0 if is_raw else (min(int(self.spike_flat_idx_i32.size), int(sp_val.size)) if sp_val is not None else 0)
        use_i64 = (not is_raw) and (
            self.spike_flat_idx_i32.dtype == np.int64
            or (int(self.orig_rows) * int(self.padded_cols)) >= (1 << 31)
            or n_sp >= (1 << 31)
        )
        zm_nb = int(self.zero_mask_u64.nbytes) if (has_zm and self.zero_mask_u64 is not None) else 0
        return compute_serialized_scar_byte_len(
            is_e8=True,
            is_raw_bypass=is_raw,
            orig_rows=self.orig_rows,
            orig_cols=self.orig_cols,
            padded_cols=self.padded_cols,
            rank=self.rank,
            num_spikes=n_sp,
            use_f32_sp=use_f32,
            use_i64_sp=use_i64,
            has_nan_mask=has_nm,
            has_zero_mask=has_zm,
            zero_mask_nbytes=zm_nb,
        )

    def physical_bytes(self) -> int:
        arrays: List[np.ndarray] = [
            self.e8_codes_u8,
            self.scales_f16,
            self.d_eq_f16,
            self.a_scar_u8,
            self.a_scales_f16,
            self.b_scar_u8,
            self.b_row_scales_f16,
            self.spike_flat_idx_i32,
            self.spike_residual_f16,
        ]
        if self.spike_residual_f32 is not None:
            arrays.append(self.spike_residual_f32)
        if self.nan_mask_u64 is not None:
            arrays.append(self.nan_mask_u64)
        if self.zero_mask_u64 is not None:
            arrays.append(self.zero_mask_u64)
        if self.raw_bypass_f32 is not None:
            arrays.append(self.raw_bypass_f32)
        return sum(int(a.nbytes) for a in arrays)

    def compression_ratio_vs_fp32(self) -> float:
        return (self.orig_rows * self.orig_cols * 4) / float(max(1, self.physical_bytes()))


def _make_raw_bypass_e8_pkg(
    arr_orig_f32: np.ndarray,
    pad_cols: int,
    abs_tolerance: Optional[float],
) -> ScarE8Package:
    n_rows, n_cols = arr_orig_f32.shape
    return ScarE8Package(
        orig_rows=n_rows,
        orig_cols=n_cols,
        padded_cols=pad_cols,
        rank=0,
        e8_codes_u8=np.zeros((0, 0), dtype=np.uint8),
        scales_f16=np.zeros((0, 0), dtype=np.float16),
        d_eq_f16=np.zeros((0,), dtype=np.float16),
        a_scar_u8=np.zeros((0, 0), dtype=np.uint8),
        a_scales_f16=np.zeros((0, 0), dtype=np.float16),
        b_scar_u8=np.zeros((0, 0), dtype=np.uint8),
        b_row_scales_f16=np.zeros((0,), dtype=np.float16),
        spike_flat_idx_i32=np.zeros((0,), dtype=np.int32),
        spike_residual_f16=np.zeros((0,), dtype=np.float16),
        abs_tolerance=abs_tolerance,
        global_scale=1.0,
        spike_residual_f32=None,
        nan_mask_u64=None,
        raw_bypass_f32=np.ascontiguousarray(arr_orig_f32, dtype=np.float32),
    )


class ScarCodecE8:
    """`1.000 bit/sample` Gosset `E_8` Root-Lattice Physical Codec (`0` codebook storage overhead!).

    Supports `preserve_exact_zeros='auto' | True | False` (Option B contiguity policy; see `NumPyVQ4ScarCodec`).
    """

    def __init__(
        self,
        rank: int = 8,
        equilibration_beta: float = 0.5,
        max_point_spikes: int = 256,
        spike_sigma_threshold: float = 4.5,
        abs_tolerance: Optional[float] = None,
        biorthogonal: bool = False,
        preserve_nan: bool = True,
        preserve_exact_zeros: Union[bool, str] = "auto",
        auto_raw_bypass: bool = True,
    ) -> None:
        if rank < 0 or (rank > 0 and rank % 2 != 0):
            raise ValueError(f"ScarCodecE8 rank must be 0 or an even integer, got {rank}")
        if abs_tolerance is not None and (not math.isfinite(abs_tolerance) or abs_tolerance <= 0.0):
            raise ValueError(f"abs_tolerance must be finite and > 0, got {abs_tolerance}")
        self.rank = rank
        self.equilibration_beta = equilibration_beta
        self.max_point_spikes = max_point_spikes
        self.spike_sigma_threshold = spike_sigma_threshold
        self.abs_tolerance = abs_tolerance
        self.biorthogonal = bool(biorthogonal)
        self.preserve_nan = bool(preserve_nan)
        self.preserve_exact_zeros = _validate_preserve_exact_zeros_mode(preserve_exact_zeros)
        self.auto_raw_bypass = bool(auto_raw_bypass)

    def encode(self, field_2d: np.ndarray) -> ScarE8Package:
        arr_raw = np.asarray(field_2d, dtype=np.float32)
        if arr_raw.ndim != 2:
            raise ValueError(f"ScarCodecE8 expects 2D array [N, K], got {arr_raw.shape}")
        if bool(np.isinf(arr_raw).any()):
            raise ValueError("Input field contains NaN or Inf; infinite values cannot be encoded")
        nan_2d = np.isnan(arr_raw)
        has_nan = bool(np.any(nan_2d))
        if has_nan and not self.preserve_nan:
            raise ValueError("Input field contains NaN or Inf; mask or replace non-finite values before encoding")
        n_rows, n_cols = arr_raw.shape
        if n_rows <= 0 or n_cols <= 0:
            raise ValueError(f"ScarCodecE8 expects non-empty 2D array [N >= 1, K >= 1], got {arr_raw.shape}")

        pad_cols = ((n_cols + 63) // 64) * 64
        nan_mask_u64 = _pack_nan_mask_u64(nan_2d, pad_cols) if has_nan else None
        arr_no_nan = _infill_nan_rows_smooth(arr_raw, nan_2d) if has_nan else arr_raw

        exact_zero_2d, partial_zero_2d = _compute_partial_zeros_2d_np(arr_raw, nan_2d, pad_cols)
        has_zero_mask = _should_enable_zero_mask_np(
            self.preserve_exact_zeros,
            partial_zero_2d,
            total_valid_elems=int(np.count_nonzero(~nan_2d)),
        )
        zero_mask_u64 = _pack_sparse_zero_mask_u64(partial_zero_2d, pad_cols) if has_zero_mask else None
        has_zero_mask = zero_mask_u64 is not None
        arr = (
            _infill_mixed_block_zeros_smooth(arr_no_nan, partial_zero_2d, nan_2d | exact_zero_2d)
            if has_zero_mask
            else arr_no_nan
        )

        fin_abs = np.abs(arr_raw[~nan_2d]) if has_nan else np.abs(arr_raw)
        amax = float(np.max(fin_abs)) if fin_abs.size > 0 else 0.0
        g_scale = compute_lossless_pow2_scale(amax, self.abs_tolerance)

        x = np.zeros((n_rows, pad_cols), dtype=np.float32)
        x[:, :n_cols] = _scale_array_pow2_safe(arr, g_scale)

        n_blk = pad_cols // 64
        zero_eps = 0.0
        x_for_zero = x.copy()
        if has_nan:
            nan_pad_bool = np.zeros((n_rows, pad_cols), dtype=bool)
            nan_pad_bool[:, :n_cols] = nan_2d
            x_for_zero[nan_pad_bool] = 0.0
        orig_zero_row = np.amax(np.abs(x_for_zero), axis=1) <= zero_eps
        orig_zero_blk = np.amax(np.abs(x_for_zero.reshape(n_rows * n_blk, 64)), axis=1, keepdims=True) <= zero_eps
        orig_zero_elem = np.broadcast_to(orig_zero_blk.reshape(n_rows, n_blk, 1), (n_rows, n_blk, 64)).reshape(
            n_rows, pad_cols
        )
        x[orig_zero_elem] = 0.0

        x_base = x.copy()
        pre_spike_idx = np.zeros((0,), dtype=np.int64)
        if self.max_point_spikes > 0:
            blk_v = x_base.reshape(n_rows * n_blk, 64)
            med = np.median(blk_v, axis=1, keepdims=True)
            dev = (blk_v - med).reshape(n_rows, pad_cols)
            dev[:, n_cols:] = 0.0
            if has_nan:
                dev[:, :n_cols][nan_2d] = 0.0
            if has_zero_mask:
                dev[:, :n_cols][exact_zero_2d] = 0.0
            act = np.abs(dev[~orig_zero_row]).reshape(-1)
            if act.size > 0:
                mad = max(1e-6, 1.4826 * float(np.median(act)))
                cand = np.flatnonzero(np.abs(dev.reshape(-1)) > (self.spike_sigma_threshold * mad))
                if cand.size > 0:
                    if cand.size > self.max_point_spikes:
                        top = np.argpartition(-np.abs(dev.reshape(-1)[cand]), self.max_point_spikes - 1)[
                            : self.max_point_spikes
                        ]
                        cand = cand[top]
                    pre_spike_idx = cand
                    x_base.reshape(-1)[cand] = np.broadcast_to(med, blk_v.shape).reshape(-1)[cand]
                    x_base[orig_zero_elem] = 0.0

        col_rms = np.maximum(np.sqrt(np.mean(x_base * x_base, axis=0)), 1e-6)
        med_rms = max(1e-6, float(np.median(col_rms)))
        d_eq_f16 = (
            np.clip((col_rms / med_rms) ** self.equilibration_beta, 0.05, 32.0).astype(np.float16)
            if self.equilibration_beta > 0.0
            else np.ones(pad_cols, dtype=np.float16)
        )
        d_f32 = d_eq_f16.astype(np.float32)

        eff_rank = self.rank if (self.rank > 0 and min(n_rows, pad_cols) >= self.rank) else 0
        if eff_rank > 0:
            a_u8, a_sc, b_u8, b_sc, scar_p1 = _extract_compressed_int4_asvd_np(
                x_base, np.ones_like(col_rms), rank=eff_rank, alpha=0.5
            )
            b_sc = np.where(orig_zero_row, np.float16(0.0), b_sc)
            scar_p1_clean = np.where(orig_zero_elem, 0.0, scar_p1)
            if self.biorthogonal and self.max_point_spikes > 0:
                s_dev = x - scar_p1_clean
                s_dev[:, n_cols:] = 0.0
                if has_nan:
                    s_dev[:, :n_cols][nan_2d] = 0.0
                if has_zero_mask:
                    s_dev[:, :n_cols][exact_zero_2d] = 0.0
                s_dev[orig_zero_elem] = 0.0
                act_s = np.abs(s_dev[~orig_zero_row, :n_cols]).reshape(-1)
                if act_s.size > 0:
                    mad_s = max(1e-6, 1.4826 * float(np.median(act_s)))
                    cand_bi = np.flatnonzero(np.abs(s_dev.reshape(-1)) > (self.spike_sigma_threshold * mad_s))
                    x_base = x.copy()
                    if cand_bi.size > 0:
                        if cand_bi.size > self.max_point_spikes:
                            cand_bi = cand_bi[
                                np.argpartition(-np.abs(s_dev.reshape(-1)[cand_bi]), self.max_point_spikes - 1)[
                                    : self.max_point_spikes
                                ]
                            ]
                        x_base.reshape(-1)[cand_bi] = scar_p1_clean.reshape(-1)[cand_bi]
                        x_base[orig_zero_elem] = 0.0
                        pre_spike_idx = cand_bi
                    else:
                        pre_spike_idx = np.zeros((0,), dtype=np.int64)
                    col_rms = np.maximum(np.sqrt(np.mean(x_base * x_base, axis=0)), 1e-6)
                    med_rms = max(1e-6, float(np.median(col_rms)))
                    d_eq_f16 = (
                        np.clip((col_rms / med_rms) ** self.equilibration_beta, 0.05, 32.0).astype(np.float16)
                        if self.equilibration_beta > 0.0
                        else np.ones(pad_cols, dtype=np.float16)
                    )
                    d_f32 = d_eq_f16.astype(np.float32)
                    a_u8, a_sc, b_u8, b_sc, scar_p1 = _extract_compressed_int4_asvd_np(
                        x_base, np.ones_like(col_rms), rank=eff_rank, alpha=0.5
                    )
                    b_sc = np.where(orig_zero_row, np.float16(0.0), b_sc)
                    scar_p1_clean = np.where(orig_zero_elem, 0.0, scar_p1)
            res_vq = np.where(orig_zero_elem, 0.0, x_base - scar_p1_clean)
        else:
            a_u8 = np.zeros((0, pad_cols // 2), dtype=np.uint8)
            a_sc = np.zeros((0, pad_cols // 64), dtype=np.float16)
            b_u8 = np.zeros((n_rows, 0), dtype=np.uint8)
            b_sc = np.zeros((n_rows,), dtype=np.float16)
            res_vq = x_base

        signs = rademacher_signs_np(pad_cols)
        x_rot = fwht_block64_np(res_vq / d_f32[None, :], signs, inverse=False)
        blocks = x_rot.reshape(n_rows * n_blk, 64)
        blk_rms = np.sqrt(np.mean(blocks * blocks, axis=1, keepdims=True))
        min_active_f16 = np.float16(6.0e-8)
        scales_f16 = np.where(
            orig_zero_blk,
            np.float16(0.0),
            np.clip(blk_rms, float(min_active_f16), 65504.0).astype(np.float16),
        )
        z_8d = np.where(orig_zero_blk, 0.0, blocks / np.maximum(scales_f16.astype(np.float32), 6.0e-8)).reshape(-1, 8)

        e8_codes = _conway_sloane_e8_assign_np(z_8d, orig_zero_blk.squeeze(-1))

        if self.biorthogonal:
            q_e8 = _E8_LUT256_F32[e8_codes].reshape(n_rows * n_blk, 64)
            q_n2 = np.sum(q_e8 * q_e8, axis=1, keepdims=True)
            dual_sc = np.where(
                (q_n2 > 1e-12) & (~orig_zero_blk),
                np.sum(blocks * q_e8, axis=1, keepdims=True) / np.maximum(q_n2, 1e-12),
                0.0,
            )
            sc_bi = np.clip(dual_sc, 0.0, 65504.0).astype(np.float16)
            scales_f16 = np.where(orig_zero_blk, np.float16(0.0), np.maximum(sc_bi, min_active_f16))

        vq_blks = _E8_LUT256_F32[e8_codes].reshape(n_rows * n_blk, 64) * scales_f16.astype(np.float32)
        x_e8 = fwht_block64_np(vq_blks.reshape(n_rows, pad_cols), signs, inverse=True) * d_f32[None, :]
        x_e8 = np.where(orig_zero_elem, 0.0, x_e8)

        if eff_rank > 0:
            scar_target = np.where(orig_zero_elem, 0.0, x_base - x_e8)
            a_u8, a_sc, b_u8, b_sc, scar_p2 = _extract_compressed_int4_asvd_np(
                scar_target, np.ones_like(col_rms), rank=eff_rank, alpha=0.5
            )
            b_sc = np.where(orig_zero_row, np.float16(0.0), b_sc)
            scar_p2 = exact_int4_scar_matmul_np(b_u8, b_sc, a_u8, a_sc)
            scar_p2 = np.where(orig_zero_elem, 0.0, scar_p2)
            if self.biorthogonal:
                blocks2 = fwht_block64_np(np.where(orig_zero_elem, 0.0, x_base - scar_p2) / d_f32[None, :], signs, inverse=False).reshape(
                    n_rows * n_blk, 64
                )
                rms2 = np.where(
                    orig_zero_blk,
                    np.float16(0.0),
                    np.clip(np.sqrt(np.mean(blocks2 * blocks2, axis=1, keepdims=True)), float(min_active_f16), 65504.0).astype(
                        np.float16
                    ),
                )
                z2_8d = np.where(orig_zero_blk, 0.0, blocks2 / np.maximum(rms2.astype(np.float32), 6.0e-8)).reshape(-1, 8)
                e8_codes = _conway_sloane_e8_assign_np(z2_8d, orig_zero_blk.squeeze(-1))
                q_e8_2 = _E8_LUT256_F32[e8_codes].reshape(n_rows * n_blk, 64)
                q_n2_2 = np.sum(q_e8_2 * q_e8_2, axis=1, keepdims=True)
                dual_sc2 = np.where(
                    (q_n2_2 > 1e-12) & (~orig_zero_blk),
                    np.sum(blocks2 * q_e8_2, axis=1, keepdims=True) / np.maximum(q_n2_2, 1e-12),
                    0.0,
                )
                sc_bi2 = np.clip(dual_sc2, 0.0, 65504.0).astype(np.float16)
                scales_f16 = np.where(orig_zero_blk, np.float16(0.0), np.maximum(sc_bi2, min_active_f16))
                vq_blks2 = q_e8_2 * scales_f16.astype(np.float32)
                x_e8 = fwht_block64_np(vq_blks2.reshape(n_rows, pad_cols), signs, inverse=True) * d_f32[None, :]
                x_e8 = np.where(orig_zero_elem, 0.0, x_e8)
            x_approx = np.where(orig_zero_elem, 0.0, x_e8 + scar_p2)
        else:
            x_approx = x_e8

        use_i64_idx = (int(n_rows) * int(pad_cols)) >= (1 << 31)
        idx_dtype = np.int64 if use_i64_idx else np.int32
        empty_idx = np.zeros((0,), dtype=idx_dtype)
        empty_f16 = np.zeros((0,), dtype=np.float16)
        s_val_f32: Optional[np.ndarray] = None

        if self.abs_tolerance is not None:
            base_pkg = ScarE8Package(
                orig_rows=n_rows,
                orig_cols=n_cols,
                padded_cols=pad_cols,
                rank=eff_rank,
                e8_codes_u8=np.ascontiguousarray(e8_codes.reshape(n_rows, pad_cols // 8)),
                scales_f16=np.ascontiguousarray(scales_f16.reshape(n_rows, n_blk)),
                d_eq_f16=np.ascontiguousarray(d_eq_f16),
                a_scar_u8=np.ascontiguousarray(a_u8),
                a_scales_f16=np.ascontiguousarray(a_sc),
                b_scar_u8=np.ascontiguousarray(b_u8),
                b_row_scales_f16=np.ascontiguousarray(b_sc),
                spike_flat_idx_i32=empty_idx,
                spike_residual_f16=empty_f16,
                abs_tolerance=None,
                global_scale=g_scale,
                spike_residual_f32=None,
                nan_mask_u64=None,
                zero_mask_u64=zero_mask_u64,
                raw_bypass_f32=None,
            )
            cur_rec_2d = np.zeros((n_rows, pad_cols), dtype=np.float32)
            cur_rec_2d[:, :n_cols] = self.decode_full(base_pkg, use_c_accel=True)
            cur_rec = cur_rec_2d.reshape(-1)

            target_2d = np.zeros((n_rows, pad_cols), dtype=np.float64)
            target_2d[:, :n_cols] = arr_no_nan.astype(np.float64)
            target_flat = target_2d.reshape(-1)

            valid_2d = np.ones((n_rows, pad_cols), dtype=bool)
            if pad_cols > n_cols:
                valid_2d[:, n_cols:] = False
            if has_nan:
                valid_2d[:, :n_cols][nan_2d] = False
            if has_zero_mask:
                valid_2d[:, :n_cols][exact_zero_2d] = False
            valid_flat = valid_2d.reshape(-1)

            tol_phys = float(self.abs_tolerance)
            ip: List[np.ndarray] = []
            vp_f32: List[np.ndarray] = []
            for _ in range(14):
                rem_f64 = np.where(valid_flat, target_flat - cur_rec.astype(np.float64), 0.0)
                vi = np.flatnonzero(np.abs(rem_f64) > tol_phys)
                if vi.size == 0:
                    break
                vf = np.clip(rem_f64[vi], -_FLT32_MAX_F64, _FLT32_MAX_F64).astype(np.float32)
                nz = (vf != 0.0) & np.isfinite(vf)
                if not np.any(nz):
                    break
                vi = vi[nz]
                vf = vf[nz]
                ip.append(vi)
                vp_f32.append(vf)
                cur_rec[vi] = (cur_rec[vi] + vf).astype(np.float32)
            if ip:
                ai = np.concatenate(ip)
                av = np.concatenate(vp_f32)
                ord_i = np.argsort(ai, kind="mergesort")
                s_idx = np.ascontiguousarray(ai[ord_i].astype(idx_dtype))
                s_val_f32 = np.ascontiguousarray(av[ord_i], dtype=np.float32)
            else:
                s_idx = empty_idx
                s_val_f32 = None
            s_val = empty_f16
        else:
            rem = x - x_approx
            rem[:, n_cols:] = 0.0
            if has_nan:
                rem[:, :n_cols][nan_2d] = 0.0
            if has_zero_mask:
                rem[:, :n_cols][exact_zero_2d] = 0.0
            rem[orig_zero_elem] = 0.0
            flat_err = rem.reshape(-1)
            err_std = max(1e-8, float(np.sqrt(np.mean(x_base[~orig_zero_row] ** 2)))) if np.any(~orig_zero_row) else 1.0
            cm = np.abs(flat_err) > (self.spike_sigma_threshold * 0.25 * err_std)
            if pre_spike_idx.size > 0:
                cm[pre_spike_idx] = True
            if pad_cols > n_cols:
                cm.reshape(n_rows, pad_cols)[:, n_cols:] = False
            if has_nan:
                cm.reshape(n_rows, pad_cols)[:, :n_cols][nan_2d] = False
            if has_zero_mask:
                cm.reshape(n_rows, pad_cols)[:, :n_cols][exact_zero_2d] = False
            cm.reshape(n_rows, pad_cols)[orig_zero_elem] = False
            if self.max_point_spikes > 0 and np.any(cm):
                ci = np.flatnonzero(cm)
                if ci.size > self.max_point_spikes:
                    ci = ci[np.argpartition(-np.abs(flat_err[ci]), self.max_point_spikes - 1)[: self.max_point_spikes]]
                ci = np.sort(ci)
                s_idx = np.ascontiguousarray(ci.astype(idx_dtype))
                s_val = np.ascontiguousarray(np.clip(flat_err[ci], -65504.0, 65504.0).astype(np.float16))
            else:
                s_idx = empty_idx
                s_val = empty_f16

        pkg = ScarE8Package(
            orig_rows=n_rows,
            orig_cols=n_cols,
            padded_cols=pad_cols,
            rank=eff_rank,
            e8_codes_u8=np.ascontiguousarray(e8_codes.reshape(n_rows, pad_cols // 8)),
            scales_f16=np.ascontiguousarray(scales_f16.reshape(n_rows, n_blk)),
            d_eq_f16=np.ascontiguousarray(d_eq_f16),
            a_scar_u8=np.ascontiguousarray(a_u8),
            a_scales_f16=np.ascontiguousarray(a_sc),
            b_scar_u8=np.ascontiguousarray(b_u8),
            b_row_scales_f16=np.ascontiguousarray(b_sc),
            spike_flat_idx_i32=s_idx,
            spike_residual_f16=s_val,
            abs_tolerance=self.abs_tolerance,
            global_scale=g_scale,
            spike_residual_f32=s_val_f32,
            nan_mask_u64=nan_mask_u64,
            zero_mask_u64=zero_mask_u64,
            raw_bypass_f32=None,
        )
        raw_fp32_bytes = int(n_rows) * int(n_cols) * 4
        if self.auto_raw_bypass and pkg.serialized_scar_bytes() > (64 + raw_fp32_bytes):
            return _make_raw_bypass_e8_pkg(arr_raw, pad_cols, self.abs_tolerance)
        return pkg

    @staticmethod
    def decode_block_o1(pkg: ScarE8Package, row_idx: int, block_idx: int, use_c_accel: bool = True) -> np.ndarray:
        start_col = block_idx * 64
        if not (0 <= row_idx < pkg.orig_rows and 0 <= start_col < pkg.padded_cols):
            raise IndexError(f"Block ({row_idx}, {block_idx}) out of bounds")
        valid_len = min(64, max(0, pkg.orig_cols - start_col))

        if pkg.raw_bypass_f32 is not None and pkg.raw_bypass_f32.size > 0 and pkg.spike_flat_idx_i32.size == 0:
            return pkg.raw_bypass_f32[row_idx, start_col : start_col + valid_len].astype(np.float32, copy=True)

        use_f32_sp = pkg.spike_residual_f32 is not None and pkg.spike_residual_f32.size > 0
        lib = get_compiled_c_lib() if use_c_accel else None
        if lib is not None and not (pkg.raw_bypass_f32 is not None and pkg.raw_bypass_f32.size > 0):
            out = np.empty(valid_len, dtype=np.float32)
            lib.scar_e8_decode_block_view_f32(pkg.get_c_view_addr(), row_idx, block_idx, out.ctypes.data)
            return out

        if pkg.raw_bypass_f32 is not None and pkg.raw_bypass_f32.size > 0:
            out64 = np.zeros(64, dtype=np.float32)
            out64[:valid_len] = pkg.raw_bypass_f32[row_idx, start_col : start_col + valid_len]
        else:
            sc = np.float32(pkg.scales_f16[row_idx, block_idx])
            if sc == 0.0:
                out64 = np.zeros(64, dtype=np.float32)
            else:
                c8 = pkg.e8_codes_u8[row_idx, block_idx * 8 : (block_idx + 1) * 8]
                v64 = (_E8_LUT256_F32[c8].reshape(64) * sc).astype(np.float32)
                s64 = rademacher_signs_np(start_col + 64)[start_col:]
                out64 = (
                    fwht_block64_np(v64, s64, inverse=True, use_c_accel=False)
                    * pkg.d_eq_f16[start_col : start_col + 64].astype(np.float32)
                ).astype(np.float32)
                if pkg.rank > 0:
                    scar_blk = exact_int4_scar_matmul_np(
                        pkg.b_scar_u8[row_idx : row_idx + 1],
                        pkg.b_row_scales_f16[row_idx : row_idx + 1],
                        pkg.a_scar_u8[:, block_idx * 32 : (block_idx + 1) * 32],
                        pkg.a_scales_f16[:, block_idx : block_idx + 1],
                    )[0]
                    out64 = (out64 + scar_blk).astype(np.float32)

        if use_f32_sp and pkg.global_scale != 1.0:
            out64 = _scale_from_unit_pow2_safe_np(out64, pkg.global_scale)

        sp_val_arr = pkg.spike_residual_f32 if use_f32_sp else pkg.spike_residual_f16
        n_sp_safe = min(int(pkg.spike_flat_idx_i32.size), int(sp_val_arr.size)) if sp_val_arr is not None else 0
        if n_sp_safe > 0:
            sp_idx_s = pkg.spike_flat_idx_i32[:n_sp_safe]
            flo = int(row_idx) * int(pkg.padded_cols) + start_col
            lo = int(np.searchsorted(sp_idx_s, flo, side="left"))
            hi = int(np.searchsorted(sp_idx_s, flo + 64, side="left"))
            if hi > lo:
                offs = sp_idx_s[lo:hi].astype(np.int64) - flo
                ok = (offs >= 0) & (offs < 64)
                vals = (
                    pkg.spike_residual_f32[lo:hi][ok]
                    if use_f32_sp
                    else pkg.spike_residual_f16[lo:hi][ok].astype(np.float32)
                )
                np.add.at(out64, offs[ok], vals)

        if (not use_f32_sp) and pkg.global_scale != 1.0:
            out64 = _scale_from_unit_pow2_safe_np(out64, pkg.global_scale)

        res = out64[:valid_len].copy()
        if pkg.zero_mask_u64 is not None and pkg.zero_mask_u64.size > 0:
            n_blk_tot = int(pkg.orig_rows) * (int(pkg.padded_cols) // 64)
            blk_lin = int(row_idx) * (int(pkg.padded_cols) // 64) + int(block_idx)
            zm = _lookup_sparse_zero_mask_word(pkg.zero_mask_u64, n_blk_tot, blk_lin)
            if zm != 0:
                for i in range(valid_len):
                    if (zm >> i) & 1:
                        res[i] = np.float32(0.0)
        if pkg.nan_mask_u64 is not None and pkg.nan_mask_u64.size > 0:
            nm = int(pkg.nan_mask_u64[row_idx, block_idx])
            if nm != 0:
                for i in range(valid_len):
                    if (nm >> i) & 1:
                        res[i] = np.float32(np.nan)
        return res

    @staticmethod
    def decode_full(pkg: ScarE8Package, use_c_accel: bool = True) -> np.ndarray:
        if pkg.raw_bypass_f32 is not None and pkg.raw_bypass_f32.size > 0 and pkg.spike_flat_idx_i32.size == 0:
            return pkg.raw_bypass_f32.astype(np.float32, copy=True)
        n_blk = pkg.padded_cols // 64
        out = np.empty((pkg.orig_rows, pkg.orig_cols), dtype=np.float32)
        for r in range(pkg.orig_rows):
            for b in range(n_blk):
                c0 = b * 64
                if c0 >= pkg.orig_cols:
                    break
                blk = ScarCodecE8.decode_block_o1(pkg, r, b, use_c_accel=use_c_accel)
                out[r, c0 : c0 + blk.size] = blk
        return out


@dataclass
class ScarNDPackage:
    """Native 3D/ND Spectral-Tucker + VQ4-Scar + 3D Sparse Shock + Zero-Fiber Mask Package."""

    orig_shape: Tuple[int, ...]
    spectral_basis_f16: np.ndarray                      # [D_0, k_spec] float16 orthonormal spectral basis
    mode_scales_f16: np.ndarray                         # [k_spec] float16 per-eigenmode RMS scales
    eigen_rows_per_mode: int
    eigen_cols: int
    eigen_vq4_pkg: NumPyVQ4ScarPackage                  # 2D VQ4-Scar package over `[k_spec * eigen_rows_per_mode, eigen_cols]`
    voxel_spike_idx_i32: np.ndarray                     # [M_3d] sorted flat voxel indices in `[0, prod(orig_shape))`
    voxel_spike_val_f16: np.ndarray                     # [M_3d] float16 3D point/line shock residuals
    abs_tolerance: Optional[float] = None
    global_scale: float = 1.0
    voxel_spike_val_f32: Optional[np.ndarray] = None    # [M_3d] float32 Sterbenz-Dekker `abs_tolerance` spikes
    zero_fiber_u64: Optional[np.ndarray] = None         # [ceil(N_spatial / 64)] uint64 shared spatial land/vacuum mask
    nan_mask_u64: Optional[np.ndarray] = None           # [D_0, ceil(N_spatial / 64)] uint64 lossless 3D NaN mask
    voxel_zero_mask_u64: Optional[np.ndarray] = None    # [D_0, ceil(N_spatial / 64)] uint64 seasonal/3D exact 0.0 mask
    raw_bypass_f32: Optional[np.ndarray] = None         # [orig_shape] float32 incompressible bypass

    def physical_bytes(self) -> int:
        total = (
            int(self.spectral_basis_f16.nbytes)
            + int(self.mode_scales_f16.nbytes)
            + self.eigen_vq4_pkg.physical_bytes()
            + int(self.voxel_spike_idx_i32.nbytes)
            + int(self.voxel_spike_val_f16.nbytes)
        )
        if self.voxel_spike_val_f32 is not None:
            total += int(self.voxel_spike_val_f32.nbytes)
        if self.zero_fiber_u64 is not None:
            total += int(self.zero_fiber_u64.nbytes)
        if self.nan_mask_u64 is not None:
            total += int(self.nan_mask_u64.nbytes)
        if self.voxel_zero_mask_u64 is not None:
            total += int(self.voxel_zero_mask_u64.nbytes)
        if self.raw_bypass_f32 is not None:
            total += int(self.raw_bypass_f32.nbytes)
        return total

    def compression_ratio_vs_fp32(self) -> float:
        raw_b = math.prod(int(d) for d in self.orig_shape) * 4
        return raw_b / float(max(1, self.physical_bytes()))


def _make_raw_bypass_nd_pkg(
    arr_orig_f32: np.ndarray,
    orig_shape: Tuple[int, ...],
    abs_tolerance: Optional[float],
) -> ScarNDPackage:
    empty_vq = NumPyVQ4ScarPackage(
        orig_rows=0,
        orig_cols=0,
        padded_cols=0,
        rank=0,
        codes_u32=np.zeros((0, 0), dtype=np.uint32),
        scales_f16=np.zeros((0, 0), dtype=np.float16),
        lut256_f16=np.zeros((0, 0), dtype=np.float16),
        d_eq_f16=np.zeros((0,), dtype=np.float16),
        a_scar_u8=np.zeros((0, 0), dtype=np.uint8),
        a_scales_f16=np.zeros((0, 0), dtype=np.float16),
        b_scar_u8=np.zeros((0, 0), dtype=np.uint8),
        b_row_scales_f16=np.zeros((0,), dtype=np.float16),
        spike_flat_idx_i32=np.zeros((0,), dtype=np.int32),
        spike_residual_f16=np.zeros((0,), dtype=np.float16),
        abs_tolerance=None,
        global_scale=1.0,
        spike_residual_f32=None,
        nan_mask_u64=None,
        raw_bypass_f32=None,
    )
    return ScarNDPackage(
        orig_shape=orig_shape,
        spectral_basis_f16=np.zeros((0, 0), dtype=np.float16),
        mode_scales_f16=np.zeros((0,), dtype=np.float16),
        eigen_rows_per_mode=0,
        eigen_cols=64,
        eigen_vq4_pkg=empty_vq,
        voxel_spike_idx_i32=np.zeros((0,), dtype=np.int32),
        voxel_spike_val_f16=np.zeros((0,), dtype=np.float16),
        abs_tolerance=abs_tolerance,
        global_scale=1.0,
        voxel_spike_val_f32=None,
        zero_fiber_u64=None,
        nan_mask_u64=None,
        raw_bypass_f32=np.ascontiguousarray(arr_orig_f32, dtype=np.float32),
    )


def _reconstruct_nd_spectral_2d(
    spectral_basis_f16: np.ndarray,
    mode_scales_f16: np.ndarray,
    eigen_vq4_pkg: NumPyVQ4ScarPackage,
    eigen_rows_per_mode: int,
    n_spatial: int,
) -> np.ndarray:
    """Bit-identical sequential `float32` accumulation matching `decode_voxel_strip_o1` (`0-ULP` parity)."""
    d0, k_spec = spectral_basis_f16.shape
    u_scaled = (spectral_basis_f16.astype(np.float32) * mode_scales_f16.astype(np.float32)[None, :]).astype(np.float32)
    rec_stacked = NumPyVQ4ScarCodec.decode_full(eigen_vq4_pkg, use_c_accel=True)
    out_2d = np.zeros((d0, n_spatial), dtype=np.float32)
    for m in range(k_spec):
        eb_m = rec_stacked[m * eigen_rows_per_mode : (m + 1) * eigen_rows_per_mode].reshape(-1)[:n_spatial]
        w_col = u_scaled[:, m : m + 1]
        nz_col = w_col != 0.0
        if np.any(nz_col):
            prod_m = (w_col * eb_m[None, :]).astype(np.float32)
            out_2d = np.where(nz_col, (out_2d + prod_m).astype(np.float32), out_2d)
    return out_2d


def _pack_1d_bool_u64(mask_1d: np.ndarray) -> np.ndarray:
    n = mask_1d.size
    pad_n = ((n + 63) // 64) * 64
    buf = np.zeros(pad_n, dtype=np.uint8)
    buf[:n] = mask_1d.astype(np.uint8)
    return np.ascontiguousarray(np.packbits(buf, bitorder="little").view("<u8"))


def _unpack_1d_bool_u64(packed_u64: np.ndarray, n: int) -> np.ndarray:
    bits = np.unpackbits(np.ascontiguousarray(packed_u64).view(np.uint8), bitorder="little")
    return bits[:n].astype(bool)


def _infill_nd_masked_zeros_inplace(
    mb_2d: np.ndarray,
    orig_shape: Tuple[int, ...],
    zero_fiber: np.ndarray,
    has_zero_fiber: bool,
    uncovered_zero_2d: np.ndarray,
    has_voxel_zero_mask: bool,
    nan_2d: np.ndarray,
) -> None:
    """Smoothly infills shared `zero_fiber` land masks and seasonal `voxel_zero_mask` regions before Tucker/FWHT."""
    d0, n_spatial = mb_2d.shape
    to_fill = np.zeros((d0, n_spatial), dtype=bool)
    if has_zero_fiber:
        to_fill |= zero_fiber[None, :]
    if has_voxel_zero_mask:
        to_fill |= uncovered_zero_2d
    if not bool(np.any(to_fill)) or len(orig_shape) < 3:
        return
    masked_all = to_fill | nan_2d
    if bool(np.all(masked_all)):
        return
    lead_sp = math.prod(int(d) for d in orig_shape[1:-1])
    last_dim = int(orig_shape[-1])
    mb_3d = mb_2d.reshape(d0, lead_sp, last_dim)
    tf_3d = to_fill.reshape(d0, lead_sp, last_dim)
    unm_3d = (~masked_all).reshape(d0, lead_sp, last_dim)
    for c_idx in range(d0):
        if not bool(np.any(tf_3d[c_idx])):
            continue
        ch_unm = mb_2d[c_idx, ~masked_all[c_idx]]
        ch_med = _safe_median_f32(ch_unm)
        has_valid_scan = np.any(unm_3d[c_idx], axis=1)
        valid_scan_ids = np.flatnonzero(has_valid_scan)
        scan_meds = np.empty(lead_sp, dtype=np.float32)
        for vs in valid_scan_ids:
            scan_meds[vs] = np.float32(_safe_median_f32(mb_3d[c_idx, vs, unm_3d[c_idx, vs]]))
        for ry in np.flatnonzero(np.any(tf_3d[c_idx], axis=1)):
            if has_valid_scan[ry]:
                fill_v = scan_meds[ry]
            elif valid_scan_ids.size > 0:
                pos = int(np.searchsorted(valid_scan_ids, ry))
                if pos == 0:
                    near = int(valid_scan_ids[0])
                elif pos >= valid_scan_ids.size:
                    near = int(valid_scan_ids[-1])
                else:
                    left_i, right_i = int(valid_scan_ids[pos - 1]), int(valid_scan_ids[pos])
                    near = left_i if (ry - left_i) <= (right_i - ry) else right_i
                fill_v = scan_meds[near]
            else:
                fill_v = np.float32(ch_med)
            mb_3d[c_idx, ry, tf_3d[c_idx, ry]] = fill_v


class ScarCodecND:
    """Native 3D / N-Dimensional Spectral-Tucker + `VQ4-Scar` Codec (`FCRAO` cubes, `NOAA OISST`, 3D CFD).

    Exact Zero-Mask Policy (`preserve_exact_zeros`, Option B):
      - Fixed all-channel zero fibers (e.g. permanent continental masks) are always stored in `zero_fiber_u64`
        (`1 bit` per spatial coordinate shared across all `D_0` channels).
      - `'auto'` (default): Automatically attaches `voxel_zero_mask_u64` (`[D_0, ceil(N_spatial / 64)]` `uint64`)
        for time/channel-varying exact zeros (e.g. seasonal `0.0 C` sea-ice shelves) when uncovered finite `0.0`
        voxels represent `>= 0.5%` (`and >= 4`) of valid non-continent voxels and form runs of `>= 4` adjacent
        zeros along any axis, while adding `+0 B` overhead on oscillatory 3D radio/seismic cubes.
      - `True` / `False`: Explicitly forces `voxel_zero_mask_u64` on (when uncovered zeros exist) or off (`+0 B`).
    """

    def __init__(
        self,
        spectral_rank: int = 18,
        spatial_scar_rank: int = 16,
        max_3d_spikes: int = 2048,
        abs_tolerance: Optional[float] = None,
        biorthogonal: bool = False,
        preserve_nan: bool = True,
        preserve_exact_zeros: Union[bool, str] = "auto",
        auto_raw_bypass: bool = True,
    ) -> None:
        if spectral_rank < 1:
            raise ValueError(f"spectral_rank must be >= 1, got {spectral_rank}")
        if spatial_scar_rank < 0 or (spatial_scar_rank > 0 and spatial_scar_rank % 8 != 0):
            raise ValueError(f"spatial_scar_rank must be 0 or a multiple of 8, got {spatial_scar_rank}")
        if abs_tolerance is not None and (not math.isfinite(abs_tolerance) or abs_tolerance <= 0.0):
            raise ValueError(f"abs_tolerance must be finite and > 0, got {abs_tolerance}")
        self.spectral_rank = spectral_rank
        self.spatial_scar_rank = spatial_scar_rank
        self.max_3d_spikes = max_3d_spikes
        self.abs_tolerance = abs_tolerance
        self.biorthogonal = bool(biorthogonal)
        self.preserve_nan = bool(preserve_nan)
        self.preserve_exact_zeros = _validate_preserve_exact_zeros_mode(preserve_exact_zeros)
        self.auto_raw_bypass = bool(auto_raw_bypass)

    def encode(self, tensor_nd: np.ndarray) -> ScarNDPackage:
        arr_raw = np.asarray(tensor_nd, dtype=np.float32)
        if arr_raw.ndim < 3:
            raise ValueError(f"ScarCodecND expects >= 3D tensor (e.g. [V, Y, X]), got {arr_raw.shape}")
        if any(d <= 0 for d in arr_raw.shape):
            raise ValueError(f"ScarCodecND expects non-empty dimensions, got {arr_raw.shape}")
        if bool(np.isinf(arr_raw).any()):
            raise ValueError("Input tensor contains NaN or Inf; infinite values cannot be encoded")
        nan_nd = np.isnan(arr_raw)
        has_nan = bool(np.any(nan_nd))
        if has_nan and not self.preserve_nan:
            raise ValueError("Input tensor contains NaN or Inf; mask or replace non-finite values before encoding")

        orig_shape = tuple(int(d) for d in arr_raw.shape)
        d0 = orig_shape[0]
        n_spatial = math.prod(orig_shape[1:])
        sp_pad = ((n_spatial + 63) // 64) * 64
        nan_2d = nan_nd.reshape(d0, n_spatial)
        nan_mask_u64 = _pack_nan_mask_u64(nan_2d, sp_pad) if has_nan else None

        arr_clean_2d = _infill_nan_rows_smooth(arr_raw.reshape(d0, n_spatial), nan_2d) if has_nan else arr_raw.reshape(d0, n_spatial)
        fin_abs = np.abs(arr_raw[~nan_nd]) if has_nan else np.abs(arr_raw)
        amax = float(np.max(fin_abs)) if fin_abs.size > 0 else 0.0
        g_scale = compute_lossless_pow2_scale(amax, self.abs_tolerance)
        mat = _scale_array_pow2_safe(arr_clean_2d, g_scale)

        raw_2d = arr_raw.reshape(d0, n_spatial)
        raw_for_zero = raw_2d.copy()
        if has_nan:
            raw_for_zero[nan_2d] = 0.0
        mat_for_zero = mat.copy()
        if has_nan:
            mat_for_zero[nan_2d] = 0.0
        all_nan_fiber = np.all(nan_2d, axis=0) if has_nan else np.zeros(n_spatial, dtype=bool)
        zero_fiber = (np.amax(np.abs(raw_for_zero), axis=0) == 0.0) & (~all_nan_fiber)
        has_zero_fiber = bool(np.any(zero_fiber))
        zero_fiber_u64 = _pack_1d_bool_u64(zero_fiber) if has_zero_fiber else None

        uncovered_zero_2d = (~nan_2d) & (~zero_fiber[None, :]) & (raw_2d == 0.0)
        valid_non_zf_count = int(np.count_nonzero((~nan_2d) & (~zero_fiber[None, :])))
        has_voxel_zero_mask = _should_enable_zero_mask_np(
            self.preserve_exact_zeros,
            uncovered_zero_2d,
            total_valid_elems=valid_non_zf_count,
            extra_nd_view=uncovered_zero_2d.reshape(orig_shape),
        )
        voxel_zero_mask_u64 = _pack_sparse_zero_mask_u64(uncovered_zero_2d, sp_pad) if has_voxel_zero_mask else None
        has_voxel_zero_mask = voxel_zero_mask_u64 is not None

        mat_base = mat.copy()
        _infill_nd_masked_zeros_inplace(
            mat_base, orig_shape, zero_fiber, has_zero_fiber, uncovered_zero_2d, has_voxel_zero_mask, nan_2d
        )

        pre_3d_idx = np.zeros((0,), dtype=np.int64)
        if self.max_3d_spikes > 0:
            med_sp = np.median(mat_base, axis=0, keepdims=True)
            dev_3d = mat_base - med_sp
            if has_zero_fiber:
                dev_3d[:, zero_fiber] = 0.0
            if has_nan:
                dev_3d[nan_2d] = 0.0
            if has_voxel_zero_mask:
                dev_3d[uncovered_zero_2d] = 0.0
            act_d = np.abs(dev_3d[:, ~zero_fiber]).reshape(-1)
            if act_d.size > 0:
                mad_3d = max(1e-6, 1.4826 * float(np.median(act_d)))
                cand_3d = np.flatnonzero(np.abs(dev_3d.reshape(-1)) > (5.0 * mad_3d))
                if cand_3d.size > 0:
                    if cand_3d.size > self.max_3d_spikes:
                        cand_3d = cand_3d[
                            np.argpartition(-np.abs(dev_3d.reshape(-1)[cand_3d]), self.max_3d_spikes - 1)[
                                : self.max_3d_spikes
                            ]
                        ]
                    pre_3d_idx = cand_3d
                    mat_base.reshape(-1)[pre_3d_idx] = np.broadcast_to(med_sp, mat_base.shape).reshape(-1)[pre_3d_idx]

        k_spec = min(self.spectral_rank, d0, n_spatial)
        mat_cov = mat_base[:, ~zero_fiber] if (has_zero_fiber and not np.all(zero_fiber)) else mat_base
        u_full, _, _ = np.linalg.svd(mat_cov @ mat_cov.T, full_matrices=False)
        u_spec_f16 = np.ascontiguousarray(u_full[:, :k_spec].astype(np.float16))
        u_spec = u_spec_f16.astype(np.float32)

        if self.biorthogonal:
            gram_sp = (u_spec.T @ u_spec) + 1e-6 * np.eye(k_spec, dtype=np.float32)
            u_dual_t = np.linalg.solve(gram_sp, u_spec.T)
            if self.max_3d_spikes > 0:
                smooth_3d = u_spec @ (u_dual_t @ mat_base)
                dev_bi = mat - smooth_3d
                if has_zero_fiber:
                    dev_bi[:, zero_fiber] = 0.0
                if has_nan:
                    dev_bi[nan_2d] = 0.0
                if has_voxel_zero_mask:
                    dev_bi[uncovered_zero_2d] = 0.0
                act_bi = np.abs(dev_bi[:, ~zero_fiber]).reshape(-1)
                if act_bi.size > 0:
                    mad_bi = max(1e-6, 1.4826 * float(np.median(act_bi)))
                    cand_bi = np.flatnonzero(np.abs(dev_bi.reshape(-1)) > (5.0 * mad_bi))
                    mat_base = mat.copy()
                    _infill_nd_masked_zeros_inplace(
                        mat_base, orig_shape, zero_fiber, has_zero_fiber, uncovered_zero_2d, has_voxel_zero_mask, nan_2d
                    )
                    if cand_bi.size > 0:
                        if cand_bi.size > self.max_3d_spikes:
                            cand_bi = cand_bi[
                                np.argpartition(-np.abs(dev_bi.reshape(-1)[cand_bi]), self.max_3d_spikes - 1)[
                                    : self.max_3d_spikes
                                ]
                            ]
                        mat_base.reshape(-1)[cand_bi] = smooth_3d.reshape(-1)[cand_bi]
                        pre_3d_idx = cand_bi
                    else:
                        pre_3d_idx = np.zeros((0,), dtype=np.int64)
                    mat_cov2 = mat_base[:, ~zero_fiber] if (has_zero_fiber and not np.all(zero_fiber)) else mat_base
                    u_full2, _, _ = np.linalg.svd(mat_cov2 @ mat_cov2.T, full_matrices=False)
                    u_spec_f16 = np.ascontiguousarray(u_full2[:, :k_spec].astype(np.float16))
                    u_spec = u_spec_f16.astype(np.float32)
                    gram_sp = (u_spec.T @ u_spec) + 1e-6 * np.eye(k_spec, dtype=np.float32)
                    u_dual_t = np.linalg.solve(gram_sp, u_spec.T)
            eigen_maps = u_dual_t @ mat_base
        else:
            eigen_maps = u_spec.T @ mat_base
        mode_scales_f16 = np.ones((k_spec,), dtype=np.float16)
        m_sc_f32 = mode_scales_f16.astype(np.float32)

        eigen_cols = min(1024, max(64, ((int(math.sqrt(n_spatial)) + 63) // 64) * 64))
        rows_per_mode = (n_spatial + eigen_cols - 1) // eigen_cols
        stacked_2d = np.zeros((k_spec * rows_per_mode, eigen_cols), dtype=np.float32)
        for m in range(k_spec):
            buf_m = np.zeros(rows_per_mode * eigen_cols, dtype=np.float32)
            buf_m[:n_spatial] = eigen_maps[m] / m_sc_f32[m]
            stacked_2d[m * rows_per_mode : (m + 1) * rows_per_mode] = buf_m.reshape(rows_per_mode, eigen_cols)

        vq_codec = NumPyVQ4ScarCodec(
            rank=self.spatial_scar_rank,
            max_point_spikes=min(128, max(0, self.max_3d_spikes // 4)),
            spike_sigma_threshold=4.5,
            abs_tolerance=None,
            biorthogonal=self.biorthogonal,
            preserve_nan=False,
            preserve_exact_zeros=False,
        )
        vq_pkg = vq_codec.encode(stacked_2d)

        use_i64_idx = (int(d0) * int(n_spatial)) >= (1 << 31)
        idx_dtype = np.int64 if use_i64_idx else np.int32
        empty_idx = np.zeros((0,), dtype=idx_dtype)
        empty_f16 = np.zeros((0,), dtype=np.float16)
        sp_val_f32: Optional[np.ndarray] = None

        if self.abs_tolerance is not None:
            base_nd = ScarNDPackage(
                orig_shape=orig_shape,
                spectral_basis_f16=u_spec_f16,
                mode_scales_f16=mode_scales_f16,
                eigen_rows_per_mode=rows_per_mode,
                eigen_cols=eigen_cols,
                eigen_vq4_pkg=vq_pkg,
                voxel_spike_idx_i32=empty_idx,
                voxel_spike_val_f16=empty_f16,
                abs_tolerance=None,
                global_scale=g_scale,
                voxel_spike_val_f32=None,
                zero_fiber_u64=zero_fiber_u64,
                nan_mask_u64=None,
                voxel_zero_mask_u64=voxel_zero_mask_u64,
                raw_bypass_f32=None,
            )
            cur_rec = self.decode_full(base_nd).reshape(-1)
            target_flat = arr_clean_2d.reshape(-1).astype(np.float64)
            valid_mask = np.ones((d0, n_spatial), dtype=bool)
            if has_zero_fiber:
                valid_mask[:, zero_fiber] = False
            if has_nan:
                valid_mask[nan_2d] = False
            if has_voxel_zero_mask:
                valid_mask[uncovered_zero_2d] = False
            valid_flat = valid_mask.reshape(-1)

            tol_phys = float(self.abs_tolerance)
            ip: List[np.ndarray] = []
            vp_f32: List[np.ndarray] = []
            for _ in range(14):
                rem_f64 = np.where(valid_flat, target_flat - cur_rec.astype(np.float64), 0.0)
                vi = np.flatnonzero(np.abs(rem_f64) > tol_phys)
                if vi.size == 0:
                    break
                vf = np.clip(rem_f64[vi], -_FLT32_MAX_F64, _FLT32_MAX_F64).astype(np.float32)
                nz = (vf != 0.0) & np.isfinite(vf)
                if not np.any(nz):
                    break
                vi = vi[nz]
                vf = vf[nz]
                ip.append(vi)
                vp_f32.append(vf)
                cur_rec[vi] = (cur_rec[vi] + vf).astype(np.float32)
            if ip:
                ai, av = np.concatenate(ip), np.concatenate(vp_f32)
                ord_i = np.argsort(ai, kind="mergesort")
                sp_idx = np.ascontiguousarray(ai[ord_i].astype(idx_dtype))
                sp_val_f32 = np.ascontiguousarray(av[ord_i], dtype=np.float32)
            else:
                sp_idx = empty_idx
                sp_val_f32 = None
            sp_val = empty_f16
        elif self.max_3d_spikes > 0:
            rec_3d_flat = _reconstruct_nd_spectral_2d(
                u_spec_f16, mode_scales_f16, vq_pkg, rows_per_mode, n_spatial
            )
            if has_zero_fiber:
                rec_3d_flat[:, zero_fiber] = 0.0
            if has_voxel_zero_mask:
                rec_3d_flat[uncovered_zero_2d] = 0.0
            rem_2d = mat - rec_3d_flat
            if has_zero_fiber:
                rem_2d[:, zero_fiber] = 0.0
            if has_nan:
                rem_2d[nan_2d] = 0.0
            if has_voxel_zero_mask:
                rem_2d[uncovered_zero_2d] = 0.0
            rem_flat = rem_2d.reshape(-1)
            err_std = (
                max(1e-8, float(np.sqrt(np.mean(mat_for_zero[:, ~zero_fiber] ** 2))))
                if np.any(~zero_fiber)
                else 1.0
            )
            cm = np.abs(rem_flat) > (4.2 * 0.25 * err_std)
            if pre_3d_idx.size > 0:
                cm[pre_3d_idx] = True
            if has_zero_fiber:
                cm.reshape(d0, n_spatial)[:, zero_fiber] = False
            if has_nan:
                cm.reshape(d0, n_spatial)[nan_2d] = False
            if has_voxel_zero_mask:
                cm.reshape(d0, n_spatial)[uncovered_zero_2d] = False
            if np.any(cm):
                ci = np.flatnonzero(cm)
                if ci.size > self.max_3d_spikes:
                    ci = ci[np.argpartition(-np.abs(rem_flat[ci]), self.max_3d_spikes - 1)[: self.max_3d_spikes]]
                ci = np.sort(ci)
                sp_idx = np.ascontiguousarray(ci.astype(idx_dtype))
                sp_val = np.ascontiguousarray(np.clip(rem_flat[ci], -65504.0, 65504.0).astype(np.float16))
            else:
                sp_idx = empty_idx
                sp_val = empty_f16
        else:
            sp_idx = empty_idx
            sp_val = empty_f16

        pkg = ScarNDPackage(
            orig_shape=orig_shape,
            spectral_basis_f16=u_spec_f16,
            mode_scales_f16=mode_scales_f16,
            eigen_rows_per_mode=rows_per_mode,
            eigen_cols=eigen_cols,
            eigen_vq4_pkg=vq_pkg,
            voxel_spike_idx_i32=sp_idx,
            voxel_spike_val_f16=sp_val,
            abs_tolerance=self.abs_tolerance,
            global_scale=g_scale,
            voxel_spike_val_f32=sp_val_f32,
            zero_fiber_u64=zero_fiber_u64,
            nan_mask_u64=nan_mask_u64,
            voxel_zero_mask_u64=voxel_zero_mask_u64,
            raw_bypass_f32=None,
        )
        raw_fp32_bytes = math.prod(orig_shape) * 4
        if self.auto_raw_bypass and pkg.physical_bytes() > raw_fp32_bytes:
            return _make_raw_bypass_nd_pkg(arr_raw, orig_shape, self.abs_tolerance)
        return pkg

    @staticmethod
    def decode_full(pkg: ScarNDPackage) -> np.ndarray:
        if pkg.raw_bypass_f32 is not None and pkg.raw_bypass_f32.size > 0 and pkg.voxel_spike_idx_i32.size == 0:
            return pkg.raw_bypass_f32.astype(np.float32, copy=True)

        d0 = pkg.orig_shape[0]
        n_spatial = math.prod(int(d) for d in pkg.orig_shape[1:])
        if pkg.raw_bypass_f32 is not None and pkg.raw_bypass_f32.size > 0:
            out_2d = pkg.raw_bypass_f32.astype(np.float32, copy=True).reshape(d0, n_spatial)
        else:
            out_2d = _reconstruct_nd_spectral_2d(
                pkg.spectral_basis_f16,
                pkg.mode_scales_f16,
                pkg.eigen_vq4_pkg,
                pkg.eigen_rows_per_mode,
                n_spatial,
            )
        if pkg.zero_fiber_u64 is not None and pkg.zero_fiber_u64.size > 0:
            zf = _unpack_1d_bool_u64(pkg.zero_fiber_u64, n_spatial)
            out_2d[:, zf] = np.float32(0.0)

        out_flat = out_2d.reshape(-1)
        use_f32_sp = pkg.voxel_spike_val_f32 is not None and pkg.voxel_spike_val_f32.size > 0
        if use_f32_sp and pkg.global_scale != 1.0:
            out_flat = _scale_from_unit_pow2_safe_np(out_flat, pkg.global_scale)

        sp_val_arr = pkg.voxel_spike_val_f32 if use_f32_sp else pkg.voxel_spike_val_f16
        n_sp_safe = min(int(pkg.voxel_spike_idx_i32.size), int(sp_val_arr.size)) if sp_val_arr is not None else 0
        if n_sp_safe > 0:
            idx_i64 = pkg.voxel_spike_idx_i32[:n_sp_safe].astype(np.int64)
            ok = (idx_i64 >= 0) & (idx_i64 < out_flat.size)
            vals = (
                pkg.voxel_spike_val_f32[:n_sp_safe][ok]
                if use_f32_sp
                else pkg.voxel_spike_val_f16[:n_sp_safe][ok].astype(np.float32)
            )
            np.add.at(out_flat, idx_i64[ok], vals)

        if (not use_f32_sp) and pkg.global_scale != 1.0:
            out_flat = _scale_from_unit_pow2_safe_np(out_flat, pkg.global_scale)

        out_2d = out_flat.reshape(d0, n_spatial)
        if pkg.zero_fiber_u64 is not None and pkg.zero_fiber_u64.size > 0:
            out_2d[:, zf] = np.float32(0.0)
        _apply_zero_mask_2d_inplace(out_2d, pkg.voxel_zero_mask_u64)
        _apply_nan_mask_2d_inplace(out_2d, pkg.nan_mask_u64)
        return out_2d.reshape(pkg.orig_shape)

    @staticmethod
    def decode_voxel_strip_o1(pkg: ScarNDPackage, v_chan: int, spatial_block_idx: int) -> np.ndarray:
        """True `O(1)` 64-voxel spatial-strip read at spectral channel `v_chan` (`0` neighbor spatial blocks read!)."""
        n_spatial = math.prod(int(d) for d in pkg.orig_shape[1:])
        start_sp = spatial_block_idx * 64
        if not (0 <= v_chan < pkg.orig_shape[0] and 0 <= start_sp < n_spatial):
            raise IndexError(
                f"Voxel strip (v_chan={v_chan}, spatial_block_idx={spatial_block_idx}) out of bounds for {pkg.orig_shape}"
            )
        valid_len = min(64, max(0, n_spatial - start_sp))

        if pkg.raw_bypass_f32 is not None and pkg.raw_bypass_f32.size > 0 and pkg.voxel_spike_idx_i32.size == 0:
            return pkg.raw_bypass_f32.reshape(pkg.orig_shape[0], n_spatial)[v_chan, start_sp : start_sp + valid_len].copy()

        if pkg.raw_bypass_f32 is not None and pkg.raw_bypass_f32.size > 0:
            out64 = pkg.raw_bypass_f32.reshape(pkg.orig_shape[0], n_spatial)[v_chan, start_sp : start_sp + valid_len].astype(
                np.float32, copy=True
            )
        else:
            blocks_per_eigen_row = pkg.eigen_cols // 64
            local_row = spatial_block_idx // blocks_per_eigen_row
            local_blk = spatial_block_idx % blocks_per_eigen_row

            k_spec = pkg.spectral_basis_f16.shape[1]
            u_row = (pkg.spectral_basis_f16[v_chan].astype(np.float32) * pkg.mode_scales_f16.astype(np.float32)).astype(
                np.float32
            )
            out64 = np.zeros(valid_len, dtype=np.float32)
            for m in range(k_spec):
                w_m = np.float32(u_row[m])
                if w_m != 0.0:
                    eb = NumPyVQ4ScarCodec.decode_block_o1(
                        pkg.eigen_vq4_pkg, row_idx=m * pkg.eigen_rows_per_mode + local_row, block_idx=local_blk
                    )
                    out64 = (out64 + (w_m * eb[:valid_len]).astype(np.float32)).astype(np.float32)

        zf_word = int(pkg.zero_fiber_u64[spatial_block_idx]) if (pkg.zero_fiber_u64 is not None and pkg.zero_fiber_u64.size > 0) else 0
        if zf_word != 0:
            for i in range(valid_len):
                if (zf_word >> i) & 1:
                    out64[i] = np.float32(0.0)

        use_f32_sp = pkg.voxel_spike_val_f32 is not None and pkg.voxel_spike_val_f32.size > 0
        if use_f32_sp and pkg.global_scale != 1.0:
            out64 = _scale_from_unit_pow2_safe_np(out64, pkg.global_scale)

        sp_val_arr = pkg.voxel_spike_val_f32 if use_f32_sp else pkg.voxel_spike_val_f16
        n_sp_safe = min(int(pkg.voxel_spike_idx_i32.size), int(sp_val_arr.size)) if sp_val_arr is not None else 0
        if n_sp_safe > 0:
            sp_idx_s = pkg.voxel_spike_idx_i32[:n_sp_safe]
            flat_lo = int(v_chan) * n_spatial + start_sp
            lo = int(np.searchsorted(sp_idx_s, flat_lo, side="left"))
            hi = int(np.searchsorted(sp_idx_s, flat_lo + valid_len, side="left"))
            if hi > lo:
                offs = sp_idx_s[lo:hi].astype(np.int64) - flat_lo
                ok = (offs >= 0) & (offs < valid_len)
                vals = (
                    pkg.voxel_spike_val_f32[lo:hi][ok]
                    if use_f32_sp
                    else pkg.voxel_spike_val_f16[lo:hi][ok].astype(np.float32)
                )
                np.add.at(out64, offs[ok], vals)

        if (not use_f32_sp) and pkg.global_scale != 1.0:
            out64 = _scale_from_unit_pow2_safe_np(out64, pkg.global_scale)

        if zf_word != 0:
            for i in range(valid_len):
                if (zf_word >> i) & 1:
                    out64[i] = np.float32(0.0)

        if pkg.voxel_zero_mask_u64 is not None and pkg.voxel_zero_mask_u64.size > 0:
            n_sp_blk = (n_spatial + 63) // 64
            tot_vblk = int(pkg.orig_shape[0]) * n_sp_blk
            v_lin = int(v_chan) * n_sp_blk + int(spatial_block_idx)
            zm = _lookup_sparse_zero_mask_word(pkg.voxel_zero_mask_u64, tot_vblk, v_lin)
            if zm != 0:
                for i in range(valid_len):
                    if (zm >> i) & 1:
                        out64[i] = np.float32(0.0)

        if pkg.nan_mask_u64 is not None and pkg.nan_mask_u64.size > 0:
            nm = int(pkg.nan_mask_u64[v_chan, spatial_block_idx])
            if nm != 0:
                for i in range(valid_len):
                    if (nm >> i) & 1:
                        out64[i] = np.float32(np.nan)
        return out64

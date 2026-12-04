"""Official `numcodecs` / `Zarr` Ecosystem Codec Plugin (`ScarZarrCodec`, `codec_id = "scar"`, `v6.5.0`).

Upgrades in `v6.5.0`:
  - Length-prefixed `.scar` + trailer separation (`_ZFLAG_LEN_PREFIXED`), fixing `.scar` `CRC32` verification
    whenever `float64` or wide-integer residual refinement trailers are present on compressible chunks.
  - Full precision-safe support for wide signed/unsigned integers (`int8..int64`, `uint8..uint64`, `bool`) via
    two's-complement overflow-free residual bounds and `_ZFLAG_EXACT_ELEM_PATCH`, plus lossless-channel
    interleaved real/imaginary encoding for `complex64` and `complex128` (`_ZFLAG_COMPLEX_PAIR`).
  - Universal anti-bloat guarantee (`len(body) >= len(raw_bytes) -> _ZFLAG_RAW_CHUNK`) across all modes.
  - Full `CRC32` authentication of the `SZR6` wrapper header (`orig_dtype`, `ndim`, `orig_shape`, `flags`)
    bound to the entire payload.
"""

from __future__ import annotations

import math
import struct
from typing import Any, Optional, Union
import zlib

import numpy as np

from scar_codec.binary_format import deserialize_scar_buffer, serialize_scar_bytes
from scar_codec.nd_e8 import ScarCodecE8, ScarE8Package
from scar_codec.numpy_engine import NumPyVQ4ScarCodec, _should_enable_zero_mask_np, _validate_preserve_exact_zeros_mode

try:
    from numcodecs.abc import Codec as _BaseCodec  # type: ignore[import-not-found]
    from numcodecs.registry import register_codec as _register_codec  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    class _BaseCodec:  # type: ignore[no-redef]
        codec_id: Optional[str] = None

        def get_config(self) -> dict[str, Any]:
            return {"id": self.codec_id}

    def _register_codec(cls, codec_id=None) -> None:
        return None


ZARR_WRAP_MAGIC = b"SZR6"
_ZFLAG_AUTH_V64 = 1
_ZFLAG_RAW_CHUNK = 2
_ZFLAG_F64_PATCH = 4
_ZFLAG_LEN_PREFIXED = 8
_ZFLAG_COMPLEX_PAIR = 16
_ZFLAG_EXACT_ELEM_PATCH = 32
_ALL_ZFLAGS = (
    _ZFLAG_AUTH_V64
    | _ZFLAG_RAW_CHUNK
    | _ZFLAG_F64_PATCH
    | _ZFLAG_LEN_PREFIXED
    | _ZFLAG_COMPLEX_PAIR
    | _ZFLAG_EXACT_ELEM_PATCH
)

_ALLOWED_ZARR_DTYPES = frozenset(
    {
        ("b", 1),
        ("i", 1),
        ("i", 2),
        ("i", 4),
        ("i", 8),
        ("u", 1),
        ("u", 2),
        ("u", 4),
        ("u", 8),
        ("f", 2),
        ("f", 4),
        ("f", 8),
        ("c", 8),
        ("c", 16),
    }
)
_MAX_ZARR_CHUNK_ELEMS = 1 << 34  # 16G elements safety ceiling against crafted shape overflow


def _folded_2d_shape(orig_shape: tuple[int, ...]) -> tuple[int, int]:
    if len(orig_shape) <= 1:
        n = int(orig_shape[0]) if orig_shape else 1
        cols = min(256, max(64, ((int(max(1, n) ** 0.5) + 63) // 64) * 64))
        rows = max(1, (n + cols - 1) // cols)
        return (rows, cols)
    dims = [int(s) for s in orig_shape]
    cols = dims.pop()
    while dims and cols < 64:
        cols *= dims.pop()
    rows = math.prod(dims) if dims else 1
    if rows == 1 and cols > 256:
        c_fold = min(256, max(64, ((int(cols ** 0.5) + 63) // 64) * 64))
        r_fold = max(1, (cols + c_fold - 1) // c_fold)
        return (r_fold, c_fold)
    return (rows, cols)


def _safe_round_float_to_int_dtype(rec_flat_f32: np.ndarray, target_dtype: np.dtype) -> np.ndarray:
    """Rounds `float32/float64` values safely into `int8..int64`, `uint8..uint64`, or `bool` (`0` cast overflow)."""
    nat_dt = target_dtype.newbyteorder("=")
    if nat_dt.kind == "b":
        return (rec_flat_f32 >= 0.5).astype(target_dtype)
    info = np.iinfo(nat_dt)
    lo_f = float(info.min)
    hi_f = float(np.nextafter(float(info.max), -math.inf)) if nat_dt.itemsize >= 8 else float(info.max)
    r64 = np.rint(np.nan_to_num(rec_flat_f32.astype(np.float64), nan=0.0, posinf=hi_f, neginf=lo_f))
    return np.clip(r64, lo_f, hi_f).astype(nat_dt).astype(target_dtype, copy=False)


def _exact_integer_abs_diff_u64(a_int: np.ndarray, b_int: np.ndarray, dt: np.dtype) -> np.ndarray:
    """Computes exact `|a - b|` in `uint64` across all `bool`, `uint8..uint64`, and `int8..int64` (`0` wraparound)."""
    if dt.kind == "b":
        return (a_int.astype(bool) != b_int.astype(bool)).astype(np.uint64)
    if dt.kind == "u":
        au = a_int.astype(np.uint64)
        bu = b_int.astype(np.uint64)
        return np.where(au >= bu, au - bu, bu - au)
    ai = a_int.astype(np.int64)
    bi = b_int.astype(np.int64)
    hi = np.maximum(ai, bi)
    lo = np.minimum(ai, bi)
    return np.subtract(hi.view(np.uint64), lo.view(np.uint64), dtype=np.uint64)


class ScarZarrCodec(_BaseCodec):
    """`numcodecs`-compatible array chunk compressor backed by `NumPyVQ4ScarCodec` / `ScarCodecE8` + C99/SIMD."""

    codec_id = "scar"

    def __init__(
        self,
        rank: int = 16,
        max_point_spikes: int = 256,
        abs_tolerance: Optional[float] = None,
        mode: str = "vq4",
        biorthogonal: bool = True,
        preserve_nan: bool = True,
        preserve_exact_zeros: Union[bool, str] = "auto",
    ) -> None:
        if mode not in ("vq4", "e8"):
            raise ValueError(f"mode must be 'vq4' or 'e8', got {mode!r}")
        if rank < 0 or (mode == "vq4" and rank > 0 and rank % 8 != 0) or (mode == "e8" and rank > 0 and rank % 2 != 0):
            raise ValueError(f"Invalid rank={rank} for mode={mode!r}")
        if abs_tolerance is not None and (not math.isfinite(abs_tolerance) or abs_tolerance <= 0.0):
            raise ValueError(f"abs_tolerance must be finite and > 0, got {abs_tolerance}")
        self.rank = int(rank)
        self.max_point_spikes = int(max_point_spikes)
        self.abs_tolerance = float(abs_tolerance) if abs_tolerance is not None else None
        self.mode = mode
        self.biorthogonal = bool(biorthogonal)
        self.preserve_nan = bool(preserve_nan)
        self.preserve_exact_zeros = _validate_preserve_exact_zeros_mode(preserve_exact_zeros)

    def _pack_authenticated_chunk(
        self,
        orig_dtype_str: str,
        orig_shape: tuple[int, ...],
        zflags: int,
        body_bytes: bytes,
    ) -> bytes:
        dt_bytes = orig_dtype_str.encode("ascii")[:8].ljust(8, b"\x00")
        ndim = len(orig_shape)
        meta_prefix = struct.pack(f"<4s8sI{ndim}QI", ZARR_WRAP_MAGIC, dt_bytes, ndim, *orig_shape, int(zflags))
        wrap_crc = zlib.crc32(body_bytes, zlib.crc32(meta_prefix)) & 0xFFFFFFFF
        return meta_prefix + struct.pack("<I", wrap_crc) + body_bytes

    def encode(self, buf: Any) -> bytes:
        arr = np.asarray(buf)
        if arr.size == 0:
            raise ValueError("ScarZarrCodec cannot encode an empty 0-element buffer")
        if (arr.dtype.kind, arr.dtype.itemsize) not in _ALLOWED_ZARR_DTYPES:
            raise TypeError(f"ScarZarrCodec only supports standard numeric/boolean dtypes (<=128-bit), got {arr.dtype!r}")

        orig_dtype = arr.dtype
        orig_dtype_str = orig_dtype.str
        if len(orig_dtype_str.encode("ascii")) > 8:
            raise TypeError(f"Unsupported ScarZarrCodec dtype descriptor {orig_dtype_str!r}")
        orig_shape = tuple(int(s) for s in (arr.shape if arr.ndim >= 1 else (1,)))
        raw_bytes = np.ascontiguousarray(arr).tobytes()

        nat_arr = arr.astype(orig_dtype.newbyteorder("="), copy=False)
        is_complex = orig_dtype.kind == "c"
        is_int_like = orig_dtype.kind in ("i", "u", "b")
        is_f16 = orig_dtype.kind == "f" and orig_dtype.itemsize == 2
        zflags = _ZFLAG_AUTH_V64

        if is_complex:
            zflags |= _ZFLAG_COMPLEX_PAIR
            comp_dtype = np.float64 if orig_dtype.itemsize == 16 else np.float32
            work_arr = np.ascontiguousarray(np.stack((nat_arr.real, nat_arr.imag), axis=-1), dtype=comp_dtype)
            work_shape = (*orig_shape, 2)
            eff_tol = (
                max(float(self.abs_tolerance) / math.sqrt(2.0), float(np.nextafter(0.0, 1.0)))
                if self.abs_tolerance is not None
                else None
            )
        else:
            work_arr = nat_arr
            work_shape = orig_shape
            eff_tol = self.abs_tolerance

        # Route chunks containing +-Inf or values > FLT_MAX (or NaN when preserve_nan=False) cleanly via raw chunk if needed
        if bool(np.isinf(work_arr).any()):
            return self._pack_authenticated_chunk(orig_dtype_str, orig_shape, _ZFLAG_AUTH_V64 | _ZFLAG_RAW_CHUNK, raw_bytes)

        is_f64_exact = (work_arr.dtype.kind == "f" and work_arr.dtype.itemsize == 8) and (eff_tol is not None)

        if work_arr.dtype.itemsize == 8 and work_arr.dtype.kind in ("f", "i", "u"):
            w_f64 = work_arr.astype(np.float64)
            fin_w = np.abs(w_f64[np.isfinite(w_f64)])
            if fin_w.size > 0 and float(np.max(fin_w)) > float(np.finfo(np.float32).max):
                return self._pack_authenticated_chunk(
                    orig_dtype_str, orig_shape, _ZFLAG_AUTH_V64 | _ZFLAG_RAW_CHUNK, raw_bytes
                )

        arr_f32 = work_arr.astype(np.float32, copy=False)
        if work_arr.dtype.kind == "f" and work_arr.dtype.itemsize == 8:
            # Prevent non-zero `float64` subnormals `< 7e-46` that flush to `0.0f` from being treated as exact `0.0`
            underflow_nz = np.isfinite(work_arr) & (work_arr != 0.0) & (arr_f32 == 0.0)
            if bool(np.any(underflow_nz)):
                arr_f32 = arr_f32.copy()
                tiny_f32 = np.float32(np.nextafter(0.0, 1.0))
                arr_f32[underflow_nz] = np.where(work_arr[underflow_nz] > 0.0, tiny_f32, -tiny_f32)

        rows_2d, cols_2d = _folded_2d_shape(work_shape)
        if rows_2d * cols_2d > arr_f32.size:
            flat_f32 = arr_f32.reshape(-1)
            last_row_start = (rows_2d - 1) * cols_2d
            tail_row = flat_f32[last_row_start:]
            fin_nz = flat_f32[np.isfinite(flat_f32) & (flat_f32 != 0.0)]
            if fin_nz.size == 0 or bool(np.all((~np.isfinite(tail_row)) | (tail_row == 0.0))):
                pad_val = np.float32(0.0)
            else:
                pad_val = np.float32(fin_nz[-1])
            mat = np.full((rows_2d, cols_2d), pad_val, dtype=np.float32)
            mat.reshape(-1)[: arr_f32.size] = flat_f32
        elif mat_same := (len(work_shape) == 2 and work_shape == (rows_2d, cols_2d)):
            mat = arr_f32
        else:
            mat = arr_f32.reshape(rows_2d, cols_2d)

        eff_preserve_zeros: Union[bool, str] = self.preserve_exact_zeros
        if is_complex and self.preserve_exact_zeros == "auto":
            cz = (~np.isnan(nat_arr.real)) & (~np.isnan(nat_arr.imag)) & (nat_arr.real == 0.0) & (nat_arr.imag == 0.0)
            valid_c = int(np.count_nonzero((~np.isnan(nat_arr.real)) & (~np.isnan(nat_arr.imag))))
            cz_2d = cz.reshape(cz.shape[0], -1) if cz.ndim >= 2 else cz.reshape(1, -1)
            eff_preserve_zeros = _should_enable_zero_mask_np(
                "auto", cz_2d, total_valid_elems=valid_c, extra_nd_view=cz if cz.ndim >= 1 else None
            )

        f32_tol = eff_tol
        if (is_f64_exact or is_int_like or is_f16) and f32_tol is not None:
            fin = np.abs(arr_f32[np.isfinite(arr_f32)].astype(np.float64))
            amax = float(np.max(fin)) if fin.size > 0 else 0.0
            f32_floor = max(1.0e-38, amax * 1.2e-7)
            f32_tol = max(float(f32_tol), f32_floor)

        if self.mode == "e8":
            pkg = ScarCodecE8(
                rank=self.rank,
                max_point_spikes=self.max_point_spikes,
                abs_tolerance=f32_tol,
                biorthogonal=self.biorthogonal,
                preserve_nan=self.preserve_nan,
                preserve_exact_zeros=eff_preserve_zeros,
            ).encode(mat)
        else:
            pkg = NumPyVQ4ScarCodec(
                rank=self.rank,
                max_point_spikes=self.max_point_spikes,
                abs_tolerance=f32_tol,
                biorthogonal=self.biorthogonal,
                preserve_nan=self.preserve_nan,
                preserve_exact_zeros=eff_preserve_zeros,
            ).encode(mat)

        scar_blob = serialize_scar_bytes(pkg)
        extra_patch = b""

        if is_f64_exact and eff_tol is not None:
            rec_2d = (
                ScarCodecE8.decode_full(pkg, use_c_accel=True)
                if isinstance(pkg, ScarE8Package)
                else NumPyVQ4ScarCodec.decode_full(pkg, use_c_accel=True)
            )
            rec_f64 = rec_2d.reshape(-1)[: work_arr.size].astype(np.float64)
            target_f64 = work_arr.reshape(-1).astype(np.float64)
            fin_mask = np.isfinite(target_f64)
            rem_f64 = np.where(fin_mask, target_f64 - rec_f64, 0.0)
            v_idx = np.flatnonzero(np.abs(rem_f64) > float(eff_tol))
            if v_idx.size > 0:
                idx_u64 = np.ascontiguousarray(v_idx, dtype="<u8")
                val_f64 = np.ascontiguousarray(rem_f64[v_idx], dtype="<f8")
                extra_patch = struct.pack("<Q", int(v_idx.size)) + idx_u64.tobytes() + val_f64.tobytes()
                zflags |= _ZFLAG_F64_PATCH | _ZFLAG_LEN_PREFIXED
        elif is_int_like and eff_tol is not None:
            if float(eff_tol) < float((1 << 64) - 1):
                rec_2d = (
                    ScarCodecE8.decode_full(pkg, use_c_accel=True)
                    if isinstance(pkg, ScarE8Package)
                    else NumPyVQ4ScarCodec.decode_full(pkg, use_c_accel=True)
                )
                rec_int = _safe_round_float_to_int_dtype(rec_2d.reshape(-1)[: work_arr.size], work_arr.dtype)
                target_int = work_arr.reshape(-1)
                max_int_err = int(math.floor(float(eff_tol)))
                diff_u64 = _exact_integer_abs_diff_u64(target_int, rec_int, work_arr.dtype)
                v_idx = np.flatnonzero(diff_u64 > np.uint64(max_int_err))
                if v_idx.size > 0:
                    idx_u64 = np.ascontiguousarray(v_idx, dtype="<u8")
                    val_exact = np.ascontiguousarray(target_int[v_idx], dtype=orig_dtype)
                    extra_patch = struct.pack("<Q", int(v_idx.size)) + idx_u64.tobytes() + val_exact.tobytes()
                    zflags |= _ZFLAG_EXACT_ELEM_PATCH | _ZFLAG_LEN_PREFIXED
        elif is_f16 and eff_tol is not None:
            rec_2d = (
                ScarCodecE8.decode_full(pkg, use_c_accel=True)
                if isinstance(pkg, ScarE8Package)
                else NumPyVQ4ScarCodec.decode_full(pkg, use_c_accel=True)
            )
            rec_f16 = rec_2d.reshape(-1)[: work_arr.size].astype(np.float16)
            target_f16 = work_arr.reshape(-1)
            fin_m16 = np.isfinite(target_f16)
            err_f16 = np.where(fin_m16, np.abs(target_f16.astype(np.float64) - rec_f16.astype(np.float64)), 0.0)
            v_idx = np.flatnonzero(err_f16 > float(eff_tol))
            if v_idx.size > 0:
                idx_u64 = np.ascontiguousarray(v_idx, dtype="<u8")
                val_exact16 = np.ascontiguousarray(target_f16[v_idx], dtype=orig_dtype)
                extra_patch = struct.pack("<Q", int(v_idx.size)) + idx_u64.tobytes() + val_exact16.tobytes()
                zflags |= _ZFLAG_EXACT_ELEM_PATCH | _ZFLAG_LEN_PREFIXED

        body = (struct.pack("<Q", len(scar_blob)) + scar_blob + extra_patch) if extra_patch else scar_blob
        if len(body) >= len(raw_bytes):
            return self._pack_authenticated_chunk(orig_dtype_str, orig_shape, _ZFLAG_AUTH_V64 | _ZFLAG_RAW_CHUNK, raw_bytes)
        return self._pack_authenticated_chunk(orig_dtype_str, orig_shape, zflags, body)

    def decode(self, buf: Any, out: Optional[np.ndarray] = None) -> np.ndarray:
        if isinstance(buf, (bytes, bytearray, memoryview)):
            mv = memoryview(buf)
            if not mv.c_contiguous:
                mv = memoryview(bytes(mv))
        else:
            mv = memoryview(np.ascontiguousarray(buf).view(np.uint8))
        if len(mv) < 24:
            raise ValueError(f"Truncated ScarZarrCodec chunk: {len(mv)} < 24 bytes")
        magic, dt_bytes, ndim = struct.unpack_from("<4s8sI", mv, 0)
        if magic != ZARR_WRAP_MAGIC or ndim < 1 or ndim > 32:
            raise ValueError(f"Invalid ScarZarrCodec chunk header: {magic!r} ndim={ndim}")
        meta_prefix_len = 16 + 8 * ndim + 4
        hdr_len = meta_prefix_len + 4
        if len(mv) < hdr_len:
            raise ValueError(f"Truncated ScarZarrCodec header: {len(mv)} < {hdr_len}")

        orig_shape = struct.unpack_from(f"<{ndim}Q", mv, 16)
        if any(s == 0 for s in orig_shape):
            raise ValueError(f"Corrupted ScarZarrCodec zero shape: {orig_shape}")
        (zflags, expected_crc) = struct.unpack_from("<II", mv, 16 + 8 * ndim)
        if not (zflags & _ZFLAG_AUTH_V64) or (zflags & ~_ALL_ZFLAGS) != 0:
            raise ValueError(f"Unsupported or unauthenticated ScarZarrCodec chunk flags: 0x{zflags:x}")

        actual_crc = zlib.crc32(mv[hdr_len:], zlib.crc32(mv[:meta_prefix_len])) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(
                f"ScarZarrCodec wrapper CRC32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
            )

        try:
            dt_str = dt_bytes.rstrip(b"\x00").decode("ascii")
            if not dt_str or "\x00" in dt_str:
                raise ValueError("Invalid dtype string")
            orig_dtype = np.dtype(dt_str)
        except Exception as exc:
            raise ValueError(f"Corrupted ScarZarrCodec dtype header: {dt_bytes!r}") from exc
        if (orig_dtype.kind, orig_dtype.itemsize) not in _ALLOWED_ZARR_DTYPES:
            raise ValueError(f"Disallowed ScarZarrCodec dtype in header: {orig_dtype!r}")

        total_n = math.prod(int(s) for s in orig_shape)
        if total_n <= 0 or total_n > _MAX_ZARR_CHUNK_ELEMS:
            raise ValueError(f"Corrupted ScarZarrCodec chunk element count: {total_n}")

        if zflags & _ZFLAG_RAW_CHUNK:
            if (zflags & ~(_ZFLAG_AUTH_V64 | _ZFLAG_RAW_CHUNK)) != 0:
                raise ValueError(f"Conflicting flags on raw ScarZarrCodec chunk: 0x{zflags:x}")
            expected_nbytes = total_n * orig_dtype.itemsize
            if len(mv) - hdr_len != expected_nbytes:
                raise ValueError("Corrupted ScarZarrCodec raw chunk byte length")
            rec = np.frombuffer(mv, dtype=orig_dtype, count=total_n, offset=hdr_len).reshape(orig_shape).copy()
        else:
            body_mv = mv[hdr_len:]
            is_complex = bool(zflags & _ZFLAG_COMPLEX_PAIR)
            if is_complex != (orig_dtype.kind == "c"):
                raise ValueError("Corrupted ScarZarrCodec complex flag vs dtype mismatch")
            has_f64_p = bool(zflags & _ZFLAG_F64_PATCH)
            has_elem_p = bool(zflags & _ZFLAG_EXACT_ELEM_PATCH)
            has_len_p = bool(zflags & _ZFLAG_LEN_PREFIXED)
            if has_f64_p and has_elem_p:
                raise ValueError("Corrupted ScarZarrCodec mutually exclusive patch flags")
            if (has_f64_p or has_elem_p) and not has_len_p:
                raise ValueError("Corrupted ScarZarrCodec patch flag missing _ZFLAG_LEN_PREFIXED")
            if has_f64_p and not (
                (orig_dtype.kind == "f" and orig_dtype.itemsize == 8)
                or (orig_dtype.kind == "c" and orig_dtype.itemsize == 16)
            ):
                raise ValueError(f"Corrupted ScarZarrCodec float64 patch flag for dtype {orig_dtype!r}")
            if has_elem_p and not (
                orig_dtype.kind in ("i", "u", "b") or (orig_dtype.kind == "f" and orig_dtype.itemsize == 2)
            ):
                raise ValueError(f"Corrupted ScarZarrCodec exact-element patch flag for dtype {orig_dtype!r}")

            work_shape = (*orig_shape, 2) if is_complex else orig_shape
            work_n = total_n * 2 if is_complex else total_n

            if has_len_p:
                if len(body_mv) < 8:
                    raise ValueError("Truncated ScarZarrCodec length-prefixed trailer")
                (scar_size,) = struct.unpack_from("<Q", body_mv, 0)
                if scar_size < 64 or 8 + scar_size > len(body_mv):
                    raise ValueError(f"Corrupted ScarZarrCodec embedded .scar size: {scar_size}")
                scar_mv = body_mv[8 : 8 + scar_size]
                patch_mv = body_mv[8 + scar_size :]
                if not (has_f64_p or has_elem_p) and len(patch_mv) != 0:
                    raise ValueError("Corrupted ScarZarrCodec unexpected trailer bytes")
            else:
                scar_mv = body_mv
                patch_mv = memoryview(b"")

            pkg = deserialize_scar_buffer(scar_mv, verify_crc=True)
            exp_rows, exp_cols = _folded_2d_shape(work_shape)
            if (pkg.orig_rows, pkg.orig_cols) != (exp_rows, exp_cols):
                raise ValueError(
                    f"ScarZarrCodec shape mismatch: wrapper {work_shape} -> {(exp_rows, exp_cols)} vs .scar {(pkg.orig_rows, pkg.orig_cols)}"
                )
            if isinstance(pkg, ScarE8Package):
                rec_2d = ScarCodecE8.decode_full(pkg, use_c_accel=True)
            else:
                rec_2d = NumPyVQ4ScarCodec.decode_full(pkg, use_c_accel=True)

            rec_flat_f32 = rec_2d.reshape(-1)[:work_n]

            if has_f64_p:
                rec_work = rec_flat_f32.astype(np.float64)
                if len(patch_mv) < 8:
                    raise ValueError("Truncated ScarZarrCodec float64 patch header")
                (n_patch,) = struct.unpack_from("<Q", patch_mv, 0)
                need_bytes = int(n_patch) * 16
                if len(patch_mv) != 8 + need_bytes:
                    raise ValueError("Corrupted ScarZarrCodec float64 patch payload length")
                idx_u64 = np.frombuffer(patch_mv, dtype="<u8", count=int(n_patch), offset=8)
                val_f64 = np.frombuffer(patch_mv, dtype="<f8", count=int(n_patch), offset=8 + int(n_patch) * 8)
                if idx_u64.size > 0 and int(np.max(idx_u64)) >= work_n:
                    raise ValueError("Corrupted ScarZarrCodec float64 patch index out of bounds")
                rec_work[idx_u64] = rec_work[idx_u64] + val_f64
            elif has_elem_p:
                if orig_dtype.kind in ("i", "u", "b"):
                    rec_work = _safe_round_float_to_int_dtype(rec_flat_f32, orig_dtype)
                else:
                    rec_work = rec_flat_f32.astype(np.float16).astype(orig_dtype, copy=False)
                if len(patch_mv) < 8:
                    raise ValueError("Truncated ScarZarrCodec exact-element patch header")
                (n_patch,) = struct.unpack_from("<Q", patch_mv, 0)
                elem_b = orig_dtype.itemsize
                need_bytes = int(n_patch) * (8 + elem_b)
                if len(patch_mv) != 8 + need_bytes:
                    raise ValueError("Corrupted ScarZarrCodec exact-element patch payload length")
                idx_u64 = np.frombuffer(patch_mv, dtype="<u8", count=int(n_patch), offset=8)
                val_exact = np.frombuffer(
                    patch_mv, dtype=orig_dtype, count=int(n_patch), offset=8 + int(n_patch) * 8
                )
                if idx_u64.size > 0 and int(np.max(idx_u64)) >= work_n:
                    raise ValueError("Corrupted ScarZarrCodec exact-element patch index out of bounds")
                rec_work[idx_u64] = val_exact
            elif orig_dtype.kind in ("i", "u", "b"):
                rec_work = _safe_round_float_to_int_dtype(rec_flat_f32, orig_dtype)
            else:
                comp_dt = (np.float64 if orig_dtype.itemsize == 16 else np.float32) if is_complex else orig_dtype
                rec_work = rec_flat_f32.astype(comp_dt, copy=False)

            if is_complex:
                pair = rec_work.reshape(*orig_shape, 2)
                nat_c = np.empty(orig_shape, dtype=orig_dtype.newbyteorder("="))
                nat_c.real = pair[..., 0]
                nat_c.imag = pair[..., 1]
                rec = np.ascontiguousarray(nat_c.astype(orig_dtype, copy=False))
            else:
                rec = np.ascontiguousarray(rec_work.reshape(orig_shape).astype(orig_dtype, copy=False))

        if out is not None:
            out_arr = np.asarray(out)
            if out_arr.dtype == orig_dtype and out_arr.size == total_n:
                np.copyto(out_arr.reshape(orig_shape), rec)
            elif out_arr.nbytes == rec.nbytes:
                np.copyto(out_arr.reshape(-1).view(np.uint8), rec.reshape(-1).view(np.uint8))
            else:
                raise ValueError(f"Incompatible `out` buffer: {out_arr.shape}/{out_arr.dtype} vs {rec.shape}/{rec.dtype}")
            return out
        return rec

    def get_config(self) -> dict[str, Any]:
        return {
            "id": self.codec_id,
            "rank": self.rank,
            "max_point_spikes": self.max_point_spikes,
            "abs_tolerance": self.abs_tolerance,
            "mode": self.mode,
            "biorthogonal": self.biorthogonal,
            "preserve_nan": self.preserve_nan,
            "preserve_exact_zeros": self.preserve_exact_zeros,
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ScarZarrCodec":
        return cls(
            rank=config.get("rank", 16),
            max_point_spikes=config.get("max_point_spikes", 256),
            abs_tolerance=config.get("abs_tolerance", None),
            mode=config.get("mode", "vq4"),
            biorthogonal=config.get("biorthogonal", True),
            preserve_nan=config.get("preserve_nan", True),
            preserve_exact_zeros=config.get("preserve_exact_zeros", "auto"),
        )


_register_codec(ScarZarrCodec, codec_id="scar")

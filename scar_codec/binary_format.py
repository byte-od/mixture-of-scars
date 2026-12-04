"""Canonical `.scar` On-Disk Binary Container & Zero-Copy `mmap` Random Block Reader (`ScarCodec v6.5.0`).

Provides:
  - Fixed 64-byte SIMD-aligned header (`b"SCARv6\\x00\\x00"`) + 64-byte-aligned little-endian sections.
  - Supports BOTH `NumPyVQ4ScarPackage` (`2.0 bpw` D4-LUT256) and `ScarE8Package` (`1.000 bpw` Gosset E8)
    with lossless IEEE-754 power-of-two `global_scale`, `float32` Sterbenz-Dekker `abs_tolerance` spikes,
    `int64` (`>2GV`) flat spike indices, lossless `uint64` `NaN` bitmasks (`FLAG_HAS_NAN_MASK`),
    structural contiguity exact-zero bitmasks (`FLAG_HAS_ZERO_MASK = 64`), raw incompressible bypass,
    strict sorted/bounds spike validation, and full `CRC32` verification (`header + payload`).
  - `ScarMmapFile`: opens `.scar` files via OS `mmap(ACCESS_READ)` with **`verify_crc=True` by default**
    and zero heap decompression, passing raw `mmap` pointers directly into C99/SIMD kernels.
  - `save_scarfield_v7_container` / `ScarFieldMmapContainer`: Zero-pickle `CRC32` (`header + body`) +
    structural header validation + `mmap` binary container for `ScarField`.
"""

from __future__ import annotations

import json
import math
import mmap
from pathlib import Path
import struct
from typing import Any, BinaryIO, Dict, Optional, Union
import zlib

import numpy as np

from scar_codec.nd_e8 import ScarCodecE8, ScarE8Package
from scar_codec.numpy_engine import NumPyVQ4ScarCodec, NumPyVQ4ScarPackage, _validate_sparse_zero_mask_u64

SCAR_MAGIC = b"SCARv6\x00\x00"
SCARFIELD_MAGIC = b"SCARFDv7"
# 8s (8) + 8*I (32) + f (4) + I (4) + f (4) + 3*I (12) = 64 bytes exact!
HEADER_STRUCT = struct.Struct("<8sIIIIIIIIfIfIII")
assert HEADER_STRUCT.size == 64

FLAG_HAS_TOLERANCE = 1
FLAG_E8_MODE = 2
FLAG_F32_SPIKES = 4
FLAG_HAS_NAN_MASK = 8
FLAG_SPIKE_IDX_I64 = 16
FLAG_RAW_BYPASS = 32
FLAG_HAS_ZERO_MASK = 64
FLAG_F64_TOLERANCE = 128
_ALL_SCAR_FLAGS = (
    FLAG_HAS_TOLERANCE
    | FLAG_E8_MODE
    | FLAG_F32_SPIKES
    | FLAG_HAS_NAN_MASK
    | FLAG_SPIKE_IDX_I64
    | FLAG_RAW_BYPASS
    | FLAG_HAS_ZERO_MASK
    | FLAG_F64_TOLERANCE
)
_F32_MIN_SUBNORMAL_F64 = float(np.nextafter(np.float32(0.0), np.float32(1.0)))
_F32_MAX_F64 = float(np.finfo(np.float32).max)


def _align64(offset: int) -> int:
    return (offset + 63) & ~63


def _to_serializable_pkg(pkg) -> Union[NumPyVQ4ScarPackage, ScarE8Package]:
    if isinstance(pkg, (NumPyVQ4ScarPackage, ScarE8Package)):
        return pkg
    return NumPyVQ4ScarPackage.from_torch_package(pkg)


def serialize_scar_bytes(pkg) -> bytes:
    """Serializes a `NumPyVQ4ScarPackage`, `PhysicalVQ4ScarPackage`, or `ScarE8Package` into `.scar` bytes."""
    spkg = _to_serializable_pkg(pkg)
    is_e8 = isinstance(spkg, ScarE8Package)
    is_raw_bypass = (
        spkg.raw_bypass_f32 is not None
        and spkg.raw_bypass_f32.size > 0
        and spkg.spike_flat_idx_i32.size == 0
    )
    use_f32_sp = (not is_raw_bypass) and (spkg.spike_residual_f32 is not None and spkg.spike_residual_f32.size > 0)
    has_nan_mask = (not is_raw_bypass) and (spkg.nan_mask_u64 is not None and spkg.nan_mask_u64.size > 0)
    zm_arr = getattr(spkg, "zero_mask_u64", None)
    has_zero_mask = (not is_raw_bypass) and (zm_arr is not None and zm_arr.size > 0)

    if is_raw_bypass:
        arrays = [np.ascontiguousarray(spkg.raw_bypass_f32, dtype="<f4")]
        num_spikes_total = 0
        use_i64_sp = False
    else:
        sp_src = spkg.spike_residual_f32 if use_f32_sp else spkg.spike_residual_f16
        num_spikes_total = min(int(spkg.spike_flat_idx_i32.size), int(sp_src.size)) if sp_src is not None else 0
        use_i64_sp = (
            spkg.spike_flat_idx_i32.dtype == np.int64
            or (int(spkg.orig_rows) * int(spkg.padded_cols)) >= (1 << 31)
            or num_spikes_total >= (1 << 31)
        )
        sp_idx_dt = "<i8" if use_i64_sp else "<i4"
        sp_idx_arr = np.ascontiguousarray(spkg.spike_flat_idx_i32[:num_spikes_total], dtype=sp_idx_dt)
        sp_val_arr = (
            np.ascontiguousarray(spkg.spike_residual_f32[:num_spikes_total], dtype="<f4")
            if use_f32_sp
            else np.ascontiguousarray(spkg.spike_residual_f16[:num_spikes_total], dtype="<f2")
        )

        if is_e8:
            arrays = [
                np.ascontiguousarray(spkg.d_eq_f16, dtype="<f2"),
                np.ascontiguousarray(spkg.e8_codes_u8, dtype="<u1"),
                np.ascontiguousarray(spkg.scales_f16, dtype="<f2"),
                np.ascontiguousarray(spkg.a_scar_u8, dtype="<u1"),
                np.ascontiguousarray(spkg.a_scales_f16, dtype="<f2"),
                np.ascontiguousarray(spkg.b_scar_u8, dtype="<u1"),
                np.ascontiguousarray(spkg.b_row_scales_f16, dtype="<f2"),
                sp_idx_arr,
                sp_val_arr,
            ]
        else:
            arrays = [
                np.ascontiguousarray(spkg.lut256_f16, dtype="<f2"),
                np.ascontiguousarray(spkg.d_eq_f16, dtype="<f2"),
                np.ascontiguousarray(spkg.codes_u32, dtype="<u4"),
                np.ascontiguousarray(spkg.scales_f16, dtype="<f2"),
                np.ascontiguousarray(spkg.a_scar_u8, dtype="<u1"),
                np.ascontiguousarray(spkg.a_scales_f16, dtype="<f2"),
                np.ascontiguousarray(spkg.b_scar_u8, dtype="<u1"),
                np.ascontiguousarray(spkg.b_row_scales_f16, dtype="<f2"),
                sp_idx_arr,
                sp_val_arr,
            ]
        if has_nan_mask:
            arrays.append(np.ascontiguousarray(spkg.nan_mask_u64, dtype="<u8"))
        if has_zero_mask:
            zm_validated = _validate_sparse_zero_mask_u64(zm_arr, int(spkg.orig_rows), int(spkg.padded_cols))
            arrays.append(zm_validated)

    payload_parts = []
    cur = 64
    for i, arr in enumerate(arrays):
        raw = arr.tobytes()
        payload_parts.append(raw)
        cur += len(raw)
        if i + 1 < len(arrays):
            nxt = _align64(cur)
            if nxt > cur:
                payload_parts.append(b"\x00" * (nxt - cur))
                cur = nxt

    payload = b"".join(payload_parts)
    r1_val = 0
    r2_val = 0
    use_f64_tol = False
    if spkg.abs_tolerance is not None:
        tol_f64 = float(spkg.abs_tolerance)
        if math.isfinite(tol_f64) and tol_f64 > 0.0:
            if tol_f64 < _F32_MIN_SUBNORMAL_F64 or tol_f64 > _F32_MAX_F64:
                use_f64_tol = True
                tol_val = _F32_MIN_SUBNORMAL_F64 if tol_f64 < _F32_MIN_SUBNORMAL_F64 else _F32_MAX_F64
                r1_val, r2_val = struct.unpack("<II", struct.pack("<d", tol_f64))
            else:
                tol_val = tol_f64
        else:
            tol_val = tol_f64
    else:
        tol_val = -1.0
    flags = (
        (FLAG_HAS_TOLERANCE if spkg.abs_tolerance is not None else 0)
        | (FLAG_E8_MODE if is_e8 else 0)
        | (FLAG_F32_SPIKES if use_f32_sp else 0)
        | (FLAG_HAS_NAN_MASK if has_nan_mask else 0)
        | (FLAG_SPIKE_IDX_I64 if use_i64_sp else 0)
        | (FLAG_RAW_BYPASS if is_raw_bypass else 0)
        | (FLAG_HAS_ZERO_MASK if has_zero_mask else 0)
        | (FLAG_F64_TOLERANCE if use_f64_tol else 0)
    )
    g_scale = float(getattr(spkg, "global_scale", 1.0))
    num_sp_lo = num_spikes_total & 0xFFFFFFFF
    num_sp_hi = (num_spikes_total >> 32) & 0xFFFFFFFF

    header_zero_crc = HEADER_STRUCT.pack(
        SCAR_MAGIC,
        6,
        flags,
        int(spkg.orig_rows),
        int(spkg.orig_cols),
        int(spkg.padded_cols),
        int(spkg.rank),
        num_sp_lo,
        2,
        tol_val,
        0,
        g_scale,
        num_sp_hi,
        r1_val,
        r2_val,
    )
    crc = zlib.crc32(payload, zlib.crc32(header_zero_crc)) & 0xFFFFFFFF

    header = HEADER_STRUCT.pack(
        SCAR_MAGIC,
        6,
        flags,
        int(spkg.orig_rows),
        int(spkg.orig_cols),
        int(spkg.padded_cols),
        int(spkg.rank),
        num_sp_lo,
        2,
        tol_val,
        crc,
        g_scale,
        num_sp_hi,
        r1_val,
        r2_val,
    )
    return header + payload


def _validate_spike_indices(spike_idx: np.ndarray, orig_rows: int, padded_cols: int) -> None:
    if spike_idx.size == 0:
        return
    max_flat = int(orig_rows) * int(padded_cols)
    first_idx = int(spike_idx[0])
    last_idx = int(spike_idx[-1])
    if first_idx < 0 or last_idx < 0 or first_idx >= max_flat or last_idx >= max_flat:
        raise ValueError(
            f"Corrupted .scar spike index out of bounds [0, {max_flat}): first={first_idx}, last={last_idx}"
        )
    if spike_idx.size > 1 and not bool(np.all(spike_idx[1:] >= spike_idx[:-1])):
        raise ValueError("Corrupted .scar spike index table: indices must be sorted in non-decreasing order")


def deserialize_scar_buffer(
    buf: Union[bytes, bytearray, memoryview, mmap.mmap],
    verify_crc: bool = True,
) -> Union[NumPyVQ4ScarPackage, ScarE8Package]:
    """Zero-copy view deserialization of a `.scar` buffer or `mmap` object with full structural & spike validation."""
    with memoryview(buf) as mv:
        buf_len = len(mv)
        if buf_len < 64:
            raise ValueError(f"Invalid .scar buffer: length {buf_len} < 64-byte header")

        (
            magic,
            ver,
            flags,
            orig_rows,
            orig_cols,
            padded_cols,
            rank,
            num_spikes_lo,
            ndim,
            tol_val,
            expected_crc,
            g_scale_raw,
            r0_sp_hi,
            r1,
            r2,
        ) = HEADER_STRUCT.unpack_from(mv, 0)

        if magic != SCAR_MAGIC or ver != 6:
            raise ValueError(f"Unsupported .scar magic/version: {magic!r} v{ver}")
        if (flags & ~_ALL_SCAR_FLAGS) != 0 or ((flags & FLAG_F64_TOLERANCE) and not (flags & FLAG_HAS_TOLERANCE)):
            raise ValueError(f"Unsupported .scar header flags: 0x{flags:x}")
        if ndim != 2 or ((not (flags & FLAG_F64_TOLERANCE)) and (r1 != 0 or r2 != 0)):
            raise ValueError(f"Corrupted .scar header metadata: ndim={ndim}, reserved=({r1}, {r2})")
        expected_padded = ((int(orig_cols) + 63) // 64) * 64
        if (
            orig_rows <= 0
            or orig_rows > 0x7FFFFFFF
            or orig_cols <= 0
            or orig_cols > 0x7FFFFFFF
            or padded_cols != expected_padded
            or padded_cols > 0x7FFFFFFF
        ):
            raise ValueError(f"Corrupted .scar dimensions: rows={orig_rows}, cols={orig_cols}, padded={padded_cols}")
        if not math.isfinite(g_scale_raw) or g_scale_raw < 0.0:
            raise ValueError(f"Corrupted .scar global_scale: {g_scale_raw}")
        if flags & FLAG_F64_TOLERANCE:
            (tol_eff,) = struct.unpack("<d", struct.pack("<II", r1, r2))
            if not math.isfinite(tol_val) or tol_val <= 0.0:
                raise ValueError(f"Corrupted .scar abs_tolerance: {tol_val}")
        else:
            tol_eff = float(tol_val)
        if (flags & FLAG_HAS_TOLERANCE) and (not math.isfinite(tol_eff) or tol_eff <= 0.0):
            raise ValueError(f"Corrupted .scar abs_tolerance: {tol_eff}")
        is_e8 = bool(flags & FLAG_E8_MODE)
        is_raw_bypass = bool(flags & FLAG_RAW_BYPASS)
        num_spikes = (int(r0_sp_hi) << 32) | int(num_spikes_lo)
        if is_raw_bypass:
            if (
                rank != 0
                or num_spikes != 0
                or (flags & (FLAG_F32_SPIKES | FLAG_HAS_NAN_MASK | FLAG_SPIKE_IDX_I64 | FLAG_HAS_ZERO_MASK)) != 0
            ):
                raise ValueError("Corrupted .scar raw-bypass header: conflicting rank, spikes, or flags")
        else:
            if rank > 0x7FFFFFFF:
                raise ValueError(f"Corrupted .scar rank overflow: {rank}")
            if is_e8 and (rank < 0 or (rank > 0 and rank % 2 != 0)):
                raise ValueError(f"Corrupted E8 .scar rank: {rank}")
            if (not is_e8) and (rank < 0 or (rank > 0 and rank % 8 != 0)):
                raise ValueError(f"Corrupted VQ4 .scar rank: {rank}")

        if verify_crc:
            hdr_zero = HEADER_STRUCT.pack(
                magic,
                ver,
                flags,
                orig_rows,
                orig_cols,
                padded_cols,
                rank,
                num_spikes_lo,
                ndim,
                tol_val,
                0,
                g_scale_raw,
                r0_sp_hi,
                r1,
                r2,
            )
            with mv[64:] as mv_body:
                actual_crc = zlib.crc32(mv_body, zlib.crc32(hdr_zero)) & 0xFFFFFFFF
            if actual_crc != expected_crc:
                raise ValueError(f".scar CRC32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}")

    g_scale = float(g_scale_raw) if g_scale_raw != 0.0 else 1.0
    tol = tol_eff if (flags & FLAG_HAS_TOLERANCE) else None

    def _take_all_with_optional_zero_mask(
        specs: list[tuple[tuple[int, ...], str]],
        read_zero_mask: bool = False,
    ) -> tuple[list[np.ndarray], Optional[np.ndarray]]:
        cur = 64
        plan: list[tuple[int, int, tuple[int, ...], np.dtype]] = []
        for idx_s, (shape, dtype_str) in enumerate(specs):
            if any(int(s) < 0 for s in shape):
                raise ValueError(f"Negative dimension in .scar header: {shape}")
            dt = np.dtype(dtype_str)
            count = math.prod(int(s) for s in shape)
            nbytes = count * dt.itemsize
            if cur + nbytes > buf_len:
                raise ValueError(f"Truncated .scar payload at offset {cur} (+{nbytes} > {buf_len})")
            plan.append((cur, count, shape, dt))
            has_more = (idx_s + 1 < len(specs)) or read_zero_mask
            cur = _align64(cur + nbytes) if has_more else (cur + nbytes)

        zm_out: Optional[np.ndarray] = None
        if read_zero_mask:
            total_blocks = int(orig_rows) * (int(padded_cols) // 64)
            n_dir = (total_blocks + 63) // 64
            min_zm_bytes = 2 * n_dir * 8
            if cur + min_zm_bytes > buf_len or ((buf_len - cur) & 7) != 0:
                raise ValueError(f"Truncated or unaligned .scar zero_mask_u64 at offset {cur} (buf_len={buf_len})")
            zm_words = (buf_len - cur) // 8
            zm_view = np.frombuffer(buf, dtype="<u8", count=zm_words, offset=cur)
            _validate_sparse_zero_mask_u64(zm_view, int(orig_rows), int(padded_cols))
            zm_out = zm_view
            cur = buf_len

        if cur != buf_len:
            raise ValueError(f"Corrupted .scar payload length: expected {cur} bytes, got {buf_len}")
        arrs = [
            np.frombuffer(buf, dtype=dt, count=count, offset=off).reshape(shape)
            for (off, count, shape, dt) in plan
        ]
        return arrs, zm_out

    if is_raw_bypass:
        (raw_arr,), _ = _take_all_with_optional_zero_mask([((orig_rows, orig_cols), "<f4")], read_zero_mask=False)
        if is_e8:
            return ScarE8Package(
                orig_rows=orig_rows,
                orig_cols=orig_cols,
                padded_cols=padded_cols,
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
                abs_tolerance=tol,
                global_scale=1.0,
                raw_bypass_f32=raw_arr,
            )
        return NumPyVQ4ScarPackage(
            orig_rows=orig_rows,
            orig_cols=orig_cols,
            padded_cols=padded_cols,
            rank=0,
            codes_u32=np.zeros((0, 0), dtype=np.uint32),
            scales_f16=np.zeros((0, 0), dtype=np.float16),
            lut256_f16=np.zeros((0, 4), dtype=np.float16),
            d_eq_f16=np.zeros((0,), dtype=np.float16),
            a_scar_u8=np.zeros((0, 0), dtype=np.uint8),
            a_scales_f16=np.zeros((0, 0), dtype=np.float16),
            b_scar_u8=np.zeros((0, 0), dtype=np.uint8),
            b_row_scales_f16=np.zeros((0,), dtype=np.float16),
            spike_flat_idx_i32=np.zeros((0,), dtype=np.int32),
            spike_residual_f16=np.zeros((0,), dtype=np.float16),
            abs_tolerance=tol,
            global_scale=1.0,
            raw_bypass_f32=raw_arr,
        )

    n_blk = padded_cols // 64
    use_f32_sp = bool(flags & FLAG_F32_SPIKES)
    has_nan_mask = bool(flags & FLAG_HAS_NAN_MASK)
    has_zero_mask = bool(flags & FLAG_HAS_ZERO_MASK)
    sp_idx_dt = "<i8" if (flags & FLAG_SPIKE_IDX_I64) else "<i4"
    sp_val_dt = "<f4" if use_f32_sp else "<f2"

    if is_e8:
        specs_e8: list[tuple[tuple[int, ...], str]] = [
            ((padded_cols,), "<f2"),
            ((orig_rows, padded_cols // 8), "<u1"),
            ((orig_rows, n_blk), "<f2"),
            ((rank, padded_cols // 2), "<u1"),
            ((rank, n_blk), "<f2"),
            ((orig_rows, rank // 2), "<u1"),
            ((orig_rows,), "<f2"),
            ((num_spikes,), sp_idx_dt),
            ((num_spikes,), sp_val_dt),
        ]
        if has_nan_mask:
            specs_e8.append(((orig_rows, n_blk), "<u8"))
        taken, zero_mask_u64 = _take_all_with_optional_zero_mask(specs_e8, read_zero_mask=has_zero_mask)
        d_eq_f16, e8_codes_u8, scales_f16, a_scar_u8, a_scales_f16, b_scar_u8, b_row_scales_f16, spike_idx, spike_val = taken[:9]
        nan_mask_u64 = taken[9] if has_nan_mask else None
        _validate_spike_indices(spike_idx, orig_rows, padded_cols)
        return ScarE8Package(
            orig_rows=orig_rows,
            orig_cols=orig_cols,
            padded_cols=padded_cols,
            rank=rank,
            e8_codes_u8=e8_codes_u8,
            scales_f16=scales_f16,
            d_eq_f16=d_eq_f16,
            a_scar_u8=a_scar_u8,
            a_scales_f16=a_scales_f16,
            b_scar_u8=b_scar_u8,
            b_row_scales_f16=b_row_scales_f16,
            spike_flat_idx_i32=spike_idx,
            spike_residual_f16=(np.zeros((0,), dtype=np.float16) if use_f32_sp else spike_val),
            abs_tolerance=tol,
            global_scale=g_scale,
            spike_residual_f32=(spike_val if use_f32_sp else None),
            nan_mask_u64=nan_mask_u64,
            zero_mask_u64=zero_mask_u64,
        )

    specs_vq4: list[tuple[tuple[int, ...], str]] = [
        ((256, 4), "<f2"),
        ((padded_cols,), "<f2"),
        ((orig_rows, padded_cols // 16), "<u4"),
        ((orig_rows, n_blk), "<f2"),
        ((rank, padded_cols // 2), "<u1"),
        ((rank, n_blk), "<f2"),
        ((orig_rows, rank // 2), "<u1"),
        ((orig_rows,), "<f2"),
        ((num_spikes,), sp_idx_dt),
        ((num_spikes,), sp_val_dt),
    ]
    if has_nan_mask:
        specs_vq4.append(((orig_rows, n_blk), "<u8"))
    taken_vq, zero_mask_u64 = _take_all_with_optional_zero_mask(specs_vq4, read_zero_mask=has_zero_mask)
    (
        lut256_f16,
        d_eq_f16,
        codes_u32,
        scales_f16,
        a_scar_u8,
        a_scales_f16,
        b_scar_u8,
        b_row_scales_f16,
        spike_idx,
        spike_val,
    ) = taken_vq[:10]
    nan_mask_u64 = taken_vq[10] if has_nan_mask else None
    _validate_spike_indices(spike_idx, orig_rows, padded_cols)

    return NumPyVQ4ScarPackage(
        orig_rows=orig_rows,
        orig_cols=orig_cols,
        padded_cols=padded_cols,
        rank=rank,
        codes_u32=codes_u32,
        scales_f16=scales_f16,
        lut256_f16=lut256_f16,
        d_eq_f16=d_eq_f16,
        a_scar_u8=a_scar_u8,
        a_scales_f16=a_scales_f16,
        b_scar_u8=b_scar_u8,
        b_row_scales_f16=b_row_scales_f16,
        spike_flat_idx_i32=spike_idx,
        spike_residual_f16=(np.zeros((0,), dtype=np.float16) if use_f32_sp else spike_val),
        abs_tolerance=tol,
        global_scale=g_scale,
        spike_residual_f32=(spike_val if use_f32_sp else None),
        nan_mask_u64=nan_mask_u64,
        zero_mask_u64=zero_mask_u64,
    )


def save_scar_file(pkg, path: Union[str, Path]) -> int:
    """Writes canonical `.scar` binary container to disk and returns total file size in bytes."""
    p = Path(path)
    raw = serialize_scar_bytes(pkg)
    p.write_bytes(raw)
    return len(raw)


def load_scar_file(path: Union[str, Path], verify_crc: bool = True) -> Union[NumPyVQ4ScarPackage, ScarE8Package]:
    data = Path(path).read_bytes()
    return deserialize_scar_buffer(data, verify_crc=verify_crc)


class ScarMmapFile:
    """Zero-copy memory-mapped `.scar` reader (`verify_crc=True` by default, `< 5 us` 1-call / `< 0.5 us` batch)."""

    def __init__(self, path: Union[str, Path], verify_crc: bool = True) -> None:
        self.path = Path(path)
        self._fh: Optional[BinaryIO] = None
        self._mm: Optional[mmap.mmap] = None
        self.pkg: Optional[Union[NumPyVQ4ScarPackage, ScarE8Package]] = None
        self._fast_c_fn: Any = None
        self._c_view_addr: int = 0
        self._orig_rows: int = 0
        self._orig_cols: int = 0
        self._padded_cols: int = 0
        try:
            fsize = self.path.stat().st_size
            if fsize < 64:
                raise ValueError(f"Invalid .scar file {self.path}: size {fsize} < 64-byte header")
            self._fh = self.path.open("rb")
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
            self.pkg = deserialize_scar_buffer(self._mm, verify_crc=verify_crc)
            self._orig_rows = int(self.pkg.orig_rows)
            self._orig_cols = int(self.pkg.orig_cols)
            self._padded_cols = int(self.pkg.padded_cols)
            from scar_codec.numpy_engine import get_compiled_c_lib

            clib = get_compiled_c_lib()
            if clib is not None and self.pkg.raw_bypass_f32 is None:
                self._c_view_addr = int(self.pkg.get_c_view_addr())
                self._fast_c_fn = (
                    clib.scar_e8_decode_block_view_f32
                    if isinstance(self.pkg, ScarE8Package)
                    else clib.scar_vq4_decode_block_view_f32
                )
        except Exception:
            self.close()
            raise

    @property
    def shape(self) -> tuple[int, int]:
        if self._mm is None or self.pkg is None:
            raise ValueError("ScarMmapFile is closed")
        return (self.pkg.orig_rows, self.pkg.orig_cols)

    def read_block_o1(self, row_idx: int, block_idx: int) -> np.ndarray:
        """Decodes a single 64-float block `[row_idx, block_idx*64 : (block_idx+1)*64]` directly from `mmap`."""
        if self._mm is None or self.pkg is None:
            raise ValueError("ScarMmapFile is closed")
        fn = self._fast_c_fn
        if fn is not None:
            start_col = block_idx << 6
            if 0 <= row_idx < self._orig_rows and 0 <= start_col < self._padded_cols:
                valid_len = min(64, max(0, self._orig_cols - start_col))
                out = np.empty(valid_len, dtype=np.float32)
                fn(self._c_view_addr, row_idx, block_idx, out.ctypes.data)
                return out
            raise IndexError(f"Block ({row_idx}, {block_idx}) out of bounds")
        if isinstance(self.pkg, ScarE8Package):
            return ScarCodecE8.decode_block_o1(self.pkg, row_idx=row_idx, block_idx=block_idx, use_c_accel=True)
        return NumPyVQ4ScarCodec.decode_block_o1(self.pkg, row_idx=row_idx, block_idx=block_idx, use_c_accel=True)

    def read_blocks_gather_o1(self, rows: np.ndarray, blocks: np.ndarray) -> np.ndarray:
        """Batched `O(1)` 64-float random block gather (`[N_queries, 64]`) directly from `mmap`."""
        if self._mm is None or self.pkg is None:
            raise ValueError("ScarMmapFile is closed")
        if isinstance(self.pkg, NumPyVQ4ScarPackage):
            return NumPyVQ4ScarCodec.decode_blocks_gather_o1(self.pkg, rows, blocks)
        r_raw = np.asarray(rows)
        b_raw = np.asarray(blocks)
        if r_raw.shape != b_raw.shape:
            raise ValueError(f"rows and blocks must have identical shapes, got {r_raw.shape} vs {b_raw.shape}")
        n_q = int(r_raw.size)
        out = np.zeros((n_q, 64), dtype=np.float32)
        n_blk = self._padded_cols >> 6
        r_flat = r_raw.reshape(-1)
        b_flat = b_raw.reshape(-1)
        for i in range(n_q):
            ri, bi = int(r_flat[i]), int(b_flat[i])
            if 0 <= ri < self._orig_rows and 0 <= bi < n_blk:
                blk = self.read_block_o1(ri, bi)
                out[i, : blk.size] = blk
        return out

    def read_full(self) -> np.ndarray:
        if self._mm is None or self.pkg is None:
            raise ValueError("ScarMmapFile is closed")
        if isinstance(self.pkg, ScarE8Package):
            return ScarCodecE8.decode_full(self.pkg, use_c_accel=True)
        return NumPyVQ4ScarCodec.decode_full(self.pkg, use_c_accel=True)

    def close(self) -> None:
        self._fast_c_fn = None
        self._c_view_addr = 0
        if getattr(self, "pkg", None) is not None:
            for attr in ("_cached_c_ptrs", "_cached_c_view", "_cached_c_sig", "_cached_keepalive"):
                if hasattr(self.pkg, attr):
                    setattr(self.pkg, attr, None)
            self.pkg = None
        mm = self._mm
        self._mm = None
        fh = self._fh
        self._fh = None
        try:
            if mm is not None:
                mm.close()
        finally:
            if fh is not None:
                fh.close()

    def __enter__(self) -> "ScarMmapFile":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Zero-Pickle `CRC32` (`Header + Body`) + `mmap` Container for `ScarField`
# ---------------------------------------------------------------------------
_SF_HDR = struct.Struct("<8sIIIIIII")  # 8 + 7*4 = 36 -> padded to 64 B


def save_scarfield_v7_container(
    config_dict: Dict[str, Any],
    named_arrays: Dict[str, np.ndarray],
    path: Union[str, Path],
) -> int:
    """Saves a packed `ScarField` model into a zero-pickle, 64B-aligned full-`CRC32` `.sfield.scar` file (`v8`)."""
    entries_meta = []
    payload_chunks = []
    cur_rel = 0

    for name, arr in named_arrays.items():
        c_arr = np.ascontiguousarray(arr)
        raw = c_arr.tobytes()
        entries_meta.append(
            {
                "name": name,
                "dtype": c_arr.dtype.str,
                "shape": list(c_arr.shape),
                "offset": cur_rel,
                "nbytes": len(raw),
            }
        )
        payload_chunks.append(raw)
        cur_rel += len(raw)
        nxt = _align64(cur_rel)
        if nxt > cur_rel:
            payload_chunks.append(b"\x00" * (nxt - cur_rel))
            cur_rel = nxt

    manifest_bytes = json.dumps({"config": config_dict, "tensors": entries_meta}, separators=(",", ":")).encode("utf-8")
    manifest_padded_len = _align64(len(manifest_bytes))
    manifest_block = manifest_bytes + (b"\x00" * (manifest_padded_len - len(manifest_bytes)))
    tensor_block = b"".join(payload_chunks)
    body = manifest_block + tensor_block

    hdr36_zero = _SF_HDR.pack(
        SCARFIELD_MAGIC, 8, len(manifest_bytes), manifest_padded_len, len(tensor_block), 0, len(entries_meta), 0
    )
    header64_zero = hdr36_zero + (b"\x00" * (64 - len(hdr36_zero)))
    crc = zlib.crc32(body, zlib.crc32(header64_zero)) & 0xFFFFFFFF

    hdr36 = _SF_HDR.pack(
        SCARFIELD_MAGIC, 8, len(manifest_bytes), manifest_padded_len, len(tensor_block), crc, len(entries_meta), 0
    )
    header64 = hdr36 + (b"\x00" * (64 - len(hdr36)))

    out_bytes = header64 + body
    Path(path).write_bytes(out_bytes)
    return len(out_bytes)


class ScarFieldMmapContainer:
    """Zero-copy `mmap` loader for `.sfield.scar` (`0` pickle, full header+body `CRC32` & structural validation)."""

    def __init__(self, path: Union[str, Path], verify_crc: bool = True) -> None:
        self.path = Path(path)
        self._fh: Optional[BinaryIO] = None
        self._mm: Optional[mmap.mmap] = None
        self._bound_holders: list[Any] = []
        self.arrays: Dict[str, np.ndarray] = {}
        try:
            fsize = self.path.stat().st_size
            if fsize < 64:
                raise ValueError(f"Invalid ScarField container {self.path}: size {fsize} < 64-byte header")
            self._fh = self.path.open("rb")
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
            with memoryview(self._mm) as mv:
                magic, ver, m_len, m_pad_len, t_len, expected_crc, n_ent, rsv = _SF_HDR.unpack_from(mv, 0)
                if magic != SCARFIELD_MAGIC or ver not in (7, 8):
                    raise ValueError(f"Invalid ScarField container magic/version: {magic!r} v{ver}")
                if rsv != 0 or bytes(mv[36:64]) != (b"\x00" * 28):
                    raise ValueError("Corrupted ScarField container header reserved bytes")
                if m_len == 0 or m_pad_len != _align64(m_len) or 64 + m_pad_len + t_len != len(mv):
                    raise ValueError(
                        f"Corrupted ScarField container lengths: m_len={m_len}, pad={m_pad_len}, t_len={t_len}, total={len(mv)}"
                    )
                if verify_crc:
                    if ver >= 8:
                        hdr36_zero = _SF_HDR.pack(magic, ver, m_len, m_pad_len, t_len, 0, n_ent, rsv)
                        hdr64_zero = hdr36_zero + (b"\x00" * 28)
                        with mv[64 : 64 + m_pad_len + t_len] as crc_slice:
                            actual_crc = zlib.crc32(crc_slice, zlib.crc32(hdr64_zero)) & 0xFFFFFFFF
                    else:
                        with mv[64 : 64 + m_pad_len + t_len] as crc_slice:
                            actual_crc = zlib.crc32(crc_slice) & 0xFFFFFFFF
                    if actual_crc != expected_crc:
                        raise ValueError(
                            f"ScarField container CRC32 mismatch: 0x{expected_crc:08x} != 0x{actual_crc:08x}"
                        )
                with mv[64 : 64 + m_len] as m_slice:
                    manifest = json.loads(bytes(m_slice).decode("utf-8"))
                if not isinstance(manifest, dict) or not isinstance(manifest.get("tensors"), list) or not isinstance(manifest.get("config"), dict):
                    raise ValueError("Corrupted ScarField container JSON manifest structure")
                tensors_meta = manifest["tensors"]
                if int(n_ent) != len(tensors_meta):
                    raise ValueError(
                        f"Corrupted ScarField container header n_ent={n_ent} != manifest tensors={len(tensors_meta)}"
                    )
            self.config: Dict[str, Any] = manifest["config"]
            base_off = 64 + m_pad_len
            for item in tensors_meta:
                if not isinstance(item, dict) or not isinstance(item.get("shape"), list) or not isinstance(item.get("name"), str):
                    raise ValueError(f"Corrupted tensor entry in ScarField manifest: {item!r}")
                dt = np.dtype(item["dtype"])
                if dt.kind not in ("f", "i", "u", "b") or dt.itemsize not in (1, 2, 4, 8):
                    raise ValueError(f"Disallowed tensor dtype in ScarField manifest: {dt!r}")
                shp_raw = item["shape"]
                if any((not isinstance(s, int) or isinstance(s, bool) or s < 0) for s in shp_raw):
                    raise ValueError(f"Negative or invalid tensor shape in ScarField manifest: {shp_raw!r}")
                shp = tuple(int(s) for s in shp_raw)
                cnt = math.prod(shp)
                off_i = int(item["offset"])
                nb_i = int(item["nbytes"])
                if off_i < 0 or nb_i < 0 or cnt * dt.itemsize != nb_i or off_i + nb_i > t_len:
                    raise ValueError(f"Corrupted tensor entry in ScarField manifest: {item}")
                self.arrays[item["name"]] = np.frombuffer(
                    self._mm, dtype=dt, count=cnt, offset=base_off + off_i
                ).reshape(shp)
        except Exception:
            self.close()
            raise

    def register_holder(self, holder: Any) -> None:
        self._bound_holders.append(holder)

    def close(self) -> None:
        for h in self._bound_holders:
            if hasattr(h, "_mmap_views"):
                h._mmap_views = None
        self._bound_holders.clear()
        self.arrays.clear()
        mm = self._mm
        self._mm = None
        fh = self._fh
        self._fh = None
        try:
            if mm is not None:
                mm.close()
        finally:
            if fh is not None:
                fh.close()

    def __enter__(self) -> "ScarFieldMmapContainer":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

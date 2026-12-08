"""`scar_codec` (`v6.5.0`) — Hardened Zero-PyTorch + Native C99/SIMD Biorthogonal Scientific Scar Codec.

Consolidates all industrial, security & biorthogonal pillars:
  1. Zero-PyTorch `NumPy` + Multithreaded C99/SIMD (`dispatch_apply` / POSIX `pthread`) `O(1)` block engine
     (`numpy_engine.py`, `c_kernels.c`), with bit-identical C99/NumPy decode, active-only `Gate G0` compaction,
     exact tie-matched Conway-Sloane `O(8)` Gosset `E_8`, and `biorthogonal=True` dual scaling.
  2. Canonical `.scar` on-disk binary container with full header+payload `CRC32`, strict spike-bounds validation,
     zero-copy `ScarMmapFile` (`verify_crc=True` default), and authenticated `ScarZarrCodec` (`zarr_codec.py`).
  3. Provable IEEE-754 `float32` `L_inf` error-bounded mode (`abs_tolerance`) across `45` decades down to `0-ULP`
     via `float64`-safe `2^E` scaling + Sterbenz-Dekker `float32` residual splitting + raw anti-bloat bypass.
  4. Native 3D/ND Spectral-Tucker cube codec `ScarCodecND` (`zero_fiber` land/sky masks + `voxel_zero_mask_u64`),
     `1.000 bpw` `ScarCodecE8`, lossless `NaN` bitmasks, structural contiguity exact-zero policy
     (`preserve_exact_zeros='auto' | True | False`, `FLAG_HAS_ZERO_MASK = 64`), and strictly `O(1)`
     constant-space (`Delta = 0 B`, default preset `34,816 B` for `C=64, S=48, R=39`)
     `SurpriseGatedAnomalySCacheNumPy` (`< 4 us` C99 recall).
"""

from __future__ import annotations

__version__ = "6.5.0"

from scar_codec.binary_format import (
    FLAG_HAS_ZERO_MASK,
    SCARFIELD_MAGIC,
    SCAR_MAGIC,
    ScarFieldMmapContainer,
    ScarMmapFile,
    deserialize_scar_buffer,
    load_scar_file,
    save_scar_file,
    save_scarfield_v7_container,
    serialize_scar_bytes,
)
from scar_codec.nd_e8 import (
    ScarCodecE8,
    ScarCodecND,
    ScarE8Package,
    ScarNDPackage,
    build_canonical_e8_lut256_np,
)
from scar_codec.numpy_engine import (
    BiorthogonalObliqueProjectorNumPy,
    NumPyVQ4ScarCodec,
    NumPyVQ4ScarPackage,
    OrthogonalSubspaceProjectorNumPy,
    SurpriseGatedAnomalySCacheNumPy,
    compute_lossless_pow2_scale,
    e8_spherical_ternary_gemm_np,
    get_compiled_c_lib,
)
from scar_codec.zarr_codec import ScarZarrCodec

try:
    from scar_codec.core import (
        BiorthogonalObliqueProjector,
        CircularRingBufferOT,
        OrthogonalSubspaceProjector,
        PhysicalVQ4ScarCodec,
        PhysicalVQ4ScarPackage,
        SurpriseGatedAnomalySCache,
        unique_tensor_storage_bytes,
    )
    HAS_TORCH = True
except ImportError:  # pragma: no cover - standalone zero-PyTorch runtime!
    HAS_TORCH = False
    PhysicalVQ4ScarCodec = NumPyVQ4ScarCodec  # type: ignore[misc,assignment]
    PhysicalVQ4ScarPackage = NumPyVQ4ScarPackage  # type: ignore[misc,assignment]
    OrthogonalSubspaceProjector = OrthogonalSubspaceProjectorNumPy  # type: ignore[misc,assignment]
    BiorthogonalObliqueProjector = BiorthogonalObliqueProjectorNumPy  # type: ignore[misc,assignment]
    SurpriseGatedAnomalySCache = SurpriseGatedAnomalySCacheNumPy  # type: ignore[misc,assignment]
    CircularRingBufferOT = None  # type: ignore[assignment]
    unique_tensor_storage_bytes = None  # type: ignore[assignment]

__all__ = [
    "__version__",
    "FLAG_HAS_ZERO_MASK",
    "HAS_TORCH",
    "SCARFIELD_MAGIC",
    "SCAR_MAGIC",
    "BiorthogonalObliqueProjector",
    "BiorthogonalObliqueProjectorNumPy",
    "CircularRingBufferOT",
    "NumPyVQ4ScarCodec",
    "NumPyVQ4ScarPackage",
    "OrthogonalSubspaceProjector",
    "OrthogonalSubspaceProjectorNumPy",
    "PhysicalVQ4ScarCodec",
    "PhysicalVQ4ScarPackage",
    "ScarCodecE8",
    "ScarCodecND",
    "ScarE8Package",
    "ScarFieldMmapContainer",
    "ScarMmapFile",
    "ScarNDPackage",
    "ScarZarrCodec",
    "SurpriseGatedAnomalySCache",
    "SurpriseGatedAnomalySCacheNumPy",
    "build_canonical_e8_lut256_np",
    "compute_lossless_pow2_scale",
    "deserialize_scar_buffer",
    "e8_spherical_ternary_gemm_np",
    "get_compiled_c_lib",
    "load_scar_file",
    "save_scar_file",
    "save_scarfield_v7_container",
    "serialize_scar_bytes",
    "unique_tensor_storage_bytes",
]

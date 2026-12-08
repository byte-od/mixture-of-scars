"""Pure Post-Backprop Parallel Chunkwise WY Scan (`scar_native`)."""

from scar_native.chunkwise_wy import (
    chunkwise_wy_widrow_hoff_forward,
    invert_unit_lower_triangular_pow2,
    sequential_widrow_hoff_reference,
)

__version__ = "6.1.0"

__all__ = [
    "__version__",
    "chunkwise_wy_widrow_hoff_forward",
    "invert_unit_lower_triangular_pow2",
    "sequential_widrow_hoff_reference",
]

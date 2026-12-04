"""Lean Parallel Prototype (`scar_lean`): 8-stage @torch.no_grad() E8 + C^1 MoS + O(1) SCache."""

from scar_lean.config import LeanScarConfig
from scar_lean.geodesic import (
    LeanConditionalMoSGenerator,
    LeanMoSCayleyFlow,
    cayley_woodbury_step,
    invert_and_cayley_adjoint_halfstep,
)
from scar_lean.harmonic import (
    LeanE8TernaryLinear,
    build_canonical_e8_lut256,
    build_harmonic_unit_frame,
    fwht64_rademacher,
    initialize_lean_spectral_,
    lean_spectral_init_,
    project_rows_to_unit_sphere,
    project_rows_to_unit_sphere_2e,
    quantize_ternary_pure,
    rational_c1_ternary_riemannian_pullback,
    riemannian_exp_retract_2d,
)
from scar_lean.model import (
    LeanByteFrontEnd,
    LeanScarEngine,
    LeanSphericalCapHead,
    tsallis15_fy_and_probs,
)
from scar_lean.scache import (
    LeanSCacheBus,
    LeanSCacheState,
    chunkwise_wy_forward,
    reverse_chunkwise_wy_adjoint,
)
from scar_lean.trainer import (
    LeanE8GeodesicUpdater,
    LeanPoleGeodesicUpdater,
    LeanScarTrainer,
)

__all__ = [
    "LeanScarConfig",
    "LeanScarEngine",
    "LeanScarTrainer",
    "LeanSCacheState",
    "LeanSCacheBus",
    "LeanMoSCayleyFlow",
    "LeanConditionalMoSGenerator",
    "LeanByteFrontEnd",
    "LeanSphericalCapHead",
    "LeanE8TernaryLinear",
    "LeanE8GeodesicUpdater",
    "LeanPoleGeodesicUpdater",
    "build_canonical_e8_lut256",
    "build_harmonic_unit_frame",
    "fwht64_rademacher",
    "project_rows_to_unit_sphere",
    "project_rows_to_unit_sphere_2e",
    "quantize_ternary_pure",
    "rational_c1_ternary_riemannian_pullback",
    "riemannian_exp_retract_2d",
    "chunkwise_wy_forward",
    "reverse_chunkwise_wy_adjoint",
    "cayley_woodbury_step",
    "invert_and_cayley_adjoint_halfstep",
    "tsallis15_fy_and_probs",
    "initialize_lean_spectral_",
    "lean_spectral_init_",
]

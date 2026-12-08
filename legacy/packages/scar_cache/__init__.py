"""SCache (Scar-Cache): Pure Post-Backprop `@torch.no_grad()` Strictly O(1) Associative Memory."""

from scar_cache.core import GradientScarMemory, SCache
from scar_cache.golden_slice_v4 import (
    PARALLEL_CALIBRATION_QUADS,
    GoldenSliceScarBank,
    ProcrustesLanguageNullspace,
)
from scar_cache.mos import MixtureOfScarsGate, ScarExpert
from scar_cache.multi_slot import MultiSlotSCache
from scar_cache.projections import (
    chunked_delta_rule_update,
    delta_rule_update,
    hebbian_outer_product,
    project_conflicting_gradient,
    project_conflicting_gradients_per_slot,
)
from scar_cache.sinkhorn_rebasin import (
    ActivationWhitener,
    audit_unique_module_bytes,
    build_activation_whitener,
    compute_whitened_asvd_scar,
    dequantize_signed_int4_block64,
    fast_subspace_svd,
    pack_signed_int4_nibbles,
    project_sinkhorn_bijection,
    quantize_principal_shared_block64_int4,
    sinkhorn_knopp_log_bistochastic,
)
from scar_cache.speculative_ghost_jump import (
    GhostJumpGenerationResult,
    GhostJumpReflexDecision,
    GhostJumpSpeculativeEngine,
    SpeculativeSCacheAdapter,
    recursive_scache_storage_bytes,
)
from scar_cache.triton_delta import triton_chunk_delta_rule
from scar_codec.core import (
    BiorthogonalObliqueProjector,
    CircularRingBufferOT,
    OrthogonalSubspaceProjector,
    PhysicalVQ4ScarCodec,
    PhysicalVQ4ScarPackage,
    SurpriseGatedAnomalySCache,
    unique_tensor_storage_bytes,
)

__version__ = "6.0.0"

__all__ = [
    "__version__",
    "ActivationWhitener",
    "BiorthogonalObliqueProjector",
    "CircularRingBufferOT",
    "GhostJumpGenerationResult",
    "GhostJumpReflexDecision",
    "GhostJumpSpeculativeEngine",
    "GoldenSliceScarBank",
    "GradientScarMemory",
    "MixtureOfScarsGate",
    "MultiSlotSCache",
    "OrthogonalSubspaceProjector",
    "PARALLEL_CALIBRATION_QUADS",
    "PhysicalVQ4ScarCodec",
    "PhysicalVQ4ScarPackage",
    "ProcrustesLanguageNullspace",
    "SCache",
    "ScarExpert",
    "SpeculativeSCacheAdapter",
    "SurpriseGatedAnomalySCache",
    "audit_unique_module_bytes",
    "build_activation_whitener",
    "chunked_delta_rule_update",
    "compute_whitened_asvd_scar",
    "delta_rule_update",
    "dequantize_signed_int4_block64",
    "fast_subspace_svd",
    "hebbian_outer_product",
    "pack_signed_int4_nibbles",
    "project_conflicting_gradient",
    "project_conflicting_gradients_per_slot",
    "project_sinkhorn_bijection",
    "quantize_principal_shared_block64_int4",
    "recursive_scache_storage_bytes",
    "sinkhorn_knopp_log_bistochastic",
    "triton_chunk_delta_rule",
    "unique_tensor_storage_bytes",
]

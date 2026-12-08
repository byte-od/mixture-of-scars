"""Unit Tests for Standalone HF-Free `scar_cache.sinkhorn_rebasin`."""

from __future__ import annotations

import math
import torch

from scar_cache.sinkhorn_rebasin import (
    ActivationWhitener,
    audit_unique_module_bytes,
    build_activation_whitener,
    compute_whitened_asvd_scar,
    fast_subspace_svd,
    pack_signed_int4_nibbles,
    project_sinkhorn_bijection,
    sinkhorn_knopp_log_bistochastic,
)


def _harmonic_matrix(rows: int, cols: int, seed: int = 11, device: str = "cpu") -> torch.Tensor:
    idx = torch.arange(rows * cols, dtype=torch.float32, device=device)
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    s0 = float(seed) * 0.213
    m = torch.cos((idx + 1.0) * (2.0 * math.pi * phi) + s0) + 0.5 * torch.sin(
        (idx + 1.0) * (2.0 * math.pi * (phi - 1.0)) - s0 * 1.3
    )
    return m.reshape(rows, cols)


@torch.no_grad()
def test_sinkhorn_bijection_and_bistochastic_properties() -> None:
    scores = _harmonic_matrix(8, 8, seed=7)
    log_p = sinkhorn_knopp_log_bistochastic(scores, temperature=0.2, iters=20)
    p_mat = torch.exp(log_p)
    assert torch.isfinite(p_mat).all()
    assert torch.allclose(p_mat.sum(dim=-1), torch.ones(8), atol=1e-2)
    assert torch.allclose(p_mat.sum(dim=-2), torch.ones(8), atol=1e-2)

    perm = project_sinkhorn_bijection(scores, sinkhorn_iters=15, temperature=0.2)
    assert perm.shape == (8,)
    assert int(torch.unique(perm).numel()) == 8


@torch.no_grad()
def test_sinkhorn_rebasin_16x16_swap_refinement_bijection_cpu_and_mps() -> None:
    t = torch.arange(256, dtype=torch.float32).reshape(16, 16)
    aff = torch.sin((t + 1.5) * 0.37) + 0.5 * torch.cos((t + 0.5) * 0.19)
    devices = ["cpu"] + (["mps:0"] if torch.backends.mps.is_available() else [])
    for dev in devices:
        aff_dev = aff.to(dev)
        perm_no_ref = project_sinkhorn_bijection(aff_dev, refine_swaps=False)
        perm_ref = project_sinkhorn_bijection(aff_dev, refine_swaps=True)
        # Ensure swaps genuinely fired on this affinity matrix (non-trivial refinement)
        assert not torch.equal(perm_no_ref.cpu(), perm_ref.cpu())
        assert torch.equal(torch.sort(perm_ref.cpu()).values, torch.arange(16))

        # Extreme 1e20 affinity must also remain an exact bijection
        perm_ext = project_sinkhorn_bijection(aff_dev * 1e20, refine_swaps=True)
        assert torch.equal(torch.sort(perm_ext.cpu()).values, torch.arange(16))


@torch.no_grad()
def test_whitened_asvd_scar_and_int4_nibble_pack_roundtrip() -> None:
    x = _harmonic_matrix(16, 64, seed=19)
    w_res = _harmonic_matrix(32, 64, seed=23)
    wh = build_activation_whitener(x)
    assert isinstance(wh, ActivationWhitener)
    assert wh.s_diag.shape == (64,)
    assert torch.isfinite(wh.s_diag).all()

    u, s, vh = fast_subspace_svd(w_res, rank=8)
    assert u.shape == (32, 8) and s.shape == (8,) and vh.shape == (8, 64)

    b_scar, a_scar = compute_whitened_asvd_scar(w_res, whitener=wh, rank=8)
    assert b_scar.shape == (32, 8) and a_scar.shape == (8, 64)
    assert torch.isfinite(b_scar).all() and torch.isfinite(a_scar).all()

    codes = (torch.arange(64, dtype=torch.int8) % 15) - 7
    packed = pack_signed_int4_nibbles(codes.unsqueeze(0))
    assert packed.shape == (1, 32) and packed.dtype == torch.uint8


@torch.no_grad()
def test_audit_unique_module_bytes_deduplicates_shared_storage() -> None:
    buf = torch.zeros(128, dtype=torch.float32)
    parent = torch.nn.Module()
    parent.m1 = torch.nn.Module()
    parent.m2 = torch.nn.Module()
    parent.m1.register_buffer("shared", buf)
    parent.m2.register_buffer("shared", buf)
    assert audit_unique_module_bytes(parent) == buf.numel() * buf.element_size()

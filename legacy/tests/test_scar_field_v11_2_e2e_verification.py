"""Opaque-Box 4-Tier E2E Verification Suite for ScarField v11.2.0 (`128` Tests).

Derived strictly opaque-box from:
- `ORIGINAL_REQUEST.md` (R1-R4, Acceptance Criteria)
- `SCARFIELD_V11_2_ADVERSARIAL_REPORT.md` (Quebras Q1-Q10)
- `AGENTS.md` (Sections 1-6)
- `PROJECT.md` & `TEST_INFRA.md`

Runtime & Architectural Constraints:
- Strictly local CPU / PyTorch / C99 execution (`device="cpu"`).
- WGSL checks (`F-Q6`, `Q3 L658`, `Q7 L235`) are static source/structural audits;
  GPU WebGPU runtime verification is transparently recorded as deferred (`AGENTS.md` §3).
- Zero Gaussian distributions or functions (`AGENTS.md` §5): all synthetic tensors use
  deterministic Sylvester-Hadamard frames, prime-phase harmonics, golden spirals, and UTF-8 bytes.
- Never skips (`pytest.skip`) unimplemented M1-M4 requirements; fails explicitly via `assert`.
- All temporary `.sfield.scar` / `.mos` / `mmap` artifacts stay inside Pytest `tmp_path`.
"""

from __future__ import annotations

import ast
import ctypes
from datetime import datetime, timezone
import inspect
import math
from pathlib import Path
import re
import subprocess
import sys
import textwrap
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn

from scar_cache.golden_slice_v4 import GoldenSliceScarBank
from scar_cache.sinkhorn_rebasin import (
    project_sinkhorn_bijection,
    sinkhorn_knopp_log_bistochastic,
)
from scar_codec.core import BiorthogonalObliqueProjector
from scar_codec.nd_e8 import build_canonical_e8_lut256_np
from scar_codec.numpy_engine import (
    compute_lossless_pow2_scale,
    e8_spherical_ternary_gemm_np,
    get_compiled_c_lib,
)
from scar_field.anti_memorization_eval import (
    audit_step_vs_sequence_parity,
    detect_memorization_and_stitching,
    evaluate_anti_memorization_intelligence,
    run_sandboxed_python_function_check,
)
from scar_field.batched_super_fleet import (
    BatchedE8LinearBank,
    BatchedScarFieldSuperEngine,
    VectorizedRoundBatch,
    VectorizedSharedCrystalSwarm,
)
from scar_field.byte_shock_simplex import (
    ByteShockFrontEnd,
    SphericalCapSimplexHead,
    causal_coalesce_wave_pool,
    compute_causal_pulse_boundaries,
    tsallis15_spherical_cap_probs,
)
from scar_field.cayley_geodesic import (
    HorizonCulledSymplecticGenerator,
    ReversibleSymplecticCayleyFlow,
    c1_spherical_cap_resonance,
    cayley_woodbury_step,
)
from scar_field.contrastive_biorth_p1 import (
    ContrastiveP1BatchMeta,
    compute_biorthogonal_contrastive_p1_discrepancies,
)
from scar_field.e8_lattice import (
    E8SphericalLinear,
    PackedE8TernaryMatrix,
    build_canonical_e8_lut256,
    build_harmonic_unit_frame,
    fwht64_rademacher,
    project_rows_to_unit_sphere,
    quantize_ternary_pure,
    rademacher_signs_det,
    rational_c1_ternary_riemannian_pullback,
    unpack_ternary_2bit,
)
from scar_field.elastic_mos import (
    ElasticCapacityGear,
    MoSGeodesicDomainBank,
    MoSSymplecticDomainSpecialist,
)
from scar_field.engine import (
    SCARFIELD_ASSISTANT_BYTE,
    SCARFIELD_EOT_BYTE,
    SCARFIELD_USER_BYTE,
    ScarFieldConfig,
    ScarFieldEngine,
    format_scarfield_chat_turn,
)
from scar_field.geodesic_expansion import (
    expand_e8_linear_isometric_,
    expand_scarfield_geodesic_isometry,
    initialize_cayley_flow_as_nonsaddle_identity_,
    lift_kalman_bus_state_isometric,
)
from scar_field.harmonic_native_learning import (
    Block64KalmanE8Updater,
    ReversibleBlockCayleyHarmonicMixer,
    ScarFieldHarmonicNativeTrainer,
    UnifiedVoronoiVernierE8Updater,
)
from scar_field.macro_scout_fleet import (
    MacroBatchSpec,
    MacroScoutGeodesicFleet,
    MacroScoutSpec,
    SharedCrystalMacroSwarm,
    clone_scarfield_engine_fast,
)
from scar_field.proper_time_bus import (
    ChannelSelectiveKalmanScarBus,
    UniversalScarCartridgeStore,
    apply_relativistic_proper_time_phase,
    biorthogonal_shock_bank_read,
    sliding_ring_spherical_cap_read,
)
from scar_field.riemannian_muon import RiemannianMuon, heal_all_e8_scars
from scar_field.s1_scouts import System1CorpusScoutFleet

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = REPO_ROOT / "docs" / "SCARFIELD_V11_2_COMPARATIVE_PROTOTYPES_REPORT.md"
SESSION_START_EPOCH = datetime(2026, 11, 21, 1, 18, 46, tzinfo=timezone.utc).timestamp()

_PRIMES_32 = (
    2, 3, 5, 7, 11, 13, 17, 19,
    23, 29, 31, 37, 41, 43, 47, 53,
    59, 61, 67, 71, 73, 79, 83, 89,
    97, 101, 103, 107, 109, 113, 127, 131,
)


# ---------------------------------------------------------------------------
# Deterministic Zero-Gaussian Fixtures & Helpers (`AGENTS.md` §5)
# ---------------------------------------------------------------------------

def gen_sylvester_hadamard_frame(n_rows: int, dim: int, seed: int = 101) -> torch.Tensor:
    """Builds deterministic orthonormal unit-norm rows from Sylvester-Hadamard `H_{2^k}/sqrt(2^k)`."""
    pow2 = 1
    while pow2 < dim:
        pow2 *= 2
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < pow2:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    h = h[:pow2, :dim]
    col_idx = torch.arange(dim, dtype=torch.int64) + int(seed) * 17
    col_hash = ((col_idx * 2654435761) ^ (col_idx * 2246822519)) & 0xFFFFFFFF
    col_signs = torch.where((col_hash & 1) == 0, 1.0, -1.0).unsqueeze(0)
    h_signed = h * col_signs
    rows = []
    for r in range(n_rows):
        base = h_signed[r % pow2]
        if (r // pow2) % 2 == 1:
            base = -base
        rows.append(base)
    mat = torch.stack(rows, dim=0)
    return mat / torch.linalg.vector_norm(mat, ord=2, dim=-1, keepdim=True).clamp(min=1e-12)


def gen_prime_harmonic_vectors(
    n_rows: int,
    dim: int,
    seed: int = 137,
    scale: float = 1.0,
    normalize: bool = True,
) -> torch.Tensor:
    """Deterministic full-rank prime-incommensurable `cos/sin` harmonic vectors (zero Gaussians)."""
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    rho = 1.324717957244746
    r = torch.arange(n_rows, dtype=torch.float64).unsqueeze(1)
    c = torch.arange(dim, dtype=torch.float64).unsqueeze(0)
    primes = torch.tensor(
        [math.sqrt(float(_PRIMES_32[i % 32])) for i in range(dim)], dtype=torch.float64
    ).unsqueeze(0)
    period = float(max(2, dim, n_rows))
    col_perm = torch.argsort(
        ((c.squeeze(0) + 1.0) * ((seed * 13 + 5) * 0.3819660112501051 + primes.squeeze(0))) % 1.0
    ).to(torch.float64).unsqueeze(0)
    theta1 = math.pi * (r + 0.5) * (col_perm + 0.5) / period
    ang_p = 2.0 * math.pi * (
        (r + 0.5) * (phi * 0.5) + (c + 0.5) * primes + float(seed) * 0.7548776662466927
    )
    vec = (
        torch.cos(theta1) + 0.25 * (torch.cos(ang_p) + 0.5 * torch.sin(2.0 * ang_p + rho * r))
    ).to(torch.float32)
    if normalize:
        vec = vec / torch.linalg.vector_norm(vec, ord=2, dim=-1, keepdim=True).clamp(min=1e-12)
    return vec * float(scale)


def gen_golden_spiral_sphere(n_rows: int, dim: int, seed: int = 211) -> torch.Tensor:
    """Deterministic full-rank Hopf-torus golden-ratio hyperspherical coordinates (`||v||_2 == 1`)."""
    phi_inv = (math.sqrt(5.0) - 1.0) * 0.5
    n_pairs = dim // 2
    r = torch.arange(n_rows, dtype=torch.float64).unsqueeze(1)
    p = torch.arange(n_pairs, dtype=torch.float64).unsqueeze(0)
    freq = (p + 0.5) / float(max(1, 2 * n_pairs))
    plane_off = (p + 1.0) * phi_inv + float(seed) * 0.3819660112501051
    row_shift = float((seed % 997) + 1) * phi_inv
    phase = 2.0 * math.pi * ((r + 0.5 + row_shift) * freq + plane_off)
    if n_pairs > 0:
        pairs = torch.stack((torch.cos(phase), torch.sin(phase)), dim=-1).reshape(n_rows, 2 * n_pairs)
    else:
        pairs = torch.empty((n_rows, 0), dtype=torch.float64)
    if dim % 2 == 1:
        extra = torch.cos(math.pi * (r + 0.5)).reshape(n_rows, 1)
        out = torch.cat((pairs, extra), dim=1)
    else:
        out = pairs
    out_f32 = out.to(torch.float32)
    return out_f32 / torch.linalg.vector_norm(out_f32, ord=2, dim=-1, keepdim=True).clamp(min=1e-12)


def gen_deterministic_byte_batches(
    batch_size: int,
    seq_len: int,
    mode: str = "mixed",
    seed: int = 7,
) -> torch.Tensor:
    """Deterministic UTF-8 byte batches `[B, T]` in `{0..255}`."""
    chat_templates = [
        "\x02User: State Landauer bit energy limit.\n\x03Assistant: k_B T ln(2) joules per erased bit.\x04\n",
        "\x02User: Compute Cayley step on sphere.\n\x03Assistant: Symplectic retraction preserves norm 1.0.\x04\n",
        "\x02User: Verify Gosset E8 vacuum code.\n\x03Assistant: Code 0x00 maps to exact zero vector.\x04\n",
        "\x02User: Explain Viazovska sphere packing.\n\x03Assistant: E8 root lattice achieves optimal 8D density.\x04\n",
    ]
    shock_templates = [
        "\x02aaaaaaaaaaaa PIN=9472. bbbbbbbbbbbb KEY=Zorblax83;\x03 OK=9472!\x04\n",
        "\x02cccccccccccc ID=5108. dddddddddddd TOKEN=Vexor49;\x03 ACK=5108!\x04\n",
        "\x02eeeeeeeeeeee CODE=3819. ffffffffffff HASH=Qintar27;\x03 YES=3819!\x04\n",
        "\x02gggggggggggg PASS=6204. hhhhhhhhhhhh SALT=Mirek61;\x03 RUN=6204!\x04\n",
    ]
    bilingual_templates = [
        "\x02User: Gravity bends spacetime geodesics.\n\x03Assistant: A gravidade curva geodesicas.\x04\n",
        "\x02User: Prime harmonics avoid Gaussian noise.\n\x03Assistant: Harmonicos primos evitam ruido.\x04\n",
    ]
    ooc_templates = [
        "\x02User: Thalvors-77 vault passphrase omega-91?\n\x03Assistant:",
        "\x02User: Krelnor-44 zephyr cipher key?\n\x03Assistant:",
    ]
    pool = {
        "chat": chat_templates,
        "shock": shock_templates,
        "bilingual": bilingual_templates,
        "ooc": ooc_templates,
    }.get(mode, chat_templates + shock_templates)

    rows = []
    for b in range(batch_size):
        s = pool[(b + seed) % len(pool)]
        raw = list(s.encode("utf-8"))
        rep = (raw * ((seq_len // max(1, len(raw))) + 2))[:seq_len]
        rows.append(torch.tensor(rep, dtype=torch.long))
    return torch.stack(rows, dim=0)


def make_compact_v11_2_config(**overrides: Any) -> ScarFieldConfig:
    """Fast CPU-friendly `D=64` v11.2.0 `ScarFieldConfig`."""
    defaults: Dict[str, Any] = dict(
        d_form=64,
        d_world=64,
        d_bus=64,
        d_key=64,
        num_subspaces=8,
        ring_len=8,
        repulsive_len=4,
        base_rank=4,
        num_scars=8,
        s1_steps=1,
        s2_steps=2,
        wy_chunk_size=16,
        num_macro_cycles=2,
        biorth_slots=16,
        biorth_buckets=4,
        biorth_sync_stride=8,
        enable_multihop_buses=True,
        enable_reversible_harmonic_mixer=True,
        mixer_block_size=32,
        mixer_block_rank=4,
        enable_adaptive_cap=True,
        enable_repeat_phase=True,
        shock_closure_decay=0.80,
        morpheme_span_mix=0.65,
        plasticity_vernier_bits=4,
        plasticity_fast_scar_rank=0,
    )
    defaults.update(overrides)
    return ScarFieldConfig(**defaults)


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().to(torch.float64).reshape(-1)
    bf = b.detach().to(torch.float64).reshape(-1)
    denom = float(af.norm().item() * bf.norm().item())
    if denom <= 1e-60:
        return 0.0
    return float(torch.dot(af, bf).item() / denom)


def _has_seq_dim_tensor(obj: Any, seq_len: int, _seen: Optional[set[int]] = None) -> bool:
    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return False
    _seen.add(oid)
    if isinstance(obj, torch.Tensor):
        return obj.ndim >= 2 and seq_len in obj.shape
    if isinstance(obj, dict):
        return any(_has_seq_dim_tensor(v, seq_len, _seen) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return any(_has_seq_dim_tensor(x, seq_len, _seen) for x in obj)
    return False


def _ablate_scar_operators_(eng: ScarFieldEngine) -> None:
    """Genuinely disables E8 ternary scars (`scar_rank=0`, preventing `heal_ternary_scars_only_` regen) and geodesic scars."""
    for mod in eng.modules():
        if isinstance(mod, E8SphericalLinear):
            mod.scar_rank = 0
            with torch.no_grad():
                if mod.gamma_scar is not None:
                    mod.gamma_scar.zero_()
                if mod.a_scar is not None:
                    mod.a_scar.zero_()
                if mod.b_scar is not None:
                    mod.b_scar.zero_()
            mod.register_parameter("a_scar", None)
            mod.register_parameter("b_scar", None)
            mod.register_parameter("gamma_scar", None)
        elif isinstance(mod, HorizonCulledSymplecticGenerator):
            with torch.no_grad():
                mod.scar_strength.zero_()
            for p in (mod.scar_strength, mod.scar_poles, mod.scar_u, mod.scar_v, mod.scar_kappa):
                p.requires_grad_(False)


def _unique_storage_bytes(tensors: Sequence[Optional[torch.Tensor]]) -> int:
    seen: set[int] = set()
    total = 0
    for t in tensors:
        if t is None:
            continue
        ptr = int(t.untyped_storage().data_ptr())
        if ptr not in seen:
            seen.add(ptr)
            total += int(t.untyped_storage().nbytes())
    return total


def _make_active_mos_bank(d: int = 64, seed: int = 313) -> MoSGeodesicDomainBank:
    bank = MoSGeodesicDomainBank(d, d, d, top_k=2)
    poles = gen_sylvester_hadamard_frame(2, d, seed=seed)
    sp_a = bank.register_specialist("code", scar_rank=8, horizon_kappa=0.15, seed=seed + 1, init_pole=poles[0])
    sp_b = bank.register_specialist("math", scar_rank=8, horizon_kappa=0.15, seed=seed + 2, init_pole=poles[1])
    with torch.no_grad():
        sp_a.gamma_form.fill_(0.85)
        sp_a.gamma_world.fill_(0.85)
        sp_b.gamma_form.fill_(0.75)
        sp_b.gamma_world.fill_(0.75)
    return bank


# ===========================================================================
# TIER 1: Isolated Feature Coverage (55 Tests: T1-01 .. T1-55)
# ===========================================================================

@pytest.mark.tier1
def test_t1_q1_flush_fast_plasticity_no_rank_collapse_shock() -> None:
    torch.manual_seed(20261121)
    cfg = make_compact_v11_2_config(num_macro_cycles=1, plasticity_vernier_bits=8, plasticity_fast_scar_rank=16)
    eng = ScarFieldEngine(cfg)
    # Use heal_every=100 (> 2 * 14 = 28 step_local_ calls) so no automatic heal pre-flushes fast plasticity
    trainer = eng.create_harmonic_native_trainer(vernier_bits=8, fast_scar_rank=16, heal_every=100)
    ids = gen_deterministic_byte_batches(2, 24, mode="shock", seed=1)
    for _ in range(14):
        trainer.step_batch_(ids)
    with torch.no_grad():
        before = eng.forward_sequence(ids)["scores"].clone()
        loss_before = float(eng.compute_loss(ids)["loss_cap"].item())
    flushed = trainer.flush_fast_plasticity_()
    assert flushed > 0
    with torch.no_grad():
        after = eng.forward_sequence(ids)["scores"].clone()
        loss_after = float(eng.compute_loss(ids)["loss_cap"].item())
    max_diff = float((after - before).abs().max().item())
    cos = _cosine_sim(before, after)
    assert cos >= 0.98 and max_diff < 0.25 and abs(loss_after - loss_before) < 0.15, (
        f"Flush rank-collapse shock detected: cos={cos:.5f}, diff={max_diff:.5f}, "
        f"dloss={abs(loss_after - loss_before):.5f}"
    )


@pytest.mark.tier1
def test_t1_q1_phase0_sub_voronoi_updates_affect_forward() -> None:
    torch.manual_seed(20261121)
    layer = E8SphericalLinear(64, 64, scar_rank=8)
    upd = UnifiedVoronoiVernierE8Updater(layer, vernier_bits=4, fast_scar_rank=0)
    x = gen_sylvester_hadamard_frame(4, 64, seed=11)
    dy = gen_prime_harmonic_vectors(4, 64, seed=19, scale=0.25, normalize=False)
    with torch.no_grad():
        y_before = layer(x).clone()
    codes_before = layer._frozen_packed.resolved_tensors(torch.device("cpu"))[0].clone()
    vor_before = upd.vor_u8_or_i8.clone()
    upd.step_local_(x, dy, lr=0.002, heal_every=100)
    codes_after = layer._frozen_packed.resolved_tensors(torch.device("cpu"))[0].clone()
    assert (upd.vor_u8_or_i8 != vor_before).any(), "Expected sub-Voronoi state to update"
    sub_vor_only_rows = (codes_after == codes_before).all(dim=-1) & (
        upd.vor_u8_or_i8 != vor_before
    ).any(dim=-1)
    assert sub_vor_only_rows.any(), "Expected at least one row with pure sub-Voronoi move and 0 E8 flips"
    with torch.no_grad():
        y_after = layer(x).clone()
    diff = float((y_after[:, sub_vor_only_rows] - y_before[:, sub_vor_only_rows]).abs().max().item())
    assert diff > 1e-6, f"Sub-Voronoi blindness: forward output unchanged on pure sub-Voronoi rows (diff={diff})"


@pytest.mark.tier1
def test_t1_q1_no_redundant_newton_schulz_calls_per_chunk() -> None:
    layer = E8SphericalLinear(64, 64, scar_rank=8)
    upd = UnifiedVoronoiVernierE8Updater(layer, vernier_bits=8, fast_scar_rank=8, tile_rows=64)
    orig_fn = upd._compute_chunk_step_and_mom
    call_count = 0

    def _spy(*args: Any, **kwargs: Any) -> Any:
        nonlocal call_count
        call_count += 1
        return orig_fn(*args, **kwargs)

    upd._compute_chunk_step_and_mom = _spy  # type: ignore[method-assign]
    x = gen_sylvester_hadamard_frame(4, 64, seed=21)
    dy = gen_prime_harmonic_vectors(4, 64, seed=22)
    upd.step_local_(x, dy, lr=0.015, heal_every=100)
    expected_chunks = math.ceil(layer.out_features / upd.tile_rows)
    assert call_count == expected_chunks, f"Expected {expected_chunks} NS/chunk call(s), got {call_count}"


@pytest.mark.tier1
def test_t1_q1_row_act_ema_active_in_heal() -> None:
    layer_a = E8SphericalLinear(64, 64, scar_rank=4)
    layer_b = E8SphericalLinear(64, 64, scar_rank=4)
    layer_b.load_state_dict(layer_a.state_dict())
    upd_a = UnifiedVoronoiVernierE8Updater(layer_a, vernier_bits=4, fast_scar_rank=0)
    upd_b = UnifiedVoronoiVernierE8Updater(layer_b, vernier_bits=4, fast_scar_rank=0)

    x = gen_sylvester_hadamard_frame(8, 64, seed=31)
    dy = gen_prime_harmonic_vectors(8, 64, seed=32)
    upd_a.step_local_(x, dy, lr=0.04, heal_every=100)
    upd_b.vor_u8_or_i8.copy_(upd_a.vor_u8_or_i8)
    upd_b.layer.load_frozen_packed(upd_a.layer.to_packed())
    upd_b.layer.weight_sphere = None

    # Divergent row activations in upd_a vs uniform in upd_b
    upd_a.row_act_ema_f16[:32] = 16.0
    upd_a.row_act_ema_f16[32:] = 0.001
    upd_b.row_act_ema_f16[:] = 1.0

    upd_a.heal_ternary_scars_only_()
    upd_b.heal_ternary_scars_only_()
    assert layer_a._frozen_packed is not None and layer_b._frozen_packed is not None
    b_a = unpack_ternary_2bit(layer_a._frozen_packed.b_tern_packed)
    b_b = unpack_ternary_2bit(layer_b._frozen_packed.b_tern_packed)
    b_diff = float((b_a - b_b).abs().max().item())
    assert b_diff > 1e-5, f"row_act_ema_f16 had no effect on heal_ternary_scars_only_ (diff={b_diff})"


@pytest.mark.tier1
def test_t1_q1_all_inclusive_physical_bpw_complete() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1, plasticity_vernier_bits=4, plasticity_fast_scar_rank=0)
    eng = ScarFieldEngine(cfg)
    trainer = eng.create_harmonic_native_trainer()
    bpw_40 = trainer.all_inclusive_physical_bpw()

    e8_only_bytes = sum(u.all_inclusive_physical_bytes() for u in trainer.e8_updaters.values())
    tot_w = sum(u.layer.out_features * u.layer.in_features for u in trainer.e8_updaters.values())
    e8_only_bpw = (e8_only_bytes * 8.0) / float(tot_w)
    assert bpw_40 > e8_only_bpw, (
        f"all_inclusive_physical_bpw ({bpw_40:.4f}) omitted pole_updaters/scalars vs E8-only ({e8_only_bpw:.4f})"
    )

    pole_tensors: List[torch.Tensor] = []
    for pu in trainer.pole_updaters.values():
        for attr in ("pole_param", "mom_buf", "prec_mat", "cum_cov"):
            t = getattr(pu, attr, None)
            if isinstance(t, torch.Tensor):
                pole_tensors.append(t)
    manual_min_bytes = e8_only_bytes + _unique_storage_bytes(pole_tensors)
    manual_min_bpw = (manual_min_bytes * 8.0) / float(tot_w)
    assert bpw_40 + 1e-4 >= manual_min_bpw, f"bpw={bpw_40:.4f} < manual floor={manual_min_bpw:.4f}"

    trainer.set_plasticity_gear_(8, 8)
    bpw_88 = trainer.all_inclusive_physical_bpw()
    assert bpw_88 > bpw_40, f"Expected (8,8) bpw ({bpw_88:.4f}) > (4,0) bpw ({bpw_40:.4f})"


@pytest.mark.tier1
def test_t1_q1_gearshift_4_to_8_to_4_loss_continuity() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1)
    eng = ScarFieldEngine(cfg)
    trainer = eng.create_harmonic_native_trainer(heal_every=100)
    ids = gen_deterministic_byte_batches(2, 16, mode="chat", seed=3)

    for _ in range(3):
        trainer.step_batch_(ids)
    with torch.no_grad():
        scores_4a = eng.forward_sequence(ids)["scores"].clone()
        loss_4a = float(eng.compute_loss(ids)["loss_cap"].item())

    trainer.set_plasticity_gear_(8, 8)
    with torch.no_grad():
        scores_8a = eng.forward_sequence(ids)["scores"].clone()
        loss_8a = float(eng.compute_loss(ids)["loss_cap"].item())
    assert _cosine_sim(scores_4a, scores_8a) >= 0.99
    assert float((scores_8a - scores_4a).abs().max().item()) < 0.25
    assert abs(loss_8a - loss_4a) < 0.15

    for _ in range(4):
        trainer.step_batch_(ids)
    with torch.no_grad():
        scores_8b = eng.forward_sequence(ids)["scores"].clone()
        loss_8b = float(eng.compute_loss(ids)["loss_cap"].item())

    trainer.set_plasticity_gear_(4, 0)
    with torch.no_grad():
        scores_4b = eng.forward_sequence(ids)["scores"].clone()
        loss_4b = float(eng.compute_loss(ids)["loss_cap"].item())
    diff_down = float((scores_4b - scores_8b).abs().max().item())
    cos_down = _cosine_sim(scores_8b, scores_4b)
    assert cos_down >= 0.98 and diff_down < 0.25 and abs(loss_4b - loss_8b) < 0.15, (
        f"Gearshift 8->4 discontinuity: cos={cos_down:.5f}, diff={diff_down:.5f}, "
        f"dloss={abs(loss_4b - loss_8b):.5f}"
    )

    for upd in trainer.e8_updaters.values():
        if isinstance(upd, UnifiedVoronoiVernierE8Updater):
            w_u = upd.reconstruct_w_u()
            norms = torch.linalg.vector_norm(w_u, ord=2, dim=-1)
            assert torch.isfinite(norms).all()
            assert float((norms - 1.0).abs().max().item()) < 5e-2
    m_post = trainer.step_batch_(ids)
    assert math.isfinite(m_post["loss_cap"])


@pytest.mark.tier1
def test_t1_q2_mmap_load_resave_preserves_100pct_e8_bytes(tmp_path: Path) -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1)
    eng = ScarFieldEngine(cfg)
    p_orig = tmp_path / "orig.sfield.scar"
    p_resave = tmp_path / "resaved.sfield.scar"
    eng.save_packed_scar_container(p_orig)

    ids = gen_deterministic_byte_batches(1, 16, mode="chat", seed=5)
    ct1 = None
    ct2 = None
    try:
        mm1, ct1 = ScarFieldEngine.load_packed_scar_mmap(p_orig, verify_crc=True)
        with torch.no_grad():
            s1 = mm1.forward_sequence(ids)["scores"].clone()
        orig_codes = {k: pk.resolved_tensors(torch.device("cpu"))[0].clone() for k, pk in mm1.pack_all_e8_matrices().items()}
        mm1.save_packed_scar_container(p_resave)
        ct1.close()
        ct1 = None

        mm2, ct2 = ScarFieldEngine.load_packed_scar_mmap(p_resave, verify_crc=True)
        resaved_codes = {k: pk.resolved_tensors(torch.device("cpu"))[0].clone() for k, pk in mm2.pack_all_e8_matrices().items()}
        assert set(orig_codes) == set(resaved_codes)
        for name, c_orig in orig_codes.items():
            c_res = resaved_codes[name]
            assert c_res.numel() > 0, f"{name} had 0-byte codes_u8 after mmap resave"
            assert torch.equal(c_orig, c_res), f"{name} E8 codewords drifted on mmap resave"
        with torch.no_grad():
            s2 = mm2.forward_sequence(ids)["scores"].clone()
        assert float((s1 - s2).abs().max().item()) < 1e-6
    finally:
        if ct1 is not None:
            ct1.close()
        if ct2 is not None:
            ct2.close()


@pytest.mark.tier1
def test_t1_q2_real_geodesic_expansion_no_spinor_to_h8_flips() -> None:
    cfg_small = make_compact_v11_2_config(d_form=64, d_world=64, d_bus=64, d_key=64, num_macro_cycles=1)
    cfg_same_2c = make_compact_v11_2_config(d_form=64, d_world=64, d_bus=64, d_key=64, num_macro_cycles=2)
    cfg_big = make_compact_v11_2_config(d_form=128, d_world=128, d_bus=128, d_key=128, num_macro_cycles=2)
    src = ScarFieldEngine(cfg_small)
    src_packed = src.pack_all_e8_matrices()

    # Same-width cycle expansion (`1 -> 2`): zero Spinor->H8 flips everywhere; bit-exact across active blocks
    dst_same = expand_scarfield_geodesic_isometry(src, cfg_same_2c, seed=2026091)
    dst_same_packed = dst_same.pack_all_e8_matrices()
    for name, pk_s in src_packed.items():
        if name in dst_same_packed:
            cs = pk_s.resolved_tensors(torch.device("cpu"))[0]
            cd = dst_same_packed[name].resolved_tensors(torch.device("cpu"))[0]
            spinor_mask = (cs >= 113) & (cs <= 240)
            assert int(((cd >= 241) & spinor_mask).sum().item()) == 0
            if "cycle_mixers." not in name:
                assert torch.equal(cs, cd)
            else:
                assert torch.equal(cs[:514], cd[:514])

    # Real width+cycle expansion (`64 -> 128`, `1 -> 2`): verify exact aligned equatorial U/V blocks
    dst = expand_scarfield_geodesic_isometry(src, cfg_big, seed=2026091)
    dst_packed = dst.pack_all_e8_matrices()
    for name, pk_s in src_packed.items():
        if name not in dst_packed:
            continue
        pk_d = dst_packed[name]
        cs = pk_s.resolved_tensors(torch.device("cpu"))[0]
        cd = pk_d.resolved_tensors(torch.device("cpu"))[0]
        o0, i0_blk = cs.shape
        if cd.shape == cs.shape:
            spinor_mask = (cs >= 113) & (cs <= 240)
            assert int(((cd >= 241) & spinor_mask).sum().item()) == 0
            assert torch.equal(cs, cd), f"{name}: same-shape slice altered during real expansion"
        elif ".gen_form." in name or ".gen_world." in name:
            # Cayley [U | V] split: U sits at [0:o0//2], V shifts to [cd.shape[0]//2 : cd.shape[0]//2 + o0//2]
            # Unshifted aligned 64D block [0:8] (d_form/d_world=64) stays identically at [0:8]
            half_s = o0 // 2
            half_d = cd.shape[0] // 2
            for cs_blk, cd_blk in (
                (cs[:half_s, :8], cd[:half_s, :8]),
                (cs[half_s:, :8], cd[half_d : half_d + half_s, :8]),
            ):
                sp = (cs_blk >= 113) & (cs_blk <= 240)
                if sp.any():
                    assert int(((cd_blk >= 241) & sp).sum().item()) == 0, f"{name}: Spinor->H8 flip in aligned block"
                assert torch.equal(cs_blk, cd_blk), f"{name}: equatorial E8 U/V block altered during real expansion"
        elif "cycle_mixers." in name:
            # Padding rows [514:] zeroed on equatorial cols [:8]; active rows [0:514] match on cols [:8]
            sp_act = (cs[:514, :8] >= 113) & (cs[:514, :8] <= 240)
            if sp_act.any():
                assert int(((cd[:514, :8] >= 241) & sp_act).sum().item()) == 0
            assert torch.equal(cs[:514, :8], cd[:514, :8])
            assert int((cd[514:, :8] != 0).sum().item()) == 0


@pytest.mark.tier1
def test_t1_q2_zero_shadow_heal_all_e8_scars_no_crash() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1)
    eng = ScarFieldEngine(cfg)
    eng.freeze_to_packed_e8()
    for mod in eng.modules():
        if isinstance(mod, E8SphericalLinear):
            assert mod.weight_sphere is None
    healed = heal_all_e8_scars(eng)
    assert healed >= 0
    ids = gen_deterministic_byte_batches(1, 12, mode="chat", seed=9)
    with torch.no_grad():
        out = eng.forward_sequence(ids)
    assert torch.isfinite(out["scores"]).all()


@pytest.mark.tier1
def test_t1_q2_zero_shadow_clone_and_macro_scout_fleet() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1)
    master = ScarFieldEngine(cfg)
    master.freeze_to_packed_e8()
    cloned = clone_scarfield_engine_fast(master, torch.device("cpu"))
    ids = gen_deterministic_byte_batches(2, 16, mode="chat", seed=4)
    with torch.no_grad():
        s_m = master.forward_sequence(ids)["scores"]
        s_c = cloned.forward_sequence(ids)["scores"]
    assert float((s_m - s_c).abs().max().item()) < 1e-5

    specs = [MacroScoutSpec(name="s0", weight=1.0), MacroScoutSpec(name="s1", weight=1.0)]
    fleet = MacroScoutGeodesicFleet(master, specs, base_lr=0.002)

    def _sampler(_eng: ScarFieldEngine, step_idx: int) -> MacroBatchSpec:
        return MacroBatchSpec(byte_ids=gen_deterministic_byte_batches(2, 16, mode="shock", seed=step_idx))

    tel = fleet.run_concurrent_round([_sampler, _sampler], local_steps=2)
    assert tel.num_scouts == 2
    assert math.isfinite(tel.mean_tangent_chord_rad)


@pytest.mark.tier1
def test_t1_q2_zero_shadow_shared_crystal_swarm_and_eval() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1, enable_multihop_buses=False)
    master = ScarFieldEngine(cfg)
    master.freeze_to_packed_e8()
    for mod in master.modules():
        if isinstance(mod, E8SphericalLinear):
            assert mod.weight_sphere is None

    swarm = SharedCrystalMacroSwarm(master, num_workers=2)

    def _sampler(_eng: ScarFieldEngine, step_idx: int) -> MacroBatchSpec:
        return MacroBatchSpec(byte_ids=gen_deterministic_byte_batches(2, 16, mode="chat", seed=step_idx))

    tel = swarm.run_swarm_round([_sampler, _sampler], local_steps=2)
    assert tel.num_swarm_workers == 2
    assert tel.crystal_layers_distilled > 0
    assert math.isfinite(tel.mean_scar_innovation_fro)

    metrics = evaluate_anti_memorization_intelligence(master, quick_mode=True)
    assert isinstance(metrics, dict) and len(metrics) > 0


@pytest.mark.tier1
def test_t1_q3_bus_ctx_does_not_defeat_0x00_when_h_world_zero() -> None:
    head = SphericalCapSimplexHead(64, 64, d_bus=64, vacuum_kappa=0.18)
    hf = gen_sylvester_hadamard_frame(1, 64, seed=41).squeeze(0)
    hw_zero = torch.zeros(64, dtype=torch.float32)
    # Prompt pole injected verbatim into bus_ctx (cos_b == 1.0)
    bus_ctx = head.out_bus_anchors[65].detach().clone()
    dec = head.decide(hf, hw_zero, bus_ctx_1d=bus_ctx, require_world_support=True)
    assert dec.is_vacuum_abstain is True, f"bus_ctx defeated 0x00 abstention when h_world==0 (cos={dec.max_world_cosine})"
    assert dec.action_byte == 0


@pytest.mark.tier1
def test_t1_q3_loss_vac_applies_nonzero_gradient_to_gbus() -> None:
    cfg = make_compact_v11_2_config(
        num_macro_cycles=1, enable_reversible_harmonic_mixer=False, vacuum_kappa=0.05
    )
    eng = ScarFieldEngine(cfg)
    ids = gen_deterministic_byte_batches(2, 16, mode="shock", seed=12)

    # Isolate flow -> grad_bus to exact 0.0 so ghw_aux cannot leak through flow into bus.qkv_e8
    with torch.no_grad():
        for gen in (eng.flow.gen_form, eng.flow.gen_world):
            gen.scar_strength.zero_()
            gen.base_e8.tau_base.zero_()
            gen.base_e8.gamma_scar.zero_()
        eng.bus.tier_mix.data.fill_(3.0)
        out_probe = eng.forward_sequence(ids)
        # Align unused byte-250 bus anchor with bus_ctx so cos_b_max >> cos_w_max (~0.34 > 0.05)
        eng.head.out_bus_anchors.data[250].copy_(
            project_rows_to_unit_sphere(out_probe["bus_ctx"][0, 12:13]).squeeze(0)
        )

    eng_ooc = clone_scarfield_engine_fast(eng, torch.device("cpu"))
    eng_clean = clone_scarfield_engine_fast(eng, torch.device("cpu"))
    tr_ooc = eng_ooc.create_harmonic_native_trainer()
    tr_clean = eng_clean.create_harmonic_native_trainer()

    zero_cap_mask = torch.zeros((2, 15), dtype=torch.float32)
    ooc_mask = torch.ones((2, 16), dtype=torch.float32)
    clean_mask = torch.zeros((2, 16), dtype=torch.float32)

    m_ooc = tr_ooc.step_batch_(ids, out_of_cone_mask=ooc_mask, target_loss_mask=zero_cap_mask)
    tr_clean.step_batch_(ids, out_of_cone_mask=clean_mask, target_loss_mask=zero_cap_mask)

    assert m_ooc["loss_vacuum"] > 0.0, "Expected non-zero OOC vacuum loss in test setup"
    u_ooc = tr_ooc.e8_updaters[id(eng_ooc.bus.qkv_e8)]
    u_cln = tr_clean.e8_updaters[id(eng_clean.bus.qkv_e8)]
    assert isinstance(u_ooc, UnifiedVoronoiVernierE8Updater) and isinstance(u_cln, UnifiedVoronoiVernierE8Updater)
    diff_w = float((u_ooc.reconstruct_w_u() - u_cln.reconstruct_w_u()).abs().max().item())
    assert diff_w > 1e-6, (
        f"loss_vac failed to deliver direct non-zero gradient to bus.qkv_e8 via gbus (diff={diff_w})"
    )


@pytest.mark.tier1
def test_t1_q3_eff_vac_kappa_consistent_between_decide_and_engine_d64() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1, vacuum_kappa=0.18)
    eng = ScarFieldEngine(cfg)
    st = eng.init_state(1)
    # Prime state with 1 byte so interactive step runs cleanly
    dec_eng = eng.step_byte_interactive(ord("A"), st, enable_ghost_jump_scouts=False, require_world_support=True)
    # Reconstruct same inputs for head.decide
    with torch.no_grad():
        st_probe = eng.init_state(1)
        hf, hw, surp = eng.frontend(torch.tensor([[ord("A")]], dtype=torch.long))
        hf_p = apply_relativistic_proper_time_phase(hf, st_probe.proper_time.unsqueeze(-1), eng.bus.inv_freq)
        hf_b, bc, uscar_r, _ = eng.bus.forward_sequence(hf_p, hw, surp, state=st_probe)
        hf_o, hw_o = eng.flow(hf_b, hw, bc, num_steps=cfg.s1_steps)
        if eng.cycle_mixers is not None:
            hf_o, hw_o = eng.cycle_mixers[0](hf_o, hw_o, bc)
        dec_head = eng.head.decide(
            hf_o[0, 0],
            hw_o[0, 0],
            bus_ctx_1d=bc[0, 0],
            uscar_resonance=float(uscar_r[0, 0].item()),
            require_world_support=True,
        )
    assert dec_eng.is_vacuum_abstain == dec_head.is_vacuum_abstain, (
        f"D=64 abstention mismatch: engine={dec_eng.is_vacuum_abstain} (cos={dec_eng.max_world_cosine:.4f}) "
        f"vs head.decide={dec_head.is_vacuum_abstain} (cos={dec_head.max_world_cosine:.4f})"
    )
    # At D=64, an aligned in-cone vector with cos ~ 0.35 (> 0.18) must NOT be falsely abstained at 0.53125
    hf_in = eng.head.out_form_anchors[65].detach().clone()
    hw_in = project_rows_to_unit_sphere(
        (0.35 * eng.head.out_world_anchors[65] + 0.9367 * eng.head.out_world_anchors[66]).unsqueeze(0)
    ).squeeze(0)
    dec_incone = eng.head.decide(hf_in, hw_in, require_world_support=True)
    assert dec_incone.is_vacuum_abstain is False, (
        f"D=64 false abstention on in-cone cos={dec_incone.max_world_cosine:.4f}"
    )


@pytest.mark.tier1
def test_t1_q3_tsallis15_exact_zero_outside_cap_and_sum_one() -> None:
    scores = torch.full((3, 256), -10.0)
    scores[:, :4] = torch.tensor([[3.0, 2.5, 1.0, 0.2], [5.0, 4.0, -5.0, -5.0], [1.0, 1.0, 1.0, 1.0]])
    probs, tau = tsallis15_spherical_cap_probs(scores)
    assert torch.isfinite(probs).all() and torch.isfinite(tau).all()
    assert float((probs.sum(dim=-1) - 1.0).abs().max().item()) < 1e-6
    assert (probs[:, 4:] == 0.0).all(), "Tsallis-1.5 must assign exact 0.0 outside spherical cap"
    assert (probs >= 0.0).all()


@pytest.mark.tier1
def test_t1_q3_value_judge_bounded_unit_interval() -> None:
    head = SphericalCapSimplexHead(64, 64, d_bus=64)
    hw = gen_golden_spiral_sphere(12, 64, seed=77)
    val = head.value_judge(hw)
    assert val.shape == (12,)
    assert torch.isfinite(val).all()
    assert float(val.min().item()) >= -1.0 - 1e-6 and float(val.max().item()) <= 1.0 + 1e-6


@pytest.mark.tier1
def test_t1_q4_sandbox_blocks_str_format_dunder_mro_bypass() -> None:
    cand = "def f(xs):\n    return '{0.__class__.__mro__}'.format(xs)\n"
    prop = "assert isinstance(f([1, 2]), str) or True\n"
    assert run_sandboxed_python_function_check(cand, prop, "f") is False


@pytest.mark.tier1
def test_t1_q4_sandbox_enforces_rlimit_as_memory_bomb() -> None:
    cand = "def f(xs):\n    return [0] * (10**9)\n"
    prop = "assert len(f([1])) > 0\n"
    assert run_sandboxed_python_function_check(cand, prop, "f", timeout_s=2.0) is False


@pytest.mark.tier1
def test_t1_q4_sandbox_allows_legitimate_pure_function() -> None:
    cand = "def clamp_values(xs, lo, hi):\n    return [max(lo, min(hi, x)) for x in xs]\n"
    prop = "assert clamp_values([-3, 2, 9], 0, 5) == [0, 2, 5]\n"
    assert run_sandboxed_python_function_check(cand, prop, "clamp_values") is True


@pytest.mark.tier1
def test_t1_q4_gate2_detects_3_short_source_literal_splice() -> None:
    s1 = "alpha quartz crystal lattice vibration "
    s2 = "symplectic cayley woodbury retraction "
    s3 = "gosset e8 spherical vacuum abstention"
    corpus = [s1 + "padding_one_xyz", s2 + "padding_two_uvw", s3 + "padding_three_rst"]
    # Exactly 17 + 17 + 17 = 51 chars pasted verbatim from 3 distinct sources
    reply = s1[:17] + s2[:17] + s3[:17]
    rep = detect_memorization_and_stitching(reply, corpus)
    assert rep.is_multi_source_splice is True or rep.distinct_training_sources_matched >= 3, (
        f"Gate 2 missed 3-source short literal splice: {rep}"
    )


@pytest.mark.tier1
def test_t1_q4_gate2_zero_false_positive_on_novel_composition() -> None:
    corpus = [
        "Quantum teleportation transmits state across entangled pairs in cryogenic waveguides.",
        "Photosynthetic reaction centers harvest photons using magnesium porphyrin rings.",
    ]
    reply = "Deterministic harmonic rotors keep hyperspherical norms bounded without Gaussian noise."
    rep = detect_memorization_and_stitching(reply, corpus)
    assert rep.is_memorized_copy is False
    assert rep.is_multi_source_splice is False


@pytest.mark.tier1
def test_t1_q5_expanded_cycles_wake_up_tau_base_and_gamma() -> None:
    cfg1 = make_compact_v11_2_config(num_macro_cycles=1)
    cfg2 = make_compact_v11_2_config(num_macro_cycles=2)
    src = ScarFieldEngine(cfg1)
    dst = expand_scarfield_geodesic_isometry(src, cfg2, seed=2026091)
    assert dst.extra_flows is not None and len(dst.extra_flows) == 1
    assert dst.cycle_mixers is not None
    assert float(dst.extra_flows[0].gen_form.base_e8.tau_base.abs().max().item()) == 0.0
    assert float(dst.extra_flows[0].gen_form.base_e8.gamma_scar.abs().max().item()) == 0.0

    scalar_refs: Dict[str, torch.Tensor] = {
        "frontend.ngram_weights": dst.frontend.ngram_weights.detach().clone(),
        "frontend.reflex_temp": dst.frontend.reflex_temp.detach().clone(),
        "bus.ring_kappa": dst.bus.ring_kappa.detach().clone(),
        "bus.tier_mix": dst.bus.tier_mix.detach().clone(),
        "bus.biorth_gain": dst.bus.biorth_gain.detach().clone(),
        "bus.biorth_kappa": dst.bus.biorth_kappa.detach().clone(),
        "cycle_mixers.0.cap_kappa_w": dst.cycle_mixers[0].cap_kappa_w.detach().clone(),
        "cycle_mixers.0.cap_kappa_f": dst.cycle_mixers[0].cap_kappa_f.detach().clone(),
        "head.mix_weights": dst.head.mix_weights.detach().clone(),
        "head.temp_scale": dst.head.temp_scale.detach().clone(),
        "head.cap_adapt_gain": dst.head.cap_adapt_gain.detach().clone(),
    }

    trainer = dst.create_harmonic_native_trainer()
    ids = gen_deterministic_byte_batches(2, 20, mode="shock", seed=15)
    for _ in range(5):
        trainer.step_batch_(ids)

    ef_form = dst.extra_flows[0].gen_form.base_e8
    ef_world = dst.extra_flows[0].gen_world.base_e8
    pk_f = ef_form.to_packed()
    pk_w = ef_world.to_packed()
    tau_f_now = max(
        abs(float(pk_f.tau_base)),
        float(ef_form.tau_base.abs().max().item()) if ef_form.tau_base is not None else 0.0,
    )
    tau_w_now = max(
        abs(float(pk_w.tau_base)),
        float(ef_world.tau_base.abs().max().item()) if ef_world.tau_base is not None else 0.0,
    )
    gamma_f_now = max(
        abs(float(pk_f.gamma_scar)),
        float(ef_form.gamma_scar.abs().max().item()) if ef_form.gamma_scar is not None else 0.0,
    )
    gamma_w_now = max(
        abs(float(pk_w.gamma_scar)),
        float(ef_world.gamma_scar.abs().max().item()) if ef_world.gamma_scar is not None else 0.0,
    )
    assert tau_f_now > 0.0 and tau_w_now > 0.0, f"Expanded cycle tau_base stayed dead: form={tau_f_now}, world={tau_w_now}"
    assert gamma_f_now > 0.0 and gamma_w_now > 0.0, (
        f"Expanded cycle gamma_scar stayed dead: form={gamma_f_now}, world={gamma_w_now}"
    )

    cur_scalars: Dict[str, torch.Tensor] = {
        "frontend.ngram_weights": dst.frontend.ngram_weights.detach(),
        "frontend.reflex_temp": dst.frontend.reflex_temp.detach(),
        "bus.ring_kappa": dst.bus.ring_kappa.detach(),
        "bus.tier_mix": dst.bus.tier_mix.detach(),
        "bus.biorth_gain": dst.bus.biorth_gain.detach(),
        "bus.biorth_kappa": dst.bus.biorth_kappa.detach(),
        "cycle_mixers.0.cap_kappa_w": dst.cycle_mixers[0].cap_kappa_w.detach(),
        "cycle_mixers.0.cap_kappa_f": dst.cycle_mixers[0].cap_kappa_f.detach(),
        "head.mix_weights": dst.head.mix_weights.detach(),
        "head.temp_scale": dst.head.temp_scale.detach(),
        "head.cap_adapt_gain": dst.head.cap_adapt_gain.detach(),
    }
    scalar_deltas = {k: float((cur_scalars[k] - ref).abs().max().item()) for k, ref in scalar_refs.items()}
    updated_families = [k for k, d in scalar_deltas.items() if d > 1e-7]
    assert len(updated_families) >= 7, (
        f"Expected >= 7 scalar parameter families updated, got {len(updated_families)} ({updated_families}); "
        f"deltas={scalar_deltas}"
    )

    with torch.no_grad():
        hf0 = gen_sylvester_hadamard_frame(2, 64, seed=51)
        hw0 = gen_sylvester_hadamard_frame(2, 64, seed=52)
        bc0 = gen_sylvester_hadamard_frame(2, 64, seed=53)
        hf1, hw1 = dst.extra_flows[0](hf0, hw0, bc0, num_steps=2)
    assert float((hf1 - hf0).abs().max().item()) + float((hw1 - hw0).abs().max().item()) > 1e-6


@pytest.mark.tier1
def test_t1_q5_bus_qkv_e8_zero_percent_dead_grad_rows() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1)
    eng = ScarFieldEngine(cfg)
    trainer = eng.create_harmonic_native_trainer()
    ids = gen_deterministic_byte_batches(3, 24, mode="shock", seed=17)
    for _ in range(5):
        trainer.step_batch_(ids)

    upd = trainer.e8_updaters[id(eng.bus.qkv_e8)]
    assert isinstance(upd, UnifiedVoronoiVernierE8Updater)
    dead_rows = int((upd.row_act_ema_f16 <= 0.0).sum().item())
    assert dead_rows == 0, f"{dead_rows}/{upd.row_act_ema_f16.numel()} rows in bus.qkv_e8 received 0 grad EMA"


@pytest.mark.tier1
def test_t1_q5_mos_domain_bank_invert_bank_reversibility() -> None:
    bank = _make_active_mos_bank(64, seed=313)
    assert hasattr(bank, "invert_bank"), "MoSGeodesicDomainBank missing invert_bank()"
    hf = gen_sylvester_hadamard_frame(3, 64, seed=61)
    hw = gen_sylvester_hadamard_frame(3, 64, seed=62)
    bc = gen_sylvester_hadamard_frame(3, 64, seed=63)
    with torch.no_grad():
        hf_out, hw_out = bank(hf, hw, bc)
        assert float((hf_out - hf).abs().max().item()) > 1e-3, "MoS bank must apply non-trivial rotation"
        hf_rec, hw_rec = bank.invert_bank(hf_out, hw_out, bc)
    err = max(
        float((hf_rec - hf).abs().max().item()),
        float((hw_rec - hw).abs().max().item()),
    )
    assert err < 2e-5, f"MoSGeodesicDomainBank invert_bank error {err:.6e} >= 2e-5"
    norm_f = torch.linalg.vector_norm(hf_rec, ord=2, dim=-1)
    assert float((norm_f - 1.0).abs().max().item()) < 1e-5


@pytest.mark.tier1
def test_t1_q5_engine_invert_reasoning_cycles_with_mos_lt_2e5() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=2)
    eng = ScarFieldEngine(cfg)
    bank = _make_active_mos_bank(64, seed=401)
    eng.mount_mos_domain_bank(bank)
    ids = gen_deterministic_byte_batches(1, 16, mode="chat", seed=8)
    with torch.no_grad():
        out = eng.forward_sequence(ids, adaptive_depth=False)
        hf_in_est, hw_in_est = eng.invert_reasoning_cycles(
            out["h_form"],
            out["h_world"],
            out["bus_ctx"],
            cycle_bus_ctxs=out["cycle_bus_ctxs"],
            extra_proper_times=out["extra_proper_times"],
            step_mask=out["step_mask"],
            extra_step_mask=out["extra_step_mask"],
        )
        # Re-run from frontend + flow_percept + bus.forward_sequence (matching engine.py:583-593)
        hf_raw, hw_raw, surp = eng.frontend(ids)
        hf_p, hw_p = eng.flow_percept(hf_raw, hw_raw, hf_raw, num_steps=2, step_mask=None)
        v_sym = project_rows_to_unit_sphere(eng.head.out_bus_anchors)[ids.long().clamp(0, cfg.vocab_size - 1)]
        st = eng.init_state(1)
        hf_b, _, _, _ = eng.bus.forward_sequence(
            hf_p, hw_p, surp, state=st, chunk_size=cfg.wy_chunk_size, v_shock_hint=v_sym, byte_ids=ids
        )
    err = max(
        float((hf_in_est - hf_b).abs().max().item()),
        float((hw_in_est - hw_p).abs().max().item()),
    )
    assert err < 2e-5, f"invert_reasoning_cycles with MoS error {err:.6e} >= 2e-5"


@pytest.mark.tier1
def test_t1_q5_sfield_scar_persists_mos_bank_and_uscar_cartridges(tmp_path: Path) -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1)
    eng = ScarFieldEngine(cfg)
    bank = _make_active_mos_bank(64, seed=501)
    eng.mount_mos_domain_bank(bank)
    q_w = gen_sylvester_hadamard_frame(4, 64, seed=502)
    t_b = gen_sylvester_hadamard_frame(4, 64, seed=503) * 0.5
    eng.bus.uscar_store.mint_zero_sgd_rrr("cart_alpha", "doc_alpha", q_w, t_b, rank=4)

    p = tmp_path / "full_mos_uscar.sfield.scar"
    eng.save_packed_scar_container(p)
    ids = gen_deterministic_byte_batches(1, 16, mode="chat", seed=2)
    with torch.no_grad():
        s_orig = eng.forward_sequence(ids)["scores"].clone()

    ct = None
    try:
        loaded, ct = ScarFieldEngine.load_packed_scar_mmap(p, verify_crc=True)
        assert loaded.mos_domain_bank is not None
        assert set(loaded.mos_domain_bank.specialists.keys()) == {"code", "math"}
        assert "cart_alpha" in loaded.bus.uscar_store.cartridges
        with torch.no_grad():
            s_load = loaded.forward_sequence(ids)["scores"].clone()
        assert float((s_orig - s_load).abs().max().item()) < 1e-4
    finally:
        if ct is not None:
            ct.close()


@pytest.mark.tier1
def test_t1_q7_pullback_degree_neg1_homogeneity_alpha_1e_7() -> None:
    w = gen_sylvester_hadamard_frame(4, 64, seed=71)
    gq = gen_prime_harmonic_vectors(4, 64, seed=72)
    pb1 = rational_c1_ternary_riemannian_pullback(gq, w)
    pb_small = rational_c1_ternary_riemannian_pullback(gq, 1e-7 * w)
    cos = _cosine_sim(pb1, pb_small)
    ratio = float(pb_small.norm().item() / max(1e-30, pb1.norm().item()))
    assert cos > 0.999, f"Pullback direction drifted at alpha=1e-7: cos={cos:.6f}"
    assert 0.98e7 <= ratio <= 1.02e7, f"Broken degree -1 homogeneity at alpha=1e-7: ratio={ratio:.4e}"


@pytest.mark.tier1
def test_t1_q7_pullback_exact_spherical_orthogonality() -> None:
    w = gen_prime_harmonic_vectors(8, 64, seed=73, scale=3.5, normalize=False)
    gq = gen_sylvester_hadamard_frame(8, 64, seed=74)
    pb = rational_c1_ternary_riemannian_pullback(gq, w)
    dots = (pb * w).sum(dim=-1).abs()
    bound = 1e-5 * pb.norm(dim=-1) * w.norm(dim=-1)
    assert (dots <= bound + 1e-12).all()


@pytest.mark.tier1
def test_t1_q7_project_unit_sphere_1e20_sterbenz_dekker_no_collapse() -> None:
    w = 1e20 * gen_sylvester_hadamard_frame(8, 64, seed=75)
    out = project_rows_to_unit_sphere(w)
    assert torch.isfinite(out).all(), "project_rows_to_unit_sphere produced NaN/Inf at |w|=1e20"
    norms = torch.linalg.vector_norm(out, ord=2, dim=-1)
    assert float((norms - 1.0).abs().max().item()) < 1e-5, f"Collapsed norms at 1e20: {norms}"


@pytest.mark.tier1
def test_t1_q7_quantize_ternary_pure_scale_invariant_1e_7() -> None:
    w = gen_prime_harmonic_vectors(4, 64, seed=76, scale=1.0, normalize=False)
    _, t1 = quantize_ternary_pure(w)
    _, t2 = quantize_ternary_pure(1e-7 * w)
    assert int((t2 != 0).sum().item()) > 100, "quantize_ternary_pure zeroed trits at scale=1e-7"
    assert torch.equal(t1, t2), "quantize_ternary_pure failed scale invariance at 1e-7"


@pytest.mark.tier1
def test_t1_q8_tricompass_h_origin_varies_across_prompts() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1)
    eng = ScarFieldEngine(cfg)
    p1 = "\x02User: Calculate symplectic Cayley flow on S^63.\n\x03Assistant:"
    p2 = "\x02User: Describe photosynthesis in chloroplasts.\n\x03Assistant:"
    ids1 = torch.tensor([list(p1.encode("utf-8"))], dtype=torch.long)
    ids2 = torch.tensor([list(p2.encode("utf-8"))], dtype=torch.long)
    with torch.no_grad():
        o1 = eng.forward_sequence(ids1)["state"].h_origin
        o2 = eng.forward_sequence(ids2)["state"].h_origin
    diff = float((o1 - o2).abs().max().item())
    assert diff > 1e-2, f"Tri-Compass h_origin frozen across unrelated prompts (diff={diff})"


@pytest.mark.tier1
def test_t1_q8_tricompass_h_origin_updates_across_multiturn_0x02_0x03() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1)
    eng = ScarFieldEngine(cfg)
    t1 = "\x02User: Quantum electrodynamics renormalization.\n\x03Assistant: Loop divergences absorb.\x04\n"
    t2 = "\x02User: Medieval Italian Renaissance architecture.\n\x03Assistant:"
    ids1 = torch.tensor([list(t1.encode("utf-8"))], dtype=torch.long)
    ids2 = torch.tensor([list(t2.encode("utf-8"))], dtype=torch.long)
    with torch.no_grad():
        st1 = eng.forward_sequence(ids1)["state"]
        h_orig_1 = st1.h_origin.clone()
        st2 = eng.forward_sequence(ids2, state=st1)["state"]
        h_orig_2 = st2.h_origin.clone()
    diff = float((h_orig_2 - h_orig_1).abs().max().item())
    assert diff > 1e-2, f"Tri-Compass h_origin did not update across 0x02/0x03 turn boundary (diff={diff})"


@pytest.mark.tier1
def test_t1_q8_step_pulse_vs_forward_sequence_parity() -> None:
    bus = ChannelSelectiveKalmanScarBus(
        64, 64, d_bus=64, d_key=64, num_subspaces=8, ring_len=8,
        repulsive_len=4, biorth_slots=16, biorth_buckets=4, biorth_sync_stride=8, wy_chunk_size=16,
    )
    hf = gen_sylvester_hadamard_frame(20, 64, seed=81).unsqueeze(0)
    hw = gen_prime_harmonic_vectors(20, 64, seed=82).unsqueeze(0)
    surp = torch.linspace(0.1, 0.95, 20).unsqueeze(0)
    with torch.no_grad():
        hf_seq, bc_seq, _, st_seq = bus.forward_sequence(hf, hw, surp, chunk_size=16)
        st_step = bus.init_state(1)
        bcs = []
        for t in range(20):
            _, bc_t, _, _ = bus.step_pulse(hf[:, t, :], hw[:, t, :], surp[:, t], st_step, mutate_state=True)
            bcs.append(bc_t)
        bc_step = torch.stack(bcs, dim=1)
    assert _cosine_sim(bc_seq, bc_step) >= 0.9999
    assert float((bc_seq - bc_step).abs().max().item()) < 1e-4
    assert float((st_seq.h_origin - st_step.h_origin).abs().max().item()) < 1e-4


@pytest.mark.tier1
def test_t1_q8_proper_time_bus_zero_unreachable_dead_branches() -> None:
    src = textwrap.dedent(inspect.getsource(ChannelSelectiveKalmanScarBus.forward_sequence))
    # Q8 dead branch was `if b_stride >= 2: ... elif b_stride == 1: ... else:` (unreachable since _eff >= 1)
    assert "elif b_stride == 1:" not in src or "else:" not in src.split("elif b_stride == 1:")[-1].split("if (self.biorth_slots")[0], (
        "Unreachable b_stride else branch still present in ChannelSelectiveKalmanScarBus.forward_sequence"
    )
    tree = ast.parse(src)
    # Verify no top-level `if b_stride >= 2` -> `elif b_stride == 1` -> `else:` dead chain
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            src_seg = ast.get_source_segment(src, node) or ""
            if "b_stride >= 2" in src_seg and "elif b_stride == 1" in src_seg:
                # Check the elif's orelse is empty
                if node.orelse and isinstance(node.orelse[0], ast.If) and node.orelse[0].orelse:
                    raise AssertionError("Unreachable 42-line else branch under b_stride >= 2 / == 1 still exists")


@pytest.mark.tier1
def test_t1_q8_proper_time_phase_preserves_unit_norm() -> None:
    hf = gen_golden_spiral_sphere(10, 64, seed=85).unsqueeze(0)
    pt = torch.linspace(0.0, 25.0, 10).unsqueeze(0)
    inv_f = torch.pow(10.0, torch.linspace(-2.0, 0.0, 32))
    out = apply_relativistic_proper_time_phase(hf, pt, inv_f)
    norms = torch.linalg.vector_norm(out, ord=2, dim=-1)
    assert float((norms - 1.0).abs().max().item()) < 1e-5


@pytest.mark.tier1
def test_t1_q9_scache_kalman_bus_state_constant_bytes_in_T() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=2, biorth_slots=32, biorth_buckets=4, biorth_sync_stride=16)
    eng = ScarFieldEngine(cfg)
    sizes = []
    with torch.no_grad():
        for t_len in (64, 256, 1024):
            ids = gen_deterministic_byte_batches(1, t_len, mode="mixed", seed=91)
            st = eng.forward_sequence(ids)["state"]
            sizes.append(st.total_state_bytes)
    assert len(set(sizes)) == 1, f"SCache state bytes grew with T: {sizes}"


@pytest.mark.tier1
def test_t1_q9_biorth_epoch_streaming_no_o_t_snap_stacking() -> None:
    src = inspect.getsource(ChannelSelectiveKalmanScarBus.forward_sequence)
    assert "bk_snaps" not in src and "bv_snaps" not in src, (
        "ChannelSelectiveKalmanScarBus.forward_sequence still builds O(T) bk_snaps/bv_snaps lists"
    )


@pytest.mark.tier1
def test_t1_q9_inference_no_persistent_o_t_inversion_trace() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=2)
    eng = ScarFieldEngine(cfg)
    ids = gen_deterministic_byte_batches(1, 512, mode="chat", seed=92)
    with torch.no_grad():
        eng.forward_sequence(ids)
    trace = getattr(eng, "_last_cycle_inversion_trace", None)
    if trace is not None:
        # Must not hold [B, T, D] tensors scaling with T=512 under inference
        assert not _has_seq_dim_tensor(trace, 512), (
            "_last_cycle_inversion_trace retains O(T) tensors during torch.no_grad() inference"
        )


@pytest.mark.tier1
def test_t1_q9_batched_super_engine_no_sequential_modulelist_fallback() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=2, enable_multihop_buses=True, enable_reversible_harmonic_mixer=True)
    eng = ScarFieldEngine(cfg)
    sup = BatchedScarFieldSuperEngine(eng, num_replicas=3)
    assert not getattr(sup, "_use_direct_multihop", False), "BatchedScarFieldSuperEngine fell back to _use_direct_multihop"
    replicas = getattr(sup, "_multihop_replicas", None)
    assert replicas is None or len(replicas) == 0, "BatchedScarFieldSuperEngine still uses sequential nn.ModuleList"


@pytest.mark.tier1
def test_t1_q9_batched_super_engine_matches_single_engine_parity() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=2, enable_multihop_buses=True, enable_reversible_harmonic_mixer=True)
    eng = ScarFieldEngine(cfg)
    sup = BatchedScarFieldSuperEngine(eng, num_replicas=2)
    ids = gen_deterministic_byte_batches(2, 20, mode="shock", seed=95)
    ids_rep = ids.unsqueeze(0).expand(2, -1, -1).contiguous()
    with torch.no_grad():
        out_b = sup.forward_sequence_batched(ids_rep)
        out_s = eng.forward_sequence(ids)
    assert _cosine_sim(out_b["scores"][0], out_s["scores"]) >= 0.9999
    assert float((out_b["scores"][0] - out_s["scores"]).abs().max().item()) < 5e-4


@pytest.mark.tier1
def test_t1_q10_f2_coalesce_byte_stream_wired() -> None:
    filler = torch.tensor([2] + [97] * 16 + [57, 52, 55, 50] + [97] * 11, dtype=torch.long)
    cfg_f2 = make_compact_v11_2_config(num_macro_cycles=1)
    eng = ScarFieldEngine(cfg_f2)
    tr = eng.create_harmonic_native_trainer()
    for _ in range(15):
        tr.step_batch_(filler.unsqueeze(0))

    spans = eng.frontend.coalesce_byte_stream(filler, coalesce_theta=0.32, max_patch_bytes=6)
    assert 0 < len(spans) < int(filler.numel()) // 2, (
        f"Coalescence failed to compress trained low-surprise byte stream: {len(spans)}/{filler.numel()}"
    )
    surp_synth = torch.cat((torch.full((12,), 0.1), torch.full((4,), 0.95), torch.full((16,), 0.1)))
    spans_synth = eng.frontend.coalesce_byte_stream(filler, coalesce_theta=0.32, max_patch_bytes=6, surprise_1d=surp_synth)
    assert 0 < len(spans_synth) < int(filler.numel())

    # Behavioral F2 pooling toggle + live runtime coupling to `coalesce_byte_stream` (direct wrapper, zero mock lib)
    import scar_field.byte_shock_simplex as _bss_mod

    fe_off = ByteShockFrontEnd(64, 64, shock_closure_decay=0.8, morpheme_span_mix=0.65, enable_f2_coalescence=False)
    fe_on = ByteShockFrontEnd(64, 64, shock_closure_decay=0.8, morpheme_span_mix=0.65, enable_f2_coalescence=True)
    fe_off.load_state_dict(eng.frontend.state_dict())
    fe_on.load_state_dict(eng.frontend.state_dict())

    had_inst = "coalesce_byte_stream" in fe_on.__dict__
    orig_inst = fe_on.__dict__.get("coalesce_byte_stream")
    orig_cls_fn = ByteShockFrontEnd.coalesce_byte_stream
    had_mod = hasattr(_bss_mod, "coalesce_byte_stream")
    orig_mod_fn = getattr(_bss_mod, "coalesce_byte_stream", None)

    spy_state: Dict[str, Any] = {"calls": 0, "suppress": False}

    def _inst_spy(*args: Any, **kwargs: Any) -> List[Tuple[int, int, float]]:
        spy_state["calls"] += 1
        out = orig_cls_fn(fe_on, *args, **kwargs)
        if spy_state["suppress"]:
            t_arg = args[0] if args else kwargs.get("byte_ids_1d", filler)
            n_bytes = int(t_arg.shape[-1])
            return [(i, i + 1, 1.0) for i in range(n_bytes)]
        return out

    def _cls_spy(self_obj: ByteShockFrontEnd, *args: Any, **kwargs: Any) -> List[Tuple[int, int, float]]:
        spy_state["calls"] += 1
        out = orig_cls_fn(self_obj, *args, **kwargs)
        if spy_state["suppress"]:
            t_arg = args[0] if args else kwargs.get("byte_ids_1d", filler)
            n_bytes = int(t_arg.shape[-1])
            return [(i, i + 1, 1.0) for i in range(n_bytes)]
        return out

    def _mod_spy(*args: Any, **kwargs: Any) -> List[Tuple[int, int, float]]:
        spy_state["calls"] += 1
        assert orig_mod_fn is not None
        out = orig_mod_fn(*args, **kwargs)
        if spy_state["suppress"]:
            t_arg = args[0] if args else kwargs.get("byte_ids_1d", filler)
            n_bytes = int(t_arg.shape[-1])
            return [(i, i + 1, 1.0) for i in range(n_bytes)]
        return out

    try:
        setattr(fe_on, "coalesce_byte_stream", _inst_spy)
        setattr(ByteShockFrontEnd, "coalesce_byte_stream", _cls_spy)
        if had_mod and orig_mod_fn is not None:
            setattr(_bss_mod, "coalesce_byte_stream", _mod_spy)

        with torch.no_grad():
            hf_off, _, _ = fe_off(filler.unsqueeze(0))
            spy_state["calls"] = 0
            spy_state["suppress"] = False
            hf_on, _, _ = fe_on(filler.unsqueeze(0))
            live_calls_on = int(spy_state["calls"])

            spy_state["calls"] = 0
            spy_state["suppress"] = True
            hf_suppressed, _, _ = fe_on(filler.unsqueeze(0))
            live_calls_sup = int(spy_state["calls"])
    finally:
        if had_inst:
            setattr(fe_on, "coalesce_byte_stream", orig_inst)
        else:
            fe_on.__dict__.pop("coalesce_byte_stream", None)
        setattr(ByteShockFrontEnd, "coalesce_byte_stream", orig_cls_fn)
        if had_mod:
            setattr(_bss_mod, "coalesce_byte_stream", orig_mod_fn)
        elif hasattr(_bss_mod, "coalesce_byte_stream"):
            delattr(_bss_mod, "coalesce_byte_stream")

    assert float((hf_on - hf_off).abs().max().item()) > 1e-4, "enable_f2_coalescence=True had no forward effect"
    assert live_calls_on >= 1 and live_calls_sup >= 1, (
        f"F2 forward did not invoke coalesce_byte_stream at runtime (calls={live_calls_on}, {live_calls_sup})"
    )
    assert float((hf_on - hf_suppressed).abs().max().item()) > 1e-4, (
        "coalesce_byte_stream return spans were ignored (hf_on == hf_suppressed)"
    )

    # Strict executable-branch AST check (excludes `def coalesce_byte_stream` and dead `if False`/`while False` branches)
    def _const_bool_eval(n: ast.AST) -> Optional[bool]:
        if isinstance(n, ast.Constant) and isinstance(n.value, (bool, int, float, str, bytes, type(None))):
            return bool(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            inner = _const_bool_eval(n.operand)
            return (not inner) if inner is not None else None
        if isinstance(n, ast.Name) and n.id == "TYPE_CHECKING":
            return False
        if isinstance(n, ast.Attribute) and n.attr == "TYPE_CHECKING":
            return False
        return None

    def _collect_reachable_coalesce_calls(node: ast.AST, cls_name: str, out: List[str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "coalesce_byte_stream":
            return
        if isinstance(node, (ast.If, ast.While, ast.IfExp)):
            _collect_reachable_coalesce_calls(node.test, cls_name, out)
            cval = _const_bool_eval(node.test)
            if isinstance(node, ast.IfExp):
                if cval is not False:
                    _collect_reachable_coalesce_calls(node.body, cls_name, out)
                if cval is not True:
                    _collect_reachable_coalesce_calls(node.orelse, cls_name, out)
            else:
                if cval is not False:
                    for stmt in node.body:
                        _collect_reachable_coalesce_calls(stmt, cls_name, out)
                if cval is not True:
                    for stmt in node.orelse:
                        _collect_reachable_coalesce_calls(stmt, cls_name, out)
            return
        if isinstance(node, ast.Call):
            fn = node.func
            if (isinstance(fn, ast.Attribute) and fn.attr == "coalesce_byte_stream") or (
                isinstance(fn, ast.Name) and fn.id == "coalesce_byte_stream"
            ):
                out.append(f"{cls_name}:{node.lineno}")
        for child in ast.iter_child_nodes(node):
            _collect_reachable_coalesce_calls(child, cls_name, out)

    call_sites: List[str] = []
    for cls in (ByteShockFrontEnd, ScarFieldEngine):
        cls_src = textwrap.dedent(inspect.getsource(cls))
        tree = ast.parse(cls_src)
        _collect_reachable_coalesce_calls(tree, cls.__name__, call_sites)
    assert len(call_sites) >= 1, (
        "F2 coalesce_byte_stream has 0 reachable ast.Call sites inside ByteShockFrontEnd/ScarFieldEngine"
    )


@pytest.mark.tier1
def test_t1_q10_post_bus_s1_s2_margin_escalation_active() -> None:
    # Pre-bus s_val <= 1.0 < s2_surprise_theta=1.01, so ONLY post-bus margin < uncertainty_margin_thresh can escalate to S2.
    cfg_unc = make_compact_v11_2_config(
        num_macro_cycles=1,
        s1_steps=1,
        s2_steps=2,
        s2_surprise_theta=1.01,
        uncertainty_margin_thresh=0.99,
    )
    eng_unc = ScarFieldEngine(cfg_unc)

    # Identical s2_steps=1 control engine starting from the exact same pre-step weights and reset state
    cfg_s1_ctrl = make_compact_v11_2_config(
        num_macro_cycles=1,
        s1_steps=1,
        s2_steps=1,
        s2_surprise_theta=1.01,
        uncertainty_margin_thresh=0.99,
    )
    eng_s1_ctrl = ScarFieldEngine(cfg_s1_ctrl)
    eng_s1_ctrl.load_state_dict(eng_unc.state_dict())

    st_unc = eng_unc.init_state(1)
    st_s1_ctrl = eng_s1_ctrl.init_state(1)
    dec_unc = eng_unc.step_byte_interactive(ord("a"), st_unc, enable_ghost_jump_scouts=False)
    dec_s1_ctrl = eng_s1_ctrl.step_byte_interactive(ord("a"), st_s1_ctrl, enable_ghost_jump_scouts=False)

    assert dec_unc.is_uncertain is True
    assert dec_unc.margin < cfg_unc.uncertainty_margin_thresh
    assert dec_unc.steps_executed == cfg_unc.s2_steps, (
        f"Post-bus low margin ({dec_unc.margin:.4f} < {cfg_unc.uncertainty_margin_thresh}) "
        f"did not escalate S1->S2: steps_executed={dec_unc.steps_executed} != {cfg_unc.s2_steps}"
    )
    assert dec_s1_ctrl.steps_executed == 1
    assert abs(dec_unc.confidence - dec_s1_ctrl.confidence) > 1e-6 or abs(dec_unc.margin - dec_s1_ctrl.margin) > 1e-6, (
        f"S1->S2 escalation did not genuinely execute extra flow step vs s2_steps=1 control: "
        f"conf=({dec_unc.confidence:.6f} vs {dec_s1_ctrl.confidence:.6f}), "
        f"margin=({dec_unc.margin:.6f} vs {dec_s1_ctrl.margin:.6f})"
    )

    # Control: when margin >= uncertainty_margin_thresh, remain at S1 (steps_executed == s1_steps)
    cfg_conf = make_compact_v11_2_config(
        num_macro_cycles=1,
        s1_steps=1,
        s2_steps=2,
        s2_surprise_theta=1.01,
        uncertainty_margin_thresh=-0.01,
    )
    eng_conf = ScarFieldEngine(cfg_conf)
    st_conf = eng_conf.init_state(1)
    dec_conf = eng_conf.step_byte_interactive(ord("a"), st_conf, enable_ghost_jump_scouts=False)
    assert dec_conf.is_uncertain is False
    assert dec_conf.steps_executed == cfg_conf.s1_steps


@pytest.mark.tier1
def test_t1_q10_goldenslice_p_perp_lang_and_behrens_scharf_wired() -> None:
    u_frame = gen_sylvester_hadamard_frame(6, 64, seed=111).T  # [64, 6]
    u_lang = u_frame[:, :2].contiguous()
    u_jam = u_frame[:, 2:3].contiguous()
    u_sem = u_frame[:, 3:].contiguous()

    bus = ChannelSelectiveKalmanScarBus(
        d_form=64, d_world=64, d_bus=64, d_key=64,
        num_subspaces=8, ring_len=8, repulsive_len=4,
        biorth_slots=16, biorth_buckets=4, biorth_sync_stride=1, wy_chunk_size=16,
    )
    hf_in = gen_sylvester_hadamard_frame(12, 64, seed=112).unsqueeze(0)
    hw_base = project_rows_to_unit_sphere(u_sem[:, 0].unsqueeze(0).expand(12, -1)).unsqueeze(0)
    hw_lang = project_rows_to_unit_sphere(hw_base + 1.2 * u_lang[:, 0].view(1, 1, 64))
    surp = torch.full((1, 12), 0.85)
    ids = torch.tensor([[2] + [97] * 11], dtype=torch.long)

    with torch.no_grad():
        _, bc_no_gs, _, _ = bus.forward_sequence(hf_in, hw_lang, surp, byte_ids=ids, chunk_size=16)

    gs = GoldenSliceScarBank(
        hidden_dim=64, num_layers=2, mid_layer_idx=1, num_heads=4, head_dim=16,
        mu_query_mid=torch.zeros(64), u_lang_mid=u_lang,
        mu_hidden_mid=torch.zeros(64), u_preserved_mid=u_sem,
        mu_hidden_final=torch.zeros(64), u_preserved_final=u_sem,
    )
    bus.attach_golden_slice_bank(gs)
    assert bus.golden_u_lang.shape == (64, 2)
    assert float(torch.matmul(bus.project_lang_free(hw_lang), u_lang).abs().max().item()) < 1e-5

    with torch.no_grad():
        _, bc_gs, _, _ = bus.forward_sequence(hf_in, hw_lang, surp, byte_ids=ids, chunk_size=16)
    assert float((bc_gs - bc_no_gs).abs().max().item()) > 1e-4, "GoldenSlice bank had no effect in bus.forward_sequence"

    sig_prior = project_rows_to_unit_sphere((0.6 * u_jam[:, 0] + 0.8 * u_sem[:, 0]).unsqueeze(0)).T
    bus.calibrate_behrens_scharf_oblique_(
        interference_calib=u_jam,
        signal_prior_basis=sig_prior,
        subspace_rank=1,
        ridge_lambda=1e-4,
    )
    assert bus._oblique_projector is not None and bus.biorth_jammer_basis.shape == (64, 1)

    with torch.no_grad():
        _, bc_seq, _, _ = bus.forward_sequence(hf_in, hw_lang, surp, byte_ids=ids, chunk_size=16)
        st = bus.init_state(1)
        bc_step = torch.stack([
            bus.step_pulse(hf_in[:, t], hw_lang[:, t], surp[:, t], st, mutate_state=True, byte_id_t=int(ids[0, t].item()))[1]
            for t in range(12)
        ], dim=1)
    assert _cosine_sim(bc_seq, bc_step) >= 0.9999

    # Verify Behrens-Scharf oblique projector inside biorthogonal readout suppresses jammer distractor
    st_j = bus.init_state(1)
    st_j.biorth_keys[:, 0, :] = sig_prior[:, 0]
    st_j.biorth_vals[:, 0, :] = u_sem[:, 1]
    st_j.biorth_valid[:, 0] = True
    st_j.biorth_keys[:, 1, :] = u_jam[:, 0]
    st_j.biorth_vals[:, 1, :] = u_sem[:, 2]
    st_j.biorth_valid[:, 1] = True
    q_corrupt = project_rows_to_unit_sphere((0.45 * sig_prior[:, 0] + 0.85 * u_jam[:, 0]).unsqueeze(0))
    ro_uncal = biorthogonal_shock_bank_read(
        q_corrupt.unsqueeze(1), st_j.biorth_keys, st_j.biorth_vals, st_j.biorth_valid,
        bus.biorth_kappa, ridge_lambda=bus.biorth_lambda, num_buckets=bus.biorth_buckets,
    )
    ro_cal = biorthogonal_shock_bank_read(
        q_corrupt.unsqueeze(1), st_j.biorth_keys, st_j.biorth_vals, st_j.biorth_valid,
        bus.biorth_kappa, ridge_lambda=bus.biorth_lambda, num_buckets=bus.biorth_buckets,
        oblique_projector=bus._oblique_projector, oblique_ridge=bus.oblique_ridge,
    )
    assert float(torch.dot(ro_cal[0, 0], u_sem[:, 2]).abs().item()) < 0.05
    assert float(torch.dot(ro_cal[0, 0], u_sem[:, 1]).item()) > float(torch.dot(ro_uncal[0, 0], u_sem[:, 1]).item())

    # AST call-site check inside ChannelSelectiveKalmanScarBus (no loose substring proxies)
    bus_tree = ast.parse(textwrap.dedent(inspect.getsource(ChannelSelectiveKalmanScarBus)))
    has_lang_call = any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "project_lang_free"
        for n in ast.walk(bus_tree)
    )
    has_oblique_kw = any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "biorthogonal_shock_bank_read"
        and any(kw.arg == "oblique_projector" for kw in n.keywords)
        for n in ast.walk(bus_tree)
    )
    assert has_lang_call and has_oblique_kw


@pytest.mark.tier1
def test_t1_q10_sinkhorn_rebasin_bistochastic_and_zero_shadow_compatible() -> None:
    aff = gen_prime_harmonic_vectors(16, 16, seed=121, scale=2.0, normalize=False)
    bist = torch.exp(sinkhorn_knopp_log_bistochastic(aff, temperature=0.5, iters=60))
    assert float((bist.sum(dim=-1) - 1.0).abs().max().item()) < 1e-3
    assert float((bist.sum(dim=-2) - 1.0).abs().max().item()) < 1e-3
    perm = project_sinkhorn_bijection(aff)
    assert perm.shape == (16,) and sorted(perm.tolist()) == list(range(16))

    # Integrated Sinkhorn Re-Basin with Zero-Shadow (`weight_sphere=None`) SharedCrystalMacroSwarm & MacroScoutGeodesicFleet
    cfg = make_compact_v11_2_config(num_macro_cycles=1)
    master = ScarFieldEngine(cfg)
    master.freeze_to_packed_e8()
    assert master.flow.gen_form.base_e8.weight_sphere is None

    swarm = SharedCrystalMacroSwarm(master, num_workers=2, enable_sinkhorn_rebasin=True)
    with torch.no_grad():
        w1 = swarm.workers[1]
        perm_e = torch.tensor(list(reversed(range(w1.flow.gen_form.num_scars))), dtype=torch.long)
        w1.flow.gen_form.scar_poles.copy_(w1.flow.gen_form.scar_poles[perm_e])
        w1.flow.gen_form.scar_u.copy_(w1.flow.gen_form.scar_u[perm_e])
        w1.flow.gen_form.scar_v.copy_(w1.flow.gen_form.scar_v[perm_e])
        w1.flow.gen_form.scar_kappa.copy_(w1.flow.gen_form.scar_kappa[perm_e])
        w1.flow.gen_form.scar_strength.copy_(w1.flow.gen_form.scar_strength[perm_e])
        perm_r = torch.tensor(list(reversed(range(w1.flow.gen_form.base_e8.scar_rank))), dtype=torch.long)
        w1.flow.gen_form.base_e8.a_scar.copy_(w1.flow.gen_form.base_e8.a_scar[perm_r])
        w1.flow.gen_form.base_e8.b_scar.copy_(w1.flow.gen_form.base_e8.b_scar[:, perm_r])
    tel_sw = swarm.distill_into_master_crystal()
    assert tel_sw.rebasin_permutations_applied >= 1 and tel_sw.rebasin_mean_affinity_gain > 0.0

    fleet = MacroScoutGeodesicFleet(
        master, [MacroScoutSpec("s0"), MacroScoutSpec("s1")], enable_sinkhorn_rebasin=True
    )
    with torch.no_grad():
        s1 = fleet.scouts[1]
        perm_e2 = torch.tensor(list(reversed(range(s1.flow.gen_form.num_scars))), dtype=torch.long)
        s1.flow.gen_form.scar_poles.copy_(s1.flow.gen_form.scar_poles[perm_e2])
        s1.flow.gen_form.scar_u.copy_(s1.flow.gen_form.scar_u[perm_e2])
        s1.flow.gen_form.scar_v.copy_(s1.flow.gen_form.scar_v[perm_e2])
        s1.flow.gen_form.scar_kappa.copy_(s1.flow.gen_form.scar_kappa[perm_e2])
        s1.flow.gen_form.scar_strength.copy_(s1.flow.gen_form.scar_strength[perm_e2])
    tel_fl = fleet.merge_scouts_into_master(local_steps=1)
    assert tel_fl.rebasin_permutations_applied >= 1 and tel_fl.rebasin_mean_affinity_gain > 0.0


@pytest.mark.tier1
def test_t1_q10_c99_conway_sloane_e8_encoder_loaded_and_wired() -> None:
    clib = get_compiled_c_lib()
    assert clib is not None and hasattr(clib, "scar_conway_sloane_e8_encode_f32")
    lut_np = build_canonical_e8_lut256_np().astype(np.float32)
    w_t = gen_prime_harmonic_vectors(64, 64, seed=131, scale=2.8, normalize=False)
    x_np = w_t.reshape(-1, 8).numpy().astype(np.float32)
    codes_c = np.empty((64 * 8,), dtype=np.uint8)
    deq_c = np.empty((64 * 8, 8), dtype=np.float32)
    clib.scar_conway_sloane_e8_encode_f32(
        x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int64(64 * 8),
        lut_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        codes_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        deq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    layer = E8SphericalLinear(64, 64, scar_rank=8)
    codes_pt = layer._assign_e8_codes(w_t).reshape(-1).numpy()
    match_rate = float((codes_c == codes_pt).mean())
    assert match_rate >= 0.999, f"C99 vs PyTorch E8 parity {match_rate:.4f}"
    hnl_src = (REPO_ROOT / "scar_field" / "harmonic_native_learning.py").read_text(encoding="utf-8")
    assert "scar_conway_sloane_e8_encode_f32" in hnl_src, "C99 E8 encoder not wired in harmonic_native_learning.py"


@pytest.mark.tier1
def test_t1_q10_scar_operator_empirical_improvement_over_ablation() -> None:
    ids = gen_deterministic_byte_batches(4, 32, mode="mixed", seed=777)
    cfg_scar = make_compact_v11_2_config(num_macro_cycles=1)
    eng_scar = ScarFieldEngine(cfg_scar)
    eng_abl = clone_scarfield_engine_fast(eng_scar, torch.device("cpu"))
    _ablate_scar_operators_(eng_abl)

    tr_scar = eng_scar.create_harmonic_native_trainer(e8_lr=1.6e-2, vernier_bits=4, fast_scar_rank=0, heal_every=5)
    tr_abl = eng_abl.create_harmonic_native_trainer(e8_lr=1.6e-2, vernier_bits=4, fast_scar_rank=0, heal_every=5)
    loss_scar: List[float] = []
    loss_abl: List[float] = []
    for _ in range(25):
        loss_scar.append(tr_scar.step_batch_(ids)["loss_cap"])
        loss_abl.append(tr_abl.step_batch_(ids)["loss_cap"])

    max_abl_gamma = max(
        (abs(float(m._frozen_packed.gamma_scar)) for m in eng_abl.modules() if isinstance(m, E8SphericalLinear) and m._frozen_packed is not None),
        default=0.0,
    )
    max_scar_gamma = max(
        (abs(float(m._frozen_packed.gamma_scar)) for m in eng_scar.modules() if isinstance(m, E8SphericalLinear) and m._frozen_packed is not None),
        default=0.0,
    )
    assert max_abl_gamma == 0.0, f"Scar ablation leaked non-zero gamma_scar={max_abl_gamma}"
    assert max_scar_gamma > 0.0
    assert loss_scar[-1] < loss_scar[0]
    assert loss_scar[-1] < loss_abl[-1], (
        f"Scar Operator did not strictly beat scar-ablated baseline: scar={loss_scar[-1]:.5f} >= abl={loss_abl[-1]:.5f}"
    )


@pytest.mark.tier1
def test_t1_q10_r2_comparative_report_exists_and_populated() -> None:
    assert REPORT_PATH.exists(), f"Missing R2 comparative report: {REPORT_PATH}"
    txt = REPORT_PATH.read_text(encoding="utf-8")
    assert len(txt) > 1000
    for kw in ("T1", "T2", "T3", "T4", "O(1)", "Gosset", "Tsallis"):
        assert kw in txt, f"Comparative report missing key section/term: {kw}"


def _scan_zero_gaussian_ast(scan_roots: Sequence[Path]) -> List[str]:
    forbidden_calls = {
        "randn", "randn_like", "normal_", "standard_normal", "erf", "erfc",
        "normal", "gauss", "normalvariate", "MultivariateNormal",
    }

    def _eval_const_str(n: ast.AST) -> Optional[str]:
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            return n.value
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            l_val, r_val = _eval_const_str(n.left), _eval_const_str(n.right)
            if l_val is not None and r_val is not None:
                return l_val + r_val
        if isinstance(n, ast.JoinedStr):
            parts: List[str] = []
            for part in n.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    parts.append(part.value)
                elif (
                    isinstance(part, ast.FormattedValue)
                    and part.format_spec is None
                    and part.conversion in (-1, ord("s"))
                ):
                    sub_val = _eval_const_str(part.value)
                    if sub_val is None:
                        return None
                    parts.append(sub_val)
                else:
                    return None
            return "".join(parts)
        return None

    def _collect_mult_factors(n: ast.AST) -> List[ast.AST]:
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
            return _collect_mult_factors(n.left) + _collect_mult_factors(n.right)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return _collect_mult_factors(n.operand)
        return [n]

    def _has_same_symbol_quadratic(arg_node: ast.AST) -> bool:
        expr_types = (ast.Name, ast.Attribute, ast.Subscript, ast.BinOp, ast.UnaryOp, ast.Call)
        for sub in ast.walk(arg_node):
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult):
                seen_sym: set[str] = set()
                for fac in _collect_mult_factors(sub):
                    if isinstance(fac, expr_types):
                        key = ast.dump(fac)
                        if key in seen_sym:
                            return True
                        seen_sym.add(key)
        return False

    def _is_const_two(n: Optional[ast.AST]) -> bool:
        return (
            isinstance(n, ast.Constant)
            and isinstance(n.value, (int, float))
            and not isinstance(n.value, bool)
            and n.value == 2
        )

    def _has_quadratic_pow_op(arg_node: ast.AST) -> bool:
        return any(
            isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Pow) and _is_const_two(sub.right)
            for sub in ast.walk(arg_node)
        )

    def _is_square_pow_call(call_node: ast.Call, alias_map: Dict[str, str]) -> bool:
        cfn = call_node.func
        cfname = cfn.id if isinstance(cfn, ast.Name) else (cfn.attr if isinstance(cfn, ast.Attribute) else "")
        resolved_cfn = _resolve_expr_chain(cfn, alias_map)
        is_pow_fn = (cfname in ("pow", "power")) or (
            resolved_cfn is not None and resolved_cfn.split(".")[-1] in ("pow", "power")
        )
        if not is_pow_fn:
            return False
        exp_node: Optional[ast.AST] = next(
            (kw.value for kw in call_node.keywords if kw.arg in ("exponent", "exp", "p")),
            None,
        )
        if exp_node is None:
            if (cfname == "pow" or (resolved_cfn or "").endswith(".pow")) and isinstance(cfn, ast.Attribute) and len(call_node.args) == 1:
                exp_node = call_node.args[0]
            elif len(call_node.args) >= 2:
                exp_node = call_node.args[1]
        return _is_const_two(exp_node)

    def _is_square_call(call_node: ast.Call, alias_map: Dict[str, str]) -> bool:
        cfn = call_node.func
        cfname = cfn.id if isinstance(cfn, ast.Name) else (cfn.attr if isinstance(cfn, ast.Attribute) else "")
        if cfname == "square":
            return True
        resolved_cfn = _resolve_expr_chain(cfn, alias_map)
        return resolved_cfn is not None and resolved_cfn.split(".")[-1] == "square"

    def _is_neg_call(call_node: ast.Call, alias_map: Dict[str, str]) -> bool:
        cfn = call_node.func
        cfname = cfn.id if isinstance(cfn, ast.Name) else (cfn.attr if isinstance(cfn, ast.Attribute) else "")
        if cfname in ("neg", "negative"):
            return True
        resolved_cfn = _resolve_expr_chain(cfn, alias_map)
        return resolved_cfn is not None and resolved_cfn.split(".")[-1] in ("neg", "negative")

    def _resolve_expr_chain(expr: ast.AST, alias_map: Dict[str, str]) -> Optional[str]:
        if isinstance(expr, ast.Name):
            return alias_map.get(expr.id, expr.id)
        if isinstance(expr, ast.Attribute):
            base = _resolve_expr_chain(expr.value, alias_map)
            return f"{base}.{expr.attr}" if base is not None else None
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "getattr":
            obj_arg = expr.args[0] if expr.args else next(
                (kw.value for kw in expr.keywords if kw.arg == "object"), None
            )
            name_arg = expr.args[1] if len(expr.args) >= 2 else next(
                (kw.value for kw in expr.keywords if kw.arg == "name"), None
            )
            if obj_arg is not None and name_arg is not None:
                base = _resolve_expr_chain(obj_arg, alias_map)
                attr_s = _eval_const_str(name_arg)
                if base is not None and attr_s is not None:
                    return f"{base}.{attr_s}"
        return None

    def _is_exact_banned_attr(resolved: Optional[str]) -> bool:
        if not resolved:
            return False
        if resolved in (
            "scipy.stats.norm",
            "scipy.stats.distributions.norm",
            "scipy.stats._continuous_distns.norm",
            "torch.distributions.Normal",
            "torch.distributions.normal.Normal",
            "distributions.Normal",
        ):
            return True
        return resolved.startswith("torch.distributions.") and resolved.endswith(".Normal")

    def _is_banned_scipy_norm_call(resolved: Optional[str]) -> bool:
        if not resolved:
            return False
        return resolved in (
            "scipy.stats.norm",
            "scipy.stats.distributions.norm",
            "scipy.stats._continuous_distns.norm",
        ) or resolved.startswith(("scipy.stats.norm.", "scipy.stats.distributions.norm."))

    hits: List[str] = []
    py_files: List[Path] = []
    for root in scan_roots:
        if root.is_file():
            py_files.append(root)
        elif root.is_dir():
            py_files.extend(sorted(root.rglob("*.py")))
    for p in py_files:
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(p))
        alias_map: Dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname:
                        alias_map[alias.asname] = alias.name
                    else:
                        top = alias.name.split(".")[0]
                        alias_map[top] = top
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for alias in node.names:
                    if alias.name != "*":
                        bound = alias.asname or alias.name
                        alias_map[bound] = f"{mod}.{alias.name}" if mod else alias.name

        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                resolved_attr = _resolve_expr_chain(node, alias_map)
                if _is_exact_banned_attr(resolved_attr):
                    hits.append(f"{p}:{node.lineno} {resolved_attr}")
            elif isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name) and fn.id in forbidden_calls:
                    hits.append(f"{p}:{node.lineno} call {fn.id}")
                elif isinstance(fn, ast.Attribute) and fn.attr in forbidden_calls:
                    hits.append(f"{p}:{node.lineno} attr .{fn.attr}")
                elif isinstance(fn, ast.Name):
                    resolved_fn = _resolve_expr_chain(fn, alias_map)
                    if _is_exact_banned_attr(resolved_fn) or _is_banned_scipy_norm_call(resolved_fn):
                        hits.append(f"{p}:{node.lineno} call {resolved_fn}")
                elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                    if _is_banned_scipy_norm_call(_resolve_expr_chain(fn.value, alias_map)):
                        hits.append(f"{p}:{node.lineno} call {_resolve_expr_chain(fn, alias_map)}")
                if isinstance(fn, ast.Name) and fn.id == "getattr":
                    obj_arg = node.args[0] if node.args else next(
                        (kw.value for kw in node.keywords if kw.arg == "object"), None
                    )
                    name_arg = node.args[1] if len(node.args) >= 2 else next(
                        (kw.value for kw in node.keywords if kw.arg == "name"), None
                    )
                    if name_arg is not None:
                        attr_s = _eval_const_str(name_arg)
                        if attr_s is not None:
                            if attr_s in forbidden_calls or attr_s == "Normal":
                                hits.append(f"{p}:{node.lineno} getattr {attr_s!r}")
                            elif attr_s == "norm" and obj_arg is not None:
                                obj_resolved = _resolve_expr_chain(obj_arg, alias_map)
                                if obj_resolved is not None and _is_exact_banned_attr(f"{obj_resolved}.norm"):
                                    hits.append(f"{p}:{node.lineno} getattr {obj_resolved}.norm")
                fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                resolved_exp = _resolve_expr_chain(fn, alias_map)
                if fname == "exp" or (resolved_exp is not None and resolved_exp.split(".")[-1] == "exp"):
                    arg0 = node.args[0] if node.args else next(
                        (kw.value for kw in node.keywords if kw.arg in ("input", "x")), None
                    )
                    if arg0 is not None:
                        has_neg = any(
                            (isinstance(sub, ast.UnaryOp) and isinstance(sub.op, ast.USub))
                            or (isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Sub))
                            or (isinstance(sub, ast.Call) and _is_neg_call(sub, alias_map))
                            for sub in ast.walk(arg0)
                        )
                        if has_neg and (
                            _has_quadratic_pow_op(arg0)
                            or _has_same_symbol_quadratic(arg0)
                            or any(
                                isinstance(sub, ast.Call)
                                and (_is_square_pow_call(sub, alias_map) or _is_square_call(sub, alias_map))
                                for sub in ast.walk(arg0)
                            )
                        ):
                            hits.append(f"{p}:{node.lineno} exp(-x^2)")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for alias in node.names:
                    if (
                        alias.name in forbidden_calls
                        or alias.name == "Normal"
                        or (mod.startswith("scipy.stats") and alias.name == "norm")
                    ):
                        hits.append(f"{p}:{node.lineno} import {mod}.{alias.name}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in forbidden_calls or _is_exact_banned_attr(alias.name):
                        hits.append(f"{p}:{node.lineno} import {alias.name}")
        for m in re.finditer(r"\bexp\s*\(\s*-\s*[^)]*\*\*\s*2\b", src):
            ln = src[:m.start()].count("\n") + 1
            hits.append(f"{p}:{ln} regex {m.group(0)}")
        for m in re.finditer(r"\bexp\s*\(\s*-\s*\(?\s*([A-Za-z_]\w*)\s*\*\s*\1\b", src):
            ln = src[:m.start()].count("\n") + 1
            hits.append(f"{p}:{ln} regex {m.group(0)}")
    return hits


def _scan_system_one_isolation(pkg_roots: Sequence[Path]) -> List[str]:
    hits: List[str] = []

    def _eval_str_expr(n: ast.AST) -> Optional[str]:
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            return n.value
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            l, r = _eval_str_expr(n.left), _eval_str_expr(n.right)
            if l is not None and r is not None:
                return l + r
        return None

    for root in pkg_roots:
        if not root.is_dir():
            continue
        for pyf in sorted(root.rglob("*.py")):
            tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for al in node.names:
                        if "system_one" in al.name or "system1_engine" in al.name:
                            hits.append(f"{pyf}:{node.lineno} import {al.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.module and ("system_one" in node.module or "system1_engine" in node.module):
                        hits.append(f"{pyf}:{node.lineno} from {node.module}")
                else:
                    s_val = _eval_str_expr(node)
                    if (
                        s_val is not None
                        and not s_val.startswith(("http://", "https://"))
                        and ("/system_one" in s_val or "\\system_one" in s_val or "Projects/system_one" in s_val)
                    ):
                        hits.append(f"{pyf}:{getattr(node, 'lineno', 0)} path {s_val!r}")
    return hits


@pytest.mark.tier1
def test_t1_q10_ast_zero_gaussian_repo_wide() -> None:
    scan_roots = [
        REPO_ROOT / "scar_field",
        REPO_ROOT / "scar_codec",
        REPO_ROOT / "scar_cache",
        REPO_ROOT / "scar_native",
        REPO_ROOT / "mixture_of_scars",
        REPO_ROOT / "scripts",
        Path(__file__).resolve(),
    ]
    hits = _scan_zero_gaussian_ast(scan_roots)
    assert not hits, f"Zero-Gaussian AST violation(s): {hits[:10]}"


@pytest.mark.tier1
def test_t1_q10_protected_directories_untouched() -> None:
    protected_dirs = ("paper_latex",)
    modified_after_start: List[str] = []
    for d in protected_dirs:
        p = REPO_ROOT / d
        if p.exists():
            for f in p.rglob("*"):
                if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc" and f.stat().st_mtime >= SESSION_START_EPOCH:
                    modified_after_start.append(str(f.relative_to(REPO_ROOT)))
    assert not modified_after_start, f"Protected directory files modified after session start: {modified_after_start}"

    sys1_hits = _scan_system_one_isolation(
        [REPO_ROOT / p for p in ("scar_field", "scar_codec", "scar_cache", "scar_native", "mixture_of_scars", "scripts")]
    )
    assert not sys1_hits, f"Forbidden system_one import/path reference(s): {sys1_hits[:10]}"


# ===========================================================================
# TIER 2: Boundary & IEEE-754 Corner Cases (55 Tests: T2-01 .. T2-55)
# ===========================================================================

@pytest.mark.tier2
def test_t2_q1_flush_when_bp_f16_exact_zero() -> None:
    layer = E8SphericalLinear(64, 64, scar_rank=8)
    upd = UnifiedVoronoiVernierE8Updater(layer, vernier_bits=8, fast_scar_rank=8)
    assert upd.bp_f16 is not None
    with torch.no_grad():
        upd.bp_f16.zero_()
    vor_before = upd.vor_u8_or_i8.clone()
    flushed = upd.flush_fast_plasticity_()
    assert flushed is False
    assert torch.equal(upd.vor_u8_or_i8, vor_before)


@pytest.mark.tier2
def test_t2_q1_step_local_zero_tokens_noop() -> None:
    layer = E8SphericalLinear(64, 64, scar_rank=8)
    upd = UnifiedVoronoiVernierE8Updater(layer, vernier_bits=4, fast_scar_rank=0)
    vor_before = upd.vor_u8_or_i8.clone()
    upd.step_local_(torch.empty(0, 64), torch.empty(0, 64), lr=0.02)
    assert torch.equal(upd.vor_u8_or_i8, vor_before)
    assert torch.isfinite(upd.reconstruct_w_u()).all()


@pytest.mark.tier2
def test_t2_q1_step_local_zero_surprise_weights_noop() -> None:
    layer = E8SphericalLinear(64, 64, scar_rank=8)
    upd = UnifiedVoronoiVernierE8Updater(layer, vernier_bits=4, fast_scar_rank=0)
    vor_before = upd.vor_u8_or_i8.clone()
    x = gen_sylvester_hadamard_frame(4, 64, seed=201)
    dy = gen_prime_harmonic_vectors(4, 64, seed=202)
    upd.step_local_(x, dy, lr=0.02, surprise_weights=torch.zeros(4))
    assert torch.equal(upd.vor_u8_or_i8, vor_before)


@pytest.mark.tier2
def test_t2_q1_step_local_extreme_discrepancy_1e20_bounded() -> None:
    layer = E8SphericalLinear(64, 64, scar_rank=8)
    upd = UnifiedVoronoiVernierE8Updater(layer, vernier_bits=4, fast_scar_rank=0)
    x = gen_sylvester_hadamard_frame(4, 64, seed=203)
    dy_huge = 1e20 * gen_prime_harmonic_vectors(4, 64, seed=204)
    upd.step_local_(x, dy_huge, lr=0.02, heal_every=1)
    w_u = upd.reconstruct_w_u()
    assert torch.isfinite(w_u).all()
    norms = torch.linalg.vector_norm(w_u, ord=2, dim=-1)
    assert float((norms - 1.0).abs().max().item()) < 5e-2

    dy_sub = 1e-40 * gen_prime_harmonic_vectors(4, 64, seed=205)
    upd.step_local_(x, dy_sub, lr=0.02, heal_every=1)
    assert torch.isfinite(upd.reconstruct_w_u()).all()


@pytest.mark.tier2
def test_t2_q1_gearshift_invalid_bits_raises_value_error() -> None:
    layer_ok = E8SphericalLinear(64, 64, scar_rank=8)
    upd_ok = UnifiedVoronoiVernierE8Updater(layer_ok, vernier_bits=4, fast_scar_rank=0)
    with pytest.raises(ValueError):
        upd_ok.set_plasticity_gear_(vernier_bits=3, fast_scar_rank=0)

    layer_r0 = E8SphericalLinear(64, 64, scar_rank=0)
    upd_r0 = UnifiedVoronoiVernierE8Updater(layer_r0, vernier_bits=4, fast_scar_rank=0)
    upd_r0.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=0)
    assert upd_r0.vernier_bits == 8
    assert torch.isfinite(layer_r0(gen_sylvester_hadamard_frame(2, 64, seed=206))).all()


@pytest.mark.tier2
def test_t2_q2_mmap_crc32_corruption_rejected(tmp_path: Path) -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1)
    eng = ScarFieldEngine(cfg)
    p = tmp_path / "corrupt.sfield.scar"
    eng.save_packed_scar_container(p)
    raw = bytearray(p.read_bytes())
    raw[-17] ^= 0x5A
    p.write_bytes(bytes(raw))
    with pytest.raises((ValueError, RuntimeError, OSError), match=r"(?i)crc|corrupt"):
        eng_bad, ct = ScarFieldEngine.load_packed_scar_mmap(p, verify_crc=True)
        ct.close()


@pytest.mark.tier2
def test_t2_q2_geodesic_expansion_shrink_raises_value_error() -> None:
    cfg_big = make_compact_v11_2_config(d_form=128, d_world=128, d_bus=128, d_key=128, num_macro_cycles=2)
    cfg_small = make_compact_v11_2_config(d_form=64, d_world=64, d_bus=64, d_key=64, num_macro_cycles=1)
    eng_big = ScarFieldEngine(cfg_big)
    with pytest.raises(ValueError):
        expand_scarfield_geodesic_isometry(eng_big, cfg_small)


@pytest.mark.tier2
def test_t2_q2_e8_layer_weight_sphere_none_scar_rank_zero() -> None:
    layer = E8SphericalLinear(64, 64, scar_rank=0)
    layer.freeze_to_packed()
    assert layer.weight_sphere is None and layer.a_scar is None and layer.b_scar is None
    layer.heal_residual_scars_svd()
    x = gen_sylvester_hadamard_frame(4, 64, seed=211)
    with torch.no_grad():
        y = layer(x)
    assert y.shape == (4, 64) and torch.isfinite(y).all()


@pytest.mark.tier2
def test_t2_q2_expansion_from_all_vacuum_0x00_rows() -> None:
    cfg1 = make_compact_v11_2_config(d_form=64, d_world=64, d_bus=64, d_key=64, num_macro_cycles=1)
    cfg2 = make_compact_v11_2_config(d_form=128, d_world=128, d_bus=128, d_key=128, num_macro_cycles=2)
    src = ScarFieldEngine(cfg1)
    # Force half the rows in flow.gen_form.base_e8 to exact 0x00 physical vacuum
    uv = src.flow.gen_form.base_e8
    pk = uv.freeze_to_packed()
    c = pk.resolved_tensors(torch.device("cpu"))[0].clone()
    c[: c.shape[0] // 2, :] = 0
    pk_vac = PackedE8TernaryMatrix(
        out_features=pk.out_features,
        in_features=pk.in_features,
        scar_rank=pk.scar_rank,
        codes_u8=c,
        a_tern_packed=pk.a_tern_packed,
        b_tern_packed=pk.b_tern_packed,
        tau_base=pk.tau_base,
        gamma_scar=pk.gamma_scar,
    )
    uv.load_frozen_packed(pk_vac)
    dst = expand_scarfield_geodesic_isometry(src, cfg2, seed=2026091)
    dst_pk = dst.flow.gen_form.base_e8.to_packed()
    cd = dst_pk.resolved_tensors(torch.device("cpu"))[0]
    vac_slice = cd[: c.shape[0] // 2, : c.shape[1]]
    assert int((vac_slice != 0).sum().item()) == 0, "Vacuum 0x00 rows inflated into non-zero E8/H8 codes on expansion"


@pytest.mark.tier2
def test_t2_q2_mmap_double_close_and_context_safety(tmp_path: Path) -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1)
    eng = ScarFieldEngine(cfg)
    p = tmp_path / "double_close.sfield.scar"
    eng.save_packed_scar_container(p)
    mm, ct = ScarFieldEngine.load_packed_scar_mmap(p, verify_crc=True)
    try:
        assert mm is not None
    finally:
        ct.close()
        ct.close()


@pytest.mark.tier2
def test_t2_q3_decide_d64_exact_boundary_kappa() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1, vacuum_kappa=0.18)
    eng = ScarFieldEngine(cfg)
    eff_kappa = eng.head.eff_vac_kappa()
    ww = project_rows_to_unit_sphere(eng.head.out_world_anchors.detach())
    # Same-MUB-block pair (66, 65) has <a_tgt, a_neg> ~ 0 and 0.125 Welch coherence elsewhere,
    # guaranteeing max_v <hw, ww[v]> == target_c for all target_c > 0.177.
    a_tgt = ww[66].clone()
    a_neg = ww[65].clone()
    a_neg_orth = project_rows_to_unit_sphere((a_neg - torch.dot(a_neg, a_tgt) * a_tgt).unsqueeze(0)).squeeze(0)

    def _vec_with_cos(target_c: float) -> torch.Tensor:
        return project_rows_to_unit_sphere(
            (target_c * a_tgt - math.sqrt(max(0.0, 1.0 - target_c * target_c)) * a_neg_orth).unsqueeze(0)
        ).squeeze(0)

    hf = eng.head.out_form_anchors[66].detach().clone()
    hw_lo = _vec_with_cos(eff_kappa - 0.02)
    cos_lo_all = float(torch.matmul(ww, hw_lo).max().item())
    assert cos_lo_all < eff_kappa, f"Expected max world cos < eff_vac_kappa ({eff_kappa}), got {cos_lo_all}"
    dec_lo = eng.head.decide(hf, hw_lo, require_world_support=True)
    assert dec_lo.is_vacuum_abstain is True and dec_lo.action_byte == 0

    hw_hi = _vec_with_cos(eff_kappa + 0.02)
    cos_hi_all = float(torch.matmul(ww, hw_hi).max().item())
    assert cos_hi_all >= eff_kappa, f"Expected max world cos >= eff_vac_kappa ({eff_kappa}), got {cos_hi_all}"
    dec_hi = eng.head.decide(hf, hw_hi, require_world_support=True)
    assert dec_hi.is_vacuum_abstain is False


@pytest.mark.tier2
def test_t2_q3_decide_exact_zero_h_form_h_world_abstains() -> None:
    head = SphericalCapSimplexHead(64, 64, d_bus=64, vacuum_kappa=0.18)
    z = torch.zeros(64, dtype=torch.float32)
    dec = head.decide(z, z, bus_ctx_1d=z, require_world_support=True)
    assert dec.is_vacuum_abstain is True and dec.action_byte == 0


@pytest.mark.tier2
def test_t2_q3_tsallis15_extreme_logits_1e20_and_neg_1e20() -> None:
    scores = torch.full((2, 256), -1e20, dtype=torch.float32)
    scores[0, 0] = 1e20
    scores[1, 10] = 0.0
    scores[1, 11] = -0.0
    probs, tau = tsallis15_spherical_cap_probs(scores)
    assert torch.isfinite(probs).all() and torch.isfinite(tau).all()
    assert float((probs.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5
    assert float(probs[0, 0].item()) > 0.99


@pytest.mark.tier2
def test_t2_q3_tsallis15_all_equal_scores_uniform_1_over_256() -> None:
    s_zero = torch.zeros((2, 256), dtype=torch.float32)
    s_neg0 = torch.full((2, 256), -0.0, dtype=torch.float32)
    for sc in (s_zero, s_neg0):
        probs, _ = tsallis15_spherical_cap_probs(sc)
        assert float((probs - (1.0 / 256.0)).abs().max().item()) < 1e-6


@pytest.mark.tier2
def test_t2_q3_loss_vac_zero_when_ooc_mask_all_zeros() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1)
    eng = ScarFieldEngine(cfg)
    trainer = eng.create_harmonic_native_trainer()
    ids = gen_deterministic_byte_batches(2, 16, mode="chat", seed=215)
    m = trainer.step_batch_(ids, out_of_cone_mask=torch.zeros((2, 16), dtype=torch.float32))
    assert m["loss_vacuum"] == 0.0 and math.isfinite(m["loss"])


@pytest.mark.tier2
def test_t2_q4_sandbox_blocks_format_map_and_fstring_dunder() -> None:
    cand_fmt = "def f(xs):\n    return '{0.__class__.__subclasses__}'.format_map({0: []})\n"
    cand_fstr = "def f(xs):\n    return f'{xs.__class__}'\n"
    prop = "assert isinstance(f([1]), str) or True\n"
    assert run_sandboxed_python_function_check(cand_fmt, prop, "f") is False
    assert run_sandboxed_python_function_check(cand_fstr, prop, "f") is False


@pytest.mark.tier2
def test_t2_q4_sandbox_blocks_syntax_error_and_missing_fn() -> None:
    assert run_sandboxed_python_function_check("", "assert True", "f") is False
    assert run_sandboxed_python_function_check("def f(:", "assert True", "f") is False
    assert run_sandboxed_python_function_check("def g(x): return x", "assert g(1) == 1", "f") is False


@pytest.mark.tier2
def test_t2_q4_sandbox_blocks_timeout_infinite_loop() -> None:
    cand = "def f(xs):\n    while True:\n        pass\n"
    prop = "assert f([1]) == 1\n"
    t0 = time.monotonic()
    ok = run_sandboxed_python_function_check(cand, prop, "f", timeout_s=0.3)
    elapsed = time.monotonic() - t0
    assert ok is False
    assert elapsed < 3.0, f"Timeout sandbox took too long: {elapsed:.2f}s"


@pytest.mark.tier2
def test_t2_q4_gate2_3_source_12_char_minimal_splice() -> None:
    a = "qzv_alpha_123456_padA"
    b = "kmp_bravo_987654_padB"
    c = "wxt_charlie_4567_padC"
    reply = a[:12] + " " + b[:12] + " " + c[:12]
    rep = detect_memorization_and_stitching(reply, [a, b, c])
    assert rep.is_multi_source_splice is True or rep.distinct_training_sources_matched >= 3


@pytest.mark.tier2
def test_t2_q4_gate2_empty_and_whitespace_only_inputs() -> None:
    for r in ("", "   \n\t  "):
        rep = detect_memorization_and_stitching(r, [])
        assert rep.max_single_source_10gram_overlap == 0.0
        assert rep.longest_verbatim_substr_chars == 0
        assert rep.distinct_training_sources_matched == 0
        assert rep.is_memorized_copy is False
        assert rep.is_multi_source_splice is False


@pytest.mark.tier2
def test_t2_q5_mos_specialist_rank_not_div4_raises() -> None:
    with pytest.raises(ValueError):
        MoSSymplecticDomainSpecialist("bad_rank", 64, 64, 64, scar_rank=3)


@pytest.mark.tier2
def test_t2_q5_mos_bank_all_outside_horizon_exact_zero_delta() -> None:
    bank = MoSGeodesicDomainBank(64, 64, 64, top_k=1)
    frame = gen_sylvester_hadamard_frame(4, 64, seed=222)
    sp = bank.register_specialist("ortho", scar_rank=8, horizon_kappa=0.90, init_pole=frame[0])
    with torch.no_grad():
        sp.gamma_form.fill_(1.0)
        sp.gamma_world.fill_(1.0)
    hf = frame[1:3]
    hw = frame[2:4]  # orthogonal to frame[0] -> cos == 0.0 << 0.90
    bc = frame[1:3]
    hf_out, hw_out = bank(hf, hw, bc)
    assert float((hf_out - hf).abs().max().item()) == 0.0
    assert float((hw_out - hw).abs().max().item()) == 0.0


@pytest.mark.tier2
def test_t2_q5_mos_bank_unmount_and_empty_forward_identity() -> None:
    bank = _make_active_mos_bank(64, seed=223)
    assert bank.unmount_specialist("code") is True
    assert bank.unmount_specialist("math") is True
    assert bank.unmount_specialist("missing") is False
    hf = gen_sylvester_hadamard_frame(2, 64, seed=224)
    hw = gen_sylvester_hadamard_frame(2, 64, seed=225)
    bc = gen_sylvester_hadamard_frame(2, 64, seed=226)
    hf_o, hw_o = bank(hf, hw, bc)
    assert float((hf_o - hf).abs().max().item()) == 0.0
    assert float((hw_o - hw).abs().max().item()) == 0.0
    if hasattr(bank, "invert_bank"):
        hf_r, hw_r = bank.invert_bank(hf_o, hw_o, bc)
        assert float((hf_r - hf).abs().max().item()) == 0.0
        assert float((hw_r - hw).abs().max().item()) == 0.0


@pytest.mark.tier2
def test_t2_q5_uscar_gdpr_0x00_wipe_zeroes_resonance() -> None:
    store = UniversalScarCartridgeStore(64, 64)
    qw = gen_sylvester_hadamard_frame(4, 64, seed=227)
    tb = gen_sylvester_hadamard_frame(4, 64, seed=228) * 0.6
    cart = store.mint_zero_sgd_rrr("c1", "doc_secret", qw, tb, rank=4, horizon_kappa=0.45)
    out_pre, res_pre = store.query(cart.pole_world.unsqueeze(0))
    assert float(res_pre.max().item()) > 0.5 and float(out_pre.abs().max().item()) > 1e-4

    wiped = store.wipe_document_0x00("doc_secret")
    assert wiped == 1
    out_post, res_post = store.query(cart.pole_world.unsqueeze(0))
    assert float(out_post.abs().max().item()) == 0.0
    assert float(res_post.abs().max().item()) == 0.0


@pytest.mark.tier2
def test_t2_q5_step_batch_seq_len_1_and_2_boundary() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1)
    eng = ScarFieldEngine(cfg)
    trainer = eng.create_harmonic_native_trainer()
    m1 = trainer.step_batch_(torch.tensor([[65]], dtype=torch.long))
    assert isinstance(m1, dict)
    m2 = trainer.step_batch_(torch.tensor([[65, 66], [67, 68]], dtype=torch.long))
    assert all(math.isfinite(float(v)) for v in m2.values())


@pytest.mark.tier2
def test_t2_q6_wgsl_c1_cap_scalar_matches_pytorch_boundary() -> None:
    # Verify exact PyTorch boundary math at cos <= kappa, cos == 1.0, and kappa in {-0.20, 0.92}
    for kap_val in (-0.20, 0.28, 0.92):
        kap = torch.tensor(kap_val)
        assert float(c1_spherical_cap_resonance(torch.tensor(kap_val), kap).item()) == 0.0
        assert float(c1_spherical_cap_resonance(torch.tensor(kap_val - 0.1), kap).item()) == 0.0
        c1 = float(c1_spherical_cap_resonance(torch.tensor(1.0), kap).item())
        assert 0.0 < c1 <= 1.0


@pytest.mark.tier2
def test_t2_q6_wgsl_sliding_ring_r_len_zero_returns_zero() -> None:
    q = gen_sylvester_hadamard_frame(4, 64, seed=230).unsqueeze(0)
    k_prev = torch.zeros(1, 0, 64)
    v_prev = torch.zeros(1, 0, 64)
    val_prev = torch.zeros(1, 0, dtype=torch.bool)
    out, _, _, _ = sliding_ring_spherical_cap_read(q, k_prev, v_prev, val_prev, q, q, ring_len=0, kap=torch.tensor(0.2))
    assert float(out.abs().max().item()) == 0.0


@pytest.mark.tier2
def test_t2_q7_project_unit_sphere_flt_max_and_neg_flt_max() -> None:
    flt_max = float(np.finfo(np.float32).max)
    w = torch.full((4, 64), flt_max, dtype=torch.float32)
    w[1] = -flt_max
    w[2, ::2] = -flt_max
    out = project_rows_to_unit_sphere(w)
    assert torch.isfinite(out).all(), f"NaN/Inf on ±FLT_MAX: {out}"
    norms = torch.linalg.vector_norm(out, ord=2, dim=-1)
    assert float((norms - 1.0).abs().max().item()) < 1e-4


@pytest.mark.tier2
def test_t2_q7_project_unit_sphere_subnormal_1e_40_and_signed_zero() -> None:
    w_sub = 1e-40 * gen_sylvester_hadamard_frame(4, 64, seed=232)
    out_sub = project_rows_to_unit_sphere(w_sub)
    assert torch.isfinite(out_sub).all()
    assert float((torch.linalg.vector_norm(out_sub, ord=2, dim=-1) - 1.0).abs().max().item()) < 1e-4

    w_z = torch.zeros((2, 64), dtype=torch.float32)
    w_z[1] = -0.0
    out_z = project_rows_to_unit_sphere(w_z)
    assert torch.isfinite(out_z).all()
    assert float(out_z.abs().max().item()) == 0.0
    assert compute_lossless_pow2_scale(0.0) == 1.0


@pytest.mark.tier2
def test_t2_q7_project_unit_sphere_nan_inf_handling() -> None:
    assert compute_lossless_pow2_scale(float("nan")) == 1.0
    assert compute_lossless_pow2_scale(float("inf")) == 1.0
    assert compute_lossless_pow2_scale(float("-inf")) == 1.0
    sc = compute_lossless_pow2_scale(1e20)
    assert math.isfinite(sc) and sc > 0.0

    clean = gen_sylvester_hadamard_frame(1, 64, seed=233)
    w_mix = clean.repeat(4, 1)
    w_mix[1, 0] = float("nan")
    w_mix[2, 0] = float("inf")
    w_mix[3, 0] = float("-inf")
    gq = gen_prime_harmonic_vectors(4, 64, seed=234)

    out_sp = project_rows_to_unit_sphere(w_mix)
    assert torch.equal(out_sp[:1], project_rows_to_unit_sphere(clean))
    assert torch.isfinite(out_sp[0]).all()
    assert float((torch.linalg.vector_norm(out_sp[0], ord=2) - 1.0).abs().item()) < 1e-5
    assert torch.isnan(out_sp[1:]).any(dim=-1).all()

    out_pb = rational_c1_ternary_riemannian_pullback(gq, w_mix)
    assert torch.equal(out_pb[:1], rational_c1_ternary_riemannian_pullback(gq[:1], clean))
    assert torch.isfinite(out_pb[0]).all()
    assert float((out_pb[0] * clean[0]).sum().abs().item()) <= 1e-5 * float(out_pb[0].norm().item()) + 1e-12
    assert torch.isnan(out_pb[1:]).any(dim=-1).all()


@pytest.mark.tier2
def test_t2_q7_pullback_exact_zero_weight_and_zero_grad() -> None:
    w = torch.zeros((4, 64), dtype=torch.float32)
    gq = torch.zeros((4, 64), dtype=torch.float32)
    pb = rational_c1_ternary_riemannian_pullback(gq, w)
    assert torch.isfinite(pb).all() and float(pb.abs().max().item()) == 0.0


@pytest.mark.tier2
def test_t2_q7_pullback_extreme_1e20_and_subnormal_1e_40() -> None:
    w_unit = gen_sylvester_hadamard_frame(4, 64, seed=235)
    gq = gen_prime_harmonic_vectors(4, 64, seed=236)
    pb1 = rational_c1_ternary_riemannian_pullback(gq, w_unit)
    pb1_64 = pb1.to(torch.float64)
    nrm1_64 = pb1_64.norm(dim=-1)
    w_u64 = w_unit.to(torch.float64)

    # In-range float32 extremes (1e20 and 1e-35 where true ||pb|| < FLT_MAX): exact degree -1 homogeneity
    for scale in (1e20, 1e-35):
        pb = rational_c1_ternary_riemannian_pullback(gq, w_unit * scale)
        assert torch.isfinite(pb).all(), f"Non-finite pullback at scale={scale}"
        pb64 = pb.to(torch.float64)
        nrm64 = pb64.norm(dim=-1)
        assert (nrm64 > 0.0).all(), f"Pullback collapsed to 0.0 at scale={scale}"
        cos64 = (pb64 * pb1_64).sum(dim=-1) / (nrm64 * nrm1_64).clamp(min=1e-60)
        assert float(cos64.min().item()) > 0.999, f"Pullback direction drifted at scale={scale}: {cos64}"
        ratio = nrm64 / nrm1_64
        expected = 1.0 / float(scale)
        assert (ratio >= 0.95 * expected).all() and (ratio <= 1.05 * expected).all(), (
            f"Broken degree -1 ratio at scale={scale}: {ratio} vs {expected}"
        )
        dots64 = (pb64 * w_u64).sum(dim=-1).abs()
        assert (dots64 <= 1e-4 * nrm64 + 1e-30).all(), f"Orthogonality violated at scale={scale}"

    # Subnormal input (1e-40 < FLT_MIN): true 1e40 * ||pb1|| > FLT_MAX hits +-FLT_MAX saturation
    pb_sub = rational_c1_ternary_riemannian_pullback(gq, w_unit * 1e-40)
    assert torch.isfinite(pb_sub).all(), "Non-finite pullback at subnormal scale=1e-40"
    assert float(pb_sub.abs().max().item()) > 0.0, "Subnormal pullback collapsed to 0.0"
    pb_sub64 = pb_sub.to(torch.float64)
    nrm_sub64 = pb_sub64.norm(dim=-1)
    cos_sub64 = (pb_sub64 * pb1_64).sum(dim=-1) / (nrm_sub64 * nrm1_64).clamp(min=1e-60)
    assert (cos_sub64 > 0.5).all(), f"Subnormal pullback lost directional alignment: {cos_sub64}"


@pytest.mark.tier2
def test_t2_q8_frontend_empty_and_1_byte_sequences() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1)
    eng = ScarFieldEngine(cfg)
    for b in (SCARFIELD_USER_BYTE, SCARFIELD_ASSISTANT_BYTE, 0x00, 65):
        ids = torch.tensor([[b]], dtype=torch.long)
        with torch.no_grad():
            hf, hw, surp = eng.frontend(ids)
            out = eng.forward_sequence(ids)
        assert torch.isfinite(hf).all() and torch.isfinite(hw).all() and torch.isfinite(out["scores"]).all()
        assert float((torch.linalg.vector_norm(hf, ord=2, dim=-1) - 1.0).abs().max().item()) < 1e-5
        assert float(surp[0, 0].item()) >= 0.99


@pytest.mark.tier2
def test_t2_q8_control_bytes_0x02_0x03_0x04_reset_and_salience() -> None:
    fe = ByteShockFrontEnd(64, 64, shock_closure_decay=0.80, enable_repeat_phase=True, morpheme_span_mix=0.65)
    seq = torch.tensor([[ord("a"), ord("a"), SCARFIELD_USER_BYTE, SCARFIELD_ASSISTANT_BYTE, SCARFIELD_EOT_BYTE]], dtype=torch.long)
    _, _, surp = fe(seq)
    # Control bytes <= 4 carry high salience (>= 0.82)
    assert float(surp[0, 2].item()) >= 0.82
    assert float(surp[0, 3].item()) >= 0.82
    assert float(surp[0, 4].item()) >= 0.82


@pytest.mark.tier2
def test_t2_q8_bus_seq_len_1_vs_step_pulse_parity() -> None:
    bus = ChannelSelectiveKalmanScarBus(64, 64, d_bus=64, d_key=64, num_subspaces=8, ring_len=8, repulsive_len=4)
    hf = gen_sylvester_hadamard_frame(1, 64, seed=238).unsqueeze(0)
    hw = gen_prime_harmonic_vectors(1, 64, seed=239).unsqueeze(0)
    surp = torch.tensor([[0.75]], dtype=torch.float32)
    with torch.no_grad():
        hf_s, bc_s, _, _ = bus.forward_sequence(hf, hw, surp)
        st = bus.init_state(1)
        hf_p, bc_p, _, _ = bus.step_pulse(hf[:, 0], hw[:, 0], surp[:, 0], st, mutate_state=True)
    assert float((bc_s[:, 0] - bc_p).abs().max().item()) < 1e-6
    assert float((hf_s[:, 0] - hf_p).abs().max().item()) < 1e-6


@pytest.mark.tier2
def test_t2_q8_biorth_sync_stride_1_boundary() -> None:
    bus = ChannelSelectiveKalmanScarBus(
        64, 64, d_bus=64, d_key=64, num_subspaces=8, ring_len=8,
        repulsive_len=4, biorth_slots=16, biorth_buckets=4, biorth_sync_stride=1, wy_chunk_size=16,
    )
    hf = gen_sylvester_hadamard_frame(10, 64, seed=240).unsqueeze(0)
    hw = gen_prime_harmonic_vectors(10, 64, seed=241).unsqueeze(0)
    surp = torch.full((1, 10), 0.8)
    with torch.no_grad():
        _, bc_seq, _, _ = bus.forward_sequence(hf, hw, surp, chunk_size=16)
        st = bus.init_state(1)
        bcs = [bus.step_pulse(hf[:, t], hw[:, t], surp[:, t], st, mutate_state=True)[1] for t in range(10)]
        bc_step = torch.stack(bcs, dim=1)
    assert _cosine_sim(bc_seq, bc_step) >= 0.9999


@pytest.mark.tier2
def test_t2_q8_multihop_t_greater_than_wy_chunk_size_boundary() -> None:
    bus = ChannelSelectiveKalmanScarBus(
        64, 64, d_bus=64, d_key=64, num_subspaces=8, ring_len=8,
        repulsive_len=4, biorth_slots=16, biorth_buckets=4, biorth_sync_stride=8, wy_chunk_size=16,
    )
    for t_len in (15, 16, 17):
        hf = gen_sylvester_hadamard_frame(t_len, 64, seed=242 + t_len).unsqueeze(0)
        hw = gen_prime_harmonic_vectors(t_len, 64, seed=243 + t_len).unsqueeze(0)
        surp = torch.linspace(0.2, 0.9, t_len).unsqueeze(0)
        with torch.no_grad():
            _, bc_seq, _, _ = bus.forward_sequence(hf, hw, surp, chunk_size=16)
            st = bus.init_state(1)
            bc_step = torch.stack(
                [bus.step_pulse(hf[:, t], hw[:, t], surp[:, t], st, mutate_state=True)[1] for t in range(t_len)],
                dim=1,
            )
        assert float((bc_seq - bc_step).abs().max().item()) < 1e-4, f"Chunk boundary mismatch at T={t_len}"


@pytest.mark.tier2
def test_t2_q9_scache_single_byte_repeated_4096_zeros() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=2)
    eng = ScarFieldEngine(cfg)
    with torch.no_grad():
        st64 = eng.forward_sequence(torch.zeros((1, 64), dtype=torch.long))["state"]
        out4096 = eng.forward_sequence(torch.zeros((1, 4096), dtype=torch.long))
    assert torch.isfinite(out4096["scores"]).all()
    assert out4096["state"].total_state_bytes == st64.total_state_bytes


@pytest.mark.tier2
def test_t2_q9_batched_super_engine_num_replicas_1_edge() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=2, enable_multihop_buses=True, enable_reversible_harmonic_mixer=True)
    eng = ScarFieldEngine(cfg)
    sup = BatchedScarFieldSuperEngine(eng, num_replicas=1)
    ids = gen_deterministic_byte_batches(2, 16, mode="chat", seed=245)
    with torch.no_grad():
        out_b = sup.forward_sequence_batched(ids.unsqueeze(0))
        out_s = eng.forward_sequence(ids)
    assert float((out_b["scores"][0] - out_s["scores"]).abs().max().item()) < 5e-4


@pytest.mark.tier2
def test_t2_q9_batched_super_engine_stateful_continuation_boundary() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=2, enable_multihop_buses=True, enable_reversible_harmonic_mixer=True)
    eng = ScarFieldEngine(cfg)
    sup = BatchedScarFieldSuperEngine(eng, num_replicas=2)
    ids = gen_deterministic_byte_batches(2, 32, mode="mixed", seed=246).unsqueeze(0).expand(2, -1, -1).contiguous()
    with torch.no_grad():
        out_full = sup.forward_sequence_batched(ids)
        out_1 = sup.forward_sequence_batched(ids[:, :, :16])
        out_2 = sup.forward_sequence_batched(ids[:, :, 16:], states=out_1["states"])
        cat_scores = torch.cat((out_1["scores"], out_2["scores"]), dim=2)
    assert _cosine_sim(out_full["scores"], cat_scores) >= 0.999


@pytest.mark.tier2
def test_t2_q9_batched_super_engine_seq_len_1_edge() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=2, enable_multihop_buses=True, enable_reversible_harmonic_mixer=True)
    eng = ScarFieldEngine(cfg)
    sup = BatchedScarFieldSuperEngine(eng, num_replicas=2)
    ids_1 = torch.full((2, 2, 1), 65, dtype=torch.long)
    with torch.no_grad():
        out = sup.forward_sequence_batched(ids_1)
    assert out["scores"].shape == (2, 2, 1, 256)
    assert torch.isfinite(out["scores"]).all()


@pytest.mark.tier2
def test_t2_q9_set_capacity_gear_preserves_state_bytes() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=2)
    eng = ScarFieldEngine(cfg)
    sizes = []
    for preset in ("eco", "balanced", "frontier"):
        eng.set_capacity_gear(preset)
        sizes.append(eng.init_state(1).total_state_bytes)
    assert len(set(sizes)) == 1, f"Gear switching altered total_state_bytes: {sizes}"


@pytest.mark.tier2
def test_t2_q10_coalesce_empty_and_1byte_stream() -> None:
    fe = ByteShockFrontEnd(64, 64, shock_closure_decay=0.8)
    assert fe.coalesce_byte_stream(torch.empty(0, dtype=torch.long)) == []
    sp1 = fe.coalesce_byte_stream(torch.tensor([65], dtype=torch.long))
    assert len(sp1) == 1 and sp1[0][0] == 0 and sp1[0][1] == 1


@pytest.mark.tier2
def test_t2_q10_behrens_scharf_collinear_vs_orthogonal_jammer() -> None:
    frame = gen_sylvester_hadamard_frame(4, 64, seed=250).T
    empty_j = torch.zeros((64, 0), dtype=torch.float32)
    ob_empty = BiorthogonalObliqueProjector(empty_j, frame[:, :2])
    sig = frame[:, 0] + 0.5 * frame[:, 2]
    assert float((ob_empty.project_clean(sig) - sig).abs().max().item()) == 0.0

    # Collinear jammer == signal prior -> valid_j empty -> graceful identity
    ob_col = BiorthogonalObliqueProjector(frame[:, :2], frame[:, :2])
    out_col = ob_col.project_clean(sig)
    assert torch.isfinite(out_col).all() and float((out_col - sig).abs().max().item()) == 0.0


@pytest.mark.tier2
def test_t2_q10_c99_e8_encoder_zero_vector_maps_to_vacuum_0x00() -> None:
    clib = get_compiled_c_lib()
    assert clib is not None
    lut_np = build_canonical_e8_lut256_np().astype(np.float32)
    for val in (0.0, -0.0):
        x_np = np.full((16, 8), val, dtype=np.float32)
        codes = np.empty((16,), dtype=np.uint8)
        deq = np.empty((16, 8), dtype=np.float32)
        clib.scar_conway_sloane_e8_encode_f32(
            x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int64(16),
            lut_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            deq.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        assert (codes == 0).all(), f"Expected 0x00 vacuum for {val}, got {codes}"


@pytest.mark.tier2
def test_t2_q10_c99_e8_encoder_exact_240_roots_roundtrip() -> None:
    clib = get_compiled_c_lib()
    assert clib is not None
    lut_np = build_canonical_e8_lut256_np().astype(np.float32)
    codes = np.empty((256,), dtype=np.uint8)
    deq = np.empty((256, 8), dtype=np.float32)
    clib.scar_conway_sloane_e8_encode_f32(
        lut_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int64(256),
        lut_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        deq.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    expected = np.arange(256, dtype=np.uint8)
    mismatches = int((codes != expected).sum())
    assert mismatches == 0, f"C99 E8 encoder had {mismatches}/256 exact LUT256 roundtrip mismatches"


@pytest.mark.tier2
def test_t2_q10_d64_exact_dimension_boundary_all_modules() -> None:
    hf = gen_sylvester_hadamard_frame(2, 64, seed=255).unsqueeze(0)
    hw = gen_prime_harmonic_vectors(2, 64, seed=256).unsqueeze(0)
    bc = gen_golden_spiral_sphere(2, 64, seed=257).unsqueeze(0)
    ids = torch.tensor([[65, 66]], dtype=torch.long)

    fe = ByteShockFrontEnd(64, 64)
    bus = ChannelSelectiveKalmanScarBus(64, 64, d_bus=64, d_key=64)
    flow = ReversibleSymplecticCayleyFlow(64, 64, 64)
    mixer = ReversibleBlockCayleyHarmonicMixer(64, 64, 64)
    bank = _make_active_mos_bank(64, seed=258)
    head = SphericalCapSimplexHead(64, 64, d_bus=64)

    with torch.no_grad():
        f_out, w_out, s_out = fe(ids)
        f_b, b_c, _, _ = bus.forward_sequence(f_out, w_out, s_out)
        f_fl, w_fl = flow(f_b, w_out, b_c, num_steps=2)
        f_mx, w_mx = mixer(f_fl, w_fl, b_c)
        f_ms, w_ms = bank(f_mx, w_mx, b_c)
        sc, _ = head.forward_scores(f_ms, w_ms, bus_ctx=b_c)
    assert sc.shape == (1, 2, 256) and torch.isfinite(sc).all()
    assert torch.isfinite(hf).all() and torch.isfinite(hw).all() and torch.isfinite(bc).all()


@pytest.mark.tier2
def test_t2_q10_non_multiple_64_raises_cleanly() -> None:
    signs = rademacher_signs_det(64)
    with pytest.raises(ValueError):
        fwht64_rademacher(torch.ones(2, 60), signs[:60])
    with pytest.raises(ValueError):
        ReversibleBlockCayleyHarmonicMixer(d_form=60, d_world=64, d_bus=64)


@pytest.mark.tier2
def test_t2_q10_sinkhorn_rebasin_1x1_and_identity_matrix() -> None:
    one = torch.tensor([[3.0]], dtype=torch.float32)
    assert project_sinkhorn_bijection(one).tolist() == [0]

    eye2 = torch.eye(2, dtype=torch.float32) * 10.0
    b2 = torch.exp(sinkhorn_knopp_log_bistochastic(eye2))
    assert float((b2.sum(dim=-1) - 1.0).abs().max().item()) < 1e-4
    assert float((b2 - torch.eye(2)).abs().max().item()) < 1e-3

    eye8 = torch.eye(8, dtype=torch.float32) * 10.0
    p8 = project_sinkhorn_bijection(eye8)
    assert p8.tolist() == list(range(8))


@pytest.mark.tier2
def test_t2_q10_cayley_woodbury_step_dt_zero_and_neg_dt() -> None:
    x = gen_sylvester_hadamard_frame(4, 64, seed=260)
    u = gen_prime_harmonic_vectors(4, 64, seed=261).unsqueeze(-1).expand(4, 64, 4).contiguous()
    v = gen_golden_spiral_sphere(4, 64, seed=262).unsqueeze(-1).expand(4, 64, 4).contiguous()
    y0 = cayley_woodbury_step(x, u, v, dt=0.0)
    assert float((y0 - x).abs().max().item()) == 0.0
    y_fwd = cayley_woodbury_step(x, u, v, dt=0.75)
    y_inv = cayley_woodbury_step(y_fwd, u, v, dt=-0.75)
    assert float((y_inv - x).abs().max().item()) < 1e-6


@pytest.mark.tier2
def test_t2_q10_assert_zero_legacy_modules_rejects_nn_linear() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1)
    eng = ScarFieldEngine(cfg)
    eng.assert_zero_legacy_modules()
    eng.illegal_probe = nn.Linear(64, 64)
    with pytest.raises(AssertionError):
        eng.assert_zero_legacy_modules()


@pytest.mark.tier2
def test_t2_q10_contrastive_p1_single_sample_no_pairs() -> None:
    hw = gen_sylvester_hadamard_frame(4, 64, seed=265).unsqueeze(0)
    hf = gen_prime_harmonic_vectors(4, 64, seed=266).unsqueeze(0)
    meta = ContrastiveP1BatchMeta(
        prompt_span_mask=torch.ones((1, 4), dtype=torch.bool),
        trigger_indices=torch.tensor([3], dtype=torch.long),
        concept_ids=torch.tensor([0], dtype=torch.long),
        lang_ids=torch.tensor([0], dtype=torch.long),
    )
    gw, gf, info = compute_biorthogonal_contrastive_p1_discrepancies(hw, hf, meta)
    assert torch.isfinite(gw).all() and torch.isfinite(gf).all()
    assert float(info.get("p1_loss", 0.0)) == 0.0


# ===========================================================================
# TIER 3: Cross-Feature Pairwise Combinations (12 Tests: T3-01 .. T3-12)
# ===========================================================================

@pytest.mark.tier3
def test_t3_mmap_expand_plasticity_flush_resave_mos_inv_abstain(tmp_path: Path) -> None:
    cfg1 = make_compact_v11_2_config(d_form=64, d_world=64, d_bus=64, d_key=64, num_macro_cycles=1)
    cfg2 = make_compact_v11_2_config(d_form=128, d_world=128, d_bus=128, d_key=128, num_macro_cycles=2)
    eng1 = ScarFieldEngine(cfg1)
    p1 = tmp_path / "t3_base.sfield.scar"
    p2 = tmp_path / "t3_expanded_mos.sfield.scar"
    eng1.save_packed_scar_container(p1)

    ct1 = None
    ct2 = None
    try:
        mm1, ct1 = ScarFieldEngine.load_packed_scar_mmap(p1, verify_crc=True)
        src_pk = mm1.pack_all_e8_matrices()
        eng2 = expand_scarfield_geodesic_isometry(mm1, cfg2, seed=2026091)
        dst_pk = eng2.pack_all_e8_matrices()
        for k, pk_s in src_pk.items():
            if k in dst_pk:
                cs = pk_s.resolved_tensors(torch.device("cpu"))[0]
                cd_full = dst_pk[k].resolved_tensors(torch.device("cpu"))[0]
                if cd_full.shape == cs.shape:
                    spinor = (cs >= 113) & (cs <= 240)
                    assert int(((cd_full >= 241) & spinor).sum().item()) == 0
                elif ".gen_form." in k or ".gen_world." in k:
                    half_s = cs.shape[0] // 2
                    half_d = cd_full.shape[0] // 2
                    for cs_b, cd_b in (
                        (cs[:half_s, :8], cd_full[:half_s, :8]),
                        (cs[half_s:, :8], cd_full[half_d : half_d + half_s, :8]),
                    ):
                        spinor = (cs_b >= 113) & (cs_b <= 240)
                        assert int(((cd_b >= 241) & spinor).sum().item()) == 0
                elif "cycle_mixers." in k:
                    spinor = (cs[:514, :8] >= 113) & (cs[:514, :8] <= 240)
                    assert int(((cd_full[:514, :8] >= 241) & spinor).sum().item()) == 0
                    assert int((cd_full[514:, :8] != 0).sum().item()) == 0

        trainer = eng2.create_harmonic_native_trainer(vernier_bits=8, fast_scar_rank=8)
        ids = gen_deterministic_byte_batches(2, 16, mode="shock", seed=301)
        for _ in range(4):
            trainer.step_batch_(ids)
        trainer.flush_fast_plasticity_()

        bank = _make_active_mos_bank(128, seed=302)
        eng2.mount_mos_domain_bank(bank)
        eng2.save_packed_scar_container(p2)
        ct1.close()
        ct1 = None

        mm2, ct2 = ScarFieldEngine.load_packed_scar_mmap(p2, verify_crc=True)
        with torch.no_grad():
            out = mm2.forward_sequence(ids[:1], adaptive_depth=False)
            hf_rec, hw_rec = mm2.invert_reasoning_cycles(
                out["h_form"],
                out["h_world"],
                out["bus_ctx"],
                cycle_bus_ctxs=out["cycle_bus_ctxs"],
                extra_proper_times=out["extra_proper_times"],
                step_mask=out["step_mask"],
                extra_step_mask=out["extra_step_mask"],
            )
            hf_raw, hw_raw, surp = mm2.frontend(ids[:1])
            hf_p, hw_p = mm2.flow_percept(hf_raw, hw_raw, hf_raw, num_steps=2, step_mask=None)
            v_sym = project_rows_to_unit_sphere(mm2.head.out_bus_anchors)[ids[:1].long().clamp(0, cfg2.vocab_size - 1)]
            st0 = mm2.init_state(1)
            hf_b, _, _, _ = mm2.bus.forward_sequence(
                hf_p, hw_p, surp, state=st0, chunk_size=cfg2.wy_chunk_size, v_shock_hint=v_sym, byte_ids=ids[:1]
            )
        inv_err = max(float((hf_rec - hf_b).abs().max().item()), float((hw_rec - hw_p).abs().max().item()))
        assert inv_err < 2e-5, f"T3-01 invert_reasoning_cycles error {inv_err:.6e} >= 2e-5"

        dec = mm2.head.decide(
            gen_sylvester_hadamard_frame(1, 128, seed=303).squeeze(0),
            torch.zeros(128),
            bus_ctx_1d=mm2.head.out_bus_anchors[65],
            require_world_support=True,
        )
        assert dec.is_vacuum_abstain is True and dec.action_byte == 0
    finally:
        if ct1 is not None:
            ct1.close()
        if ct2 is not None:
            ct2.close()


@pytest.mark.tier3
def test_t3_f2_coalesce_tricompass_goldenslice_behrens_s1_s2() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1, uncertainty_margin_thresh=0.25)
    eng = ScarFieldEngine(cfg)
    raw_seq = torch.tensor([2] + [97] * 12 + [57, 52, 55, 50] + [97] * 7, dtype=torch.long)

    # Calibrate frontend on predictable `'a'` run so untrained s_t=1.0 fixture does not mask real F2 behavior
    tr = eng.create_harmonic_native_trainer()
    for _ in range(15):
        tr.step_batch_(raw_seq.unsqueeze(0))
    spans = eng.frontend.coalesce_byte_stream(raw_seq, coalesce_theta=0.32, max_patch_bytes=6)
    assert 0 < len(spans) < int(raw_seq.numel()), f"Trained F2 coalescence failed: {spans}"

    # Wire GoldenSlice P_perp_lang + Behrens-Scharf directly onto eng.bus & verify Tri-Compass seq/step parity
    u_frame = gen_sylvester_hadamard_frame(4, 64, seed=305).T
    gs = GoldenSliceScarBank(
        hidden_dim=64, num_layers=2, mid_layer_idx=1, num_heads=4, head_dim=16,
        mu_query_mid=torch.zeros(64), u_lang_mid=u_frame[:, :1],
        mu_hidden_mid=torch.zeros(64), u_preserved_mid=u_frame[:, 2:],
        mu_hidden_final=torch.zeros(64), u_preserved_final=u_frame[:, 2:],
    )
    eng.bus.attach_golden_slice_bank(gs)
    eng.bus.calibrate_behrens_scharf_oblique_(
        interference_calib=u_frame[:, 1:2],
        signal_prior_basis=u_frame[:, 2:4],
        subspace_rank=1,
        ridge_lambda=1e-4,
    )
    assert eng.bus.golden_u_lang.shape == (64, 1)
    assert eng.bus._oblique_projector is not None

    with torch.no_grad():
        hf, hw, surp = eng.frontend(raw_seq.unsqueeze(0))
        _, bc_seq, _, st_seq = eng.bus.forward_sequence(
            hf, hw, surp, chunk_size=cfg.wy_chunk_size, byte_ids=raw_seq.unsqueeze(0)
        )
        st_step = eng.bus.init_state(1)
        bcs = [
            eng.bus.step_pulse(
                hf[:, t], hw[:, t], surp[:, t], st_step, mutate_state=True, byte_id_t=int(raw_seq[t].item())
            )[1]
            for t in range(int(raw_seq.numel()))
        ]
        bc_step = torch.stack(bcs, dim=1)
    assert _cosine_sim(bc_seq, bc_step) >= 0.9999
    assert float(st_seq.h_origin.abs().max().item()) > 0.0
    dec = eng.head.decide(hf[0, -1], hw[0, -1], bus_ctx_1d=bc_seq[0, -1], uncertainty_margin_thresh=0.95)
    assert dec.is_uncertain is True


@pytest.mark.tier3
def test_t3_sinkhorn_rebasin_zero_shadow_fleet_c99_e8() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1)
    master = ScarFieldEngine(cfg)
    master.freeze_to_packed_e8()
    for mod in master.modules():
        if isinstance(mod, E8SphericalLinear):
            assert mod.weight_sphere is None

    aff = gen_prime_harmonic_vectors(16, 16, seed=306, scale=2.0, normalize=False)
    bist = sinkhorn_knopp_log_bistochastic(aff, temperature=0.2, iters=10)
    perm = project_sinkhorn_bijection(bist)
    assert len(set(perm.tolist())) == 16

    swarm = SharedCrystalMacroSwarm(master, num_workers=2, enable_sinkhorn_rebasin=True)

    def _sampler(_eng: ScarFieldEngine, step_idx: int) -> MacroBatchSpec:
        return MacroBatchSpec(byte_ids=gen_deterministic_byte_batches(2, 16, mode="chat", seed=step_idx + 10))

    tel = swarm.run_swarm_round([_sampler, _sampler], local_steps=2)
    assert tel.num_swarm_workers == 2
    assert tel.crystal_layers_distilled > 0
    assert isinstance(tel.rebasin_permutations_applied, int)

    clib = get_compiled_c_lib()
    assert clib is not None and hasattr(clib, "scar_conway_sloane_e8_encode_f32")
    lut_np = build_canonical_e8_lut256_np().astype(np.float32)
    layer = master.flow.gen_form.base_e8
    pk = layer.to_packed()
    codes_pt = pk.resolved_tensors(torch.device("cpu"))[0]
    assert codes_pt.numel() > 0
    w_rot_np = (
        layer.lut_e8[codes_pt.long()].reshape(layer.out_features, layer.in_features).cpu().numpy().astype(np.float32)
    )
    n_blk = int(codes_pt.numel())
    codes_c = np.empty((n_blk,), dtype=np.uint8)
    deq_c = np.empty((n_blk, 8), dtype=np.float32)
    clib.scar_conway_sloane_e8_encode_f32(
        w_rot_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int64(n_blk),
        lut_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        codes_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        deq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    assert np.isfinite(deq_c).all()
    assert float((codes_c == codes_pt.reshape(-1).cpu().numpy()).mean()) >= 0.9999


@pytest.mark.tier3
def test_t3_gearshift_continual_v1_nullspace_qkv_wakeup_bpw() -> None:
    cfg1 = make_compact_v11_2_config(num_macro_cycles=1)
    cfg2 = make_compact_v11_2_config(num_macro_cycles=2)
    eng = expand_scarfield_geodesic_isometry(ScarFieldEngine(cfg1), cfg2, seed=2026091)
    trainer = eng.create_harmonic_native_trainer(vernier_bits=8, fast_scar_rank=8)
    ids = gen_deterministic_byte_batches(2, 20, mode="shock", seed=308)
    for _ in range(4):
        trainer.step_batch_(ids)
    bpw_88 = trainer.all_inclusive_physical_bpw()
    trainer.consolidate_continual_domain_(nullspace_eps=0.02)
    trainer.flush_fast_plasticity_()
    trainer.set_plasticity_gear_(4, 0)
    bpw_40 = trainer.all_inclusive_physical_bpw()

    assert eng.extra_flows is not None
    assert float(eng.extra_flows[0].gen_form.base_e8.tau_base.abs().max().item()) > 0.0
    qkv_upd = trainer.e8_updaters[id(eng.bus.qkv_e8)]
    assert isinstance(qkv_upd, UnifiedVoronoiVernierE8Updater)
    assert int((qkv_upd.row_act_ema_f16 <= 0.0).sum().item()) == 0
    assert bpw_88 > bpw_40


@pytest.mark.tier3
def test_t3_sterbenz_2e_pullback_e8_c99_reversible_mixer() -> None:
    w_raw = 1e20 * gen_sylvester_hadamard_frame(4, 64, seed=310)
    w_unit = project_rows_to_unit_sphere(w_raw)
    assert torch.isfinite(w_unit).all()

    mixer = ReversibleBlockCayleyHarmonicMixer(64, 64, 64)
    hf = w_unit[:2].unsqueeze(0)
    hw = project_rows_to_unit_sphere(1e-40 * gen_prime_harmonic_vectors(2, 64, seed=311)).unsqueeze(0)
    bc = gen_golden_spiral_sphere(2, 64, seed=312).unsqueeze(0)
    with torch.no_grad():
        hf_out, hw_out = mixer(hf, hw, bc)
        hf_rec, hw_rec = mixer.invert_mixer(hf_out, hw_out, bc)
    assert float((hf_rec - hf).abs().max().item()) < 1e-6
    assert float((hw_rec - hw).abs().max().item()) < 1e-6

    gq = gen_prime_harmonic_vectors(4, 64, seed=313)
    pb1 = rational_c1_ternary_riemannian_pullback(gq, w_unit)
    pb_tiny = rational_c1_ternary_riemannian_pullback(gq, 1e-7 * w_unit)
    assert _cosine_sim(pb1, pb_tiny) > 0.999

    layer = E8SphericalLinear(64, 64, scar_rank=8)
    pk = layer.to_packed()
    codes, a_p, b_p = pk.resolved_tensors(torch.device("cpu"))
    y_pt = pk.forward(w_unit, layer.lut_e8, layer.signs, use_c_accel=False)
    y_c = torch.from_numpy(
        e8_spherical_ternary_gemm_np(
            w_unit.numpy().astype(np.float32),
            codes.numpy(),
            layer.lut_e8.numpy().astype(np.float32),
            a_p.numpy(),
            b_p.numpy(),
            pk.scar_rank,
            pk.tau_base,
            pk.gamma_scar,
            use_c_accel=True,
        )
    )
    assert float((y_pt - y_c).abs().max().item()) < 1e-4


@pytest.mark.tier3
def test_t3_uscar_gdpr_wipe_and_mos_bank_co_persistence(tmp_path: Path) -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1)
    eng = ScarFieldEngine(cfg)
    eng.mount_mos_domain_bank(_make_active_mos_bank(64, seed=315))
    q1 = gen_sylvester_hadamard_frame(4, 64, seed=316)
    q2 = gen_prime_harmonic_vectors(4, 64, seed=317)
    d1 = gen_sylvester_hadamard_frame(4, 64, seed=318) * 0.5
    d2 = gen_prime_harmonic_vectors(4, 64, seed=319) * 0.5
    c1 = eng.bus.uscar_store.mint_zero_sgd_rrr("c1", "doc1", q1, d1, rank=4, horizon_kappa=0.35)
    c2 = eng.bus.uscar_store.mint_zero_sgd_rrr("c2", "doc2", q2, d2, rank=4, horizon_kappa=0.35)

    p1 = tmp_path / "co_p1.sfield.scar"
    p2 = tmp_path / "co_p2.sfield.scar"
    eng.save_packed_scar_container(p1)

    ct1 = None
    ct2 = None
    try:
        mm1, ct1 = ScarFieldEngine.load_packed_scar_mmap(p1, verify_crc=True)
        mm1.bus.uscar_store.wipe_document_0x00("doc1")
        mm1.save_packed_scar_container(p2)
        ct1.close()
        ct1 = None

        mm2, ct2 = ScarFieldEngine.load_packed_scar_mmap(p2, verify_crc=True)
        o1, r1 = mm2.bus.uscar_store.query(c1.pole_world.unsqueeze(0))
        o2, r2 = mm2.bus.uscar_store.query(c2.pole_world.unsqueeze(0))
        assert float(o1.abs().max().item()) == 0.0 and float(r1.abs().max().item()) == 0.0
        assert float(r2.max().item()) > 0.3 and float(o2.abs().max().item()) > 1e-4
        assert mm2.mos_domain_bank is not None and len(mm2.mos_domain_bank.specialists) == 2
    finally:
        if ct1 is not None:
            ct1.close()
        if ct2 is not None:
            ct2.close()


@pytest.mark.tier3
def test_t3_batched_super_engine_scouts_and_tricompass_parity() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=2, enable_multihop_buses=True, enable_reversible_harmonic_mixer=True)
    eng = ScarFieldEngine(cfg)
    scouts = System1CorpusScoutFleet(oversample_factor=2, anchor_fraction=0.25)
    cand = gen_deterministic_byte_batches(8, 20, mode="mixed", seed=320)
    sel_bytes, _, tel = scouts.select_frontier_batch(eng, cand, batch_size=2)
    assert sel_bytes.shape == (2, 20) and tel.candidates_scanned == 8

    sup = BatchedScarFieldSuperEngine(eng, num_replicas=2)
    assert not getattr(sup, "_use_direct_multihop", False)
    with torch.no_grad():
        out_b = sup.forward_sequence_batched(sel_bytes.unsqueeze(0).expand(2, -1, -1).contiguous())
        out_s = eng.forward_sequence(sel_bytes)
    assert _cosine_sim(out_b["scores"][0], out_s["scores"]) >= 0.9999
    assert float((out_b["states"][0].h_origin - out_s["state"].h_origin).abs().max().item()) < 1e-4


@pytest.mark.tier3
def test_t3_anti_mem_sandbox_gate2_zero_shadow_parity_eval() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1, enable_multihop_buses=False)
    eng = ScarFieldEngine(cfg)
    eng.freeze_to_packed_e8()

    assert run_sandboxed_python_function_check("def f(x): return '{0.__class__.__mro__}'.format(x)", "assert f([1]) is not None", "f") is False
    assert run_sandboxed_python_function_check("def f(x): return [0]*(10**9)", "assert len(f([1])) > 0", "f") is False
    rep = detect_memorization_and_stitching("Kestrel9Alpha2" + "Vortex7Beta4Q" + "Zenith5Gamma8", [
        "Kestrel9Alpha2_tail1",
        "Vortex7Beta4Q_tail2",
        "Zenith5Gamma8_tail3",
    ])
    assert rep.is_multi_source_splice is True and rep.distinct_training_sources_matched >= 3

    parity = audit_step_vs_sequence_parity(eng, text_sample="\x02User: Hello.\n\x03Assistant: World.\x04\n")
    assert parity["overall_score_cosine"] >= 0.9999
    ev = evaluate_anti_memorization_intelligence(eng, quick_mode=True)
    assert isinstance(ev, dict) and len(ev) > 0


@pytest.mark.tier3
def test_t3_d64_ooc_training_updates_gbus_enables_0x00_abstention() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1, vacuum_kappa=0.18)
    eng = ScarFieldEngine(cfg)
    trainer = eng.create_harmonic_native_trainer()
    ooc_ids = gen_deterministic_byte_batches(2, 20, mode="ooc", seed=330)
    ooc_mask = torch.ones_like(ooc_ids, dtype=torch.float32)
    qkv_before = trainer.e8_updaters[id(eng.bus.qkv_e8)].reconstruct_w_u().clone()
    for _ in range(4):
        trainer.step_batch_(ooc_ids, out_of_cone_mask=ooc_mask, target_loss_mask=torch.zeros((2, 19)))
    qkv_after = trainer.e8_updaters[id(eng.bus.qkv_e8)].reconstruct_w_u()
    assert float((qkv_after - qkv_before).abs().max().item()) > 1e-6

    # Check consistency between head.decide and step_byte_interactive on the trained D=64 engine
    st = eng.init_state(1)
    dec_eng = eng.step_byte_interactive(ord("?"), st, enable_ghost_jump_scouts=False, require_world_support=True)
    dec_vac = eng.head.decide(
        gen_sylvester_hadamard_frame(1, 64, seed=331).squeeze(0),
        torch.zeros(64),
        bus_ctx_1d=eng.head.out_bus_anchors[ord("?")],
        require_world_support=True,
    )
    assert dec_vac.is_vacuum_abstain is True and isinstance(dec_eng.is_vacuum_abstain, bool)


@pytest.mark.tier3
def test_t3_geodesic_expand_multihop_invert_and_o1_state_parity() -> None:
    cfg1 = make_compact_v11_2_config(d_form=64, d_world=64, d_bus=64, d_key=64, num_macro_cycles=1)
    cfg2 = make_compact_v11_2_config(d_form=128, d_world=128, d_bus=128, d_key=128, num_macro_cycles=2)
    eng2 = expand_scarfield_geodesic_isometry(ScarFieldEngine(cfg1), cfg2, seed=2026091)
    trainer = eng2.create_harmonic_native_trainer()
    ids = gen_deterministic_byte_batches(2, 16, mode="chat", seed=340)
    for _ in range(3):
        trainer.step_batch_(ids)

    with torch.no_grad():
        out_64 = eng2.forward_sequence(gen_deterministic_byte_batches(1, 64, mode="chat", seed=341), adaptive_depth=False)
        out_512 = eng2.forward_sequence(gen_deterministic_byte_batches(1, 512, mode="chat", seed=341), adaptive_depth=False)
        assert out_64["state"].total_state_bytes == out_512["state"].total_state_bytes

        hf_rec, hw_rec = eng2.invert_reasoning_cycles(
            out_64["h_form"],
            out_64["h_world"],
            out_64["bus_ctx"],
            cycle_bus_ctxs=out_64["cycle_bus_ctxs"],
            extra_proper_times=out_64["extra_proper_times"],
            step_mask=out_64["step_mask"],
            extra_step_mask=out_64["extra_step_mask"],
        )
        ids_inv = gen_deterministic_byte_batches(1, 64, mode="chat", seed=341)
        hf_raw, hw_raw, surp = eng2.frontend(ids_inv)
        hf_p, hw_p = eng2.flow_percept(hf_raw, hw_raw, hf_raw, num_steps=2, step_mask=None)
        v_sym = project_rows_to_unit_sphere(eng2.head.out_bus_anchors)[ids_inv.long().clamp(0, cfg2.vocab_size - 1)]
        st0 = eng2.init_state(1)
        hf_b, _, _, _ = eng2.bus.forward_sequence(
            hf_p, hw_p, surp, state=st0, chunk_size=cfg2.wy_chunk_size, v_shock_hint=v_sym, byte_ids=ids_inv
        )
    err = max(float((hf_rec - hf_b).abs().max().item()), float((hw_rec - hw_p).abs().max().item()))
    assert err < 2e-5, f"Expanded multihop invert_reasoning_cycles error {err:.6e} >= 2e-5"


@pytest.mark.tier3
def test_t3_biorth_multibucket_64_proper_time_chunk_parity() -> None:
    # m_sub = 128 // 2 = 64 (> 32)
    bus = ChannelSelectiveKalmanScarBus(
        64, 64, d_bus=64, d_key=64, num_subspaces=8, ring_len=8,
        repulsive_len=4, biorth_slots=128, biorth_buckets=2, biorth_sync_stride=16, wy_chunk_size=16,
    )
    hf = gen_sylvester_hadamard_frame(64, 64, seed=350).unsqueeze(0)
    hw = gen_prime_harmonic_vectors(64, 64, seed=351).unsqueeze(0)
    surp = torch.full((1, 64), 0.85)
    with torch.no_grad():
        _, bc_seq, _, _ = bus.forward_sequence(hf, hw, surp, chunk_size=16)
        st = bus.init_state(1)
        bc_step = torch.stack([bus.step_pulse(hf[:, t], hw[:, t], surp[:, t], st, mutate_state=True)[1] for t in range(64)], dim=1)
    assert _cosine_sim(bc_seq, bc_step) >= 0.9999
    assert float((bc_seq - bc_step).abs().max().item()) < 1e-4


@pytest.mark.tier3
def test_t3_riemannian_muon_heal_and_macro_scout_zero_shadow_merge() -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1)
    master = ScarFieldEngine(cfg)
    tr = master.create_harmonic_native_trainer(e8_lr=0.005, pole_lr=0.005, scalar_lr=0.002, heal_every=1)
    ids = gen_deterministic_byte_batches(2, 16, mode="chat", seed=360)
    with torch.no_grad():
        tr.step_batch_(ids)
    heal_all_e8_scars(master)

    master.freeze_to_packed_e8()
    specs = [MacroScoutSpec("d0"), MacroScoutSpec("d1")]
    fleet = MacroScoutGeodesicFleet(master, specs, base_lr=0.002)

    def _sampler(_eng: ScarFieldEngine, step_idx: int) -> MacroBatchSpec:
        return MacroBatchSpec(byte_ids=gen_deterministic_byte_batches(2, 16, mode="shock", seed=step_idx))

    tel = fleet.run_concurrent_round([_sampler, _sampler], local_steps=2)
    assert math.isfinite(tel.mean_tangent_chord_rad)
    for mod in master.modules():
        if isinstance(mod, E8SphericalLinear) and mod.weight_sphere is not None:
            norms = torch.linalg.vector_norm(mod.weight_sphere, ord=2, dim=-1)
            assert float((norms - 1.0).abs().max().item()) < 1e-4


# ===========================================================================
# TIER 4: Real-World End-to-End Scenarios (6 Tests: T4-01 .. T4-06)
# ===========================================================================

@pytest.mark.tier4
def test_t4_s1_scache_strict_o1_space_scaling_t64_to_4096() -> None:
    cfg = make_compact_v11_2_config(
        num_macro_cycles=2, enable_multihop_buses=True,
        biorth_slots=64, biorth_buckets=8, biorth_sync_stride=16, wy_chunk_size=16,
    )
    eng = ScarFieldEngine(cfg)
    state_sizes: List[int] = []
    with torch.no_grad():
        for t_len in (64, 256, 1024, 4096):
            ids = gen_deterministic_byte_batches(1, t_len, mode="mixed", seed=401)
            out = eng.forward_sequence(ids, adaptive_depth=True)
            assert torch.isfinite(out["scores"]).all()
            state_sizes.append(out["state"].total_state_bytes)

    assert len(set(state_sizes)) == 1, f"SCache state bytes not O(1) across T=64..4096: {state_sizes}"
    assert state_sizes[-1] / float(state_sizes[0]) == 1.0

    # Verify neither bk_snaps/bv_snaps stacking nor persistent inference _last_cycle_inversion_trace holds O(T=4096) tensors
    bus_src = inspect.getsource(ChannelSelectiveKalmanScarBus.forward_sequence)
    assert "bk_snaps" not in bus_src and "bv_snaps" not in bus_src
    trace = getattr(eng, "_last_cycle_inversion_trace", None)
    if trace is not None:
        assert not _has_seq_dim_tensor(trace, 4096), "_last_cycle_inversion_trace leaked O(T=4096) tensors in inference"


@pytest.mark.tier4
def test_t4_s2_batched_super_engine_vectorized_parity() -> None:
    cfg = make_compact_v11_2_config(
        num_macro_cycles=2, enable_multihop_buses=True, enable_reversible_harmonic_mixer=True,
    )
    eng = ScarFieldEngine(cfg)
    sup = BatchedScarFieldSuperEngine(eng, num_replicas=4)
    assert not getattr(sup, "_use_direct_multihop", False)
    replicas = getattr(sup, "_multihop_replicas", None)
    assert replicas is None or len(replicas) == 0

    ids = gen_deterministic_byte_batches(2, 64, mode="mixed", seed=402)
    ids_rep = ids.unsqueeze(0).expand(4, -1, -1).contiguous()
    with torch.no_grad():
        out_b = sup.forward_sequence_batched(ids_rep)
        out_s = eng.forward_sequence(ids)
        for m in range(4):
            assert _cosine_sim(out_b["scores"][m], out_s["scores"]) >= 0.9999
            assert float((out_b["scores"][m] - out_s["scores"]).abs().max().item()) < 5e-4

        # Stateful split parity `[4, 2, 32] -> [4, 2, 32]`
        out_p1 = sup.forward_sequence_batched(ids_rep[:, :, :32])
        out_p2 = sup.forward_sequence_batched(ids_rep[:, :, 32:], states=out_p1["states"])
        cat_b = torch.cat((out_p1["scores"], out_p2["scores"]), dim=2)
    assert _cosine_sim(cat_b[0], out_s["scores"]) >= 0.9999

    # Zero-Shadow (`weight_sphere=None`) BatchedScarFieldSuperEngine parity
    eng_zs = clone_scarfield_engine_fast(eng, torch.device("cpu"))
    eng_zs.freeze_to_packed_e8()
    for mod in eng_zs.modules():
        if isinstance(mod, E8SphericalLinear):
            assert mod.weight_sphere is None

    sup_zs = BatchedScarFieldSuperEngine(eng_zs, num_replicas=2)
    assert not getattr(sup_zs, "_use_direct_multihop", False), "Zero-Shadow SuperEngine fell back to _use_direct_multihop"
    for b_mod in sup_zs.modules():
        if isinstance(b_mod, BatchedE8LinearBank):
            assert b_mod.weight_sphere is None

    ids_zs_rep = ids.unsqueeze(0).expand(2, -1, -1).contiguous()
    with torch.no_grad():
        out_bz = sup_zs.forward_sequence_batched(ids_zs_rep)
        out_sz = eng_zs.forward_sequence(ids)
    for m in range(2):
        assert _cosine_sim(out_bz["scores"][m], out_sz["scores"]) >= 0.9999
        assert float((out_bz["scores"][m] - out_sz["scores"]).abs().max().item()) < 5e-4


@pytest.mark.tier4
def test_t4_s3_c99_conway_sloane_e8_parity_and_sterbenz_2e() -> None:
    clib = get_compiled_c_lib()
    assert clib is not None and hasattr(clib, "scar_conway_sloane_e8_encode_f32")
    lut_np = build_canonical_e8_lut256_np().astype(np.float32)

    layer = E8SphericalLinear(64, 64, scar_rank=8)
    w_t = gen_prime_harmonic_vectors(64, 64, seed=403, scale=2.5, normalize=False)
    codes_pt = layer._assign_e8_codes(w_t).reshape(-1).numpy()
    codes_c = np.empty((64 * 8,), dtype=np.uint8)
    deq_c = np.empty((64 * 8, 8), dtype=np.float32)
    x_np = w_t.reshape(-1, 8).numpy().astype(np.float32)
    clib.scar_conway_sloane_e8_encode_f32(
        x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int64(64 * 8),
        lut_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        codes_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        deq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    assert float((codes_c == codes_pt).mean()) >= 0.9999

    # Sterbenz-Dekker 2^E across 45+ IEEE-754 decades
    flt_max = float(np.finfo(np.float32).max)
    for scale in (1e-40, 1e-7, 1.0, 1e20, flt_max, -flt_max):
        w_s = gen_sylvester_hadamard_frame(4, 64, seed=404) * scale
        u_s = project_rows_to_unit_sphere(w_s)
        assert torch.isfinite(u_s).all()
        assert float((torch.linalg.vector_norm(u_s, ord=2, dim=-1) - 1.0).abs().max().item()) < 1e-4
        pow2_s = compute_lossless_pow2_scale(abs(scale))
        assert math.isfinite(pow2_s) and pow2_s > 0.0

    hnl_src = (REPO_ROOT / "scar_field" / "harmonic_native_learning.py").read_text(encoding="utf-8")
    assert "scar_conway_sloane_e8_encode_f32" in hnl_src


@pytest.mark.tier4
def test_t4_s4_scar_operator_empirical_improvement_and_r2_report() -> None:
    ids = gen_deterministic_byte_batches(4, 32, mode="mixed", seed=141)
    cfg = make_compact_v11_2_config(num_macro_cycles=1)
    eng_full = ScarFieldEngine(cfg)
    eng_abl = clone_scarfield_engine_fast(eng_full, torch.device("cpu"))
    _ablate_scar_operators_(eng_abl)

    tr_full = eng_full.create_harmonic_native_trainer(e8_lr=1.6e-2, vernier_bits=4, fast_scar_rank=0, heal_every=100)
    tr_abl = eng_abl.create_harmonic_native_trainer(e8_lr=1.6e-2, vernier_bits=4, fast_scar_rank=0, heal_every=100)
    lc_full: List[float] = []
    lc_abl: List[float] = []
    for _ in range(25):
        lc_full.append(tr_full.step_batch_(ids)["loss_cap"])
        lc_abl.append(tr_abl.step_batch_(ids)["loss_cap"])

    max_abl_gamma = max(
        (abs(float(m._frozen_packed.gamma_scar)) for m in eng_abl.modules() if isinstance(m, E8SphericalLinear) and m._frozen_packed is not None),
        default=0.0,
    )
    assert max_abl_gamma == 0.0, f"T4-04 ablation leaked non-zero gamma_scar={max_abl_gamma}"
    assert lc_full[-1] < lc_full[0], "Scar Operator model failed to decrease loss_cap"
    assert lc_full[-1] < lc_abl[-1], (
        f"Full Scar Operator ({lc_full[-1]:.5f}) did not strictly beat ablated ({lc_abl[-1]:.5f})"
    )

    eng_full.mount_mos_domain_bank(_make_active_mos_bank(64, seed=406))
    with torch.no_grad():
        out_mos = eng_full.forward_sequence(ids[:1], adaptive_depth=False)
    assert torch.isfinite(out_mos["scores"]).all()

    assert REPORT_PATH.exists(), f"Missing R2 report at {REPORT_PATH}"
    report = REPORT_PATH.read_text(encoding="utf-8")
    for req in ("T1", "T2", "T3", "T4", "Gosset", "SCache", "Tri-Compass", "GoldenSlice", "Behrens", "Sinkhorn"):
        assert req in report, f"R2 report missing required §4.2 / prototype item `{req}`"


@pytest.mark.tier4
def test_t4_s5_train_persist_mos_unlearn_invert_and_0x00_abstain(tmp_path: Path) -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=2, vacuum_kappa=0.18)
    eng = ScarFieldEngine(cfg)
    trainer = eng.create_harmonic_native_trainer(vernier_bits=8, fast_scar_rank=8)
    ids = gen_deterministic_byte_batches(2, 20, mode="chat", seed=410)
    for _ in range(8):
        trainer.step_batch_(ids)
    trainer.flush_fast_plasticity_()
    trainer.set_plasticity_gear_(4, 0)

    eng.mount_mos_domain_bank(_make_active_mos_bank(64, seed=411))
    q_w = gen_sylvester_hadamard_frame(4, 64, seed=412)
    t_b = gen_sylvester_hadamard_frame(4, 64, seed=413) * 0.5
    c_life = eng.bus.uscar_store.mint_zero_sgd_rrr("c_life", "doc_life", q_w, t_b, rank=4, horizon_kappa=0.35)

    p = tmp_path / "lifecycle.sfield.scar"
    eng.save_packed_scar_container(p)
    ct = None
    try:
        mm, ct = ScarFieldEngine.load_packed_scar_mmap(p, verify_crc=True)
        with torch.no_grad():
            out = mm.forward_sequence(ids[:1], adaptive_depth=False)
            hf_rec, hw_rec = mm.invert_reasoning_cycles(
                out["h_form"],
                out["h_world"],
                out["bus_ctx"],
                cycle_bus_ctxs=out["cycle_bus_ctxs"],
                extra_proper_times=out["extra_proper_times"],
                step_mask=out["step_mask"],
                extra_step_mask=out["extra_step_mask"],
            )
            hf_raw, hw_raw, surp = mm.frontend(ids[:1])
            hf_p, hw_p = mm.flow_percept(hf_raw, hw_raw, hf_raw, num_steps=2, step_mask=None)
            v_sym = project_rows_to_unit_sphere(mm.head.out_bus_anchors)[ids[:1].long().clamp(0, cfg.vocab_size - 1)]
            st0 = mm.init_state(1)
            hf_b, _, _, _ = mm.bus.forward_sequence(
                hf_p, hw_p, surp, state=st0, chunk_size=cfg.wy_chunk_size, v_shock_hint=v_sym, byte_ids=ids[:1]
            )
        err = max(float((hf_rec - hf_b).abs().max().item()), float((hw_rec - hw_p).abs().max().item()))
        assert err < 2e-5, f"Lifecycle invert_reasoning_cycles error {err:.6e} >= 2e-5"

        # Causal unlearning: unmount MoS + GDPR wipe
        mm.unmount_mos_domain_bank()
        assert mm.bus.uscar_store.wipe_document_0x00("doc_life") == 1
        u_out, u_res = mm.bus.uscar_store.query(c_life.pole_world.unsqueeze(0))
        assert float(u_out.abs().max().item()) == 0.0 and float(u_res.abs().max().item()) == 0.0

        # Epistemic 0x00 abstention + Gate 2 & sandbox checks
        dec_ooc = mm.head.decide(
            gen_sylvester_hadamard_frame(1, 64, seed=414).squeeze(0),
            torch.zeros(64),
            bus_ctx_1d=mm.head.out_bus_anchors[65],
            require_world_support=True,
        )
        assert dec_ooc.is_vacuum_abstain is True and dec_ooc.action_byte == 0
        assert run_sandboxed_python_function_check("def f(x): return '{0.__class__}'.format(x)", "assert True", "f") is False
    finally:
        if ct is not None:
            ct.close()


@pytest.mark.tier4
def test_t4_s6_ast_zero_gaussian_boundaries_and_wgsl_status() -> None:
    # 1. Independent repo-wide AST Zero-Gaussian audit (including scripts/)
    gauss_hits = _scan_zero_gaussian_ast([
        REPO_ROOT / "scar_field",
        REPO_ROOT / "scar_codec",
        REPO_ROOT / "scar_cache",
        REPO_ROOT / "scar_native",
        REPO_ROOT / "mixture_of_scars",
        REPO_ROOT / "scripts",
        Path(__file__).resolve(),
    ])
    assert not gauss_hits, f"Tier 4 Zero-Gaussian AST violation(s): {gauss_hits[:10]}"

    # 2. Independent protected-directory mtime/git + AST system_one isolation audit
    protected_dirs = ("paper_latex",)
    for d in protected_dirs:
        p = REPO_ROOT / d
        if p.exists():
            newer = [
                str(f.relative_to(REPO_ROOT))
                for f in p.rglob("*")
                if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc" and f.stat().st_mtime >= SESSION_START_EPOCH
            ]
            assert not newer, f"Protected dir `{d}` modified after session start: {newer[:5]}"
    sys1_hits = _scan_system_one_isolation(
        [REPO_ROOT / p for p in ("scar_field", "scar_codec", "scar_cache", "scar_native", "mixture_of_scars", "scripts")]
    )
    assert not sys1_hits, f"Tier 4 system_one import/path violation(s): {sys1_hits[:10]}"


# ===========================================================================
# TIER 5: Post-M4 White-Box Regression & Edge-Case Hardening (6 Tests: T5-01 .. T5-06)
# ===========================================================================


@pytest.mark.tier5
def test_t5_m3_note1_mmap_hnl_resume_and_t1_subvoronoi_hard_zero(tmp_path: Path) -> None:
    cfg = make_compact_v11_2_config(num_macro_cycles=1, base_rank=4)
    eng = ScarFieldEngine(cfg)
    assert eng.cfg.plasticity_forward_mode == "subvoronoi_vernier"
    assert eng.cfg.plasticity_flush_mode == "hard_zero"

    tr0 = eng.create_harmonic_native_trainer(vernier_bits=8, fast_scar_rank=0, heal_every=1)
    ids = gen_deterministic_byte_batches(2, 24, mode="shock", seed=511)
    for _ in range(3):
        tr0.step_batch_(ids)

    ckpt_path = tmp_path / "m3_note1_resume.sfield.scar"
    eng.save_packed_scar_container(ckpt_path)

    # Verify M3 Note #1 FWHT64 crystallization parity on both 4-bit and 8-bit HNL resume from mmap
    for vbits in (4, 8):
        mm, ct = ScarFieldEngine.load_packed_scar_mmap(ckpt_path, verify_crc=True)
        try:
            with torch.no_grad():
                scores_pre = mm.forward_sequence(ids)["scores"].clone()
            tr_res = mm.create_harmonic_native_trainer(vernier_bits=vbits, fast_scar_rank=0, heal_every=10)
            with torch.no_grad():
                scores_attached = mm.forward_sequence(ids)["scores"].clone()
            cos_pre = _cosine_sim(scores_pre, scores_attached)
            assert cos_pre >= 0.999, f"M3 Note #1 crystallization drift at {vbits}-bit: cos={cos_pre:.6f}"
        finally:
            ct.close()

    # Verify T1 `hard_zero` post-flush exact bp_f16 == 0.0 + clean `to_packed()` export with fast_scar_rank=8
    mm8, ct8 = ScarFieldEngine.load_packed_scar_mmap(ckpt_path, verify_crc=True)
    try:
        tr8 = mm8.create_harmonic_native_trainer(vernier_bits=8, fast_scar_rank=8, heal_every=100)
        for _ in range(3):
            tr8.step_batch_(ids)
        assert any(
            upd.bp_f16 is not None and float(upd.bp_f16.abs().max().item()) > 0.0
            for upd in tr8.e8_updaters.values()
            if isinstance(upd, UnifiedVoronoiVernierE8Updater)
        )
        flushed = tr8.flush_fast_plasticity_()
        assert flushed > 0
        for upd in tr8.e8_updaters.values():
            if isinstance(upd, UnifiedVoronoiVernierE8Updater) and upd.bp_f16 is not None:
                assert float(upd.bp_f16.abs().max().item()) == 0.0, "hard_zero flush left non-zero bp_f16"
        packed_after = mm8.pack_all_e8_matrices()
        assert len(packed_after) > 0
        for pk in packed_after.values():
            c_u8, a_pk, b_pk = pk.resolved_tensors(torch.device("cpu"))
            assert c_u8.numel() > 0 and torch.isfinite(unpack_ternary_2bit(a_pk)).all() and torch.isfinite(unpack_ternary_2bit(b_pk)).all()
    finally:
        ct8.close()


@pytest.mark.tier5
def test_t5_f2_causal_gt64b_split_parity_across_engine_super_ghost_lift_and_preroll() -> None:
    cfg = make_compact_v11_2_config(
        d_form=64,
        d_world=64,
        d_bus=64,
        d_key=64,
        num_macro_cycles=1,
        enable_multihop_buses=False,
        enable_f2_coalescence=True,
        f2_coalesce_theta=0.32,
        f2_max_patch_bytes=6,
        f2_pulse_mix=0.35,
    )
    cfg_big = make_compact_v11_2_config(
        d_form=128,
        d_world=128,
        d_bus=128,
        d_key=128,
        num_macro_cycles=1,
        enable_multihop_buses=False,
        enable_f2_coalescence=True,
        f2_coalesce_theta=0.32,
        f2_max_patch_bytes=6,
        f2_pulse_mix=0.35,
    )
    eng = ScarFieldEngine(cfg)
    seq_bytes = [2] + ([97, 98] * 55) + [97]  # len == 112
    seq = torch.tensor([seq_bytes], dtype=torch.long)
    tr = eng.create_harmonic_native_trainer(vernier_bits=8, fast_scar_rank=0, heal_every=5)
    for _ in range(12):
        tr.step_batch_(seq)
    eng.freeze_to_packed_e8()

    c0 = seq[:, :80]   # > 64B, exceeding _recent_buf_cap=16
    c1 = seq[:, 80:]   # 32B continuation
    with torch.no_grad():
        # (a) ScarFieldEngine unsplit vs split >64B parity
        out_full = eng.forward_sequence(seq)
        out_c0 = eng.forward_sequence(c0)
        st0 = out_c0["state"]
        assert int(st0.f2_patch_age[0].item()) > 0
        out_c1 = eng.forward_sequence(c1, state=st0)
        sc_full_tail = out_full["scores"][:, 80:]
        sc_split_tail = out_c1["scores"]
        assert _cosine_sim(sc_full_tail, sc_split_tail) >= 0.9999
        assert float((sc_full_tail - sc_split_tail).abs().max().item()) < 5e-4

        # (b) BatchedScarFieldSuperEngine unsplit vs split parity
        sup = BatchedScarFieldSuperEngine(eng, num_replicas=2, shared_crystal=True)
        seq_rep = seq.unsqueeze(0).expand(2, -1, -1).contiguous()
        c0_rep = c0.unsqueeze(0).expand(2, -1, -1).contiguous()
        c1_rep = c1.unsqueeze(0).expand(2, -1, -1).contiguous()
        b_full = sup.forward_sequence_batched(seq_rep)
        b_c0 = sup.forward_sequence_batched(c0_rep)
        b_c1 = sup.forward_sequence_batched(c1_rep, states=b_c0["states"])
        assert _cosine_sim(b_full["scores"][0, :, 80:], b_c1["scores"][0]) >= 0.9999
        assert float((b_full["scores"][0, :, 80:] - b_c1["scores"][0]).abs().max().item()) < 5e-4

        # (c) preroll_single_scout_bus_state propagates exact f2_patch_age (`M4 Note #1`)
        import copy as _copy

        scratch = _copy.deepcopy(eng)
        st_pre = sup.preroll_single_scout_bus_state(0, c0, scratch)
        assert int(st_pre.f2_patch_age[0].item()) == int(st0.f2_patch_age[0].item()) > 0
        out_pre_c1 = eng.forward_sequence(c1, state=st_pre)
        assert _cosine_sim(sc_full_tail, out_pre_c1["scores"]) >= 0.9999
        assert float((sc_full_tail - out_pre_c1["scores"]).abs().max().item()) < 5e-4

        # (d) step_byte_raw_scores vs ghost_jump_lookahead_step f2_patch_age & score parity
        cand_b = int(c1[0, 0].item())
        st_step = _copy.deepcopy(st0)
        sc_step, _, _, _ = eng.step_byte_raw_scores(cand_b, st_step)
        sc_gj, _, _, _, deltas = eng.ghost_jump_lookahead_step(
            torch.tensor([cand_b], dtype=torch.long), st0
        )
        assert float((sc_step[0] - sc_gj[0]).abs().max().item()) < 5e-4
        assert int(deltas[0].next_bus_state.f2_patch_age[0].item()) == int(st_step.f2_patch_age[0].item())

        # (e) lift_kalman_bus_state_isometric preserves f2_patch_age across D=64 -> D=128
        eng_big = ScarFieldEngine(cfg_big)
        st_lifted = lift_kalman_bus_state_isometric(st0, eng_big)
        assert torch.equal(st_lifted.f2_patch_age, st0.f2_patch_age)


@pytest.mark.tier5
def test_t5_m4_t3_world_gated_arbitration_superengine_wgsl_and_1e20_fltmax() -> None:
    head64 = SphericalCapSimplexHead(
        64, 64, d_bus=64, vocab_size=256, vacuum_kappa=0.18, enable_adaptive_cap=True, vac_bus_arbitration="world_gated"
    )
    assert head64.eff_vac_train_target(0.05) == pytest.approx(0.215625, abs=1e-6)

    ww = project_rows_to_unit_sphere(head64.out_world_anchors.detach())
    # Deterministically construct a low-world-cosine direction (`max_v <u_low, ww[v]> <= 0.025`)
    u_low = -project_rows_to_unit_sphere(ww.mean(dim=0, keepdim=True) + 0.1 * build_harmonic_unit_frame(1, 64, phase_seed=531))[0]
    for _ in range(48):
        idx_max = int((ww @ u_low).argmax().item())
        u_low = u_low - 0.15 * ww[idx_max]
        u_low = u_low / torch.linalg.vector_norm(u_low).clamp(min=1e-12)
    a_tgt = ww[66]

    def _probe_cos(target_c: float) -> torch.Tensor:
        lo, hi = 0.0, 1.0
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            v = (1.0 - mid) * u_low + mid * a_tgt
            v = v / torch.linalg.vector_norm(v).clamp(min=1e-12)
            if float((ww @ v).max().item()) < target_c:
                lo = mid
            else:
                hi = mid
        t_mid = 0.5 * (lo + hi)
        v = (1.0 - t_mid) * u_low + t_mid * a_tgt
        return v / torch.linalg.vector_norm(v).clamp(min=1e-12)

    hf_p = head64.out_form_anchors[66].detach()
    bus_strong = head64.out_bus_anchors[65].detach()
    hw_weak = _probe_cos(0.03)
    hw_mid = _probe_cos(0.20)
    hw_strong = _probe_cos(0.40)

    sup_weak = head64.compute_vacuum_support(hw_weak.unsqueeze(0), bus_strong.unsqueeze(0))
    assert float(sup_weak["max_w_cos"].item()) < 0.05
    dec_weak = head64.decide(hf_p, hw_weak, bus_ctx_1d=bus_strong, require_world_support=True)
    assert dec_weak.is_vacuum_abstain is True and dec_weak.action_byte == 0

    sup_mid = head64.compute_vacuum_support(hw_mid.unsqueeze(0), bus_strong.unsqueeze(0))
    assert 0.20 < float(sup_mid["max_w_cos"].item()) < 0.99

    sup_strong = head64.compute_vacuum_support(hw_strong.unsqueeze(0), bus_strong.unsqueeze(0))
    assert float(sup_strong["max_w_cos"].item()) >= 0.99
    dec_strong = head64.decide(hf_p, hw_strong, bus_ctx_1d=bus_strong, require_world_support=True)
    assert dec_strong.is_vacuum_abstain is False

    # SuperEngine vs SphericalCapSimplexHead parity across all 4 modes at D=64 & D=256 + 1e20/±FLT_MAX
    fmax = float(torch.finfo(torch.float32).max)
    for d_dim in (64, 256):
        for pol in ("world_gated", "world_only", "oblique_consensus", "legacy_max"):
            cfg_p = make_compact_v11_2_config(
                d_form=d_dim, d_world=d_dim, d_bus=d_dim, d_key=d_dim, num_macro_cycles=1, vac_bus_arbitration=pol
            )
            eng_p = ScarFieldEngine(cfg_p)
            sup_p = BatchedScarFieldSuperEngine(eng_p, num_replicas=1, shared_crystal=True)
            hf_in = gen_sylvester_hadamard_frame(3, d_dim, seed=540 + d_dim).unsqueeze(0)
            hw_in = gen_golden_spiral_sphere(3, d_dim, seed=550 + d_dim).unsqueeze(0)
            bc_in = gen_prime_harmonic_vectors(3, d_dim, seed=560 + d_dim).unsqueeze(0)
            with torch.no_grad():
                sc_h, mv_h = eng_p.head.forward_scores(hf_in, hw_in, bus_ctx=bc_in)
                sc_s, mv_s = sup_p._compute_head_scores_and_vac(hf_in.unsqueeze(0), hw_in.unsqueeze(0), bc_in.unsqueeze(0))
            assert float((sc_h - sc_s[0]).abs().max().item()) < 1e-5
            assert float((mv_h - mv_s[0]).abs().max().item()) < 1e-5

            if pol in ("world_gated", "oblique_consensus"):
                for scale in (1e20, fmax, -fmax):
                    hf_x = hf_in * scale
                    hw_x = hw_in * scale
                    bc_x = bc_in * scale
                    with torch.no_grad():
                        sx_h, vx_h = eng_p.head.forward_scores(hf_x, hw_x, bus_ctx=bc_x)
                        sx_s, vx_s = sup_p._compute_head_scores_and_vac(hf_x.unsqueeze(0), hw_x.unsqueeze(0), bc_x.unsqueeze(0))
                    assert torch.isfinite(sx_h).all() and torch.isfinite(vx_h).all()
                    assert torch.isfinite(sx_s).all() and torch.isfinite(vx_s).all()


@pytest.mark.tier5
def test_t5_m4_t2_scache_fp16_int8_interactive_ghost_jump_repulsive_and_o1() -> None:
    cfg = make_compact_v11_2_config(
        num_macro_cycles=2,
        scache_state_dtype="float16",
        scache_w_fast_quant_mode="int8",
        uncertainty_margin_thresh=0.99,
    )
    eng = ScarFieldEngine(cfg)
    st = eng.init_state(1)
    assert st.w_fast.dtype == torch.int8
    assert st.w_fast_scale is not None
    assert st.repulsive_ring.dtype == torch.float16
    assert st.state_memory_breakdown()["total"] == st.total_state_bytes

    # pack_w_fast_ / unpack_w_fast round-trip + convert_state round-trip (`fp16+int8 <-> fp32`)
    w_ref = gen_sylvester_hadamard_frame(st.w_fast.shape[2], st.w_fast.shape[3], seed=571).unsqueeze(0).unsqueeze(0)
    w_ref = w_ref.expand_as(st.w_fast).contiguous()
    st.pack_w_fast_(w_ref)
    w_rec = st.unpack_w_fast(dtype=torch.float32)
    assert float((w_ref - w_rec).abs().max().item()) < 0.02

    eng_fp32 = ScarFieldEngine(
        make_compact_v11_2_config(num_macro_cycles=2, scache_state_dtype="float32", scache_w_fast_quant_mode="none")
    )
    st_fp32 = eng_fp32.bus.convert_state(st)
    assert st_fp32.w_fast.dtype == torch.float32 and st_fp32.w_fast_scale is None and st_fp32.repulsive_ring.dtype == torch.float32
    st_rt = eng.bus.convert_state(st_fp32)
    assert st_rt.w_fast.dtype == torch.int8 and st_rt.w_fast_scale is not None and st_rt.repulsive_ring.dtype == torch.float16

    with torch.no_grad():
        rep = eng.generate_reply(
            "Hello ScarField",
            max_new_bytes=6,
            enable_ghost_jump_scouts=True,
            require_world_support=False,
            apply_repulsive_anti_loop=True,
        )
        assert isinstance(rep.text, str)
        sizes = [
            eng.forward_sequence(gen_deterministic_byte_batches(1, t_len, mode="mixed", seed=580 + t_len))["state"].total_state_bytes
            for t_len in (64, 512, 2048)
        ]
    assert len(set(sizes)) == 1, f"SCache fp16+int8 total_state_bytes grew with T: {sizes}"


@pytest.mark.tier5
def test_t5_base_rank0_o0_guards_and_m3_note3_clone_tau_base() -> None:
    # Part A: base_rank=0 across trainer + BatchedScarFieldSuperEngine, and O==0 on UnifiedVoronoiVernierE8Updater
    cfg_r0 = make_compact_v11_2_config(num_macro_cycles=1, base_rank=0)
    eng_r0 = ScarFieldEngine(cfg_r0)
    tr_r0 = eng_r0.create_harmonic_native_trainer(vernier_bits=8, fast_scar_rank=4, heal_every=2)
    ids = gen_deterministic_byte_batches(2, 16, mode="chat", seed=591)
    m_r0 = tr_r0.step_batch_(ids)
    assert math.isfinite(m_r0["loss"])
    tr_r0.flush_fast_plasticity_()

    sup_r0 = BatchedScarFieldSuperEngine(eng_r0, num_replicas=2, shared_crystal=True)
    ids_rep = ids.unsqueeze(0).expand(2, -1, -1).contiguous()
    rbatch = VectorizedRoundBatch(byte_ids=ids_rep)
    with torch.no_grad():
        loss_b, _, _ = sup_r0.compute_loss_batched(rbatch)
    assert torch.isfinite(loss_b)

    layer_o0 = E8SphericalLinear(64, 0, scar_rank=0)
    upd_o0 = UnifiedVoronoiVernierE8Updater(layer_o0, vernier_bits=4, fast_scar_rank=0)
    x_in = gen_sylvester_hadamard_frame(3, 64, seed=592)
    upd_o0.step_local_(x_in, torch.empty((3, 0), dtype=torch.float32), lr=0.02, heal_every=1)
    upd_o0.flush_fast_plasticity_()
    upd_o0.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=4)
    with torch.no_grad():
        y_o0 = layer_o0(x_in)
    assert y_o0.shape == (3, 0)

    # Part B: M3 Note #3 (`weight_sphere=None` + `tau_base` nn.Parameter) across clone + MacroScoutGeodesicFleet
    eng_m3 = ScarFieldEngine(make_compact_v11_2_config(num_macro_cycles=1, base_rank=4))
    tr_m3 = eng_m3.create_harmonic_native_trainer(vernier_bits=8, fast_scar_rank=0, heal_every=5)
    tr_m3.step_batch_(ids)
    with torch.no_grad():
        assert eng_m3.flow.gen_form.base_e8.weight_sphere is None
        assert eng_m3.flow.gen_form.base_e8.tau_base is not None
        eng_m3.flow.gen_form.base_e8.tau_base.data.fill_(1.375)

    cl_m3 = clone_scarfield_engine_fast(eng_m3, torch.device("cpu"))
    assert cl_m3.flow.gen_form.base_e8.tau_base is not None
    assert float(cl_m3.flow.gen_form.base_e8.tau_base.item()) == pytest.approx(1.375, abs=1e-5)

    fleet = MacroScoutGeodesicFleet(
        eng_m3, [MacroScoutSpec(name="s0", weight=1.0), MacroScoutSpec(name="s1", weight=1.0)], base_lr=0.002
    )
    fleet.broadcast_master_to_scouts()
    tel = fleet.merge_scouts_into_master()
    assert math.isfinite(tel.mean_tangent_chord_rad)
    for p in eng_m3.parameters():
        assert torch.isfinite(p).all()


@pytest.mark.tier5
def test_t5_r2_ieee754_freeze_idempotency_and_d64_abstention(tmp_path: Path) -> None:
    fmax = float(torch.finfo(torch.float32).max)

    # 1. UnifiedVoronoiVernierE8Updater.step_local_ at x_in = 1e20 & ±FLT_MAX (r=0, r=4)
    for r_fast in (0, 4):
        for val in (1e20, fmax, -fmax):
            lay_u = E8SphericalLinear(64, 64, 4)
            upd_u = UnifiedVoronoiVernierE8Updater(lay_u, 8, r_fast)
            upd_u.step_local_(torch.full((4, 64), val), torch.ones((4, 64)), heal_every=1)
            assert torch.isfinite(upd_u.cov_blocks_bf16).all()
            assert torch.isfinite(upd_u.mom_sc_f16).all()
            assert torch.isfinite(upd_u.row_act_ema_f16).all()

    # 2. Block64KalmanE8Updater.step_local_ at x_in = 1e20 & ±FLT_MAX (live & Zero-Shadow)
    for zshadow in (False, True):
        for val in (1e20, fmax, -fmax):
            lay_b = E8SphericalLinear(64, 64, 4)
            if zshadow:
                base_b = E8SphericalLinear(64, 64, 4)
                base_b.freeze_to_packed()
                object.__setattr__(lay_b, "_shared_crystal_source", base_b)
                lay_b.register_parameter("weight_sphere", None)
                lay_b.register_parameter("tau_base", None)
            upd_b = Block64KalmanE8Updater(lay_b)
            upd_b.step_local_(torch.full((4, 64), val), torch.ones((4, 64)), heal_every=1)
            assert torch.isfinite(upd_b.cov_blocks).all()
            assert upd_b.row_act_ema is not None and torch.isfinite(upd_b.row_act_ema).all()
            if zshadow:
                assert upd_b.scar_delta_buf is not None and torch.isfinite(upd_b.scar_delta_buf).all()
                assert torch.isfinite(lay_b.a_scar).all() and torch.isfinite(lay_b.b_scar).all() and torch.isfinite(lay_b.gamma_scar).all()
            else:
                assert upd_b.mom_buf is not None and torch.isfinite(upd_b.mom_buf).all()

    # 2b. Block64KalmanE8Updater.consolidate_domain_precision_ + V1 nullspace + heal_every=0 gamma_scar
    for sr in (0, 4):
        lay_c1 = E8SphericalLinear(64, 64, sr)
        upd_c1 = Block64KalmanE8Updater(lay_c1)
        upd_c1.step_local_(torch.full((4, 64), 1e20), torch.ones((4, 64)), heal_every=0)
        upd_c1.consolidate_domain_precision_(None)
        upd_c1.step_local_(torch.ones((4, 64)), torch.ones((4, 64)), heal_every=1)
        assert lay_c1.weight_sphere is not None and torch.isfinite(lay_c1.weight_sphere).all()

        lay_c2 = E8SphericalLinear(64, 64, sr)
        upd_c2 = Block64KalmanE8Updater(lay_c2)
        upd_c2.consolidate_domain_precision_(torch.full((4, 64), 1e10))
        upd_c2.step_local_(torch.ones((4, 64)), torch.ones((4, 64)), heal_every=1)
        assert lay_c2.weight_sphere is not None and torch.isfinite(lay_c2.weight_sphere).all()

        for val_c in (1e20, fmax, -fmax, float("nan"), float("inf")):
            for he in (0, 1):
                lay_c3 = E8SphericalLinear(64, 64, sr)
                upd_c3 = Block64KalmanE8Updater(lay_c3)
                x_ext = torch.full((4, 64), val_c)
                upd_c3.consolidate_domain_precision_(x_ext)
                upd_c3.step_local_(x_ext, torch.ones((4, 64)), heal_every=he)
                assert lay_c3.weight_sphere is not None and torch.isfinite(lay_c3.weight_sphere).all()

    lay_gam = E8SphericalLinear(64, 64, 4)
    assert lay_gam.gamma_scar is not None
    g0_gam = float(lay_gam.gamma_scar.detach().item())
    upd_gam = Block64KalmanE8Updater(lay_gam)
    x_mix = torch.full((4, 64), fmax)
    x_mix[:, 1::2] = -fmax
    upd_gam.step_local_(x_mix, x_mix.clone(), heal_every=0)
    assert abs(float(lay_gam.gamma_scar.detach().item()) - g0_gam) < 1e-6
    assert lay_gam.weight_sphere is not None and torch.isfinite(lay_gam.weight_sphere).all()

    # 2c. Block64KalmanE8Updater + E8SphericalLinear.heal_residual_scars_svd sparse-row & |tau_base|==FLT_MAX (CPU & MPS)
    test_devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        test_devs.append(torch.device("mps:0"))
    for dev_t in test_devs:
        lay_s1 = E8SphericalLinear(64, 64, 4).to(dev_t)
        upd_s1 = Block64KalmanE8Updater(lay_s1)
        x_sim = torch.full((4, 64), 1e-40, device=dev_t)
        x_sim[0, 0] = 1e20
        x_sim[1, 1] = -1e20
        upd_s1.step_local_(x_sim, x_sim.clone(), heal_every=1)
        assert lay_s1.a_scar is not None and torch.isfinite(lay_s1.a_scar).all()
        assert lay_s1.b_scar is not None and torch.isfinite(lay_s1.b_scar).all()
        assert lay_s1.gamma_scar is not None and torch.isfinite(lay_s1.gamma_scar).all()

        lay_s2 = E8SphericalLinear(64, 64, 4).to(dev_t)
        upd_s2 = Block64KalmanE8Updater(lay_s2)
        x_ns = build_harmonic_unit_frame(4, 64, phase_seed=17, device=dev_t) * 0.5
        dy_sp = torch.zeros((4, 64), device=dev_t)
        dy_sp[:, :2] = 0.5
        upd_s2.step_local_(x_ns, dy_sp, heal_every=1)
        assert lay_s2.a_scar is not None and torch.isfinite(lay_s2.a_scar).all()
        assert lay_s2.b_scar is not None and torch.isfinite(lay_s2.b_scar).all()
        assert lay_s2.gamma_scar is not None and torch.isfinite(lay_s2.gamma_scar).all()

        for k_act in range(0, 9):
            lay_k = E8SphericalLinear(64, 64, 4).to(dev_t)
            rw_k = torch.zeros((64,), device=dev_t)
            if k_act > 0:
                rw_k[:k_act] = 1.0
            lay_k.heal_residual_scars_svd(row_weights=rw_k)
            assert lay_k.a_scar is not None and torch.isfinite(lay_k.a_scar).all()
            assert lay_k.b_scar is not None and torch.isfinite(lay_k.b_scar).all()
            assert lay_k.gamma_scar is not None and torch.isfinite(lay_k.gamma_scar).all()

        for tau_ext in (fmax, -fmax, 0.0, float("nan"), float("inf")):
            lay_tau = E8SphericalLinear(64, 64, 4).to(dev_t)
            assert lay_tau.tau_base is not None
            lay_tau.tau_base.data.fill_(tau_ext)
            lay_tau.heal_residual_scars_svd()
            assert lay_tau.a_scar is not None and torch.isfinite(lay_tau.a_scar).all()
            assert lay_tau.b_scar is not None and torch.isfinite(lay_tau.b_scar).all()
            assert torch.isfinite(lay_tau.tau_base).all()
            assert lay_tau.gamma_scar is not None and torch.isfinite(lay_tau.gamma_scar).all()

        # Shared-Crystal & weight_sphere=None sparse dy (k=1..8) + r < scar_rank on cpu & mps:0
        for mode_zs in ("shared_crystal", "none_sphere"):
            for k_col in range(1, 9):
                lay_zc = E8SphericalLinear(64, 64, 4).to(dev_t)
                if mode_zs == "shared_crystal":
                    base_zc = E8SphericalLinear(64, 64, 4).to(dev_t)
                    base_zc.freeze_to_packed()
                    lay_zc.bind_shared_e8_crystal(base_zc)
                else:
                    lay_zc.register_parameter("weight_sphere", None)
                    lay_zc.register_parameter("tau_base", None)
                upd_zc = Block64KalmanE8Updater(lay_zc)
                x_zc = build_harmonic_unit_frame(4, 64, phase_seed=17, device=dev_t)
                dy_zc = torch.zeros((4, 64), device=dev_t)
                dy_zc[:, :k_col] = build_harmonic_unit_frame(4, k_col, phase_seed=31, device=dev_t) * 10.0
                upd_zc.step_local_(x_zc, dy_zc, heal_every=1)
                assert lay_zc.a_scar is not None and torch.isfinite(lay_zc.a_scar).all()
                assert lay_zc.b_scar is not None and torch.isfinite(lay_zc.b_scar).all()
                assert lay_zc.gamma_scar is not None and torch.isfinite(lay_zc.gamma_scar).all()

        # r = min(80, 64, 64) = 64 < scar_rank = 80 zero-padding parity on cpu & mps:0
        base_pad = E8SphericalLinear(64, 64, scar_rank=80).to(dev_t)
        base_pad.freeze_to_packed()
        lay_pad = E8SphericalLinear(64, 64, scar_rank=80).to(dev_t)
        lay_pad.bind_shared_e8_crystal(base_pad)
        upd_pad = Block64KalmanE8Updater(lay_pad)
        upd_pad.step_local_(
            build_harmonic_unit_frame(4, 64, phase_seed=17, device=dev_t),
            build_harmonic_unit_frame(4, 64, phase_seed=31, device=dev_t),
            heal_every=1,
        )
        assert lay_pad.a_scar is not None and tuple(lay_pad.a_scar.shape) == (80, 64)
        assert lay_pad.b_scar is not None and tuple(lay_pad.b_scar.shape) == (64, 80)
        assert torch.isfinite(lay_pad.a_scar).all() and torch.isfinite(lay_pad.b_scar).all()
        assert torch.all(lay_pad.a_scar[64:, :] == 0.0) and torch.all(lay_pad.b_scar[:, 64:] == 0.0)
        assert lay_pad.gamma_scar is not None and torch.isfinite(lay_pad.gamma_scar).all()

        # Newly guarded dim=64 SVD sites: UniversalScarCartridgeStore.mint_zero_sgd_rrr & geodesic_expansion Candidate B
        store_t = UniversalScarCartridgeStore(d_world=64, d_bus=64).to(dev_t)
        wq_t = build_harmonic_unit_frame(4, 64, phase_seed=17, device=dev_t)
        for k_col in (1, 2, 4, 8):
            td_t = torch.zeros((4, 64), device=dev_t)
            td_t[:, :k_col] = build_harmonic_unit_frame(4, k_col, phase_seed=31, device=dev_t)
            cart_t = store_t.mint_zero_sgd_rrr(f"c_{k_col}", f"d_{k_col}", wq_t, td_t, rank=4)
            assert torch.isfinite(cart_t.pole_world).all()
            assert torch.isfinite(cart_t.a_proj).all() and torch.isfinite(cart_t.b_value).all()

        for k_act in (2, 7, 8):
            src_g = E8SphericalLinear(64, 64, scar_rank=4).to(dev_t)
            dst_g = E8SphericalLinear(64, 64, scar_rank=4).to(dev_t)
            gen_g = torch.Generator(device="cpu").manual_seed(17)
            col_pairs_g = [(1, 0), (0, 1)] + [(i, i) for i in range(2, 64)]
            expand_e8_linear_isometric_(
                src_g,
                dst_g,
                out_map=[(i, i) for i in range(k_act)],
                in_block_map=[(0, 0)],
                gen=gen_g,
                zero_output_rows=list(range(k_act, 64)),
                in_col_map=col_pairs_g,
            )
            assert dst_g.weight_sphere is not None and torch.isfinite(dst_g.weight_sphere).all()
            assert dst_g.a_scar is not None and torch.isfinite(dst_g.a_scar).all()
            assert dst_g.b_scar is not None and torch.isfinite(dst_g.b_scar).all()
            assert dst_g.gamma_scar is not None and torch.isfinite(dst_g.gamma_scar).all()

        # Packed distillation smoke (VectorizedSharedCrystalSwarm & SharedCrystalMacroSwarm) + MoSGeodesicDomainBank.invert_bank(top_k=2)
        for swarm_cls in (VectorizedSharedCrystalSwarm, SharedCrystalMacroSwarm):
            cfg_sw = make_compact_v11_2_config(num_macro_cycles=1)
            eng_sw = ScarFieldEngine(cfg_sw).to(dev_t)
            eng_sw.freeze_to_packed_e8()
            for mod_sw in eng_sw.modules():
                if isinstance(mod_sw, E8SphericalLinear) and mod_sw._frozen_packed is not None:
                    mod_sw._frozen_packed.gamma_scar = 0.0
                    mod_sw._frozen_packed.a_tern_packed = torch.zeros(0, dtype=torch.uint8)
                    mod_sw._frozen_packed.b_tern_packed = torch.zeros(0, dtype=torch.uint8)
            sw = swarm_cls(eng_sw, num_workers=2, enable_sinkhorn_rebasin=False)
            with torch.no_grad():
                for mod_w in (
                    [m for m in sw.bank.modules() if isinstance(m, BatchedE8LinearBank)]
                    if swarm_cls is VectorizedSharedCrystalSwarm
                    else [m for w in sw.workers for m in w.modules() if isinstance(m, E8SphericalLinear)]
                ):
                    if mod_w.a_scar is not None and mod_w.b_scar is not None and mod_w.gamma_scar is not None:
                        mod_w.a_scar.zero_()
                        mod_w.b_scar.zero_()
                        mod_w.a_scar[..., :2, :4] = 1.0
                        mod_w.b_scar[..., :2, :2] = 1.0
                        mod_w.gamma_scar.fill_(0.2)
            tel_sw = sw.distill_into_master_crystal()
            assert tel_sw.crystal_layers_distilled > 0

        mos_t = MoSGeodesicDomainBank(d_form=64, d_world=64, d_bus=64, top_k=2).to(dev_t)
        pole_a = build_harmonic_unit_frame(1, 64, phase_seed=11, device=dev_t).squeeze(0)
        pole_b = build_harmonic_unit_frame(1, 64, phase_seed=13, device=dev_t).squeeze(0)
        mos_t.register_specialist("dom_a", scar_rank=4, horizon_kappa=0.0, seed=101, init_pole=pole_a)
        mos_t.register_specialist("dom_b", scar_rank=4, horizon_kappa=0.0, seed=103, init_pole=pole_b)
        mos_t = mos_t.to(dev_t)
        with torch.no_grad():
            for sp_t in mos_t.specialists.values():
                sp_t.gamma_form.fill_(0.25)
                sp_t.gamma_world.fill_(0.25)
            hf_in_t = build_harmonic_unit_frame(4, 64, phase_seed=19, device=dev_t)
            hw_in_t = build_harmonic_unit_frame(4, 64, phase_seed=23, device=dev_t)
            bc_t = build_harmonic_unit_frame(4, 64, phase_seed=29, device=dev_t)
            hf_out_t, hw_out_t = mos_t.forward(hf_in_t, hw_in_t, bc_t)
            hf_rec_t, hw_rec_t = mos_t.invert_bank(hf_out_t, hw_out_t, bc_t, max_iters=1, tol=1e-9)
            assert torch.isfinite(hf_rec_t).all() and torch.isfinite(hw_rec_t).all()
            hf_chk_t, hw_chk_t = mos_t.forward(hf_rec_t, hw_rec_t, bc_t)
            inv_err_t = float(
                torch.maximum(
                    (hf_chk_t - hf_out_t).abs().max(),
                    (hw_chk_t - hw_out_t).abs().max(),
                ).item()
            )
            assert math.isfinite(inv_err_t) and inv_err_t < 1e-4

    # 3. heal_ternary_scars_only_ at |tau_base| >= 1e20 preserves non-zero ternary scars
    for tau_v in (1e20, -1e20, fmax):
        lay_h = E8SphericalLinear(64, 64, 4)
        upd_h = UnifiedVoronoiVernierE8Updater(lay_h, 8, 0)
        assert lay_h.tau_base is not None
        lay_h.tau_base.data.fill_(tau_v)
        upd_h.heal_ternary_scars_only_()
        assert lay_h._frozen_packed is not None
        assert float(unpack_ternary_2bit(lay_h._frozen_packed.a_tern_packed).abs().sum().item()) > 0.0
        assert math.isfinite(lay_h._frozen_packed.gamma_scar)

    # 4. SphericalCapSimplexHead & BatchedScarFieldSuperEngine finite on NaN / ±Inf across all 4 modes
    for mode in ("world_gated", "world_only", "oblique_consensus", "legacy_max"):
        eng_m = ScarFieldEngine(make_compact_v11_2_config(num_macro_cycles=1, vac_bus_arbitration=mode))
        sup_m = BatchedScarFieldSuperEngine(eng_m, num_replicas=2, shared_crystal=True)
        for bad_v in (float("nan"), float("inf"), float("-inf")):
            hf = torch.full((2, 64), bad_v)
            hw = torch.full((2, 64), bad_v)
            bc = torch.full((2, 64), bad_v)
            sc, mwc = eng_m.head.forward_scores(hf, hw, bus_ctx=bc)
            assert torch.isfinite(sc).all() and torch.isfinite(mwc).all()
            sc_s, mwc_s = sup_m._compute_head_scores_and_vac(
                hf.reshape(1, 2, 1, 64).expand(2, -1, -1, -1),
                hw.reshape(1, 2, 1, 64).expand(2, -1, -1, -1),
                bc.reshape(1, 2, 1, 64).expand(2, -1, -1, -1),
            )
            assert torch.isfinite(sc_s).all() and torch.isfinite(mwc_s).all()

    # 5. freeze_to_packed_e8() + consecutive pack_all_e8_matrices() idempotency with trainer alive
    cfg_f = ScarFieldConfig(
        d_form=64,
        d_world=64,
        d_bus=64,
        d_key=64,
        num_macro_cycles=2,
        enable_multihop_buses=True,
        enable_reversible_harmonic_mixer=True,
        base_rank=4,
    )
    eng_f = ScarFieldEngine(cfg_f)
    tr_f = eng_f.create_harmonic_native_trainer(vernier_bits=8, fast_scar_rank=0, heal_every=10)
    ids_f = gen_deterministic_byte_batches(1, 16, mode="shock", seed=612)
    for _ in range(5):
        tr_f.step_batch_(ids_f)
    pk_a = eng_f.pack_all_e8_matrices()
    pk_b = eng_f.pack_all_e8_matrices()
    assert len(pk_a) == 14
    for lname in pk_a:
        assert torch.equal(pk_a[lname].codes_u8, pk_b[lname].codes_u8)
        assert torch.equal(pk_a[lname].a_tern_packed, pk_b[lname].a_tern_packed)
        assert torch.equal(pk_a[lname].b_tern_packed, pk_b[lname].b_tern_packed)
        assert pk_a[lname].gamma_scar == pk_b[lname].gamma_scar
        assert pk_a[lname].tau_base == pk_b[lname].tau_base

    eng_f.freeze_to_packed_e8()
    with torch.no_grad():
        sc_alive = eng_f.forward_sequence(ids_f)["scores"].clone()
    ckpt_f = tmp_path / "frozen_alive.sfield.scar"
    eng_f.save_packed_scar_container(ckpt_f)
    del tr_f
    with torch.no_grad():
        sc_del = eng_f.forward_sequence(ids_f)["scores"].clone()
    mm_f, ct_f = ScarFieldEngine.load_packed_scar_mmap(ckpt_f, verify_crc=True)
    try:
        with torch.no_grad():
            sc_mm = mm_f.forward_sequence(ids_f)["scores"].clone()
    finally:
        ct_f.close()
    assert float((sc_alive - sc_del).abs().max().item()) == 0.0
    assert float((sc_alive - sc_mm).abs().max().item()) < 1e-5

    # 6. Untrained D=64 diverse OOC 0x00 abstention vs trained D=64 QA preservation
    ooc_prompts = (
        "Unanswerable nonce question?",
        "Quem inventou o xorglumpf?",
        "Qual a capital de Atlantida?",
        "Zxqv plmokn jhubvg?",
        "Flibber blargness xyzzy?",
        "What is the boiling point of vibranium?",
    )
    for mc, mix in ((1, False), (1, True), (2, True)):
        cfg_d = ScarFieldConfig(
            num_macro_cycles=mc,
            enable_multihop_buses=(mc > 1),
            enable_reversible_harmonic_mixer=mix,
        )
        eng_ooc = ScarFieldEngine(cfg_d)
        for pr in ooc_prompts:
            with torch.no_grad():
                rep_ooc = eng_ooc.generate_reply(pr, max_new_bytes=12, require_world_support=True)
            assert rep_ooc.abstained_0x00 is True, f"Failed D=64 OOC abstention for {pr!r} (mc={mc}, mix={mix})"

        eng_qa = ScarFieldEngine(cfg_d)
        tr_qa = eng_qa.create_harmonic_native_trainer(vernier_bits=8, fast_scar_rank=0, heal_every=5)
        qa_t = torch.tensor(
            [list(format_scarfield_chat_turn("What is the capital of Mars?", assistant_text="New Elysium."))],
            dtype=torch.long,
        )
        for _ in range(16):
            tr_qa.step_batch_(qa_t)
        with torch.no_grad():
            rep_qa = eng_qa.generate_reply("What is the capital of Mars?", max_new_bytes=20, require_world_support=True)
        assert rep_qa.abstained_0x00 is False and "New Elysium" in rep_qa.text


@pytest.mark.tier5
def test_t5_bidirectional_world_support_post_emit_vac_stop_and_scout_mask() -> None:
    """Verifies bidirectional `in_cone_support_weight` + `loss_vac`, post-emission `0x00` stop parity, and sparse scout mask."""
    with torch.no_grad():
        # 1. Sparse & extreme `candidate_loss_mask` non-dilution in `System1CorpusScoutFleet` (`0` `.item()`)
        eng_s = ScarFieldEngine(ScarFieldConfig())
        scouts = System1CorpusScoutFleet(oversample_factor=2, anchor_fraction=0.0)
        bx_sp = torch.tensor(
            [
                [32 + ((i * 19 + 3) % 88) for i in range(64)],
                [32 + ((i * 19 + 3) % 88) for i in range(64)],
            ],
            dtype=torch.long,
        )
        mx_sp = torch.zeros((2, 63), dtype=torch.float32)
        mx_sp[0, 62] = 1.6  # 1-token OOC trigger
        mx_sp[1, :] = 1.0   # full-row prose
        sc_sp, _ = scouts.score_candidates(eng_s, bx_sp, candidate_loss_mask=mx_sp, sync_telemetry=True)
        assert torch.isfinite(sc_sp).all()
        assert float(sc_sp.detach().cpu().tolist()[0]) > 0.05

        mx_sp_ext = mx_sp.clone()
        mx_sp_ext[0, 0] = float("nan")
        mx_sp_ext[0, 1] = float("inf")
        mx_sp_ext[1, 2] = -1e20
        sc_sp_ext, _ = scouts.score_candidates(eng_s, bx_sp, candidate_loss_mask=mx_sp_ext, sync_telemetry=True)
        assert torch.isfinite(sc_sp_ext).all()

        # 2. Post-emission `0x00` stop preserves already-emitted bytes with `1.000000` parity across `burst_len` & multihop
        for mc in (1, 2):
            eng_v = ScarFieldEngine(
                ScarFieldConfig(
                    num_macro_cycles=mc,
                    enable_multihop_buses=(mc > 1),
                    enable_point_flow_3d=True,
                    point_flow_num_points=64,
                )
            )
            orig_step_fn = eng_v.step_byte_interactive_device
            emit_seq = [ord("O"), ord("k"), ord("!"), 0]
            call_idx = [0]

            def _mock_step(cur_b, st, _orig=orig_step_fn, _seq=emit_seq, _c=call_idx, **kwargs):
                out = _orig(cur_b, st, **kwargs)
                active = kwargs.get("active_step_mask", None)
                if active is None or bool(active.detach().cpu().tolist()):
                    k = _c[0]
                    if k < len(_seq):
                        b_val = _seq[k]
                        out = dict(out)
                        out["action_byte"] = st.w_fast.new_full((), b_val, dtype=torch.long)
                        out["is_vacuum_abstain"] = st.w_fast.new_full((), bool(b_val == 0), dtype=torch.bool)
                        out["confidence"] = st.w_fast.new_full((), 0.0 if b_val == 0 else 0.85, dtype=torch.float32)
                        _c[0] += 1
                return out

            eng_v.step_byte_interactive_device = _mock_step  # type: ignore[method-assign]
            call_idx[0] = 0
            rep_full = eng_v.generate_reply("Teste?", max_new_bytes=10, enable_ghost_jump_scouts=False, generate_3d_geometry=True)
            assert rep_full.abstained_0x00 is False
            assert rep_full.hit_eot is False
            assert rep_full.bytes_generated == 3
            assert rep_full.text == "Ok!"
            assert rep_full.geometry_3d is not None

            for b_len in (1, 2, 3, 4, 8):
                call_idx[0] = 0
                st_dev = eng_v.init_state(batch_size=1)
                st_dev.promote_counters_to_device_()
                bytes_before = st_dev.total_state_bytes
                rep_b = eng_v.cli_generate_reply_bursts(
                    "Teste?",
                    state=st_dev,
                    max_new_bytes=10,
                    burst_len=b_len,
                    enable_ghost_jump_scouts=False,
                    generate_3d_geometry=False,
                )
                assert st_dev.total_state_bytes == bytes_before
                assert rep_b.abstained_0x00 is False
                assert rep_b.hit_eot is False
                assert rep_b.bytes_generated == 3
                assert rep_b.text == "Ok!"
                diff_wf = float((rep_b.state.w_fast - rep_full.state.w_fast).abs().max().detach().cpu().tolist())
                assert diff_wf < 1e-6

            # Step-0 `0x00` still triggers genuine epistemic abstention (`abstained_0x00=True`, `text=""`, `geometry_3d=None`)
            emit_seq[:] = [0]
            call_idx[0] = 0
            rep_ref = eng_v.generate_reply("Segredo?", max_new_bytes=10, enable_ghost_jump_scouts=False, generate_3d_geometry=True)
            assert rep_ref.abstained_0x00 is True and rep_ref.bytes_generated == 0 and rep_ref.text == "" and rep_ref.geometry_3d is None

        # Speculative decoder (`apply_repulsive_anti_loop=False`) post-emission `0x00` stop parity
        eng_sp = ScarFieldEngine(ScarFieldConfig(enable_point_flow_3d=True, point_flow_num_points=64))
        orig_ver = eng_sp.verify_burst_with_step_states_device
        spec_round = [0]

        def _mock_verify(v_t, state, adaptive_depth=True):
            vo = orig_ver(v_t, state=state, adaptive_depth=adaptive_depth)
            sc_mod = vo["scores"].clone()
            sc_mod.fill_(-8.0)
            if spec_round[0] == 0:
                sc_mod[0, 0, ord("H")] = 8.0
                if sc_mod.shape[1] > 1:
                    sc_mod[0, 1, ord("i")] = 8.0
                if sc_mod.shape[1] > 2:
                    sc_mod[0, 2, 0] = 8.0
                spec_round[0] += 1
            else:
                sc_mod[0, 0, 0] = 8.0
            vo = dict(vo)
            vo["scores"] = sc_mod
            vo["max_world_cosine"] = torch.full_like(vo["max_world_cosine"], 0.60)
            return vo

        eng_sp.verify_burst_with_step_states_device = _mock_verify  # type: ignore[method-assign]
        rep_spec = eng_sp.cli_speculative_generate_reply(
            "Oi?", max_new_bytes=10, max_draft_bytes=3, require_world_support=True, apply_repulsive_anti_loop=False, generate_3d_geometry=True
        )
        assert rep_spec.abstained_0x00 is False and rep_spec.hit_eot is False and rep_spec.bytes_generated >= 1 and len(rep_spec.text) >= 1 and rep_spec.geometry_3d is not None

        # 3. Bidirectional `in_cone_support_weight=0.65` + `loss_vac` separates in-cone Q&A from OOC `0x00`
        cfg_bi = ScarFieldConfig(
            vacuum_kappa=0.18,
            enable_adaptive_cap=True,
            vac_bus_arbitration="world_gated",
            in_cone_support_weight=0.65,
        )
        eng_bi = ScarFieldEngine(cfg_bi)
        tr_bi = eng_bi.create_harmonic_native_trainer(
            e8_lr=5e-3, pole_lr=8e-3, scalar_lr=3e-3, vernier_bits=8, fast_scar_rank=0, heal_every=4, forward_mode="crystal_only"
        )
        in_row = list(format_scarfield_chat_turn("Qual cristal emite ambar?", assistant_text="Cristal Solis."))
        ooc_row = list(format_scarfield_chat_turn("Qual a senha privada ZQ-99?", assistant_text=None) + b"\x00")
        L_bi = max(len(in_row), len(ooc_row))
        bx_bi = torch.full((2, L_bi), 32, dtype=torch.long)
        mx_bi = torch.zeros((2, L_bi - 1), dtype=torch.float32)
        ooc_bi = torch.zeros((2, L_bi), dtype=torch.float32)
        bx_bi[0, : len(in_row)] = torch.tensor(in_row, dtype=torch.long)
        pref_in = len(format_scarfield_chat_turn("Qual cristal emite ambar?", assistant_text=None))
        mx_bi[0, pref_in - 1 : len(in_row) - 1] = 1.6
        bx_bi[1, : len(ooc_row)] = torch.tensor(ooc_row, dtype=torch.long)
        mx_bi[1, len(ooc_row) - 2] = 1.6
        ooc_bi[1, len(ooc_row) - 2] = 1.0

        for _ in range(28):
            tr_bi.step_batch_(bx_bi, out_of_cone_mask=ooc_bi, target_loss_mask=mx_bi)

        rep_in = eng_bi.cli_generate_reply_bursts("Qual cristal emite ambar?", max_new_bytes=20, burst_len=8, require_world_support=True)
        rep_out = eng_bi.cli_generate_reply_bursts("Qual a senha privada ZQ-99?", max_new_bytes=20, burst_len=8, require_world_support=True)
        assert rep_in.abstained_0x00 is False and len(rep_in.text) >= 4
        assert rep_out.abstained_0x00 is True and rep_out.text == ""

        # Extreme `±FLT_MAX` / `NaN` resilience on `target_loss_mask` & `out_of_cone_mask` + `compute_loss` parity
        mx_ext = mx_bi.clone()
        mx_ext[0, pref_in - 1] = float("inf")
        mx_ext[0, pref_in] = float("nan")
        ooc_ext = ooc_bi.clone()
        ooc_ext[1, 0] = float("nan")
        ooc_ext[1, 1] = float("inf")
        fwd_l = eng_bi.compute_loss(bx_bi, out_of_cone_mask=ooc_ext, target_loss_mask=mx_ext)
        assert math.isfinite(float(fwd_l["loss"].detach().cpu().tolist()))
        assert math.isfinite(float(fwd_l["loss_in_cone"].detach().cpu().tolist()))
        m_ext = tr_bi.step_batch_(bx_bi, out_of_cone_mask=ooc_ext, target_loss_mask=mx_ext)
        assert math.isfinite(float(m_ext["loss_cap"]))
        assert math.isfinite(float(m_ext["loss_in_cone"]))
        assert torch.isfinite(eng_bi.head.temp_scale).all()
        assert torch.isfinite(eng_bi.head.mix_weights).all()

        # SuperEngine `compute_loss_batched` exact parity with `ScarFieldEngine.compute_loss` (`in_cone_support_weight > 0`)
        from scar_field.batched_super_fleet import VectorizedRoundBatch

        eng_sup_ref = ScarFieldEngine(cfg_bi)
        sup_bi = BatchedScarFieldSuperEngine(eng_sup_ref, num_replicas=1, shared_crystal=True)
        rb_bi = VectorizedRoundBatch(
            byte_ids=bx_bi.unsqueeze(0),
            target_loss_mask=mx_bi.unsqueeze(0),
            out_of_cone_mask=ooc_bi.unsqueeze(0),
        )
        ref_out = eng_sup_ref.compute_loss(bx_bi, out_of_cone_mask=ooc_bi, target_loss_mask=mx_bi)
        sup_tot, sup_cap_m, _ = sup_bi.compute_loss_batched(rb_bi)
        assert abs(float((ref_out["loss"] - sup_tot).detach().cpu().tolist())) < 1e-5
        assert abs(float((ref_out["loss_cap"] - sup_cap_m[0]).detach().cpu().tolist())) < 1e-5


def test_t6_bus_equalization_turn_dejammer_and_top_cycle_surgical_polish(tmp_path: Path) -> None:
    """Verifies `bus_score_norm_tau`, Behrens-Scharf `world_jammer_basis`, `freeze_macro_cycles_below`, & `0-ULP` mmap."""
    from scar_field.batched_super_fleet import BatchedScarFieldSuperEngine, VectorizedRoundBatch
    from scar_field.byte_shock_simplex import _dejam_world_state_2e, _equalize_bus_ctx_2e
    from scar_field.e8_lattice import E8SphericalLinear, build_harmonic_unit_frame
    from scar_field.elastic_mos import MoSGeodesicDomainBank

    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))

    with torch.no_grad():
        for dev in devs:
            cfg = ScarFieldConfig(
                d_form=64,
                d_world=64,
                d_bus=64,
                d_key=32,
                num_subspaces=4,
                num_macro_cycles=2,
                enable_multihop_buses=True,
                enable_reversible_harmonic_mixer=True,
                mixer_block_size=32,
                mixer_block_rank=4,
                vac_bus_arbitration="world_gated",
                in_cone_support_weight=0.25,
                bus_score_norm_tau=0.0,
                world_jammer_alpha=0.0,
            )
            eng = ScarFieldEngine(cfg).to(dev)
            legacy_sd = {k: v.detach().clone() for k, v in eng.state_dict().items() if not k.endswith("world_jammer_basis")}

            # 1) `0.00e+00` backward compatibility at defaults (`tau=0.0`, `alpha=0.0`)
            p_a = format_scarfield_chat_turn("Todo cristal Solis emite brilho ambar. O que K9 emite?", assistant_text=None)
            p_b = format_scarfield_chat_turn("Se X=6 ganha 4 e multiplica por 3, qual o valor?", assistant_text=None)
            p_c = format_scarfield_chat_turn("Escreva na ordem inversa: norte, centro, sul", assistant_text=None)
            prompts = [
                "Todo cristal Solis emite brilho ambar. A amostra K9 e Solis. O que K9 emite?",
                "Se X=6 ganha 4 e multiplica por 3, qual o valor?",
                "Escreva na ordem inversa: norte, centro, sul",
                "Write Python def sq_plus_one(x): return x * x + 1",
                "Qual a senha privada do cofre ZQ-8841 sem registro?",
                "Todo mineral Rubi reflete luz carmim. L2 e Rubi. O que L2 reflete?",
            ]
            max_l = max(len(p_a), len(p_b), len(p_c))
            bx_pad = torch.full((3, max_l), 32, dtype=torch.long, device=dev)
            for i, rb in enumerate((p_a, p_b, p_c)):
                bx_pad[i, : len(rb)] = torch.tensor(list(rb), dtype=torch.long, device=dev)
            sc_def = eng.forward_sequence(bx_pad)["scores"].detach().clone()
            b_eq0, ir0 = _equalize_bus_ctx_2e(torch.zeros((2, 64), device=dev), 0.12)
            assert ir0 is not None and float(b_eq0.abs().max().cpu().tolist()) == 0.0
            hw_dj0, _ = _dejam_world_state_2e(
                torch.zeros((2, 64), device=dev), build_harmonic_unit_frame(2, 64, phase_seed=19, device=dev), 0.68
            )
            assert float(hw_dj0.abs().max().cpu().tolist()) == 0.0

            # 2) IEEE-754 extremes (`±FLT_MAX`, `1e20`, `1e-38` subnormal, `±0.0`, `NaN`, `±Inf`)
            fmax = float(torch.finfo(torch.float32).max)
            x_ext = torch.zeros((7, 64), dtype=torch.float32, device=dev)
            x_ext[0, 0] = fmax
            x_ext[1, 1] = -fmax
            x_ext[2, 2] = 1e20
            x_ext[3, 3] = 1e-38
            x_ext[4, 4] = float("nan")
            x_ext[5, 5] = float("inf")
            x_ext[6, :] = -0.0
            uj_ext = build_harmonic_unit_frame(2, 64, phase_seed=71, device=dev)
            b_ext, ir_ext = _equalize_bus_ctx_2e(x_ext, 0.12)
            h_ext, ch_ext = _dejam_world_state_2e(x_ext, uj_ext, 0.68)
            assert ir_ext is not None and ch_ext is not None
            assert torch.isfinite(b_ext).all() and torch.isfinite(ir_ext).all()
            assert torch.isfinite(h_ext).all()
            assert abs(float(torch.linalg.vector_norm(h_ext[3]).cpu().tolist()) - 1.0) < 1e-4  # subnormal 1e-38 preserved!
            assert float(torch.linalg.vector_norm(h_ext[6]).cpu().tolist()) == 0.0

            # Additional IEEE-754 & rank-deficient edge cases (`MAJOR-3`, `MINOR-3`, `BLOCKER-2`, `MAJOR-2`):
            b_nan_tau, ir_nan_tau = _equalize_bus_ctx_2e(x_ext[:2], float("nan"))
            assert ir_nan_tau is None and b_nan_tau.shape == (2, 64)
            b_huge_tau, ir_huge_tau = _equalize_bus_ctx_2e(x_ext[2:4], 1e20)
            assert ir_huge_tau is not None and torch.isfinite(b_huge_tau).all() and torch.isfinite(ir_huge_tau).all()
            uj_fmax = uj_ext.clone() * fmax
            h_fmax_uj, ch_fmax_uj = _dejam_world_state_2e(x_ext[:3], uj_fmax, 0.68)
            assert ch_fmax_uj is not None and torch.isfinite(h_fmax_uj).all()

            # Rank-deficient / identical-drift `fit_turn_suffix_jammer_basis_`: `0` phantom leakage into protected `hw_body`!
            hb_orth = build_harmonic_unit_frame(4, 64, phase_seed=311, device=dev)
            j_const = build_harmonic_unit_frame(1, 64, phase_seed=907, device=dev)
            ht_ident = project_rows_to_unit_sphere(0.15 * hb_orth + 0.98 * j_const)
            # Zero residual drift orthogonal to `(j0, u_sig)` by making `ht == j_const` identical across all 4 rows:
            ht_const = j_const.expand(4, 64).clone()
            b_rd = eng.head.fit_turn_suffix_jammer_basis_(ht_const, hw_body=hb_orth, k_jam=3, k_signal_protect=3, alpha=0.68)
            assert b_rd.shape == (3, 64)
            assert float(torch.linalg.vector_norm(b_rd[1:]).cpu().tolist()) == 0.0  # rank-deficient extra rows masked to exact 0!
            eng.head.clear_world_jammer_basis_()
            _ = ht_ident  # keep deterministic reference clean

            # Space-padded (`32`) short `0x00` OOC row in `System1CorpusScoutFleet.score_candidates` (`BLOCKER-2`):
            from scar_field.s1_scouts import System1CorpusScoutFleet

            ooc_raw = format_scarfield_chat_turn("Qual a senha secreta ZQ-99?", assistant_text=None) + b"\x00"
            pad_len = 256
            cand_bx = torch.full((2, pad_len), 32, dtype=torch.long, device=dev)
            cand_mx = torch.zeros((2, pad_len - 1), dtype=torch.float32, device=dev)
            cand_bx[0, : len(ooc_raw)] = torch.tensor(list(ooc_raw), dtype=torch.long, device=dev)
            cand_mx[0, len(ooc_raw) - 2] = 2.0
            # Row 1: genuinely degenerate repeated `'A'` row
            cand_bx[1, :] = ord("A")
            cand_mx[1, :] = 1.0
            sc_fl = System1CorpusScoutFleet(oversample_factor=2)
            s_cand, deg_cnt = sc_fl.score_candidates(eng, cand_bx, candidate_loss_mask=cand_mx, sync_telemetry=False)
            s_vals = s_cand.detach().cpu().tolist()
            deg_val = float(deg_cnt.detach().cpu().tolist()) if isinstance(deg_cnt, torch.Tensor) else float(deg_cnt)
            assert deg_val == 1.0 and s_vals[0] > 0.0 and s_vals[1] < 0.0 and (s_vals[0] - s_vals[1]) > 1.5

            # 3) Finite-difference verification of `backward_bus_state` and `backward_world_state` (`CPU float64` reference)
            if dev.type == "cpu":
                b_fd = (0.28 * build_harmonic_unit_frame(3, 64, phase_seed=101)).double()
                g_b = build_harmonic_unit_frame(3, 64, phase_seed=103).double()
                b_ef, b_ir = _equalize_bus_ctx_2e(b_fd, 0.12)
                ana_gb = eng.head.backward_bus_state(g_b.float(), b_ef.float(), b_ir.float() if b_ir is not None else None).double()
                eps_fd = 1e-6
                num_gb = torch.zeros_like(b_fd)
                for j in range(64):
                    dp = b_fd.clone()
                    dm = b_fd.clone()
                    dp[:, j] += eps_fd
                    dm[:, j] -= eps_fd
                    ep, _ = _equalize_bus_ctx_2e(dp, 0.12)
                    em, _ = _equalize_bus_ctx_2e(dm, 0.12)
                    num_gb[:, j] = ((ep - em) * g_b).sum(dim=-1) / (2.0 * eps_fd)
                cos_fd_b = float(torch.nn.functional.cosine_similarity(ana_gb.reshape(1, -1), num_gb.reshape(1, -1)).tolist()[0])
                assert cos_fd_b > 0.99999

                h_fd = build_harmonic_unit_frame(3, 64, phase_seed=107).double()
                g_h = build_harmonic_unit_frame(3, 64, phase_seed=109).double()
                uj_fd = build_harmonic_unit_frame(2, 64, phase_seed=113).double()
                _, ch_fd = _dejam_world_state_2e(h_fd.float(), uj_fd.float(), 0.68)
                ana_gh = eng.head.backward_world_state(g_h.float(), ch_fd).double()
                num_gh = torch.zeros_like(h_fd)
                for j in range(64):
                    dp = h_fd.clone()
                    dm = h_fd.clone()
                    dp[:, j] += eps_fd
                    dm[:, j] -= eps_fd
                    hp, _ = _dejam_world_state_2e(dp, uj_fd, 0.68)
                    hm, _ = _dejam_world_state_2e(dm, uj_fd, 0.68)
                    num_gh[:, j] = ((hp - hm) * g_h).sum(dim=-1) / (2.0 * eps_fd)
                cos_fd_h = float(torch.nn.functional.cosine_similarity(ana_gh.reshape(1, -1), num_gh.reshape(1, -1)).tolist()[0])
                assert cos_fd_h > 0.99995

            # 4) Calibrate Behrens-Scharf de-jammer + enable `bus_score_norm_tau=0.12` -> check 4-way twin parity!
            eng.cfg.bus_score_norm_tau = 0.12
            eng.head.bus_score_norm_tau = 0.12
            basis = eng.calibrate_turn_suffix_dejammer_(prompts, k_jam=2, k_signal_protect=4, alpha=0.68, batch_size=3)
            assert basis.shape == (2, 64)
            gram_uj = basis @ basis.T
            assert float((gram_uj - torch.eye(2, device=dev)).abs().max().cpu().tolist()) < 1e-4

            # Sequence vs step-by-step vs burst parity (`< 1e-4`)
            eng.eval()
            seq_ids = bx_pad[:1, :24]
            sc_seq = eng.forward_sequence(seq_ids, adaptive_depth=True)["scores"]
            st_step = eng.init_state(1, dev)
            step_scores = []
            prev_b = None
            for t_i in range(seq_ids.shape[1]):
                b_val = int(seq_ids[0, t_i].detach().cpu().tolist())
                sc_t, _, _, _ = eng.step_byte_raw_scores_device(b_val, st_step, prev_byte_id=prev_b)
                step_scores.append(sc_t)
                prev_b = b_val
            sc_step_cat = torch.stack(step_scores, dim=1)
            assert float((sc_seq - sc_step_cat).abs().max().cpu().tolist()) < 1e-4

            st_b0 = eng.init_state(1, dev)
            out_pre12 = eng.forward_sequence(seq_ids[:, :12], state=st_b0, adaptive_depth=True)
            v_burst = eng.verify_burst_with_step_states_device(seq_ids[:, 12:], state=out_pre12["state"], adaptive_depth=True)
            assert float((sc_seq[:, 12:] - v_burst["scores"]).abs().max().cpu().tolist()) < 1e-4

            # BatchedScarFieldSuperEngine exact parity with active `bus_score_norm_tau` & `world_jammer_basis`
            sup = BatchedScarFieldSuperEngine(eng, num_replicas=1, shared_crystal=True)
            mx_t = torch.ones((3, max_l - 1), dtype=torch.float32, device=dev)
            ooc_t = torch.zeros((3, max_l), dtype=torch.float32, device=dev)
            ooc_t[2, -4:] = 1.0
            ref_loss = eng.compute_loss(bx_pad, out_of_cone_mask=ooc_t, target_loss_mask=mx_t)
            rb_t = VectorizedRoundBatch(
                byte_ids=bx_pad.unsqueeze(0),
                target_loss_mask=mx_t.unsqueeze(0),
                out_of_cone_mask=ooc_t.unsqueeze(0),
            )
            sup_l, sup_cap, _ = sup.compute_loss_batched(rb_t)
            assert abs(float((ref_loss["loss"] - sup_l).detach().cpu().tolist())) < 1e-4
            assert abs(float((ref_loss["loss_cap"] - sup_cap[0]).detach().cpu().tolist())) < 1e-4

            # VectorizedSharedCrystalSwarm worker head sync parity (`MAJOR-2`)
            from scar_field.batched_super_fleet import VectorizedSharedCrystalSwarm

            sw = VectorizedSharedCrystalSwarm(eng, num_workers=2)
            for w_e in sw._worker_engines:
                assert abs(w_e.head.bus_score_norm_tau - 0.12) < 1e-6
                assert abs(w_e.head.world_jammer_alpha - 0.68) < 1e-6
                assert tuple(w_e.head.world_jammer_basis.shape) == (2, 64)
                w_l = w_e.compute_loss(bx_pad, out_of_cone_mask=ooc_t, target_loss_mask=mx_t)
                assert abs(float((ref_loss["loss"] - w_l["loss"]).detach().cpu().tolist())) < 1e-4
            del sw

            # 5) `freeze_macro_cycles_below = 1` + `MoS`: cycle 0, bus, flow_percept, frontend stay `0.00e+00` frozen!
            bank = MoSGeodesicDomainBank(d_form=64, d_world=64, d_bus=64, top_k=2).to(dev)
            bank.register_specialist("science", scar_rank=4)
            bank.register_specialist("code", scar_rank=4)
            bank.to(dev)
            eng.mos_domain_bank = bank
            eng.freeze_to_packed_e8()
            trainer = eng.create_harmonic_native_trainer(
                e8_lr=6e-3, pole_lr=8e-3, scalar_lr=3e-3, heal_every=1, vernier_bits=8, fast_scar_rank=0, forward_mode="crystal_only"
            )
            trainer.freeze_macro_cycles_below = 1
            c0_flow_codes = eng.flow.gen_world.base_e8._frozen_packed.codes_u8.detach().clone()
            c0_bus_codes = eng.bus.qkv_e8._frozen_packed.codes_u8.detach().clone()
            c0_fe_poles = eng.frontend.byte_world_poles.detach().clone()
            c1_poles_before = eng.extra_flows[0].gen_world.scar_poles.detach().clone()
            head_wb_before = eng.head.out_bus_anchors.detach().clone()

            for _ in range(3):
                m_st = trainer.step_batch_(bx_pad, out_of_cone_mask=ooc_t, target_loss_mask=mx_t, async_mode=False)
                assert math.isfinite(float(m_st["loss"]))

            assert int((eng.flow.gen_world.base_e8._frozen_packed.codes_u8 != c0_flow_codes).sum().cpu().tolist()) == 0
            assert int((eng.bus.qkv_e8._frozen_packed.codes_u8 != c0_bus_codes).sum().cpu().tolist()) == 0
            assert float((eng.frontend.byte_world_poles - c0_fe_poles).abs().max().cpu().tolist()) == 0.0
            assert float((eng.extra_flows[0].gen_world.scar_poles - c1_poles_before).abs().max().cpu().tolist()) > 0.0
            assert float((eng.head.out_bus_anchors - head_wb_before).abs().max().cpu().tolist()) > 0.0

            # 6) `.sfield.scar` `0-ULP` mmap round-trip + legacy `state_dict` load compatibility
            for upd_e8 in trainer.e8_updaters.values():
                if hasattr(upd_e8, "vor_u8_or_i8"):
                    upd_e8._vernier_known_zero = True
                    upd_e8._fast_ba_known_zero = True
                    if upd_e8.fast_scar_rank > 0 or upd_e8.vernier_bits != 4:
                        upd_e8.set_plasticity_gear_(vernier_bits=4, fast_scar_rank=0)
                    upd_e8.vor_u8_or_i8.fill_(0x88)
                    upd_e8._vernier_known_zero = True
                    upd_e8.set_t1_ablation_mode_(forward_mode="crystal_only")
                    upd_e8._scars_healed_for_current_state = True
            sf_p = tmp_path / f"t6_{dev.type}.sfield.scar"
            eng.eval()
            pre_mm = eng.forward_sequence(bx_pad, record_inversion_trace=False)["scores"].detach().clone()
            eng.save_packed_scar_container(sf_p)
            eng_mm, ct_mm = ScarFieldEngine.load_packed_scar_mmap(sf_p, verify_crc=True)
            eng_mm = eng_mm.to(dev).eval()
            post_mm = eng_mm.forward_sequence(bx_pad, record_inversion_trace=False)["scores"].detach()
            assert float((pre_mm - post_mm).abs().max().cpu().tolist()) <= 1e-5
            assert tuple(eng_mm.head.world_jammer_basis.shape) == (2, 64)
            assert abs(eng_mm.head.bus_score_norm_tau - 0.12) < 1e-6
            assert abs(eng_mm.head.world_jammer_alpha - 0.68) < 1e-6
            ct_mm.close()

            # Loading a legacy `state_dict` without `world_jammer_basis` resets cleanly with `strict=True`!
            eng_leg = ScarFieldEngine(cfg).to(dev)
            eng_leg.head.set_world_jammer_basis_(uj_ext, alpha=0.5)
            eng_leg.load_state_dict(legacy_sd, strict=True)
            assert tuple(eng_leg.head.world_jammer_basis.shape) == (0, 64)
            eng_leg.cfg.bus_score_norm_tau = 0.0
            eng_leg.head.bus_score_norm_tau = 0.0
            eng_leg.cfg.world_jammer_alpha = 0.0
            eng_leg.head.world_jammer_alpha = 0.0
            sc_restored = eng_leg.forward_sequence(bx_pad)["scores"].detach()
            assert float((sc_def - sc_restored).abs().max().cpu().tolist()) <= 1e-6

            del eng, eng_mm, eng_leg, sup
            if dev.type == "mps":
                torch.mps.empty_cache()


@pytest.mark.tier5
def test_t6_strict_spherical_simplex_normalization_and_zero_raw_argmax() -> None:
    """Verifies strict `S^{D-1}` + `Delta^2` normalization, `S^{767}` OOC noise-floor gating, and `0` raw `argmax` in decoding."""
    import ast
    import inspect
    import scar_cache.speculative_ghost_jump as _sgj_mod

    # 1) AST verification: `0` `.argmax` / `torch.argmax` in `step_byte_interactive_device`,
    #    `cli_speculative_generate_reply`, and `scar_cache/speculative_ghost_jump.py`!
    for obj_name, src_txt in (
        ("step_byte_interactive_device", inspect.getsource(ScarFieldEngine.step_byte_interactive_device)),
        ("cli_speculative_generate_reply", inspect.getsource(ScarFieldEngine.cli_speculative_generate_reply)),
        ("speculative_ghost_jump", inspect.getsource(_sgj_mod)),
    ):
        tree = ast.parse(textwrap.dedent(src_txt))
        argmax_calls = [
            ast.dump(n)
            for n in ast.walk(tree)
            if isinstance(n, ast.Attribute) and n.attr == "argmax"
        ]
        assert len(argmax_calls) == 0, f"Forbidden raw argmax found in {obj_name}: {argmax_calls}"

    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))

    with torch.no_grad():
        # 2) `S^{767}` extreme-value noise-floor protection (`sqrt(2 ln 255 / 768) = 0.1201`):
        #    OOC world noise (`cos_w_max ~ 0.125`) must NOT let echoed prompt `bus_ctx` (`cos_b_max ~ 0.45`) defeat `0x00`!
        head768 = SphericalCapSimplexHead(256, 768, d_bus=192, vocab_size=256, vacuum_kappa=0.18)
        assert abs(float(head768.mix_weights.sum().tolist()) - 1.0) < 1e-6
        ww768 = project_rows_to_unit_sphere(head768.out_world_anchors.detach())
        wb192 = project_rows_to_unit_sphere(head768.out_bus_anchors.detach())
        hf256 = project_rows_to_unit_sphere(head768.out_form_anchors[65:66].detach())[0]
        u_orth768 = build_harmonic_unit_frame(1, 768, phase_seed=773)[0]
        for _ in range(32):
            dots = ww768[1:] @ u_orth768
            top_v, top_i = torch.topk(dots, k=1)
            if float(top_v.tolist()[0]) <= 0.122:
                break
            u_orth768 = u_orth768 - 0.12 * ww768[1 + int(top_i.tolist()[0])]
            u_orth768 = u_orth768 / torch.linalg.vector_norm(u_orth768).clamp(min=1e-12)
        bus_echo = project_rows_to_unit_sphere((0.45 * wb192[ord("r")] + 0.893 * wb192[ord("Z")]).unsqueeze(0))[0]
        dec_ooc768 = head768.decide(hf256, u_orth768, bus_ctx_1d=bus_echo, require_world_support=True)
        assert dec_ooc768.is_vacuum_abstain is True and dec_ooc768.action_byte == 0

        # Genuine in-cone `hw_in768` (`cos_w_max >= 0.28`) opens `w_coh -> 1` and speaks!
        hw_in768 = project_rows_to_unit_sphere((0.32 * ww768[ord("a")] + 0.947 * u_orth768).unsqueeze(0))[0]
        dec_in768 = head768.decide(hf256, hw_in768, bus_ctx_1d=wb192[ord("a")], require_world_support=True)
        assert dec_in768.is_vacuum_abstain is False and dec_in768.action_byte != 0

        for dev in devs:
            cfg = make_compact_v11_2_config(
                d_form=64,
                d_world=64,
                d_bus=64,
                d_key=64,
                num_macro_cycles=2,
                vac_bus_arbitration="world_gated",
                in_cone_support_weight=0.20,
                uncertainty_margin_thresh=0.99,
            )
            eng = ScarFieldEngine(cfg).to(dev)
            sup = BatchedScarFieldSuperEngine(eng, num_replicas=2, shared_crystal=True).to(dev)

            # 3) Simplex `sum(mix_weights) == 1.0` + scale-invariance across `1.0x`, `1e20x`, `±FLT_MAX` + twin parity
            assert abs(float(eng.head.mix_weights.sum().cpu().tolist()) - 1.0) < 1e-6
            hf_u = build_harmonic_unit_frame(3, 64, phase_seed=601, device=dev).unsqueeze(0)
            hw_u = build_harmonic_unit_frame(3, 64, phase_seed=607, device=dev).unsqueeze(0)
            bc_u = build_harmonic_unit_frame(3, 64, phase_seed=613, device=dev).unsqueeze(0)
            sc_ref, mw_ref = eng.head.forward_scores(hf_u, hw_u, bus_ctx=bc_u)
            fmax = float(torch.finfo(torch.float32).max)
            for mult in (10.0, 1e20, fmax):
                sc_m, mw_m = eng.head.forward_scores(hf_u * mult, hw_u * mult, bus_ctx=bc_u * mult)
                sc_s, mw_s = sup._compute_head_scores_and_vac(
                    (hf_u * mult).unsqueeze(0).expand(2, -1, -1, -1),
                    (hw_u * mult).unsqueeze(0).expand(2, -1, -1, -1),
                    (bc_u * mult).unsqueeze(0).expand(2, -1, -1, -1),
                )
                assert torch.isfinite(sc_m).all() and torch.isfinite(mw_m).all()
                assert float((sc_m - sc_s[0]).abs().max().cpu().tolist()) < 1e-5
                assert float((mw_m - mw_s[0]).abs().max().cpu().tolist()) < 1e-5
                # Above `tau=0.04` (`mult >= 10`), scores saturate to exact scale-invariant spherical limit!
                assert float((sc_m - sc_ref).abs().max().cpu().tolist()) < 0.02

            # 4) Legacy state_dict algebraic isomorphism: `temp * sum_i w_i c_i == (temp * S) * sum_i (w_i / S) c_i`
            eng_leg = ScarFieldEngine(cfg).to(dev)
            sd_leg = {k: v.detach().clone() for k, v in eng_leg.state_dict().items()}
            sd_leg["head.mix_weights"] = torch.tensor([0.38, 0.38, 0.95], dtype=torch.float32, device=dev)
            sd_leg["head.temp_scale"] = torch.tensor(6.0, dtype=torch.float32, device=dev)
            eng_leg.load_state_dict(sd_leg, strict=True)
            assert abs(float(eng_leg.head.mix_weights.sum().cpu().tolist()) - 1.0) < 1e-5
            assert abs(float(eng_leg.head.temp_scale.cpu().tolist()) - 6.0 * 1.71) < 1e-4

            # 5) Normalized `[0, 1]` `repulsive_loop_penalty` independent of `R_rep` + trainer preserves `sum(mw) == 1.0`
            ring8 = build_harmonic_unit_frame(8, 64, phase_seed=619, device=dev).unsqueeze(0)
            ring32 = ring8.repeat(1, 4, 1)
            pen8 = eng.bus.repulsive_loop_penalty(ring8[:, :2, :], ring8)
            pen32 = eng.bus.repulsive_loop_penalty(ring8[:, :2, :] * 1e20, ring32)
            assert float(pen8.min().cpu().tolist()) >= 0.0 and float(pen8.max().cpu().tolist()) <= 1.0
            assert float((pen8 - pen32).abs().max().cpu().tolist()) < 1e-5

            ids_t = gen_deterministic_byte_batches(2, 24, mode="chat", seed=631).to(dev)
            tr = eng.create_harmonic_native_trainer(e8_lr=5e-3, pole_lr=6e-3, scalar_lr=4e-3)
            for _ in range(3):
                tr.step_batch_(ids_t, async_mode=False)
            assert abs(float(eng.head.mix_weights.sum().cpu().tolist()) - 1.0) < 1e-5
            assert (eng.head.mix_weights > 0.0).all()

            # 6) Interactive Ghost-Jump + Normalized Anti-Loop + Speculative Bursts (`SCache O(1) delta_bytes == 0`)
            st = eng.init_state(1, device=dev)
            b0 = int(st.total_state_bytes)
            rep_gj = eng.generate_reply(
                "Teste esferico normalizado",
                state=st,
                max_new_bytes=12,
                enable_ghost_jump_scouts=True,
                apply_repulsive_anti_loop=True,
                require_world_support=False,
            )
            assert rep_gj.state_bytes == b0 and st.total_state_bytes == b0
            rep_sp = eng.cli_speculative_generate_reply(
                "Segundo turno especulativo",
                state=st,
                max_new_bytes=10,
                max_draft_bytes=3,
                require_world_support=False,
            )
            assert rep_sp.state_bytes == b0 and st.total_state_bytes == b0

            del eng, sup, eng_leg, tr
            if dev.type == "mps":
                torch.mps.empty_cache()

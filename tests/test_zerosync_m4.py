"""Milestone M4 (`ZeroSync_Interactive_Fleets`) unit & adversarial verification suite."""

from __future__ import annotations

import math
from pathlib import Path
import random
from typing import Any, List

import pytest
import torch

from tests.e2e_bottlenecks.conftest import (
    REPO_ROOT,
    assert_driver_memory_bounded,
    cosine_similarity_flat,
    enforce_no_mps_fallback,  # noqa: F401
    make_harmonic_tensor,
    make_structured_utf8_batch,
    mps_device,  # noqa: F401
    parse_watch_hit_counts,
    profile_watch_ops_dispatch,
    scan_all_active_paths_for_syncs,
    scan_files_for_autograd,
    scan_files_for_gaussians,
    scan_files_for_legacy_facades,
)

ACTIVE_PKGS = [
    REPO_ROOT / p
    for p in ("scar_field", "scar_cache", "scar_codec", "scar_native", "mixture_of_scars")
    if (REPO_ROOT / p).exists()
]

M4_OWNED_AND_DISJOINT_PATHS = [
    REPO_ROOT / "scar_field" / "engine.py",
    REPO_ROOT / "scar_cache",
    REPO_ROOT / "scar_field" / "macro_scout_fleet.py",
    REPO_ROOT / "scar_field" / "batched_super_fleet.py",
    REPO_ROOT / "scar_field" / "riemannian_muon.py",
    REPO_ROOT / "scar_field" / "s1_scouts.py",
    REPO_ROOT / "scar_field" / "geodesic_expansion.py",
    REPO_ROOT / "scar_field" / "tabula_rasa_v10_curriculum.py",
]


@pytest.mark.static_ast
def test_m4_ast_zero_sync_autograd_gaussian_legacy_and_conftest_closure() -> None:
    """M4-AST-01: 0 AST sync/autograd/gaussian/legacy hits in M4+disjoint files & 0 M4 exemptions in e2e_r1_r5."""
    from tests.e2e_r1_r5 import conftest as r1_r5_conftest

    assert scan_all_active_paths_for_syncs(M4_OWNED_AND_DISJOINT_PATHS) == []
    assert scan_files_for_autograd(M4_OWNED_AND_DISJOINT_PATHS) == []
    assert scan_files_for_gaussians(M4_OWNED_AND_DISJOINT_PATHS) == []
    assert scan_files_for_legacy_facades(M4_OWNED_AND_DISJOINT_PATHS) == []

    assert scan_files_for_autograd(ACTIVE_PKGS) == []
    assert scan_files_for_gaussians(ACTIVE_PKGS) == []
    assert scan_files_for_legacy_facades(ACTIVE_PKGS) == []

    m4_qualnames = {
        "GhostJumpSpeculativeEngine.generate",
        "ScarFieldEngine.step_byte_raw_scores",
        "ScarFieldEngine.step_byte_interactive",
        "ScarFieldEngine.generate_reply",
        "ScarFieldEngine.invert_reasoning_cycles",
        "System1CorpusScoutFleet.score_candidates",
        "System1CorpusScoutFleet.select_frontier_indices",
    }
    assert m4_qualnames.isdisjoint(set(r1_r5_conftest.DISCLOSED_NON_HOT_QUALNAMES))
    assert len(r1_r5_conftest.DISCLOSED_NON_HOT_FILES) == 0


def test_m4_tsallis15_spherical_cap_no_ftz_edge_cases_and_monotonicity() -> None:
    """M4-CPU-01: `_tsallis15_spherical_cap_no_ftz` handles dims, sparsity, monotonicity & IEEE-754 extremes."""
    from scar_cache.core import _tsallis15_spherical_cap_no_ftz

    # Monotonicity + sparsity
    logits = torch.tensor([[5.0, 4.0, 1.0, -3.0, -10.0], [0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    probs = _tsallis15_spherical_cap_no_ftz(logits, dim=-1)
    assert probs.shape == logits.shape
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-5)
    assert int(torch.argmax(probs[0]).item()) == 0
    assert float(probs[0, -1].item()) == 0.0
    assert torch.allclose(probs[1], torch.full((5,), 0.2), atol=1e-5)

    # Non-last dim & v_dim == 1 & empty
    p_dim0 = _tsallis15_spherical_cap_no_ftz(logits.T, dim=0)
    assert torch.allclose(p_dim0.T, probs, atol=1e-6)
    assert torch.allclose(_tsallis15_spherical_cap_no_ftz(torch.tensor([[3.5]]), dim=-1), torch.ones((1, 1)))
    assert _tsallis15_spherical_cap_no_ftz(torch.zeros((2, 0)), dim=-1).shape == (2, 0)

    # IEEE-754 extremes: +inf, -inf, all -inf, nan, 1e35
    ext = torch.tensor(
        [
            [float("inf"), 1.0, float("-inf")],
            [float("-inf"), float("-inf"), float("-inf")],
            [float("nan"), 1.0, 2.0],
            [1e35, -1e35, 0.0],
        ],
        dtype=torch.float32,
    )
    p_ext = _tsallis15_spherical_cap_no_ftz(ext, dim=-1)
    assert bool(torch.isfinite(p_ext).all())
    assert torch.allclose(p_ext[0], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(p_ext[1], torch.full((3,), 1.0 / 3.0))
    assert torch.allclose(p_ext[2], torch.full((3,), 1.0 / 3.0))
    assert torch.allclose(p_ext[3], torch.tensor([1.0, 0.0, 0.0]))


def test_m4_riemannian_muon_and_curriculum_without_optimizer_or_from_numpy() -> None:
    """M4-CPU-02: `RiemannianMuon` & `BatchedRiemannianMuon` preserve Optimizer API without `torch.optim`; curriculum avoids `from_numpy`."""
    from scar_field.batched_super_fleet import BatchedRiemannianMuon
    from scar_field.e8_lattice import project_rows_to_unit_sphere
    from scar_field.riemannian_muon import RiemannianMuon
    from scar_field.tabula_rasa_v10_curriculum import (
        sample_tabula_rasa_v10_batch,
        sample_tabula_rasa_v10_pretrain_batch,
    )

    cpu_dev = torch.device("cpu")
    p = torch.nn.Parameter(
        project_rows_to_unit_sphere(make_harmonic_tensor((8, 16), seed_phase=0.1, device=cpu_dev)),
        requires_grad=False,
    )
    opt = RiemannianMuon([p], lr=1e-2)
    assert len(opt.param_groups) == 1 and "momentum" in opt.defaults
    p.grad = make_harmonic_tensor((8, 16), seed_phase=0.3, device=cpu_dev)
    opt.step()
    assert torch.allclose(p.norm(dim=-1), torch.ones(8, device=cpu_dev), atol=1e-5)
    opt.zero_grad(set_to_none=True)
    assert p.grad is None
    with pytest.raises(RuntimeError):
        opt.step(closure=lambda: 0.0)

    pb = torch.nn.Parameter(
        project_rows_to_unit_sphere(make_harmonic_tensor((2, 8, 16), seed_phase=0.2, device=cpu_dev).reshape(-1, 16)).reshape(2, 8, 16),
        requires_grad=False,
    )
    bopt = BatchedRiemannianMuon([pb], num_replicas=2, lr_scales=[1.0, 0.5])
    pb.grad = make_harmonic_tensor((2, 8, 16), seed_phase=0.4, device=cpu_dev)
    bopt.step()
    assert torch.allclose(pb.norm(dim=-1), torch.ones(2, 8, device=cpu_dev), atol=1e-5)
    bopt.zero_grad(set_to_none=False)
    assert pb.grad is not None and float(pb.grad.abs().max()) == 0.0

    rng = random.Random(20261127)
    bx_p, mx_p = sample_tabula_rasa_v10_pretrain_batch(rng, bsz=4, max_seq_len=96)
    assert bx_p.dtype == torch.long and mx_p.dtype == torch.float32 and bx_p.shape[0] == 4
    bx, mx, pfx, cfx, _, meta = sample_tabula_rasa_v10_batch(rng, bsz=4, max_seq_len=128)
    assert bx.shape[0] == 4 and pfx.dtype == torch.bool and cfx.dtype == torch.bool
    assert meta.concept_ids.shape == (4,)


@pytest.mark.mps
@torch.no_grad()
def test_m4_engine_invert_reasoning_cycles_mismatch_fallback_and_parity_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """M4-MPS-01: `invert_reasoning_cycles` has `WATCH_OPS == []` on BOTH matching and mismatched `bus_ctx`."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(
        ScarFieldConfig(
            d_form=64,
            d_world=64,
            d_bus=64,
            d_key=64,
            num_macro_cycles=2,
            enable_multihop_buses=True,
            enable_reversible_harmonic_mixer=True,
        )
    ).to(mps_device)
    for p in eng.parameters():
        p.requires_grad_(False)

    bx = make_structured_utf8_batch(2, 16, step_idx=2, device=mps_device)
    out = eng.forward_sequence(bx, adaptive_depth=True, record_inversion_trace=True)

    # 1. Matching trace recovery with omitted optional args -> triggers bus_matches_t == True path
    (inv_f, inv_w), hits_match = profile_watch_ops_dispatch(
        lambda: eng.invert_reasoning_cycles(out["h_form"], out["h_world"], out["bus_ctx"]),
        dev=mps_device,
    )
    assert hits_match == [], f"invert_reasoning_cycles (match) WATCH_OPS: {hits_match}"
    assert bool(torch.isfinite(inv_f).all()) and bool(torch.isfinite(inv_w).all())

    # 2. Mismatched bus_ctx -> triggers bus_matches_t == False fallback without `.item()`
    bad_bus = make_harmonic_tensor(out["bus_ctx"].shape, seed_phase=0.91, device=mps_device)
    (inv_f2, inv_w2), hits_mismatch = profile_watch_ops_dispatch(
        lambda: eng.invert_reasoning_cycles(out["h_form"], out["h_world"], bad_bus),
        dev=mps_device,
    )
    assert hits_mismatch == [], f"invert_reasoning_cycles (mismatch) WATCH_OPS: {hits_mismatch}"
    assert bool(torch.isfinite(inv_f2).all()) and bool(torch.isfinite(inv_w2).all())
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_m4_engine_step_byte_raw_scores_device_vs_host_multihop_g0_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """M4-MPS-02: `step_byte_raw_scores_device` vs `step_byte_raw_scores` parity with Gate G0 + multihop."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    cfg = ScarFieldConfig(
        d_form=64,
        d_world=64,
        d_bus=64,
        d_key=64,
        num_macro_cycles=2,
        enable_multihop_buses=True,
        enable_percept_s1_gate=True,
        scout_g0_theta=0.35,
        s1_steps=1,
        s2_steps=4,
    )
    eng = ScarFieldEngine(cfg).to(mps_device)
    for p in eng.parameters():
        p.requires_grad_(False)

    st_d = eng.init_state(1, device=mps_device)
    st_h = eng.init_state(1, device=mps_device)
    seq = [72, 101, 108, 108, 111]
    for idx, b in enumerate(seq):
        prev = seq[idx - 1] if idx == 0 else None
        (sc_d, wc_d, ur_d, ks_d), hits_d = profile_watch_ops_dispatch(
            lambda b=b, prev=prev: eng.step_byte_raw_scores_device(b, st_d, prev_byte_id=prev),
            dev=mps_device,
        )
        assert hits_d == [], f"step_byte_raw_scores_device WATCH_OPS: {hits_d}"
        (sc_h, wc_h, ur_h, ks_h), hits_h = profile_watch_ops_dispatch(
            lambda b=b, prev=prev: eng.step_byte_raw_scores(b, st_h, prev_byte_id=prev),
            dev=mps_device,
        )
        counts_h = parse_watch_hit_counts(hits_h)
        for bad in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
            assert counts_h.get(bad, 0) == 0
        assert counts_h.get("aten::d2h_copy", 0) <= 1
        assert int(ks_d.item()) == ks_h
        assert cosine_similarity_flat(sc_d, sc_h) >= 0.99999
        assert float((wc_d - wc_h).abs().max()) < 1e-6 and float((ur_d - ur_h).abs().max()) < 1e-6

    # Also verify step_byte_interactive_device with enable_ghost_jump_scouts=True is 0-sync
    st_ig_d = eng.init_state(1, device=mps_device)
    st_ig_h = eng.init_state(1, device=mps_device)
    dec_ig_d, hits_ig_d = profile_watch_ops_dispatch(
        lambda: eng.step_byte_interactive_device(
            65, st_ig_d, prev_byte_id=32, enable_ghost_jump_scouts=True, require_world_support=False, apply_repulsive_anti_loop=True
        ),
        dev=mps_device,
    )
    assert hits_ig_d == [], f"step_byte_interactive_device(ghost_jump=True) WATCH_OPS: {hits_ig_d}"
    dec_ig_h = eng.step_byte_interactive(
        65, st_ig_h, prev_byte_id=32, enable_ghost_jump_scouts=True, require_world_support=False, apply_repulsive_anti_loop=True
    )
    assert int(dec_ig_d["action_byte"].item()) == dec_ig_h.action_byte


@pytest.mark.mps
@torch.no_grad()
def test_m4_engine_generate_reply_multiturn_early_eot_state_parity_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """M4-MPS-03: `generate_reply` preserves exact multi-turn state counters & O(1) bytes after early EOT/abstain."""
    from scar_field.engine import SCARFIELD_EOT_BYTE, ScarFieldConfig, ScarFieldEngine

    eng = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, biorth_slots=4)).to(mps_device)
    for p in eng.parameters():
        p.requires_grad_(False)

    # Bias world/form anchors strongly toward EOT byte 0x04 so turn-1 triggers early EOT within 1 step
    with torch.no_grad():
        eng.head.out_form_anchors[SCARFIELD_EOT_BYTE].copy_(eng.head.out_form_anchors[65])
        eng.head.out_world_anchors[SCARFIELD_EOT_BYTE].copy_(eng.head.out_world_anchors[65])
        eng.head.mix_weights.fill_(0.0)
        eng.head.temp_scale.fill_(2.0)

    st = eng.init_state(1, device=mps_device)
    b0 = int(st.total_state_bytes)
    rep1, hits1 = profile_watch_ops_dispatch(
        lambda: eng.generate_reply("Short", state=st, max_new_bytes=16, require_world_support=False),
        dev=mps_device,
    )
    c1 = parse_watch_hit_counts(hits1)
    for bad in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
        assert c1.get(bad, 0) == 0, f"Unexpected {bad}: {hits1}"
    assert c1.get("aten::d2h_copy", 0) <= 2
    assert rep1.state_bytes == b0 and st.total_state_bytes == b0
    assert 0 <= st.recent_len <= eng._recent_buf_cap
    assert 0 <= st.repulsive_ptr < eng.bus.repulsive_len

    # Turn 2 reuses the exact O(1) state cleanly
    rep2, hits2 = profile_watch_ops_dispatch(
        lambda: eng.generate_reply("Next turn", state=st, max_new_bytes=12, require_world_support=False),
        dev=mps_device,
    )
    c2 = parse_watch_hit_counts(hits2)
    for bad in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
        assert c2.get(bad, 0) == 0
    assert c2.get("aten::d2h_copy", 0) <= 2
    assert rep2.state_bytes == b0 and st.total_state_bytes == b0


@pytest.mark.mps
@torch.no_grad()
def test_m4_ghost_jump_immediate_eos_and_lazy_fleet_telemetry_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """M4-MPS-04: `GhostJump` immediate EOS trace (`[]`) + lazy fleet telemetry fields resolve accurately after `WATCH_OPS == []`."""
    from scar_cache.core import SCache
    from scar_cache.speculative_ghost_jump import GhostJumpSpeculativeEngine
    from scar_field.batched_super_fleet import VectorizedMacroScoutFleet, VectorizedRoundBatch, VectorizedSharedCrystalSwarm
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.macro_scout_fleet import MacroBatchSpec, MacroScoutGeodesicFleet, MacroScoutSpec, SharedCrystalMacroSwarm

    class _ImmediateEosModel:
        def __init__(self, dev: torch.device, vocab: int = 32):
            self.device = dev
            self.vocab = vocab

        @torch.no_grad()
        def __call__(self, input_ids: torch.Tensor, scache: Any = None):
            b, t = input_ids.shape
            logits = torch.full((b, t, self.vocab), -15.0, device=self.device)
            logits[:, :, 29] = 15.0
            if scache is not None:
                k = make_harmonic_tensor((b, 32), seed_phase=0.1, device=self.device)
                v = make_harmonic_tensor((b, 32), seed_phase=0.2, device=self.device)
                scache.record_scar(k.unsqueeze(1), v.unsqueeze(1), surprise=0.5)
            return logits

    gj = GhostJumpSpeculativeEngine(_ImmediateEosModel(mps_device), _ImmediateEosModel(mps_device), max_draft_tokens=3)
    d_c = SCache(slot_dim=32, num_slots=8).to(mps_device)
    t_c = SCache(slot_dim=32, num_slots=8).to(mps_device)
    inp_ids = torch.tensor([[1, 2]], dtype=torch.long, device=mps_device)
    res, hits_gj = profile_watch_ops_dispatch(
        lambda: gj.generate(
            inp_ids,
            max_new_tokens=8,
            draft_cache=d_c,
            target_cache=t_c,
            eos_token_id=29,
            temperature=0.0,
            record_reflex_trace=True,
        ),
        dev=mps_device,
    )
    c_gj = parse_watch_hit_counts(hits_gj)
    for bad in ("aten::_local_scalar_dense", "aten::item", "aten::tolist", "aten::nonzero", "mps::synchronize"):
        assert c_gj.get(bad, 0) == 0
    assert c_gj.get("aten::d2h_copy", 0) <= 2
    assert res.generated_ids == [29] and res.reflex_trace == []

    # Verify fleet lazy telemetry resolves cleanly AFTER Zero-Sync GPU execution
    master = ScarFieldEngine(ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, biorth_slots=4)).to(mps_device)
    for p in master.parameters():
        p.requires_grad_(False)
    specs = [MacroScoutSpec(name="m0", owns_biorth_organ=True), MacroScoutSpec(name="m1", owns_biorth_organ=False)]
    scout_batches = [make_structured_utf8_batch(2, 16, step_idx=i, device=mps_device) for i in range(2)]
    samplers = [lambda _eng, _st, i=i: MacroBatchSpec(byte_ids=scout_batches[i]) for i in range(2)]
    fleet = MacroScoutGeodesicFleet(master, specs, enable_sinkhorn_rebasin=True)
    # Warm one-time E8 LUT cache in unlanded `triton_kernels` before strict steady-state WATCH_OPS == [] assertion
    _ = fleet.run_concurrent_round(samplers, local_steps=1, merge_after=True)
    tel_f, hits_f = profile_watch_ops_dispatch(lambda: fleet.run_concurrent_round(samplers, local_steps=1, merge_after=True), dev=mps_device)
    assert hits_f == []
    assert math.isfinite(float(tel_f.mean_tangent_chord_rad))
    assert math.isfinite(float(tel_f.mean_offdiag_gram_cosine))
    assert math.isfinite(float(tel_f.rebasin_mean_affinity_gain))
    assert isinstance(tel_f.conflict_pairs_projected, int) and tel_f.conflict_pairs_projected >= 0

    swarm = SharedCrystalMacroSwarm(master, num_workers=2, enable_sinkhorn_rebasin=True)
    tel_s, hits_s = profile_watch_ops_dispatch(lambda: swarm.run_swarm_round(samplers, local_steps=1), dev=mps_device)
    assert hits_s == []
    assert tel_s.crystal_layers_distilled > 0 and math.isfinite(float(tel_s.mean_scar_innovation_fro))

    rb_t = make_structured_utf8_batch(2, 16, step_idx=2, device=mps_device).unsqueeze(0).expand(2, 2, 16)
    rb_fn = lambda _b, _st, _st2: VectorizedRoundBatch(byte_ids=rb_t)
    vfleet = VectorizedMacroScoutFleet(master, specs, enable_sinkhorn_rebasin=True)
    # Warm one-time E8 LUT cache in unlanded `triton_kernels` before strict steady-state WATCH_OPS == [] assertion
    _ = vfleet.run_vectorized_round(rb_fn, local_steps=1, merge_after=True)
    tel_vf, hits_vf = profile_watch_ops_dispatch(lambda: vfleet.run_vectorized_round(rb_fn, local_steps=1, merge_after=True), dev=mps_device)
    assert hits_vf == []
    assert math.isfinite(float(tel_vf.mean_offdiag_gram_cosine)) and math.isfinite(float(tel_vf.mean_tangent_chord_rad))

    vswarm = VectorizedSharedCrystalSwarm(master, num_workers=2, enable_sinkhorn_rebasin=True)
    tel_vs, hits_vs = profile_watch_ops_dispatch(lambda: vswarm.run_vectorized_swarm_round(rb_fn, local_steps=1, distill_after=True), dev=mps_device)
    assert hits_vs == []
    assert tel_vs.crystal_layers_distilled > 0 and math.isfinite(float(tel_vs.mean_scar_innovation_fro))
    assert_driver_memory_bounded(mps_device)


@pytest.mark.mps
@torch.no_grad()
def test_m4_geodesic_expansion_zero_sync_and_parity_mps(
    mps_device: torch.device,
    enforce_no_mps_fallback,
) -> None:
    """M4-MPS-05: `expand_scarfield_geodesic_isometry` preserves equatorial scores Zero-Sync on MPS."""
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine
    from scar_field.geodesic_expansion import expand_scarfield_geodesic_isometry

    src_cfg = ScarFieldConfig(
        d_form=64, d_world=64, d_bus=64, d_key=64, num_subspaces=4, s1_steps=1, s2_steps=2, golden_k_lang=0
    )
    dst_cfg = ScarFieldConfig(
        d_form=128, d_world=128, d_bus=128, d_key=128, num_subspaces=8, s1_steps=1, s2_steps=2, golden_k_lang=0
    )
    src_eng = ScarFieldEngine(src_cfg).to(mps_device)
    for p in src_eng.parameters():
        p.requires_grad_(False)

    bx = make_structured_utf8_batch(1, 8, step_idx=3, device=mps_device)
    ref_sc = src_eng.forward_sequence(bx, adaptive_depth=False, record_inversion_trace=False)["scores"]

    id_eng = expand_scarfield_geodesic_isometry(src_eng, src_cfg, seed=20261127)
    id_sc = id_eng.forward_sequence(bx, adaptive_depth=False, record_inversion_trace=False)["scores"]
    assert bool(torch.isfinite(id_sc).all())
    assert cosine_similarity_flat(id_sc, ref_sc) >= 0.9999

    dst_eng = expand_scarfield_geodesic_isometry(src_eng, dst_cfg, seed=20261127)
    dst_sc = dst_eng.forward_sequence(bx, adaptive_depth=False, record_inversion_trace=False)["scores"]
    assert bool(torch.isfinite(dst_sc).all())
    assert cosine_similarity_flat(dst_sc, ref_sc) >= 0.99
    assert_driver_memory_bounded(mps_device)

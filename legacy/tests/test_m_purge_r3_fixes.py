"""Targeted behavioral regression tests for M_purge r3 fixes on CPU and MPS."""

from __future__ import annotations

import pytest
import torch

from scar_cache.core import SCache
from scar_cache.multi_slot import MultiSlotSCache
from scar_cache.projections import delta_rule_update
from scar_cache.speculative_ghost_jump import GhostJumpSpeculativeEngine
from scar_field.batched_super_fleet import (
    BatchedE8LinearBank,
    VectorizedMacroScoutFleet,
    VectorizedRoundBatch,
)
from scar_field.e8_lattice import E8SphericalLinear
from scar_field.engine import ScarFieldConfig, ScarFieldEngine
from scar_field.macro_scout_fleet import MacroScoutSpec


def _devices() -> list[str]:
    return ["cpu"] + (["mps:0"] if torch.backends.mps.is_available() else [])


class _SeqDraftModel:
    def __init__(self, seq: list[int], vocab: int = 64, dev: str = "cpu") -> None:
        self.seq = list(seq)
        self.vocab = vocab
        self.device = torch.device(dev)
        self.idx = 0

    def __call__(self, input_ids: torch.Tensor, cache=None) -> torch.Tensor:
        b, t = input_ids.shape
        out = torch.full((b, t, self.vocab), -20.0, device=self.device)
        for ti in range(t):
            if t == 1 and self.idx < len(self.seq):
                tok = self.seq[self.idx]
                self.idx += 1
            else:
                tok = self.seq[min(ti, len(self.seq) - 1)]
            out[:, ti, tok] = 20.0
        if cache is not None and hasattr(cache, "write_key_value"):
            k = torch.ones((b, 64), device=self.device)
            v = torch.ones((b, 64), device=self.device)
            cache.write_key_value(k, v, surprise=0.5)
        return out


class _SeqTargetModel:
    def __init__(self, first_tok: int, draft_resp: list[int], bonus_tok: int, vocab: int = 64, dev: str = "cpu") -> None:
        self.first_tok = first_tok
        self.draft_resp = list(draft_resp)
        self.bonus_tok = bonus_tok
        self.vocab = vocab
        self.device = torch.device(dev)
        self.calls = 0

    def __call__(self, input_ids: torch.Tensor, cache=None) -> torch.Tensor:
        b, t = input_ids.shape
        out = torch.full((b, t, self.vocab), -20.0, device=self.device)
        if self.calls == 0:
            out[:, -1, self.first_tok] = 20.0
        else:
            for i in range(min(t - 1, len(self.draft_resp))):
                out[:, i, self.draft_resp[i]] = 20.0
            out[:, t - 1, self.bonus_tok] = 20.0
        self.calls += 1
        if cache is not None and hasattr(cache, "write_key_value"):
            k = torch.ones((b, 64), device=self.device)
            v = torch.ones((b, 64), device=self.device)
            cache.write_key_value(k, v, surprise=0.5)
        return out


@pytest.mark.parametrize("dev", _devices())
@pytest.mark.parametrize("cache_cls", [SCache, MultiSlotSCache])
def test_ghost_jump_truncates_mid_and_end_burst_eos_without_extra_tokens(dev: str, cache_cls) -> None:
    # Mid-burst EOS at draft[0]
    d1 = _SeqDraftModel([29, 7, 8, 9], dev=dev)
    t1 = _SeqTargetModel(5, [29, 7, 8, 9], 10, dev=dev)
    eng1 = GhostJumpSpeculativeEngine(d1, t1, max_draft_tokens=4)
    res1 = eng1.generate(
        torch.tensor([[1, 2]], device=dev),
        max_new_tokens=12,
        draft_cache=cache_cls(),
        target_cache=cache_cls(),
        eos_token_id=29,
        temperature=0.0,
        audit_storage_bytes=True,
    )
    assert res1.generated_ids == [5, 29]
    assert res1.accepted_draft_tokens == 1
    assert res1.draft_storage_discrepancy_bytes == 0
    assert res1.target_storage_discrepancy_bytes == 0

    # End-burst EOS at last drafted slot must not emit bonus token 29
    d2 = _SeqDraftModel([5, 6, 7, 29], dev=dev)
    t2 = _SeqTargetModel(4, [5, 6, 7, 29], 29, dev=dev)
    eng2 = GhostJumpSpeculativeEngine(d2, t2, max_draft_tokens=4)
    res2 = eng2.generate(
        torch.tensor([[1, 2]], device=dev),
        max_new_tokens=12,
        draft_cache=cache_cls(),
        target_cache=cache_cls(),
        eos_token_id=29,
        temperature=0.0,
        audit_storage_bytes=True,
    )
    assert res2.generated_ids == [4, 5, 6, 7, 29]
    assert res2.accepted_draft_tokens == 4
    assert res2.draft_storage_discrepancy_bytes == 0
    assert res2.target_storage_discrepancy_bytes == 0


@pytest.mark.parametrize("dev", _devices())
def test_delta_rule_update_1e20_finite_and_scale_invariant_2d_3d(dev: str) -> None:
    with torch.enable_grad():
        w2 = (torch.eye(32, device=dev) * 1e20).requires_grad_(True)
        k2 = (torch.ones(32, device=dev) * 1e20).requires_grad_(True)
        v2 = (torch.ones(32, device=dev) * 1e20).requires_grad_(True)
        dw2, err2 = delta_rule_update(w2, k2, v2, learning_rate=0.75)
        assert torch.isfinite(dw2).all() and torch.isfinite(err2).all()
        assert not dw2.requires_grad and not err2.requires_grad
        assert dw2.grad_fn is None and err2.grad_fn is None

        w3 = (torch.eye(32, device=dev).unsqueeze(0).expand(8, 32, 32).clone() * 1e20).requires_grad_(True)
        k3 = (torch.ones((8, 32), device=dev) * 1e20).requires_grad_(True)
        v3 = (torch.ones((8, 32), device=dev) * 1e20).requires_grad_(True)
        dw3, err3 = delta_rule_update(w3, k3, v3, learning_rate=0.75)
        assert torch.isfinite(dw3).all() and torch.isfinite(err3).all()
        assert not dw3.requires_grad and not err3.requires_grad
        assert dw3.grad_fn is None and err3.grad_fn is None

    w2n = torch.linspace(-0.5, 0.5, 32 * 32, device=dev).reshape(32, 32)
    k2n = torch.linspace(1.0, 5.0, 32, device=dev)
    v2n = torch.linspace(-2.0, 4.0, 32, device=dev)
    dw2n, err2n = delta_rule_update(w2n, k2n, v2n, learning_rate=0.8)
    ref_err = v2n - torch.matmul(w2n, k2n)
    ref_dw = 0.8 * torch.outer(ref_err, k2n) / (torch.sum(k2n * k2n) + 1e-6)
    assert torch.allclose(err2n, ref_err, atol=1e-5, rtol=1e-5)
    assert torch.allclose(dw2n, ref_dw, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dev", _devices())
def test_vectorized_macro_scout_fleet_frozen_master_merges_e8_and_refreshes_bank(dev: str) -> None:
    cfg = ScarFieldConfig(
        vocab_size=256,
        d_form=64,
        d_world=64,
        d_bus=64,
        d_key=64,
        num_macro_cycles=1,
        s1_steps=1,
        s2_steps=1,
        wy_chunk_size=16,
        enable_multihop_buses=True,
        enable_reversible_harmonic_mixer=True,
        enable_adaptive_cap=True,
        biorth_slots=4,
    )
    eng = ScarFieldEngine(cfg).to(dev)
    eng.freeze_to_packed_e8()

    codes_before = {
        n: m._frozen_packed.codes_u8.detach().cpu().clone()
        for n, m in eng.named_modules()
        if isinstance(m, E8SphericalLinear) and m._frozen_packed is not None
    }
    taus_before = {
        n: float(m._frozen_packed.tau_base)
        for n, m in eng.named_modules()
        if isinstance(m, E8SphericalLinear) and m._frozen_packed is not None
    }

    specs = [
        MacroScoutSpec(name="s0", lr_scale=0.5, weight=0.4, owns_biorth_organ=True),
        MacroScoutSpec(name="s1", lr_scale=2.0, weight=0.6, owns_biorth_organ=False),
    ]
    fleet = VectorizedMacroScoutFleet(eng, specs, base_lr=2.5e-2, scalar_lr=1e-2)
    assert not fleet.has_live_e8

    def round_batch_fn(bank, h, states):
        b0 = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80] * 2], dtype=torch.long, device=dev)
        b1 = torch.tensor([[80, 70, 60, 50, 40, 30, 20, 10] * 2], dtype=torch.long, device=dev)
        return VectorizedRoundBatch(byte_ids=torch.stack([b0, b1], dim=0), state_in=states)

    tel = fleet.run_vectorized_round(round_batch_fn, local_steps=15, merge_after=True)
    codes_changed = sum(
        int((m._frozen_packed.codes_u8.detach().cpu() != codes_before[n]).sum().item())
        for n, m in eng.named_modules()
        if isinstance(m, E8SphericalLinear) and m._frozen_packed is not None
    )
    tau_diff = sum(
        abs(float(m._frozen_packed.tau_base) - taus_before[n])
        for n, m in eng.named_modules()
        if isinstance(m, E8SphericalLinear) and m._frozen_packed is not None
    )
    assert codes_changed > 0
    assert tau_diff > 0.0
    assert tel.mean_tangent_chord_rad > 0.0
    assert tel.scout_mean_cap_losses["s0"] != tel.scout_mean_cap_losses["s1"]
    assert sum(1 for p in eng.parameters() if p.requires_grad) == 0

    m_mods = dict(eng.named_modules())
    for n, bm in fleet.bank.named_modules():
        if isinstance(bm, BatchedE8LinearBank) and bm._crystal_is_frozen:
            mm = m_mods[n]
            assert bm._replica_w_q_rot is None
            assert torch.equal(bm._frozen_codes_u8.detach().cpu(), mm._frozen_packed.codes_u8.detach().cpu())
            assert abs(bm._frozen_tau_base - float(mm._frozen_packed.tau_base)) < 1e-6

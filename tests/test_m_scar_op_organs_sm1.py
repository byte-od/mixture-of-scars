"""Comprehensive tests for M_scar_op_organs SM1 (Features #8, #9, #10 Part 1, M_purge §3)."""

from __future__ import annotations

import gc
import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from scar_cache.core import SCache
from scar_cache.golden_slice_v4 import PARALLEL_CALIBRATION_QUADS
from scar_cache.multi_slot import MultiSlotSCache
from scar_cache.projections import delta_rule_update
from scar_field.batched_super_fleet import BatchedSymplecticGeneratorBank
from scar_field.cayley_geodesic import (
    HorizonCulledSymplecticGenerator,
    ReversibleSymplecticCayleyFlow,
    _biorth_uv_gauge_fwd,
    _rational_c1_horizon_amp,
)
from scar_field.e8_lattice import build_harmonic_unit_frame, pack_ternary_2bit, project_rows_to_unit_sphere, quantize_ternary_pure
from scar_field.elastic_mos import MoSGeodesicDomainBank
from scar_field.engine import ScarFieldConfig, ScarFieldEngine
from scar_field.geodesic_expansion import expand_scarfield_geodesic_isometry
from scar_field.harmonic_native_learning import (
    ScarFieldHarmonicNativeTrainer,
    SphericalPoleGeodesicUpdater,
    UnifiedVoronoiVernierE8Updater,
)
from scar_field.s1_scouts import System1CorpusScoutFleet, slice_p1_meta
from scar_field.tabula_rasa_v10_curriculum import ContrastiveP1BatchMeta


def _devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    return devs


def _cleanup_device(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "mps":
        torch.mps.empty_cache()


def _tiny_cfg(
    *,
    num_macro_cycles: int = 2,
    antiloop_weight: float = 0.05,
    scout_g0_theta: float = 0.18,
    golden_k_lang: int = 8,
) -> ScarFieldConfig:
    return ScarFieldConfig(
        vocab_size=256,
        d_form=64,
        d_world=64,
        d_bus=64,
        d_key=64,
        num_subspaces=4,
        ring_len=16,
        repulsive_len=4,
        base_rank=2,
        num_scars=8,
        s1_steps=1,
        s2_steps=2,
        s2_surprise_theta=0.35,
        shock_write_theta=0.50,
        vacuum_kappa=0.18,
        wy_chunk_size=16,
        enable_kalman_fast=True,
        wave_lags=(1, 2, 3),
        num_macro_cycles=num_macro_cycles,
        biorth_slots=16,
        biorth_buckets=4,
        enable_multihop_buses=(num_macro_cycles > 1),
        enable_reversible_harmonic_mixer=True,
        mixer_block_size=32,
        mixer_block_rank=4,
        scout_g0_theta=scout_g0_theta,
        antiloop_weight=antiloop_weight,
        golden_k_lang=golden_k_lang,
        plasticity_forward_mode="subvoronoi_vernier",
    )


# ---------------------------------------------------------------------------
# 1. M_purge §3: SCache .detach() bypasses & 2^E delta_rule_update
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev", _devices())
def test_scache_bypass_detachment(dev: torch.device) -> None:
    sc = SCache(slot_dim=16).to(dev)
    x = torch.ones(2, 16, device=dev, requires_grad=True)
    out_m, _, _ = sc.modulate(x)
    out_l = sc.modulate_logits(x, None)
    out_s = sc.modulate_scale(x.abs() + 0.1, None)
    assert out_m.requires_grad is False
    assert out_l.requires_grad is False
    assert out_s.requires_grad is False

    ms = MultiSlotSCache(num_slots=2, slot_dim=0).to(dev)
    x0 = torch.ones(2, 0, device=dev, requires_grad=True)
    g0, _, _ = ms.modulate(x0)
    assert g0.requires_grad is False
    _cleanup_device(dev)


def test_delta_rule_update_extremes_cpu_mps_parity() -> None:
    devs = _devices()
    D = 8
    results = {}
    for dev in devs:
        W0 = torch.zeros(D, D, device=dev, dtype=torch.float32)

        # Case 1: keys == 0, huge values -> dW == 0, finite error
        k0 = torch.zeros(D, device=dev, dtype=torch.float32)
        v_big = torch.full((D,), 3.4e38, device=dev, dtype=torch.float32)
        dW0, err0 = delta_rule_update(W0, k0, v_big)
        assert torch.isfinite(dW0).all() and (dW0 == 0.0).all()
        assert torch.isfinite(err0).all()

        # Case 2: keys=1e-3, values=3.4e36..3.4e38 -> finite clamped dW, no Inf
        k1 = torch.zeros(D, device=dev, dtype=torch.float32)
        k1[0] = 1e-3
        v1 = torch.full((D,), 3.4e36, device=dev, dtype=torch.float32)
        dW1, err1 = delta_rule_update(W0, k1, v1)
        assert torch.isfinite(dW1).all() and dW1[:, 0].abs().max() > 0.0
        assert (dW1[:, 1:] == 0.0).all()
        assert torch.isfinite(err1).all()

        # Case 3: MPS FTZ subnormal k_norm^2 (keys=1e-22, values=3.4e32) -> 3.4e16 on BOTH CPU & MPS
        k2 = torch.zeros(D, device=dev, dtype=torch.float32)
        k2[0] = 1e-22
        v2 = torch.full((D,), 3.4e32, device=dev, dtype=torch.float32)
        dW2, err2 = delta_rule_update(W0, k2, v2)
        assert torch.isfinite(dW2).all() and torch.isfinite(err2).all()
        assert dW2[0, 0] > 1e15

        # Case 4: 3D multi-slot batch
        W3 = torch.zeros(3, D, D, device=dev, dtype=torch.float32)
        k3 = torch.stack((k0, k1, k2), dim=0)
        v3 = torch.stack((v_big, v1, v2), dim=0)
        dW3, err3 = delta_rule_update(W3, k3, v3)
        assert torch.isfinite(dW3).all() and torch.isfinite(err3).all()
        assert (dW3[0] == 0.0).all()
        assert dW3[2, 0, 0] > 1e15
        results[dev.type] = dW2.detach().cpu()
        _cleanup_device(dev)

    if "mps" in results:
        rel = (results["mps"] - results["cpu"]).abs().max() / results["cpu"].abs().max().clamp(min=1.0)
        assert float(rel) < 1e-4


# ---------------------------------------------------------------------------
# 2. Feature #8: Split-Scar UVV + crystal_only Anneal + .sfield.scar Export
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev", _devices())
def test_feature8_split_scar_active_and_no_double_counting(dev: torch.device, tmp_path: Path) -> None:
    with torch.no_grad():
        cfg = _tiny_cfg(num_macro_cycles=1, antiloop_weight=0.0, scout_g0_theta=0.0, golden_k_lang=0)
        eng = ScarFieldEngine(cfg).to(dev)
        trainer = ScarFieldHarmonicNativeTrainer(eng, forward_mode="subvoronoi_vernier")
        layer = eng.head.proj_e8 if hasattr(eng.head, "proj_e8") else eng.flow.gen_world.base_e8
        upd = trainer.e8_updaters[id(layer)]
        assert isinstance(upd, UnifiedVoronoiVernierE8Updater)

        x = project_rows_to_unit_sphere(build_harmonic_unit_frame(4, layer.in_features, phase_seed=51, device=dev))
        y_before = layer(x)
        y_c_before, x_rot, _, _ = layer.forward_cached_for_analytic_bwd(x)
        gy = build_harmonic_unit_frame(4, layer.out_features, phase_seed=53, device=dev)
        gx_before = layer.accumulate_analytic_bwd(gy, x, x_rot, None, None)

        # Perturb 2-bit ternary scars & gamma_scar directly -> MUST change forward & analytic_bwd!
        assert layer._frozen_packed is not None
        pk = layer._frozen_packed
        _, a_i8 = quantize_ternary_pure(build_harmonic_unit_frame(layer.scar_rank, layer.in_features, phase_seed=88, device=dev))
        _, b_i8 = quantize_ternary_pure(build_harmonic_unit_frame(layer.out_features, layer.scar_rank, phase_seed=89, device=dev))
        pk.a_tern_packed = pack_ternary_2bit(a_i8)
        pk.b_tern_packed = pack_ternary_2bit(b_i8)
        upd._gamma_scar_dev.fill_(0.85)
        pk._gamma_dev_override = upd._gamma_scar_dev
        upd._invalidate_ternary_cache_()

        y_after = layer(x)
        y_c_after, x_rot2, _, _ = layer.forward_cached_for_analytic_bwd(x)
        gx_after = layer.accumulate_analytic_bwd(gy, x, x_rot2, None, None)
        assert float((y_after - y_before).abs().max()) > 1e-2
        assert float((y_c_after - y_c_before).abs().max()) > 1e-2
        assert float((gx_after - gx_before).abs().max()) > 1e-2

        # Preserve _gamma_dev_override across to_packed()
        _ = layer.to_packed(device="cpu")
        assert pk._gamma_dev_override is upd._gamma_scar_dev

        # Identity expansion preserves sub-Voronoi Vernier without mutating src, and
        # cold load from .sfield.scar has zero double-counting (cos >= 0.99999).
        scar_p = tmp_path / "split_scar.sfield.scar"
        eng.save_packed_scar_container(scar_p)
        eng_cpu = expand_scarfield_geodesic_isometry(eng, eng.cfg).to("cpu")
        ids_cpu = torch.randint(32, 120, (2, 16), dtype=torch.long)
        ids_dev = ids_cpu.to(dev)
        live_out = eng.forward_sequence(ids_dev)["scores"].detach().cpu()
        id_out = eng_cpu.forward_sequence(ids_cpu)["scores"].detach().cpu()
        cos_id = torch.nn.functional.cosine_similarity(live_out.reshape(1, -1), id_out.reshape(1, -1)).item()
        assert cos_id >= 0.99999

        mm_eng, ct = ScarFieldEngine.load_packed_scar_mmap(scar_p)
        mm_eng = mm_eng.to(dev)
        raw_mm_out = mm_eng.forward_sequence(ids_dev)["scores"].detach().cpu()
        mm_trainer = ScarFieldHarmonicNativeTrainer(mm_eng, forward_mode="subvoronoi_vernier")
        reloaded_out = mm_eng.forward_sequence(ids_dev)["scores"].detach().cpu()
        cos_reload = torch.nn.functional.cosine_similarity(raw_mm_out.reshape(1, -1), reloaded_out.reshape(1, -1)).item()
        assert cos_reload >= 0.99999
        del mm_trainer
        ct.close()
        _cleanup_device(dev)


@pytest.mark.parametrize("dev", _devices())
def test_feature8_crystal_only_anneal_and_export_cos(dev: torch.device, tmp_path: Path) -> None:
    with torch.no_grad():
        cfg = _tiny_cfg(num_macro_cycles=2, antiloop_weight=0.05, scout_g0_theta=0.18, golden_k_lang=0)
        eng = ScarFieldEngine(cfg).to(dev)
        for p in eng.parameters():
            p.requires_grad_(False)
        trainer = ScarFieldHarmonicNativeTrainer(eng, forward_mode="subvoronoi_vernier", heal_every=3)
        for step in range(4):
            bx = torch.randint(32, 122, (4, 32), device=dev, dtype=torch.long)
            trainer.step_batch_(bx, async_mode=True)

        polish_bx = [torch.randint(32, 122, (4, 32), device=dev, dtype=torch.long) for _ in range(2)]
        res = trainer.anneal_to_crystal_only_(batches=polish_bx, decay_alpha=1.0)
        assert res["updaters_annealed"] > 0

        test_bx = torch.randint(32, 122, (2, 24), device=dev, dtype=torch.long)
        live_logits = eng.forward_sequence(test_bx)["scores"].detach().cpu().float()

        scar_p = tmp_path / "annealed.sfield.scar"
        eng.save_packed_scar_container(scar_p)
        mm_eng, ct = ScarFieldEngine.load_packed_scar_mmap(scar_p)
        mm_logits = mm_eng.forward_sequence(test_bx.cpu())["scores"].detach().cpu().float()
        export_cos = float(
            torch.nn.functional.cosine_similarity(live_logits.reshape(1, -1), mm_logits.reshape(1, -1)).item()
        )
        assert export_cos >= 0.999, f"export_cos={export_cos}"

        # 3x mmap read invariance
        for _ in range(3):
            out_r = mm_eng.forward_sequence(test_bx.cpu())["scores"]
            assert float((out_r - mm_logits).abs().max()) == 0.0
        ct.close()
        _cleanup_device(dev)


# ---------------------------------------------------------------------------
# 3. Feature #9: Symplectic Dynamic Scar Operator + Pole Preconditioning
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev", _devices())
def test_feature9_biorth_gauge_and_rational_c1_cap(dev: torch.device) -> None:
    with torch.no_grad():
        gen = HorizonCulledSymplecticGenerator(cond_dim=64, target_dim=64, bus_dim=64, base_rank=2, num_scars=8).to(dev)
        # Check initial orthogonality
        su0, sv0 = _biorth_uv_gauge_fwd(gen.scar_u, gen.scar_v, gen._biorth_fb_a, gen._biorth_fb_b)
        assert float((su0 * sv0).sum(dim=-1).abs().max()) < 1e-6

        # Perturb to nearly collinear -> fallback/projection keeps exact orthogonality
        gen.scar_v.data.copy_(gen.scar_u.data + 1e-4 * build_harmonic_unit_frame(8, 64, phase_seed=901, device=dev))
        su_col, sv_col = _biorth_uv_gauge_fwd(gen.scar_u, gen.scar_v, gen._biorth_fb_a, gen._biorth_fb_b)
        assert float((su_col * sv_col).sum(dim=-1).abs().max()) < 1e-6

        # Reset well-conditioned non-collinear (u, v) for finite-diff vs analytic_bwd check
        gen.scar_u.data.copy_(build_harmonic_unit_frame(8, 64, phase_seed=313, device=dev))
        gen.scar_v.data.copy_(build_harmonic_unit_frame(8, 64, phase_seed=619, device=dev))
        gen.scar_kappa.data.copy_(torch.linspace(-0.18, -0.05, 8, device=dev))
        gen.scar_strength.data.fill_(0.45)

        hc = build_harmonic_unit_frame(6, 64, phase_seed=11, device=dev)
        bc = build_harmonic_unit_frame(6, 64, phase_seed=22, device=dev)
        gu = build_harmonic_unit_frame(6, 64, phase_seed=33, device=dev).unsqueeze(-1).expand(6, 64, gen.total_rank).clone()
        gv = build_harmonic_unit_frame(6, 64, phase_seed=44, device=dev).unsqueeze(-1).expand(6, 64, gen.total_rank).clone()

        _, _, cache = gen.forward_and_cache_for_bwd(hc, bc, 0.3)
        ghc, gbc, dgrads = gen.analytic_bwd(gu, gv, cache, force_direct_grads=True)
        assert torch.isfinite(ghc).all() and torch.isfinite(gbc).all()

        eps = 1e-4
        for pname, p in (
            ("scar_u", gen.scar_u),
            ("scar_v", gen.scar_v),
            ("scar_kappa", gen.scar_kappa),
            ("scar_strength", gen.scar_strength),
            ("scar_poles", gen.scar_poles),
        ):
            g_ana = dgrads[id(p)].reshape(-1).cpu().float()
            g_fd = torch.zeros_like(g_ana)
            p_orig = p.data.clone()
            flat_view = p.data.view(-1)
            idx_sample = list(range(min(24, flat_view.numel())))
            for idx in idx_sample:
                val0 = float(flat_view[idx].cpu())
                flat_view[idx] = val0 + eps
                up, vp = gen.forward(hc, bc, 0.3)
                lp = float(((up * gu).sum() + (vp * gv).sum()).cpu())
                flat_view[idx] = val0 - eps
                um, vm = gen.forward(hc, bc, 0.3)
                lm = float(((um * gu).sum() + (vm * gv).sum()).cpu())
                flat_view[idx] = val0
                g_fd[idx] = (lp - lm) / (2.0 * eps)
            p.data.copy_(p_orig)
            sel = torch.tensor(idx_sample, dtype=torch.long)
            cos_p = float(
                torch.nn.functional.cosine_similarity(g_ana[sel].unsqueeze(0), g_fd[sel].unsqueeze(0)).item()
            )
            assert cos_p >= 0.998, f"{pname} fd vs analytic_bwd cos={cos_p}"

        # Rational C^1 horizon smoothness & 1e20 / FLT_MAX stability
        tg_sweep = torch.tensor([0.0, 1e-12, 1e-8, 0.20, 1e20, 3.4e38], device=dev, dtype=torch.float32)
        amp_s, den_s, act_s = _rational_c1_horizon_amp(tg_sweep)
        assert torch.isfinite(amp_s).all()
        assert float(amp_s[0]) == 0.0
        assert float(amp_s[1]) < 1e-10
        assert abs(float(amp_s[3]) - (0.20 / 0.45)) < 1e-6
        assert float(amp_s[5]) == pytest.approx(1.0, abs=1e-5)
        inv_d = 1.0 / den_s
        damp = (0.25 * inv_d) * inv_d * act_s
        assert torch.isfinite(damp).all() and float(damp.max()) <= 4.0

        # BatchedSymplecticGeneratorBank parity
        bank = BatchedSymplecticGeneratorBank(gen, num_replicas=2).to(dev)
        hc_b = hc.unsqueeze(0).expand(2, -1, -1).contiguous()
        bc_b = bc.unsqueeze(0).expand(2, -1, -1).contiguous()
        u_b, v_b, cache_b = bank.forward_with_cache(hc_b, bc_b, 0.3)
        gu_b = gu.unsqueeze(0).expand(2, -1, -1, -1).contiguous()
        gv_b = gv.unsqueeze(0).expand(2, -1, -1, -1).contiguous()
        ghc_b, gbc_b, dgrads_b = bank.analytic_bwd(gu_b, gv_b, cache_b)
        assert torch.isfinite(ghc_b).all() and torch.isfinite(gbc_b).all()
        su_b, sv_b = _biorth_uv_gauge_fwd(bank.scar_u, bank.scar_v, bank._biorth_fb_a, bank._biorth_fb_b)
        assert float((su_b * sv_b).sum(dim=-1).abs().max()) < 1e-6
        assert len(dgrads_b) >= 5

        # Symplectic norm conservation + reversibility on flow
        flow = ReversibleSymplecticCayleyFlow(64, 64, 64, base_rank=2, num_scars=8).to(dev)
        hf0 = build_harmonic_unit_frame(4, 64, phase_seed=71, device=dev)
        hw0 = build_harmonic_unit_frame(4, 64, phase_seed=72, device=dev)
        bc0 = build_harmonic_unit_frame(4, 64, phase_seed=73, device=dev)
        hf1, hw1 = flow(hf0, hw0, bc0, num_steps=2)
        assert float((hf1.norm(dim=-1) - 1.0).abs().max()) < 1e-5
        assert float((hw1.norm(dim=-1) - 1.0).abs().max()) < 1e-5
        cred = flow.invert_and_local_credit(
            hf1, hw1, torch.ones_like(hf1) * 0.1, torch.ones_like(hw1) * 0.1, bc0, num_steps=2
        )
        assert float((cred["hf_in"] - hf0).abs().max()) < 1e-4
        assert float((cred["hw_in"] - hw0).abs().max()) < 1e-4
        _cleanup_device(dev)


@pytest.mark.parametrize("dev", _devices())
def test_feature9_spherical_pole_geodesic_updater_extremes_and_stiefel(dev: torch.device) -> None:
    with torch.no_grad():
        su_p = torch.nn.Parameter(build_harmonic_unit_frame(8, 64, phase_seed=301, device=dev), requires_grad=False)
        sv_raw = build_harmonic_unit_frame(8, 64, phase_seed=302, device=dev)
        sv_raw = project_rows_to_unit_sphere(sv_raw - (sv_raw * su_p).sum(dim=-1, keepdim=True) * su_p)
        sv_p = torch.nn.Parameter(sv_raw, requires_grad=False)

        upd_u = SphericalPoleGeodesicUpdater(su_p)
        upd_v = SphericalPoleGeodesicUpdater(sv_p, ortho_partner=su_p)
        assert upd_u.curv_blocks_bf16 is not None and upd_v.curv_blocks_bf16 is not None

        for g_scale in (1.0, 1e20, 3.4e38, 1e-35):
            gu = build_harmonic_unit_frame(8, 64, phase_seed=401, device=dev) * g_scale
            gv = build_harmonic_unit_frame(8, 64, phase_seed=402, device=dev) * g_scale
            upd_u.step_tangent_(gu, lr=2.0e-2)
            upd_v.step_tangent_(gv, lr=2.0e-2)
            assert torch.isfinite(su_p).all() and torch.isfinite(sv_p).all()
            assert float((su_p.norm(dim=-1) - 1.0).abs().max()) < 1e-5
            assert float((sv_p.norm(dim=-1) - 1.0).abs().max()) < 1e-5
            assert float((su_p * sv_p).sum(dim=-1).abs().max()) < 1e-5

        # NaN / Inf guard
        g_bad = torch.full_like(sv_p, float("nan"))
        g_bad[0, 0] = float("inf")
        upd_v.step_tangent_(g_bad, lr=2.0e-2)
        assert torch.isfinite(sv_p).all()
        assert float((sv_p.norm(dim=-1) - 1.0).abs().max()) < 1e-5
        _cleanup_device(dev)


# ---------------------------------------------------------------------------
# 4. Feature #10 Part 1: 4 Canonical §4.2 Organs + MPS Zero-Sync
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev", _devices())
def test_feature10_organs_mos_learning_expansion_and_scouts(dev: torch.device) -> None:
    with torch.no_grad():
        cfg = _tiny_cfg(num_macro_cycles=2, antiloop_weight=0.05, scout_g0_theta=0.18, golden_k_lang=8)
        eng = ScarFieldEngine(cfg).to(dev)
        mos = MoSGeodesicDomainBank(cfg.d_form, cfg.d_world, cfg.d_bus, top_k=1)
        dom_poles = build_harmonic_unit_frame(2, cfg.d_world, phase_seed=9101, device=dev)
        mos.register_specialist("prose", scar_rank=4, horizon_kappa=-0.15, init_pole=dom_poles[0])
        mos.register_specialist("code", scar_rank=4, horizon_kappa=-0.15, init_pole=dom_poles[1])
        eng.mos_domain_bank = mos.to(dev)
        for p in eng.parameters():
            p.requires_grad_(False)

        trainer = ScarFieldHarmonicNativeTrainer(eng, forward_mode="subvoronoi_vernier", heal_every=4)

        # Organ (ii): GoldenSlice P_perp_lang calibration
        seqs = [[list(s.encode("utf-8")) for s in q] for q in PARALLEL_CALIBRATION_QUADS[:4]]
        max_t = max(len(x) for row in seqs for x in row)
        q_t = torch.full((len(seqs), 4, max_t), 32, dtype=torch.long)
        for ci, quad in enumerate(seqs):
            for li, bs in enumerate(quad):
                q_t[ci, li, : len(bs)] = torch.tensor(bs, dtype=torch.long)
        u_lang = trainer.calibrate_golden_slice_nullspace_(q_t, k_lang=8)
        assert u_lang.shape[1] > 0

        # Organ (iii): Behrens-Scharf calibration
        bx = torch.randint(32, 122, (6, 24), device=dev, dtype=torch.long)
        ooc = torch.zeros((6, 24), dtype=torch.bool, device=dev)
        ooc[0, -4:] = True
        tmask = torch.ones((6, 23), dtype=torch.float32, device=dev)
        n_bs = trainer.calibrate_behrens_scharf_from_batch_(bx, out_of_cone_mask=ooc, target_loss_mask=tmask)
        assert n_bs >= 1 and eng.bus._oblique_projector is not None

        # Organ (iv): MoS learns non-zero gamma from gamma=0 in pure @torch.no_grad()
        metrics = trainer.step_batch_(bx, out_of_cone_mask=ooc, target_loss_mask=tmask, async_mode=False)
        assert "loss_antiloop" in metrics
        gam_sum = sum(
            abs(float(sp.gamma_form.cpu())) + abs(float(sp.gamma_world.cpu()))
            for sp in eng.mos_domain_bank.specialists.values()
        )
        assert gam_sum > 0.0, "MoS specialist gammas remained frozen at 0!"

        # Sleep consolidation + .uscar minting
        slp = trainer.sleep_consolidate_and_mint_uscar_([("prose", bx, tmask), ("code", bx, tmask)])
        assert slp["total_cartridges"] >= 2
        assert len(eng.bus.uscar_store.cartridges) >= 2

        # Geodesic expansion preserves mos_domain_bank
        cfg_big = _tiny_cfg(num_macro_cycles=2, antiloop_weight=0.05, scout_g0_theta=0.18, golden_k_lang=8)
        cfg_big.d_form = 128
        cfg_big.d_world = 128
        cfg_big.d_bus = 128
        eng_big = expand_scarfield_geodesic_isometry(eng, cfg_big)
        assert eng_big.mos_domain_bank is not None
        assert set(eng_big.mos_domain_bank.specialists.keys()) == {"prose", "code"}

        # Organ (i): System1CorpusScoutFleet preserves P1 pairs & record_curriculum is False
        scouts = System1CorpusScoutFleet(oversample_factor=2, anchor_fraction=0.25)
        assert scouts.record_curriculum is False
        cand_bx = torch.randint(32, 122, (8, 24), device=dev, dtype=torch.long)
        cids = torch.tensor([100, 100, 101, 101, -1, -1, -1, -1], dtype=torch.long)
        meta = ContrastiveP1BatchMeta(
            prompt_span_mask=torch.zeros((8, 24), dtype=torch.float32),
            trigger_indices=torch.full((8,), 12, dtype=torch.long),
            concept_ids=cids,
            lang_ids=torch.zeros((8,), dtype=torch.long),
        )
        chosen_idx, _ = scouts.select_frontier_indices(
            eng, cand_bx, batch_size=4, sync_telemetry=False, pair_concept_ids=cids
        )
        sliced = slice_p1_meta(meta, chosen_idx)
        kept_pos = [int(x) for x in sliced.concept_ids.tolist() if int(x) >= 0]
        for cid_v in set(kept_pos):
            assert kept_pos.count(cid_v) == 2, f"P1 pair {cid_v} was split: {kept_pos}"
        _cleanup_device(dev)


def test_mps_zero_sync_profiler_watch_ops_and_colab_dry_run(tmp_path: Path) -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
    dev = torch.device("mps")
    with torch.no_grad():
        cfg = _tiny_cfg(num_macro_cycles=2, antiloop_weight=0.05, scout_g0_theta=0.18, golden_k_lang=8)
        eng = ScarFieldEngine(cfg).to(dev)
        mos = MoSGeodesicDomainBank(cfg.d_form, cfg.d_world, cfg.d_bus, top_k=1)
        mos.register_specialist("prose", scar_rank=4, horizon_kappa=-0.15)
        eng.mos_domain_bank = mos.to(dev)
        for p in eng.parameters():
            p.requires_grad_(False)
        trainer = ScarFieldHarmonicNativeTrainer(eng, forward_mode="subvoronoi_vernier", heal_every=4)
        bx = torch.randint(32, 122, (4, 32), device=dev, dtype=torch.long)
        tmask = torch.ones((4, 31), dtype=torch.float32, device=dev)
        # Warmup
        trainer.step_batch_(bx, target_loss_mask=tmask, async_mode=True)
        torch.mps.synchronize()

        watch_names = {
            "aten::item",
            "aten::_local_scalar_dense",
            "aten::tolist",
            "aten::linalg_svd",
            "aten::linalg_eigh",
            "aten::linalg_qr",
        }
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            _ = trainer.step_batch_(bx, target_loss_mask=tmask, async_mode=True)
        found = [evt.key for evt in prof.key_averages() if evt.key in watch_names]
        assert found == [], f"Unexpected host sync / CPU linalg WATCH_OPS on MPS: {found}"
    _cleanup_device(dev)

    # CLI dry-run on MPS
    out_dir = tmp_path / "colab_dry_mps"
    res_json = tmp_path / "colab_dry_mps.json"
    repo_root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "colab_train_scar_field_v11_harmonic_tabula_rasa.py"),
        "--dry-run",
        "--device",
        "mps",
        "--skip-wikimedia",
        "--out-dir",
        str(out_dir),
        "--results-json",
        str(res_json),
    ]
    proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert res_json.exists()
    scar_out = out_dir / "scarfield_v11_1_harmonic.sfield.scar"
    assert scar_out.exists()

    import json
    rep = json.loads(res_json.read_text(encoding="utf-8"))
    assert rep["final_verified_eval"]["train_vs_step_causal_parity"]["bytes_128_plus_cosine"] >= 0.9999
    mm_eng, ct = ScarFieldEngine.load_packed_scar_mmap(scar_out)
    try:
        assert mm_eng.bus.golden_u_lang.shape[1] > 0
        assert mm_eng.bus._oblique_projector is not None
        assert len(mm_eng.bus.uscar_store.cartridges) >= 4
        assert mm_eng.mos_domain_bank is not None
        gam_tot = sum(
            abs(float(sp.gamma_form.cpu())) + abs(float(sp.gamma_world.cpu()))
            for sp in mm_eng.mos_domain_bank.specialists.values()
        )
        assert gam_tot > 0.0, f"Expected non-zero MoS gamma after colab dry-run, got {gam_tot}"
    finally:
        ct.close()


# ---------------------------------------------------------------------------
# 5. Wave 1 Remediation Regression Tests (Iter 2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev", _devices())
def test_s1_scouts_p1_pair_preservation_few_unpaired_and_all_paired(dev: torch.device) -> None:
    with torch.no_grad():
        cfg = _tiny_cfg(num_macro_cycles=1, antiloop_weight=0.0, scout_g0_theta=0.0, golden_k_lang=0)
        eng = ScarFieldEngine(cfg).to(dev)
        scouts = System1CorpusScoutFleet(oversample_factor=2, anchor_fraction=0.25)

        cases = [
            ("5p_2u", torch.tensor([100, 100, 101, 101, 102, 102, 103, 103, 104, 104, -1, -1]), 6),
            ("6p_0u", torch.tensor([100, 100, 101, 101, 102, 102, 103, 103, 104, 104, 105, 105]), 6),
            ("all_16p_B6", torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]), 6),
            ("few_unp2_B8", torch.tensor([10, 10, 20, 20, 30, 30, 40, 40, -1, -1, 50, 50, 60, 60, 70, 70]), 8),
            ("mod1024_tie", torch.tensor([10, 10, 1034, 1034, 2058, 2058, 3082, 3082, -1, -1, 4106, 4106]), 6),
        ]
        for tag, cids_cpu, batch_sz in cases:
            # Make candidate sequences identical within mod1024_tie to force identical pair_max scores
            if tag == "mod1024_tie":
                cand = torch.full((len(cids_cpu), 24), 65, device=dev, dtype=torch.long)
            else:
                cand = torch.randint(32, 122, (len(cids_cpu), 24), device=dev, dtype=torch.long)
            cids_dev = cids_cpu.to(dev)
            chosen_idx, _ = scouts.select_frontier_indices(
                eng, cand, batch_size=batch_sz, sync_telemetry=False, pair_concept_ids=cids_dev
            )
            assert chosen_idx.device.type == dev.type
            idx_l = chosen_idx.cpu().tolist()
            assert len(set(idx_l)) == batch_sz, f"{tag}: duplicate indices {idx_l}"
            cid_l = cids_cpu[idx_l].tolist()
            pos = [c for c in cid_l if c >= 0]
            for c in set(pos):
                assert pos.count(c) == 2, f"{tag}: broken P1 pair {c} in {cid_l}"
                p0 = cid_l.index(c)
                assert cid_l[p0 + 1] == c, f"{tag}: non-contiguous P1 pair {c} in {cid_l}"

        # Also test n_anchors == 0 (anchor_fraction=0.0) with all-paired odd frontier boundary
        scouts0 = System1CorpusScoutFleet(oversample_factor=2, anchor_fraction=0.0)
        cids_all = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5], device=dev)
        cand0 = torch.randint(32, 122, (12, 24), device=dev, dtype=torch.long)
        idx0, _ = scouts0.select_frontier_indices(
            eng, cand0, batch_size=6, sync_telemetry=False, pair_concept_ids=cids_all
        )
        assert len(set(idx0.cpu().tolist())) == 6
        cid0 = cids_all[idx0].cpu().tolist()
        for c in set(cid0):
            assert cid0.count(c) == 2
        _cleanup_device(dev)


def test_colab_run_block_zero_cpu_sync_mps() -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
    dev = torch.device("mps")
    with torch.no_grad():
        cfg = _tiny_cfg(num_macro_cycles=1, antiloop_weight=0.05, scout_g0_theta=0.18, golden_k_lang=0)
        eng = ScarFieldEngine(cfg).to(dev)
        for p in eng.parameters():
            p.requires_grad_(False)
        trainer = ScarFieldHarmonicNativeTrainer(eng, forward_mode="subvoronoi_vernier", heal_every=0)
        scouts = System1CorpusScoutFleet(oversample_factor=2, anchor_fraction=0.25)

        bx_cand = torch.randint(32, 122, (8, 24), dtype=torch.long)
        mx_cand = torch.ones((8, 23), dtype=torch.float32)
        ooc_cand = torch.zeros((8, 24), dtype=torch.bool)
        ooc_cand[0, -4:] = True
        meta_cand = ContrastiveP1BatchMeta(
            prompt_span_mask=torch.zeros((8, 24), dtype=torch.float32),
            trigger_indices=torch.full((8,), 12, dtype=torch.long),
            concept_ids=torch.tensor([10, 10, 20, 20, -1, -1, -1, -1], dtype=torch.long),
            lang_ids=torch.zeros((8,), dtype=torch.long),
        )

        def _one_block_step() -> None:
            bx_d0 = bx_cand.to(dev, non_blocking=True)
            mx_d0 = mx_cand.to(dev, non_blocking=True)
            ooc_d0 = ooc_cand.to(dev, non_blocking=True)
            meta_d0 = ContrastiveP1BatchMeta(
                prompt_span_mask=meta_cand.prompt_span_mask.to(dev, non_blocking=True),
                trigger_indices=meta_cand.trigger_indices.to(dev, non_blocking=True),
                concept_ids=meta_cand.concept_ids.to(dev, non_blocking=True),
                lang_ids=meta_cand.lang_ids.to(dev, non_blocking=True),
            )
            chosen_idx, _ = scouts.select_frontier_indices(
                eng,
                bx_d0,
                4,
                candidate_loss_mask=mx_d0,
                sync_telemetry=False,
                pair_concept_ids=meta_d0.concept_ids,
            )
            bx_d = bx_d0[chosen_idx]
            mx_d = mx_d0[chosen_idx]
            ooc_m = ooc_d0[chosen_idx]
            meta = slice_p1_meta(meta_d0, chosen_idx)
            assert ooc_m.device.type == "mps"
            assert meta.concept_ids.device.type == "mps"
            trainer.step_batch_(bx_d, out_of_cone_mask=ooc_m, target_loss_mask=mx_d, p1_meta=meta, async_mode=True)

        _one_block_step()
        torch.mps.synchronize()
        watch_names = {
            "aten::item",
            "aten::_local_scalar_dense",
            "aten::tolist",
            "aten::linalg_svd",
            "aten::linalg_eigh",
            "aten::linalg_qr",
        }
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            _one_block_step()
        found = [evt.key for evt in prof.key_averages() if evt.key in watch_names]
        assert found == [], f"Unexpected host sync / CPU linalg WATCH_OPS in _run_block step: {found}"
    _cleanup_device(dev)


@pytest.mark.parametrize("dev", _devices())
def test_horizon_culled_symplectic_generator_extremes_and_zero_strength_saddle(dev: torch.device) -> None:
    with torch.no_grad():
        gen = HorizonCulledSymplecticGenerator(cond_dim=64, target_dim=64, bus_dim=64, base_rank=2, num_scars=4).to(dev)
        bc = build_harmonic_unit_frame(4, 64, phase_seed=11, device=dev)
        gu = build_harmonic_unit_frame(4, 64, phase_seed=12, device=dev).unsqueeze(-1).expand(4, 64, gen.total_rank).clone()
        gv = build_harmonic_unit_frame(4, 64, phase_seed=13, device=dev).unsqueeze(-1).expand(4, 64, gen.total_rank).clone()

        for val in (3.4e38, -3.4e38, float("nan"), float("inf"), float("-inf")):
            hc_bad = build_harmonic_unit_frame(4, 64, phase_seed=10, device=dev)
            hc_bad[0, 0] = val
            uf, vf = gen.forward(hc_bad, bc, 0.3)
            assert torch.isfinite(uf).all() and torch.isfinite(vf).all()
            uc, vc, cache = gen.forward_and_cache_for_bwd(hc_bad, bc, 0.3)
            assert torch.isfinite(uc).all() and torch.isfinite(vc).all()
            ghc, gbc, dg = gen.analytic_bwd(gu, gv, cache, force_direct_grads=True)
            assert torch.isfinite(ghc).all() and torch.isfinite(gbc).all()
            assert all(torch.isfinite(t).all() for t in dg.values())

        hc_ok = build_harmonic_unit_frame(4, 64, phase_seed=10, device=dev)
        _, _, cache_ok = gen.forward_and_cache_for_bwd(hc_ok, bc, 0.3)
        for bad_g in (float("nan"), float("inf"), float("-inf")):
            gu_b = gu.clone()
            gv_b = gv.clone()
            gu_b[0, 0, 0] = bad_g
            gv_b[1, 1, -1] = bad_g
            ghc, gbc, dg = gen.analytic_bwd(gu_b, gv_b, cache_ok, force_direct_grads=True)
            assert torch.isfinite(ghc).all() and torch.isfinite(gbc).all()
            assert all(torch.isfinite(t).all() for t in dg.values())

        # scar_strength == 0.0 saddle fix in both single & batched symplectic generators
        gen.scar_kappa.data.fill_(-0.15)
        gen.scar_strength.data.zero_()
        _, _, cache0 = gen.forward_and_cache_for_bwd(hc_ok, bc, 0.3)
        _, _, dg0 = gen.analytic_bwd(gu, gv, cache0, force_direct_grads=True)
        g_ana = dg0[id(gen.scar_strength)].cpu().float()
        g_fd = torch.zeros_like(g_ana)
        eps = 1e-4
        for i in range(4):
            gen.scar_strength.data[i] = eps
            up, vp = gen.forward(hc_ok, bc, 0.3)
            lp = float(((up * gu).sum() + (vp * gv).sum()).cpu())
            gen.scar_strength.data[i] = -eps
            um, vm = gen.forward(hc_ok, bc, 0.3)
            lm = float(((um * gu).sum() + (vm * gv).sum()).cpu())
            gen.scar_strength.data[i] = 0.0
            g_fd[i] = (lp - lm) / (2.0 * eps)
        cos0 = float(torch.nn.functional.cosine_similarity(g_ana.unsqueeze(0), g_fd.unsqueeze(0)).item())
        assert cos0 >= 0.999, f"HorizonCulledSymplecticGenerator scar_strength=0 cos={cos0}"

        bank0 = BatchedSymplecticGeneratorBank(gen, num_replicas=2).to(dev)
        hcb = hc_ok.unsqueeze(0).expand(2, -1, -1).contiguous()
        bcb = bc.unsqueeze(0).expand(2, -1, -1).contiguous()
        gub = gu.unsqueeze(0).expand(2, -1, -1, -1).contiguous()
        gvb = gv.unsqueeze(0).expand(2, -1, -1, -1).contiguous()
        _, _, cb = bank0.forward_with_cache(hcb, bcb, 0.3)
        _, _, dgb = bank0.analytic_bwd(gub, gvb, cb)
        gb_ana = dgb[id(bank0.scar_strength)][0].cpu().float()
        cos_b0 = float(torch.nn.functional.cosine_similarity(gb_ana.unsqueeze(0), g_fd.unsqueeze(0)).item())
        assert cos_b0 >= 0.999, f"BatchedSymplecticGeneratorBank scar_strength=0 cos={cos_b0}"
        _cleanup_device(dev)


@pytest.mark.parametrize("dev", _devices())
def test_vectorized_fleet_sync_replica_to_bank_subvoronoi_and_crystal_only(dev: torch.device) -> None:
    from scar_field.batched_super_fleet import VectorizedMacroScoutFleet
    from scar_field.macro_scout_fleet import MacroScoutSpec

    with torch.no_grad():
        cfg = _tiny_cfg(num_macro_cycles=1, antiloop_weight=0.0, scout_g0_theta=0.0, golden_k_lang=0)
        master = ScarFieldEngine(cfg).to(dev)
        for p in master.parameters():
            p.requires_grad_(False)
        specs = [
            MacroScoutSpec(name="s0", weight=0.5, lr_scale=1.0),
            MacroScoutSpec(name="s1", weight=0.5, lr_scale=1.0),
        ]
        fleet = VectorizedMacroScoutFleet(master, specs, auto_heal_e8=False)
        bx = torch.randint(32, 122, (4, 24), device=dev, dtype=torch.long)

        fleet._replica_trainers[0].step_batch_(bx, async_mode=True)
        fleet._sync_replica_to_bank(0)
        out_r0 = fleet._replica_engines[0].forward_sequence(bx)["scores"].detach().cpu()
        out_b0 = fleet.bank.forward_sequence_batched(bx.unsqueeze(0).expand(2, -1, -1))["scores"][0].detach().cpu()
        cos_sub = float(torch.nn.functional.cosine_similarity(out_r0.reshape(1, -1), out_b0.reshape(1, -1)).item())
        diff_sub = float((out_r0 - out_b0).abs().max())
        assert cos_sub >= 0.99999 and diff_sub < 1e-3, f"subvoronoi parity: cos={cos_sub}, max_diff={diff_sub}"

        fleet._replica_trainers[0].anneal_to_crystal_only_(batches=[bx], decay_alpha=1.0)
        fleet._sync_replica_to_bank(0)
        out_r0c = fleet._replica_engines[0].forward_sequence(bx)["scores"].detach().cpu()
        out_b0c = fleet.bank.forward_sequence_batched(bx.unsqueeze(0).expand(2, -1, -1))["scores"][0].detach().cpu()
        cos_cry = float(torch.nn.functional.cosine_similarity(out_r0c.reshape(1, -1), out_b0c.reshape(1, -1)).item())
        diff_cry = float((out_r0c - out_b0c).abs().max())
        assert cos_cry >= 0.99999 and diff_cry < 1e-3, f"crystal_only parity: cos={cos_cry}, max_diff={diff_cry}"
        _cleanup_device(dev)


@pytest.mark.parametrize("dev", _devices())
def test_heal_ternary_scars_only_preserves_gamma_at_zero_tau(dev: torch.device) -> None:
    from scar_field.e8_lattice import E8SphericalLinear

    with torch.no_grad():
        layer = E8SphericalLinear(64, 64, scar_rank=4, init_tau=0.0).to(dev)
        upd = UnifiedVoronoiVernierE8Updater(layer, fast_scar_rank=0)
        upd._gamma_scar_dev.fill_(0.85)
        assert layer._frozen_packed is not None
        layer._frozen_packed._gamma_dev_override = upd._gamma_scar_dev
        x_in = build_harmonic_unit_frame(4, 64, phase_seed=31, device=dev)
        y0 = layer(x_in)
        upd.heal_ternary_scars_only_()
        y1 = layer(x_in)
        assert float(upd._gamma_scar_dev.cpu()) == pytest.approx(0.85, abs=1e-6)
        cos_y = float(torch.nn.functional.cosine_similarity(y0.reshape(1, -1).cpu(), y1.reshape(1, -1).cpu()).item())
        assert cos_y >= 0.9999, f"tau=0 heal output changed: cos={cos_y}"
        _cleanup_device(dev)


def test_mos_k_eff_gt_1_gate_pullback_and_cold_jacobi_zero_lift_fresh() -> None:
    devs = _devices()
    for dev in devs:
        with torch.no_grad():
            mos = MoSGeodesicDomainBank(64, 64, 64, top_k=2).to(dev)
            mos.register_specialist("d0", scar_rank=4, horizon_kappa=-0.20)
            mos.register_specialist("d1", scar_rank=4, horizon_kappa=-0.20)
            for sp in mos.specialists.values():
                sp.gamma_form.fill_(0.35)
                sp.gamma_world.fill_(0.35)
            hf0 = build_harmonic_unit_frame(3, 64, phase_seed=81, device=dev)
            hw0 = build_harmonic_unit_frame(3, 64, phase_seed=82, device=dev)
            bc0 = build_harmonic_unit_frame(3, 64, phase_seed=83, device=dev)
            ghf_out = build_harmonic_unit_frame(3, 64, phase_seed=84, device=dev)
            ghw_out = build_harmonic_unit_frame(3, 64, phase_seed=85, device=dev)

            hf1, hw1 = mos.forward(hf0, hw0, bc0)
            cred = mos.invert_and_local_credit(hf1, hw1, bc0, ghf_out, ghw_out)
            ghw_ana = cred["ghw_in"].cpu().float()
            eps = 5e-4
            dir_v = build_harmonic_unit_frame(3, 64, phase_seed=86, device=dev)
            hfp, hwp = mos.forward(hf0, hw0 + eps * dir_v, bc0)
            hfm, hwm = mos.forward(hf0, hw0 - eps * dir_v, bc0)
            lp = float(((hfp * ghf_out).sum() + (hwp * ghw_out).sum()).cpu())
            lm = float(((hfm * ghf_out).sum() + (hwm * ghw_out).sum()).cpu())
            fd_dir = (lp - lm) / (2.0 * eps)
            ana_dir = float((ghw_ana * dir_v.cpu().float()).sum())
            rel_err = abs(ana_dir - fd_dir) / max(1e-4, abs(fd_dir))
            assert rel_err < 0.02, f"MoS top_k=2 ghw_in FD mismatch on {dev}: ana={ana_dir}, fd={fd_dir}"
        _cleanup_device(dev)

    if torch.backends.mps.is_available():
        from scar_field.harmonic_native_learning import _JACOBI_SCHED_CACHE, _get_jacobi_schedule

        dev_mps = torch.device("mps")
        _JACOBI_SCHED_CACHE.clear()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            _ = _get_jacobi_schedule(12, dev_mps)
        lifts = [evt.key for evt in prof.key_averages() if "lift_fresh" in evt.key]
        assert lifts == [], f"Unexpected cold-start lift_fresh in _get_jacobi_schedule: {lifts}"
        _cleanup_device(dev_mps)


@pytest.mark.parametrize("dev", _devices())
def test_s1_scouts_partial_unpaired_odd_split_and_three_of_a_kind_collisions(dev: torch.device) -> None:
    with torch.no_grad():
        # (1) 0 < n_avail_unp < n_anchors overwrite regression (Reviewer 1 counterexample)
        fleet = System1CorpusScoutFleet(anchor_fraction=0.625)
        scores = torch.tensor([10.0, 10.0, 10.0, 10.0, 4.0, 8.0, 5.0, 5.0, 5.0], device=dev)
        cids = torch.tensor([10, 10, 10, 10, 10, -1, 20, 20, 20], device=dev, dtype=torch.long)
        fleet._score_candidates_tensors = lambda eng, bx, mx: (scores, torch.zeros((), device=dev))
        chosen, _ = fleet.select_frontier_indices(
            None,
            torch.zeros((9, 8), dtype=torch.long, device=dev),
            batch_size=8,
            sync_telemetry=False,
            pair_concept_ids=cids,
        )
        idx_l = chosen.cpu().tolist()
        assert len(set(idx_l)) == 8, f"Duplicate indices on {dev}: {idx_l}"
        cid_l = cids[chosen].cpu().tolist()
        for c in set(x for x in cid_l if x >= 0):
            assert cid_l.count(c) >= 2, f"Broken P1 concept {c} on {dev}: {cid_l}"

        # (2) >=3-of-a-kind concept collisions in rem_paired_mask must take complete pairs
        fleet_3k = System1CorpusScoutFleet(anchor_fraction=0.667)  # batch_size=6 -> n_anchors=4, n_frontier=2
        scores_3k = torch.tensor([10.0, 10.0, 9.0, 9.0, 4.0, 8.0, 8.0], device=dev)
        cids_3k = torch.tensor([99, 99, 10, 10, 10, 20, 20], device=dev, dtype=torch.long)
        fleet_3k._score_candidates_tensors = lambda eng, bx, mx: (scores_3k, torch.zeros((), device=dev))
        chosen_3k, _ = fleet_3k.select_frontier_indices(
            None,
            torch.zeros((7, 8), dtype=torch.long, device=dev),
            batch_size=6,
            sync_telemetry=False,
            pair_concept_ids=cids_3k,
        )
        idx_3k = chosen_3k.cpu().tolist()
        assert len(set(idx_3k)) == 6, f"Duplicate indices on {dev}: {idx_3k}"
        cid_3k = cids_3k[chosen_3k].cpu().tolist()
        for c in set(x for x in cid_3k if x >= 0):
            assert cid_3k.count(c) >= 2, f"3-of-a-kind broke pair {c} on {dev}: {cid_3k}"

        # (3) n_avail_unp == 0 with odd rem_quota & 3-of-a-kind picks 3rd item of selected concept over breaking a pair
        fleet_odd = System1CorpusScoutFleet(anchor_fraction=0.6)  # batch_size=5 -> n_anchors=3, n_frontier=2
        scores_odd = torch.tensor([10.0, 10.0, 9.0, 9.0, 1.0, 5.0, 5.0], device=dev)
        cids_odd = torch.tensor([99, 99, 10, 10, 10, 20, 20], device=dev, dtype=torch.long)
        fleet_odd._score_candidates_tensors = lambda eng, bx, mx: (scores_odd, torch.zeros((), device=dev))
        chosen_odd, _ = fleet_odd.select_frontier_indices(
            None,
            torch.zeros((7, 8), dtype=torch.long, device=dev),
            batch_size=5,
            sync_telemetry=False,
            pair_concept_ids=cids_odd,
        )
        idx_odd = chosen_odd.cpu().tolist()
        assert len(set(idx_odd)) == 5, f"Duplicate indices in odd rem_quota on {dev}: {idx_odd}"
        cid_odd = cids_odd[chosen_odd].cpu().tolist()
        for c in set(x for x in cid_odd if x >= 0):
            assert cid_odd.count(c) >= 2, f"Odd rem_quota broke pair {c} on {dev}: {cid_odd}"

        # (4) n_avail_unp == 0 odd split with 1 unpaired in frontier + pair boundary split (bsz=16, af=0.25)
        fleet_16 = System1CorpusScoutFleet(anchor_fraction=0.25)
        scores_16 = torch.tensor(
            [10, 10, 9, 9, 8, 8, 7, 7, 6, 6, 5.5, 5, 5, 4, 4, 3, 3, 2, 2], device=dev, dtype=torch.float32
        )
        cids_16 = torch.tensor(
            [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, -1, 5, 5, 6, 6, 7, 7, 8, 8], device=dev, dtype=torch.long
        )
        fleet_16._score_candidates_tensors = lambda eng, bx, mx: (scores_16, torch.zeros((), device=dev))
        chosen_16, _ = fleet_16.select_frontier_indices(
            None,
            torch.zeros((19, 8), dtype=torch.long, device=dev),
            batch_size=16,
            sync_telemetry=False,
            pair_concept_ids=cids_16,
        )
        assert torch.unique(chosen_16).numel() == 16

        # (5) n_anchors == 0 with >=3-of-a-kind at boundary must not break an already-complete pair
        fleet_0 = System1CorpusScoutFleet(anchor_fraction=0.0)
        scores_0 = torch.tensor([10.0, 10.0, 10.0, 5.0, 5.0, 8.0], device=dev)
        cids_0 = torch.tensor([10, 10, 10, 20, 20, -1], device=dev, dtype=torch.long)
        fleet_0._score_candidates_tensors = lambda eng, bx, mx: (scores_0, torch.zeros((), device=dev))
        chosen_0, _ = fleet_0.select_frontier_indices(
            None,
            torch.zeros((6, 8), dtype=torch.long, device=dev),
            batch_size=2,
            sync_telemetry=False,
            pair_concept_ids=cids_0,
        )
        cid_0 = cids_0[chosen_0].cpu().tolist()
        assert torch.unique(chosen_0).numel() == 2 and cid_0 == [10, 10], f"n_anchors=0 broke pair: {cid_0}"
        _cleanup_device(dev)


@pytest.mark.parametrize("dev", _devices())
def test_anneal_to_crystal_only_pre_post_save_and_mmap_parity(dev: torch.device, tmp_path: Path) -> None:
    with torch.no_grad():
        for fast_r in (0, 4):
            cfg = _tiny_cfg(num_macro_cycles=1, antiloop_weight=0.0, scout_g0_theta=0.0, golden_k_lang=0)
            cfg.plasticity_fast_scar_rank = fast_r
            eng = ScarFieldEngine(cfg).to(dev)
            trainer = ScarFieldHarmonicNativeTrainer(
                eng, forward_mode="subvoronoi_vernier", fast_scar_rank=fast_r, heal_every=2
            )
            for _ in range(3):
                bx = torch.randint(32, 122, (4, 24), device=dev, dtype=torch.long)
                trainer.step_batch_(bx, async_mode=True)
            trainer.anneal_to_crystal_only_(decay_alpha=1.0)

            test_bx = torch.randint(32, 122, (2, 24), device=dev, dtype=torch.long)
            pre_logits = eng.forward_sequence(test_bx)["scores"].detach().cpu().float()
            scar_p = tmp_path / f"anneal_fast_{fast_r}_{dev.type}.sfield.scar"
            eng.save_packed_scar_container(scar_p)
            post_logits = eng.forward_sequence(test_bx)["scores"].detach().cpu().float()

            pre_post_cos = float(
                torch.nn.functional.cosine_similarity(pre_logits.reshape(1, -1), post_logits.reshape(1, -1)).item()
            )
            max_diff = float((pre_logits - post_logits).abs().max())
            assert pre_post_cos >= 0.9999 and max_diff < 1e-5, (
                f"fast_r={fast_r} {dev}: pre/post save mismatch cos={pre_post_cos} diff={max_diff}"
            )

            mm_eng, ct = ScarFieldEngine.load_packed_scar_mmap(scar_p, verify_crc=True)
            try:
                mm_logits = mm_eng.forward_sequence(test_bx.cpu())["scores"].detach().cpu().float()
            finally:
                ct.close()
            export_cos = float(
                torch.nn.functional.cosine_similarity(pre_logits.reshape(1, -1), mm_logits.reshape(1, -1)).item()
            )
            assert export_cos >= 0.999, f"fast_r={fast_r} {dev}: export_cos={export_cos}"
        _cleanup_device(dev)


def test_cold_noble8_strides_zero_lift_fresh_mps() -> None:
    from scar_field.harmonic_native_learning import (
        _NOBLE8_STRIDES_CACHE,
        _NOBLE8_STRIDES_I64,
        _get_noble8_strides,
    )

    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
    dev_mps = torch.device("mps")
    _NOBLE8_STRIDES_CACHE.clear()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        strides = _get_noble8_strides(dev_mps)
    lifts = [evt.key for evt in prof.key_averages() if "lift_fresh" in evt.key]
    assert lifts == [], f"Unexpected cold-start lift_fresh in _get_noble8_strides: {lifts}"
    assert torch.equal(strides.cpu(), torch.tensor(_NOBLE8_STRIDES_I64, dtype=torch.int64))
    _cleanup_device(dev_mps)


# ---------------------------------------------------------------------------
# 6. Wave 4 Challenger Remediation Regression Tests (Iter 4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev", _devices())
def test_wave4_mos_horizon_kappa_fd_and_cos1_parity(dev: torch.device) -> None:
    with torch.no_grad():
        mos = MoSGeodesicDomainBank(16, 16, 16, top_k=2).to(dev)
        dom_poles = build_harmonic_unit_frame(4, 16, phase_seed=9101, device=dev)
        for idx, name in enumerate(("d0", "d1", "d2", "d3")):
            mos.register_specialist(
                name, scar_rank=4, horizon_kappa=-0.10, seed=2026091 + idx * 97, init_pole=dom_poles[idx]
            )
        for sp in mos.specialists.values():
            sp.gamma_form.fill_(0.22)
            sp.gamma_world.fill_(0.18)

        hf0 = build_harmonic_unit_frame(4, 16, phase_seed=11, device=dev)
        hw0 = build_harmonic_unit_frame(4, 16, phase_seed=12, device=dev) + 0.35 * dom_poles[0].unsqueeze(0)
        hw0 = project_rows_to_unit_sphere(hw0)
        bc0 = build_harmonic_unit_frame(4, 16, phase_seed=13, device=dev)
        ghf = build_harmonic_unit_frame(4, 16, phase_seed=14, device=dev)
        ghw = build_harmonic_unit_frame(4, 16, phase_seed=15, device=dev)

        hf1, hw1 = mos.forward(hf0, hw0, bc0)
        cred = mos.invert_and_local_credit(hf1, hw1, bc0, ghf, ghw)
        ana_k = float(cred["spec_grads"]["d0"]["horizon_kappa"].cpu())

        d0 = mos.specialists["d0"]
        eps = 1e-3
        k0 = float(d0.horizon_kappa.cpu())
        d0.horizon_kappa.fill_(k0 + eps)
        hfp, hwp = mos.forward(hf0, hw0, bc0)
        lp = float(((hfp * ghf).sum() + (hwp * ghw).sum()).cpu())
        d0.horizon_kappa.fill_(k0 - eps)
        hfm, hwm = mos.forward(hf0, hw0, bc0)
        lm = float(((hfm * ghf).sum() + (hwm * ghw).sum()).cpu())
        d0.horizon_kappa.fill_(k0)
        fd_k = (lp - lm) / (2.0 * eps)
        rel_err = abs(ana_k - fd_k) / max(1e-6, abs(fd_k))
        assert rel_err < 0.02, f"{dev} horizon_kappa FD mismatch: ana={ana_k}, fd={fd_k}, rel_err={rel_err}"

        # At cos_sim == 1.0, dc == 1 - kappa == w -> exact partial wrt kappa is 0.0
        hw_pole = d0.domain_pole.detach().unsqueeze(0).expand(4, 16).clone()
        hf1p, hw1p = mos.forward(hf0, hw_pole, bc0)
        credp = mos.invert_and_local_credit(hf1p, hw1p, bc0, ghf, ghw)
        ana_k_1 = float(credp["spec_grads"]["d0"]["horizon_kappa"].cpu())
        assert abs(ana_k_1) < 1e-6, f"{dev} horizon_kappa at cos_sim==1.0 expected 0.0, got {ana_k_1}"
        _cleanup_device(dev)


@pytest.mark.parametrize("dev", _devices())
@pytest.mark.parametrize("fast_r", [0, 4])
def test_wave4_geodesic_expansion_preserves_subvoronoi_and_fast_scar(dev: torch.device, fast_r: int) -> None:
    with torch.no_grad():
        cfg = _tiny_cfg(num_macro_cycles=2, antiloop_weight=0.05, scout_g0_theta=0.18, golden_k_lang=0)
        cfg.plasticity_fast_scar_rank = fast_r
        eng = ScarFieldEngine(cfg).to(dev)
        tr = ScarFieldHarmonicNativeTrainer(eng, forward_mode="subvoronoi_vernier", fast_scar_rank=fast_r, heal_every=2)
        for _ in range(3):
            bx = torch.randint(32, 122, (4, 24), device=dev, dtype=torch.long)
            tr.step_batch_(bx, async_mode=True)

        test_bx = torch.randint(32, 122, (2, 16), device=dev, dtype=torch.long)
        out_orig = eng.forward_sequence(test_bx)
        eng_id = expand_scarfield_geodesic_isometry(eng, eng.cfg).to(dev)
        out_id = eng_id.forward_sequence(test_bx)
        scores_cos = float(
            torch.nn.functional.cosine_similarity(out_orig["scores"].reshape(1, -1), out_id["scores"].reshape(1, -1)).item()
        )
        bus_cos = float(
            torch.nn.functional.cosine_similarity(out_orig["bus_ctx"].reshape(1, -1), out_id["bus_ctx"].reshape(1, -1)).item()
        )
        assert scores_cos >= 0.9999, f"{dev} fast_r={fast_r} identity scores_cos={scores_cos}"
        assert bus_cos >= 0.9999, f"{dev} fast_r={fast_r} identity bus_ctx cos={bus_cos}"

        # Also verify Edge -> Core (64 -> 128) expansion preserves sub-Voronoi behavior & survives trainer re-attachment
        cfg_big = _tiny_cfg(num_macro_cycles=3, antiloop_weight=0.05, scout_g0_theta=0.18, golden_k_lang=0)
        cfg_big.d_form, cfg_big.d_world, cfg_big.d_bus, cfg_big.d_key = 128, 128, 128, 128
        cfg_big.plasticity_fast_scar_rank = fast_r
        eng_big = expand_scarfield_geodesic_isometry(eng, cfg_big).to(dev)
        out_big = eng_big.forward_sequence(test_bx)
        ec_scores_cos = float(
            torch.nn.functional.cosine_similarity(
                out_orig["scores"].reshape(1, -1), out_big["scores"].reshape(1, -1)
            ).item()
        )
        assert ec_scores_cos >= 0.999, f"{dev} fast_r={fast_r} Edge->Core scores_cos={ec_scores_cos}"

        x0 = build_harmonic_unit_frame(4, 128, phase_seed=77, device=dev)
        x1 = torch.zeros((4, 256), device=dev)
        x1[:, :64] = x0[:, :64]
        x1[:, 128:192] = x0[:, 64:128]
        y0 = eng.bus.qkv_e8(x0)
        y1 = eng_big.bus.qkv_e8(x1)
        q_cos = float(torch.nn.functional.cosine_similarity(y0[:, :64].reshape(1, -1), y1[:, :64].reshape(1, -1)).item())
        assert q_cos >= 0.998, f"{dev} fast_r={fast_r} Edge->Core qkv_e8 q_cos={q_cos}"

        # Re-attaching trainer after expansion must preserve sub-Voronoi Vernier
        _ = ScarFieldHarmonicNativeTrainer(eng_big, forward_mode="subvoronoi_vernier", fast_scar_rank=fast_r)
        out_big_tr = eng_big.forward_sequence(test_bx)
        re_cos = float(
            torch.nn.functional.cosine_similarity(
                out_big["scores"].reshape(1, -1), out_big_tr["scores"].reshape(1, -1)
            ).item()
        )
        assert re_cos >= 0.9999, f"{dev} fast_r={fast_r} post-trainer Edge->Core cos={re_cos}"
        _cleanup_device(dev)


@pytest.mark.parametrize("dev", _devices())
def test_wave4_spherical_pole_updater_collinear_and_flt_max(dev: torch.device) -> None:
    with torch.no_grad():
        su = torch.nn.Parameter(build_harmonic_unit_frame(8, 64, phase_seed=301, device=dev), requires_grad=False)
        sv = torch.nn.Parameter(su.data.clone(), requires_grad=False)  # Deliberately collinear
        up_v = SphericalPoleGeodesicUpdater(sv, ortho_partner=su, orthogonalize_ns=True)
        fmax = torch.finfo(torch.float32).max
        g_ext = torch.zeros((8, 64), device=dev, dtype=torch.float32)
        g_ext[0] = fmax
        g_ext[1] = -fmax
        g_ext[2] = float("nan")
        g_ext[3] = float("inf")
        g_ext[4] = float("-inf")
        g_ext[5] = 1e-40
        g_ext[6] = 1e30
        g_ext[7] = -1e-30

        up_v.step_tangent_(g_ext, lr=0.05)
        orth_err = float((su * sv).sum(dim=-1).abs().max().cpu())
        assert orth_err < 1e-6, f"{dev} collinear+extreme orth_err={orth_err}"
        assert torch.isfinite(up_v.vel).all() and torch.isfinite(up_v.vel.norm()).all()
        assert torch.isfinite(sv).all()
        assert float((sv.norm(dim=-1) - 1.0).abs().max().cpu()) < 1e-5

        if dev.type == "mps":
            watch_names = {
                "aten::item",
                "aten::_local_scalar_dense",
                "aten::tolist",
                "aten::linalg_svd",
                "aten::linalg_eigh",
                "aten::linalg_qr",
            }
            torch.mps.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                up_v.step_tangent_(g_ext, lr=0.05)
            hits = [evt.key for evt in prof.key_averages() if evt.key in watch_names]
            assert hits == [], f"WATCH_OPS hits in SphericalPoleGeodesicUpdater: {hits}"
        _cleanup_device(dev)


@pytest.mark.parametrize("dev", _devices())
def test_wave4_uvv_nan_inf_flt_max_sanitization(dev: torch.device) -> None:
    from scar_field.e8_lattice import E8SphericalLinear

    with torch.no_grad():
        layer = E8SphericalLinear(64, 64, scar_rank=4).to(dev)
        _ = UnifiedVoronoiVernierE8Updater(layer, fast_scar_rank=4)
        fmax = torch.finfo(torch.float32).max
        x_u = build_harmonic_unit_frame(8, 64, phase_seed=55, device=dev)
        x_ext = x_u.clone()
        x_ext[0, 0] = fmax
        x_ext[1, 0] = -fmax
        x_ext[2, 0] = float("nan")
        x_ext[3, 0] = float("inf")
        x_ext[4, 0] = float("-inf")
        x_ext[5, 0] = 1e-40
        x_ext[6, 0] = 1e20
        dy_ext = x_ext.clone()

        y_raw = layer(x_ext)
        yc, xr, xa, ys = layer.forward_cached_for_analytic_bwd(x_ext)
        gx_ext = layer.accumulate_analytic_bwd(dy_ext, x_u, xr, xa, ys)
        assert torch.isfinite(y_raw).all()
        assert torch.isfinite(yc).all()
        assert torch.isfinite(xr).all()
        assert torch.isfinite(gx_ext).all()

        if dev.type == "mps":
            watch_names = {
                "aten::item",
                "aten::_local_scalar_dense",
                "aten::tolist",
                "aten::linalg_svd",
                "aten::linalg_eigh",
                "aten::linalg_qr",
            }
            torch.mps.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                _ = layer(x_ext)
                _, xr2, xa2, ys2 = layer.forward_cached_for_analytic_bwd(x_ext)
                _ = layer.accumulate_analytic_bwd(dy_ext, x_u, xr2, xa2, ys2)
            hits = [evt.key for evt in prof.key_averages() if evt.key in watch_names]
            assert hits == [], f"WATCH_OPS hits in UVV forward/bwd: {hits}"
        _cleanup_device(dev)


@pytest.mark.parametrize("dev", _devices())
def test_wave4_unprimed_batched_vs_single_symplectic_generator(dev: torch.device) -> None:
    with torch.no_grad():
        gen = HorizonCulledSymplecticGenerator(64, 64, 64, base_rank=4, num_scars=8).to(dev)
        bank = BatchedSymplecticGeneratorBank(gen, num_replicas=2).to(dev)
        # Deliberately DO NOT call begin_deferred_grad_pass() on gen or bank!
        hc = build_harmonic_unit_frame(4, 64, phase_seed=11, device=dev)
        bc = build_harmonic_unit_frame(4, 64, phase_seed=12, device=dev)
        gu = build_harmonic_unit_frame(4, 64, phase_seed=13, device=dev).unsqueeze(-1).expand(4, 64, gen.total_rank).clone()
        gv = build_harmonic_unit_frame(4, 64, phase_seed=14, device=dev).unsqueeze(-1).expand(4, 64, gen.total_rank).clone()

        u1, v1, c1 = gen.forward_and_cache_for_bwd(hc, bc, 0.3)
        ghc1, gbc1, _ = gen.analytic_bwd(gu, gv, c1, force_direct_grads=True)
        u2, v2, c2 = bank.forward_with_cache(
            hc.unsqueeze(0).expand(2, -1, -1).contiguous(),
            bc.unsqueeze(0).expand(2, -1, -1).contiguous(),
            0.3,
        )
        ghc2, gbc2, _ = bank.analytic_bwd(
            gu.unsqueeze(0).expand(2, -1, -1, -1).contiguous(),
            gv.unsqueeze(0).expand(2, -1, -1, -1).contiguous(),
            c2,
        )
        assert float((u1 - u2[0]).abs().max().cpu()) < 1e-5
        assert float((v1 - v2[0]).abs().max().cpu()) < 1e-5
        assert float((ghc1 - ghc2[0]).abs().max().cpu()) < 1e-5
        assert float((gbc1 - gbc2[0]).abs().max().cpu()) < 1e-5
        _cleanup_device(dev)

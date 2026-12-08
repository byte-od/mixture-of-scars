"""M3 (`MoS_Algebraic_Inversion` — Bottleneck #2) Unit, Boundary, Scale, Container & AST Suite."""

from __future__ import annotations

import gc
import math
from pathlib import Path
import time
from typing import Dict, List, Sequence, Tuple
import warnings

import pytest
import torch

from scar_field.cayley_geodesic import cayley_woodbury_step_with_gate_deriv
from scar_field.e8_lattice import build_harmonic_unit_frame, project_rows_to_unit_sphere
from scar_field.elastic_mos import (
    _MOS_COMBS_CACHE,
    ElasticCapacityGear,
    MoSGeodesicDomainBank,
    MoSSymplecticDomainSpecialist,
    _mos_cayley_inv_deriv_step,
    _mos_cayley_inv_step,
)
from scar_field.engine import ScarFieldConfig, ScarFieldEngine
from tests.e2e_bottlenecks.conftest import (
    MAX_DRIVER_BYTES,
    assert_driver_memory_bounded,
    profile_watch_ops_dispatch,
    scan_all_active_paths_for_syncs,
    scan_files_for_autograd,
    scan_files_for_gaussians,
    scan_files_for_legacy_facades,
)
from tests.e2e_r1_r5.conftest import scan_hot_paths_for_float64
from tests.test_m_scarfield_mps import _MPSWatchMode, _assert_no_mps_fallback_warnings


REPO_ROOT = Path(__file__).resolve().parents[1]


def _mps_available() -> bool:
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def _cleanup_mps() -> None:
    gc.collect()
    if _mps_available():
        torch.mps.empty_cache()


def _det_harmonic(
    shape: Tuple[int, ...],
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 101,
    normalize: bool = True,
) -> torch.Tensor:
    n = 1
    for s in shape:
        n *= int(s)
    if n == 0:
        return torch.empty(shape, device=device, dtype=dtype)
    idx = torch.arange(n, dtype=torch.float32, device=device)
    vals = torch.cos(0.31 * idx + float(seed) * 0.17) + 0.5 * torch.sin(0.57 * idx - float(seed) * 0.11)
    t = vals.reshape(shape)
    if normalize:
        t = project_rows_to_unit_sphere(t)
    return t.to(dtype)


def _cos_flat(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.nn.functional.cosine_similarity(
            a.detach().cpu().float().reshape(1, -1),
            b.detach().cpu().float().reshape(1, -1),
        ).item()
    )


def _make_bank(
    device: torch.device,
    *,
    d_dim: int = 64,
    top_k: int = 2,
    ranks: Sequence[int] = (4, 4, 4, 4),
    horizon_kappa: float = 0.15,
    gam_val: float = 0.35,
    poles: torch.Tensor | None = None,
) -> MoSGeodesicDomainBank:
    bank = MoSGeodesicDomainBank(d_dim, d_dim, d_dim, top_k=top_k).to(device)
    for d_idx, r_d in enumerate(ranks):
        init_p = poles[d_idx] if poles is not None else None
        sp = bank.register_specialist(
            f"dom{d_idx}",
            scar_rank=int(r_d),
            horizon_kappa=float(horizon_kappa),
            seed=101 + 37 * d_idx,
            init_pole=init_p,
        )
        sp.gamma_form.fill_(float(gam_val))
        sp.gamma_world.fill_(float(gam_val))
    return bank


def _warmup_bank(bank: MoSGeodesicDomainBank, device: torch.device, d_dim: int) -> None:
    if device.type == "mps":
        hf_w = _det_harmonic((2, d_dim), device=device, seed=901)
        hw_w = _det_harmonic((2, d_dim), device=device, seed=902)
        bc_w = _det_harmonic((2, d_dim), device=device, seed=903)
        ho_f, ho_w = bank.forward(hf_w, hw_w, bc_w)
        _ = bank.invert_bank(ho_f, ho_w, bc_w, max_iters=1)


# ===========================================================================
# 1. k_eff == 1 (Exact & Zero-Sync, CPU + MPS parity)
# ===========================================================================


@torch.no_grad()
def test_m3_fast_unit_keff1_exact_and_zero_sync() -> None:
    devs: List[torch.device] = [torch.device("cpu")]
    if _mps_available():
        devs.append(torch.device("mps:0"))

    for gam in (0.35, 2.5):
        recs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for dev in devs:
            bank = _make_bank(dev, d_dim=64, top_k=1, ranks=(4, 4, 4, 4), horizon_kappa=0.15, gam_val=gam)
            _warmup_bank(bank, dev, 64)
            hf_in = _det_harmonic((8, 64), device=dev, seed=11)
            hw_in = _det_harmonic((8, 64), device=dev, seed=23)
            bc_in = _det_harmonic((8, 64), device=dev, seed=37)
            hf_out, hw_out = bank.forward(hf_in, hw_in, bc_in)

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with _MPSWatchMode() as wm:
                    hf_rec, hw_rec = bank.invert_bank(hf_out, hw_out, bc_in, max_iters=1 if gam > 1.0 else 32)
            _assert_no_mps_fallback_warnings(caught)
            assert wm.watch_ops == [], f"k_eff=1 gam={gam} dev={dev} WATCH_OPS: {wm.watch_ops}"

            if dev.type == "mps" and gam > 1.0:
                _, hits = profile_watch_ops_dispatch(lambda: bank.invert_bank(hf_out, hw_out, bc_in), dev=dev)
                assert hits == [], f"profile_watch_ops_dispatch hits: {hits}"

            assert float((hf_rec.norm(dim=-1) - 1.0).abs().max().item()) <= 1e-5
            assert float((hw_rec.norm(dim=-1) - 1.0).abs().max().item()) <= 1e-5
            hf_chk, hw_chk = bank.forward(hf_rec, hw_rec, bc_in)
            assert float((hf_chk - hf_out).abs().amax().item()) < 2e-5
            assert float((hw_chk - hw_out).abs().amax().item()) < 2e-5
            assert _cos_flat(hf_chk, hf_out) >= 0.9999
            assert _cos_flat(hw_chk, hw_out) >= 0.9999
            recs[dev.type] = (hf_rec.cpu(), hw_rec.cpu())

        if "mps" in recs:
            assert _cos_flat(recs["cpu"][0], recs["mps"][0]) >= 0.9999
            assert _cos_flat(recs["cpu"][1], recs["mps"][1]) >= 0.9999
    _cleanup_mps()


# ===========================================================================
# 2. k_eff == 2 (Closed-Form 2x2 Cramer + Analytic Jacobian, CPU + MPS)
# ===========================================================================


@torch.no_grad()
def test_m3_fast_unit_keff2_exact_and_zero_sync() -> None:
    devs: List[torch.device] = [torch.device("cpu")]
    if _mps_available():
        devs.append(torch.device("mps:0"))

    for m_cnt in (4, 6):
        ranks = (4,) * m_cnt
        for gam in (0.35, 0.85):
            recs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
            for dev in devs:
                bank = _make_bank(dev, d_dim=64, top_k=2, ranks=ranks, horizon_kappa=0.0, gam_val=gam)
                _warmup_bank(bank, dev, 64)
                hf_in = _det_harmonic((8, 64), device=dev, seed=41 + m_cnt)
                hw_in = _det_harmonic((8, 64), device=dev, seed=53 + m_cnt)
                bc_in = _det_harmonic((8, 64), device=dev, seed=67 + m_cnt)
                hf_out, hw_out = bank.forward(hf_in, hw_in, bc_in)

                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    with _MPSWatchMode() as wm:
                        hf_rec, hw_rec = bank.invert_bank(hf_out, hw_out, bc_in)
                _assert_no_mps_fallback_warnings(caught)
                assert wm.watch_ops == [], f"k_eff=2 M={m_cnt} gam={gam} dev={dev} WATCH_OPS: {wm.watch_ops}"

                if dev.type == "mps" and m_cnt == 6 and gam > 0.5:
                    _, hits = profile_watch_ops_dispatch(lambda: bank.invert_bank(hf_out, hw_out, bc_in), dev=dev)
                    assert hits == [], f"profile_watch_ops_dispatch hits: {hits}"

                hf_chk, hw_chk = bank.forward(hf_rec, hw_rec, bc_in)
                assert float((hf_chk - hf_out).abs().amax().item()) < 2e-5
                assert float((hw_chk - hw_out).abs().amax().item()) < 2e-5
                assert _cos_flat(hf_chk, hf_out) >= 0.9999
                assert _cos_flat(hw_chk, hw_out) >= 0.9999
                recs[dev.type] = (hf_rec.cpu(), hw_rec.cpu())

            if "mps" in recs:
                assert _cos_flat(recs["cpu"][0], recs["mps"][0]) >= 0.9999
                assert _cos_flat(recs["cpu"][1], recs["mps"][1]) >= 0.9999
    _cleanup_mps()


# ===========================================================================
# 3. k_eff >= 3 Graceful Path (k_eff=3 M=4/5 and k_eff=4 M=4 full support)
# ===========================================================================


@torch.no_grad()
def test_m3_fast_unit_keff_ge_3_graceful_path() -> None:
    devs: List[torch.device] = [torch.device("cpu")]
    if _mps_available():
        devs.append(torch.device("mps:0"))

    for m_cnt, top_k in ((4, 3), (5, 3), (4, 4)):
        ranks = (4,) * m_cnt
        for dev in devs:
            bank = _make_bank(dev, d_dim=64, top_k=top_k, ranks=ranks, horizon_kappa=-0.10, gam_val=0.65)
            _warmup_bank(bank, dev, 64)
            hf_in = _det_harmonic((8, 64), device=dev, seed=71 + m_cnt + top_k)
            hw_in = _det_harmonic((8, 64), device=dev, seed=83 + m_cnt + top_k)
            bc_in = _det_harmonic((8, 64), device=dev, seed=97 + m_cnt + top_k)
            hf_out, hw_out = bank.forward(hf_in, hw_in, bc_in)

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with _MPSWatchMode() as wm:
                    hf_rec, hw_rec = bank.invert_bank(hf_out, hw_out, bc_in, max_iters=2)
            _assert_no_mps_fallback_warnings(caught)
            assert wm.watch_ops == [], f"k_eff={top_k} M={m_cnt} dev={dev} WATCH_OPS: {wm.watch_ops}"
            assert bool(torch.isfinite(hf_rec).all()) and bool(torch.isfinite(hw_rec).all())
            assert float((hf_rec.norm(dim=-1) - 1.0).abs().max().item()) <= 1e-5
            assert float((hw_rec.norm(dim=-1) - 1.0).abs().max().item()) <= 1e-5

            hf_chk, hw_chk = bank.forward(hf_rec, hw_rec, bc_in)
            assert float((hf_chk - hf_out).abs().amax().item()) < 2e-5
            assert float((hw_chk - hw_out).abs().amax().item()) < 2e-5
            assert _cos_flat(hf_chk, hf_out) >= 0.9999
            assert _cos_flat(hw_chk, hw_out) >= 0.9999
    _cleanup_mps()


# ===========================================================================
# 4. MoSSymplecticDomainSpecialist.invert_active_rows Zero-Sync & MSL Kernel Parity
# ===========================================================================


@torch.no_grad()
def test_m3_fast_unit_invert_active_rows_zero_sync() -> None:
    devs: List[torch.device] = [torch.device("cpu")]
    if _mps_available():
        devs.append(torch.device("mps:0"))

    for dev in devs:
        for scar_rank in (4, 8):
            for gam in (0.0, 0.35, 2.5):
                sp = MoSSymplecticDomainSpecialist(
                    "spec", d_form=64, d_world=64, d_bus=64, scar_rank=scar_rank, horizon_kappa=-0.10, seed=77
                ).to(device=dev)
                sp.gamma_form.fill_(gam)
                sp.gamma_world.fill_(gam)

                hf_in = _det_harmonic((16, 64), device=dev, seed=101)
                hw_in = _det_harmonic((16, 64), device=dev, seed=102)
                bc_in = _det_harmonic((16, 64), device=dev, seed=103)
                g_true = sp.compute_resonance(hw_in)
                hf_out, hw_out = sp.forward_active_rows(hf_in, hw_in, bc_in, g_true)

                # Warmup shader once on MPS before _MPSWatchMode
                if dev.type == "mps":
                    _ = sp.invert_active_rows(hf_out[:2], hw_out[:2], bc_in[:2], max_iters=1)

                for use_gate in (True, False):
                    gate_arg = g_true if use_gate else None
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        with _MPSWatchMode() as wm:
                            hf_rec, hw_rec = sp.invert_active_rows(
                                hf_out, hw_out, bc_in, gate_sel=gate_arg, max_iters=2 if gam > 1.0 else 32
                            )
                    _assert_no_mps_fallback_warnings(caught)
                    assert wm.watch_ops == [], f"invert_active_rows dev={dev} gate={use_gate} WATCH_OPS: {wm.watch_ops}"

                    if dev.type == "mps" and not use_gate:
                        _, hits = profile_watch_ops_dispatch(
                            lambda: sp.invert_active_rows(hf_out, hw_out, bc_in), dev=dev
                        )
                        assert hits == [], f"profile_watch_ops_dispatch hits: {hits}"

                    if gam == 0.0:
                        assert float((hf_rec - hf_out).abs().max().item()) <= 1e-6
                        assert float((hw_rec - hw_out).abs().max().item()) <= 1e-6
                    else:
                        g_chk = sp.compute_resonance(hw_rec) if gate_arg is None else gate_arg
                        hf_chk, hw_chk = sp.forward_active_rows(hf_rec, hw_rec, bc_in, g_chk)
                        assert float((hf_chk - hf_out).abs().amax().item()) < 2e-5
                        assert float((hw_chk - hw_out).abs().amax().item()) < 2e-5
                        assert _cos_flat(hf_chk, hf_out) >= 0.9999
                        assert _cos_flat(hw_chk, hw_out) >= 0.9999

        # Direct MSL vs PyTorch reference parity check on _mos_cayley_inv_step & _mos_cayley_inv_deriv_step
        if dev.type == "mps":
            r = 4
            d = 64
            b_cnt = 12
            u_t = _det_harmonic((1, r, d), device=dev, seed=301)
            b_t = _det_harmonic((1, r, d), device=dev, seed=302)
            g_uu = torch.bmm(u_t, u_t.transpose(-2, -1))
            g_ub = torch.bmm(u_t, b_t.transpose(-2, -1))
            g_bb = torch.bmm(b_t, b_t.transpose(-2, -1))
            x = _det_harmonic((b_cnt, d), device=dev, seed=303)
            c_base = _det_harmonic((b_cnt, r), device=dev, seed=304, normalize=False) * 0.6
            gate = torch.linspace(0.0, 0.45, b_cnt, device=dev)
            d_idx = torch.zeros(b_cnt, dtype=torch.int32, device=dev)
            r_per = torch.full((1,), r, dtype=torch.int32, device=dev)
            x_dot = _det_harmonic((b_cnt, 2, d), device=dev, seed=305, normalize=False)
            c_dot = _det_harmonic((b_cnt, 2, r), device=dev, seed=306, normalize=False) * 0.3

            y_step = _mos_cayley_inv_step(x, c_base * gate.unsqueeze(-1), d_idx, u_t, b_t, g_uu, g_ub, g_bb, r_per, dt=-1.0)
            y_msl, dy_msl, yd_msl = _mos_cayley_inv_deriv_step(
                x, c_base, gate, d_idx, u_t, b_t, g_uu, g_ub, g_bb, r_per, dt=-1.0, need_self=True, x_dot=x_dot, c_dot=c_dot
            )
            u_ref = u_t[0].T.unsqueeze(0).expand(b_cnt, d, r)
            vb_ref = b_t[0].T.unsqueeze(0) * c_base.unsqueeze(1)
            vd_ref = b_t[0].T.unsqueeze(0).unsqueeze(1) * c_dot.unsqueeze(2)
            y_ref, dy_ref, yd_ref, _ = cayley_woodbury_step_with_gate_deriv(
                x, u_ref, vb_ref, gate, dt=-1.0, x_dot=x_dot, v_dot_extra=vd_ref
            )
            assert float((y_step - y_ref).abs().max().item()) < 1e-5
            assert float((y_msl - y_ref).abs().max().item()) < 1e-5
            assert float((dy_msl - dy_ref).abs().max().item()) < 1e-5
            assert float((yd_msl - yd_ref).abs().max().item()) < 1e-5
    _cleanup_mps()


# ===========================================================================
# 5. invert_and_local_credit + step_no_grad_ Parity, FD Check & Loss Descent
# ===========================================================================


@torch.no_grad()
def test_m3_unit_invert_and_local_credit_parity_and_step() -> None:
    devs: List[torch.device] = [torch.device("cpu")]
    if _mps_available():
        devs.append(torch.device("mps:0"))

    # (a) CPU vs MPS parity & Zero-Sync across top_k in {1, 2}
    for top_k in (1, 2):
        creds: Dict[str, dict] = {}
        for dev in devs:
            bank = _make_bank(dev, d_dim=64, top_k=top_k, ranks=(4, 4, 4, 4), horizon_kappa=-0.10, gam_val=0.45)
            _warmup_bank(bank, dev, 64)
            hf0 = _det_harmonic((16, 64), device=dev, seed=11)
            hw0 = _det_harmonic((16, 64), device=dev, seed=12)
            bc0 = _det_harmonic((16, 64), device=dev, seed=13)
            ghf = _det_harmonic((16, 64), device=dev, seed=14)
            ghw = _det_harmonic((16, 64), device=dev, seed=15)
            hf1, hw1 = bank.forward(hf0, hw0, bc0)

            with _MPSWatchMode() as wm:
                cred = bank.invert_and_local_credit(hf1, hw1, bc0, ghf, ghw)
            assert wm.watch_ops == [], f"invert_and_local_credit WATCH_OPS: {wm.watch_ops}"
            assert set(cred.keys()) == {"hf_in", "hw_in", "ghf_in", "ghw_in", "grad_bus", "spec_grads"}
            creds[dev.type] = cred

        if "mps" in creds:
            for k in ("hf_in", "hw_in", "ghf_in", "ghw_in", "grad_bus"):
                assert _cos_flat(creds["cpu"][k], creds["mps"][k]) >= 0.9999
            for d_nm, g_dict in creds["cpu"]["spec_grads"].items():
                for gk, gv in g_dict.items():
                    mv = creds["mps"]["spec_grads"][d_nm][gk]
                    if float(gv.abs().max().item()) > 1e-6:
                        assert _cos_flat(gv, mv) >= 0.9999

    # (b) Central FD check on ghw_in (eps=5e-4) & horizon_kappa (eps=1e-3) + cos_sim==1.0
    for dev in devs:
        mos = MoSGeodesicDomainBank(16, 16, 16, top_k=2).to(dev)
        dom_poles = build_harmonic_unit_frame(4, 16, phase_seed=9101, device=dev)
        for idx, name in enumerate(("d0", "d1", "d2", "d3")):
            mos.register_specialist(name, scar_rank=4, horizon_kappa=-0.10, seed=2026091 + idx * 97, init_pole=dom_poles[idx])
        for sp in mos.specialists.values():
            sp.gamma_form.fill_(0.22)
            sp.gamma_world.fill_(0.18)

        hf0 = build_harmonic_unit_frame(4, 16, phase_seed=11, device=dev)
        hw0 = project_rows_to_unit_sphere(build_harmonic_unit_frame(4, 16, phase_seed=12, device=dev) + 0.35 * dom_poles[0].unsqueeze(0))
        bc0 = build_harmonic_unit_frame(4, 16, phase_seed=13, device=dev)
        ghf = build_harmonic_unit_frame(4, 16, phase_seed=14, device=dev)
        ghw = build_harmonic_unit_frame(4, 16, phase_seed=15, device=dev)

        hf1, hw1 = mos.forward(hf0, hw0, bc0)
        cred = mos.invert_and_local_credit(hf1, hw1, bc0, ghf, ghw)
        dir_v = build_harmonic_unit_frame(4, 16, phase_seed=19, device=dev)
        eps_hw = 5e-4
        hfp, hwp = mos.forward(hf0, hw0 + eps_hw * dir_v, bc0)
        hfm, hwm = mos.forward(hf0, hw0 - eps_hw * dir_v, bc0)
        fd_hw = (float(((hfp * ghf).sum() + (hwp * ghw).sum()).cpu()) - float(((hfm * ghf).sum() + (hwm * ghw).sum()).cpu())) / (2.0 * eps_hw)
        ana_hw = float((cred["ghw_in"] * dir_v).sum().cpu())
        assert abs(ana_hw - fd_hw) / max(1e-4, abs(fd_hw)) < 0.02

        d0 = mos.specialists["d0"]
        ana_k = float(cred["spec_grads"]["d0"]["horizon_kappa"].cpu())
        eps_k = 1e-3
        k0 = float(d0.horizon_kappa.cpu())
        d0.horizon_kappa.fill_(k0 + eps_k)
        hfp, hwp = mos.forward(hf0, hw0, bc0)
        d0.horizon_kappa.fill_(k0 - eps_k)
        hfm, hwm = mos.forward(hf0, hw0, bc0)
        d0.horizon_kappa.fill_(k0)
        fd_k = (float(((hfp * ghf).sum() + (hwp * ghw).sum()).cpu()) - float(((hfm * ghf).sum() + (hwm * ghw).sum()).cpu())) / (2.0 * eps_k)
        assert abs(ana_k - fd_k) / max(1e-6, abs(fd_k)) < 0.02

        hw_pole = d0.domain_pole.detach().unsqueeze(0).expand(4, 16).clone()
        hf1p, hw1p = mos.forward(hf0, hw_pole, bc0)
        credp = mos.invert_and_local_credit(hf1p, hw1p, bc0, ghf, ghw)
        assert abs(float(credp["spec_grads"]["d0"]["horizon_kappa"].cpu())) < 1e-6

        # (c) 3-step step_no_grad_ loss descent
        bank_tr = _make_bank(dev, d_dim=64, top_k=2, ranks=(4, 4, 4, 4), horizon_kappa=0.10, gam_val=0.50)
        _warmup_bank(bank_tr, dev, 64)
        hf_in = _det_harmonic((16, 64), device=dev, seed=201)
        hw_in = _det_harmonic((16, 64), device=dev, seed=202)
        bc_in = _det_harmonic((16, 64), device=dev, seed=203)
        hf_tgt = _det_harmonic((16, 64), device=dev, seed=204)
        hw_tgt = _det_harmonic((16, 64), device=dev, seed=205)

        losses: List[float] = []
        for _ in range(3):
            ho_f, ho_w = bank_tr.forward(hf_in, hw_in, bc_in)
            losses.append(float((ho_f - hf_tgt).square().mean().cpu()) + float((ho_w - hw_tgt).square().mean().cpu()))
            ghf_o = (ho_f - hf_tgt) * (2.0 / ho_f.numel())
            ghw_o = (ho_w - hw_tgt) * (2.0 / ho_w.numel())
            with _MPSWatchMode() as wm:
                c_step = bank_tr.invert_and_local_credit(ho_f, ho_w, bc_in, ghf_o, ghw_o)
                bank_tr.step_no_grad_(c_step)
            assert wm.watch_ops == []
            assert all(not p.requires_grad and bool(torch.isfinite(p).all()) for p in bank_tr.parameters())

        hf_fin, hw_fin = bank_tr.forward(hf_in, hw_in, bc_in)
        final_loss = float((hf_fin - hf_tgt).square().mean().cpu()) + float((hw_fin - hw_tgt).square().mean().cpu())
        assert final_loss < losses[0]
    _cleanup_mps()


# ===========================================================================
# 6. .sfield.scar & MoS Container CRC32/mmap Roundtrip & ElasticCapacityGear
# ===========================================================================


@torch.no_grad()
def test_m3_fast_unit_sfield_scar_and_mos_container_crc32_mmap(tmp_path: Path) -> None:
    # (a) Direct MoSGeodesicDomainBank container save/load + byte-flip CRC32 tamper
    bank = _make_bank(torch.device("cpu"), d_dim=64, top_k=2, ranks=(4, 8, 4, 4), horizon_kappa=0.15, gam_val=0.45)
    mos_path = tmp_path / "mos_bank.sfield.scar"
    n_bytes = bank.save_packed_mos_container(mos_path)
    assert n_bytes > 0 and mos_path.exists()

    bank_loaded = MoSGeodesicDomainBank.load_packed_mos_container(mos_path, verify_crc=True)
    assert list(bank_loaded.specialists.keys()) == list(bank.specialists.keys())
    hf_in = _det_harmonic((8, 64), device="cpu", seed=311)
    hw_in = _det_harmonic((8, 64), device="cpu", seed=312)
    bc_in = _det_harmonic((8, 64), device="cpu", seed=313)
    hf_o0, hw_o0 = bank.forward(hf_in, hw_in, bc_in)
    hf_o1, hw_o1 = bank_loaded.forward(hf_in, hw_in, bc_in)
    assert float((hf_o0 - hf_o1).abs().max().item()) < 1e-5
    assert float((hw_o0 - hw_o1).abs().max().item()) < 1e-5

    hf_r0, hw_r0 = bank.invert_bank(hf_o0, hw_o0, bc_in)
    hf_r1, hw_r1 = bank_loaded.invert_bank(hf_o1, hw_o1, bc_in)
    assert float((hf_r0 - hf_r1).abs().max().item()) < 1e-5
    assert float((hw_r0 - hw_r1).abs().max().item()) < 1e-5

    bad_mos = tmp_path / "mos_bank_tampered.sfield.scar"
    raw = bytearray(mos_path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    bad_mos.write_bytes(bytes(raw))
    with pytest.raises((ValueError, RuntimeError, OSError), match="(?i)crc|corrupt"):
        MoSGeodesicDomainBank.load_packed_mos_container(bad_mos, verify_crc=True)

    # (b) ScarFieldEngine with mounted MoS + ElasticCapacityGear + .sfield.scar mmap/CRC32
    cfg = ScarFieldConfig(d_form=64, d_world=64, d_bus=64, d_key=64, num_macro_cycles=2, wy_chunk_size=16)
    eng = ScarFieldEngine(cfg)
    eng_bank = _make_bank(torch.device("cpu"), d_dim=64, top_k=2, ranks=(4, 4, 4, 4), horizon_kappa=0.15, gam_val=0.35)
    eng.mount_mos_domain_bank(eng_bank)

    st = eng.init_state(2)
    base_bytes = st.total_state_bytes
    for preset in ("eco", "balanced", "deep", "frontier"):
        gear = ElasticCapacityGear.from_preset(preset, cfg.num_macro_cycles)
        eng.mos_domain_bank.top_k = gear.mos_top_k  # type: ignore[union-attr]
        assert st.total_state_bytes == base_bytes

    ids = (torch.arange(32, dtype=torch.long).reshape(2, 16) * 17 + 5) % 251 + 1
    out = eng.forward_sequence(ids, adaptive_depth=False)
    hf_est, hw_est = eng.invert_reasoning_cycles(
        out["h_form"],
        out["h_world"],
        out["bus_ctx"],
        cycle_bus_ctxs=out["cycle_bus_ctxs"],
        extra_proper_times=out["extra_proper_times"],
        step_mask=out["step_mask"],
        extra_step_mask=out["extra_step_mask"],
    )
    hf_raw, hw_raw, surp = eng.frontend(ids)
    hf_p, hw_p = eng.flow_percept(hf_raw, hw_raw, hf_raw, num_steps=2, step_mask=None)
    v_sym = project_rows_to_unit_sphere(eng.head.out_bus_anchors)[ids.long().clamp(0, cfg.vocab_size - 1)]
    hf_b, _, _, _ = eng.bus.forward_sequence(
        hf_p, hw_p, surp, state=eng.init_state(2), chunk_size=cfg.wy_chunk_size, v_shock_hint=v_sym, byte_ids=ids
    )
    assert max(float((hf_est - hf_b).abs().max().item()), float((hw_est - hw_p).abs().max().item())) < 2e-5

    eng_path = tmp_path / "eng_mos.sfield.scar"
    eng.save_packed_scar_container(eng_path)
    ct = None
    try:
        loaded_eng, ct = ScarFieldEngine.load_packed_scar_mmap(eng_path, verify_crc=True)
        assert loaded_eng.mos_domain_bank is not None
        assert set(loaded_eng.mos_domain_bank.specialists.keys()) == set(eng_bank.specialists.keys())
        s_orig = out["scores"]
        s_load = loaded_eng.forward_sequence(ids, adaptive_depth=False)["scores"]
        assert float((s_orig - s_load).abs().max().item()) < 1e-4
    finally:
        if ct is not None:
            ct.close()
            ct.close()

    bad_eng = tmp_path / "eng_mos_tampered.sfield.scar"
    eraw = bytearray(eng_path.read_bytes())
    eraw[len(eraw) // 2] ^= 0xFF
    bad_eng.write_bytes(bytes(eraw))
    with pytest.raises((ValueError, RuntimeError, OSError), match="(?i)crc|corrupt"):
        ScarFieldEngine.load_packed_scar_mmap(bad_eng, verify_crc=True)


# ===========================================================================
# 7. Edge: gam_val = 2.5 & Non-Uniform Ranks (including r=12 > 8 fallback)
# ===========================================================================


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS unavailable")
@torch.no_grad()
def test_m3_fast_edge_gam_2_5_and_non_uniform_rank() -> None:
    dev = torch.device("mps:0")
    cases = [
        (4, 1, (4, 4, 4, 4), 1),
        (6, 1, (4, 4, 4, 4, 4, 4), 2),
        (4, 2, (4, 4, 4, 4), 1),
        (4, 2, (4, 4, 4, 4), 2),
        (4, 2, (4, 4, 4, 4), 32),
        (6, 2, (4, 4, 4, 4, 4, 4), 1),
        (4, 2, (4, 8, 4, 8), 1),
        (4, 2, (4, 8, 12, 4), 1),
    ]
    for idx, (m_cnt, top_k, ranks, max_iters) in enumerate(cases):
        bank = _make_bank(dev, d_dim=64, top_k=top_k, ranks=ranks, horizon_kappa=0.15, gam_val=2.5)
        if idx == 0:
            _warmup_bank(bank, dev, 64)
        hf_in = _det_harmonic((24, 64), device=dev, seed=401 + idx)
        hw_in = _det_harmonic((24, 64), device=dev, seed=421 + idx)
        bc_in = _det_harmonic((24, 64), device=dev, seed=441 + idx)
        hf_out, hw_out = bank.forward(hf_in, hw_in, bc_in)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with _MPSWatchMode() as wm:
                hf_rec, hw_rec = bank.invert_bank(hf_out, hw_out, bc_in, max_iters=max_iters, tol=1e-6)
        _assert_no_mps_fallback_warnings(caught)
        assert wm.watch_ops == [], f"case={idx} ranks={ranks} WATCH_OPS: {wm.watch_ops}"

        hf_chk, hw_chk = bank.forward(hf_rec, hw_rec, bc_in)
        assert float((hf_chk - hf_out).abs().amax().item()) < 2e-5
        assert float((hw_chk - hw_out).abs().amax().item()) < 2e-5
        assert _cos_flat(hf_chk, hf_out) >= 0.9999
        assert _cos_flat(hw_chk, hw_out) >= 0.9999
    _cleanup_mps()


# ===========================================================================
# 8. Edge: Collinear, Antipodal, Nearly Collinear & Knife-Edge Top-K Tie
# ===========================================================================


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS unavailable")
@torch.no_grad()
def test_m3_fast_edge_collinear_and_degenerate_2x2_det() -> None:
    dev = torch.device("mps:0")

    # (a) Identical & antipodal poles [p0, p0, -p0] -> det(J_2x2) == 0
    p0 = _det_harmonic((64,), device=dev, seed=501)
    poles_a = torch.stack((p0, p0.clone(), -p0.clone()), dim=0)
    bank_a = _make_bank(dev, d_dim=64, top_k=2, ranks=(4, 4, 4), poles=poles_a, horizon_kappa=0.15, gam_val=0.55)
    _warmup_bank(bank_a, dev, 64)
    hf_a = _det_harmonic((24, 64), device=dev, seed=502)
    hw_a = p0.unsqueeze(0).expand(24, 64).clone()
    bc_a = _det_harmonic((24, 64), device=dev, seed=503)
    hfo_a, hwo_a = bank_a.forward(hf_a, hw_a, bc_a)
    with _MPSWatchMode() as wm_a:
        hfr_a, hwr_a = bank_a.invert_bank(hfo_a, hwo_a, bc_a)
    assert wm_a.watch_ops == []
    assert bool(torch.isfinite(hfr_a).all()) and bool(torch.isfinite(hwr_a).all())
    hfc_a, hwc_a = bank_a.forward(hfr_a, hwr_a, bc_a)
    assert float((hfc_a - hfo_a).abs().amax().item()) < 2e-5
    assert float((hwc_a - hwo_a).abs().amax().item()) < 2e-5
    assert _cos_flat(hfc_a, hfo_a) >= 0.9999 and _cos_flat(hwc_a, hwo_a) >= 0.9999

    # (b) Nearly collinear poles normalize(p0 + 1e-6 * p_perp) -> det ~ 0
    p_raw = _det_harmonic((64,), device=dev, seed=504)
    p_perp = project_rows_to_unit_sphere((p_raw - (p_raw * p0).sum() * p0).unsqueeze(0)).squeeze(0)
    p1_near = project_rows_to_unit_sphere((p0 + 1e-6 * p_perp).unsqueeze(0)).squeeze(0)
    poles_b = torch.stack((p0, p1_near, -p0.clone()), dim=0)
    bank_b = _make_bank(dev, d_dim=64, top_k=2, ranks=(4, 4, 4), poles=poles_b, horizon_kappa=0.15, gam_val=0.65)
    hfo_b, hwo_b = bank_b.forward(hf_a, hw_a, bc_a)
    with _MPSWatchMode() as wm_b:
        hfr_b, hwr_b = bank_b.invert_bank(hfo_b, hwo_b, bc_a)
    assert wm_b.watch_ops == []
    assert bool(torch.isfinite(hfr_b).all()) and bool(torch.isfinite(hwr_b).all())
    hfc_b, hwc_b = bank_b.forward(hfr_b, hwr_b, bc_a)
    assert float((hfc_b - hfo_b).abs().amax().item()) < 2e-5
    assert float((hwc_b - hwo_b).abs().amax().item()) < 2e-5

    # (c) Knife-edge top_k tie (g_1 - g_2 < 5e-6, top_k=2, M=4)
    poles_c = build_harmonic_unit_frame(4, 64, phase_seed=509, device=dev)
    bisector = project_rows_to_unit_sphere((poles_c[0] + poles_c[1] + poles_c[2]).unsqueeze(0)).squeeze(0)
    hw_c = bisector.unsqueeze(0).expand(24, 64).clone()
    hw_c[1::2] = project_rows_to_unit_sphere(hw_c[1::2] + 1e-6 * poles_c[2].unsqueeze(0))
    bank_c = _make_bank(dev, d_dim=64, top_k=2, ranks=(4, 4, 4, 4), poles=poles_c, horizon_kappa=0.15, gam_val=0.65)
    hfo_c, hwo_c = bank_c.forward(hf_a, hw_c, bc_a)
    with _MPSWatchMode() as wm_c:
        hfr_c, hwr_c = bank_c.invert_bank(hfo_c, hwo_c, bc_a)
    assert wm_c.watch_ops == []
    assert bool(torch.isfinite(hfr_c).all()) and bool(torch.isfinite(hwr_c).all())
    hfc_c, hwc_c = bank_c.forward(hfr_c, hwr_c, bc_a)
    assert float((hfc_c - hfo_c).abs().amax().item()) < 2e-5
    assert float((hwc_c - hwo_c).abs().amax().item()) < 2e-5
    assert _cos_flat(hfc_c, hfo_c) >= 0.9999 and _cos_flat(hwc_c, hwo_c) >= 0.9999
    _cleanup_mps()


# ===========================================================================
# 9. Edge: IEEE-754 Extremes, NaN Isolation, Degenerate Shapes & Dtypes
# ===========================================================================


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS unavailable")
@torch.no_grad()
def test_m3_fast_edge_ieee754_extremes_and_nan_isolation() -> None:
    dev = torch.device("mps:0")
    bank = _make_bank(dev, d_dim=64, top_k=2, ranks=(4, 4, 4, 4), horizon_kappa=0.15, gam_val=0.25)
    _warmup_bank(bank, dev, 64)

    # (a) +/-0.0, 1e-40 subnormals (CPU-staged so MPS FTZ doesn't flush before kernel entry), 1e-35, 1e20, 1e35
    base = _det_harmonic((8, 64), device=dev, seed=601, normalize=False)
    for scale in (0.0, -0.0, 1e-40, 1e-35, 1e20, 1e35):
        if scale == 1e-40:
            x_s = (base.cpu() * scale).to(dev)
            assert float(x_s.abs().max().item()) > 0.0
        else:
            x_s = base * scale
        u_s = project_rows_to_unit_sphere(x_s)
        hf_o, hw_o = bank.forward(u_s, u_s, x_s)
        with _MPSWatchMode() as wm:
            hf_r, hw_r = bank.invert_bank(hf_o, hw_o, x_s)
        assert wm.watch_ops == []
        assert bool(torch.isfinite(hf_r).all()) and bool(torch.isfinite(hw_r).all())

        # Direct unnormalized extreme inputs into invert_bank
        with _MPSWatchMode() as wm_raw:
            hf_raw_r, hw_raw_r = bank.invert_bank(x_s, x_s, x_s)
        assert wm_raw.watch_ops == []
        assert bool(torch.isfinite(hf_raw_r).all()) and bool(torch.isfinite(hw_raw_r).all())

    # (b) gam=0.0, n_rows in {0, 1}, top_k > M, enabled=False, M=0, pinned=[]
    bank0 = _make_bank(dev, d_dim=64, top_k=2, ranks=(4, 4, 4, 4), horizon_kappa=0.15, gam_val=0.0)
    hf0 = _det_harmonic((8, 64), device=dev, seed=602)
    hw0 = _det_harmonic((8, 64), device=dev, seed=603)
    bc0 = _det_harmonic((8, 64), device=dev, seed=604)
    hfr0, hwr0 = bank0.invert_bank(hf0, hw0, bc0)
    assert float((hfr0 - hf0).abs().max().item()) <= 1e-6 and float((hwr0 - hw0).abs().max().item()) <= 1e-6

    bank_gt = _make_bank(dev, d_dim=64, top_k=8, ranks=(4, 4), horizon_kappa=0.15, gam_val=0.40)
    for nr in (0, 1):
        hfn = _det_harmonic((nr, 64), device=dev, seed=605)
        hwn = _det_harmonic((nr, 64), device=dev, seed=606)
        bcn = _det_harmonic((nr, 64), device=dev, seed=607)
        hf_on, hw_on = bank_gt.forward(hfn, hwn, bcn)
        with _MPSWatchMode() as wm_n:
            hf_rn, hw_rn = bank_gt.invert_bank(hf_on, hw_on, bcn)
        assert wm_n.watch_ops == [] and hf_rn.shape == (nr, 64) and hw_rn.shape == (nr, 64)
        if nr > 0:
            hf_cn, hw_cn = bank_gt.forward(hf_rn, hw_rn, bcn)
            assert float((hf_cn - hf_on).abs().amax().item()) < 2e-5
            assert float((hw_cn - hw_on).abs().amax().item()) < 2e-5

    bank.enabled = False
    r_df, r_dw = bank.invert_bank(hf0, hw0, bc0)
    assert float((r_df - hf0).abs().max().item()) == 0.0 and float((r_dw - hw0).abs().max().item()) == 0.0
    bank.enabled = True

    bank.set_pinned_domains([])
    r_pf, r_pw = bank.invert_bank(hf0, hw0, bc0)
    assert float((r_pf - hf0).abs().max().item()) == 0.0 and float((r_pw - hw0).abs().max().item()) == 0.0
    bank.set_pinned_domains(None)

    empty_bank = MoSGeodesicDomainBank(64, 64, 64, top_k=2).to(dev)
    r_ef, r_ew = empty_bank.invert_bank(hf0, hw0, bc0)
    assert float((r_ef - hf0).abs().max().item()) == 0.0 and float((r_ew - hw0).abs().max().item()) == 0.0

    # (c) float32/float16/bfloat16 & 2D/3D shapes
    for shape in ((16, 64), (4, 16, 64)):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            hfd = _det_harmonic(shape, device=dev, dtype=dtype, seed=611)
            hwd = _det_harmonic(shape, device=dev, dtype=dtype, seed=612)
            bcd = _det_harmonic(shape, device=dev, dtype=dtype, seed=613)
            hfo_d, hwo_d = bank.forward(hfd, hwd, bcd)
            with _MPSWatchMode() as wm_d:
                hfr_d, hwr_d = bank.invert_bank(hfo_d, hwo_d, bcd)
            assert wm_d.watch_ops == []
            assert hfr_d.shape == shape and hwr_d.shape == shape
            assert hfr_d.dtype == dtype and hwr_d.dtype == dtype
            if dtype == torch.float32:
                assert float((hfr_d - hfd).abs().amax().item()) < 2e-5
                assert float((hwr_d - hwd).abs().amax().item()) < 2e-5

    # (d) 1 NaN row alongside clean sibling rows (zero cross-row bleed)
    hf_sib = _det_harmonic((16, 64), device=dev, seed=621)
    hw_sib = _det_harmonic((16, 64), device=dev, seed=622)
    bc_sib = _det_harmonic((16, 64), device=dev, seed=623)
    hfo_sib, hwo_sib = bank.forward(hf_sib, hw_sib, bc_sib)
    hfo_dirty = hfo_sib.clone()
    hwo_dirty = hwo_sib.clone()
    hfo_dirty[3, 0] = float("nan")
    hwo_dirty[3, 1] = float("nan")
    with _MPSWatchMode() as wm_nan:
        hfr_nan, hwr_nan = bank.invert_bank(hfo_dirty, hwo_dirty, bc_sib)
    assert wm_nan.watch_ops == []
    clean_mask = torch.arange(16, device=dev) != 3
    assert bool(torch.isfinite(hfr_nan[clean_mask]).all())
    assert bool(torch.isfinite(hwr_nan[clean_mask]).all())
    assert float((hfr_nan[clean_mask] - hf_sib[clean_mask]).abs().amax().item()) < 2e-5
    assert float((hwr_nan[clean_mask] - hw_sib[clean_mask]).abs().amax().item()) < 2e-5
    _cleanup_mps()


# ===========================================================================
# 10. Scale & Wall-Clock: bsz=16, T=192, top_k in {1, 2}, D in {64, 128}
# ===========================================================================


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS unavailable")
@torch.no_grad()
def test_m3_scale_bsz16_t192_topk1_and_topk2_mps() -> None:
    dev = torch.device("mps:0")
    for d_dim in (64, 128):
        for top_k, m_cnt, gams in ((1, 4, (0.35, 2.5)), (2, 4, (0.35, 2.5)), (2, 6, (2.5,))):
            for gam in gams:
                rank_list = (4, 8) if (d_dim == 128 and top_k == 2 and m_cnt == 6 and gam == 2.5) else (4,)
                for rank in rank_list:
                    bank = _make_bank(
                        dev,
                        d_dim=d_dim,
                        top_k=top_k,
                        ranks=(rank,) * m_cnt,
                        horizon_kappa=0.15,
                        gam_val=gam,
                    )
                    # Warmup [1, 4, D] first (outside timing & _MPSWatchMode)
                    hf_w = _det_harmonic((1, 4, d_dim), device=dev, seed=701)
                    hw_w = _det_harmonic((1, 4, d_dim), device=dev, seed=702)
                    bc_w = _det_harmonic((1, 4, d_dim), device=dev, seed=703)
                    _ = bank.invert_bank(*bank.forward(hf_w, hw_w, bc_w), bc_w, max_iters=1)

                    n_reps = 3 if (top_k == 2 and m_cnt == 6 and gam == 2.5) else 1
                    for rep in range(n_reps):
                        hf_in = _det_harmonic((16, 192, d_dim), device=dev, seed=710 + rep * 7 + d_dim)
                        hw_in = _det_harmonic((16, 192, d_dim), device=dev, seed=720 + rep * 7 + d_dim)
                        bc_in = _det_harmonic((16, 192, d_dim), device=dev, seed=730 + rep * 7 + d_dim)
                        hf_out, hw_out = bank.forward(hf_in, hw_in, bc_in)

                        torch.mps.synchronize()
                        t0 = time.perf_counter()
                        hf_rec, hw_rec = bank.invert_bank(hf_out, hw_out, bc_in)
                        torch.mps.synchronize()
                        dt_s = time.perf_counter() - t0

                        if rep == 0:
                            with warnings.catch_warnings(record=True) as caught:
                                warnings.simplefilter("always")
                                with _MPSWatchMode() as wm:
                                    hf_rec, hw_rec = bank.invert_bank(hf_out, hw_out, bc_in)
                            _assert_no_mps_fallback_warnings(caught)
                            assert wm.watch_ops == [], (
                                f"D={d_dim} rank={rank} k={top_k} M={m_cnt} gam={gam} WATCH_OPS: {wm.watch_ops}"
                            )

                        assert_driver_memory_bounded(dev, MAX_DRIVER_BYTES)
                        assert dt_s < 2.0, (
                            f"invert_bank D={d_dim} rank={rank} k={top_k} M={m_cnt} gam={gam} took {dt_s:.3f}s >= 2.0s"
                        )

                        hf_chk, hw_chk = bank.forward(hf_rec, hw_rec, bc_in)
                        assert float((hf_chk - hf_out).abs().amax().item()) < 2e-5
                        assert float((hw_chk - hw_out).abs().amax().item()) < 2e-5
                        assert _cos_flat(hf_chk, hf_out) >= 0.9999
                        assert _cos_flat(hw_chk, hw_out) >= 0.9999
    _cleanup_mps()


# ===========================================================================
# 11. AST Zero-Sync, Post-Backprop, Zero-Gaussian & Zero-Facade Gate
# ===========================================================================


@torch.no_grad()
def test_m3_fast_ast_zero_sync_post_backprop_zero_gaussian_elastic_mos() -> None:
    targets = [
        REPO_ROOT / "scar_field" / "elastic_mos.py",
        REPO_ROOT / "tests" / "test_mos_m3.py",
    ]
    assert scan_all_active_paths_for_syncs([REPO_ROOT / "scar_field" / "elastic_mos.py"]) == []
    assert scan_files_for_autograd(targets) == []
    assert scan_files_for_gaussians(targets) == []
    assert scan_files_for_legacy_facades([REPO_ROOT / "scar_field" / "elastic_mos.py"]) == []
    assert scan_hot_paths_for_float64([("scar_field/elastic_mos.py", REPO_ROOT / "scar_field" / "elastic_mos.py")]) == []

    bank = _make_bank(torch.device("cpu"), d_dim=64, top_k=2, ranks=(4, 8, 4, 4), horizon_kappa=0.15, gam_val=0.5)
    assert all(not p.requires_grad for p in bank.parameters())

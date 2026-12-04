"""ScarField v8.0 — Geodesic Macro-Scout Fleet & Shared-Crystal E8 Swarm.

Implements the three canonical tiers of the `ScarField v8.0` Macro-Scout Geodesic Fleet
(`docs/SCARFIELD_V7_5_FUSED_AND_V8_MACRO_SCOUT_FLEET.md`, Zero-Facade / Zero-Legacy):

  1. **Level 1 — Concurrent Multi-Stream GPU SM Saturation**:
       - Exploits `ScarField`'s ultra-compact `~1.35 GiB` training VRAM (`9.53 MiB` `.sfield.scar`,
         reversible `O(1)` Cayley activations, `O(1)` `KalmanBusState`, single-buffer `RiemannianMuon`)
         to dispatch `M = 4..8` simultaneous Macro-Scouts across independent `torch.cuda.Stream`s
         in zero-host-sync lockstep waves (`Phase A: S1 Scout -> Phase B: Fwd -> Phase C: Bwd+Muon`).

  2. **Level 2 — Specialist Macro-Scouts + Biorthogonal Tangent-Space Geodesic Merge**:
       - Eliminates sequential multi-task gradient interference (`Prose`, `Code-AST`, `Long-Horizon
         Biorthogonal Passkey`, `Stateful O(1) Chat & 0x00 Safety`) by evolving `M` domain/horizon
         specialists for `H` local steps, mapping their chords to `T_{w_0} S^{I-1}` via exact
         Riemannian `Log_{w_0}(w_m)`, removing negative-cosine conflicts (`<Delta_m, Delta_n> < 0`),
         solving the `[M x M]` Biorthogonal Dual Gram system `((1 - lam) U U^T + lam I) c = alpha`
         so unique specialist directions suffer zero `1/M` dilution while redundant directions
         deduplicate automatically, retracting via exact `Exp_{w_0}`, and running `1x` fleet-wide
         `heal_all_e8_scars` per `M * H` steps.

  3. **Level 3 — Shared-Crystal Gosset `E_8` MoS Swarm (`SharedCrystalMacroSwarm`)**:
       - Shares `1` read-only `1.000 bpw` Gosset `E_8` substrate crystal by pointer across `S = 8..16`
         ultralight workers (`0 B` of `[O, I]` `weight_sphere` per worker, `~31x` fewer mutable
         parameters, skipping `[O, I]` weight-gradient GEMMs) that evolve ONLY ternary atomic scars
         `(a_scar, b_scar, gamma_scar)` + cap poles, then distills winning scar innovations directly
         back into the master `1.000 bpw` `E_8` crystal (`Delta = +0 B` `.sfield.scar` footprint!).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from scar_cache.sinkhorn_rebasin import project_sinkhorn_bijection
from scar_field.cayley_geodesic import HorizonCulledSymplecticGenerator
import scar_field.e8_lattice as _e8_mod
from scar_field.e8_lattice import (
    E8SphericalLinear,
    PackedE8TernaryMatrix,
    fwht64_rademacher,
    pack_ternary_2bit,
    project_rows_to_unit_sphere,
    quantize_ternary_pure,
    riemannian_exp_retract_2d,
    riemannian_log_chord_2d,
    solve_safe,
    svd_reduced_safe,
    unpack_ternary_2bit,
)
from scar_field.engine import ScarFieldEngine
from scar_field.harmonic_native_learning import ScarFieldHarmonicNativeTrainer
from scar_field.riemannian_muon import heal_all_e8_scars


@dataclass(frozen=True)
class MacroScoutSpec:
    """Configuration of a specialist Macro-Scout inside `MacroScoutGeodesicFleet`."""

    name: str
    weight: float = 1.0
    lr_scale: float = 1.0
    owns_biorth_organ: bool = False


@dataclass(frozen=True)
class MacroBatchSpec:
    """Zero-sync batch payload returned by a Macro-Scout sampler for one local step."""

    byte_ids: torch.Tensor
    paired_translation_ids: Optional[torch.Tensor] = None
    out_of_cone_mask: Optional[torch.Tensor] = None
    target_loss_mask: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class GeodesicMergeTelemetry:
    """Audit telemetry emitted at each `H`-step Biorthogonal Geodesic Fleet merge."""

    num_scouts: int
    local_steps_per_scout: int
    total_fleet_steps: int
    conflict_pairs_projected: int
    mean_offdiag_gram_cosine: float
    mean_tangent_chord_rad: float
    scout_mean_cap_losses: Dict[str, float]
    biorth_gain_after_merge: float
    rebasin_permutations_applied: int = 0
    rebasin_mean_affinity_gain: float = 0.0
    _lazy_dev_resolver: Optional[Callable[[], Dict[str, Any]]] = field(default=None, repr=False, compare=False)

    def __getattribute__(self, name: str) -> Any:
        if name in (
            "conflict_pairs_projected",
            "mean_offdiag_gram_cosine",
            "mean_tangent_chord_rad",
            "scout_mean_cap_losses",
            "biorth_gain_after_merge",
            "rebasin_permutations_applied",
            "rebasin_mean_affinity_gain",
        ):
            resolver = object.__getattribute__(self, "_lazy_dev_resolver")
            if resolver is not None:
                object.__setattr__(self, "_lazy_dev_resolver", None)
                resolved = resolver()
                for k, v in resolved.items():
                    object.__setattr__(self, k, v)
        return object.__getattribute__(self, name)


@dataclass(frozen=True)
class SharedCrystalSwarmTelemetry:
    """Audit telemetry emitted by `SharedCrystalMacroSwarm.distill_into_master_crystal`."""

    num_swarm_workers: int
    mutable_params_per_worker: int
    master_total_params: int
    param_reduction_ratio_x: float
    conflict_pairs_projected: int
    crystal_layers_distilled: int
    mean_scar_innovation_fro: float
    rebasin_permutations_applied: int = 0
    rebasin_mean_affinity_gain: float = 0.0
    _lazy_dev_resolver: Optional[Callable[[], Dict[str, Any]]] = field(default=None, repr=False, compare=False)

    def __getattribute__(self, name: str) -> Any:
        if name in (
            "conflict_pairs_projected",
            "crystal_layers_distilled",
            "mean_scar_innovation_fro",
            "rebasin_permutations_applied",
            "rebasin_mean_affinity_gain",
        ):
            resolver = object.__getattribute__(self, "_lazy_dev_resolver")
            if resolver is not None:
                object.__setattr__(self, "_lazy_dev_resolver", None)
                resolved = resolver()
                for k, v in resolved.items():
                    object.__setattr__(self, k, v)
        return object.__getattribute__(self, name)


def _lazy_dev_resolver(
    *,
    specs: Optional[Sequence[MacroScoutSpec]] = None,
    loss_t_dev: Optional[torch.Tensor] = None,
    explicit_losses: Optional[Dict[str, float]] = None,
    bus_ref: Optional[Any] = None,
    chord_ts: Optional[Sequence[torch.Tensor]] = None,
    conf_ts: Optional[Sequence[torch.Tensor]] = None,
    gram_ts: Optional[Sequence[torch.Tensor]] = None,
    rb_changed_ts: Optional[Sequence[torch.Tensor]] = None,
    rb_gain_ts: Optional[Sequence[torch.Tensor]] = None,
    scar_fro_ts: Optional[Sequence[torch.Tensor]] = None,
    mode: str = "merge",
) -> Callable[[], Dict[str, Any]]:
    """Deferred host-boundary telemetry resolver (`0` GPU syncs until host reads attribute)."""
    specs_snap = list(specs) if specs is not None else []

    def _resolve() -> Dict[str, Any]:
        if mode == "scalar":
            return {"scalar": float(loss_t_dev.detach().item()) if loss_t_dev is not None else 0.0}
        if mode == "round_only":
            losses_host = loss_t_dev.detach().cpu().tolist() if loss_t_dev is not None else []
            bg_host = float(bus_ref.biorth_gain.item()) if (bus_ref is not None and hasattr(bus_ref, "biorth_gain")) else 0.0
            return {
                "scout_mean_cap_losses": {sp.name: round(float(v), 4) for sp, v in zip(specs_snap, losses_host)},
                "biorth_gain_after_merge": round(bg_host, 4),
            }
        if mode == "swarm":
            tot_conf = int(round(float(torch.stack(list(conf_ts)).sum().item()))) if conf_ts else 0
            mean_fro = float(torch.stack(list(scar_fro_ts)).mean().item()) if scar_fro_ts else 0.0
            rb_cnt = int(round(float(torch.stack(list(rb_changed_ts)).float().sum().item()))) if rb_changed_ts else 0
            rb_gain = float(torch.stack(list(rb_gain_ts)).mean().item()) if rb_gain_ts else 0.0
            return {
                "conflict_pairs_projected": tot_conf,
                "mean_scar_innovation_fro": round(mean_fro, 5),
                "rebasin_permutations_applied": rb_cnt,
                "rebasin_mean_affinity_gain": round(rb_gain, 6),
            }
        bg_val = float(bus_ref.biorth_gain.item()) if (bus_ref is not None and hasattr(bus_ref, "biorth_gain")) else 0.0
        chord_val = float(torch.stack(list(chord_ts)).mean().item()) if chord_ts else 0.0
        tot_conf = int(round(float(torch.stack(list(conf_ts)).sum().item()))) if conf_ts else 0
        mean_off = float(torch.stack(list(gram_ts)).mean().item()) if gram_ts else 0.0
        rb_cnt = int(round(float(torch.stack(list(rb_changed_ts)).float().sum().item()))) if rb_changed_ts else 0
        rb_gain = float(torch.stack(list(rb_gain_ts)).mean().item()) if rb_gain_ts else 0.0
        if explicit_losses is not None:
            losses_map = explicit_losses
        elif loss_t_dev is not None:
            losses_host = loss_t_dev.detach().cpu().tolist()
            losses_map = {sp.name: round(float(v), 4) for sp, v in zip(specs_snap, losses_host)}
        else:
            losses_map = {}
        return {
            "conflict_pairs_projected": tot_conf,
            "mean_offdiag_gram_cosine": round(mean_off, 5),
            "mean_tangent_chord_rad": round(chord_val, 5),
            "scout_mean_cap_losses": losses_map,
            "biorth_gain_after_merge": round(bg_val, 4),
            "rebasin_permutations_applied": rb_cnt,
            "rebasin_mean_affinity_gain": round(rb_gain, 6),
        }

    return _resolve


@torch.no_grad()
def _align_symplectic_scars_rebasin_device(
    m_gen: HorizonCulledSymplecticGenerator,
    w_gen: HorizonCulledSymplecticGenerator,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Zero-Sync device-resident `Sinkhorn Re-Basin` alignment returning `(aligned, changed_t, aff_gain_t)`."""
    e_cnt = int(m_gen.num_scars)
    default_out = {
        "scar_poles": w_gen.scar_poles.detach(),
        "scar_kappa": w_gen.scar_kappa.detach(),
        "scar_u": w_gen.scar_u.detach(),
        "scar_v": w_gen.scar_v.detach(),
        "scar_strength": w_gen.scar_strength.detach(),
    }
    dev = w_gen.scar_poles.device
    if e_cnt <= 1 or int(w_gen.num_scars) != e_cnt:
        return default_out, torch.zeros((), dtype=torch.bool, device=dev), torch.zeros((), dtype=torch.float32, device=dev)

    p0 = project_rows_to_unit_sphere(m_gen.scar_poles.detach().float())
    pm = project_rows_to_unit_sphere(w_gen.scar_poles.detach().float())
    u0 = project_rows_to_unit_sphere(m_gen.scar_u.detach().float())
    um = project_rows_to_unit_sphere(w_gen.scar_u.detach().float())
    v0 = project_rows_to_unit_sphere(m_gen.scar_v.detach().float())
    vm = project_rows_to_unit_sphere(w_gen.scar_v.detach().float())

    sgn_str = torch.sign(m_gen.scar_strength.detach().float()).unsqueeze(1) * torch.sign(
        w_gen.scar_strength.detach().float()
    ).unsqueeze(0)
    sgn_str = torch.where(sgn_str == 0.0, torch.ones_like(sgn_str), sgn_str)
    lie_aff = 0.5 * sgn_str * ((u0 @ um.T) * (v0 @ vm.T) - (u0 @ vm.T) * (v0 @ um.T))
    aff = (p0 @ pm.T) + lie_aff

    perm = project_sinkhorn_bijection(
        aff,
        sinkhorn_iters=10,
        temperature=0.2,
        refine_swaps=True,
        compute_device=None,
    ).to(aff.device)

    id_idx = torch.arange(e_cnt, device=aff.device)
    id_score_t = torch.diagonal(aff).sum()
    perm_score_t = aff[id_idx, perm].sum()
    perm_changed_t = (perm != id_idx).any() & (perm_score_t > id_score_t + 1e-6)
    eff_perm = torch.where(perm_changed_t, perm, id_idx)

    uv_dot = (u0 * um[eff_perm]).sum(dim=-1, keepdim=True) + (v0 * vm[eff_perm]).sum(dim=-1, keepdim=True)
    sgn_changed_t = (uv_dot < 0.0).any()
    uv_sgn = torch.where(uv_dot < 0.0, -1.0, 1.0)

    aligned = {
        "scar_poles": w_gen.scar_poles.detach()[eff_perm],
        "scar_kappa": w_gen.scar_kappa.detach()[eff_perm],
        "scar_u": w_gen.scar_u.detach()[eff_perm] * uv_sgn.to(w_gen.scar_u.dtype),
        "scar_v": w_gen.scar_v.detach()[eff_perm] * uv_sgn.to(w_gen.scar_v.dtype),
        "scar_strength": w_gen.scar_strength.detach()[eff_perm],
    }
    changed_t = perm_changed_t | sgn_changed_t
    aff_gain_t = torch.where(
        perm_changed_t,
        ((perm_score_t - id_score_t) / float(e_cnt)).clamp(min=0.0),
        aff.new_zeros(()),
    )
    return aligned, changed_t, aff_gain_t


@torch.no_grad()
def _align_symplectic_scars_rebasin(
    m_gen: HorizonCulledSymplecticGenerator,
    w_gen: HorizonCulledSymplecticGenerator,
    return_host_stats: bool = True,
) -> Tuple[Dict[str, torch.Tensor], bool, float]:
    """Aligns `S_E x {+-1}^E` symplectic scar slots via `Sinkhorn Re-Basin` (`0.0` functional distortion)."""
    aligned, changed_t, aff_gain_t = _align_symplectic_scars_rebasin_device(m_gen, w_gen)
    if changed_t.device.type == "cpu" and return_host_stats:
        return aligned, bool(int(changed_t.item())), float(aff_gain_t.item())
    return aligned, False, 0.0


@torch.no_grad()
def _align_e8_scar_factors_rebasin_device(
    a0: torch.Tensor,
    b0: torch.Tensor,
    g0: float | torch.Tensor,
    am: torch.Tensor,
    bm: torch.Tensor,
    gm: float | torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-Sync device-resident `Sinkhorn Re-Basin` for E8 low-rank scar factors `(A, B)`."""
    r = int(a0.shape[0])
    dev = am.device
    if r <= 1 or int(am.shape[0]) != r:
        return (
            am.detach(),
            bm.detach(),
            torch.zeros((), dtype=torch.bool, device=dev),
            torch.zeros((), dtype=torch.float32, device=dev),
        )

    a0_u = project_rows_to_unit_sphere(a0.detach().float())
    am_u = project_rows_to_unit_sphere(am.detach().float())
    b0_u = project_rows_to_unit_sphere(b0.detach().float().T)
    bm_u = project_rows_to_unit_sphere(bm.detach().float().T)
    g0_t = g0.detach().float().to(a0_u.device) if isinstance(g0, torch.Tensor) else a0_u.new_full((), g0, dtype=torch.float32)
    gm_t = gm.detach().float().to(a0_u.device) if isinstance(gm, torch.Tensor) else a0_u.new_full((), gm, dtype=torch.float32)
    sgn_g = torch.where((g0_t * gm_t) < 0.0, -1.0, 1.0)
    aff = sgn_g * (a0_u @ am_u.T) * (b0_u @ bm_u.T)

    perm = project_sinkhorn_bijection(
        aff,
        sinkhorn_iters=10,
        temperature=0.2,
        refine_swaps=True,
        compute_device=None,
    ).to(aff.device)

    id_idx = torch.arange(r, device=aff.device)
    id_score_t = torch.diagonal(aff).sum()
    perm_score_t = aff[id_idx, perm].sum()
    perm_changed_t = (perm != id_idx).any() & (perm_score_t > id_score_t + 1e-6)
    eff_perm = torch.where(perm_changed_t, perm, id_idx)

    ab_dot = sgn_g * ((a0_u * am_u[eff_perm]).sum(dim=-1) + (b0_u * bm_u[eff_perm]).sum(dim=-1))
    sgn_changed_t = (ab_dot < 0.0).any()
    ab_sgn = torch.where(ab_dot < 0.0, -1.0, 1.0)
    am_al = am.detach()[eff_perm] * ab_sgn.unsqueeze(1).to(am.dtype)
    bm_al = bm.detach()[:, eff_perm] * ab_sgn.unsqueeze(0).to(bm.dtype)
    changed_t = perm_changed_t | sgn_changed_t
    aff_gain_t = torch.where(
        perm_changed_t,
        ((perm_score_t - id_score_t) / float(r)).clamp(min=0.0),
        aff.new_zeros(()),
    )
    return am_al, bm_al, changed_t, aff_gain_t


@torch.no_grad()
def _align_e8_scar_factors_rebasin(
    a0: torch.Tensor,
    b0: torch.Tensor,
    g0: float | torch.Tensor,
    am: torch.Tensor,
    bm: torch.Tensor,
    gm: float | torch.Tensor,
    return_host_stats: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, bool, float]:
    """Aligns `S_r x {+-1}^r` E8 low-rank scar factors `(A, B)` via `Sinkhorn Re-Basin` (`B @ A` invariant)."""
    am_al, bm_al, changed_t, aff_gain_t = _align_e8_scar_factors_rebasin_device(a0, b0, g0, am, bm, gm)
    if am_al.device.type == "cpu" and return_host_stats:
        return am_al, bm_al, bool(int(changed_t.item())), float(aff_gain_t.item())
    return am_al, bm_al, False, 0.0


@torch.no_grad()
def biorthogonal_conflict_free_tangent_merge_device(
    deltas: Sequence[torch.Tensor],
    w0_sphere_2d: Optional[torch.Tensor] = None,
    prior_weights: Optional[Sequence[float] | torch.Tensor] = None,
    ridge_lambda: float = 0.12,
    activity_eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-Sync device-resident Biorthogonal Conflict-Free Tangent Merge returning `(merged, conf_t, mean_off_t)`."""
    m_tot = len(deltas)
    if m_tot == 0:
        raise ValueError("deltas must be non-empty")
    ref = deltas[0]
    dev = ref.device
    if m_tot == 1:
        return (
            ref.float().clone(),
            torch.zeros((), dtype=torch.int64, device=dev),
            torch.zeros((), dtype=torch.float32, device=dev),
        )

    flat_orig = torch.stack([d.detach().float().reshape(-1) for d in deltas], dim=0)  # [M, N]
    norms = torch.linalg.vector_norm(flat_orig, ord=2, dim=-1)  # [M]
    max_nrm_t = norms.amax()
    thresh_t = torch.clamp(1e-4 * max_nrm_t, min=activity_eps)
    act_mask = (norms > thresh_t) & (max_nrm_t > activity_eps)
    act_f = act_mask.float()
    act_cnt = act_f.sum()

    orig_act = flat_orig * act_f.unsqueeze(-1)  # [M, N]
    surg = orig_act.clone()
    orig_norm_sq = (orig_act * orig_act).sum(dim=-1).clamp(min=1e-12)
    conf_acc_t = torch.zeros((), dtype=torch.int64, device=dev)

    for offset in range(1, m_tot):
        o_j = torch.roll(orig_act, shifts=-offset, dims=0)
        n_j = torch.roll(orig_norm_sq, shifts=-offset, dims=0)
        act_j = torch.roll(act_mask, shifts=-offset, dims=0)
        dots = (surg * o_j).sum(dim=-1, keepdim=True)
        is_conf = (dots < 0.0) & act_mask.unsqueeze(-1) & act_j.unsqueeze(-1)
        surg = torch.where(is_conf, surg - (dots / n_j.unsqueeze(-1)) * o_j, surg)
        conf_acc_t = conf_acc_t + is_conf.long().sum()

    if w0_sphere_2d is not None:
        u0 = project_rows_to_unit_sphere(w0_sphere_2d.detach().float())
        surg_3d = surg.reshape(m_tot, *w0_sphere_2d.shape)
        surg_3d = surg_3d - (surg_3d * u0.unsqueeze(0)).sum(dim=-1, keepdim=True) * u0.unsqueeze(0)
        surg = surg_3d.reshape(m_tot, -1) * act_f.unsqueeze(-1)

    surg_norms = torch.linalg.vector_norm(surg, ord=2, dim=-1, keepdim=True).clamp(min=1e-12)
    u_hat = (surg / surg_norms) * act_f.unsqueeze(-1)  # [M, N]
    gram = torch.matmul(u_hat, u_hat.T)  # [M, M]
    lam = float(min(0.95, max(1e-3, ridge_lambda)))
    eye_m = torch.eye(m_tot, dtype=torch.float32, device=dev)
    gram_reg = (1.0 - lam) * gram + lam * eye_m

    if prior_weights is not None:
        if isinstance(prior_weights, torch.Tensor):
            pw_t = prior_weights.detach().to(device=dev, dtype=torch.float32) * act_f
        else:
            pw_t = torch.stack([act_f.new_full((), float(w)) for w in prior_weights], dim=0) * act_f
        pw_mean = (pw_t.sum() / act_cnt.clamp(min=1.0)).clamp(min=1e-6)
        rhs = torch.where(act_cnt == 1.0, pw_t, (pw_t / pw_mean) * act_f)
    else:
        rhs = act_f

    c_dual = solve_safe(gram_reg, rhs).clamp(min=0.0, max=1.5) * act_f  # [M]
    merged_flat = torch.matmul(c_dual.unsqueeze(0), surg).squeeze(0)
    merged_flat = torch.where(act_cnt > 0.0, merged_flat, torch.zeros_like(merged_flat))

    off_diag = (gram - torch.diag(torch.diag(gram))) * (act_f.unsqueeze(1) * act_f.unsqueeze(0))
    denom_off = (act_cnt * (act_cnt - 1.0)).clamp(min=1.0)
    mean_off_t = torch.where(act_cnt > 1.0, off_diag.sum() / denom_off, off_diag.new_zeros(()))
    return merged_flat.reshape_as(ref), conf_acc_t, mean_off_t


@torch.no_grad()
def biorthogonal_conflict_free_tangent_merge(
    deltas: Sequence[torch.Tensor],
    w0_sphere_2d: Optional[torch.Tensor] = None,
    prior_weights: Optional[Sequence[float] | torch.Tensor] = None,
    ridge_lambda: float = 0.12,
    activity_eps: float = 1e-8,
    return_host_stats: bool = True,
) -> Tuple[torch.Tensor, int, float]:
    """Merges `M` specialist tangent displacements with zero destructive interference & zero `1/M` skill dilution."""
    merged, conf_acc_t, mean_off_t = biorthogonal_conflict_free_tangent_merge_device(
        deltas,
        w0_sphere_2d=w0_sphere_2d,
        prior_weights=prior_weights,
        ridge_lambda=ridge_lambda,
        activity_eps=activity_eps,
    )
    if merged.device.type == "cpu" and return_host_stats:
        stats_host = torch.stack((conf_acc_t.float(), mean_off_t)).cpu().tolist()
        return merged, int(round(stats_host[0])), float(stats_host[1])
    return merged, 0, 0.0


@torch.no_grad()
def clone_scarfield_engine_fast(master: ScarFieldEngine, device: torch.device) -> ScarFieldEngine:
    """Clones `master` onto `device` in `< 5 ms` WITHOUT redundant `[O, I]` `randn` + `SVD` init!"""
    _e8_mod._SKIP_E8_INIT_ALLOC = True
    try:
        worker = ScarFieldEngine(copy.deepcopy(master.cfg))
    finally:
        _e8_mod._SKIP_E8_INIT_ALLOC = False

    worker = worker.to(device)
    master_mods = dict(master.named_modules())
    for name, mod in worker.named_modules():
        if isinstance(mod, E8SphericalLinear):
            m_src = master_mods[name]
            assert isinstance(m_src, E8SphericalLinear)
            mod.lut_e8 = mod.lut_e8.to(device)
            mod.lut_half_norm2 = mod.lut_half_norm2.to(device)
            mod.signs = mod.signs.to(device)
            if m_src.weight_sphere is not None and m_src.tau_base is not None:
                mod.weight_sphere = nn.Parameter(m_src.weight_sphere.detach().to(device).clone())
                mod.tau_base = nn.Parameter(m_src.tau_base.detach().to(device).clone())
            elif m_src._frozen_packed is not None:
                pk_s = m_src._frozen_packed
                dev_obj = torch.device(device)
                c_u8, a_pk, b_pk = pk_s.resolved_tensors(dev_obj)
                if dev_obj.type == "cpu":
                    tau_v = float(m_src.tau_base.detach().item()) if m_src.tau_base is not None else float(pk_s.tau_base)
                    gam_v = float(pk_s.gamma_scar)
                    pk_clone = PackedE8TernaryMatrix(
                        out_features=pk_s.out_features,
                        in_features=pk_s.in_features,
                        scar_rank=pk_s.scar_rank,
                        codes_u8=c_u8.detach().to(dev_obj).clone(),
                        a_tern_packed=a_pk.detach().to(dev_obj).clone(),
                        b_tern_packed=b_pk.detach().to(dev_obj).clone(),
                        tau_base=tau_v,
                        gamma_scar=gam_v,
                    )
                else:
                    tau_pk_t, gam_pk_t = pk_s.resolved_scalar_tensors(dev_obj)
                    pk_clone = PackedE8TernaryMatrix(
                        out_features=pk_s.out_features,
                        in_features=pk_s.in_features,
                        scar_rank=pk_s.scar_rank,
                        codes_u8=c_u8.detach().to(dev_obj).clone(),
                        a_tern_packed=a_pk.detach().to(dev_obj).clone(),
                        b_tern_packed=b_pk.detach().to(dev_obj).clone(),
                        tau_base=float(pk_s._tau_base_host),
                        gamma_scar=float(pk_s._gamma_scar_host),
                    )
                    pk_clone._tau_dev_override = (
                        m_src.tau_base.detach().to(dev_obj, dtype=torch.float32).reshape(()).clone()
                        if m_src.tau_base is not None
                        else tau_pk_t.detach().clone()
                    )
                    pk_clone._gamma_dev_override = gam_pk_t.detach().clone()
                mod.load_frozen_packed(pk_clone)
                if m_src.tau_base is not None:
                    mod.tau_base = nn.Parameter(
                        m_src.tau_base.detach().to(device).clone(),
                        requires_grad=False,
                    )
            elif getattr(m_src, "_shared_crystal_source", None) is not None:
                mod.bind_shared_e8_crystal(m_src._shared_crystal_source)

            if (
                mod._frozen_packed is None
                and mod.scar_rank > 0
                and m_src.a_scar is not None
                and m_src.b_scar is not None
                and m_src.gamma_scar is not None
            ):
                mod.a_scar = nn.Parameter(m_src.a_scar.detach().to(device).clone())
                mod.b_scar = nn.Parameter(m_src.b_scar.detach().to(device).clone())
                mod.gamma_scar = nn.Parameter(m_src.gamma_scar.detach().to(device).clone())
            fast_ba = getattr(m_src, "_fast_plasticity_ba", None)
            if fast_ba is not None:
                object.__setattr__(
                    mod,
                    "_fast_plasticity_ba",
                    (fast_ba[0].detach().to(device).clone(), fast_ba[1].detach().to(device).clone()),
                )
            mod.ensure_cached_quantized()

    m_params = dict(master.named_parameters())
    for pname, p_w in worker.named_parameters():
        if pname in m_params and not any(
            pname.endswith(suf) for suf in (".weight_sphere", ".tau_base", ".a_scar", ".b_scar", ".gamma_scar")
        ):
            p_w.copy_(m_params[pname].detach().to(device))

    worker.requires_grad_(False)
    worker.assert_zero_legacy_modules()
    return worker


class MacroScoutGeodesicFleet:
    """Level 1 + Level 2: Concurrent Multi-Stream Specialist Macro-Scouts + Biorthogonal Geodesic Merge."""

    def __init__(
        self,
        master: ScarFieldEngine,
        scout_specs: Sequence[MacroScoutSpec],
        base_lr: float = 1.0e-3,
        scalar_lr: float = 1.4e-3,
        local_momentum: float = 0.88,
        outer_lr: float = 0.85,
        outer_momentum: float = 0.55,
        merge_ridge_lambda: float = 0.14,
        local_mom_retain: float = 0.30,
        biorth_gain_floor: float = 0.32,
        enable_cuda_streams: bool = True,
        enable_sinkhorn_rebasin: bool = True,
    ) -> None:
        if len(scout_specs) < 1:
            raise ValueError("scout_specs must contain at least 1 MacroScoutSpec")
        self.master = master
        self.device = master.frontend.byte_form_poles.device
        if self.device.type in ("cuda", "mps"):
            _e8_mod._get_hadamard64(self.device, torch.float32)
        self.specs: List[MacroScoutSpec] = list(scout_specs)
        self.num_scouts = len(self.specs)
        self.base_lr = float(base_lr)
        self.scalar_lr = float(scalar_lr)
        self.outer_lr = float(outer_lr)
        self.outer_momentum = float(outer_momentum)
        self.merge_ridge_lambda = float(merge_ridge_lambda)
        self.local_mom_retain = float(local_mom_retain)
        self.biorth_gain_floor = float(biorth_gain_floor)
        self.use_cuda_streams = bool(enable_cuda_streams and self.device.type == "cuda" and self.num_scouts > 1)
        self.enable_sinkhorn_rebasin = bool(enable_sinkhorn_rebasin)
        self.sync_telemetry: bool = bool(self.device.type == "cpu")
        self._priors_t: torch.Tensor = master.frontend.byte_form_poles.new_full((self.num_scouts,), 1.0, dtype=torch.float32)
        for idx, sp in enumerate(self.specs):
            self._priors_t[idx] = float(sp.weight)
        self._biorth_owners: List[int] = [idx for idx, sp in enumerate(self.specs) if sp.owns_biorth_organ]
        self._sub_priors_t: torch.Tensor = (
            self._priors_t[self._biorth_owners].contiguous()
            if self._biorth_owners
            else self._priors_t
        )
        self._last_round_loss_t: Optional[torch.Tensor] = None

        heal_all_e8_scars(self.master)
        self.scouts: List[ScarFieldEngine] = []
        self.trainers: List[ScarFieldHarmonicNativeTrainer] = []
        self.streams: List[Optional[torch.cuda.Stream]] = []
        for sp in self.specs:
            w_eng = clone_scarfield_engine_fast(self.master, self.device)
            w_eng.set_async_stream_mode(self.use_cuda_streams or self.device.type in ("cuda", "mps"))
            trainer = w_eng.create_harmonic_native_trainer(
                e8_lr=self.base_lr * sp.lr_scale,
                pole_lr=self.base_lr * sp.lr_scale,
                scalar_lr=self.scalar_lr * sp.lr_scale,
                heal_every=0,
            )
            self.scouts.append(w_eng)
            self.trainers.append(trainer)
            self.streams.append(torch.cuda.Stream(device=self.device) if self.use_cuda_streams else None)

        self._outer_vel: Dict[str, torch.Tensor] = {}

    def set_learning_rate(self, lr: float, scalar_lr: Optional[float] = None) -> None:
        self.base_lr = float(lr)
        if scalar_lr is not None:
            self.scalar_lr = float(scalar_lr)
        for sp, tr in zip(self.specs, self.trainers):
            tr.e8_lr = self.base_lr * sp.lr_scale
            tr.pole_lr = self.base_lr * sp.lr_scale
            tr.scalar_lr = self.scalar_lr * sp.lr_scale

    @torch.no_grad()
    def broadcast_master_to_scouts(self) -> None:
        """Copies healed master parameters (+ pre-quantized E8 caches!) to all `M` scouts on-device."""
        for m_mod in self.master.modules():
            if isinstance(m_mod, E8SphericalLinear):
                m_mod.ensure_cached_quantized()

        m_params = dict(self.master.named_parameters())
        m_mods = dict(self.master.named_modules())
        for w_eng, tr in zip(self.scouts, self.trainers):
            for pname, p_w in w_eng.named_parameters():
                p_m = m_params.get(pname)
                if p_m is None:
                    continue
                p_w.copy_(p_m.detach())
            for p_upd in tr.pole_updaters.values():
                if hasattr(p_upd, "vel"):
                    p_upd.vel.mul_(self.local_mom_retain)
            # Share freshly healed `_cached_w_q_rot` (or sync `_frozen_packed` crystal!) without redundant quantizations
            for mod_name, w_mod in w_eng.named_modules():
                if isinstance(w_mod, E8SphericalLinear):
                    src_mod = m_mods[mod_name]
                    assert isinstance(src_mod, E8SphericalLinear)
                    if src_mod._frozen_packed is not None and w_mod._frozen_packed is not None:
                        pk_s = src_mod._frozen_packed
                        c_u8, a_pk, b_pk = pk_s.resolved_tensors(self.device)
                        if self.device.type == "cpu":
                            tau_v = (
                                float(src_mod.tau_base.detach().item())
                                if src_mod.tau_base is not None
                                else float(pk_s.tau_base)
                            )
                            pk_clone = PackedE8TernaryMatrix(
                                out_features=pk_s.out_features,
                                in_features=pk_s.in_features,
                                scar_rank=pk_s.scar_rank,
                                codes_u8=c_u8.detach().cpu().clone(),
                                a_tern_packed=a_pk.detach().cpu().clone(),
                                b_tern_packed=b_pk.detach().cpu().clone(),
                                tau_base=tau_v,
                                gamma_scar=float(pk_s.gamma_scar),
                            )
                        else:
                            tau_pk_t, gam_pk_t = pk_s.resolved_scalar_tensors(self.device)
                            pk_clone = PackedE8TernaryMatrix(
                                out_features=pk_s.out_features,
                                in_features=pk_s.in_features,
                                scar_rank=pk_s.scar_rank,
                                codes_u8=c_u8.detach().to(self.device).clone(),
                                a_tern_packed=a_pk.detach().to(self.device).clone(),
                                b_tern_packed=b_pk.detach().to(self.device).clone(),
                                tau_base=float(pk_s._tau_base_host),
                                gamma_scar=float(pk_s._gamma_scar_host),
                            )
                            pk_clone._tau_dev_override = (
                                src_mod.tau_base.detach().to(self.device, dtype=torch.float32).reshape(()).clone()
                                if src_mod.tau_base is not None
                                else tau_pk_t.detach().clone()
                            )
                            pk_clone._gamma_dev_override = gam_pk_t.detach().clone()
                        w_mod._frozen_packed = pk_clone
                        fast_ba = getattr(src_mod, "_fast_plasticity_ba", None)
                        if fast_ba is not None:
                            object.__setattr__(
                                w_mod,
                                "_fast_plasticity_ba",
                                (fast_ba[0].detach().to(self.device).clone(), fast_ba[1].detach().to(self.device).clone()),
                            )
                        continue
                    if src_mod._cached_w_q_rot is not None and w_mod.weight_sphere is not None:
                        w_mod._cached_w_q_rot = src_mod._cached_w_q_rot.clone()
                        w_mod._cached_w_q_rot_bf16 = (
                            src_mod._cached_w_q_rot_bf16.clone() if src_mod._cached_w_q_rot_bf16 is not None else None
                        )
                        w_mod._cached_q_key = (
                            w_mod.weight_sphere._version,
                            w_mod.weight_sphere.data_ptr(),
                            self.device.type,
                            self.device.index,
                        )

    def run_concurrent_round(
        self,
        batch_samplers: Sequence[Callable[[ScarFieldEngine, int], MacroBatchSpec]],
        local_steps: int = 20,
        grad_clip: float = 1.0,
        merge_after: bool = True,
    ) -> GeodesicMergeTelemetry:
        """Executes `local_steps` concurrent Multi-Stream steps across all `M` scouts, then merges."""
        if len(batch_samplers) != self.num_scouts:
            raise ValueError(f"Expected {self.num_scouts} batch_samplers, got {len(batch_samplers)}")
        h_steps = max(1, int(local_steps))

        if self.use_cuda_streams:
            def_stream = torch.cuda.current_stream(self.device)
            for s in self.streams:
                assert s is not None
                s.wait_stream(def_stream)

        loss_acc_t = torch.zeros(self.num_scouts, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            for h in range(h_steps):
                # Phase A: Zero-sync batch generation / System 1 Scout mining across all M streams
                batches: List[MacroBatchSpec] = []
                for idx, (w_eng, sampler, strm) in enumerate(zip(self.scouts, batch_samplers, self.streams)):
                    if strm is not None:
                        with torch.cuda.stream(strm):
                            batches.append(sampler(w_eng, h))
                    else:
                        batches.append(sampler(w_eng, h))

                # Phase B+C: Lockstep Post-Backprop Harmonic Local Learning across all M streams (`0` autograd)
                for idx, (tr, bspec, strm) in enumerate(zip(self.trainers, batches, self.streams)):
                    if strm is not None:
                        with torch.cuda.stream(strm):
                            stats = tr.step_batch_(
                                bspec.byte_ids,
                                paired_translation_ids=bspec.paired_translation_ids,
                                out_of_cone_mask=bspec.out_of_cone_mask,
                                target_loss_mask=bspec.target_loss_mask,
                            )
                    else:
                        stats = tr.step_batch_(
                            bspec.byte_ids,
                            paired_translation_ids=bspec.paired_translation_ids,
                            out_of_cone_mask=bspec.out_of_cone_mask,
                            target_loss_mask=bspec.target_loss_mask,
                        )
                    base_m = getattr(stats, "base_metrics_t", None)
                    if isinstance(base_m, torch.Tensor):
                        loss_acc_t[idx] = loss_acc_t[idx] + base_m[0].to(self.device)
                    else:
                        loss_acc_t[idx] = loss_acc_t[idx] + float(stats.get("loss_cap", 0.0))

        if self.use_cuda_streams:
            def_stream = torch.cuda.current_stream(self.device)
            for s in self.streams:
                assert s is not None
                def_stream.wait_stream(s)

        loss_t_dev = loss_acc_t / float(h_steps)
        if self.device.type == "cpu":
            losses_cpu = loss_t_dev.detach().cpu().tolist()
            loss_by_scout: Optional[Dict[str, float]] = {
                sp.name: round(float(val), 4) for sp, val in zip(self.specs, losses_cpu)
            }
            self._last_round_loss_t = None
        else:
            self._last_round_loss_t = loss_t_dev
            loss_by_scout = None

        if merge_after:
            return self.merge_scouts_into_master(
                local_steps=h_steps, scout_mean_cap_losses=loss_by_scout
            )

        if self.device.type == "cpu":
            bg_val = (
                float(self.master.bus.biorth_gain.item())
                if hasattr(self.master.bus, "biorth_gain")
                else 0.0
            )
            return GeodesicMergeTelemetry(
                num_scouts=self.num_scouts,
                local_steps_per_scout=h_steps,
                total_fleet_steps=self.num_scouts * h_steps,
                conflict_pairs_projected=0,
                mean_offdiag_gram_cosine=0.0,
                mean_tangent_chord_rad=0.0,
                scout_mean_cap_losses=loss_by_scout or {},
                biorth_gain_after_merge=round(bg_val, 4),
            )
        return GeodesicMergeTelemetry(
            num_scouts=self.num_scouts,
            local_steps_per_scout=h_steps,
            total_fleet_steps=self.num_scouts * h_steps,
            conflict_pairs_projected=0,
            mean_offdiag_gram_cosine=0.0,
            mean_tangent_chord_rad=0.0,
            scout_mean_cap_losses={},
            biorth_gain_after_merge=0.0,
            _lazy_dev_resolver=_lazy_dev_resolver(
                specs=self.specs,
                loss_t_dev=loss_t_dev,
                bus_ref=self.master.bus,
                mode="round_only",
            ),
        )

    @torch.no_grad()
    def merge_scouts_into_master(
        self,
        local_steps: int = 1,
        scout_mean_cap_losses: Optional[Dict[str, float]] = None,
    ) -> GeodesicMergeTelemetry:
        """Performs Biorthogonal Conflict-Free Geodesic Merge on `S^{I-1}` + `1x` fleet-wide `E_8` heal."""
        priors_t = self._priors_t
        biorth_owners = self._biorth_owners

        m_params = dict(self.master.named_parameters())
        s_param_maps = [dict(w.named_parameters()) for w in self.scouts]

        rb_changed_ts: List[torch.Tensor] = []
        rb_gain_ts: List[torch.Tensor] = []
        if self.enable_sinkhorn_rebasin:
            m_mods_rb = dict(self.master.named_modules())
            s_mods_rb = [dict(w.named_modules()) for w in self.scouts]
            for mod_name, m_mod in m_mods_rb.items():
                if isinstance(m_mod, HorizonCulledSymplecticGenerator):
                    for s_idx, w_mods in enumerate(s_mods_rb):
                        w_gen = w_mods.get(mod_name)
                        if isinstance(w_gen, HorizonCulledSymplecticGenerator):
                            al_dict, ch_t, g_t = _align_symplectic_scars_rebasin_device(m_mod, w_gen)
                            rb_changed_ts.append(ch_t)
                            rb_gain_ts.append(g_t)
                            for pk_s, pv_s in al_dict.items():
                                full_k = f"{mod_name}.{pk_s}" if mod_name else pk_s
                                if full_k in s_param_maps[s_idx]:
                                    s_param_maps[s_idx][full_k] = pv_s
                elif (
                    isinstance(m_mod, E8SphericalLinear)
                    and m_mod.scar_rank > 0
                    and m_mod.a_scar is not None
                    and m_mod.b_scar is not None
                    and m_mod.gamma_scar is not None
                ):
                    g0_t = m_mod.gamma_scar.detach()
                    for s_idx, w_mods in enumerate(s_mods_rb):
                        w_e8 = w_mods.get(mod_name)
                        if (
                            isinstance(w_e8, E8SphericalLinear)
                            and w_e8.a_scar is not None
                            and w_e8.b_scar is not None
                            and w_e8.gamma_scar is not None
                        ):
                            am_al, bm_al, ch_t, g_t = _align_e8_scar_factors_rebasin_device(
                                m_mod.a_scar,
                                m_mod.b_scar,
                                g0_t,
                                w_e8.a_scar,
                                w_e8.b_scar,
                                w_e8.gamma_scar.detach(),
                            )
                            rb_changed_ts.append(ch_t)
                            rb_gain_ts.append(g_t)
                            prefix = f"{mod_name}." if mod_name else ""
                            if f"{prefix}a_scar" in s_param_maps[s_idx]:
                                s_param_maps[s_idx][f"{prefix}a_scar"] = am_al
                            if f"{prefix}b_scar" in s_param_maps[s_idx]:
                                s_param_maps[s_idx][f"{prefix}b_scar"] = bm_al

        conf_ts: List[torch.Tensor] = []
        gram_ts: List[torch.Tensor] = []
        chord_ts: List[torch.Tensor] = []

        for pname, p0 in m_params.items():
            if p0.numel() == 0:
                continue
            is_biorth_param = "biorth_gain" in pname or "biorth_kappa" in pname
            if is_biorth_param and biorth_owners:
                active_ids = biorth_owners
                sub_priors_t = self._sub_priors_t
            else:
                active_ids = list(range(self.num_scouts))
                sub_priors_t = priors_t

            valid_pairs = [(pos, i) for pos, i in enumerate(active_ids) if pname in s_param_maps[i]]
            if not valid_pairs:
                continue
            valid_ids = [i for _, i in valid_pairs]
            if len(valid_pairs) == len(active_ids):
                valid_priors_t = sub_priors_t.to(p0.device)
            else:
                valid_pos = [pos for pos, _ in valid_pairs]
                valid_priors_t = sub_priors_t[valid_pos].to(p0.device)

            if p0.ndim == 2 and p0.shape[1] >= 4:
                deltas_2d = [riemannian_log_chord_2d(p0, s_param_maps[i][pname]) for i in valid_ids]
                merged_d, conf_t, off_g_t = biorthogonal_conflict_free_tangent_merge_device(
                    deltas_2d,
                    w0_sphere_2d=p0,
                    prior_weights=valid_priors_t,
                    ridge_lambda=self.merge_ridge_lambda,
                )
                conf_ts.append(conf_t)
                gram_ts.append(off_g_t)
                if merged_d.numel() > 0:
                    chord_ts.append(torch.linalg.vector_norm(merged_d, ord=2, dim=-1).mean())

                u0 = project_rows_to_unit_sphere(p0.float())
                vel = self._outer_vel.get(pname)
                if vel is None or vel.shape != p0.shape or vel.device != p0.device:
                    vel = merged_d.clone()
                else:
                    v_tr = vel - (vel * u0).sum(dim=-1, keepdim=True) * u0
                    vel = self.outer_momentum * v_tr + merged_d
                self._outer_vel[pname] = vel

                step_tan = self.outer_lr * (merged_d + self.outer_momentum * vel)
                p0.copy_(riemannian_exp_retract_2d(p0, step_tan))
            else:
                deltas_1d = [(s_param_maps[i][pname].detach().float() - p0.detach().float()) for i in valid_ids]
                if p0.numel() == 1:
                    d_stack = torch.stack([d.reshape(()) for d in deltas_1d])
                    mags = d_stack.abs()
                    max_m = mags.amax()
                    w_s = valid_priors_t * (mags + 0.05 * max_m)
                    w_s = w_s / w_s.sum().clamp(min=1e-12)
                    merged_val = torch.where(max_m > 1e-9, (w_s * d_stack).sum(), d_stack.new_zeros(()))
                    merged_1d = merged_val.reshape_as(p0)
                else:
                    merged_1d, conf_1d_t, _ = biorthogonal_conflict_free_tangent_merge_device(
                        deltas_1d,
                        w0_sphere_2d=None,
                        prior_weights=valid_priors_t,
                        ridge_lambda=self.merge_ridge_lambda,
                    )
                    conf_ts.append(conf_1d_t)

                vel1 = self._outer_vel.get(pname)
                if vel1 is None or vel1.shape != p0.shape or vel1.device != p0.device:
                    vel1 = merged_1d.clone()
                else:
                    vel1 = self.outer_momentum * vel1 + merged_1d
                self._outer_vel[pname] = vel1
                p0.add_((merged_1d + self.outer_momentum * vel1).to(p0.dtype), alpha=self.outer_lr)

                if "biorth_gain" in pname and self.biorth_gain_floor > 0.0:
                    p0.clamp_(min=self.biorth_gain_floor)

        heal_all_e8_scars(self.master)
        self.broadcast_master_to_scouts()

        pending_loss_t = self._last_round_loss_t
        self._last_round_loss_t = None
        if self.device.type == "cpu":
            bg_after = (
                float(self.master.bus.biorth_gain.item())
                if hasattr(self.master.bus, "biorth_gain")
                else 0.0
            )
            tot_conf = int(round(float(torch.stack(conf_ts).sum().item()))) if conf_ts else 0
            mean_off = float(torch.stack(gram_ts).mean().item()) if gram_ts else 0.0
            mean_ch = float(torch.stack(chord_ts).mean().item()) if chord_ts else 0.0
            rb_cnt = int(round(float(torch.stack(rb_changed_ts).float().sum().item()))) if rb_changed_ts else 0
            rb_gain = float(torch.stack(rb_gain_ts).mean().item()) if rb_gain_ts else 0.0
            return GeodesicMergeTelemetry(
                num_scouts=self.num_scouts,
                local_steps_per_scout=int(local_steps),
                total_fleet_steps=self.num_scouts * int(local_steps),
                conflict_pairs_projected=tot_conf,
                mean_offdiag_gram_cosine=round(mean_off, 5),
                mean_tangent_chord_rad=round(mean_ch, 5),
                scout_mean_cap_losses=scout_mean_cap_losses or {},
                biorth_gain_after_merge=round(bg_after, 4),
                rebasin_permutations_applied=rb_cnt,
                rebasin_mean_affinity_gain=round(rb_gain, 6),
            )
        return GeodesicMergeTelemetry(
            num_scouts=self.num_scouts,
            local_steps_per_scout=int(local_steps),
            total_fleet_steps=self.num_scouts * int(local_steps),
            conflict_pairs_projected=0,
            mean_offdiag_gram_cosine=0.0,
            mean_tangent_chord_rad=0.0,
            scout_mean_cap_losses=scout_mean_cap_losses or {},
            biorth_gain_after_merge=0.0,
            rebasin_permutations_applied=0,
            rebasin_mean_affinity_gain=0.0,
            _lazy_dev_resolver=_lazy_dev_resolver(
                specs=self.specs,
                loss_t_dev=pending_loss_t,
                explicit_losses=scout_mean_cap_losses,
                bus_ref=self.master.bus,
                chord_ts=chord_ts,
                conf_ts=conf_ts,
                gram_ts=gram_ts,
                rb_changed_ts=rb_changed_ts,
                rb_gain_ts=rb_gain_ts,
                mode="merge",
            ),
        )


class SharedCrystalMacroSwarm:
    """Level 3: `1` Read-Only `1.000 bpw` Gosset `E_8` Crystal Shared Across `S` Ultralight Scar Workers."""

    def __init__(
        self,
        master: ScarFieldEngine,
        num_workers: int = 8,
        scar_lr: float = 1.6e-3,
        scalar_lr: float = 1.0e-3,
        distill_eta: float = 0.70,
        merge_ridge_lambda: float = 0.14,
        biorth_gain_floor: float = 0.32,
        enable_cuda_streams: bool = True,
        enable_sinkhorn_rebasin: bool = True,
    ) -> None:
        if num_workers < 1:
            raise ValueError("num_workers must be >= 1")
        self.master = master
        self.device = master.frontend.byte_form_poles.device
        if self.device.type in ("cuda", "mps"):
            _e8_mod._get_hadamard64(self.device, torch.float32)
        self.num_workers = int(num_workers)
        self.scar_lr = float(scar_lr)
        self.scalar_lr = float(scalar_lr)
        self.distill_eta = float(distill_eta)
        self.merge_ridge_lambda = float(merge_ridge_lambda)
        self.biorth_gain_floor = float(biorth_gain_floor)
        self.use_cuda_streams = bool(enable_cuda_streams and self.device.type == "cuda" and self.num_workers > 1)
        self.enable_sinkhorn_rebasin = bool(enable_sinkhorn_rebasin)
        self.sync_telemetry: bool = bool(self.device.type == "cpu")

        heal_all_e8_scars(self.master)
        for m_mod in self.master.modules():
            if isinstance(m_mod, E8SphericalLinear):
                m_mod.ensure_cached_quantized()

        self.workers: List[ScarFieldEngine] = []
        self.trainers: List[ScarFieldHarmonicNativeTrainer] = []
        self.streams: List[Optional[torch.cuda.Stream]] = []

        m_params = dict(self.master.named_parameters())
        for _ in range(self.num_workers):
            _e8_mod._SKIP_E8_INIT_ALLOC = True
            try:
                w = ScarFieldEngine(copy.deepcopy(self.master.cfg))
            finally:
                _e8_mod._SKIP_E8_INIT_ALLOC = False
            w = w.to(self.device)
            w.bind_shared_e8_crystal_from(self.master)
            with torch.no_grad():
                for pname, pw in w.named_parameters():
                    if pname in m_params and not any(pname.endswith(s) for s in (".a_scar", ".b_scar", ".gamma_scar")):
                        pw.copy_(m_params[pname].detach())
            w.set_async_stream_mode(self.use_cuda_streams or self.device.type in ("cuda", "mps"))
            w.requires_grad_(False)
            w.assert_zero_legacy_modules()

            trainer = w.create_harmonic_native_trainer(
                e8_lr=self.scar_lr,
                pole_lr=self.scar_lr,
                scalar_lr=self.scalar_lr,
                heal_every=0,
            )
            self.workers.append(w)
            self.trainers.append(trainer)
            self.streams.append(torch.cuda.Stream(device=self.device) if self.use_cuda_streams else None)

    @property
    def master_total_params(self) -> int:
        return sum(p.numel() for p in self.master.parameters())

    @property
    def mutable_params_per_worker(self) -> int:
        return sum(p.numel() for p in self.workers[0].parameters())

    @torch.no_grad()
    def sync_workers_from_master(self) -> None:
        for m_mod in self.master.modules():
            if isinstance(m_mod, E8SphericalLinear):
                m_mod.ensure_cached_quantized()
        m_params = dict(self.master.named_parameters())
        m_mods = dict(self.master.named_modules())
        for w, tr in zip(self.workers, self.trainers):
            for pname, pw in w.named_parameters():
                if pname in m_params:
                    pw.copy_(m_params[pname].detach())
            for p_upd in tr.pole_updaters.values():
                if hasattr(p_upd, "vel"):
                    p_upd.vel.mul_(0.25)
            for mod_name, w_mod in w.named_modules():
                if not isinstance(w_mod, E8SphericalLinear):
                    continue
                m_mod = m_mods.get(mod_name)
                if (
                    isinstance(m_mod, E8SphericalLinear)
                    and m_mod._frozen_packed is not None
                    and w_mod.scar_rank > 0
                    and w_mod.a_scar is not None
                    and w_mod.b_scar is not None
                    and w_mod.gamma_scar is not None
                ):
                    pk = m_mod._frozen_packed
                    _, a_pk, b_pk = pk.resolved_tensors(self.device)
                    _, gam_pk_t = pk.resolved_scalar_tensors(self.device)
                    if a_pk.numel() > 0 and b_pk.numel() > 0:
                        w_mod.a_scar.copy_(
                            project_rows_to_unit_sphere(
                                unpack_ternary_2bit(a_pk).reshape(w_mod.scar_rank, w_mod.in_features)
                            ).to(w_mod.a_scar.device)
                        )
                        w_mod.b_scar.copy_(
                            project_rows_to_unit_sphere(
                                unpack_ternary_2bit(b_pk).reshape(w_mod.out_features, w_mod.scar_rank)
                            ).to(w_mod.b_scar.device)
                        )
                    w_mod.gamma_scar.copy_(gam_pk_t.to(w_mod.gamma_scar.dtype).reshape_as(w_mod.gamma_scar))

    @torch.no_grad()
    def run_swarm_round(
        self,
        batch_samplers: Sequence[Callable[[ScarFieldEngine, int], MacroBatchSpec]],
        local_steps: int = 12,
        grad_clip: float = 1.0,
    ) -> SharedCrystalSwarmTelemetry:
        """Evolves `S` ultralight scar workers on the shared `E_8` crystal, then distills into Master."""
        del grad_clip
        if len(batch_samplers) != self.num_workers:
            raise ValueError(f"Expected {self.num_workers} batch_samplers, got {len(batch_samplers)}")
        h_steps = max(1, int(local_steps))

        if self.use_cuda_streams:
            def_stream = torch.cuda.current_stream(self.device)
            for s in self.streams:
                assert s is not None
                s.wait_stream(def_stream)

        for h in range(h_steps):
            batches: List[MacroBatchSpec] = []
            for w, sampler, strm in zip(self.workers, batch_samplers, self.streams):
                if strm is not None:
                    with torch.cuda.stream(strm):
                        batches.append(sampler(w, h))
                else:
                    batches.append(sampler(w, h))

            for tr, bspec, strm in zip(self.trainers, batches, self.streams):
                if strm is not None:
                    with torch.cuda.stream(strm):
                        tr.step_batch_(
                            bspec.byte_ids,
                            paired_translation_ids=bspec.paired_translation_ids,
                            out_of_cone_mask=bspec.out_of_cone_mask,
                            target_loss_mask=bspec.target_loss_mask,
                        )
                else:
                    tr.step_batch_(
                        bspec.byte_ids,
                        paired_translation_ids=bspec.paired_translation_ids,
                        out_of_cone_mask=bspec.out_of_cone_mask,
                        target_loss_mask=bspec.target_loss_mask,
                    )

        if self.use_cuda_streams:
            def_stream = torch.cuda.current_stream(self.device)
            for s in self.streams:
                assert s is not None
                def_stream.wait_stream(s)

        return self.distill_into_master_crystal()

    @torch.no_grad()
    def distill_into_master_crystal(self) -> SharedCrystalSwarmTelemetry:
        """Distills `S` workers' ternary scars + pole updates directly into Master's `1.000 bpw` `E_8` crystal."""
        conf_ts: List[torch.Tensor] = []
        layers_distilled = 0
        scar_fro_ts: List[torch.Tensor] = []
        rb_changed_ts: List[torch.Tensor] = []
        rb_gain_ts: List[torch.Tensor] = []

        # 1. Distill low-rank ternary scar innovations `Delta S_s = (gamma_s B_s A_s - gamma_0 B_0 A_0) / sqrt(I*r)`
        #    into Master's spherical weight substrate (`Delta = +0 B` model size, live OR zero-shadow packed!)
        m_mods = dict(self.master.named_modules())
        w_mod_maps = [dict(w.named_modules()) for w in self.workers]

        for mname, m_mod in m_mods.items():
            if not isinstance(m_mod, E8SphericalLinear):
                continue
            if m_mod.scar_rank <= 0 or m_mod.out_features <= 0 or m_mod.in_features <= 0:
                continue

            is_live = (
                m_mod.weight_sphere is not None
                and m_mod.tau_base is not None
                and m_mod.a_scar is not None
                and m_mod.b_scar is not None
                and m_mod.gamma_scar is not None
            )
            is_packed = (m_mod.weight_sphere is None) and (m_mod._frozen_packed is not None)
            if not (is_live or is_packed):
                continue

            scale_u = 1.0 / math.sqrt(float(m_mod.in_features * m_mod.scar_rank))
            c_t: Optional[torch.Tensor] = None
            a_pk: Optional[torch.Tensor] = None
            b_pk: Optional[torch.Tensor] = None
            if is_live:
                assert m_mod.a_scar is not None and m_mod.b_scar is not None and m_mod.gamma_scar is not None
                a0_ref: Optional[torch.Tensor] = m_mod.a_scar.detach().float()
                b0_ref: Optional[torch.Tensor] = m_mod.b_scar.detach().float()
                g0_ref_t = m_mod.gamma_scar.detach().float().reshape(())
                a0_q, _ = quantize_ternary_pure(a0_ref)
                b0_q, _ = quantize_ternary_pure(b0_ref)
                s0_mat = (g0_ref_t * scale_u) * (b0_q @ a0_q)
            else:
                pk = m_mod._frozen_packed
                assert pk is not None
                c_t, a_pk, b_pk = pk.resolved_tensors(self.device)
                _, g_pk_t = pk.resolved_scalar_tensors(self.device)
                if m_mod.a_scar is not None and m_mod.b_scar is not None and m_mod.gamma_scar is not None:
                    a0_ref = m_mod.a_scar.detach().float()
                    b0_ref = m_mod.b_scar.detach().float()
                    g0_ref_t = m_mod.gamma_scar.detach().float().reshape(())
                    a0_q, _ = quantize_ternary_pure(a0_ref)
                    b0_q, _ = quantize_ternary_pure(b0_ref)
                    s0_mat = (g0_ref_t * scale_u) * (b0_q @ a0_q)
                elif a_pk.numel() > 0 and b_pk.numel() > 0:
                    a0_ref = unpack_ternary_2bit(a_pk).reshape(m_mod.scar_rank, m_mod.in_features).to(self.device)
                    b0_ref = unpack_ternary_2bit(b_pk).reshape(m_mod.out_features, m_mod.scar_rank).to(self.device)
                    g0_ref_t = g_pk_t
                    s0_mat = (g0_ref_t * scale_u) * (b0_ref @ a0_ref)
                else:
                    a0_ref = None
                    b0_ref = None
                    g0_ref_t = torch.zeros((), dtype=torch.float32, device=self.device)
                    s0_mat = torch.zeros((m_mod.out_features, m_mod.in_features), dtype=torch.float32, device=self.device)

            innovs: List[torch.Tensor] = []
            for wm in w_mod_maps:
                w_mod = wm[mname]
                assert isinstance(w_mod, E8SphericalLinear)
                assert w_mod.a_scar is not None and w_mod.b_scar is not None and w_mod.gamma_scar is not None
                aw = w_mod.a_scar.detach().float()
                bw = w_mod.b_scar.detach().float()
                gw_t = w_mod.gamma_scar.detach().float().reshape(())
                if self.enable_sinkhorn_rebasin and a0_ref is not None and b0_ref is not None:
                    aw, bw, ch_rb_t, g_rb_t = _align_e8_scar_factors_rebasin_device(
                        a0_ref, b0_ref, g0_ref_t, aw, bw, gw_t
                    )
                    rb_changed_ts.append(ch_rb_t)
                    rb_gain_ts.append(g_rb_t)
                as_q, _ = quantize_ternary_pure(aw)
                bs_q, _ = quantize_ternary_pure(bw)
                ss_mat = (gw_t * scale_u) * (bs_q @ as_q)
                innovs.append(ss_mat - s0_mat)

            merged_innov, conf_s_t, _ = biorthogonal_conflict_free_tangent_merge_device(
                innovs, w0_sphere_2d=None, ridge_lambda=self.merge_ridge_lambda
            )
            conf_ts.append(conf_s_t)
            fro_t = torch.linalg.matrix_norm(merged_innov, ord="fro")
            scar_fro_ts.append(fro_t)
            has_innov_t = fro_t > 1e-8
            if is_live:
                assert m_mod.weight_sphere is not None and m_mod.tau_base is not None
                tau_f = m_mod.tau_base.detach().float()
                w_cur = m_mod.weight_sphere.detach().float()
                w_u0 = project_rows_to_unit_sphere(w_cur)
                w_target = tau_f * w_u0 + self.distill_eta * merged_innov
                w_upd = project_rows_to_unit_sphere(w_target)
                m_mod.weight_sphere.copy_(torch.where(has_innov_t, w_upd, w_cur).to(m_mod.weight_sphere.dtype))
            else:
                pk = m_mod._frozen_packed
                assert pk is not None and c_t is not None and a_pk is not None and b_pk is not None
                sqrt_i = math.sqrt(float(m_mod.in_features))
                w_q_rot0 = m_mod.lut_e8.to(self.device)[c_t.long()].reshape(m_mod.out_features, m_mod.in_features)
                w_u0 = fwht64_rademacher(w_q_rot0 / sqrt_i, m_mod.signs.to(self.device), inverse=True)
                tau_pk_t, gam_pk_t = pk.resolved_scalar_tensors(self.device)
                tau_f_t = (
                    m_mod.tau_base.detach().float().to(self.device).reshape(())
                    if m_mod.tau_base is not None
                    else tau_pk_t
                )
                w_target = torch.where(
                    tau_f_t.abs() > 1e-8,
                    tau_f_t * w_u0 + self.distill_eta * merged_innov,
                    self.distill_eta * merged_innov,
                )
                w_new_u = project_rows_to_unit_sphere(w_target)
                w_rot_new = fwht64_rademacher(w_new_u, m_mod.signs.to(self.device), inverse=False) * sqrt_i
                codes_new, w_q_rot_new, _ = m_mod._assign_e8_codes_and_dequant(
                    w_rot_new, need_codes=True, need_dequant=True
                )
                assert codes_new is not None and w_q_rot_new is not None
                w_q_new = fwht64_rademacher(
                    w_q_rot_new.to(self.device) / sqrt_i, m_mod.signs.to(self.device), inverse=True
                )
                tau_eff_t = torch.where(
                    tau_f_t.abs() > 1e-8,
                    tau_f_t,
                    torch.linalg.vector_norm(w_target, ord=2, dim=-1).mean(),
                )
                res_new = w_target - tau_eff_t * w_q_new
                r_fit = min(m_mod.scar_rank, m_mod.out_features, m_mod.in_features)
                u_f, s_f, vh_f = svd_reduced_safe(res_new)
                s_sq = torch.sqrt(s_f[:r_fit].clamp(min=1e-8))
                b_dir = torch.zeros((m_mod.out_features, m_mod.scar_rank), dtype=torch.float32, device=self.device)
                a_dir = torch.zeros((m_mod.scar_rank, m_mod.in_features), dtype=torch.float32, device=self.device)
                b_dir[:, :r_fit] = u_f[:, :r_fit] * s_sq.unsqueeze(0)
                a_dir[:r_fit, :] = s_sq.unsqueeze(1) * vh_f[:r_fit, :]
                _, a_i8 = quantize_ternary_pure(project_rows_to_unit_sphere(a_dir))
                _, b_i8 = quantize_ternary_pure(project_rows_to_unit_sphere(b_dir))
                af = a_i8.float()
                bf = b_i8.float()
                scale_ba = 1.0 / float(m_mod.in_features * m_mod.scar_rank)
                denom_t = ((bf.T @ bf) * (af @ af.T)).sum() * scale_ba
                gam_cand_t = (
                    ((bf.T @ res_new) * af).sum()
                    / math.sqrt(float(m_mod.in_features * m_mod.scar_rank))
                    / denom_t.clamp(min=1e-12)
                )
                gam_new_t = torch.where(denom_t > 1e-8, gam_cand_t, gam_pk_t)
                a_pk_new = pack_ternary_2bit(a_i8)
                b_pk_new = pack_ternary_2bit(b_i8)
                a_out = torch.where(has_innov_t, a_pk_new, a_pk) if a_pk.shape == a_pk_new.shape else a_pk_new
                b_out = torch.where(has_innov_t, b_pk_new, b_pk) if b_pk.shape == b_pk_new.shape else b_pk_new
                c_out = torch.where(has_innov_t, codes_new, c_t.to(codes_new.dtype))
                if self.device.type == "cpu":
                    pk.codes_u8 = c_out.cpu()
                    pk.a_tern_packed = a_out.cpu()
                    pk.b_tern_packed = b_out.cpu()
                    pk.tau_base = float(torch.where(has_innov_t, tau_eff_t, tau_f_t).item())
                    pk.gamma_scar = float(torch.where(has_innov_t, gam_new_t, gam_pk_t).item())
                    pk._tau_dev_override = None
                    pk._gamma_dev_override = None
                else:
                    pk.codes_u8 = c_out
                    pk.a_tern_packed = a_out
                    pk.b_tern_packed = b_out
                    pk._tau_dev_override = torch.where(has_innov_t, tau_eff_t, tau_f_t).clone()
                    pk._gamma_dev_override = torch.where(has_innov_t, gam_new_t, gam_pk_t).clone()
                pk._mmap_views = None
            layers_distilled += 1

        # 2. Merge non-E8 spherical poles & 1D/scalar parameters via Biorthogonal Tangent Surgery (+ Sinkhorn Re-Basin)
        m_params = dict(self.master.named_parameters())
        w_params = [dict(w.named_parameters()) for w in self.workers]
        if self.enable_sinkhorn_rebasin:
            for mod_name, m_mod in m_mods.items():
                if isinstance(m_mod, HorizonCulledSymplecticGenerator):
                    for w_idx, wm in enumerate(w_mod_maps):
                        w_gen = wm.get(mod_name)
                        if isinstance(w_gen, HorizonCulledSymplecticGenerator):
                            al_dict, ch_rb_t, g_rb_t = _align_symplectic_scars_rebasin_device(m_mod, w_gen)
                            rb_changed_ts.append(ch_rb_t)
                            rb_gain_ts.append(g_rb_t)
                            for pk_s, pv_s in al_dict.items():
                                full_k = f"{mod_name}.{pk_s}" if mod_name else pk_s
                                if full_k in w_params[w_idx]:
                                    w_params[w_idx][full_k] = pv_s
        for pname, p0 in m_params.items():
            if any(pname.endswith(s) for s in (".weight_sphere", ".tau_base", ".a_scar", ".b_scar", ".gamma_scar")):
                continue
            if pname not in w_params[0]:
                continue
            if p0.numel() == 0:
                continue
            if p0.ndim == 2 and p0.shape[1] >= 4:
                d_poles = [riemannian_log_chord_2d(p0, wp[pname]) for wp in w_params]
                merged_p, conf_p_t, _ = biorthogonal_conflict_free_tangent_merge_device(
                    d_poles, w0_sphere_2d=p0, ridge_lambda=self.merge_ridge_lambda
                )
                conf_ts.append(conf_p_t)
                p0.copy_(riemannian_exp_retract_2d(p0, self.distill_eta * merged_p))
            else:
                d_1d = [wp[pname].detach().float() - p0.detach().float() for wp in w_params]
                if p0.numel() == 1:
                    d_stack = torch.stack([d.reshape(()) for d in d_1d])
                    mags = d_stack.abs()
                    max_m = mags.amax()
                    ws = mags + 0.05 * max_m
                    ws = ws / ws.sum().clamp(min=1e-12)
                    merged_1 = torch.where(max_m > 1e-9, (ws * d_stack).sum(), d_stack.new_zeros(())).reshape_as(p0)
                    p0.add_((self.distill_eta * merged_1).to(p0.dtype))
                else:
                    merged_1, conf_1_t, _ = biorthogonal_conflict_free_tangent_merge_device(
                        d_1d, w0_sphere_2d=None, ridge_lambda=self.merge_ridge_lambda
                    )
                    conf_ts.append(conf_1_t)
                    p0.add_((self.distill_eta * merged_1).to(p0.dtype))
                if "biorth_gain" in pname and self.biorth_gain_floor > 0.0:
                    p0.clamp_(min=self.biorth_gain_floor)

        # 3. Re-crystallize Master's `1.000 bpw` Gosset `E_8` lattice + optimal residual scars & refresh workers!
        heal_all_e8_scars(self.master)
        self.sync_workers_from_master()

        m_tot = self.master_total_params
        w_mut = self.mutable_params_per_worker
        if self.device.type == "cpu":
            tot_conf = int(round(float(torch.stack(conf_ts).sum().item()))) if conf_ts else 0
            mean_fro = float(torch.stack(scar_fro_ts).mean().item()) if scar_fro_ts else 0.0
            rb_cnt = int(round(float(torch.stack(rb_changed_ts).float().sum().item()))) if rb_changed_ts else 0
            rb_gain = float(torch.stack(rb_gain_ts).mean().item()) if rb_gain_ts else 0.0
            return SharedCrystalSwarmTelemetry(
                num_swarm_workers=self.num_workers,
                mutable_params_per_worker=w_mut,
                master_total_params=m_tot,
                param_reduction_ratio_x=round(float(m_tot) / float(max(1, w_mut)), 2),
                conflict_pairs_projected=tot_conf,
                crystal_layers_distilled=layers_distilled,
                mean_scar_innovation_fro=round(mean_fro, 5),
                rebasin_permutations_applied=rb_cnt,
                rebasin_mean_affinity_gain=round(rb_gain, 6),
            )
        return SharedCrystalSwarmTelemetry(
            num_swarm_workers=self.num_workers,
            mutable_params_per_worker=w_mut,
            master_total_params=m_tot,
            param_reduction_ratio_x=round(float(m_tot) / float(max(1, w_mut)), 2),
            conflict_pairs_projected=0,
            crystal_layers_distilled=layers_distilled,
            mean_scar_innovation_fro=0.0,
            rebasin_permutations_applied=0,
            rebasin_mean_affinity_gain=0.0,
            _lazy_dev_resolver=_lazy_dev_resolver(
                conf_ts=conf_ts,
                scar_fro_ts=scar_fro_ts,
                rb_changed_ts=rb_changed_ts,
                rb_gain_ts=rb_gain_ts,
                mode="swarm",
            ),
        )

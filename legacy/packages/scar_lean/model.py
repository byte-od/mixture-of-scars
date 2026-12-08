"""Lean 8-stage ScarField model: ByteFrontEnd, O(1) SCacheBus, MoS CayleyFlow, SphericalCapHead."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from scar_field.byte_shock_simplex import (
    multiscale_wave_superpose_fast,
    tsallis15_spherical_cap_probs_fast,
)
from scar_field.metal_kernels import _MSL_SUPPORTED, msl_tsallis15_cap
import scar_field.triton_kernels as _triton_mod
from scar_lean.config import LeanScarConfig
from scar_lean.geodesic import LeanMoSCayleyFlow
from scar_lean.harmonic import (
    build_harmonic_unit_frame,
    get_scalar_tensor,
    pow2_exp_f32,
    pow2_row_scales_2e,
    project_rows_to_unit_sphere,
    safe_l2_norm_2e,
    safe_unit_anchor_dot_2e,
    scale_by_pow2_2step,
    scale_rows_2e,
    tc_gemm_f32,
    unit_rows_bwd_2e,
    unit_rows_with_2e_cache,
)
from scar_lean.scache import (
    LeanSCacheBus,
    LeanSCacheState,
    apply_relativistic_proper_time_phase,
)

_FORBIDDEN_LEGACY_MODULES = (
    nn.Linear,
    nn.LayerNorm,
    nn.RMSNorm,
    nn.ReLU,
    nn.GELU,
    nn.SiLU,
    nn.Softmax,
    nn.LogSoftmax,
    nn.CrossEntropyLoss,
    nn.MultiheadAttention,
    nn.Transformer,
    nn.LSTM,
    nn.GRU,
)


@torch.no_grad()
def tsallis15_fy_and_probs(
    scores: torch.Tensor, targets: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused single-dispatch Tsallis-1.5 Fenchel-Young loss + sparse spherical-cap probabilities.

    Returns `(loss [...,], probs [..., V], lambda_star [..., 1])` with zero `exp()`/`log()`/`Softmax`.
    """
    orig_shape = targets.shape
    v_dim = int(scores.shape[-1]) if scores.ndim >= 1 else 0
    if scores.numel() == 0 or v_dim == 0:
        return (
            scores.new_zeros(orig_shape, dtype=torch.float32),
            torch.zeros_like(scores, dtype=torch.float32),
            scores.new_zeros((*scores.shape[:-1], 1), dtype=torch.float32),
        )

    flat_scores = scores.reshape(targets.numel(), v_dim).float()
    flat_targets = targets.reshape(-1).long()

    has_pos_inf = torch.isposinf(flat_scores)
    has_nan = torch.isnan(flat_scores).any(dim=-1, keepdim=True)
    valid_pos_inf_row = has_pos_inf.any(dim=-1, keepdim=True) & (~has_nan)
    all_neg_inf_row = torch.isneginf(flat_scores).all(dim=-1, keepdim=True) & (~has_nan)
    row_mask = valid_pos_inf_row | all_neg_inf_row | has_nan
    z_clean = torch.where(row_mask, torch.zeros_like(flat_scores), flat_scores)
    z_max = z_clean.amax(dim=-1, keepdim=True)
    z_for_probs = z_clean - z_max

    if (z_for_probs.device.type == "mps" and _MSL_SUPPORTED) or (
        z_for_probs.device.type == "cuda" and getattr(_triton_mod, "_TRITON_AVAILABLE", False)
    ):
        res_ts = msl_tsallis15_cap(z_for_probs)
        if res_ts is not None:
            probs, lam_shifted = res_ts
        else:
            probs, lam_shifted = tsallis15_spherical_cap_probs_fast(z_for_probs)
    else:
        probs, lam_shifted = tsallis15_spherical_cap_probs_fast(z_for_probs)

    pos_inf_f = has_pos_inf.float()
    k_pos_inf = pos_inf_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    pos_inf_probs = pos_inf_f / k_pos_inf
    probs = torch.where(valid_pos_inf_row, pos_inf_probs, probs)
    lam = torch.where(valid_pos_inf_row, torch.full_like(lam_shifted, float("inf")), lam_shifted + z_max)

    uniform_probs = torch.full_like(probs, 1.0 / float(v_dim))
    uniform_lam = torch.full_like(lam, -2.0 / math.sqrt(float(v_dim)))
    probs = torch.where(all_neg_inf_row, uniform_probs, probs)
    lam = torch.where(all_neg_inf_row, uniform_lam, lam)

    u = torch.sqrt(probs.clamp(min=0.0))
    lam_eff = torch.where(all_neg_inf_row, uniform_lam, lam_shifted).squeeze(-1)
    omega_conj_eff = lam_eff + (2.0 / 3.0) * (u * probs).sum(dim=-1)
    z_true = flat_scores.gather(dim=-1, index=flat_targets.unsqueeze(-1)).squeeze(-1)
    z_true_shifted = torch.where(
        all_neg_inf_row.squeeze(-1),
        torch.zeros_like(z_true),
        z_true - z_max.squeeze(-1),
    )
    finite_loss = (omega_conj_eff - z_true_shifted + (4.0 / 3.0)).clamp(min=0.0)

    target_is_pos_inf = torch.isposinf(z_true)
    pos_inf_target_loss = (4.0 / 3.0) * (1.0 - torch.rsqrt(k_pos_inf.squeeze(-1)))
    pos_inf_loss = torch.where(
        target_is_pos_inf,
        pos_inf_target_loss,
        torch.full_like(finite_loss, float("inf")),
    )
    loss = torch.where(valid_pos_inf_row.squeeze(-1), pos_inf_loss, finite_loss)

    probs = torch.where(has_nan, float("nan"), probs)
    lam = torch.where(has_nan, float("nan"), lam)
    loss = torch.where(has_nan.squeeze(-1), float("nan"), loss)

    return (
        loss.reshape(orig_shape),
        probs.reshape(*scores.shape),
        lam.reshape(*scores.shape[:-1], 1),
    )


@torch.no_grad()
def equalize_state_2e(
    vec: torch.Tensor, tau: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-preserving `C^inf` gain equalization `v / sqrt(tau^2 + ||v||^2)` (`2^E`-safe, FTZ-immune)."""
    if vec.numel() == 0:
        return vec.clone(), vec.new_ones((*vec.shape[:-1], 1), dtype=torch.float32)
    xf = torch.nan_to_num(vec.float(), nan=0.0, posinf=1.0, neginf=-1.0)
    xs, e_x, is_zero = scale_rows_2e(xf)
    nrm_s = torch.linalg.vector_norm(xs, ord=2, dim=-1, keepdim=True)

    tau_f = abs(float(tau))
    tau_t = get_scalar_tensor(xf.device, tau_f)
    e_tau, iz_tau = pow2_exp_f32(tau_t)
    e_ref = torch.where(is_zero, e_tau, torch.where(iz_tau, e_x, torch.maximum(e_x, e_tau)))

    nrm_rel = torch.where(is_zero, torch.zeros_like(nrm_s), scale_by_pow2_2step(nrm_s, e_x - e_ref))
    tau_norm = torch.where(iz_tau, torch.zeros_like(tau_t), scale_by_pow2_2step(tau_t, -e_tau))
    tau_rel = torch.where(
        iz_tau,
        torch.zeros_like(nrm_s),
        scale_by_pow2_2step(tau_norm.expand_as(e_ref), e_tau - e_ref),
    )
    r_rel = torch.sqrt(nrm_rel * nrm_rel + tau_rel * tau_rel).clamp(min=1e-12)

    b_s = xs / r_rel
    b_out = torch.where(
        is_zero,
        torch.zeros_like(b_s),
        scale_by_pow2_2step(b_s, e_x - e_ref),
    ).clamp(-1.0, 1.0)
    fmax_c = float(torch.finfo(torch.float32).max)
    inv_r_raw = scale_by_pow2_2step(1.0 / r_rel, -e_ref)
    inv_r = torch.nan_to_num(inv_r_raw, nan=0.0, posinf=fmax_c, neginf=-fmax_c)
    return b_out, inv_r


@torch.no_grad()
def equalize_state_bwd_2e(
    g_eff: torch.Tensor, vec_eff: torch.Tensor, inv_r: torch.Tensor
) -> torch.Tensor:
    """Exact pullback of `y = x / sqrt(tau^2 + ||x||^2)`."""
    gf = g_eff.float()
    dot = (gf * vec_eff).sum(dim=-1, keepdim=True)
    return (gf - dot * vec_eff) * inv_r


@torch.no_grad()
def normalize_simplex_3(mw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convex simplex projection for 3 head mixing weights."""
    mw_clean = torch.nan_to_num(mw.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(min=0.0)
    w_sum = mw_clean.sum(dim=-1, keepdim=True)
    mw_hat = torch.where(w_sum > 1e-12, mw_clean / w_sum.clamp(min=1e-12), torch.zeros_like(mw_clean))
    return mw_hat, w_sum


class LeanByteFrontEnd(nn.Module):
    """Tokenizer-free UTF-8 Byte Perceptual Front-End (`wave_lags` + cached `Tsallis-1.5` reflex)."""

    def __init__(
        self,
        d_form: int,
        d_world: int,
        vocab_size: int = 256,
        wave_lags: Tuple[int, ...] = (1, 2, 3),
        shock_closure_decay: float = 0.80,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.d_form: int = int(d_form)
        self.d_world: int = int(d_world)
        self.vocab_size: int = int(vocab_size)
        self.wave_lags: Tuple[int, ...] = tuple(int(x) for x in wave_lags)
        self.shock_closure_decay: float = float(shock_closure_decay)

        self.byte_form_poles = nn.Parameter(
            build_harmonic_unit_frame(self.vocab_size, self.d_form, phase_seed=401, device=dev),
            requires_grad=False,
        )
        self.byte_world_poles = nn.Parameter(
            build_harmonic_unit_frame(self.vocab_size, self.d_world, phase_seed=419, device=dev),
            requires_grad=False,
        )
        self.reflex_cap_poles = nn.Parameter(
            build_harmonic_unit_frame(self.vocab_size, self.d_form, phase_seed=433, device=dev),
            requires_grad=False,
        )
        if self.wave_lags == (1, 2, 3):
            init_w = (1.0, 0.55, 0.30, 0.16)
        else:
            init_w = (1.0,) + tuple(0.62 * (0.84 ** idx) for idx in range(len(self.wave_lags)))
        nw_buf = torch.zeros((len(init_w),), dtype=torch.float32, device=dev)
        for idx_w, val_w in enumerate(init_w):
            nw_buf[idx_w] = float(val_w)
        self.ngram_weights = nn.Parameter(nw_buf, requires_grad=False)
        self.reflex_temp = nn.Parameter(
            torch.full((), 8.0, dtype=torch.float32, device=dev),
            requires_grad=False,
        )

    @torch.no_grad()
    def forward_cached(
        self, byte_ids: torch.Tensor, cache_for_bwd: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[Dict[str, object]]]:
        """Maps `byte_ids [B, T]` -> `(hf_raw, hw_raw, surprise, loss_reflex, fe_cache)`."""
        ids = byte_ids.long().clamp(0, self.vocab_size - 1)
        bsz, seq_len = int(ids.shape[0]), int(ids.shape[1])
        dev = ids.device
        if seq_len == 0 or bsz == 0:
            return (
                torch.zeros(bsz, seq_len, self.d_form, dtype=torch.float32, device=dev),
                torch.zeros(bsz, seq_len, self.d_world, dtype=torch.float32, device=dev),
                torch.zeros(bsz, seq_len, dtype=torch.float32, device=dev),
                torch.zeros((), dtype=torch.float32, device=dev),
                None,
            )

        f_poles = project_rows_to_unit_sphere(self.byte_form_poles.detach().float())
        w_poles = project_rows_to_unit_sphere(self.byte_world_poles.detach().float())
        nw = self.ngram_weights.detach().float()

        hf_acc_raw = multiscale_wave_superpose_fast(ids, f_poles, nw, self.wave_lags)
        hw_acc_raw = multiscale_wave_superpose_fast(ids, w_poles, nw, self.wave_lags)
        hf_raw, hf_2e = unit_rows_with_2e_cache(hf_acc_raw)
        hw_raw, hw_2e = unit_rows_with_2e_cache(hw_acc_raw)

        r_scores: Optional[torch.Tensor] = None
        p_local: Optional[torch.Tensor] = None
        r_poles: Optional[torch.Tensor] = None
        r_temp: Optional[torch.Tensor] = None

        if seq_len > 1:
            r_poles = project_rows_to_unit_sphere(self.reflex_cap_poles.detach().float())
            r_temp = self.reflex_temp.detach().float().clamp(2.0, 24.0)
            r_scores = r_temp * tc_gemm_f32(
                hf_raw[:, :-1, :], r_poles.T, a_is_2e_scaled=True, b_is_bounded=True
            )
            next_ids = ids[:, 1:]
            loss_r_per, p_local, _ = tsallis15_fy_and_probs(r_scores, next_ids)
            loss_reflex = loss_r_per.mean()
            p_hit = p_local.gather(dim=-1, index=next_ids.unsqueeze(-1)).squeeze(-1)
            s_raw = (1.0 - p_hit).clamp(0.0, 1.0)
            s_base = torch.where(next_ids <= 4, s_raw.clamp(min=0.82), s_raw)
            if self.shock_closure_decay > 0.0 and s_raw.shape[1] > 1:
                s_closed = s_base.clone()
                s_closed[:, 1:] = torch.maximum(s_closed[:, 1:], float(self.shock_closure_decay) * s_raw[:, :-1])
                s_tail = s_closed
            else:
                s_tail = s_base
            surprise = torch.cat((torch.ones(bsz, 1, dtype=torch.float32, device=dev), s_tail), dim=1)
        else:
            loss_reflex = torch.zeros((), dtype=torch.float32, device=dev)
            surprise = torch.ones(bsz, seq_len, dtype=torch.float32, device=dev)

        fe_cache: Optional[Dict[str, object]] = None
        if cache_for_bwd:
            fe_cache = {
                "ids": ids,
                "hf_raw": hf_raw,
                "hw_raw": hw_raw,
                "hf_2e": hf_2e,
                "hw_2e": hw_2e,
                "f_poles": f_poles,
                "w_poles": w_poles,
                "nw": nw,
                "r_scores": r_scores,
                "p_local": p_local,
                "r_poles": r_poles,
                "r_temp": r_temp,
            }
        return hf_raw, hw_raw, surprise, loss_reflex, fe_cache


class LeanSphericalCapHead(nn.Module):
    """Bipartite + Bus Spherical-Cap Simplex Head with world-gated 0x00 vacuum support."""

    def __init__(
        self,
        d_form: int,
        d_world: int,
        d_bus: int,
        vocab_size: int = 256,
        vacuum_kappa: float = 0.18,
        init_temp: float = 10.0,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.d_form: int = int(d_form)
        self.d_world: int = int(d_world)
        self.d_bus: int = int(d_bus)
        self.vocab_size: int = int(vocab_size)
        self.vacuum_kappa: float = float(vacuum_kappa)

        self.out_form_anchors = nn.Parameter(
            build_harmonic_unit_frame(self.vocab_size, self.d_form, phase_seed=701, device=dev),
            requires_grad=False,
        )
        self.out_world_anchors = nn.Parameter(
            build_harmonic_unit_frame(self.vocab_size, self.d_world, phase_seed=719, device=dev),
            requires_grad=False,
        )
        self.out_bus_anchors = nn.Parameter(
            build_harmonic_unit_frame(self.vocab_size, self.d_bus, phase_seed=733, device=dev),
            requires_grad=False,
        )
        mw_init = torch.zeros((3,), dtype=torch.float32, device=dev)
        mw_init[0] = 0.22
        mw_init[1] = 0.22
        mw_init[2] = 0.56
        self.mix_weights = nn.Parameter(mw_init, requires_grad=False)
        self.temp_scale = nn.Parameter(
            torch.full((), float(init_temp), dtype=torch.float32, device=dev),
            requires_grad=False,
        )

    @torch.no_grad()
    def forward_scores(
        self,
        hf_cur: torch.Tensor,
        hw_cur: torch.Tensor,
        bus_ctx: torch.Tensor,
        cache_for_bwd: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, object]]]:
        """Returns `(scores [B, T, V], max_w_cos [B, T], head_cache)` with 0 recomputation."""
        if hf_cur.numel() == 0:
            bsz, seq_len, _ = hf_cur.shape
            return (
                hf_cur.new_zeros((bsz, seq_len, self.vocab_size)),
                hf_cur.new_zeros((bsz, seq_len)),
                None,
            )

        wf = project_rows_to_unit_sphere(self.out_form_anchors.detach().float())
        ww = project_rows_to_unit_sphere(self.out_world_anchors.detach().float())
        wb = project_rows_to_unit_sphere(self.out_bus_anchors.detach().float())

        hf_eff, hf_inv_r = equalize_state_2e(hf_cur, 1e-6)
        hw_eff, hw_inv_r = equalize_state_2e(hw_cur, 1e-6)
        bc_eff, bc_inv_r = equalize_state_2e(bus_ctx, 0.04)

        cos_f = safe_unit_anchor_dot_2e(hf_eff, wf)
        cos_w = safe_unit_anchor_dot_2e(hw_eff, ww)
        cos_b = safe_unit_anchor_dot_2e(bc_eff, wb)

        cos_w_max, rel_w_idx = cos_w[..., 1:].max(dim=-1)
        best_w_idx = rel_w_idx + 1
        cos_b_max, rel_b_idx = cos_b[..., 1:].max(dim=-1)
        best_b_idx = rel_b_idx + 1

        hw_norm = safe_l2_norm_2e(hw_cur, dim=-1)
        world_alive = (hw_norm / (hw_norm + 1e-6)).clamp(0.0, 1.0)
        dim_scale = math.sqrt(64.0 / float(max(64, self.d_world)))
        kap = 0.05 * dim_scale
        sat = 0.35 * dim_scale
        span = max(1e-4, sat - kap)
        u_coh = ((cos_w_max.clamp(kap, sat) - kap) / span).clamp(0.0, 1.0)
        w_coh = u_coh * u_coh * (3.0 - 2.0 * u_coh)
        dw_coh = torch.where(
            (cos_w_max > kap) & (cos_w_max < sat),
            6.0 * u_coh * (1.0 - u_coh) / span,
            torch.zeros_like(u_coh),
        )
        bw = 0.75
        cb_pos = cos_b_max.clamp(0.0, 1.0)
        eff_bus_sup = (bw * world_alive * w_coh * cb_pos).clamp(max=1.0)
        use_b = eff_bus_sup > cos_w_max
        max_w_cos = torch.maximum(cos_w_max, eff_bus_sup)
        w_sens = torch.where(use_b, bw * world_alive * dw_coh * cb_pos, torch.ones_like(cos_w_max))
        b_sens = torch.where(use_b & (cos_b_max > 0.0), bw * world_alive * w_coh, torch.zeros_like(cos_b_max))

        mw_hat, mw_sum = normalize_simplex_3(self.mix_weights.detach())
        comb = mw_hat[0] * cos_f + mw_hat[1] * cos_w + mw_hat[2] * cos_b
        temp = self.temp_scale.detach().float().clamp(1.0, 48.0)
        scores = temp * comb

        head_cache: Optional[Dict[str, object]] = None
        if cache_for_bwd:
            head_cache = {
                "wf": wf,
                "ww": ww,
                "wb": wb,
                "hf_eff": hf_eff,
                "hf_inv_r": hf_inv_r,
                "hw_eff": hw_eff,
                "hw_inv_r": hw_inv_r,
                "bc_eff": bc_eff,
                "bc_inv_r": bc_inv_r,
                "cos_f": cos_f,
                "cos_w": cos_w,
                "cos_b": cos_b,
                "comb": comb,
                "mw_hat": mw_hat,
                "mw_sum": mw_sum,
                "temp": temp,
                "best_w_idx": best_w_idx,
                "best_b_idx": best_b_idx,
                "w_sens": w_sens,
                "b_sens": b_sens,
            }
        return scores, max_w_cos, head_cache


class LeanScarEngine(nn.Module):
    """8-stage Lean ScarField Engine (`@torch.no_grad()`, O(1) SCache, E8 + C^1 MoS)."""

    def __init__(self, cfg: LeanScarConfig, device: str | torch.device = "cpu") -> None:
        super().__init__()
        self.cfg = cfg
        dev = torch.device(device)

        self.frontend = LeanByteFrontEnd(
            d_form=cfg.d_model,
            d_world=cfg.d_model,
            vocab_size=cfg.vocab_size,
            wave_lags=cfg.wave_lags,
            shock_closure_decay=cfg.shock_closure_decay,
            device=dev,
        )
        self.bus = LeanSCacheBus(
            d_form=cfg.d_model,
            d_world=cfg.d_model,
            d_bus=cfg.d_bus,
            d_key=cfg.d_key,
            num_heads=cfg.num_heads,
            wy_chunk_size=cfg.wy_chunk_size,
            e8_scar_rank=cfg.e8_scar_rank,
            shock_write_theta=cfg.shock_write_theta,
            enable_proper_time_phase=cfg.enable_proper_time_phase,
            proper_time_theta_base=cfg.proper_time_theta_base,
            recent_buf_cap=cfg.recent_buf_cap,
            device=dev,
        )
        self.flows = nn.ModuleList(
            [
                LeanMoSCayleyFlow(
                    dim=cfg.d_model,
                    d_world=cfg.d_model,
                    d_bus=cfg.d_bus,
                    base_rank=cfg.base_rank,
                    num_experts=cfg.num_experts,
                    top_k_experts=cfg.top_k_experts,
                    expert_scar_rank=cfg.expert_scar_rank,
                    e8_scar_rank=cfg.e8_scar_rank,
                    dt=0.5,
                    num_steps=cfg.s2_steps,
                    phase_seed_offset=cyc * 131,
                    device=dev,
                )
                for cyc in range(cfg.num_cycles)
            ]
        )
        self.flow: LeanMoSCayleyFlow = self.flows[0]  # type: ignore[assignment]
        self.head = LeanSphericalCapHead(
            d_form=cfg.d_model,
            d_world=cfg.d_model,
            d_bus=cfg.d_bus,
            vocab_size=cfg.vocab_size,
            vacuum_kappa=cfg.vacuum_kappa,
            init_temp=cfg.init_head_temp,
            device=dev,
        )

        for p in self.parameters():
            p.requires_grad_(False)
        self.assert_zero_legacy_modules()

    def assert_zero_legacy_modules(self) -> None:
        """Verifies zero legacy pre-scar nn layers and zero `requires_grad=True` parameters."""
        for mod in self.modules():
            if isinstance(mod, _FORBIDDEN_LEGACY_MODULES):
                raise AssertionError(f"Forbidden pre-scar legacy module detected: {type(mod).__name__}")
        for name, p in self.named_parameters():
            if p.requires_grad:
                raise AssertionError(f"Parameter {name!r} has requires_grad=True (autograd forbidden)")

    @torch.no_grad()
    def init_state(
        self, batch_size: int = 1, device: Optional[torch.device | str] = None
    ) -> LeanSCacheState:
        dev = torch.device(device) if device is not None else self.head.out_form_anchors.device
        return self.bus.init_state(batch_size=batch_size, device=dev)

    @torch.no_grad()
    def build_step_mask(self, surprise: torch.Tensor, adaptive_depth: bool = True) -> torch.Tensor:
        """Static `S1/S2/Gate G0` step mask driven directly by causal surprise `s_t`."""
        bsz, seq_len = surprise.shape
        n_steps = self.cfg.s2_steps
        mask = torch.ones((bsz, seq_len, n_steps), dtype=torch.float32, device=surprise.device)
        if not adaptive_depth:
            return mask
        s1 = self.cfg.s1_steps
        if n_steps > s1:
            need_s2 = (surprise >= self.cfg.s2_surprise_theta).float().unsqueeze(-1)
            mask[..., s1:] = need_s2
        if self.cfg.scout_g0_theta > 0.0:
            active_g0 = (surprise >= self.cfg.scout_g0_theta).float().unsqueeze(-1)
            mask = mask * active_g0
        return mask

    @torch.no_grad()
    def forward_sequence(
        self,
        byte_ids: torch.Tensor,
        state: Optional[LeanSCacheState] = None,
        adaptive_depth: bool = True,
        cache_for_bwd: bool = False,
    ) -> Tuple[torch.Tensor, LeanSCacheState, Dict[str, Any]]:
        """Executes L2 -> L3 -> L4 -> L5 under `@torch.no_grad()` returning `(scores, new_state, aux)`."""
        out_dtype = self.head.out_form_anchors.dtype
        ids = byte_ids.long().clamp(0, self.cfg.vocab_size - 1)
        bsz, seq_len = int(ids.shape[0]), int(ids.shape[1])
        dev = ids.device
        st_in = self.init_state(bsz, dev) if state is None else state

        if seq_len == 0 or bsz == 0:
            _, new_st, _, _ = self.bus.forward_sequence(
                torch.zeros(bsz, seq_len, self.cfg.d_model, dtype=torch.float32, device=dev),
                torch.zeros(bsz, seq_len, self.cfg.d_model, dtype=torch.float32, device=dev),
                torch.zeros(bsz, seq_len, dtype=torch.float32, device=dev),
                state=st_in,
                cache_for_bwd=False,
            )
            return (
                torch.zeros(bsz, seq_len, self.cfg.vocab_size, dtype=out_dtype, device=dev),
                new_st,
                {
                    "max_w_cos": torch.zeros(bsz, seq_len, dtype=out_dtype, device=dev),
                    "surprise": torch.zeros(bsz, seq_len, dtype=torch.float32, device=dev),
                },
            )

        hf_raw, hw_raw, surprise, loss_reflex, fe_cache = self.frontend.forward_cached(
            ids, cache_for_bwd=cache_for_bwd
        )
        bus_ctx, new_st, prop_t, bus_cache = self.bus.forward_sequence(
            hf_raw, hw_raw, surprise, state=st_in, cache_for_bwd=cache_for_bwd
        )

        # Optional ProperTime phase (OFF by default per M1 D1)
        if self.bus.enable_proper_time_phase:
            hf_flow_in = apply_relativistic_proper_time_phase(hf_raw, prop_t, self.bus.inv_freq)
        else:
            hf_flow_in = hf_raw

        step_mask = self.build_step_mask(surprise, adaptive_depth=adaptive_depth)
        hf_cur, hw_cur = hf_flow_in, hw_raw
        for flow_cyc in self.flows:
            hf_cur, hw_cur = flow_cyc.forward_pair(hf_cur, hw_cur, bus_ctx, step_mask=step_mask)
        scores_f32, max_w_cos_f32, head_cache = self.head.forward_scores(
            hf_cur, hw_cur, bus_ctx, cache_for_bwd=cache_for_bwd
        )

        # Update causal O(1) recent_bytes tail on device (zero host sync)
        cap = int(new_st.recent_bytes.shape[1])
        take = min(seq_len, cap)
        tail_bytes = ids[:, seq_len - take :].to(torch.uint8)
        if take == cap:
            new_st.recent_bytes.copy_(tail_bytes)
        else:
            keep = cap - take
            shifted = torch.cat((new_st.recent_bytes[:, take:], tail_bytes), dim=1)
            new_st.recent_bytes.copy_(shifted)
        new_st.recent_len = (new_st.recent_len + seq_len).clamp(max=cap)

        fmax_out = float(torch.finfo(out_dtype).max)
        scores_out = scores_f32.clamp(-fmax_out, fmax_out).to(out_dtype)
        max_w_out = max_w_cos_f32.to(out_dtype)

        aux: Dict[str, Any] = {
            "max_w_cos": max_w_out,
            "surprise": surprise,
            "step_mask": step_mask,
            "h_form": hf_cur,
            "h_world": hw_cur,
            "bus_ctx": bus_ctx,
            "loss_reflex": loss_reflex,
        }
        if cache_for_bwd:
            aux["_bwd"] = {
                "fe_cache": fe_cache,
                "bus_cache": bus_cache,
                "head_cache": head_cache,
                "prop_t": prop_t,
                "hf_cur": hf_cur,
                "hw_cur": hw_cur,
                "bus_ctx": bus_ctx,
                "step_mask": step_mask,
            }
        return scores_out, new_st, aux

    @torch.no_grad()
    def numerical_health_check(
        self,
        tensors: Optional[Union[Dict[str, torch.Tensor], Sequence[torch.Tensor], torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """100% device-resident numerical health check returning `nan_inf_count` & `max_norm_err`."""
        dev = self.head.out_form_anchors.device
        nan_inf_count = torch.zeros((), dtype=torch.float32, device=dev)

        def _check_t(t: torch.Tensor) -> torch.Tensor:
            if not (t.is_floating_point() or t.is_complex()):
                return torch.zeros((), dtype=torch.float32, device=dev)
            return (~torch.isfinite(t)).float().sum()

        if tensors is not None:
            if isinstance(tensors, torch.Tensor):
                nan_inf_count = nan_inf_count + _check_t(tensors)
            elif isinstance(tensors, dict):
                for val in tensors.values():
                    if isinstance(val, torch.Tensor):
                        nan_inf_count = nan_inf_count + _check_t(val)
            else:
                for val in tensors:
                    if isinstance(val, torch.Tensor):
                        nan_inf_count = nan_inf_count + _check_t(val)
        else:
            for p in self.parameters():
                nan_inf_count = nan_inf_count + _check_t(p)
            for buf in self.buffers():
                nan_inf_count = nan_inf_count + _check_t(buf)

        max_norm_err = torch.zeros((), dtype=torch.float32, device=dev)
        banks = [
            self.frontend.byte_form_poles,
            self.frontend.byte_world_poles,
            self.frontend.reflex_cap_poles,
            self.head.out_form_anchors,
            self.head.out_world_anchors,
            self.head.out_bus_anchors,
        ]
        for flow_cyc in self.flows:
            banks.extend(
                (
                    flow_cyc.gen_form.expert_poles,
                    flow_cyc.gen_form.expert_u_raw,
                    flow_cyc.gen_form.expert_a_raw,
                    flow_cyc.gen_form.expert_b_raw,
                    flow_cyc.gen_world.expert_poles,
                    flow_cyc.gen_world.expert_u_raw,
                    flow_cyc.gen_world.expert_a_raw,
                    flow_cyc.gen_world.expert_b_raw,
                )
            )
        for bank in banks:
            nrm = safe_l2_norm_2e(bank.detach().float(), dim=-1)
            err = (nrm - 1.0).abs().amax()
            max_norm_err = torch.maximum(max_norm_err, err)

        return {
            "nan_inf_count": nan_inf_count,
            "max_norm_err": max_norm_err,
        }

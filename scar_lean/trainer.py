"""Zero-Autograd, Zero-Sync @torch.no_grad() analytical trainer and E8/C^1 geodesic updaters."""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from scar_field.e8_lattice import fwht64_rademacher
from scar_lean.harmonic import (
    LeanE8TernaryLinear,
    encode_e8_conway_sloane,
    pow2_row_scales_2e,
    project_rows_to_unit_sphere,
    rational_c1_ternary_riemannian_pullback,
    riemannian_exp_retract_2d,
    scale_rows_2e,
    unit_rows_bwd_2e,
)
from scar_lean.model import (
    LeanScarEngine,
    equalize_state_bwd_2e,
    tsallis15_fy_and_probs,
)
from scar_lean.scache import apply_relativistic_proper_time_phase


class LeanPoleGeodesicUpdater:
    """2^E-safe Riemannian Nesterov momentum + exponential retraction on S^{D-1}."""

    def __init__(self, param: nn.Parameter, momentum: float = 0.85) -> None:
        self.param = param
        self.momentum: float = float(momentum)
        self.vel: Optional[torch.Tensor] = None

    @torch.no_grad()
    def step_tangent_(self, grad_raw: torch.Tensor, lr: float = 0.05) -> torch.Tensor:
        """Applies one Riemannian tangent step to `self.param` and returns 0-D gradient norm."""
        p_orig = self.param.data
        orig_shape = p_orig.shape
        orig_dtype = p_orig.dtype
        dev = p_orig.device
        last_dim = int(orig_shape[-1])
        u0 = project_rows_to_unit_sphere(p_orig.float().reshape(-1, last_dim))
        gf = torch.nan_to_num(grad_raw.detach().float().reshape(-1, last_dim), nan=0.0, posinf=1e6, neginf=-1e6)

        amax = gf.abs().amax(dim=-1, keepdim=True)
        is_zg = amax <= 0.0
        s1, s2, _ = pow2_row_scales_2e(amax)
        gf_s = torch.where(is_zg, torch.zeros_like(gf), (gf * s1) * s2)
        g_tan_s = gf_s - (gf_s * u0).sum(dim=-1, keepdim=True) * u0

        # Normalize excessive row magnitudes smoothly (`rms <= 1.0`) inside 2^E-scaled space (immune to 1e20 overflow)
        nrm_s = torch.linalg.vector_norm(g_tan_s, ord=2, dim=-1, keepdim=True)
        row_nrm = torch.where(is_zg, torch.zeros_like(nrm_s), (nrm_s / s1) / s2)
        g_tan = torch.where(is_zg, torch.zeros_like(g_tan_s), (g_tan_s / s1) / s2)
        need_clip = (~is_zg) & (row_nrm > 1.0) & (nrm_s > 0.0)
        g_tan_safe = torch.where(need_clip, g_tan_s / nrm_s.clamp(min=1e-12), g_tan)

        if self.vel is None or self.vel.shape != u0.shape or self.vel.device != dev:
            self.vel = torch.zeros_like(u0, dtype=torch.float32, device=dev)

        vel_next = self.momentum * self.vel + g_tan_safe
        vel_next = vel_next - (vel_next * u0).sum(dim=-1, keepdim=True) * u0
        self.vel.copy_(vel_next)

        look = g_tan_safe + self.momentum * vel_next
        look = look - (look * u0).sum(dim=-1, keepdim=True) * u0
        u_next = riemannian_exp_retract_2d(u0, -float(lr) * look)
        self.param.data.copy_(u_next.reshape(orig_shape).to(orig_dtype))
        return torch.linalg.vector_norm(g_tan_safe, ord=2)


class LeanE8GeodesicUpdater:
    """Zero-Shadow E8 + C^1 Ternary Geodesic Updater with Voronoi residual error-feedback."""

    def __init__(self, layer: LeanE8TernaryLinear, momentum: float = 0.85) -> None:
        self.layer = layer
        self.momentum: float = float(momentum)
        self.vel_rot: Optional[torch.Tensor] = None
        self.a_updater: Optional[LeanPoleGeodesicUpdater] = (
            LeanPoleGeodesicUpdater(layer.a_scar, momentum=momentum) if layer.a_scar is not None else None
        )
        self.b_updater: Optional[LeanPoleGeodesicUpdater] = (
            LeanPoleGeodesicUpdater(layer.b_scar, momentum=momentum) if layer.b_scar is not None else None
        )

    @torch.no_grad()
    def step_(
        self,
        grads: Dict[str, Optional[torch.Tensor]],
        lr: float = 0.05,
        scalar_lr: float = 0.02,
    ) -> torch.Tensor:
        """Updates `codes_u8` (1.000 bpw E8), `tau_base`, `a_scar`, `b_scar`, and `gamma_scar`."""
        layer = self.layer
        dev = layer.codes_u8.device
        grad_norm_acc = torch.zeros((), dtype=torch.float32, device=dev)

        grad_w_rot = grads.get("grad_w_rot")
        if grad_w_rot is not None and grad_w_rot.numel() > 0:
            w_q_rot = layer.lut_e8.float()[layer.codes_u8.long()].reshape(layer.out_features, layer.in_features)
            w_q_unit = project_rows_to_unit_sphere(w_q_rot)
            gw_s, _, _ = scale_rows_2e(torch.nan_to_num(grad_w_rot.float(), nan=0.0, posinf=1e6, neginf=-1e6))
            g_tan = gw_s - (gw_s * w_q_unit).sum(dim=-1, keepdim=True) * w_q_unit

            if self.vel_rot is None or self.vel_rot.shape != w_q_unit.shape or self.vel_rot.device != dev:
                self.vel_rot = torch.zeros_like(w_q_unit, dtype=torch.float32, device=dev)

            vel_next = self.momentum * self.vel_rot - float(lr) * g_tan
            vel_next = vel_next - (vel_next * w_q_unit).sum(dim=-1, keepdim=True) * w_q_unit

            w_target = riemannian_exp_retract_2d(w_q_unit, vel_next)
            codes_new, _, _ = encode_e8_conway_sloane(
                w_target * math.sqrt(float(layer.in_features)),
                layer.lut_e8.float(),
                need_codes=True,
            )
            assert codes_new is not None
            layer.codes_u8.copy_(codes_new.reshape(layer.out_features, layer.in_features // 8))

            w_q_new = project_rows_to_unit_sphere(
                layer.lut_e8.float()[layer.codes_u8.long()].reshape(layer.out_features, layer.in_features)
            )
            vel_rem = vel_next - (w_q_new - w_q_unit)
            vel_rem = vel_rem - (vel_rem * w_q_new).sum(dim=-1, keepdim=True) * w_q_new
            self.vel_rot.copy_(vel_rem.clamp(-2.0, 2.0))
            grad_norm_acc = grad_norm_acc + torch.linalg.vector_norm(g_tan, ord=2)

        grad_tau = grads.get("grad_tau")
        if grad_tau is not None:
            tau_old = layer.tau_base.detach().float()
            gt_clean = torch.where(torch.isfinite(grad_tau), grad_tau.float(), torch.zeros_like(grad_tau.float()))
            in_saddle = (tau_old.abs() < 0.05) & (gt_clean.abs() > 1e-12)
            gt_eff = torch.where(in_saddle, gt_clean / (gt_clean.abs() + 1e-4), gt_clean)
            tau_next = (tau_old - 0.25 * float(scalar_lr) * gt_eff).clamp(-4.0, 4.0)
            layer.tau_base.data.copy_(tau_next.to(layer.tau_base.dtype))

        grad_a_t = grads.get("grad_a_t")
        if self.a_updater is not None and layer.a_scar is not None and grad_a_t is not None:
            g_a_raw = rational_c1_ternary_riemannian_pullback(grad_a_t.float(), layer.a_scar.detach().float())
            grad_norm_acc = grad_norm_acc + self.a_updater.step_tangent_(g_a_raw, lr=lr)

        grad_b_t = grads.get("grad_b_t")
        if self.b_updater is not None and layer.b_scar is not None and grad_b_t is not None:
            g_b_raw = rational_c1_ternary_riemannian_pullback(grad_b_t.float(), layer.b_scar.detach().float())
            grad_norm_acc = grad_norm_acc + self.b_updater.step_tangent_(g_b_raw, lr=lr)

        grad_gamma = grads.get("grad_gamma")
        if layer.gamma_scar is not None and grad_gamma is not None:
            gam_old = layer.gamma_scar.detach().float()
            gg_clean = torch.where(
                torch.isfinite(grad_gamma), grad_gamma.float(), torch.zeros_like(grad_gamma.float())
            )
            gam_next = (gam_old - float(scalar_lr) * gg_clean.clamp(-1.0, 1.0)).clamp(-2.5, 2.5)
            layer.gamma_scar.data.copy_(gam_next.to(layer.gamma_scar.dtype))

        return grad_norm_acc


class LeanScarTrainer:
    """8-stage @torch.no_grad(), Zero-Sync analytical trainer for LeanScarEngine."""

    def __init__(
        self,
        engine: LeanScarEngine,
        lr: Optional[float] = None,
        pole_lr: Optional[float] = None,
        scalar_lr: Optional[float] = None,
    ) -> None:
        self.engine = engine
        cfg = engine.cfg
        self.lr: float = float(lr) if lr is not None else float(cfg.lr)
        self.pole_lr: float = float(pole_lr) if pole_lr is not None else float(cfg.pole_lr)
        self.scalar_lr: float = float(scalar_lr) if scalar_lr is not None else float(cfg.scalar_lr)

        self.pole_updaters: Dict[int, LeanPoleGeodesicUpdater] = {
            id(engine.frontend.byte_form_poles): LeanPoleGeodesicUpdater(engine.frontend.byte_form_poles),
            id(engine.frontend.byte_world_poles): LeanPoleGeodesicUpdater(engine.frontend.byte_world_poles),
            id(engine.frontend.reflex_cap_poles): LeanPoleGeodesicUpdater(engine.frontend.reflex_cap_poles),
            id(engine.head.out_form_anchors): LeanPoleGeodesicUpdater(engine.head.out_form_anchors),
            id(engine.head.out_world_anchors): LeanPoleGeodesicUpdater(engine.head.out_world_anchors),
            id(engine.head.out_bus_anchors): LeanPoleGeodesicUpdater(engine.head.out_bus_anchors),
        }
        self.e8_updaters: Dict[int, LeanE8GeodesicUpdater] = {
            id(engine.bus.qkv_e8): LeanE8GeodesicUpdater(engine.bus.qkv_e8),
        }
        for flow_cyc in engine.flows:
            for gen in (flow_cyc.gen_form, flow_cyc.gen_world):
                for p in (gen.expert_poles, gen.expert_u_raw, gen.expert_a_raw, gen.expert_b_raw):
                    self.pole_updaters[id(p)] = LeanPoleGeodesicUpdater(p)
                self.e8_updaters[id(gen.base_e8)] = LeanE8GeodesicUpdater(gen.base_e8)

    @torch.no_grad()
    def _apply_generator_updates_(
        self,
        gen,
        gen_grads: Optional[Dict[str, object]],
    ) -> torch.Tensor:
        if gen_grads is None:
            return torch.zeros((), dtype=torch.float32, device=gen.expert_poles.device)
        gn = self.e8_updaters[id(gen.base_e8)].step_(
            gen_grads["base_e8_grads"],  # type: ignore[arg-type]
            lr=self.lr,
            scalar_lr=self.scalar_lr,
        )
        gn = gn + self.pole_updaters[id(gen.expert_poles)].step_tangent_(
            gen_grads["g_poles"], lr=self.pole_lr  # type: ignore[arg-type]
        )
        gn = gn + self.pole_updaters[id(gen.expert_u_raw)].step_tangent_(
            gen_grads["g_u_raw"], lr=self.lr  # type: ignore[arg-type]
        )
        gn = gn + self.pole_updaters[id(gen.expert_a_raw)].step_tangent_(
            gen_grads["g_a_raw"], lr=self.lr  # type: ignore[arg-type]
        )
        gn = gn + self.pole_updaters[id(gen.expert_b_raw)].step_tangent_(
            gen_grads["g_b_raw"], lr=self.lr  # type: ignore[arg-type]
        )
        g_kap = gen_grads["g_kap"]  # type: ignore[assignment]
        g_kap_safe = torch.where(torch.isfinite(g_kap), g_kap, torch.zeros_like(g_kap))  # type: ignore[arg-type]
        kap_new = (gen.expert_kappa.detach().float() - self.scalar_lr * g_kap_safe.clamp(-2.0, 2.0)).clamp(-0.20, 0.92)  # type: ignore[union-attr]
        gen.expert_kappa.data.copy_(kap_new.to(gen.expert_kappa.dtype))

        g_gam = gen_grads["g_gam"]  # type: ignore[assignment]
        g_gam_safe = torch.where(torch.isfinite(g_gam), g_gam, torch.zeros_like(g_gam))  # type: ignore[arg-type]
        gam_new = (gen.expert_gamma.detach().float() - self.scalar_lr * g_gam_safe.clamp(-2.0, 2.0)).clamp(-2.5, 2.5)  # type: ignore[union-attr]
        gen.expert_gamma.data.copy_(gam_new.to(gen.expert_gamma.dtype))
        return gn

    @torch.no_grad()
    def step_batch_(
        self,
        byte_ids: torch.Tensor,
        target_loss_mask: Optional[torch.Tensor] = None,
        out_of_cone_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Executes one complete L2..L8 learning step strictly under `@torch.no_grad()` (`0` syncs)."""
        eng = self.engine
        cfg = eng.cfg
        ids = byte_ids.long().clamp(0, cfg.vocab_size - 1)
        bsz, seq_len = int(ids.shape[0]), int(ids.shape[1])
        dev = ids.device

        if seq_len <= 1 or bsz == 0:
            health = eng.numerical_health_check()
            z0 = torch.zeros((), dtype=torch.float32, device=dev)
            return {
                "loss_cap": z0,
                "loss_ooc": z0,
                "loss_reflex": z0,
                "max_norm_err": health["max_norm_err"],
                "grad_norm": z0,
                "nan_inf_count": health["nan_inf_count"],
            }

        # L2..L5 Forward with cached intermediates (0 recomputation in L6..L7)
        scores, _, aux = eng.forward_sequence(ids, state=None, adaptive_depth=True, cache_for_bwd=True)
        bwd = aux["_bwd"]
        fe_cache = bwd["fe_cache"]
        bus_cache = bwd["bus_cache"]
        head_cache = bwd["head_cache"]
        prop_t = bwd["prop_t"]
        hf_cur = bwd["hf_cur"]
        hw_cur = bwd["hw_cur"]
        bus_ctx = bwd["bus_ctx"]
        step_mask = bwd["step_mask"]
        max_w_cos = aux["max_w_cos"].float()
        surprise = aux["surprise"].float()
        loss_reflex_t = aux["loss_reflex"].float()

        next_ids = ids[:, 1:]
        sc_pred = scores[:, :-1, :].float()
        per_tok_cap, probs_cap, _ = tsallis15_fy_and_probs(sc_pred, next_ids)

        surp_w = 1.0 + 3.0 * surprise[:, 1:]
        if target_loss_mask is not None:
            clean_tmask = torch.nan_to_num(
                target_loss_mask[:, : next_ids.shape[1]].float().to(dev),
                nan=0.0,
                posinf=10.0,
                neginf=0.0,
            ).clamp(0.0, 10.0)
            surp_w = surp_w * clean_tmask

        clean_ooc: Optional[torch.Tensor] = None
        if out_of_cone_mask is not None:
            clean_ooc = torch.nan_to_num(
                out_of_cone_mask.float().to(dev),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)
            if clean_ooc.ndim == 1:
                clean_ooc = clean_ooc.unsqueeze(1).expand_as(max_w_cos)
            elif clean_ooc.ndim == 2 and clean_ooc.shape[1] == max_w_cos.shape[1] - 1:
                clean_ooc = torch.cat((clean_ooc, torch.zeros(bsz, 1, dtype=torch.float32, device=dev)), dim=1)

        sum_w = surp_w.sum()
        has_sup = sum_w > 0.0
        loss_cap_t = torch.where(
            has_sup,
            (per_tok_cap * surp_w).sum() / sum_w.clamp(min=1e-6),
            torch.zeros_like(sum_w),
        )
        y_oh = F.one_hot(next_ids, num_classes=cfg.vocab_size).float()
        tok_weight = torch.where(
            has_sup,
            surp_w / surp_w.mean().clamp(min=1e-6),
            torch.zeros_like(surp_w),
        ).unsqueeze(-1)
        d_scores = (probs_cap - y_oh) * tok_weight

        # L5 Head Discrepancies using cached (wf, ww, wb, cos_f, cos_w, cos_b, comb)
        n_pred = bsz * (seq_len - 1)
        inv_npred = 1.0 / float(max(1, n_pred))
        ds_flat = d_scores.reshape(n_pred, cfg.vocab_size)

        wf = head_cache["wf"]
        ww = head_cache["ww"]
        wb = head_cache["wb"]
        hf_eff = head_cache["hf_eff"]
        hf_inv_r = head_cache["hf_inv_r"]
        hw_eff = head_cache["hw_eff"]
        hw_inv_r = head_cache["hw_inv_r"]
        bc_eff = head_cache["bc_eff"]
        bc_inv_r = head_cache["bc_inv_r"]
        cos_f_p = head_cache["cos_f"][:, :-1, :].reshape(n_pred, cfg.vocab_size)
        cos_w_p = head_cache["cos_w"][:, :-1, :].reshape(n_pred, cfg.vocab_size)
        cos_b_p = head_cache["cos_b"][:, :-1, :].reshape(n_pred, cfg.vocab_size)
        comb_p = head_cache["comb"][:, :-1, :].reshape(n_pred, cfg.vocab_size)
        mw = head_cache["mw_hat"]
        mw_sum = head_cache["mw_sum"]
        temp_t = head_cache["temp"]

        ds_scaled = ds_flat * temp_t
        g_temp_t = (ds_flat * comb_p).sum() * inv_npred
        eng.head.temp_scale.data.copy_((eng.head.temp_scale.float() - self.scalar_lr * g_temp_t).clamp(1.0, 48.0).to(eng.head.temp_scale.dtype))

        if clean_ooc is not None:
            wb_keep = (clean_ooc[:, : seq_len - 1] <= 0.0).float().reshape(n_pred, 1)
            ds_wb = ds_scaled * wb_keep
        else:
            ds_wb = ds_scaled

        g_mw_hat = (
            torch.stack(
                (
                    (ds_scaled * cos_f_p).sum(),
                    (ds_wb * cos_w_p).sum(),
                    (ds_wb * cos_b_p).sum(),
                )
            )
            * inv_npred
        )
        s_denom = mw_sum.reshape(()).clamp(min=1e-6)
        has_active_mw = mw_sum.reshape(()) > 1e-12
        g_mw_tan = torch.where(has_active_mw, (g_mw_hat - (g_mw_hat * mw).sum()) / s_denom, g_mw_hat)
        mw_stepped = (eng.head.mix_weights.data.float() - self.scalar_lr * g_mw_tan).clamp(min=0.02)
        mw_proj = mw_stepped / mw_stepped.sum().clamp(min=1e-12)
        eng.head.mix_weights.data.copy_(mw_proj.to(eng.head.mix_weights.dtype))

        hf_eff_pred_2d = hf_eff[:, :-1, :].reshape(n_pred, cfg.d_model)
        hw_eff_pred_2d = hw_eff[:, :-1, :].reshape(n_pred, cfg.d_model)
        bc_eff_pred_2d = bc_eff[:, :-1, :].reshape(n_pred, cfg.d_bus)

        g_wf = (ds_scaled.T @ hf_eff_pred_2d) * (mw[0] * inv_npred)
        g_ww_tot = (ds_wb.T @ hw_eff_pred_2d) * (mw[1] * inv_npred)
        g_wb_tot = (ds_wb.T @ bc_eff_pred_2d) * (mw[2] * inv_npred)

        grad_norm = torch.zeros((), dtype=torch.float32, device=dev)
        grad_norm = grad_norm + self.pole_updaters[id(eng.head.out_form_anchors)].step_tangent_(g_wf, lr=self.pole_lr)

        ghf_eff = torch.zeros_like(hf_eff)
        ghw_eff = torch.zeros_like(hw_eff)
        gbus_eff = torch.zeros_like(bc_eff)
        ghf_eff[:, :-1, :] = (ds_scaled @ wf).reshape(bsz, seq_len - 1, cfg.d_model) * mw[0]
        ghw_eff[:, :-1, :] = (ds_wb @ ww).reshape(bsz, seq_len - 1, cfg.d_model) * mw[1]
        gbus_eff[:, :-1, :] = (ds_wb @ wb).reshape(bsz, seq_len - 1, cfg.d_bus) * mw[2]

        # Clean 0x00 Vacuum OOC Contraction (zero interference from auxiliary losses)
        loss_ooc_t = torch.zeros((), dtype=torch.float32, device=dev)
        if clean_ooc is not None and cfg.vacuum_kappa > 0.0:
            vac_target = max(0.0, float(cfg.vacuum_kappa) - 0.05)
            excess = (max_w_cos - vac_target).clamp(min=0.0) * clean_ooc
            denom_vac = clean_ooc.sum().clamp(min=1.0)
            loss_ooc_t = (excess * excess).sum() / denom_vac
            vac_pole_grad = (0.50 * 2.0 * excess) / denom_vac
            state_gain = (0.45 * temp_t * mw[1].clamp(min=0.15)).clamp(1.2, 4.5)
            vac_state_grad = 0.50 * 2.0 * state_gain * excess

            w_sens = head_cache["w_sens"]
            b_sens = head_cache["b_sens"]
            best_w_idx = head_cache["best_w_idx"]
            best_b_idx = head_cache["best_b_idx"]

            ghw_eff = ghw_eff + (vac_state_grad * w_sens).unsqueeze(-1) * ww[best_w_idx]
            bus_u_vac = project_rows_to_unit_sphere(bc_eff)
            wb_best = wb[best_b_idx]
            wb_tan_vac = wb_best - (wb_best * bus_u_vac).sum(dim=-1, keepdim=True) * bus_u_vac
            gbus_eff = gbus_eff + (2.0 * vac_state_grad * b_sens).unsqueeze(-1) * wb_tan_vac

            g_ww_tot.index_add_(
                0,
                best_w_idx.reshape(-1),
                (vac_pole_grad * w_sens).reshape(-1, 1) * hw_eff.reshape(-1, cfg.d_model),
            )
            g_wb_tot.index_add_(
                0,
                best_b_idx.reshape(-1),
                (vac_pole_grad * b_sens).reshape(-1, 1) * bc_eff.reshape(-1, cfg.d_bus),
            )

        grad_norm = grad_norm + self.pole_updaters[id(eng.head.out_world_anchors)].step_tangent_(g_ww_tot, lr=self.pole_lr)
        grad_norm = grad_norm + self.pole_updaters[id(eng.head.out_bus_anchors)].step_tangent_(g_wb_tot, lr=self.pole_lr)

        ghf = equalize_state_bwd_2e(ghf_eff, hf_eff, hf_inv_r)
        ghw = equalize_state_bwd_2e(ghw_eff, hw_eff, hw_inv_r)
        gbus = equalize_state_bwd_2e(gbus_eff, bc_eff, bc_inv_r)

        ghf = ghf - (ghf * hf_cur.float()).sum(dim=-1, keepdim=True) * hf_cur.float()
        ghw = ghw - (ghw * hw_cur.float()).sum(dim=-1, keepdim=True) * hw_cur.float()

        # L6 Exact Symplectic + MoS Reversal BEFORE Updating Flow Weights
        hf_rev, hw_rev = hf_cur, hw_cur
        ghf_rev, ghw_rev = ghf, ghw
        gbus_flow = torch.zeros_like(gbus)
        for flow_cyc in reversed(eng.flows):
            f_cred = flow_cyc.invert_and_local_credit(
                hf_rev, hw_rev, ghf_rev, ghw_rev, bus_ctx, step_mask=step_mask
            )
            grad_norm = grad_norm + self._apply_generator_updates_(flow_cyc.gen_form, f_cred["gen_form_grads"])  # type: ignore[arg-type]
            grad_norm = grad_norm + self._apply_generator_updates_(flow_cyc.gen_world, f_cred["gen_world_grads"])  # type: ignore[arg-type]
            hf_rev = f_cred["hf_in"].float()  # type: ignore[union-attr]
            hw_rev = f_cred["hw_in"].float()  # type: ignore[union-attr]
            ghf_rev = f_cred["ghf_in"].float()  # type: ignore[union-attr]
            ghw_rev = f_cred["ghw_in"].float()  # type: ignore[union-attr]
            gbus_flow = gbus_flow + f_cred["grad_bus"].float()  # type: ignore[union-attr]

        # L7 Reverse Chunkwise WY Adjoint on SCacheBus (0 recomputation)
        ghf_bus, ghw_bus, qkv_grads = eng.bus.analytic_bwd(
            gbus + gbus_flow, bus_cache  # type: ignore[arg-type]
        )
        grad_norm = grad_norm + self.e8_updaters[id(eng.bus.qkv_e8)].step_(
            qkv_grads, lr=self.lr, scalar_lr=self.scalar_lr
        )

        ghf_flow_in = ghf_rev
        if eng.bus.enable_proper_time_phase:
            ghf_flow_in = apply_relativistic_proper_time_phase(ghf_flow_in, -prop_t, eng.bus.inv_freq)
        ghf_0 = ghf_flow_in + ghf_bus.float()
        ghw_0 = ghw_rev + ghw_bus.float()

        # Reflex sensor update using cached (r_scores, p_local) from L2
        r_scores = fe_cache["r_scores"]
        p_local = fe_cache["p_local"]
        r_temp_t = fe_cache["r_temp"]
        if r_scores is not None and p_local is not None and r_temp_t is not None:
            dr_mat = p_local - y_oh
            g_rtemp_t = (dr_mat * (r_scores / r_temp_t.clamp(min=1e-6))).sum() * inv_npred
            eng.frontend.reflex_temp.data.copy_(
                (eng.frontend.reflex_temp.float() - 0.30 * self.scalar_lr * g_rtemp_t).clamp(2.0, 24.0).to(eng.frontend.reflex_temp.dtype)
            )
            dr_flat = dr_mat.reshape(n_pred, cfg.vocab_size)
            g_rpoles = (dr_flat.T @ fe_cache["hf_raw"][:, :-1, :].reshape(n_pred, cfg.d_model)) * (r_temp_t * inv_npred)
            grad_norm = grad_norm + self.pole_updaters[id(eng.frontend.reflex_cap_poles)].step_tangent_(
                g_rpoles, lr=self.pole_lr
            )

        # L8 Exact FrontEnd wave_lags adjoint (with inverse channel roll) + pole/ngram updates
        ghf_acc = unit_rows_bwd_2e(ghf_0, fe_cache["hf_raw"], fe_cache["hf_2e"])
        ghw_acc = unit_rows_bwd_2e(ghw_0, fe_cache["hw_raw"], fe_cache["hw_2e"])

        f_poles_u = fe_cache["f_poles"]
        w_poles_u = fe_cache["w_poles"]
        nw = fe_cache["nw"]
        gf_poles = torch.zeros_like(f_poles_u)
        gw_poles = torch.zeros_like(w_poles_u)

        flat_ids = ids.reshape(-1)
        inv_nall = 1.0 / float(max(1, bsz * seq_len))
        gf_poles.index_add_(0, flat_ids, ghf_acc.reshape(-1, cfg.d_model) * inv_nall)
        gw_poles.index_add_(0, flat_ids, ghw_acc.reshape(-1, cfg.d_model) * inv_nall)

        g_nw = torch.zeros_like(nw)
        g_nw[0] = (ghf_acc * f_poles_u[ids]).sum() + (ghw_acc * w_poles_u[ids]).sum()

        is_def3 = tuple(eng.frontend.wave_lags) == (1, 2, 3)
        for idx_l, lag in enumerate(eng.frontend.wave_lags, start=1):
            if seq_len > lag and idx_l < int(nw.numel()):
                shift_ch = (idx_l * 2) if is_def3 else (lag * 2)
                w_l = nw[idx_l]
                lag_ids = ids[:, :-lag].reshape(-1)
                ghf_unroll = torch.roll(ghf_acc[:, lag:, :], shifts=-shift_ch, dims=-1)
                ghw_unroll = torch.roll(ghw_acc[:, lag:, :], shifts=-shift_ch, dims=-1)
                gf_poles.index_add_(0, lag_ids, (w_l * inv_nall) * ghf_unroll.reshape(-1, cfg.d_model))
                gw_poles.index_add_(0, lag_ids, (w_l * inv_nall) * ghw_unroll.reshape(-1, cfg.d_model))

                pf_r = torch.roll(f_poles_u, shifts=shift_ch, dims=-1)
                pw_r = torch.roll(w_poles_u, shifts=shift_ch, dims=-1)
                g_nw[idx_l] = (
                    (ghf_acc[:, lag:, :] * pf_r[ids[:, :-lag]]).sum()
                    + (ghw_acc[:, lag:, :] * pw_r[ids[:, :-lag]]).sum()
                )

        g_nw = g_nw * inv_nall
        nw_next = (nw - self.scalar_lr * g_nw.clamp(-2.0, 2.0)).clamp(0.02, 2.0)
        eng.frontend.ngram_weights.data.copy_(nw_next.to(eng.frontend.ngram_weights.dtype))

        grad_norm = grad_norm + self.pole_updaters[id(eng.frontend.byte_form_poles)].step_tangent_(
            gf_poles, lr=self.pole_lr
        )
        grad_norm = grad_norm + self.pole_updaters[id(eng.frontend.byte_world_poles)].step_tangent_(
            gw_poles, lr=self.pole_lr
        )

        health = eng.numerical_health_check({"scores": scores, "max_w_cos": max_w_cos, "loss_cap": loss_cap_t})
        return {
            "loss_cap": loss_cap_t,
            "loss_ooc": loss_ooc_t,
            "loss_reflex": loss_reflex_t,
            "max_norm_err": health["max_norm_err"],
            "grad_norm": grad_norm,
            "nan_inf_count": health["nan_inf_count"],
        }

"""Zero-Sync 4-Plane GPU Ring-Buffer `TelemetryCollector` for `ScarField` Learning Visualization (`R5`).

Captures 48 GPU-resident `float32` scalar channels + 8 host-resident Plane 4 hyperparameter channels
(`56` scalar channels total) plus 3 bounded slice rings (`ring_e8_hist [C, 4]`, `ring_wave_sample [C, 64]`,
`ring_mos_activity [C, max_mos]`) and fixed-size `O(1)` Learning Dynamics sidecar buffers (`< 48 KiB` total) with:
  - **Zero** `.item()`, `.tolist()`, `.cpu()`, `.numpy()`, `bool(tensor)`, `torch.tensor(cpu_scalar)`,
    or `torch.quantile` inside `record_step_` (`WATCH_OPS == []` on `mps:0` / `cuda`).
  - **Zero** extra GPU reductions in `mode="off"` or on non-tick steps of `mode="strided_async"`.
  - Coalesced host materialization only at explicit `flush_to_host()` / `snapshot_dict()` boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple, Union

import numpy as np
import torch

from scar_field.cayley_geodesic import HorizonCulledSymplecticGenerator
from scar_field.e8_lattice import fwht64_rademacher, project_rows_to_unit_sphere
from scar_field.harmonic_native_learning import UnifiedVoronoiVernierE8Updater

TelemetryMode = Literal["off", "strided_async", "per_step_full"]

GPU_SCALAR_NAMES: Tuple[str, ...] = (
    # Plane 1: Model, Reflex & 3D Geometry (0..15)
    "loss_total",
    "loss_cap",
    "loss_reflex",
    "loss_ghost_jump",
    "loss_judge",
    "loss_align",
    "loss_vacuum",
    "loss_antiloop",
    "p1_loss",
    "next_byte_acc",
    "cap_sparsity",
    "epistemic_margin",
    "s2_delib_frac",
    "g0_bypass_frac",
    "f2_break_rate",
    "scout_epistemic_gain",
    # Plane 2: Crystals & Scars (16..29)
    "e8_flip_count_delta",
    "e8_vac_frac",
    "e8_d8_frac",
    "e8_spinor_frac",
    "e8_h8_frac",
    "vernier_saturation",
    "vernier_rms",
    "gamma_scar_mean",
    "tau_base_mean",
    "symplectic_scar_sparsity",
    "v1_nullspace_trace",
    "row_act_coverage",
    "uscar_max_resonance",
    "mos_active_frac",
    # Plane 3: Crystallizing Waves & Bus (30..43)
    "surprise_mean",
    "surprise_p90",
    "proper_time_rate",
    "kalman_beta_mean",
    "kalman_write_density",
    "w_fast_fro_norm",
    "bus_ctx_norm",
    "h_form_norm_err",
    "h_world_norm_err",
    "biorth_fill_frac",
    "tier_mix_kalman",
    "tier_mix_ring",
    "tier_mix_uscar",
    "tier_mix_tri",
    # Plane 4 GPU & 3D Extensions (44..47)
    "fast_scar_energy_ratio",
    "head_temp_scale",
    "point_flow_loss",
    "point_flow_vel_cos",
)

HOST_P4_NAMES: Tuple[str, ...] = (
    "e8_lr",
    "pole_lr",
    "scalar_lr",
    "anneal_stage",
    "vernier_bits",
    "fast_scar_rank",
    "all_inclusive_bpw",
    "event_flags",
)

STAGE_TO_ID: Dict[str, int] = {
    "phase0_pretrain": 0,
    "phase0": 0,
    "foundation": 1,
    "polish": 2,
    "crystal_only": 3,
    "export": 4,
}

MAX_TRACKED_LAYERS = 64


@dataclass
class TelemetryConfig:
    """Configuration for `TelemetryCollector` dual GPU/host ring buffers."""

    mode: TelemetryMode = "strided_async"
    stride: int = 8
    ring_capacity: int = 256
    wave_sample_len: int = 64
    max_mos_domains: int = 16
    e8_hist_round_robin: bool = True
    vernier_sample_rows: int = 256

    def __post_init__(self) -> None:
        if self.mode not in ("off", "strided_async", "per_step_full"):
            raise ValueError(f"Unknown TelemetryMode {self.mode!r}")
        if int(self.stride) < 1:
            raise ValueError(f"stride must be >= 1, got {self.stride}")
        if int(self.ring_capacity) < 1:
            raise ValueError(f"ring_capacity must be >= 1, got {self.ring_capacity}")
        if int(self.wave_sample_len) < 1:
            raise ValueError(f"wave_sample_len must be >= 1, got {self.wave_sample_len}")
        if int(self.max_mos_domains) < 1:
            raise ValueError(f"max_mos_domains must be >= 1, got {self.max_mos_domains}")


class TelemetryCollector:
    """Zero-Sync 4-plane GPU ring-buffer collector + `O(1)` Learning Dynamics sidecar."""

    def __init__(self, cfg: Optional[TelemetryConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else TelemetryConfig()
        c = int(self.cfg.ring_capacity)
        self._ring_steps = np.zeros((c,), dtype=np.int64)
        self._ring_host_p4 = np.zeros((c, len(HOST_P4_NAMES)), dtype=np.float32)

        self._device: Optional[torch.device] = None
        self._ring_packed: Optional[torch.Tensor] = None
        self._ring_scalars: Optional[torch.Tensor] = None
        self._ring_e8_hist: Optional[torch.Tensor] = None
        self._ring_wave_sample: Optional[torch.Tensor] = None
        self._ring_mos_activity: Optional[torch.Tensor] = None
        self._prev_flips_t: Optional[torch.Tensor] = None
        self._zero_f32: Optional[torch.Tensor] = None
        self._one_f32: Optional[torch.Tensor] = None

        # Fixed-size `O(1)` (`Delta = 0 B` in `T`) GPU sidecar buffers for authentic ML visualization
        self._sidecar_surprise_contrast_t: Optional[torch.Tensor] = None  # [6] float32
        self._sidecar_s2_judge_vac_t: Optional[torch.Tensor] = None       # [8] float32
        self._sidecar_mos_detail_t: Optional[torch.Tensor] = None         # [M, 4] float32
        self._sidecar_mos_margin_t: Optional[torch.Tensor] = None         # () float32
        self._sidecar_bus_compass_t: Optional[torch.Tensor] = None        # [8] float32
        self._sidecar_f2_hist_t: Optional[torch.Tensor] = None            # [6] float32
        self._sidecar_layer_stats_t: Optional[torch.Tensor] = None        # [64, 8] float32
        self._sidecar_shell_mig_4x4_t: Optional[torch.Tensor] = None      # [4, 4] int64
        self._sidecar_vernier_hist8_t: Optional[torch.Tensor] = None      # [8] int64
        self._layer_shell_counts_buf: Optional[torch.Tensor] = None       # [64, 4] float32
        self._layer_shell_sig: Dict[int, Tuple[int, int, str, Optional[int]]] = {}
        self._sidecar_layer_names: Tuple[str, ...] = ()
        self._sidecar_num_layers: int = 0
        self._sidecar_step: int = -1
        self._sidecar_host_cache: Optional[Tuple[int, int, Dict[str, Any]]] = None

        self._write_pos: int = 0
        self._total_recorded: int = 0
        self._last_flushed_total: int = 0
        self._rr_e8_cursor: int = 0
        self._rr_vern_cursor: int = 0
        self._stage_id: int = 0
        self._pending_flush_event: bool = False
        self._mos_domain_names: Tuple[str, ...] = ()
        self._unfrozen_code_cache: Dict[int, Tuple[int, int, str, Optional[int], torch.Tensor]] = {}

    def set_stage(self, stage: Union[str, int]) -> None:
        if isinstance(stage, str):
            key = stage.strip().lower()
            if key not in STAGE_TO_ID:
                raise ValueError(f"Unknown telemetry stage {stage!r}")
            self._stage_id = STAGE_TO_ID[key]
        else:
            self._stage_id = int(stage)

    def mark_event(self, event: str) -> None:
        if event.strip().lower() in ("flush", "crystal_flush", "anneal"):
            self._pending_flush_event = True

    def will_record_step(self, step_idx: int) -> bool:
        mode = self.cfg.mode
        if mode == "off":
            return False
        if mode == "per_step_full":
            return True
        return self._pending_flush_event or ((int(step_idx) % int(self.cfg.stride)) == 0)

    def _resolve_e8_crystal_codes_and_tau(
        self, layer: Any, dev: torch.device
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        c_layer = layer
        while getattr(c_layer, "_shared_crystal_source", None) is not None:
            c_layer = c_layer._shared_crystal_source
        pk = getattr(c_layer, "_frozen_packed", None)
        if pk is not None:
            c_u8 = pk.resolved_tensors(dev)[0].reshape(-1)
            tau_base = getattr(c_layer, "tau_base", None)
            tau_t = (
                tau_base.detach().to(dev).float().abs().reshape(())
                if tau_base is not None
                else pk.resolved_scalar_tensors(dev)[0].abs().reshape(())
            )
            return c_u8, tau_t
        w_sp = getattr(c_layer, "weight_sphere", None)
        if w_sp is not None and hasattr(c_layer, "_assign_e8_codes"):
            key = (int(w_sp._version), int(w_sp.data_ptr()), dev.type, dev.index)
            cached = self._unfrozen_code_cache.get(id(c_layer))
            if cached is not None and cached[:4] == key:
                c_u8 = cached[4]
            else:
                w_unit = project_rows_to_unit_sphere(w_sp.detach().to(dev).float())
                sqrt_i = math.sqrt(float(max(1, int(c_layer.in_features))))
                w_rot = fwht64_rademacher(w_unit, c_layer.signs.to(dev), inverse=False) * sqrt_i
                c_u8 = c_layer._assign_e8_codes(w_rot).to(torch.uint8).reshape(-1)
                self._unfrozen_code_cache[id(c_layer)] = (*key, c_u8)
            tau_base = getattr(c_layer, "tau_base", None)
            tau_t = tau_base.detach().to(dev).float().abs().reshape(()) if tau_base is not None else None
            return c_u8, tau_t
        return None, None

    @staticmethod
    def _resolve_e8_tau_only(layer: Any, dev: torch.device) -> Optional[torch.Tensor]:
        c_layer = layer
        while getattr(c_layer, "_shared_crystal_source", None) is not None:
            c_layer = c_layer._shared_crystal_source
        tau_base = getattr(c_layer, "tau_base", None)
        if tau_base is not None:
            return tau_base.detach().to(dev).float().abs().reshape(())
        pk = getattr(c_layer, "_frozen_packed", None)
        if pk is not None:
            return pk.resolved_scalar_tensors(dev)[0].abs().reshape(())
        return None

    def prepare_step_(self, step_idx: int, engine: Any) -> bool:
        """Sets opt-in `collect_telemetry` flags across `engine` submodules (0 GPU ops when False)."""
        active = self.will_record_step(step_idx)
        self._set_engine_collect_flag_(engine, active)
        return active

    def clear_step_(self, engine: Any) -> None:
        self._set_engine_collect_flag_(engine, False)

    @staticmethod
    def _set_engine_collect_flag_(engine: Any, flag: bool) -> None:
        fe = getattr(engine, "frontend", None)
        if fe is not None and hasattr(fe, "collect_telemetry"):
            fe.collect_telemetry = flag
        bus = getattr(engine, "bus", None)
        if bus is not None:
            if hasattr(bus, "collect_telemetry"):
                bus.collect_telemetry = flag
            us = getattr(bus, "uscar_store", None)
            if us is not None and hasattr(us, "collect_telemetry"):
                us.collect_telemetry = flag
        extra_buses = getattr(engine, "extra_buses", None)
        if extra_buses is not None:
            for eb in extra_buses:
                if hasattr(eb, "collect_telemetry"):
                    eb.collect_telemetry = flag
                eus = getattr(eb, "uscar_store", None)
                if eus is not None and hasattr(eus, "collect_telemetry"):
                    eus.collect_telemetry = flag
        bank = getattr(engine, "mos_domain_bank", None)
        if bank is not None and hasattr(bank, "collect_telemetry"):
            bank.collect_telemetry = flag
        for mod in engine.modules():
            if isinstance(mod, HorizonCulledSymplecticGenerator):
                mod.collect_telemetry = flag

    def _bind_ring_views(self) -> None:
        assert self._ring_packed is not None
        w_sc = len(GPU_SCALAR_NAMES)
        w_e8 = 4
        w_wv = int(self.cfg.wave_sample_len)
        self._ring_scalars = self._ring_packed[:, :w_sc]
        self._ring_e8_hist = self._ring_packed[:, w_sc : w_sc + w_e8]
        self._ring_wave_sample = self._ring_packed[:, w_sc + w_e8 : w_sc + w_e8 + w_wv]
        self._ring_mos_activity = self._ring_packed[:, w_sc + w_e8 + w_wv :]

    def _ensure_device_buffers(self, dev: torch.device) -> None:
        c = int(self.cfg.ring_capacity)
        m_mos = int(self.cfg.max_mos_domains)
        if self._ring_packed is not None and self._device == dev:
            return
        if self._ring_packed is not None:
            self._ring_packed = self._ring_packed.to(dev)
            self._bind_ring_views()
            assert self._prev_flips_t is not None
            assert self._zero_f32 is not None
            assert self._one_f32 is not None
            assert self._sidecar_surprise_contrast_t is not None
            assert self._sidecar_s2_judge_vac_t is not None
            assert self._sidecar_mos_detail_t is not None
            assert self._sidecar_mos_margin_t is not None
            assert self._sidecar_bus_compass_t is not None
            assert self._sidecar_f2_hist_t is not None
            assert self._sidecar_layer_stats_t is not None
            assert self._sidecar_shell_mig_4x4_t is not None
            assert self._sidecar_vernier_hist8_t is not None
            assert self._layer_shell_counts_buf is not None
            self._prev_flips_t = self._prev_flips_t.to(dev)
            self._zero_f32 = self._zero_f32.to(dev)
            self._one_f32 = self._one_f32.to(dev)
            self._sidecar_surprise_contrast_t = self._sidecar_surprise_contrast_t.to(dev)
            self._sidecar_s2_judge_vac_t = self._sidecar_s2_judge_vac_t.to(dev)
            self._sidecar_mos_detail_t = self._sidecar_mos_detail_t.to(dev)
            self._sidecar_mos_margin_t = self._sidecar_mos_margin_t.to(dev)
            self._sidecar_bus_compass_t = self._sidecar_bus_compass_t.to(dev)
            self._sidecar_f2_hist_t = self._sidecar_f2_hist_t.to(dev)
            self._sidecar_layer_stats_t = self._sidecar_layer_stats_t.to(dev)
            self._sidecar_shell_mig_4x4_t = self._sidecar_shell_mig_4x4_t.to(dev)
            self._sidecar_vernier_hist8_t = self._sidecar_vernier_hist8_t.to(dev)
            self._layer_shell_counts_buf = self._layer_shell_counts_buf.to(dev)
            self._layer_shell_sig.clear()
            self._device = dev
            return
        self._device = dev
        total_w = len(GPU_SCALAR_NAMES) + 4 + int(self.cfg.wave_sample_len) + m_mos
        self._ring_packed = torch.zeros((c, total_w), dtype=torch.float32, device=dev)
        self._bind_ring_views()
        self._prev_flips_t = torch.zeros((), dtype=torch.int64, device=dev)
        self._zero_f32 = torch.zeros((), dtype=torch.float32, device=dev)
        self._one_f32 = torch.ones((), dtype=torch.float32, device=dev)
        self._sidecar_surprise_contrast_t = torch.zeros((6,), dtype=torch.float32, device=dev)
        self._sidecar_s2_judge_vac_t = torch.zeros((8,), dtype=torch.float32, device=dev)
        self._sidecar_mos_detail_t = torch.zeros((m_mos, 4), dtype=torch.float32, device=dev)
        self._sidecar_mos_margin_t = torch.zeros((), dtype=torch.float32, device=dev)
        self._sidecar_bus_compass_t = torch.zeros((8,), dtype=torch.float32, device=dev)
        self._sidecar_f2_hist_t = torch.zeros((6,), dtype=torch.float32, device=dev)
        self._sidecar_layer_stats_t = torch.zeros((MAX_TRACKED_LAYERS, 8), dtype=torch.float32, device=dev)
        self._sidecar_shell_mig_4x4_t = torch.zeros((4, 4), dtype=torch.int64, device=dev)
        self._sidecar_vernier_hist8_t = torch.zeros((8,), dtype=torch.int64, device=dev)
        self._layer_shell_counts_buf = torch.zeros((MAX_TRACKED_LAYERS, 4), dtype=torch.float32, device=dev)

    @torch.no_grad()
    def _refresh_all_layer_crystal_sidecars_(
        self, trainer: Any, dev: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Updates fixed-size all-layer crystal/Vernier/V1 sidecars strictly on device (`0` `.item()` / `.cpu()`)."""
        assert self._zero_f32 is not None
        assert self._sidecar_layer_stats_t is not None
        assert self._sidecar_shell_mig_4x4_t is not None
        assert self._sidecar_vernier_hist8_t is not None
        assert self._layer_shell_counts_buf is not None

        z0 = self._zero_f32
        mod_to_name = {id(m): n for n, m in trainer.engine.named_modules()}
        all_e8_upds = list(trainer.e8_updaters.values())[:MAX_TRACKED_LAYERS]
        n_l = len(all_e8_upds)
        self._sidecar_num_layers = n_l
        self._sidecar_layer_names = tuple(mod_to_name.get(id(u.layer), f"layer_{i}") for i, u in enumerate(all_e8_upds))
        self._sidecar_layer_stats_t.zero_()
        self._sidecar_shell_mig_4x4_t.zero_()
        self._sidecar_vernier_hist8_t.zero_()

        if n_l == 0:
            return z0, z0, z0, z0, z0, z0

        tot_blocks = 0
        vern_rms_acc = torch.zeros((), dtype=torch.float32, device=dev)
        vern_sat_acc = torch.zeros((), dtype=torch.float32, device=dev)
        vern_cnt = 0

        for idx_l, u in enumerate(all_e8_upds):
            c_u8, _ = self._resolve_e8_crystal_codes_and_tau(u.layer, dev)
            n_el = int(c_u8.numel()) if c_u8 is not None else 0
            if c_u8 is not None and n_el > 0:
                tot_blocks += n_el
                sig = (int(c_u8._version), int(c_u8.data_ptr()), dev.type, dev.index)
                if self._layer_shell_sig.get(idx_l) != sig:
                    self._layer_shell_counts_buf[idx_l, 0].copy_((c_u8 == 0).float().sum())
                    self._layer_shell_counts_buf[idx_l, 1].copy_(((c_u8 >= 1) & (c_u8 <= 112)).float().sum())
                    self._layer_shell_counts_buf[idx_l, 2].copy_(((c_u8 >= 113) & (c_u8 <= 240)).float().sum())
                    self._layer_shell_counts_buf[idx_l, 3].copy_((c_u8 >= 241).float().sum())
                    self._layer_shell_sig[idx_l] = sig
                inv_el = 1.0 / float(n_el)
                self._sidecar_layer_stats_t[idx_l, :4].copy_(self._layer_shell_counts_buf[idx_l] * inv_el)

            if isinstance(u, UnifiedVoronoiVernierE8Updater):
                self._sidecar_layer_stats_t[idx_l, 4].copy_(u._total_code0_flips_t.detach().to(dev).float())
                vs_d = u._dev_vernier_stats_t.detach().to(dev).float()
                v1_d = u._dev_v1_shield_t.detach().to(dev).float()
                # If updater has not yet executed a step, fall back once to slice inspection without host sync
                cap_r = min(int(self.cfg.vernier_sample_rows), int(u.vor_u8_or_i8.shape[0]))
                if cap_r > 0:
                    sl = u.vor_u8_or_i8[:cap_r].detach().to(dev)
                    if u.vernier_bits == 4:
                        lo_n = sl & 0x0F
                        hi_n = (sl >> 4) & 0x0F
                        fb_sat = 0.5 * (((lo_n == 0) | (lo_n == 15)).float().mean() + ((hi_n == 0) | (hi_n == 15)).float().mean())
                        fb_near = 0.5 * (((lo_n <= 2) | (lo_n >= 14)).float().mean() + ((hi_n <= 2) | (hi_n >= 14)).float().mean())
                        q_lo = lo_n.to(torch.float32) - 8.0
                        q_hi = hi_n.to(torch.float32) - 8.0
                        fb_rms = torch.sqrt(0.5 * (q_lo.square().mean() + q_hi.square().mean()).clamp(min=0.0)) * float(u._v_delta)
                    else:
                        sl_f = sl.float()
                        fb_sat = (sl_f.abs() >= 127.0).float().mean()
                        fb_near = (sl_f.abs() >= 96.0).float().mean()
                        fb_rms = torch.sqrt(sl_f.square().mean().clamp(min=0.0)) * float(u._v_delta)
                else:
                    fb_rms, fb_near, fb_sat = z0, z0, z0
                has_t = vs_d[3] > 0.5
                rms_u = torch.where(has_t, vs_d[0], fb_rms)
                near_u = torch.where(has_t, vs_d[1], fb_near)
                sat_u = torch.where(has_t, vs_d[2], fb_sat)
                self._sidecar_layer_stats_t[idx_l, 5].copy_(rms_u)
                self._sidecar_layer_stats_t[idx_l, 6].copy_(near_u)
                self._sidecar_layer_stats_t[idx_l, 7].copy_(v1_d[0])
                self._sidecar_shell_mig_4x4_t.add_(u._dev_shell_mig_4x4.detach().to(dev))
                self._sidecar_vernier_hist8_t.add_(u._dev_vernier_hist8.detach().to(dev))
                vern_rms_acc = vern_rms_acc + rms_u
                vern_sat_acc = vern_sat_acc + sat_u
                vern_cnt += 1
            else:
                self._sidecar_layer_stats_t[idx_l, 7].fill_(1.0)

        if tot_blocks > 0:
            sum4 = self._layer_shell_counts_buf[:n_l].sum(dim=0) / float(tot_blocks)
            e8_vac_t, e8_d8_t, e8_sp_t, e8_h8_t = sum4[0], sum4[1], sum4[2], sum4[3]
        else:
            e8_vac_t, e8_d8_t, e8_sp_t, e8_h8_t = z0, z0, z0, z0
        v_sat_t = (vern_sat_acc / float(vern_cnt)) if vern_cnt > 0 else z0
        v_rms_t = (vern_rms_acc / float(vern_cnt)) if vern_cnt > 0 else z0
        return e8_vac_t, e8_d8_t, e8_sp_t, e8_h8_t, v_sat_t, v_rms_t

    @torch.no_grad()
    def _refresh_module_sidecars_(self, eng: Any, dev: torch.device) -> None:
        assert self._sidecar_mos_detail_t is not None
        assert self._sidecar_mos_margin_t is not None
        assert self._sidecar_bus_compass_t is not None
        assert self._sidecar_f2_hist_t is not None

        fe = getattr(eng, "frontend", None)
        f2_h = getattr(fe, "_last_f2_len_hist_t", None) if fe is not None else None
        if isinstance(f2_h, torch.Tensor) and f2_h.numel() == 6:
            self._sidecar_f2_hist_t.copy_(f2_h.detach().to(dev).float())

        bus = getattr(eng, "bus", None)
        cs_t = getattr(bus, "_last_compass_stats_t", None) if bus is not None else None
        if isinstance(cs_t, torch.Tensor) and cs_t.numel() == 8:
            self._sidecar_bus_compass_t.copy_(cs_t.detach().to(dev).float())

        bank = getattr(eng, "mos_domain_bank", None)
        self._sidecar_mos_detail_t.zero_()
        if bank is not None and getattr(bank, "enabled", False) and len(getattr(bank, "specialists", ())) > 0:
            if not self._mos_domain_names:
                cand_nms = getattr(bank, "_last_domain_names", ()) or tuple(bank.specialists.keys())
                self._mos_domain_names = tuple(str(n) for n in cand_nms)[: int(self.cfg.max_mos_domains)]
            md_t = getattr(bank, "_last_mos_detail_t", None)
            if isinstance(md_t, torch.Tensor) and md_t.ndim == 2 and md_t.shape[1] == 4:
                n_m = min(int(self.cfg.max_mos_domains), int(md_t.shape[0]))
                if n_m > 0:
                    self._sidecar_mos_detail_t[:n_m].copy_(md_t[:n_m].detach().to(dev).float())
            mm_t = getattr(bank, "_last_mos_margin_t", None)
            if isinstance(mm_t, torch.Tensor):
                self._sidecar_mos_margin_t.copy_(mm_t.detach().to(dev).float().reshape(()))
        self._sidecar_host_cache = None

    @torch.no_grad()
    def sync_live_crystal_and_sidecar_(self, step_idx: int, trainer: Any) -> None:
        """Called at Observatory host-snapshot boundary so `learning_dynamics` is exact at `step_idx` (`0` lag)."""
        if self.cfg.mode == "off" or trainer is None:
            return
        eng = trainer.engine
        dev = next((p.device for p in eng.parameters()), torch.device("cpu"))
        self._ensure_device_buffers(dev)
        self._refresh_all_layer_crystal_sidecars_(trainer, dev)
        self._refresh_module_sidecars_(eng, dev)
        self._sidecar_step = int(step_idx)

    @torch.no_grad()
    def record_step_(
        self,
        step_idx: int,
        trainer: Any,
        lazy_metrics: Any,
        step_tensors: Mapping[str, Any],
        scout_fleet: Optional[Any] = None,
    ) -> bool:
        """Records 1 step strictly on device into pre-allocated GPU ring buffers (`0` `.item()` / `.cpu()`)."""
        if not self.will_record_step(step_idx):
            return False

        eng = trainer.engine
        bm = lazy_metrics.base_metrics_t
        dev = bm.device
        self._ensure_device_buffers(dev)
        assert self._ring_scalars is not None
        assert self._ring_e8_hist is not None
        assert self._ring_wave_sample is not None
        assert self._ring_mos_activity is not None
        assert self._prev_flips_t is not None
        assert self._zero_f32 is not None
        assert self._one_f32 is not None
        assert self._sidecar_surprise_contrast_t is not None
        assert self._sidecar_s2_judge_vac_t is not None

        z0 = self._zero_f32
        o1 = self._one_f32
        c = int(self.cfg.ring_capacity)
        slot = self._write_pos % c

        # --- Plane 1: Model, Reflex & 3D Geometry ---
        p1_obj = getattr(lazy_metrics, "p1_metrics", None)
        p1_t = getattr(p1_obj, "device_metrics_tensor", None)
        p1_loss_t = p1_t[0].to(dev).float() if isinstance(p1_t, torch.Tensor) else z0
        al_w = float(getattr(lazy_metrics, "antiloop_weight", 0.0))
        loss_total_t = (
            bm[0]
            + 0.30 * bm[1]
            + 0.20 * bm[2]
            + 0.15 * bm[3]
            + 0.50 * bm[4]
            + 0.50 * bm[5]
            + al_w * bm[6]
            + 0.45 * p1_loss_t
        )

        sc_pred = step_tensors.get("sc_pred")
        next_ids = step_tensors.get("next_ids")
        target_loss_mask = step_tensors.get("target_loss_mask")
        hit_tok: Optional[torch.Tensor] = None
        mask_tok_f: Optional[torch.Tensor] = None
        if isinstance(sc_pred, torch.Tensor) and isinstance(next_ids, torch.Tensor) and sc_pred.numel() > 0:
            hit_tok = (sc_pred.detach().argmax(dim=-1) == next_ids.detach()).float()
            if isinstance(target_loss_mask, torch.Tensor):
                mask_tok_f = (target_loss_mask.detach().to(device=dev, dtype=torch.float32) > 0.0).float()
                next_byte_acc_t = (hit_tok * mask_tok_f).sum() / mask_tok_f.sum().clamp(min=1.0)
            else:
                next_byte_acc_t = hit_tok.mean()
        else:
            next_byte_acc_t = z0

        probs_cap = step_tensors.get("probs_cap")
        if isinstance(probs_cap, torch.Tensor) and probs_cap.numel() > 0:
            pc_f = probs_cap.detach().float()
            cap_sparsity_t = 1.0 - (pc_f > 0.0).float().mean()
            k_top = min(2, int(pc_f.shape[-1]))
            t2 = torch.topk(pc_f, k=k_top, dim=-1).values
            epistemic_margin_t = (t2[..., 0] - t2[..., 1]).mean() if k_top >= 2 else t2[..., 0].mean()
        else:
            cap_sparsity_t = z0
            epistemic_margin_t = z0

        eff_surp = step_tensors.get("eff_surp")
        surprise_t = step_tensors.get("surprise")
        s2_theta = float(getattr(eng.cfg, "s2_surprise_theta", 0.45))
        g0_theta = float(getattr(eng.cfg, "scout_g0_theta", 0.0))
        if isinstance(eff_surp, torch.Tensor) and eff_surp.numel() > 0:
            es_f = eff_surp.detach().float()
            s2_delib_frac_t = (es_f >= s2_theta).float().mean()
            if g0_theta > 0.0:
                eff_g0 = min(g0_theta, s2_theta)
                g0_bypass_frac_t = (es_f < eff_g0).float().mean()
            else:
                g0_bypass_frac_t = z0
            if isinstance(surprise_t, torch.Tensor) and surprise_t.shape == es_f.shape:
                sr_f = surprise_t.detach().float()
                s2_shock_t = (sr_f >= s2_theta).float().mean()
                s2_marg_only_t = ((sr_f < s2_theta) & (es_f >= s2_theta)).float().mean()
                self._sidecar_s2_judge_vac_t[0].copy_(s2_shock_t)
                self._sidecar_s2_judge_vac_t[1].copy_(s2_marg_only_t)
        else:
            s2_delib_frac_t = z0
            g0_bypass_frac_t = z0

        fe = getattr(eng, "frontend", None)
        f2_t = getattr(fe, "_last_f2_break_rate_t", None) if fe is not None else None
        f2_break_rate_t = f2_t.detach().to(dev).float().reshape(()) if isinstance(f2_t, torch.Tensor) else z0

        acc_t = getattr(scout_fleet, "_async_tel_acc", None) if scout_fleet is not None else None
        if isinstance(acc_t, torch.Tensor) and acc_t.numel() >= 3:
            acc_d = acc_t.detach().to(dev).float()
            scout_epistemic_gain_t = acc_d[2] / acc_d[1].clamp(min=1e-6)
        else:
            scout_epistemic_gain_t = o1

        # --- Plane 2: Crystals & Scars (All-layer exact Zero-Sync summary + Sidecars) ---
        all_e8_upds = list(trainer.e8_updaters.values())
        uvv_upds = [u for u in all_e8_upds if isinstance(u, UnifiedVoronoiVernierE8Updater)]

        if uvv_upds:
            tot_flips_t = torch.zeros((), dtype=torch.int64, device=dev)
            for u in uvv_upds:
                tot_flips_t = tot_flips_t + u._total_code0_flips_t.detach().to(dev)
            e8_flip_delta_t = (tot_flips_t - self._prev_flips_t).clamp(min=0).float()
            self._prev_flips_t.copy_(tot_flips_t)
        else:
            e8_flip_delta_t = z0

        e8_vac_t, e8_d8_t, e8_spinor_t, e8_h8_t, vernier_sat_t, vernier_rms_t = (
            self._refresh_all_layer_crystal_sidecars_(trainer, dev)
        )
        self._refresh_module_sidecars_(eng, dev)
        self._sidecar_step = int(step_idx)

        self._ring_e8_hist[slot, 0].copy_(e8_vac_t)
        self._ring_e8_hist[slot, 1].copy_(e8_d8_t)
        self._ring_e8_hist[slot, 2].copy_(e8_spinor_t)
        self._ring_e8_hist[slot, 3].copy_(e8_h8_t)

        if uvv_upds:
            gam_acc = torch.zeros((), dtype=torch.float32, device=dev)
            act_cov_acc = torch.zeros((), dtype=torch.float32, device=dev)
            v1_tr_acc = torch.zeros((), dtype=torch.float32, device=dev)
            v1_cnt = 0
            fast_e_acc = torch.zeros((), dtype=torch.float32, device=dev)
            fast_cnt = 0
            for u in uvv_upds:
                gam_acc = gam_acc + u._gamma_scar_dev.detach().to(dev).float().abs().reshape(())
                act_cov_acc = act_cov_acc + (u.row_act_ema_f16.detach().to(dev).float() > 1e-4).float().mean()
                if u.cum_cov_blocks_bf16 is not None:
                    v1_tr_acc = v1_tr_acc + torch.diagonal(
                        u.cum_cov_blocks_bf16.detach().to(dev).float(), dim1=-2, dim2=-1
                    ).mean()
                    v1_cnt += 1
                if u.fast_scar_rank > 0 and u.bp_f16 is not None and u.ap_f16 is not None:
                    bf = u.bp_f16.detach().to(dev).float()
                    af = u.ap_f16.detach().to(dev).float()
                    e_fast = ((bf.T @ bf) * (af @ af.T)).sum()
                    if u.layer.tau_base is not None:
                        tau_u = u.layer.tau_base.detach().to(dev).float().reshape(())
                    elif u.layer._frozen_packed is not None:
                        tau_u = u.layer._frozen_packed.resolved_scalar_tensors(dev)[0]
                    else:
                        tau_u = o1
                    denom_f = float(max(1, u.layer.out_features)) * (tau_u * tau_u).clamp(min=1e-8)
                    fast_e_acc = fast_e_acc + (e_fast / denom_f)
                    fast_cnt += 1
            inv_uvv = 1.0 / float(len(uvv_upds))
            gamma_scar_mean_t = gam_acc * inv_uvv
            row_act_cov_t = act_cov_acc * inv_uvv
            v1_null_trace_t = (v1_tr_acc / float(v1_cnt)) if v1_cnt > 0 else z0
            fast_scar_energy_t = (fast_e_acc / float(fast_cnt)) if fast_cnt > 0 else z0
        else:
            gamma_scar_mean_t = z0
            row_act_cov_t = z0
            v1_null_trace_t = z0
            fast_scar_energy_t = z0

        if all_e8_upds:
            tau_acc = torch.zeros((), dtype=torch.float32, device=dev)
            tau_cnt = 0
            for u in all_e8_upds:
                tau_u_t = self._resolve_e8_tau_only(u.layer, dev)
                if tau_u_t is not None:
                    tau_acc = tau_acc + tau_u_t
                    tau_cnt += 1
            tau_base_mean_t = (tau_acc / float(tau_cnt)) if tau_cnt > 0 else z0
        else:
            tau_base_mean_t = z0

        sp_acc = torch.zeros((), dtype=torch.float32, device=dev)
        sp_cnt = 0
        for mod in eng.modules():
            if isinstance(mod, HorizonCulledSymplecticGenerator):
                sp_t = getattr(mod, "_last_scar_sparsity_t", None)
                if isinstance(sp_t, torch.Tensor):
                    sp_acc = sp_acc + sp_t.detach().to(dev).float().reshape(())
                    sp_cnt += 1
        symp_sparsity_t = (sp_acc / float(sp_cnt)) if sp_cnt > 0 else z0

        uscar_res = step_tensors.get("uscar_res")
        if isinstance(uscar_res, torch.Tensor) and uscar_res.numel() > 0:
            uscar_max_res_t = uscar_res.detach().to(dev).float().amax()
        else:
            us_st = getattr(getattr(eng.bus, "uscar_store", None), "_last_uscar_stats_t", None)
            uscar_max_res_t = us_st[1].detach().to(dev).float() if isinstance(us_st, torch.Tensor) and us_st.numel() >= 2 else z0

        bank = getattr(eng, "mos_domain_bank", None)
        self._ring_mos_activity[slot].zero_()
        if bank is not None and getattr(bank, "enabled", False) and len(getattr(bank, "specialists", ())) > 0:
            act_t = getattr(bank, "_last_domain_activity_t", None)
            if isinstance(act_t, torch.Tensor) and act_t.numel() > 0:
                act_d = act_t.detach().to(dev).float().reshape(-1)
                mos_active_frac_t = act_d.mean()
                n_copy = min(int(self.cfg.max_mos_domains), int(act_d.numel()))
                if n_copy > 0:
                    self._ring_mos_activity[slot, :n_copy].copy_(act_d[:n_copy])
                self._mos_domain_names = tuple(str(n) for n in getattr(bank, "_last_domain_names", ()))[:n_copy]
            else:
                mos_active_frac_t = z0
        else:
            mos_active_frac_t = z0

        # --- Plane 3: Crystallizing Waves, Bus & High-Surprise vs Baseline Contrast ---
        self._ring_wave_sample[slot].zero_()
        if isinstance(surprise_t, torch.Tensor) and surprise_t.numel() > 0:
            sf = surprise_t.detach().to(dev).float()
            surprise_mean_t = sf.mean()
            s_flat = sf.reshape(-1)[:4096]
            n_sf = int(s_flat.numel())
            k_p90 = max(1, n_sf // 10)
            surprise_p90_t = torch.topk(s_flat, k=k_p90, dim=0).values[-1]
            s_row = sf[0, : int(self.cfg.wave_sample_len)] if sf.ndim >= 2 else sf[: int(self.cfg.wave_sample_len)]
            if s_row.numel() > 0:
                self._ring_wave_sample[slot, : int(s_row.numel())].copy_(s_row)

            # High-surprise (`>= s2_theta`) vs baseline (`< s2_theta`) learning contrast (`0` host syncs!)
            per_tok_cap = step_tensors.get("per_tok_cap")
            if isinstance(per_tok_cap, torch.Tensor) and sf.ndim == 2 and sf.shape[1] > 1 and per_tok_cap.shape == sf[:, 1:].shape:
                s_next = sf[:, 1:]
                eff_m = mask_tok_f if (mask_tok_f is not None and mask_tok_f.shape == s_next.shape) else torch.ones_like(s_next)
                hi_m = ((s_next >= s2_theta).float()) * eff_m
                lo_m = ((s_next < s2_theta).float()) * eff_m
                ptc_f = per_tok_cap.detach().to(dev).float()
                self._sidecar_surprise_contrast_t[0].copy_((ptc_f * hi_m).sum() / hi_m.sum().clamp(min=1.0))
                self._sidecar_surprise_contrast_t[1].copy_((ptc_f * lo_m).sum() / lo_m.sum().clamp(min=1.0))
                if hit_tok is not None and hit_tok.shape == s_next.shape:
                    self._sidecar_surprise_contrast_t[2].copy_((hit_tok * hi_m).sum() / hi_m.sum().clamp(min=1.0))
                    self._sidecar_surprise_contrast_t[3].copy_((hit_tok * lo_m).sum() / lo_m.sum().clamp(min=1.0))
                ds_in = step_tensors.get("ds")
                if isinstance(ds_in, torch.Tensor) and ds_in.shape == sf.shape:
                    ds_n = ds_in.detach().to(dev).float()[:, 1:]
                    self._sidecar_surprise_contrast_t[4].copy_((ds_n * hi_m).sum() / hi_m.sum().clamp(min=1.0))
                    self._sidecar_surprise_contrast_t[5].copy_((ds_n * lo_m).sum() / lo_m.sum().clamp(min=1.0))

            v_pred_in = step_tensors.get("v_pred")
            if isinstance(v_pred_in, torch.Tensor) and sf.ndim == 2 and sf.shape[1] > 1 and v_pred_in.shape[1] == sf.shape[1]:
                tgt_v = (1.0 - 2.0 * sf[:, 1:]).clamp(-1.0, 1.0)
                vp_f = v_pred_in[:, :-1].detach().to(dev).float()
                self._sidecar_s2_judge_vac_t[2].copy_((vp_f - tgt_v).square().mean())
        else:
            surprise_mean_t = z0
            surprise_p90_t = z0

        # `0x00` Vacuum Abstention Margin & World-vs-Bus Support
        eff_vk = float(eng.head.eff_vac_kappa()) if hasattr(eng.head, "eff_vac_kappa") else 0.0
        self._sidecar_s2_judge_vac_t[7].fill_(eff_vk)
        mwc_in = step_tensors.get("max_w_cos")
        if isinstance(mwc_in, torch.Tensor) and mwc_in.numel() > 0:
            mwc_f = torch.nan_to_num(mwc_in.detach().to(dev).float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1e6, 1e6)
            self._sidecar_s2_judge_vac_t[3].copy_((mwc_f - eff_vk).mean())
            self._sidecar_s2_judge_vac_t[4].copy_((mwc_f < eff_vk).float().mean())
        cw_in = step_tensors.get("cos_w_max")
        if isinstance(cw_in, torch.Tensor) and cw_in.numel() > 0:
            self._sidecar_s2_judge_vac_t[5].copy_(torch.nan_to_num(cw_in.detach().to(dev).float(), nan=0.0).clamp(-1e6, 1e6).mean())
        cb_in = step_tensors.get("cos_b_max")
        if isinstance(cb_in, torch.Tensor) and cb_in.numel() > 0:
            self._sidecar_s2_judge_vac_t[6].copy_(torch.nan_to_num(cb_in.detach().to(dev).float(), nan=0.0).clamp(-1e6, 1e6).mean())

        ds_t = step_tensors.get("ds")
        proper_time_rate_t = ds_t.detach().to(dev).float().mean() if isinstance(ds_t, torch.Tensor) and ds_t.numel() > 0 else z0

        wstats_t = getattr(eng.bus, "_last_wave_stats_t", None)
        if isinstance(wstats_t, torch.Tensor) and wstats_t.numel() >= 2:
            ws_d = wstats_t.detach().to(dev).float()
            kalman_beta_mean_t = ws_d[0]
            kalman_write_dens_t = ws_d[1]
        else:
            kalman_beta_mean_t = z0
            kalman_write_dens_t = z0

        st_bus0 = step_tensors.get("st_bus0")
        if st_bus0 is not None and hasattr(st_bus0, "unpack_w_fast"):
            wf_32 = st_bus0.unpack_w_fast(torch.float32).detach().to(dev)
            w_fast_fro_t = torch.sqrt(wf_32.flatten(1).square().sum(dim=-1).clamp(min=0.0)).mean()
            bval = getattr(st_bus0, "biorth_valid", None)
            biorth_fill_t = bval.detach().to(dev).float().mean() if isinstance(bval, torch.Tensor) and bval.numel() > 0 else z0
        else:
            w_fast_fro_t = z0
            biorth_fill_t = z0

        cur_bus = step_tensors.get("cur_bus")
        bus_ctx_norm_t = (
            torch.linalg.vector_norm(cur_bus.detach().to(dev).float(), dim=-1).mean()
            if isinstance(cur_bus, torch.Tensor) and cur_bus.numel() > 0
            else z0
        )
        hf_cur = step_tensors.get("hf_cur")
        h_form_err_t = (
            (torch.linalg.vector_norm(hf_cur.detach().to(dev).float(), dim=-1) - 1.0).abs().amax()
            if isinstance(hf_cur, torch.Tensor) and hf_cur.numel() > 0
            else z0
        )
        hw_cur = step_tensors.get("hw_cur")
        h_world_err_t = (
            (torch.linalg.vector_norm(hw_cur.detach().to(dev).float(), dim=-1) - 1.0).abs().amax()
            if isinstance(hw_cur, torch.Tensor) and hw_cur.numel() > 0
            else z0
        )

        tm = eng.bus.tier_mix.detach().to(dev).float().reshape(-1)
        tm0 = tm[0] if tm.numel() > 0 else z0
        tm1 = tm[1] if tm.numel() > 1 else z0
        tm2 = tm[2] if tm.numel() > 2 else z0
        tm3 = tm[3] if tm.numel() > 3 else z0

        # --- Plane 4 GPU & 3D ---
        head_temp_t = eng.head.temp_scale.detach().to(dev).float().reshape(())
        pf_loss_in = step_tensors.get("point_flow_loss")
        pf_cos_in = step_tensors.get("point_flow_vel_cos")
        if not isinstance(pf_loss_in, torch.Tensor):
            pf_pers = getattr(trainer, "_last_pf_metrics_t", None)
            if isinstance(pf_pers, torch.Tensor) and pf_pers.numel() >= 2:
                pf_loss_in = pf_pers[0]
                pf_cos_in = pf_pers[1]
        pf_loss_t = pf_loss_in.detach().to(dev).float().reshape(()) if isinstance(pf_loss_in, torch.Tensor) else z0
        pf_cos_t = pf_cos_in.detach().to(dev).float().reshape(()) if isinstance(pf_cos_in, torch.Tensor) else z0

        row_vec = torch.stack(
            (
                loss_total_t,
                bm[0],
                bm[1],
                bm[2],
                bm[3],
                bm[4],
                bm[5],
                bm[6],
                p1_loss_t,
                next_byte_acc_t,
                cap_sparsity_t,
                epistemic_margin_t,
                s2_delib_frac_t,
                g0_bypass_frac_t,
                f2_break_rate_t,
                scout_epistemic_gain_t,
                e8_flip_delta_t,
                e8_vac_t,
                e8_d8_t,
                e8_spinor_t,
                e8_h8_t,
                vernier_sat_t,
                vernier_rms_t,
                gamma_scar_mean_t,
                tau_base_mean_t,
                symp_sparsity_t,
                v1_null_trace_t,
                row_act_cov_t,
                uscar_max_res_t,
                mos_active_frac_t,
                surprise_mean_t,
                surprise_p90_t,
                proper_time_rate_t,
                kalman_beta_mean_t,
                kalman_write_dens_t,
                w_fast_fro_t,
                bus_ctx_norm_t,
                h_form_err_t,
                h_world_err_t,
                biorth_fill_t,
                tm0,
                tm1,
                tm2,
                tm3,
                fast_scar_energy_t,
                head_temp_t,
                pf_loss_t,
                pf_cos_t,
            )
        )
        self._ring_scalars[slot].copy_(row_vec)

        # --- Host Plane 4 Ring (0 GPU ops, 0 torch.tensor(cpu_scalar)) ---
        self._ring_steps[slot] = int(step_idx)
        self._ring_host_p4[slot, 0] = float(trainer.e8_lr)
        self._ring_host_p4[slot, 1] = float(trainer.pole_lr)
        self._ring_host_p4[slot, 2] = float(trainer.scalar_lr)
        self._ring_host_p4[slot, 3] = float(self._stage_id)
        if uvv_upds:
            self._ring_host_p4[slot, 4] = float(uvv_upds[0].vernier_bits)
            self._ring_host_p4[slot, 5] = float(uvv_upds[0].fast_scar_rank)
        else:
            self._ring_host_p4[slot, 4] = 4.0
            self._ring_host_p4[slot, 5] = 0.0
        self._ring_host_p4[slot, 6] = float(trainer.all_inclusive_physical_bpw())
        heal_bit = 1 if (int(trainer.heal_every) > 0 and (int(step_idx) % int(trainer.heal_every)) == 0) else 0
        flush_bit = 2 if self._pending_flush_event else 0
        self._ring_host_p4[slot, 7] = float(heal_bit | flush_bit)
        self._pending_flush_event = False

        self._write_pos += 1
        self._total_recorded += 1
        return True

    def serialize_sidecar_dict(self) -> Dict[str, Any]:
        """Coalesced host boundary (`serialize_*` prefix, <= 2 D2H copies, cached across unchanged steps)."""
        if self._sidecar_surprise_contrast_t is None:
            return {}
        cache_key = (int(self._sidecar_step), int(self._total_recorded))
        if self._sidecar_host_cache is not None and self._sidecar_host_cache[:2] == cache_key:
            return self._sidecar_host_cache[2]

        assert self._sidecar_s2_judge_vac_t is not None
        assert self._sidecar_mos_detail_t is not None
        assert self._sidecar_mos_margin_t is not None
        assert self._sidecar_bus_compass_t is not None
        assert self._sidecar_f2_hist_t is not None
        assert self._sidecar_layer_stats_t is not None
        assert self._sidecar_shell_mig_4x4_t is not None
        assert self._sidecar_vernier_hist8_t is not None

        n_m = len(self._mos_domain_names)
        n_l = int(self._sidecar_num_layers)
        # Single coalesced float32 D2H copy + single coalesced int64 D2H copy (preserves < 2.0 ms SLA on MPS/CUDA!)
        f32_parts = [
            self._sidecar_surprise_contrast_t.reshape(-1),  # 6
            self._sidecar_s2_judge_vac_t.reshape(-1),       # 8
            self._sidecar_bus_compass_t.reshape(-1),        # 8
            self._sidecar_f2_hist_t.reshape(-1),            # 6
            self._sidecar_mos_margin_t.reshape(1),          # 1  (offset 28)
        ]
        if n_m > 0:
            f32_parts.append(self._sidecar_mos_detail_t[:n_m].reshape(-1))  # 4 * n_m
        if n_l > 0:
            f32_parts.append(self._sidecar_layer_stats_t[:n_l].reshape(-1))  # 8 * n_l
        f32_host = torch.cat(f32_parts, dim=0).detach().cpu().tolist()

        i64_host = torch.cat(
            (self._sidecar_shell_mig_4x4_t.reshape(-1), self._sidecar_vernier_hist8_t.reshape(-1)),
            dim=0,
        ).detach().cpu().tolist()

        sc_c = f32_host[0:6]
        sjv = f32_host[6:14]
        bc = f32_host[14:22]
        f2h = f32_host[22:28]
        mos_m = float(f32_host[28])
        off = 29
        mos_flat = f32_host[off : off + 4 * n_m]
        off += 4 * n_m
        lst_flat = f32_host[off : off + 8 * n_l]

        mig4 = [i64_host[r * 4 : (r + 1) * 4] for r in range(4)]
        vh8 = i64_host[16:24]

        out_d: Dict[str, Any] = {
            "sidecar_step": int(self._sidecar_step),
            "surprise_contrast": {
                "loss_cap_hi": round(float(sc_c[0]), 5),
                "loss_cap_lo": round(float(sc_c[1]), 5),
                "acc_hi": round(float(sc_c[2]), 5),
                "acc_lo": round(float(sc_c[3]), 5),
                "proper_ds_hi": round(float(sc_c[4]), 5),
                "proper_ds_lo": round(float(sc_c[5]), 5),
            },
            "s2_judge_vacuum": {
                "s2_by_shock_frac": round(float(sjv[0]), 5),
                "s2_by_margin_only_frac": round(float(sjv[1]), 5),
                "judge_mse": round(float(sjv[2]), 5),
                "vac_margin_mean": round(float(sjv[3]), 5),
                "near_vac_frac": round(float(sjv[4]), 5),
                "cos_w_max_mean": round(float(sjv[5]), 5),
                "cos_b_max_mean": round(float(sjv[6]), 5),
                "eff_vac_kappa": round(float(sjv[7]), 5),
            },
            "bus_compass": {
                "norm_d_local": round(float(bc[0]), 5),
                "norm_d_origin": round(float(bc[1]), 5),
                "norm_d_goal": round(float(bc[2]), 5),
                "cos_local_origin": round(float(bc[3]), 5),
                "golden_stripped_ratio": round(float(bc[4]), 5),
                "behrens_scharf_clean_ratio": round(float(bc[5]), 5),
                "biorth_sal_mean": round(float(bc[6]), 5),
                "biorth_sal_max": round(float(bc[7]), 5),
            },
            "f2_pulse_len_hist6": [round(float(x), 5) for x in f2h],
            "cumulative_shell_mig_4x4": mig4,
            "vernier_pressure_hist8": vh8,
            "mos_top1_top2_margin": round(mos_m, 5),
            "mos_continuous_detail": [
                {
                    "name": self._mos_domain_names[i],
                    "active_frac": round(float(mos_flat[i * 4 + 0]), 4),
                    "mean_gate": round(float(mos_flat[i * 4 + 1]), 4),
                    "mean_cos": round(float(mos_flat[i * 4 + 2]), 4),
                    "std_gate": round(float(mos_flat[i * 4 + 3]), 4),
                }
                for i in range(n_m)
            ],
            "per_layer_crystal_v1": [
                {
                    "name": self._sidecar_layer_names[i] if i < len(self._sidecar_layer_names) else f"layer_{i}",
                    "vac_frac": round(float(lst_flat[i * 8 + 0]), 4),
                    "d8_frac": round(float(lst_flat[i * 8 + 1]), 4),
                    "sp_frac": round(float(lst_flat[i * 8 + 2]), 4),
                    "h8_frac": round(float(lst_flat[i * 8 + 3]), 4),
                    "cum_flips": int(round(float(lst_flat[i * 8 + 4]))),
                    "vernier_rms": round(float(lst_flat[i * 8 + 5]), 5),
                    "vernier_near_wall": round(float(lst_flat[i * 8 + 6]), 4),
                    "v1_shield_ratio": round(float(lst_flat[i * 8 + 7]), 4),
                }
                for i in range(n_l)
            ],
        }
        self._sidecar_host_cache = (cache_key[0], cache_key[1], out_d)
        return out_d

    def _slice_chronological(self, lo_total: int, hi_total: int) -> Dict[str, Any]:
        c = int(self.cfg.ring_capacity)
        count = max(0, int(hi_total) - int(lo_total))
        if count == 0 or self._ring_scalars is None:
            return {
                "count": 0,
                "steps": [],
                "scalars_gpu": np.zeros((0, len(GPU_SCALAR_NAMES)), dtype=np.float32),
                "scalars_host": np.zeros((0, len(HOST_P4_NAMES)), dtype=np.float32),
                "e8_hist": np.zeros((0, 4), dtype=np.float32),
                "wave_sample": np.zeros((0, int(self.cfg.wave_sample_len)), dtype=np.float32),
                "mos_activity": np.zeros((0, int(self.cfg.max_mos_domains)), dtype=np.float32),
            }

        assert self._ring_packed is not None
        assert self._ring_e8_hist is not None
        assert self._ring_wave_sample is not None
        assert self._ring_mos_activity is not None

        s = int(lo_total) % c
        e = int(hi_total) % c

        def _order_host(arr: np.ndarray) -> np.ndarray:
            if s < e:
                return np.array(arr[s:e], copy=True)
            if e == 0:
                return np.array(arr[s:], copy=True)
            return np.concatenate((arr[s:], arr[:e]), axis=0)

        w_sc = int(self._ring_scalars.shape[1])
        w_e8 = int(self._ring_e8_hist.shape[1])
        w_wv = int(self._ring_wave_sample.shape[1])
        full_np = self._ring_packed.detach().cpu().numpy()
        packed_np = _order_host(full_np)
        sc_np = np.ascontiguousarray(packed_np[:, :w_sc])
        e8_np = np.ascontiguousarray(packed_np[:, w_sc : w_sc + w_e8])
        wv_np = np.ascontiguousarray(packed_np[:, w_sc + w_e8 : w_sc + w_e8 + w_wv])
        ms_np = np.ascontiguousarray(packed_np[:, w_sc + w_e8 + w_wv :])

        return {
            "count": count,
            "steps": _order_host(self._ring_steps).tolist(),
            "scalars_gpu": sc_np,
            "scalars_host": _order_host(self._ring_host_p4),
            "e8_hist": e8_np,
            "wave_sample": wv_np,
            "mos_activity": ms_np,
        }

    def _format_payload(self, sl: Dict[str, Any], dropped: int) -> Dict[str, Any]:
        cnt = int(sl["count"])
        sc_g = sl["scalars_gpu"]
        sc_h = sl["scalars_host"]
        e8_h = sl["e8_hist"]
        wv = sl["wave_sample"]
        ms = sl["mos_activity"]

        gpu_series: Dict[str, List[float]] = {
            name: sc_g[:, idx].tolist() for idx, name in enumerate(GPU_SCALAR_NAMES)
        }
        host_series: Dict[str, List[float]] = {
            name: sc_h[:, idx].tolist() for idx, name in enumerate(HOST_P4_NAMES)
        }

        sidecar_dict = self.serialize_sidecar_dict()
        latest: Dict[str, Any] = {}
        if cnt > 0:
            last_g = {name: float(sc_g[-1, idx]) for idx, name in enumerate(GPU_SCALAR_NAMES)}
            last_h = {name: float(sc_h[-1, idx]) for idx, name in enumerate(HOST_P4_NAMES)}
            eff_step = int(sidecar_dict.get("sidecar_step", -1))
            ring_step = int(sl["steps"][-1])
            latest = {
                "step": max(ring_step, eff_step),
                "ring_step": ring_step,
                "model_reflex": {k: last_g[k] for k in GPU_SCALAR_NAMES[:16]},
                "crystals_scars": {
                    **{k: last_g[k] for k in GPU_SCALAR_NAMES[16:30]},
                    "e8_hist": e8_h[-1].tolist(),
                    "mos_activity": ms[-1, : max(0, len(self._mos_domain_names))].tolist(),
                },
                "waves_bus": {
                    **{k: last_g[k] for k in GPU_SCALAR_NAMES[30:44]},
                    "wave_sample": wv[-1].tolist(),
                },
                "annealing": {
                    **{k: last_g[k] for k in GPU_SCALAR_NAMES[44:48]},
                    **last_h,
                },
                "learning_dynamics": sidecar_dict,
            }
        elif sidecar_dict:
            latest = {
                "step": int(sidecar_dict.get("sidecar_step", 0)),
                "ring_step": -1,
                "learning_dynamics": sidecar_dict,
            }

        return {
            "mode": self.cfg.mode,
            "stride": int(self.cfg.stride),
            "ring_capacity": int(self.cfg.ring_capacity),
            "count": cnt,
            "dropped_overflow": int(dropped),
            "total_recorded": int(self._total_recorded),
            "steps": sl["steps"],
            "planes": {
                "model_reflex": {k: gpu_series[k] for k in GPU_SCALAR_NAMES[:16]},
                "crystals_scars": {
                    **{k: gpu_series[k] for k in GPU_SCALAR_NAMES[16:30]},
                    "e8_hist": e8_h.tolist(),
                    "mos_activity": ms.tolist(),
                },
                "waves_bus": {
                    **{k: gpu_series[k] for k in GPU_SCALAR_NAMES[30:44]},
                    "wave_sample": wv.tolist(),
                },
                "annealing": {
                    **{k: gpu_series[k] for k in GPU_SCALAR_NAMES[44:48]},
                    **host_series,
                },
            },
            "latest": latest,
            "mos_domain_names": list(self._mos_domain_names),
        }

    @torch.no_grad()
    def flush_to_host(self) -> Dict[str, Any]:
        """Materializes newly recorded steps chronologically in one coalesced D2H copy per ring."""
        c = int(self.cfg.ring_capacity)
        oldest_live = max(0, self._total_recorded - c)
        lo = max(self._last_flushed_total, oldest_live)
        dropped = max(0, oldest_live - self._last_flushed_total)
        hi = self._total_recorded
        sl = self._slice_chronological(lo, hi)
        self._last_flushed_total = hi
        return self._format_payload(sl, dropped=dropped)

    @torch.no_grad()
    def snapshot_dict(self, last_n: Optional[int] = None) -> Dict[str, Any]:
        """Non-destructive chronological snapshot of up to `last_n` most recent recorded steps."""
        c = int(self.cfg.ring_capacity)
        n_want = c if last_n is None else min(c, max(0, int(last_n)))
        hi = self._total_recorded
        lo = max(0, hi - n_want)
        sl = self._slice_chronological(lo, hi)
        return self._format_payload(sl, dropped=0)


__all__ = [
    "GPU_SCALAR_NAMES",
    "HOST_P4_NAMES",
    "MAX_TRACKED_LAYERS",
    "STAGE_TO_ID",
    "TelemetryCollector",
    "TelemetryConfig",
    "TelemetryMode",
]

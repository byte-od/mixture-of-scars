"""Post-Transformer Pure 3D Geometry Foundation for `ScarField` (`PointScarFlow` / `ScarFieldPointFlow3D`).

Provides deterministic, zero-Gaussian, zero-autograd (`@torch.no_grad()`), zero-sync (`0` `.item()` / `.cpu()`)
3D manifold synthesis directly coupled to `ScarFieldEngine` (`S_world` / `GoldenSlice P_perp_lang`):
  1. `build_canonical_fibonacci_sphere`: Deterministic golden-angle `S^2` initialization (`X_0 in R^{N x 3}`).
  2. `build_sinusoidal_time_embed_64`: Deterministic log-spaced sinusoidal flow-time features (`R^64`).
  3. `build_point_stem_features_64`: Deterministic 64-channel sinusoidal/harmonic 3D point stem features.
  4. `ScarFieldPointFlowConfig`, `_LazyDevicePointFlowMetrics`, and `ScarFieldPointFlow3D`:
     - All linear maps via `1.000 bpw` Gosset `E8SphericalLinear` + rational `C^1` ternary scars (`0` `nn.Linear`, `0` `STE`).
     - `K_geo`-step reversible symplectic Cayley–Woodbury geodesic point flow (`HorizonCulledSymplecticGenerator`,
       `cayley_woodbury_step`, `_invert_and_cayley_adjoint_halfstep`) conditioned on invariant `(h_pt0, z_ctx_rep, tau_k)`
       for exact 1-pass algebraic reversal.
     - `Tsallis-1.5` spherical cap resonance (`Entmax-1.5`, zero-Softmax) between `N=1024` points and `M=16` poles
       with exact closed-form `@torch.no_grad()` pullback Jacobian.
     - Closed-form `@torch.no_grad()` `learn_step_no_grad` with bounded-workspace (`<= 4 MB`) Chamfer-OT pairing
       and `UnifiedVoronoiVernierE8Updater` + `SphericalPoleGeodesicUpdater`.
     - Zero-pickle `CRC32` `.sfield.scar` mmap persistence and `.scar` (`ScarCodecE8`) export.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from scar_codec.binary_format import (
    ScarFieldMmapContainer,
    save_scar_file,
    save_scarfield_v7_container,
)
from scar_codec.nd_e8 import ScarCodecE8
from scar_field.byte_shock_simplex import tsallis15_spherical_cap_probs
from scar_field.cayley_geodesic import (
    HorizonCulledSymplecticGenerator,
    _invert_and_cayley_adjoint_halfstep,
    _safe_add_fmax,
    _sanitize_f32,
    _unit_rows_bwd_2e,
    _unit_rows_with_2e_cache,
    cayley_woodbury_step,
)
from scar_field.e8_lattice import (
    E8SphericalLinear,
    PackedE8TernaryMatrix,
    _pow2_row_scales_2e,
    _scale_by_pow2_2step,
    _scale_by_pow2_3step,
    _scale_global_2e,
    fwht64_rademacher,
    project_rows_to_unit_sphere,
    unpack_ternary_2bit,
)
import scar_field.e8_lattice as _e8_lat
from scar_field.harmonic_native_learning import (
    SphericalPoleGeodesicUpdater,
    UnifiedVoronoiVernierE8Updater,
    apply_harmonic_zero_gaussian_init_,
)


@torch.no_grad()
def build_canonical_fibonacci_sphere(
    num_points: int = 1024,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Deterministic golden-angle Fibonacci sphere `X_0 [num_points, 3]` on `S^2` (`0` Gaussians)."""
    n_pts = int(num_points)
    dev = torch.device(device)
    if n_pts <= 0:
        return torch.zeros((0, 3), dtype=torch.float32, device=dev)

    idx = torch.arange(n_pts, dtype=torch.float32, device=dev)
    phi = math.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - (2.0 * (idx + 0.5)) / float(n_pts)
    rad = torch.sqrt(torch.clamp(1.0 - y * y, min=0.0))
    theta = idx * phi
    x = rad * torch.cos(theta)
    z = rad * torch.sin(theta)
    return torch.stack([x, y, z], dim=-1).contiguous()


@torch.no_grad()
def build_sinusoidal_time_embed_64(tau: torch.Tensor) -> torch.Tensor:
    """Deterministic log-spaced 64-dim sinusoidal time embedding (`tau`: `[B]` -> `[B, 64]`)."""
    dev = tau.device
    k = torch.arange(32, dtype=torch.float32, device=dev)
    freq = torch.exp(-math.log(1000.0) * (k / 31.0)) * 32.0
    tau_safe = _sanitize_f32(tau).clamp(-1.0e6, 1.0e6)
    ang = tau_safe.unsqueeze(-1) * freq.unsqueeze(0)
    return _sanitize_f32(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1))


@torch.no_grad()
def build_point_stem_features_64(
    x_tau: torch.Tensor,
    x_0: torch.Tensor,
    tau: torch.Tensor,
) -> torch.Tensor:
    """Deterministic 64-channel sinusoidal/harmonic 3D point stem features (`[B, N, 4] -> [B, N, 64]`)."""
    if x_tau.ndim != 3 or x_tau.shape[-1] != 4:
        raise ValueError(f"Expected x_tau shape [B, N, 4], got {tuple(x_tau.shape)}")
    bsz, n_pts, _ = x_tau.shape
    xf = _sanitize_f32(x_tau)
    if x_0.ndim == 2:
        x0 = _sanitize_f32(x_0).unsqueeze(0).expand(bsz, n_pts, 3)
    elif x_0.ndim == 3:
        x0 = _sanitize_f32(x_0).expand(bsz, n_pts, 3)
    else:
        raise ValueError(f"Expected x_0 shape [N, 3] or [B, N, 3], got {tuple(x_0.shape)}")

    pos = xf[..., :3]
    disp = pos - x0
    # 2^E-scaled Euclidean radius avoids overflow on extreme inputs (1e20, +-FLT_MAX)
    amax_p = pos.abs().amax(dim=-1, keepdim=True)
    sp1, sp2, iz_p = _pow2_row_scales_2e(amax_p)
    pos_s = (pos * sp1) * sp2
    rad_s = torch.sqrt(torch.clamp(pos_s.square().sum(dim=-1, keepdim=True), min=1e-24))
    fmax_f = float(torch.finfo(torch.float32).max)
    rad = torch.where(iz_p, pos.new_full(rad_s.shape, 1e-6), (rad_s / sp1) / sp2).clamp(min=1e-6, max=fmax_f)

    t_col = _sanitize_f32(tau).clamp(-1.0e6, 1.0e6).view(bsz, 1, 1).expand(bsz, n_pts, 1)
    one_minus_t = 1.0 - t_col

    feats: List[torch.Tensor] = [xf, x0, disp, rad, t_col, one_minus_t]  # 13 channels

    pos_trig = pos.clamp(-1.0e6, 1.0e6)
    x0_trig = x0.clamp(-1.0e6, 1.0e6)
    for f_idx in range(4):
        omega = math.pi * float(1 << f_idx)
        for ax in range(3):
            c = pos_trig[..., ax : ax + 1] * omega
            feats.append(torch.sin(c))
            feats.append(torch.cos(c))  # +24 channels

    for f_idx in range(4):
        omega = math.pi * float(1 << f_idx)
        for ax in range(3):
            c0 = x0_trig[..., ax : ax + 1] * omega
            feats.append(torch.sin(c0))
            feats.append(torch.cos(c0))  # +24 channels

    xy = x0[..., 0:1] * x0[..., 1:2]
    yz = x0[..., 1:2] * x0[..., 2:3]
    zx = x0[..., 2:3] * x0[..., 0:1]
    feats.extend([xy, yz, zx])  # +3 channels (total = 64)

    out = _sanitize_f32(torch.cat(feats, dim=-1))
    if out.shape[-1] != 64:
        raise ValueError(f"Expected 64 stem features, got {out.shape[-1]}")
    return out


@dataclass
class ScarFieldPointFlowConfig:
    """Configuration for sovereign post-Transformer `ScarFieldPointFlow3D`."""

    d_world: int = 64
    num_points: int = 1024
    num_poles: int = 16
    d_point: int = 64
    flow_steps: int = 4
    geo_steps: int = 2
    base_rank: int = 4
    num_scars: int = 16
    scar_rank: int = 8
    init_cap_temp: float = 6.0
    vernier_bits: int = 4
    fast_scar_rank: int = 0

    def __post_init__(self) -> None:
        if int(self.d_world) <= 0:
            raise ValueError(f"d_world must be > 0, got {self.d_world}")
        if int(self.num_points) <= 0:
            raise ValueError(f"num_points must be > 0, got {self.num_points}")
        if int(self.num_poles) <= 0:
            raise ValueError(f"num_poles must be > 0, got {self.num_poles}")
        if int(self.d_point) < 64 or int(self.d_point) % 64 != 0:
            raise ValueError(f"d_point must be >= 64 and divisible by 64, got {self.d_point}")
        if int(self.flow_steps) <= 0:
            raise ValueError(f"flow_steps must be > 0, got {self.flow_steps}")
        if int(self.geo_steps) <= 0:
            raise ValueError(f"geo_steps must be > 0, got {self.geo_steps}")
        if int(self.scar_rank) != 0 and int(self.scar_rank) % 4 != 0:
            raise ValueError(f"scar_rank must be 0 or divisible by 4, got {self.scar_rank}")
        if int(self.vernier_bits) not in (4, 8):
            raise ValueError(f"vernier_bits must be 4 or 8, got {self.vernier_bits}")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ScarFieldPointFlowConfig":
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in valid})

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class _LazyDevicePointFlowMetrics(Mapping):
    """Zero-Sync device-backed metrics for `ScarFieldPointFlow3D`; coalesces into 1 `.cpu().tolist()` on host read."""

    _KEYS = ("loss_ot", "vel_cos", "point_rms", "cap_sparsity")

    def __init__(self, metrics_t: torch.Tensor) -> None:
        self.metrics_t = metrics_t.detach().float().reshape(4)
        self._host_cache: Optional[Dict[str, float]] = None

    def flush_host(self) -> Dict[str, float]:
        if self._host_cache is None:
            vals = self.metrics_t.cpu().tolist()
            self._host_cache = {
                "loss_ot": round(float(vals[0]), 6),
                "vel_cos": round(float(vals[1]), 6),
                "point_rms": round(float(vals[2]), 6),
                "cap_sparsity": round(float(vals[3]), 6),
            }
        return dict(self._host_cache)

    def __getitem__(self, key: str) -> float:
        return self.flush_host()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.flush_host())

    def __len__(self) -> int:
        return 4

    def __repr__(self) -> str:
        return repr(self.flush_host())


class ScarFieldPointFlow3D(nn.Module):
    """Sovereign Post-Transformer, Post-Backprop (`@torch.no_grad()`) 3D Point-Cloud Optimal-Transport Flow.

    Architecture (`0` `nn.Linear`, `0` `Softmax`, `0` `LayerNorm`/`RMSNorm`, `0` Gaussians, `0` `.item()` in hot path):
      - Conditioning: `[project_rows_to_unit_sphere(z_world), sin_time_embed_64(tau)]` -> `cond_pole_e8` & `cond_ctx_e8`.
      - Point dynamics: `build_point_stem_features_64` -> `K_geo` reversible Cayley–Woodbury geodesic steps
        via `HorizonCulledSymplecticGenerator` conditioned on invariant `(h_pt0, z_ctx_rep, tau_k)`.
      - Resonance: `Tsallis-1.5` spherical cap (`Entmax-1.5`) between `N` points and `M` structural poles.
      - Velocity head: `vel_head_e8` (`1.000 bpw` `E8` + `2-bit` ternary scars) emitting `[vx, vy, vz, vsal]`.
    """

    def __init__(self, cfg: Optional[ScarFieldPointFlowConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else ScarFieldPointFlowConfig()
        c = self.cfg
        self.d_cond_pad = ((int(c.d_world) + 64 + 63) // 64) * 64

        # R3: Exact M * 2 * d_point output channels (zero dead rows); pole 3D centroids derive via vel_head_e8
        self.cond_pole_e8 = E8SphericalLinear(
            in_features=self.d_cond_pad,
            out_features=int(c.num_poles) * 2 * int(c.d_point),
            scar_rank=int(c.scar_rank),
            init_tau=0.40,
        )
        self.cond_ctx_e8 = E8SphericalLinear(
            in_features=self.d_cond_pad,
            out_features=int(c.d_point),
            scar_rank=(4 if int(c.scar_rank) >= 4 else 0),
            init_tau=0.40,
        )
        self.geo_gen = HorizonCulledSymplecticGenerator(
            cond_dim=int(c.d_point),
            target_dim=int(c.d_point),
            bus_dim=int(c.d_point),
            base_rank=int(c.base_rank),
            num_scars=int(c.num_scars),
        )
        self.vel_head_e8 = E8SphericalLinear(
            in_features=2 * int(c.d_point),
            out_features=4,
            scar_rank=(4 if int(c.scar_rank) >= 4 else 0),
            init_tau=0.35,
        )
        self.cap_temp = nn.Parameter(
            torch.tensor(float(c.init_cap_temp), dtype=torch.float32),
            requires_grad=False,
        )
        self.register_buffer(
            "x0_s2",
            build_canonical_fibonacci_sphere(int(c.num_points), device="cpu"),
            persistent=False,
        )
        self.step_count: int = 0
        self._e8_upds: Optional[Dict[str, UnifiedVoronoiVernierE8Updater]] = None
        self._pole_upds: Optional[Dict[str, SphericalPoleGeodesicUpdater]] = None

        if not _e8_lat._SKIP_E8_INIT_ALLOC:
            apply_harmonic_zero_gaussian_init_(self)
        for p in self.parameters():
            p.requires_grad_(False)

    def _named_e8_layers(self) -> Dict[str, E8SphericalLinear]:
        return {
            "cond_pole_e8": self.cond_pole_e8,
            "cond_ctx_e8": self.cond_ctx_e8,
            "geo_gen.base_e8": self.geo_gen.base_e8,
            "vel_head_e8": self.vel_head_e8,
        }

    def _ensure_updaters(
        self,
        vernier_bits: Optional[int] = None,
        fast_scar_rank: Optional[int] = None,
    ) -> None:
        v_bits = int(self.cfg.vernier_bits if vernier_bits is None else vernier_bits)
        f_rank = int(self.cfg.fast_scar_rank if fast_scar_rank is None else fast_scar_rank)
        if self._e8_upds is None:
            self._e8_upds = {}
        for name, layer in self._named_e8_layers().items():
            # R4: Always resolve live updater if wrapped/replaced by ScarFieldHarmonicNativeTrainer
            existing_ref = getattr(layer, "_fast_plasticity_updater_ref", None)
            existing_upd = existing_ref() if callable(existing_ref) else existing_ref
            if isinstance(existing_upd, UnifiedVoronoiVernierE8Updater) and existing_upd.layer is layer:
                self._e8_upds[name] = existing_upd
            elif name not in self._e8_upds or self._e8_upds[name].layer is not layer:
                self._e8_upds[name] = UnifiedVoronoiVernierE8Updater(
                    layer,
                    vernier_bits=v_bits,
                    fast_scar_rank=f_rank,
                    ema_alpha=0.08,
                    ridge=0.015,
                    tile_rows=64,
                    batch_tiles=4,
                    forward_mode="subvoronoi_vernier",
                    flush_mode="hard_zero",
                )
        if self._pole_upds is None:
            self._pole_upds = {}
        for pname, pparam, partner in (
            ("scar_poles", self.geo_gen.scar_poles, None),
            ("scar_u", self.geo_gen.scar_u, None),
            ("scar_v", self.geo_gen.scar_v, self.geo_gen.scar_u),
        ):
            p_ref = getattr(pparam, "_geodesic_pole_updater_ref", None)
            p_upd = p_ref() if callable(p_ref) else p_ref
            if isinstance(p_upd, SphericalPoleGeodesicUpdater) and p_upd.pole_param is pparam:
                self._pole_upds[pname] = p_upd
            elif pname not in self._pole_upds or self._pole_upds[pname].pole_param is not pparam:
                self._pole_upds[pname] = SphericalPoleGeodesicUpdater(
                    pparam, ortho_partner=partner, orthogonalize_ns=True
                )

    @torch.no_grad()
    def enable_subvoronoi_plasticity_(
        self,
        vernier_bits: Optional[int] = None,
        fast_scar_rank: Optional[int] = None,
    ) -> int:
        """Re-opens live Sub-Voronoi Vernier + fast-scar plasticity on all 3D `E8` operators (`0` host syncs)."""
        v_bits = int(self.cfg.vernier_bits if vernier_bits is None else vernier_bits)
        f_rank = int(self.cfg.fast_scar_rank if fast_scar_rank is None else fast_scar_rank)
        self._ensure_updaters(vernier_bits=v_bits, fast_scar_rank=f_rank)
        assert self._e8_upds is not None
        cnt = 0
        for upd in self._e8_upds.values():
            if upd.vernier_bits != v_bits or upd.fast_scar_rank != f_rank:
                upd.set_plasticity_gear_(vernier_bits=v_bits, fast_scar_rank=f_rank)
            upd.set_t1_ablation_mode_(forward_mode="subvoronoi_vernier")
            cnt += 1
        return cnt

    @torch.no_grad()
    def flush_vernier_to_crystal_(self, decay_alpha: float = 1.0) -> None:
        """Flushes live Vernier and fast-scar plasticity into `E8` crystal + `2-bit` ternary scars."""
        alpha = min(1.0, max(0.0, float(decay_alpha)))
        if self._e8_upds is not None:
            for upd in self._e8_upds.values():
                upd.flush_vernier_to_crystal_(decay_alpha=alpha)
                if alpha >= 1.0 - 1e-6 and (upd.fast_scar_rank > 0 or upd.vernier_bits != 4):
                    upd.set_plasticity_gear_(vernier_bits=4, fast_scar_rank=0)

    @torch.no_grad()
    def anneal_to_crystal_only_(self, decay_alpha: float = 1.0) -> int:
        """Flushes Vernier + fast scars into `E8` crystal + `2-bit` scars and switches to `crystal_only`."""
        self._ensure_updaters()
        assert self._e8_upds is not None
        self.flush_vernier_to_crystal_(decay_alpha=decay_alpha)
        cnt = 0
        for upd in self._e8_upds.values():
            upd.set_t1_ablation_mode_(forward_mode="crystal_only")
            cnt += 1
        return cnt

    @torch.no_grad()
    def forward_velocity(
        self,
        x_tau: torch.Tensor,
        z_world: torch.Tensor,
        tau: torch.Tensor,
        return_cache: bool = False,
        return_part_poles: bool = False,
    ) -> Union[
        torch.Tensor,
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, tuple],
        Tuple[torch.Tensor, torch.Tensor, tuple],
    ]:
        """Computes `[B, N, 4]` OT velocity `v(x_tau, z_world, tau)` (`0` host syncs, `0` Softmax, `0` autograd)."""
        assert not torch.is_grad_enabled(), "ScarFieldPointFlow3D must run strictly under torch.no_grad()!"
        if x_tau.ndim != 3 or x_tau.shape[-1] != 4:
            raise ValueError(f"Expected x_tau [B, N, 4], got {tuple(x_tau.shape)}")
        bsz, n_pts, _ = x_tau.shape
        dev = x_tau.device
        m_poles = int(self.cfg.num_poles)
        d_pt = int(self.cfg.d_point)
        d_w = int(self.cfg.d_world)

        zw_in = _sanitize_f32(z_world).to(dev)
        if zw_in.ndim == 1:
            zw_in = zw_in.unsqueeze(0)
        if zw_in.shape[0] == 1 and bsz > 1:
            zw_in = zw_in.expand(bsz, d_w)
        if zw_in.shape != (bsz, d_w):
            raise ValueError(f"Expected z_world shape [{bsz}, {d_w}], got {tuple(zw_in.shape)}")

        tau_in = _sanitize_f32(tau).to(dev)
        if tau_in.ndim == 0:
            tau_in = tau_in.reshape(1).expand(bsz)
        elif tau_in.ndim == 1 and tau_in.shape[0] == 1 and bsz > 1:
            tau_in = tau_in.expand(bsz)
        elif tau_in.shape != (bsz,):
            tau_in = tau_in.reshape(bsz)

        z_w = project_rows_to_unit_sphere(zw_in)
        t_emb = build_sinusoidal_time_embed_64(tau_in)
        cond_raw = torch.cat((z_w, t_emb), dim=-1)
        if self.d_cond_pad > cond_raw.shape[-1]:
            pad_c = cond_raw.new_zeros((bsz, self.d_cond_pad - cond_raw.shape[-1]))
            cond_raw = torch.cat((cond_raw, pad_c), dim=-1)

        if return_cache:
            cond_u, _ = _unit_rows_with_2e_cache(cond_raw)
            pole_out, pole_xr, pole_xa, pole_ys = self.cond_pole_e8.forward_cached_for_analytic_bwd(cond_u)
            z_ctx_raw, ctx_xr, ctx_xa, ctx_ys = self.cond_ctx_e8.forward_cached_for_analytic_bwd(cond_u)
            pole_reshaped = _sanitize_f32(pole_out).reshape(bsz, m_poles, 2, d_pt)
            part_keys, keys_nrm = _unit_rows_with_2e_cache(pole_reshaped[:, :, 0, :])
            part_vals, vals_nrm = _unit_rows_with_2e_cache(pole_reshaped[:, :, 1, :])
            z_ctx_pt, z_ctx_nrm = _unit_rows_with_2e_cache(_sanitize_f32(z_ctx_raw))
        else:
            cond_u = project_rows_to_unit_sphere(cond_raw)
            pole_out = self.cond_pole_e8(cond_u)
            z_ctx_raw = self.cond_ctx_e8(cond_u)
            pole_reshaped = _sanitize_f32(pole_out).reshape(bsz, m_poles, 2, d_pt)
            part_keys = project_rows_to_unit_sphere(pole_reshaped[:, :, 0, :])
            part_vals = project_rows_to_unit_sphere(pole_reshaped[:, :, 1, :])
            z_ctx_pt = project_rows_to_unit_sphere(_sanitize_f32(z_ctx_raw))

        x0_ref = (
            self.x0_s2.to(device=dev, dtype=torch.float32)
            if int(self.x0_s2.shape[0]) == n_pts
            else build_canonical_fibonacci_sphere(n_pts, device=dev)
        )
        stem64 = build_point_stem_features_64(x_tau, x0_ref, tau_in)
        if d_pt > 64:
            stem_full = torch.cat((stem64, stem64.new_zeros((bsz, n_pts, d_pt - 64))), dim=-1)
        else:
            stem_full = stem64

        h_pt0 = project_rows_to_unit_sphere(stem_full).reshape(bsz * n_pts, d_pt)
        z_ctx_rep = z_ctx_pt.unsqueeze(1).expand(bsz, n_pts, d_pt).reshape(bsz * n_pts, d_pt)

        # R1: Non-autonomous invariant `(h_pt0, z_ctx_rep, tau_k)` makes K_geo Cayley reversal algebraically exact in 1 pass
        h_pt = h_pt0
        k_geo = max(1, int(self.cfg.geo_steps))
        dt_geo = 1.0 / float(k_geo)
        for k_step in range(k_geo):
            tau_k = float(k_step) * dt_geo
            u_k, v_k = self.geo_gen(h_pt0, z_ctx_rep, tau_k)
            h_pt = cayley_woodbury_step(h_pt, u_k, v_k, dt_geo)
        h_pt_3d = h_pt.reshape(bsz, n_pts, d_pt)

        raw_sim = torch.bmm(h_pt_3d, part_keys.transpose(1, 2))  # [B, N, M]
        cap_t = self.cap_temp.detach().float().clamp(1.0, 24.0)
        sim = raw_sim * cap_t
        alpha_nm, _ = tsallis15_spherical_cap_probs(sim)
        ctx_pt = torch.bmm(alpha_nm, part_vals)  # [B, N, d_point]

        feat_cat = torch.cat((h_pt_3d, ctx_pt), dim=-1).reshape(bsz * n_pts, 2 * d_pt)
        if return_cache:
            feat_u, feat_nrm = _unit_rows_with_2e_cache(feat_cat)
            v_pred_2d, vel_xr, vel_xa, vel_ys = self.vel_head_e8.forward_cached_for_analytic_bwd(feat_u)
        else:
            feat_u = project_rows_to_unit_sphere(feat_cat)
            v_pred_2d = self.vel_head_e8(feat_u)

        v_pred = _sanitize_f32(v_pred_2d).reshape(bsz, n_pts, 4)

        part_poles_3d: Optional[torch.Tensor] = None
        if return_part_poles:
            pole_feat_u = project_rows_to_unit_sphere(
                torch.cat((part_keys, part_vals), dim=-1).reshape(bsz * m_poles, 2 * d_pt)
            )
            part_poles_3d = _sanitize_f32(self.vel_head_e8(pole_feat_u)).reshape(bsz, m_poles, 4)

        if return_cache:
            cache = (
                cond_u,
                pole_xr,
                pole_xa,
                pole_ys,
                ctx_xr,
                ctx_xa,
                ctx_ys,
                part_keys,
                keys_nrm,
                part_vals,
                vals_nrm,
                z_ctx_pt,
                z_ctx_nrm,
                h_pt0,
                z_ctx_rep,
                h_pt_3d,
                raw_sim,
                cap_t,
                alpha_nm,
                feat_u,
                feat_nrm,
                vel_xr,
                vel_xa,
                vel_ys,
            )
            if return_part_poles:
                assert part_poles_3d is not None
                return v_pred, part_poles_3d, cache
            return v_pred, cache

        if return_part_poles:
            assert part_poles_3d is not None
            return v_pred, part_poles_3d
        return v_pred

    @torch.no_grad()
    def sample(
        self,
        z_world: torch.Tensor,
        num_steps: Optional[int] = None,
        return_part_poles: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Euler Optimal-Transport integration from Fibonacci sphere `X_0 in S^2` (`@torch.no_grad()`, `0` syncs)."""
        assert not torch.is_grad_enabled()
        zw = z_world.unsqueeze(0) if z_world.ndim == 1 else z_world
        bsz = int(zw.shape[0])
        dev = zw.device
        n_pts = int(self.cfg.num_points)
        n_steps = max(1, int(self.cfg.flow_steps if num_steps is None else num_steps))
        dt = 1.0 / float(n_steps)

        if self.x0_s2.device != dev:
            x0_pos = self.x0_s2.to(device=dev, dtype=torch.float32)
        else:
            x0_pos = self.x0_s2.float()
        x0_pos_b = x0_pos.unsqueeze(0).expand(bsz, n_pts, 3)
        x_tau = torch.cat((x0_pos_b, x0_pos_b.new_full((bsz, n_pts, 1), 0.5)), dim=-1)

        part_poles_last: Optional[torch.Tensor] = None
        for s_i in range(n_steps):
            tau_t = x_tau.new_full((bsz,), float(s_i) * dt)
            want_poles = return_part_poles and (s_i == n_steps - 1)
            if want_poles:
                v_pred, part_poles_last = self.forward_velocity(x_tau, zw, tau_t, return_part_poles=True)  # type: ignore[misc]
            else:
                v_pred = self.forward_velocity(x_tau, zw, tau_t)  # type: ignore[assignment]
            x_tau = x_tau + dt * v_pred

        if return_part_poles:
            assert part_poles_last is not None
            return x_tau, part_poles_last
        return x_tau

    @torch.no_grad()
    def _pair_chamfer_ot_chunked(
        self,
        x_0_pos: torch.Tensor,
        x_1_target: torch.Tensor,
    ) -> torch.Tensor:
        """Bounded-workspace (`<= 4 MB`) nearest-neighbor Optimal-Transport pairing on `x_0_pos` vs `x_1_target`."""
        bsz, n0, _ = x_0_pos.shape
        n1 = int(x_1_target.shape[1])
        x1_f = _sanitize_f32(x_1_target)
        x0_f = _sanitize_f32(x_0_pos)
        x1_pos = x1_f[..., :3]
        amax_b = torch.maximum(
            x1_pos.abs().amax(dim=(1, 2), keepdim=True),
            x0_f.abs().amax(dim=(1, 2), keepdim=True),
        )
        need_sc = amax_b > 1e12
        s1_b, s2_b, _ = _pow2_row_scales_2e(amax_b)
        s1_b = torch.where(need_sc, s1_b, torch.ones_like(s1_b))
        s2_b = torch.where(need_sc, s2_b, torch.ones_like(s2_b))
        x0_s = (x0_f * s1_b) * s2_b
        x1_s = (x1_pos * s1_b) * s2_b
        x1_pos_T = x1_s.transpose(1, 2).contiguous()  # [B, 3, N1]
        x1_sq = x1_s.square().sum(dim=-1, keepdim=True).transpose(1, 2)  # [B, 1, N1]

        b_tile = max(1, min(bsz, (4 * 1024 * 1024) // max(1, n1 * 4)))
        paired_batches: List[torch.Tensor] = []
        for b0 in range(0, bsz, b_tile):
            b1 = min(bsz, b0 + b_tile)
            bc = b1 - b0
            q_chunk = max(1, min(n0, (4 * 1024 * 1024) // max(1, bc * n1 * 4)))
            idx_chunks: List[torch.Tensor] = []
            for q0 in range(0, n0, q_chunk):
                q1 = min(n0, q0 + q_chunk)
                x0_c = x0_s[b0:b1, q0:q1, :]  # [bc, qc, 3]
                x0_sq = x0_c.square().sum(dim=-1, keepdim=True)  # [bc, qc, 1]
                d2 = x0_sq + x1_sq[b0:b1] - 2.0 * torch.bmm(x0_c, x1_pos_T[b0:b1])
                idx_chunks.append(d2.argmin(dim=-1))
            nn_idx = torch.cat(idx_chunks, dim=1)  # [bc, N0]
            paired_batches.append(torch.gather(x1_f[b0:b1], 1, nn_idx.unsqueeze(-1).expand(bc, n0, 4)))
        return torch.cat(paired_batches, dim=0)

    @torch.no_grad()
    def learn_step_no_grad(
        self,
        x_1_target: torch.Tensor,
        z_world: torch.Tensor,
        e8_lr: float = 1.6e-2,
        pole_lr: float = 2.0e-2,
        scalar_lr: float = 5.0e-3,
        heal_every: int = 5,
        match_chamfer_ot: bool = True,
        async_mode: Optional[bool] = None,
    ) -> Mapping[str, float]:
        """Executes 1 closed-form `@torch.no_grad()` Optimal-Transport learning step (`0` `loss.backward()`, `0` `.item()`)."""
        assert not torch.is_grad_enabled(), "learn_step_no_grad must execute strictly under torch.no_grad()!"
        self._ensure_updaters()
        assert self._e8_upds is not None and self._pole_upds is not None

        if x_1_target.ndim != 3 or x_1_target.shape[-1] != 4:
            raise ValueError(f"Expected x_1_target [B, N1, 4], got {tuple(x_1_target.shape)}")
        bsz = int(x_1_target.shape[0])
        n_pts = int(self.cfg.num_points)
        d_pt = int(self.cfg.d_point)
        m_poles = int(self.cfg.num_poles)
        dev = x_1_target.device
        use_async = bool(async_mode) if async_mode is not None else (dev.type in ("cuda", "mps"))

        if self.x0_s2.device != dev:
            x0_pos = self.x0_s2.to(device=dev, dtype=torch.float32)
        else:
            x0_pos = self.x0_s2.float()
        x0_pos_b = x0_pos.unsqueeze(0).expand(bsz, n_pts, 3)
        x_0_4d = torch.cat((x0_pos_b, x0_pos_b.new_full((bsz, n_pts, 1), 0.5)), dim=-1)

        if match_chamfer_ot:
            x1_paired = self._pair_chamfer_ot_chunked(x0_pos_b, x_1_target)
        else:
            if int(x_1_target.shape[1]) != n_pts:
                raise ValueError(
                    f"When match_chamfer_ot=False, x_1_target N ({x_1_target.shape[1]}) must equal num_points ({n_pts})"
                )
            x1_paired = _sanitize_f32(x_1_target)

        fmax_f = float(torch.finfo(torch.float32).max)
        # Deterministic Halton / golden-ratio flow time `tau` (0 Gaussians, 0 torch.rand)
        tau = (
            ((torch.arange(bsz, device=dev, dtype=torch.float32) + 0.5) / float(max(1, bsz))
             + (float(self.step_count) * 0.6180339887498949)) % 1.0
        ) * 0.96 + 0.02
        tau_v = tau.view(bsz, 1, 1)
        x_tau = _sanitize_f32((1.0 - tau_v) * x_0_4d + tau_v * x1_paired)
        v_star = _safe_add_fmax(x1_paired, -x_0_4d, fmax_f)

        v_pred, cache = self.forward_velocity(x_tau, z_world, tau, return_cache=True)  # type: ignore[misc]
        (
            cond_u,
            _pole_xr,
            _pole_xa,
            _pole_ys,
            _ctx_xr,
            _ctx_xa,
            _ctx_ys,
            part_keys,
            keys_nrm,
            part_vals,
            vals_nrm,
            z_ctx_pt,
            z_ctx_nrm,
            h_pt0,
            z_ctx_rep,
            h_pt_3d,
            raw_sim,
            cap_t,
            alpha_nm,
            feat_u,
            feat_nrm,
            vel_xr,
            vel_xa,
            vel_ys,
        ) = cache

        # R2: Pass un-divided per-point discrepancy dv_2d to UnifiedVoronoiVernierE8Updater
        # (step_local_batch_ already divides dc_s.T @ xc_s by tot_tok = B*N)
        dv_pt = _safe_add_fmax(v_pred, -v_star, fmax_f)
        dv_2d = dv_pt.reshape(bsz * n_pts, 4)

        dv_s, e_dv, iz_dv = _scale_global_2e(dv_pt)
        loss_s = 0.5 * (dv_s * dv_s).sum(dim=-1).mean()
        loss_raw = _scale_by_pow2_3step(loss_s, 2 * e_dv)
        loss_ot_t = torch.where(
            iz_dv,
            dv_pt.new_zeros(()),
            torch.where(torch.isfinite(loss_raw), loss_raw, dv_pt.new_full((), fmax_f)),
        ).clamp(min=0.0, max=fmax_f)

        vp_f = v_pred.reshape(bsz * n_pts, 4)
        vs_f = v_star.reshape(bsz * n_pts, 4)
        vp_u, _ = _unit_rows_with_2e_cache(vp_f, eps=1e-8)
        vs_u, _ = _unit_rows_with_2e_cache(vs_f, eps=1e-8)
        vel_cos_t = _sanitize_f32((vp_u * vs_u).sum(dim=-1).mean()).clamp(-1.0, 1.0)

        xt_pos = x_tau[..., :3]
        xt_s, e_xt, iz_xt = _scale_global_2e(xt_pos)
        rms_s = torch.sqrt(xt_s.square().sum(dim=-1).mean().clamp(min=0.0))
        rms_raw = _scale_by_pow2_2step(rms_s, e_xt)
        point_rms_t = torch.where(
            iz_xt,
            xt_pos.new_full((), 1e-6),
            torch.where(torch.isfinite(rms_raw), rms_raw, xt_pos.new_full((), fmax_f)),
        ).clamp(min=1e-6, max=fmax_f)
        cap_sparsity_t = (alpha_nm <= 0.0).float().mean()

        # Step A: Velocity head pullback & local E8 update
        g_feat_u = self.vel_head_e8.accumulate_analytic_bwd(dv_2d, feat_u, vel_xr, vel_xa, vel_ys)
        g_feat_cat = _unit_rows_bwd_2e(g_feat_u, feat_u, feat_nrm).reshape(bsz, n_pts, 2 * d_pt)
        g_h_pt_vel = g_feat_cat[..., :d_pt]
        g_ctx_pt = g_feat_cat[..., d_pt:]
        self._e8_upds["vel_head_e8"].step_local_(feat_u, dv_2d, lr=float(e8_lr), heal_every=int(heal_every))

        # Step B: Exact closed-form Tsallis-1.5 spherical cap pullback (2^E scaled against extreme g_ctx_pt overflow)
        g_ctx_s, e_gc, iz_gc = _scale_global_2e(g_ctx_pt)
        g_alpha_s = torch.bmm(g_ctx_s, part_vals.transpose(1, 2))  # [B, N, M]
        g_part_vals_s = torch.bmm(alpha_nm.transpose(1, 2), g_ctx_s)  # [B, M, d_pt]
        u_cap = torch.sqrt(alpha_nm.clamp(min=0.0))
        s_u = u_cap / u_cap.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        g_sim_s = u_cap * (g_alpha_s - (g_alpha_s * s_u).sum(dim=-1, keepdim=True))
        inv_bn = 1.0 / float(max(1, bsz * n_pts))
        g_cap_temp_s = (g_sim_s * raw_sim).sum() * inv_bn
        g_bmm_s = g_sim_s * cap_t
        g_h_pt_cap_s = torch.bmm(g_bmm_s, part_keys)  # [B, N, d_pt]
        g_part_keys_s = torch.bmm(g_bmm_s.transpose(1, 2), h_pt_3d)  # [B, M, d_pt]

        g_cap_temp_t = torch.nan_to_num(
            torch.where(iz_gc, g_cap_temp_s.new_zeros(()), _scale_by_pow2_3step(g_cap_temp_s, e_gc)),
            nan=0.0,
            posinf=fmax_f,
            neginf=-fmax_f,
        )
        g_part_vals = torch.nan_to_num(
            torch.where(iz_gc, torch.zeros_like(g_part_vals_s), _scale_by_pow2_3step(g_part_vals_s, e_gc)),
            nan=0.0,
            posinf=fmax_f,
            neginf=-fmax_f,
        )
        g_h_pt_cap = torch.nan_to_num(
            torch.where(iz_gc, torch.zeros_like(g_h_pt_cap_s), _scale_by_pow2_3step(g_h_pt_cap_s, e_gc)),
            nan=0.0,
            posinf=fmax_f,
            neginf=-fmax_f,
        )
        g_part_keys = torch.nan_to_num(
            torch.where(iz_gc, torch.zeros_like(g_part_keys_s), _scale_by_pow2_3step(g_part_keys_s, e_gc)),
            nan=0.0,
            posinf=fmax_f,
            neginf=-fmax_f,
        )

        # Step C: cond_pole_e8 pullback & update (divide by N; step_local_ divides by B -> total 1/(B*N))
        g_keys_raw = _unit_rows_bwd_2e(g_part_keys, part_keys, keys_nrm)
        g_vals_raw = _unit_rows_bwd_2e(g_part_vals, part_vals, vals_nrm)
        inv_n = 1.0 / float(max(1, n_pts))
        g_pole_out = torch.stack((g_keys_raw, g_vals_raw), dim=2).reshape(bsz, m_poles * 2 * d_pt) * inv_n
        self._e8_upds["cond_pole_e8"].step_local_(cond_u, g_pole_out, lr=float(e8_lr), heal_every=int(heal_every))

        # Step D: Exact K_geo Cayley–Woodbury reversal + HorizonCulledSymplecticGenerator + cond_ctx_e8
        k_geo = max(1, int(self.cfg.geo_steps))
        dt_geo = 1.0 / float(k_geo)
        h_pt_cur = h_pt_3d.reshape(bsz * n_pts, d_pt)
        g_h_pt = _safe_add_fmax(g_h_pt_vel, g_h_pt_cap, fmax_f).reshape(bsz * n_pts, d_pt)
        g_z_ctx_rep = torch.zeros_like(z_ctx_rep)
        eye_2r = torch.eye(2 * self.geo_gen.total_rank, dtype=torch.float32, device=dev)
        e8_pairs_geo: List[Tuple[torch.Tensor, torch.Tensor]] = []
        scar_grads: Dict[int, torch.Tensor] = {}

        for k_step in range(k_geo - 1, -1, -1):
            tau_k = float(k_step) * dt_geo
            u_k, v_k, gen_cache_k = self.geo_gen.forward_and_cache_for_bwd(h_pt0, z_ctx_rep, tau_k)
            h_pt_prev, g_h_pt_prev, g_u_k, g_v_k = _invert_and_cayley_adjoint_halfstep(
                h_pt_cur, u_k, v_k, dt_geo, g_h_pt, eye_2r
            )
            _, g_bc_k, dgrads_k = self.geo_gen.analytic_bwd(g_u_k, g_v_k, gen_cache_k, force_direct_grads=True)
            pair_k = getattr(self.geo_gen, "_last_local_e8_pair", None)
            if pair_k is not None:
                e8_pairs_geo.append(pair_k)
            g_z_ctx_rep = _safe_add_fmax(g_z_ctx_rep, _sanitize_f32(g_bc_k), fmax_f)
            h_pt_cur = h_pt_prev
            g_h_pt = g_h_pt_prev
            for pid, g_val in dgrads_k.items():
                g_vc = _sanitize_f32(g_val)
                scar_grads[pid] = _safe_add_fmax(scar_grads[pid], g_vc, fmax_f) if pid in scar_grads else g_vc.clone()

        if e8_pairs_geo:
            self._e8_upds["geo_gen.base_e8"].step_local_batch_(
                e8_pairs_geo,
                lr=float(e8_lr) * math.sqrt(float(len(e8_pairs_geo))),
                heal_every=int(heal_every),
            )

        for pname, pparam in (
            ("scar_poles", self.geo_gen.scar_poles),
            ("scar_u", self.geo_gen.scar_u),
            ("scar_v", self.geo_gen.scar_v),
        ):
            if id(pparam) in scar_grads:
                self._pole_upds[pname].step_tangent_(scar_grads[id(pparam)] * inv_bn, lr=float(pole_lr))

        if id(self.geo_gen.scar_kappa) in scar_grads:
            gk = _sanitize_f32(scar_grads[id(self.geo_gen.scar_kappa)])
            k_next = (self.geo_gen.scar_kappa.data.float() - float(scalar_lr) * (gk * inv_bn)).clamp(-0.20, 0.92)
            self.geo_gen.scar_kappa.data.copy_(
                torch.where(torch.isfinite(k_next), k_next, self.geo_gen.scar_kappa.data.float()).to(
                    self.geo_gen.scar_kappa.dtype
                )
            )
        if id(self.geo_gen.scar_strength) in scar_grads:
            gs = _sanitize_f32(scar_grads[id(self.geo_gen.scar_strength)])
            s_next = (self.geo_gen.scar_strength.data.float() - float(scalar_lr) * (gs * inv_bn)).clamp(-2.5, 2.5)
            self.geo_gen.scar_strength.data.copy_(
                torch.where(torch.isfinite(s_next), s_next, self.geo_gen.scar_strength.data.float()).to(
                    self.geo_gen.scar_strength.dtype
                )
            )
        g_cap_upd = _sanitize_f32(g_cap_temp_t)
        cap_next = (self.cap_temp.data.float() - float(scalar_lr) * g_cap_upd).clamp(1.0, 24.0)
        self.cap_temp.data.copy_(
            torch.where(torch.isfinite(cap_next), cap_next, self.cap_temp.data.float()).to(self.cap_temp.dtype)
        )

        g_z_ctx_pt = _sanitize_f32((g_z_ctx_rep.reshape(bsz, n_pts, d_pt) * inv_n).sum(dim=1))
        g_z_ctx_raw = _unit_rows_bwd_2e(g_z_ctx_pt, z_ctx_pt, z_ctx_nrm)
        self._e8_upds["cond_ctx_e8"].step_local_(cond_u, g_z_ctx_raw, lr=float(e8_lr), heal_every=int(heal_every))

        self.step_count += 1
        lazy = _LazyDevicePointFlowMetrics(
            torch.stack((loss_ot_t, vel_cos_t, point_rms_t, cap_sparsity_t))
        )
        return lazy if use_async else lazy.flush_host()

    @torch.no_grad()
    def save_packed_scar_container(self, path: Union[str, Path]) -> int:
        """Exports `ScarFieldPointFlow3D` into a zero-pickle `CRC32` `.sfield.scar` container via `scar_codec`."""
        if self._e8_upds is not None:
            for upd in self._e8_upds.values():
                if upd.forward_mode != "crystal_only" or not upd._scars_healed_for_current_state:
                    upd.flush_vernier_to_crystal_(decay_alpha=1.0)
                    if upd.fast_scar_rank > 0 or upd.vernier_bits != 4:
                        upd.set_plasticity_gear_(vernier_bits=4, fast_scar_rank=0)
        arrays: Dict[str, np.ndarray] = {}
        e8_mods: Dict[str, E8SphericalLinear] = {
            name: mod for name, mod in self.named_modules() if isinstance(mod, E8SphericalLinear)
        }
        for name, mod in e8_mods.items():
            pk = mod.to_packed(device=torch.device("cpu"))
            c_t, a_t, b_t = pk.resolved_tensors(torch.device("cpu"))
            tau_val = float(mod.tau_base.detach().item()) if mod.tau_base is not None else float(pk.tau_base)
            gam_val = (
                float(mod.gamma_scar.detach().item())
                if (mod._frozen_packed is None and mod.gamma_scar is not None)
                else float(pk.gamma_scar)
            )
            arrays[f"e8::{name}::codes_u8"] = c_t.detach().cpu().numpy()
            arrays[f"e8::{name}::a_tern"] = a_t.detach().cpu().numpy()
            arrays[f"e8::{name}::b_tern"] = b_t.detach().cpu().numpy()
            arrays[f"e8::{name}::scalars"] = np.asarray([tau_val, gam_val], dtype=np.float32)
            arrays[f"e8::{name}::shape"] = np.asarray(
                [pk.out_features, pk.in_features, pk.scar_rank], dtype=np.int32
            )

        e8_prefixes = tuple(k + "." for k in e8_mods)
        for pname, p in self.named_parameters():
            if not pname.startswith(e8_prefixes):
                arrays[f"pole::{pname}"] = p.detach().cpu().numpy().astype(np.float32)

        return save_scarfield_v7_container(self.cfg.to_dict(), arrays, Path(path))

    @classmethod
    @torch.no_grad()
    def load_packed_scar_mmap(
        cls,
        path: Union[str, Path],
        verify_crc: bool = True,
    ) -> Tuple["ScarFieldPointFlow3D", ScarFieldMmapContainer]:
        """Zero-copy `mmap` load of `ScarFieldPointFlow3D` from `.sfield.scar` (`CRC32` verified)."""
        container = ScarFieldMmapContainer(path, verify_crc=verify_crc)
        cfg = ScarFieldPointFlowConfig.from_dict(container.config)
        _e8_lat._SKIP_E8_INIT_ALLOC = True
        try:
            pf = cls(cfg)
        finally:
            _e8_lat._SKIP_E8_INIT_ALLOC = False

        for name, mod in pf.named_modules():
            if isinstance(mod, E8SphericalLinear):
                shp = container.arrays[f"e8::{name}::shape"]
                sc = container.arrays[f"e8::{name}::scalars"]
                c_mm = container.arrays[f"e8::{name}::codes_u8"]
                a_mm = container.arrays[f"e8::{name}::a_tern"]
                b_mm = container.arrays[f"e8::{name}::b_tern"]
                empty_u8 = torch.empty((0,), dtype=torch.uint8)
                pk = PackedE8TernaryMatrix(
                    out_features=int(shp[0]),
                    in_features=int(shp[1]),
                    scar_rank=int(shp[2]),
                    codes_u8=empty_u8,
                    a_tern_packed=empty_u8,
                    b_tern_packed=empty_u8,
                    tau_base=float(sc[0]),
                    gamma_scar=float(sc[1]),
                    _mmap_views=(c_mm, a_mm, b_mm),
                )
                container.register_holder(pk)
                mod.load_frozen_packed(pk)

        param_map = dict(pf.named_parameters())
        for key, arr in container.arrays.items():
            if key.startswith("pole::"):
                pname = key[len("pole::") :]
                if pname in param_map:
                    tgt = param_map[pname]
                    src_t = torch.from_numpy(np.array(arr, copy=True)).reshape(tgt.shape).to(tgt.dtype)
                    tgt.copy_(src_t)
                    tgt.requires_grad_(False)

        for p in pf.parameters():
            p.requires_grad_(False)
        return pf, container

    @torch.no_grad()
    def export_e8_scar(self, layer_name: str, path: Union[str, Path]) -> int:
        """Exports a named `E8SphericalLinear` layer to canonical `.scar` (`ScarCodecE8` + `CRC32`)."""
        layers = self._named_e8_layers()
        if layer_name not in layers:
            raise KeyError(f"Unknown PointFlow E8 layer {layer_name!r}; expected one of {tuple(layers)}")
        layer = layers[layer_name]
        out_f, in_f = int(layer.out_features), int(layer.in_features)
        sqrt_i = math.sqrt(float(in_f))
        cpu_dev = torch.device("cpu")

        # R4: Reconstruct effective float32 weight matrix `W_eff [O, I]` (after flushing Vernier if active)
        upd_ref = getattr(layer, "_fast_plasticity_updater_ref", None)
        upd = upd_ref() if callable(upd_ref) else upd_ref
        if isinstance(upd, UnifiedVoronoiVernierE8Updater):
            if upd.forward_mode != "crystal_only" or not upd._scars_healed_for_current_state:
                upd.flush_vernier_to_crystal_(decay_alpha=1.0)
                if upd.fast_scar_rank > 0 or upd.vernier_bits != 4:
                    upd.set_plasticity_gear_(vernier_bits=4, fast_scar_rank=0)

        pk = layer.to_packed(device=cpu_dev)
        c_t, a_pk, b_pk = pk.resolved_tensors(cpu_dev)
        tau_val = float(layer.tau_base.detach().item()) if layer.tau_base is not None else float(pk.tau_base)
        gam_val = (
            float(layer.gamma_scar.detach().item())
            if (layer._frozen_packed is None and layer.gamma_scar is not None)
            else float(pk.gamma_scar)
        )
        w_q_rot = layer.lut_e8.to(cpu_dev)[c_t.long()].reshape(out_f, in_f)
        w_eff = fwht64_rademacher(w_q_rot * (tau_val / sqrt_i), layer.signs.to(cpu_dev), inverse=True)
        if pk.scar_rank > 0 and a_pk.numel() > 0 and b_pk.numel() > 0 and abs(gam_val) > 0.0:
            a_f = unpack_ternary_2bit(a_pk).float()
            b_f = unpack_ternary_2bit(b_pk).float()
            sc_s = gam_val / math.sqrt(float(in_f * max(1, int(pk.scar_rank))))
            w_eff = w_eff + (b_f @ a_f) * sc_s

        eff_rank = (
            int(pk.scar_rank)
            if (pk.scar_rank > 0 and pk.scar_rank % 2 == 0 and pk.scar_rank <= min(out_f, in_f))
            else 0
        )
        pkg = ScarCodecE8(rank=eff_rank, auto_raw_bypass=True).encode(w_eff.cpu().numpy().astype(np.float32))
        return save_scar_file(pkg, Path(path))


__all__ = [
    "ScarFieldPointFlow3D",
    "ScarFieldPointFlowConfig",
    "_LazyDevicePointFlowMetrics",
    "build_canonical_fibonacci_sphere",
    "build_point_stem_features_64",
    "build_sinusoidal_time_embed_64",
]

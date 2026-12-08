"""ScarField v10 Multi-Hop Geodesic Mixer (`1.000 bpw` Gosset `E_8` + `C^1` Spherical Cap).

Rebalances the parameter topology uncovered in the `ScarField` Forensic Audit:
  - Instead of trapping `95%-98%` of parameters inside a low-rank (`2r = 20..32`) hypernetwork
    matrix `base_e8`, `BipartiteSphericalCapMixer` executes full-rank (`D_hid = 512..1536`)
    channel interaction on `S^{D_f - 1} x S^{D_w - 1}` using ONLY:
      1. `1.000 bpw` Conway-Sloane Gosset `E_8` + `2-bit` ternary scar projections (`E8SphericalLinear`),
      2. Smooth `C^1` horizon-culled spherical-cap gating (`c1_spherical_cap_resonance(g / sqrt(1 + g^2), kappa)`),
         yielding exact `0.0` sparsity outside the active cap WITHOUT `ReLU`, `GELU`, `SiLU`, or `exp()`,
      3. Exact Riemannian tangent-plane projection (`v_perp = v - <v, h> h`) and `L2` spherical retraction
         (`||h||_2 == 1.000000`) WITHOUT `RMSNorm` or `LayerNorm`.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from scar_field.cayley_geodesic import c1_spherical_cap_resonance
from scar_field.e8_lattice import E8SphericalLinear, project_rows_to_unit_sphere
from scar_field.harmonic_native_learning import ReversibleBlockCayleyHarmonicMixer


_COMPILED_CAP_GATE = None
_COMPILE_CAP_DISABLED = False


def _cap_gate_and_bound_fn(u: torch.Tensor, g: torch.Tensor, kap: torch.Tensor) -> torch.Tensor:
    g_cos = g * torch.rsqrt(1.0 + g * g)
    cap_gate = c1_spherical_cap_resonance(g_cos, kap)
    m = u * cap_gate
    m_rms2 = (m * m).mean(dim=-1, keepdim=True)
    return m * torch.rsqrt(1.0 + m_rms2)


class BipartiteSphericalCapMixer(nn.Module):
    """Full-rank `1.000 bpw` Gosset `E_8` + `C^1` Spherical-Cap Geodesic Mixer on `S_form x S_world`."""

    def __init__(
        self,
        d_form: int,
        d_world: int,
        d_bus: int,
        d_hidden: int = 768,
        scar_rank: int = 8,
        init_kappa: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_form = int(d_form)
        self.d_world = int(d_world)
        self.d_bus = int(d_bus)
        raw_in = self.d_form + self.d_world + self.d_bus
        self.padded_in = ((raw_in + 63) // 64) * 64
        self.d_hidden = ((max(64, int(d_hidden)) + 63) // 64) * 64
        raw_out = self.d_form + self.d_world
        self.padded_out = ((raw_out + 63) // 64) * 64

        # Fused `[u, g]` Gosset E8 projection (`[2 * d_hidden, padded_in]`)
        self.up_gate_e8 = E8SphericalLinear(
            in_features=self.padded_in,
            out_features=2 * self.d_hidden,
            scar_rank=scar_rank,
            init_tau=1.15,
        )
        # Tangent-vector Gosset E8 projection (`[padded_out, d_hidden]`)
        self.down_e8 = E8SphericalLinear(
            in_features=self.d_hidden,
            out_features=self.padded_out,
            scar_rank=scar_rank,
            init_tau=0.85,
        )
        self.cap_kappa = nn.Parameter(
            torch.full((self.d_hidden,), float(init_kappa), dtype=torch.float32), requires_grad=False
        )
        self.gain_form = nn.Parameter(torch.full((), 0.35, dtype=torch.float32), requires_grad=False)
        self.gain_world = nn.Parameter(torch.full((), 0.40, dtype=torch.float32), requires_grad=False)

    @torch.no_grad()
    def forward(
        self,
        h_form: torch.Tensor,
        h_world: torch.Tensor,
        bus_ctx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        lead_shape = h_world.shape[:-1]
        z_raw = torch.cat((h_form, h_world, bus_ctx), dim=-1)
        if self.padded_in > z_raw.shape[-1]:
            pad = torch.zeros(
                *lead_shape, self.padded_in - z_raw.shape[-1], dtype=z_raw.dtype, device=z_raw.device
            )
            z_raw = torch.cat((z_raw, pad), dim=-1)
        z_unit = project_rows_to_unit_sphere(z_raw)

        ug = self.up_gate_e8(z_unit)
        u, g = ug[..., : self.d_hidden], ug[..., self.d_hidden :]
        kap = self.cap_kappa.clamp(-0.25, 0.85)

        global _COMPILED_CAP_GATE, _COMPILE_CAP_DISABLED
        if u.device.type == "cuda" and not _COMPILE_CAP_DISABLED:
            try:
                if _COMPILED_CAP_GATE is None:
                    _COMPILED_CAP_GATE = torch.compile(_cap_gate_and_bound_fn, dynamic=True)
                m_bounded = _COMPILED_CAP_GATE(u, g, kap)
            except Exception:
                _COMPILE_CAP_DISABLED = True
                m_bounded = _cap_gate_and_bound_fn(u, g, kap)
        else:
            m_bounded = _cap_gate_and_bound_fn(u, g, kap)

        delta_all = self.down_e8(m_bounded)
        df_raw = delta_all[..., : self.d_form]
        dw_raw = delta_all[..., self.d_form : self.d_form + self.d_world]

        # Project strictly onto Riemannian tangent spaces `T_{h_f} S^{D_f-1}` and `T_{h_w} S^{D_w-1}`
        df_perp = df_raw - (df_raw * h_form).sum(dim=-1, keepdim=True) * h_form
        dw_perp = dw_raw - (dw_raw * h_world).sum(dim=-1, keepdim=True) * h_world

        gf = self.gain_form.clamp(0.02, 1.50)
        gw = self.gain_world.clamp(0.02, 1.50)
        hf_out = project_rows_to_unit_sphere(h_form + gf * df_perp)
        hw_out = project_rows_to_unit_sphere(h_world + gw * dw_perp)
        return hf_out, hw_out

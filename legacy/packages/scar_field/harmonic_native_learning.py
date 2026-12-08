"""Zero-Backprop, Zero-STE, Zero-Gaussian Harmonic Native Learning Core (`ScarField v11`).

Strictly obeys `mixture-of-scars/AGENTS.md` Rules 1-5 & Empirical Validations `T1-T5` + `V1-V3`:
  - **Rule 4 (Reuse-First Composition)**: Composes canonical `mixture-of-scars` operators (`E8SphericalLinear`,
    `build_harmonic_unit_frame`, `fwht64_rademacher`, `rademacher_signs_det`, `heal_residual_scars_svd`,
    `cayley_woodbury_step`, `c1_spherical_cap_resonance`, `ReversibleSymplecticCayleyFlow.invert_and_local_credit`,
    `apply_relativistic_proper_time_phase`, `biorthogonal_shock_bank_read`, `biorthogonal_shock_bank_insert_step_`,
    `tsallis15_spherical_cap_probs`, `tsallis15_fenchel_young_loss`, `riemannian_exp_retract_2d`,
    `biorthogonal_conflict_free_tangent_merge`).
  - **Rule 5 (Zero Gaussians from `T = 0`)**: `0` calls to `torch.randn` or `normal_` anywhere.
  - **Decision D1-B (`1.000 bpw` Gosset `E_8` + `2-bit` Ternary Scars, Zero `STE`)**: Operates directly on the
    discrete `E_8` crystal + ternary scars under `torch.no_grad()`, updating via Block-64 Kalman whitening,
    `riemannian_exp_retract_2d`, and closed-form `SVD` scar healing.
  - **Decision D3 (`ReversibleBlockCayleyHarmonicMixer`)**: Full-rank bipartite harmonic rotor with exact
    norm conservation (`||y||_2 == 1.000000` without `1/sqrt`) and exact closed-form `invert_mixer` (`< 1e-6`).
  - **Validation V1 (`0%` Manual Cap Freezing)**: Continual domain protection via non-forgetting cumulative
    Block-64 Kalman nullspace projection `P_perp = eps * (eps * I + G_past)^{-1}` + `MoS` `2-bit` scars.
  - **Validation V2 (Joint `[S_form || S_world]` Access)**: Preserves both cross-lingual concept invariance
    and literal unseen identifier/variable/number tracking in `O(1)` memory (`0` `BPTT`).
  - **Validation V3 (Zero Repulsive Weight Scars)**: Uses pure convex `Tsallis-1.5` Fenchel-Young target forces
    during weight updates (preserving correlated semantic synonym neighborhoods), reserving `repulsive_ring`
    strictly for inference-time anti-stutter state damping.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import ctypes
import math
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Literal, Optional, Tuple, Union
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

from scar_codec.core import _mps_safe_qr, _mps_safe_svd, dequant_block64_int4, pack_block64_int4, unique_tensor_storage_bytes
from scar_codec.numpy_engine import get_compiled_c_lib
from scar_field.byte_shock_simplex import (
    _world_gate_spherical_thresholds,
    tsallis15_fenchel_young_loss,
    tsallis15_spherical_cap_probs,
)
from scar_field.cayley_geodesic import (
    _fast_skew_cayley_inv_cuda,
    _halley_spd_inv_direct,
    _squash_uv_norm_2e,
    _unit_rows_bwd_2e,
    _unit_rows_with_2e_cache,
    c1_spherical_cap_resonance,
    cayley_woodbury_step,
)
from scar_field.e8_lattice import (
    E8SphericalLinear,
    _accumulate_scaled_2e,
    _cuda_tc_dtype,
    _cuda_tc_gemm_f32,
    _cuda_tc_outer_f32,
    _pow2_exp_f32,
    _pow2_row_scales_2e,
    _scale_by_pow2_2step,
    _scale_by_pow2_3step,
    _scale_global_2e,
    _scale_rows_2e,
    build_harmonic_unit_frame,
    fwht64_rademacher,
    pack_ternary_2bit,
    project_rows_to_unit_sphere,
    quantize_ternary_pure,
    rademacher_signs_det,
    riemannian_exp_retract_2d,
    svd_reduced_safe,
    unpack_ternary_2bit,
)
from scar_field.metal_kernels import (
    _MSL_FLOAT_DTYPES,
    _MSL_SUPPORTED,
    msl_conway_sloane_e8_encode,
    msl_e8_fwht64_ternary_vernier_bwd_x,
    msl_e8_fwht64_ternary_vernier_fwd,
    msl_jacobi_eigh_sym,
    msl_qr_orthonormal_cols,
    msl_saddle_probe_uv_bwd,
    msl_squash_uv_norm_2e_bwd,
)
from scar_field.proper_time_bus import (
    _apply_behrens_scharf_query_clean,
    _fast_block_unit_tril_inv,
    apply_relativistic_proper_time_phase,
    biorthogonal_shock_bank_insert_batch_,
    biorthogonal_shock_bank_insert_step_,
    biorthogonal_shock_bank_read,
    build_proper_time_frequencies,
    build_spherical_hash_bucket_poles,
    chunkwise_wy_channel_selective_scan,
    sliding_ring_spherical_cap_read,
)
from scar_field.riemannian_muon import (
    _newton_schulz_batched,
    _newton_schulz_orthogonalize,
    _prep_2d_scaled_gb,
)
from scar_field.s1_scouts import build_scout_g0_step_mask, compute_ghost_jump_antiloop_loss
import scar_field.triton_kernels as _triton_mod
from scar_field.triton_kernels import conway_sloane_e8_cuda_fast, multiscale_wave_superpose_fast


def _cov_storage_dtype(dev: torch.device) -> torch.dtype:
    """Returns `torch.float16` on pre-Ampere CUDA (`sm < 8.0`, e.g. `T4 sm_75`) and `torch.bfloat16` elsewhere (`0` syncs)."""
    return _cuda_tc_dtype(dev) if dev.type == "cuda" else torch.bfloat16


def _cast_cov_storage(t_f32: torch.Tensor, dev: Optional[torch.device] = None) -> torch.Tensor:
    """Casts `FP32` covariance/curvature blocks to `_cov_storage_dtype` with `±65504.0` clamp on `FP16` (`sm < 8.0`)."""
    tgt_dev = t_f32.device if dev is None else dev
    dt = _cov_storage_dtype(tgt_dev)
    src = t_f32 if t_f32.device == tgt_dev else t_f32.to(tgt_dev)
    if dt == torch.float16:
        return src.float().clamp(-65504.0, 65504.0).to(torch.float16)
    return src.to(dt)

if TYPE_CHECKING:
    from scar_field.engine import ScarFieldEngine


# ==============================================================================
# 1. ZERO-GAUSSIAN HARMONIC `T = 0` INITIALIZATION (`Rule 5`)
# ==============================================================================


@torch.no_grad()
def apply_harmonic_zero_gaussian_init_(module: nn.Module, base_seed: int = 101) -> int:
    """Seeds all spherical operators and poles in `module` with deterministic Harmonic Tight Frames + SVD heal."""
    replaced = 0
    idx = 0
    for m in module.modules():
        if isinstance(m, E8SphericalLinear):
            if m.weight_sphere is not None:
                m.weight_sphere.copy_(
                    build_harmonic_unit_frame(
                        m.out_features,
                        m.in_features,
                        phase_seed=base_seed + 17 * idx,
                        device=m.weight_sphere.device,
                        dtype=m.weight_sphere.dtype,
                    )
                )
                replaced += 1
            if m.a_scar is not None and m.b_scar is not None and m.scar_rank > 0:
                m.a_scar.copy_(
                    build_harmonic_unit_frame(
                        m.scar_rank,
                        m.in_features,
                        phase_seed=base_seed + 17 * idx + 3,
                        device=m.a_scar.device,
                        dtype=m.a_scar.dtype,
                    )
                )
                m.b_scar.copy_(
                    build_harmonic_unit_frame(
                        m.out_features,
                        m.scar_rank,
                        phase_seed=base_seed + 17 * idx + 7,
                        device=m.b_scar.device,
                        dtype=m.b_scar.dtype,
                    )
                )
            m._cached_q_key = None
            m._cached_nograd_key = None
            if m.weight_sphere is not None:
                m.heal_residual_scars_svd()
            idx += 1
        else:
            for attr_nm in (
                "byte_form_poles",
                "byte_world_poles",
                "reflex_cap_poles",
                "out_form_anchors",
                "out_world_anchors",
                "out_bus_anchors",
                "value_pole",
                "scar_poles",
                "scar_u",
                "scar_v",
            ):
                p_obj = getattr(m, attr_nm, None)
                if isinstance(p_obj, nn.Parameter) and p_obj.ndim == 2:
                    p_obj.copy_(
                        build_harmonic_unit_frame(
                            p_obj.shape[0],
                            p_obj.shape[1],
                            phase_seed=base_seed + 31 * idx + 11,
                            device=p_obj.device,
                            dtype=p_obj.dtype,
                        )
                    )
                    idx += 1
    return replaced


# ==============================================================================
# 2. REVERSIBLE BLOCK-CAYLEY HARMONIC MIXER (`Decision D3`: Exact `invert_mixer`)
# ==============================================================================


def _fwht64_rademacher_2e_impl(x: torch.Tensor, signs: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    if x.numel() == 0:
        return x.clone()
    orig_dtype = x.dtype
    xf_raw = x.detach().float()
    xf = torch.where(torch.isfinite(xf_raw), xf_raw, torch.zeros_like(xf_raw))
    amax = xf.abs().amax(dim=-1, keepdim=True)
    need = (amax > 1e35) | ((amax > 0.0) & (amax < 1e-35))
    s1, s2, is_z = _pow2_row_scales_2e(amax)
    s1 = torch.where(need, s1, torch.ones_like(s1))
    s2 = torch.where(need, s2, torch.ones_like(s2))
    xs = (xf * s1) * s2
    ys = fwht64_rademacher(xs, signs, inverse=inverse)
    fmax = torch.finfo(orig_dtype).max
    out = (ys / s1) / s2
    out = torch.where(is_z, torch.zeros_like(out), out)
    return out.clamp(-fmax, fmax).to(orig_dtype)


@torch.no_grad()
def _fwht64_rademacher_2e(x: torch.Tensor, signs: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    return _fwht64_rademacher_2e_impl(x, signs, inverse=inverse)


@torch.no_grad()
def _safe_fanout_2(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    return x, x


class ReversibleBlockCayleyHarmonicMixer(nn.Module):
    """Full-rank bipartite harmonic rotor on `S^{D_f-1} x S^{D_w-1}` (`||y||_2 == 1.0`, exact `invert_mixer`!).

    Reuses `fwht64_rademacher` + `E8SphericalLinear` (`1.000 bpw` Gosset `E_8`) + `cayley_woodbury_step`
    + `c1_spherical_cap_resonance` in a symplectic coupling layout:
      1. `h_world` rotates via `H_64^T @ BlockCayley_B(U_w(h_form, bus), V_w(h_form, bus), +dt_w) @ H_64`
      2. `h_form` rotates via `H_64^T @ BlockCayley_B(U_f(h_world', bus), V_f(h_world', bus), +dt_f) @ H_64`
    """

    def __init__(
        self,
        d_form: int = 64,
        d_world: int = 64,
        d_bus: int = 64,
        block_size: int = 32,
        block_rank: int = 4,
        scar_rank: int = 8,
        phase_seed: int = 2026,
    ) -> None:
        super().__init__()
        if d_form % 64 != 0 or d_world % 64 != 0:
            raise ValueError("d_form and d_world must be multiples of 64 for FWHT-64 harmonic mixing.")
        if d_form % block_size != 0 or d_world % block_size != 0:
            raise ValueError("d_form and d_world must be divisible by block_size.")
        self.d_form = int(d_form)
        self.d_world = int(d_world)
        self.d_bus = int(d_bus)
        self.block_size = int(block_size)
        self.block_rank = int(block_rank)
        self.n_blocks_w = self.d_world // self.block_size
        self.n_blocks_f = self.d_form // self.block_size

        in_w = ((self.d_form + self.d_bus + 63) // 64) * 64
        out_w_raw = self.n_blocks_w * (2 * self.block_size * self.block_rank + 1)
        out_w = ((out_w_raw + 63) // 64) * 64

        in_f = ((self.d_world + self.d_bus + 63) // 64) * 64
        out_f_raw = self.n_blocks_f * (2 * self.block_size * self.block_rank + 1)
        out_f = ((out_f_raw + 63) // 64) * 64

        self.in_w_pad = in_w
        self.in_f_pad = in_f
        self.gen_w_e8 = E8SphericalLinear(in_w, out_w, scar_rank=scar_rank, init_tau=1.15)
        self.gen_f_e8 = E8SphericalLinear(in_f, out_f, scar_rank=scar_rank, init_tau=1.15)

        self.register_buffer("signs_w", rademacher_signs_det(self.d_world))
        self.register_buffer("signs_f", rademacher_signs_det(self.d_form))
        self.cap_kappa_w = nn.Parameter(torch.full((self.n_blocks_w,), 0.02))
        self.cap_kappa_f = nn.Parameter(torch.full((self.n_blocks_f,), 0.02))

        apply_harmonic_zero_gaussian_init_(self, base_seed=phase_seed)

    def _pad_unit(self, a: torch.Tensor, b: torch.Tensor, target_d: int) -> torch.Tensor:
        z = torch.cat((a, b), dim=-1)
        if target_d > z.shape[-1]:
            pad = torch.zeros(*z.shape[:-1], target_d - z.shape[-1], dtype=z.dtype, device=z.device)
            z = torch.cat((z, pad), dim=-1)
        z = torch.where(torch.isfinite(z), z, torch.zeros_like(z))
        return project_rows_to_unit_sphere(z)

    def _unpack_factors(
        self, raw_y: torch.Tensor, n_blocks: int, kappa: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lead = raw_y.shape[:-1]
        per_b = 2 * self.block_size * self.block_rank + 1
        ry = torch.where(torch.isfinite(raw_y), raw_y, torch.zeros_like(raw_y))
        kap_clean = torch.where(torch.isfinite(kappa), kappa, torch.zeros_like(kappa))
        y_blk = ry[..., : n_blocks * per_b].reshape(*lead, n_blocks, per_b)
        uv_raw = y_blk[..., :-1].reshape(-1, 2, self.block_size, self.block_rank)
        uv_sq, _ = _squash_uv_norm_2e(uv_raw)
        uv = uv_sq.reshape(*lead, n_blocks, 2, self.block_size, self.block_rank)
        g_raw = y_blk[..., -1]  # [..., n_blocks]
        g_sq, _ = _squash_uv_norm_2e(g_raw.reshape(-1, 1, 1, 1))
        g_cos = g_sq.reshape_as(g_raw)
        kap_c = kap_clean.clamp(-0.25, 0.80)
        cap_res = c1_spherical_cap_resonance(g_cos, kap_c)
        dt_gate = (0.35 + 0.95 * cap_res).unsqueeze(-1)
        return uv[..., 0, :, :], uv[..., 1, :, :], dt_gate, g_cos

    def _apply_block_cayley_harmonic(
        self,
        h_target: torch.Tensor,
        signs: torch.Tensor,
        u_blk: torch.Tensor,
        v_blk: torch.Tensor,
        dt_gate: torch.Tensor,
        inverse: bool = False,
    ) -> torch.Tensor:

        if h_target.numel() == 0 or self.block_rank == 0:
            if h_target.numel() == 0:
                return h_target.clone()
            return torch.where(torch.isfinite(h_target), h_target, torch.zeros_like(h_target)).clone()
        lead = h_target.shape[:-1]
        dim = h_target.shape[-1]
        n_blk = dim // self.block_size
        orig_dtype = h_target.dtype
        hf_raw = h_target.detach().float()
        hf = torch.where(torch.isfinite(hf_raw), hf_raw, torch.zeros_like(hf_raw))
        amax_h = hf.abs().amax(dim=-1, keepdim=True)
        need_h = (amax_h > 1e12) | ((amax_h > 0.0) & (amax_h < 1e-12))
        sh1, sh2, iz_h = _pow2_row_scales_2e(amax_h)
        iz_h = iz_h | (hf == 0.0).all(dim=-1, keepdim=True)
        sh1 = torch.where(need_h, sh1, torch.ones_like(sh1))
        sh2 = torch.where(need_h, sh2, torch.ones_like(sh2))
        h_scaled = torch.where(iz_h, torch.zeros_like(hf), (hf * sh1) * sh2)
        h_freq = _fwht64_rademacher_2e_impl(h_scaled, signs, inverse=False)
        h_b = h_freq.reshape(-1, self.block_size)
        ub_raw = u_blk.detach().float()
        vb_raw = v_blk.detach().float()
        dt_raw = (-dt_gate if inverse else dt_gate).detach().float()
        u_b = torch.where(torch.isfinite(ub_raw), ub_raw, torch.zeros_like(ub_raw)).reshape(-1, self.block_size, self.block_rank)
        v_b = torch.where(torch.isfinite(vb_raw), vb_raw, torch.zeros_like(vb_raw)).reshape(-1, self.block_size, self.block_rank)
        dt_b = torch.where(torch.isfinite(dt_raw), dt_raw, torch.zeros_like(dt_raw)).reshape(-1, 1)
        h_rot_b = cayley_woodbury_step(h_b, u_b, v_b, dt_b)
        h_rot = h_rot_b.reshape(*lead, n_blk * self.block_size)
        out_s = _fwht64_rademacher_2e_impl(h_rot, signs, inverse=True)
        fmax_out = torch.finfo(orig_dtype).max
        out = (out_s / sh1) / sh2
        out = torch.where(iz_h, torch.zeros_like(out), out)
        return out.clamp(-fmax_out, fmax_out).to(orig_dtype)

    @torch.no_grad()
    def _halfstep_forward(
        self,
        h_target: torch.Tensor,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        in_pad: int,
        gen_e8: E8SphericalLinear,
        signs: torch.Tensor,
        n_blocks: int,
        kappa: torch.Tensor,
    ) -> torch.Tensor:
        z = self._pad_unit(x_a, x_b, in_pad)
        u, v, dt, _ = self._unpack_factors(gen_e8(z), n_blocks, kappa)
        return self._apply_block_cayley_harmonic(h_target, signs, u, v, dt, inverse=False)

    @torch.no_grad()
    def forward(
        self, h_form: torch.Tensor, h_world: torch.Tensor, bus_ctx: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_form_a, h_form_b = _safe_fanout_2(h_form)
        bus_ctx_w, bus_ctx_f = _safe_fanout_2(bus_ctx)
        hw_mid = self._halfstep_forward(
            h_world, h_form_a, bus_ctx_w, self.in_w_pad, self.gen_w_e8, self.signs_w, self.n_blocks_w, self.cap_kappa_w
        )
        hw_mid_f, hw_mid_out = _safe_fanout_2(hw_mid)
        hf_out = self._halfstep_forward(
            h_form_b, hw_mid_f, bus_ctx_f, self.in_f_pad, self.gen_f_e8, self.signs_f, self.n_blocks_f, self.cap_kappa_f
        )
        return hf_out, hw_mid_out

    @torch.no_grad()
    def invert_mixer(
        self, h_form_end: torch.Tensor, h_world_end: torch.Tensor, bus_ctx: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact closed-form algebraic inverse (`< 1e-6` error, `0` extra parameters, `0` autograd!)."""
        zf = self._pad_unit(h_world_end, bus_ctx, self.in_f_pad)
        uf, vf, dtf, _ = self._unpack_factors(self.gen_f_e8(zf), self.n_blocks_f, self.cap_kappa_f)
        hf_in = self._apply_block_cayley_harmonic(h_form_end, self.signs_f, uf, vf, dtf, inverse=True)

        zw = self._pad_unit(hf_in, bus_ctx, self.in_w_pad)
        uw, vw, dtw, _ = self._unpack_factors(self.gen_w_e8(zw), self.n_blocks_w, self.cap_kappa_w)
        hw_in = self._apply_block_cayley_harmonic(h_world_end, self.signs_w, uw, vw, dtw, inverse=True)
        return hf_in, hw_in

    @torch.no_grad()
    def _halfstep_local_discrepancy(
        self,
        gen_e8: E8SphericalLinear,
        z_cond_2d: torch.Tensor,
        h_in_2d: torch.Tensor,
        h_out_2d: torch.Tensor,
        gh_end_2d: torch.Tensor,
        signs: torch.Tensor,
        n_blocks: int,
        kappa: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes `(dy_gen [N, out_features], grad_z_cond [N, in_features], grad_kappa [n_blocks])`."""
        bs = self.block_size
        rk = self.block_rank
        per_b = 2 * bs * rk + 1
        n_tok = z_cond_2d.shape[0]
        if n_tok == 0:
            return (
                z_cond_2d.new_zeros((0, gen_e8.out_features), dtype=torch.float32),
                z_cond_2d.new_zeros((0, gen_e8.in_features), dtype=torch.float32),
                torch.zeros((n_blocks,), dtype=torch.float32, device=z_cond_2d.device),
            )
        z_c = torch.where(torch.isfinite(z_cond_2d), z_cond_2d, torch.zeros_like(z_cond_2d))
        kap_c_in = torch.where(torch.isfinite(kappa), kappa, torch.zeros_like(kappa))
        raw_y, z_rot, za, ys = gen_e8.forward_cached_for_analytic_bwd(z_c)
        raw_y = torch.where(torch.isfinite(raw_y), raw_y, torch.zeros_like(raw_y))

        if gen_e8._frozen_packed is not None:
            if z_c.device.type == "cuda":
                w_tc = gen_e8._frozen_packed.resolved_w_rot_bf16(z_c.device, gen_e8.lut_e8)
                raw_y_dir = _cuda_tc_gemm_f32(z_rot, w_tc.T, a_is_2e_scaled=False, b_is_bounded=True) / math.sqrt(
                    float(gen_e8.in_features)
                )
            else:
                c_u8, _, _ = gen_e8._frozen_packed.resolved_tensors(z_c.device)
                w_q_rot = gen_e8.lut_e8.to(z_c.device)[c_u8.long()].reshape(
                    gen_e8.out_features, gen_e8.in_features
                )
                raw_y_dir = (z_rot.float() @ w_q_rot.float().T) / math.sqrt(float(gen_e8.in_features))
        else:
            w_q_rot, w_q_bf16, _ = gen_e8._active_crystal()
            if z_c.device.type == "cuda" and w_q_bf16 is not None:
                raw_y_dir = _cuda_tc_gemm_f32(z_rot, w_q_bf16.T, a_is_2e_scaled=False, b_is_bounded=True) / math.sqrt(
                    float(gen_e8.in_features)
                )
            else:
                raw_y_dir = (z_rot.float() @ w_q_rot.float().T) / math.sqrt(float(gen_e8.in_features))
        need_probe = (raw_y.abs().amax() < 1e-12) & (raw_y_dir.abs().amax() > 1e-12)
        raw_y_eff = torch.where(need_probe, raw_y_dir, raw_y)

        u_blk, v_blk, dt_gate, g_cos = self._unpack_factors(raw_y_eff, n_blocks, kap_c_in)

        # Joint Sterbenz-Dekker 2^E row scaling on `(h_in_2d, h_out_2d)` and `gh_end_2d`
        hin_f = torch.where(torch.isfinite(h_in_2d.detach().float()), h_in_2d.detach().float(), 0.0)
        hout_f = torch.where(torch.isfinite(h_out_2d.detach().float()), h_out_2d.detach().float(), 0.0)
        gf = torch.where(torch.isfinite(gh_end_2d.detach().float()), gh_end_2d.detach().float(), 0.0)

        amax_h = torch.maximum(hin_f.abs().amax(dim=-1, keepdim=True), hout_f.abs().amax(dim=-1, keepdim=True))
        e_h, iz_h = _pow2_exp_f32(amax_h)
        iz_h = iz_h | ((hin_f == 0.0).all(dim=-1, keepdim=True) & (hout_f == 0.0).all(dim=-1, keepdim=True))
        need_h = (amax_h > 1e12) | ((amax_h > 0.0) & (amax_h < 1e-12))
        e_h_eff = torch.where(need_h, e_h, torch.zeros_like(e_h))

        hin_s = torch.where(iz_h, torch.zeros_like(hin_f), _scale_by_pow2_2step(hin_f, -e_h_eff))
        hout_s = torch.where(iz_h, torch.zeros_like(hout_f), _scale_by_pow2_2step(hout_f, -e_h_eff))
        h_mid_s = _fwht64_rademacher_2e_impl(0.5 * hin_s + 0.5 * hout_s, signs, inverse=False)

        amax_g = gf.abs().amax(dim=-1, keepdim=True)
        e_g, iz_g = _pow2_exp_f32(amax_g)
        iz_g = iz_g | (gf == 0.0).all(dim=-1, keepdim=True)
        need_g = (amax_g > 1e12) | ((amax_g > 0.0) & (amax_g < 1e-12))
        e_g_eff = torch.where(need_g, e_g, torch.zeros_like(e_g))
        gf_s = torch.where(iz_g, torch.zeros_like(gf), _scale_by_pow2_2step(gf, -e_g_eff))
        gh_s = _fwht64_rademacher_2e_impl(gf_s, signs, inverse=False)

        hb = h_mid_s.reshape(n_tok, n_blocks, bs)
        eb = gh_s.reshape(n_tok, n_blocks, bs)

        vt_h = torch.einsum("nbd,nbdr->nbr", hb, v_blk)
        ut_h = torch.einsum("nbd,nbdr->nbr", hb, u_blk)
        vt_e = torch.einsum("nbd,nbdr->nbr", eb, v_blk)
        ut_e = torch.einsum("nbd,nbdr->nbr", eb, u_blk)

        du_s = -dt_gate.unsqueeze(-1) * (
            eb.unsqueeze(-1) * vt_h.unsqueeze(-2) - hb.unsqueeze(-1) * vt_e.unsqueeze(-2)
        )
        dv_s = dt_gate.unsqueeze(-1) * (
            eb.unsqueeze(-1) * ut_h.unsqueeze(-2) - hb.unsqueeze(-1) * ut_e.unsqueeze(-2)
        )

        # Gate scalar discrepancy `dg` + `grad_kappa` (computed at unit scale, combined via 2^E!)
        omega_h = torch.einsum("nbdr,nbr->nbd", v_blk, ut_h) - torch.einsum("nbdr,nbr->nbd", u_blk, vt_h)
        d_dt_s = (eb * omega_h).sum(dim=-1)  # [N, n_blocks]
        kap_c = kap_c_in.clamp(-0.25, 0.80).unsqueeze(0)
        dc = (g_cos - kap_c).clamp(min=0.0)
        w_k = (1.0 - kap_c).clamp(min=0.08)
        w2 = w_k * w_k
        denom_c1 = (w2 + dc * dc).square() + 1e-12
        y_blk = raw_y[:, : n_blocks * per_b].reshape(n_tok, n_blocks, per_b)
        g_raw = y_blk[:, :, -1]
        _, inv_1p_g = _squash_uv_norm_2e(g_raw.reshape(-1, 1, 1, 1))
        inv_1p_g = inv_1p_g.reshape_as(g_raw)
        dg_raw_s = 0.95 * d_dt_s * (2.0 * dc * w2) / denom_c1 * (inv_1p_g * inv_1p_g * inv_1p_g)

        e_row = e_h_eff + e_g_eff  # [N, 1]
        iz_row = iz_h | iz_g       # [N, 1]
        fmax_f32 = torch.finfo(torch.float32).max

        g_kap_rows_s = 0.95 * d_dt_s * (2.0 * dc * w_k * (dc - w_k) / denom_c1)
        valid_row = ~iz_row.squeeze(-1)
        has_valid = valid_row.any()
        e_row_1d = e_row.squeeze(-1)
        e_kap_max = torch.where(has_valid, torch.where(valid_row, e_row_1d, -100000).amax(), 0)
        d_e_kap = torch.where(valid_row, e_row_1d - e_kap_max, 0)
        g_kap_aligned = torch.where(
            valid_row.unsqueeze(-1),
            _scale_by_pow2_3step(g_kap_rows_s, d_e_kap.unsqueeze(-1)),
            0.0,
        )
        grad_kappa = torch.where(
            has_valid,
            _scale_by_pow2_3step(g_kap_aligned.mean(dim=0), e_kap_max).clamp(-fmax_f32, fmax_f32),
            0.0,
        )

        # Propagate `(du_s, dv_s)` through `uv_raw / sqrt(1 + ||uv_raw||^2)` at unit scale
        uv_raw = y_blk[:, :, :-1].reshape(n_tok * n_blocks, 2, bs, rk)
        uv_unit_f, inv_1p_f = _squash_uv_norm_2e(uv_raw)
        uv_unit = uv_unit_f.reshape(n_tok, n_blocks, 2, bs, rk)
        inv_1p = inv_1p_f.reshape(n_tok, n_blocks, 2, 1, rk)
        duv_s = torch.stack((du_s, dv_s), dim=2)
        duv_raw_s = inv_1p * (duv_s - (uv_unit * duv_s).sum(dim=-2, keepdim=True) * uv_unit)

        dy_full_s = torch.zeros_like(raw_y)
        dy_blk_s = torch.cat((duv_raw_s.reshape(n_tok, n_blocks, 2 * bs * rk), dg_raw_s.unsqueeze(-1)), dim=-1)
        dy_full_s[:, : n_blocks * per_b] = dy_blk_s.reshape(n_tok, n_blocks * per_b)

        # Compute `grad_z` at unit scale (prevents tangent-dot overflow) and unscale both by `2^{e_h + e_g}`
        grad_z_s = gen_e8.accumulate_analytic_bwd(dy_full_s, z_c, z_rot, za, ys)
        grad_z_s = grad_z_s - (grad_z_s * z_c).sum(dim=-1, keepdim=True) * z_c

        dy_full = torch.where(
            iz_row, torch.zeros_like(dy_full_s), _scale_by_pow2_3step(dy_full_s, e_row)
        ).clamp(-fmax_f32, fmax_f32)
        grad_z = torch.where(
            iz_row, torch.zeros_like(grad_z_s), _scale_by_pow2_3step(grad_z_s, e_row)
        ).clamp(-fmax_f32, fmax_f32)
        return dy_full, grad_z, grad_kappa

    @torch.no_grad()
    def invert_and_local_credit(
        self,
        h_form_end: torch.Tensor,
        h_world_end: torch.Tensor,
        ghf_end: torch.Tensor,
        ghw_end: torch.Tensor,
        bus_ctx: torch.Tensor,
    ) -> Dict[str, Any]:
        """Exact `torch.no_grad()` reversal + local `Zero-STE` discrepancies for `gen_f_e8` & `gen_w_e8`."""
        assert not torch.is_grad_enabled()
        lead = h_form_end.shape[:-1]
        n_tot = int(h_form_end.numel() // self.d_form)

        hf_e = h_form_end.detach().float().reshape(n_tot, self.d_form)
        hw_e = h_world_end.detach().float().reshape(n_tot, self.d_world)
        ghf_0 = ghf_end.detach().float().reshape(n_tot, self.d_form)
        ghw_0 = ghw_end.detach().float().reshape(n_tot, self.d_world)
        bc = bus_ctx.detach().float().reshape(n_tot, self.d_bus)

        if n_tot == 0 or ghf_0.numel() == 0:
            return {
                "hf_in": h_form_end.detach().float().clone(),
                "hw_in": h_world_end.detach().float().clone(),
                "ghf_in": torch.zeros_like(ghf_end, dtype=torch.float32),
                "ghw_in": torch.zeros_like(ghw_end, dtype=torch.float32),
                "grad_bus": torch.zeros_like(bus_ctx, dtype=torch.float32),
                "pair_f": (bc.new_empty((0, self.in_f_pad)), bc.new_empty((0, self.gen_f_e8.out_features))),
                "pair_w": (bc.new_empty((0, self.in_w_pad)), bc.new_empty((0, self.gen_w_e8.out_features))),
                "g_kap_f": torch.zeros_like(self.cap_kappa_f),
                "g_kap_w": torch.zeros_like(self.cap_kappa_w),
            }

        fmax_f32 = torch.finfo(torch.float32).max
        hf_e = torch.where(torch.isfinite(hf_e), hf_e, torch.zeros_like(hf_e))
        hw_e = torch.where(torch.isfinite(hw_e), hw_e, torch.zeros_like(hw_e))
        bc = torch.where(torch.isfinite(bc), bc, torch.zeros_like(bc))
        ghf_0_c = torch.where(torch.isfinite(ghf_0), ghf_0, torch.zeros_like(ghf_0))
        ghw_0_c = torch.where(torch.isfinite(ghw_0), ghw_0, torch.zeros_like(ghw_0))
        amax_g = torch.maximum(ghf_0_c.abs().amax(), ghw_0_c.abs().amax())
        need_g = (amax_g > 1e12) | ((amax_g > 0.0) & (amax_g < 1e-12))
        sg1, sg2, is_zg = _pow2_row_scales_2e(amax_g)
        sg1 = torch.where(need_g, sg1, torch.ones_like(sg1))
        sg2 = torch.where(need_g, sg2, torch.ones_like(sg2))
        is_zg = is_zg | ((ghf_0_c == 0.0).all() & (ghw_0_c == 0.0).all())
        ghf = (ghf_0_c * sg1) * sg2
        ghw = (ghw_0_c * sg1) * sg2

        # 1. Reverse step 2 (`h_form`)
        zf = self._pad_unit(hw_e, bc, self.in_f_pad)
        uf, vf, dtf, _ = self._unpack_factors(self.gen_f_e8(zf), self.n_blocks_f, self.cap_kappa_f)
        hf_in = self._apply_block_cayley_harmonic(hf_e, self.signs_f, uf, vf, dtf, inverse=True)
        ghf_in = self._apply_block_cayley_harmonic(ghf, self.signs_f, uf, vf, dtf, inverse=True)
        dy_f, gz_f, g_kap_f = self._halfstep_local_discrepancy(
            self.gen_f_e8, zf, hf_in, hf_e, ghf, self.signs_f, self.n_blocks_f, self.cap_kappa_f
        )
        ghw_tot = (ghw + gz_f[:, : self.d_world]).clamp(-fmax_f32, fmax_f32)
        gbus_f = gz_f[:, self.d_world : self.d_world + self.d_bus]

        # 2. Reverse step 1 (`h_world`)
        zw = self._pad_unit(hf_in, bc, self.in_w_pad)
        uw, vw, dtw, _ = self._unpack_factors(self.gen_w_e8(zw), self.n_blocks_w, self.cap_kappa_w)
        hw_in = self._apply_block_cayley_harmonic(hw_e, self.signs_w, uw, vw, dtw, inverse=True)
        ghw_in = self._apply_block_cayley_harmonic(ghw_tot, self.signs_w, uw, vw, dtw, inverse=True)
        dy_w, gz_w, g_kap_w = self._halfstep_local_discrepancy(
            self.gen_w_e8, zw, hw_in, hw_e, ghw_tot, self.signs_w, self.n_blocks_w, self.cap_kappa_w
        )
        ghf_in = (ghf_in + gz_w[:, : self.d_form]).clamp(-fmax_f32, fmax_f32)
        gbus_tot = (gbus_f + gz_w[:, self.d_form : self.d_form + self.d_bus]).clamp(-fmax_f32, fmax_f32)

        def _unsc_f(t: torch.Tensor) -> torch.Tensor:
            fmax = torch.finfo(t.dtype).max
            return torch.where(is_zg, torch.zeros_like(t), (t.float() / sg1) / sg2).clamp(-fmax, fmax).to(t.dtype)

        return {
            "hf_in": hf_in.reshape(*lead, self.d_form),
            "hw_in": hw_in.reshape(*lead, self.d_world),
            "ghf_in": _unsc_f(ghf_in).reshape(*lead, self.d_form),
            "ghw_in": _unsc_f(ghw_in).reshape(*lead, self.d_world),
            "grad_bus": _unsc_f(gbus_tot).reshape(*lead, self.d_bus),
            "pair_f": (zf, _unsc_f(dy_f)),
            "pair_w": (zw, _unsc_f(dy_w)),
            "g_kap_f": _unsc_f(g_kap_f),
            "g_kap_w": _unsc_f(g_kap_w),
        }


# ==============================================================================
# 3. LOCAL BLOCK-64 KALMAN + CUMULATIVE NULLSPACE `E_8` UPDATER (`D1=B` + `V1`)
# ==============================================================================


class Block64KalmanE8Updater:
    """Maintains `O(I * 64)` Block-64 input precision & updates `E8SphericalLinear` in `no_grad` (`Zero-STE`).

    Includes `V1`-validated Cumulative Nullspace Precision (`cum_cov_blocks`): protects consolidated past
    domains via `P_perp = eps * (eps * I + G_past)^{-1}` with `0.0%` manual cap freezing, and automatically
    switches to `2-bit` ternary scar-only SVD updates when `layer` is bound to a shared `1.000 bpw` E8 crystal!

    Physical & numerical transparency (`AGENTS.md` §1):
      - Every forward pass and symplectic inversion reads strictly from the quantized `1.000 bpw` `E_8` crystal
        + `2-bit` ternary scars (`0` STE, `0.000000` export shock).
      - During training, `layer.weight_sphere` acts explicitly as the continuous geodesic phase accumulator on
        `S^{I-1}` (`mom_buf` tangent velocity) so sub-Voronoi steps (`lr < 0.12 rad`) cross `E_8` cell walls
        smoothly before `weight_sphere` is discarded at `.sfield.scar` export.
    """

    def __init__(self, layer: E8SphericalLinear, ema_alpha: float = 0.08, ridge: float = 0.015) -> None:
        self.layer = layer
        self.ema_alpha = float(ema_alpha)
        self.ridge = float(ridge)
        n_blk = layer.in_features // 64
        dev = layer.signs.device
        self.n_blk = n_blk
        self.cov_blocks = torch.zeros((n_blk, 64, 64), device=dev, dtype=torch.float32)
        self.cum_cov_blocks: Optional[torch.Tensor] = None
        self.nullspace_eps: float = 0.02
        self.mom_buf = torch.zeros_like(layer.weight_sphere) if layer.weight_sphere is not None else None
        self.row_act_ema: Optional[torch.Tensor] = None
        self.scar_delta_buf: Optional[torch.Tensor] = None
        self.step_count = 0

    @torch.no_grad()
    def consolidate_domain_precision_(self, x_domain: Optional[torch.Tensor] = None, nullspace_eps: float = 0.02) -> None:
        """Records non-forgetting Block-64 covariance `G_past` (`0%` cap freeze, `O(I * 64)` constant memory!)."""
        dev = self.layer.signs.device
        eps_n = float(nullspace_eps)
        if not math.isfinite(eps_n) or eps_n <= 0.0:
            eps_n = 0.02
        self.nullspace_eps = eps_n
        if self.layer.in_features == 0 or self.n_blk == 0:
            return
        if x_domain is not None:
            xf = x_domain.detach().reshape(-1, self.layer.in_features).float().to(dev)
            xf = torch.where(torch.isfinite(xf), xf, torch.zeros_like(xf))
            n_tok = xf.shape[0]
            if n_tok == 0:
                add_cov = torch.zeros((self.n_blk, 64, 64), device=dev, dtype=torch.float32)
            else:
                xf_s, e_xf, iz_xf = _scale_global_2e(xf)
                xb_s = xf_s.reshape(n_tok, self.n_blk, 64).permute(1, 0, 2)
                add_cov_s = torch.bmm(xb_s.transpose(1, 2), xb_s) / float(n_tok)
                add_cov = torch.where(
                    iz_xf,
                    torch.zeros_like(add_cov_s),
                    _scale_by_pow2_2step(add_cov_s, (2 * e_xf).clamp(-90, 80)),
                )
        else:
            if self.cov_blocks.device != dev:
                self.cov_blocks = self.cov_blocks.to(dev)
            add_cov = self.cov_blocks.float().clone()
            add_cov = torch.where(torch.isfinite(add_cov), add_cov, torch.zeros_like(add_cov))

        # Bound only high-variance blocks (`mean_diag > 2.0`); NEVER amplify unobserved/near-zero blocks!
        mean_diag = torch.diagonal(add_cov, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1)
        scale_add = torch.where(mean_diag > 2.0, 2.0 / mean_diag.clamp(min=1e-12), torch.ones_like(mean_diag))
        add_norm = add_cov * scale_add
        add_norm = torch.where(torch.isfinite(add_norm), add_norm, torch.zeros_like(add_norm))

        if self.cum_cov_blocks is None or self.cum_cov_blocks.device != dev:
            self.cum_cov_blocks = add_norm.clone()
        else:
            cum_cur = torch.where(
                torch.isfinite(self.cum_cov_blocks), self.cum_cov_blocks, torch.zeros_like(self.cum_cov_blocks)
            )
            comb = cum_cur + add_norm
            c_diag = torch.diagonal(comb, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1)
            scale_c = torch.where(c_diag > 2.0, 2.0 / c_diag.clamp(min=1e-12), torch.ones_like(c_diag))
            cum_next = comb * scale_c
            self.cum_cov_blocks = torch.where(torch.isfinite(cum_next), cum_next, torch.zeros_like(cum_next))
        if self.mom_buf is not None:
            self.mom_buf.zero_()

    @torch.no_grad()
    def step_local_(
        self,
        x_in: torch.Tensor,
        local_out_discrepancy: torch.Tensor,
        lr: float = 2.0e-2,
        surprise_weights: Optional[torch.Tensor] = None,
        heal_every: int = 5,
    ) -> None:
        """Applies local Block-64 Kalman whitened retraction + closed-form `SVD` scar healing (`0` `backward()`!)."""
        self.step_local_batch_(
            [(x_in, local_out_discrepancy)],
            lr=lr,
            surprise_weights=surprise_weights,
            heal_every=heal_every,
        )

    @torch.no_grad()
    def step_local_batch_(
        self,
        pairs: List[Tuple[torch.Tensor, torch.Tensor]],
        lr: float = 2.0e-2,
        surprise_weights: Optional[torch.Tensor] = None,
        heal_every: int = 5,
    ) -> None:
        """Chunk-safe batched local Block-64 Kalman whitened retraction across `(x_in, dy)` pairs (`0` syncs!)."""
        assert not torch.is_grad_enabled()
        if self.layer._frozen_packed is not None or not pairs or float(lr) <= 0.0:
            return
        if self.layer.out_features == 0 or self.layer.in_features == 0:
            return

        in_f = self.layer.in_features
        out_f = self.layer.out_features
        dev = pairs[0][0].device
        if self.cov_blocks.device != dev:
            self.cov_blocks = self.cov_blocks.to(dev)
            if self.cum_cov_blocks is not None:
                self.cum_cov_blocks = self.cum_cov_blocks.to(dev)

        clean_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        tot_tok = 0
        for x_p, dy_p in pairs:
            xf_p = x_p.detach().reshape(-1, in_f).float()
            dyf_p = dy_p.detach().reshape(-1, out_f).float()
            n_p = xf_p.shape[0]
            if n_p == 0:
                continue
            xf_p = torch.where(torch.isfinite(xf_p), xf_p, 0.0)
            dyf_p = torch.where(torch.isfinite(dyf_p), dyf_p, 0.0)
            clean_pairs.append((xf_p, dyf_p))
            tot_tok += n_p
        if tot_tok == 0 or not clean_pairs:
            return

        has_sw = torch.ones((), dtype=torch.bool, device=dev)
        if surprise_weights is not None:
            sw_flat = surprise_weights.detach().reshape(-1, 1).float().to(dev).clamp(min=0.0)
            sw_sum = sw_flat.sum()
            has_sw = sw_sum >= 1e-6
            sw_norm = torch.where(has_sw, sw_flat * (float(sw_flat.shape[0]) / sw_sum.clamp(min=1e-6)), 0.0)
            scaled_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for xf_p, dyf_p in clean_pairs:
                if dyf_p.shape[0] == sw_norm.shape[0]:
                    scaled_pairs.append((xf_p, dyf_p * sw_norm))
                else:
                    scaled_pairs.append((xf_p, dyf_p))
            clean_pairs = scaled_pairs

        amax_x = torch.zeros((), dtype=torch.float32, device=dev)
        amax_dy = torch.zeros((), dtype=torch.float32, device=dev)
        for xf_p, dyf_p in clean_pairs:
            amax_x = torch.maximum(amax_x, xf_p.abs().amax())
            amax_dy = torch.maximum(amax_dy, dyf_p.abs().amax())

        e_xf, iz_xf = _pow2_exp_f32(amax_x)
        e_dy, iz_dy = _pow2_exp_f32(amax_dy)
        iz_xf = iz_xf | (amax_x <= 0.0)
        iz_dy = iz_dy | (amax_dy <= 0.0)

        batch_cov_s = torch.zeros((self.n_blk, 64, 64), dtype=torch.float32, device=dev)
        g_raw_s = torch.zeros((out_f, in_f), dtype=torch.float32, device=dev)
        tok_chunk = 4096
        inv_tot_tok = 1.0 / float(max(1, tot_tok))

        for xf_p, dyf_p in clean_pairs:
            n_p = xf_p.shape[0]
            for t0 in range(0, n_p, tok_chunk):
                t1 = min(n_p, t0 + tok_chunk)
                xc = xf_p[t0:t1]
                dc = dyf_p[t0:t1]
                xc_s = torch.where(iz_xf, 0.0, _scale_by_pow2_2step(xc, -e_xf))
                dc_s = torch.where(iz_dy, 0.0, _scale_by_pow2_2step(dc, -e_dy))
                xb_s = xc_s.reshape(t1 - t0, self.n_blk, 64).permute(1, 0, 2)
                if dev.type == "cuda" and (t1 - t0) >= 256:
                    tc_dt = _cuda_tc_dtype(dev)
                    if tc_dt == torch.float16:
                        xb_tc = (xb_s * 0.25).clamp(-4096.0, 4096.0).half()
                        batch_cov_s.add_(torch.bmm(xb_tc.transpose(1, 2), xb_tc).float(), alpha=inv_tot_tok * 16.0)
                    else:
                        xb_tc = xb_s.to(tc_dt)
                        batch_cov_s.add_(torch.bmm(xb_tc.transpose(1, 2), xb_tc).float(), alpha=inv_tot_tok)
                    g_raw_s.add_(_cuda_tc_outer_f32(dc_s, xc_s), alpha=inv_tot_tok)
                else:
                    batch_cov_s.add_(torch.bmm(xb_s.transpose(1, 2), xb_s), alpha=inv_tot_tok)
                    g_raw_s.add_(dc_s.T @ xc_s, alpha=inv_tot_tok)

        e_cov = (2 * e_xf).clamp(-90, 80)
        batch_cov = torch.where(iz_xf, 0.0, _scale_by_pow2_2step(batch_cov_s, e_cov))
        self._update_from_cov_and_grad_(
            batch_cov=batch_cov,
            g_raw_s=g_raw_s,
            e_g_tot=e_dy + e_xf,
            iz_g_tot=iz_xf | iz_dy | (~has_sw),
            has_sw=has_sw,
            n_pairs_eff=len(clean_pairs),
            lr=lr,
            heal_every=heal_every,
        )

    @torch.no_grad()
    def step_local_from_accum_(
        self,
        cov_s: torch.Tensor,
        cov_exp: torch.Tensor,
        g_s: torch.Tensor,
        g_exp: torch.Tensor,
        has_sw: torch.Tensor,
        tot_tok: int,
        lr: float = 2.0e-2,
        heal_every: int = 5,
    ) -> None:
        """Applies Block-64 Kalman retraction from streaming `StreamingE8Accum` accumulators (`0` syncs)."""
        assert not torch.is_grad_enabled()
        if self.layer._frozen_packed is not None or tot_tok <= 0:
            return
        if self.layer.out_features == 0 or self.layer.in_features == 0:
            return
        dev = cov_s.device
        if self.cov_blocks.device != dev:
            self.cov_blocks = self.cov_blocks.to(dev)
            if self.cum_cov_blocks is not None:
                self.cum_cov_blocks = self.cum_cov_blocks.to(dev)
        inv_tot = 1.0 / float(max(1, tot_tok))
        cov_norm, e_c_loc, iz_c = _scale_global_2e(cov_s * inv_tot)
        e_cov = (cov_exp + e_c_loc).clamp(-90, 80)
        batch_cov = torch.where(iz_c | (~has_sw), 0.0, _scale_by_pow2_2step(cov_norm, e_cov))
        g_norm, e_g_loc, iz_g = _scale_global_2e(g_s * inv_tot)
        self._update_from_cov_and_grad_(
            batch_cov=batch_cov,
            g_raw_s=g_norm,
            e_g_tot=g_exp + e_g_loc,
            iz_g_tot=iz_g | (~has_sw),
            has_sw=has_sw,
            n_pairs_eff=1,
            lr=lr,
            heal_every=heal_every,
        )

    @torch.no_grad()
    def _update_from_cov_and_grad_(
        self,
        batch_cov: torch.Tensor,
        g_raw_s: torch.Tensor,
        e_g_tot: torch.Tensor,
        iz_g_tot: torch.Tensor,
        has_sw: torch.Tensor,
        n_pairs_eff: int,
        lr: float,
        heal_every: int,
    ) -> None:
        in_f = self.layer.in_features
        out_f = self.layer.out_features
        dev = batch_cov.device
        self.cov_blocks.copy_(torch.where(torch.isfinite(self.cov_blocks), self.cov_blocks, 0.0))
        alpha_eff = 1.0 - (1.0 - self.ema_alpha) ** max(1, int(n_pairs_eff))
        alpha_t = torch.where(has_sw, alpha_eff, 0.0)
        self.cov_blocks.copy_((1.0 - alpha_t) * self.cov_blocks + alpha_t * batch_cov)

        eye64 = torch.eye(64, device=dev, dtype=torch.float32).unsqueeze(0)
        amax_c = self.cov_blocks.abs().amax(dim=(-2, -1), keepdim=True)
        eff_ridge = torch.clamp(amax_c * 1e-5, min=self.ridge)
        a_mat = self.cov_blocks + eff_ridge * eye64
        need_a = amax_c > 1e12
        s1_a, s2_a, _ = _pow2_row_scales_2e(amax_c)
        s1_eff = torch.where(need_a, s1_a, 1.0)
        s2_eff = torch.where(need_a, s2_a, 1.0)
        a_scaled = (a_mat * s1_eff) * s2_eff

        fmax_f32 = float(torch.finfo(torch.float32).max)
        g_raw = torch.where(
            iz_g_tot,
            0.0,
            _scale_by_pow2_3step(g_raw_s, e_g_tot).clamp(-fmax_f32, fmax_f32),
        )
        g_blk_s = g_raw_s.reshape(out_f, self.n_blk, 64).permute(1, 2, 0)  # [B64, 64, O]
        if dev.type in ("cuda", "mps"):
            a_safe = torch.where(torch.isfinite(a_scaled), a_scaled, eye64)
            g_safe = torch.where(torch.isfinite(g_blk_s), g_blk_s, 0.0)
            g_white_s = torch.bmm(_halley_spd_inv_direct(a_safe + 1e-6 * eye64, eye64, n_steps=8), g_safe)
        else:
            try:
                g_white_s = torch.linalg.solve(a_scaled, g_blk_s)
                if not torch.isfinite(g_white_s).all():
                    raise RuntimeError("non-finite solve output")
            except RuntimeError:
                a_safe = torch.where(torch.isfinite(a_scaled), a_scaled, eye64)
                g_safe = torch.where(torch.isfinite(g_blk_s), g_blk_s, 0.0)
                g_white_s = torch.bmm(_halley_spd_inv_direct(a_safe + 1e-6 * eye64, eye64, n_steps=8), g_safe)
        g_white = _scale_by_pow2_3step((g_white_s * s1_eff) * s2_eff, e_g_tot).clamp(-1e30, 1e30)
        grad_local = g_white.permute(2, 0, 1).reshape(out_f, in_f)
        grad_local = torch.where(iz_g_tot | (~torch.isfinite(grad_local)), 0.0, grad_local)

        g_s, e_g, iz_g = _scale_rows_2e(grad_local)
        rms_s = torch.sqrt((g_s * g_s).mean(dim=-1))
        row_rms = torch.where(
            iz_g.squeeze(-1),
            0.0,
            _scale_by_pow2_2step(rms_s.unsqueeze(-1), e_g).squeeze(-1),
        )
        if self.row_act_ema is None or self.row_act_ema.device != dev:
            self.row_act_ema = torch.where(has_sw, row_rms.clone(), torch.zeros_like(row_rms))
        else:
            ema_upd = 0.85 * self.row_act_ema + 0.15 * row_rms
            self.row_act_ema.copy_(torch.where(has_sw, ema_upd, self.row_act_ema))

        # Shared-Crystal `MoS` Specialist Mode (`weight_sphere is None` -> update `2-bit` ternary scars only!)
        is_shared_crystal = getattr(self.layer, "_shared_crystal_source", None) is not None
        if self.layer.weight_sphere is None or is_shared_crystal:
            if (
                self.layer.scar_rank > 0
                and self.layer.a_scar is not None
                and self.layer.b_scar is not None
                and self.layer.gamma_scar is not None
            ):
                gam_cur = self.layer.gamma_scar.detach().float()
                self.layer.gamma_scar.copy_(torch.where(torch.isfinite(gam_cur), gam_cur, 0.0).to(self.layer.gamma_scar.dtype))
                b_fb = build_harmonic_unit_frame(out_f, self.layer.scar_rank, phase_seed=211, device=self.layer.b_scar.device)
                self.layer.b_scar.copy_(
                    torch.where(torch.isfinite(self.layer.b_scar), self.layer.b_scar.float(), b_fb).to(self.layer.b_scar.dtype)
                )
                a_fb = build_harmonic_unit_frame(self.layer.scar_rank, in_f, phase_seed=223, device=self.layer.a_scar.device)
                self.layer.a_scar.copy_(
                    torch.where(torch.isfinite(self.layer.a_scar), self.layer.a_scar.float(), a_fb).to(self.layer.a_scar.dtype)
                )
                if self.scar_delta_buf is None or self.scar_delta_buf.device != dev:
                    self.scar_delta_buf = torch.zeros(out_f, in_f, device=dev, dtype=torch.float32)
                self.scar_delta_buf.copy_(torch.where(torch.isfinite(self.scar_delta_buf), self.scar_delta_buf, 0.0))
                lr_f = float(lr)
                if not math.isfinite(lr_f):
                    lr_f = 0.0
                self.scar_delta_buf.add_(grad_local, alpha=-lr_f * 8.0)
                self.scar_delta_buf.copy_(
                    torch.where(torch.isfinite(self.scar_delta_buf), self.scar_delta_buf, 0.0).clamp(-1e30, 1e30)
                )
                sd_s, e_sd, iz_sd = _scale_global_2e(self.scar_delta_buf)
                sd_s = torch.where(torch.isfinite(sd_s), sd_s, 0.0)
                r = min(self.layer.scar_rank, out_f, in_f)
                if r > 0:
                    if dev.type in ("cuda", "mps") and min(out_f, in_f) > 64:
                        k_sub = min(2 * r + 4, out_f, in_f)
                        v_q = _qr_orthonormal_cols_safe(
                            build_harmonic_unit_frame(k_sub, in_f, phase_seed=577, device=dev).T
                        )
                        for _ in range(2):
                            u_q = _qr_orthonormal_cols_safe(sd_s @ v_q)
                            v_q = _qr_orthonormal_cols_safe(sd_s.T @ u_q)
                        u_svd, s_svd, vh_sub = _top_r_svd_small_safe(sd_s @ v_q, r)
                        vh_svd = vh_sub @ v_q.T
                    elif dev.type in ("cuda", "mps"):
                        u_svd, s_svd, vh_svd = _top_r_svd_small_safe(sd_s, r)
                    else:
                        u_svd, s_svd, vh_svd = svd_reduced_safe(sd_s)
                    s_sq = torch.sqrt(s_svd[:r].clamp(min=1e-8))
                    b_dir = u_svd[:, :r] * s_sq.unsqueeze(0)
                    a_dir = s_sq.unsqueeze(1) * vh_svd[:r, :]
                    if r < self.layer.scar_rank:
                        pad_b = torch.zeros(out_f, self.layer.scar_rank - r, device=dev, dtype=torch.float32)
                        pad_a = torch.zeros(self.layer.scar_rank - r, in_f, device=dev, dtype=torch.float32)
                        b_dir = torch.cat((b_dir, pad_b), dim=1)
                        a_dir = torch.cat((a_dir, pad_a), dim=0)
                    b_new = project_rows_to_unit_sphere(b_dir).to(device=self.layer.b_scar.device, dtype=self.layer.b_scar.dtype)
                    a_new = project_rows_to_unit_sphere(a_dir).to(device=self.layer.a_scar.device, dtype=self.layer.a_scar.dtype)
                    self.layer.b_scar.copy_(torch.where(iz_sd, self.layer.b_scar, b_new))
                    self.layer.a_scar.copy_(torch.where(iz_sd, self.layer.a_scar, a_new))
                    _, ai8 = quantize_ternary_pure(self.layer.a_scar)
                    _, bi8 = quantize_ternary_pure(self.layer.b_scar)
                    af, bf = ai8.to(device=dev, dtype=torch.float32), bi8.to(device=dev, dtype=torch.float32)
                    denom_t = ((bf.T @ bf) * (af @ af.T)).sum() / float(in_f * self.layer.scar_rank)
                    numer_s_t = ((bf.T @ sd_s) * af).sum() / math.sqrt(float(in_f * self.layer.scar_rank))
                    numer_t = _scale_by_pow2_3step(numer_s_t, e_sd).clamp(-fmax_f32, fmax_f32)
                    gam_cand = (numer_t / denom_t.clamp(min=1e-8)).clamp(-fmax_f32, fmax_f32)
                    ok_gam = (~iz_sd) & (denom_t > 1e-8) & torch.isfinite(gam_cand)
                    self.layer.gamma_scar.copy_(
                        torch.where(ok_gam, gam_cand, self.layer.gamma_scar.detach().float()).to(self.layer.gamma_scar.dtype)
                    )
                self.layer._cached_nograd_key = None
            return

        if self.mom_buf is None or self.mom_buf.device != dev:
            self.mom_buf = torch.zeros_like(self.layer.weight_sphere)
        self.mom_buf.copy_(torch.where(torch.isfinite(self.mom_buf), self.mom_buf, 0.0))

        w_u = project_rows_to_unit_sphere(self.layer.weight_sphere)
        g_perp = grad_local - (grad_local * w_u).sum(dim=-1, keepdim=True) * w_u
        m_next = 0.88 * self.mom_buf + g_perp
        m_next = m_next - (m_next * w_u).sum(dim=-1, keepdim=True) * w_u
        m_next = m_next.clamp(-1e30, 1e30)
        self.mom_buf.copy_(torch.where(has_sw, m_next, self.mom_buf))
        look = g_perp + 0.88 * self.mom_buf
        look_s, _, iz_look = _scale_global_2e(look)
        u_orth_raw = _newton_schulz_orthogonalize(look_s, steps=5)
        u_orth = torch.where(iz_look | (~has_sw), 0.0, u_orth_raw)

        # Normalize row directions to unit length BEFORE `V1` nullspace projection (`0` step-norm collapse!)
        u_orth.sub_((u_orth * w_u).sum(dim=-1, keepdim=True) * w_u)
        r_nrm = torch.linalg.vector_norm(u_orth, ord=2, dim=-1, keepdim=True)
        u_unit = torch.where(r_nrm > 1e-8, u_orth / r_nrm.clamp(min=1e-8), 0.0)

        # Optional `V1` Cumulative Nullspace Projection `P_perp = eps * (eps * I + G_past)^{-1}` (`0%` cap freeze!)
        if self.cum_cov_blocks is not None:
            eps_n = float(self.nullspace_eps)
            if not math.isfinite(eps_n) or eps_n <= 0.0:
                eps_n = 0.02
            cum_f = torch.where(torch.isfinite(self.cum_cov_blocks.float()), self.cum_cov_blocks.float(), 0.0)
            amax_cum = cum_f.abs().amax(dim=(-2, -1), keepdim=True)
            eff_eps = torch.clamp(amax_cum * 1e-5, min=eps_n)
            n_mat = cum_f + eff_eps * eye64
            need_n = amax_cum > 1e12
            s1_n, s2_n, _ = _pow2_row_scales_2e(amax_cum)
            s1_ne = torch.where(need_n, s1_n, 1.0)
            s2_ne = torch.where(need_n, s2_n, 1.0)
            n_scaled = (n_mat * s1_ne) * s2_ne
            ub = u_unit.reshape(out_f, self.n_blk, 64).permute(1, 2, 0)  # [B64, 64, O]
            if dev.type in ("cuda", "mps"):
                n_safe = torch.where(torch.isfinite(n_scaled), n_scaled, eye64)
                ub_safe = torch.where(torch.isfinite(ub), ub, 0.0)
                ub_proj_s = torch.bmm(_halley_spd_inv_direct(n_safe, eye64, n_steps=9), ub_safe)
            else:
                try:
                    ub_proj_s = torch.linalg.solve(n_scaled, ub)
                    if not torch.isfinite(ub_proj_s).all():
                        raise RuntimeError("non-finite solve output")
                except RuntimeError:
                    n_safe = torch.where(torch.isfinite(n_scaled), n_scaled, eye64)
                    ub_safe = torch.where(torch.isfinite(ub), ub, 0.0)
                    ub_proj_s = torch.bmm(_halley_spd_inv_direct(n_safe, eye64, n_steps=9), ub_safe)
            ub_proj = (eps_n * s1_ne * s2_ne) * ub_proj_s
            u_step = ub_proj.permute(2, 0, 1).reshape(out_f, in_f)
            u_step = torch.where(torch.isfinite(u_step), u_step, 0.0)
            u_step.sub_((u_step * w_u).sum(dim=-1, keepdim=True) * w_u)
            step_vec = -float(lr) * u_step
        else:
            step_vec = -float(lr) * u_unit

        w_next = riemannian_exp_retract_2d(w_u, step_vec)
        self.layer.weight_sphere.copy_(torch.where(has_sw, w_next, w_u).to(self.layer.weight_sphere.dtype))
        if self.layer.tau_base is not None:
            g_tau_t = (g_raw * w_next).sum()
            g_tau_t = torch.where(torch.isfinite(g_tau_t), g_tau_t, 0.0)
            tau_old_t = self.layer.tau_base.detach().float()
            tau_old_t = torch.where(torch.isfinite(tau_old_t), tau_old_t, 0.0)
            tau_new_t = (tau_old_t - 0.25 * float(lr) * g_tau_t).clamp(-4.0, 4.0)
            self.layer.tau_base.copy_(torch.where(has_sw, tau_new_t, tau_old_t).to(self.layer.tau_base.dtype))
        if (
            heal_every == 0
            and self.layer.scar_rank > 0
            and self.layer.a_scar is not None
            and self.layer.b_scar is not None
            and self.layer.gamma_scar is not None
        ):
            _, ai8 = quantize_ternary_pure(self.layer.a_scar.detach().float())
            _, bi8 = quantize_ternary_pure(self.layer.b_scar.detach().float())
            g_gam_t = ((bi8.float().T @ g_raw) * ai8.float()).sum() / math.sqrt(
                float(in_f * self.layer.scar_rank)
            )
            g_gam_t = torch.where(torch.isfinite(g_gam_t), g_gam_t, 0.0)
            gam_old_t = self.layer.gamma_scar.detach().float()
            gam_old_t = torch.where(torch.isfinite(gam_old_t), gam_old_t, 0.0)
            gam_new_t = (gam_old_t - 0.25 * float(lr) * g_gam_t).clamp(-2.5, 2.5)
            self.layer.gamma_scar.copy_(torch.where(has_sw, gam_new_t, gam_old_t).to(self.layer.gamma_scar.dtype))
        self.layer._cached_q_key = None
        self.layer._cached_nograd_key = None
        self.step_count += 1
        if heal_every > 0 and (self.step_count % heal_every == 0):
            self.layer.heal_residual_scars_svd(row_weights=self.row_act_ema)

    def physical_tensors(self) -> List[torch.Tensor]:
        layer = self.layer
        tensors: List[torch.Tensor] = [layer.signs, layer.lut_e8, layer.lut_half_norm2, self.cov_blocks]
        for opt_t in (
            self.cum_cov_blocks,
            self.mom_buf,
            self.row_act_ema,
            self.scar_delta_buf,
            layer.weight_sphere.data if layer.weight_sphere is not None else None,
            layer.tau_base.data if layer.tau_base is not None else None,
            layer.a_scar.data if layer.a_scar is not None else None,
            layer.b_scar.data if layer.b_scar is not None else None,
            layer.gamma_scar.data if layer.gamma_scar is not None else None,
        ):
            if opt_t is not None:
                tensors.append(opt_t)
        pk = layer._frozen_packed
        if pk is not None and pk._mmap_views is None:
            tensors.extend([pk.codes_u8, pk.a_tern_packed, pk.b_tern_packed])
        return tensors

    def all_inclusive_physical_bytes(self) -> int:
        pk = self.layer._frozen_packed
        mmap_extra = (pk.substrate_bytes + pk.scar_bytes) if (pk is not None and pk._mmap_views is not None) else 0
        scalar_b = 0
        if pk is not None:
            if self.layer.tau_base is None:
                scalar_b += 4
            if self.layer.gamma_scar is None:
                scalar_b += 4
        return unique_tensor_storage_bytes(self.physical_tensors()) + mmap_extra + scalar_b


# ==============================================================================
# 3B. UNIFIED ZERO-SHADOW VORONOI-VERNIER E8 PLASTICITY (`ScarField v11.2`)
# ==============================================================================

_NOBLE8_STRIDES_I64 = (
    2654435769,
    1779033703,
    3144134277,
    1300143115,
    1013904243,
    2410307025,
    2773480763,
    3400281911,
)
_NOBLE8_STRIDES_CACHE: Dict[Tuple[str, Optional[int]], torch.Tensor] = {}
_JACOBI_SCHED_CACHE: Dict[Tuple[int, str, Optional[int]], List[Tuple[torch.Tensor, torch.Tensor]]] = {}


def _get_noble8_strides(device: torch.device) -> torch.Tensor:
    key = (device.type, device.index)
    cached = _NOBLE8_STRIDES_CACHE.get(key)
    if cached is None:
        cached = torch.empty(len(_NOBLE8_STRIDES_I64), device=device, dtype=torch.int64)
        for idx, val in enumerate(_NOBLE8_STRIDES_I64):
            cached[idx : idx + 1].fill_(val)
        _NOBLE8_STRIDES_CACHE[key] = cached
    return cached


def _get_jacobi_schedule(k_pad: int, dev: torch.device) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    key = (int(k_pad), dev.type, dev.index)
    cached = _JACOBI_SCHED_CACHE.get(key)
    if cached is not None:
        return cached
    players = torch.arange(k_pad, dtype=torch.long, device=dev)
    sched: List[Tuple[torch.Tensor, torch.Tensor]] = []
    half = k_pad // 2
    for _ in range(k_pad - 1):
        ps = players[:half].contiguous()
        qs = torch.flip(players[half:], dims=(0,)).contiguous()
        sched.append((ps, qs))
        players = torch.cat((players[:1], players[-1:], players[1:-1]), dim=0)
    _JACOBI_SCHED_CACHE[key] = sched
    return sched


@torch.no_grad()
def _noble8_kronecker_dither_u01(
    row_offset: int,
    rows: int,
    cols: int,
    step_idx: int,
    device: torch.device,
) -> torch.Tensor:
    """Isotropic 32-bit Spatial-Hash + Noble-8 Kronecker QMC dither in `(0, 1)` (`0` `float64`, `0` Gaussians)."""
    strides = _get_noble8_strides(device)
    r = torch.arange(row_offset, row_offset + rows, device=device, dtype=torch.int64).unsqueeze(1)
    c = torch.arange(cols, device=device, dtype=torch.int64).unsqueeze(0)

    h = (r * 0x9E3779B1 + c * 0x85EBCA77 + (r * c) * 0xC2B2AE3D + 0x165667B1) & 0xFFFFFFFF
    h = (((h >> 16) ^ h) * 0x7FEB352D) & 0xFFFFFFFF
    h = (((h >> 15) ^ h) * 0x846CA68B) & 0xFFFFFFFF
    h = ((h >> 16) ^ h) & 0xFFFFFFFF

    h2 = ((h ^ 0xD6E8FEB8) * 0x27D4EB2F) & 0xFFFFFFFF
    h2 = (((h2 >> 15) ^ h2) * 0x165667B1) & 0xFFFFFFFF
    omega = strides[(h2 >> 29) & 7]
    u_u32 = (h + int(step_idx + 1) * omega) & 0xFFFFFFFF
    return (u_u32.to(torch.float32) + 0.5) * (1.0 / 4294967296.0)


@torch.no_grad()
def _pack_signed_i4_nibbles(q_i8: torch.Tensor) -> torch.Tensor:
    rows, cols = q_i8.shape
    u4 = (q_i8.clamp(-8, 7).to(torch.int16) + 8).to(torch.uint8).reshape(rows, cols // 2, 2)
    return (u4[:, :, 0] | (u4[:, :, 1] << 4)).contiguous()


@torch.no_grad()
def _unpack_signed_i4_nibbles(packed_u8: torch.Tensor) -> torch.Tensor:
    rows, half_c = packed_u8.shape
    low = (packed_u8 & 0x0F).to(torch.int8) - 8
    high = ((packed_u8 >> 4) & 0x0F).to(torch.int8) - 8
    return torch.stack((low, high), dim=-1).reshape(rows, half_c * 2)


@torch.no_grad()
def _pack_block64_int8(w_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    rows, cols = w_f32.shape
    blks = w_f32.reshape(rows, cols // 64, 64)
    sc = (blks.abs().amax(dim=-1) / 127.0).clamp(1e-7, 65504.0).to(torch.float16)
    q = torch.clamp(torch.round(blks / sc.float().unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
    return q.reshape(rows, cols).contiguous(), sc.contiguous()


@torch.no_grad()
def _dequant_block64_int8(q_i8: torch.Tensor, sc_f16: torch.Tensor) -> torch.Tensor:
    rows, cols = q_i8.shape
    return (q_i8.reshape(rows, cols // 64, 64).float() * sc_f16.float().unsqueeze(-1)).reshape(rows, cols)


@torch.no_grad()
def _assign_e8_chunk_fast(layer: E8SphericalLinear, w_rot_chunk: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    c_rows, in_f = w_rot_chunk.shape
    dev = w_rot_chunk.device
    if c_rows == 0 or in_f == 0:
        return (
            torch.empty((c_rows, in_f // 8), dtype=torch.uint8, device=dev),
            torch.empty((c_rows, in_f), dtype=torch.float32, device=dev),
        )
    lut = layer.lut_e8.to(dev)
    if dev.type == "mps" and _MSL_SUPPORTED and w_rot_chunk.dtype in _MSL_FLOAT_DTYPES:
        codes_2d, deq_2d, _ = msl_conway_sloane_e8_encode(
            w_rot_chunk, lut, need_codes=True, need_dequant_f32=True, need_dequant_bf16=False
        )
        assert codes_2d is not None and deq_2d is not None
        return codes_2d.reshape(c_rows, in_f // 8), deq_2d.reshape(c_rows, in_f)
    if dev.type in ("cuda", "mps"):
        codes_2d, deq_2d, _ = conway_sloane_e8_cuda_fast(
            w_rot_chunk, lut, need_codes=True, need_dequant_f32=True, need_dequant_bf16=False
        )
        assert codes_2d is not None and deq_2d is not None
        return codes_2d.reshape(c_rows, in_f // 8), deq_2d.reshape(c_rows, in_f)
    clib = get_compiled_c_lib()
    if clib is not None:
        x_contig = w_rot_chunk.detach().float().contiguous()
        lut_contig = layer.lut_e8.detach().cpu().float().contiguous()
        n_blocks = (c_rows * in_f) // 8
        codes_out = torch.empty((c_rows, in_f // 8), dtype=torch.uint8, device="cpu")
        deq_out = torch.empty((c_rows, in_f), dtype=torch.float32, device="cpu")
        clib.scar_conway_sloane_e8_encode_f32(
            ctypes.cast(x_contig.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int64(n_blocks),
            ctypes.cast(lut_contig.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(codes_out.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
            ctypes.cast(deq_out.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        )
        return codes_out, deq_out
    neg_hn2 = (-layer.lut_half_norm2).to(dev).float()
    sc = torch.addmm(neg_hn2, w_rot_chunk.reshape(-1, 8), lut.T.contiguous())
    codes_flat = torch.argmax(sc, dim=-1).to(torch.uint8)
    return codes_flat.reshape(c_rows, in_f // 8), lut[codes_flat.long()].reshape(c_rows, in_f)


@torch.no_grad()
def _qr_orthonormal_cols_safe(mat: torch.Tensor) -> torch.Tensor:
    orig_dev = mat.device
    orig_dtype = mat.dtype
    mat_c = torch.where(torch.isfinite(mat), mat, torch.zeros_like(mat))
    rows, cols = mat_c.shape[-2], mat_c.shape[-1]
    if rows == 0 or cols == 0:
        return mat_c.to(orig_dtype)
    if rows < cols:
        q_lead = _qr_orthonormal_cols_safe(mat_c[..., :, :rows])
        q_out = torch.zeros_like(mat_c, dtype=orig_dtype)
        q_out[..., :, :rows] = q_lead
        return q_out
    if orig_dev.type in ("cuda", "mps"):
        if orig_dev.type == "mps" and _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES and 1 <= cols <= 64:
            return msl_qr_orthonormal_cols(mat_c).to(orig_dtype)
        if orig_dev.type == "cuda":
            if 1 <= cols <= 64 and rows >= cols:
                _triton_qr = getattr(_triton_mod, "triton_qr_mgs2_k64", None)
                if _triton_qr is not None:
                    q_triton = _triton_qr(mat_c.float())
                    if q_triton is not None:
                        return q_triton.to(orig_dtype)
            return msl_qr_orthonormal_cols(mat_c).to(orig_dtype)
        q_mps, _ = _mps_safe_qr(mat_c.float(), mode="reduced")
        return q_mps.to(orig_dtype)
    try:
        mat_s, _, _ = _scale_global_2e(mat_c.float())
        q_cpu, _ = torch.linalg.qr(mat_s, mode="reduced")
        if not torch.isfinite(q_cpu).all():
            raise RuntimeError("non-finite cpu qr output")
    except RuntimeError:
        q_cpu = build_harmonic_unit_frame(cols, rows, phase_seed=199, device="cpu").T
    return q_cpu.to(device=orig_dev, dtype=orig_dtype)


@torch.no_grad()
def _top_r_svd_small_safe(mat_small: torch.Tensor, r: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Crash-proof top-`r` SVD for narrow `[O, k <= 3*r + 4]` matrices (MPS Parallel Cyclic Jacobi / CPU `float64`)."""
    rows, cols = mat_small.shape
    dev = mat_small.device
    r_eff = min(r, rows, cols)
    if r_eff <= 0:
        return (
            torch.empty((rows, 0), device=dev, dtype=torch.float32),
            torch.empty((0,), device=dev, dtype=torch.float32),
            torch.empty((0, cols), device=dev, dtype=torch.float32),
        )
    mat_f = torch.where(
        torch.isfinite(mat_small),
        mat_small.float(),
        torch.zeros_like(mat_small, dtype=torch.float32),
    )
    mat_s, e_m, is_zero = _scale_global_2e(mat_f)
    if dev.type in ("cuda", "mps"):
        gram = mat_s.T @ mat_s
        gram = torch.where(torch.isfinite(gram), 0.5 * (gram + gram.T), 0.0)
        if cols == 1:
            s_s_dev = torch.sqrt(gram.reshape(1).clamp(min=1e-18))
            v_dev = torch.ones((1, 1), dtype=torch.float32, device=dev)
        elif dev.type == "mps" and _MSL_SUPPORTED and 1 <= cols <= 64:
            evals_desc, evecs_desc = msl_jacobi_eigh_sym(gram, n_sweeps=10)
            s_s_dev = torch.sqrt(evals_desc[:r_eff].clamp(min=1e-18))
            v_dev = evecs_desc[:, :r_eff]
        else:
            triton_eigh_res = None
            if dev.type == "cuda" and 1 <= cols <= 64:
                _triton_eigh = getattr(_triton_mod, "triton_jacobi_eigh_sym", None)
                if _triton_eigh is not None:
                    triton_eigh_res = _triton_eigh(gram, n_sweeps=10)
            if triton_eigh_res is not None:
                evals_desc, evecs_desc = triton_eigh_res
                s_s_dev = torch.sqrt(evals_desc[:r_eff].clamp(min=1e-18))
                v_dev = evecs_desc[:, :r_eff]
            else:
                k_pad = cols + (cols & 1)
                a = torch.zeros((k_pad, k_pad), dtype=torch.float32, device=dev)
                a[:cols, :cols] = gram
                if k_pad > cols:
                    a[cols, cols] = -1.0
                v_eig = torch.eye(k_pad, dtype=torch.float32, device=dev)
                sched = _get_jacobi_schedule(k_pad, dev)
                for _ in range(10):
                    for p_idx, q_idx in sched:
                        a_pp = a[p_idx, p_idx]
                        a_qq = a[q_idx, q_idx]
                        a_pq = a[p_idx, q_idx]
                        rot = a_pq.abs() > 1e-12
                        tau = (a_qq - a_pp) / torch.where(rot, 2.0 * a_pq, 1.0)
                        sgn = torch.where(tau >= 0.0, 1.0, -1.0)
                        t = sgn / (tau.abs() + torch.sqrt(1.0 + tau * tau))
                        c = torch.where(rot, torch.rsqrt(1.0 + t * t), 1.0)
                        s = torch.where(rot, t * c, 0.0)
                        a_p = a[p_idx, :]
                        a_q = a[q_idx, :]
                        a[p_idx, :] = c.unsqueeze(1) * a_p - s.unsqueeze(1) * a_q
                        a[q_idx, :] = s.unsqueeze(1) * a_p + c.unsqueeze(1) * a_q
                        a_cp = a[:, p_idx]
                        a_cq = a[:, q_idx]
                        a[:, p_idx] = c.unsqueeze(0) * a_cp - s.unsqueeze(0) * a_cq
                        a[:, q_idx] = s.unsqueeze(0) * a_cp + c.unsqueeze(0) * a_cq
                        v_p = v_eig[:, p_idx]
                        v_q = v_eig[:, q_idx]
                        v_eig[:, p_idx] = c.unsqueeze(0) * v_p - s.unsqueeze(0) * v_q
                        v_eig[:, q_idx] = s.unsqueeze(0) * v_p + c.unsqueeze(0) * v_q
                evals = torch.diagonal(a)[:cols]
                evecs = v_eig[:cols, :cols]
                idx = torch.argsort(evals, descending=True)[:r_eff]
                s_s_dev = torch.sqrt(evals[idx].clamp(min=1e-18))
                v_dev = evecs[:, idx]
        u_dev = (mat_s @ v_dev) / s_s_dev.clamp(min=1e-9).unsqueeze(0)
        u_dev = project_rows_to_unit_sphere(u_dev.T).T
        fmax = torch.finfo(torch.float32).max
        s_dev = _scale_by_pow2_2step(s_s_dev, e_m).clamp(max=fmax)
        u_fb = build_harmonic_unit_frame(r_eff, rows, phase_seed=199, device=dev).T
        vh_fb = build_harmonic_unit_frame(r_eff, cols, phase_seed=211, device=dev)
        return (
            torch.where(is_zero, u_fb, u_dev),
            torch.where(is_zero, 0.0, s_dev),
            torch.where(is_zero, vh_fb, v_dev.T),
        )
    gram_cpu = (mat_s.T @ mat_s).detach().cpu().double()
    gram_cpu = torch.where(torch.isfinite(gram_cpu), gram_cpu, torch.zeros_like(gram_cpu))
    evals, evecs = torch.linalg.eigh(gram_cpu)
    idx = torch.argsort(evals, descending=True)[:r_eff]
    s_s_cpu = torch.sqrt(evals[idx].clamp(min=1e-18))
    v_dev = evecs[:, idx].to(device=dev, dtype=torch.float32)
    s_s_dev = s_s_cpu.to(device=dev, dtype=torch.float32)
    u_dev = (mat_s @ v_dev) / s_s_dev.clamp(min=1e-9).unsqueeze(0)
    u_dev = project_rows_to_unit_sphere(u_dev.T).T
    fmax = torch.finfo(torch.float32).max
    s_dev = _scale_by_pow2_2step(s_s_dev, e_m).clamp(max=fmax)
    u_fb = build_harmonic_unit_frame(r_eff, rows, phase_seed=199, device=dev).T
    vh_fb = build_harmonic_unit_frame(r_eff, cols, phase_seed=211, device=dev)
    return (
        torch.where(is_zero, u_fb, u_dev),
        torch.where(is_zero, 0.0, s_dev),
        torch.where(is_zero, vh_fb, v_dev.T),
    )


class UnifiedVoronoiVernierE8Updater:
    """Unified Zero-Shadow `E_8` Geodesic Plasticity Operator (`9.93 bpw` INT4 <-> `18.50 bpw` INT8+Scar16).

    Eliminates `100%` of resident `FP32`/`BF16` `[O, I]` shadow weight matrices (`weight_sphere = None`) and
    `[O, I]` transient scratchpad tensors, updating `PackedE8TernaryMatrix` via:
      - `vernier_bits in {4, 8}`: scale-free sub-Voronoi integer vernier (`0.00 bpw` scale table) + Block-64 momentum,
      - `fast_scar_rank in {0, r}`: optional rank-`r` `MoS` fast scar `(bp_f16, ap_f16)` with 1-pass `Tile-64` tail spill,
      - `set_plasticity_gear_(vernier_bits, fast_scar_rank)`: dynamic zero-shock elastic curriculum (`Option A`).
    """

    VORONOI_RADIUS_4BIT = 1.20
    VORONOI_DELTA_4BIT = 1.20 / 7.5        # [-8..+7] covers [-1.28..+1.12]
    VORONOI_RADIUS_8BIT = 1.28
    VORONOI_DELTA_8BIT = 1.28 / 127.0      # [-127..+127] covers [-1.28..+1.28] (0.0 clip on 4->8 upshift!)

    def __init__(
        self,
        layer: E8SphericalLinear,
        vernier_bits: int = 4,
        fast_scar_rank: int = 0,
        ema_alpha: float = 0.08,
        ridge: float = 0.015,
        tile_rows: int = 64,
        batch_tiles: int = 4,
        forward_mode: Literal["crystal_only", "subvoronoi_vernier", "hybrid"] = "subvoronoi_vernier",
        flush_mode: Literal["hard_zero", "rank_preserving_residual", "progressive_decay"] = "hard_zero",
        progressive_flush_beta: float = 0.5,
    ) -> None:
        if vernier_bits not in (4, 8):
            raise ValueError(f"vernier_bits must be 4 or 8, got {vernier_bits}")
        if fast_scar_rank < 0:
            raise ValueError(f"fast_scar_rank must be >= 0, got {fast_scar_rank}")
        if layer.in_features % 64 != 0:
            raise ValueError("in_features must be divisible by 64")
        if forward_mode not in ("crystal_only", "subvoronoi_vernier", "hybrid"):
            raise ValueError(f"Unknown forward_mode {forward_mode!r}")
        if flush_mode not in ("hard_zero", "rank_preserving_residual", "progressive_decay"):
            raise ValueError(f"Unknown flush_mode {flush_mode!r}")

        self.layer = layer
        self.vernier_bits: Literal[4, 8] = 4 if vernier_bits == 4 else 8
        self.fast_scar_rank: int = (
            min(int(fast_scar_rank), layer.out_features, layer.in_features) if fast_scar_rank > 0 else 0
        )
        self.ema_alpha = float(ema_alpha)
        self.ridge = float(ridge)
        self.tile_rows = max(16, int(tile_rows))
        self.batch_tiles = max(1, int(batch_tiles))
        self.forward_mode: Literal["crystal_only", "subvoronoi_vernier", "hybrid"] = forward_mode
        self.flush_mode: Literal["hard_zero", "rank_preserving_residual", "progressive_decay"] = flush_mode
        self.progressive_flush_beta: float = min(1.0, max(0.0, float(progressive_flush_beta)))
        self.n_blk = layer.in_features // 64
        dev = layer.signs.device

        self.cov_blocks_bf16 = torch.zeros((self.n_blk, 64, 64), dtype=_cov_storage_dtype(dev), device=dev)
        self.cum_cov_blocks_bf16: Optional[torch.Tensor] = None
        self.nullspace_eps: float = 0.05
        self.row_act_ema_f16 = torch.zeros((layer.out_features,), dtype=torch.float16, device=dev)
        self.step_count: int = 0
        self._total_code0_flips_t = torch.zeros((), dtype=torch.int64, device=dev)
        self._dev_shell_mig_4x4 = torch.zeros((4, 4), dtype=torch.int64, device=dev)
        self._dev_vernier_hist8 = torch.zeros((8,), dtype=torch.int64, device=dev)
        self._dev_vernier_stats_t = torch.zeros((4,), dtype=torch.float32, device=dev)
        self._dev_v1_shield_t = torch.zeros((3,), dtype=torch.float32, device=dev)
        self._dev_v1_shield_t[:2].fill_(1.0)
        if layer._frozen_packed is not None:
            self._gamma_scar_dev = layer._frozen_packed.resolved_scalar_tensors(dev)[1].detach().clone()
        elif layer.gamma_scar is not None:
            self._gamma_scar_dev = layer.gamma_scar.detach().to(dev, dtype=torch.float32).reshape(()).clone()
        else:
            self._gamma_scar_dev = torch.zeros((), dtype=torch.float32, device=dev)
        self.peak_transient_scratch_bytes: int = 0

        self.vor_u8_or_i8: torch.Tensor
        self.mom_q: torch.Tensor
        self.mom_sc_f16: torch.Tensor
        self.bp_f16: Optional[torch.Tensor] = None
        self.ap_f16: Optional[torch.Tensor] = None
        self._delegates_installed: bool = False
        self._scars_healed_for_current_state: bool = False
        self._cached_a_f32: Optional[torch.Tensor] = None
        self._cached_b_f32: Optional[torch.Tensor] = None
        self._cached_tern_sig: Optional[Tuple[int, int, int, int, str, Optional[int]]] = None
        prev_ref = getattr(self.layer, "_fast_plasticity_updater_ref", None)
        prev_upd = prev_ref() if callable(prev_ref) else prev_ref
        self._prev_subvoronoi_upd: Optional["UnifiedVoronoiVernierE8Updater"] = (
            prev_upd if isinstance(prev_upd, UnifiedVoronoiVernierE8Updater) and prev_upd is not self else None
        )
        object.__setattr__(self.layer, "_fast_plasticity_updater_ref", weakref.ref(self))
        self._crystallize_initial_layer_state_()
        self._prev_subvoronoi_upd = None

    def _invalidate_ternary_cache_(self) -> None:
        self._cached_a_f32 = None
        self._cached_b_f32 = None
        self._cached_tern_sig = None

    @torch.no_grad()
    def _get_ternary_ab_f32(
        self, dev: torch.device
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        layer = self.layer
        pk = layer._frozen_packed
        if self._gamma_scar_dev.device != dev:
            self._gamma_scar_dev = self._gamma_scar_dev.to(dev)
        if pk is None or layer.scar_rank <= 0 or pk.a_tern_packed.numel() == 0 or pk.b_tern_packed.numel() == 0:
            return None, None, self._gamma_scar_dev
        _, a_pk, b_pk = pk.resolved_tensors(dev)
        sig = (
            int(a_pk.data_ptr()),
            int(a_pk._version),
            int(b_pk.data_ptr()),
            int(b_pk._version),
            dev.type,
            dev.index,
        )
        if (
            self._cached_tern_sig != sig
            or self._cached_a_f32 is None
            or self._cached_b_f32 is None
            or self._cached_a_f32.device != dev
        ):
            self._cached_a_f32 = unpack_ternary_2bit(a_pk).float().reshape(layer.scar_rank, layer.in_features)
            self._cached_b_f32 = unpack_ternary_2bit(b_pk).float().reshape(layer.out_features, layer.scar_rank)
            self._cached_tern_sig = sig
        return self._cached_a_f32, self._cached_b_f32, self._gamma_scar_dev

    @property
    def total_code0_flips(self) -> int:
        return int(self._total_code0_flips_t.item())

    @total_code0_flips.setter
    def total_code0_flips(self, value: int) -> None:
        self._total_code0_flips_t.fill_(int(value))

    @property
    def _v_delta(self) -> float:
        return self.VORONOI_DELTA_4BIT if self.vernier_bits == 4 else self.VORONOI_DELTA_8BIT

    @property
    def _q_lo_hi(self) -> Tuple[int, int]:
        base_lo, base_hi = (-8, 7) if self.vernier_bits == 4 else (-127, 127)
        if getattr(self, "_vernier_q_cap", None) is not None:
            cap_q = max(1, int(self._vernier_q_cap))  # type: ignore[arg-type]
            return (max(base_lo, -cap_q), min(base_hi, cap_q))
        return (base_lo, base_hi)

    @property
    def _uses_subvoronoi_forward(self) -> bool:
        return self.forward_mode == "subvoronoi_vernier" or (
            self.forward_mode == "hybrid" and self.fast_scar_rank == 0
        )

    def set_t1_ablation_mode_(
        self,
        forward_mode: Optional[Literal["crystal_only", "subvoronoi_vernier", "hybrid"]] = None,
        flush_mode: Optional[Literal["hard_zero", "rank_preserving_residual", "progressive_decay"]] = None,
        progressive_flush_beta: Optional[float] = None,
    ) -> None:
        if forward_mode is not None:
            if forward_mode not in ("crystal_only", "subvoronoi_vernier", "hybrid"):
                raise ValueError(f"Unknown forward_mode {forward_mode!r}")
            self.forward_mode = forward_mode
        if flush_mode is not None:
            if flush_mode not in ("hard_zero", "rank_preserving_residual", "progressive_decay"):
                raise ValueError(f"Unknown flush_mode {flush_mode!r}")
            self.flush_mode = flush_mode
        if progressive_flush_beta is not None:
            self.progressive_flush_beta = min(1.0, max(0.0, float(progressive_flush_beta)))
        self._ensure_layer_delegates_installed()

    @torch.no_grad()
    def forward_subvoronoi_delta(self, x_rot_2d: torch.Tensor, tau_f: float | torch.Tensor) -> torch.Tensor:
        """Tiled sub-Voronoi Vernier residual `(x_rot @ W_vor^T) * (tau_f / sqrt(I))` (`0` `[O, I]` alloc)."""
        O, I = self.layer.out_features, self.layer.in_features
        if x_rot_2d.numel() == 0 or O == 0 or I == 0:
            return x_rot_2d.new_zeros((x_rot_2d.shape[0], O), dtype=torch.float32)
        if not isinstance(tau_f, torch.Tensor) and abs(float(tau_f)) == 0.0:
            return x_rot_2d.new_zeros((x_rot_2d.shape[0], O), dtype=torch.float32)
        dev = x_rot_2d.device
        if self.vor_u8_or_i8.device != dev:
            self.vor_u8_or_i8 = self.vor_u8_or_i8.to(dev)
        scale = (tau_f.float() if isinstance(tau_f, torch.Tensor) else float(tau_f)) / math.sqrt(float(I))
        v_del = self._v_delta
        chunk_r = self.tile_rows * self.batch_tiles
        y_out = x_rot_2d.new_empty((x_rot_2d.shape[0], O), dtype=torch.float32)
        xr_f = x_rot_2d.float()
        for r0 in range(0, O, chunk_r):
            r1 = min(O, r0 + chunk_r)
            q_i16 = self._unpack_vernier_slice_i16(r0, r1)
            w_vor_c = q_i16.float() * v_del
            if dev.type == "cuda":
                mm_c = _cuda_tc_gemm_f32(xr_f, w_vor_c.T, a_is_2e_scaled=False, b_is_bounded=True)
            else:
                mm_c = xr_f @ w_vor_c.T
            y_out[:, r0:r1] = mm_c * scale
        return y_out

    @torch.no_grad()
    def backward_subvoronoi_delta(self, gy_2d: torch.Tensor, tau_s: float | torch.Tensor) -> torch.Tensor:
        """Tiled sub-Voronoi Vernier adjoint `(gy @ W_vor) * (tau_s / sqrt(I))` (`0` `[O, I]` alloc)."""
        O, I = self.layer.out_features, self.layer.in_features
        if gy_2d.numel() == 0 or O == 0 or I == 0:
            return gy_2d.new_zeros((gy_2d.shape[0], I), dtype=torch.float32)
        if not isinstance(tau_s, torch.Tensor) and abs(float(tau_s)) == 0.0:
            return gy_2d.new_zeros((gy_2d.shape[0], I), dtype=torch.float32)
        dev = gy_2d.device
        if self.vor_u8_or_i8.device != dev:
            self.vor_u8_or_i8 = self.vor_u8_or_i8.to(dev)
        scale = (tau_s.float() if isinstance(tau_s, torch.Tensor) else float(tau_s)) / math.sqrt(float(I))
        v_del = self._v_delta
        chunk_r = self.tile_rows * self.batch_tiles
        gx_rot = gy_2d.new_zeros((gy_2d.shape[0], I), dtype=torch.float32)
        gy_f = gy_2d.float()
        for r0 in range(0, O, chunk_r):
            r1 = min(O, r0 + chunk_r)
            q_i16 = self._unpack_vernier_slice_i16(r0, r1)
            w_vor_c = q_i16.float() * v_del
            if dev.type == "cuda":
                gx_c = _cuda_tc_gemm_f32(gy_f[:, r0:r1], w_vor_c, a_is_2e_scaled=False, b_is_bounded=True)
            else:
                gx_c = gy_f[:, r0:r1] @ w_vor_c
            gx_rot.add_(gx_c * scale)
        return gx_rot

    @torch.no_grad()
    def _forward_subvoronoi_impl(self, x: torch.Tensor) -> torch.Tensor:
        from scar_field.e8_lattice import _scale_by_pow2_2step, _scale_by_pow2_3step, _scale_global_2e, _scale_rows_2e

        layer = self.layer
        O, I = layer.out_features, layer.in_features
        if O == 0:
            return x[..., :0].reshape(*x.shape[:-1], 0)
        if I == 0:
            return x.new_zeros((*x.shape[:-1], O))
        pk = layer._frozen_packed
        assert pk is not None
        x_clean = torch.where(torch.isfinite(x), x.detach().float(), 0.0).reshape(-1, I)
        dev = x_clean.device
        c_u8, a_pk, b_pk = pk.resolved_tensors(dev)
        fmax_y = torch.finfo(x.dtype).max
        x_r_s, e_x_r, iz_x_r = _scale_rows_2e(x_clean)
        tau_t = layer.tau_base.detach().float() if layer.tau_base is not None else pk.resolved_scalar_tensors(dev)[0]
        tau_t = torch.where(torch.isfinite(tau_t), tau_t, 0.0)
        tau_s, e_tau, iz_tau = _scale_global_2e(tau_t)
        fast_ba: Optional[Tuple[torch.Tensor, torch.Tensor]] = getattr(layer, "_fast_plasticity_ba", None)
        if (
            dev.type == "mps"
            and _MSL_SUPPORTED
            and x.dtype in _MSL_FLOAT_DTYPES
            and (I % 64 == 0)
            and (layer.scar_rank == 0 or a_pk.numel() == 0 or (layer.scar_rank % 4 == 0))
        ):
            if self.vor_u8_or_i8.device != dev:
                self.vor_u8_or_i8 = self.vor_u8_or_i8.to(dev)
            if self._gamma_scar_dev.device != dev:
                self._gamma_scar_dev = self._gamma_scar_dev.to(dev)
            ap_arg = fast_ba[1] if (fast_ba is not None and fast_ba[0].numel() > 0) else None
            bp_arg = fast_ba[0] if (fast_ba is not None and fast_ba[0].numel() > 0) else None
            has_scar: bool = (
                layer.scar_rank > 0
                and a_pk.numel() > 0
                and b_pk.numel() > 0
                and (layer.scar_rank % 4 == 0)
            )
            if has_scar:
                gam_t = torch.where(torch.isfinite(self._gamma_scar_dev), self._gamma_scar_dev, 0.0)
                gam_s, e_gam, iz_gam = _scale_global_2e(gam_t)
                y_out, _ = msl_e8_fwht64_ternary_vernier_fwd(
                    x_r_s,
                    c_u8,
                    a_pk,
                    b_pk,
                    torch.where(iz_tau, torch.zeros_like(tau_s), tau_s),
                    torch.where(iz_gam, torch.zeros_like(gam_s), gam_s),
                    vor_packed=self.vor_u8_or_i8,
                    v_delta=self._v_delta,
                    vernier_bits=self.vernier_bits,
                    ap_f16=ap_arg,
                    bp_f16=bp_arg,
                    e_tau=torch.where(iz_tau, e_gam, e_tau),
                    e_gam=torch.where(iz_gam, e_tau, e_gam),
                    e_x=e_x_r,
                    lut_e8=layer.lut_e8,
                )
                y_out = torch.where(iz_x_r | (iz_tau & iz_gam), torch.zeros_like(y_out), y_out).clamp(-fmax_y, fmax_y)
                return y_out.reshape(*x.shape[:-1], O).to(x.dtype)
            y_out, _ = msl_e8_fwht64_ternary_vernier_fwd(
                x_r_s,
                c_u8,
                None,
                None,
                tau_s,
                0.0,
                vor_packed=self.vor_u8_or_i8,
                v_delta=self._v_delta,
                vernier_bits=self.vernier_bits,
                ap_f16=ap_arg,
                bp_f16=bp_arg,
                e_tau=e_tau,
                e_x=e_x_r,
                lut_e8=layer.lut_e8,
            )
            y_out = torch.where(iz_x_r | iz_tau, torch.zeros_like(y_out), y_out).clamp(-fmax_y, fmax_y)
            return y_out.reshape(*x.shape[:-1], O).to(x.dtype)

        inv_sqrt_i = 1.0 / math.sqrt(float(I))
        x_rot_s = fwht64_rademacher(x_r_s, layer.signs.to(dev), inverse=False)
        if dev.type == "cuda":
            w_tc = pk.resolved_w_rot_bf16(dev, layer.lut_e8)
            y_base_s = _cuda_tc_gemm_f32(x_rot_s, w_tc.T, a_is_2e_scaled=True, b_is_bounded=True) * (tau_s * inv_sqrt_i)
        else:
            w_q_rot = layer.lut_e8.to(dev)[c_u8.long()].reshape(O, I)
            y_base_s = (x_rot_s @ w_q_rot.T) * (tau_s * inv_sqrt_i)
        y_base_s = y_base_s + self.forward_subvoronoi_delta(x_rot_s, tau_s)
        if fast_ba is not None and fast_ba[0].numel() > 0:
            bp_t = fast_ba[0].to(dev).float()
            ap_t = fast_ba[1].to(dev).float()
            bp_f = torch.where(torch.isfinite(bp_t), bp_t, 0.0)
            ap_f = torch.where(torch.isfinite(ap_t), ap_t, 0.0)
            y_base_s = y_base_s + tau_s * ((x_r_s @ ap_f.T) @ bp_f.T)
        a_f32, b_f32, gam_t = self._get_ternary_ab_f32(dev)
        if a_f32 is not None and b_f32 is not None:
            gam_t = torch.where(torch.isfinite(gam_t), gam_t, 0.0)
            gam_s, e_gam, iz_gam = _scale_global_2e(gam_t)
            sc_s_u = 1.0 / math.sqrt(float(I * max(1, layer.scar_rank)))
            y_scar_s = ((x_r_s @ a_f32.T) @ b_f32.T) * (gam_s * sc_s_u)
            e_comb = torch.where(
                iz_tau,
                torch.where(iz_gam, torch.zeros_like(e_tau), e_gam),
                torch.where(iz_gam, e_tau, torch.maximum(e_tau, e_gam)),
            )
            t_base = torch.where(iz_tau, torch.zeros_like(y_base_s), _scale_by_pow2_2step(y_base_s, e_tau - e_comb))
            t_scar = torch.where(iz_gam, torch.zeros_like(y_scar_s), _scale_by_pow2_2step(y_scar_s, e_gam - e_comb))
            y_out = _scale_by_pow2_3step(t_base + t_scar, e_x_r + e_comb)
            y_out = torch.where(iz_x_r | (iz_tau & iz_gam), torch.zeros_like(y_out), y_out).clamp(-fmax_y, fmax_y)
            return y_out.reshape(*x.shape[:-1], O).to(x.dtype)
        y_out = _scale_by_pow2_3step(y_base_s, e_x_r + e_tau)
        y_out = torch.where(iz_x_r | iz_tau, torch.zeros_like(y_out), y_out).clamp(-fmax_y, fmax_y)
        return y_out.reshape(*x.shape[:-1], O).to(x.dtype)

    @torch.no_grad()
    def _forward_cached_subvoronoi_impl(
        self, x_unit_2d: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        from scar_field.e8_lattice import _scale_by_pow2_2step, _scale_by_pow2_3step, _scale_global_2e, _scale_rows_2e

        layer = self.layer
        O, I = layer.out_features, layer.in_features
        dev = x_unit_2d.device
        if x_unit_2d.numel() == 0 or O == 0 or I == 0:
            return (
                x_unit_2d.new_zeros((x_unit_2d.shape[0], O), dtype=torch.float32),
                x_unit_2d.new_zeros((x_unit_2d.shape[0], I), dtype=torch.float32),
                None,
                None,
            )
        pk = layer._frozen_packed
        assert pk is not None
        c_u8, a_pk, b_pk = pk.resolved_tensors(dev)
        xf_clean = torch.where(torch.isfinite(x_unit_2d), x_unit_2d.detach().float(), 0.0)
        fmax_f32 = torch.finfo(torch.float32).max
        x_r_s, e_x_r, iz_x_r = _scale_rows_2e(xf_clean)
        tau_t = layer.tau_base.detach().float() if layer.tau_base is not None else pk.resolved_scalar_tensors(dev)[0]
        tau_t = torch.where(torch.isfinite(tau_t), tau_t, 0.0)
        tau_s, e_tau, iz_tau = _scale_global_2e(tau_t)
        fast_ba: Optional[Tuple[torch.Tensor, torch.Tensor]] = getattr(layer, "_fast_plasticity_ba", None)
        if (
            dev.type == "mps"
            and _MSL_SUPPORTED
            and x_unit_2d.dtype in _MSL_FLOAT_DTYPES
            and (I % 64 == 0)
            and (layer.scar_rank == 0 or a_pk.numel() == 0 or (layer.scar_rank % 4 == 0))
        ):
            if self.vor_u8_or_i8.device != dev:
                self.vor_u8_or_i8 = self.vor_u8_or_i8.to(dev)
            if self._gamma_scar_dev.device != dev:
                self._gamma_scar_dev = self._gamma_scar_dev.to(dev)
            ap_arg = fast_ba[1] if (fast_ba is not None and fast_ba[0].numel() > 0) else None
            bp_arg = fast_ba[0] if (fast_ba is not None and fast_ba[0].numel() > 0) else None
            has_scar: bool = (
                layer.scar_rank > 0
                and a_pk.numel() > 0
                and b_pk.numel() > 0
                and (layer.scar_rank % 4 == 0)
            )
            if has_scar:
                gam_t = torch.where(torch.isfinite(self._gamma_scar_dev), self._gamma_scar_dev, 0.0)
                gam_s, e_gam, iz_gam = _scale_global_2e(gam_t)
                y_out, x_rot_s = msl_e8_fwht64_ternary_vernier_fwd(
                    x_r_s,
                    c_u8,
                    a_pk,
                    b_pk,
                    torch.where(iz_tau, torch.zeros_like(tau_s), tau_s),
                    torch.where(iz_gam, torch.zeros_like(gam_s), gam_s),
                    vor_packed=self.vor_u8_or_i8,
                    v_delta=self._v_delta,
                    vernier_bits=self.vernier_bits,
                    ap_f16=ap_arg,
                    bp_f16=bp_arg,
                    e_tau=torch.where(iz_tau, e_gam, e_tau),
                    e_gam=torch.where(iz_gam, e_tau, e_gam),
                    e_x=e_x_r,
                    lut_e8=layer.lut_e8,
                )
                x_rot = torch.where(iz_x_r, torch.zeros_like(x_rot_s), _scale_by_pow2_2step(x_rot_s, e_x_r)).clamp(
                    -fmax_f32, fmax_f32
                )
                y_out = torch.where(
                    torch.logical_or(iz_x_r, torch.logical_and(iz_tau, iz_gam)),
                    torch.zeros_like(y_out),
                    y_out,
                ).clamp(
                    -fmax_f32, fmax_f32
                )
                return y_out, x_rot, None, None
            y_out, x_rot_s = msl_e8_fwht64_ternary_vernier_fwd(
                x_r_s,
                c_u8,
                None,
                None,
                tau_s,
                0.0,
                vor_packed=self.vor_u8_or_i8,
                v_delta=self._v_delta,
                vernier_bits=self.vernier_bits,
                ap_f16=ap_arg,
                bp_f16=bp_arg,
                e_tau=e_tau,
                e_x=e_x_r,
                lut_e8=layer.lut_e8,
            )
            x_rot = torch.where(iz_x_r, torch.zeros_like(x_rot_s), _scale_by_pow2_2step(x_rot_s, e_x_r)).clamp(
                -fmax_f32, fmax_f32
            )
            y_out = torch.where(iz_x_r | iz_tau, torch.zeros_like(y_out), y_out).clamp(-fmax_f32, fmax_f32)
            return y_out, x_rot, None, None

        inv_sqrt_i = 1.0 / math.sqrt(float(I))
        x_rot_s = fwht64_rademacher(x_r_s, layer.signs.to(dev), inverse=False)
        x_rot = torch.where(iz_x_r, torch.zeros_like(x_rot_s), _scale_by_pow2_2step(x_rot_s, e_x_r)).clamp(
            -fmax_f32, fmax_f32
        )
        if dev.type == "cuda":
            w_tc = pk.resolved_w_rot_bf16(dev, layer.lut_e8)
            y_base_s = _cuda_tc_gemm_f32(x_rot_s, w_tc.T, a_is_2e_scaled=True, b_is_bounded=True) * (tau_s * inv_sqrt_i)
        else:
            w_q_rot = layer.lut_e8.to(dev)[c_u8.long()].reshape(O, I)
            y_base_s = (x_rot_s @ w_q_rot.T) * (tau_s * inv_sqrt_i)
        y_base_s = y_base_s + self.forward_subvoronoi_delta(x_rot_s, tau_s)
        if fast_ba is not None and fast_ba[0].numel() > 0:
            bp_t = fast_ba[0].to(dev).float()
            ap_t = fast_ba[1].to(dev).float()
            bp_f = torch.where(torch.isfinite(bp_t), bp_t, 0.0)
            ap_f = torch.where(torch.isfinite(ap_t), ap_t, 0.0)
            y_base_s = y_base_s + tau_s * ((x_r_s @ ap_f.T) @ bp_f.T)
        a_f32, b_f32, gam_t = self._get_ternary_ab_f32(dev)
        if a_f32 is not None and b_f32 is not None:
            gam_t = torch.where(torch.isfinite(gam_t), gam_t, 0.0)
            gam_s, e_gam, iz_gam = _scale_global_2e(gam_t)
            sc_s_u = 1.0 / math.sqrt(float(I * max(1, layer.scar_rank)))
            y_scar_s = ((x_r_s @ a_f32.T) @ b_f32.T) * (gam_s * sc_s_u)
            e_comb = torch.where(
                iz_tau,
                torch.where(iz_gam, torch.zeros_like(e_tau), e_gam),
                torch.where(iz_gam, e_tau, torch.maximum(e_tau, e_gam)),
            )
            t_base = torch.where(iz_tau, torch.zeros_like(y_base_s), _scale_by_pow2_2step(y_base_s, e_tau - e_comb))
            t_scar = torch.where(iz_gam, torch.zeros_like(y_scar_s), _scale_by_pow2_2step(y_scar_s, e_gam - e_comb))
            y_out = _scale_by_pow2_3step(t_base + t_scar, e_x_r + e_comb)
            y_out = torch.where(iz_x_r | (iz_tau & iz_gam), torch.zeros_like(y_out), y_out).clamp(-fmax_f32, fmax_f32)
            return y_out, x_rot, None, None
        y_out = _scale_by_pow2_3step(y_base_s, e_x_r + e_tau)
        y_out = torch.where(iz_x_r | iz_tau, torch.zeros_like(y_out), y_out).clamp(-fmax_f32, fmax_f32)
        return y_out, x_rot, None, None

    @torch.no_grad()
    def _accumulate_analytic_bwd_impl(self, gy_2d: torch.Tensor) -> torch.Tensor:
        from scar_field.e8_lattice import _scale_by_pow2_2step, _scale_by_pow2_3step, _scale_global_2e, _scale_rows_2e

        layer = self.layer
        O, I = layer.out_features, layer.in_features
        if gy_2d.numel() == 0 or O == 0 or I == 0:
            return gy_2d.new_zeros((gy_2d.shape[0], I))
        dev = gy_2d.device
        pk = layer._frozen_packed
        assert pk is not None
        c_u8, a_pk, b_pk = pk.resolved_tensors(dev)
        tau_t = layer.tau_base.detach().float() if layer.tau_base is not None else pk.resolved_scalar_tensors(dev)[0]
        tau_t = torch.where(torch.isfinite(tau_t), tau_t, 0.0)
        fmax_x = torch.finfo(gy_2d.dtype).max
        gy_clean = torch.where(torch.isfinite(gy_2d), gy_2d.detach().float(), 0.0)
        gy_r_s, e_gy_r, iz_gy_r = _scale_rows_2e(gy_clean)
        tau_s, e_tau, iz_tau = _scale_global_2e(tau_t)
        fast_ba_b: Optional[Tuple[torch.Tensor, torch.Tensor]] = getattr(layer, "_fast_plasticity_ba", None)
        if (
            dev.type == "mps"
            and _MSL_SUPPORTED
            and gy_2d.dtype in _MSL_FLOAT_DTYPES
            and (I % 64 == 0)
            and (layer.scar_rank == 0 or a_pk.numel() == 0 or (layer.scar_rank % 4 == 0))
        ):
            if self.vor_u8_or_i8.device != dev:
                self.vor_u8_or_i8 = self.vor_u8_or_i8.to(dev)
            if self._gamma_scar_dev.device != dev:
                self._gamma_scar_dev = self._gamma_scar_dev.to(dev)
            ap_arg = fast_ba_b[1] if (fast_ba_b is not None and fast_ba_b[0].numel() > 0) else None
            bp_arg = fast_ba_b[0] if (fast_ba_b is not None and fast_ba_b[0].numel() > 0) else None
            has_scar: bool = (
                layer.scar_rank > 0
                and a_pk.numel() > 0
                and b_pk.numel() > 0
                and (layer.scar_rank % 4 == 0)
            )
            if has_scar:
                gam_t = torch.where(torch.isfinite(self._gamma_scar_dev), self._gamma_scar_dev, 0.0)
                gam_s, e_gam, iz_gam = _scale_global_2e(gam_t)
                grad_x = msl_e8_fwht64_ternary_vernier_bwd_x(
                    gy_r_s,
                    c_u8,
                    a_pk,
                    b_pk,
                    torch.where(iz_tau, torch.zeros_like(tau_s), tau_s),
                    torch.where(iz_gam, torch.zeros_like(gam_s), gam_s),
                    vor_packed=self.vor_u8_or_i8,
                    v_delta=self._v_delta,
                    vernier_bits=self.vernier_bits,
                    ap_f16=ap_arg,
                    bp_f16=bp_arg,
                    e_tau=torch.where(iz_tau, e_gam, e_tau),
                    e_gam=torch.where(iz_gam, e_tau, e_gam),
                    e_x=e_gy_r,
                    lut_e8=layer.lut_e8,
                )
                return torch.where(
                    torch.logical_or(iz_gy_r, torch.logical_and(iz_tau, iz_gam)),
                    torch.zeros_like(grad_x),
                    grad_x,
                ).clamp(-fmax_x, fmax_x).to(
                    gy_2d.dtype
                )
            grad_x = msl_e8_fwht64_ternary_vernier_bwd_x(
                gy_r_s,
                c_u8,
                None,
                None,
                tau_s,
                0.0,
                vor_packed=self.vor_u8_or_i8,
                v_delta=self._v_delta,
                vernier_bits=self.vernier_bits,
                ap_f16=ap_arg,
                bp_f16=bp_arg,
                e_tau=e_tau,
                e_x=e_gy_r,
                lut_e8=layer.lut_e8,
            )
            return torch.where(iz_gy_r | iz_tau, torch.zeros_like(grad_x), grad_x).clamp(-fmax_x, fmax_x).to(
                gy_2d.dtype
            )

        inv_sqrt_i = 1.0 / math.sqrt(float(I))
        if dev.type == "cuda":
            w_tc = pk.resolved_w_rot_bf16(dev, layer.lut_e8)
            grad_xr_s = _cuda_tc_gemm_f32(gy_r_s, w_tc, a_is_2e_scaled=True, b_is_bounded=True) * (tau_s * inv_sqrt_i)
        else:
            w_q_rot = layer.lut_e8.to(dev)[c_u8.long()].reshape(O, I)
            grad_xr_s = (gy_r_s @ w_q_rot) * (tau_s * inv_sqrt_i)
        grad_xr_s = grad_xr_s + self.backward_subvoronoi_delta(gy_r_s, tau_s)
        gx_base_s = fwht64_rademacher(grad_xr_s, layer.signs.to(dev), inverse=True)
        if fast_ba_b is not None and fast_ba_b[0].numel() > 0:
            bp_t = fast_ba_b[0].to(dev).float()
            ap_t = fast_ba_b[1].to(dev).float()
            bp_f = torch.where(torch.isfinite(bp_t), bp_t, 0.0)
            ap_f = torch.where(torch.isfinite(ap_t), ap_t, 0.0)
            gx_base_s = gx_base_s + tau_s * ((gy_r_s @ bp_f) @ ap_f)
        a_f32, b_f32, gam_t = self._get_ternary_ab_f32(dev)
        if a_f32 is not None and b_f32 is not None:
            gam_t = torch.where(torch.isfinite(gam_t), gam_t, 0.0)
            gam_s, e_gam, iz_gam = _scale_global_2e(gam_t)
            sc_s_u = 1.0 / math.sqrt(float(I * max(1, layer.scar_rank)))
            gx_scar_s = ((gy_r_s @ b_f32) @ a_f32) * (gam_s * sc_s_u)
            e_comb = torch.where(
                iz_tau,
                torch.where(iz_gam, torch.zeros_like(e_tau), e_gam),
                torch.where(iz_gam, e_tau, torch.maximum(e_tau, e_gam)),
            )
            t_base = torch.where(iz_tau, torch.zeros_like(gx_base_s), _scale_by_pow2_2step(gx_base_s, e_tau - e_comb))
            t_scar = torch.where(iz_gam, torch.zeros_like(gx_scar_s), _scale_by_pow2_2step(gx_scar_s, e_gam - e_comb))
            grad_x = _scale_by_pow2_3step(t_base + t_scar, e_gy_r + e_comb)
            return torch.where(iz_gy_r | (iz_tau & iz_gam), torch.zeros_like(grad_x), grad_x).clamp(-fmax_x, fmax_x).to(
                gy_2d.dtype
            )
        grad_x = _scale_by_pow2_3step(gx_base_s, e_gy_r + e_tau)
        return torch.where(iz_gy_r | iz_tau, torch.zeros_like(grad_x), grad_x).clamp(-fmax_x, fmax_x).to(gy_2d.dtype)

    def _install_layer_delegates_(self) -> None:
        layer = self.layer
        if not hasattr(layer, "_orig_vor_forward"):
            object.__setattr__(layer, "_orig_vor_forward", layer.forward)
            object.__setattr__(layer, "_orig_vor_fwd_cached", layer.forward_cached_for_analytic_bwd)
            object.__setattr__(layer, "_orig_vor_acc_bwd", layer.accumulate_analytic_bwd)
            object.__setattr__(layer, "_orig_vor_to_packed", layer.to_packed)
            object.__setattr__(layer, "_orig_vor_freeze_to_packed", layer.freeze_to_packed)

        upd_ref = weakref.ref(self)

        @torch.no_grad()
        def _wrapped_forward(x: torch.Tensor) -> torch.Tensor:
            upd = upd_ref()
            if upd is None or (not upd._uses_subvoronoi_forward) or layer._frozen_packed is None:
                return layer._orig_vor_forward(x)  # type: ignore[attr-defined]
            return upd._forward_subvoronoi_impl(x)

        def _wrapped_fwd_cached(
            x_unit_2d: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
            upd = upd_ref()
            if upd is None or (not upd._uses_subvoronoi_forward) or layer._frozen_packed is None:
                return layer._orig_vor_fwd_cached(x_unit_2d)  # type: ignore[attr-defined]
            return upd._forward_cached_subvoronoi_impl(x_unit_2d)

        def _wrapped_acc_bwd(
            gy_2d: torch.Tensor,
            xf_2d: torch.Tensor,
            x_rot_2d: torch.Tensor,
            xa_2d: Optional[torch.Tensor],
            ys_2d: Optional[torch.Tensor],
        ) -> torch.Tensor:
            upd = upd_ref()
            if upd is None or (not upd._uses_subvoronoi_forward) or layer._frozen_packed is None:
                return layer._orig_vor_acc_bwd(gy_2d, xf_2d, x_rot_2d, xa_2d, ys_2d)  # type: ignore[attr-defined]
            return upd._accumulate_analytic_bwd_impl(gy_2d)

        def _wrapped_to_packed(device: Optional[torch.device | str] = None):
            upd = upd_ref()
            if upd is not None:
                target_dev = torch.device("cpu") if device is None else torch.device(device)
                with torch.no_grad():
                    flushed = upd.flush_fast_plasticity_(final_export=True)
                    if (
                        not flushed
                        and (not upd._scars_healed_for_current_state)
                        and layer.scar_rank > 0
                        and layer._frozen_packed is not None
                    ):
                        upd.heal_ternary_scars_only_()
                    upd._scars_healed_for_current_state = True
                    if layer._frozen_packed is not None:
                        if target_dev.type == "cpu":
                            if layer.tau_base is not None:
                                layer._frozen_packed._tau_base_host = float(layer.tau_base.detach().item())
                            layer._frozen_packed._gamma_scar_host = float(upd._gamma_scar_dev.detach().item())
                        else:
                            if layer.tau_base is not None:
                                layer._frozen_packed._tau_dev_override = layer.tau_base.detach().to(
                                    target_dev, dtype=torch.float32
                                ).reshape(()).clone()
                            layer._frozen_packed._gamma_dev_override = upd._gamma_scar_dev.detach().to(
                                target_dev, dtype=torch.float32
                            ).reshape(()).clone()
                out_pk = layer._orig_vor_to_packed(device=device)  # type: ignore[attr-defined]
                if layer._frozen_packed is not None:
                    layer._frozen_packed._gamma_dev_override = upd._gamma_scar_dev
                    if layer.tau_base is not None:
                        layer._frozen_packed._tau_dev_override = layer.tau_base.detach().to(
                            upd._gamma_scar_dev.device, dtype=torch.float32
                        ).reshape(())
                return out_pk
            return layer._orig_vor_to_packed(device=device)  # type: ignore[attr-defined]

        def _wrapped_freeze_to_packed():
            upd = upd_ref()
            if upd is not None:
                pk = layer.to_packed(device=layer.signs.device)
                layer.load_frozen_packed(pk)
                upd._restore_layer_delegates_()
                return pk
            return layer._orig_vor_freeze_to_packed()  # type: ignore[attr-defined]

        object.__setattr__(layer, "forward", _wrapped_forward)
        object.__setattr__(layer, "forward_cached_for_analytic_bwd", _wrapped_fwd_cached)
        object.__setattr__(layer, "accumulate_analytic_bwd", _wrapped_acc_bwd)
        object.__setattr__(layer, "to_packed", _wrapped_to_packed)
        object.__setattr__(layer, "freeze_to_packed", _wrapped_freeze_to_packed)
        self._delegates_installed = True

    def _restore_layer_delegates_(self) -> None:
        layer = self.layer
        if hasattr(layer, "_orig_vor_forward"):
            object.__setattr__(layer, "forward", layer._orig_vor_forward)  # type: ignore[attr-defined]
            object.__setattr__(layer, "forward_cached_for_analytic_bwd", layer._orig_vor_fwd_cached)  # type: ignore[attr-defined]
            object.__setattr__(layer, "accumulate_analytic_bwd", layer._orig_vor_acc_bwd)  # type: ignore[attr-defined]
            object.__setattr__(layer, "to_packed", layer._orig_vor_to_packed)  # type: ignore[attr-defined]
            object.__setattr__(layer, "freeze_to_packed", layer._orig_vor_freeze_to_packed)  # type: ignore[attr-defined]
        self._delegates_installed = False

    def _ensure_layer_delegates_installed(self) -> None:
        if not self._delegates_installed and self.layer._frozen_packed is not None:
            self._install_layer_delegates_()

    @torch.no_grad()
    def _crystallize_initial_layer_state_(self) -> None:
        layer = self.layer
        O, I = layer.out_features, layer.in_features
        dev = layer.signs.device
        sqrt_i = math.sqrt(float(I))

        if layer._frozen_packed is None:
            assert layer.weight_sphere is not None and layer.tau_base is not None
            w_u0 = project_rows_to_unit_sphere(layer.weight_sphere.detach().float()).to(dev)
            w_rot0 = fwht64_rademacher(w_u0, layer.signs.to(dev), inverse=False) * sqrt_i
            pk = layer.to_packed(device=dev)
            pk.codes_u8 = pk.codes_u8.to(dev)
            pk.a_tern_packed = pk.a_tern_packed.to(dev)
            pk.b_tern_packed = pk.b_tern_packed.to(dev)
            tau_t = layer.tau_base.detach().to(dev, dtype=torch.float32).reshape(())
            layer._frozen_packed = pk
            self._gamma_scar_dev.copy_(pk.resolved_scalar_tensors(dev)[1].detach().to(dev, dtype=torch.float32).reshape(()))
            pk._gamma_dev_override = self._gamma_scar_dev
            wq_rot0 = layer.lut_e8.to(dev)[pk.codes_u8.long()].reshape(O, I)
            res_rot0 = w_rot0 - wq_rot0
            a_f32, b_f32, gam_t = self._get_ternary_ab_f32(dev)
            if a_f32 is not None and b_f32 is not None:
                tau_abs_t = tau_t.abs()
                tau_safe_t = torch.where(tau_abs_t > 1e-12, tau_t, 1.0)
                sc_rot_t = torch.where(
                    (gam_t.abs() > 0.0) & (tau_abs_t > 1e-12),
                    gam_t / (tau_safe_t * math.sqrt(float(pk.scar_rank))),
                    0.0,
                )
                s_tern_rot0 = fwht64_rademacher((b_f32 @ a_f32) * sc_rot_t, layer.signs.to(dev), inverse=False)
                res_rot0 = res_rot0 - s_tern_rot0
            self.vor_u8_or_i8 = self._pack_vernier_from_rot_res(res_rot0)
            self._vernier_known_zero = False
        else:
            pk = layer._frozen_packed
            c_u8, a_pk, b_pk = pk.resolved_tensors(dev)
            pk.codes_u8 = c_u8.clone()
            pk.a_tern_packed = a_pk.clone()
            pk.b_tern_packed = b_pk.clone()
            pk._mmap_views = None
            pk._gamma_dev_override = self._gamma_scar_dev
            tau_t = (
                layer.tau_base.detach().to(dev, dtype=torch.float32).reshape(())
                if layer.tau_base is not None
                else pk.resolved_scalar_tensors(dev)[0].detach().to(dev, dtype=torch.float32).reshape(())
            )
            preserved = getattr(layer, "_preserved_subvoronoi_state", None)
            prev_upd = self._prev_subvoronoi_upd
            if preserved is not None:
                object.__setattr__(layer, "_preserved_subvoronoi_state", None)
                vor_src, bits_src, gam_src, bp_src, ap_src = preserved
                if int(bits_src) == int(self.vernier_bits):
                    self.vor_u8_or_i8 = vor_src.detach().to(dev).clone()
                else:
                    v_del_src = self.VORONOI_DELTA_4BIT if int(bits_src) == 4 else self.VORONOI_DELTA_8BIT
                    chunk_r = self.tile_rows * self.batch_tiles
                    vor_parts = []
                    for r0 in range(0, O, chunk_r):
                        r1 = min(O, r0 + chunk_r)
                        sl = vor_src[r0:r1].to(dev)
                        q_s = _unpack_signed_i4_nibbles(sl).to(torch.int16) if int(bits_src) == 4 else sl.to(torch.int16)
                        vor_parts.append(self._pack_vernier_from_rot_res(q_s.float() * v_del_src))
                    self.vor_u8_or_i8 = torch.cat(vor_parts, dim=0)
                if gam_src is not None:
                    self._gamma_scar_dev.copy_(gam_src.detach().to(dev, dtype=torch.float32).reshape(()))
                preserved_ba = (bp_src, ap_src) if (bp_src is not None and ap_src is not None) else None
                self._vernier_known_zero = False
            elif prev_upd is not None:
                if prev_upd.fast_scar_rank > 0 and self.fast_scar_rank == 0 and prev_upd.bp_f16 is not None:
                    prev_upd.flush_fast_scar_into_vernier_(1.0)
                if int(prev_upd.vernier_bits) == int(self.vernier_bits):
                    self.vor_u8_or_i8 = prev_upd.vor_u8_or_i8.detach().to(dev).clone()
                else:
                    v_del_src = prev_upd._v_delta
                    chunk_r = self.tile_rows * self.batch_tiles
                    vor_parts = []
                    for r0 in range(0, O, chunk_r):
                        r1 = min(O, r0 + chunk_r)
                        q_s = prev_upd._unpack_vernier_slice_i16(r0, r1).to(dev)
                        vor_parts.append(self._pack_vernier_from_rot_res(q_s.float() * v_del_src))
                    self.vor_u8_or_i8 = torch.cat(vor_parts, dim=0)
                self._gamma_scar_dev.copy_(prev_upd._gamma_scar_dev.detach().to(dev, dtype=torch.float32).reshape(()))
                preserved_ba = (
                    (prev_upd.bp_f16, prev_upd.ap_f16)
                    if (
                        self.fast_scar_rank > 0
                        and prev_upd.fast_scar_rank == self.fast_scar_rank
                        and prev_upd.bp_f16 is not None
                        and prev_upd.ap_f16 is not None
                    )
                    else None
                )
                object.__setattr__(layer, "_owned_subvoronoi_updater", None)
                self._vernier_known_zero = bool(getattr(prev_upd, "_vernier_known_zero", False))
            else:
                if self.vernier_bits == 4:
                    self.vor_u8_or_i8 = torch.full((O, I // 2), 0x88, dtype=torch.uint8, device=dev)
                else:
                    self.vor_u8_or_i8 = torch.zeros((O, I), dtype=torch.int8, device=dev)
                preserved_ba = None
                self._vernier_known_zero = True
            self._invalidate_ternary_cache_()

        layer.register_parameter("weight_sphere", None)
        layer.register_parameter("a_scar", None)
        layer.register_parameter("b_scar", None)
        layer.register_parameter("gamma_scar", None)
        layer.tau_base = nn.Parameter(tau_t.clone(), requires_grad=False)
        layer._cached_w_q_rot = None
        layer._cached_w_q_rot_bf16 = None
        layer._cached_a_t = None
        layer._cached_b_t = None

        if self.vernier_bits == 4:
            self.mom_q = torch.full((O, I // 2), 0x88, dtype=torch.uint8, device=dev)
        else:
            self.mom_q = torch.zeros((O, I), dtype=torch.int8, device=dev)
        self.mom_sc_f16 = torch.zeros((O, self.n_blk), dtype=torch.float16, device=dev)

        if self.fast_scar_rank > 0:
            if "preserved_ba" in locals() and preserved_ba is not None:
                self.bp_f16 = preserved_ba[0].detach().to(dev, dtype=torch.float16).clone()
                self.ap_f16 = preserved_ba[1].detach().to(dev, dtype=torch.float16).clone()
                self._fast_ba_known_zero = False
            else:
                self.bp_f16 = torch.zeros((O, self.fast_scar_rank), dtype=torch.float16, device=dev)
                self.ap_f16 = build_harmonic_unit_frame(self.fast_scar_rank, I, phase_seed=777, device=dev).to(
                    torch.float16
                )
                self._fast_ba_known_zero = True
            object.__setattr__(self.layer, "_fast_plasticity_ba", (self.bp_f16, self.ap_f16))
        else:
            self._fast_ba_known_zero = True
            object.__setattr__(self.layer, "_fast_plasticity_ba", None)
        self._preserve_operator_norm_anneal: bool = False
        self._vernier_q_cap: Optional[int] = None
        self._install_layer_delegates_()

    @torch.no_grad()
    def _pack_vernier_from_rot_res(self, res_rot: torch.Tensor) -> torch.Tensor:
        lo, hi = self._q_lo_hi
        q = torch.round(res_rot / self._v_delta).clamp(float(lo), float(hi)).to(torch.int8)
        return _pack_signed_i4_nibbles(q) if self.vernier_bits == 4 else q.contiguous()

    @torch.no_grad()
    def _unpack_vernier_slice_i16(self, r0: int, r1: int) -> torch.Tensor:
        sl = self.vor_u8_or_i8[r0:r1]
        if self.vernier_bits == 4:
            return _unpack_signed_i4_nibbles(sl).to(torch.int16)
        return sl.to(torch.int16)

    @torch.no_grad()
    def _write_vernier_slice_i8_(self, r0: int, r1: int, q_i8: torch.Tensor) -> None:
        self._vernier_known_zero = False
        if self.vernier_bits == 4:
            self.vor_u8_or_i8[r0:r1] = _pack_signed_i4_nibbles(q_i8)
        else:
            self.vor_u8_or_i8[r0:r1] = q_i8

    @torch.no_grad()
    def _dequant_mom_slice(self, r0: int, r1: int) -> torch.Tensor:
        if self.vernier_bits == 4:
            return dequant_block64_int4(self.mom_q[r0:r1], self.mom_sc_f16[r0:r1])
        return _dequant_block64_int8(self.mom_q[r0:r1], self.mom_sc_f16[r0:r1])

    @torch.no_grad()
    def _pack_mom_slice_(self, r0: int, r1: int, m_f32: torch.Tensor) -> None:
        if self.vernier_bits == 4:
            u8_m, sc_m, _ = pack_block64_int4(m_f32)
            self.mom_q[r0:r1] = u8_m
            self.mom_sc_f16[r0:r1] = sc_m
        else:
            i8_m, sc_m = _pack_block64_int8(m_f32)
            self.mom_q[r0:r1] = i8_m
            self.mom_sc_f16[r0:r1] = sc_m

    @torch.no_grad()
    def _reconstruct_w_u_slice(
        self,
        r0: int,
        r1: int,
        *,
        unit_norm: bool = True,
        fast_ba_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        layer = self.layer
        pk = layer._frozen_packed
        assert pk is not None
        dev = layer.signs.device
        if self.vor_u8_or_i8.device != dev:
            self.vor_u8_or_i8 = self.vor_u8_or_i8.to(dev)
        I = layer.in_features
        sqrt_i = math.sqrt(float(I))
        lut = layer.lut_e8.to(dev)
        c_rows = r1 - r0

        w_rot_base = lut[pk.codes_u8[r0:r1].to(dev).long()].reshape(c_rows, I)
        q_i16 = self._unpack_vernier_slice_i16(r0, r1)
        w_std = fwht64_rademacher((w_rot_base + q_i16.float() * self._v_delta) / sqrt_i, layer.signs.to(dev), inverse=True)
        if self.fast_scar_rank > 0 and self.bp_f16 is not None and self.ap_f16 is not None and fast_ba_scale != 0.0:
            w_std = w_std + (self.bp_f16[r0:r1].to(dev).float() @ self.ap_f16.to(dev).float()) * float(fast_ba_scale)
        a_f32, b_f32, gam_t = self._get_ternary_ab_f32(dev)
        if a_f32 is not None and b_f32 is not None:
            tau_t = layer.tau_base.detach().float() if layer.tau_base is not None else pk.resolved_scalar_tensors(dev)[0]
            tau_abs_t = tau_t.abs()
            tau_safe_t = torch.where(tau_abs_t > 1e-12, tau_t, 1.0)
            sc_std = torch.where(
                (gam_t.abs() > 0.0) & (tau_abs_t > 1e-12),
                (gam_t / math.sqrt(float(I * max(1, layer.scar_rank)))) / tau_safe_t,
                0.0,
            )
            w_std = w_std + (b_f32[r0:r1] @ a_f32) * sc_std
        out_w = project_rows_to_unit_sphere(w_std) if unit_norm else w_std
        return out_w, w_rot_base, q_i16

    @torch.no_grad()
    def reconstruct_w_u(self) -> torch.Tensor:
        """Reconstructs the sub-Voronoi unit-sphere weight matrix `[O, I]` on demand (`0` resident storage)."""
        O = self.layer.out_features
        chunk_r = self.tile_rows * self.batch_tiles
        return torch.cat([self._reconstruct_w_u_slice(r0, min(O, r0 + chunk_r))[0] for r0 in range(0, O, chunk_r)], dim=0)

    @torch.no_grad()
    def _commit_rot_delta_to_vernier_and_crystal_(
        self,
        r0: int,
        r1: int,
        d_rot: torch.Tensor,
        step_seed_offset: int = 0,
        active_mask: Optional[torch.Tensor] = None,
    ) -> None:
        layer = self.layer
        pk = layer._frozen_packed
        assert pk is not None
        dev = self.vor_u8_or_i8.device
        I = layer.in_features
        sqrt_i = math.sqrt(float(I))
        lut = layer.lut_e8.to(dev)
        c_rows = r1 - r0
        lo, hi = self._q_lo_hi
        v_del = self._v_delta

        old_c = pk.codes_u8[r0:r1].to(dev)
        w_rot_base = lut[old_c.long()].reshape(c_rows, I)
        q_old = self._unpack_vernier_slice_i16(r0, r1)

        u_w = _noble8_kronecker_dither_u01(r0, c_rows, I, self.step_count + step_seed_offset, dev)
        dq_int = torch.floor((d_rot / v_del) + u_w).to(torch.int16)
        q_cand = (q_old + dq_int).clamp(lo, hi)

        if getattr(self, "_preserve_operator_norm_anneal", False):
            w_base_target = w_rot_base + q_cand.float() * v_del
        else:
            a_f32, b_f32, gam_t = self._get_ternary_ab_f32(dev)
            if a_f32 is not None and b_f32 is not None:
                tau_t = layer.tau_base.detach().float() if layer.tau_base is not None else pk.resolved_scalar_tensors(dev)[0]
                tau_abs_t = tau_t.abs()
                tau_safe_t = torch.where(tau_abs_t > 1e-12, tau_t, 1.0)
                sc_rot_t = torch.where(
                    (gam_t.abs() > 0.0) & (tau_abs_t > 1e-12),
                    gam_t / (tau_safe_t * math.sqrt(float(max(1, layer.scar_rank)))),
                    0.0,
                )
                s_tern_rot = fwht64_rademacher((b_f32[r0:r1] @ a_f32) * sc_rot_t, layer.signs.to(dev), inverse=False)
                w_rot_total = project_rows_to_unit_sphere(w_rot_base + q_cand.float() * v_del + s_tern_rot) * sqrt_i
                w_base_target = w_rot_total - s_tern_rot
            else:
                w_base_target = project_rows_to_unit_sphere(w_rot_base + q_cand.float() * v_del) * sqrt_i
        c0_new, wq_rot_new = _assign_e8_chunk_fast(layer, w_base_target)
        cell_changed = (old_c != c0_new).unsqueeze(-1).expand(-1, -1, 8).reshape(c_rows, I)
        q_recenter = torch.round((w_base_target - wq_rot_new) / v_del).clamp(float(lo), float(hi)).to(torch.int16)
        q_final = torch.where(cell_changed, q_recenter, q_cand).to(torch.int8)

        if active_mask is not None:
            c0_new = torch.where(active_mask, c0_new, old_c)
            q_final = torch.where(active_mask, q_final, q_old.to(torch.int8))
            self._total_code0_flips_t.add_(torch.where(active_mask, (old_c != c0_new).sum(), 0))
        else:
            self._total_code0_flips_t.add_((old_c != c0_new).sum())
        pk.codes_u8[r0:r1] = c0_new.to(pk.codes_u8.device)
        self._write_vernier_slice_i8_(r0, r1, q_final)

        if self._dev_shell_mig_4x4.device != dev:
            self._dev_shell_mig_4x4 = self._dev_shell_mig_4x4.to(dev)
            self._dev_vernier_hist8 = self._dev_vernier_hist8.to(dev)
            self._dev_vernier_stats_t = self._dev_vernier_stats_t.to(dev)
        chg_b = old_c != c0_new
        chg_i = chg_b.to(torch.int64)
        s_old = (old_c > 0).to(torch.int64) + (old_c > 112).to(torch.int64) + (old_c > 240).to(torch.int64)
        s_new = (c0_new > 0).to(torch.int64) + (c0_new > 112).to(torch.int64) + (c0_new > 240).to(torch.int64)
        mig_idx = chg_i * (s_old * 4 + s_new) + (1 - chg_i) * 16
        sink17_2d = torch.zeros((c_rows, 17), dtype=torch.int64, device=dev)
        sink17_2d.scatter_add_(1, mig_idx, torch.ones_like(mig_idx, dtype=torch.int64))
        self._dev_shell_mig_4x4.add_(sink17_2d[:, :16].sum(dim=0).reshape(4, 4))

        q_wall = 7.0 if self.vernier_bits == 4 else 127.0
        qf_abs = q_final.detach().float().abs()
        p_wall = (qf_abs / q_wall).clamp(0.0, 1.0)
        v_bin = (p_wall * 8.0).to(torch.int64).clamp(0, 7)
        if active_mask is not None:
            act_i = active_mask.to(torch.int64)
            v_bin = act_i * v_bin + (1 - act_i) * 8
        sink9_2d = torch.zeros((c_rows, 9), dtype=torch.int64, device=dev)
        sink9_2d.scatter_add_(1, v_bin, torch.ones_like(v_bin, dtype=torch.int64))
        if r0 == 0:
            dec_h8 = (self._dev_vernier_hist8 * 7) // 8
            if active_mask is not None:
                self._dev_vernier_hist8.copy_(torch.where(active_mask, dec_h8, self._dev_vernier_hist8))
            else:
                self._dev_vernier_hist8.copy_(dec_h8)
        self._dev_vernier_hist8.add_(sink9_2d[:, :8].sum(dim=0))
        cur_rms = torch.sqrt((qf_abs * float(v_del)).square().mean().clamp(min=0.0))
        cur_near = (p_wall >= 0.75).float().mean()
        cur_sat = (p_wall >= 0.99).float().mean()
        if active_mask is not None:
            self._dev_vernier_stats_t[0].copy_(
                torch.where(active_mask, 0.85 * self._dev_vernier_stats_t[0] + 0.15 * cur_rms, self._dev_vernier_stats_t[0])
            )
            self._dev_vernier_stats_t[1].copy_(
                torch.where(active_mask, 0.85 * self._dev_vernier_stats_t[1] + 0.15 * cur_near, self._dev_vernier_stats_t[1])
            )
            self._dev_vernier_stats_t[2].copy_(
                torch.where(active_mask, 0.85 * self._dev_vernier_stats_t[2] + 0.15 * cur_sat, self._dev_vernier_stats_t[2])
            )
        else:
            self._dev_vernier_stats_t[0].mul_(0.85).add_(cur_rms, alpha=0.15)
            self._dev_vernier_stats_t[1].mul_(0.85).add_(cur_near, alpha=0.15)
            self._dev_vernier_stats_t[2].mul_(0.85).add_(cur_sat, alpha=0.15)
        self._dev_vernier_stats_t[3].fill_(1.0)

    @torch.no_grad()
    def flush_fast_scar_into_vernier_(self, flush_fraction: float = 1.0) -> bool:
        if self.fast_scar_rank <= 0 or self.bp_f16 is None or self.ap_f16 is None or self._fast_ba_known_zero:
            return False
        frac = min(1.0, max(0.0, float(flush_fraction)))
        if frac == 0.0:
            return False
        layer = self.layer
        O, I = layer.out_features, layer.in_features
        dev = self.vor_u8_or_i8.device
        sqrt_i = math.sqrt(float(I))
        chunk_r = self.tile_rows * self.batch_tiles
        for r0 in range(0, O, chunk_r):
            r1 = min(O, r0 + chunk_r)
            fast_std = (self.bp_f16[r0:r1].float() @ self.ap_f16.float()) * frac
            fast_rot = fwht64_rademacher(fast_std, layer.signs.to(dev), inverse=False) * sqrt_i
            self._commit_rot_delta_to_vernier_and_crystal_(r0, r1, fast_rot, step_seed_offset=997)
        if frac >= 1.0 - 1e-6:
            self.bp_f16.zero_()
            self._fast_ba_known_zero = True
        else:
            self.bp_f16.mul_(1.0 - frac)
        self._scars_healed_for_current_state = False
        return True

    @torch.no_grad()
    def _project_crystal_residual_into_fast_ba_(self, residual_scale: float = 1.0) -> None:
        """Chunked top-`r_p` SVD projecting `w_u - (w_q + S_tern / tau)` into `(bp_f16, ap_f16)` (`0` `[O,I]` alloc)."""
        if self.fast_scar_rank <= 0 or self.bp_f16 is None or self.ap_f16 is None:
            return
        layer = self.layer
        pk = layer._frozen_packed
        if pk is None:
            return
        O, I = layer.out_features, layer.in_features
        r_p = self.fast_scar_rank
        if r_p <= 0 or O == 0 or I == 0:
            return
        dev = self.vor_u8_or_i8.device
        sqrt_i = math.sqrt(float(I))
        signs_d = layer.signs.to(dev)
        chunk_r = self._effective_chunk_rows()
        tau_t = layer.tau_base.detach().float() if layer.tau_base is not None else pk.resolved_scalar_tensors(dev)[0]
        tau_abs_t = tau_t.abs()
        has_tern = (
            pk.scar_rank > 0
            and pk.a_tern_packed.numel() > 0
            and pk.b_tern_packed.numel() > 0
        )
        if has_tern:
            _, a_pk, b_pk = pk.resolved_tensors(dev)
            at_f = unpack_ternary_2bit(a_pk).float()
            bt_f = unpack_ternary_2bit(b_pk).float()
            gam_t = self._gamma_scar_dev.to(dev)
            use_tern = (gam_t.abs() > 0.0) & (tau_abs_t > 1e-12)
            tau_safe = torch.where(tau_abs_t > 1e-12, tau_t, 1.0)
            sc_tern = torch.where(use_tern, (gam_t / math.sqrt(float(I * pk.scar_rank))) / tau_safe, 0.0)
        else:
            at_f, bt_f, sc_tern = None, None, 0.0

        def _missing_res(r0: int, r1: int) -> torch.Tensor:
            w_u_c, w_rot_b, _ = self._reconstruct_w_u_slice(r0, r1, unit_norm=False)
            w_q_c = fwht64_rademacher(w_rot_b / sqrt_i, signs_d, inverse=True)
            if has_tern and at_f is not None and bt_f is not None:
                s_c = (bt_f[r0:r1] @ at_f) * sc_tern
                return (w_u_c - (w_q_c + s_c)) * float(residual_scale)
            return (w_u_c - w_q_c) * float(residual_scale)

        k_sub = min(2 * r_p + 4, I, O)
        b_probe = build_harmonic_unit_frame(O, k_sub, phase_seed=607 + self.step_count, device=dev)
        g_proj = torch.zeros((I, k_sub), dtype=torch.float32, device=dev)
        for r0 in range(0, O, chunk_r):
            r1 = min(O, r0 + chunk_r)
            rem_c = _missing_res(r0, r1)
            g_proj.add_(rem_c.T @ b_probe[r0:r1])
        q_v = _qr_orthonormal_cols_safe(g_proj)
        del b_probe, g_proj
        m_qv_parts: List[torch.Tensor] = []
        for r0 in range(0, O, chunk_r):
            r1 = min(O, r0 + chunk_r)
            m_qv_parts.append(_missing_res(r0, r1) @ q_v)
        m_qv = torch.cat(m_qv_parts, dim=0)
        del m_qv_parts
        u_m, s_m, vh_m = _top_r_svd_small_safe(m_qv, r_p)
        sq = torch.sqrt(s_m[:r_p].clamp(min=1e-10))
        self.bp_f16 = (u_m[:, :r_p] * sq.unsqueeze(0)).to(torch.float16)
        self.ap_f16 = (sq.unsqueeze(1) * (vh_m[:r_p, :] @ q_v.T)).to(torch.float16)
        self._fast_ba_known_zero = False
        object.__setattr__(self.layer, "_fast_plasticity_ba", (self.bp_f16, self.ap_f16))

    @torch.no_grad()
    def flush_fast_plasticity_(self, final_export: bool = False) -> bool:
        """Flushes live `(bp_f16, ap_f16)` into Vernier + `E_8` crystal & heals `2-bit` scars."""
        if final_export or self.flush_mode == "hard_zero":
            flushed = self.flush_fast_scar_into_vernier_(flush_fraction=1.0)
            if flushed:
                self.heal_ternary_scars_only_()
            return flushed

        if self._uses_subvoronoi_forward and self.flush_mode == "progressive_decay":
            flushed = self.flush_fast_scar_into_vernier_(flush_fraction=self.progressive_flush_beta)
            if flushed:
                self.heal_ternary_scars_only_()
            return flushed

        flushed = self.flush_fast_scar_into_vernier_(flush_fraction=1.0)
        if flushed:
            self.heal_ternary_scars_only_()
            if (not self._uses_subvoronoi_forward) and self.fast_scar_rank > 0:
                res_sc = 1.0 if self.flush_mode == "rank_preserving_residual" else (1.0 - self.progressive_flush_beta)
                if res_sc > 1e-6:
                    self._project_crystal_residual_into_fast_ba_(residual_scale=res_sc)
        return flushed

    @torch.no_grad()
    def set_plasticity_gear_(
        self,
        vernier_bits: int,
        fast_scar_rank: int = 0,
    ) -> None:
        """Dynamic Elastic Plasticity Gear Shift (`4 <-> 8` vernier bits, `0 <-> r` fast scar) with `0` idle shock."""
        if vernier_bits not in (4, 8):
            raise ValueError(f"vernier_bits must be 4 or 8, got {vernier_bits}")
        was_healed = bool(self._scars_healed_for_current_state)
        self._scars_healed_for_current_state = False
        O, I = self.layer.out_features, self.layer.in_features
        dev = self.vor_u8_or_i8.device
        new_r = min(int(fast_scar_rank), O, I) if fast_scar_rank > 0 else 0

        did_flush = False
        if self.fast_scar_rank > 0 and new_r != self.fast_scar_rank:
            did_flush = self.flush_fast_plasticity_(final_export=(new_r == 0))

        if vernier_bits != self.vernier_bits:
            old_del = self._v_delta
            new_del = self.VORONOI_DELTA_4BIT if vernier_bits == 4 else self.VORONOI_DELTA_8BIT
            new_lo, new_hi = (-8, 7) if vernier_bits == 4 else (-127, 127)
            if self._vernier_known_zero:
                new_vor = (
                    torch.full((O, I // 2), 0x88, dtype=torch.uint8, device=dev)
                    if vernier_bits == 4
                    else torch.zeros((O, I), dtype=torch.int8, device=dev)
                )
            else:
                new_vor = (
                    torch.empty((O, I // 2), dtype=torch.uint8, device=dev)
                    if vernier_bits == 4
                    else torch.empty((O, I), dtype=torch.int8, device=dev)
                )
            new_mom_q = (
                torch.empty((O, I // 2), dtype=torch.uint8, device=dev)
                if vernier_bits == 4
                else torch.empty((O, I), dtype=torch.int8, device=dev)
            )
            new_mom_sc = torch.empty((O, self.n_blk), dtype=torch.float16, device=dev)

            chunk_r = self.tile_rows * self.batch_tiles
            for r0 in range(0, O, chunk_r):
                r1 = min(O, r0 + chunk_r)
                if not self._vernier_known_zero:
                    r_rot = self._unpack_vernier_slice_i16(r0, r1).float() * old_del
                    if vernier_bits == 4:
                        u_g = _noble8_kronecker_dither_u01(r0, r1 - r0, I, self.step_count + 571, dev)
                        q_new = torch.floor((r_rot / new_del) + u_g).clamp(float(new_lo), float(new_hi)).to(torch.int8)
                        new_vor[r0:r1] = _pack_signed_i4_nibbles(q_new)
                    else:
                        q_new = torch.round(r_rot / new_del).clamp(float(new_lo), float(new_hi)).to(torch.int8)
                        new_vor[r0:r1] = q_new

                m_f32 = self._dequant_mom_slice(r0, r1)
                if vernier_bits == 4:
                    mq, msc, _ = pack_block64_int4(m_f32)
                else:
                    mq, msc = _pack_block64_int8(m_f32)
                new_mom_q[r0:r1] = mq
                new_mom_sc[r0:r1] = msc

            self.vor_u8_or_i8 = new_vor
            self.mom_q = new_mom_q
            self.mom_sc_f16 = new_mom_sc
            self.vernier_bits = 4 if vernier_bits == 4 else 8

        if new_r == 0:
            self.bp_f16 = None
            self.ap_f16 = None
            self._fast_ba_known_zero = True
            object.__setattr__(self.layer, "_fast_plasticity_ba", None)
        elif new_r != self.fast_scar_rank or self.bp_f16 is None or self.ap_f16 is None:
            self.bp_f16 = torch.zeros((O, new_r), dtype=torch.float16, device=dev)
            self.ap_f16 = build_harmonic_unit_frame(new_r, I, phase_seed=777 + self.step_count, device=dev).to(torch.float16)
            self._fast_ba_known_zero = True
            object.__setattr__(self.layer, "_fast_plasticity_ba", (self.bp_f16, self.ap_f16))
        self.fast_scar_rank = new_r
        if new_r > 0 and (not self._uses_subvoronoi_forward) and self.flush_mode == "rank_preserving_residual":
            self.heal_ternary_scars_only_()
            self._project_crystal_residual_into_fast_ba_(residual_scale=1.0)
        elif was_healed and (not did_flush) and self._vernier_known_zero and (new_r == 0 or self._fast_ba_known_zero):
            self._scars_healed_for_current_state = True

    @torch.no_grad()
    def _fit_ternary_scar_to_residual_fn_(
        self,
        res_chunk_fn: Callable[[int, int], torch.Tensor],
        *,
        atls_iters: int = 2,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        layer = self.layer
        pk = layer._frozen_packed
        assert pk is not None
        O, I = layer.out_features, layer.in_features
        r_s = layer.scar_rank
        dev = self.vor_u8_or_i8.device
        if r_s <= 0 or O <= 0 or I <= 0:
            z_i8_a = torch.zeros((max(0, r_s), max(0, I)), dtype=torch.int8, device=dev)
            z_i8_b = torch.zeros((max(0, O), max(0, r_s)), dtype=torch.int8, device=dev)
            return (
                z_i8_a,
                z_i8_b,
                z_i8_a.float(),
                z_i8_b.float(),
                self._gamma_scar_dev.to(dev),
                torch.zeros((), dtype=torch.float32, device=dev),
                torch.ones((), dtype=torch.bool, device=dev),
            )
        chunk_r = self._effective_chunk_rows()
        fmax_f32 = float(torch.finfo(torch.float32).max)
        tau_t = layer.tau_base.detach().float() if layer.tau_base is not None else pk.resolved_scalar_tensors(dev)[0]
        tau_t = torch.nan_to_num(tau_t, nan=0.0, posinf=0.0, neginf=0.0)
        tau_abs = tau_t.abs()
        tau_zero = tau_abs <= 1e-12
        tau_safe_t = torch.where(tau_abs > 1e-12, tau_t, 1.0)
        tau_sgn = torch.where(tau_t < 0.0, -1.0, 1.0)

        rw = self.row_act_ema_f16.detach().to(device=dev, dtype=torch.float32).reshape(O, 1)
        rw = torch.where(torch.isfinite(rw), rw, 0.0).clamp(min=0.0)
        rw_max = rw.amax() if rw.numel() > 0 else rw.new_zeros(())
        has_rw = torch.isfinite(rw_max) & (rw_max > 1e-8)
        rw_safe = torch.where(has_rw, rw_max, 1.0)
        act_mask = torch.where(has_rw, (rw > (1e-6 * rw_safe)).float(), 1.0)
        svd_rw = torch.where(has_rw, act_mask * torch.sqrt((rw / rw_safe).clamp(min=1e-4, max=1.0)), 1.0)

        # Sterbenz-Dekker `2^E` global lossless scaling across `1e-40 .. +-FLT_MAX` (`0-ULP`, `0` overflow/underflow)
        amax_res = torch.zeros((), dtype=torch.float32, device=dev)
        cached_res: Optional[List[Tuple[int, int, torch.Tensor]]] = None
        if (O * I * 4) <= 8_388_608:
            raw_slices: List[Tuple[int, int, torch.Tensor]] = []
            for r0 in range(0, O, chunk_r):
                r1 = min(O, r0 + chunk_r)
                rc_raw = torch.nan_to_num(res_chunk_fn(r0, r1).float(), nan=0.0, posinf=fmax_f32, neginf=-fmax_f32)
                amax_res = torch.maximum(amax_res, rc_raw.abs().amax())
                raw_slices.append((r0, r1, rc_raw))
            e_res, iz_res = _pow2_exp_f32(amax_res)
            iz_res = iz_res | (amax_res <= 0.0)
            cached_res = [
                (r0, r1, torch.where(iz_res, torch.zeros_like(rc_raw), _scale_by_pow2_3step(rc_raw, -e_res)))
                for r0, r1, rc_raw in raw_slices
            ]
            del raw_slices
        else:
            for r0 in range(0, O, chunk_r):
                r1 = min(O, r0 + chunk_r)
                rc_raw = torch.nan_to_num(res_chunk_fn(r0, r1).float(), nan=0.0, posinf=fmax_f32, neginf=-fmax_f32)
                amax_res = torch.maximum(amax_res, rc_raw.abs().amax())
            e_res, iz_res = _pow2_exp_f32(amax_res)
            iz_res = iz_res | (amax_res <= 0.0)

        def _scaled_res_chunk(r0: int, r1: int) -> torch.Tensor:
            rc_raw = torch.nan_to_num(res_chunk_fn(r0, r1).float(), nan=0.0, posinf=fmax_f32, neginf=-fmax_f32)
            return torch.where(iz_res, torch.zeros_like(rc_raw), _scale_by_pow2_3step(rc_raw, -e_res))

        k_sub = min(2 * r_s + 4, I, O)
        _, a_pk_cur, _ = pk.resolved_tensors(dev)
        a_prev = unpack_ternary_2bit(a_pk_cur) if a_pk_cur.numel() > 0 else torch.zeros((1, I), device=dev)
        if a_prev.shape[0] < k_sub:
            extra = build_harmonic_unit_frame(k_sub - a_prev.shape[0], I, phase_seed=313 + self.step_count, device=dev)
            q_init = torch.cat((project_rows_to_unit_sphere(a_prev), extra), dim=0)
        else:
            q_init = project_rows_to_unit_sphere(a_prev[:k_sub])
        v_basis = _qr_orthonormal_cols_safe(q_init.T)

        cov_v = torch.zeros((I, v_basis.shape[1]), dtype=torch.float32, device=dev)
        if cached_res is not None:
            for r0, r1, res_raw in cached_res:
                res_u = res_raw * svd_rw[r0:r1]
                cov_v.add_(res_u.T @ (res_u @ v_basis))
        else:
            for r0 in range(0, O, chunk_r):
                r1 = min(O, r0 + chunk_r)
                res_u = _scaled_res_chunk(r0, r1) * svd_rw[r0:r1]
                cov_v.add_(res_u.T @ (res_u @ v_basis))

        q_right = _qr_orthonormal_cols_safe(cov_v)
        b_rows: List[torch.Tensor] = []
        if cached_res is not None:
            for r0, r1, res_raw in cached_res:
                b_rows.append((res_raw * svd_rw[r0:r1]) @ q_right)
        else:
            for r0 in range(0, O, chunk_r):
                r1 = min(O, r0 + chunk_r)
                b_rows.append((_scaled_res_chunk(r0, r1) * svd_rw[r0:r1]) @ q_right)
        b_small = torch.cat(b_rows, dim=0)
        u_full, s_top, vh_sub = _top_r_svd_small_safe(b_small, r_s)
        vh_full = vh_sub @ q_right.T

        s_sq = torch.sqrt(s_top.clamp(min=1e-12))
        _, a_i8 = quantize_ternary_pure(project_rows_to_unit_sphere(s_sq.unsqueeze(1) * vh_full))
        b_dir = (tau_sgn * u_full) * s_sq.unsqueeze(0) * act_mask
        _, b_i8 = quantize_ternary_pure(project_rows_to_unit_sphere(b_dir))
        af, bf = a_i8.float(), b_i8.float()

        inv_sqrt_ir = 1.0 / math.sqrt(float(I * r_s))
        inv_ir = 1.0 / float(I * r_s)

        def _eval_ab_corr(af_e: torch.Tensor, bf_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            num_t = torch.zeros((), dtype=torch.float32, device=dev)
            if cached_res is not None:
                for r0, r1, res_raw in cached_res:
                    res_u = res_raw * act_mask[r0:r1]
                    num_t = num_t + ((bf_e[r0:r1].T @ res_u) * af_e).sum()
            else:
                for r0 in range(0, O, chunk_r):
                    r1 = min(O, r0 + chunk_r)
                    res_u = _scaled_res_chunk(r0, r1) * act_mask[r0:r1]
                    num_t = num_t + ((bf_e[r0:r1].T @ res_u) * af_e).sum()
            num_t = num_t * inv_sqrt_ir
            den_t = ((bf_e.T @ bf_e) * (af_e @ af_e.T)).sum() * inv_ir
            score_t = num_t.abs() / torch.sqrt(den_t.clamp(min=1e-8))
            return num_t, den_t, score_t

        best_num, best_den, best_score = _eval_ab_corr(af, bf)

        for _ in range(max(0, int(atls_iters))):
            b_parts: List[torch.Tensor] = []
            if cached_res is not None:
                for r0, r1, res_raw in cached_res:
                    b_parts.append(((res_raw * svd_rw[r0:r1]) @ af.T) * tau_sgn * act_mask[r0:r1])
            else:
                for r0 in range(0, O, chunk_r):
                    r1 = min(O, r0 + chunk_r)
                    b_parts.append(((_scaled_res_chunk(r0, r1) * svd_rw[r0:r1]) @ af.T) * tau_sgn * act_mask[r0:r1])
            b_proj = torch.cat(b_parts, dim=0)
            _, b_c_i8 = quantize_ternary_pure(project_rows_to_unit_sphere(b_proj))
            bf_c = b_c_i8.float()

            a_proj = torch.zeros((r_s, I), dtype=torch.float32, device=dev)
            if cached_res is not None:
                for r0, r1, res_raw in cached_res:
                    a_proj.add_((bf_c[r0:r1] * tau_sgn).T @ (res_raw * svd_rw[r0:r1]))
            else:
                for r0 in range(0, O, chunk_r):
                    r1 = min(O, r0 + chunk_r)
                    a_proj.add_((bf_c[r0:r1] * tau_sgn).T @ (_scaled_res_chunk(r0, r1) * svd_rw[r0:r1]))
            _, a_c_i8 = quantize_ternary_pure(project_rows_to_unit_sphere(a_proj))
            af_c = a_c_i8.float()

            num_c, den_c, score_c = _eval_ab_corr(af_c, bf_c)
            better = (den_c > 1e-8) & torch.isfinite(score_c) & (score_c > best_score)
            a_i8 = torch.where(better, a_c_i8, a_i8)
            b_i8 = torch.where(better, b_c_i8, b_i8)
            af = torch.where(better, af_c, af)
            bf = torch.where(better, bf_c, bf)
            best_num = torch.where(better, num_c, best_num)
            best_den = torch.where(better, den_c, best_den)
            best_score = torch.where(better, score_c, best_score)

        tau_s, e_tau, iz_tau = _scale_global_2e(tau_t)
        numer_t = torch.where(iz_tau | iz_res, 0.0, _scale_by_pow2_3step(tau_s * best_num, e_tau + e_res))
        gam_cand = (numer_t / best_den.clamp(min=1e-8)).clamp(-fmax_f32, fmax_f32)
        ok_gam = (~tau_zero) & (~iz_res) & (best_den > 1e-8) & torch.isfinite(gam_cand)
        if self._gamma_scar_dev.device != dev:
            self._gamma_scar_dev = self._gamma_scar_dev.to(dev)
        gam_new = torch.where(ok_gam, gam_cand, torch.where(iz_res & (~tau_zero), torch.zeros_like(gam_cand), self._gamma_scar_dev))
        sc_new_std = torch.where(
            (gam_new.abs() > 0.0) & (~tau_zero),
            (gam_new * inv_sqrt_ir) / tau_safe_t,
            0.0,
        )
        return a_i8, b_i8, af, bf, gam_new, sc_new_std, tau_zero

    @torch.no_grad()
    def heal_ternary_scars_only_(
        self,
        *,
        preserve_operator_norm: bool = True,
        atls_iters: int = 2,
    ) -> None:
        layer = self.layer
        pk = layer._frozen_packed
        assert pk is not None
        O, I = layer.out_features, layer.in_features
        r_s = layer.scar_rank
        if r_s <= 0 or O == 0 or I == 0:
            return
        dev = self.vor_u8_or_i8.device
        sqrt_i = math.sqrt(float(I))
        signs_d = layer.signs.to(dev)
        chunk_r = self._effective_chunk_rows()
        use_unit = not bool(preserve_operator_norm)

        cached_slices: Optional[List[Tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = None
        if (O * I * 4) <= 8_388_608:
            cached_slices = []
            for r0 in range(0, O, chunk_r):
                r1 = min(O, r0 + chunk_r)
                w_u_c, w_rot_b, q_old_c = self._reconstruct_w_u_slice(r0, r1, unit_norm=use_unit)
                w_q_c = fwht64_rademacher(w_rot_b / sqrt_i, signs_d, inverse=True)
                cached_slices.append((r0, r1, w_u_c, w_q_c, q_old_c, w_u_c - w_q_c))

        def _res_chunk(r0: int, r1: int) -> torch.Tensor:
            if cached_slices is not None:
                idx = r0 // chunk_r
                if idx < len(cached_slices) and cached_slices[idx][0] == r0 and cached_slices[idx][1] == r1:
                    return cached_slices[idx][5]
            w_u_c, w_rot_b, _ = self._reconstruct_w_u_slice(r0, r1, unit_norm=use_unit)
            return w_u_c - fwht64_rademacher(w_rot_b / sqrt_i, signs_d, inverse=True)

        a_i8, b_i8, af, bf, gam_new, sc_new_std, tau_zero = self._fit_ternary_scar_to_residual_fn_(
            _res_chunk, atls_iters=atls_iters
        )

        # Split-Scar re-partition: rewrite `vor_u8_or_i8` onto `W_total - W_q - B_fast@A_fast - S_tern_new`
        # BEFORE overwriting `(a_tern_packed, b_tern_packed, _gamma_scar_dev)` so `_reconstruct_w_u_slice` sees `S_tern_old`!
        lo, hi = self._q_lo_hi
        v_del = self._v_delta
        has_fast_ba = self.fast_scar_rank > 0 and self.bp_f16 is not None and self.ap_f16 is not None
        if cached_slices is not None:
            for r0, r1, w_u_c, w_q_c, q_old_c, _ in cached_slices:
                s_new_std_c = (bf[r0:r1] @ af) * sc_new_std
                rem_std_c = w_u_c - (w_q_c + s_new_std_c)
                if has_fast_ba and self.bp_f16 is not None and self.ap_f16 is not None:
                    rem_std_c = rem_std_c - (self.bp_f16[r0:r1].float() @ self.ap_f16.float())
                rem_rot_c = fwht64_rademacher(rem_std_c, signs_d, inverse=False) * sqrt_i
                q_new_c = torch.round(rem_rot_c / v_del).clamp(float(lo), float(hi)).to(torch.int8)
                q_write_c = torch.where(tau_zero, q_old_c.to(torch.int8), q_new_c)
                self._write_vernier_slice_i8_(r0, r1, q_write_c)
        else:
            for r0 in range(0, O, chunk_r):
                r1 = min(O, r0 + chunk_r)
                w_u_c, w_rot_b, q_old_c = self._reconstruct_w_u_slice(r0, r1, unit_norm=use_unit)
                w_q_c = fwht64_rademacher(w_rot_b / sqrt_i, signs_d, inverse=True)
                s_new_std_c = (bf[r0:r1] @ af) * sc_new_std
                rem_std_c = w_u_c - (w_q_c + s_new_std_c)
                if has_fast_ba and self.bp_f16 is not None and self.ap_f16 is not None:
                    rem_std_c = rem_std_c - (self.bp_f16[r0:r1].float() @ self.ap_f16.float())
                rem_rot_c = fwht64_rademacher(rem_std_c, signs_d, inverse=False) * sqrt_i
                q_new_c = torch.round(rem_rot_c / v_del).clamp(float(lo), float(hi)).to(torch.int8)
                q_write_c = torch.where(tau_zero, q_old_c.to(torch.int8), q_new_c)
                self._write_vernier_slice_i8_(r0, r1, q_write_c)

        _, a_pk_old, b_pk_old = pk.resolved_tensors(dev)
        a_pk_new = pack_ternary_2bit(a_i8)
        b_pk_new = pack_ternary_2bit(b_i8)
        pk.a_tern_packed = torch.where(tau_zero, a_pk_old.to(a_pk_new.device), a_pk_new)
        pk.b_tern_packed = torch.where(tau_zero, b_pk_old.to(b_pk_new.device), b_pk_new)
        self._gamma_scar_dev.copy_(gam_new)
        pk._gamma_dev_override = self._gamma_scar_dev
        if pk._cuda_ab_f32_cache:
            pk._cuda_ab_f32_cache.clear()
        self._invalidate_ternary_cache_()
        self._scars_healed_for_current_state = True

    @torch.no_grad()
    def flush_vernier_to_crystal_(
        self,
        decay_alpha: float = 1.0,
        *,
        fast_ba_alpha: Optional[float] = None,
        preserve_operator_norm: bool = True,
        alt_passes: Optional[int] = None,
        atls_iters: int = 2,
    ) -> None:
        """Exact `FP32` chunked (`<= 32 MB`, `0` syncs) migration of Vernier + fast plasticity into `E_8` + `2-bit` ATLS scars."""
        alpha = min(1.0, max(0.0, float(decay_alpha)))
        ba_alpha = alpha if fast_ba_alpha is None else min(1.0, max(0.0, float(fast_ba_alpha)))
        if alpha <= 0.0 and ba_alpha <= 0.0:
            return
        layer = self.layer
        pk = layer._frozen_packed
        O, I = layer.out_features, layer.in_features
        if pk is None or O == 0 or I == 0:
            return
        dev = self.vor_u8_or_i8.device
        if pk.codes_u8.device != dev:
            c_u8, a_pk, b_pk = pk.resolved_tensors(dev)
            pk.codes_u8 = c_u8.clone()
            pk.a_tern_packed = a_pk.clone()
            pk.b_tern_packed = b_pk.clone()
            pk._mmap_views = None

        sqrt_i = math.sqrt(float(I))
        signs_d = layer.signs.to(dev)
        lut_d = layer.lut_e8.to(dev)
        chunk_r = self.tile_rows * self.batch_tiles
        lo, hi = self._q_lo_hi
        v_del = self._v_delta
        n_passes = int(alt_passes) if alt_passes is not None else (3 if alpha >= 1.0 - 1e-6 else 2)

        orig_codes = pk.codes_u8.to(dev).clone()
        has_fast_ba = self.fast_scar_rank > 0 and self.bp_f16 is not None and self.ap_f16 is not None
        orig_bp = self.bp_f16.to(dev) if (has_fast_ba and self.bp_f16 is not None) else None
        orig_ap_f = self.ap_f16.to(dev).float() if (has_fast_ba and self.ap_f16 is not None) else None

        tau_t = layer.tau_base.detach().float() if layer.tau_base is not None else pk.resolved_scalar_tensors(dev)[0]
        tau_t = torch.nan_to_num(tau_t, nan=0.0, posinf=0.0, neginf=0.0)
        tau_abs_t = tau_t.abs()
        tau_zero = tau_abs_t <= 1e-12
        tau_safe_t = torch.where(tau_abs_t > 1e-12, tau_t, 1.0)

        orig_a_f32, orig_b_f32, orig_gam_t = self._get_ternary_ab_f32(dev)
        if orig_a_f32 is not None and orig_b_f32 is not None:
            orig_a_f32 = orig_a_f32.clone()
            orig_b_f32 = orig_b_f32.clone()
            orig_sc_std: Optional[torch.Tensor] = torch.where(
                (orig_gam_t.abs() > 0.0) & (~tau_zero),
                (orig_gam_t / math.sqrt(float(I * max(1, layer.scar_rank)))) / tau_safe_t,
                0.0,
            )
        else:
            orig_sc_std = None

        def _perm_target_std(r0: int, r1: int) -> torch.Tensor:
            c_rows = r1 - r0
            w_rot_0 = lut_d[orig_codes[r0:r1].long()].reshape(c_rows, I)
            q_0 = self._unpack_vernier_slice_i16(r0, r1).float()
            w_std_0 = fwht64_rademacher((w_rot_0 + (alpha * q_0) * v_del) / sqrt_i, signs_d, inverse=True)
            if orig_bp is not None and orig_ap_f is not None and ba_alpha > 0.0:
                w_std_0 = w_std_0 + (orig_bp[r0:r1].float() @ orig_ap_f) * ba_alpha
            if orig_sc_std is not None and orig_a_f32 is not None and orig_b_f32 is not None:
                w_std_0 = w_std_0 + (orig_b_f32[r0:r1] @ orig_a_f32) * orig_sc_std
            if not preserve_operator_norm:
                w_std_0 = project_rows_to_unit_sphere(w_std_0)
            return w_std_0

        def _commit_tern(a_i8_c: torch.Tensor, b_i8_c: torch.Tensor, gam_c: torch.Tensor) -> None:
            _, a_pk_o, b_pk_o = pk.resolved_tensors(dev)
            a_pk_n = pack_ternary_2bit(a_i8_c)
            b_pk_n = pack_ternary_2bit(b_i8_c)
            pk.a_tern_packed = torch.where(tau_zero, a_pk_o.to(a_pk_n.device), a_pk_n)
            pk.b_tern_packed = torch.where(tau_zero, b_pk_o.to(b_pk_n.device), b_pk_n)
            self._gamma_scar_dev.copy_(gam_c)
            pk._gamma_dev_override = self._gamma_scar_dev
            if pk._cuda_ab_f32_cache:
                pk._cuda_ab_f32_cache.clear()
            self._invalidate_ternary_cache_()

        def _cur_tern_res(r0: int, r1: int) -> torch.Tensor:
            c_rows = r1 - r0
            w_rot_cur = lut_d[pk.codes_u8[r0:r1].to(dev).long()].reshape(c_rows, I)
            return _perm_target_std(r0, r1) - fwht64_rademacher(w_rot_cur / sqrt_i, signs_d, inverse=True)

        for _ in range(max(1, n_passes)):
            if layer.scar_rank > 0:
                a_i8_p, b_i8_p, _, _, gam_p, _, _ = self._fit_ternary_scar_to_residual_fn_(
                    _cur_tern_res, atls_iters=atls_iters
                )
                _commit_tern(a_i8_p, b_i8_p, gam_p)

            a_f32, b_f32, gam_t = self._get_ternary_ab_f32(dev)
            if a_f32 is not None and b_f32 is not None:
                sc_rot_t: Optional[torch.Tensor] = torch.where(
                    (gam_t.abs() > 0.0) & (~tau_zero),
                    gam_t / (tau_safe_t * math.sqrt(float(max(1, layer.scar_rank)))),
                    0.0,
                )
            else:
                sc_rot_t = None

            for r0 in range(0, O, chunk_r):
                r1 = min(O, r0 + chunk_r)
                w_perm_rot_c = fwht64_rademacher(_perm_target_std(r0, r1), signs_d, inverse=False) * sqrt_i
                if sc_rot_t is not None and a_f32 is not None and b_f32 is not None:
                    s_tern_rot_c = fwht64_rademacher((b_f32[r0:r1] @ a_f32) * sc_rot_t, signs_d, inverse=False)
                else:
                    s_tern_rot_c = 0.0
                c0_new, _ = _assign_e8_chunk_fast(layer, w_perm_rot_c - s_tern_rot_c)
                c0_eff = torch.where(tau_zero, orig_codes[r0:r1], c0_new)
                pk.codes_u8[r0:r1] = c0_eff.to(pk.codes_u8.device)

        if layer.scar_rank > 0:
            a_i8_f, b_i8_f, _, _, gam_f, _, _ = self._fit_ternary_scar_to_residual_fn_(
                _cur_tern_res, atls_iters=atls_iters
            )
            _commit_tern(a_i8_f, b_i8_f, gam_f)

        # Record exact net chamber flips & 4x4 shell migration (`orig_codes -> pk.codes_u8`) once per flush
        if self._dev_shell_mig_4x4.device != dev:
            self._dev_shell_mig_4x4 = self._dev_shell_mig_4x4.to(dev)
        for r0 in range(0, O, chunk_r):
            r1 = min(O, r0 + chunk_r)
            old_c = orig_codes[r0:r1]
            new_c = pk.codes_u8[r0:r1].to(dev)
            chg_fl = old_c != new_c
            self._total_code0_flips_t.add_(chg_fl.sum())
            s_o = (old_c > 0).to(torch.int64) + (old_c > 112).to(torch.int64) + (old_c > 240).to(torch.int64)
            s_n = (new_c > 0).to(torch.int64) + (new_c > 112).to(torch.int64) + (new_c > 240).to(torch.int64)
            chg_fi = chg_fl.to(torch.int64)
            m_i = chg_fi * (s_o * 4 + s_n) + (1 - chg_fi) * 16
            sk17_2d = torch.zeros((r1 - r0, 17), dtype=torch.int64, device=dev)
            sk17_2d.scatter_add_(1, m_i, torch.ones_like(m_i, dtype=torch.int64))
            self._dev_shell_mig_4x4.add_(sk17_2d[:, :16].sum(dim=0).reshape(4, 4))

        if alpha >= 1.0 - 1e-6:
            if self.bp_f16 is not None:
                self.bp_f16.zero_()
            self._fast_ba_known_zero = True
            if self.vernier_bits == 4:
                self.vor_u8_or_i8.fill_(0x88)
            else:
                self.vor_u8_or_i8.zero_()
            self._vernier_known_zero = True
            self._dev_vernier_hist8.zero_()
            self._dev_vernier_stats_t[:3].zero_()
        else:
            rem_scale = 1.0 - alpha
            a_f32_r, b_f32_r, gam_t_r = self._get_ternary_ab_f32(dev)
            if a_f32_r is not None and b_f32_r is not None:
                sc_rot_r: Optional[torch.Tensor] = torch.where(
                    (gam_t_r.abs() > 0.0) & (~tau_zero),
                    gam_t_r / (tau_safe_t * math.sqrt(float(max(1, layer.scar_rank)))),
                    0.0,
                )
            else:
                sc_rot_r = None
            for r0 in range(0, O, chunk_r):
                r1 = min(O, r0 + chunk_r)
                q_0 = self._unpack_vernier_slice_i16(r0, r1).float()
                w_perm_rot_c = fwht64_rademacher(_perm_target_std(r0, r1), signs_d, inverse=False) * sqrt_i
                wq_rot_fin = lut_d[pk.codes_u8[r0:r1].to(dev).long()].reshape(r1 - r0, I)
                if sc_rot_r is not None and a_f32_r is not None and b_f32_r is not None:
                    s_tern_rot_c = fwht64_rademacher((b_f32_r[r0:r1] @ a_f32_r) * sc_rot_r, signs_d, inverse=False)
                else:
                    s_tern_rot_c = 0.0
                quant_err_rot = w_perm_rot_c - wq_rot_fin - s_tern_rot_c
                q_rem_f = rem_scale * q_0 + (rem_scale * quant_err_rot) / v_del
                q_new_c = torch.round(q_rem_f).clamp(float(lo), float(hi)).to(torch.int8)
                q_write_c = torch.where(tau_zero, q_0.to(torch.int8), q_new_c)
                self._write_vernier_slice_i8_(r0, r1, q_write_c)
            if self.bp_f16 is not None:
                if ba_alpha >= 1.0 - 1e-6:
                    self.bp_f16.zero_()
                    self._fast_ba_known_zero = True
                else:
                    self.bp_f16.mul_(1.0 - ba_alpha)

        pk._dev_tensors_cache.clear()
        if hasattr(pk, "_cuda_w_bf16_cache"):
            pk._cuda_w_bf16_cache.clear()
        if hasattr(pk, "_cuda_ab_f32_cache"):
            pk._cuda_ab_f32_cache.clear()
        layer._cached_w_q_rot = None
        layer._cached_w_q_rot_bf16 = None
        self._scars_healed_for_current_state = True

    @torch.no_grad()
    def _orthogonalize_chunk_tiles(
        self,
        look_chunk: torch.Tensor,
        w_u_chunk: torch.Tensor,
        null_mats: Optional[torch.Tensor],
    ) -> torch.Tensor:
        c_rows, in_f = look_chunk.shape
        if c_rows > self.tile_rows and c_rows % self.tile_rows == 0:
            n_t = c_rows // self.tile_rows
            u_orth = _newton_schulz_batched(look_chunk.reshape(n_t, self.tile_rows, in_f), steps=5).reshape(c_rows, in_f)
        elif c_rows <= self.tile_rows:
            u_orth = _newton_schulz_batched(look_chunk.unsqueeze(0), steps=5).squeeze(0)
        else:
            parts: List[torch.Tensor] = [
                _newton_schulz_batched(look_chunk[s0 : min(c_rows, s0 + self.tile_rows)].unsqueeze(0), steps=5).squeeze(0)
                for s0 in range(0, c_rows, self.tile_rows)
            ]
            u_orth = torch.cat(parts, dim=0)

        u_orth.sub_((u_orth * w_u_chunk).sum(dim=-1, keepdim=True) * w_u_chunk)
        r_nrm = torch.linalg.vector_norm(u_orth, ord=2, dim=-1, keepdim=True)
        u_unit = torch.where(r_nrm > 1e-8, u_orth / r_nrm.clamp(min=1e-8), torch.zeros_like(u_orth))

        if null_mats is not None:
            ub = u_unit.reshape(c_rows, self.n_blk, 64).permute(1, 2, 0)
            u_step = torch.bmm(null_mats, ub).permute(2, 0, 1).reshape(c_rows, in_f)
            u_step.sub_((u_step * w_u_chunk).sum(dim=-1, keepdim=True) * w_u_chunk)
            if self._dev_v1_shield_t.device != u_step.device:
                self._dev_v1_shield_t = self._dev_v1_shield_t.to(u_step.device)
            pre_n = torch.linalg.vector_norm(u_unit.detach().float())
            post_n = torch.linalg.vector_norm(u_step.detach().float())
            ratio_v1 = torch.where(pre_n > 1e-8, (post_n / pre_n.clamp(min=1e-8)).clamp(0.0, 1.5), 1.0)
            self._dev_v1_shield_t[0].mul_(0.90).add_(ratio_v1, alpha=0.10)
            self._dev_v1_shield_t[1].copy_(pre_n)
            if self.cum_cov_blocks_bf16 is not None:
                ca = self.cov_blocks_bf16.detach().float().reshape(-1)
                cb = self.cum_cov_blocks_bf16.detach().float().to(ca.device).reshape(-1)
                align_c = torch.nan_to_num(
                    (ca * cb).sum() / (torch.linalg.vector_norm(ca) * torch.linalg.vector_norm(cb)).clamp(min=1e-8),
                    nan=0.0,
                    posinf=1.0,
                    neginf=-1.0,
                )
                self._dev_v1_shield_t[2].copy_(align_c.clamp(-1.0, 1.0))
            return u_step
        return u_unit

    @torch.no_grad()
    def _compute_chunk_step_and_mom(
        self,
        r0: int,
        r1: int,
        clean_pairs: List[Tuple[torch.Tensor, torch.Tensor]],
        tot_tok: int,
        prec_mats: torch.Tensor,
        null_mats: Optional[torch.Tensor],
        lr: float,
        commit_mom: bool,
        extra_live_bytes: int = 0,
        scale_pack: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        precomputed_g_chunk: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        pre_scaled_pairs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_rows = r1 - r0
        I = self.layer.in_features
        dev = prec_mats.device
        prec_bytes = prec_mats.numel() * 4 + (null_mats.numel() * 4 if null_mats is not None else 0)
        self.peak_transient_scratch_bytes = max(
            self.peak_transient_scratch_bytes, c_rows * I * 4 * 6 + prec_bytes + extra_live_bytes
        )

        fmax = torch.finfo(torch.float32).max
        if precomputed_g_chunk is not None:
            g_raw_s, e_g, iz_g = precomputed_g_chunk
            e_xf = torch.zeros((), dtype=torch.int32, device=dev)
            iz_xf = torch.zeros((), dtype=torch.bool, device=dev)
            e_dy = e_g
            iz_dy = iz_g
            has_sw = scale_pack[4] if scale_pack is not None else torch.ones((), dtype=torch.bool, device=dev)
            is_zero_pair = iz_g | (~has_sw)
        else:
            if scale_pack is not None:
                e_xf, iz_xf, e_dy, iz_dy, has_sw = scale_pack
            else:
                amax_x = torch.zeros((), dtype=torch.float32, device=dev)
                amax_dy = torch.zeros((), dtype=torch.float32, device=dev)
                for xf_p, dyf_p in clean_pairs:
                    amax_x = torch.maximum(amax_x, xf_p.abs().amax())
                    amax_dy = torch.maximum(amax_dy, dyf_p[:, r0:r1].abs().amax())
                e_xf, iz_xf = _pow2_exp_f32(amax_x)
                e_dy, iz_dy = _pow2_exp_f32(amax_dy)
                iz_xf = iz_xf | (amax_x <= 0.0)
                iz_dy = iz_dy | (amax_dy <= 0.0)
                has_sw = torch.ones((), dtype=torch.bool, device=dev)

            is_zero_pair = iz_dy | iz_xf | (~has_sw)
            g_raw_s = torch.zeros((c_rows, I), dtype=torch.float32, device=dev)
            tok_chunk = 4096
            inv_tot_tok = 1.0 / float(max(1, tot_tok))
            if pre_scaled_pairs is not None:
                is_full_rows = (r0 == 0) and (r1 == self.layer.out_features)
                for xc_s, dc_full_s in pre_scaled_pairs:
                    dc_slice = dc_full_s if is_full_rows else dc_full_s[:, r0:r1]
                    g_raw_s.add_(dc_slice.T @ xc_s, alpha=inv_tot_tok)
            else:
                for xf_p, dyf_p in clean_pairs:
                    n_p = xf_p.shape[0]
                    for t0 in range(0, n_p, tok_chunk):
                        t1 = min(n_p, t0 + tok_chunk)
                        xc_s = torch.where(iz_xf, 0.0, _scale_by_pow2_2step(xf_p[t0:t1], -e_xf))
                        dc_s = torch.where(iz_dy, 0.0, _scale_by_pow2_2step(dyf_p[t0:t1, r0:r1], -e_dy))
                        g_raw_s.add_(dc_s.T @ xc_s, alpha=inv_tot_tok)

        in_range_exf = (e_xf >= -45) & (e_xf <= 45)
        g_raw_cs = torch.where(in_range_exf, _scale_by_pow2_2step(g_raw_s, e_xf), g_raw_s)
        e_tot = torch.where(in_range_exf, e_dy, e_dy + e_xf)
        g_raw_c = torch.where(is_zero_pair, 0.0, _scale_by_pow2_3step(g_raw_s, e_dy + e_xf).clamp(-fmax, fmax))
        grad_cs = (
            torch.bmm(prec_mats, g_raw_cs.reshape(c_rows, self.n_blk, 64).permute(1, 2, 0))
            .permute(2, 0, 1)
            .reshape(c_rows, I)
        )
        grad_cs = torch.where(is_zero_pair | (~torch.isfinite(grad_cs)), 0.0, grad_cs)

        if commit_mom:
            r_rms_s = torch.sqrt((grad_cs * grad_cs).mean(dim=-1))
            r_rms_f32 = torch.where(is_zero_pair, 0.0, _scale_by_pow2_3step(r_rms_s, e_tot))
            r_rms_f32 = torch.where(torch.isfinite(r_rms_f32), r_rms_f32, 0.0)
            r_rms = r_rms_f32.clamp(min=0.0, max=65504.0).to(torch.float16)
            ema_prev = torch.where(
                torch.isfinite(self.row_act_ema_f16[r0:r1].float()),
                self.row_act_ema_f16[r0:r1].float(),
                0.0,
            )
            ema_new = (0.85 * ema_prev + 0.15 * r_rms.float()).clamp(min=0.0, max=65504.0).to(torch.float16)
            self.row_act_ema_f16[r0:r1] = torch.where(has_sw, ema_new, self.row_act_ema_f16[r0:r1])

        grad_c_raw = _scale_by_pow2_3step(grad_cs, e_tot)
        t_rows = self.tile_rows
        if c_rows <= t_rows:
            grad_c_amax = grad_c_raw.abs().amax() if grad_c_raw.numel() > 0 else grad_c_raw.new_zeros(())
            need_res = (~torch.isfinite(grad_c_amax)) | (grad_c_amax > 256.0)
            grad_cs_scaled, _, _ = _scale_global_2e(grad_cs)
            grad_c = torch.where(is_zero_pair, grad_cs, torch.where(need_res, grad_cs_scaled, grad_c_raw))
        else:
            n_t = (c_rows + t_rows - 1) // t_rows
            pad_r = n_t * t_rows - c_rows
            g_raw_blk = (F.pad(grad_c_raw, (0, 0, 0, pad_r)) if pad_r > 0 else grad_c_raw).reshape(n_t, t_rows, I)
            g_cs_blk = (F.pad(grad_cs, (0, 0, 0, pad_r)) if pad_r > 0 else grad_cs).reshape(n_t, t_rows, I)
            g_amax_t = g_raw_blk.abs().amax(dim=(1, 2), keepdim=True)
            need_res_t = (~torch.isfinite(g_amax_t)) | (g_amax_t > 256.0)
            cs_amax_t = g_cs_blk.abs().amax(dim=(1, 2), keepdim=True)
            e_cs_t, iz_cs_t = _pow2_exp_f32(cs_amax_t)
            iz_cs_t = iz_cs_t | (cs_amax_t <= 0.0)
            g_cs_sc_blk = torch.where(iz_cs_t, 0.0, _scale_by_pow2_2step(g_cs_blk, -e_cs_t))
            grad_c_blk = torch.where(is_zero_pair, g_cs_blk, torch.where(need_res_t, g_cs_sc_blk, g_raw_blk))
            grad_c = grad_c_blk.reshape(n_t * t_rows, I)[:c_rows]

        w_u_c, _, _ = self._reconstruct_w_u_slice(r0, r1)
        m_cur_c = self._dequant_mom_slice(r0, r1)
        m_cur_c = torch.where(torch.isfinite(m_cur_c), m_cur_c, 0.0)
        g_perp = grad_c - (grad_c * w_u_c).sum(dim=-1, keepdim=True) * w_u_c
        m_next = 0.88 * m_cur_c + g_perp
        m_next.sub_((m_next * w_u_c).sum(dim=-1, keepdim=True) * w_u_c)
        m_next = torch.where(torch.isfinite(m_next), m_next, 0.0).clamp(-65504.0, 65504.0)
        if commit_mom:
            self._pack_mom_slice_(r0, r1, torch.where(has_sw, m_next, m_cur_c))

        look_c = g_perp + 0.88 * m_next
        if c_rows <= t_rows:
            look_cs, _, iz_look_c = _scale_global_2e(look_c)
        else:
            n_t = (c_rows + t_rows - 1) // t_rows
            pad_r = n_t * t_rows - c_rows
            l_blk = (F.pad(look_c, (0, 0, 0, pad_r)) if pad_r > 0 else look_c).reshape(n_t, t_rows, I)
            l_amax_t = l_blk.abs().amax(dim=(1, 2), keepdim=True)
            e_l_t, iz_l_t = _pow2_exp_f32(l_amax_t)
            iz_l_t = iz_l_t | (l_amax_t <= 0.0)
            look_cs_blk = torch.where(iz_l_t, 0.0, _scale_by_pow2_2step(l_blk, -e_l_t))
            look_cs = look_cs_blk.reshape(n_t * t_rows, I)[:c_rows]
            iz_look_c = iz_l_t.reshape(n_t, 1).expand(n_t, t_rows).reshape(n_t * t_rows, 1)[:c_rows]
        u_step_raw = self._orthogonalize_chunk_tiles(look_cs, w_u_c, null_mats)
        u_step_c = torch.where(iz_look_c | is_zero_pair, 0.0, u_step_raw)
        w_next_c = riemannian_exp_retract_2d(w_u_c, -float(lr) * u_step_c)
        g_tau_raw = (g_raw_c * w_next_c).sum()
        g_tau_c = torch.where(torch.isfinite(g_tau_raw) & has_sw, g_tau_raw, 0.0)
        return w_u_c, torch.where(has_sw, w_next_c - w_u_c, 0.0), g_tau_c

    @torch.no_grad()
    def _update_tau_and_gamma_(
        self,
        clean_pairs: List[Tuple[torch.Tensor, torch.Tensor]],
        tot_tok: int,
        lr: float,
        g_tau_acc: torch.Tensor,
        update_gamma: bool,
        active_mask: Optional[torch.Tensor] = None,
        precomputed_g_gam_t: Optional[torch.Tensor] = None,
    ) -> None:
        layer = self.layer
        pk = layer._frozen_packed
        dev = self.vor_u8_or_i8.device
        tau_old_t = (
            layer.tau_base.detach().float()
            if layer.tau_base is not None
            else (pk.resolved_scalar_tensors(dev)[0] if pk is not None else torch.ones((), dtype=torch.float32, device=dev))
        )
        g_tau_eff = torch.where(torch.isfinite(g_tau_acc), g_tau_acc, 0.0)
        if active_mask is not None:
            g_tau_eff = torch.where(active_mask, g_tau_eff, 0.0)
        in_saddle = (tau_old_t.abs() < 0.05) & (g_tau_eff.abs() > 1e-12)
        g_tau_eff = torch.where(in_saddle, g_tau_eff / (g_tau_eff.abs() + 1e-4), g_tau_eff)
        tau_next_t = (tau_old_t - 0.25 * float(lr) * g_tau_eff).clamp(-4.0, 4.0)
        if active_mask is not None:
            tau_next_t = torch.where(active_mask, tau_next_t, tau_old_t)
        if layer.tau_base is not None:
            layer.tau_base.copy_(tau_next_t.to(layer.tau_base.dtype))
        if pk is not None:
            if dev.type == "cpu":
                pk.tau_base = float(tau_next_t.item())
            else:
                pk._tau_dev_override = tau_next_t.clone()
            if update_gamma and pk.scar_rank > 0 and pk.a_tern_packed.numel() > 0 and pk.b_tern_packed.numel() > 0:
                I = layer.in_features
                inv_tot = 1.0 / float(max(1, tot_tok))
                if precomputed_g_gam_t is not None:
                    g_gam_t = (precomputed_g_gam_t * inv_tot) / math.sqrt(float(I * pk.scar_rank))
                else:
                    _, a_pk, b_pk = pk.resolved_tensors(dev)
                    af = unpack_ternary_2bit(a_pk).float()
                    bf = unpack_ternary_2bit(b_pk).float()
                    g_gam_t = torch.zeros((), dtype=torch.float32, device=dev)
                    tok_chunk = 4096
                    for xf_p, dyf_p in clean_pairs:
                        n_p = xf_p.shape[0]
                        for t0 in range(0, n_p, tok_chunk):
                            t1 = min(n_p, t0 + tok_chunk)
                            xa_c = xf_p[t0:t1] @ af.T
                            g_gam_t = g_gam_t + (((dyf_p[t0:t1].T @ xa_c) * inv_tot) * bf).sum()
                    g_gam_t = g_gam_t / math.sqrt(float(I * pk.scar_rank))
                g_gam_t = torch.where(torch.isfinite(g_gam_t), g_gam_t, 0.0)
                if active_mask is not None:
                    g_gam_t = torch.where(active_mask, g_gam_t, 0.0)
                if self._gamma_scar_dev.device != dev:
                    self._gamma_scar_dev = self._gamma_scar_dev.to(dev)
                gam_next = (self._gamma_scar_dev - 0.25 * float(lr) * g_gam_t).clamp(-2.5, 2.5)
                if active_mask is not None:
                    gam_next = torch.where(active_mask, gam_next, self._gamma_scar_dev)
                self._gamma_scar_dev.copy_(gam_next)
                pk._gamma_dev_override = self._gamma_scar_dev
                if dev.type == "cpu":
                    pk.gamma_scar = float(self._gamma_scar_dev.item())

    @torch.no_grad()
    def step_local_from_accum_(
        self,
        cov_s: torch.Tensor,
        cov_exp: torch.Tensor,
        g_s: torch.Tensor,
        g_exp: torch.Tensor,
        has_sw: torch.Tensor,
        tot_tok: int,
        lr: float = 1.6e-2,
        heal_every: int = 5,
        g_gam_t: Optional[torch.Tensor] = None,
    ) -> None:
        assert not torch.is_grad_enabled()
        self._ensure_layer_delegates_installed()
        layer = self.layer
        O, I = layer.out_features, layer.in_features
        if O == 0 or I == 0 or tot_tok <= 0 or float(lr) <= 0.0:
            return
        dev = cov_s.device
        if self.vor_u8_or_i8.device != dev:
            self.vor_u8_or_i8 = self.vor_u8_or_i8.to(dev)
            self.mom_q = self.mom_q.to(dev)
            self.mom_sc_f16 = self.mom_sc_f16.to(dev)
            self.cov_blocks_bf16 = _cast_cov_storage(self.cov_blocks_bf16.float(), dev)
            self.row_act_ema_f16 = self.row_act_ema_f16.to(dev)
            self._total_code0_flips_t = self._total_code0_flips_t.to(dev)
            self._gamma_scar_dev = self._gamma_scar_dev.to(dev)
            if self.cum_cov_blocks_bf16 is not None:
                self.cum_cov_blocks_bf16 = _cast_cov_storage(self.cum_cov_blocks_bf16.float(), dev)
            if layer._frozen_packed is not None:
                c_u8, a_pk, b_pk = layer._frozen_packed.resolved_tensors(dev)
                layer._frozen_packed.codes_u8 = c_u8.clone()
                layer._frozen_packed.a_tern_packed = a_pk.clone()
                layer._frozen_packed.b_tern_packed = b_pk.clone()
                layer._frozen_packed._mmap_views = None
                layer._frozen_packed._gamma_dev_override = self._gamma_scar_dev
            if layer.tau_base is not None and layer.tau_base.device != dev:
                layer.tau_base = nn.Parameter(layer.tau_base.data.to(dev), requires_grad=False)

        self._scars_healed_for_current_state = False
        inv_tot = 1.0 / float(max(1, tot_tok))
        cov_norm, e_c_loc, iz_c = _scale_global_2e(cov_s * inv_tot)
        e_cov = (cov_exp + e_c_loc).clamp(-90, 80)
        batch_cov = torch.where(iz_c | (~has_sw), 0.0, _scale_by_pow2_2step(cov_norm, e_cov))
        g_norm, e_g_loc, iz_g = _scale_global_2e(g_s * inv_tot)
        e_g_tot = g_exp + e_g_loc
        iz_g_tot = iz_g | (~has_sw)

        cov_prev = torch.where(torch.isfinite(self.cov_blocks_bf16.float()), self.cov_blocks_bf16.float(), 0.0)
        alpha_t = torch.where(has_sw, self.ema_alpha, 0.0)
        cov_f32 = (1.0 - alpha_t) * cov_prev + alpha_t * batch_cov
        cov_f32 = torch.where(torch.isfinite(cov_f32), cov_f32, 0.0)
        self.cov_blocks_bf16 = _cast_cov_storage(cov_f32)

        eye64 = torch.eye(64, device=dev, dtype=torch.float32).unsqueeze(0)
        amax_c = cov_f32.abs().amax(dim=(-2, -1), keepdim=True)
        eff_ridge = torch.clamp(amax_c * 1e-5, min=self.ridge)
        prec_mats = _halley_spd_inv_direct(cov_f32 + eff_ridge * eye64, eye64, n_steps=8)
        prec_mats = torch.where(torch.isfinite(prec_mats), prec_mats, 0.0)
        null_mats: Optional[torch.Tensor] = None
        if self.cum_cov_blocks_bf16 is not None:
            eps_n = self.nullspace_eps
            cum_f = torch.where(torch.isfinite(self.cum_cov_blocks_bf16.float()), self.cum_cov_blocks_bf16.float(), 0.0)
            null_mats = eps_n * _halley_spd_inv_direct(eps_n * eye64 + cum_f, eye64, n_steps=9)
            null_mats = torch.where(torch.isfinite(null_mats), null_mats, 0.0)

        self.step_count += 1
        signs_d = layer.signs.to(dev)
        sqrt_i = math.sqrt(float(I))
        chunk_r = self.tile_rows * self.batch_tiles
        do_heal = heal_every > 0 and (self.step_count % heal_every == 0)
        z0 = torch.zeros((), dtype=torch.int32, device=dev)
        fz = torch.zeros((), dtype=torch.bool, device=dev)
        scale_pack = (z0, fz, e_g_tot, iz_g_tot, has_sw)

        if self.fast_scar_rank == 0:
            g_tau_acc = torch.zeros((), dtype=torch.float32, device=dev)
            for r0 in range(0, O, chunk_r):
                r1 = min(O, r0 + chunk_r)
                _, delta_std_c, g_tau_c = self._compute_chunk_step_and_mom(
                    r0,
                    r1,
                    [],
                    tot_tok,
                    prec_mats,
                    null_mats,
                    lr=lr,
                    commit_mom=True,
                    scale_pack=scale_pack,
                    precomputed_g_chunk=(g_norm[r0:r1], e_g_tot, iz_g_tot),
                )
                g_tau_acc = g_tau_acc + g_tau_c
                d_rot_c = fwht64_rademacher(delta_std_c, signs_d, inverse=False) * sqrt_i
                self._commit_rot_delta_to_vernier_and_crystal_(r0, r1, d_rot_c, active_mask=has_sw)
            self._update_tau_and_gamma_(
                [],
                tot_tok,
                lr=lr,
                g_tau_acc=g_tau_acc,
                update_gamma=(not do_heal),
                active_mask=has_sw,
                precomputed_g_gam_t=g_gam_t,
            )
            if do_heal:
                self.heal_ternary_scars_only_()
            return

        assert self.bp_f16 is not None and self.ap_f16 is not None
        self.bp_f16 = self.bp_f16.to(dev)
        self.ap_f16 = self.ap_f16.to(dev)
        r_p = self.fast_scar_rank
        b_old = self.bp_f16.float()
        a_old = self.ap_f16.float()
        has_active_fast_t = b_old.abs().amax() > 1e-7

        if do_heal:
            use_sub_prog = self._uses_subvoronoi_forward and self.flush_mode == "progressive_decay"
            frac_commit = self.progressive_flush_beta if use_sub_prog else 1.0
            g_tau_acc = torch.zeros((), dtype=torch.float32, device=dev)
            for r0 in range(0, O, chunk_r):
                r1 = min(O, r0 + chunk_r)
                _, delta_c, g_tau_c = self._compute_chunk_step_and_mom(
                    r0,
                    r1,
                    [],
                    tot_tok,
                    prec_mats,
                    null_mats,
                    lr=lr,
                    commit_mom=True,
                    extra_live_bytes=(O + I) * r_p * 4,
                    scale_pack=scale_pack,
                    precomputed_g_chunk=(g_norm[r0:r1], e_g_tot, iz_g_tot),
                )
                g_tau_acc = g_tau_acc + g_tau_c
                tot_c = torch.where(has_active_fast_t, (b_old[r0:r1] @ a_old) * frac_commit + delta_c, delta_c)
                tot_rot_c = fwht64_rademacher(tot_c, signs_d, inverse=False) * sqrt_i
                self._commit_rot_delta_to_vernier_and_crystal_(r0, r1, tot_rot_c, active_mask=has_sw)
            if use_sub_prog and frac_commit < 1.0 - 1e-6:
                self.bp_f16.mul_(1.0 - frac_commit)
            else:
                self.bp_f16.zero_()
                self._fast_ba_known_zero = True
            object.__setattr__(self.layer, "_fast_plasticity_ba", (self.bp_f16, self.ap_f16))
            self._update_tau_and_gamma_(
                [], tot_tok, lr=lr, g_tau_acc=g_tau_acc, update_gamma=False, active_mask=has_sw
            )
            self.heal_ternary_scars_only_()
            if (not self._uses_subvoronoi_forward) and self.fast_scar_rank > 0 and self.flush_mode != "hard_zero":
                res_sc = 1.0 if self.flush_mode == "rank_preserving_residual" else (1.0 - self.progressive_flush_beta)
                if res_sc > 1e-6:
                    self._project_crystal_residual_into_fast_ba_(residual_scale=res_sc)
            return

        k_sub = min(2 * r_p + 4, I, O)
        extra_p = build_harmonic_unit_frame(O, k_sub, phase_seed=503 + self.step_count, device=dev)
        if k_sub > r_p:
            b_cols = project_rows_to_unit_sphere(b_old.T).T
            b_probe_act = torch.cat((b_cols, extra_p[:, : k_sub - r_p]), dim=1)
        else:
            b_probe_act = project_rows_to_unit_sphere(b_old.T).T[:, :k_sub]
        b_probe = torch.where(has_active_fast_t, b_probe_act, extra_p)
        use_int8_cache = (O * I) > 8_388_608
        cache_bytes = (O * I) if use_int8_cache else (O * I * 2)
        sub_bytes_1 = ((O + I) * r_p + (O + I) * b_probe.shape[1]) * 4 + cache_bytes
        g_proj = torch.zeros((I, b_probe.shape[1]), dtype=torch.float32, device=dev)
        delta_chunks: List[Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]] = []
        chunk_ranges: List[Tuple[int, int]] = []
        g_tau_acc = torch.zeros((), dtype=torch.float32, device=dev)
        for r0 in range(0, O, chunk_r):
            r1 = min(O, r0 + chunk_r)
            _, delta_c, g_tau_c = self._compute_chunk_step_and_mom(
                r0,
                r1,
                [],
                tot_tok,
                prec_mats,
                null_mats,
                lr=lr,
                commit_mom=True,
                extra_live_bytes=sub_bytes_1,
                scale_pack=scale_pack,
                precomputed_g_chunk=(g_norm[r0:r1], e_g_tot, iz_g_tot),
            )
            g_tau_acc = g_tau_acc + g_tau_c
            g_proj.add_(delta_c.T @ b_probe[r0:r1])
            chunk_ranges.append((r0, r1))
            if use_int8_cache:
                delta_chunks.append(_pack_block64_int8(delta_c))
            else:
                delta_chunks.append(delta_c.to(torch.float16))
        a_old_masked = torch.where(has_active_fast_t, a_old, 0.0)
        q_v = _qr_orthonormal_cols_safe(torch.cat((a_old_masked.T, g_proj), dim=1))
        del b_probe, g_proj
        a_qv = a_old_masked @ q_v
        m_qv_parts: List[torch.Tensor] = []
        for c_idx, (r0, r1) in enumerate(chunk_ranges):
            cached = delta_chunks[c_idx]
            assert cached is not None
            delta_f = _dequant_block64_int8(cached[0], cached[1]) if isinstance(cached, tuple) else cached.float()
            m_qv_parts.append((delta_f @ q_v) + (b_old[r0:r1] @ a_qv))
        m_qv = torch.cat(m_qv_parts, dim=0)
        del m_qv_parts
        u_m, s_m, vh_m = _top_r_svd_small_safe(m_qv, r_p)
        sq = torch.sqrt(s_m[:r_p].clamp(min=1e-10))
        b_new = u_m[:, :r_p] * sq.unsqueeze(0)
        a_new = sq.unsqueeze(1) * (vh_m[:r_p, :] @ q_v.T)
        del q_v, m_qv, u_m, s_m, vh_m, a_qv
        for c_idx, (r0, r1) in enumerate(chunk_ranges):
            cached = delta_chunks[c_idx]
            delta_chunks[c_idx] = None
            assert cached is not None
            delta_f = _dequant_block64_int8(cached[0], cached[1]) if isinstance(cached, tuple) else cached.float()
            prev_c = torch.where(has_active_fast_t, b_old[r0:r1] @ a_old + delta_f, delta_f)
            tail_c = prev_c - (b_new[r0:r1] @ a_new)
            tail_rot_c = fwht64_rademacher(tail_c, signs_d, inverse=False) * sqrt_i
            self._commit_rot_delta_to_vernier_and_crystal_(r0, r1, tail_rot_c, active_mask=has_sw)
        self.bp_f16 = b_new.to(torch.float16)
        self.ap_f16 = a_new.to(torch.float16)
        self._fast_ba_known_zero = False
        object.__setattr__(self.layer, "_fast_plasticity_ba", (self.bp_f16, self.ap_f16))
        self._update_tau_and_gamma_(
            [],
            tot_tok,
            lr=lr,
            g_tau_acc=g_tau_acc,
            update_gamma=True,
            active_mask=has_sw,
            precomputed_g_gam_t=g_gam_t,
        )

    @torch.no_grad()
    def step_local_(
        self,
        x_in: torch.Tensor,
        local_out_discrepancy: torch.Tensor,
        lr: float = 1.6e-2,
        surprise_weights: Optional[torch.Tensor] = None,
        heal_every: int = 5,
    ) -> None:
        self.step_local_batch_(
            [(x_in, local_out_discrepancy)],
            lr=lr,
            surprise_weights=surprise_weights,
            heal_every=heal_every,
        )

    def _effective_chunk_rows(self) -> int:
        base = self.tile_rows * self.batch_tiles
        O = self.layer.out_features
        I = self.layer.in_features
        if self.fast_scar_rank > 0 and self.batch_tiles >= 4 and (O * I) <= 2_097_152:
            aligned_o = ((O + self.tile_rows - 1) // self.tile_rows) * self.tile_rows
            return max(base, aligned_o)
        return base

    @torch.no_grad()
    def step_local_batch_(
        self,
        pairs: List[Tuple[torch.Tensor, torch.Tensor]],
        lr: float = 1.6e-2,
        surprise_weights: Optional[torch.Tensor] = None,
        heal_every: int = 5,
    ) -> None:
        assert not torch.is_grad_enabled()
        self._ensure_layer_delegates_installed()
        if not pairs or float(lr) <= 0.0:
            return
        layer = self.layer
        O, I = layer.out_features, layer.in_features
        if O == 0 or I == 0:
            return
        dev = pairs[0][0].device
        if self.vor_u8_or_i8.device != dev:
            self.vor_u8_or_i8 = self.vor_u8_or_i8.to(dev)
            self.mom_q = self.mom_q.to(dev)
            self.mom_sc_f16 = self.mom_sc_f16.to(dev)
            self.cov_blocks_bf16 = _cast_cov_storage(self.cov_blocks_bf16.float(), dev)
            self.row_act_ema_f16 = self.row_act_ema_f16.to(dev)
            self._total_code0_flips_t = self._total_code0_flips_t.to(dev)
            self._gamma_scar_dev = self._gamma_scar_dev.to(dev)
            if self.cum_cov_blocks_bf16 is not None:
                self.cum_cov_blocks_bf16 = _cast_cov_storage(self.cum_cov_blocks_bf16.float(), dev)
            if layer._frozen_packed is not None:
                c_u8, a_pk, b_pk = layer._frozen_packed.resolved_tensors(dev)
                layer._frozen_packed.codes_u8 = c_u8.clone()
                layer._frozen_packed.a_tern_packed = a_pk.clone()
                layer._frozen_packed.b_tern_packed = b_pk.clone()
                layer._frozen_packed._mmap_views = None
                layer._frozen_packed._gamma_dev_override = self._gamma_scar_dev
            if layer.tau_base is not None and layer.tau_base.device != dev:
                layer.tau_base = nn.Parameter(layer.tau_base.data.to(dev), requires_grad=False)

        signs_d = layer.signs.to(dev)
        clean_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        tot_tok = 0
        for x_p, dy_p in pairs:
            xf_p = x_p.detach().float().reshape(-1, I).to(dev)
            dyf_p = dy_p.detach().float().reshape(-1, O).to(dev)
            n_p = xf_p.shape[0]
            if n_p == 0:
                continue
            xf_p = torch.where(torch.isfinite(xf_p), xf_p, 0.0)
            dyf_p = torch.where(torch.isfinite(dyf_p), dyf_p, 0.0)
            clean_pairs.append((xf_p, dyf_p))
            tot_tok += n_p
        if tot_tok == 0 or not clean_pairs:
            return

        has_sw = torch.ones((), dtype=torch.bool, device=dev)
        if surprise_weights is not None:
            sw = surprise_weights.detach().float().reshape(-1, 1).to(dev).clamp(min=0.0)
            sw_sum = sw.sum()
            has_sw = sw_sum >= 1e-6
            sw_norm = torch.where(has_sw, sw * (float(sw.shape[0]) / sw_sum.clamp(min=1e-6)), 0.0)
            fmax_f32 = float(torch.finfo(torch.float32).max)
            scaled_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for xf_p, dyf_p in clean_pairs:
                if dyf_p.shape[0] == sw_norm.shape[0]:
                    dy_s, e_dy0, iz_dy0 = _scale_global_2e(dyf_p)
                    dy_sw = dy_s * sw_norm
                    dy_out = torch.where(iz_dy0, 0.0, _scale_by_pow2_2step(dy_sw, e_dy0).clamp(-fmax_f32, fmax_f32))
                    scaled_pairs.append((xf_p, dy_out))
                else:
                    scaled_pairs.append((xf_p, dyf_p))
            clean_pairs = scaled_pairs

        self._scars_healed_for_current_state = False
        amax_x = torch.zeros((), dtype=torch.float32, device=dev)
        amax_dy = torch.zeros((), dtype=torch.float32, device=dev)
        for xf_p, dyf_p in clean_pairs:
            amax_x = torch.maximum(amax_x, xf_p.abs().amax())
            amax_dy = torch.maximum(amax_dy, dyf_p.abs().amax())
        e_xf, iz_xf = _pow2_exp_f32(amax_x)
        e_dy, iz_dy = _pow2_exp_f32(amax_dy)
        iz_xf = iz_xf | (amax_x <= 0.0)
        iz_dy = iz_dy | (amax_dy <= 0.0)

        hbm_s = _cuda_hbm_scale(dev)
        batch_cov_s = torch.zeros((self.n_blk, 64, 64), dtype=torch.float32, device=dev)
        tok_chunk = 4096 * min(16, hbm_s)
        inv_tot_tok = 1.0 / float(max(1, tot_tok))
        max_pre_bytes: int = min(256 * 1024 * 1024, 16_777_216 * hbm_s)
        pre_scaled_pairs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = (
            [] if (tot_tok * (I + O) * 4) <= max_pre_bytes else None
        )
        for xf_p, dyf_p in clean_pairs:
            n_p = xf_p.shape[0]
            for t0 in range(0, n_p, tok_chunk):
                t1 = min(n_p, t0 + tok_chunk)
                xc_s = torch.where(iz_xf, 0.0, _scale_by_pow2_2step(xf_p[t0:t1], -e_xf))
                xb_s = xc_s.reshape(t1 - t0, self.n_blk, 64).permute(1, 0, 2)
                if dev.type == "cuda" and (t1 - t0) >= 256:
                    tc_dt = _cuda_tc_dtype(dev)
                    if tc_dt == torch.float16:
                        xb_tc = (xb_s * 0.25).clamp(-4096.0, 4096.0).half()
                        batch_cov_s.add_(torch.bmm(xb_tc.transpose(1, 2), xb_tc).float(), alpha=inv_tot_tok * 16.0)
                    else:
                        xb_tc = xb_s.to(tc_dt)
                        batch_cov_s.add_(torch.bmm(xb_tc.transpose(1, 2), xb_tc).float(), alpha=inv_tot_tok)
                else:
                    batch_cov_s.add_(torch.bmm(xb_s.transpose(1, 2), xb_s), alpha=inv_tot_tok)
                if pre_scaled_pairs is not None:
                    dc_s = torch.where(iz_dy, 0.0, _scale_by_pow2_2step(dyf_p[t0:t1], -e_dy))
                    pre_scaled_pairs.append((xc_s, dc_s))

        e_cov = (2 * e_xf).clamp(-90, 80)
        batch_cov = torch.where(iz_xf, 0.0, _scale_by_pow2_2step(batch_cov_s, e_cov))
        cov_prev = self.cov_blocks_bf16.float()
        cov_prev = torch.where(torch.isfinite(cov_prev), cov_prev, 0.0)
        alpha_eff = 1.0 - (1.0 - self.ema_alpha) ** len(clean_pairs)
        alpha_t = torch.where(has_sw, alpha_eff, 0.0)
        cov_f32 = (1.0 - alpha_t) * cov_prev + alpha_t * batch_cov
        cov_f32 = torch.where(torch.isfinite(cov_f32), cov_f32, 0.0)
        self.cov_blocks_bf16 = _cast_cov_storage(cov_f32)

        eye64 = torch.eye(64, device=dev, dtype=torch.float32).unsqueeze(0)
        amax_c = cov_f32.abs().amax(dim=(-2, -1), keepdim=True)
        eff_ridge = torch.clamp(amax_c * 1e-5, min=self.ridge)
        prec_mats = _halley_spd_inv_direct(cov_f32 + eff_ridge * eye64, eye64, n_steps=8)
        prec_mats = torch.where(torch.isfinite(prec_mats), prec_mats, 0.0)
        null_mats: Optional[torch.Tensor] = None
        if self.cum_cov_blocks_bf16 is not None:
            eps_n = self.nullspace_eps
            cum_f = torch.where(torch.isfinite(self.cum_cov_blocks_bf16.float()), self.cum_cov_blocks_bf16.float(), 0.0)
            null_mats = eps_n * _halley_spd_inv_direct(eps_n * eye64 + cum_f, eye64, n_steps=9)
            null_mats = torch.where(torch.isfinite(null_mats), null_mats, 0.0)

        self.step_count += 1
        sqrt_i = math.sqrt(float(I))
        chunk_r = self._effective_chunk_rows()
        do_heal = heal_every > 0 and (self.step_count % heal_every == 0)
        scale_pack = (e_xf, iz_xf, e_dy, iz_dy, has_sw)

        if self.fast_scar_rank == 0:
            g_tau_acc = torch.zeros((), dtype=torch.float32, device=dev)
            for r0 in range(0, O, chunk_r):
                r1 = min(O, r0 + chunk_r)
                _, delta_std_c, g_tau_c = self._compute_chunk_step_and_mom(
                    r0,
                    r1,
                    clean_pairs,
                    tot_tok,
                    prec_mats,
                    null_mats,
                    lr=lr,
                    commit_mom=True,
                    scale_pack=scale_pack,
                    pre_scaled_pairs=pre_scaled_pairs,
                )
                g_tau_acc = g_tau_acc + g_tau_c
                d_rot_c = fwht64_rademacher(delta_std_c, signs_d, inverse=False) * sqrt_i
                self._commit_rot_delta_to_vernier_and_crystal_(r0, r1, d_rot_c, active_mask=has_sw)
            self._update_tau_and_gamma_(
                clean_pairs, tot_tok, lr=lr, g_tau_acc=g_tau_acc, update_gamma=(not do_heal), active_mask=has_sw
            )
            if do_heal:
                self.heal_ternary_scars_only_()
            return

        assert self.bp_f16 is not None and self.ap_f16 is not None
        self.bp_f16 = self.bp_f16.to(dev)
        self.ap_f16 = self.ap_f16.to(dev)
        r_p = self.fast_scar_rank
        b_old = self.bp_f16.float()
        a_old = self.ap_f16.float()
        has_active_fast_t = b_old.abs().amax() > 1e-7

        if do_heal:
            use_sub_prog = self._uses_subvoronoi_forward and self.flush_mode == "progressive_decay"
            frac_commit = self.progressive_flush_beta if use_sub_prog else 1.0
            g_tau_acc = torch.zeros((), dtype=torch.float32, device=dev)
            for r0 in range(0, O, chunk_r):
                r1 = min(O, r0 + chunk_r)
                _, delta_c, g_tau_c = self._compute_chunk_step_and_mom(
                    r0,
                    r1,
                    clean_pairs,
                    tot_tok,
                    prec_mats,
                    null_mats,
                    lr=lr,
                    commit_mom=True,
                    extra_live_bytes=(O + I) * r_p * 4,
                    scale_pack=scale_pack,
                    pre_scaled_pairs=pre_scaled_pairs,
                )
                g_tau_acc = g_tau_acc + g_tau_c
                tot_c = torch.where(has_active_fast_t, (b_old[r0:r1] @ a_old) * frac_commit + delta_c, delta_c)
                tot_rot_c = fwht64_rademacher(tot_c, signs_d, inverse=False) * sqrt_i
                self._commit_rot_delta_to_vernier_and_crystal_(r0, r1, tot_rot_c, active_mask=has_sw)
            if use_sub_prog and frac_commit < 1.0 - 1e-6:
                self.bp_f16.mul_(1.0 - frac_commit)
            else:
                self.bp_f16.zero_()
                self._fast_ba_known_zero = True
            object.__setattr__(self.layer, "_fast_plasticity_ba", (self.bp_f16, self.ap_f16))
            self._update_tau_and_gamma_(
                clean_pairs, tot_tok, lr=lr, g_tau_acc=g_tau_acc, update_gamma=False, active_mask=has_sw
            )
            self.heal_ternary_scars_only_()
            if (not self._uses_subvoronoi_forward) and self.fast_scar_rank > 0 and self.flush_mode != "hard_zero":
                res_sc = 1.0 if self.flush_mode == "rank_preserving_residual" else (1.0 - self.progressive_flush_beta)
                if res_sc > 1e-6:
                    self._project_crystal_residual_into_fast_ba_(residual_scale=res_sc)
            return

        k_sub = min(2 * r_p + 4, I, O)
        extra_p = build_harmonic_unit_frame(O, k_sub, phase_seed=503 + self.step_count, device=dev)
        if k_sub > r_p:
            b_cols = project_rows_to_unit_sphere(b_old.T).T
            b_probe_act = torch.cat((b_cols, extra_p[:, : k_sub - r_p]), dim=1)
        else:
            b_probe_act = project_rows_to_unit_sphere(b_old.T).T[:, :k_sub]
        b_probe = torch.where(has_active_fast_t, b_probe_act, extra_p)

        use_int8_cache = (O * I) > 8_388_608
        single_chunk_fp32 = (not use_int8_cache) and (chunk_r >= O)
        cache_bytes = (O * I) if use_int8_cache else ((O * I * 4) if single_chunk_fp32 else (O * I * 2))
        sub_bytes_1 = ((O + I) * r_p + (O + I) * b_probe.shape[1]) * 4 + cache_bytes
        if single_chunk_fp32:
            _, single_delta_f, g_tau_acc = self._compute_chunk_step_and_mom(
                0,
                O,
                clean_pairs,
                tot_tok,
                prec_mats,
                null_mats,
                lr=lr,
                commit_mom=True,
                extra_live_bytes=sub_bytes_1,
                scale_pack=scale_pack,
                pre_scaled_pairs=pre_scaled_pairs,
            )
            g_proj = single_delta_f.T @ b_probe
            a_old_masked = torch.where(has_active_fast_t, a_old, 0.0)
            q_v = _qr_orthonormal_cols_safe(torch.cat((a_old_masked.T, g_proj), dim=1))
            del b_probe, g_proj
            a_qv = a_old_masked @ q_v
            m_qv = (single_delta_f @ q_v) + (b_old @ a_qv)
            u_m, s_m, vh_m = _top_r_svd_small_safe(m_qv, r_p)
            sq = torch.sqrt(s_m[:r_p].clamp(min=1e-10))
            b_new = u_m[:, :r_p] * sq.unsqueeze(0)
            a_new = sq.unsqueeze(1) * (vh_m[:r_p, :] @ q_v.T)
            del q_v, m_qv, u_m, s_m, vh_m, a_qv
            prev_c = torch.where(has_active_fast_t, b_old @ a_old + single_delta_f, single_delta_f)
            del single_delta_f
            tail_c = prev_c - (b_new @ a_new)
            del prev_c
            tail_rot_c = fwht64_rademacher(tail_c, signs_d, inverse=False) * sqrt_i
            del tail_c
            self._commit_rot_delta_to_vernier_and_crystal_(0, O, tail_rot_c, active_mask=has_sw)
        else:
            g_proj = torch.zeros((I, b_probe.shape[1]), dtype=torch.float32, device=dev)
            delta_chunks: List[Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]] = []
            chunk_ranges: List[Tuple[int, int]] = []
            g_tau_acc = torch.zeros((), dtype=torch.float32, device=dev)
            for r0 in range(0, O, chunk_r):
                r1 = min(O, r0 + chunk_r)
                _, delta_c, g_tau_c = self._compute_chunk_step_and_mom(
                    r0,
                    r1,
                    clean_pairs,
                    tot_tok,
                    prec_mats,
                    null_mats,
                    lr=lr,
                    commit_mom=True,
                    extra_live_bytes=sub_bytes_1,
                    scale_pack=scale_pack,
                    pre_scaled_pairs=pre_scaled_pairs,
                )
                g_tau_acc = g_tau_acc + g_tau_c
                g_proj.add_(delta_c.T @ b_probe[r0:r1])
                chunk_ranges.append((r0, r1))
                if use_int8_cache:
                    delta_chunks.append(_pack_block64_int8(delta_c))
                else:
                    delta_chunks.append(delta_c.to(torch.float16))

            a_old_masked = torch.where(has_active_fast_t, a_old, 0.0)
            q_v = _qr_orthonormal_cols_safe(torch.cat((a_old_masked.T, g_proj), dim=1))
            del b_probe, g_proj
            a_qv = a_old_masked @ q_v

            m_qv_parts: List[torch.Tensor] = []
            for c_idx, (r0, r1) in enumerate(chunk_ranges):
                cached = delta_chunks[c_idx]
                assert cached is not None
                delta_f = _dequant_block64_int8(cached[0], cached[1]) if isinstance(cached, tuple) else cached.float()
                part_m = (delta_f @ q_v) + (b_old[r0:r1] @ a_qv)
                m_qv_parts.append(part_m)
            m_qv = torch.cat(m_qv_parts, dim=0)
            del m_qv_parts
            u_m, s_m, vh_m = _top_r_svd_small_safe(m_qv, r_p)
            sq = torch.sqrt(s_m[:r_p].clamp(min=1e-10))
            b_new = u_m[:, :r_p] * sq.unsqueeze(0)
            a_new = sq.unsqueeze(1) * (vh_m[:r_p, :] @ q_v.T)
            del q_v, m_qv, u_m, s_m, vh_m, a_qv

            for c_idx, (r0, r1) in enumerate(chunk_ranges):
                cached = delta_chunks[c_idx]
                delta_chunks[c_idx] = None
                assert cached is not None
                delta_f = _dequant_block64_int8(cached[0], cached[1]) if isinstance(cached, tuple) else cached.float()
                prev_c = torch.where(has_active_fast_t, b_old[r0:r1] @ a_old + delta_f, delta_f)
                tail_c = prev_c - (b_new[r0:r1] @ a_new)
                tail_rot_c = fwht64_rademacher(tail_c, signs_d, inverse=False) * sqrt_i
                self._commit_rot_delta_to_vernier_and_crystal_(r0, r1, tail_rot_c, active_mask=has_sw)

        self.bp_f16 = b_new.to(torch.float16)
        self.ap_f16 = a_new.to(torch.float16)
        self._fast_ba_known_zero = False
        object.__setattr__(self.layer, "_fast_plasticity_ba", (self.bp_f16, self.ap_f16))
        self._update_tau_and_gamma_(clean_pairs, tot_tok, lr=lr, g_tau_acc=g_tau_acc, update_gamma=True, active_mask=has_sw)

    @torch.no_grad()
    def consolidate_domain_precision_(
        self,
        x_domain: Optional[torch.Tensor] = None,
        nullspace_eps: float = 0.05,
    ) -> None:
        self.nullspace_eps = float(nullspace_eps)
        dev = self.vor_u8_or_i8.device
        if x_domain is not None:
            xf = x_domain.reshape(-1, self.layer.in_features).float().to(dev)
            xf = torch.where(torch.isfinite(xf), xf, torch.zeros_like(xf))
            n_tok = max(1, xf.shape[0])
            xf_s, e_xf, iz_xf = _scale_global_2e(xf)
            xb_s = xf_s.reshape(n_tok, self.n_blk, 64).permute(1, 0, 2)
            add_cov_s = torch.bmm(xb_s.transpose(1, 2), xb_s) / float(n_tok)
            add_cov = torch.where(
                iz_xf,
                torch.zeros_like(add_cov_s),
                _scale_by_pow2_2step(add_cov_s, (2 * e_xf).clamp(-90, 80)),
            )
        else:
            add_cov = self.cov_blocks_bf16.float()

        # Bound only high-variance blocks (`mean_diag > 2.0`); NEVER amplify unobserved/near-zero blocks!
        mean_diag = torch.diagonal(add_cov, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1)
        scale_add = torch.where(mean_diag > 2.0, 2.0 / mean_diag, torch.ones_like(mean_diag))
        add_norm = add_cov * scale_add

        if self.cum_cov_blocks_bf16 is None or self.cum_cov_blocks_bf16.device != dev:
            self.cum_cov_blocks_bf16 = _cast_cov_storage(add_norm)
        else:
            comb = self.cum_cov_blocks_bf16.float() + add_norm
            c_diag = torch.diagonal(comb, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp(max=8.0)
            scale_c = torch.where(c_diag > 2.0, 2.0 / c_diag, torch.ones_like(c_diag))
            self.cum_cov_blocks_bf16 = _cast_cov_storage(comb * scale_c)
        self.mom_q.fill_(0x88 if self.vernier_bits == 4 else 0)
        self.mom_sc_f16.zero_()

    def physical_tensors(self) -> List[torch.Tensor]:
        pk = self.layer._frozen_packed
        assert pk is not None
        tensors: List[torch.Tensor] = [
            self.layer.signs,
            self.layer.lut_e8,
            self.layer.lut_half_norm2,
            self.cov_blocks_bf16,
            self.row_act_ema_f16,
            self.vor_u8_or_i8,
            self.mom_q,
            self.mom_sc_f16,
        ]
        if pk._mmap_views is None:
            tensors.extend([pk.codes_u8, pk.a_tern_packed, pk.b_tern_packed])
        if self.cum_cov_blocks_bf16 is not None:
            tensors.append(self.cum_cov_blocks_bf16)
        if self.layer.tau_base is not None:
            tensors.append(self.layer.tau_base.data)
        if self.bp_f16 is not None and self.ap_f16 is not None:
            tensors.extend([self.bp_f16, self.ap_f16])
        return tensors

    def weight_mom_bpw(self) -> float:
        pk = self.layer._frozen_packed
        assert pk is not None
        n_w = float(self.layer.out_features * self.layer.in_features)
        tensors: List[torch.Tensor] = [
            self.vor_u8_or_i8,
            self.mom_q,
            self.mom_sc_f16,
        ]
        if pk._mmap_views is None:
            tensors.extend([pk.codes_u8, pk.a_tern_packed, pk.b_tern_packed])
        if self.bp_f16 is not None and self.ap_f16 is not None:
            tensors.extend([self.bp_f16, self.ap_f16])
        mmap_b = (pk.substrate_bytes + pk.scar_bytes) if pk._mmap_views is not None else 0
        return ((unique_tensor_storage_bytes(tensors) + mmap_b) * 8.0) / n_w

    def all_inclusive_physical_bytes(self) -> int:
        pk = self.layer._frozen_packed
        assert pk is not None
        mmap_b = (pk.substrate_bytes + pk.scar_bytes) if pk._mmap_views is not None else 0
        scalar_b = 8 if self.layer.tau_base is None else 4
        return unique_tensor_storage_bytes(self.physical_tensors()) + mmap_b + scalar_b

    def all_inclusive_physical_bpw(self) -> float:
        n_w = float(self.layer.out_features * self.layer.in_features)
        return (self.all_inclusive_physical_bytes() * 8.0) / n_w


class SphericalPoleGeodesicUpdater:
    """Riemannian geodesic updater on `S^{D-1}` with `2^E`-safe `(vel, vel_exp)`, Block-64 Fisher–Kalman Halley inverse, 5-step Newton–Schulz, and Stiefel `ortho_partner` maintenance (`0` `backward()`!)."""

    def __init__(
        self,
        pole_param: nn.Parameter,
        momentum: float = 0.85,
        ema_alpha: float = 0.08,
        ridge: float = 0.015,
        ortho_partner: Optional[nn.Parameter] = None,
        orthogonalize_ns: Optional[bool] = None,
    ) -> None:
        self.pole_param = pole_param
        self.momentum = float(momentum)
        self.ema_alpha = float(ema_alpha)
        self.ridge = float(ridge)
        self.ortho_partner = ortho_partner
        dev = pole_param.data.device
        self.vel = torch.zeros_like(pole_param.data, dtype=torch.float32)
        self.vel_exp = torch.zeros((), dtype=torch.int32, device=dev)
        r_rows, d_cols = pole_param.data.shape if pole_param.data.ndim == 2 else (1, pole_param.data.numel())
        self.orthogonalize_ns: bool = (r_rows < 128) if orthogonalize_ns is None else bool(orthogonalize_ns)
        if d_cols > 0 and (d_cols % 64 == 0) and r_rows >= 4:
            self.curv_blocks_bf16: Optional[torch.Tensor] = torch.zeros(
                (d_cols // 64, 64, 64), dtype=_cov_storage_dtype(dev), device=dev
            )
        else:
            self.curv_blocks_bf16 = None
        object.__setattr__(self.pole_param, "_geodesic_pole_updater_ref", weakref.ref(self))

    @torch.no_grad()
    def step_tangent_(self, raw_grad: torch.Tensor, lr: float = 2.0e-2) -> None:
        assert not torch.is_grad_enabled()
        if self.pole_param.numel() == 0:
            return
        from scar_field.e8_lattice import _pow2_exp_f32, _scale_by_pow2_2step, _scale_rows_2e

        dev = self.pole_param.device
        if self.vel.device != dev:
            self.vel = self.vel.to(dev)
        if self.vel_exp.device != dev:
            self.vel_exp = self.vel_exp.to(dev)
        if self.curv_blocks_bf16 is not None and self.curv_blocks_bf16.device != dev:
            self.curv_blocks_bf16 = _cast_cov_storage(self.curv_blocks_bf16.float(), dev)

        orig_shape = self.pole_param.data.shape
        r_rows, d_cols = orig_shape if len(orig_shape) == 2 else (1, self.pole_param.data.numel())

        p_raw = self.pole_param.data.float().reshape(r_rows, d_cols)
        p_raw = torch.where(torch.isfinite(p_raw), p_raw, 0.0)
        p_u_2d = project_rows_to_unit_sphere(p_raw)

        g_2d = raw_grad.detach().float().to(dev).reshape(r_rows, d_cols)
        g_2d = torch.where(torch.isfinite(g_2d), g_2d, 0.0)
        g_r_s, e_gr, iz_gr = _scale_rows_2e(g_2d)
        g_tan_r_s = g_r_s - (g_r_s * p_u_2d).sum(dim=-1, keepdim=True) * p_u_2d
        g_tan_r_s = torch.where(iz_gr | (~torch.isfinite(g_tan_r_s)), 0.0, g_tan_r_s)

        g_tan_2, e_gt_loc, iz_gt_loc = _scale_rows_2e(g_tan_r_s)
        iz_gt = iz_gr | iz_gt_loc
        e_gt_tot = torch.where(iz_gt, torch.zeros_like(e_gr), e_gr + e_gt_loc)

        e_min_gt = e_gt_tot.min() - 1
        has_gt = (~iz_gt).any()
        e_g_max = torch.where(has_gt, torch.where(~iz_gt, e_gt_tot, e_min_gt).max(), torch.zeros_like(e_min_gt))

        vel_2d = torch.where(torch.isfinite(self.vel), self.vel, 0.0).reshape(r_rows, d_cols)
        amax_b = vel_2d.abs().amax()
        e_b_rel, is_zb = _pow2_exp_f32(amax_b)
        e_b = e_b_rel + self.vel_exp
        is_zg = ~has_gt
        e_target = torch.where(
            is_zg,
            torch.where(is_zb, torch.zeros_like(e_g_max), e_b),
            torch.where(is_zb, e_g_max, torch.maximum(e_g_max, e_b)),
        )
        lim = 8 if self.pole_param.dtype == torch.float16 else 50
        in_norm = (e_target >= -lim) & (e_target <= lim)
        e_new = torch.where(in_norm, torch.zeros_like(e_target), e_target)

        g_s = torch.where(iz_gt, torch.zeros_like(g_tan_2), _scale_by_pow2_2step(g_tan_2, e_gt_tot - e_new))
        v_s = torch.where(is_zb, torch.zeros_like(vel_2d), _scale_by_pow2_2step(vel_2d, self.vel_exp - e_new))
        v_next = self.momentum * v_s + g_s
        v_next.sub_((v_next * p_u_2d).sum(dim=-1, keepdim=True) * p_u_2d)
        v_next = torch.where(torch.isfinite(v_next), v_next, 0.0)
        self.vel.copy_(v_next.reshape(orig_shape))
        self.vel_exp.copy_(e_new)

        look = g_s + self.momentum * v_next
        look = look - (look * p_u_2d).sum(dim=-1, keepdim=True) * p_u_2d
        look = torch.where(torch.isfinite(look), look, 0.0)
        look_s, _, iz_look = _scale_global_2e(look)

        if self.curv_blocks_bf16 is not None and d_cols % 64 == 0 and r_rows >= 4:
            n_blk = d_cols // 64
            g_u_s = torch.where(iz_gt, torch.zeros_like(g_tan_2), _scale_by_pow2_2step(g_tan_2, e_gt_tot - e_g_max))
            iz_gu = is_zg
            g_blk = g_u_s.reshape(r_rows, n_blk, 64).permute(1, 0, 2)  # [n_blk, R, 64]
            batch_curv = torch.bmm(g_blk.transpose(1, 2), g_blk) / float(r_rows)
            batch_curv = torch.where(iz_gu | (~torch.isfinite(batch_curv)), 0.0, batch_curv)
            curv_prev = torch.where(
                torch.isfinite(self.curv_blocks_bf16.float()), self.curv_blocks_bf16.float(), 0.0
            )
            curv_f32 = (1.0 - self.ema_alpha) * curv_prev + self.ema_alpha * batch_curv
            curv_f32 = 0.5 * (curv_f32 + curv_f32.transpose(-2, -1))
            curv_f32 = torch.where(torch.isfinite(curv_f32), curv_f32, 0.0)
            self.curv_blocks_bf16 = _cast_cov_storage(curv_f32)

            eye64 = torch.eye(64, device=dev, dtype=torch.float32).unsqueeze(0)
            amax_c = curv_f32.abs().amax(dim=(-2, -1), keepdim=True)
            eff_ridge = torch.clamp(amax_c * 0.5, min=self.ridge)
            prec_mats = _halley_spd_inv_direct(curv_f32 + eff_ridge * eye64, eye64, n_steps=6) * eff_ridge
            prec_mats = torch.where(torch.isfinite(prec_mats), prec_mats, eye64)

            look_blk = look_s.reshape(r_rows, n_blk, 64).permute(1, 2, 0)  # [n_blk, 64, R]
            look_prec = torch.bmm(prec_mats, look_blk).permute(2, 0, 1).reshape(r_rows, d_cols)
            look_prec = torch.where(iz_look | (~torch.isfinite(look_prec)), 0.0, look_prec)
            look_prec = look_prec - (look_prec * p_u_2d).sum(dim=-1, keepdim=True) * p_u_2d
        else:
            look_prec = look_s

        if self.orthogonalize_ns and len(orig_shape) == 2 and min(r_rows, d_cols) >= 4:
            if r_rows <= 256:
                u_orth = _newton_schulz_orthogonalize(look_prec, steps=5)
            else:
                u_orth = torch.cat(
                    [_newton_schulz_orthogonalize(look_prec[r0 : min(r_rows, r0 + 256)], steps=5) for r0 in range(0, r_rows, 256)],
                    dim=0,
                )
            u_orth = u_orth - (u_orth * p_u_2d).sum(dim=-1, keepdim=True) * p_u_2d
        else:
            u_orth = look_prec

        nrm = torch.linalg.vector_norm(u_orth, ord=2, dim=-1, keepdim=True)
        active = (nrm > 1e-8) & (~iz_look) & torch.isfinite(nrm)
        u_tan = torch.where(active, u_orth / nrm.clamp(min=1e-8), torch.zeros_like(u_orth))
        p_next = riemannian_exp_retract_2d(p_u_2d, -float(lr) * u_tan)

        if self.ortho_partner is not None:
            u_raw = self.ortho_partner.data.detach().to(dev, dtype=torch.float32).reshape(r_rows, d_cols)
            u_raw = torch.where(torch.isfinite(u_raw), u_raw, 0.0)
            u_part = project_rows_to_unit_sphere(u_raw)
            p_orth = p_next - (p_next * u_part).sum(dim=-1, keepdim=True) * u_part
            p_nrm = torch.linalg.vector_norm(p_orth, ord=2, dim=-1, keepdim=True)
            if d_cols > 1:
                fb = torch.roll(u_part, shifts=1, dims=-1)
                fb_perp = fb - (fb * u_part).sum(dim=-1, keepdim=True) * u_part
                fb_nrm = torch.linalg.vector_norm(fb_perp, ord=2, dim=-1, keepdim=True)
                fb2 = build_harmonic_unit_frame(r_rows, d_cols, phase_seed=379 + d_cols, device=dev)
                fb2_perp = fb2 - (fb2 * u_part).sum(dim=-1, keepdim=True) * u_part
                fb2_nrm = torch.linalg.vector_norm(fb2_perp, ord=2, dim=-1, keepdim=True)
                fb3 = torch.roll(fb2, shifts=1, dims=-1)
                fb3_perp = fb3 - (fb3 * u_part).sum(dim=-1, keepdim=True) * u_part
                fb_safe = torch.where(fb_nrm > 1e-4, fb_perp, torch.where(fb2_nrm > 1e-4, fb2_perp, fb3_perp))
                p_orth = torch.where(p_nrm > 1e-4, p_orth, fb_safe)
            p_1 = project_rows_to_unit_sphere(p_orth)
            p_2 = p_1 - (p_1 * u_part).sum(dim=-1, keepdim=True) * u_part
            p_next = project_rows_to_unit_sphere(p_2)
            vel_cur = self.vel.reshape(r_rows, d_cols)
            vel_cur.sub_((vel_cur * p_next).sum(dim=-1, keepdim=True) * p_next)
            vel_cur = torch.where(torch.isfinite(vel_cur), vel_cur, 0.0)
            self.vel.copy_(vel_cur.reshape(orig_shape))

        self.pole_param.data.copy_(p_next.reshape(orig_shape).to(self.pole_param.dtype))


# ==============================================================================
# 4. BIORTHOGONAL DUAL-WHEEL TEMPORAL CREDIT BANK (`O(1)` Space, Zero `BPTT`!)
# ==============================================================================


class BiorthogonalDualWheelAssociativeBus(nn.Module):
    """`O(1)` Biorthogonal Read/Write Wheel (`K` write / `K_tilde` read) with `0`-BPTT Temporal Credit!

    Stores `(k_m, v_m, z_pre_m)` across `M` fixed slots (`Delta = +0 B` for `T -> inf`).
    At query step `t >> tau`, dual biorthogonal weights `alpha_{t,m}` (`K_tilde K^T ≈ I_M`, zero crosstalk!)
    route value errors `Delta c_bus(t)` AND key/query alignment directly back to `(z_pre_m, z_query_t)`
    without saving or unrolling any `[T]` graph!
    """

    def __init__(
        self,
        d_in: int = 64,
        d_key: int = 64,
        d_bus: int = 64,
        m_slots: int = 16,
        num_buckets: int = 1,
        horizon_kappa: float = 0.22,
        phase_seed: int = 777,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_key = int(d_key)
        self.d_bus = int(d_bus)
        self.m_slots = int(m_slots)
        self.num_buckets = int(num_buckets)
        out_raw = 2 * self.d_key + self.d_bus
        self.out_pad = ((out_raw + 63) // 64) * 64
        self.qkv_e8 = E8SphericalLinear(self.d_in, self.out_pad, scar_rank=8, init_tau=1.25)
        n_sal_poles = max(24, 2 * self.m_slots)
        self.salience_poles = nn.Parameter(
            build_harmonic_unit_frame(n_sal_poles, self.d_in, phase_seed=phase_seed + 19)
        )
        self.register_buffer("kappa", torch.tensor(float(horizon_kappa), dtype=torch.float32))
        self.register_buffer("sal_pole_valid", torch.zeros(n_sal_poles, dtype=torch.bool))
        self.register_buffer("sal_calibrated", torch.tensor(False, dtype=torch.bool))
        apply_harmonic_zero_gaussian_init_(self, base_seed=phase_seed)
        self.updater = Block64KalmanE8Updater(self.qkv_e8, ema_alpha=0.10, ridge=0.015)

    def good_val_threshold(self) -> float:
        """Dimension-invariant `1.15 / sqrt(d_bus)` spherical-cap alignment gate (`> 80%` active at `T = 0`!)."""
        return 1.15 / math.sqrt(float(max(1, self.d_bus)))

    @torch.no_grad()
    def compute_good_val_gate(self, val_align: torch.Tensor) -> torch.Tensor:
        return (val_align.max(dim=-1).values > self.good_val_threshold()).float().unsqueeze(-1)

    @torch.no_grad()
    def extract_qkv(self, z_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        proj = self.qkv_e8(z_in)
        dk, db = self.d_key, self.d_bus
        q = project_rows_to_unit_sphere(proj[..., :dk])
        k = project_rows_to_unit_sphere(0.60 * q + 0.40 * project_rows_to_unit_sphere(proj[..., dk : 2 * dk]))
        v = project_rows_to_unit_sphere(proj[..., 2 * dk : 2 * dk + db])
        return q, k, v

    @torch.no_grad()
    def forward_and_credit_o1(
        self,
        z_seq: torch.Tensor,
        surprise_seq: torch.Tensor,
        query_target_bus: Optional[torch.Tensor] = None,
        lr: float = 2.2e-2,
        use_biorthogonal_dual: bool = True,
        write_thresh: float = 0.45,
    ) -> torch.Tensor:
        """Runs causal `O(1)` stream `[B, T, d_in]` & optionally applies 1-pass `0`-BPTT temporal credit at `t = T-1`."""
        assert not torch.is_grad_enabled()
        bsz, seq_len, _ = z_seq.shape
        dev = z_seq.device
        M = self.m_slots

        b_keys = torch.zeros(bsz, M, self.d_key, device=dev)
        b_vals = torch.zeros(bsz, M, self.d_bus, device=dev)
        b_sal = torch.full((bsz, M), -1.0, device=dev)
        b_valid = torch.zeros(bsz, M, dtype=torch.bool, device=dev)
        b_pre_z = torch.zeros(bsz, M, self.d_in, device=dev)

        if seq_len > 1:
            p_sal_all = project_rows_to_unit_sphere(self.salience_poles)
            cos_sal = torch.matmul(z_seq[:, :-1, :], p_sal_all.T)
            cos_sal_masked = torch.where(self.sal_pole_valid.view(1, 1, -1), cos_sal, -2.0)
            max_c_seq = cos_sal_masked.amax(dim=-1)
            # Smooth C^1 spherical-cap gate rejecting isotropic out-of-manifold distractors (`cos <= 0.45`)
            s_lifted = (0.50 + 0.50 * ((max_c_seq - 0.45) / 0.25).clamp(min=0.0)).clamp(max=0.999)
            s_intr_seq = torch.where(
                max_c_seq > 0.45,
                c1_spherical_cap_resonance(s_lifted, 0.50).clamp(0.0, 1.0) * 1.35,
                0.0,
            ).clamp(0.0, 1.0)
            has_sal = self.sal_calibrated & self.sal_pole_valid.any()
            eff_surp_seq = torch.where(has_sal, 0.35 * surprise_seq[:, :-1] + 0.65 * s_intr_seq, surprise_seq[:, :-1])
        else:
            eff_surp_seq = surprise_seq[:, :-1]

        if seq_len > 1:
            _, k_all, v_all = self.extract_qkv(z_seq[:, :-1, :])
            b_idx = torch.zeros(bsz, M, dtype=torch.long, device=dev)
            cand_ok_all = (eff_surp_seq > write_thresh) & ((k_all * k_all).sum(dim=-1) >= 0.25)
            use_bkt = self.num_buckets > 1 and M >= self.num_buckets and (M % self.num_buckets == 0)
            if use_bkt:
                p_hash_b = build_spherical_hash_bucket_poles(self.num_buckets, self.d_key, dev)
                b_scores_all: Optional[torch.Tensor] = torch.matmul(k_all.float(), p_hash_b.T)
            else:
                b_scores_all = None
            for t in range(seq_len - 1):
                st = eff_surp_seq[:, t]
                if dev.type == "cpu" and float(st.max().item()) <= write_thresh:
                    continue
                idx_t_new = torch.full((bsz,), t, dtype=torch.long, device=dev)
                biorthogonal_shock_bank_insert_step_(
                    b_keys,
                    b_vals,
                    b_sal,
                    b_valid,
                    k_all[:, t, :],
                    v_all[:, t, :],
                    st,
                    write_thresh=write_thresh,
                    b_idx=b_idx,
                    idx_new=idx_t_new,
                    num_buckets=self.num_buckets,
                    cand_ok_pre=cand_ok_all[:, t],
                    b_scores_pre=b_scores_all[:, t, :] if b_scores_all is not None else None,
                )
            b_pre_z = z_seq.gather(1, b_idx.unsqueeze(-1).expand(bsz, M, self.d_in)) * b_valid.unsqueeze(-1).to(
                z_seq.dtype
            )

        zq = z_seq[:, -1, :]
        qq, _, _ = self.extract_qkv(zq)

        if use_biorthogonal_dual:
            bus_pred = biorthogonal_shock_bank_read(
                qq.unsqueeze(1), b_keys, b_vals, b_valid, self.kappa, ridge_lambda=0.04, num_buckets=self.num_buckets
            ).squeeze(1)
        else:
            val_f = b_valid.float()
            raw_c = torch.bmm((b_keys * val_f.unsqueeze(-1)), qq.unsqueeze(-1)).squeeze(-1).clamp(min=0.0)
            bus_pred = torch.bmm(raw_c.unsqueeze(1), b_vals * val_f.unsqueeze(-1)).squeeze(1)

        if query_target_bus is not None and lr > 0.0:
            val_f = b_valid.float()
            km = b_keys * val_f.unsqueeze(-1)
            vm = b_vals * val_f.unsqueeze(-1)
            eye_m = torch.eye(M, device=dev).unsqueeze(0)
            if use_biorthogonal_dual:
                gram = torch.bmm(km, km.transpose(1, 2)) + 0.04 * eye_m
                if dev.type in ("cuda", "mps"):
                    gram_c = torch.where(torch.isfinite(gram), gram, 0.04 * eye_m)
                    km_c = torch.where(torch.isfinite(km), km, 0.0)
                    dual_k = torch.bmm(_halley_spd_inv_direct(gram_c, eye_m, n_steps=8), km_c) * val_f.unsqueeze(-1)
                else:
                    try:
                        dual_k = torch.linalg.solve(gram, km) * val_f.unsqueeze(-1)
                        if not torch.isfinite(dual_k).all():
                            raise RuntimeError("non-finite solve output")
                    except RuntimeError:
                        gram_c = torch.where(torch.isfinite(gram), gram, 0.04 * eye_m)
                        km_c = torch.where(torch.isfinite(km), km, torch.zeros_like(km))
                        dual_k = torch.bmm(_halley_spd_inv_direct(gram_c, eye_m, n_steps=8), km_c) * val_f.unsqueeze(-1)
                alpha = torch.bmm(dual_k, qq.unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.5) * val_f
            else:
                alpha = torch.bmm(km, qq.unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.5) * val_f

            err_bus = bus_pred - query_target_bus
            val_align = torch.bmm(vm, query_target_bus.unsqueeze(-1)).squeeze(-1)
            val_align = torch.where(b_valid, val_align, torch.full_like(val_align, -2.0))
            best_m = val_align.argmax(dim=-1)

            slot_weights = alpha + 0.35 * F.one_hot(best_m, num_classes=M).float() * val_f
            dk, db = self.d_key, self.d_bus
            z_slots_flat = b_pre_z.reshape(bsz * M, self.d_in)
            dy_slots = torch.zeros(bsz, M, self.out_pad, device=dev)
            dy_slots[:, :, 2 * dk : 2 * dk + db] = slot_weights.unsqueeze(-1) * err_bus.unsqueeze(1)

            k_best = km.gather(1, best_m.view(bsz, 1, 1).expand(bsz, 1, dk)).squeeze(1)
            good_val = self.compute_good_val_gate(val_align)
            dy_q = torch.zeros(bsz, self.out_pad, device=dev)
            dy_q[:, :dk] = good_val * (qq - k_best)

            m_onehot = F.one_hot(best_m, num_classes=M).float().unsqueeze(-1) * val_f.unsqueeze(-1)
            dy_slots[:, :, :dk] += 0.60 * good_val.unsqueeze(1) * m_onehot * (km - qq.unsqueeze(1))
            dy_slots[:, :, dk : 2 * dk] += 0.40 * good_val.unsqueeze(1) * m_onehot * (km - qq.unsqueeze(1))

            act_w = ((slot_weights.reshape(-1) * val_f.reshape(-1)) > 1e-4).float().unsqueeze(-1)
            x_cat = torch.cat((z_slots_flat, zq), dim=0)
            dy_cat = torch.cat((dy_slots.reshape(bsz * M, self.out_pad) * act_w, dy_q), dim=0)

            self.updater.step_local_(x_cat, dy_cat, lr=lr, heal_every=4)

            # Absorb retrieved shock prototypes into `O(1)` spherical salience bank (`salience_poles`, 0 syncs!)
            best_valid = b_valid.gather(1, best_m.unsqueeze(1)).squeeze(1) & (
                val_align.max(dim=-1).values > self.good_val_threshold()
            )
            z_cand_all = project_rows_to_unit_sphere(
                b_pre_z.gather(1, best_m.view(bsz, 1, 1).expand(bsz, 1, self.d_in)).squeeze(1)
            )
            n_sal_slots = self.salience_poles.shape[0]
            slot_ids = torch.arange(n_sal_slots, device=dev, dtype=torch.long)
            for b_i in range(bsz):
                bv_i = best_valid[b_i]
                zb_i = z_cand_all[b_i]
                has_act = self.sal_pole_valid.any()
                sims = torch.matmul(self.salience_poles.data, zb_i)
                sims_act = torch.where(self.sal_pole_valid, sims, -2.0)
                max_s, best_act_slot = sims_act.max(dim=0)
                hit_merge = has_act & (max_s >= 0.88)
                has_free = (~self.sal_pole_valid).any()
                free_scores = torch.where(~self.sal_pole_valid, -slot_ids.float(), -float(n_sal_slots + 1))
                first_free_slot = free_scores.argmax(dim=0)
                best_all_slot = sims.argmax(dim=0)
                win_slot = torch.where(hit_merge, best_act_slot, torch.where(has_free, first_free_slot, best_all_slot))
                alpha_blend = torch.where(hit_merge, 0.15, torch.where(has_free, 1.0, 0.20))
                win_pole = self.salience_poles.data.index_select(0, win_slot.reshape(1)).squeeze(0)
                new_vec = project_rows_to_unit_sphere(
                    ((1.0 - alpha_blend) * win_pole + alpha_blend * zb_i).unsqueeze(0)
                ).squeeze(0)
                slot_mask = (slot_ids == win_slot) & bv_i
                self.salience_poles.data.copy_(
                    torch.where(slot_mask.unsqueeze(-1), new_vec.unsqueeze(0), self.salience_poles.data)
                )
                self.sal_pole_valid.copy_(self.sal_pole_valid | slot_mask)
            if self.updater.step_count >= 12:
                self.sal_calibrated.copy_(self.sal_calibrated | (self.sal_pole_valid.sum() >= 4))

        return bus_pred


# ==============================================================================
# 5. FULL-ENGINE POST-BACKPROP HARMONIC TRAINER (`ScarFieldEngine` End-to-End)
# ==============================================================================


class _LazyDeviceTrainerMetrics(Mapping):
    """Zero-Sync device-backed training metrics; coalesces into 1 `.cpu().tolist()` only on host access."""

    _BASE_KEYS = (
        "loss_cap",
        "loss_reflex",
        "loss_ghost_jump",
        "loss_judge",
        "loss_align",
        "loss_vacuum",
        "loss_antiloop",
        "loss_in_cone",
    )

    def __init__(
        self,
        base_metrics_t: torch.Tensor,
        p1_metrics: Mapping[str, float],
        antiloop_weight: float = 0.0,
        in_cone_support_weight: float = 0.0,
    ) -> None:
        flat_b = base_metrics_t.detach().float().reshape(-1)
        if flat_b.numel() == 7:
            flat_b = torch.cat((flat_b, flat_b.new_zeros((1,))), dim=0)
        self.base_metrics_t = flat_b.reshape(8)
        self.p1_metrics = p1_metrics
        self.antiloop_weight = float(antiloop_weight)
        self.in_cone_support_weight = float(in_cone_support_weight)
        self._host_cache: Optional[Dict[str, float]] = None

    def flush_host(self) -> Dict[str, float]:
        if self._host_cache is None:
            p1_t = getattr(self.p1_metrics, "device_metrics_tensor", None)
            if isinstance(p1_t, torch.Tensor):
                all_vals = torch.cat((self.base_metrics_t, p1_t.to(self.base_metrics_t.device)), dim=0).cpu().tolist()
                base_vals = all_vals[:8]
                p1_dict = {
                    "p1_loss": round(float(all_vals[8]), 5),
                    "world_pos_cos": round(float(all_vals[9]), 4),
                    "world_neg_mean_cos": round(float(all_vals[10]), 4),
                    "world_neg_max_cos": round(float(all_vals[11]), 4),
                }
            else:
                base_vals = self.base_metrics_t.cpu().tolist()
                p1_dict = dict(self.p1_metrics)
            loss_cap = float(base_vals[0])
            loss_ref = float(base_vals[1])
            loss_gj = float(base_vals[2])
            loss_jdg = float(base_vals[3])
            loss_aln = float(base_vals[4])
            loss_vac = float(base_vals[5])
            loss_al = float(base_vals[6])
            loss_inc = float(base_vals[7])
            total_loss = (
                loss_cap
                + 0.30 * loss_ref
                + 0.20 * loss_gj
                + 0.15 * loss_jdg
                + 0.50 * loss_aln
                + 0.50 * loss_vac
                + self.in_cone_support_weight * loss_inc
                + self.antiloop_weight * loss_al
                + 0.45 * p1_dict["p1_loss"]
            )
            self._host_cache = {
                "loss": round(total_loss, 6),
                "loss_cap": round(loss_cap, 6),
                "loss_reflex": round(loss_ref, 6),
                "loss_ghost_jump": round(loss_gj, 6),
                "loss_judge": round(loss_jdg, 6),
                "loss_align": round(loss_aln, 6),
                "loss_vacuum": round(loss_vac, 6),
                "loss_in_cone": round(loss_inc, 6),
                "loss_antiloop": round(loss_al, 6),
                **p1_dict,
            }
        return dict(self._host_cache)

    def __getitem__(self, key: str) -> float:
        return self.flush_host()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.flush_host())

    def __len__(self) -> int:
        return 13

    def __repr__(self) -> str:
        return repr(self.flush_host())


class StreamingE8Accum:
    """Bounded `< 4.5 MB` streaming `2^E` accumulator for tiled `Block64KalmanE8Updater` & `UnifiedVoronoiVernierE8Updater`."""

    def __init__(
        self,
        updater: Union[Block64KalmanE8Updater, UnifiedVoronoiVernierE8Updater],
        device: torch.device,
        need_gam: bool = False,
    ) -> None:
        self.updater = updater
        self.device = device
        layer = updater.layer
        self.out_f = layer.out_features
        self.in_f = layer.in_features
        self.n_blk = updater.n_blk
        self.cov_s = torch.zeros((self.n_blk, 64, 64), dtype=torch.float32, device=device)
        self.cov_exp = torch.zeros((), dtype=torch.int32, device=device)
        self.g_s = torch.zeros((self.out_f, self.in_f), dtype=torch.float32, device=device)
        self.g_exp = torch.zeros((), dtype=torch.int32, device=device)
        self.has_sw = torch.ones((), dtype=torch.bool, device=device)
        self.tot_tok = 0
        self.need_gam = False
        self.g_gam_t: Optional[torch.Tensor] = None
        self._af: Optional[torch.Tensor] = None
        self._bf: Optional[torch.Tensor] = None
        if need_gam and isinstance(updater, UnifiedVoronoiVernierE8Updater):
            pk = layer._frozen_packed
            if pk is not None and pk.scar_rank > 0 and pk.a_tern_packed.numel() > 0 and pk.b_tern_packed.numel() > 0:
                _, a_pk, b_pk = pk.resolved_tensors(device)
                self._af = unpack_ternary_2bit(a_pk).float()
                self._bf = unpack_ternary_2bit(b_pk).float()
                self.g_gam_t = torch.zeros((), dtype=torch.float32, device=device)
                self.need_gam = True

    @torch.no_grad()
    def add_tile_(
        self,
        x_tile: torch.Tensor,
        dy_tile: torch.Tensor,
        pre_norm_sw: Optional[torch.Tensor] = None,
        has_sw: Optional[torch.Tensor] = None,
    ) -> None:
        xf_raw = x_tile.detach().float().reshape(-1, self.in_f)
        dyf_raw = dy_tile.detach().float().reshape(-1, self.out_f)
        n_p = int(xf_raw.shape[0])
        if n_p == 0 or self.out_f == 0 or self.in_f == 0:
            return
        if has_sw is not None:
            self.has_sw = self.has_sw & has_sw
        sw_flat: Optional[torch.Tensor] = None
        if pre_norm_sw is not None:
            sw_cand = pre_norm_sw.detach().float().reshape(-1, 1)
            if sw_cand.shape[0] == n_p:
                sw_flat = sw_cand

        hbm_s = _cuda_hbm_scale(self.device)
        tok_chunk = (1024 if max(self.in_f, self.out_f) <= 512 else 512) * min(64, hbm_s)
        fmax_f32 = float(torch.finfo(torch.float32).max)
        if n_p <= tok_chunk:
            xc_f = torch.where(torch.isfinite(xf_raw), xf_raw, 0.0)
            dc_f = torch.where(torch.isfinite(dyf_raw), dyf_raw, 0.0)
            amax_x = xc_f.abs().amax()
            amax_dy0 = dc_f.abs().amax()
            e_xf, iz_xf = _pow2_exp_f32(amax_x)
            e_dy0, iz_dy0 = _pow2_exp_f32(amax_dy0)
            iz_xf = iz_xf | (amax_x <= 0.0)
            iz_dy0 = iz_dy0 | (amax_dy0 <= 0.0)
            if sw_flat is not None:
                dc_s0 = torch.where(iz_dy0, 0.0, _scale_by_pow2_2step(dc_f, -e_dy0))
                dc_f = torch.where(iz_dy0, 0.0, _scale_by_pow2_2step(dc_s0 * sw_flat, e_dy0).clamp(-fmax_f32, fmax_f32))
                amax_dy = dc_f.abs().amax()
                e_dy, iz_dy = _pow2_exp_f32(amax_dy)
                iz_dy = iz_dy | (amax_dy <= 0.0)
            else:
                e_dy, iz_dy = e_dy0, iz_dy0
            xc_s = torch.where(iz_xf, 0.0, _scale_by_pow2_2step(xc_f, -e_xf))
            dc_s = torch.where(iz_dy, 0.0, _scale_by_pow2_2step(dc_f, -e_dy))
            xb_s = xc_s.reshape(n_p, self.n_blk, 64).permute(1, 0, 2)
            tile_cov_s = torch.bmm(xb_s.transpose(1, 2), xb_s)
            tile_g_s = dc_s.T @ xc_s
            if self.need_gam and self._af is not None and self._bf is not None and self.g_gam_t is not None:
                xa_c = xc_f @ self._af.T
                self.g_gam_t = self.g_gam_t + ((dc_f.T @ xa_c) * self._bf).sum()
        else:
            amax_x = torch.zeros((), dtype=torch.float32, device=self.device)
            amax_dy0 = torch.zeros((), dtype=torch.float32, device=self.device)
            for t0 in range(0, n_p, tok_chunk):
                t1 = min(n_p, t0 + tok_chunk)
                xc_f = torch.where(torch.isfinite(xf_raw[t0:t1]), xf_raw[t0:t1], 0.0)
                dc_f = torch.where(torch.isfinite(dyf_raw[t0:t1]), dyf_raw[t0:t1], 0.0)
                amax_x = torch.maximum(amax_x, xc_f.abs().amax())
                amax_dy0 = torch.maximum(amax_dy0, dc_f.abs().amax())
            e_xf, iz_xf = _pow2_exp_f32(amax_x)
            e_dy0, iz_dy0 = _pow2_exp_f32(amax_dy0)
            iz_xf = iz_xf | (amax_x <= 0.0)
            iz_dy0 = iz_dy0 | (amax_dy0 <= 0.0)

            if sw_flat is not None:
                amax_dy = torch.zeros((), dtype=torch.float32, device=self.device)
                for t0 in range(0, n_p, tok_chunk):
                    t1 = min(n_p, t0 + tok_chunk)
                    dc_f = torch.where(torch.isfinite(dyf_raw[t0:t1]), dyf_raw[t0:t1], 0.0)
                    dc_s0 = torch.where(iz_dy0, 0.0, _scale_by_pow2_2step(dc_f, -e_dy0))
                    dc_sw = torch.where(
                        iz_dy0, 0.0, _scale_by_pow2_2step(dc_s0 * sw_flat[t0:t1], e_dy0).clamp(-fmax_f32, fmax_f32)
                    )
                    amax_dy = torch.maximum(amax_dy, dc_sw.abs().amax())
                e_dy, iz_dy = _pow2_exp_f32(amax_dy)
                iz_dy = iz_dy | (amax_dy <= 0.0)
            else:
                e_dy, iz_dy = e_dy0, iz_dy0

            tile_cov_s = torch.zeros((self.n_blk, 64, 64), dtype=torch.float32, device=self.device)
            tile_g_s = torch.zeros((self.out_f, self.in_f), dtype=torch.float32, device=self.device)
            for t0 in range(0, n_p, tok_chunk):
                t1 = min(n_p, t0 + tok_chunk)
                xc_f = torch.where(torch.isfinite(xf_raw[t0:t1]), xf_raw[t0:t1], 0.0)
                dc_f = torch.where(torch.isfinite(dyf_raw[t0:t1]), dyf_raw[t0:t1], 0.0)
                if sw_flat is not None:
                    dc_s0 = torch.where(iz_dy0, 0.0, _scale_by_pow2_2step(dc_f, -e_dy0))
                    dc_f = torch.where(
                        iz_dy0, 0.0, _scale_by_pow2_2step(dc_s0 * sw_flat[t0:t1], e_dy0).clamp(-fmax_f32, fmax_f32)
                    )
                xc_s = torch.where(iz_xf, 0.0, _scale_by_pow2_2step(xc_f, -e_xf))
                dc_s = torch.where(iz_dy, 0.0, _scale_by_pow2_2step(dc_f, -e_dy))
                xb_s = xc_s.reshape(t1 - t0, self.n_blk, 64).permute(1, 0, 2)
                tile_cov_s.add_(torch.bmm(xb_s.transpose(1, 2), xb_s))
                tile_g_s.add_(dc_s.T @ xc_s)
                if self.need_gam and self._af is not None and self._bf is not None and self.g_gam_t is not None:
                    xa_c = xc_f @ self._af.T
                    self.g_gam_t = self.g_gam_t + ((dc_f.T @ xa_c) * self._bf).sum()

        sw_ok = self.has_sw
        tile_cov_eff = torch.where(iz_xf | (~sw_ok), 0.0, tile_cov_s)
        tile_g_eff = torch.where(iz_xf | iz_dy | (~sw_ok), 0.0, tile_g_s)
        _accumulate_scaled_2e(self.cov_s, self.cov_exp, tile_cov_eff, (2 * e_xf).clamp(-90, 80))
        _accumulate_scaled_2e(self.g_s, self.g_exp, tile_g_eff, e_dy + e_xf)
        self.tot_tok += n_p

    @torch.no_grad()
    def apply_(self, lr: float, heal_every: int) -> None:
        if self.tot_tok <= 0:
            return
        if isinstance(self.updater, UnifiedVoronoiVernierE8Updater):
            self.updater.step_local_from_accum_(
                self.cov_s,
                self.cov_exp,
                self.g_s,
                self.g_exp,
                self.has_sw,
                self.tot_tok,
                lr=lr,
                heal_every=heal_every,
                g_gam_t=self.g_gam_t,
            )
        else:
            self.updater.step_local_from_accum_(
                self.cov_s,
                self.cov_exp,
                self.g_s,
                self.g_exp,
                self.has_sw,
                self.tot_tok,
                lr=lr,
                heal_every=heal_every,
            )


_CUDA_HBM_SCALE_CACHE: Dict[Tuple[str, Optional[int]], int] = {}


def _cuda_hbm_scale(dev: torch.device) -> int:
    if dev.type != "cuda":
        return 1
    key = (dev.type, dev.index)
    cached = _CUDA_HBM_SCALE_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        gb: float = torch.cuda.get_device_properties(dev).total_memory / (1024.0 ** 3)
        raw_scale: int = 16 if gb >= 70.0 else (16 if gb >= 36.0 else (8 if gb >= 20.0 else 1))
        scale: int = min(16, raw_scale)
    except Exception:
        scale = 1
    _CUDA_HBM_SCALE_CACHE[key] = scale
    return scale


def _solve_unit_tril(l_mat: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    if l_mat.device.type in ("cuda", "mps"):
        return torch.matmul(_fast_block_unit_tril_inv(l_mat), rhs)
    clen = l_mat.shape[-1]
    eye_c = torch.eye(clen, dtype=torch.float32, device=l_mat.device)
    return torch.linalg.solve_triangular(eye_c + l_mat, rhs, upper=False, unitriangular=True)


def _slice_2e_cache(
    cache: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    s0: int,
    s1: int,
    t0: int,
    t1: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        cache[0][s0:s1, t0:t1],
        cache[1][s0:s1, t0:t1],
        cache[2][s0:s1, t0:t1],
        cache[3][s0:s1, t0:t1],
    )


@torch.no_grad()
def _reverse_chunkwise_wy_adjoint_into_dy_(
    q: torch.Tensor,
    k_ctx: torch.Tensor,
    k_raw: torch.Tensor,
    v_unit: torch.Tensor,
    raw_g: torch.Tensor,
    shock_open: torch.Tensor,
    beta: torch.Tensor,
    g_kal_g: torch.Tensor,
    dy_qkv: torch.Tensor,
    wy_chunk_size: int = 32,
    q_2e: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    k_2e: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    kmix_2e: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    v_2e: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> None:
    """Exact 2-level super-chunked pre-write Reverse Chunkwise WY Adjoint written directly into `dy_qkv` (`0` syncs)."""
    bt, seq_len, dk = q.shape
    g_cnt = int(g_kal_g.shape[2])
    d_sub = int(g_kal_g.shape[3])
    db = g_cnt * d_sub
    if seq_len <= 1 or bt == 0 or db == 0:
        return
    dev = q.device
    v_g = v_unit.reshape(bt, seq_len, g_cnt, d_sub)
    n_rev_steps = seq_len - 1
    eff_c = min(32, max(1, int(wy_chunk_size)))
    while eff_c > 1 and (
        4 * max(g_cnt, 1) * eff_c * eff_c > 2_097_152
        or 4 * eff_c * max(dk, db) > 4_194_304
    ):
        eff_c //= 2

    n_chunks = (n_rev_steps + eff_c - 1) // eff_c
    super_cnt = max(1, math.isqrt(n_chunks))
    chunks_per_super = (n_chunks + super_cnt - 1) // super_cnt
    w_one_bytes = 4 * max(1, g_cnt) * d_sub * dk
    max_ckpt_bytes = 12 * 1024 * 1024 * _cuda_hbm_scale(dev)
    sub_bt = max(1, min(bt, max_ckpt_bytes // max(1, (super_cnt + chunks_per_super) * w_one_bytes)))

    def _chunk_fwd(
        w_in: torch.Tensor,
        kf_c: torch.Tensor,
        vf_g: torch.Tensor,
        bf_g: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        kk_fwd = torch.bmm(kf_c, kf_c.transpose(-2, -1))
        kk_lower_fwd = torch.tril(kk_fwd, diagonal=-1)
        kw0 = torch.matmul(kf_c.unsqueeze(1), w_in.transpose(-2, -1))
        l_fwd = bf_g.unsqueeze(-1) * kk_lower_fwd.unsqueeze(1)
        u_fwd = _solve_unit_tril(l_fwd, bf_g.unsqueeze(-1) * (vf_g - kw0))
        e_fwd = vf_g - kw0 - torch.matmul(kk_lower_fwd.unsqueeze(1), u_fwd)
        w_next = w_in + torch.matmul(u_fwd.transpose(-2, -1), kf_c.unsqueeze(1))
        return u_fwd, e_fwd, w_next, kk_lower_fwd

    for s0 in range(0, bt, sub_bt):
        s1 = min(bt, s0 + sub_bt)
        b_loc = s1 - s0
        w_cur = torch.zeros(b_loc, g_cnt, d_sub, dk, dtype=torch.float32, device=dev)
        super_ckpts: List[torch.Tensor] = []
        for c_idx in range(n_chunks):
            if c_idx % chunks_per_super == 0:
                super_ckpts.append(w_cur.clone())
            start = c_idx * eff_c
            end = min(n_rev_steps, start + eff_c)
            kf_c = k_ctx[s0:s1, start:end]
            vf_g = v_g[s0:s1, start + 1 : end + 1].permute(0, 2, 1, 3)
            bf_g = beta[s0:s1, start + 1 : end + 1].permute(0, 2, 1)
            _, _, w_cur, _ = _chunk_fwd(w_cur, kf_c, vf_g, bf_g)
        del w_cur

        m_adj = torch.zeros(b_loc, g_cnt, d_sub, dk, dtype=torch.float32, device=dev)
        for sc_idx in range(len(super_ckpts) - 1, -1, -1):
            w_sc = super_ckpts.pop()
            c_start = sc_idx * chunks_per_super
            c_end = min(n_chunks, c_start + chunks_per_super)
            local_w_ckpts: List[torch.Tensor] = []
            w_tmp = w_sc
            for c_idx in range(c_start, c_end):
                local_w_ckpts.append(w_tmp)
                start = c_idx * eff_c
                end = min(n_rev_steps, start + eff_c)
                if c_idx + 1 < c_end:
                    kf_c = k_ctx[s0:s1, start:end]
                    vf_g = v_g[s0:s1, start + 1 : end + 1].permute(0, 2, 1, 3)
                    bf_g = beta[s0:s1, start + 1 : end + 1].permute(0, 2, 1)
                    _, _, w_tmp, _ = _chunk_fwd(w_tmp, kf_c, vf_g, bf_g)
            del w_tmp

            for c_idx in range(c_end - 1, c_start - 1, -1):
                w0_chk = local_w_ckpts.pop()
                start = c_idx * eff_c
                end = min(n_rev_steps, start + eff_c)
                clen = end - start

                qf_c = q[s0:s1, start + 1 : end + 1]
                kf_c = k_ctx[s0:s1, start:end]
                vf_g = v_g[s0:s1, start + 1 : end + 1].permute(0, 2, 1, 3)
                bf_g = beta[s0:s1, start + 1 : end + 1].permute(0, 2, 1)
                gf_g = g_kal_g[s0:s1, start + 1 : end + 1].permute(0, 2, 1, 3)

                u_fwd, e_fwd, _, _ = _chunk_fwd(w0_chk, kf_c, vf_g, bf_g)

                g_rev = gf_g.flip(2)
                q_rev = qf_c.flip(1)
                k_rev = kf_c.flip(1)
                b_rev = bf_g.flip(2)
                kq_lower_rev = torch.tril(torch.bmm(k_rev, q_rev.transpose(-2, -1)), diagonal=-1)
                kk_lower_rev = torch.tril(torch.bmm(k_rev, k_rev.transpose(-2, -1)), diagonal=-1)
                k_min = torch.matmul(k_rev.unsqueeze(1), m_adj.transpose(-2, -1))
                p_rev = k_min + torch.matmul(kq_lower_rev.unsqueeze(1), g_rev)
                l_rev = b_rev.unsqueeze(-1) * kk_lower_rev.unsqueeze(1)
                u_bwd_rev = _solve_unit_tril(l_rev, b_rev.unsqueeze(-1) * p_rev)
                p_fwd = (p_rev - torch.matmul(kk_lower_rev.unsqueeze(1), u_bwd_rev)).flip(2)
                u_bwd = u_bwd_rev.flip(2)

                dv_c = u_bwd
                db_c = (p_fwd * e_fwd).sum(dim=-1)

                w0_flat = w0_chk.reshape(b_loc, db, dk)
                m_in_flat = m_adj.reshape(b_loc, db, dk)
                gf_flat = gf_g.permute(0, 2, 1, 3).reshape(b_loc, clen, db)
                u_fwd_flat = u_fwd.permute(0, 2, 1, 3).reshape(b_loc, clen, db)
                u_bwd_flat = u_bwd.permute(0, 2, 1, 3).reshape(b_loc, clen, db)

                dq_c = torch.bmm(gf_flat, w0_flat) + torch.bmm(
                    torch.tril(torch.bmm(gf_flat, u_fwd_flat.transpose(-2, -1)), diagonal=-1), kf_c
                )
                ub_uf = torch.bmm(u_bwd_flat, u_fwd_flat.transpose(-2, -1))
                uf_ub = ub_uf.transpose(-2, -1)
                dk_c = (
                    torch.bmm(u_fwd_flat, m_in_flat)
                    - torch.bmm(u_bwd_flat, w0_flat)
                    + torch.bmm(torch.triu(torch.bmm(u_fwd_flat, gf_flat.transpose(-2, -1)), diagonal=1), qf_c)
                    - torch.bmm(torch.triu(uf_ub, diagonal=1) + torch.tril(ub_uf, diagonal=-1), kf_c)
                )

                m_adj = (
                    m_adj
                    + torch.matmul(gf_g.transpose(-2, -1), qf_c.unsqueeze(1))
                    - torch.matmul(u_bwd.transpose(-2, -1), kf_c.unsqueeze(1))
                )

                dv_seq = dv_c.permute(0, 2, 1, 3).reshape(b_loc, clen, db)
                v_seq = v_unit[s0:s1, start + 1 : end + 1]
                if v_2e is not None:
                    dv_tan = _unit_rows_bwd_2e(dv_seq, v_seq, _slice_2e_cache(v_2e, s0, s1, start + 1, end + 1))
                else:
                    dv_tan = dv_seq - (dv_seq * v_seq).sum(dim=-1, keepdim=True) * v_seq
                dy_qkv[s0:s1, start + 1 : end + 1, 2 * dk : 2 * dk + db].add_(dv_tan)

                d_beta_seq = db_c.permute(0, 2, 1)
                b_seq = beta[s0:s1, start + 1 : end + 1]
                active_b = ((b_seq > 0.0) & (b_seq < 0.98)).float()
                d_cg = d_beta_seq * shock_open[s0:s1, start + 1 : end + 1] * active_b
                rg_seq = raw_g[s0:s1, start + 1 : end + 1]
                dy_qkv[s0:s1, start + 1 : end + 1, 2 * dk + db :].add_(
                    d_cg * 0.35 * torch.pow(1.0 + rg_seq * rg_seq, -1.5)
                )

                if q_2e is not None:
                    dq_tan = _unit_rows_bwd_2e(dq_c, qf_c, _slice_2e_cache(q_2e, s0, s1, start + 1, end + 1))
                else:
                    dq_tan = dq_c - (dq_c * qf_c).sum(dim=-1, keepdim=True) * qf_c
                dy_qkv[s0:s1, start + 1 : end + 1, :dk].add_(dq_tan)

                q_kseq = q[s0:s1, start:end]
                kr_seq = k_raw[s0:s1, start:end]
                if kmix_2e is not None:
                    dk_mix = _unit_rows_bwd_2e(dk_c, kf_c, _slice_2e_cache(kmix_2e, s0, s1, start, end))
                else:
                    dk_mix = dk_c - (dk_c * kf_c).sum(dim=-1, keepdim=True) * kf_c
                if q_2e is not None:
                    dq_from_k = _unit_rows_bwd_2e(0.65 * dk_mix, q_kseq, _slice_2e_cache(q_2e, s0, s1, start, end))
                else:
                    dq_from_k = 0.65 * (dk_mix - (dk_mix * q_kseq).sum(dim=-1, keepdim=True) * q_kseq)
                dy_qkv[s0:s1, start:end, :dk].add_(dq_from_k)
                if k_2e is not None:
                    dk_raw_tan = _unit_rows_bwd_2e(0.35 * dk_mix, kr_seq, _slice_2e_cache(k_2e, s0, s1, start, end))
                else:
                    dk_raw_tan = 0.35 * (dk_mix - (dk_mix * kr_seq).sum(dim=-1, keepdim=True) * kr_seq)
                dy_qkv[s0:s1, start:end, dk : 2 * dk].add_(dk_raw_tan)
        del m_adj, super_ckpts


@torch.no_grad()
def _reverse_chunkwise_wy_adjoint(
    q: torch.Tensor,
    k_ctx: torch.Tensor,
    v_unit: torch.Tensor,
    beta: torch.Tensor,
    g_kal_g: torch.Tensor,
    wy_chunk_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Standalone exact pre-write `Reverse Chunkwise WY Adjoint` returning `(dq, dk_ctx, dv, d_beta)`."""
    bt, seq_len, dk = q.shape
    g_cnt = int(g_kal_g.shape[2])
    d_sub = int(g_kal_g.shape[3])
    db = g_cnt * d_sub
    dq_out = torch.zeros_like(q)
    dk_out = torch.zeros_like(k_ctx)
    dv_out = torch.zeros_like(v_unit)
    db_out = torch.zeros_like(beta)
    if seq_len <= 1 or bt == 0 or db == 0:
        return dq_out, dk_out, dv_out, db_out
    dev = q.device
    v_g = v_unit.reshape(bt, seq_len, g_cnt, d_sub)
    n_rev_steps = seq_len - 1
    eff_c = min(32, max(1, int(wy_chunk_size)))
    while eff_c > 1 and (
        4 * max(g_cnt, 1) * eff_c * eff_c > 2_097_152
        or 4 * eff_c * max(dk, db) > 4_194_304
    ):
        eff_c //= 2
    n_chunks = (n_rev_steps + eff_c - 1) // eff_c
    super_cnt = max(1, math.isqrt(n_chunks))
    chunks_per_super = (n_chunks + super_cnt - 1) // super_cnt
    w_one_bytes = 4 * max(1, g_cnt) * d_sub * dk
    sub_bt = max(1, min(bt, (12 * 1024 * 1024 * _cuda_hbm_scale(q.device)) // max(1, (super_cnt + chunks_per_super) * w_one_bytes)))

    def _chunk_fwd(
        w_in: torch.Tensor,
        kf_c: torch.Tensor,
        vf_g: torch.Tensor,
        bf_g: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kk_fwd = torch.bmm(kf_c, kf_c.transpose(-2, -1))
        kk_lower_fwd = torch.tril(kk_fwd, diagonal=-1)
        kw0 = torch.matmul(kf_c.unsqueeze(1), w_in.transpose(-2, -1))
        l_fwd = bf_g.unsqueeze(-1) * kk_lower_fwd.unsqueeze(1)
        u_fwd = _solve_unit_tril(l_fwd, bf_g.unsqueeze(-1) * (vf_g - kw0))
        e_fwd = vf_g - kw0 - torch.matmul(kk_lower_fwd.unsqueeze(1), u_fwd)
        w_next = w_in + torch.matmul(u_fwd.transpose(-2, -1), kf_c.unsqueeze(1))
        return u_fwd, e_fwd, w_next

    for s0 in range(0, bt, sub_bt):
        s1 = min(bt, s0 + sub_bt)
        b_loc = s1 - s0
        w_cur = torch.zeros(b_loc, g_cnt, d_sub, dk, dtype=torch.float32, device=dev)
        super_ckpts: List[torch.Tensor] = []
        for c_idx in range(n_chunks):
            if c_idx % chunks_per_super == 0:
                super_ckpts.append(w_cur.clone())
            start = c_idx * eff_c
            end = min(n_rev_steps, start + eff_c)
            _, _, w_cur = _chunk_fwd(
                w_cur,
                k_ctx[s0:s1, start:end],
                v_g[s0:s1, start + 1 : end + 1].permute(0, 2, 1, 3),
                beta[s0:s1, start + 1 : end + 1].permute(0, 2, 1),
            )
        del w_cur
        m_adj = torch.zeros(b_loc, g_cnt, d_sub, dk, dtype=torch.float32, device=dev)
        for sc_idx in range(len(super_ckpts) - 1, -1, -1):
            w_sc = super_ckpts.pop()
            c_start = sc_idx * chunks_per_super
            c_end = min(n_chunks, c_start + chunks_per_super)
            local_w_ckpts: List[torch.Tensor] = []
            w_tmp = w_sc
            for c_idx in range(c_start, c_end):
                local_w_ckpts.append(w_tmp)
                if c_idx + 1 < c_end:
                    start = c_idx * eff_c
                    end = min(n_rev_steps, start + eff_c)
                    _, _, w_tmp = _chunk_fwd(
                        w_tmp,
                        k_ctx[s0:s1, start:end],
                        v_g[s0:s1, start + 1 : end + 1].permute(0, 2, 1, 3),
                        beta[s0:s1, start + 1 : end + 1].permute(0, 2, 1),
                    )
            del w_tmp
            for c_idx in range(c_end - 1, c_start - 1, -1):
                w0_chk = local_w_ckpts.pop()
                start = c_idx * eff_c
                end = min(n_rev_steps, start + eff_c)
                clen = end - start
                qf_c = q[s0:s1, start + 1 : end + 1]
                kf_c = k_ctx[s0:s1, start:end]
                vf_g = v_g[s0:s1, start + 1 : end + 1].permute(0, 2, 1, 3)
                bf_g = beta[s0:s1, start + 1 : end + 1].permute(0, 2, 1)
                gf_g = g_kal_g[s0:s1, start + 1 : end + 1].permute(0, 2, 1, 3)
                u_fwd, e_fwd, _ = _chunk_fwd(w0_chk, kf_c, vf_g, bf_g)
                g_rev = gf_g.flip(2)
                q_rev = qf_c.flip(1)
                k_rev = kf_c.flip(1)
                b_rev = bf_g.flip(2)
                kq_lower_rev = torch.tril(torch.bmm(k_rev, q_rev.transpose(-2, -1)), diagonal=-1)
                kk_lower_rev = torch.tril(torch.bmm(k_rev, k_rev.transpose(-2, -1)), diagonal=-1)
                p_rev = torch.matmul(k_rev.unsqueeze(1), m_adj.transpose(-2, -1)) + torch.matmul(
                    kq_lower_rev.unsqueeze(1), g_rev
                )
                u_bwd_rev = _solve_unit_tril(b_rev.unsqueeze(-1) * kk_lower_rev.unsqueeze(1), b_rev.unsqueeze(-1) * p_rev)
                p_fwd = (p_rev - torch.matmul(kk_lower_rev.unsqueeze(1), u_bwd_rev)).flip(2)
                u_bwd = u_bwd_rev.flip(2)
                dv_out[s0:s1, start + 1 : end + 1] = u_bwd.permute(0, 2, 1, 3).reshape(b_loc, clen, db)
                db_out[s0:s1, start + 1 : end + 1] = (p_fwd * e_fwd).sum(dim=-1).permute(0, 2, 1)
                w0_flat = w0_chk.reshape(b_loc, db, dk)
                m_in_flat = m_adj.reshape(b_loc, db, dk)
                gf_flat = gf_g.permute(0, 2, 1, 3).reshape(b_loc, clen, db)
                u_fwd_flat = u_fwd.permute(0, 2, 1, 3).reshape(b_loc, clen, db)
                u_bwd_flat = u_bwd.permute(0, 2, 1, 3).reshape(b_loc, clen, db)
                dq_out[s0:s1, start + 1 : end + 1] = torch.bmm(gf_flat, w0_flat) + torch.bmm(
                    torch.tril(torch.bmm(gf_flat, u_fwd_flat.transpose(-2, -1)), diagonal=-1), kf_c
                )
                ub_uf = torch.bmm(u_bwd_flat, u_fwd_flat.transpose(-2, -1))
                dk_out[s0:s1, start:end] = (
                    torch.bmm(u_fwd_flat, m_in_flat)
                    - torch.bmm(u_bwd_flat, w0_flat)
                    + torch.bmm(torch.triu(torch.bmm(u_fwd_flat, gf_flat.transpose(-2, -1)), diagonal=1), qf_c)
                    - torch.bmm(torch.triu(ub_uf.transpose(-2, -1), diagonal=1) + torch.tril(ub_uf, diagonal=-1), kf_c)
                )
                m_adj = (
                    m_adj
                    + torch.matmul(gf_g.transpose(-2, -1), qf_c.unsqueeze(1))
                    - torch.matmul(u_bwd.transpose(-2, -1), kf_c.unsqueeze(1))
                )
        del m_adj, super_ckpts
    return dq_out, dk_out, dv_out, db_out


class ScarFieldHarmonicNativeTrainer:
    """End-to-End Post-Backprop, Zero-STE, Zero-Gaussian Trainer for `ScarFieldEngine` (`torch.no_grad()`!).

    Connects all native `mixture-of-scars` organs in a single `O(1)`-memory learning cycle:
      1. `Intuição & Surpresa` (`ByteShockFrontEnd`): Gates plasticity by `surprise_{t+1}` & updates reflex cap.
      2. `SphericalCapSimplexHead` + `Juiz` + `Ghost-Jump` (`t -> t+2`): Pure `Tsallis-1.5` Fenchel-Young
         target forces (`0` Softmax, `0` repulsive weight scars per `V3`!).
      3. `Tri-Compass` Top-Down Goal Transport (`d_goal = h^* - h`) + Exact Symplectic Reversal
         (`ReversibleBlockCayleyHarmonicMixer.invert_and_local_credit` + `ReversibleSymplecticCayleyFlow.invert_and_local_credit`).
      4. `O(1)` Joint `[S_form || S_world]` Biorthogonal Dual Wheel (`K` write / `K_tilde` read) + Causal
         Transition credit into `ChannelSelectiveKalmanScarBus` (`0` `BPTT`!).
      5. `Block64KalmanE8Updater` (`Zero-STE` + closed-form `SVD` scar healing + `V1` Cumulative Nullspace Precision).
    """

    def __init__(
        self,
        engine: "ScarFieldEngine",
        e8_lr: float = 1.6e-2,
        pole_lr: float = 2.0e-2,
        scalar_lr: float = 5.0e-3,
        heal_every: int = 5,
        vernier_bits: int = 4,
        fast_scar_rank: int = 0,
        batch_tiles: int = 4,
        use_unified_voronoi_vernier: bool = True,
        forward_mode: Literal["crystal_only", "subvoronoi_vernier", "hybrid"] = "subvoronoi_vernier",
        flush_mode: Literal["hard_zero", "rank_preserving_residual", "progressive_decay"] = "hard_zero",
        progressive_flush_beta: float = 0.5,
    ) -> None:
        self.engine = engine
        self.e8_lr = float(e8_lr)
        self.pole_lr = float(pole_lr)
        self.scalar_lr = float(scalar_lr)
        self.heal_every = int(heal_every)
        self.step_count = 0
        self.async_mode: Optional[bool] = None
        self._last_metrics_lazy: Optional[_LazyDeviceTrainerMetrics] = None
        self._last_pf_metrics_t: Optional[torch.Tensor] = None
        self.telemetry: Optional[Any] = None
        self._scout_fleet_ref: Optional[Any] = None
        self.freeze_macro_cycles_below: int = 0

        self.e8_updaters: Dict[int, Union[UnifiedVoronoiVernierE8Updater, Block64KalmanE8Updater]] = {}
        for mod in self.engine.modules():
            if isinstance(mod, E8SphericalLinear):
                is_shared = getattr(mod, "_shared_crystal_source", None) is not None
                if use_unified_voronoi_vernier and not is_shared:
                    existing_ref = getattr(mod, "_fast_plasticity_updater_ref", None)
                    existing_upd = existing_ref() if callable(existing_ref) else existing_ref
                    if isinstance(existing_upd, UnifiedVoronoiVernierE8Updater) and existing_upd.layer is mod:
                        self.e8_updaters[id(mod)] = existing_upd
                    else:
                        self.e8_updaters[id(mod)] = UnifiedVoronoiVernierE8Updater(
                            mod,
                            vernier_bits=vernier_bits,
                            fast_scar_rank=fast_scar_rank,
                            ema_alpha=0.08,
                            ridge=0.015,
                            tile_rows=64,
                            batch_tiles=batch_tiles,
                            forward_mode=forward_mode,
                            flush_mode=flush_mode,
                            progressive_flush_beta=progressive_flush_beta,
                        )
                else:
                    self.e8_updaters[id(mod)] = Block64KalmanE8Updater(mod, ema_alpha=0.08, ridge=0.015)

        self.pole_updaters: Dict[int, SphericalPoleGeodesicUpdater] = {}
        fe = self.engine.frontend
        hd = self.engine.head
        for p in (
            fe.byte_form_poles,
            fe.byte_world_poles,
            fe.reflex_cap_poles,
            hd.out_form_anchors,
            hd.out_world_anchors,
            hd.out_bus_anchors,
            hd.value_pole,
        ):
            self.pole_updaters[id(p)] = SphericalPoleGeodesicUpdater(
                p, ridge=(0.075 if p.shape[0] >= 128 else 0.015), orthogonalize_ns=False
            )

        for mod in self.engine.modules():
            if hasattr(mod, "scar_poles") and hasattr(mod, "scar_u") and hasattr(mod, "scar_v"):
                for pname, partner in (
                    ("scar_poles", None),
                    ("scar_u", None),
                    ("scar_v", mod.scar_u),
                ):
                    p_obj = getattr(mod, pname)
                    p_ref = getattr(p_obj, "_geodesic_pole_updater_ref", None)
                    p_upd = p_ref() if callable(p_ref) else p_ref
                    if isinstance(p_upd, SphericalPoleGeodesicUpdater) and p_upd.pole_param is p_obj:
                        self.pole_updaters[id(p_obj)] = p_upd
                    else:
                        self.pole_updaters[id(p_obj)] = SphericalPoleGeodesicUpdater(
                            p_obj, ortho_partner=partner, orthogonalize_ns=True
                        )

    @torch.no_grad()
    def record_point_flow_metrics_(self, pf_metrics: Any) -> None:
        """Records latest `ScarFieldPointFlow3D` device metrics (`0` host syncs) for `TelemetryCollector`."""
        mt = getattr(pf_metrics, "metrics_t", None)
        if isinstance(mt, torch.Tensor) and mt.numel() >= 2:
            if self._last_pf_metrics_t is None or self._last_pf_metrics_t.device != mt.device:
                self._last_pf_metrics_t = torch.zeros((4,), dtype=torch.float32, device=mt.device)
            n_c = min(4, int(mt.numel()))
            self._last_pf_metrics_t[:n_c].copy_(mt.detach().float().reshape(-1)[:n_c])

    @torch.no_grad()
    def flush_metrics_host(self) -> Dict[str, float]:
        """Materializes the most recent step's device metrics onto host in 1 coalesced sync."""
        if self._last_metrics_lazy is None:
            return {"loss": 0.0, "loss_cap": 0.0}
        return self._last_metrics_lazy.flush_host()

    @torch.no_grad()
    def set_t1_ablation_mode_(
        self,
        forward_mode: Optional[Literal["crystal_only", "subvoronoi_vernier", "hybrid"]] = None,
        flush_mode: Optional[Literal["hard_zero", "rank_preserving_residual", "progressive_decay"]] = None,
        progressive_flush_beta: Optional[float] = None,
    ) -> int:
        """Sets M4 Prototype `T1` sub-Voronoi forward & flush strategy across all `UnifiedVoronoiVernierE8Updater`s."""
        cnt = 0
        for upd in self.e8_updaters.values():
            if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                upd.set_t1_ablation_mode_(
                    forward_mode=forward_mode,
                    flush_mode=flush_mode,
                    progressive_flush_beta=progressive_flush_beta,
                )
                cnt += 1
        return cnt

    @torch.no_grad()
    def flush_fast_plasticity_(self) -> int:
        """Flushes all live fast low-rank scars into Vernier + `E_8` crystal + `2-bit` scars (`0.0` export drift)."""
        flushed = 0
        for upd in self.e8_updaters.values():
            if isinstance(upd, UnifiedVoronoiVernierE8Updater) and upd.flush_fast_plasticity_():
                flushed += 1
        return flushed

    @torch.no_grad()
    def set_plasticity_gear_(self, vernier_bits: int, fast_scar_rank: int = 0) -> int:
        """Shifts all `UnifiedVoronoiVernierE8Updater` operators across `(vernier_bits, fast_scar_rank)` gears (`Option A`)."""
        shifted = 0
        for upd in self.e8_updaters.values():
            if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                upd.set_plasticity_gear_(vernier_bits=vernier_bits, fast_scar_rank=fast_scar_rank)
                shifted += 1
        return shifted

    @torch.no_grad()
    def anneal_to_crystal_only_(
        self,
        batches: Optional[Sequence[Any]] = None,
        decay_alpha: float = 1.0,
        polish_lr: Optional[float] = None,
        heal_every: int = 1,
    ) -> Dict[str, Any]:
        """Flushes Vernier + fast plasticity into `E_8 + 2-bit` scars and anneals in `crystal_only` mode (`export_cos >= 0.999`)."""
        assert not torch.is_grad_enabled()
        alpha = min(1.0, max(0.0, float(decay_alpha)))
        annealed = 0
        for upd in self.e8_updaters.values():
            if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                upd.flush_vernier_to_crystal_(decay_alpha=alpha)
                if alpha >= 1.0 - 1e-6 and (upd.fast_scar_rank > 0 or upd.vernier_bits != 4):
                    upd.set_plasticity_gear_(vernier_bits=4, fast_scar_rank=0)
                upd.set_t1_ablation_mode_(forward_mode="crystal_only")
                annealed += 1

        polish_steps = 0
        if batches:
            orig_e8_lr = self.e8_lr
            orig_pole_lr = self.pole_lr
            orig_heal = self.heal_every
            try:
                if polish_lr is not None:
                    lr_p = float(polish_lr)
                    self.e8_lr = lr_p
                    self.pole_lr = orig_pole_lr * (lr_p / max(1e-8, orig_e8_lr))
                else:
                    self.e8_lr = min(orig_e8_lr, 4.0e-3)
                    self.pole_lr = orig_pole_lr * (self.e8_lr / max(1e-8, orig_e8_lr))
                self.heal_every = max(1, int(heal_every))
                for b_item in batches:
                    if isinstance(b_item, torch.Tensor):
                        self.step_batch_(b_item)
                    elif isinstance(b_item, dict):
                        self.step_batch_(**b_item)
                    elif isinstance(b_item, (tuple, list)):
                        self.step_batch_(*b_item)
                    polish_steps += 1
            finally:
                self.e8_lr = orig_e8_lr
                self.pole_lr = orig_pole_lr
                self.heal_every = orig_heal

            for upd in self.e8_updaters.values():
                if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                    upd.flush_vernier_to_crystal_(decay_alpha=1.0)
                    if upd.fast_scar_rank > 0 or upd.vernier_bits != 4:
                        upd.set_plasticity_gear_(vernier_bits=4, fast_scar_rank=0)
                    upd.set_t1_ablation_mode_(forward_mode="crystal_only")

        return {"updaters_annealed": annealed, "polish_steps": polish_steps}

    @torch.no_grad()
    def anneal_progressive_to_crystal_(
        self,
        stage_batches: Sequence[Tuple[float, Sequence[Any], float]],
        *,
        crystal_polish_batches: Optional[Sequence[Any]] = None,
        crystal_polish_e8_lr: float = 8.0e-4,
        crystal_polish_pole_lr: float = 2.5e-3,
        pole_only_tail_batches: Optional[Sequence[Any]] = None,
        pole_only_lr: float = 1.8e-3,
        atls_iters: int = 2,
    ) -> Dict[str, Any]:
        """Multi-stage progressive `UVV(8,r) -> crystal_only` annealing with ATLS scars and locked-crystal pole polish."""
        assert not torch.is_grad_enabled()
        orig_e8_lr = self.e8_lr
        orig_pole_lr = self.pole_lr
        orig_scalar_lr = self.scalar_lr
        orig_heal = self.heal_every
        total_stage_steps = 0
        total_crystal_steps = 0
        total_pole_steps = 0
        pole_ratio = orig_pole_lr / max(1e-8, orig_e8_lr)
        scalar_ratio = orig_scalar_lr / max(1e-8, orig_e8_lr)

        def _run_batch_item(b_item: Any) -> None:
            if isinstance(b_item, torch.Tensor):
                self.step_batch_(b_item)
            elif isinstance(b_item, dict):
                self.step_batch_(**b_item)
            elif isinstance(b_item, (tuple, list)):
                self.step_batch_(*b_item)

        try:
            for upd in self.e8_updaters.values():
                if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                    upd._preserve_operator_norm_anneal = True

            rem_frac = 1.0
            for stg_alpha, batches_k, stg_lr in stage_batches:
                alpha_k = min(1.0, max(0.0, float(stg_alpha)))
                rem_frac = rem_frac * max(0.0, 1.0 - alpha_k)
                q_cap_k: Optional[int] = max(2, int(round(127.0 * rem_frac))) if alpha_k < 1.0 - 1e-6 else None
                for upd in self.e8_updaters.values():
                    if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                        upd._vernier_q_cap = q_cap_k
                        upd.flush_vernier_to_crystal_(
                            decay_alpha=alpha_k, preserve_operator_norm=True, atls_iters=atls_iters
                        )
                        if alpha_k >= 1.0 - 1e-6 and not crystal_polish_batches:
                            upd._vernier_q_cap = None
                            if upd.fast_scar_rank > 0 or upd.vernier_bits != 4:
                                upd.set_plasticity_gear_(vernier_bits=4, fast_scar_rank=0)
                            upd.set_t1_ablation_mode_(forward_mode="crystal_only")
                        elif alpha_k >= 1.0 - 1e-6 and crystal_polish_batches:
                            upd._vernier_q_cap = None
                            if upd.fast_scar_rank > 0 or upd.vernier_bits != 8:
                                upd.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=0)
                            upd.set_t1_ablation_mode_(forward_mode="crystal_only")
                if batches_k:
                    lr_k = max(0.0, float(stg_lr))
                    self.e8_lr = lr_k
                    self.pole_lr = lr_k * pole_ratio if lr_k > 0.0 else float(pole_only_lr)
                    self.scalar_lr = lr_k * scalar_ratio if lr_k > 0.0 else min(orig_scalar_lr, 1.0e-3)
                    self.heal_every = 4
                    for b_item in batches_k:
                        _run_batch_item(b_item)
                        total_stage_steps += 1

            if crystal_polish_batches and float(crystal_polish_e8_lr) > 0.0:
                # Direct `crystal_only` forward polish (`0.0` train/export forward gap!) using 8-bit Vernier sub-Voronoi momentum
                for upd in self.e8_updaters.values():
                    if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                        upd._vernier_q_cap = None
                        upd.flush_vernier_to_crystal_(
                            decay_alpha=1.0, preserve_operator_norm=True, atls_iters=atls_iters
                        )
                        if upd.fast_scar_rank > 0 or upd.vernier_bits != 8:
                            upd.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=0)
                        upd.set_t1_ablation_mode_(forward_mode="crystal_only")
                self.e8_lr = max(0.0, float(crystal_polish_e8_lr))
                self.pole_lr = max(0.0, float(crystal_polish_pole_lr))
                self.scalar_lr = min(orig_scalar_lr, 1.5e-3)
                self.heal_every = 4
                for b_item in crystal_polish_batches:
                    _run_batch_item(b_item)
                    total_crystal_steps += 1

            # Final 100% pure crystal lock (`0.0` forward drift from `crystal_only`: clear Vernier accumulator cleanly!)
            annealed = 0
            for upd in self.e8_updaters.values():
                if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                    upd._vernier_q_cap = None
                    if upd.forward_mode != "crystal_only":
                        upd.flush_vernier_to_crystal_(
                            decay_alpha=1.0, preserve_operator_norm=True, atls_iters=atls_iters
                        )
                    upd._vernier_known_zero = True
                    upd._fast_ba_known_zero = True
                    if upd.fast_scar_rank > 0 or upd.vernier_bits != 4:
                        upd.set_plasticity_gear_(vernier_bits=4, fast_scar_rank=0)
                    upd.vor_u8_or_i8.fill_(0x88)
                    upd._vernier_known_zero = True
                    upd._fast_ba_known_zero = True
                    upd.set_t1_ablation_mode_(forward_mode="crystal_only")
                    upd._scars_healed_for_current_state = True
                    annealed += 1

            if pole_only_tail_batches:
                self.e8_lr = 0.0
                self.pole_lr = max(0.0, float(pole_only_lr))
                self.scalar_lr = min(orig_scalar_lr, 1.2e-3)
                self.heal_every = 999999
                for b_item in pole_only_tail_batches:
                    _run_batch_item(b_item)
                    total_pole_steps += 1
        finally:
            for upd in self.e8_updaters.values():
                if isinstance(upd, UnifiedVoronoiVernierE8Updater):
                    upd._preserve_operator_norm_anneal = False
                    upd._vernier_q_cap = None
            self.e8_lr = orig_e8_lr
            self.pole_lr = orig_pole_lr
            self.scalar_lr = orig_scalar_lr
            self.heal_every = orig_heal

        return {
            "updaters_annealed": annealed,
            "stage_steps": total_stage_steps,
            "crystal_polish_steps": total_crystal_steps,
            "pole_only_steps": total_pole_steps,
        }

    def all_inclusive_physical_bytes(self) -> int:
        """Returns exact physical storage bytes across all E8 updaters, pole updaters, engine params/buffers, uscar, and MoS."""
        tensors: List[torch.Tensor] = [p.data for p in self.engine.parameters()] + list(self.engine.buffers())
        mmap_extra = 0
        scalar_extra = 0
        for upd in self.e8_updaters.values():
            tensors.extend(upd.physical_tensors())
            pk = upd.layer._frozen_packed
            if pk is not None:
                if pk._mmap_views is not None:
                    mmap_extra += pk.substrate_bytes + pk.scar_bytes
                if upd.layer.tau_base is None:
                    scalar_extra += 4
                if isinstance(upd, UnifiedVoronoiVernierE8Updater) or upd.layer.gamma_scar is None:
                    scalar_extra += 4
        for pu in self.pole_updaters.values():
            tensors.append(pu.pole_param.data)
            tensors.append(pu.vel)
            if pu.curv_blocks_bf16 is not None:
                tensors.append(pu.curv_blocks_bf16)
        bus_mods = [self.engine.bus] + (list(self.engine.extra_buses) if self.engine.extra_buses is not None else [])
        for b_mod in bus_mods:
            store = b_mod.uscar_store
            for cart in store.cartridges.values():
                tensors.extend([cart.pole_world, cart.a_proj, cart.b_value])
            tensors.extend(store._stiefel_world_bridges.values())
            tensors.extend(store._stiefel_bus_bridges.values())
            if b_mod._oblique_projector is not None:
                proj = b_mod._oblique_projector
                tensors.extend([proj.basis_u_j, proj.dual_u_tilde_j, proj.signal_basis_u_s])
        if self.engine.mos_domain_bank is not None:
            tensors.extend([p.data for p in self.engine.mos_domain_bank.parameters()])
            tensors.extend(list(self.engine.mos_domain_bank.buffers()))
        return unique_tensor_storage_bytes(tensors) + mmap_extra + scalar_extra

    def all_inclusive_physical_bpw(self) -> float:
        """Returns exact all-inclusive physical storage bits/weight across the entire trainer & engine."""
        tot_w = sum(upd.layer.out_features * upd.layer.in_features for upd in self.e8_updaters.values())
        return (self.all_inclusive_physical_bytes() * 8.0) / float(max(1, tot_w))

    @torch.no_grad()
    def _credit_bus_joint_o1_(
        self,
        bus_mod: Any,
        hf_in: torch.Tensor,
        hw_in: torch.Tensor,
        surprise: torch.Tensor,
        bus_ctx: torch.Tensor,
        grad_bus: torch.Tensor,
        v_shock_hint: Optional[torch.Tensor] = None,
        byte_ids: Optional[torch.Tensor] = None,
        turn_reset: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Credits `ChannelSelectiveKalmanScarBus` in `O(1)` memory (`Joint [S_form || S_world]`, `0` `BPTT`!)."""
        bsz, seq_len, _ = hw_in.shape
        dev = hw_in.device
        dk, db, g_cnt = bus_mod.d_key, bus_mod.d_bus, bus_mod.num_subspaces
        d_sub = db // max(1, g_cnt)
        n_tok = float(max(1, bsz * seq_len))
        if bsz == 0 or seq_len == 0:
            return torch.zeros_like(hf_in), torch.zeros_like(hw_in)

        tm = bus_mod.tier_mix.detach()
        proj_dim = 2 * dk + db + g_cnt
        max_ch = max(bus_mod.tri_in_padded, proj_dim, bus_mod.d_form + bus_mod.d_world)
        hbm_s = _cuda_hbm_scale(dev)
        b_tile_budget: int = (
            max(24 * 1024 * 1024, 6 * 1024 * 1024 * min(16, hbm_s))
            if dev.type == "cuda"
            else 24 * 1024 * 1024 * hbm_s
        )
        b_tile_cap: int = 32 if dev.type == "cuda" else bsz
        b_tile = max(
            1,
            min(bsz, b_tile_cap, b_tile_budget // max(1, 4 * max(1, seq_len) * max(1, max_ch))),
        )
        tok_chunk = (4096 if seq_len <= 512 else 1024) * min(16, hbm_s)

        def _g_raw_bus_slice(bc_b: torch.Tensor, gb_b: torch.Tensor) -> torch.Tensor:
            b_nrm2 = (bc_b * bc_b).sum(dim=-1, keepdim=True).clamp(max=0.98)
            inv_1m = torch.sqrt((1.0 - b_nrm2).clamp(min=0.02))
            return inv_1m * (gb_b - (bc_b * gb_b).sum(dim=-1, keepdim=True) * bc_b)

        def _build_tri_unit_slice(
            hw_b: torch.Tensor,
            bc_b: torch.Tensor,
            b_ids_b: Optional[torch.Tensor],
            tr_b: Optional[torch.Tensor],
        ) -> torch.Tensor:
            bt_loc = hw_b.shape[0]
            h_orig, _, _, _, _ = bus_mod.compute_causal_origin_sequence(
                hw_b, st=None, byte_ids=b_ids_b, turn_reset=tr_b
            )
            h_prev = torch.cat((hw_b[:, 0:1, :], hw_b[:, :-1, :]), dim=1) if seq_len > 1 else hw_b
            goal_dir = project_rows_to_unit_sphere(bc_b + 1e-6)
            if goal_dir.shape[-1] >= bus_mod.d_world:
                goal_w = project_rows_to_unit_sphere(goal_dir[..., : bus_mod.d_world])
            else:
                pad_g = torch.zeros(bt_loc, seq_len, bus_mod.d_world - goal_dir.shape[-1], device=dev)
                goal_w = project_rows_to_unit_sphere(torch.cat((goal_dir, pad_g), dim=-1))
            del goal_dir
            d_local = hw_b - h_prev
            d_origin = bus_mod.project_lang_free(hw_b - h_orig)
            d_goal = bus_mod.project_lang_free(goal_w - hw_b)
            del h_orig, h_prev, goal_w
            tri_raw = torch.cat((d_local, d_origin, d_goal), dim=-1)
            del d_local, d_origin, d_goal
            if bus_mod.tri_in_padded > tri_raw.shape[-1]:
                tri_raw = torch.cat(
                    (tri_raw, torch.zeros(bt_loc, seq_len, bus_mod.tri_in_padded - tri_raw.shape[-1], device=dev)), dim=-1
                )
            tri_u = project_rows_to_unit_sphere(tri_raw)
            del tri_raw
            return tri_u

        def _e8_forward_chunked(e8_mod: E8SphericalLinear, x_in: torch.Tensor) -> torch.Tensor:
            lead = x_in.shape[:-1]
            flat_n = int(x_in.numel() // max(1, x_in.shape[-1]))
            if flat_n <= tok_chunk:
                return e8_mod(x_in)
            x2 = x_in.reshape(flat_n, x_in.shape[-1])
            out2 = torch.empty((flat_n, e8_mod.out_features), dtype=x_in.dtype, device=dev)
            for t0 in range(0, flat_n, tok_chunk):
                t1 = min(flat_n, t0 + tok_chunk)
                out2[t0:t1] = e8_mod(x2[t0:t1])
            return out2.reshape(*lead, e8_mod.out_features)

        def _e8_bwd_chunked(e8_mod: E8SphericalLinear, dy_in: torch.Tensor, x_in: torch.Tensor) -> torch.Tensor:
            lead = x_in.shape[:-1]
            flat_n = int(x_in.numel() // max(1, x_in.shape[-1]))
            dy2 = dy_in.reshape(flat_n, dy_in.shape[-1])
            x2 = x_in.reshape(flat_n, x_in.shape[-1])
            if flat_n <= tok_chunk:
                return e8_mod.accumulate_analytic_bwd(
                    dy2, x2, torch.empty(0, device=dev), None, None
                ).reshape(*lead, x_in.shape[-1])
            gx2 = torch.empty((flat_n, x_in.shape[-1]), dtype=x_in.dtype, device=dev)
            for t0 in range(0, flat_n, tok_chunk):
                t1 = min(flat_n, t0 + tok_chunk)
                gx2[t0:t1] = e8_mod.accumulate_analytic_bwd(
                    dy2[t0:t1], x2[t0:t1], torch.empty(0, device=dev), None, None
                )
            return gx2.reshape(*lead, x_in.shape[-1])

        g_tm_sum = torch.zeros(4, dtype=torch.float32, device=dev)

        # Pass A (Stage 1): Local `Tri-Compass` (`O(1)` workspace via `b_tile` + `StreamingE8Accum`)
        tri_upd = self.e8_updaters[id(bus_mod.tri_compass_e8)]
        if b_tile == bsz:
            g_raw_bus = _g_raw_bus_slice(bus_ctx, grad_bus)
            tri_unit = _build_tri_unit_slice(hw_in, bus_ctx, byte_ids, turn_reset)
            tri_out = _e8_forward_chunked(bus_mod.tri_compass_e8, tri_unit)
            g_tm_sum[3] = g_tm_sum[3] + (g_raw_bus * (0.10 * tri_out)).sum()
            del tri_out
            dy_tri = (0.10 * tm[3]) * g_raw_bus
            tri_upd.step_local_(tri_unit, dy_tri, lr=self.e8_lr, heal_every=self.heal_every)
            del tri_unit, dy_tri, g_raw_bus
        else:
            acc_tri = StreamingE8Accum(tri_upd, dev, need_gam=False)
            for b0 in range(0, bsz, b_tile):
                b1 = min(bsz, b0 + b_tile)
                g_raw_b = _g_raw_bus_slice(bus_ctx[b0:b1], grad_bus[b0:b1])
                tri_unit_b = _build_tri_unit_slice(
                    hw_in[b0:b1],
                    bus_ctx[b0:b1],
                    byte_ids[b0:b1] if byte_ids is not None else None,
                    turn_reset[b0:b1] if (turn_reset is not None and turn_reset.ndim >= 1) else turn_reset,
                )
                tri_out_b = _e8_forward_chunked(bus_mod.tri_compass_e8, tri_unit_b)
                g_tm_sum[3] = g_tm_sum[3] + (g_raw_b * (0.10 * tri_out_b)).sum()
                del tri_out_b
                dy_tri_b = (0.10 * tm[3]) * g_raw_b
                acc_tri.add_tile_(tri_unit_b, dy_tri_b)
                del g_raw_b, tri_unit_b, dy_tri_b
            acc_tri.apply_(lr=self.e8_lr, heal_every=self.heal_every)
            del acc_tri

        # Pass B (Stages 2, 2a, 2a-bis, 2b, 2c): Joint `[S_form || S_world]` `qkv_e8` Credit
        g_hf_out = torch.empty_like(hf_in)
        g_hw_out = torch.empty_like(hw_in)
        qkv_upd = self.e8_updaters[id(bus_mod.qkv_e8)]
        use_streaming = b_tile < bsz
        if use_streaming:
            surp_tok_all = (0.25 + 2.0 * surprise.detach().float()).clamp(min=0.0)
            sw_sum_all = surp_tok_all.sum()
            has_sw_all = sw_sum_all >= 1e-6
            sw_norm_all = torch.where(
                has_sw_all,
                surp_tok_all * (float(bsz * seq_len) / sw_sum_all.clamp(min=1e-6)),
                0.0,
            )
            need_qkv_gam = (
                isinstance(qkv_upd, UnifiedVoronoiVernierE8Updater)
                and not (self.heal_every > 0 and ((qkv_upd.step_count + 1) % self.heal_every == 0))
            )
            acc_qkv: Optional[StreamingE8Accum] = StreamingE8Accum(qkv_upd, dev, need_gam=need_qkv_gam)
        else:
            sw_norm_all = None
            has_sw_all = None
            acc_qkv = None

        run_2b = int(bus_mod.biorth_slots) > 0 and max(2, (seq_len * 2) // 3) < seq_len and seq_len >= 5
        split_t = max(2, (seq_len * 2) // 3)
        if run_2b and use_streaming:
            acc_2b: Optional[StreamingE8Accum] = StreamingE8Accum(qkv_upd, dev, need_gam=False)
            g_bgain_sum = torch.zeros((), dtype=torch.float32, device=dev)
            g_bkap_sum = torch.zeros((), dtype=torch.float32, device=dev)
            has_bval_any = torch.zeros((), dtype=torch.bool, device=dev)
        else:
            acc_2b = None
            g_bgain_sum = None
            g_bkap_sum = None
            has_bval_any = None

        g_rkap_sum_t = torch.zeros((), dtype=torch.float32, device=dev)
        wy_chk = int(getattr(bus_mod, "wy_chunk_size", 32))

        for b0 in range(0, bsz, b_tile):
            b1 = min(bsz, b0 + b_tile)
            bt = b1 - b0
            hf_b = hf_in[b0:b1]
            hw_b = hw_in[b0:b1]
            surp_b = surprise[b0:b1]
            g_raw_b = _g_raw_bus_slice(bus_ctx[b0:b1], grad_bus[b0:b1])

            joint_b = project_rows_to_unit_sphere(torch.cat((hf_b, hw_b), dim=-1))
            proj_b = _e8_forward_chunked(bus_mod.qkv_e8, joint_b)
            del joint_b

            q, q_2e = _unit_rows_with_2e_cache(proj_b[..., :dk])
            k_raw, k_2e = _unit_rows_with_2e_cache(proj_b[..., dk : 2 * dk])
            k_ctx, kmix_2e = _unit_rows_with_2e_cache(0.65 * q + 0.35 * k_raw)
            v_base = proj_b[..., 2 * dk : 2 * dk + db]
            if v_shock_hint is not None:
                v_hint_b = v_shock_hint[b0:b1]
                if v_hint_b.shape[-1] >= db:
                    v_base = v_base + 0.85 * v_hint_b[..., :db]
                else:
                    pad_v = torch.zeros(bt, seq_len, db - v_hint_b.shape[-1], device=dev)
                    v_base = v_base + 0.85 * torch.cat((v_hint_b, pad_v), dim=-1)
            v_unit, v_2e = _unit_rows_with_2e_cache(v_base)

            raw_g = proj_b[..., 2 * dk + db :]
            chan_gate = 0.65 + 0.35 * (raw_g * torch.rsqrt(1.0 + raw_g * raw_g))
            shock_open = (
                2.0
                * c1_spherical_cap_resonance(
                    surp_b.unsqueeze(-1),
                    float(bus_mod.shock_write_theta),
                )
            ).clamp(0.0, 1.0)
            beta = (shock_open * chan_gate).clamp(0.0, 0.98)

            dy_qkv = torch.zeros_like(proj_b)
            del proj_b, v_base, chan_gate

            # 2a. Causal 1-step & local transition value/key credit (fallback ONLY when `enable_kalman_fast=False`)
            if seq_len > 2 and (not bus_mod.enable_kalman_fast):
                sim_next = (q[:, 1:, :] * k_ctx[:, :-1, :]).sum(dim=-1, keepdim=True).clamp(min=0.05)
                dv_local = sim_next * g_raw_b[:, 1:, :]
                del sim_next
                dv_tan = dv_local - (dv_local * v_unit[:, 1:, :]).sum(dim=-1, keepdim=True) * v_unit[:, 1:, :]
                del dv_local
                dy_qkv[:, 1:, 2 * dk : 2 * dk + db] += tm[0] * dv_tan
                del dv_tan

                des_v = project_rows_to_unit_sphere(-g_raw_b[:, 1:, :] + 1e-8)
                align_thresh = 1.15 / math.sqrt(float(max(1, db)))
                align_cur = ((v_unit[:, 1:, :] * des_v).sum(dim=-1, keepdim=True) > align_thresh).float()
                del des_v
                dq_1 = 0.25 * align_cur * (q[:, 1:, :] - k_ctx[:, :-1, :])
                dy_qkv[:, 1:, :dk] += dq_1
                del dq_1
                dk_1 = 0.25 * align_cur * (k_ctx[:, :-1, :] - q[:, 1:, :])
                del align_cur
                dy_qkv[:, :-1, :dk] += 0.65 * dk_1
                dk_1_tan = dk_1 - (dk_1 * k_raw[:, :-1, :]).sum(dim=-1, keepdim=True) * k_raw[:, :-1, :]
                del dk_1
                dy_qkv[:, :-1, dk : 2 * dk] += 0.35 * dk_1_tan
                del dk_1_tan

            # 2a-bis. Exact Pre-Write `Reverse Chunkwise WY Adjoint` (`<= 13 MB` 2-level checkpoint WS)
            if seq_len > 1 and bus_mod.enable_kalman_fast:
                g_kal_g = (tm[0] / math.sqrt(float(max(1, g_cnt)))) * g_raw_b.reshape(
                    bt, seq_len, g_cnt, d_sub
                )
                _reverse_chunkwise_wy_adjoint_into_dy_(
                    q=q,
                    k_ctx=k_ctx,
                    k_raw=k_raw,
                    v_unit=v_unit,
                    raw_g=raw_g,
                    shock_open=shock_open,
                    beta=beta,
                    g_kal_g=g_kal_g,
                    dy_qkv=dy_qkv,
                    wy_chunk_size=wy_chk,
                    q_2e=q_2e,
                    k_2e=k_2e,
                    kmix_2e=kmix_2e,
                    v_2e=v_2e,
                )
                del g_kal_g
            del raw_g, shock_open, k_raw, q_2e, k_2e, kmix_2e, v_2e

            # 2b. Long-Horizon `O(1)` Biorthogonal Dual Wheel Credit (bypassed when `biorth_slots == 0`!)
            if run_2b:
                m_slots = max(8, int(bus_mod.biorth_slots))
                eff_buckets = max(1, int(getattr(bus_mod, "biorth_buckets", 1)))
                if eff_buckets > 1 and (m_slots % eff_buckets != 0):
                    eff_buckets = 1
                eff_wr_thresh = float(getattr(bus_mod, "biorth_write_thresh", 0.18))
                bk = torch.zeros(bt, m_slots, dk, device=dev)
                bv = torch.zeros(bt, m_slots, db, device=dev)
                bsal = torch.full((bt, m_slots), -1.0, device=dev)
                bval = torch.zeros(bt, m_slots, dtype=torch.bool, device=dev)
                j_dim = bus_mod.d_form + bus_mod.d_world
                bpre_joint = torch.zeros(bt, m_slots, j_dim, device=dev)

                top_k_wr = min(m_slots, split_t - 1)
                _, wr_rel = torch.topk(surp_b[:, 1:split_t], k=top_k_wr, dim=-1)
                idx_t, _ = torch.sort(wr_rel + 1, dim=-1)
                idx_prev = (idx_t - 1).clamp(min=0)
                kt_s = k_ctx.gather(1, idx_prev.unsqueeze(-1).expand(bt, top_k_wr, dk))
                vt_all = v_unit.gather(1, idx_t.unsqueeze(-1).expand(bt, top_k_wr, db))
                st_all = surp_b.gather(1, idx_t)
                jf_all = hf_b.gather(1, idx_t.unsqueeze(-1).expand(bt, top_k_wr, bus_mod.d_form))
                jw_all = hw_b.gather(1, idx_t.unsqueeze(-1).expand(bt, top_k_wr, bus_mod.d_world))
                jt_all = project_rows_to_unit_sphere(torch.cat((jf_all, jw_all), dim=-1))
                b_slot_src = torch.zeros(bt, m_slots, dtype=torch.long, device=dev)
                cand_ok_wr = (st_all > eff_wr_thresh) & ((kt_s * kt_s).sum(dim=-1) >= 0.25)
                if eff_buckets > 1 and m_slots >= eff_buckets and (m_slots % eff_buckets == 0):
                    p_hash_wr = build_spherical_hash_bucket_poles(eff_buckets, dk, dev)
                    b_scores_wr: Optional[torch.Tensor] = torch.matmul(kt_s.float(), p_hash_wr.T)
                else:
                    b_scores_wr = None
                idx_seq_wr = torch.arange(top_k_wr, dtype=torch.long, device=dev).unsqueeze(0).expand(bt, top_k_wr)
                biorthogonal_shock_bank_insert_batch_(
                    bk,
                    bv,
                    bsal,
                    bval,
                    kt_s,
                    vt_all,
                    st_all,
                    write_thresh=eff_wr_thresh,
                    b_idx=b_slot_src,
                    idx_seq=idx_seq_wr,
                    num_buckets=eff_buckets,
                    cand_ok_pre=cand_ok_wr,
                    b_scores_pre=b_scores_wr,
                )
                bpre_joint = jt_all.gather(1, b_slot_src.unsqueeze(-1).expand(bt, m_slots, j_dim)) * bval.unsqueeze(
                    -1
                ).to(jt_all.dtype)

                has_bval = bval.any()
                val_f = bval.float()
                km = bk * val_f.unsqueeze(-1)
                q_tail = q[:, split_t:, :]
                g_tail = g_raw_b[:, split_t:, :]
                ob_proj = getattr(bus_mod, "_oblique_projector", None)
                j_basis = getattr(bus_mod, "biorth_jammer_basis", None)
                if ob_proj is not None or (j_basis is not None and j_basis.numel() > 0):
                    q_tail = _apply_behrens_scharf_query_clean(
                        q_tail,
                        km,
                        bval,
                        oblique_projector=ob_proj,
                        jammer_basis=j_basis,
                        oblique_ridge=float(getattr(bus_mod, "oblique_ridge", 1e-4)),
                    )
                kap_param = getattr(bus_mod, "biorth_kappa", getattr(bus_mod, "biorth_horizon_kappa", None))
                kap_hor: torch.Tensor | float = (
                    kap_param.detach().float().clamp(0.15, 0.88) if kap_param is not None else 0.50
                )
                w_hor = (1.0 - kap_hor).clamp(min=0.08) if isinstance(kap_hor, torch.Tensor) else max(0.08, 1.0 - kap_hor)
                if eff_buckets > 1 and m_slots >= eff_buckets and (m_slots % eff_buckets == 0):
                    m_sub = m_slots // eff_buckets
                    k_b = km.view(bt, eff_buckets, m_sub, dk)
                    eye_sub = torch.eye(m_sub, device=dev).view(1, 1, m_sub, m_sub)
                    gram_b = torch.matmul(k_b, k_b.transpose(-2, -1)) + 0.04 * eye_sub
                    gram_inv_b = _halley_spd_inv_direct(
                        gram_b.reshape(-1, m_sub, m_sub), torch.eye(m_sub, device=dev), n_steps=7
                    ).view(bt, eff_buckets, m_sub, m_sub)
                    dual_k = (torch.matmul(gram_inv_b, k_b)).reshape(bt, m_slots, dk) * val_f.unsqueeze(-1)
                    raw_cos_b = torch.matmul(q_tail, km.transpose(1, 2)).view(bt, -1, eff_buckets, m_sub)
                    val_b = bval.view(bt, 1, eff_buckets, m_sub)
                    max_cos_b = torch.where(val_b, raw_cos_b, -1.0).amax(dim=-1, keepdim=True)
                    hor_gate_b = (2.0 * c1_spherical_cap_resonance(max_cos_b, kap_hor)).clamp(0.0, 1.0)
                    alpha_b = torch.matmul(q_tail, dual_k.transpose(1, 2)).view(bt, -1, eff_buckets, m_sub)
                    alpha_clamped = alpha_b.clamp(0.0, 1.5) * val_b.float()
                    alpha_t = (hor_gate_b * alpha_clamped).reshape(bt, -1, m_slots)
                    dc_h = (max_cos_b - kap_hor).clamp(min=0.0)
                    dc1_h = 2.0 * dc_h * w_hor * (dc_h - w_hor) / ((w_hor * w_hor + dc_h * dc_h).square() + 1e-12)
                    d_hor = torch.where((hor_gate_b > 0.0) & (hor_gate_b < 1.0), 2.0 * dc1_h, 0.0)
                    d_alpha_kap = (d_hor * alpha_clamped).reshape(bt, -1, m_slots)
                else:
                    eye_m = torch.eye(m_slots, device=dev).unsqueeze(0)
                    gram_inv_m = _halley_spd_inv_direct(torch.bmm(km, km.transpose(1, 2)) + 0.04 * eye_m, eye_m, n_steps=8)
                    dual_k = torch.bmm(gram_inv_m, km) * val_f.unsqueeze(-1)
                    raw_cos_1 = torch.matmul(q_tail, km.transpose(1, 2))
                    max_cos_1 = torch.where(bval.unsqueeze(1), raw_cos_1, -1.0).amax(dim=-1, keepdim=True)
                    hor_gate_1 = (2.0 * c1_spherical_cap_resonance(max_cos_1, kap_hor)).clamp(0.0, 1.0)
                    alpha_raw = torch.matmul(q_tail, dual_k.transpose(1, 2)).clamp(0.0, 1.5) * val_f.unsqueeze(1)
                    alpha_t = hor_gate_1 * alpha_raw
                    dc_h = (max_cos_1 - kap_hor).clamp(min=0.0)
                    dc1_h = 2.0 * dc_h * w_hor * (dc_h - w_hor) / ((w_hor * w_hor + dc_h * dc_h).square() + 1e-12)
                    d_hor = torch.where((hor_gate_1 > 0.0) & (hor_gate_1 < 1.0), 2.0 * dc1_h, 0.0)
                    d_alpha_kap = d_hor * alpha_raw

                if hasattr(bus_mod, "biorth_gain"):
                    biorth_raw_tail = torch.matmul(alpha_t, bv)
                    g_bgain_num_t = torch.where(has_bval, (g_tail * biorth_raw_tail).sum(), 0.0)
                    if use_streaming:
                        assert g_bgain_sum is not None and has_bval_any is not None
                        g_bgain_sum = g_bgain_sum + g_bgain_num_t
                        has_bval_any = has_bval_any | has_bval
                    else:
                        n_tail = float(max(1, bt * max(1, seq_len - split_t)))
                        bus_mod.biorth_gain.copy_((bus_mod.biorth_gain - self.scalar_lr * (g_bgain_num_t / n_tail)).clamp(0.0, 3.0))
                    if hasattr(bus_mod, "biorth_kappa"):
                        bg_eff_t = bus_mod.biorth_gain.detach().clamp(min=0.0)
                        d_biorth_kap = bg_eff_t * torch.matmul(d_alpha_kap, bv)
                        g_bkap_num_t = torch.where(has_bval, (g_tail * d_biorth_kap).sum(), 0.0)
                        if use_streaming:
                            assert g_bkap_sum is not None
                            g_bkap_sum = g_bkap_sum + g_bkap_num_t
                        else:
                            n_tail = float(max(1, bt * max(1, seq_len - split_t)))
                            bus_mod.biorth_kappa.copy_((bus_mod.biorth_kappa - self.scalar_lr * (g_bkap_num_t / n_tail)).clamp(0.15, 0.88))

                dv_slots = torch.matmul(alpha_t.transpose(1, 2), g_tail) / float(max(1, seq_len - split_t))
                dy_slots = torch.zeros(bt, m_slots, proj_dim, device=dev)
                dy_slots[:, :, 2 * dk : 2 * dk + db] = dv_slots * val_f.unsqueeze(-1)
                dk_slots = torch.matmul(alpha_t.transpose(1, 2), q_tail) / float(max(1, seq_len - split_t))
                k_slots_dir = (dk_slots - (dk_slots * bk).sum(dim=-1, keepdim=True) * bk) * val_f.unsqueeze(-1)
                dy_slots[:, :, :dk] = 0.65 * 0.15 * k_slots_dir
                dy_slots[:, :, dk : 2 * dk] = 0.35 * 0.15 * k_slots_dir
                act_w = bval.reshape(-1).float().unsqueeze(-1)
                if acc_2b is not None:
                    acc_2b.add_tile_(bpre_joint.reshape(-1, j_dim), dy_slots.reshape(-1, proj_dim) * act_w)
                else:
                    qkv_upd.step_local_(
                        bpre_joint.reshape(-1, j_dim),
                        dy_slots.reshape(-1, proj_dim) * act_w,
                        lr=0.65 * self.e8_lr,
                        heal_every=0,
                    )
                del bk, bv, bsal, bval, bpre_joint, km, q_tail, g_tail, dual_k, alpha_t, d_alpha_kap, dv_slots, dy_slots, dk_slots, k_slots_dir, act_w

            # 2c. Update `bus_mod.tier_mix` & `bus_mod.ring_kappa` via fused single-pass tile evaluation
            if bus_mod.enable_kalman_fast and seq_len > 1:
                st_tmp = bus_mod.init_state(bt, dev)
                k_bind = torch.cat((torch.zeros_like(k_ctx[:, :1, :]), k_ctx[:, :-1, :]), dim=1)
                beta_bind = torch.cat((torch.zeros_like(beta[:, :1, :]), beta[:, 1:, :]), dim=1)
                kalman_out, _ = chunkwise_wy_channel_selective_scan(
                    q=q,
                    k=k_bind,
                    v=v_unit.reshape(bt, seq_len, g_cnt, d_sub),
                    beta=beta_bind,
                    w0=st_tmp.unpack_w_fast(torch.float32),
                    chunk_size=bus_mod.wy_chunk_size,
                )
                g_tm_sum[0] = g_tm_sum[0] + (
                    g_raw_b * (kalman_out.reshape(bt, seq_len, db) / math.sqrt(float(max(1, g_cnt))))
                ).sum()
                del st_tmp, k_bind, beta_bind, kalman_out
            del beta

            if bus_mod.ring_len > 0 and seq_len > 1:
                ds_b = 0.02 + 0.98 * surp_b.clamp(0.0, 1.0)
                prop_b = torch.cumsum(ds_b, dim=-1)
                key_freq = build_proper_time_frequencies(dk, device=dev, ref_dim=bus_mod.proper_time_key_ref_dim)
                q_ring = apply_relativistic_proper_time_phase(q, prop_b, key_freq)
                k_ring = apply_relativistic_proper_time_phase(k_ctx, prop_b, key_freq)
                kap_r = bus_mod.ring_kappa.detach().clamp(-0.1, 0.85)
                r_win = int(bus_mod.ring_len)
                rk_pad = torch.zeros(bt, r_win, dk, dtype=torch.float32, device=dev)
                rv_pad = torch.zeros(bt, r_win, db, dtype=torch.float32, device=dev)
                rm_pad = torch.zeros(bt, r_win, dtype=torch.bool, device=dev)
                k_hist = torch.cat((rk_pad, k_ring[:, :-1, :].float()), dim=1)
                v_hist = torch.cat((rv_pad, v_unit[:, :-1, :].float()), dim=1)
                m_hist = torch.cat((rm_pad, torch.ones(bt, seq_len - 1, dtype=torch.bool, device=dev)), dim=1)
                del ds_b, prop_b, key_freq, k_ring, rk_pad, rv_pad, rm_pad
                w_r = (1.0 - kap_r).clamp(min=0.08)
                for s0 in range(0, seq_len, 256):
                    s1 = min(seq_len, s0 + 256)
                    k_win = k_hist[:, s0 : s1 + r_win - 1, :].unfold(1, r_win, 1)
                    v_win = v_hist[:, s0 : s1 + r_win - 1, :].unfold(1, r_win, 1)
                    m_win = m_hist[:, s0 : s1 + r_win - 1].unfold(1, r_win, 1).float()
                    sim_win = torch.matmul(q_ring[:, s0:s1, :].float().unsqueeze(-2), k_win).squeeze(-2).clamp(-1e8, 1e8)
                    c1_r = c1_spherical_cap_resonance(sim_win, kap_r)
                    rw_un = (2.0 * c1_r).clamp(0.0, 1.0) * m_win
                    den_r = 0.5 + rw_un.sum(dim=-1, keepdim=True)
                    rw_norm = rw_un / den_r
                    out_tile = torch.matmul(v_win, rw_norm.unsqueeze(-1)).squeeze(-1)
                    gb_tile = g_raw_b[:, s0:s1, :]
                    g_tm_sum[1] = g_tm_sum[1] + (gb_tile * out_tile).sum()
                    dc_r = (sim_win - kap_r).clamp(min=0.0)
                    dc1_r = 2.0 * dc_r * w_r * (dc_r - w_r) / ((w_r * w_r + dc_r * dc_r).square() + 1e-12)
                    drw = torch.where((c1_r > 0.0) & (2.0 * c1_r < 1.0), 2.0 * dc1_r, 0.0) * m_win
                    drw_norm = (drw * den_r - rw_un * drw.sum(dim=-1, keepdim=True)) / (den_r * den_r)
                    d_ring_tile = torch.matmul(v_win, drw_norm.unsqueeze(-1)).squeeze(-1)
                    g_rkap_sum_t = g_rkap_sum_t + (gb_tile * d_ring_tile).sum()
                del q_ring, k_hist, v_hist, m_hist
            del q, k_ctx, v_unit

            uscar_out, _ = bus_mod.uscar_store.query(hw_b)
            g_tm_sum[2] = g_tm_sum[2] + (g_raw_b * uscar_out).sum()
            del uscar_out, g_raw_b

            joint_b, joint_2e = _unit_rows_with_2e_cache(torch.cat((hf_b, hw_b), dim=-1))
            g_j_b = _e8_bwd_chunked(bus_mod.qkv_e8, dy_qkv, joint_b)
            g_j_b = _unit_rows_bwd_2e(g_j_b, joint_b, joint_2e)
            g_hf_out[b0:b1] = g_j_b[..., : bus_mod.d_form]
            g_hw_out[b0:b1] = g_j_b[..., bus_mod.d_form :]
            del joint_2e, g_j_b
            if acc_qkv is not None:
                assert sw_norm_all is not None and has_sw_all is not None
                acc_qkv.add_tile_(joint_b, dy_qkv, pre_norm_sw=sw_norm_all[b0:b1], has_sw=has_sw_all)
            else:
                surp_tok_b = 0.25 + 2.0 * surp_b
                qkv_upd.step_local_(
                    joint_b, dy_qkv, lr=self.e8_lr, surprise_weights=surp_tok_b, heal_every=self.heal_every
                )
            del dy_qkv, joint_b

        if acc_2b is not None:
            acc_2b.apply_(lr=0.65 * self.e8_lr, heal_every=0)
            del acc_2b
        if run_2b and use_streaming and hasattr(bus_mod, "biorth_gain"):
            assert g_bgain_sum is not None and has_bval_any is not None
            n_tail = float(max(1, bsz * max(1, seq_len - split_t)))
            g_bgain_t = torch.where(has_bval_any, g_bgain_sum / n_tail, 0.0)
            bus_mod.biorth_gain.copy_((bus_mod.biorth_gain - self.scalar_lr * g_bgain_t).clamp(0.0, 3.0))
            if hasattr(bus_mod, "biorth_kappa"):
                assert g_bkap_sum is not None
                g_bkap_t = torch.where(has_bval_any, g_bkap_sum / n_tail, 0.0)
                bus_mod.biorth_kappa.copy_((bus_mod.biorth_kappa - self.scalar_lr * g_bkap_t).clamp(0.15, 0.88))
        if acc_qkv is not None:
            acc_qkv.apply_(lr=self.e8_lr, heal_every=self.heal_every)
            del acc_qkv

        if bus_mod.ring_len > 0 and seq_len > 1:
            g_rkap_t = (tm[1] * g_rkap_sum_t) / n_tok
            bus_mod.ring_kappa.copy_((bus_mod.ring_kappa - self.scalar_lr * g_rkap_t).clamp(-0.1, 0.85))
        g_tm = (g_tm_sum / n_tok).to(bus_mod.tier_mix.dtype)
        bus_mod.tier_mix.data.add_(g_tm, alpha=-self.scalar_lr).clamp_(0.05, 3.0)
        return g_hf_out, g_hw_out

    @staticmethod
    @torch.no_grad()
    def _compute_generator_base_e8_saddle_probe(
        gen: Any,
        x_gen: torch.Tensor,
        h_in_2d: torch.Tensor,
        g_out_2d: torch.Tensor,
        dt_k: float | torch.Tensor,
    ) -> torch.Tensor:
        """Exact Cayley first-order adjoint at virtual `tau = 1.0` crystal projection `(u_dir, v_dir)`."""
        base_e8 = gen.base_e8
        rb = int(getattr(gen, "base_rank", 0))
        flat_n = x_gen.shape[0]
        if rb <= 0 or flat_n == 0 or base_e8.out_features == 0:
            return x_gen.new_zeros((flat_n, base_e8.out_features), dtype=torch.float32)
        dev = x_gen.device
        xf = x_gen.detach().float()
        if base_e8._frozen_packed is not None:
            c_u8, _, _ = base_e8._frozen_packed.resolved_tensors(dev)
            if dev.type == "mps" and _MSL_SUPPORTED and xf.dtype in _MSL_FLOAT_DTYPES and (base_e8.in_features % 64 == 0):
                y_probe, _ = msl_e8_fwht64_ternary_vernier_fwd(
                    xf, c_u8, None, None, 1.0, 0.0, lut_e8=base_e8.lut_e8
                )
            else:
                x_rot = fwht64_rademacher(xf, base_e8.signs.to(dev), inverse=False)
                if dev.type == "cuda":
                    w_tc = base_e8._frozen_packed.resolved_w_rot_bf16(dev, base_e8.lut_e8)
                    y_probe = _cuda_tc_gemm_f32(x_rot, w_tc.T, a_is_2e_scaled=False, b_is_bounded=True) / math.sqrt(
                        float(base_e8.in_features)
                    )
                else:
                    w_q_rot = base_e8.lut_e8.to(dev)[c_u8.long()].reshape(base_e8.out_features, base_e8.in_features)
                    y_probe = (x_rot @ w_q_rot.detach().float().T) / math.sqrt(float(base_e8.in_features))
        else:
            x_rot = fwht64_rademacher(xf, base_e8.signs.to(dev), inverse=False)
            w_q_rot, w_q_bf16, _ = base_e8._active_crystal()
            if dev.type == "cuda" and w_q_bf16 is not None:
                y_probe = _cuda_tc_gemm_f32(x_rot, w_q_bf16.T, a_is_2e_scaled=False, b_is_bounded=True) / math.sqrt(
                    float(base_e8.in_features)
                )
            else:
                y_probe = (x_rot @ w_q_rot.detach().float().T) / math.sqrt(float(base_e8.in_features))
        uv_raw = y_probe.reshape(flat_n, 2, gen.target_dim, rb)
        uv_base, inv_1p = _squash_uv_norm_2e(uv_raw)
        del y_probe, uv_raw
        u_dir = uv_base[:, 0]
        v_dir = uv_base[:, 1]

        hf_raw = h_in_2d.detach().float()
        gf_raw = g_out_2d.detach().float()
        hf = torch.nan_to_num(hf_raw, nan=0.0, posinf=0.0, neginf=0.0)
        gf = torch.nan_to_num(gf_raw, nan=0.0, posinf=0.0, neginf=0.0)
        amax_h = hf.abs().amax(dim=-1, keepdim=True)
        amax_g = gf.abs().amax(dim=-1, keepdim=True)
        e_h, iz_h = _pow2_exp_f32(amax_h)
        e_g, iz_g = _pow2_exp_f32(amax_g)
        iz_h = iz_h | (hf == 0.0).all(dim=-1, keepdim=True)
        iz_g = iz_g | (gf == 0.0).all(dim=-1, keepdim=True)
        need_h = (amax_h > 1e12) | ((amax_h > 0.0) & (amax_h < 1e-12))
        need_g = (amax_g > 1e12) | ((amax_g > 0.0) & (amax_g < 1e-12))
        e_h_eff = torch.where(need_h, e_h, 0)
        e_g_eff = torch.where(need_g, e_g, 0)
        hs = torch.where(iz_h, 0.0, _scale_by_pow2_2step(hf, -e_h_eff))
        gs = torch.where(iz_g, 0.0, _scale_by_pow2_2step(gf, -e_g_eff))

        dots = torch.bmm(torch.stack((hs, gs), dim=1), torch.cat((u_dir, v_dir), dim=-1))
        e_tot = e_h_eff + e_g_eff
        iz_tot = iz_h | iz_g
        gy_raw = msl_saddle_probe_uv_bwd(hs, gs, dots, dt_k, uv_base, inv_1p, e_tot, iz_tot)
        if gy_raw is not None:
            return gy_raw.reshape(flat_n, base_e8.out_features)

        n_tile: int = 8192
        dt_is_row_vec: bool = isinstance(dt_k, torch.Tensor) and dt_k.numel() == flat_n
        dt_flat_t: Optional[torch.Tensor] = (
            dt_k.detach().float().reshape(flat_n, 1, 1)
            if dt_is_row_vec and isinstance(dt_k, torch.Tensor)
            else (dt_k.detach().float().reshape(1, 1, 1) if isinstance(dt_k, torch.Tensor) else None)
        )
        dt_scalar: float = 0.0 if isinstance(dt_k, torch.Tensor) else float(dt_k)

        if flat_n <= n_tile:
            ut_h = dots[:, 0, :rb]
            vt_h = dots[:, 0, rb:]
            ut_g = dots[:, 1, :rb]
            vt_g = dots[:, 1, rb:]
            dt_3d: float | torch.Tensor = dt_flat_t if dt_flat_t is not None else dt_scalar
            gu_s = -dt_3d * (gs.unsqueeze(-1) * vt_h.unsqueeze(-2) - hs.unsqueeze(-1) * vt_g.unsqueeze(-2))
            gv_s = dt_3d * (gs.unsqueeze(-1) * ut_h.unsqueeze(-2) - hs.unsqueeze(-1) * ut_g.unsqueeze(-2))
            gy_raw = msl_squash_uv_norm_2e_bwd(gu_s, gv_s, uv_base, inv_1p, e_tot=e_tot, iz_tot=iz_tot)
            return gy_raw.reshape(flat_n, base_e8.out_features)

        gy_out = torch.empty((flat_n, base_e8.out_features), dtype=torch.float32, device=dev)
        for t0 in range(0, flat_n, n_tile):
            t1: int = min(flat_n, t0 + n_tile)
            hs_c = hs[t0:t1]
            gs_c = gs[t0:t1]
            dots_c = dots[t0:t1]
            ut_h = dots_c[:, 0, :rb]
            vt_h = dots_c[:, 0, rb:]
            ut_g = dots_c[:, 1, :rb]
            vt_g = dots_c[:, 1, rb:]
            dt_c: float | torch.Tensor = (
                dt_flat_t[t0:t1]
                if (dt_is_row_vec and dt_flat_t is not None)
                else (dt_flat_t if dt_flat_t is not None else dt_scalar)
            )
            gu_s = -dt_c * (gs_c.unsqueeze(-1) * vt_h.unsqueeze(-2) - hs_c.unsqueeze(-1) * vt_g.unsqueeze(-2))
            gv_s = dt_c * (gs_c.unsqueeze(-1) * ut_h.unsqueeze(-2) - hs_c.unsqueeze(-1) * ut_g.unsqueeze(-2))
            gy_tile = msl_squash_uv_norm_2e_bwd(
                gu_s,
                gv_s,
                uv_base[t0:t1],
                inv_1p[t0:t1],
                e_tot=e_tot[t0:t1],
                iz_tot=iz_tot[t0:t1],
            )
            gy_out[t0:t1] = gy_tile.reshape(t1 - t0, base_e8.out_features)
            del gu_s, gv_s, gy_tile
        return gy_out

    @torch.no_grad()
    def _apply_flow_updates_(
        self,
        flow_mod: Any,
        credit: Dict[str, Any],
        surp_w_flat: Optional[torch.Tensor],
        ghf_out: Optional[torch.Tensor] = None,
        ghw_out: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        step_mask: Optional[torch.Tensor] = None,
    ) -> None:
        u_f = self.e8_updaters[id(flow_mod.gen_form.base_e8)]
        u_w = self.e8_updaters[id(flow_mod.gen_world.base_e8)]
        n_pairs = max(1, len(credit["e8_pairs_form"]))
        n_steps_eff = int(num_steps) if num_steps is not None else n_pairs
        dt_base = 1.0 / float(max(1, n_steps_eff))
        sm_flat = step_mask.reshape(-1, n_steps_eff) if step_mask is not None else None
        hf_in_2d = credit["hf_in"].reshape(-1, flow_mod.d_form)
        hw_in_2d = credit["hw_in"].reshape(-1, flow_mod.d_world)
        gf_out_2d = (ghf_out if ghf_out is not None else credit["ghf_in"]).reshape(-1, flow_mod.d_form)
        gw_out_2d = (ghw_out if ghw_out is not None else credit["ghw_in"]).reshape(-1, flow_mod.d_world)

        def _maybe_probe_pairs(
            gen: Any,
            pairs: List[Tuple[torch.Tensor, torch.Tensor]],
            h_2d: torch.Tensor,
            g_2d: torch.Tensor,
        ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
            b_e8 = gen.base_e8
            dev_p = h_2d.device
            if b_e8.tau_base is not None:
                tau_t = b_e8.tau_base.detach().float()
            elif b_e8._frozen_packed is not None:
                tau_t = b_e8._frozen_packed.resolved_scalar_tensors(dev_p)[0]
            else:
                tau_t = h_2d.new_ones(())
            if b_e8.gamma_scar is not None:
                gam_t = b_e8.gamma_scar.detach().float()
            elif b_e8._frozen_packed is not None:
                gam_t = b_e8._frozen_packed.resolved_scalar_tensors(dev_p)[1]
            else:
                gam_t = h_2d.new_zeros(())

            if dev_p.type == "cpu":
                tau_v = float(tau_t.item())
                gam_v = float(gam_t.item())
                is_dead = (abs(tau_v) < 1e-12) and (abs(gam_v) < 1e-12)
                saddle_blend = 1.0 - min(1.0, max(abs(tau_v), abs(gam_v)) / 0.05)
                out_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
                for idx_p, (x_g, gy_g) in enumerate(pairs):
                    if gy_g.numel() > 0 and (is_dead or saddle_blend > 0.0 or float(gy_g.abs().max().item()) < 1e-12):
                        k_step = n_steps_eff - 1 - idx_p
                        dt_k: float | torch.Tensor = (
                            sm_flat[:, k_step : k_step + 1] * dt_base
                            if (sm_flat is not None and 0 <= k_step < sm_flat.shape[1])
                            else dt_base
                        )
                        gy_probe = self._compute_generator_base_e8_saddle_probe(gen, x_g, h_2d, g_2d, dt_k)
                        if is_dead or float(gy_g.abs().max().item()) < 1e-12:
                            out_pairs.append((x_g, gy_probe))
                        else:
                            out_pairs.append((x_g, gy_g + saddle_blend * gy_probe))
                    else:
                        out_pairs.append((x_g, gy_g))
                return out_pairs

            is_dead_t = (tau_t.abs() < 1e-12) & (gam_t.abs() < 1e-12)
            saddle_blend_t = (1.0 - torch.maximum(tau_t.abs(), gam_t.abs()) / 0.05).clamp(0.0, 1.0)
            n_h = h_2d.shape[0]
            if len(pairs) > 1 and n_h > 0 and all(x_g.shape[0] == n_h and gy_g.numel() > 0 for x_g, gy_g in pairs):
                k_p = len(pairs)
                x_all = torch.cat([x_g for x_g, _ in pairs], dim=0)
                h_rep = h_2d.repeat(k_p, 1)
                g_rep = g_2d.repeat(k_p, 1)
                if sm_flat is not None:
                    dt_parts = []
                    for idx_p in range(k_p):
                        k_step = n_steps_eff - 1 - idx_p
                        if 0 <= k_step < sm_flat.shape[1]:
                            dt_parts.append(sm_flat[:, k_step : k_step + 1] * dt_base)
                        else:
                            dt_parts.append(h_2d.new_full((n_h, 1), dt_base))
                    dt_all: float | torch.Tensor = torch.cat(dt_parts, dim=0)
                else:
                    dt_all = dt_base
                gy_probe_all = self._compute_generator_base_e8_saddle_probe(gen, x_all, h_rep, g_rep, dt_all)
                gy_probes = gy_probe_all.chunk(k_p, dim=0)
                out_pairs = []
                for idx_p, (x_g, gy_g) in enumerate(pairs):
                    gy_probe = gy_probes[idx_p]
                    gy_zero_t = gy_g.abs().amax() < 1e-12
                    gy_eff = torch.where(
                        is_dead_t | gy_zero_t,
                        gy_probe,
                        torch.where(saddle_blend_t > 0.0, gy_g + saddle_blend_t * gy_probe, gy_g),
                    )
                    out_pairs.append((x_g, gy_eff))
                return out_pairs
            out_pairs = []
            for idx_p, (x_g, gy_g) in enumerate(pairs):
                if gy_g.numel() == 0:
                    out_pairs.append((x_g, gy_g))
                    continue
                k_step = n_steps_eff - 1 - idx_p
                dt_k = (
                    sm_flat[:, k_step : k_step + 1] * dt_base
                    if (sm_flat is not None and 0 <= k_step < sm_flat.shape[1])
                    else dt_base
                )
                gy_probe = self._compute_generator_base_e8_saddle_probe(gen, x_g, h_2d, g_2d, dt_k)
                gy_zero_t = gy_g.abs().amax() < 1e-12
                gy_eff = torch.where(
                    is_dead_t | gy_zero_t,
                    gy_probe,
                    torch.where(saddle_blend_t > 0.0, gy_g + saddle_blend_t * gy_probe, gy_g),
                )
                out_pairs.append((x_g, gy_eff))
            return out_pairs

        pairs_f = _maybe_probe_pairs(flow_mod.gen_form, credit["e8_pairs_form"], hf_in_2d, gf_out_2d)
        pairs_w = _maybe_probe_pairs(flow_mod.gen_world, credit["e8_pairs_world"], hw_in_2d, gw_out_2d)

        lr_f = self.e8_lr * math.sqrt(float(max(1, len(pairs_f))))
        lr_w = self.e8_lr * math.sqrt(float(max(1, len(pairs_w))))
        u_f.step_local_batch_(
            pairs_f,
            lr=lr_f,
            surprise_weights=surp_w_flat,
            heal_every=self.heal_every,
        )
        u_w.step_local_batch_(
            pairs_w,
            lr=lr_w,
            surprise_weights=surp_w_flat,
            heal_every=self.heal_every,
        )

        sgrads = credit["scar_grads"]
        inv_tok = 1.0 / float(max(1, credit["hf_in"].numel() // credit["hf_in"].shape[-1]))
        for sub_g in (flow_mod.gen_form, flow_mod.gen_world):
            for sp in (sub_g.scar_poles, sub_g.scar_u, sub_g.scar_v):
                if id(sp) in sgrads:
                    self.pole_updaters[id(sp)].step_tangent_(sgrads[id(sp)] * inv_tok, lr=self.pole_lr)
            if id(sub_g.scar_kappa) in sgrads:
                sub_g.scar_kappa.data.add_(sgrads[id(sub_g.scar_kappa)] * inv_tok, alpha=-self.scalar_lr).clamp_(
                    -0.20, 0.92
                )
            if id(sub_g.scar_strength) in sgrads:
                sub_g.scar_strength.data.add_(sgrads[id(sub_g.scar_strength)] * inv_tok, alpha=-self.scalar_lr).clamp_(
                    -2.5, 2.5
                )

    @torch.no_grad()
    def step_batch_(
        self,
        byte_ids: torch.Tensor,
        paired_translation_ids: Optional[torch.Tensor] = None,
        out_of_cone_mask: Optional[torch.Tensor] = None,
        target_loss_mask: Optional[torch.Tensor] = None,
        p1_meta: Optional[Any] = None,
        async_mode: Optional[bool] = None,
        telemetry: Optional[Any] = None,
    ) -> Mapping[str, float]:
        """Executes 1 full Post-Backprop Harmonic Learning step (`assert not torch.is_grad_enabled()`!)."""
        assert not torch.is_grad_enabled(), "ScarFieldHarmonicNativeTrainer must run strictly under torch.no_grad()!"
        eng = self.engine
        cfg = eng.cfg
        ids = byte_ids.long().clamp(0, cfg.vocab_size - 1)
        bsz, seq_len = ids.shape
        dev = ids.device
        if seq_len < 2:
            return {"loss": 0.0, "loss_cap": 0.0}
        use_async = (
            bool(async_mode)
            if async_mode is not None
            else (bool(self.async_mode) if self.async_mode is not None else (dev.type in ("cuda", "mps")))
        )
        tel = telemetry if telemetry is not None else self.telemetry
        step_idx_rec = self.step_count
        collect_tel = bool(tel is not None and tel.prepare_step_(step_idx_rec, eng))

        # ------------------------------------------------------------------
        # A. Pure Forward Trajectory (`O(1)` memory, `0` autograd graph)
        # ------------------------------------------------------------------
        hf_raw, hw_raw, surprise = eng.frontend(ids, return_reflex_loss=False)  # type: ignore[misc]
        p_mask = (
            build_scout_g0_step_mask(
                surprise,
                s2_steps=2,
                s2_surprise_theta=cfg.s2_surprise_theta,
                scout_g0_theta=0.0,
                allow_full_bypass=False,
            )
            if cfg.enable_percept_s1_gate
            else None
        )
        hf0, hw0 = eng.flow_percept(hf_raw, hw_raw, hf_raw, num_steps=2, step_mask=p_mask)

        v_sym = project_rows_to_unit_sphere(eng.head.out_bus_anchors)[ids]
        st0 = eng.bus.init_state(bsz, dev)
        ds = 0.02 + 0.98 * surprise.clamp(0.0, 1.0)
        prop_t = st0.proper_time.unsqueeze(-1) + torch.cumsum(ds, dim=-1)
        hf_phased, bus_ctx, uscar_res_agg, st_bus0 = eng.bus.forward_sequence(
            hf0, hw0, surprise, state=st0, chunk_size=cfg.wy_chunk_size, v_shock_hint=v_sym, byte_ids=ids
        )

        eff_surp = eng._effective_s2_surprise(surprise, hf_phased, hw0, bus_ctx)
        step_mask = eng._build_adaptive_step_mask(eff_surp)
        extra_mask = (
            build_scout_g0_step_mask(
                eff_surp,
                s2_steps=cfg.s2_steps,
                s2_surprise_theta=cfg.s2_surprise_theta,
                scout_g0_theta=cfg.scout_g0_theta,
                allow_full_bypass=True,
                s1_steps=cfg.s1_steps,
            )
            if cfg.scout_g0_theta > 0.0
            else step_mask
        )
        # Compact causal bus schedule ONLY (`0` `[B, T, D]` `hf/hw` activation copies across `M` cycles!)
        bus_hops: List[
            Tuple[
                Any,
                Any,
                Optional[Any],
                torch.Tensor,
                Optional[torch.Tensor],
                torch.Tensor,
                Optional[Tuple[torch.Tensor, torch.Tensor]],
                Optional[int],
                Optional[torch.Tensor],
                Optional[torch.Tensor],
            ]
        ] = []

        n_extra = (
            max(0, min(len(eng.extra_flows), eng._active_macro_cycles - 1)) if eng.extra_flows is not None else 0
        )
        freeze_cut = max(0, min(1 + n_extra, int(self.freeze_macro_cycles_below)))

        hf_f0, hw_f0 = eng.flow(hf_phased, hw0, bus_ctx, num_steps=cfg.s2_steps, step_mask=step_mask)
        mix0 = eng.cycle_mixers[0] if eng.cycle_mixers is not None else None
        legacy_f0 = (
            (hf_f0, hw_f0)
            if (0 >= freeze_cut and mix0 is not None and not isinstance(mix0, ReversibleBlockCayleyHarmonicMixer))
            else None
        )
        hf_cur, hw_cur = mix0(hf_f0, hw_f0, bus_ctx) if mix0 is not None else (hf_f0, hw_f0)
        del hf_f0, hw_f0
        bus_hops.append((eng.flow, mix0, None, bus_ctx, None, step_mask, legacy_f0, None, None, None))

        cur_bus = bus_ctx
        if eng.extra_flows is not None and n_extra > 0:
            for m_idx, ef in enumerate(eng.extra_flows[:n_extra]):
                eb_mod = eng.extra_buses[m_idx] if eng.extra_buses is not None else None
                prop_m = None
                prev_bus_m: Optional[torch.Tensor] = None
                raw_bus_m: Optional[torch.Tensor] = None
                hop_idx: Optional[int] = None
                if eb_mod is not None:
                    st_m = eb_mod.init_state(bsz, dev)
                    prop_m = st_m.proper_time.unsqueeze(-1) + torch.cumsum(ds, dim=-1)
                    prev_bus_m = cur_bus
                    hf_cur, raw_bus_m, uscar_m, _ = eb_mod.forward_sequence(
                        hf_cur,
                        hw_cur,
                        surprise,
                        state=st_m,
                        chunk_size=cfg.wy_chunk_size,
                        v_shock_hint=v_sym,
                        byte_ids=ids,
                    )
                    if collect_tel:
                        uscar_res_agg = torch.maximum(uscar_res_agg, uscar_m)
                    if eng.extra_bus_hop_gates is not None and m_idx < eng.extra_bus_hop_gates.numel():
                        hop_idx = m_idx
                        g_hop_t = eng.extra_bus_hop_gates.data[m_idx].clamp(-0.5, 1.5)
                        w_prev_t = (1.0 - g_hop_t.abs()).clamp(min=0.0)
                        cur_bus = w_prev_t * prev_bus_m + g_hop_t * raw_bus_m
                    else:
                        cur_bus = raw_bus_m
                hf_fm, hw_fm = ef(hf_cur, hw_cur, cur_bus, num_steps=cfg.s2_steps, step_mask=extra_mask)
                mix_m = (
                    eng.cycle_mixers[m_idx + 1]
                    if (eng.cycle_mixers is not None and (m_idx + 1) < len(eng.cycle_mixers))
                    else None
                )
                legacy_fm = (
                    (hf_fm, hw_fm)
                    if ((m_idx + 1) >= freeze_cut and mix_m is not None and not isinstance(mix_m, ReversibleBlockCayleyHarmonicMixer))
                    else None
                )
                hf_cur, hw_cur = mix_m(hf_fm, hw_fm, cur_bus) if mix_m is not None else (hf_fm, hw_fm)
                del hf_fm, hw_fm
                bus_hops.append((ef, mix_m, eb_mod, cur_bus, prop_m, extra_mask, legacy_fm, hop_idx, prev_bus_m, raw_bus_m))

        if eng.mos_domain_bank is not None and eng.mos_domain_bank.enabled:
            hf_cur, hw_cur = eng.mos_domain_bank(hf_cur, hw_cur, cur_bus)

        scores, max_w_cos, vac_support = eng.head.forward_scores(
            hf_cur, hw_cur, bus_ctx=cur_bus, return_support_details=True
        )
        v_pred = eng.head.value_judge(hw_cur)
        if collect_tel and tel is not None:
            tel.clear_step_(eng)

        # ------------------------------------------------------------------
        # B. Top-Level `Tsallis-1.5` + `Juiz` + `Ghost-Jump` Discrepancies (`0` Repulsive Weight Scars!)
        # ------------------------------------------------------------------
        next_ids = ids[:, 1:]
        sc_pred = scores[:, :-1, :]
        per_tok_cap = tsallis15_fenchel_young_loss(sc_pred, next_ids)
        surp_w = 1.0 + 3.0 * surprise[:, 1:]
        clean_tmask: Optional[torch.Tensor] = None
        if target_loss_mask is not None:
            clean_tmask = torch.nan_to_num(
                target_loss_mask[:, : next_ids.shape[1]].to(dtype=surp_w.dtype, device=dev),
                nan=0.0,
                posinf=10.0,
                neginf=0.0,
            ).clamp(min=0.0, max=10.0)
            surp_w = surp_w * clean_tmask
        clean_ooc: Optional[torch.Tensor] = None
        if out_of_cone_mask is not None:
            clean_ooc = torch.nan_to_num(
                out_of_cone_mask.to(dtype=max_w_cos.dtype, device=dev),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp(min=0.0, max=1.0)
            if clean_ooc.ndim == 1:
                clean_ooc = clean_ooc.unsqueeze(1).expand_as(max_w_cos)
            elif clean_ooc.ndim == 2 and clean_ooc.shape[1] == max_w_cos.shape[1] - 1:
                clean_ooc = torch.cat((clean_ooc, torch.zeros(clean_ooc.shape[0], 1, dtype=clean_ooc.dtype, device=dev)), dim=1)
        denom_w = surp_w.sum().clamp(min=1e-6)
        loss_cap_t = (per_tok_cap * surp_w).sum() / denom_w

        probs_cap, _ = tsallis15_spherical_cap_probs(sc_pred)
        y_oh = F.one_hot(next_ids, num_classes=cfg.vocab_size).float()
        # Pure convex Tsallis-1.5 Fenchel-Young discrepancy (`0` repulsive scar term per Validation `V3`!)
        tok_weight = (surp_w / (surp_w.mean().clamp(min=1e-6))).unsqueeze(-1)
        d_scores = (probs_cap - y_oh) * tok_weight  # [B, T-1, V]

        temp_t = eng.head.temp_scale.detach().clamp(1.0, 48.0)
        mw_hat, mw_sum = eng.head.normalized_mix_weights()
        mw = mw_hat.detach().clone()
        wf = project_rows_to_unit_sphere(eng.head.out_form_anchors)
        ww = project_rows_to_unit_sphere(eng.head.out_world_anchors)
        wb = project_rows_to_unit_sphere(eng.head.out_bus_anchors)

        n_pred = bsz * (seq_len - 1)
        ds_flat = d_scores.reshape(n_pred, cfg.vocab_size)
        hf_eff = vac_support["hf_eff"]
        hf_inv_r = vac_support["hf_inv_r"]
        hw_eff = vac_support["hw_eff"]
        bc_eff = vac_support["bc_eff"]
        hw_dejam_cache = vac_support["hw_dejam_cache"]
        bc_inv_r = vac_support["bc_inv_r"]
        assert hf_eff is not None and hw_eff is not None and bc_eff is not None
        hf_eff_pred_2d = hf_eff[:, :-1, :].reshape(n_pred, cfg.d_form)
        hw_pred_2d = hw_cur[:, :-1, :].reshape(n_pred, cfg.d_world)
        hw_eff_pred_2d = hw_eff[:, :-1, :].reshape(n_pred, cfg.d_world)
        bc_eff_pred_2d = bc_eff[:, :-1, :].reshape(n_pred, cfg.d_bus)

        cos_f_p = hf_eff_pred_2d @ wf.T
        cos_w_p = hw_eff_pred_2d @ ww.T
        cos_b_p = bc_eff_pred_2d @ wb.T
        comb_p = mw[0] * cos_f_p + mw[1] * cos_w_p + mw[2] * cos_b_p
        if eng.head.enable_adaptive_cap:
            top8_vals, _ = torch.topk(comb_p, k=min(8, comb_p.shape[-1]), dim=-1)
            margin8 = (top8_vals[..., 0:1] - top8_vals.mean(dim=-1, keepdim=True)).clamp(min=0.0)
            adapt = eng.head.cap_adapt_gain.detach().clamp(0.0, 3.0) / (1.0 + 6.0 * margin8)
            eff_temp_2d = (temp_t / (1.0 + adapt)).clamp(1.0, 48.0)  # [n_pred, 1]
            d_eff_temp = (ds_flat * comb_p).sum(dim=-1, keepdim=True)
            d_adapt = -d_eff_temp * temp_t / ((1.0 + adapt) * (1.0 + adapt))
            g_cap_gain_t = (d_adapt / (1.0 + 6.0 * margin8)).sum() / float(n_pred)
            eng.head.cap_adapt_gain.copy_((eng.head.cap_adapt_gain - self.scalar_lr * g_cap_gain_t).clamp(0.0, 3.0))
            g_temp_t = (d_eff_temp / (1.0 + adapt)).sum() / float(n_pred)
            ds_scaled = ds_flat * eff_temp_2d
        else:
            g_temp_t = (ds_flat * comb_p).sum() / float(n_pred)
            ds_scaled = ds_flat * temp_t

        inc_weight = float(getattr(cfg, "in_cone_support_weight", 0.0))
        if clean_ooc is not None or inc_weight > 0.0:
            wb_keep = torch.ones((bsz, seq_len - 1), dtype=ds_scaled.dtype, device=dev)
            if clean_ooc is not None:
                wb_keep = wb_keep * (clean_ooc[:, : seq_len - 1] <= 0.0).to(dtype=ds_scaled.dtype)
            if inc_weight > 0.0:
                wb_keep = wb_keep * (next_ids != 0).to(dtype=ds_scaled.dtype)
            ds_wb = ds_scaled * wb_keep.reshape(n_pred, 1)
        else:
            ds_wb = ds_scaled

        eng.head.temp_scale.copy_((eng.head.temp_scale - self.scalar_lr * g_temp_t).clamp(1.0, 48.0))
        g_mw_hat = (
            torch.stack(
                (
                    (ds_scaled * cos_f_p).sum(),
                    (ds_wb * cos_w_p).sum(),
                    (ds_wb * cos_b_p).sum(),
                )
            ).float()
            / float(n_pred)
        )
        mw_f = mw.float()
        s_denom = mw_sum.detach().float().reshape(()).clamp(min=1e-6)
        has_active_mw = mw_sum.detach().float().reshape(()) > 1e-12
        g_mw_tan = torch.where(
            has_active_mw,
            (g_mw_hat - (g_mw_hat * mw_f).sum()) / s_denom,
            g_mw_hat,
        )
        mw_stepped = (eng.head.mix_weights.data.float() - self.scalar_lr * g_mw_tan).clamp(min=0.02)
        mw_proj = mw_stepped / mw_stepped.sum().clamp(min=1e-12)
        mw_fallback = (eng.head.mix_weights.data.float() - self.scalar_lr * g_mw_tan).clamp(min=0.0)
        mw_fb_sum = mw_fallback.sum()
        mw_fallback = torch.where(mw_fb_sum > 1e-12, mw_fallback / mw_fb_sum.clamp(min=1e-12), mw_fallback)
        eng.head.mix_weights.data.copy_(
            torch.where(has_active_mw, mw_proj, mw_fallback).to(eng.head.mix_weights.dtype)
        )

        # Accumulate `SphericalCapSimplexHead` anchor gradients (`1` coalesced `step_tangent_` call per anchor bank!)
        inv_npred = 1.0 / float(n_pred)
        g_wf = (ds_scaled.T @ hf_eff_pred_2d) * (mw[0] * inv_npred)
        g_ww_tot = (ds_wb.T @ hw_eff_pred_2d) * (mw[1] * inv_npred)
        g_wb_tot = (ds_wb.T @ bc_eff_pred_2d) * (mw[2] * inv_npred)
        self.pole_updaters[id(eng.head.out_form_anchors)].step_tangent_(g_wf, lr=self.pole_lr)

        # Top-down `Tri-Compass` goal discrepancies `(ghf, ghw, gbus)` with Biorthogonal Conflict-Free Tangent Merge!
        ghf_cap_eff = torch.zeros_like(hf_eff)
        ghw_cap_eff = torch.zeros_like(hw_eff)
        gbus_eff = torch.zeros_like(bc_eff)
        ghf_cap_eff[:, :-1, :] = (ds_scaled @ wf).reshape(bsz, seq_len - 1, cfg.d_form) * mw[0]
        ghf_cap = eng.head.backward_form_state(ghf_cap_eff, hf_eff, hf_inv_r)
        ghw_cap_eff[:, :-1, :] = (ds_wb @ ww).reshape(bsz, seq_len - 1, cfg.d_world) * mw[1]
        ghw_cap = eng.head.backward_world_state(ghw_cap_eff, hw_dejam_cache)
        gbus_eff[:, :-1, :] = (ds_wb @ wb).reshape(bsz, seq_len - 1, cfg.d_bus) * mw[2]

        ghw_aux = torch.zeros_like(hw_cur)
        ghw_cone_eff = torch.zeros_like(hw_eff)

        # `Ghost-Jump` lookahead (`t -> t+2`) + `Juiz` Critic calibration
        loss_gj_t = dev_zero = torch.zeros((), dtype=torch.float32, device=dev)
        loss_judge_t = dev_zero
        if seq_len > 2:
            cos_gj = (hw_cur[:, :-2, :] * hw0[:, 2:, :]).sum(dim=-1)
            loss_gj_t = (1.0 - cos_gj).mean()
            ghw_aux[:, :-2, :] = ghw_aux[:, :-2, :] - 0.20 * hw0[:, 2:, :]

            target_v = (1.0 - 2.0 * surprise[:, 1:]).clamp(-1.0, 1.0)
            err_v = v_pred[:, :-1] - target_v
            loss_judge_t = (err_v * err_v).mean()
            vp_u = project_rows_to_unit_sphere(eng.head.value_pole)
            g_vp = (err_v.reshape(-1, 1) * hw_pred_2d).mean(dim=0, keepdim=True) * 2.0
            self.pole_updaters[id(eng.head.value_pole)].step_tangent_(g_vp, lr=self.pole_lr)
            ghw_aux[:, :-1, :] = ghw_aux[:, :-1, :] + 0.15 * 2.0 * err_v.unsqueeze(-1) * vp_u.unsqueeze(0)

        # Optional Cross-Lingual `S_world` Alignment (`paired_translation_ids`)
        loss_align_t = dev_zero
        if paired_translation_ids is not None:
            out_b = eng.forward_sequence(paired_translation_ids.long().to(dev), adaptive_depth=True)
            pool_a = project_rows_to_unit_sphere(hw_cur.mean(dim=1))
            pool_b = project_rows_to_unit_sphere(out_b["h_world"].mean(dim=1))
            loss_align_t = (1.0 - (pool_a * pool_b).sum(dim=-1)).mean()
            ghw_aux = ghw_aux - (0.50 / float(seq_len)) * pool_b.unsqueeze(1)

        # Optional Physical Vacuum `0x00` Margin Contraction (`out_of_cone_mask`) -> drives `h_world`, `gbus`, & anchors!
        loss_vac_t = dev_zero
        eff_vk = eng.head.eff_vac_kappa()
        state_gain_w = (0.45 * temp_t * mw[1].clamp(min=0.15)).clamp(1.2, 4.5)
        state_gain_b = (0.45 * temp_t * mw[2].clamp(min=0.15)).clamp(1.2, 4.5)
        if clean_ooc is not None and eff_vk > 0.0:
            vac_target = eng.head.eff_vac_train_target(0.05)
            excess = (max_w_cos - vac_target).clamp(min=0.0) * clean_ooc
            denom_vac = clean_ooc.sum().clamp(min=1.0)
            loss_vac_t = (excess * excess).sum() / denom_vac
            vac_pole_grad = (0.50 * 2.0 * excess) / denom_vac
            vac_state_w = (0.50 * 2.0 * state_gain_w * excess) if inc_weight > 0.0 else vac_pole_grad
            vac_state_b = (0.50 * 2.0 * state_gain_b * excess) if inc_weight > 0.0 else vac_pole_grad
            w_sens = vac_support["w_sens"]
            b_sens = vac_support["b_sens"]
            best_w_idx = vac_support["best_w_idx"]
            best_b_idx = vac_support["best_b_idx"]
            wb_sup = vac_support["wb"]
            assert w_sens is not None and b_sens is not None and best_w_idx is not None and best_b_idx is not None
            ghw_cone_eff = ghw_cone_eff + (vac_state_w * w_sens).unsqueeze(-1) * ww[best_w_idx]
            if wb_sup is not None:
                bus_u_vac = project_rows_to_unit_sphere(bc_eff)
                wb_best = wb_sup[best_b_idx]
                wb_tan_vac = wb_best - (wb_best * bus_u_vac).sum(dim=-1, keepdim=True) * bus_u_vac
                gbus_eff = gbus_eff + (2.0 * vac_state_b * b_sens).unsqueeze(-1) * wb_tan_vac
            g_ww_tot.index_add_(
                0,
                best_w_idx.reshape(-1),
                (vac_pole_grad * w_sens).reshape(-1, 1) * hw_eff.reshape(-1, cfg.d_world),
            )
            if wb_sup is not None:
                g_wb_tot.index_add_(
                    0,
                    best_b_idx.reshape(-1),
                    (vac_pole_grad * b_sens).reshape(-1, 1) * bc_eff.reshape(-1, cfg.d_bus),
                )

        # Optional Bidirectional In-Cone World+Bus Support (`in_cone_support_weight`) -> lifts `<h_world, ww[y_t]>` &
        # `<cur_bus, wb[y_t]>` above `eff_vac_kappa` on supervised non-vacuum non-OOC tokens!
        loss_in_cone_t = dev_zero
        if inc_weight > 0.0 and eff_vk > 0.0 and seq_len > 1:
            cos_w_tgt = torch.nan_to_num(
                cos_w_p.gather(1, next_ids.reshape(-1, 1)).reshape(bsz, seq_len - 1),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
            cos_b_tgt = torch.nan_to_num(
                cos_b_p.gather(1, next_ids.reshape(-1, 1)).reshape(bsz, seq_len - 1),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
            m_inc = (next_ids != 0).to(dtype=cos_w_tgt.dtype)
            if clean_tmask is not None:
                m_inc = m_inc * clean_tmask.to(dtype=cos_w_tgt.dtype).clamp(min=0.0, max=2.0)
            if clean_ooc is not None:
                m_inc = m_inc * (clean_ooc[:, : seq_len - 1] <= 0.0).to(dtype=cos_w_tgt.dtype)
            dim_sc_w = math.sqrt(64.0 / float(max(64, int(cfg.d_world))))
            _, sat_w_eff = _world_gate_spherical_thresholds(
                cfg.d_world,
                cfg.vocab_size,
                float(getattr(cfg, "vac_world_gate_kappa", 0.05)),
                float(getattr(cfg, "vac_world_gate_sat_kappa", 0.35)),
            )
            inc_w_tgt = min(0.55, max(sat_w_eff + 0.02, float(eff_vk) * dim_sc_w + 0.08))
            def_w = (inc_w_tgt - cos_w_tgt).clamp(min=0.0) * m_inc
            def_b = (min(0.60, float(eff_vk) + 0.14) - cos_b_tgt).clamp(min=0.0) * m_inc
            denom_inc = m_inc.sum().clamp(min=1.0)
            loss_in_cone_t = (0.5 * (def_w * def_w + def_b * def_b)).sum() / denom_inc
            inc_w_state = -(inc_weight * state_gain_w * def_w)
            inc_b_state = -(inc_weight * state_gain_b * def_b)
            inc_w_pole = -(2.0 * inc_weight * state_gain_w * def_w) / denom_inc
            inc_b_pole = -(2.0 * inc_weight * state_gain_b * def_b) / denom_inc
            ghw_cone_eff[:, :-1, :] = ghw_cone_eff[:, :-1, :] + inc_w_state.unsqueeze(-1) * ww[next_ids]
            gbus_eff[:, :-1, :] = gbus_eff[:, :-1, :] + inc_b_state.unsqueeze(-1) * wb[next_ids]
            g_ww_tot.index_add_(0, next_ids.reshape(-1), inc_w_pole.reshape(-1, 1) * hw_eff_pred_2d)
            g_wb_tot.index_add_(0, next_ids.reshape(-1), inc_b_pole.reshape(-1, 1) * bc_eff_pred_2d)

        ghw_cone = eng.head.backward_world_state(ghw_cone_eff, hw_dejam_cache)
        gbus = eng.head.backward_bus_state(gbus_eff, bc_eff, bc_inv_r)

        # Single coalesced Riemannian Muon update per step (`0` Newton-Schulz multi-step amplification!)
        self.pole_updaters[id(eng.head.out_world_anchors)].step_tangent_(g_ww_tot, lr=self.pole_lr)
        self.pole_updaters[id(eng.head.out_bus_anchors)].step_tangent_(g_wb_tot, lr=self.pole_lr)

        # `Ghost-Jump` Anti-Loop repulsive scar regularizer (`@torch.no_grad()` analytic gradient)
        loss_antiloop_t = dev_zero
        ghw_al = torch.zeros_like(hw_cur)
        al_weight = float(getattr(cfg, "antiloop_weight", 0.0))
        if al_weight > 0.0 and seq_len > 5:
            al_lags = (4, 8, 12, 16)
            hw_al_in = hw_cur[:, :-1, :]
            n_al_len = next_ids.shape[1]
            active_lags = [lg for lg in al_lags if n_al_len > lg]
            if active_lags:
                kap_loop = 0.90
                w_loop = 1.0 - kap_loop
                w2_loop = w_loop * w_loop
                inv_nl = 1.0 / float(len(active_lags))
                loss_antiloop_t = compute_ghost_jump_antiloop_loss(
                    hw_al_in, next_ids, target_loss_mask=clean_tmask, lags=active_lags, kappa_loop=kap_loop
                )
                for lg in active_lags:
                    hw_lag = hw_al_in[:, :-lg, :].detach()
                    sim = (hw_al_in[:, lg:, :] * hw_lag).sum(dim=-1)
                    diff_tok = (next_ids[:, lg:] != next_ids[:, :-lg]).float()
                    if clean_tmask is not None:
                        diff_tok = diff_tok * clean_tmask[:, lg:].to(dtype=diff_tok.dtype, device=dev)
                    denom_al = diff_tok.sum().clamp(min=1.0)
                    dc_al = (sim - kap_loop).clamp(min=0.0)
                    den_al = w2_loop + dc_al * dc_al
                    d_rep_d_sim = (2.0 * dc_al * w2_loop) / (den_al * den_al).clamp(min=1e-24)
                    d_rep_d_sim = d_rep_d_sim * (sim > kap_loop).float()
                    g_sim = (al_weight * inv_nl) * (d_rep_d_sim * diff_tok / denom_al)
                    ghw_al[:, lg:-1, :] = ghw_al[:, lg:-1, :] + g_sim.unsqueeze(-1) * hw_lag

        # Optional Biorthogonal Concept Coalescence `P1` (`p1_meta`: pull cross-lingual concepts, separate registers!)
        p1_stats: Mapping[str, float] = {
            "p1_loss": 0.0,
            "world_pos_cos": 1.0,
            "world_neg_mean_cos": 0.0,
            "world_neg_max_cos": 0.0,
        }
        ghw_p1_scaled = torch.zeros_like(hw_cur)
        ghf_p1_scaled = torch.zeros_like(hf_cur)
        if p1_meta is not None:
            from scar_field.contrastive_biorth_p1 import compute_biorthogonal_contrastive_p1_discrepancies

            ghw_p1, ghf_p1, p1_stats = compute_biorthogonal_contrastive_p1_discrepancies(
                hw_cur, hf_cur, p1_meta, async_mode=use_async
            )
            ghw_p1_scaled = 0.45 * ghw_p1
            ghf_p1_scaled = 0.45 * ghf_p1

        # Biorthogonal conflict-free tangent merge across multi-objective discrepancies (`macro_scout_fleet.py`)!
        from scar_field.macro_scout_fleet import biorthogonal_conflict_free_tangent_merge

        hw_2d = hw_cur.reshape(-1, cfg.d_world)
        hf_2d = hf_cur.reshape(-1, cfg.d_form)
        ghw_branches = [
            ghw_cap.reshape(-1, cfg.d_world),
            ghw_aux.reshape(-1, cfg.d_world),
        ]
        if clean_ooc is not None or inc_weight > 0.0:
            ghw_branches.append(ghw_cone.reshape(-1, cfg.d_world))
        ghw_branches.append(ghw_al.reshape(-1, cfg.d_world))
        ghw_branches.append(ghw_p1_scaled.reshape(-1, cfg.d_world))
        ghw_merged_2d, _, _ = biorthogonal_conflict_free_tangent_merge(
            ghw_branches,
            w0_sphere_2d=hw_2d,
            return_host_stats=False,
        )
        ghf_merged_2d, _, _ = biorthogonal_conflict_free_tangent_merge(
            [ghf_cap.reshape(-1, cfg.d_form), ghf_p1_scaled.reshape(-1, cfg.d_form)],
            w0_sphere_2d=hf_2d,
            return_host_stats=False,
        )
        ghw = ghw_merged_2d.reshape_as(hw_cur)
        ghf = ghf_merged_2d.reshape_as(hf_cur)
        ghf = ghf - (ghf * hf_cur).sum(dim=-1, keepdim=True) * hf_cur
        ghw = ghw - (ghw * hw_cur).sum(dim=-1, keepdim=True) * hw_cur

        # ------------------------------------------------------------------
        # C. Exact Zero-Cache Symplectic Top-Down Reversal (`MoS -> Cycle M-1 -> 0`)
        # ------------------------------------------------------------------
        surp_tok_flat = torch.cat((torch.ones(bsz, 1, device=dev), surp_w), dim=1).reshape(-1)
        hf_top, hw_top = hf_cur, hw_cur
        mos_cred: Optional[Dict[str, Any]] = None
        if eng.mos_domain_bank is not None and eng.mos_domain_bank.enabled:
            mos_cred = eng.mos_domain_bank.invert_and_local_credit(hf_top, hw_top, cur_bus, ghf, ghw)
            hf_top = mos_cred["hf_in"]
            hw_top = mos_cred["hw_in"]
            ghf = mos_cred["ghf_in"]
            ghw = mos_cred["ghw_in"]
            gbus = gbus + mos_cred["grad_bus"]
            eng.mos_domain_bank.step_no_grad_(
                mos_cred, e8_lr=self.e8_lr, pole_lr=self.pole_lr, scalar_lr=self.scalar_lr
            )
        for flow_mod, mix_mod, eb_mod, b_ctx, prop_m, f_mask, legacy_pair, hop_idx, prev_bus_m, raw_bus_m in reversed(
            bus_hops[freeze_cut:]
        ):
            m_cred: Optional[Dict[str, Any]] = None
            if mix_mod is not None:
                if isinstance(mix_mod, ReversibleBlockCayleyHarmonicMixer):
                    # Invert BEFORE updating weights so top-down state reconstruction `(hf_flow_out, hw_flow_out)` is exact `< 1e-6`!
                    m_cred = mix_mod.invert_and_local_credit(hf_top, hw_top, ghf, ghw, b_ctx)
                    hf_flow_out, hw_flow_out = m_cred["hf_in"], m_cred["hw_in"]
                    ghf = m_cred["ghf_in"]
                    ghw = m_cred["ghw_in"]
                    gbus = gbus + m_cred["grad_bus"]
                else:
                    assert legacy_pair is not None
                    hf_flow_out, hw_flow_out = legacy_pair
                    z_r = torch.cat((hf_flow_out, hw_flow_out, b_ctx), dim=-1)
                    if mix_mod.padded_in > z_r.shape[-1]:
                        z_r = torch.cat(
                            (z_r, torch.zeros(bsz, seq_len, mix_mod.padded_in - z_r.shape[-1], device=dev)), dim=-1
                        )
                    z_u = project_rows_to_unit_sphere(z_r)
                    ug = mix_mod.up_gate_e8(z_u)
                    u_m, g_m = ug[..., : mix_mod.d_hidden], ug[..., mix_mod.d_hidden :]
                    kap_m = mix_mod.cap_kappa.detach().clamp(-0.25, 0.85)
                    gc_m = g_m * torch.rsqrt(1.0 + g_m * g_m)
                    gate_m = c1_spherical_cap_resonance(gc_m, kap_m)
                    m_b = u_m * gate_m
                    m_b = m_b * torch.rsqrt(1.0 + (m_b * m_b).mean(dim=-1, keepdim=True))

                    df_dw_m = mix_mod.down_e8(m_b)
                    n_mtok = float(max(1, bsz * seq_len))
                    g_gf_t = (ghf * df_dw_m[..., : cfg.d_form]).sum() / n_mtok
                    g_gw_t = (ghw * df_dw_m[..., cfg.d_form : cfg.d_form + cfg.d_world]).sum() / n_mtok

                    dy_down = torch.zeros(bsz, seq_len, mix_mod.padded_out, device=dev)
                    dy_down[..., : cfg.d_form] = mix_mod.gain_form.detach().clamp(0.02, 1.5) * ghf
                    dy_down[..., cfg.d_form : cfg.d_form + cfg.d_world] = (
                        mix_mod.gain_world.detach().clamp(0.02, 1.5) * ghw
                    )
                    gm = mix_mod.down_e8.accumulate_analytic_bwd(
                        dy_down.reshape(-1, mix_mod.padded_out),
                        m_b.reshape(-1, mix_mod.down_e8.in_features),
                        torch.empty(0, device=dev),
                        None,
                        None,
                    ).reshape_as(u_m)
                    self.e8_updaters[id(mix_mod.down_e8)].step_local_(
                        m_b, dy_down, lr=self.e8_lr, surprise_weights=surp_tok_flat, heal_every=self.heal_every
                    )
                    dc_m = (gc_m - kap_m).clamp(min=0.0)
                    w_m = (1.0 - kap_m).clamp(min=0.08)
                    w2_m = w_m * w_m
                    dgd_m = (2.0 * dc_m * w2_m) / ((w2_m + dc_m * dc_m).square() + 1e-12) * torch.pow(
                        1.0 + g_m * g_m, -1.5
                    )
                    dc1_dkap_m = 2.0 * dc_m * w_m * (dc_m - w_m) / ((w2_m + dc_m * dc_m).square() + 1e-12)
                    g_cap_m = (gm * u_m * dc1_dkap_m).mean(dim=(0, 1))
                    mix_mod.gain_form.copy_((mix_mod.gain_form - self.scalar_lr * g_gf_t).clamp(0.02, 1.5))
                    mix_mod.gain_world.copy_((mix_mod.gain_world - self.scalar_lr * g_gw_t).clamp(0.02, 1.5))
                    mix_mod.cap_kappa.data.add_(g_cap_m.to(mix_mod.cap_kappa.dtype), alpha=-self.scalar_lr).clamp_(
                        -0.25, 0.85
                    )
                    dy_up = torch.cat((gm * gate_m, gm * u_m * dgd_m), dim=-1)
                    self.e8_updaters[id(mix_mod.up_gate_e8)].step_local_(
                        z_u, dy_up, lr=self.e8_lr, surprise_weights=surp_tok_flat, heal_every=self.heal_every
                    )
            else:
                hf_flow_out, hw_flow_out = hf_top, hw_top

            f_cred = flow_mod.invert_and_local_credit(
                hf_flow_out,
                hw_flow_out,
                ghf,
                ghw,
                b_ctx,
                num_steps=cfg.s2_steps,
                step_mask=f_mask,
            )

            # Apply weight updates AFTER exact cycle inversion!
            if m_cred is not None and isinstance(mix_mod, ReversibleBlockCayleyHarmonicMixer):
                self.e8_updaters[id(mix_mod.gen_f_e8)].step_local_(
                    m_cred["pair_f"][0],
                    m_cred["pair_f"][1],
                    lr=self.e8_lr,
                    surprise_weights=surp_tok_flat,
                    heal_every=self.heal_every,
                )
                self.e8_updaters[id(mix_mod.gen_w_e8)].step_local_(
                    m_cred["pair_w"][0],
                    m_cred["pair_w"][1],
                    lr=self.e8_lr,
                    surprise_weights=surp_tok_flat,
                    heal_every=self.heal_every,
                )
                mix_mod.cap_kappa_f.data.add_(
                    m_cred["g_kap_f"].to(mix_mod.cap_kappa_f.dtype), alpha=-self.scalar_lr
                ).clamp_(-0.25, 0.80)
                mix_mod.cap_kappa_w.data.add_(
                    m_cred["g_kap_w"].to(mix_mod.cap_kappa_w.dtype), alpha=-self.scalar_lr
                ).clamp_(-0.25, 0.80)
            self._apply_flow_updates_(
                flow_mod,
                f_cred,
                surp_tok_flat,
                ghf_out=ghf,
                ghw_out=ghw,
                num_steps=cfg.s2_steps,
                step_mask=f_mask,
            )

            hf_top, hw_top = f_cred["hf_in"], f_cred["hw_in"]
            ghf = f_cred["ghf_in"]
            ghw = f_cred["ghw_in"]
            gbus_here = gbus + f_cred["grad_bus"]

            if eb_mod is not None and prop_m is not None:
                hf_b_in = apply_relativistic_proper_time_phase(hf_top, -prop_m, eb_mod.inv_freq)
                hw_b_in = hw_top
                if (
                    hop_idx is not None
                    and prev_bus_m is not None
                    and raw_bus_m is not None
                    and eng.extra_bus_hop_gates is not None
                    and hop_idx < eng.extra_bus_hop_gates.numel()
                ):
                    g_hop_t = eng.extra_bus_hop_gates.data[hop_idx].clamp(-0.5, 1.5)
                    w_prev_t = (1.0 - g_hop_t.abs()).clamp(min=0.0)
                    sgn_g_t = torch.where(g_hop_t >= 0.0, 1.0, -1.0)
                    d_mix = torch.where(g_hop_t.abs() <= 1.0, raw_bus_m - sgn_g_t * prev_bus_m, raw_bus_m)
                    n_btok = float(max(1, gbus_here.numel() // max(1, gbus_here.shape[-1])))
                    grad_hop_t = (gbus_here * d_mix).sum() / n_btok
                    eng.extra_bus_hop_gates.data[hop_idx].copy_((g_hop_t - self.scalar_lr * grad_hop_t).clamp(-0.5, 1.5))
                    b_ctx_eb = raw_bus_m
                    gbus_to_eb = g_hop_t * gbus_here
                    gbus = w_prev_t * gbus_here
                else:
                    b_ctx_eb = b_ctx
                    gbus_to_eb = gbus_here
                    gbus = torch.zeros_like(cur_bus)
                ghf_b, ghw_b = self._credit_bus_joint_o1_(
                    eb_mod, hf_b_in, hw_b_in, surprise, b_ctx_eb, gbus_to_eb, v_shock_hint=v_sym, byte_ids=ids
                )
                ghf = apply_relativistic_proper_time_phase(ghf, -prop_m, eb_mod.inv_freq) + ghf_b
                ghw = ghw + ghw_b
                hf_top, hw_top = hf_b_in, hw_b_in
            else:
                gbus = gbus_here

        # ------------------------------------------------------------------
        # D. Central `O(1)` Bus Credit + Perceptual Symplectic Reversal + FrontEnd Poles
        # ------------------------------------------------------------------
        r_poles = project_rows_to_unit_sphere(eng.frontend.reflex_cap_poles)
        r_temp_t = eng.frontend.reflex_temp.detach().clamp(2.0, 24.0)
        r_scores = r_temp_t * torch.matmul(hf_raw[:, :-1, :], r_poles.T)
        loss_reflex_t = tsallis15_fenchel_young_loss(r_scores, next_ids).mean()
        if freeze_cut == 0:
            ghf_bus0, ghw_bus0 = self._credit_bus_joint_o1_(
                eng.bus, hf0, hw0, surprise, bus_ctx, gbus, v_shock_hint=v_sym, byte_ids=ids
            )
            ghf0 = apply_relativistic_proper_time_phase(ghf, -prop_t, eng.bus.inv_freq) + ghf_bus0
            ghw0 = ghw + ghw_bus0

            p_cred = eng.flow_percept.invert_and_local_credit(
                hf0, hw0, ghf0, ghw0, hf_raw, num_steps=2, step_mask=p_mask
            )
            self._apply_flow_updates_(
                eng.flow_percept,
                p_cred,
                surp_tok_flat,
                ghf_out=ghf0,
                ghw_out=ghw0,
                num_steps=2,
                step_mask=p_mask,
            )
            ghf_raw = p_cred["ghf_in"] + p_cred["grad_bus"]
            ghw_raw = p_cred["ghw_in"]

            # Local `reflex_cap_poles` + `reflex_temp` Tsallis-1.5 update (`ByteShockFrontEnd` surprise sensor!)
            p_ref, _ = tsallis15_spherical_cap_probs(r_scores)
            dr_mat = p_ref - y_oh
            g_rtemp_t = (dr_mat * (r_scores / r_temp_t.clamp(min=1e-6))).sum() / float(n_pred)
            eng.frontend.reflex_temp.copy_((eng.frontend.reflex_temp - 0.30 * self.scalar_lr * g_rtemp_t).clamp(2.0, 24.0))
            dr_flat = dr_mat.reshape(n_pred, cfg.vocab_size)
            g_rpoles = (dr_flat.T @ hf_raw[:, :-1, :].reshape(n_pred, cfg.d_form)) * (r_temp_t / float(n_pred))
            self.pole_updaters[id(eng.frontend.reflex_cap_poles)].step_tangent_(g_rpoles, lr=self.pole_lr)

            # Accumulate `byte_form_poles`, `byte_world_poles`, and `ngram_weights` updates (`lag 0` + causal `wave_lags`)
            gf_poles = torch.zeros_like(eng.frontend.byte_form_poles, dtype=torch.float32)
            gw_poles = torch.zeros_like(eng.frontend.byte_world_poles, dtype=torch.float32)
            flat_ids = ids.reshape(-1)
            n_all = float(flat_ids.numel())
            gf_poles.index_add_(0, flat_ids, ghf_raw.reshape(-1, cfg.d_form) / n_all)
            gw_poles.index_add_(0, flat_ids, ghw_raw.reshape(-1, cfg.d_world) / n_all)
            nw = eng.frontend.ngram_weights.detach().float()
            for idx_l, lag in enumerate(eng.frontend.wave_lags):
                if seq_len > lag and (idx_l + 1) < nw.numel():
                    w_l = nw[idx_l + 1]
                    lag_ids = ids[:, :-lag].reshape(-1)
                    gf_poles.index_add_(0, lag_ids, (w_l / n_all) * ghf_raw[:, lag:, :].reshape(-1, cfg.d_form))
                    gw_poles.index_add_(0, lag_ids, (w_l / n_all) * ghw_raw[:, lag:, :].reshape(-1, cfg.d_world))

            f_poles_u = project_rows_to_unit_sphere(eng.frontend.byte_form_poles)
            w_poles_u = project_rows_to_unit_sphere(eng.frontend.byte_world_poles)
            hf_acc_raw = multiscale_wave_superpose_fast(
                ids, f_poles_u, nw, eng.frontend.wave_lags, wrap_dim=eng.frontend.repeat_wrap_form_dim
            )
            hw_acc_raw = multiscale_wave_superpose_fast(
                ids, w_poles_u, nw, eng.frontend.wave_lags, wrap_dim=eng.frontend.repeat_wrap_world_dim
            )
            hf_acc_u = project_rows_to_unit_sphere(hf_acc_raw)
            hw_acc_u = project_rows_to_unit_sphere(hw_acc_raw)
            hf_acc_nrm = torch.linalg.vector_norm(hf_acc_raw, ord=2, dim=-1, keepdim=True).clamp(min=1e-8)
            hw_acc_nrm = torch.linalg.vector_norm(hw_acc_raw, ord=2, dim=-1, keepdim=True).clamp(min=1e-8)
            ghf_acc = (ghf_raw - (ghf_raw * hf_acc_u).sum(dim=-1, keepdim=True) * hf_acc_u) / hf_acc_nrm
            ghw_acc = (ghw_raw - (ghw_raw * hw_acc_u).sum(dim=-1, keepdim=True) * hw_acc_u) / hw_acc_nrm
            g_nw = torch.zeros_like(nw)
            g_nw[0] = (ghf_acc * f_poles_u[ids]).sum() + (ghw_acc * w_poles_u[ids]).sum()
            is_def3 = tuple(eng.frontend.wave_lags) == (1, 2, 3)
            wf_d = eng.frontend.repeat_wrap_form_dim
            ww_d = eng.frontend.repeat_wrap_world_dim
            for idx_l, lag in enumerate(eng.frontend.wave_lags, start=1):
                if seq_len > lag and idx_l < nw.numel():
                    shift_ch = (idx_l * 2) if is_def3 else (lag * 2)
                    pf_r = (
                        torch.roll(f_poles_u.view(f_poles_u.shape[0], -1, wf_d), shifts=shift_ch, dims=-1).reshape_as(
                            f_poles_u
                        )
                        if (wf_d > 0 and wf_d < f_poles_u.shape[-1] and (f_poles_u.shape[-1] % wf_d == 0))
                        else torch.roll(f_poles_u, shifts=shift_ch, dims=-1)
                    )
                    pw_r = (
                        torch.roll(w_poles_u.view(w_poles_u.shape[0], -1, ww_d), shifts=shift_ch, dims=-1).reshape_as(
                            w_poles_u
                        )
                        if (ww_d > 0 and ww_d < w_poles_u.shape[-1] and (w_poles_u.shape[-1] % ww_d == 0))
                        else torch.roll(w_poles_u, shifts=shift_ch, dims=-1)
                    )
                    g_nw[idx_l] = (ghf_acc[:, lag:, :] * pf_r[ids[:, :-lag]]).sum() + (
                        ghw_acc[:, lag:, :] * pw_r[ids[:, :-lag]]
                    ).sum()
            eng.frontend.ngram_weights.data.add_((g_nw / n_all).to(eng.frontend.ngram_weights.dtype), alpha=-self.scalar_lr)
            eng.frontend.ngram_weights.data.clamp_(0.0, 2.5)
            eng.frontend.ngram_weights.data[0].clamp_(min=0.25)

            self.pole_updaters[id(eng.frontend.byte_form_poles)].step_tangent_(gf_poles, lr=self.pole_lr)
            self.pole_updaters[id(eng.frontend.byte_world_poles)].step_tangent_(gw_poles, lr=self.pole_lr)

        self.step_count += 1
        base_metrics_t = torch.stack(
            (loss_cap_t, loss_reflex_t, loss_gj_t, loss_judge_t, loss_align_t, loss_vac_t, loss_antiloop_t, loss_in_cone_t)
        )
        lazy_metrics = _LazyDeviceTrainerMetrics(
            base_metrics_t,
            p1_stats,
            antiloop_weight=float(getattr(cfg, "antiloop_weight", 0.0)),
            in_cone_support_weight=inc_weight,
        )
        self._last_metrics_lazy = lazy_metrics
        if collect_tel and tel is not None:
            tel.record_step_(
                step_idx=step_idx_rec,
                trainer=self,
                lazy_metrics=lazy_metrics,
                step_tensors={
                    "sc_pred": sc_pred,
                    "next_ids": next_ids,
                    "target_loss_mask": clean_tmask,
                    "probs_cap": probs_cap,
                    "per_tok_cap": per_tok_cap,
                    "surprise": surprise,
                    "eff_surp": eff_surp,
                    "ds": ds,
                    "hf_cur": hf_cur,
                    "hw_cur": hw_cur,
                    "cur_bus": cur_bus,
                    "st_bus0": st_bus0,
                    "uscar_res": uscar_res_agg,
                    "v_pred": v_pred,
                    "max_w_cos": max_w_cos,
                    "cos_w_max": vac_support.get("cos_w_max") if isinstance(vac_support, dict) else None,
                    "cos_b_max": vac_support.get("cos_b_max") if isinstance(vac_support, dict) else None,
                    "point_flow_loss": self._last_pf_metrics_t[0] if self._last_pf_metrics_t is not None else None,
                    "point_flow_vel_cos": self._last_pf_metrics_t[1] if self._last_pf_metrics_t is not None else None,
                },
                scout_fleet=self._scout_fleet_ref,
            )
        return lazy_metrics if use_async else lazy_metrics.flush_host()

    @torch.no_grad()
    def calibrate_golden_slice_nullspace_(
        self,
        parallel_byte_ids_3d: torch.Tensor,
        k_lang: int = 12,
    ) -> torch.Tensor:
        """Calibrates `ProcrustesLanguageNullspace` (`P_perp_lang`) from `[C, L, T]` parallel bytes & attaches to all buses."""
        assert not torch.is_grad_enabled()
        from scar_cache.golden_slice_v4 import ProcrustesLanguageNullspace

        eng = self.engine
        dev = eng.bus.inv_freq.device
        c_cnt, l_cnt, seq_len = parallel_byte_ids_3d.shape
        ids_flat = parallel_byte_ids_3d.reshape(c_cnt * l_cnt, seq_len).long().to(dev).clamp(0, eng.cfg.vocab_size - 1)
        out = eng.forward_sequence(ids_flat, adaptive_depth=False)
        hw = out["h_world"].float()  # [C*L, T, d_world]
        valid = ((ids_flat != 0) & (ids_flat != 32)).float().unsqueeze(-1)
        pooled = (hw * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        states_3d = project_rows_to_unit_sphere(pooled).reshape(c_cnt, l_cnt, eng.cfg.d_world)

        bank = ProcrustesLanguageNullspace(hidden_dim=eng.cfg.d_world, k_lang=k_lang, device=dev)
        bank.calibrate_from_parallel_states(states_3d, k_lang=k_lang)
        eng.bus.attach_golden_slice_bank(bank)
        if eng.extra_buses is not None:
            for eb in eng.extra_buses:
                eb.attach_golden_slice_bank(bank)
        return eng.bus.golden_u_lang

    @torch.no_grad()
    def calibrate_behrens_scharf_from_batch_(
        self,
        byte_ids: torch.Tensor,
        out_of_cone_mask: Optional[torch.Tensor] = None,
        target_loss_mask: Optional[torch.Tensor] = None,
        subspace_rank: int = 4,
    ) -> int:
        """Calibrates Behrens-Scharf `BiorthogonalObliqueProjector` separating OOC/background jammers from target keys."""
        assert not torch.is_grad_enabled()
        eng = self.engine
        dev = eng.bus.inv_freq.device
        ids = byte_ids.long().to(dev).clamp(0, eng.cfg.vocab_size - 1)
        bsz, seq_len = ids.shape
        if bsz == 0 or seq_len < 2:
            return 0
        hf_raw, hw_raw, surprise = eng.frontend(ids, return_reflex_loss=False)  # type: ignore[misc]
        hf0, hw0 = eng.flow_percept(hf_raw, hw_raw, hf_raw, num_steps=2)
        v_sym = project_rows_to_unit_sphere(eng.head.out_bus_anchors)[ids]

        # Build signal vs jammer selection masks using static top-k (0 host syncs)
        s_flat = surprise.reshape(-1)
        n_tot = int(s_flat.numel())
        n_pick = min(128, max(4, n_tot // 4))
        if target_loss_mask is not None:
            t_m = target_loss_mask.to(device=dev, dtype=torch.float32)
            if t_m.shape[1] == seq_len - 1:
                t_m = torch.cat((torch.zeros(bsz, 1, device=dev), t_m), dim=1)
            sig_score = s_flat + 2.0 * (t_m.reshape(-1) > 0.0).float()
        else:
            sig_score = s_flat
        if out_of_cone_mask is not None:
            ooc_f = out_of_cone_mask.to(device=dev, dtype=torch.float32)
            if ooc_f.ndim == 1:
                ooc_f = ooc_f.unsqueeze(1).expand(bsz, seq_len)
            elif ooc_f.shape[1] == seq_len - 1:
                ooc_f = torch.cat((ooc_f, torch.zeros(bsz, 1, device=dev)), dim=1)
            jam_score = 4.0 * ooc_f.reshape(-1) - s_flat
        else:
            jam_score = -sig_score

        sig_idx = torch.topk(sig_score, k=min(n_pick, n_tot), dim=0).indices
        jam_idx = torch.topk(jam_score, k=min(n_pick, n_tot), dim=0).indices

        bus_mods = [eng.bus] + (list(eng.extra_buses) if eng.extra_buses is not None else [])
        cal_count = 0
        hf_cur, hw_cur = hf0, hw0
        for b_idx, b_mod in enumerate(bus_mods):
            _, k_ctx, _, _ = b_mod._extract_qkv_beta(hf_cur, hw_cur, surprise, v_shock_hint=v_sym)
            k_flat = k_ctx.reshape(n_tot, b_mod.d_key).float()
            sig_rows = k_flat[sig_idx]
            jam_rows = k_flat[jam_idx]
            _, _, vh_sig = _mps_safe_svd(sig_rows, full_matrices=False)
            r_sig = min(max(1, int(subspace_rank)), int(vh_sig.shape[0]), b_mod.d_key)
            sig_basis = vh_sig[:r_sig, :].T.contiguous()
            b_mod.calibrate_behrens_scharf_oblique_(
                interference_calib=jam_rows.T.contiguous(),
                signal_prior_basis=sig_basis,
                subspace_rank=subspace_rank,
            )
            cal_count += 1
            if b_idx == 0 and eng.extra_buses is not None and len(eng.extra_buses) > 0:
                st0 = b_mod.init_state(bsz, dev)
                hf_cur, bus_ctx, _, _ = b_mod.forward_sequence(
                    hf_cur, hw_cur, surprise, state=st0, chunk_size=eng.cfg.wy_chunk_size, v_shock_hint=v_sym, byte_ids=ids
                )
                hf_cur, hw_cur = eng.flow(hf_cur, hw_cur, bus_ctx, num_steps=eng.cfg.s2_steps)
        return cal_count

    @torch.no_grad()
    def sleep_consolidate_and_mint_uscar_(
        self,
        domain_batches: Sequence[Tuple[str, torch.Tensor, Optional[torch.Tensor]]],
        rank: int = 8,
        ridge_lambda: float = 1e-2,
        horizon_kappa: float = 0.55,
        align_mos_and_consolidate_v1: bool = True,
    ) -> Dict[str, Any]:
        """Sleep phase: mints `.uscar` cartridges via closed-form RRR, aligns MoS poles, and consolidates V1 nullspace."""
        assert not torch.is_grad_enabled()
        eng = self.engine
        dev = eng.bus.inv_freq.device
        minted = 0
        for dom_name, bx, mx in domain_batches:
            ids = bx.long().to(dev).clamp(0, eng.cfg.vocab_size - 1)
            bsz, seq_len = ids.shape
            if bsz == 0 or seq_len < 2:
                continue
            out = eng.forward_sequence(ids, adaptive_depth=True)
            hw = out["h_world"].float()  # [B, T, d_world]
            bc = out["bus_ctx"].float()  # [B, T, d_bus]
            n_tot = bsz * seq_len
            hw_flat = hw.reshape(n_tot, eng.cfg.d_world)
            bc_flat = bc.reshape(n_tot, eng.cfg.d_bus)
            if mx is not None:
                m_f = mx.to(device=dev, dtype=torch.float32)
                if m_f.shape[1] == seq_len - 1:
                    m_f = torch.cat((torch.zeros(bsz, 1, device=dev), m_f), dim=1)
                sel_score = m_f.reshape(-1)
            else:
                sel_score = ((ids != 0) & (ids != 32)).reshape(-1).float()
            n_take = min(256, n_tot)
            top_idx = torch.topk(sel_score, k=n_take, dim=0).indices
            q_w = hw_flat[top_idx]
            y_b = bc_flat[top_idx]

            eng.bus.uscar_store.mint_zero_sgd_rrr(
                cartridge_id=f"sleep_{dom_name}",
                doc_id=str(dom_name),
                world_queries=q_w,
                target_bus_deltas=y_b,
                rank=rank,
                ridge_lambda=ridge_lambda,
                horizon_kappa=horizon_kappa,
            )
            minted += 1

            if align_mos_and_consolidate_v1 and eng.mos_domain_bank is not None and str(dom_name) in eng.mos_domain_bank.specialists:
                spec = eng.mos_domain_bank.specialists[str(dom_name)]
                pole_tgt = project_rows_to_unit_sphere(q_w.mean(dim=0, keepdim=True)).squeeze(0)
                pole_cur = project_rows_to_unit_sphere(spec.domain_pole.data.float().unsqueeze(0)).squeeze(0)
                pole_blend = project_rows_to_unit_sphere((0.85 * pole_cur + 0.15 * pole_tgt).unsqueeze(0)).squeeze(0)
                spec.domain_pole.data.copy_(pole_blend.to(spec.domain_pole.dtype))
                for attr_nm in (
                    "u_form_scar",
                    "a_form_scar",
                    "b_form_scar",
                    "u_world_scar",
                    "a_world_scar",
                    "b_world_scar",
                ):
                    p_t = getattr(spec, attr_nm)
                    p_u = project_rows_to_unit_sphere(p_t.data.float())
                    q_t, _ = quantize_ternary_pure(p_u)
                    q_u = project_rows_to_unit_sphere(q_t.float())
                    p_ref = project_rows_to_unit_sphere(0.90 * p_u + 0.10 * q_u)
                    p_t.data.copy_(p_ref.to(p_t.dtype))

        n_cons = self.consolidate_continual_domain_(nullspace_eps=0.05) if align_mos_and_consolidate_v1 else 0
        return {
            "minted_cartridges": minted,
            "total_cartridges": len(eng.bus.uscar_store.cartridges),
            "consolidated_ops": n_cons,
        }

    @torch.no_grad()
    def consolidate_continual_domain_(self, nullspace_eps: float = 0.02) -> int:
        """Consolidates active Block-64 Kalman precision across all `E_8` operators (`0.0%` manual cap freeze!)."""
        cnt = 0
        for upd in self.e8_updaters.values():
            upd.consolidate_domain_precision_(x_domain=None, nullspace_eps=nullspace_eps)
            cnt += 1
        return cnt

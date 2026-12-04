"""Relativistic Proper-Time Phase, Central Kalman-Scar O(1) Workspace & AURA Organs.

Zero-Legacy Memory & Topological Primitives for `ScarField v7.0`:
  1. `apply_relativistic_proper_time_phase`: Replaces integer `RoPE(t)` (`t = 0, 1, 2...`)
     with intrinsic information proper-time `d_phi_t = omega * s_t` acting purely on `S^{D_f-1}`.
  2. `ChannelSelectiveKalmanScarBus`: Single shared `O(1)` associative workspace (`Delta = +0 B`
     for `T -> inf`) with KDA-inspired multi-subspace selective write gates `beta_{t,g}`:
       - Exact `0.0` write on predictable vacuum (`s_t <= theta_shock` -> ZERO passive forgetting!).
       - Parallel Tensor-Core `Chunkwise WY` block-triangular scan (`cos > 0.999999` vs `step_pulse`).
       - Virtual rank-1 `GhostJumpDelta` readout (`0 bytes` of `W_fast` cloning during Scout rollouts!).
  3. Pure `AURA / System One` Organs:
       - Kinematic Spherical `Tri-Compass` (`Delta_local`, `Delta_origin`, `Delta_goal`).
       - `RepulsiveScarRing` (`O(1)` geometric anti-loop field on `S^{D_w-1}`).
       - `UniversalScarCartridgeStore` (`.uscar` poles attached directly to `S^{D_w-1}` from `tau=0`
         with closed-form `Zero-SGD RRR` minting and cryptographic `0x00` GDPR erasure).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from scar_codec.core import BiorthogonalObliqueProjector, _mps_safe_qr, _mps_safe_svd
from scar_field.cayley_geodesic import _halley_spd_inv_direct, c1_spherical_cap_resonance
from scar_field.e8_lattice import (
    E8SphericalLinear,
    _pow2_row_scales_2e,
    _scale_by_pow2_2step,
    _scale_global_2e,
    _scale_rows_2e,
    build_harmonic_unit_frame,
    project_rows_to_unit_sphere,
    solve_safe,
    svd_reduced_safe,
)
from scar_field.metal_kernels import (
    _MSL_FLOAT_DTYPES,
    _MSL_SUPPORTED,
    msl_block_unit_tril_inv,
    msl_unit_rows_2e,
)
import scar_field.triton_kernels as _triton_mod


def _safe_l2_norm(x: torch.Tensor, dim: int = -1, keepdim: bool = False) -> torch.Tensor:
    """Sterbenz-Dekker 2^E power-of-2 scaled L2 norm avoiding x^2 overflow at |x| >= 1e20."""
    if x.numel() == 0:
        return torch.linalg.vector_norm(x.float(), ord=2, dim=dim, keepdim=keepdim)
    if (
        ((x.device.type == "mps" and _MSL_SUPPORTED) or (x.device.type == "cuda" and getattr(_triton_mod, "_TRITON_AVAILABLE", False)))
        and x.dtype in _MSL_FLOAT_DTYPES
        and x.ndim >= 1
        and (dim == -1 or dim == x.ndim - 1)
    ):
        res_u = msl_unit_rows_2e(x, eps=0.0, sanitize_nonfinite=False)
        if res_u is not None:
            _, nrm = res_u
            return nrm if keepdim else nrm.squeeze(-1)
    xf = x.float()
    amax = xf.detach().abs().amax(dim=dim, keepdim=True)
    s1, s2, is_zero = _pow2_row_scales_2e(amax)
    xs = (xf * s1) * s2
    nrm_s = torch.linalg.vector_norm(xs, ord=2, dim=dim, keepdim=True)
    fmax = torch.finfo(torch.float32).max
    step1 = nrm_s / s1
    max_allowed = fmax * s2
    nrm = torch.where(
        is_zero,
        torch.zeros_like(nrm_s),
        torch.where(step1 >= max_allowed, torch.full_like(nrm_s, fmax), step1 / s2),
    )
    if not keepdim:
        nrm = nrm.squeeze(dim)
    return nrm


def _unit_clamp_hi_2e(x: torch.Tensor) -> torch.Tensor:
    """Normalizes rows with `||x||_2 > 1e15` onto `S^{D-1}` in 1 MSL/Triton dispatch (leaves `<= 1e15` rows exact)."""
    if x.numel() == 0:
        return x
    if (
        ((x.device.type == "mps" and _MSL_SUPPORTED) or (x.device.type == "cuda" and getattr(_triton_mod, "_TRITON_AVAILABLE", False)))
        and x.dtype in _MSL_FLOAT_DTYPES
    ):
        res_u = msl_unit_rows_2e(x, eps=1e-8, sanitize_nonfinite=True)
        if res_u is not None:
            u_x, x_norm = res_u
            return torch.where(x_norm > 1e15, u_x, x)
    x_norm = _safe_l2_norm(x.detach(), dim=-1, keepdim=True)
    return torch.where(x_norm > 1e15, project_rows_to_unit_sphere(x), x)

if TYPE_CHECKING:
    from scar_cache.golden_slice_v4 import GoldenSliceScarBank


def build_proper_time_frequencies(
    d_form: int,
    theta_base: float = 1000.0,
    device: torch.device | str = "cpu",
    ref_dim: int = 0,
) -> torch.Tensor:
    if d_form % 2 != 0:
        raise ValueError(f"d_form ({d_form}) must be even for symplectic 2x2 phase rotation")
    half = d_form // 2
    if ref_dim > 0 and ref_dim < d_form and (ref_dim % 2 == 0):
        # Isometric Geodesic Expansion (`Edge -> Core`): keep the first `ref_dim // 2` proper-time
        # frequencies bit-identical to `Edge`, and populate new planes with interleaved multi-scale frequencies!
        half_ref = ref_dim // 2
        idx_ref = torch.arange(0, half_ref, dtype=torch.float32, device=device)
        freq_ref = 1.0 / (theta_base ** (idx_ref / float(max(1, half_ref))))
        n_ext = half - half_ref
        idx_ext = torch.arange(0, n_ext, dtype=torch.float32, device=device) + 0.5
        freq_ext = 1.0 / (theta_base ** (idx_ext / float(max(1, n_ext))))
        return torch.cat((freq_ref, freq_ext), dim=0)
    idx = torch.arange(0, half, dtype=torch.float32, device=device)
    return 1.0 / (theta_base ** (idx / float(max(1, half))))


def compute_proper_time(surprise: torch.Tensor, s_floor: float = 0.02) -> torch.Tensor:
    """Integrates proper information time `phi_t = sum_{j<=t} (s_floor + (1 - s_floor) * s_j)`."""
    ds = s_floor + (1.0 - s_floor) * surprise.clamp(0.0, 1.0)
    return torch.cumsum(ds, dim=-1)


def apply_relativistic_proper_time_phase(
    h_form: torch.Tensor,
    proper_time: torch.Tensor,
    inv_freq: torch.Tensor,
) -> torch.Tensor:
    """Applies symplectic `SO(2)^{D_f/2}` rotation by `proper_time` (`||out||_2 == ||h_form||_2`)."""
    orig_dtype = h_form.dtype
    hf = h_form.float()
    angles = proper_time.float().unsqueeze(-1) * inv_freq.float()  # [..., D_f/2]
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)

    x_even = hf[..., 0::2]
    x_odd = hf[..., 1::2]
    y_even = x_even * cos_a - x_odd * sin_a
    y_odd = x_even * sin_a + x_odd * cos_a
    out = torch.stack((y_even, y_odd), dim=-1).reshape(hf.shape)
    return out.to(orig_dtype)


@dataclass
class VirtualGhostJumpDelta:
    """Virtual rank-1 update `(k, delta_v)` + speculative `t+1` `KalmanBusState` for exact multi-step Ghost-Jump Scouts."""

    keys: torch.Tensor       # [B_scouts, S_steps, d_key]
    delta_vals: torch.Tensor  # [B_scouts, S_steps, G, d_sub]
    next_bus_state: Optional["KalmanBusState"] = None


@dataclass
class KalmanBusState:
    """Strictly constant-size `O(1)` central workspace state (`Delta = +0 B` as `T -> inf`)."""

    w_fast: torch.Tensor         # [B, G, d_sub, d_key]
    k_prev: torch.Tensor         # [B, d_key] (`Prefix_{t-1}` for 1-hop Causal Transition Scars!)
    has_prev_key: torch.Tensor   # [B] bool
    recent_bytes: torch.Tensor   # [B, 4] uint8 (`O(1)` 4-byte causal wave register)
    recent_len: int | torch.Tensor
    ring_keys: torch.Tensor      # [B, R_ring, d_key]
    ring_vals: torch.Tensor      # [B, R_ring, d_val]
    ring_valid: torch.Tensor     # [B, R_ring] bool
    ring_ptr: int | torch.Tensor
    proper_time: torch.Tensor    # [B]
    h_origin: torch.Tensor       # [B, d_world] (`Tri-Compass` prompt anchor!)
    has_origin: torch.Tensor     # [B] bool
    h_prev: torch.Tensor         # [B, d_world] (`Tri-Compass` local velocity!)
    repulsive_ring: torch.Tensor  # [B, R_rep, d_world] (`AURA` negative anti-loop scars!)
    repulsive_ptr: int | torch.Tensor
    biorth_keys: Optional[torch.Tensor] = None      # [B, M_biorth, d_key] (`O(1)` Biorthogonal Dual Shock Bank!)
    biorth_vals: Optional[torch.Tensor] = None      # [B, M_biorth, d_bus]
    biorth_salience: Optional[torch.Tensor] = None  # [B, M_biorth]
    biorth_valid: Optional[torch.Tensor] = None     # [B, M_biorth] bool
    biorth_pend_keys: Optional[torch.Tensor] = None # [B, S_epoch, d_key] (`O(1)` epoch-aligned staging buffer!)
    biorth_pend_vals: Optional[torch.Tensor] = None # [B, S_epoch, d_bus]
    biorth_pend_sal: Optional[torch.Tensor] = None  # [B, S_epoch]
    biorth_pend_len: int | torch.Tensor = 0
    extra_states: Optional[List["KalmanBusState"]] = None
    origin_sum_norm: Optional[torch.Tensor] = None  # [B] float32 (`||sum_{j<=t} h_world[j]||`)
    origin_count: Optional[torch.Tensor] = None     # [B] float32 (# accumulated prompt steps)
    origin_frozen: Optional[torch.Tensor] = None    # [B] bool (True after 0x03 ETX until next 0x02 STX)
    w_fast_scale: Optional[torch.Tensor] = None     # [B, G, d_sub, 1] float32 when w_fast_quant_mode == "int8"
    f2_patch_age: Optional[torch.Tensor] = None     # [B] int32 (O(1) causal F2 coalescence patch age)

    def unpack_w_fast(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Dequantizes `w_fast` (supports `float32`, `float16`/`bfloat16`, and `int8 + w_fast_scale`)."""
        if self.w_fast.dtype == torch.int8 and self.w_fast_scale is not None:
            return self.w_fast.to(dtype) * self.w_fast_scale.to(dtype)
        return self.w_fast if self.w_fast.dtype == dtype else self.w_fast.to(dtype)

    @torch.no_grad()
    def pack_w_fast_(self, w_f32: torch.Tensor) -> None:
        """Packs `w_f32` into `self.w_fast` (and `self.w_fast_scale` when `w_fast.dtype == int8`)."""
        if self.w_fast.dtype == torch.int8 and self.w_fast_scale is not None:
            wf = w_f32.float()
            amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            scale = (amax / 127.0).to(self.w_fast_scale.dtype)
            scale_f = scale.float().clamp(min=1e-15)
            q = torch.clamp(torch.round(wf / scale_f), -127.0, 127.0).to(torch.int8)
            self.w_fast.copy_(q)
            self.w_fast_scale.copy_(scale)
        else:
            self.w_fast.copy_(w_f32.to(self.w_fast.dtype))

    @torch.no_grad()
    def promote_counters_to_device_(self) -> "KalmanBusState":
        """Promotes `(recent_len, ring_ptr, repulsive_ptr, biorth_pend_len)` to 0-D `int64` device tensors (`0` syncs)."""
        dev = self.w_fast.device
        if not isinstance(self.recent_len, torch.Tensor):
            rl_i: int = self.recent_len
            self.recent_len = torch.full((), rl_i, dtype=torch.long, device=dev)
        elif self.recent_len.device != dev:
            self.recent_len = self.recent_len.to(device=dev, dtype=torch.long)
        if not isinstance(self.ring_ptr, torch.Tensor):
            rg_i: int = self.ring_ptr
            self.ring_ptr = torch.full((), rg_i, dtype=torch.long, device=dev)
        elif self.ring_ptr.device != dev:
            self.ring_ptr = self.ring_ptr.to(device=dev, dtype=torch.long)
        if not isinstance(self.repulsive_ptr, torch.Tensor):
            rp_i: int = self.repulsive_ptr
            self.repulsive_ptr = torch.full((), rp_i, dtype=torch.long, device=dev)
        elif self.repulsive_ptr.device != dev:
            self.repulsive_ptr = self.repulsive_ptr.to(device=dev, dtype=torch.long)
        if not isinstance(self.biorth_pend_len, torch.Tensor):
            bp_i: int = self.biorth_pend_len
            self.biorth_pend_len = torch.full((), bp_i, dtype=torch.long, device=dev)
        elif self.biorth_pend_len.device != dev:
            self.biorth_pend_len = self.biorth_pend_len.to(device=dev, dtype=torch.long)
        if self.extra_states is not None:
            for es in self.extra_states:
                es.promote_counters_to_device_()
        return self

    def sync_host_state(self) -> "KalmanBusState":
        """Explicit host-boundary materialization of 0-D device counters back to Python `int`."""
        if isinstance(self.recent_len, torch.Tensor):
            self.recent_len = int(self.recent_len.item())
        if isinstance(self.ring_ptr, torch.Tensor):
            self.ring_ptr = int(self.ring_ptr.item())
        if isinstance(self.repulsive_ptr, torch.Tensor):
            self.repulsive_ptr = int(self.repulsive_ptr.item())
        if isinstance(self.biorth_pend_len, torch.Tensor):
            self.biorth_pend_len = int(self.biorth_pend_len.item())
        if self.extra_states is not None:
            for es in self.extra_states:
                es.sync_host_state()
        return self

    def clone(self) -> "KalmanBusState":
        """Zero-Sync deep tensor clone preserving `O(1)` `delta_bytes == 0` and 0-D tensor vs `int` counters."""
        return KalmanBusState(
            w_fast=self.w_fast.clone(),
            k_prev=self.k_prev.clone(),
            has_prev_key=self.has_prev_key.clone(),
            recent_bytes=self.recent_bytes.clone(),
            recent_len=self.recent_len.clone() if isinstance(self.recent_len, torch.Tensor) else self.recent_len,
            ring_keys=self.ring_keys.clone(),
            ring_vals=self.ring_vals.clone(),
            ring_valid=self.ring_valid.clone(),
            ring_ptr=self.ring_ptr.clone() if isinstance(self.ring_ptr, torch.Tensor) else self.ring_ptr,
            proper_time=self.proper_time.clone(),
            h_origin=self.h_origin.clone(),
            has_origin=self.has_origin.clone(),
            h_prev=self.h_prev.clone(),
            repulsive_ring=self.repulsive_ring.clone(),
            repulsive_ptr=(
                self.repulsive_ptr.clone() if isinstance(self.repulsive_ptr, torch.Tensor) else self.repulsive_ptr
            ),
            biorth_keys=self.biorth_keys.clone() if self.biorth_keys is not None else None,
            biorth_vals=self.biorth_vals.clone() if self.biorth_vals is not None else None,
            biorth_salience=self.biorth_salience.clone() if self.biorth_salience is not None else None,
            biorth_valid=self.biorth_valid.clone() if self.biorth_valid is not None else None,
            biorth_pend_keys=self.biorth_pend_keys.clone() if self.biorth_pend_keys is not None else None,
            biorth_pend_vals=self.biorth_pend_vals.clone() if self.biorth_pend_vals is not None else None,
            biorth_pend_sal=self.biorth_pend_sal.clone() if self.biorth_pend_sal is not None else None,
            biorth_pend_len=(
                self.biorth_pend_len.clone() if isinstance(self.biorth_pend_len, torch.Tensor) else self.biorth_pend_len
            ),
            extra_states=[es.clone() for es in self.extra_states] if self.extra_states is not None else None,
            origin_sum_norm=self.origin_sum_norm.clone() if self.origin_sum_norm is not None else None,
            origin_count=self.origin_count.clone() if self.origin_count is not None else None,
            origin_frozen=self.origin_frozen.clone() if self.origin_frozen is not None else None,
            w_fast_scale=self.w_fast_scale.clone() if self.w_fast_scale is not None else None,
            f2_patch_age=self.f2_patch_age.clone() if self.f2_patch_age is not None else None,
        )

    def detach(self) -> "KalmanBusState":
        """Zero-Sync tensor detach preserving `O(1)` `delta_bytes == 0` and 0-D tensor vs `int` counters."""
        return KalmanBusState(
            w_fast=self.w_fast.detach(),
            k_prev=self.k_prev.detach(),
            has_prev_key=self.has_prev_key.detach(),
            recent_bytes=self.recent_bytes.detach(),
            recent_len=self.recent_len.detach() if isinstance(self.recent_len, torch.Tensor) else self.recent_len,
            ring_keys=self.ring_keys.detach(),
            ring_vals=self.ring_vals.detach(),
            ring_valid=self.ring_valid.detach(),
            ring_ptr=self.ring_ptr.detach() if isinstance(self.ring_ptr, torch.Tensor) else self.ring_ptr,
            proper_time=self.proper_time.detach(),
            h_origin=self.h_origin.detach(),
            has_origin=self.has_origin.detach(),
            h_prev=self.h_prev.detach(),
            repulsive_ring=self.repulsive_ring.detach(),
            repulsive_ptr=(
                self.repulsive_ptr.detach() if isinstance(self.repulsive_ptr, torch.Tensor) else self.repulsive_ptr
            ),
            biorth_keys=self.biorth_keys.detach() if self.biorth_keys is not None else None,
            biorth_vals=self.biorth_vals.detach() if self.biorth_vals is not None else None,
            biorth_salience=self.biorth_salience.detach() if self.biorth_salience is not None else None,
            biorth_valid=self.biorth_valid.detach() if self.biorth_valid is not None else None,
            biorth_pend_keys=self.biorth_pend_keys.detach() if self.biorth_pend_keys is not None else None,
            biorth_pend_vals=self.biorth_pend_vals.detach() if self.biorth_pend_vals is not None else None,
            biorth_pend_sal=self.biorth_pend_sal.detach() if self.biorth_pend_sal is not None else None,
            biorth_pend_len=(
                self.biorth_pend_len.detach() if isinstance(self.biorth_pend_len, torch.Tensor) else self.biorth_pend_len
            ),
            extra_states=[es.detach() for es in self.extra_states] if self.extra_states is not None else None,
            origin_sum_norm=self.origin_sum_norm.detach() if self.origin_sum_norm is not None else None,
            origin_count=self.origin_count.detach() if self.origin_count is not None else None,
            origin_frozen=self.origin_frozen.detach() if self.origin_frozen is not None else None,
            w_fast_scale=self.w_fast_scale.detach() if self.w_fast_scale is not None else None,
            f2_patch_age=self.f2_patch_age.detach() if self.f2_patch_age is not None else None,
        )

    def to(self, *args: Any, **kwargs: Any) -> "KalmanBusState":
        """Zero-Sync device/dtype transfer preserving non-float masks/codes and 0-D tensor vs `int` counters."""
        dev_out: Optional[torch.device] = kwargs.get("device", None)
        if dev_out is not None and not isinstance(dev_out, torch.device):
            dev_out = torch.device(dev_out)
        dt_out: Optional[torch.dtype] = kwargs.get("dtype", None)
        non_blocking: bool = bool(kwargs.get("non_blocking", False))
        for arg in args:
            if isinstance(arg, torch.dtype):
                dt_out = arg
            elif isinstance(arg, torch.Tensor):
                dev_out = arg.device
                if dt_out is None and arg.is_floating_point():
                    dt_out = arg.dtype
            elif isinstance(arg, (torch.device, str)):
                dev_out = arg if isinstance(arg, torch.device) else torch.device(arg)
            elif isinstance(arg, bool):
                non_blocking = arg

        def _mv(t_in: torch.Tensor) -> torch.Tensor:
            if t_in.is_floating_point() and dt_out is not None:
                if dev_out is not None:
                    return t_in.to(device=dev_out, dtype=dt_out, non_blocking=non_blocking)
                return t_in.to(dtype=dt_out, non_blocking=non_blocking)
            if dev_out is not None:
                return t_in.to(device=dev_out, non_blocking=non_blocking)
            return t_in

        def _mv_opt(t_opt: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            return _mv(t_opt) if t_opt is not None else None

        def _mv_cnt(cnt: int | torch.Tensor) -> int | torch.Tensor:
            if isinstance(cnt, torch.Tensor):
                return cnt.to(device=dev_out, non_blocking=non_blocking) if dev_out is not None else cnt
            return cnt

        return KalmanBusState(
            w_fast=_mv(self.w_fast),
            k_prev=_mv(self.k_prev),
            has_prev_key=_mv(self.has_prev_key),
            recent_bytes=_mv(self.recent_bytes),
            recent_len=_mv_cnt(self.recent_len),
            ring_keys=_mv(self.ring_keys),
            ring_vals=_mv(self.ring_vals),
            ring_valid=_mv(self.ring_valid),
            ring_ptr=_mv_cnt(self.ring_ptr),
            proper_time=_mv(self.proper_time),
            h_origin=_mv(self.h_origin),
            has_origin=_mv(self.has_origin),
            h_prev=_mv(self.h_prev),
            repulsive_ring=_mv(self.repulsive_ring),
            repulsive_ptr=_mv_cnt(self.repulsive_ptr),
            biorth_keys=_mv_opt(self.biorth_keys),
            biorth_vals=_mv_opt(self.biorth_vals),
            biorth_salience=_mv_opt(self.biorth_salience),
            biorth_valid=_mv_opt(self.biorth_valid),
            biorth_pend_keys=_mv_opt(self.biorth_pend_keys),
            biorth_pend_vals=_mv_opt(self.biorth_pend_vals),
            biorth_pend_sal=_mv_opt(self.biorth_pend_sal),
            biorth_pend_len=_mv_cnt(self.biorth_pend_len),
            extra_states=[es.to(*args, **kwargs) for es in self.extra_states] if self.extra_states is not None else None,
            origin_sum_norm=_mv_opt(self.origin_sum_norm),
            origin_count=_mv_opt(self.origin_count),
            origin_frozen=_mv_opt(self.origin_frozen),
            w_fast_scale=_mv_opt(self.w_fast_scale),
            f2_patch_age=_mv_opt(self.f2_patch_age),
        )

    def recent_valid_mask(self) -> torch.Tensor:
        """Returns static-shape `[B, win]` validity mask over `recent_bytes` (`0` dynamic slicing, CUDA-Graph safe)."""
        bsz: int = int(self.recent_bytes.shape[0])
        win: int = int(self.recent_bytes.shape[1])
        dev = self.recent_bytes.device
        if win == 0:
            return torch.zeros((bsz, 0), dtype=torch.bool, device=dev)
        pos = torch.arange(win, device=dev, dtype=torch.long).unsqueeze(0).expand(bsz, win)
        if isinstance(self.recent_len, torch.Tensor):
            rlen_t = self.recent_len.to(device=dev, dtype=torch.long).clamp(0, win)
            return pos >= (win - rlen_t)
        rlen_i: int = max(0, min(win, self.recent_len))
        return pos >= (win - rlen_i)

    @torch.no_grad()
    def push_recent_byte_static_(self, byte_id_t: torch.Tensor | int) -> None:
        """Appends `byte_id_t` into fixed-window `recent_bytes` `[B, win]` in-place (`0` allocs, CUDA-Graph safe)."""
        win: int = int(self.recent_bytes.shape[1])
        if win <= 0:
            return
        if win > 1:
            self.recent_bytes[:, :-1] = self.recent_bytes[:, 1:].clone()
        if isinstance(byte_id_t, torch.Tensor):
            self.recent_bytes[:, -1] = byte_id_t.to(device=self.recent_bytes.device, dtype=torch.long).clamp(0, 255).to(
                torch.uint8
            )
        else:
            b_val: int = max(0, min(255, byte_id_t))
            self.recent_bytes[:, -1] = b_val
        if isinstance(self.recent_len, torch.Tensor):
            self.recent_len.copy_((self.recent_len + 1).clamp(max=win))
        else:
            rl_cur: int = self.recent_len
            self.recent_len = min(win, rl_cur + 1)

    @staticmethod
    def _tensor_nbytes(t: Optional[torch.Tensor]) -> int:
        if t is None:
            return 0
        logical_b = int(t.numel() * t.element_size())
        phys_b = int(t.untyped_storage().nbytes())
        return phys_b if phys_b > logical_b else logical_b

    def state_memory_breakdown(self) -> Dict[str, int]:
        """Returns exact byte breakdown across all O(1) SCache tiers."""
        w_fast_b = self._tensor_nbytes(self.w_fast) + self._tensor_nbytes(self.w_fast_scale)
        ring_b = (
            self._tensor_nbytes(self.ring_keys)
            + self._tensor_nbytes(self.ring_vals)
            + self._tensor_nbytes(self.ring_valid)
        )
        biorth_b = (
            self._tensor_nbytes(self.biorth_keys)
            + self._tensor_nbytes(self.biorth_vals)
            + self._tensor_nbytes(self.biorth_salience)
            + self._tensor_nbytes(self.biorth_valid)
        )
        biorth_pend_b = (
            self._tensor_nbytes(self.biorth_pend_keys)
            + self._tensor_nbytes(self.biorth_pend_vals)
            + self._tensor_nbytes(self.biorth_pend_sal)
        )
        repulsive_b = self._tensor_nbytes(self.repulsive_ring)
        ctrl_b = (
            self._tensor_nbytes(self.k_prev)
            + self._tensor_nbytes(self.has_prev_key)
            + self._tensor_nbytes(self.recent_bytes)
            + self._tensor_nbytes(self.proper_time)
            + self._tensor_nbytes(self.h_origin)
            + self._tensor_nbytes(self.has_origin)
            + self._tensor_nbytes(self.h_prev)
            + self._tensor_nbytes(self.origin_sum_norm)
            + self._tensor_nbytes(self.origin_count)
            + self._tensor_nbytes(self.origin_frozen)
            + self._tensor_nbytes(self.f2_patch_age)
            + self._tensor_nbytes(self.recent_len if isinstance(self.recent_len, torch.Tensor) else None)
            + self._tensor_nbytes(self.ring_ptr if isinstance(self.ring_ptr, torch.Tensor) else None)
            + self._tensor_nbytes(self.repulsive_ptr if isinstance(self.repulsive_ptr, torch.Tensor) else None)
            + self._tensor_nbytes(self.biorth_pend_len if isinstance(self.biorth_pend_len, torch.Tensor) else None)
        )
        extra_b = sum(es.total_state_bytes for es in self.extra_states) if self.extra_states else 0
        total_b = w_fast_b + ring_b + biorth_b + biorth_pend_b + repulsive_b + ctrl_b + extra_b
        return {
            "w_fast": w_fast_b,
            "ring": ring_b,
            "biorth": biorth_b,
            "biorth_pend": biorth_pend_b,
            "repulsive": repulsive_b,
            "control_origin": ctrl_b,
            "extra_states": extra_b,
            "total": total_b,
        }

    @property
    def total_state_bytes(self) -> int:
        tensors = [
            self.w_fast,
            self.k_prev,
            self.has_prev_key,
            self.recent_bytes,
            self.ring_keys,
            self.ring_vals,
            self.ring_valid,
            self.proper_time,
            self.h_origin,
            self.has_origin,
            self.h_prev,
            self.repulsive_ring,
        ]
        for opt_t in (
            self.biorth_keys,
            self.biorth_vals,
            self.biorth_salience,
            self.biorth_valid,
            self.biorth_pend_keys,
            self.biorth_pend_vals,
            self.biorth_pend_sal,
            self.origin_sum_norm,
            self.origin_count,
            self.origin_frozen,
            self.w_fast_scale,
            self.f2_patch_age,
            self.recent_len if isinstance(self.recent_len, torch.Tensor) else None,
            self.ring_ptr if isinstance(self.ring_ptr, torch.Tensor) else None,
            self.repulsive_ptr if isinstance(self.repulsive_ptr, torch.Tensor) else None,
            self.biorth_pend_len if isinstance(self.biorth_pend_len, torch.Tensor) else None,
        ):
            if opt_t is not None:
                tensors.append(opt_t)
        base_b = sum(self._tensor_nbytes(t) for t in tensors)
        if self.extra_states:
            base_b += sum(es.total_state_bytes for es in self.extra_states)
        return base_b


@dataclass
class UScarPoleCartridge:
    """Universal `.uscar` pole attached directly to `S^{D_w-1}` (`Zero-SGD` + `0x00` GDPR wipe)."""

    cartridge_id: str
    doc_id: str
    pole_world: torch.Tensor      # [d_world] unit pole on `S^{D_w-1}`
    a_proj: torch.Tensor          # [rank, d_world]
    b_value: torch.Tensor         # [d_bus, rank]
    horizon_kappa: float = 0.55
    wiped_0x00: bool = False

    @property
    def aligned_bytes(self) -> int:
        raw_b = int(
            (self.pole_world.numel() + self.a_proj.numel() + self.b_value.numel()) * 2
        )
        return ((raw_b + 4095) // 4096) * 4096

    def wipe_gdpr_0x00_(self) -> None:
        """Cryptographic physical `0x00` zeroization of the cartridge tensors in-place."""
        self.pole_world.zero_()
        self.a_proj.zero_()
        self.b_value.zero_()
        self.wiped_0x00 = True


class UniversalScarCartridgeStore(nn.Module):
    """Manages detached `.uscar` gravitational poles directly on `S^{D_w-1}` with Biorthogonal Dual Poles."""

    def __init__(
        self,
        d_world: int,
        d_bus: int,
        biorthogonal_poles: bool = True,
        biorth_lambda: float = 0.04,
    ) -> None:
        super().__init__()
        self.d_world = d_world
        self.d_bus = d_bus
        self.biorthogonal_poles = bool(biorthogonal_poles)
        self.biorth_lambda = float(biorth_lambda)
        self.cartridges: Dict[str, UScarPoleCartridge] = {}
        self._stiefel_world_bridges: Dict[Tuple[int, int], torch.Tensor] = {}
        self._stiefel_bus_bridges: Dict[Tuple[int, int], torch.Tensor] = {}
        self.collect_telemetry: bool = False
        self._last_uscar_stats_t: Optional[torch.Tensor] = None

    def _stash_uscar_telemetry(self, max_res: torch.Tensor) -> None:
        if not self.collect_telemetry:
            return
        dev = max_res.device
        if self._last_uscar_stats_t is None or self._last_uscar_stats_t.device != dev:
            self._last_uscar_stats_t = torch.zeros((2,), dtype=torch.float32, device=dev)
        if max_res.numel() > 0:
            mf = max_res.detach().float()
            self._last_uscar_stats_t[0].copy_(mf.mean())
            self._last_uscar_stats_t[1].copy_(mf.amax())
        else:
            self._last_uscar_stats_t.zero_()

    def register_interscale_stiefel_bridge(
        self,
        canon_d_world: int,
        canon_d_bus: int,
        w_world_to_canon: Optional[torch.Tensor] = None,
        w_canon_bus_to_bus: Optional[torch.Tensor] = None,
        seed: int = 9001,
        device: Optional[Union[torch.device, str]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Registers an exact semi-orthogonal Stiefel bridge `(W_in, W_out)` for cross-scale `.uscar` transport."""
        if device is None:
            if self.cartridges:
                dev: Union[torch.device, str] = next(iter(self.cartridges.values())).pole_world.device
            elif self._last_uscar_stats_t is not None:
                dev = self._last_uscar_stats_t.device
            else:
                dev = "cpu"
        else:
            dev = device
        if w_world_to_canon is None:
            r_w = min(canon_d_world, self.d_world)
            c_w = max(canon_d_world, self.d_world)
            f_w = build_harmonic_unit_frame(r_w, c_w, phase_seed=seed, device=dev)
            w_world_to_canon = f_w.T[:canon_d_world, :] if self.d_world <= canon_d_world else f_w[:canon_d_world, :]
        if w_canon_bus_to_bus is None:
            r_b = min(self.d_bus, canon_d_bus)
            c_b = max(self.d_bus, canon_d_bus)
            f_b = build_harmonic_unit_frame(r_b, c_b, phase_seed=seed + 137, device=dev)
            w_canon_bus_to_bus = f_b.T[: self.d_bus, :] if canon_d_bus <= self.d_bus else f_b[: self.d_bus, :]
        self._stiefel_world_bridges[(self.d_world, canon_d_world)] = w_world_to_canon.detach().float()
        self._stiefel_bus_bridges[(canon_d_bus, self.d_bus)] = w_canon_bus_to_bus.detach().float()
        return w_world_to_canon, w_canon_bus_to_bus

    @torch.no_grad()
    def mint_zero_sgd_rrr(
        self,
        cartridge_id: str,
        doc_id: str,
        world_queries: torch.Tensor,
        target_bus_deltas: torch.Tensor,
        rank: int = 8,
        ridge_lambda: float = 1e-2,
        horizon_kappa: float = 0.52,
    ) -> UScarPoleCartridge:
        """Mints a detached `.uscar` cartridge in closed form via Ridge Reduced-Rank Regression (`0` trunk SGD)."""
        dev = world_queries.device
        fmax_f32 = float(torch.finfo(torch.float32).max)
        wq_clean = torch.nan_to_num(world_queries.detach().float(), nan=0.0, posinf=fmax_f32, neginf=-fmax_f32)
        yt_clean = torch.nan_to_num(target_bus_deltas.detach().float(), nan=0.0, posinf=fmax_f32, neginf=-fmax_f32)
        r_eff = max(1, min(int(rank), self.d_bus, self.d_world))
        if wq_clean.numel() == 0 or yt_clean.numel() == 0 or wq_clean.shape[0] == 0:
            pole_z = build_harmonic_unit_frame(1, self.d_world, phase_seed=503, device=dev).squeeze(0)
            cart_z = UScarPoleCartridge(
                cartridge_id=cartridge_id,
                doc_id=doc_id,
                pole_world=pole_z,
                a_proj=torch.zeros((r_eff, self.d_world), dtype=torch.float32, device=dev),
                b_value=torch.zeros((self.d_bus, r_eff), dtype=torch.float32, device=dev),
                horizon_kappa=horizon_kappa,
                wiped_0x00=False,
            )
            self.cartridges[cartridge_id] = cart_z
            return cart_z

        wq_s, _, iz_q = _scale_rows_2e(wq_clean)
        q_u = torch.where(iz_q, torch.zeros_like(wq_s), project_rows_to_unit_sphere(wq_s))  # [N, d_world]
        y_s, e_y, iz_y = _scale_global_2e(yt_clean)  # [N, d_bus] in (-2, 2)
        y_t = torch.where(iz_y, torch.zeros_like(y_s), y_s)
        pole = project_rows_to_unit_sphere(q_u.mean(dim=0, keepdim=True)).squeeze(0)
        eff_ridge = max(1e-5, float(ridge_lambda))
        n_obs = int(q_u.shape[0])

        # Dual Woodbury identity `(Q^T Q + lambda I)^{-1} Q^T Y == Q^T (Q Q^T + lambda I_N)^{-1} Y` when `N < d_world`
        if n_obs < self.d_world and n_obs <= 512:
            eye_n = torch.eye(n_obs, device=dev, dtype=torch.float32)
            gram_n = (q_u @ q_u.T) + eff_ridge * eye_n
            if eff_ridge >= 1e-3 and n_obs <= 384:
                alpha_dual = _halley_spd_inv_direct(gram_n, eye_n, n_steps=12) @ y_t
            else:
                alpha_dual = solve_safe(gram_n, y_t)
            w_full = q_u.T @ alpha_dual  # [d_world, d_bus]
        else:
            qt_q = (q_u.T @ q_u) + eff_ridge * torch.eye(self.d_world, device=dev, dtype=torch.float32)
            w_full = solve_safe(qt_q, q_u.T @ y_t)  # [d_world, d_bus]

        w_t_raw = torch.nan_to_num(w_full.T.contiguous(), nan=0.0, posinf=fmax_f32, neginf=-fmax_f32)  # [d_bus, d_world]
        w_t, e_w, iz_w = _scale_global_2e(w_t_raw)
        w_t = torch.where(iz_w, torch.zeros_like(w_t), w_t)
        if min(self.d_bus, self.d_world) > 64 and r_eff <= 32:
            k_sub = min(2 * r_eff + 4, self.d_bus, self.d_world)
            v_basis = build_harmonic_unit_frame(k_sub, self.d_world, phase_seed=409 + r_eff, device=dev).T.contiguous()
            for _ in range(3):
                u_proj = torch.nan_to_num(w_t @ v_basis, nan=0.0, posinf=0.0, neginf=0.0)
                u_basis = _mps_safe_qr(u_proj, mode="reduced")[0]
                v_proj = torch.nan_to_num(w_t.T @ u_basis, nan=0.0, posinf=0.0, neginf=0.0)
                v_basis = _mps_safe_qr(v_proj, mode="reduced")[0]
            b_small = torch.nan_to_num(w_t @ v_basis, nan=0.0, posinf=0.0, neginf=0.0)  # [d_bus, k_sub]
            u_sub, s_sub, vh_sub = svd_reduced_safe(b_small)
            r_take = min(r_eff, int(s_sub.numel()))
            u = u_sub[:, :r_take]
            s = s_sub[:r_take]
            vh = vh_sub[:r_take, :] @ v_basis.T
        else:
            u_f, s_f, vh_f = svd_reduced_safe(w_t)
            r_take = min(r_eff, int(s_f.numel()))
            u, s, vh = u_f[:, :r_take], s_f[:r_take], vh_f[:r_take, :]

        s_half = torch.sqrt(s.clamp(min=0.0))
        e_tot = e_y + e_w
        e_b = torch.div(e_tot, 2, rounding_mode="floor")
        e_a = e_tot - e_b
        is_zero_out = iz_y | iz_w
        b_raw = _scale_by_pow2_2step(u * s_half.unsqueeze(0), e_b).clamp(-fmax_f32, fmax_f32)
        a_raw = _scale_by_pow2_2step(s_half.unsqueeze(1) * vh, e_a).clamp(-fmax_f32, fmax_f32)
        b_val = torch.where(is_zero_out, torch.zeros_like(b_raw), b_raw)  # [d_bus, r_take]
        a_prj = torch.where(is_zero_out, torch.zeros_like(a_raw), a_raw)  # [r_take, d_world]

        cart = UScarPoleCartridge(
            cartridge_id=cartridge_id,
            doc_id=doc_id,
            pole_world=pole.detach().clone(),
            a_proj=a_prj.detach().clone(),
            b_value=b_val.detach().clone(),
            horizon_kappa=horizon_kappa,
            wiped_0x00=False,
        )
        self.cartridges[cartridge_id] = cart
        return cart

    def wipe_cartridge_0x00(self, cartridge_id: str) -> None:
        if cartridge_id in self.cartridges:
            self.cartridges[cartridge_id].wipe_gdpr_0x00_()

    def wipe_document_0x00(self, doc_id: str) -> int:
        wiped = 0
        for c in self.cartridges.values():
            if c.doc_id == doc_id and not c.wiped_0x00:
                c.wipe_gdpr_0x00_()
                wiped += 1
        return wiped

    def query(self, h_world: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns `(uscar_delta [..., d_bus], max_pole_resonance [...])` (`0.0` when wiped/absent!)."""
        out = torch.zeros(*h_world.shape[:-1], self.d_bus, dtype=h_world.dtype, device=h_world.device)
        max_res = torch.zeros(h_world.shape[:-1], dtype=h_world.dtype, device=h_world.device)

        active = [c for c in self.cartridges.values() if not c.wiped_0x00]
        if not active:
            self._stash_uscar_telemetry(max_res)
            return out, max_res
        if h_world.numel() == 0:
            self._stash_uscar_telemetry(max_res)
            return out, max_res

        hw_raw = h_world.float()
        hw_is_zero = (hw_raw == 0.0).all(dim=-1, keepdim=True)
        hw = torch.where(hw_is_zero, torch.zeros_like(hw_raw), project_rows_to_unit_sphere(hw_raw))
        hw_zero_mask = hw_is_zero.squeeze(-1)
        same_scale = [c for c in active if c.pole_world.numel() == self.d_world and c.b_value.shape[0] == self.d_bus]
        cross_scale = [c for c in active if c.pole_world.numel() != self.d_world or c.b_value.shape[0] != self.d_bus]

        if len(same_scale) >= 2 and self.biorthogonal_poles:
            poles_mat = torch.stack([c.pole_world.to(hw.device).float() for c in same_scale], dim=0)  # [C, d_world]
            n_c = poles_mat.shape[0]
            eye_c = torch.eye(n_c, dtype=torch.float32, device=hw.device)
            gram = torch.matmul(poles_mat, poles_mat.T) + self.biorth_lambda * eye_c
            if hw.device.type in ("cuda", "mps"):
                dual_poles = torch.matmul(_halley_spd_inv_direct(gram, eye_c, n_steps=7), poles_mat)
            else:
                dual_poles = solve_safe(gram, poles_mat)  # [C, d_world]
            self_gain = (dual_poles * poles_mat).sum(dim=-1).clamp(min=0.1)  # [C]
            raw_cos_all = torch.matmul(hw, poles_mat.T)  # [..., C]
            dual_coord_all = torch.matmul(hw, dual_poles.T) / self_gain  # [..., C]
            kappas = [float(c.horizon_kappa) for c in same_scale]
            if len(set(kappas)) == 1:
                raw_gates = (2.0 * c1_spherical_cap_resonance(raw_cos_all, kappas[0])).clamp(0.0, 1.0)
            else:
                raw_gates = torch.stack(
                    [
                        (2.0 * c1_spherical_cap_resonance(raw_cos_all[..., idx_c], kappas[idx_c])).clamp(0.0, 1.0)
                        for idx_c in range(n_c)
                    ],
                    dim=-1,
                )
            dual_gates = (2.0 * c1_spherical_cap_resonance(dual_coord_all, 0.35)).clamp(0.0, 1.0)
            norm_gates = torch.where(
                hw_zero_mask.unsqueeze(-1),
                torch.zeros_like(raw_gates),
                torch.minimum(raw_gates, dual_gates),
            )
            max_res = torch.maximum(max_res, norm_gates.amax(dim=-1).to(max_res.dtype))

            ranks = [int(c.a_proj.shape[0]) for c in same_scale]
            max_r = max(1, max(ranks))
            if len(set(ranks)) == 1:
                a_stack = torch.stack([c.a_proj.to(hw.device).float() for c in same_scale], dim=0)
                b_stack = torch.stack([c.b_value.to(hw.device).float() for c in same_scale], dim=0)
            else:
                a_stack = torch.zeros((n_c, max_r, self.d_world), dtype=torch.float32, device=hw.device)
                b_stack = torch.zeros((n_c, self.d_bus, max_r), dtype=torch.float32, device=hw.device)
                for idx_c, c in enumerate(same_scale):
                    r_c = int(c.a_proj.shape[0])
                    if r_c > 0:
                        a_stack[idx_c, :r_c, :] = c.a_proj.to(hw.device).float()
                        b_stack[idx_c, :, :r_c] = c.b_value.to(hw.device).float()

            hw_2d = hw.reshape(-1, self.d_world)
            proj_a = torch.matmul(hw_2d.unsqueeze(0), a_stack.transpose(-2, -1))  # [C, N, max_r]
            inj_all = torch.matmul(proj_a, b_stack.transpose(-2, -1))  # [C, N, d_bus]
            gates_c = norm_gates.reshape(-1, n_c).T.unsqueeze(-1)  # [C, N, 1]
            out_delta = torch.where(gates_c > 0.0, gates_c * inj_all, 0.0).sum(dim=0)
            out = out + out_delta.reshape(*h_world.shape[:-1], self.d_bus).to(out.dtype)
            if not cross_scale:
                self._stash_uscar_telemetry(max_res)
                return out, max_res
            active_rem = cross_scale
        else:
            active_rem = active

        for c in active_rem:
            c_dw = int(c.pole_world.numel())
            c_db = int(c.b_value.shape[0])
            if c_dw != self.d_world:
                if (self.d_world, c_dw) not in self._stiefel_world_bridges:
                    self.register_interscale_stiefel_bridge(
                        c_dw,
                        c_db,
                        w_canon_bus_to_bus=self._stiefel_bus_bridges.get((c_db, self.d_bus)),
                        device=hw.device,
                    )
                w_in = self._stiefel_world_bridges[(self.d_world, c_dw)].to(hw.device)
                hw_proj = project_rows_to_unit_sphere(torch.matmul(hw, w_in.T))
                hw_q = torch.where(hw_is_zero, torch.zeros_like(hw_proj), hw_proj)
            else:
                hw_q = hw
            if c_db != self.d_bus:
                if (c_db, self.d_bus) not in self._stiefel_bus_bridges:
                    self.register_interscale_stiefel_bridge(
                        c_dw,
                        c_db,
                        w_world_to_canon=self._stiefel_world_bridges.get((self.d_world, c_dw)),
                        device=hw.device,
                    )
                w_out = self._stiefel_bus_bridges[(c_db, self.d_bus)].to(hw.device)
            else:
                w_out = None
            pole = c.pole_world.to(hw.device).float()
            cos_p = torch.matmul(hw_q, pole)
            gate = c1_spherical_cap_resonance(cos_p, float(c.horizon_kappa))
            norm_gate = torch.where(hw_zero_mask, torch.zeros_like(gate), (gate * 2.0).clamp(0.0, 1.0))
            max_res = torch.maximum(max_res, norm_gate.to(max_res.dtype))
            a_p = c.a_proj.to(hw.device).float()
            b_v = c.b_value.to(hw.device).float()
            inj = torch.matmul(torch.matmul(hw_q, a_p.T), b_v.T)
            if w_out is not None:
                inj = torch.matmul(inj, w_out.T)
            out = out + torch.where(norm_gate.unsqueeze(-1) > 0.0, norm_gate.unsqueeze(-1) * inj, 0.0).to(out.dtype)
        self._stash_uscar_telemetry(max_res)
        return out, max_res


def _fast_block_unit_tril_inv(l_strict: torch.Tensor) -> torch.Tensor:
    """Exact bounded block-2x2 recursive inverse of `I + l_strict` (`0` `L^k` overflow, `< 5e-7` up to `clen=256`!).

    Uses fused Triton `triton_unit_tril_inv_k64` (CUDA) / Metal `unit_tril_inv_k64_kernel` (MPS) for `n <= 64`,
    and batched `64x64` diagonal blocks + bounded Block-2x2 Schur merge starting at `blk = 64` for `n > 64`.
    """
    *lead, n, _ = l_strict.shape
    if n == 0:
        return l_strict.clone()
    if n == 1:
        return torch.ones_like(l_strict)
    if (
        l_strict.device.type == "mps"
        and _MSL_SUPPORTED
        and l_strict.dtype in _MSL_FLOAT_DTYPES
        and n <= 64
    ):
        return msl_block_unit_tril_inv(l_strict)
    if l_strict.device.type == "cuda" and 1 <= n <= 64:
        _triton_tril = getattr(_triton_mod, "triton_unit_tril_inv_k64", None)
        if _triton_tril is not None:
            t_cuda = _triton_tril(l_strict)
            if t_cuda is not None:
                return t_cuda.to(l_strict.dtype)

    p2 = 1
    while p2 < n:
        p2 *= 2
    if p2 > n:
        l_work = torch.zeros(*lead, p2, p2, dtype=l_strict.dtype, device=l_strict.device)
        l_work[..., :n, :n] = l_strict
    else:
        l_work = l_strict

    t_diag_fast: Optional[torch.Tensor] = None
    if (
        l_strict.device.type == "mps"
        and _MSL_SUPPORTED
        and l_strict.dtype in _MSL_FLOAT_DTYPES
        and p2 > 64
    ):
        n_blk64 = p2 // 64
        l_diag_64 = (
            l_work.reshape(*lead, n_blk64, 64, n_blk64, 64)
            .diagonal(offset=0, dim1=-4, dim2=-2)
            .movedim(-1, -3)
        )
        t_diag_fast = msl_block_unit_tril_inv(l_diag_64)
    elif l_strict.device.type == "cuda" and p2 > 64:
        _triton_tril_diag = getattr(_triton_mod, "triton_unit_tril_inv_k64", None)
        if _triton_tril_diag is not None:
            n_blk64 = p2 // 64
            l_diag_64 = (
                l_work.reshape(*lead, n_blk64, 64, n_blk64, 64)
                .diagonal(offset=0, dim1=-4, dim2=-2)
                .movedim(-1, -3)
                .contiguous()
            )
            t_cuda_64 = _triton_tril_diag(l_diag_64)
            if t_cuda_64 is not None:
                t_diag_fast = t_cuda_64.to(l_strict.dtype)

    if t_diag_fast is not None:
        t_diag = t_diag_fast
        blk = 64
    else:
        t_diag = torch.ones(*lead, p2, 1, 1, dtype=l_strict.dtype, device=l_strict.device)
        blk = 1

    while blk < p2:
        num_pairs = p2 // (2 * blk)
        t_pair = t_diag.reshape(*lead, num_pairs, 2, blk, blk)
        t11 = t_pair[..., 0, :, :]
        t22 = t_pair[..., 1, :, :]
        lv = l_work.reshape(*lead, num_pairs, 2, blk, num_pairs, 2, blk)
        lv_d = lv.diagonal(offset=0, dim1=-6, dim2=-3)
        l21 = lv_d[..., 1, :, 0, :, :].movedim(-1, -3)
        t21 = -torch.matmul(torch.matmul(t22, l21), t11)
        z12 = torch.zeros_like(t21)
        top = torch.cat((t11, z12), dim=-1)
        bot = torch.cat((t21, t22), dim=-1)
        t_diag = torch.cat((top, bot), dim=-2)
        blk *= 2

    out = t_diag.squeeze(-3)
    return out[..., :n, :n]


@torch.no_grad()
def chunkwise_wy_channel_selective_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    w0: Optional[torch.Tensor] = None,
    chunk_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Parallel Tensor-Core Chunkwise WY scan for channel-selective Widrow-Hoff `W_fast`.

    Exact algebraic identity with sequential causal pre-write `step_pulse` (`diff < 1e-6`):
      - `q, k`: `[B, T, d_k]` unit vectors (`||k_t||_2 == 1`).
      - `v`: `[B, T, G, d_sub]` value vectors across `G` independent selective subspaces.
      - `beta`: `[B, T, G]` selective shock gates in `[0, 1]` (`0.0` on predictable vacuum!).
      - Returns `(readout [B, T, G, d_sub], w_final [B, G, d_sub, d_k])`.
    """
    bsz, seq_len, d_k = k.shape
    _, _, num_g, d_sub = v.shape
    dev = k.device

    qf = q.float()
    kf = k.float()
    vf = v.float()
    bf = beta.float()

    if w0 is None:
        w_cur = torch.zeros(bsz, num_g, d_sub, d_k, dtype=torch.float32, device=dev)
    else:
        w_cur = w0.float().clone()

    if seq_len == 0:
        return torch.zeros(bsz, 0, num_g, d_sub, dtype=v.dtype, device=dev), w_cur.to(v.dtype)

    outputs: List[torch.Tensor] = []
    n_chunks = seq_len // chunk_size
    full_len = n_chunks * chunk_size
    if n_chunks >= 1:
        tril_full = torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=dev), diagonal=-1)
        eye_full: Optional[torch.Tensor] = (
            None if dev.type in ("cuda", "mps") else torch.eye(chunk_size, dtype=torch.float32, device=dev)
        )
        for g0 in range(0, n_chunks, 16):
            g1 = min(n_chunks, g0 + 16)
            g_cnt = g1 - g0
            t0_g = g0 * chunk_size
            t1_g = g1 * chunk_size
            qc_full = qf[:, t0_g:t1_g, :].reshape(bsz, g_cnt, chunk_size, d_k)
            kc_full = kf[:, t0_g:t1_g, :].reshape(bsz, g_cnt, chunk_size, d_k)
            vc_full = vf[:, t0_g:t1_g, :, :].reshape(bsz, g_cnt, chunk_size, num_g, d_sub).permute(0, 1, 3, 2, 4)
            bc_full = bf[:, t0_g:t1_g, :].reshape(bsz, g_cnt, chunk_size, num_g).permute(0, 1, 3, 2)

            kk_t_full = torch.matmul(kc_full, kc_full.transpose(-2, -1))
            qk_t_full = torch.matmul(qc_full, kc_full.transpose(-2, -1))
            kk_lower_full = torch.where(tril_full, kk_t_full, 0.0)
            qk_lower_full = torch.where(tril_full, qk_t_full, 0.0)
            del kk_t_full, qk_t_full
            l_mat_full = bc_full.unsqueeze(-1) * kk_lower_full.unsqueeze(2)  # [B, g_cnt, G, C, C]
            del kk_lower_full
            if dev.type in ("cuda", "mps"):
                m_inv_full: Optional[torch.Tensor] = _fast_block_unit_tril_inv(l_mat_full)
                l_grp: Optional[torch.Tensor] = None
                del l_mat_full
            else:
                m_inv_full = None
                l_grp = l_mat_full

            for c_i in range(g_cnt):
                qc = qc_full[:, c_i]       # [B, C, d_k]
                kc = kc_full[:, c_i]       # [B, C, d_k]
                vc_g = vc_full[:, c_i]     # [B, G, C, d_sub]
                bc_g = bc_full[:, c_i]     # [B, G, C]
                qk_lower = qk_lower_full[:, c_i]  # [B, C, C]

                kw0 = torch.matmul(kc.unsqueeze(1), w_cur.transpose(-2, -1))
                rhs = bc_g.unsqueeze(-1) * (vc_g - kw0)
                if dev.type == "cpu":
                    assert eye_full is not None and l_grp is not None
                    u_g = torch.linalg.solve_triangular(eye_full + l_grp[:, c_i], rhs, upper=False, unitriangular=True)
                else:
                    assert m_inv_full is not None
                    u_g = torch.matmul(m_inv_full[:, c_i], rhs)

                qw0 = torch.matmul(qc.unsqueeze(1), w_cur.transpose(-2, -1))
                o_g = qw0 + torch.matmul(qk_lower.unsqueeze(1), u_g)
                outputs.append(o_g.permute(0, 2, 1, 3))
                w_cur = w_cur + torch.matmul(u_g.transpose(-2, -1), kc.unsqueeze(1))
            del qc_full, kc_full, vc_full, bc_full, qk_lower_full, m_inv_full, l_grp

    if seq_len > full_len:
        clen = seq_len - full_len
        qc = qf[:, full_len:seq_len, :]
        kc = kf[:, full_len:seq_len, :]
        vc = vf[:, full_len:seq_len, :, :]
        bc = bf[:, full_len:seq_len, :]

        kk_t = torch.matmul(kc, kc.transpose(-2, -1))
        qk_t = torch.matmul(qc, kc.transpose(-2, -1))
        tril_strict = torch.tril(torch.ones(clen, clen, dtype=torch.bool, device=dev), diagonal=-1)
        kk_lower = torch.where(tril_strict, kk_t, 0.0)
        qk_lower = torch.where(tril_strict, qk_t, 0.0)

        l_mat = bc.permute(0, 2, 1).unsqueeze(-1) * kk_lower.unsqueeze(1)
        vc_g = vc.permute(0, 2, 1, 3)
        kw0 = torch.matmul(kc.unsqueeze(1), w_cur.transpose(-2, -1))
        rhs = bc.permute(0, 2, 1).unsqueeze(-1) * (vc_g - kw0)

        if dev.type == "cpu":
            eye_c = torch.eye(clen, dtype=torch.float32, device=dev)
            u_g = torch.linalg.solve_triangular(eye_c + l_mat, rhs, upper=False, unitriangular=True)
        else:
            u_g = torch.matmul(_fast_block_unit_tril_inv(l_mat), rhs)

        qw0 = torch.matmul(qc.unsqueeze(1), w_cur.transpose(-2, -1))
        o_g = qw0 + torch.matmul(qk_lower.unsqueeze(1), u_g)
        outputs.append(o_g.permute(0, 2, 1, 3))
        w_cur = w_cur + torch.matmul(u_g.transpose(-2, -1), kc.unsqueeze(1))

    readout = (outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)).to(v.dtype)
    return readout, w_cur.to(v.dtype)


_BUCKET_POLE_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}


def build_spherical_hash_bucket_poles(
    num_buckets: int,
    d_key: int,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Builds `num_buckets` deterministic orthonormal Hadamard spherical poles `P_hash [B_h, d_key]`.

    Zero learned parameters, zero container bytes, exact `<p_a, p_b> == 0` orthogonality (`a != b`)
    whenever `num_buckets < largest_pow2(d_key)`.
    """
    dev_obj = torch.device(device)
    cache_key = (int(num_buckets), int(d_key), str(dev_obj))
    cached = _BUCKET_POLE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    p2 = 1
    while (p2 * 2) <= d_key:
        p2 *= 2
    if num_buckets >= p2:
        raise ValueError(f"num_buckets ({num_buckets}) must be < largest power-of-2 <= d_key ({p2})")

    h_mat = torch.ones((1, 1), dtype=torch.float32, device=dev_obj)
    while h_mat.shape[0] < p2:
        top = torch.cat((h_mat, h_mat), dim=1)
        bot = torch.cat((h_mat, -h_mat), dim=1)
        h_mat = torch.cat((top, bot), dim=0)

    # Skip row 0 (all-ones) so every bucket pole is zero-mean balanced; permute columns deterministically
    perm_t = (torch.arange(p2, device=dev_obj, dtype=torch.int64) * 37 + 11) % p2
    poles_p2 = h_mat[1 : num_buckets + 1][:, perm_t] / math.sqrt(float(p2))  # [B_h, p2], exact orthonormal!
    if d_key > p2:
        poles_dev = torch.zeros(num_buckets, d_key, dtype=torch.float32, device=dev_obj)
        poles_dev[:, :p2] = poles_p2
    else:
        poles_dev = poles_p2.contiguous()

    _BUCKET_POLE_CACHE[cache_key] = poles_dev
    return poles_dev


def _orient_subspace_basis(mat: torch.Tensor, d_k: int) -> Optional[torch.Tensor]:
    """Normalizes a 1D/2D basis tensor to `[d_k, R]` float32 on device (`0` host syncs)."""
    if mat.numel() == 0:
        return None
    m = mat.detach().float()
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    if m.ndim == 1:
        return m.unsqueeze(1) if m.shape[0] == d_k else None
    if m.ndim == 2:
        if m.shape[0] == d_k:
            return m
        if m.shape[1] == d_k:
            return m.T
    return None


def _apply_behrens_scharf_query_clean(
    qf: torch.Tensor,
    k_m: torch.Tensor,
    b_valid: torch.Tensor,
    oblique_projector: Optional[BiorthogonalObliqueProjector] = None,
    jammer_basis: Optional[torch.Tensor] = None,
    signal_prior_basis: Optional[torch.Tensor] = None,
    oblique_ridge: float = 1e-4,
) -> torch.Tensor:
    """Applies Behrens-Scharf oblique projection `P_biorth = I - U_J U_tilde_J^T` to queries `qf [B, L, d_k]`."""
    bsz, _, d_k = qf.shape
    eff_ridge = max(1e-6, float(oblique_ridge)) if math.isfinite(oblique_ridge) else 1e-4

    if oblique_projector is not None:
        if (
            oblique_projector.basis_u_j.shape[0] == d_k
            and oblique_projector.basis_u_j.shape[1] > 0
        ):
            uj = oblique_projector.basis_u_j.to(device=qf.device, dtype=qf.dtype)
            ut = oblique_projector.dual_u_tilde_j.to(device=qf.device, dtype=qf.dtype)
            ok = torch.isfinite(uj).all() & torch.isfinite(ut).all()
            proj_q = qf - torch.matmul(torch.matmul(qf, ut), uj.T)
            return torch.where(ok, proj_q, qf)
        return qf

    if jammer_basis is None:
        return qf

    if jammer_basis.ndim == 3 and jammer_basis.shape[0] == bsz:
        jb_list = [jammer_basis[b] for b in range(bsz)]
    elif jammer_basis.ndim in (1, 2):
        jb_list = [jammer_basis for _ in range(bsz)]
    else:
        return qf

    if signal_prior_basis is not None and signal_prior_basis.ndim == 3 and signal_prior_basis.shape[0] == bsz:
        sp_list: Optional[List[Optional[torch.Tensor]]] = [signal_prior_basis[b] for b in range(bsz)]
    elif signal_prior_basis is not None:
        sp_list = [signal_prior_basis for _ in range(bsz)]
    else:
        sp_list = None

    cleaned: List[torch.Tensor] = []
    for b in range(bsz):
        qb = qf[b : b + 1]
        uj_in = _orient_subspace_basis(jb_list[b], d_k)
        if uj_in is None:
            cleaned.append(qb)
            continue
        has_uj = torch.isfinite(uj_in).all() & (uj_in.abs().amax() > 0.0)
        us_in: Optional[torch.Tensor] = None
        if sp_list is not None and sp_list[b] is not None:
            us_in = _orient_subspace_basis(sp_list[b], d_k)  # type: ignore[arg-type]
        if us_in is None:
            valid_k_masked = k_m[b].detach().float() * b_valid[b].unsqueeze(-1).float()
            us_in = torch.where(torch.isfinite(valid_k_masked), valid_k_masked, torch.zeros_like(valid_k_masked)).T
        with torch.no_grad():
            proj = BiorthogonalObliqueProjector(
                interference_basis=uj_in.to(device=qf.device),
                signal_prior_basis=us_in.to(device=qf.device),
                ridge_lambda=eff_ridge,
            )
            uj = proj.basis_u_j.to(device=qf.device, dtype=qf.dtype)
            ut = proj.dual_u_tilde_j.to(device=qf.device, dtype=qf.dtype)
            if uj.shape[1] > 0:
                ok = has_uj & torch.isfinite(uj).all() & torch.isfinite(ut).all()
                qb_proj = qb - torch.matmul(torch.matmul(qb, ut), uj.T)
                qb = torch.where(ok, qb_proj, qb)
        cleaned.append(qb)
    return torch.cat(cleaned, dim=0)


def biorthogonal_shock_bank_read(
    q_vecs: torch.Tensor,
    b_keys: torch.Tensor,
    b_vals: torch.Tensor,
    b_valid: torch.Tensor,
    horizon_kappa: torch.Tensor,
    ridge_lambda: float = 0.04,
    num_buckets: int = 1,
    probe_buckets: int = 4,
    jammer_basis: Optional[torch.Tensor] = None,
    signal_prior_basis: Optional[torch.Tensor] = None,
    oblique_projector: Optional[BiorthogonalObliqueProjector] = None,
    oblique_ridge: float = 1e-4,
    q_precleaned: bool = False,
) -> torch.Tensor:
    """Biorthogonal Dual Shock Readout (`K_tilde = (K K^T + lam I)^{-1} K` -> `K_tilde K^T ≈ I_M`).

    When `num_buckets > 1`, partitions `M = num_buckets * M_sub` slots across deterministic orthonormal
    spherical Hadamard octants so each bucket solves a full-rank `[M_sub x M_sub]` (`M_sub <= d_key`)
    SPD Gram system even when total capacity `M >> d_key` (e.g. `512` slots in `d_key = 128`!).
    Optionally applies Behrens-Scharf oblique jammer nulling (`P_biorth = I - U_J U_tilde_J^T`)
    via `oblique_projector` or `(jammer_basis, signal_prior_basis)` before readout.
    """
    bsz, q_len, d_k = q_vecs.shape
    m_slots = b_keys.shape[1]
    d_bus = b_vals.shape[-1]

    def _zero_readout() -> torch.Tensor:
        return torch.zeros(bsz, q_len, d_bus, dtype=b_vals.dtype, device=q_vecs.device)

    if bsz == 0 or q_len == 0 or m_slots == 0:
        return _zero_readout()

    if b_valid.device.type == "cpu" and not bool(b_valid.any().item()):
        return _zero_readout()

    bval_3d = b_valid.unsqueeze(-1)
    val_f = b_valid.float()  # [B, M]
    k_m_raw = torch.where(bval_3d, b_keys.float(), torch.zeros_like(b_keys, dtype=torch.float32))
    k_m = _unit_clamp_hi_2e(k_m_raw)
    v_m = torch.where(bval_3d, b_vals.float(), torch.zeros_like(b_vals, dtype=torch.float32))
    if q_precleaned:
        qf = q_vecs.float()
    else:
        qf = _unit_clamp_hi_2e(q_vecs.float())
        if oblique_projector is not None or jammer_basis is not None:
            qf = _apply_behrens_scharf_query_clean(
                qf=qf,
                k_m=k_m,
                b_valid=b_valid,
                oblique_projector=oblique_projector,
                jammer_basis=jammer_basis,
                signal_prior_basis=signal_prior_basis,
                oblique_ridge=oblique_ridge,
            )
            qf = _unit_clamp_hi_2e(qf)
    kap = horizon_kappa.float().clamp(0.15, 0.88)

    if num_buckets > 1 and m_slots >= num_buckets and (m_slots % num_buckets == 0):
        m_sub = m_slots // num_buckets
        raw_cos_b = torch.matmul(qf, k_m.transpose(-2, -1)).view(bsz, q_len, num_buckets, m_sub)  # [B, L, B_h, M_sub]
        val_b = b_valid.view(bsz, 1, num_buckets, m_sub)
        masked_cos_b = torch.where(val_b, raw_cos_b, torch.full_like(raw_cos_b, -1.0))
        max_cos_b = masked_cos_b.amax(dim=-1, keepdim=True)  # [B, L, B_h, 1]
        # Per-bucket C^1 spherical horizon gate: buckets with no resonant key stay EXACT `0.000000`
        # (eliminating cross-bucket dual-key noise AND achieving 100% Voronoi boundary recall!)
        if kap.ndim == 0:
            kap_b = kap
        elif kap.ndim == 1:
            if kap.shape[0] == 1:
                kap_b = kap.view(1, 1, 1, 1)
            elif kap.shape[0] == bsz:
                kap_b = kap.view(bsz, 1, 1, 1)
            elif kap.shape[0] == num_buckets:
                kap_b = kap.view(1, 1, num_buckets, 1)
            elif kap.shape[0] == q_len:
                kap_b = kap.view(1, q_len, 1, 1)
            else:
                kap_b = kap
        elif kap.ndim == 2:
            # Note: 2D `[B, k]` when `q_len == num_buckets` resolves to `[B, q_len, 1, 1]`;
            # callers needing per-bucket `horizon_kappa` when `q_len == num_buckets` should pass 3D `[B, 1, num_buckets]`.
            if kap.shape[1] == num_buckets and kap.shape[1] != 1 and kap.shape[1] != q_len:
                kap_b = kap.view(kap.shape[0], 1, num_buckets, 1)
            else:
                kap_b = kap.unsqueeze(-1).unsqueeze(-1)
        elif kap.ndim == 3:
            kap_b = kap.unsqueeze(-1)
        else:
            kap_b = kap
        hor_gate_b = (2.0 * c1_spherical_cap_resonance(max_cos_b.clamp(max=1e8), kap_b)).clamp(0.0, 1.0)  # [B, L, B_h, 1]
        if q_vecs.device.type == "cpu" and float(hor_gate_b.max().item()) <= 0.0:
            return _zero_readout()

        k_b = k_m.view(bsz, num_buckets, m_sub, d_k)
        eye_sub = torch.eye(m_sub, dtype=torch.float32, device=q_vecs.device)
        gram_b_raw = torch.matmul(k_b, k_b.transpose(-2, -1))
        diag_b = gram_b_raw.detach().diagonal(dim1=-2, dim2=-1)
        ridge_b = torch.where(diag_b > 1e3, torch.maximum(diag_b * 1e-5, diag_b.new_full(diag_b.shape, float(ridge_lambda))), float(ridge_lambda))
        gram_b = gram_b_raw + torch.diag_embed(ridge_b)  # [B, B_h, M_sub, M_sub]
        if gram_b.device.type in ("cuda", "mps"):
            gram_inv_b = _halley_spd_inv_direct(gram_b, eye_sub, n_steps=7)
            dual_k_b = torch.matmul(gram_inv_b, k_b)
        else:
            dual_k_b = torch.linalg.solve(gram_b, k_b)
        dual_k_flat = dual_k_b.reshape(bsz, m_slots, d_k) * val_f.unsqueeze(-1)
        alpha_b = torch.matmul(qf, dual_k_flat.transpose(-2, -1)).view(bsz, q_len, num_buckets, m_sub)
        alpha_gated = (hor_gate_b * alpha_b.clamp(0.0, 1.5) * val_b.float()).reshape(bsz, q_len, m_slots)
        out = torch.matmul(alpha_gated, v_m)
        return out.to(b_vals.dtype)

    raw_cos = torch.matmul(qf, k_m.transpose(-2, -1))  # [B, L, M]
    masked_cos = torch.where(b_valid.unsqueeze(1), raw_cos, torch.full_like(raw_cos, -1.0))
    max_cos = masked_cos.amax(dim=-1, keepdim=True)  # [B, L, 1]
    if kap.ndim == 0:
        kap_s = kap
    elif kap.ndim == 1:
        if kap.shape[0] == 1:
            kap_s = kap.view(1, 1, 1)
        elif kap.shape[0] == bsz:
            kap_s = kap.view(bsz, 1, 1)
        elif kap.shape[0] == q_len:
            kap_s = kap.view(1, q_len, 1)
        else:
            kap_s = kap
    elif kap.ndim == 2:
        kap_s = kap.unsqueeze(-1)
    else:
        kap_s = kap
    hor_gate = (2.0 * c1_spherical_cap_resonance(max_cos.clamp(max=1e8), kap_s)).clamp(0.0, 1.0)  # [B, L, 1]
    if q_vecs.device.type == "cpu" and float(hor_gate.max().item()) <= 0.0:
        return _zero_readout()

    eye_m = torch.eye(m_slots, dtype=torch.float32, device=q_vecs.device).unsqueeze(0)
    gram_raw = torch.matmul(k_m, k_m.transpose(-2, -1))
    diag_m = gram_raw.detach().diagonal(dim1=-2, dim2=-1)
    ridge_m = torch.where(diag_m > 1e3, torch.maximum(diag_m * 1e-5, diag_m.new_full(diag_m.shape, float(ridge_lambda))), float(ridge_lambda))
    gram = gram_raw + torch.diag_embed(ridge_m)  # [B, M, M]
    raw_rhs = (raw_cos * val_f.unsqueeze(1)).transpose(-2, -1)  # [B, M, L]
    if gram.device.type in ("cuda", "mps"):
        gram_inv = _halley_spd_inv_direct(gram, eye_m, n_steps=8)
        alpha = torch.matmul(gram_inv, raw_rhs).transpose(-2, -1)
    else:
        alpha = torch.linalg.solve(gram, raw_rhs).transpose(-2, -1)  # [B, L, M]
    alpha_pos = alpha.clamp(0.0, 1.5) * val_f.unsqueeze(1)
    out = hor_gate * torch.matmul(alpha_pos, v_m)
    return out.to(b_vals.dtype)


@torch.no_grad()
def biorthogonal_shock_bank_insert_step_(
    b_keys: torch.Tensor,
    b_vals: torch.Tensor,
    b_sal: torch.Tensor,
    b_valid: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    sal_new: torch.Tensor,
    write_thresh: float = 0.22,
    b_idx: Optional[torch.Tensor] = None,
    idx_new: Optional[torch.Tensor] = None,
    num_buckets: int = 1,
    cand_ok_pre: Optional[torch.Tensor] = None,
    b_scores_pre: Optional[torch.Tensor] = None,
) -> None:
    """Vectorized `O(1)` Biorthogonal Shock Bank strict Top-M heap update (`0` `.item()` GPU syncs!)."""
    bsz, m_slots, d_k = b_keys.shape
    d_v = b_vals.shape[-1]
    if cand_ok_pre is not None:
        cand_ok = cand_ok_pre
    else:
        k_norm2 = (k_new * k_new).sum(dim=-1)  # [B]
        cand_ok = (sal_new > write_thresh) & (k_norm2 >= 0.25)  # [B]

    if num_buckets > 1 and m_slots >= num_buckets and (m_slots % num_buckets == 0):
        m_sub = m_slots // num_buckets
        if b_scores_pre is not None:
            b_scores = b_scores_pre
        else:
            p_hash = build_spherical_hash_bucket_poles(num_buckets, d_k, b_keys.device)  # [B_h, d_k]
            b_scores = torch.matmul(k_new.float(), p_hash.T)  # [B, B_h]
        b_primary = b_scores.argmax(dim=-1)  # [B]

        # 1. Global dedup across all slots (handles spilled shocks without duplicating!)
        sims_all = torch.matmul(b_keys.float(), k_new.float().unsqueeze(-1)).squeeze(-1)  # [B, M]
        sims_all_valid = torch.where(b_valid, sims_all, torch.full_like(sims_all, -2.0))
        max_sim_all, max_idx_all = torch.max(sims_all_valid, dim=-1)
        is_dedup = b_valid.any(dim=-1) & (max_sim_all > 0.92)

        # 2. Home bucket check + nearest-bucket empty-slot overflow spill (never evicts while empty slots exist!)
        bval_sub = (
            b_valid.view(bsz, num_buckets, m_sub)
            .gather(1, b_primary.view(bsz, 1, 1).expand(bsz, 1, m_sub))
            .squeeze(1)
        )
        bs_sub = (
            b_sal.view(bsz, num_buckets, m_sub)
            .gather(1, b_primary.view(bsz, 1, 1).expand(bsz, 1, m_sub))
            .squeeze(1)
        )
        eff_sal_home = torch.where(bval_sub, bs_sub, torch.full_like(bs_sub, -1.0))
        min_sal_home, min_local_home = torch.min(eff_sal_home, dim=-1)
        home_has_empty = (~bval_sub).any(dim=-1)
        home_idx = b_primary * m_sub + min_local_home

        # Nearest-pole empty slot across the bank when home bucket is full (`~b_valid` globally)
        slot_bkt_scores = b_scores.unsqueeze(-1).expand(bsz, num_buckets, m_sub).reshape(bsz, m_slots)
        spill_scores = torch.where(~b_valid, slot_bkt_scores, torch.full_like(slot_bkt_scores, -1e9))
        spill_idx = spill_scores.argmax(dim=-1)
        global_has_empty = (~b_valid).any(dim=-1)

        # Full-bank eviction fallback (when all M slots are occupied)
        eff_sal_all = torch.where(b_valid, b_sal, torch.full_like(b_sal, -1.0))
        min_sal_all, min_idx_all = torch.min(eff_sal_all, dim=-1)
        evict_home = sal_new > (min_sal_home + 1e-6)
        evict_all = sal_new > (min_sal_all + 1e-6)
        evict_idx = torch.where(evict_home, home_idx, min_idx_all)

        can_evict = global_has_empty | evict_home | evict_all
        write_idx = torch.where(home_has_empty, home_idx, torch.where(global_has_empty, spill_idx, evict_idx))
        do_write = cand_ok & (is_dedup | can_evict)
        target_idx = torch.where(is_dedup, max_idx_all, write_idx)
    else:
        sims = torch.matmul(b_keys.float(), k_new.float().unsqueeze(-1)).squeeze(-1)  # [B, M]
        sims_valid = torch.where(b_valid, sims, torch.full_like(sims, -2.0))
        max_sim, max_idx = torch.max(sims_valid, dim=-1)  # [B]
        is_dedup = b_valid.any(dim=-1) & (max_sim > 0.92)  # [B]

        eff_sal = torch.where(b_valid, b_sal, torch.full_like(b_sal, -1.0))
        min_sal, min_idx = torch.min(eff_sal, dim=-1)  # [B]
        min_slot_valid = b_valid.gather(1, min_idx.unsqueeze(1)).squeeze(1)
        can_evict = (~min_slot_valid) | (sal_new > (min_sal + 1e-6))

        do_write = cand_ok & (is_dedup | can_evict)
        target_idx = torch.where(is_dedup, max_idx, min_idx)  # [B]

    t_idx_1 = target_idx.unsqueeze(1)
    dw_1 = do_write.unsqueeze(1)
    dw_k = dw_1.unsqueeze(-1)
    old_k = b_keys.gather(1, t_idx_1.unsqueeze(-1).expand(bsz, 1, d_k))
    b_keys.scatter_(
        1,
        t_idx_1.unsqueeze(-1).expand(bsz, 1, d_k),
        torch.where(dw_k, k_new.unsqueeze(1).to(b_keys.dtype), old_k),
    )
    old_v = b_vals.gather(1, t_idx_1.unsqueeze(-1).expand(bsz, 1, d_v))
    b_vals.scatter_(
        1,
        t_idx_1.unsqueeze(-1).expand(bsz, 1, d_v),
        torch.where(dw_k, v_new.unsqueeze(1).to(b_vals.dtype), old_v),
    )
    old_sal_at_t = b_sal.gather(1, t_idx_1)
    new_sal_val = torch.where(is_dedup.unsqueeze(1), torch.maximum(sal_new.unsqueeze(1), old_sal_at_t), sal_new.unsqueeze(1))
    b_sal.scatter_(1, t_idx_1, torch.where(dw_1, new_sal_val, old_sal_at_t))
    old_val = b_valid.gather(1, t_idx_1)
    b_valid.scatter_(1, t_idx_1, old_val | dw_1)
    if b_idx is not None and idx_new is not None:
        old_bi = b_idx.gather(1, t_idx_1)
        b_idx.scatter_(1, t_idx_1, torch.where(dw_1, idx_new.unsqueeze(1).to(b_idx.dtype), old_bi))


@torch.no_grad()
def biorthogonal_shock_bank_insert_batch_(
    b_keys: torch.Tensor,
    b_vals: torch.Tensor,
    b_sal: torch.Tensor,
    b_valid: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    sal_seq: torch.Tensor,
    write_thresh: float = 0.22,
    b_idx: Optional[torch.Tensor] = None,
    idx_seq: Optional[torch.Tensor] = None,
    num_buckets: int = 1,
    cand_ok_pre: Optional[torch.Tensor] = None,
    b_scores_pre: Optional[torch.Tensor] = None,
) -> None:
    """Vectorized multi-bucket Top-M sequence insertion (`[B, K, ...]`, `8x-16x` fewer launches, `0` syncs!)."""
    bsz: int = int(b_keys.shape[0])
    m_slots: int = int(b_keys.shape[1])
    d_k: int = int(b_keys.shape[2])
    d_v: int = int(b_vals.shape[-1])
    n_cand: int = int(k_seq.shape[1])
    if bsz == 0 or m_slots == 0 or n_cand == 0:
        return
    dev = b_keys.device
    if n_cand == 1:
        idx_0: Optional[torch.Tensor] = (
            idx_seq[:, 0]
            if idx_seq is not None
            else (torch.zeros((bsz,), dtype=torch.long, device=dev) if b_idx is not None else None)
        )
        biorthogonal_shock_bank_insert_step_(
            b_keys,
            b_vals,
            b_sal,
            b_valid,
            k_seq[:, 0, :],
            v_seq[:, 0, :],
            sal_seq[:, 0],
            write_thresh=write_thresh,
            b_idx=b_idx,
            idx_new=idx_0,
            num_buckets=num_buckets,
            cand_ok_pre=cand_ok_pre[:, 0] if cand_ok_pre is not None else None,
            b_scores_pre=b_scores_pre[:, 0, :] if b_scores_pre is not None else None,
        )
        return

    cand_ok = (
        cand_ok_pre
        if cand_ok_pre is not None
        else ((sal_seq > write_thresh) & ((k_seq * k_seq).sum(dim=-1) >= 0.25))
    )

    # 1. Vectorized intra-sequence near-duplicate collapse (`cos > 0.92`, 1 batched GEMM + pointer jumping)
    kf = k_seq.float()
    gram_kk = torch.matmul(kf, kf.transpose(-2, -1))
    idx_k = torch.arange(n_cand, device=dev, dtype=torch.long)
    idx_k_2d = idx_k.unsqueeze(0).expand(bsz, n_cand)
    causal_strict = (idx_k.unsqueeze(1) < idx_k.unsqueeze(0)).unsqueeze(0)
    match_mask = causal_strict & cand_ok.unsqueeze(2) & cand_ok.unsqueeze(1) & (gram_kk > 0.92)
    first_i_cand = torch.where(match_mask, idx_k.view(1, n_cand, 1).expand(bsz, n_cand, n_cand), n_cand)
    parent_idx = torch.minimum(first_i_cand.amin(dim=1), idx_k_2d)
    jump: int = 1
    while jump < n_cand:
        parent_idx = parent_idx.gather(1, parent_idx)
        jump <<= 1
    is_root = cand_ok & (parent_idx == idx_k_2d)

    last_j_f = idx_k_2d.to(torch.float32).clone()
    src_j_f = torch.where(cand_ok, idx_k_2d.to(torch.float32), torch.zeros_like(last_j_f))
    last_j_f.scatter_reduce_(1, parent_idx, src_j_f, reduce="amax", include_self=True)
    last_j = last_j_f.to(torch.long).clamp(0, n_cand - 1)

    merged_sal = sal_seq.float().clone()
    src_sal = torch.where(cand_ok, sal_seq.float(), torch.full_like(merged_sal, -3.0))
    merged_sal.scatter_reduce_(1, parent_idx, src_sal, reduce="amax", include_self=True)

    k_m = k_seq.gather(1, last_j.unsqueeze(-1).expand(bsz, n_cand, d_k))
    v_m = v_seq.gather(1, last_j.unsqueeze(-1).expand(bsz, n_cand, d_v))
    idx_base = idx_seq if idx_seq is not None else idx_k_2d
    idx_m = idx_base.gather(1, last_j)

    # 2. Vectorized deduplication against existing valid bank slots (`cos > 0.92`, 1 batched GEMM on root arrival key)
    sims_bk = torch.maximum(
        torch.matmul(b_keys.float(), kf.transpose(-2, -1)),
        torch.matmul(b_keys.float(), k_m.float().transpose(-2, -1)),
    )
    sims_bk_val = torch.where(b_valid.unsqueeze(-1), sims_bk, torch.full_like(sims_bk, -2.0))
    max_sim_bk, match_slot = sims_bk_val.max(dim=1)
    is_bk_dedup = is_root & b_valid.any(dim=-1, keepdim=True) & (max_sim_bk > 0.92)

    latest_dedup_f = torch.full((bsz, m_slots), -1.0, dtype=torch.float32, device=dev)
    dedup_j_src = torch.where(is_bk_dedup, idx_k_2d.to(torch.float32), torch.full((bsz, n_cand), -1.0, dtype=torch.float32, device=dev))
    latest_dedup_f.scatter_reduce_(1, match_slot, dedup_j_src, reduce="amax", include_self=True)
    slot_hit = latest_dedup_f >= 0.0
    safe_j = latest_dedup_f.clamp(min=0.0).to(torch.long).clamp(max=n_cand - 1)

    k_hit = k_m.gather(1, safe_j.unsqueeze(-1).expand(bsz, m_slots, d_k)).to(b_keys.dtype)
    v_hit = v_m.gather(1, safe_j.unsqueeze(-1).expand(bsz, m_slots, d_v)).to(b_vals.dtype)
    b_keys.copy_(torch.where(slot_hit.unsqueeze(-1), k_hit, b_keys))
    b_vals.copy_(torch.where(slot_hit.unsqueeze(-1), v_hit, b_vals))

    dedup_sal_src = torch.where(is_bk_dedup, merged_sal, torch.full((bsz, n_cand), -3.0, dtype=torch.float32, device=dev))
    max_dedup_sal = b_sal.float().clone()
    max_dedup_sal.scatter_reduce_(1, match_slot, dedup_sal_src, reduce="amax", include_self=True)
    b_sal.copy_(torch.where(slot_hit, max_dedup_sal.to(b_sal.dtype), b_sal))
    if b_idx is not None:
        idx_hit = idx_m.gather(1, safe_j).to(b_idx.dtype)
        b_idx.copy_(torch.where(slot_hit, idx_hit, b_idx))

    rem_ok = is_root & (~is_bk_dedup)

    # 3. Parallel multi-bucket `[B, H_bkt, m_sub]` Top-`m_sub` update (`0` loops across buckets!)
    use_buckets: bool = num_buckets > 1 and m_slots >= num_buckets and (m_slots % num_buckets == 0)
    if not use_buckets:
        old_sc = torch.where(b_valid, b_sal.float() + 1e-6, torch.full_like(b_sal.float(), -1.5))
        new_sc = torch.where(rem_ok, merged_sal, torch.full_like(merged_sal, -3.0))
        comb_sc = torch.cat((old_sc, new_sc), dim=1)
        _, keep_m = torch.topk(comb_sc, k=m_slots, dim=1)
        comb_k = torch.cat((b_keys, k_m.to(b_keys.dtype)), dim=1)
        comb_v = torch.cat((b_vals, v_m.to(b_vals.dtype)), dim=1)
        comb_s = torch.cat((b_sal, merged_sal.to(b_sal.dtype)), dim=1)
        comb_val = torch.cat((b_valid, rem_ok), dim=1)
        b_keys.copy_(comb_k.gather(1, keep_m.unsqueeze(-1).expand(bsz, m_slots, d_k)))
        b_vals.copy_(comb_v.gather(1, keep_m.unsqueeze(-1).expand(bsz, m_slots, d_v)))
        b_sal.copy_(comb_s.gather(1, keep_m))
        b_valid.copy_(comb_val.gather(1, keep_m))
        if b_idx is not None:
            comb_bi = torch.cat((b_idx, idx_m.to(b_idx.dtype)), dim=1)
            b_idx.copy_(comb_bi.gather(1, keep_m))
        return

    h_bkt: int = int(num_buckets)
    m_sub: int = m_slots // h_bkt
    if b_scores_pre is not None:
        b_scores = b_scores_pre.float()
    else:
        p_hash = build_spherical_hash_bucket_poles(h_bkt, d_k, dev)
        b_scores = torch.matmul(kf, p_hash.T)
    b_primary = b_scores.argmax(dim=-1)  # [B, K]

    k_bkt: int = min(n_cand, m_sub)
    bkt_ids = torch.arange(h_bkt, device=dev, dtype=torch.long).view(1, 1, h_bkt)
    in_bkt = rem_ok.unsqueeze(-1) & (b_primary.unsqueeze(-1) == bkt_ids)
    cand_bkt_sc = torch.where(
        in_bkt,
        merged_sal.unsqueeze(-1).expand(bsz, n_cand, h_bkt),
        torch.full((bsz, n_cand, h_bkt), -3.0, dtype=torch.float32, device=dev),
    )
    top_c_sc_kh, top_c_j_kh = torch.topk(cand_bkt_sc, k=k_bkt, dim=1)
    top_c_sc = top_c_sc_kh.transpose(1, 2).contiguous()  # [B, H, k_bkt]
    top_c_j = top_c_j_kh.transpose(1, 2).contiguous()    # [B, H, k_bkt]
    top_c_val = top_c_sc > -2.5

    flat_cj = top_c_j.reshape(bsz, h_bkt * k_bkt)
    cand_k_b = k_m.gather(1, flat_cj.unsqueeze(-1).expand(bsz, h_bkt * k_bkt, d_k)).to(b_keys.dtype).reshape(bsz, h_bkt, k_bkt, d_k)
    cand_v_b = v_m.gather(1, flat_cj.unsqueeze(-1).expand(bsz, h_bkt * k_bkt, d_v)).to(b_vals.dtype).reshape(bsz, h_bkt, k_bkt, d_v)
    cand_s_b = merged_sal.gather(1, flat_cj).to(b_sal.dtype).reshape(bsz, h_bkt, k_bkt)

    bk_b = b_keys.view(bsz, h_bkt, m_sub, d_k)
    bv_b = b_vals.view(bsz, h_bkt, m_sub, d_v)
    bs_b = b_sal.view(bsz, h_bkt, m_sub)
    bval_b = b_valid.view(bsz, h_bkt, m_sub)

    old_b_sc = torch.where(bval_b, bs_b.float() + 1e-6, torch.full_like(bs_b.float(), -1.5))
    comb_b_sc = torch.cat((old_b_sc, top_c_sc), dim=2)  # [B, H, m_sub + k_bkt]
    _, keep_b = torch.topk(comb_b_sc, k=m_sub, dim=2)

    comb_b_k = torch.cat((bk_b, cand_k_b), dim=2)
    comb_b_v = torch.cat((bv_b, cand_v_b), dim=2)
    comb_b_s = torch.cat((bs_b, cand_s_b), dim=2)
    comb_b_val = torch.cat((bval_b, top_c_val), dim=2)

    b_keys.copy_(comb_b_k.gather(2, keep_b.unsqueeze(-1).expand(bsz, h_bkt, m_sub, d_k)).reshape(bsz, m_slots, d_k))
    b_vals.copy_(comb_b_v.gather(2, keep_b.unsqueeze(-1).expand(bsz, h_bkt, m_sub, d_v)).reshape(bsz, m_slots, d_v))
    b_sal.copy_(comb_b_s.gather(2, keep_b).reshape(bsz, m_slots))
    b_valid.copy_(comb_b_val.gather(2, keep_b).reshape(bsz, m_slots))
    if b_idx is not None:
        cand_bi_b = idx_m.gather(1, flat_cj).to(b_idx.dtype).reshape(bsz, h_bkt, k_bkt)
        comb_b_bi = torch.cat((b_idx.view(bsz, h_bkt, m_sub), cand_bi_b), dim=2)
        b_idx.copy_(comb_b_bi.gather(2, keep_b).reshape(bsz, m_slots))

    # 4. Nearest-pole empty-slot overflow spill & global eviction polish (`<= 8` steps vs `128`)
    kept_is_new = keep_b >= m_sub
    kept_loc = (keep_b - m_sub).clamp(0, max(0, k_bkt - 1))
    kept_j = top_c_j.gather(2, kept_loc)
    kept_valid_new = kept_is_new & top_c_val.gather(2, kept_loc)
    placed_f = torch.zeros((bsz, n_cand), dtype=torch.float32, device=dev)
    placed_f.scatter_reduce_(
        1,
        kept_j.reshape(bsz, m_slots),
        kept_valid_new.reshape(bsz, m_slots).float(),
        reduce="amax",
        include_self=True,
    )
    spill_ok = rem_ok & (placed_f < 0.5)
    n_spill: int = min(n_cand, 8)
    spill_sc = torch.where(spill_ok, merged_sal, torch.full_like(merged_sal, -3.0))
    _, spill_top_j = torch.topk(spill_sc, k=n_spill, dim=1)
    spill_j_sorted, _ = torch.sort(spill_top_j, dim=1)
    sp_k = k_m.gather(1, spill_j_sorted.unsqueeze(-1).expand(bsz, n_spill, d_k))
    sp_v = v_m.gather(1, spill_j_sorted.unsqueeze(-1).expand(bsz, n_spill, d_v))
    sp_s = merged_sal.gather(1, spill_j_sorted)
    sp_ok = spill_ok.gather(1, spill_j_sorted)
    sp_bsc = b_scores.gather(1, spill_j_sorted.unsqueeze(-1).expand(bsz, n_spill, h_bkt))
    sp_bi = idx_m.gather(1, spill_j_sorted) if b_idx is not None else None
    for s_step in range(n_spill):
        biorthogonal_shock_bank_insert_step_(
            b_keys,
            b_vals,
            b_sal,
            b_valid,
            sp_k[:, s_step, :],
            sp_v[:, s_step, :],
            sp_s[:, s_step],
            write_thresh=write_thresh,
            b_idx=b_idx,
            idx_new=sp_bi[:, s_step] if sp_bi is not None else None,
            num_buckets=h_bkt,
            cand_ok_pre=sp_ok[:, s_step],
            b_scores_pre=sp_bsc[:, s_step, :],
        )


def sliding_ring_spherical_cap_read(
    q_ring: torch.Tensor,
    ring_keys_prev: torch.Tensor,
    ring_vals_prev: torch.Tensor,
    ring_valid_prev: torch.Tensor,
    k_ring: torch.Tensor,
    v_flat: torch.Tensor,
    ring_len: int,
    kap: torch.Tensor,
    tile_t: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strictly `O(T * R_ring)` causal sliding-window readout (`0` quadratic `[B, T, T]` allocations!).

    Returns `(ring_out [B, T, d_bus], new_ring_k [B, R, d_key], new_ring_v [B, R, d_bus], new_ring_val [B, R])`
    matching sequential `step_pulse` ring updates bit-for-bit across arbitrary horizons `T -> inf`.
    """
    bsz, seq_len, dk = q_ring.shape
    db = v_flat.shape[-1]
    dev = q_ring.device
    r_win = max(0, int(ring_len))

    rk_prev = ring_keys_prev.to(k_ring.dtype) if ring_keys_prev.dtype != k_ring.dtype else ring_keys_prev
    rv_prev = ring_vals_prev.to(v_flat.dtype) if ring_vals_prev.dtype != v_flat.dtype else ring_vals_prev
    rk_prev = torch.where(ring_valid_prev.unsqueeze(-1), rk_prev, torch.zeros_like(rk_prev))
    rv_prev = torch.where(ring_valid_prev.unsqueeze(-1), rv_prev, torch.zeros_like(rv_prev))

    if r_win <= 0 or seq_len <= 0:
        ring_zero = torch.zeros_like(v_flat)
        k_cat = torch.cat((rk_prev, k_ring), dim=1)
        v_cat = torch.cat((rv_prev, v_flat), dim=1)
        valid_cat = torch.cat(
            (ring_valid_prev, torch.ones(bsz, seq_len, dtype=torch.bool, device=dev)), dim=1
        )
        if r_win <= 0:
            return (
                ring_zero,
                k_cat[:, :0, :].detach().clone(),
                v_cat[:, :0, :].detach().clone(),
                valid_cat[:, :0].detach().clone(),
            )
        return (
            ring_zero,
            k_cat[:, -r_win:, :].detach().clone(),
            v_cat[:, -r_win:, :].detach().clone(),
            valid_cat[:, -r_win:].detach().clone(),
        )

    q_ring_eff = _unit_clamp_hi_2e(q_ring.float())
    rk_prev_eff = _unit_clamp_hi_2e(rk_prev.float())
    k_ring_eff = _unit_clamp_hi_2e(k_ring.float())

    k_cat = torch.cat((rk_prev_eff.to(k_ring.dtype), k_ring_eff.to(k_ring.dtype)), dim=1)
    v_cat = torch.cat((rv_prev, v_flat), dim=1)
    valid_cat = torch.cat(
        (ring_valid_prev, torch.ones(bsz, seq_len, dtype=torch.bool, device=dev)), dim=1
    )

    r_off = int(rk_prev_eff.shape[1])
    if r_off == r_win:
        rk0, rv0, rm0 = rk_prev_eff, rv_prev, ring_valid_prev
    elif r_off > r_win:
        rk0 = rk_prev_eff[:, -r_win:, :]
        rv0 = rv_prev[:, -r_win:, :]
        rm0 = ring_valid_prev[:, -r_win:]
    else:
        pad_n = r_win - r_off
        rk0 = torch.cat((torch.zeros(bsz, pad_n, dk, dtype=torch.float32, device=dev), rk_prev_eff), dim=1)
        rv0 = torch.cat((torch.zeros(bsz, pad_n, db, dtype=v_flat.dtype, device=dev), rv_prev), dim=1)
        rm0 = torch.cat((torch.zeros(bsz, pad_n, dtype=torch.bool, device=dev), ring_valid_prev), dim=1)

    if seq_len > 1:
        k_hist = torch.cat((rk0, k_ring_eff[:, :-1, :]), dim=1)
        v_hist = torch.cat((rv0, v_flat[:, :-1, :]), dim=1)
        m_hist = torch.cat((rm0, torch.ones(bsz, seq_len - 1, dtype=torch.bool, device=dev)), dim=1)
    else:
        k_hist, v_hist, m_hist = rk0, rv0, rm0

    kap_f = kap.float()
    out_tiles: List[torch.Tensor] = []
    step_t = max(1, int(tile_t))
    for s0 in range(0, seq_len, step_t):
        s1 = min(seq_len, s0 + step_t)
        k_win = k_hist[:, s0 : s1 + r_win - 1, :].unfold(1, r_win, 1)  # [B, T_tile, dk, R] (0-copy view)
        v_win = v_hist[:, s0 : s1 + r_win - 1, :].unfold(1, r_win, 1)  # [B, T_tile, db, R] (0-copy view)
        m_win = m_hist[:, s0 : s1 + r_win - 1].unfold(1, r_win, 1)     # [B, T_tile, R]
        sim_win = torch.matmul(q_ring_eff[:, s0:s1, :].unsqueeze(-2), k_win).squeeze(-2)  # [B, T_tile, R]
        ring_w = (2.0 * c1_spherical_cap_resonance(sim_win.clamp(-1e8, 1e8), kap_f)).clamp(0.0, 1.0) * m_win.float()
        ring_norm_w = ring_w / (0.5 + ring_w.sum(dim=-1, keepdim=True))
        v_win_f = v_win.float() if v_win.dtype != ring_norm_w.dtype else v_win
        out_tile = torch.matmul(v_win_f, ring_norm_w.unsqueeze(-1)).squeeze(-1)
        out_tiles.append(out_tile.to(v_flat.dtype) if out_tile.dtype != v_flat.dtype else out_tile)

    ring_out = out_tiles[0] if len(out_tiles) == 1 else torch.cat(out_tiles, dim=1)
    new_ring_k = k_cat[:, -r_win:, :].detach().clone()
    new_ring_v = v_cat[:, -r_win:, :].detach().clone()
    new_ring_val = valid_cat[:, -r_win:].detach().clone()
    return ring_out, new_ring_k, new_ring_v, new_ring_val


def _resolve_state_dtype(state_dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(state_dtype, torch.dtype):
        if state_dtype in (torch.float32, torch.float16, torch.bfloat16):
            return state_dtype
        raise ValueError(f"Unsupported SCache state_dtype {state_dtype!r}")
    key = str(state_dtype).strip().lower()
    if key in ("float32", "fp32", "f32"):
        return torch.float32
    if key in ("float16", "fp16", "f16", "half"):
        return torch.float16
    if key in ("bfloat16", "bf16"):
        return torch.bfloat16
    raise ValueError(f"Unsupported SCache state_dtype {state_dtype!r} (expected float32|float16|bfloat16)")


class ChannelSelectiveKalmanScarBus(nn.Module):
    """Unified 3-Timescale Central Workspace + Biorthogonal Dual Shock Bank + Kinematic `Tri-Compass`."""

    def __init__(
        self,
        d_form: int,
        d_world: int,
        d_bus: int = 64,
        d_key: int = 64,
        num_subspaces: int = 8,
        ring_len: int = 16,
        repulsive_len: int = 8,
        shock_write_theta: float = 0.18,
        enable_kalman_fast: bool = True,
        recent_wave_buf_len: int = 4,
        biorth_slots: int = 0,
        biorth_lambda: float = 0.04,
        enable_biorth_uscar: bool = True,
        biorth_buckets: int = 1,
        proper_time_freq_ref_dim: int = 0,
        proper_time_key_ref_dim: int = 0,
        biorth_write_thresh: float = 0.22,
        biorth_sync_stride: int = 0,
        wy_chunk_size: int = 32,
        state_dtype: str | torch.dtype = "float32",
        w_fast_quant_mode: str = "none",
        golden_k_lang: int = 0,
        oblique_ridge: float = 1e-4,
    ) -> None:
        super().__init__()
        if d_bus % num_subspaces != 0:
            raise ValueError(f"d_bus ({d_bus}) must be divisible by num_subspaces ({num_subspaces})")
        qmode = str(w_fast_quant_mode).strip().lower()
        if qmode not in ("none", "fp16", "int8"):
            raise ValueError(f"w_fast_quant_mode must be 'none'|'fp16'|'int8', got {w_fast_quant_mode!r}")
        if not math.isfinite(oblique_ridge) or oblique_ridge <= 0.0:
            raise ValueError(f"oblique_ridge must be finite and > 0, got {oblique_ridge}")
        self.d_form = d_form
        self.d_world = d_world
        self.d_bus = d_bus
        self.d_key = d_key
        self.num_subspaces = num_subspaces
        self.d_sub = d_bus // num_subspaces
        self.ring_len = max(0, int(ring_len))
        self.repulsive_len = repulsive_len
        self.shock_write_theta = shock_write_theta
        self.enable_kalman_fast = enable_kalman_fast
        self.recent_wave_buf_len = max(4, int(recent_wave_buf_len))
        self.biorth_slots = max(0, int(biorth_slots))
        self.biorth_lambda = float(biorth_lambda)
        self.biorth_buckets = max(1, int(biorth_buckets))
        self.proper_time_freq_ref_dim = max(0, int(proper_time_freq_ref_dim))
        self.proper_time_key_ref_dim = max(0, int(proper_time_key_ref_dim))
        self.biorth_write_thresh = float(biorth_write_thresh)
        self.biorth_sync_stride = max(0, int(biorth_sync_stride))
        self.wy_chunk_size = max(1, int(wy_chunk_size))
        self.state_dtype: torch.dtype = _resolve_state_dtype(state_dtype)
        self.w_fast_quant_mode: str = qmode
        self.oblique_ridge: float = float(oblique_ridge)
        if self.biorth_slots > 0 and (self.biorth_slots % self.biorth_buckets != 0):
            raise ValueError(
                f"biorth_slots ({self.biorth_slots}) must be divisible by biorth_buckets ({self.biorth_buckets})"
            )

        joint_dim = d_form + d_world
        if joint_dim % 64 != 0:
            raise ValueError(f"d_form + d_world ({joint_dim}) must be divisible by 64")

        # Single fused E8 probe emitting `(q, k, v, channel_gates)` — replaces 4 Attn + 3 MLP matrices!
        self.qkv_e8 = E8SphericalLinear(
            in_features=joint_dim,
            out_features=2 * d_key + d_bus + num_subspaces,
            scar_rank=8,
            init_tau=1.0,
        )
        # Kinematic Spherical `Tri-Compass` compressor (`Delta_local, Delta_origin, Delta_goal` -> `d_bus`)
        tri_in = ((3 * d_world + 63) // 64) * 64
        self.tri_in_padded = tri_in
        self.tri_compass_e8 = E8SphericalLinear(
            in_features=tri_in,
            out_features=d_bus,
            scar_rank=4,
            init_tau=0.45,
        )

        self.register_buffer(
            "inv_freq",
            build_proper_time_frequencies(d_form, ref_dim=self.proper_time_freq_ref_dim),
            persistent=True,
        )
        self.register_buffer(
            "key_inv_freq",
            build_proper_time_frequencies(d_key, ref_dim=self.proper_time_key_ref_dim),
            persistent=True,
        )
        self.register_buffer(
            "golden_u_lang",
            torch.zeros(d_world, max(0, int(golden_k_lang)), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "biorth_jammer_basis",
            torch.zeros(d_key, 0, dtype=torch.float32),
            persistent=False,
        )
        self._oblique_projector: Optional[BiorthogonalObliqueProjector] = None
        self.ring_kappa = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.tier_mix = nn.Parameter(torch.tensor([1.35, 0.45, 1.0, 0.30], dtype=torch.float32))
        if self.biorth_slots > 0:
            self.biorth_gain = nn.Parameter(torch.tensor(1.10, dtype=torch.float32))
            self.biorth_kappa = nn.Parameter(torch.tensor(0.50, dtype=torch.float32))
        self.uscar_store = UniversalScarCartridgeStore(
            d_world=d_world,
            d_bus=d_bus,
            biorthogonal_poles=enable_biorth_uscar,
            biorth_lambda=biorth_lambda,
        )
        self.collect_telemetry: bool = False
        self._last_wave_stats_t: Optional[torch.Tensor] = None
        self._last_compass_stats_t: Optional[torch.Tensor] = None

    @property
    def _eff_biorth_sync_stride(self) -> int:
        return self.biorth_sync_stride if self.biorth_sync_stride > 0 else max(1, self.wy_chunk_size)

    def _allocate_w_fast(
        self, batch_size: int, device: torch.device | str
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.w_fast_quant_mode == "int8":
            w_f = torch.zeros(
                batch_size, self.num_subspaces, self.d_sub, self.d_key, dtype=torch.int8, device=device
            )
            w_sc = torch.ones(batch_size, self.num_subspaces, self.d_sub, 1, dtype=torch.float32, device=device)
            return w_f, w_sc
        w_dt = torch.float16 if self.w_fast_quant_mode == "fp16" else self.state_dtype
        return torch.zeros(batch_size, self.num_subspaces, self.d_sub, self.d_key, dtype=w_dt, device=device), None

    def _pack_w_fast_out(self, w_final: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.w_fast_quant_mode == "int8":
            wf = w_final.detach().float()
            amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            scale = amax / 127.0
            scale_f = scale.clamp(min=1e-15)
            q = torch.clamp(torch.round(wf / scale_f), -127.0, 127.0).to(torch.int8)
            return q, scale
        if self.w_fast_quant_mode == "fp16":
            return w_final.detach().to(torch.float16), None
        return w_final.detach().to(self.state_dtype), None

    def init_state(self, batch_size: int, device: torch.device | str = "cpu") -> KalmanBusState:
        s_dt = self.state_dtype
        wf, wf_scale = self._allocate_w_fast(batch_size, device)
        bk = torch.zeros(batch_size, self.biorth_slots, self.d_key, dtype=s_dt, device=device) if self.biorth_slots > 0 else None
        bv = torch.zeros(batch_size, self.biorth_slots, self.d_bus, dtype=s_dt, device=device) if self.biorth_slots > 0 else None
        bs = torch.full((batch_size, self.biorth_slots), -1.0, dtype=torch.float32, device=device) if self.biorth_slots > 0 else None
        bval = (
            torch.zeros(batch_size, self.biorth_slots, dtype=torch.bool, device=device)
            if self.biorth_slots > 0
            else None
        )
        eff_s = self._eff_biorth_sync_stride
        use_pend = self.biorth_slots > 0 and eff_s >= 2
        pk = torch.zeros(batch_size, eff_s, self.d_key, dtype=s_dt, device=device) if use_pend else None
        pv = torch.zeros(batch_size, eff_s, self.d_bus, dtype=s_dt, device=device) if use_pend else None
        ps = torch.full((batch_size, eff_s), -1.0, dtype=torch.float32, device=device) if use_pend else None
        return KalmanBusState(
            w_fast=wf,
            k_prev=torch.zeros(batch_size, self.d_key, device=device),
            has_prev_key=torch.zeros(batch_size, dtype=torch.bool, device=device),
            recent_bytes=torch.zeros(batch_size, self.recent_wave_buf_len, dtype=torch.uint8, device=device),
            recent_len=0,
            ring_keys=torch.zeros(batch_size, self.ring_len, self.d_key, dtype=s_dt, device=device),
            ring_vals=torch.zeros(batch_size, self.ring_len, self.d_bus, dtype=s_dt, device=device),
            ring_valid=torch.zeros(batch_size, self.ring_len, dtype=torch.bool, device=device),
            ring_ptr=0,
            proper_time=torch.zeros(batch_size, device=device),
            h_origin=torch.zeros(batch_size, self.d_world, device=device),
            has_origin=torch.zeros(batch_size, dtype=torch.bool, device=device),
            h_prev=torch.zeros(batch_size, self.d_world, device=device),
            repulsive_ring=torch.zeros(batch_size, self.repulsive_len, self.d_world, dtype=s_dt, device=device),
            repulsive_ptr=0,
            biorth_keys=bk,
            biorth_vals=bv,
            biorth_salience=bs,
            biorth_valid=bval,
            biorth_pend_keys=pk,
            biorth_pend_vals=pv,
            biorth_pend_sal=ps,
            biorth_pend_len=0,
            origin_sum_norm=torch.zeros(batch_size, dtype=torch.float32, device=device),
            origin_count=torch.zeros(batch_size, dtype=torch.float32, device=device),
            origin_frozen=torch.zeros(batch_size, dtype=torch.bool, device=device),
            w_fast_scale=wf_scale,
            f2_patch_age=torch.zeros(batch_size, dtype=torch.int32, device=device),
        )

    @torch.no_grad()
    def convert_state(self, state: KalmanBusState) -> KalmanBusState:
        """Converts an existing `KalmanBusState` to this bus's `state_dtype` and `w_fast_quant_mode`."""
        s_dt = self.state_dtype
        w_f32 = state.unpack_w_fast(torch.float32)
        wf_new, wf_scale_new = self._pack_w_fast_out(w_f32)
        dev = state.w_fast.device
        bsz = int(state.w_fast.shape[0])
        extra_conv = (
            [self.convert_state(es) for es in state.extra_states]
            if state.extra_states is not None
            else None
        )
        return KalmanBusState(
            w_fast=wf_new,
            k_prev=state.k_prev.detach().clone(),
            has_prev_key=state.has_prev_key.detach().clone(),
            recent_bytes=state.recent_bytes.detach().clone(),
            recent_len=(
                state.recent_len.detach().clone()
                if isinstance(state.recent_len, torch.Tensor)
                else state.recent_len
            ),
            ring_keys=state.ring_keys.detach().to(s_dt).clone(),
            ring_vals=state.ring_vals.detach().to(s_dt).clone(),
            ring_valid=state.ring_valid.detach().clone(),
            ring_ptr=(
                state.ring_ptr.detach().clone()
                if isinstance(state.ring_ptr, torch.Tensor)
                else state.ring_ptr
            ),
            proper_time=state.proper_time.detach().clone(),
            h_origin=state.h_origin.detach().clone(),
            has_origin=state.has_origin.detach().clone(),
            h_prev=state.h_prev.detach().clone(),
            repulsive_ring=state.repulsive_ring.detach().to(s_dt).clone(),
            repulsive_ptr=(
                state.repulsive_ptr.detach().clone()
                if isinstance(state.repulsive_ptr, torch.Tensor)
                else state.repulsive_ptr
            ),
            biorth_keys=state.biorth_keys.detach().to(s_dt).clone() if state.biorth_keys is not None else None,
            biorth_vals=state.biorth_vals.detach().to(s_dt).clone() if state.biorth_vals is not None else None,
            biorth_salience=state.biorth_salience.detach().clone() if state.biorth_salience is not None else None,
            biorth_valid=state.biorth_valid.detach().clone() if state.biorth_valid is not None else None,
            biorth_pend_keys=state.biorth_pend_keys.detach().to(s_dt).clone() if state.biorth_pend_keys is not None else None,
            biorth_pend_vals=state.biorth_pend_vals.detach().to(s_dt).clone() if state.biorth_pend_vals is not None else None,
            biorth_pend_sal=state.biorth_pend_sal.detach().clone() if state.biorth_pend_sal is not None else None,
            biorth_pend_len=(
                state.biorth_pend_len.detach().clone()
                if isinstance(state.biorth_pend_len, torch.Tensor)
                else state.biorth_pend_len
            ),
            extra_states=extra_conv,
            origin_sum_norm=(
                state.origin_sum_norm.detach().clone()
                if state.origin_sum_norm is not None
                else state.has_origin.float().to(dev)
            ),
            origin_count=(
                state.origin_count.detach().clone()
                if state.origin_count is not None
                else state.has_origin.float().to(dev)
            ),
            origin_frozen=(
                state.origin_frozen.detach().clone()
                if state.origin_frozen is not None
                else torch.zeros(bsz, dtype=torch.bool, device=dev)
            ),
            w_fast_scale=wf_scale_new,
            f2_patch_age=(
                state.f2_patch_age.detach().clone()
                if state.f2_patch_age is not None
                else torch.zeros(bsz, dtype=torch.int32, device=dev)
            ),
        )

    def project_lang_free(self, x: torch.Tensor) -> torch.Tensor:
        """Applies `GoldenSlice` `P_perp_lang(x) = x - (x @ U_lang) @ U_lang^T` with 0 host syncs."""
        if self.golden_u_lang.shape[1] <= 0 or self.golden_u_lang.shape[0] != x.shape[-1]:
            return x
        u = self.golden_u_lang.to(device=x.device, dtype=x.dtype)
        return x - torch.matmul(torch.matmul(x, u), u.T)

    @torch.no_grad()
    def attach_language_nullspace(self, u_lang: torch.Tensor) -> torch.Tensor:
        """Attaches an orthonormalized `[d_world, k_lang]` language nullspace (0 host syncs)."""
        u_f = u_lang.detach().float()
        if u_f.ndim == 1:
            u_f = u_f.unsqueeze(1)
        if u_f.ndim != 2 or u_f.shape[0] != self.d_world:
            raise ValueError(f"Expected u_lang shape [{self.d_world}, k_lang], got {tuple(u_f.shape)}")
        dev = self.golden_u_lang.device
        if u_f.shape[1] == 0:
            u_eff = torch.zeros((self.d_world, 0), dtype=torch.float32, device=dev)
        else:
            all_fin = torch.isfinite(u_f).all()
            u_clean = torch.where(all_fin, u_f, torch.zeros_like(u_f))
            has_signal = all_fin & (u_clean.abs().amax() > 0.0)
            u_svd, s_svd, _ = svd_reduced_safe(u_clean)
            if s_svd.numel() == 0:
                u_eff = torch.zeros((self.d_world, 0), dtype=torch.float32, device=dev)
            else:
                s0 = s_svd[:1].clamp(min=0.0)
                active = (s_svd > (s0 * 1e-6)) & (s0 > 0.0) & has_signal
                u_eff = (u_svd * active.to(u_svd.dtype).unsqueeze(0)).to(dev).contiguous()
        self.register_buffer("golden_u_lang", u_eff, persistent=True)
        return self.golden_u_lang

    @torch.no_grad()
    def calibrate_golden_slice_nullspace(self, parallel_h_world: torch.Tensor, k_lang: int = 14) -> torch.Tensor:
        """Calibrates `GoldenSlice` within-concept ANOVA `U_lang` from `[N_concepts, N_langs, d_world]` states (0 host syncs)."""
        if parallel_h_world.ndim != 3 or parallel_h_world.shape[-1] != self.d_world:
            raise ValueError(
                f"Expected parallel_h_world [N_concepts, N_langs, {self.d_world}], got {tuple(parallel_h_world.shape)}"
            )
        dev = self.golden_u_lang.device
        k_req = int(k_lang)
        if parallel_h_world.numel() == 0 or k_req <= 0:
            u_eff = torch.zeros((self.d_world, 0), dtype=torch.float32, device=dev)
            self.register_buffer("golden_u_lang", u_eff, persistent=True)
            return self.golden_u_lang
        h = parallel_h_world.detach().float()
        all_fin = torch.isfinite(h).all()
        h_clean = torch.where(all_fin, h, torch.zeros_like(h))
        residuals = (h_clean - h_clean.mean(dim=1, keepdim=True)).reshape(-1, self.d_world)
        if residuals.shape[0] == 0:
            u_eff = torch.zeros((self.d_world, 0), dtype=torch.float32, device=dev)
            self.register_buffer("golden_u_lang", u_eff, persistent=True)
            return self.golden_u_lang
        has_signal = all_fin & (residuals.abs().amax() > (h_clean.abs().amax() * 1e-6).clamp(min=1e-12))
        _, s_val, vh_lang = svd_reduced_safe(residuals)
        k_eff = min(k_req, int(vh_lang.shape[0]), self.d_world)
        if k_eff <= 0 or s_val.numel() == 0:
            u_eff = torch.zeros((self.d_world, 0), dtype=torch.float32, device=dev)
        else:
            s0 = s_val[:1].clamp(min=0.0)
            active = (s_val[:k_eff] > (s0 * 1e-6)) & (s0 > 0.0) & has_signal
            u_eff = (vh_lang[:k_eff, :].T * active.to(vh_lang.dtype).unsqueeze(0)).to(dev).contiguous()
        self.register_buffer("golden_u_lang", u_eff, persistent=True)
        return self.golden_u_lang

    @torch.no_grad()
    def attach_golden_slice_bank(self, bank: "GoldenSliceScarBank") -> torch.Tensor:
        """Attaches `GoldenSliceScarBank.u_lang_mid` or `ProcrustesLanguageNullspace.u_lang` onto `Tri-Compass`."""
        from scar_cache.golden_slice_v4 import GoldenSliceScarBank, ProcrustesLanguageNullspace

        if not isinstance(bank, (GoldenSliceScarBank, ProcrustesLanguageNullspace)):
            raise TypeError(f"Expected GoldenSliceScarBank or ProcrustesLanguageNullspace, got {type(bank)!r}")
        if int(bank.hidden_dim) != self.d_world:
            raise ValueError(f"GoldenSlice bank hidden_dim ({bank.hidden_dim}) != d_world ({self.d_world})")
        u_lang = getattr(bank, "u_lang_mid", getattr(bank, "u_lang", None))
        assert u_lang is not None
        return self.attach_language_nullspace(u_lang)

    def _load_from_state_dict(
        self,
        state_dict: dict,
        prefix: str,
        local_metadata: dict,
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        key = f"{prefix}golden_u_lang"
        if key in state_dict:
            loaded_u = state_dict[key]
            if (
                isinstance(loaded_u, torch.Tensor)
                and loaded_u.ndim == 2
                and int(loaded_u.shape[0]) == self.d_world
                and tuple(loaded_u.shape) != tuple(self.golden_u_lang.shape)
            ):
                self.register_buffer(
                    "golden_u_lang",
                    torch.zeros_like(
                        loaded_u,
                        device=self.golden_u_lang.device,
                        dtype=self.golden_u_lang.dtype,
                    ),
                    persistent=True,
                )
        inv_key = f"{prefix}inv_freq"
        key_inv_key = f"{prefix}key_inv_freq"
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if inv_key not in state_dict and inv_key in missing_keys:
            missing_keys.remove(inv_key)
        if key_inv_key not in state_dict and key_inv_key in missing_keys:
            missing_keys.remove(key_inv_key)

    @torch.no_grad()
    def calibrate_behrens_scharf_oblique_(
        self,
        interference_calib: torch.Tensor,
        signal_prior_basis: Optional[torch.Tensor] = None,
        subspace_rank: int = 4,
        ridge_lambda: Optional[float] = None,
        known_signal_waveform: Optional[torch.Tensor] = None,
    ) -> Optional[BiorthogonalObliqueProjector]:
        """Fits and caches a Behrens-Scharf `BiorthogonalObliqueProjector` for `biorthogonal_shock_bank_read`."""
        eff_ridge = self.oblique_ridge if ridge_lambda is None else max(1e-6, float(ridge_lambda))
        dev = self.biorth_jammer_basis.device
        sp_oriented = (
            _orient_subspace_basis(signal_prior_basis, self.d_key)
            if signal_prior_basis is not None
            else None
        )
        sp = (
            sp_oriented.to(dev)
            if sp_oriented is not None
            else torch.zeros((self.d_key, 0), dtype=torch.float32, device=dev)
        )
        c_in = interference_calib.detach().float()
        if c_in.ndim == 1:
            c_in = c_in.unsqueeze(1)
        if c_in.ndim != 2 or c_in.shape[0] != self.d_key:
            if c_in.ndim == 2 and c_in.shape[1] == self.d_key:
                c_in = c_in.T
            else:
                raise ValueError(f"interference_calib must have channel dim {self.d_key}, got {tuple(c_in.shape)}")
        proj = BiorthogonalObliqueProjector.fit_from_interference_calibration(
            calib_matrix=c_in.to(dev),
            signal_prior_basis=sp,
            subspace_rank=subspace_rank,
            ridge_lambda=eff_ridge,
            known_signal_waveform=known_signal_waveform,
        )
        self._oblique_projector = proj
        self.register_buffer("biorth_jammer_basis", proj.basis_u_j.detach().float().to(dev), persistent=False)
        return proj

    @torch.no_grad()
    def clear_behrens_scharf_oblique_(self) -> None:
        self._oblique_projector = None
        dev = self.biorth_jammer_basis.device
        self.register_buffer("biorth_jammer_basis", torch.zeros((self.d_key, 0), dtype=torch.float32, device=dev), persistent=False)

    @staticmethod
    def compute_causal_origin_sequence(
        h_world: torch.Tensor,
        st: Optional[KalmanBusState] = None,
        byte_ids: Optional[torch.Tensor] = None,
        turn_reset: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causal segmented prompt-centroid `h_origin` for `forward_sequence` (`0x02` STX reset, `0x03` ETX freeze)."""
        bsz, seq_len, d_w = h_world.shape
        dev = h_world.device
        if st is not None:
            init_norm_raw = (
                st.origin_sum_norm.float()
                if st.origin_sum_norm is not None
                else st.has_origin.float()
            )
            fmax = torch.finfo(torch.float32).max
            init_norm = torch.where(
                torch.isfinite(init_norm_raw),
                init_norm_raw.clamp(min=0.0, max=fmax),
                init_norm_raw.new_full(init_norm_raw.shape, 1e30),
            )
            init_count = (
                st.origin_count.float()
                if st.origin_count is not None
                else st.has_origin.float()
            )
            init_frozen = (
                st.origin_frozen.bool()
                if st.origin_frozen is not None
                else torch.zeros(bsz, dtype=torch.bool, device=dev)
            )
            init_orig_f = torch.where(
                torch.isfinite(st.h_origin.float()),
                st.h_origin.float(),
                torch.zeros_like(st.h_origin, dtype=torch.float32),
            )
        else:
            init_norm = torch.zeros(bsz, dtype=torch.float32, device=dev)
            init_orig_f = torch.zeros(bsz, d_w, dtype=torch.float32, device=dev)
            init_count = torch.zeros(bsz, dtype=torch.float32, device=dev)
            init_frozen = torch.zeros(bsz, dtype=torch.bool, device=dev)

        if seq_len == 0:
            empty_seq = torch.empty((bsz, 0, d_w), dtype=h_world.dtype, device=dev)
            return (
                empty_seq,
                init_orig_f.to(h_world.dtype).clone(),
                init_norm.clone(),
                init_count.clone(),
                init_frozen.clone(),
            )

        if byte_ids is not None:
            ids_l = byte_ids.long().to(dev)
            is_stx = ids_l == 0x02
            is_etx = ids_l == 0x03
        else:
            is_stx = torch.zeros(bsz, seq_len, dtype=torch.bool, device=dev)
            is_etx = torch.zeros(bsz, seq_len, dtype=torch.bool, device=dev)

        if turn_reset is not None:
            tr = turn_reset.bool().to(dev)
            if tr.ndim == 1:
                is_stx[:, 0] = is_stx[:, 0] | tr
            else:
                is_stx = is_stx | tr

        if byte_ids is None and turn_reset is None and st is not None and st.recent_bytes.shape[1] >= 2:
            if isinstance(st.recent_len, torch.Tensor):
                has_r2_seq = st.recent_len.to(dev) >= 2
                eot_nl = has_r2_seq & (st.recent_bytes[:, -2] == 0x04) & (st.recent_bytes[:, -1] == 0x0A)
                is_stx[:, 0] = is_stx[:, 0] | eot_nl.to(dev)
            elif st.recent_len >= 2:
                eot_nl = (st.recent_bytes[:, -2] == 0x04) & (st.recent_bytes[:, -1] == 0x0A)
                is_stx[:, 0] = is_stx[:, 0] | eot_nl.to(dev)

        ev_idx = torch.arange(seq_len, device=dev, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len)
        neg_one = torch.full_like(ev_idx, -1)
        last_stx, _ = torch.cummax(torch.where(is_stx, ev_idx, neg_one), dim=1)
        last_etx, _ = torch.cummax(torch.where(is_etx, ev_idx, neg_one), dim=1)

        frozen = torch.where(
            last_etx > last_stx,
            torch.ones(bsz, seq_len, dtype=torch.bool, device=dev),
            torch.where(last_stx >= 0, torch.zeros(bsz, seq_len, dtype=torch.bool, device=dev), init_frozen.unsqueeze(1)),
        )
        contrib_mask = (~is_stx) & (~frozen)
        hw_f = h_world.float()
        fmax = torch.finfo(torch.float32).max

        # Fully vectorized segment-isolated accumulation across `0x02` STX / `turn_reset` boundaries
        # with per-segment `2^E` scaling and 512-tiled Hillis-Steele segmented prefix scan (0 syncs!).
        stx0 = is_stx[:, 0]
        eff_init_norm = torch.where(stx0, torch.zeros_like(init_norm), init_norm)
        eff_init_count = torch.where(stx0, torch.zeros_like(init_count), init_count)
        eff_init_orig = torch.where(stx0.unsqueeze(-1), torch.zeros_like(init_orig_f), init_orig_f)

        seg_id = last_stx + 1  # [B, T] monotonically non-decreasing in [0 .. seq_len]
        tok_amax = torch.where(contrib_mask.unsqueeze(-1), hw_f.detach().abs(), hw_f.new_zeros(())).amax(dim=-1)
        seg_max_buf = torch.zeros((bsz, seq_len + 1), dtype=torch.float32, device=dev)
        seg_max_buf[:, 0] = eff_init_norm.detach()
        seg_max_buf.scatter_reduce_(1, seg_id, tok_amax, reduce="amax", include_self=True)
        row_max_per_t = seg_max_buf.gather(1, seg_id).unsqueeze(-1)  # [B, T, 1]

        need_scale = (row_max_per_t > 1e18) | ((row_max_per_t > 0.0) & (row_max_per_t < 1e-18))
        s1_raw, s2_raw, _ = _pow2_row_scales_2e(row_max_per_t)
        s1 = torch.where(need_scale, s1_raw, 1.0)
        s2 = torch.where(need_scale, s2_raw, 1.0)

        contrib_hw_f = torch.where(contrib_mask.unsqueeze(-1), hw_f, hw_f.new_zeros(()))
        contrib_hw_s = (contrib_hw_f * s1) * s2
        contrib_cnt = contrib_mask.float()

        init_scale0 = (eff_init_norm * s1[:, 0, 0]) * s2[:, 0, 0]
        init_sum0_s = torch.where(
            eff_init_norm.unsqueeze(-1) > 0.0,
            eff_init_orig * init_scale0.unsqueeze(-1),
            torch.zeros_like(eff_init_orig),
        )
        contrib_hw_s[:, 0, :] = contrib_hw_s[:, 0, :] + init_sum0_s
        contrib_cnt[:, 0] = contrib_cnt[:, 0] + eff_init_count

        seg_sum_s = torch.empty_like(contrib_hw_s)
        seg_cnt = torch.empty_like(contrib_cnt)
        tile_sz = 512
        carry_sum = torch.zeros((bsz, hw_f.shape[-1]), dtype=torch.float32, device=dev)
        carry_cnt = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        carry_seg = torch.full((bsz,), -1, dtype=torch.long, device=dev)

        for t0 in range(0, seq_len, tile_sz):
            t1 = min(seq_len, t0 + tile_sz)
            w_len = t1 - t0
            cur_sum = contrib_hw_s[:, t0:t1, :].clone()
            cur_cnt = contrib_cnt[:, t0:t1].clone()
            cur_seg = seg_id[:, t0:t1]
            if t0 > 0:
                same_carry = cur_seg[:, 0] == carry_seg
                cur_sum[:, 0, :] = cur_sum[:, 0, :] + torch.where(same_carry.unsqueeze(-1), carry_sum, 0.0)
                cur_cnt[:, 0] = cur_cnt[:, 0] + torch.where(same_carry, carry_cnt, 0.0)
            stride = 1
            while stride < w_len:
                same = cur_seg[:, stride:] == cur_seg[:, :-stride]
                add_sum = torch.where(same.unsqueeze(-1), cur_sum[:, :-stride, :], 0.0)
                cur_sum = torch.cat((cur_sum[:, :stride, :], cur_sum[:, stride:, :] + add_sum), dim=1)
                add_cnt = torch.where(same, cur_cnt[:, :-stride], 0.0)
                cur_cnt = torch.cat((cur_cnt[:, :stride], cur_cnt[:, stride:] + add_cnt), dim=1)
                stride *= 2
            seg_sum_s[:, t0:t1, :] = cur_sum
            seg_cnt[:, t0:t1] = cur_cnt
            carry_sum = cur_sum[:, -1, :]
            carry_cnt = cur_cnt[:, -1]
            carry_seg = cur_seg[:, -1]

        seg_norm_s = _safe_l2_norm(seg_sum_s, dim=-1)
        s1_2d = s1.squeeze(-1)
        s2_2d = s2.squeeze(-1)
        seg_step1 = seg_norm_s / s1_2d
        seg_norm = torch.where(
            seg_step1 >= (fmax * s2_2d),
            torch.full_like(seg_norm_s, fmax),
            seg_step1 / s2_2d,
        )
        valid_seg = (seg_cnt > 0.0) & (seg_norm > 1e-8)
        h_orig_seq = torch.where(
            valid_seg.unsqueeze(-1),
            project_rows_to_unit_sphere(seg_sum_s),
            hw_f,
        ).to(h_world.dtype)

        final_sum_s = seg_sum_s[:, -1, :]
        final_norm_s = _safe_l2_norm(final_sum_s, dim=-1)
        s1_1d = s1_2d[:, -1]
        s2_1d = s2_2d[:, -1]
        fin_step1 = final_norm_s / s1_1d
        final_norm = torch.where(
            fin_step1 >= (fmax * s2_1d),
            torch.full_like(final_norm_s, fmax),
            fin_step1 / s2_1d,
        )
        final_cnt = seg_cnt[:, -1].clone()
        final_frozen = frozen[:, -1].clone()
        final_h_orig = torch.where(
            ((final_cnt > 0.0) & (final_norm > 0.0)).unsqueeze(-1),
            project_rows_to_unit_sphere(final_sum_s),
            torch.zeros_like(hw_f[:, -1, :]),
        ).to(h_world.dtype)
        return h_orig_seq, final_h_orig, final_norm, final_cnt, final_frozen

    @staticmethod
    def compute_causal_origin_step(
        h_world_t: torch.Tensor,
        state: KalmanBusState,
        byte_id_t: Optional[torch.Tensor | int] = None,
        turn_reset: Optional[torch.Tensor | bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step counterpart to `compute_causal_origin_sequence` for `step_pulse`."""
        bsz, _ = h_world_t.shape
        dev = h_world_t.device
        if byte_id_t is not None:
            if isinstance(byte_id_t, torch.Tensor):
                ids_t = byte_id_t.long().to(dev).reshape(-1)
            else:
                ids_t = torch.full((bsz,), byte_id_t, dtype=torch.long, device=dev)
            is_stx = ids_t == 0x02
            is_etx = ids_t == 0x03
        else:
            is_stx = torch.zeros(bsz, dtype=torch.bool, device=dev)
            is_etx = torch.zeros(bsz, dtype=torch.bool, device=dev)

        if turn_reset is not None:
            if isinstance(turn_reset, torch.Tensor):
                is_stx = is_stx | turn_reset.bool().to(dev).reshape(-1)
            elif isinstance(turn_reset, bool) and (turn_reset is True):
                is_stx = torch.ones(bsz, dtype=torch.bool, device=dev)

        if byte_id_t is None and turn_reset is None and state.recent_bytes.shape[1] >= 2:
            if isinstance(state.recent_len, torch.Tensor):
                has_r2_step = state.recent_len.to(dev) >= 2
                eot_nl = has_r2_step & (state.recent_bytes[:, -2] == 0x04) & (state.recent_bytes[:, -1] == 0x0A)
                is_stx = is_stx | eot_nl.to(dev)
            elif state.recent_len >= 2:
                eot_nl = (state.recent_bytes[:, -2] == 0x04) & (state.recent_bytes[:, -1] == 0x0A)
                is_stx = is_stx | eot_nl.to(dev)

        fmax = torch.finfo(torch.float32).max
        init_norm_raw = (
            state.origin_sum_norm.float()
            if state.origin_sum_norm is not None
            else state.has_origin.float()
        )
        init_norm = torch.where(
            torch.isfinite(init_norm_raw),
            init_norm_raw.clamp(min=0.0, max=fmax),
            init_norm_raw.new_full(init_norm_raw.shape, 1e30),
        )
        init_orig_f = torch.where(
            torch.isfinite(state.h_origin.float()),
            state.h_origin.float(),
            torch.zeros_like(state.h_origin, dtype=torch.float32),
        )
        init_count = (
            state.origin_count.float()
            if state.origin_count is not None
            else state.has_origin.float()
        )
        init_frozen = (
            state.origin_frozen.bool()
            if state.origin_frozen is not None
            else torch.zeros(bsz, dtype=torch.bool, device=dev)
        )

        hw_f = h_world_t.float()
        frozen_new = torch.where(
            is_stx,
            torch.zeros_like(init_frozen),
            torch.where(is_etx, torch.ones_like(init_frozen), init_frozen),
        )
        do_accum = (~is_stx) & (~is_etx) & (~init_frozen)
        eff_init_norm = torch.where(is_stx, torch.zeros_like(init_norm), init_norm)
        hw_amax = torch.where(
            do_accum.unsqueeze(-1),
            hw_f.detach().abs(),
            hw_f.new_zeros(()),
        ).amax(dim=-1, keepdim=True)
        row_max = torch.maximum(hw_amax, eff_init_norm.detach().unsqueeze(-1))
        need_scale = (row_max > 1e18) | ((row_max > 0.0) & (row_max < 1e-18))
        s1_raw, s2_raw, _ = _pow2_row_scales_2e(row_max)
        s1 = torch.where(need_scale, s1_raw, torch.ones_like(s1_raw))
        s2 = torch.where(need_scale, s2_raw, torch.ones_like(s2_raw))

        hw_active = torch.where(do_accum.unsqueeze(-1), hw_f, hw_f.new_zeros(()))
        hw_s = (hw_active * s1) * s2
        init_scale = (eff_init_norm.unsqueeze(-1) * s1) * s2
        init_sum_s = torch.where(
            eff_init_norm.unsqueeze(-1) > 0.0,
            init_orig_f * init_scale,
            torch.zeros_like(init_orig_f),
        )
        sum_new_s = torch.where(
            is_stx.unsqueeze(-1),
            torch.zeros_like(init_sum_s),
            torch.where(do_accum.unsqueeze(-1), init_sum_s + hw_s, init_sum_s),
        )
        cnt_new = torch.where(
            is_stx,
            torch.zeros_like(init_count),
            torch.where(do_accum, init_count + 1.0, init_count),
        )
        norm_new_s = _safe_l2_norm(sum_new_s, dim=-1)
        s1_1d = s1.squeeze(-1)
        s2_1d = s2.squeeze(-1)
        step1_n = norm_new_s / s1_1d
        norm_new = torch.where(
            step1_n >= (fmax * s2_1d),
            torch.full_like(norm_new_s, fmax),
            step1_n / s2_1d,
        )
        u_sum_s = project_rows_to_unit_sphere(sum_new_s)
        valid_o = (cnt_new > 0.0) & (norm_new > 1e-8)
        valid_state = (cnt_new > 0.0) & (norm_new > 0.0)
        h_orig_t = torch.where(valid_o.unsqueeze(-1), u_sum_s, hw_f).to(h_world_t.dtype)
        fin_h = torch.where(valid_state.unsqueeze(-1), u_sum_s, torch.zeros_like(hw_f)).to(h_world_t.dtype)
        return h_orig_t, fin_h, norm_new, cnt_new, frozen_new

    def _commit_biorth_epoch_(
        self,
        bk: torch.Tensor,
        bv: torch.Tensor,
        bsal: torch.Tensor,
        bval: torch.Tensor,
        ep_k: torch.Tensor,
        ep_v: torch.Tensor,
        ep_sal: torch.Tensor,
    ) -> None:
        """Commits chronological Top-K shocks of one fixed-size epoch `[B, S]` (`0` `.item()` GPU syncs!)."""
        clen_b = int(ep_sal.shape[1])
        num_steps = min(clen_b, max(2, clen_b // 4))
        _, top_pos = torch.topk(ep_sal, k=num_steps, dim=-1)
        top_pos_sorted, _ = torch.sort(top_pos, dim=-1)
        bsz_e, m_slots, d_k = bk.shape
        d_v = bv.shape[-1]
        if num_steps <= 0 or bsz_e == 0 or m_slots == 0:
            return

        k_top = ep_k.gather(1, top_pos_sorted.unsqueeze(-1).expand(bsz_e, num_steps, d_k))  # [B, K, d_k]
        v_top = ep_v.gather(1, top_pos_sorted.unsqueeze(-1).expand(bsz_e, num_steps, d_v))  # [B, K, d_v]
        s_top = ep_sal.gather(1, top_pos_sorted)  # [B, K]

        cand_ok_top = (s_top > self.biorth_write_thresh) & ((k_top * k_top).sum(dim=-1) >= 0.25)
        k_top_f = k_top.to(bk.dtype).float()
        sims_bank_top = torch.matmul(bk.float(), k_top_f.transpose(-2, -1))  # [B, M, K]
        k_top_gram = torch.matmul(k_top_f, k_top_f.transpose(-2, -1))  # [B, K, K]

        num_buckets = self.biorth_buckets
        use_buckets = num_buckets > 1 and m_slots >= num_buckets and (m_slots % num_buckets == 0)
        if use_buckets:
            m_sub = m_slots // num_buckets
            p_hash = build_spherical_hash_bucket_poles(num_buckets, d_k, bk.device)
            b_scores_top = torch.matmul(k_top.float(), p_hash.T)  # [B, K, B_h]
            b_primary_top = b_scores_top.argmax(dim=-1)  # [B, K]

        for j_s in range(num_steps):
            k_step = k_top[:, j_s, :]
            v_step = v_top[:, j_s, :]
            s_step = s_top[:, j_s]
            cand_ok = cand_ok_top[:, j_s]
            sims = sims_bank_top[:, :, j_s]

            sims_valid = torch.where(bval, sims, torch.full_like(sims, -2.0))
            max_sim, max_idx = torch.max(sims_valid, dim=-1)
            is_dedup = bval.any(dim=-1) & (max_sim > 0.92)

            if use_buckets:
                b_scores = b_scores_top[:, j_s, :]
                b_primary = b_primary_top[:, j_s]
                bval_sub = bval.view(bsz_e, num_buckets, m_sub).gather(
                    1, b_primary.view(bsz_e, 1, 1).expand(bsz_e, 1, m_sub)
                ).squeeze(1)
                bs_sub = bsal.view(bsz_e, num_buckets, m_sub).gather(
                    1, b_primary.view(bsz_e, 1, 1).expand(bsz_e, 1, m_sub)
                ).squeeze(1)
                eff_sal_home = torch.where(bval_sub, bs_sub, torch.full_like(bs_sub, -1.0))
                min_sal_home, min_local_home = torch.min(eff_sal_home, dim=-1)
                home_has_empty = (~bval_sub).any(dim=-1)
                home_idx = b_primary * m_sub + min_local_home

                slot_bkt_scores = b_scores.unsqueeze(-1).expand(bsz_e, num_buckets, m_sub).reshape(bsz_e, m_slots)
                spill_scores = torch.where(~bval, slot_bkt_scores, torch.full_like(slot_bkt_scores, -1e9))
                spill_idx = spill_scores.argmax(dim=-1)
                global_has_empty = (~bval).any(dim=-1)

                eff_sal_all = torch.where(bval, bsal, torch.full_like(bsal, -1.0))
                min_sal_all, min_idx_all = torch.min(eff_sal_all, dim=-1)
                evict_home = s_step > (min_sal_home + 1e-6)
                evict_all = s_step > (min_sal_all + 1e-6)
                evict_idx = torch.where(evict_home, home_idx, min_idx_all)

                can_evict = global_has_empty | evict_home | evict_all
                write_idx = torch.where(home_has_empty, home_idx, torch.where(global_has_empty, spill_idx, evict_idx))
                do_write = cand_ok & (is_dedup | can_evict)
                target_idx = torch.where(is_dedup, max_idx, write_idx)
            else:
                eff_sal = torch.where(bval, bsal, torch.full_like(bsal, -1.0))
                min_sal, min_idx = torch.min(eff_sal, dim=-1)
                min_slot_valid = bval.gather(1, min_idx.unsqueeze(1)).squeeze(1)
                can_evict = (~min_slot_valid) | (s_step > (min_sal + 1e-6))
                do_write = cand_ok & (is_dedup | can_evict)
                target_idx = torch.where(is_dedup, max_idx, min_idx)

            t_idx_1 = target_idx.unsqueeze(1)
            dw_1 = do_write.unsqueeze(1)
            dw_k = dw_1.unsqueeze(-1)
            old_k = bk.gather(1, t_idx_1.unsqueeze(-1).expand(bsz_e, 1, d_k))
            bk.scatter_(1, t_idx_1.unsqueeze(-1).expand(bsz_e, 1, d_k), torch.where(dw_k, k_step.unsqueeze(1).to(bk.dtype), old_k))
            old_v = bv.gather(1, t_idx_1.unsqueeze(-1).expand(bsz_e, 1, d_v))
            bv.scatter_(1, t_idx_1.unsqueeze(-1).expand(bsz_e, 1, d_v), torch.where(dw_k, v_step.unsqueeze(1).to(bv.dtype), old_v))
            old_sal = bsal.gather(1, t_idx_1)
            new_sal_val = torch.where(is_dedup.unsqueeze(1), torch.maximum(s_step.unsqueeze(1), old_sal), s_step.unsqueeze(1))
            bsal.scatter_(1, t_idx_1, torch.where(dw_1, new_sal_val, old_sal))
            old_val = bval.gather(1, t_idx_1)
            bval.scatter_(1, t_idx_1, old_val | dw_1)

            if j_s + 1 < num_steps:
                old_sim_row = sims_bank_top.gather(1, t_idx_1.unsqueeze(-1).expand(bsz_e, 1, num_steps))
                new_sim_row = k_top_gram[:, j_s : j_s + 1, :]
                sims_bank_top.scatter_(
                    1,
                    t_idx_1.unsqueeze(-1).expand(bsz_e, 1, num_steps),
                    torch.where(dw_k, new_sim_row, old_sim_row),
                )

    def _extract_qkv_beta(
        self,
        h_form_unphased: torch.Tensor,
        h_world: torch.Tensor,
        surprise: torch.Tensor,
        v_shock_hint: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extracts Pre-Phase content-addressed `(q, k_ctx)` + arriving innovation `v` + selective `beta`."""
        joint = project_rows_to_unit_sphere(torch.cat((h_form_unphased, h_world), dim=-1))
        proj = self.qkv_e8(joint)
        dk = self.d_key
        db = self.d_bus
        q = project_rows_to_unit_sphere(proj[..., :dk])
        # Blend symmetric prefix key `(0.65 * q + 0.35 * k_raw)` so repeated stems (`"PIN="`) resonate from step 0!
        k_raw = project_rows_to_unit_sphere(proj[..., dk : 2 * dk])
        k = project_rows_to_unit_sphere(0.65 * q + 0.35 * k_raw)
        v_base = proj[..., 2 * dk : 2 * dk + db]
        if v_shock_hint is not None:
            if v_shock_hint.shape[-1] >= db:
                v_base = v_base + 0.85 * v_shock_hint[..., :db]
            else:
                pad_v = torch.zeros(
                    *v_shock_hint.shape[:-1], db - v_shock_hint.shape[-1], dtype=v_base.dtype, device=v_base.device
                )
                v_base = v_base + 0.85 * torch.cat((v_shock_hint, pad_v), dim=-1)
        v = project_rows_to_unit_sphere(v_base).reshape(*h_world.shape[:-1], self.num_subspaces, self.d_sub)
        raw_g = proj[..., 2 * dk + db :]  # [..., G]
        chan_gate = 0.65 + 0.35 * (raw_g / torch.sqrt(1.0 + raw_g * raw_g))
        shock_open = (
            2.0
            * c1_spherical_cap_resonance(
                surprise.unsqueeze(-1),
                float(self.shock_write_theta),
            )
        ).clamp(0.0, 1.0)
        beta = (shock_open * chan_gate).clamp(0.0, 0.98)
        return q, k, v, beta

    def _compute_tri_compass(
        self,
        h_world: torch.Tensor,
        h_prev: torch.Tensor,
        h_origin: torch.Tensor,
        goal_hint: torch.Tensor,
    ) -> torch.Tensor:
        d_local = h_world - h_prev
        raw_orig = h_world - h_origin
        d_origin = self.project_lang_free(raw_orig)
        d_goal = self.project_lang_free(goal_hint - h_world)
        if self.collect_telemetry and h_world.numel() > 0:
            dev_c = h_world.device
            if self._last_compass_stats_t is None or self._last_compass_stats_t.device != dev_c:
                self._last_compass_stats_t = torch.zeros((8,), dtype=torch.float32, device=dev_c)
            dl_f = torch.nan_to_num(d_local.detach().float(), nan=0.0, posinf=1e15, neginf=-1e15).clamp(-1e15, 1e15)
            ro_f = torch.nan_to_num(raw_orig.detach().float(), nan=0.0, posinf=1e15, neginf=-1e15).clamp(-1e15, 1e15)
            do_f = torch.nan_to_num(d_origin.detach().float(), nan=0.0, posinf=1e15, neginf=-1e15).clamp(-1e15, 1e15)
            dg_f = torch.nan_to_num(d_goal.detach().float(), nan=0.0, posinf=1e15, neginf=-1e15).clamp(-1e15, 1e15)
            n_dl = torch.linalg.vector_norm(dl_f, dim=-1)
            n_ro = torch.linalg.vector_norm(ro_f, dim=-1)
            n_do = torch.linalg.vector_norm(do_f, dim=-1)
            n_dg = torch.linalg.vector_norm(dg_f, dim=-1)
            cos_lo = torch.nan_to_num((dl_f * do_f).sum(dim=-1) / (n_dl * n_do).clamp(min=1e-8), nan=0.0, posinf=1.0, neginf=-1.0)
            has_gs = (
                (self.golden_u_lang.detach().abs().amax() > 1e-8).float()
                if self.golden_u_lang.numel() > 0
                else torch.zeros((), dtype=torch.float32, device=dev_c)
            )
            valid_ro = n_ro > 1e-5
            gs_tok = torch.where(valid_ro, (1.0 - (n_do / n_ro.clamp(min=1e-5)).clamp(0.0, 1.0)), 0.0)
            gs_strip = has_gs * (gs_tok.sum() / valid_ro.float().sum().clamp(min=1.0))
            self._last_compass_stats_t[0].copy_(torch.nan_to_num(n_dl.mean(), nan=0.0, posinf=1e6, neginf=0.0))
            self._last_compass_stats_t[1].copy_(torch.nan_to_num(n_do.mean(), nan=0.0, posinf=1e6, neginf=0.0))
            self._last_compass_stats_t[2].copy_(torch.nan_to_num(n_dg.mean(), nan=0.0, posinf=1e6, neginf=0.0))
            self._last_compass_stats_t[3].copy_(cos_lo.clamp(-1.0, 1.0).mean())
            self._last_compass_stats_t[4].copy_(torch.nan_to_num(gs_strip, nan=0.0, posinf=1.0, neginf=0.0))
        tri = torch.cat((d_local, d_origin, d_goal), dim=-1)
        if self.tri_in_padded > tri.shape[-1]:
            pad = torch.zeros(*tri.shape[:-1], self.tri_in_padded - tri.shape[-1], dtype=tri.dtype, device=tri.device)
            tri = torch.cat((tri, pad), dim=-1)
        return self.tri_compass_e8(project_rows_to_unit_sphere(tri))

    def forward_sequence(
        self,
        h_form: torch.Tensor,
        h_world: torch.Tensor,
        surprise: torch.Tensor,
        state: Optional[KalmanBusState] = None,
        chunk_size: int = 32,
        v_shock_hint: Optional[torch.Tensor] = None,
        byte_ids: Optional[torch.Tensor] = None,
        turn_reset: Optional[torch.Tensor] = None,
        read_only_state: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, KalmanBusState]:
        """Parallel sequence forward returning `(h_form_phased, bus_ctx, uscar_res, new_state)`."""
        bsz, seq_len, _ = h_world.shape
        dev = h_world.device
        st = self.init_state(bsz, dev) if state is None else state
        s_dt = self.state_dtype
        if seq_len == 0:
            hf_empty = h_form[:, :0, :]
            bus_dtype = torch.promote_types(h_world.dtype, self.tier_mix.dtype)
            bus_empty = torch.zeros((bsz, 0, self.d_bus), dtype=bus_dtype, device=dev)
            res_empty = torch.zeros((bsz, 0), dtype=h_world.dtype, device=dev)
            return hf_empty, bus_empty, res_empty, st

        ds = 0.02 + 0.98 * surprise.clamp(0.0, 1.0)
        prop_t = st.proper_time.unsqueeze(-1) + torch.cumsum(ds, dim=-1)  # [B, T]
        hf_phased = apply_relativistic_proper_time_phase(h_form, prop_t, self.inv_freq)

        # Pre-Phase content-addressed `(q, k_ctx)` so `"PIN="` matches `"PIN="` at ANY distance `T -> inf`!
        q, k_ctx, v, beta = self._extract_qkv_beta(h_form, h_world, surprise, v_shock_hint=v_shock_hint)
        if self.collect_telemetry:
            bf = beta.detach().float()
            if self._last_wave_stats_t is None or self._last_wave_stats_t.device != dev:
                self._last_wave_stats_t = torch.zeros((2,), dtype=torch.float32, device=dev)
            self._last_wave_stats_t[0].copy_(bf.mean())
            self._last_wave_stats_t[1].copy_((bf > 1e-4).float().mean())

        # Causal Transition Binding (`Prefix_{t-1} -> Shock_t`): native 1-hop Induction Scar!
        has_prev_k = st.has_prev_key
        k_prev_in = st.k_prev
        k_first = torch.where(has_prev_k.unsqueeze(-1), k_prev_in, torch.zeros_like(k_ctx[:, 0, :]))
        b_first = torch.where(has_prev_k.unsqueeze(-1), beta[:, 0, :], torch.zeros_like(beta[:, 0, :]))
        if seq_len > 1:
            k_bind = torch.cat((k_first.unsqueeze(1), k_ctx[:, :-1, :]), dim=1)
            beta_bind = torch.cat((b_first.unsqueeze(1), beta[:, 1:, :]), dim=1)
        else:
            k_bind = k_first.unsqueeze(1)
            beta_bind = b_first.unsqueeze(1)

        # 1. Fast Episodic Tier A: Parallel Chunkwise WY Channel-Selective Kalman-Scar (`O(1)`)
        if self.enable_kalman_fast:
            w0_f32 = st.unpack_w_fast(torch.float32)
            kalman_out, w_final = chunkwise_wy_channel_selective_scan(
                q=q, k=k_bind, v=v, beta=beta_bind, w0=w0_f32, chunk_size=chunk_size
            )
            kalman_flat = kalman_out.reshape(bsz, seq_len, self.d_bus)
        else:
            w_final = st.unpack_w_fast(torch.float32)
            kalman_flat = torch.zeros(bsz, seq_len, self.d_bus, dtype=v.dtype, device=dev)

        # 2. Fast Sensory Ring Tier B: Proper-time phased local window `[t - ring_len .. t - 1]`
        key_freq_seq = self.key_inv_freq.to(dev)
        q_ring = apply_relativistic_proper_time_phase(q, prop_t, key_freq_seq)
        k_ring = apply_relativistic_proper_time_phase(k_ctx, prop_t, key_freq_seq)
        v_flat = v.reshape(bsz, seq_len, self.d_bus)

        # 2.5. Long-Horizon Biorthogonal Dual Shock Bank (`O(1)` `M_biorth` slots, `K_tilde K^T ≈ I`, `Delta = +0 B`)
        if self.biorth_slots > 0:
            cur_bk = (
                st.biorth_keys.detach().to(s_dt).clone()
                if st.biorth_keys is not None
                else torch.zeros(bsz, self.biorth_slots, self.d_key, dtype=s_dt, device=dev)
            )
            cur_bv = (
                st.biorth_vals.detach().to(s_dt).clone()
                if st.biorth_vals is not None
                else torch.zeros(bsz, self.biorth_slots, self.d_bus, dtype=s_dt, device=dev)
            )
            cur_bsal = (
                st.biorth_salience.detach().clone()
                if st.biorth_salience is not None
                else torch.full((bsz, self.biorth_slots), -1.0, dtype=torch.float32, device=dev)
            )
            cur_bval = (
                st.biorth_valid.detach().clone()
                if st.biorth_valid is not None
                else torch.zeros(bsz, self.biorth_slots, dtype=torch.bool, device=dev)
            )
            biorth_chunks: List[torch.Tensor] = []
            sal_seq = beta_bind.mean(dim=-1).detach()  # [B, T]
            k_bind_det = k_bind.detach()
            v_flat_det = v_flat.detach()
            b_stride = self._eff_biorth_sync_stride
            new_pk: Optional[torch.Tensor] = None
            new_pv: Optional[torch.Tensor] = None
            new_ps: Optional[torch.Tensor] = None
            new_plen: int = 0
            if b_stride >= 2:
                s_ep = b_stride
                pend_is_tensor: bool = isinstance(st.biorth_pend_len, torch.Tensor)
                if pend_is_tensor:
                    assert isinstance(st.biorth_pend_len, torch.Tensor)
                    has_pend_bufs: bool = (
                        st.biorth_pend_keys is not None
                        and st.biorth_pend_vals is not None
                        and st.biorth_pend_sal is not None
                    )
                    plen_dev = (
                        st.biorth_pend_len.to(device=dev, dtype=torch.long).reshape(()).clamp(0, s_ep - 1)
                        if has_pend_bufs
                        else torch.zeros((), dtype=torch.long, device=dev)
                    )
                    tot_dev = plen_dev + seq_len
                    rem_dev = tot_dev % s_ep

                    comb_len: int = s_ep + seq_len
                    u_idx = torch.arange(comb_len, device=dev, dtype=torch.long)
                    in_pend = u_idx < plen_dev
                    in_seq = (u_idx >= plen_dev) & (u_idx < tot_dev)
                    pend_u = u_idx.clamp(0, s_ep - 1)
                    seq_u = (u_idx - plen_dev).clamp(0, max(0, seq_len - 1))

                    if (
                        st.biorth_pend_keys is not None
                        and st.biorth_pend_vals is not None
                        and st.biorth_pend_sal is not None
                    ):
                        pk_pad = st.biorth_pend_keys.detach().to(k_bind_det.dtype)[:, pend_u, :]
                        pv_pad = st.biorth_pend_vals.detach().to(v_flat_det.dtype)[:, pend_u, :]
                        ps_pad = st.biorth_pend_sal.detach().to(sal_seq.dtype)[:, pend_u]
                    else:
                        pk_pad = torch.zeros((bsz, comb_len, self.d_key), dtype=k_bind_det.dtype, device=dev)
                        pv_pad = torch.zeros((bsz, comb_len, self.d_bus), dtype=v_flat_det.dtype, device=dev)
                        ps_pad = torch.full((bsz, comb_len), -2.0, dtype=sal_seq.dtype, device=dev)

                    sk_pad = k_bind_det[:, seq_u, :]
                    sv_pad = v_flat_det[:, seq_u, :]
                    ss_pad = sal_seq[:, seq_u]

                    comb_k = torch.where(
                        in_pend.view(1, comb_len, 1),
                        pk_pad,
                        torch.where(in_seq.view(1, comb_len, 1), sk_pad, torch.zeros_like(sk_pad)),
                    )
                    comb_v = torch.where(
                        in_pend.view(1, comb_len, 1),
                        pv_pad,
                        torch.where(in_seq.view(1, comb_len, 1), sv_pad, torch.zeros_like(sv_pad)),
                    )
                    comb_s = torch.where(
                        in_pend.view(1, comb_len),
                        ps_pad,
                        torch.where(in_seq.view(1, comb_len), ss_pad, torch.full_like(ss_pad, -2.0)),
                    )

                    t_idx = torch.arange(seq_len, device=dev, dtype=torch.long)
                    tok_ep = torch.div(plen_dev + t_idx, s_ep, rounding_mode="floor")

                    b_read_acc = biorthogonal_shock_bank_read(
                        q,
                        cur_bk,
                        cur_bv,
                        cur_bval,
                        self.biorth_kappa,
                        ridge_lambda=self.biorth_lambda,
                        num_buckets=self.biorth_buckets,
                        oblique_projector=self._oblique_projector,
                        oblique_ridge=self.oblique_ridge,
                    )
                    max_commits: int = (s_ep - 1 + seq_len) // s_ep
                    for e_idx in range(max_commits):
                        commit_ok = ((e_idx + 1) * s_ep) <= tot_dev
                        prev_bk = cur_bk.clone()
                        prev_bv = cur_bv.clone()
                        prev_bsal = cur_bsal.clone()
                        prev_bval = cur_bval.clone()
                        ep_lo: int = e_idx * s_ep
                        ep_hi: int = ep_lo + s_ep
                        self._commit_biorth_epoch_(
                            cur_bk,
                            cur_bv,
                            cur_bsal,
                            cur_bval,
                            comb_k[:, ep_lo:ep_hi, :],
                            comb_v[:, ep_lo:ep_hi, :],
                            comb_s[:, ep_lo:ep_hi],
                        )
                        cur_bk = torch.where(commit_ok, cur_bk, prev_bk)
                        cur_bv = torch.where(commit_ok, cur_bv, prev_bv)
                        cur_bsal = torch.where(commit_ok, cur_bsal, prev_bsal)
                        cur_bval = torch.where(commit_ok, cur_bval, prev_bval)

                        b_read_post = biorthogonal_shock_bank_read(
                            q,
                            cur_bk,
                            cur_bv,
                            cur_bval,
                            self.biorth_kappa,
                            ridge_lambda=self.biorth_lambda,
                            num_buckets=self.biorth_buckets,
                            oblique_projector=self._oblique_projector,
                            oblique_ridge=self.oblique_ridge,
                        )
                        ep_match = (tok_ep == (e_idx + 1)).view(1, seq_len, 1)
                        b_read_acc = torch.where(ep_match, b_read_post, b_read_acc)

                    biorth_chunks.append(b_read_acc)

                    tail_offs = torch.arange(s_ep, device=dev, dtype=torch.long)
                    tail_u = ((tot_dev - rem_dev) + tail_offs).clamp(0, comb_len - 1)
                    tail_valid = tail_offs < rem_dev
                    new_pk = torch.where(
                        tail_valid.view(1, s_ep, 1),
                        comb_k[:, tail_u, :].to(s_dt),
                        torch.zeros(bsz, s_ep, self.d_key, dtype=s_dt, device=dev),
                    )
                    new_pv = torch.where(
                        tail_valid.view(1, s_ep, 1),
                        comb_v[:, tail_u, :].to(s_dt),
                        torch.zeros(bsz, s_ep, self.d_bus, dtype=s_dt, device=dev),
                    )
                    new_ps = torch.where(
                        tail_valid.view(1, s_ep),
                        comb_s[:, tail_u].to(torch.float32),
                        torch.full((bsz, s_ep), -1.0, dtype=torch.float32, device=dev),
                    )
                    new_plen: int | torch.Tensor = rem_dev.to(st.biorth_pend_len.dtype)
                else:
                    p0 = (
                        st.biorth_pend_len
                        if (st.biorth_pend_keys is not None and not isinstance(st.biorth_pend_len, torch.Tensor))
                        else 0
                    )
                    if (
                        p0 > 0
                        and st.biorth_pend_keys is not None
                        and st.biorth_pend_vals is not None
                        and st.biorth_pend_sal is not None
                    ):
                        all_k = torch.cat((st.biorth_pend_keys[:, :p0, :].detach().to(k_bind_det.dtype), k_bind_det), dim=1)
                        all_v = torch.cat((st.biorth_pend_vals[:, :p0, :].detach().to(v_flat_det.dtype), v_flat_det), dim=1)
                        all_s = torch.cat((st.biorth_pend_sal[:, :p0].detach().to(sal_seq.dtype), sal_seq), dim=1)
                    else:
                        p0 = 0
                        all_k, all_v, all_s = k_bind_det, v_flat_det, sal_seq
                    tot_l = p0 + seq_len
                    for e_start in range(0, tot_l, s_ep):
                        q_lo = max(0, e_start - p0)
                        q_hi = min(seq_len, e_start + s_ep - p0)
                        if q_lo < q_hi:
                            biorth_chunks.append(
                                biorthogonal_shock_bank_read(
                                    q[:, q_lo:q_hi, :],
                                    cur_bk,
                                    cur_bv,
                                    cur_bval,
                                    self.biorth_kappa,
                                    ridge_lambda=self.biorth_lambda,
                                    num_buckets=self.biorth_buckets,
                                    oblique_projector=self._oblique_projector,
                                    oblique_ridge=self.oblique_ridge,
                                )
                            )
                        if e_start + s_ep <= tot_l:
                            self._commit_biorth_epoch_(
                                cur_bk,
                                cur_bv,
                                cur_bsal,
                                cur_bval,
                                all_k[:, e_start : e_start + s_ep, :],
                                all_v[:, e_start : e_start + s_ep, :],
                                all_s[:, e_start : e_start + s_ep],
                            )
                    rem = tot_l % s_ep
                    new_pk = torch.zeros(bsz, s_ep, self.d_key, dtype=s_dt, device=dev)
                    new_pv = torch.zeros(bsz, s_ep, self.d_bus, dtype=s_dt, device=dev)
                    new_ps = torch.full((bsz, s_ep), -1.0, dtype=torch.float32, device=dev)
                    if rem > 0:
                        new_pk[:, :rem, :] = all_k[:, tot_l - rem :, :].to(s_dt)
                        new_pv[:, :rem, :] = all_v[:, tot_l - rem :, :].to(s_dt)
                        new_ps[:, :rem] = all_s[:, tot_l - rem :].to(torch.float32)
                    new_plen = int(rem)
            else:
                # `b_stride == 1` (`_eff_biorth_sync_stride` is guaranteed >= 1, 0 host syncs)
                q_clean_seq = _unit_clamp_hi_2e(q.float())
                if self._oblique_projector is not None:
                    q_clean_seq = _apply_behrens_scharf_query_clean(
                        qf=q_clean_seq,
                        k_m=cur_bk.float(),
                        b_valid=cur_bval,
                        oblique_projector=self._oblique_projector,
                        oblique_ridge=self.oblique_ridge,
                    )
                    q_clean_seq = _unit_clamp_hi_2e(q_clean_seq)
                cand_ok_all = (sal_seq > self.biorth_write_thresh) & ((k_bind_det * k_bind_det).sum(dim=-1) >= 0.25)
                use_bkt_pre = (
                    self.biorth_buckets > 1
                    and self.biorth_slots >= self.biorth_buckets
                    and (self.biorth_slots % self.biorth_buckets == 0)
                )
                if use_bkt_pre:
                    p_hash_seq = build_spherical_hash_bucket_poles(self.biorth_buckets, self.d_key, dev)
                    b_scores_all: Optional[torch.Tensor] = torch.matmul(k_bind_det.float(), p_hash_seq.T)
                else:
                    b_scores_all = None
                for t_ev in range(seq_len):
                    b_read = biorthogonal_shock_bank_read(
                        q_clean_seq[:, t_ev : t_ev + 1, :],
                        cur_bk,
                        cur_bv,
                        cur_bval,
                        self.biorth_kappa,
                        ridge_lambda=self.biorth_lambda,
                        num_buckets=self.biorth_buckets,
                        oblique_projector=self._oblique_projector,
                        oblique_ridge=self.oblique_ridge,
                        q_precleaned=True,
                    )
                    biorth_chunks.append(b_read)
                    biorthogonal_shock_bank_insert_step_(
                        cur_bk,
                        cur_bv,
                        cur_bsal,
                        cur_bval,
                        k_bind_det[:, t_ev, :],
                        v_flat_det[:, t_ev, :],
                        sal_seq[:, t_ev],
                        write_thresh=self.biorth_write_thresh,
                        num_buckets=self.biorth_buckets,
                        cand_ok_pre=cand_ok_all[:, t_ev],
                        b_scores_pre=b_scores_all[:, t_ev, :] if b_scores_all is not None else None,
                    )
            biorth_out = self.biorth_gain.clamp(min=0.0) * torch.cat(biorth_chunks, dim=1).to(v_flat.dtype)
        else:
            cur_bk, cur_bv, cur_bsal, cur_bval = None, None, None, None
            new_pk, new_pv, new_ps, new_plen = None, None, None, 0
            biorth_out = torch.zeros_like(v_flat)
        kap = self.ring_kappa.clamp(-0.1, 0.85)
        ring_out, new_ring_k, new_ring_v, new_ring_val = sliding_ring_spherical_cap_read(
            q_ring=q_ring,
            ring_keys_prev=st.ring_keys,
            ring_vals_prev=st.ring_vals,
            ring_valid_prev=st.ring_valid,
            k_ring=k_ring,
            v_flat=v_flat,
            ring_len=self.ring_len,
            kap=kap,
        )

        # 3. Medium Tier: Detached `.uscar` Universal Poles on `S^{D_w-1}`
        uscar_out, uscar_res = self.uscar_store.query(h_world)

        # 4. Kinematic Spherical `Tri-Compass` (`Delta_local, Delta_origin, Delta_goal`) + `GoldenSlice` `P_perp_lang`
        h_orig_seq, final_h_orig, final_origin_norm, final_origin_cnt, final_origin_frozen = (
            self.compute_causal_origin_sequence(
                h_world,
                st=st,
                byte_ids=byte_ids,
                turn_reset=turn_reset,
            )
        )
        has_orig_in = st.has_origin
        h_prev_in = st.h_prev
        h_prev_seq = torch.cat(
            (
                torch.where(has_orig_in.unsqueeze(-1), h_prev_in, h_world[:, 0, :]).unsqueeze(1),
                h_world[:, :-1, :],
            ),
            dim=1,
        )
        goal_dir = project_rows_to_unit_sphere(kalman_flat + biorth_out + ring_out + uscar_out + 1e-6)
        if goal_dir.shape[-1] != self.d_world:
            if goal_dir.shape[-1] > self.d_world:
                goal_w = project_rows_to_unit_sphere(goal_dir[..., : self.d_world])
            else:
                pad_g = torch.zeros(bsz, seq_len, self.d_world - goal_dir.shape[-1], device=dev, dtype=goal_dir.dtype)
                goal_w = project_rows_to_unit_sphere(torch.cat((goal_dir, pad_g), dim=-1))
        else:
            goal_w = goal_dir

        tri_out = self._compute_tri_compass(h_world, h_prev_seq, h_orig_seq, goal_w)
        if self.collect_telemetry:
            if self._last_compass_stats_t is None or self._last_compass_stats_t.device != dev:
                self._last_compass_stats_t = torch.zeros((8,), dtype=torch.float32, device=dev)
            if self._oblique_projector is not None and cur_bk is not None and cur_bval is not None and seq_len > 0:
                q_sl = _unit_clamp_hi_2e(q[:, : min(8, seq_len), :].detach().float())
                q_cl = _unit_clamp_hi_2e(
                    _apply_behrens_scharf_query_clean(
                        qf=q_sl,
                        k_m=cur_bk.detach().float(),
                        b_valid=cur_bval.detach(),
                        oblique_projector=self._oblique_projector,
                        oblique_ridge=self.oblique_ridge,
                    )
                )
                bs_clean_t = (1.0 - (q_sl * q_cl).sum(dim=-1).clamp(-1.0, 1.0)).clamp(min=0.0).mean()
                self._last_compass_stats_t[5].copy_(bs_clean_t)
            else:
                self._last_compass_stats_t[5].zero_()
            if cur_bsal is not None and cur_bval is not None and cur_bsal.numel() > 0:
                bv_f = cur_bval.detach().float()
                bs_pos = torch.where(
                    cur_bval.detach(),
                    torch.nan_to_num(cur_bsal.detach().float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(min=0.0),
                    0.0,
                )
                self._last_compass_stats_t[6].copy_(bs_pos.sum() / bv_f.sum().clamp(min=1.0))
                self._last_compass_stats_t[7].copy_(bs_pos.amax())
            else:
                self._last_compass_stats_t[6].zero_()
                self._last_compass_stats_t[7].zero_()
        tm = self.tier_mix
        # Keep `bus_ctx` physically zero-preserving (`tanh`-like bounded `x / sqrt(1 + ||x||^2)` instead of `x / ||x||`!)
        # so empty memory (`W_fast @ q == 0` at 1st `PIN=`) emits `0.0` vacuum instead of unit-norm noise!
        raw_bus = (
            tm[0] * (kalman_flat / math.sqrt(float(self.num_subspaces)))
            + biorth_out
            + tm[1] * ring_out
            + tm[2] * uscar_out
            + 0.10 * tm[3] * tri_out
        )
        bus_ctx = raw_bus * torch.rsqrt(1.0 + (raw_bus * raw_bus).sum(dim=-1, keepdim=True))

        if read_only_state:
            return hf_phased, bus_ctx, uscar_res, st

        # Update constant-size `O(1)` state (`Delta = +0 B`!) with exact circular `repulsive_ptr` parity
        new_rep = st.repulsive_ring.to(s_dt).clone()
        r_rep = max(1, int(self.repulsive_len))
        n_tail = min(seq_len, r_rep)
        t_base = seq_len - n_tail
        if isinstance(st.repulsive_ptr, torch.Tensor):
            p_cur_t = st.repulsive_ptr.to(device=dev, dtype=torch.long) % r_rep
            if n_tail > 0:
                slot_idx_t = (p_cur_t + t_base + torch.arange(n_tail, device=dev, dtype=torch.long)) % r_rep
                new_rep.scatter_(
                    1,
                    slot_idx_t.view(1, n_tail, 1).expand(bsz, n_tail, self.d_world),
                    h_world[:, t_base:, :].detach().to(s_dt),
                )
            new_rep_ptr: int | torch.Tensor = (p_cur_t + seq_len) % r_rep
        else:
            p_cur: int = st.repulsive_ptr % r_rep
            if n_tail > 0:
                slot_idx = (p_cur + t_base + torch.arange(n_tail, device=dev, dtype=torch.long)) % r_rep
                new_rep.index_copy_(1, slot_idx, h_world[:, t_base:, :].detach().to(s_dt))
            new_rep_ptr = int((p_cur + seq_len) % r_rep)

        wf_out, wf_scale_out = self._pack_w_fast_out(w_final)

        new_state = KalmanBusState(
            w_fast=wf_out,
            k_prev=k_ctx[:, -1, :].detach().clone(),
            has_prev_key=torch.ones(bsz, dtype=torch.bool, device=dev),
            recent_bytes=st.recent_bytes.clone(),
            recent_len=(
                st.recent_len.detach().clone()
                if isinstance(st.recent_len, torch.Tensor)
                else st.recent_len
            ),
            ring_keys=new_ring_k.to(s_dt),
            ring_vals=new_ring_v.to(s_dt),
            ring_valid=new_ring_val,
            ring_ptr=(
                torch.zeros((), dtype=st.ring_ptr.dtype, device=dev)
                if isinstance(st.ring_ptr, torch.Tensor)
                else 0
            ),
            proper_time=prop_t[:, -1].detach().clone(),
            h_origin=final_h_orig.detach().clone(),
            has_origin=torch.ones(bsz, dtype=torch.bool, device=dev),
            h_prev=h_world[:, -1, :].detach().clone(),
            repulsive_ring=new_rep,
            repulsive_ptr=new_rep_ptr,
            biorth_keys=cur_bk,
            biorth_vals=cur_bv,
            biorth_salience=cur_bsal,
            biorth_valid=cur_bval,
            biorth_pend_keys=new_pk,
            biorth_pend_vals=new_pv,
            biorth_pend_sal=new_ps,
            biorth_pend_len=new_plen,
            origin_sum_norm=final_origin_norm.detach().clone(),
            origin_count=final_origin_cnt.detach().clone(),
            origin_frozen=final_origin_frozen.detach().clone(),
            w_fast_scale=wf_scale_out,
            f2_patch_age=(
                st.f2_patch_age.detach().clone()
                if st.f2_patch_age is not None
                else torch.zeros(bsz, dtype=torch.int32, device=dev)
            ),
        )
        return hf_phased, bus_ctx, uscar_res, new_state

    @torch.no_grad()
    def step_pulse(
        self,
        h_form_t: torch.Tensor,
        h_world_t: torch.Tensor,
        surprise_t: torch.Tensor,
        state: KalmanBusState,
        virtual_delta: Optional[VirtualGhostJumpDelta] = None,
        mutate_state: bool = True,
        v_shock_hint_t: Optional[torch.Tensor] = None,
        byte_id_t: Optional[torch.Tensor | int] = None,
        turn_reset: Optional[torch.Tensor | bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Single-pulse `O(1)` inference step (`mutate_state=False` enables 0-copy Ghost-Jump Scouts!)."""
        dev = h_world_t.device
        ds = 0.02 + 0.98 * surprise_t.clamp(0.0, 1.0)
        prop_t = state.proper_time + ds  # [B]
        hf_phased = apply_relativistic_proper_time_phase(h_form_t, prop_t, self.inv_freq)

        q, k_ctx, v, beta = self._extract_qkv_beta(h_form_t, h_world_t, surprise_t, v_shock_hint=v_shock_hint_t)
        k_bind = torch.where(state.has_prev_key.unsqueeze(-1), state.k_prev, torch.zeros_like(k_ctx))
        beta_bind = torch.where(state.has_prev_key.unsqueeze(-1), beta, torch.zeros_like(beta))

        w_fast_f32 = state.unpack_w_fast(torch.float32)

        # Causal pre-write readout from `state.w_fast` (+ optional virtual Ghost-Jump deltas!)
        if self.enable_kalman_fast:
            kalman_g = torch.matmul(w_fast_f32, q.unsqueeze(1).unsqueeze(-1)).squeeze(-1)  # [B, G, d_sub]
            if virtual_delta is not None and virtual_delta.keys.shape[1] > 0:
                vk_q = torch.matmul(virtual_delta.keys, q.unsqueeze(-1))  # [B, S, 1]
                kalman_g = kalman_g + (virtual_delta.delta_vals * vk_q.unsqueeze(-1)).sum(dim=1)
            kalman_flat = kalman_g.reshape(h_world_t.shape[0], self.d_bus)
        else:
            kalman_flat = torch.zeros(h_world_t.shape[0], self.d_bus, dtype=v.dtype, device=dev)

        # Proper-time phased local ring readout
        if self.ring_len > 0 and state.ring_keys.shape[1] > 0:
            key_freq = self.key_inv_freq.to(dev)
            q_ring = apply_relativistic_proper_time_phase(q, prop_t, key_freq)
            k_ring = apply_relativistic_proper_time_phase(k_ctx, prop_t, key_freq)
            rk_f = state.ring_keys.float() if state.ring_keys.dtype != torch.float32 else state.ring_keys
            rk_f = torch.where(state.ring_valid.unsqueeze(-1), rk_f, torch.zeros_like(rk_f))
            rk_f = _unit_clamp_hi_2e(rk_f)
            q_ring_eff = _unit_clamp_hi_2e(q_ring.float())
            sim_r = torch.matmul(rk_f, q_ring_eff.unsqueeze(-1)).squeeze(-1).clamp(-1e8, 1e8)  # [B, R]
            kap = self.ring_kappa.float().clamp(-0.1, 0.85)
            rw = (2.0 * c1_spherical_cap_resonance(sim_r, kap)).clamp(0.0, 1.0) * state.ring_valid.float()
            rw_norm = rw / (0.5 + rw.sum(dim=-1, keepdim=True))
            rv_f = state.ring_vals.to(rw_norm.dtype) if state.ring_vals.dtype != rw_norm.dtype else state.ring_vals
            rv_f = torch.where(state.ring_valid.unsqueeze(-1), rv_f, torch.zeros_like(rv_f))
            ring_out = torch.matmul(rw_norm.unsqueeze(1), rv_f).squeeze(1)
            ring_out = ring_out.to(v.dtype) if ring_out.dtype != v.dtype else ring_out
        else:
            k_ring = None
            ring_out = torch.zeros(h_world_t.shape[0], self.d_bus, dtype=v.dtype, device=dev)

        if self.biorth_slots > 0 and state.biorth_keys is not None and state.biorth_vals is not None and state.biorth_valid is not None:
            biorth_t = self.biorth_gain.clamp(min=0.0) * biorthogonal_shock_bank_read(
                q.unsqueeze(1),
                state.biorth_keys,
                state.biorth_vals,
                state.biorth_valid,
                self.biorth_kappa,
                ridge_lambda=self.biorth_lambda,
                num_buckets=self.biorth_buckets,
                oblique_projector=self._oblique_projector,
                oblique_ridge=self.oblique_ridge,
            ).squeeze(1).to(v.dtype)
        else:
            biorth_t = torch.zeros(h_world_t.shape[0], self.d_bus, dtype=v.dtype, device=dev)

        uscar_out, uscar_res = self.uscar_store.query(h_world_t)

        h_orig, final_h_orig, origin_norm_new, origin_cnt_new, origin_frozen_new = self.compute_causal_origin_step(
            h_world_t,
            state=state,
            byte_id_t=byte_id_t,
            turn_reset=turn_reset,
        )
        h_prev = torch.where(state.has_origin.unsqueeze(-1), state.h_prev, h_world_t)
        goal_dir = project_rows_to_unit_sphere(kalman_flat + biorth_t + ring_out + uscar_out + 1e-6)
        if goal_dir.shape[-1] > self.d_world:
            goal_w = project_rows_to_unit_sphere(goal_dir[..., : self.d_world])
        elif goal_dir.shape[-1] < self.d_world:
            pad_g = torch.zeros(h_world_t.shape[0], self.d_world - goal_dir.shape[-1], device=dev)
            goal_w = project_rows_to_unit_sphere(torch.cat((goal_dir, pad_g), dim=-1))
        else:
            goal_w = goal_dir

        tri_out = self._compute_tri_compass(h_world_t, h_prev, h_orig, goal_w)
        tm = self.tier_mix
        raw_bus = (
            tm[0] * (kalman_flat / math.sqrt(float(self.num_subspaces)))
            + biorth_t
            + tm[1] * ring_out
            + tm[2] * uscar_out
            + 0.10 * tm[3] * tri_out
        )
        bus_ctx = raw_bus * torch.rsqrt(1.0 + (raw_bus * raw_bus).sum(dim=-1, keepdim=True))

        # Compute Causal Transition rank-1 innovation `delta_v = beta_bind * (v - W k_bind)`
        wk = torch.matmul(w_fast_f32, k_bind.unsqueeze(1).unsqueeze(-1)).squeeze(-1)  # [B, G, d_sub]
        if virtual_delta is not None and virtual_delta.keys.shape[1] > 0:
            vk_k = torch.matmul(virtual_delta.keys, k_bind.unsqueeze(-1))
            wk = wk + (virtual_delta.delta_vals * vk_k.unsqueeze(-1)).sum(dim=1)
        delta_v = beta_bind.unsqueeze(-1) * (v - wk)  # [B, G, d_sub]

        if mutate_state:
            if self.enable_kalman_fast:
                state.pack_w_fast_(w_fast_f32 + torch.matmul(delta_v.unsqueeze(-1), k_bind.unsqueeze(1).unsqueeze(-2)))
            if (
                self.biorth_slots > 0
                and state.biorth_keys is not None
                and state.biorth_vals is not None
                and state.biorth_salience is not None
                and state.biorth_valid is not None
            ):
                eff_s_step = self._eff_biorth_sync_stride
                if (
                    eff_s_step >= 2
                    and state.biorth_pend_keys is not None
                    and state.biorth_pend_vals is not None
                    and state.biorth_pend_sal is not None
                ):
                    bsz_p: int = int(h_world_t.shape[0])
                    if isinstance(state.biorth_pend_len, torch.Tensor):
                        plen_t = state.biorth_pend_len
                        slot_mask = (
                            torch.arange(eff_s_step, device=dev, dtype=torch.long)
                            == plen_t.to(device=dev, dtype=torch.long).clamp(0, eff_s_step - 1)
                        )
                        state.biorth_pend_keys.copy_(
                            torch.where(
                                slot_mask.view(1, eff_s_step, 1),
                                k_bind.unsqueeze(1).to(state.biorth_pend_keys.dtype),
                                state.biorth_pend_keys,
                            )
                        )
                        state.biorth_pend_vals.copy_(
                            torch.where(
                                slot_mask.view(1, eff_s_step, 1),
                                v.reshape(bsz_p, 1, self.d_bus).to(state.biorth_pend_vals.dtype),
                                state.biorth_pend_vals,
                            )
                        )
                        state.biorth_pend_sal.copy_(
                            torch.where(
                                slot_mask.view(1, eff_s_step),
                                beta_bind.mean(dim=-1, keepdim=True).to(state.biorth_pend_sal.dtype),
                                state.biorth_pend_sal,
                            )
                        )
                        plen_next = plen_t.to(device=dev, dtype=torch.long) + 1
                        do_commit_t = plen_next >= eff_s_step
                        ep_sal_masked = torch.where(
                            do_commit_t,
                            state.biorth_pend_sal,
                            torch.full_like(state.biorth_pend_sal, -2.0),
                        )
                        self._commit_biorth_epoch_(
                            state.biorth_keys,
                            state.biorth_vals,
                            state.biorth_salience,
                            state.biorth_valid,
                            state.biorth_pend_keys,
                            state.biorth_pend_vals,
                            ep_sal_masked,
                        )
                        state.biorth_pend_sal.copy_(
                            torch.where(
                                do_commit_t,
                                torch.full_like(state.biorth_pend_sal, -1.0),
                                state.biorth_pend_sal,
                            )
                        )
                        plen_t.copy_(
                            torch.where(do_commit_t, torch.zeros_like(plen_next), plen_next).to(plen_t.dtype)
                        )
                    else:
                        plen: int = state.biorth_pend_len
                        state.biorth_pend_keys[:, plen, :] = k_bind.to(state.biorth_pend_keys.dtype)
                        state.biorth_pend_vals[:, plen, :] = v.reshape(bsz_p, self.d_bus).to(state.biorth_pend_vals.dtype)
                        state.biorth_pend_sal[:, plen] = beta_bind.mean(dim=-1)
                        plen += 1
                        if plen >= eff_s_step:
                            self._commit_biorth_epoch_(
                                state.biorth_keys,
                                state.biorth_vals,
                                state.biorth_salience,
                                state.biorth_valid,
                                state.biorth_pend_keys,
                                state.biorth_pend_vals,
                                state.biorth_pend_sal,
                            )
                            state.biorth_pend_sal.fill_(-1.0)
                            plen = 0
                        state.biorth_pend_len = plen
                else:
                    biorthogonal_shock_bank_insert_step_(
                        state.biorth_keys,
                        state.biorth_vals,
                        state.biorth_salience,
                        state.biorth_valid,
                        k_bind,
                        v.reshape(h_world_t.shape[0], self.d_bus),
                        beta_bind.mean(dim=-1),
                        write_thresh=self.biorth_write_thresh,
                        num_buckets=self.biorth_buckets,
                    )
            state.k_prev.copy_(k_ctx)
            state.has_prev_key.fill_(True)
            if self.ring_len > 0 and state.ring_keys.shape[1] > 0 and k_ring is not None:
                state.ring_keys[:, :-1, :] = state.ring_keys[:, 1:, :].clone()
                state.ring_vals[:, :-1, :] = state.ring_vals[:, 1:, :].clone()
                state.ring_valid[:, :-1] = state.ring_valid[:, 1:].clone()
                state.ring_keys[:, -1, :] = k_ring.to(state.ring_keys.dtype)
                state.ring_vals[:, -1, :] = v.reshape(h_world_t.shape[0], self.d_bus).to(state.ring_vals.dtype)
                state.ring_valid[:, -1] = True
            state.proper_time.copy_(prop_t)
            state.h_origin.copy_(final_h_orig)
            state.has_origin.fill_(True)
            if state.origin_sum_norm is not None:
                state.origin_sum_norm.copy_(origin_norm_new)
            else:
                state.origin_sum_norm = origin_norm_new.detach().clone()
            if state.origin_count is not None:
                state.origin_count.copy_(origin_cnt_new)
            else:
                state.origin_count = origin_cnt_new.detach().clone()
            if state.origin_frozen is not None:
                state.origin_frozen.copy_(origin_frozen_new)
            else:
                state.origin_frozen = origin_frozen_new.detach().clone()
            state.h_prev.copy_(h_world_t)
            r_rep_step: int = max(1, int(self.repulsive_len))
            if isinstance(state.repulsive_ptr, torch.Tensor):
                rptr_t = state.repulsive_ptr
                r_mask = (
                    torch.arange(r_rep_step, device=dev, dtype=torch.long)
                    == (rptr_t.to(device=dev, dtype=torch.long) % r_rep_step)
                ).view(1, r_rep_step, 1)
                state.repulsive_ring.copy_(
                    torch.where(r_mask, h_world_t.unsqueeze(1).to(state.repulsive_ring.dtype), state.repulsive_ring)
                )
                rptr_t.copy_(((rptr_t.to(device=dev, dtype=torch.long) + 1) % r_rep_step).to(rptr_t.dtype))
            else:
                rptr_i: int = state.repulsive_ptr % r_rep_step
                state.repulsive_ring[:, rptr_i, :] = h_world_t.to(state.repulsive_ring.dtype)
                state.repulsive_ptr = (rptr_i + 1) % r_rep_step
            return hf_phased, bus_ctx, uscar_res, (k_bind, delta_v)

        return hf_phased, bus_ctx, uscar_res, (k_bind, delta_v)

    def repulsive_loop_penalty(self, h_world_cand: torch.Tensor, repulsive_ring: torch.Tensor) -> torch.Tensor:
        """Computes normalized `AURA` repulsive scar resonance in `[0, 1]` against recently visited unit poles."""
        # h_world_cand: [..., d_world], repulsive_ring: [..., R_rep, d_world]
        if h_world_cand.numel() == 0 or repulsive_ring.numel() == 0:
            return h_world_cand.new_zeros(h_world_cand.shape[:-1])
        hw_u = _unit_clamp_hi_2e(h_world_cand.float())
        ring_u = _unit_clamp_hi_2e(repulsive_ring.float())
        sim = torch.matmul(ring_u, hw_u.unsqueeze(-1)).squeeze(-1).clamp(-1.0, 1.0)  # [..., R_rep]
        return c1_spherical_cap_resonance(sim, 0.88).amax(dim=-1).clamp(0.0, 1.0).to(h_world_cand.dtype)

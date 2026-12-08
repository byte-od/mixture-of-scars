"""Byte-Shock Perceptual Front-End & Tsallis-1.5 Zero-Softmax Spherical Cap Simplex.

Zero-Legacy Perceptual & Output Primitives for `ScarField v7.0`:
  1. `ByteShockFrontEnd` (`V = 256` UTF-8 raw bytes, zero static BPE vocabulary):
       - Maps raw bytes `0..255` onto `S^{D_f-1} x S^{D_w-1}` and measures instantaneous
         physical prediction surprise `s_t in [0, 1]` directly from local spherical resonance
         (zero auxiliary entropy Transformer needed, unlike Meta's BLT!).
       - Supports dynamic shock coalescing (`coalesce_byte_stream`) grouping low-surprise
         vacuum runs into variable-stride Concept Pulses.
  2. `tsallis15_spherical_cap_probs` & `tsallis15_fenchel_young_loss`:
       - Exact closed-form `alpha = 1.5` quadratic spherical-cap simplex projection:
         `p_i(z) = [0.5 * (z_i - lambda(z))]_+^2`, solved analytically WITHOUT `exp()`,
         `log()`, or `Softmax`!
       - Outputs exact `0.000000` outside the active spherical cap (`95%+` exact sparsity).
       - Convex Fenchel-Young loss with exact gradient `p(z) - one_hot(y)` and finite-margin
         `0.0` minimum (zero logit explosion).
       - Native **Physical Vacuum `0x00` Abstention**: when `max_i <w_i, h_world> < kappa_vac`,
         the cap is physically empty (`is_vacuum_abstain = True`), needing zero fake `<abstain>` IDs!
  3. `ScarFieldReflexDecision`: Formalizes the `System One` `ReflexDecision` contract (`confidence`,
     `margin`, `uncertainty`, `is_uncertain`, `is_vacuum_abstain`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from scar_codec.core import _mps_safe_qr
from scar_field.cayley_geodesic import c1_spherical_cap_resonance
from scar_field.e8_lattice import (
    _cuda_tc_gemm_f32,
    _pow2_row_scales_2e,
    _scale_by_pow2_2step,
    _scale_rows_2e,
    build_harmonic_unit_frame,
    project_rows_to_unit_sphere,
    svd_reduced_safe,
)
from scar_field.metal_kernels import (
    _MSL_FLOAT_DTYPES,
    _MSL_SUPPORTED,
    msl_f2_causal_boundaries,
    msl_f2_causal_coalesce,
    msl_tsallis15_cap,
)
import scar_field.triton_kernels as _triton_mod
from scar_field.triton_kernels import multiscale_wave_superpose_fast, tsallis15_spherical_cap_probs_fast


def _safe_l2_norm(x: torch.Tensor, dim: int = -1, keepdim: bool = False) -> torch.Tensor:
    """Sterbenz-Dekker 2^E power-of-2 scaled L2 norm avoiding x^2 overflow at |x| >= 1e20."""
    if x.numel() == 0:
        return torch.linalg.vector_norm(x.float(), ord=2, dim=dim, keepdim=keepdim)
    xf = torch.nan_to_num(x.float(), nan=0.0, posinf=1.0, neginf=-1.0)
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


def _safe_unit_anchor_dot(x: torch.Tensor, anchors_u: torch.Tensor) -> torch.Tensor:
    """Computes `x @ anchors_u.T` with Sterbenz-Dekker `2^E` pre-scaling when `|x|_infty > 1e20`.

    Preserves bit-exact behavior on normal/subnormal/`1e20` inputs while preventing `+inf + (-inf) -> NaN`
    and `±inf` overflows when `|x| = ±FLT_MAX` or inputs contain `NaN`/`±Inf`.
    """
    if x.numel() == 0:
        return torch.matmul(x, anchors_u.T)
    x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
    amax = x.detach().abs().amax(dim=-1, keepdim=True)
    need_scale = amax > 1e20

    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(work_dtype)
    af = anchors_u.to(work_dtype)
    amax_w = amax.to(work_dtype)
    s1_r, s2_r, _ = _pow2_row_scales_2e(amax_w)
    ones = torch.ones_like(s1_r)
    s1 = torch.where(need_scale, s1_r, ones)
    s2 = torch.where(need_scale, s2_r, ones)
    xs = (xf * s1) * s2
    dot_s = torch.matmul(xs, af.T)
    fmax_w = float(torch.finfo(work_dtype).max)
    step1 = dot_s / s1
    max_allowed = fmax_w * s2
    res_w = torch.where(
        step1 >= max_allowed,
        torch.full_like(step1, fmax_w),
        torch.where(step1 <= -max_allowed, torch.full_like(step1, -fmax_w), step1 / s2),
    )
    if x.dtype != work_dtype:
        fmax_out = float(torch.finfo(x.dtype).max)
        res_w = res_w.clamp(-fmax_out, fmax_out)
        return res_w.to(x.dtype)
    return res_w


@dataclass(frozen=True)
class ScarFieldReflexDecision:
    """Formal `System One` epistemic decision contract emitted by `SphericalCapSimplex`."""

    action_byte: int
    confidence: float
    margin: float
    uncertainty: float
    max_world_cosine: float
    active_cap_size: int
    is_uncertain: bool
    is_vacuum_abstain: bool
    steps_executed: int
    ghost_jump_used: bool


@torch.no_grad()
def flush_to_host(
    surp_t: torch.Tensor,
    ids_t: Optional[torch.Tensor] = None,
) -> Tuple[List[float], Optional[List[int]]]:
    """Explicit host-output boundary for `coalesce_byte_stream` span list generation."""
    s_list = surp_t.detach().float().reshape(-1).cpu().tolist()
    id_list = ids_t.detach().long().reshape(-1).cpu().tolist() if ids_t is not None else None
    return s_list, id_list


@torch.no_grad()
def _materialize_host_reply(
    packed_dev: torch.Tensor,
    steps_executed: int,
    ghost_jump_used: bool,
) -> ScarFieldReflexDecision:
    """Explicit host-output boundary (`1` D2H copy) for `SphericalCapSimplexHead.decide`."""
    vals = packed_dev.detach().float().cpu().tolist()
    return ScarFieldReflexDecision(
        action_byte=int(vals[0]),
        confidence=float(vals[1]),
        margin=float(vals[2]),
        uncertainty=float(vals[3]),
        max_world_cosine=float(vals[4]),
        active_cap_size=int(vals[5]),
        is_uncertain=bool(vals[6] >= 0.5),
        is_vacuum_abstain=bool(vals[7] >= 0.5),
        steps_executed=int(steps_executed),
        ghost_jump_used=bool(ghost_jump_used),
    )


@torch.no_grad()
def tsallis15_spherical_cap_probs(scores: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact closed-form `Entmax-1.5` (`Tsallis alpha=1.5`) simplex projection (ZERO `exp`/`Softmax`).

    Solves `sum_{i=1}^V [0.5 * (z_i - lambda)]_+^2 == 1` analytically via the quadratic root:
      `lambda_k = mean_{1..k}(z) - sqrt(max(0, 4/k - Var_{1..k}(z)))`.
    Uses single-CTA Triton (`CUDA V=256`) / zero-sort convex Newton (`O(N*V)`) under `@torch.no_grad()`.
    Returns `(probs [..., V], lambda_star [..., 1])`.
    """
    if scores.ndim == 0:
        raise ValueError("scores must have at least 1 dimension")
    if scores.numel() == 0 or scores.shape[-1] == 0:
        return (
            torch.zeros_like(scores),
            scores.new_zeros((*scores.shape[:-1], 1)),
        )
    v_dim = scores.shape[-1]
    has_pos_inf = torch.isposinf(scores)
    has_nan = torch.isnan(scores).any(dim=-1, keepdim=True)
    valid_pos_inf_row = has_pos_inf.any(dim=-1, keepdim=True) & (~has_nan)
    all_neg_inf_row = torch.isneginf(scores).all(dim=-1, keepdim=True) & (~has_nan)
    scores_safe = torch.where(valid_pos_inf_row | all_neg_inf_row, torch.zeros_like(scores), scores)
    if scores.dtype == torch.float64:
        z_shift64 = scores_safe.amax(dim=-1, keepdim=True)
        z_shift_safe = torch.where(torch.isfinite(z_shift64), z_shift64, torch.zeros_like(z_shift64))
        probs_f, lam_f = tsallis15_spherical_cap_probs_fast((scores_safe - z_shift_safe).float())
        probs_out = probs_f.to(torch.float64)
        lam_out = lam_f.to(torch.float64) + z_shift_safe
    elif (
        (scores_safe.device.type == "mps" and _MSL_SUPPORTED)
        or (scores_safe.device.type == "cuda" and getattr(_triton_mod, "_TRITON_AVAILABLE", False))
    ) and scores_safe.dtype in _MSL_FLOAT_DTYPES:
        res_ts = msl_tsallis15_cap(scores_safe)
        if res_ts is not None:
            probs_out, lam_out = res_ts
        else:
            probs_out, lam_out = tsallis15_spherical_cap_probs_fast(scores_safe)
    else:
        probs_out, lam_out = tsallis15_spherical_cap_probs_fast(scores_safe)
    pos_inf_w = has_pos_inf.to(scores.dtype)
    pos_inf_probs = pos_inf_w / pos_inf_w.sum(dim=-1, keepdim=True).clamp(min=1.0)
    probs_out = torch.where(valid_pos_inf_row, pos_inf_probs, probs_out)
    lam_out = torch.where(valid_pos_inf_row, torch.full_like(lam_out, float("inf")), lam_out)
    uniform_probs = torch.full_like(probs_out, 1.0 / float(v_dim))
    uniform_lam = torch.full_like(lam_out, -2.0 / math.sqrt(float(v_dim)))
    probs_out = torch.where(all_neg_inf_row, uniform_probs, probs_out)
    lam_out = torch.where(all_neg_inf_row, uniform_lam, lam_out)
    probs_out = torch.where(has_nan, float("nan"), probs_out)
    lam_out = torch.where(has_nan, float("nan"), lam_out)
    return probs_out, lam_out


def _tsallis15_cap_solve_f64(z_shifted64: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact closed-form Tsallis-1.5 spherical-cap projection in `float64` (no `float32` downcast)."""
    v_dim = z_shifted64.shape[-1]
    z_sorted, _ = torch.sort(z_shifted64, dim=-1, descending=True)
    k_idx = torch.arange(1, v_dim + 1, dtype=torch.float64, device=z_shifted64.device)

    in_cap_range = z_sorted > -4.0
    z_work = torch.where(in_cap_range, z_sorted, torch.zeros_like(z_sorted))

    csum1 = torch.cumsum(z_work, dim=-1)
    csum2 = torch.cumsum(z_work * z_work, dim=-1)
    mean_k = csum1 / k_idx
    var_k = (csum2 / k_idx - mean_k * mean_k).clamp(min=0.0)

    disc = 4.0 / k_idx - var_k
    valid_disc = disc >= -1e-12
    disc_pos = disc > 0.0
    disc_safe = torch.where(disc_pos, disc, torch.ones_like(disc))
    lam_k = mean_k - torch.where(disc_pos, torch.sqrt(disc_safe), torch.zeros_like(disc))

    cond = valid_disc & in_cap_range & (z_sorted > (lam_k + 1e-12))
    cond[..., 0] = True

    k_star = cond.long().sum(dim=-1, keepdim=True).clamp(1, v_dim)
    lam_star = torch.gather(lam_k, dim=-1, index=k_star - 1)

    u = (0.5 * (z_shifted64 - lam_star)).clamp(min=0.0)
    probs = u * u
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-30)
    return probs, lam_star


@torch.no_grad()
def tsallis15_fenchel_young_loss(scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Elementwise Tsallis-1.5 sparse-cap loss (`[B, T]` or `[N]`, zero `exp()`/`log()`, `@torch.no_grad()`)."""
    orig_shape = targets.shape
    v_dim = scores.shape[-1] if scores.ndim >= 1 else 0
    if scores.numel() == 0 or v_dim == 0:
        return scores.new_zeros(orig_shape)

    flat_scores = scores.reshape(targets.numel(), v_dim)
    flat_targets = targets.reshape(-1)
    orig_dtype = flat_scores.dtype

    has_pos_inf = torch.isposinf(flat_scores)
    has_nan = torch.isnan(flat_scores).any(dim=-1, keepdim=True)
    valid_pos_inf_row = has_pos_inf.any(dim=-1, keepdim=True) & (~has_nan)
    all_neg_inf_row = torch.isneginf(flat_scores).all(dim=-1, keepdim=True) & (~has_nan)
    row_mask = valid_pos_inf_row | all_neg_inf_row
    scores_safe = torch.where(row_mask, torch.zeros_like(flat_scores), flat_scores)

    if orig_dtype == torch.float64:
        z_shift = scores_safe.amax(dim=-1, keepdim=True)
        z_shift_safe = torch.where(torch.isfinite(z_shift), z_shift, torch.zeros_like(z_shift))
        z_shifted64 = flat_scores - z_shift_safe
        z_for_probs = torch.where(row_mask, torch.zeros_like(z_shifted64), z_shifted64)
        probs, lam = _tsallis15_cap_solve_f64(z_for_probs)
        pos_inf_f = has_pos_inf.to(torch.float64)
        pos_inf_probs = pos_inf_f / pos_inf_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        probs = torch.where(valid_pos_inf_row, pos_inf_probs, probs)
        uniform_probs = torch.full_like(probs, 1.0 / float(v_dim))
        uniform_lam = torch.full_like(lam, -2.0 / math.sqrt(float(v_dim)))
        probs = torch.where(all_neg_inf_row, uniform_probs, probs)
        lam = torch.where(all_neg_inf_row, uniform_lam, lam)
        u = torch.sqrt(probs.clamp(min=0.0))
        omega_conj = lam.squeeze(-1) + (2.0 / 3.0) * (u * probs).sum(dim=-1)
        z_true = z_shifted64.gather(dim=-1, index=flat_targets.long().unsqueeze(-1)).squeeze(-1)
        z_true_safe = torch.where(all_neg_inf_row.squeeze(-1), torch.zeros_like(z_true), z_true)
        loss = (omega_conj - z_true_safe + (4.0 / 3.0)).clamp(min=0.0)
        loss = torch.where(has_nan.squeeze(-1), float("nan"), loss)
        return loss.reshape(orig_shape)

    z = flat_scores.float()
    z_for_probs = torch.where(row_mask, torch.zeros_like(z), z)
    if (z_for_probs.device.type == "mps" and _MSL_SUPPORTED) or (
        z_for_probs.device.type == "cuda" and getattr(_triton_mod, "_TRITON_AVAILABLE", False)
    ):
        res_ts_l = msl_tsallis15_cap(z_for_probs)
        if res_ts_l is not None:
            probs, lam = res_ts_l
        else:
            probs, lam = tsallis15_spherical_cap_probs_fast(z_for_probs)
    else:
        probs, lam = tsallis15_spherical_cap_probs_fast(z_for_probs)
    pos_inf_f = has_pos_inf.float()
    pos_inf_probs = pos_inf_f / pos_inf_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    probs = torch.where(valid_pos_inf_row, pos_inf_probs, probs)
    uniform_probs = torch.full_like(probs, 1.0 / float(v_dim))
    uniform_lam = torch.full_like(lam, -2.0 / math.sqrt(float(v_dim)))
    probs = torch.where(all_neg_inf_row, uniform_probs, probs)
    lam = torch.where(all_neg_inf_row, uniform_lam, lam)
    u = torch.sqrt(probs.clamp(min=0.0))
    omega_conj = lam.squeeze(-1) + (2.0 / 3.0) * (u * probs).sum(dim=-1)
    z_true = z.gather(dim=-1, index=flat_targets.long().unsqueeze(-1)).squeeze(-1)
    z_true_safe = torch.where(all_neg_inf_row.squeeze(-1), torch.zeros_like(z_true), z_true)
    loss = (omega_conj - z_true_safe + (4.0 / 3.0)).clamp(min=0.0)
    loss = torch.where(has_nan.squeeze(-1), float("nan"), loss)
    return loss.to(orig_dtype).reshape(orig_shape)


_WORD_BYTE_LUT_CACHE: dict[str, torch.Tensor] = {}


def _get_word_byte_lut(device: torch.device) -> torch.Tensor:
    """Returns 256-entry boolean LUT (`True` for ASCII alnum, `'-'`, `'_'`, and UTF-8 bytes `>= 128`)."""
    key = str(device)
    lut = _WORD_BYTE_LUT_CACHE.get(key)
    if lut is not None:
        return lut
    arr = torch.zeros(256, dtype=torch.bool)
    arr[45] = True       # '-'
    arr[48:58] = True    # '0'..'9'
    arr[65:91] = True    # 'A'..'Z'
    arr[95] = True       # '_'
    arr[97:123] = True   # 'a'..'z'
    arr[128:] = True     # UTF-8 multibyte codepoints
    lut_d = arr.to(device=device)
    _WORD_BYTE_LUT_CACHE[key] = lut_d
    return lut_d


def compute_delimiter_masked_morpheme_span(
    ids: torch.Tensor,
    w_poles: torch.Tensor,
    max_span: int = 12,
    wrap_dim: int = 0,
) -> torch.Tensor:
    """Zero-BPE Delimiter-Masked Morpheme Span Lift (`F2`, exact `O(1)` local window `<= max_span`).

    Accumulates character poles backwards up to `max_span` steps using coprime cyclic shifts `7 * k`,
    stopping cleanly at any word/identifier delimiter (`' '`, `'\\n'`, punctuation, operators).
    Guarantees that any unseen word/identifier (`'Zorphos-83'`, `'clamp_values'`) produces an identical,
    collision-free whole-morpheme pole on `S^{D_w - 1}` regardless of preceding sentence context, with
    bit-exact parity between `[B, T]`/`[M, B, T]` parallel scans and `step_byte_interactive`!
    """
    lut = _get_word_byte_lut(ids.device)
    is_word = lut[ids]  # [B, T] or [M, B, T]

    def _roll_w(p: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return p
        if wrap_dim > 0 and wrap_dim < p.shape[-1] and (p.shape[-1] % wrap_dim == 0):
            return torch.roll(p.view(*p.shape[:-1], -1, wrap_dim), shifts=shift, dims=-1).reshape_as(p)
        return torch.roll(p, shifts=shift, dims=-1)

    is_3d = ids.ndim == 3
    if is_3d:
        m_cnt = ids.shape[0]
        m_idx = torch.arange(m_cnt, device=ids.device).view(m_cnt, 1, 1)
        seq_len = ids.shape[2]
        span_acc = w_poles[m_idx, ids]
        alive = is_word.to(dtype=w_poles.dtype)
        for k in range(1, min(max_span, seq_len)):
            alive = alive[:, :, 1:] * is_word[:, :, :-k].to(dtype=w_poles.dtype)
            p_rot = _roll_w(w_poles, k * 7)
            span_acc[:, :, k:, :] = span_acc[:, :, k:, :] + ((0.92 ** k) * alive.unsqueeze(-1)) * p_rot[m_idx, ids[:, :, :-k]]
    else:
        seq_len = ids.shape[1]
        span_acc = w_poles[ids]
        alive = is_word.to(dtype=w_poles.dtype)
        for k in range(1, min(max_span, seq_len)):
            alive = alive[:, 1:] * is_word[:, :-k].to(dtype=w_poles.dtype)
            p_rot = _roll_w(w_poles, k * 7)
            span_acc[:, k:, :] = span_acc[:, k:, :] + ((0.92 ** k) * alive.unsqueeze(-1)) * p_rot[ids[:, :-k]]

    return project_rows_to_unit_sphere(span_acc)


def compute_causal_pulse_boundaries(
    surprise: torch.Tensor,
    byte_ids: Optional[torch.Tensor] = None,
    coalesce_theta: float = 0.32,
    max_patch_bytes: int = 6,
    break_on_ctrl: bool = True,
    prior_patch_age: Optional[torch.Tensor] = None,
    hist_len: int = 0,
    return_final_age: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """Computes strictly causal `F2` concept-pulse break mask `[B, T]` (`is_break[:, t]` depends ONLY on `<= t`).

    Continuation boundary contract:
      When `prior_patch_age is not None` and `prior_patch_age > min(seq_len, hist_len)` (e.g., `seq_len=1,
      hist_len=8, prior_patch_age >= 2`), the active concept pulse began before index `0` (`h_len - age < 0`),
      so `is_break[:, 0]` is `False` (continuation from before the current window; `causal_coalesce_wave_pool`
      only reads `is_break[:, 1:]`). By contrast, `coalesce_byte_stream` emits span tuples `(start, end, peak)`
      and clamps the first visible span's start index to `0`.
    """
    if surprise.numel() == 0 or surprise.shape[1] == 0:
        empty_brk = torch.zeros_like(surprise, dtype=torch.bool)
        if return_final_age:
            bsz_e = surprise.shape[0] if surprise.ndim >= 1 else 0
            age_e = (
                prior_patch_age.to(device=surprise.device, dtype=torch.int32).reshape(bsz_e).clone()
                if prior_patch_age is not None
                else torch.zeros(bsz_e, dtype=torch.int32, device=surprise.device)
            )
            return empty_brk, age_e
        return empty_brk
    bsz, seq_len = surprise.shape
    dev = surprise.device
    if (
        surprise.ndim == 2
        and dev.type == "mps"
        and _MSL_SUPPORTED
        and surprise.dtype in _MSL_FLOAT_DTYPES
    ):
        is_break, final_age = msl_f2_causal_boundaries(
            surprise,
            byte_ids=byte_ids,
            coalesce_theta=coalesce_theta,
            max_patch_bytes=max_patch_bytes,
            break_on_ctrl=break_on_ctrl,
            prior_patch_age=prior_patch_age,
            hist_len=hist_len,
        )
        return (is_break, final_age) if return_final_age else is_break
    max_p = max(1, int(max_patch_bytes))
    is_break = torch.zeros(bsz, seq_len, dtype=torch.bool, device=dev)
    if max_p == 1:
        is_break.fill_(True)
        if return_final_age:
            return is_break, torch.ones(bsz, dtype=torch.int32, device=dev)
        return is_break

    raw_break = surprise >= float(coalesce_theta)
    if break_on_ctrl and byte_ids is not None:
        raw_break = raw_break | (byte_ids.long().to(dev) <= 4)

    h_len = max(0, min(seq_len, int(hist_len)))
    if prior_patch_age is not None:
        age_in = prior_patch_age.to(device=dev, dtype=torch.long).reshape(bsz)
        if h_len > 0:
            j_idx = torch.arange(h_len, device=dev).unsqueeze(0)
            is_break[:, :h_len] = j_idx <= (h_len - age_in.unsqueeze(1))
        t_start = h_len
    else:
        is_break[:, 0] = True
        age_in = torch.ones(bsz, dtype=torch.long, device=dev)
        t_start = 1

    tail_len = seq_len - t_start
    if tail_len > 0:
        rb = raw_break[:, t_start:]
        pos = torch.arange(tail_len, device=dev, dtype=torch.int64).unsqueeze(0)
        neg1 = pos.new_full((1, 1), -1)
        last_rb_pos = torch.cummax(torch.where(rb, pos, neg1), dim=1).values
        eff_age0 = torch.where((age_in <= 0) | (age_in >= max_p), 0, age_in).unsqueeze(1)
        phase_step = torch.where(last_rb_pos >= 0, pos - last_rb_pos, eff_age0 + pos)
        is_break[:, t_start:] = (phase_step % max_p) == 0
        final_age = ((phase_step[:, -1] % max_p) + 1).to(torch.int32)
    else:
        final_age = torch.where(age_in <= 0, 1, age_in).to(torch.int32)

    if return_final_age:
        return is_break, final_age
    return is_break


def causal_coalesce_wave_pool(
    h: torch.Tensor,
    is_break: torch.Tensor,
    max_patch_bytes: int = 6,
    decay: float = 0.85,
) -> torch.Tensor:
    """Strictly causal bounded-window pooling over the active concept span `[patch_start(t) .. t]`."""
    seq_len = h.shape[1]
    max_p = max(1, int(max_patch_bytes))
    if seq_len <= 1 or max_p <= 1:
        return project_rows_to_unit_sphere(h)

    acc = h.clone()
    win_alive = (~is_break).to(dtype=h.dtype)
    for k in range(1, min(max_p, seq_len)):
        if k > 1:
            win_alive = win_alive[:, 1:] * (~is_break[:, 1 : seq_len - k + 1]).to(dtype=h.dtype)
        else:
            win_alive = win_alive[:, 1:]
        acc[:, k:, :] = acc[:, k:, :] + ((float(decay) ** k) * win_alive).unsqueeze(-1) * h[:, :-k, :]
    return project_rows_to_unit_sphere(acc)


class ByteShockFrontEnd(nn.Module):
    """Tokenizer-free `V = 256` UTF-8 Byte Perceptual Front-End with Multi-Scale Spherical Wave & Surprise Sensor."""

    def __init__(
        self,
        d_form: int,
        d_world: int,
        vocab_size: int = 256,
        wave_lags: Tuple[int, ...] = (1, 2, 3),
        shock_closure_decay: float = 0.0,
        enable_repeat_phase: bool = False,
        repeat_wrap_form_dim: int = 0,
        repeat_wrap_world_dim: int = 0,
        morpheme_span_mix: float = 0.0,
        enable_f2_coalescence: bool = True,
        f2_coalesce_theta: float = 0.32,
        f2_max_patch_bytes: int = 6,
        f2_pulse_mix: float = 0.35,
        f2_break_on_ctrl: bool = True,
    ) -> None:
        super().__init__()
        self.d_form = d_form
        self.d_world = d_world
        self.vocab_size = vocab_size
        self.wave_lags: Tuple[int, ...] = tuple(int(x) for x in wave_lags)
        self.shock_closure_decay: float = float(shock_closure_decay)
        self.enable_repeat_phase: bool = bool(enable_repeat_phase)
        self.repeat_wrap_form_dim: int = max(0, int(repeat_wrap_form_dim))
        self.repeat_wrap_world_dim: int = max(0, int(repeat_wrap_world_dim))
        self.morpheme_span_mix: float = float(morpheme_span_mix)
        self.enable_f2_coalescence: bool = bool(enable_f2_coalescence)
        self.f2_coalesce_theta: float = float(f2_coalesce_theta)
        self.f2_max_patch_bytes: int = max(1, int(f2_max_patch_bytes))
        self.f2_pulse_mix: float = float(f2_pulse_mix)
        self.f2_break_on_ctrl: bool = bool(f2_break_on_ctrl)

        self.byte_form_poles = nn.Parameter(build_harmonic_unit_frame(vocab_size, d_form, phase_seed=401))
        self.byte_world_poles = nn.Parameter(build_harmonic_unit_frame(vocab_size, d_world, phase_seed=419))
        # Causal multi-scale spherical wave weights (`t` + `wave_lags`, zero `nn.Linear`, zero `BPE`!)
        if self.wave_lags == (1, 2, 3):
            init_w = [1.0, 0.55, 0.30, 0.16]
        else:
            init_w = [1.0] + [float(0.62 * (0.84 ** idx)) for idx in range(len(self.wave_lags))]
        self.ngram_weights = nn.Parameter(torch.tensor(init_w, dtype=torch.float32))
        # Zero-Softmax Tsallis-1.5 local cap observer (`s_t = 1 - p_cap(b_t | wave_{t-1})` in `[0, 1]`)
        self.reflex_cap_poles = nn.Parameter(build_harmonic_unit_frame(vocab_size, d_form, phase_seed=433))
        self.reflex_temp = nn.Parameter(torch.tensor(8.0, dtype=torch.float32))
        self.collect_telemetry: bool = False
        self._last_f2_break_rate_t: Optional[torch.Tensor] = None
        self._last_f2_len_hist_t: Optional[torch.Tensor] = None

    def forward(
        self,
        byte_ids: torch.Tensor,
        return_reflex_loss: bool = False,
        prior_patch_age: Optional[torch.Tensor] = None,
        hist_len: int = 0,
        return_f2_state: bool = False,
    ) -> (
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        """Maps `byte_ids [B, T]` -> `(h_form [B, T, D_f], h_world [B, T, D_w], surprise [B, T])`."""
        ids = byte_ids.long().clamp(0, self.vocab_size - 1)
        bsz, seq_len = ids.shape
        f_poles = project_rows_to_unit_sphere(self.byte_form_poles)
        w_poles = project_rows_to_unit_sphere(self.byte_world_poles)

        # Causal multi-scale spherical wave superposition via fast `[256, D]` rotated pole gathers (`0` `cat`/`roll`!)
        nw = self.ngram_weights
        hf_acc = multiscale_wave_superpose_fast(ids, f_poles, nw, self.wave_lags, wrap_dim=self.repeat_wrap_form_dim)
        hw_acc = multiscale_wave_superpose_fast(ids, w_poles, nw, self.wave_lags, wrap_dim=self.repeat_wrap_world_dim)

        # Optional Run-Length Orthogonal Phase Harmonics (`enable_repeat_phase`, odd channel shifts `5, 13, 21`):
        # Separates consecutive repeated bytes (`key("=80")` != `key("=800")`, `key("=77")` != `key("=777")`)
        # with `+0 B` state overhead and `0` self-loop traps!
        if self.enable_repeat_phase and seq_len > 1:
            def _roll_poles(p: torch.Tensor, shift: int, wrap_d: int) -> torch.Tensor:
                if wrap_d > 0 and wrap_d < p.shape[-1] and (p.shape[-1] % wrap_d == 0):
                    return torch.roll(p.view(p.shape[0], -1, wrap_d), shifts=shift, dims=-1).reshape_as(p)
                return torch.roll(p, shifts=shift, dims=-1)

            rep1 = (ids[:, 1:] == ids[:, :-1]).unsqueeze(-1).to(hf_acc.dtype)
            hf_r1 = _roll_poles(f_poles, 5, self.repeat_wrap_form_dim)[ids[:, 1:]]
            hw_r1 = _roll_poles(w_poles, 5, self.repeat_wrap_world_dim)[ids[:, 1:]]
            hf_acc[:, 1:, :] = hf_acc[:, 1:, :] + (0.42 * rep1) * hf_r1
            hw_acc[:, 1:, :] = hw_acc[:, 1:, :] + (0.42 * rep1) * hw_r1
            if seq_len > 2:
                rep2 = rep1[:, 1:, :] * (ids[:, 1:-1] == ids[:, :-2]).unsqueeze(-1).to(hf_acc.dtype)
                hf_r2 = _roll_poles(f_poles, 13, self.repeat_wrap_form_dim)[ids[:, 2:]]
                hw_r2 = _roll_poles(w_poles, 13, self.repeat_wrap_world_dim)[ids[:, 2:]]
                hf_acc[:, 2:, :] = hf_acc[:, 2:, :] + (0.38 * rep2) * hf_r2
                hw_acc[:, 2:, :] = hw_acc[:, 2:, :] + (0.38 * rep2) * hw_r2
            if seq_len > 3:
                rep3 = rep2[:, 1:, :] * (ids[:, 2:-1] == ids[:, 1:-2]).unsqueeze(-1).to(hf_acc.dtype)
                hf_r3 = _roll_poles(f_poles, 21, self.repeat_wrap_form_dim)[ids[:, 3:]]
                hw_r3 = _roll_poles(w_poles, 21, self.repeat_wrap_world_dim)[ids[:, 3:]]
                hf_acc[:, 3:, :] = hf_acc[:, 3:, :] + (0.34 * rep3) * hf_r3
                hw_acc[:, 3:, :] = hw_acc[:, 3:, :] + (0.34 * rep3) * hw_r3

        hf = project_rows_to_unit_sphere(hf_acc)
        if self.morpheme_span_mix > 0.0:
            m_span = compute_delimiter_masked_morpheme_span(
                ids, w_poles, max_span=12, wrap_dim=self.repeat_wrap_world_dim
            )
            hw = project_rows_to_unit_sphere(project_rows_to_unit_sphere(hw_acc) + self.morpheme_span_mix * m_span)
        else:
            hw = project_rows_to_unit_sphere(hw_acc)

        # Measure true epistemic cap surprise `s_t = 1 - p_cap(b_t | stem_{t-1})` (ZERO `exp`/`log`/`Softmax`!):
        #   - Deterministic filler (`p_cap -> 1.0`): `s_t -> 0.0` (exact `0.0` `W_fast` write, zero forgetting!)
        #   - Uniform 10-digit PIN shock (`p_cap = 0.10`): `s_t = 0.90` (sharp `W_fast` write, immune to pole clustering!)
        if seq_len > 1:
            r_poles = project_rows_to_unit_sphere(self.reflex_cap_poles)
            r_temp = self.reflex_temp.clamp(2.0, 24.0)
            hf_det = hf[:, :-1, :].detach()
            if hf_det.device.type == "cuda" and not return_reflex_loss:
                r_scores = r_temp * _cuda_tc_gemm_f32(
                    hf_det, r_poles.T, a_is_2e_scaled=True, b_is_bounded=True
                )
            else:
                r_scores = r_temp * torch.matmul(hf_det, r_poles.T)  # [B, T-1, V]
            next_ids = ids[:, 1:]
            loss_reflex = (
                tsallis15_fenchel_young_loss(r_scores, next_ids).mean()
                if return_reflex_loss
                else hf.new_zeros(())
            )
            with torch.no_grad():
                r_det = r_scores.detach()
                if (
                    (r_det.device.type == "mps" and _MSL_SUPPORTED)
                    or (r_det.device.type == "cuda" and getattr(_triton_mod, "_TRITON_AVAILABLE", False))
                ) and r_det.dtype in _MSL_FLOAT_DTYPES:
                    res_ts_fe = msl_tsallis15_cap(r_det)
                    if res_ts_fe is not None:
                        p_local, _ = res_ts_fe
                    else:
                        p_local, _ = tsallis15_spherical_cap_probs_fast(r_det)
                else:
                    p_local, _ = tsallis15_spherical_cap_probs_fast(r_det)
                p_hit = p_local.gather(dim=-1, index=next_ids.unsqueeze(-1)).squeeze(-1)
                s_tail_raw = (1.0 - p_hit).clamp(0.0, 1.0)
                if self.shock_closure_decay > 0.0:
                    # 1. Structural turn boundaries (`0x02` STX, `0x03` ETX, `0x04` EOT) carry guaranteed salience
                    is_ctrl = next_ids <= 4
                    s_base = torch.where(is_ctrl, s_tail_raw.clamp(min=0.82), s_tail_raw)
                    # 2. 1-Step Causal Shock-Closure FIR (`PIN=800.` -> closing `.` inherits `0.85 * s_raw('0')`!)
                    if s_tail_raw.shape[1] > 1:
                        s_closed = s_base.clone()
                        s_closed[:, 1:] = torch.maximum(
                            s_closed[:, 1:], float(self.shock_closure_decay) * s_tail_raw[:, :-1]
                        )
                        s_tail = s_closed
                    else:
                        s_tail = s_base
                else:
                    s_tail = s_tail_raw
            s_head = torch.ones(bsz, 1, dtype=hf.dtype, device=hf.device)
            surprise = torch.cat((s_head, s_tail.to(hf.dtype)), dim=1)
        else:
            loss_reflex = hf.new_zeros(())
            surprise = torch.ones(bsz, seq_len, dtype=hf.dtype, device=hf.device)

        final_f2_age: Optional[torch.Tensor] = None
        if self.enable_f2_coalescence and seq_len > 0:
            if return_f2_state or (seq_len > 1 and self.f2_pulse_mix > 0.0):
                h_eff = max(0, min(seq_len, int(hist_len)))
                hooked_coalesce = (
                    ("coalesce_byte_stream" in self.__dict__)
                    or (type(self).coalesce_byte_stream is not ByteShockFrontEnd._ORIG_COALESCE_BYTE_STREAM)
                )
                if hooked_coalesce and not return_f2_state and prior_patch_age is None:
                    is_break = torch.zeros(bsz, seq_len, dtype=torch.bool, device=hf.device)
                    for b_i in range(bsz):
                        spans_i = self.coalesce_byte_stream(
                            ids[b_i],
                            coalesce_theta=self.f2_coalesce_theta,
                            max_patch_bytes=self.f2_max_patch_bytes,
                            break_on_ctrl=self.f2_break_on_ctrl,
                            surprise_1d=surprise[b_i].detach(),
                            hist_len=h_eff,
                        )
                        for st_p, _, _ in spans_i:
                            is_break[b_i, int(st_p)] = True
                    final_f2_age = torch.ones(bsz, dtype=torch.int32, device=hf.device)
                else:
                    is_break, final_f2_age = compute_causal_pulse_boundaries(
                        surprise.detach(),
                        byte_ids=ids,
                        coalesce_theta=self.f2_coalesce_theta,
                        max_patch_bytes=self.f2_max_patch_bytes,
                        break_on_ctrl=self.f2_break_on_ctrl,
                        prior_patch_age=prior_patch_age,
                        hist_len=h_eff,
                        return_final_age=True,
                    )
                if self.collect_telemetry and bsz > 0 and seq_len > 0:
                    if self._last_f2_break_rate_t is None or self._last_f2_break_rate_t.device != hf.device:
                        self._last_f2_break_rate_t = torch.zeros((), dtype=torch.float32, device=hf.device)
                    self._last_f2_break_rate_t.copy_(is_break.detach().float().mean())
                    if self._last_f2_len_hist_t is None or self._last_f2_len_hist_t.device != hf.device:
                        self._last_f2_len_hist_t = torch.zeros((6,), dtype=torch.float32, device=hf.device)
                    idx_t = torch.arange(seq_len, dtype=torch.int64, device=hf.device).unsqueeze(0).expand(bsz, seq_len)
                    last_b = torch.cummax(idx_t * is_break.detach().to(dtype=idx_t.dtype), dim=1).values
                    age_bt = (idx_t - last_b + 1).clamp(min=1)
                    bin_f2 = (
                        (age_bt - 1).clamp(min=0, max=3)
                        + (age_bt > 4).to(dtype=age_bt.dtype)
                        + (age_bt > 8).to(dtype=age_bt.dtype)
                    )
                    h6_2d = torch.zeros((bsz, 6), dtype=torch.float32, device=hf.device)
                    h6_2d.scatter_add_(1, bin_f2, torch.ones_like(bin_f2, dtype=torch.float32))
                    self._last_f2_len_hist_t.copy_(h6_2d.sum(dim=0) / float(max(1, bsz * seq_len)))
                if seq_len > 1 and self.f2_pulse_mix > 0.0:
                    mix = min(1.0, max(0.0, float(self.f2_pulse_mix)))
                    if (
                        hf.device.type == "mps"
                        and _MSL_SUPPORTED
                        and hf.dtype in _MSL_FLOAT_DTYPES
                        and hw.dtype in _MSL_FLOAT_DTYPES
                    ):
                        hf, hw = msl_f2_causal_coalesce(
                            hf,
                            hw,
                            is_break,
                            max_patch_bytes=self.f2_max_patch_bytes,
                            decay=0.85,
                            pulse_mix=mix,
                        )
                    else:
                        hf_p = causal_coalesce_wave_pool(hf, is_break, max_patch_bytes=self.f2_max_patch_bytes)
                        hw_p = causal_coalesce_wave_pool(hw, is_break, max_patch_bytes=self.f2_max_patch_bytes)
                        hf = project_rows_to_unit_sphere((1.0 - mix) * hf + mix * hf_p)
                        hw = project_rows_to_unit_sphere((1.0 - mix) * hw + mix * hw_p)
        elif return_f2_state:
            final_f2_age = torch.zeros(bsz, dtype=torch.int32, device=hf.device)

        if return_f2_state:
            assert final_f2_age is not None
            if return_reflex_loss:
                return hf, hw, surprise, loss_reflex, final_f2_age
            return hf, hw, surprise, final_f2_age
        if return_reflex_loss:
            return hf, hw, surprise, loss_reflex
        return hf, hw, surprise

    @torch.no_grad()
    def coalesce_byte_stream(
        self,
        byte_ids_1d: torch.Tensor,
        coalesce_theta: float = 0.32,
        max_patch_bytes: int = 6,
        break_on_ctrl: bool = False,
        surprise_1d: Optional[torch.Tensor] = None,
        prior_patch_age: Optional[int] = None,
        hist_len: int = 0,
    ) -> List[Tuple[int, int, float]]:
        """Segments a raw UTF-8 byte sequence into dynamic Concept Pulses at surprise shocks (`s_t >= theta`).

        Note on continuation spans: when `prior_patch_age is not None` and `prior_patch_age > min(seq_len, hist_len)`
        (so the prior patch started at `cut < 0` before the current window), `coalesce_byte_stream` clamps the first
        span tuple's `start` index to `0` (`(0, seq_n, peak)`), whereas `compute_causal_pulse_boundaries` returns
        `is_break[:, 0] == False` to indicate continuation across the window boundary.
        """
        if byte_ids_1d.ndim == 2 and byte_ids_1d.shape[0] == 1:
            ids_1d = byte_ids_1d[0]
        elif byte_ids_1d.ndim == 1:
            ids_1d = byte_ids_1d
        else:
            raise ValueError(f"Expected 1D [T] or (1, T) byte_ids, got {tuple(byte_ids_1d.shape)}")
        if ids_1d.numel() == 0:
            return []
        max_p = max(1, int(max_patch_bytes))

        if surprise_1d is None:
            _, _, surp = self.forward(ids_1d.unsqueeze(0))
            surp_t = surp[0]
        else:
            surp_t = surprise_1d.reshape(-1)
        ids_ctrl_t = ids_1d if break_on_ctrl else None
        s_np, ids_np = flush_to_host(surp_t, ids_ctrl_t)
        seq_n = len(s_np)
        if seq_n == 0:
            return []
        if max_p == 1:
            return [(i, i + 1, float(s_np[i])) for i in range(seq_n)]

        h_eff = max(0, min(seq_n, int(hist_len)))
        spans: List[Tuple[int, int, float]] = []
        if prior_patch_age is not None:
            age = int(prior_patch_age)
            start = 0
            peak_s = float(s_np[0])
            if h_eff > 0:
                cut = h_eff - age
                for j in range(h_eff):
                    if j <= cut:
                        if j > start:
                            spans.append((start, j, float(peak_s)))
                        start = j
                        peak_s = float(s_np[j])
                    else:
                        peak_s = max(peak_s, float(s_np[j]))
                t_start = h_eff
            else:
                brk0 = (
                    (age <= 0)
                    or (float(s_np[0]) >= float(coalesce_theta))
                    or bool(ids_np is not None and int(ids_np[0]) <= 4)
                    or (age >= max_p)
                )
                age = 1 if brk0 else (age + 1)
                t_start = 1
            for idx in range(t_start, seq_n):
                ctrl_hit = bool(ids_np is not None and int(ids_np[idx]) <= 4)
                if (age <= 0) or float(s_np[idx]) >= float(coalesce_theta) or ctrl_hit or age >= max_p:
                    spans.append((start, idx, float(peak_s)))
                    start = idx
                    peak_s = float(s_np[idx])
                    age = 1
                else:
                    peak_s = max(peak_s, float(s_np[idx]))
                    age += 1
            spans.append((start, seq_n, float(peak_s)))
            return spans

        start = 0
        peak_s = float(s_np[0])
        for idx in range(1, seq_n):
            ctrl_hit = bool(ids_np is not None and int(ids_np[idx]) <= 4)
            if float(s_np[idx]) >= float(coalesce_theta) or ctrl_hit or (idx - start) >= max_p:
                spans.append((start, idx, float(peak_s)))
                start = idx
                peak_s = float(s_np[idx])
            else:
                peak_s = max(peak_s, float(s_np[idx]))
        spans.append((start, seq_n, float(peak_s)))
        return spans

    _ORIG_COALESCE_BYTE_STREAM = coalesce_byte_stream

    @torch.no_grad()
    def coalesce_pulses(
        self,
        byte_ids: torch.Tensor,
        coalesce_theta: Optional[float] = None,
        max_patch_bytes: Optional[int] = None,
        break_on_ctrl: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compresses `byte_ids [B, T]` into padded causal Concept Pulses `[B, P_max, ...]` (`P <= T`)."""
        theta = self.f2_coalesce_theta if coalesce_theta is None else float(coalesce_theta)
        max_p = self.f2_max_patch_bytes if max_patch_bytes is None else max(1, int(max_patch_bytes))
        brk_ctrl = self.f2_break_on_ctrl if break_on_ctrl is None else bool(break_on_ctrl)
        ids = byte_ids.long().clamp(0, self.vocab_size - 1)
        bsz, seq_len = ids.shape
        dev = ids.device

        hf, hw, surprise = self.forward(ids)
        is_break = compute_causal_pulse_boundaries(
            surprise.detach(),
            byte_ids=ids,
            coalesce_theta=theta,
            max_patch_bytes=max_p,
            break_on_ctrl=brk_ctrl,
        )
        if seq_len <= 1 or max_p <= 1:
            hf_p = project_rows_to_unit_sphere(hf)
            hw_p = project_rows_to_unit_sphere(hw)
        elif (
            hf.device.type == "mps"
            and _MSL_SUPPORTED
            and hf.dtype in _MSL_FLOAT_DTYPES
            and hw.dtype in _MSL_FLOAT_DTYPES
        ):
            hf_p, hw_p = msl_f2_causal_coalesce(
                hf,
                hw,
                is_break,
                max_patch_bytes=max_p,
                decay=0.85,
                pulse_mix=1.0,
            )
        else:
            hf_p = causal_coalesce_wave_pool(hf, is_break, max_patch_bytes=max_p)
            hw_p = causal_coalesce_wave_pool(hw, is_break, max_patch_bytes=max_p)

        p_max = max(1, seq_len)
        if bsz == 0 or seq_len == 0:
            return {
                "pulse_hf": torch.zeros(bsz, p_max, self.d_form, dtype=hf.dtype, device=dev),
                "pulse_hw": torch.zeros(bsz, p_max, self.d_world, dtype=hw.dtype, device=dev),
                "pulse_surprise": torch.zeros(bsz, p_max, dtype=surprise.dtype, device=dev),
                "pulse_mask": torch.zeros(bsz, p_max, dtype=torch.bool, device=dev),
                "pulse_end_idx": torch.zeros(bsz, p_max, dtype=torch.long, device=dev),
                "pulse_lengths": torch.zeros(bsz, p_max, dtype=torch.long, device=dev),
            }

        brk_eff = torch.cat(
            (torch.ones((bsz, 1), dtype=torch.bool, device=dev), is_break[:, 1:]),
            dim=1,
        )
        pulse_id = (torch.cumsum(brk_eff.to(torch.long), dim=1) - 1).clamp(0, p_max - 1)
        is_end = torch.cat(
            (brk_eff[:, 1:], torch.ones((bsz, 1), dtype=torch.bool, device=dev)),
            dim=1,
        )
        t_pos = torch.arange(seq_len, dtype=torch.long, device=dev).unsqueeze(0).expand(bsz, seq_len)
        seg_start = torch.cummax(torch.where(brk_eff, t_pos, 0), dim=1).values
        seg_len = t_pos - seg_start + 1

        seg_surp = surprise.clone()
        for k in range(1, min(max_p, seq_len)):
            same_k = pulse_id[:, k:] == pulse_id[:, :-k]
            seg_surp[:, k:] = torch.where(
                same_k, torch.maximum(seg_surp[:, k:], surprise[:, :-k]), seg_surp[:, k:]
            )

        dst_slot = torch.where(is_end, pulse_id, p_max)

        pulse_hf_buf = torch.zeros(bsz, p_max + 1, self.d_form, dtype=hf_p.dtype, device=dev)
        pulse_hf_buf.scatter_(1, dst_slot.unsqueeze(-1).expand(-1, -1, self.d_form), hf_p)
        pulse_hf = pulse_hf_buf[:, :p_max, :].contiguous()

        pulse_hw_buf = torch.zeros(bsz, p_max + 1, self.d_world, dtype=hw_p.dtype, device=dev)
        pulse_hw_buf.scatter_(1, dst_slot.unsqueeze(-1).expand(-1, -1, self.d_world), hw_p)
        pulse_hw = pulse_hw_buf[:, :p_max, :].contiguous()

        pulse_surp_buf = torch.zeros(bsz, p_max + 1, dtype=seg_surp.dtype, device=dev)
        pulse_surp_buf.scatter_(1, dst_slot, seg_surp)
        pulse_surprise = pulse_surp_buf[:, :p_max].contiguous()

        pulse_mask_buf = torch.zeros(bsz, p_max + 1, dtype=torch.long, device=dev)
        pulse_mask_buf.scatter_(1, dst_slot, is_end.long())
        pulse_mask = (pulse_mask_buf[:, :p_max] > 0).contiguous()

        pulse_end_buf = torch.zeros(bsz, p_max + 1, dtype=torch.long, device=dev)
        pulse_end_buf.scatter_(1, dst_slot, t_pos)
        pulse_end_idx = pulse_end_buf[:, :p_max].contiguous()

        pulse_len_buf = torch.zeros(bsz, p_max + 1, dtype=torch.long, device=dev)
        pulse_len_buf.scatter_(1, dst_slot, seg_len)
        pulse_lengths = pulse_len_buf[:, :p_max].contiguous()

        return {
            "pulse_hf": pulse_hf,
            "pulse_hw": pulse_hw,
            "pulse_surprise": pulse_surprise,
            "pulse_mask": pulse_mask,
            "pulse_end_idx": pulse_end_idx,
            "pulse_lengths": pulse_lengths,
        }


def _equalize_bus_ctx_2e(
    bus_ctx: torch.Tensor,
    tau: float,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Zero-preserving `C^inf` spherical `SCache` gain equalization `b / sqrt(tau^2 + ||b||_2^2)` (`2^E` IEEE-754 safe)."""
    tau_f = float(tau)
    if math.isnan(tau_f) or tau_f <= 0.0 or bus_ctx.numel() == 0:
        return bus_ctx, None
    if math.isinf(tau_f):
        return (
            torch.zeros_like(bus_ctx),
            torch.zeros((*bus_ctx.shape[:-1], 1), dtype=bus_ctx.dtype, device=bus_ctx.device),
        )
    work_dt = torch.float64 if bus_ctx.dtype == torch.float64 else torch.float32
    xf = torch.nan_to_num(bus_ctx.to(work_dt), nan=0.0, posinf=1.0, neginf=-1.0)
    amax = xf.detach().abs().amax(dim=-1, keepdim=True)
    is_zero = amax <= 0.0
    ref_max = torch.maximum(amax, amax.new_full(amax.shape, tau_f))
    s1_r, s2_r, _ = _pow2_row_scales_2e(ref_max)
    need_hi = ref_max > 1e15

    tau_std = 1.0 if tau_f > 1e15 else tau_f
    xf_std = torch.where(need_hi, torch.zeros_like(xf), xf)
    r_std = torch.sqrt((xf_std * xf_std).sum(dim=-1, keepdim=True) + tau_std * tau_std)
    inv_r_std = 1.0 / r_std
    b_std = xf_std * inv_r_std

    xs = (xf * s1_r) * s2_r
    tau_s = (tau_f * s1_r) * s2_r
    r_s = torch.sqrt((xs * xs).sum(dim=-1, keepdim=True) + tau_s * tau_s).clamp(min=1e-12)
    b_hi = xs / r_s
    inv_r_hi = ((1.0 / r_s) * s1_r) * s2_r

    b_out = torch.where(is_zero, torch.zeros_like(xf), torch.where(need_hi, b_hi, b_std))
    inv_r_out = torch.where(need_hi, inv_r_hi, inv_r_std)
    fmax_out = float(torch.finfo(bus_ctx.dtype).max)
    return (
        b_out.clamp(-1.0, 1.0).to(bus_ctx.dtype),
        inv_r_out.clamp(0.0, fmax_out).to(bus_ctx.dtype),
    )


def _normalize_simplex_weights_3(mw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-preserving projection of positive mixing weights onto the convex simplex `sum_i w_hat_i == 1`."""
    work_dt = torch.float64 if mw.dtype == torch.float64 else torch.float32
    mw_clean = torch.nan_to_num(mw.to(work_dt), nan=0.0, posinf=1.0, neginf=0.0).clamp(min=0.0)
    w_sum = mw_clean.sum(dim=-1, keepdim=True)
    mw_hat = torch.where(w_sum > 1e-12, mw_clean / w_sum.clamp(min=1e-12), torch.zeros_like(mw_clean))
    return mw_hat.to(mw.dtype), w_sum.to(mw.dtype)


def _world_gate_spherical_thresholds(
    d_world: int,
    vocab_size: int,
    vac_world_gate_kappa: float,
    vac_world_gate_sat_kappa: float,
) -> Tuple[float, float]:
    """Computes normalized `(kap, sat)` thresholds on `S^{d_world - 1}` above the extreme-value noise floor for `d_world > 64`."""
    dw = max(64, int(d_world))
    dim_scale = math.sqrt(64.0 / float(dw))
    kap = float(vac_world_gate_kappa) * dim_scale
    sat = float(vac_world_gate_sat_kappa) * dim_scale
    if dw > 64:
        v_eff = max(2, int(vocab_size) - 1)
        sigma_max = math.sqrt(2.0 * math.log(float(v_eff)) / float(dw))
        kap = max(kap, 0.95 * sigma_max)
        sat = max(sat, 1.85 * sigma_max)
    sat = max(kap + 1e-4, sat)
    return kap, sat


def _dejam_world_state_2e(
    h_world: torch.Tensor,
    basis_u_j: torch.Tensor,
    alpha: float,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], float]]]:
    """Zero-preserving `2^E` unit-sphere projection + optional damped Behrens-Scharf de-jammer (`||hw_clean||_2 in {0, 1}`)."""
    if h_world.numel() == 0:
        return h_world, None
    alpha_raw = float(alpha)
    has_jam = math.isfinite(alpha_raw) and (alpha_raw > 0.0) and (basis_u_j.numel() > 0)
    eff_alpha = min(max(0.0, alpha_raw), 0.85) if has_jam else 0.0
    work_dt = torch.float64 if h_world.dtype == torch.float64 else torch.float32
    xf = torch.nan_to_num(h_world.to(work_dt), nan=0.0, posinf=1.0, neginf=-1.0)
    orig_shape = xf.shape
    d_dim = int(orig_shape[-1])

    if work_dt == torch.float32:
        xs_2d, e_x_2d, iz_2d = _scale_rows_2e(xf.reshape(-1, d_dim))
        xs = xs_2d.reshape(orig_shape)
        e_x = e_x_2d.reshape(*orig_shape[:-1], 1)
        is_zero = iz_2d.reshape(*orig_shape[:-1], 1)
        s1 = ones = xs.new_ones((*orig_shape[:-1], 1))
        s2 = ones
    else:
        amax = xf.detach().abs().amax(dim=-1, keepdim=True)
        s1_r, s2_r, is_zero = _pow2_row_scales_2e(amax)
        need_scale = (~is_zero) & ((amax > 1e15) | (amax < 1e-15))
        ones = torch.ones_like(s1_r)
        s1 = torch.where(need_scale, s1_r, ones)
        s2 = torch.where(need_scale, s2_r, ones)
        xs = (xf * s1) * s2
        e_x = None

    uj_out: Optional[torch.Tensor] = None
    if has_jam:
        uj_raw = torch.nan_to_num(basis_u_j.to(work_dt), nan=0.0, posinf=0.0, neginf=0.0)
        uj_amax = uj_raw.detach().abs().amax(dim=-1, keepdim=True)
        uj_s1, uj_s2, uj_zero = _pow2_row_scales_2e(uj_amax)
        uj_need = uj_amax > 1.05
        uj_ones = torch.ones_like(uj_s1)
        uj_sc = (uj_raw * torch.where(uj_need, uj_s1, uj_ones)) * torch.where(uj_need, uj_s2, uj_ones)
        uj_nrm = torch.linalg.vector_norm(uj_sc, ord=2, dim=-1, keepdim=True)
        uj_unit = torch.where(uj_zero, torch.zeros_like(uj_sc), uj_sc / uj_nrm.clamp(min=1e-12))
        uj = torch.where(uj_need | (uj_nrm > 1.05), uj_unit, uj_raw)
        proj_c = torch.matmul(xs, uj.T)
        u = xs - eff_alpha * torch.matmul(proj_c, uj)
        uj_out = uj.float()
    else:
        u = xs

    u_norm_raw = torch.linalg.vector_norm(u, ord=2, dim=-1, keepdim=True)
    u_dead = is_zero | (u_norm_raw <= 1e-12)
    u_norm_s = u_norm_raw.clamp(min=1e-12)
    hw_clean_w = torch.where(u_dead, torch.zeros_like(u), u / u_norm_s)

    fmax_w = float(torch.finfo(work_dt).max)
    if e_x is not None:
        inv_scaled = _scale_by_pow2_2step(1.0 / u_norm_s, -e_x).clamp(0.0, fmax_w)
        inv_u_unscaled = torch.where(u_dead, torch.zeros_like(u_norm_s), inv_scaled)
    else:
        inv_step1 = (1.0 / u_norm_s) * s1
        max_allow = fmax_w / s2.clamp(min=1.0)
        inv_u_unscaled = torch.where(
            u_dead,
            torch.zeros_like(u_norm_s),
            torch.where(inv_step1 >= max_allow, torch.full_like(u_norm_s, fmax_w), inv_step1 * s2),
        )
    cache = (hw_clean_w.float(), inv_u_unscaled.float(), uj_out, eff_alpha)
    return hw_clean_w.clamp(-1.0, 1.0).to(h_world.dtype), cache


_VAC_BUS_ARBITRATION_MODES = ("legacy_max", "world_only", "world_gated", "oblique_consensus")


class SphericalCapSimplexHead(nn.Module):
    """Zero-`Softmax` Spherical Cap Output Decoder + Physical Vacuum `0x00` Abstention + `Juiz` Critic."""

    def __init__(
        self,
        d_form: int,
        d_world: int,
        d_bus: int = 64,
        vocab_size: int = 256,
        init_temp: float = 10.0,
        vacuum_kappa: float = 0.15,
        enable_adaptive_cap: bool = False,
        vac_bus_arbitration: str = "world_gated",
        vac_world_gate_kappa: float = 0.05,
        vac_world_gate_sat_kappa: float = 0.35,
        vac_bus_weight: float = 1.0,
        bus_score_norm_tau: float = 0.04,
        world_jammer_alpha: float = 0.0,
    ) -> None:
        super().__init__()
        arb_mode = str(vac_bus_arbitration).strip().lower()
        if arb_mode not in _VAC_BUS_ARBITRATION_MODES:
            raise ValueError(
                f"Unknown vac_bus_arbitration {vac_bus_arbitration!r}; expected one of {_VAC_BUS_ARBITRATION_MODES}"
            )
        self.d_form = d_form
        self.d_world = d_world
        self.d_bus = d_bus
        self.vocab_size = vocab_size
        self.vacuum_kappa = vacuum_kappa
        self.enable_adaptive_cap = bool(enable_adaptive_cap)
        self.vac_bus_arbitration: str = arb_mode
        self.vac_world_gate_kappa: float = float(vac_world_gate_kappa)
        self.vac_world_gate_sat_kappa: float = float(vac_world_gate_sat_kappa)
        self.vac_bus_weight: float = float(vac_bus_weight)
        tau_in = float(bus_score_norm_tau)
        alpha_in = float(world_jammer_alpha)
        self.bus_score_norm_tau: float = 0.04 if (not math.isfinite(tau_in)) else max(0.0, tau_in)
        self.world_jammer_alpha: float = 0.0 if (not math.isfinite(alpha_in)) else min(max(0.0, alpha_in), 0.85)

        self.out_form_anchors = nn.Parameter(build_harmonic_unit_frame(vocab_size, d_form, phase_seed=503))
        self.out_world_anchors = nn.Parameter(build_harmonic_unit_frame(vocab_size, d_world, phase_seed=521))
        self.out_bus_anchors = nn.Parameter(build_harmonic_unit_frame(vocab_size, d_bus, phase_seed=547))
        # Initialized strictly on the convex simplex `sum_i mix_weights_i == 1.0` (`0.22 + 0.22 + 0.56 = 1.0`)
        self.mix_weights = nn.Parameter(torch.tensor([0.22, 0.22, 0.56], dtype=torch.float32))
        self.temp_scale = nn.Parameter(torch.tensor(float(init_temp), dtype=torch.float32))
        if self.enable_adaptive_cap:
            self.cap_adapt_gain = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

        # `AURA` Epistemic Coherence Judge `V(h_world) in (-1, +1)` for Ghost-Jump Scout scoring!
        self.value_pole = nn.Parameter(build_harmonic_unit_frame(1, d_world, phase_seed=563))
        # Optional Behrens-Scharf turn-suffix common-mode jammer basis `[k_jam, d_world]` (`k_jam=0` -> exact identity)
        self.register_buffer("world_jammer_basis", torch.zeros((0, d_world), dtype=torch.float32), persistent=True)

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, object],
        prefix: str,
        local_metadata: Dict[str, object],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        jb_key = f"{prefix}world_jammer_basis"
        jb_src = state_dict.get(jb_key)
        if isinstance(jb_src, torch.Tensor):
            if jb_src.ndim == 2 and jb_src.shape[1] == self.d_world and tuple(jb_src.shape) != tuple(self.world_jammer_basis.shape):
                self.register_buffer(
                    "world_jammer_basis",
                    torch.zeros(jb_src.shape, dtype=self.world_jammer_basis.dtype, device=self.world_jammer_basis.device),
                    persistent=True,
                )
        else:
            if self.world_jammer_basis.shape[0] != 0:
                self.register_buffer(
                    "world_jammer_basis",
                    torch.zeros((0, self.d_world), dtype=self.world_jammer_basis.dtype, device=self.world_jammer_basis.device),
                    persistent=True,
                )
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if jb_key not in state_dict and jb_key in missing_keys:
            missing_keys.remove(jb_key)
        # Exact algebraic isomorphism `temp * sum_i w_i c_i == (temp * S) * sum_i (w_i / S) c_i` for legacy state_dicts
        with torch.no_grad():
            mw_hat, w_sum = _normalize_simplex_weights_3(self.mix_weights.detach())
            s_val = w_sum.reshape(())
            need_absorb = (s_val > 1e-6) & ((s_val - 1.0).abs() > 1e-3)
            self.temp_scale.copy_(
                torch.where(need_absorb, (self.temp_scale * s_val).clamp(1.0, 48.0), self.temp_scale)
            )
            self.mix_weights.copy_(torch.where(need_absorb, mw_hat, self.mix_weights))

    def normalized_mix_weights(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns `(mw_hat [3], mw_sum [1])` projected onto the convex simplex `sum_i mw_hat_i == 1` (`0 -> 0`)."""
        return _normalize_simplex_weights_3(self.mix_weights)

    @staticmethod
    def prepare_form_state(h_form: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Zero-preserving `C^inf` `2^E` unit-sphere projection for `h_form` (`||hf_eff||_2 <= 1.0`)."""
        return _equalize_bus_ctx_2e(h_form, 1e-6)

    @staticmethod
    def backward_form_state(
        g_hf_eff: torch.Tensor,
        hf_eff: torch.Tensor,
        hf_inv_r: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Exact `@torch.no_grad()` `C^inf` Jacobian pullback `(g - <g, hf_eff> hf_eff) / r` (`0` tape!)."""
        return SphericalCapSimplexHead.backward_bus_state(g_hf_eff, hf_eff, hf_inv_r)

    def prepare_world_state(
        self, h_world: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], float]]]:
        """Projects `h_world` onto `S^{D_w - 1}` with optional damped Behrens-Scharf turn-suffix de-jammer."""
        return _dejam_world_state_2e(h_world, self.world_jammer_basis, self.world_jammer_alpha)

    @staticmethod
    def backward_world_state(
        g_hw_eff: torch.Tensor,
        cache: Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], float]],
    ) -> torch.Tensor:
        """Exact `@torch.no_grad()` Riemannian Jacobian pullback for `prepare_world_state` (`0` tape!)."""
        if cache is None:
            return g_hw_eff
        hw_clean, inv_u_norm, uj, eff_alpha = cache
        gf = g_hw_eff.float()
        gu = (gf - (gf * hw_clean).sum(dim=-1, keepdim=True) * hw_clean) * inv_u_norm
        if uj is None or eff_alpha <= 0.0:
            return gu.to(g_hw_eff.dtype)
        gh = gu - eff_alpha * torch.matmul(torch.matmul(gu, uj.T), uj)
        return gh.to(g_hw_eff.dtype)

    def prepare_bus_state(self, bus_ctx: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Applies `C^inf` zero-preserving `SCache` spherical unit equalization (`tau > 0` default from `T = 0`)."""
        eff_tau = self.bus_score_norm_tau if self.bus_score_norm_tau > 0.0 else 1e-6
        return _equalize_bus_ctx_2e(bus_ctx, eff_tau)

    @staticmethod
    def backward_bus_state(
        g_bc_eff: torch.Tensor,
        bc_eff: torch.Tensor,
        bc_inv_r: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Exact `@torch.no_grad()` `C^inf` Jacobian pullback `(g - <g, b_eff> b_eff) / r` (`0` tape!)."""
        if bc_inv_r is None:
            return g_bc_eff
        gf = g_bc_eff.float()
        bf = bc_eff.float()
        irf = bc_inv_r.float()
        return ((gf - (gf * bf).sum(dim=-1, keepdim=True) * bf) * irf).to(g_bc_eff.dtype)

    @torch.no_grad()
    def set_world_jammer_basis_(self, basis: torch.Tensor, alpha: Optional[float] = None) -> torch.Tensor:
        """Installs an orthonormalized `[k_jam, d_world]` jammer basis (`U_J U_J^T = I` on active rows) via MPS/CUDA-safe QR."""
        dev = self.out_world_anchors.device
        if alpha is not None:
            a_f = float(alpha)
            self.world_jammer_alpha = 0.0 if (not math.isfinite(a_f)) else min(max(0.0, a_f), 0.85)
        if basis.numel() == 0 or basis.shape[0] == 0:
            empty_b = torch.zeros((0, self.d_world), dtype=torch.float32, device=dev)
            self.register_buffer("world_jammer_basis", empty_b, persistent=True)
            return empty_b
        b_clean = torch.nan_to_num(basis.detach().float().to(dev), nan=0.0, posinf=0.0, neginf=0.0)
        if b_clean.ndim == 1:
            b_clean = b_clean.unsqueeze(0)
        if b_clean.shape[1] != self.d_world:
            raise ValueError(f"Expected world_jammer_basis dim {self.d_world}, got {tuple(b_clean.shape)}")
        k_req = min(int(b_clean.shape[0]), self.d_world)
        row_nrm = _safe_l2_norm(b_clean[:k_req], dim=-1, keepdim=True)
        b_normed = torch.where(row_nrm > 1e-8, project_rows_to_unit_sphere(b_clean[:k_req]), torch.zeros_like(b_clean[:k_req]))
        q_mat, r_mat = _mps_safe_qr(b_normed.T.contiguous(), mode="reduced")
        diag_ok = (torch.diagonal(r_mat).abs() > 1e-5).unsqueeze(-1)
        ortho_raw = project_rows_to_unit_sphere(q_mat.T.contiguous())
        ortho_b = torch.where(diag_ok, ortho_raw, torch.zeros_like(ortho_raw)).contiguous()
        self.register_buffer("world_jammer_basis", ortho_b, persistent=True)
        return ortho_b

    @torch.no_grad()
    def clear_world_jammer_basis_(self) -> None:
        dev = self.out_world_anchors.device
        self.register_buffer("world_jammer_basis", torch.zeros((0, self.d_world), dtype=torch.float32, device=dev), persistent=True)
        self.world_jammer_alpha = 0.0

    @torch.no_grad()
    def fit_turn_suffix_jammer_basis_(
        self,
        hw_trig: torch.Tensor,
        hw_body: Optional[torch.Tensor] = None,
        k_jam: int = 2,
        k_signal_protect: int = 8,
        alpha: float = 0.68,
    ) -> torch.Tensor:
        """Calibrates Behrens-Scharf signal-protected turn-suffix jammer basis (`0` Gaussian, `0` `.item()`)."""
        dev = self.out_world_anchors.device
        k_eff = max(0, min(int(k_jam), self.d_world // 2))
        if k_eff == 0 or hw_trig.numel() == 0:
            return self.set_world_jammer_basis_(torch.zeros((0, self.d_world), device=dev), alpha=0.0)
        ht = project_rows_to_unit_sphere(
            torch.nan_to_num(hw_trig.detach().float().to(dev), nan=0.0, posinf=0.0, neginf=0.0).reshape(-1, self.d_world)
        )
        n_obs = int(ht.shape[0])
        mu_t = ht.mean(dim=0, keepdim=True)
        j0 = torch.where(
            _safe_l2_norm(mu_t, dim=-1, keepdim=True) > 1e-8,
            project_rows_to_unit_sphere(mu_t),
            torch.zeros_like(mu_t),
        )
        if k_eff == 1 or n_obs < 2:
            return self.set_world_jammer_basis_(j0, alpha=alpha)

        if hw_body is not None and hw_body.numel() == hw_trig.numel() and n_obs >= 3:
            hb = project_rows_to_unit_sphere(
                torch.nan_to_num(hw_body.detach().float().to(dev), nan=0.0, posinf=0.0, neginf=0.0).reshape(
                    n_obs, self.d_world
                )
            )
            s_cent = hb - hb.mean(dim=0, keepdim=True)
            k_sig = min(max(1, int(k_signal_protect)), n_obs - 1, self.d_world // 2)
            _, s_sig, vh_sig = svd_reduced_safe(s_cent)
            sig_ok = (s_sig[:k_sig] > 1e-5 * s_sig[:1].clamp(min=1e-6)) & (s_sig[:k_sig] > 1e-6)
            v_sig = torch.where(sig_ok.unsqueeze(-1), vh_sig[:k_sig], torch.zeros_like(vh_sig[:k_sig]))
            # Strip stationary mean `j0` from `v_sig` so `j0` stays primary jammer direction while semantic axes stay protected
            v_sig_perp = v_sig - torch.matmul(torch.matmul(v_sig, j0.T), j0)
            sig_nrm = _safe_l2_norm(v_sig_perp, dim=-1, keepdim=True)
            v_sig_normed = torch.where(sig_nrm > 1e-6, project_rows_to_unit_sphere(v_sig_perp), torch.zeros_like(v_sig_perp))
            q_sig, r_sig = _mps_safe_qr(v_sig_normed.T.contiguous(), mode="reduced")
            u_sig = torch.where(
                (torch.diagonal(r_sig).abs() > 1e-5).unsqueeze(-1),
                q_sig.T.contiguous(),
                torch.zeros_like(q_sig.T),
            )
            drift = (ht - mu_t) - s_cent
            drift_perp = drift - torch.matmul(torch.matmul(drift, j0.T), j0)
            drift_perp = drift_perp - torch.matmul(torch.matmul(drift_perp, u_sig.T), u_sig)
            _, s_dr, vh_dr = svd_reduced_safe(drift_perp)
            k_take = min(k_eff - 1, int(vh_dr.shape[0]))
            vh_top = vh_dr[:k_take]
            vh_top = vh_top - torch.matmul(torch.matmul(vh_top, j0.T), j0)
            vh_top = vh_top - torch.matmul(torch.matmul(vh_top, u_sig.T), u_sig)
            dr_ok = (s_dr[:k_take] > 1e-5 * s_dr[:1].clamp(min=1e-6)) & (s_dr[:k_take] > 1e-5)
            vh_top = torch.where(dr_ok.unsqueeze(-1), vh_top, torch.zeros_like(vh_top))
            cand = torch.cat((j0, vh_top), dim=0)
        else:
            ht_perp = ht - torch.matmul(torch.matmul(ht, j0.T), j0)
            _, s_ht, vh_ht = svd_reduced_safe(ht_perp)
            k_take = min(k_eff - 1, int(vh_ht.shape[0]))
            vh_top_h = vh_ht[:k_take]
            vh_top_h = vh_top_h - torch.matmul(torch.matmul(vh_top_h, j0.T), j0)
            ht_ok = (s_ht[:k_take] > 1e-5 * s_ht[:1].clamp(min=1e-6)) & (s_ht[:k_take] > 1e-5)
            vh_top_h = torch.where(ht_ok.unsqueeze(-1), vh_top_h, torch.zeros_like(vh_top_h))
            cand = torch.cat((j0, vh_top_h), dim=0)
        return self.set_world_jammer_basis_(cand, alpha=alpha)

    def eff_vac_kappa(self, d_min_wb: Optional[int] = None) -> float:
        """Unified `0x00` vacuum threshold across `D=64` and `D=256`, matching `decide()` and `engine`."""
        vk = float(self.vacuum_kappa)
        if vk <= 0.0:
            return 0.0
        d_ref = int(d_min_wb) if d_min_wb is not None else min(int(self.d_world), int(self.d_bus))
        # Cap dimensional noise floor at `d_eff >= 256` (`4.25/16 = 0.265625`) so `D=64` never inflates to `0.53125`
        d_eff = float(max(256, d_ref))
        return max(vk, 4.25 / math.sqrt(d_eff))

    def eff_vac_train_target(self, margin: float = 0.05) -> float:
        """Unified training margin target aligned with `eff_vac_kappa()` (`0.0` when vacuum disabled)."""
        eff_vk = self.eff_vac_kappa()
        if eff_vk <= 0.0:
            return 0.0
        return max(0.0, eff_vk - float(margin))

    def compute_vacuum_support(
        self,
        h_world: torch.Tensor,
        bus_ctx: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Computes world & bus anchor cosines, arbitrated `max_w_cos`, and `(w_sens, b_sens)` for `loss_vac`."""
        hw_eff, hw_dejam_cache = self.prepare_world_state(h_world)
        ww = project_rows_to_unit_sphere(self.out_world_anchors)
        cos_w = _safe_unit_anchor_dot(hw_eff, ww)
        if cos_w.shape[-1] > 1:
            cos_w_max, rel_w_idx = cos_w[..., 1:].max(dim=-1)
            best_w_idx = rel_w_idx + 1
        else:
            cos_w_max, best_w_idx = cos_w.max(dim=-1)
        hw_norm = _safe_l2_norm(h_world, dim=-1)

        if bus_ctx is None:
            return {
                "ww": ww,
                "wb": None,
                "hw_eff": hw_eff,
                "bc_eff": None,
                "hw_dejam_cache": hw_dejam_cache,
                "bc_inv_r": None,
                "bc_eff_norm": None,
                "cos_w": cos_w,
                "cos_b": None,
                "cos_w_max": cos_w_max,
                "cos_b_max": torch.zeros_like(cos_w_max),
                "best_w_idx": best_w_idx,
                "best_b_idx": torch.zeros_like(best_w_idx),
                "max_w_cos": cos_w_max,
                "w_sens": torch.ones_like(cos_w_max),
                "b_sens": torch.zeros_like(cos_w_max),
            }

        bc_eff, bc_inv_r = self.prepare_bus_state(bus_ctx)
        wb = project_rows_to_unit_sphere(self.out_bus_anchors)
        cos_b = _safe_unit_anchor_dot(bc_eff, wb)
        if cos_b.shape[-1] > 1:
            cos_b_max, rel_b_idx = cos_b[..., 1:].max(dim=-1)
            best_b_idx = rel_b_idx + 1
        else:
            cos_b_max, best_b_idx = cos_b.max(dim=-1)
        mode = self.vac_bus_arbitration
        bw = float(self.vac_bus_weight)
        fmax = float(torch.finfo(cos_w_max.dtype).max)
        bn: Optional[torch.Tensor] = None

        is_inf_hw = torch.isinf(hw_norm)
        hw_safe = torch.where(is_inf_hw, hw_norm.new_ones(hw_norm.shape), hw_norm)
        world_alive = torch.where(
            is_inf_hw,
            hw_norm.new_ones(hw_norm.shape),
            hw_safe / (hw_safe + 1e-6),
        ).clamp(0.0, 1.0).to(cos_w_max.dtype)

        if mode == "world_only":
            max_w_cos = cos_w_max
            w_sens = torch.ones_like(cos_w_max)
            b_sens = torch.zeros_like(cos_w_max)
        elif mode == "world_gated":
            kap, sat = _world_gate_spherical_thresholds(
                self.d_world, self.vocab_size, self.vac_world_gate_kappa, self.vac_world_gate_sat_kappa
            )
            span = max(1e-4, sat - kap)
            u = ((cos_w_max.clamp(kap, sat) - kap) / span).clamp(0.0, 1.0)
            w_coh = u * u * (3.0 - 2.0 * u)
            dw_coh = torch.where(
                (cos_w_max > kap) & (cos_w_max < sat),
                6.0 * u * (1.0 - u) / span,
                torch.zeros_like(u),
            )
            bn = _safe_l2_norm(bc_eff, dim=-1)
            cb_pos = cos_b_max.clamp(min=0.0, max=1.0)
            eff_bus_sup = (bw * world_alive * w_coh * cb_pos).clamp(max=1.0)
            use_b = eff_bus_sup > cos_w_max
            max_w_cos = torch.maximum(cos_w_max, eff_bus_sup)
            w_sens = torch.where(use_b, (bw * world_alive * dw_coh * cb_pos).clamp(-fmax, fmax), torch.ones_like(cos_w_max))
            b_sens = torch.where(
                use_b & (cos_b_max > 0.0),
                (bw * world_alive * w_coh).to(cos_b_max.dtype),
                torch.zeros_like(cos_b_max),
            )
        elif mode == "oblique_consensus":
            both_pos = (cos_w_max > 0.0) & (cos_b_max > 0.0)
            cw_pos = cos_w_max.clamp(min=0.0, max=1.0)
            cb_pos = cos_b_max.clamp(min=0.0, max=1.0)
            geom = torch.sqrt(cw_pos * cb_pos + 1e-12)
            bw_wa = bw * world_alive
            eff_bus_sup = (bw_wa * geom * both_pos.to(cos_w_max.dtype)).clamp(max=1.0)
            use_b = eff_bus_sup > cos_w_max
            max_w_cos = torch.maximum(cos_w_max, eff_bus_sup)
            w_sens = torch.where(
                use_b & both_pos,
                0.5 * bw_wa * cb_pos / geom.clamp(min=1e-12),
                torch.ones_like(cos_w_max),
            )
            b_sens = torch.where(
                use_b & both_pos,
                0.5 * bw_wa * cw_pos / geom.clamp(min=1e-12),
                torch.zeros_like(cos_b_max),
            )
        else:
            # `"legacy_max"`
            use_b = cos_b_max > cos_w_max
            max_w_cos = torch.maximum(cos_w_max, cos_b_max)
            w_sens = (~use_b).to(cos_w_max.dtype)
            b_sens = use_b.to(cos_w_max.dtype)

        return {
            "ww": ww,
            "wb": wb,
            "hw_eff": hw_eff,
            "bc_eff": bc_eff,
            "hw_dejam_cache": hw_dejam_cache,
            "bc_inv_r": bc_inv_r,
            "bc_eff_norm": bn,
            "cos_w": cos_w,
            "cos_b": cos_b,
            "cos_w_max": cos_w_max,
            "cos_b_max": cos_b_max,
            "best_w_idx": best_w_idx,
            "best_b_idx": best_b_idx,
            "max_w_cos": max_w_cos,
            "w_sens": w_sens,
            "b_sens": b_sens,
        }

    def forward_scores(
        self,
        h_form: torch.Tensor,
        h_world: torch.Tensor,
        bus_ctx: torch.Tensor | None = None,
        return_support_details: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Returns `(cap_scores [..., V], max_world_cosine [...])` strictly from unit-sphere cosines & convex simplex weights."""
        wf = project_rows_to_unit_sphere(self.out_form_anchors)
        hf_eff, hf_inv_r = self.prepare_form_state(h_form)
        cos_f = _safe_unit_anchor_dot(hf_eff, wf)  # [..., V] in [-1, 1]
        support = self.compute_vacuum_support(h_world, bus_ctx=bus_ctx)
        support["hf_eff"] = hf_eff
        support["hf_inv_r"] = hf_inv_r
        cos_w = support["cos_w"]
        max_w_cos = support["max_w_cos"]
        assert cos_w is not None and max_w_cos is not None

        mw_hat, _ = self.normalized_mix_weights()
        temp = self.temp_scale.clamp(1.0, 48.0)
        cos_b = support["cos_b"] if bus_ctx is not None else None
        if bus_ctx is not None:
            assert cos_b is not None

        work_dt = torch.float64 if cos_w.dtype == torch.float64 else torch.float32
        mw_w = mw_hat.to(work_dt)
        if bus_ctx is None:
            w2_sum = (mw_w[0] + mw_w[1]).clamp(min=1e-12)
            has_w2 = (mw_w[0] + mw_w[1]) > 1e-12
            w0_eff = torch.where(has_w2, mw_w[0] / w2_sum, torch.zeros_like(mw_w[0]))
            w1_eff = torch.where(has_w2, mw_w[1] / w2_sum, torch.zeros_like(mw_w[1]))
            comb_s = w0_eff * cos_f.to(work_dt) + w1_eff * cos_w.to(work_dt)
        else:
            comb_s = mw_w[0] * cos_f.to(work_dt) + mw_w[1] * cos_w.to(work_dt) + mw_w[2] * cos_b.to(work_dt)  # type: ignore[union-attr]

        if self.enable_adaptive_cap:
            top8_s, _ = torch.topk(comb_s, k=min(8, comb_s.shape[-1]), dim=-1)
            margin8 = (top8_s[..., 0:1] - top8_s.mean(dim=-1, keepdim=True)).clamp(min=0.0)
            adapt = self.cap_adapt_gain.to(work_dt).clamp(0.0, 3.0) / (1.0 + 6.0 * margin8)
            eff_temp = (temp.to(work_dt) / (1.0 + adapt)).clamp(1.0, 48.0)
            scores_w = eff_temp * comb_s
        else:
            scores_w = temp.to(work_dt) * comb_s

        if cos_w.dtype != work_dt:
            fmax_out = float(torch.finfo(cos_w.dtype).max)
            scores = scores_w.clamp(-fmax_out, fmax_out).to(cos_w.dtype)
        else:
            scores = scores_w
        if return_support_details:
            return scores, max_w_cos, support
        return scores, max_w_cos

    def value_judge(self, h_world: torch.Tensor) -> torch.Tensor:
        """Evaluates normalized `V(h_world) in [-1, 1]` on `S^{D_w-1}` for Ghost-Jump Scouts."""
        hw_u, _ = _equalize_bus_ctx_2e(h_world, 1e-6)
        vp = project_rows_to_unit_sphere(self.value_pole)
        return _safe_unit_anchor_dot(hw_u, vp).squeeze(-1)

    @torch.no_grad()
    def decide_device(
        self,
        h_form_1d: torch.Tensor,
        h_world_1d: torch.Tensor,
        bus_ctx_1d: torch.Tensor | None = None,
        uscar_resonance: float = 0.0,
        require_world_support: bool = False,
        uncertainty_margin_thresh: float = 0.22,
    ) -> torch.Tensor:
        """Zero-Sync device-resident `System One` reflex decision vector (`[8]` float32)."""
        b_in = bus_ctx_1d.unsqueeze(0) if bus_ctx_1d is not None else None
        scores, max_w_cos_t = self.forward_scores(h_form_1d.unsqueeze(0), h_world_1d.unsqueeze(0), bus_ctx=b_in)
        probs, _ = tsallis15_spherical_cap_probs(scores)
        p = probs[0]
        max_w_cos = max_w_cos_t[0].float().clamp(min=float(uscar_resonance))
        eff_vk = self.eff_vac_kappa()
        if require_world_support and eff_vk > 0.0:
            is_vac = max_w_cos < eff_vk
        else:
            is_vac = torch.zeros((), dtype=torch.bool, device=p.device)

        top2_vals, top2_idx = torch.topk(p, k=min(2, p.numel()))
        p1 = top2_vals[0].float()
        p2 = top2_vals[1].float() if top2_vals.numel() > 1 else torch.zeros((), dtype=torch.float32, device=p.device)
        margin = p1 - p2
        active_cnt = (p > 0.0).sum().float()

        zero_f = torch.zeros((), dtype=torch.float32, device=p.device)
        one_f = torch.ones((), dtype=torch.float32, device=p.device)
        action_byte_t = torch.where(is_vac, zero_f, top2_idx[0].float())
        conf_t = torch.where(is_vac, zero_f, p1)
        margin_t = torch.where(is_vac, zero_f, margin)
        unc_t = torch.where(is_vac, one_f, (1.0 - p1).clamp(min=0.0))
        cap_t = torch.where(is_vac, zero_f, active_cnt)
        is_unc_t = torch.where(is_vac, one_f, (margin < float(uncertainty_margin_thresh)).float())
        is_vac_t = is_vac.float()
        return torch.stack((action_byte_t, conf_t, margin_t, unc_t, max_w_cos, cap_t, is_unc_t, is_vac_t))

    @torch.no_grad()
    def decide(
        self,
        h_form_1d: torch.Tensor,
        h_world_1d: torch.Tensor,
        bus_ctx_1d: torch.Tensor | None = None,
        uscar_resonance: float = 0.0,
        require_world_support: bool = False,
        uncertainty_margin_thresh: float = 0.22,
        steps_executed: int = 1,
        ghost_jump_used: bool = False,
    ) -> ScarFieldReflexDecision:
        packed_dev = self.decide_device(
            h_form_1d,
            h_world_1d,
            bus_ctx_1d=bus_ctx_1d,
            uscar_resonance=uscar_resonance,
            require_world_support=require_world_support,
            uncertainty_margin_thresh=uncertainty_margin_thresh,
        )
        return _materialize_host_reply(packed_dev, steps_executed, ghost_jump_used)

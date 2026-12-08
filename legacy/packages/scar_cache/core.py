"""SCache: Gradient Scar Memory Core (Strictly O(1) Constant Space wrt T).

Substrato de Memória Associativa de Pesos Rápidos (Fast-Weights) guiada por Gradientes
de Vitória, Gating de Manifold Imunológico e Modulação de Ressonância Direcional.

Opera em complexidade de espaço estritamente constante O(1) em relação ao comprimento
de sequência T (delta_bytes == 0; por exemplo ~4.25 KB no preset ilustrativo slot_dim=32,
sem teto obrigatório de tamanho fixo), eliminando buffers de replay episódico e KV Cache O(T).
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import sys
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union
import torch
import torch.nn as nn

from scar_cache.projections import hebbian_outer_product, project_conflicting_gradients_per_slot
from scar_codec.core import (
    _abs_amax_bits_and_pow2_torch,
    _add_no_ftz_mps,
    _ldexp_no_ftz_mps,
    _safe_ldexp_torch,
    _scale_no_ftz_mps,
)

_FLT32_MAX_F32 = float(torch.finfo(torch.float32).max)
_MPS_SUBNORMAL_LN2_SHIFT = 87.3365447505531


def _broadcast_two_shapes(sa: Tuple[int, ...], sb: Tuple[int, ...]) -> Tuple[int, ...]:
    """Pure-Python broadcast shape computation for two tensor shapes (zero torch.* AST taint)."""
    na = len(sa)
    nb = len(sb)
    nd = na if na >= nb else nb
    out: List[int] = [1] * nd
    for idx in range(nd):
        ia = na - 1 - idx
        ib = nb - 1 - idx
        da = sa[ia] if ia >= 0 else 1
        db = sb[ib] if ib >= 0 else 1
        if da == db:
            out[nd - 1 - idx] = da
        elif da == 1:
            out[nd - 1 - idx] = db
        elif db == 1:
            out[nd - 1 - idx] = da
        else:
            raise RuntimeError(f"Shapes {sa} and {sb} are not broadcastable at dim {nd - 1 - idx}")
    return tuple(out)


def _try_get_msl_tsallis15_cap() -> Any:
    """Lazy non-circular lookup for `scar_field.metal_kernels.msl_tsallis15_cap`."""
    mk = sys.modules.get("scar_field.metal_kernels")
    if mk is not None:
        return getattr(mk, "msl_tsallis15_cap", None)
    return None


@torch.no_grad()
def _tsallis15_spherical_cap_no_ftz(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Zero-Softmax `Tsallis-1.5` (`Entmax-1.5`) spherical-cap probability normalization."""
    if logits.ndim == 0:
        raise ValueError("logits must have at least 1 dimension")
    norm_dim = dim if dim >= 0 else (logits.ndim + dim)
    if norm_dim < 0 or norm_dim >= logits.ndim:
        raise IndexError(f"Dimension out of range (got {dim} for ndim={logits.ndim})")
    v_dim = int(logits.shape[norm_dim])
    if logits.numel() == 0 or v_dim == 0:
        return torch.zeros_like(logits)
    if v_dim == 1:
        return torch.ones_like(logits)

    orig_dtype = logits.dtype
    x = logits if norm_dim == logits.ndim - 1 else logits.movedim(norm_dim, -1)
    zf = x if x.dtype == torch.float32 else x.float()

    has_pos_inf = torch.isposinf(zf)
    has_nan = torch.isnan(zf).any(dim=-1, keepdim=True)
    valid_pos_inf_row = has_pos_inf.any(dim=-1, keepdim=True) & (~has_nan)
    all_neg_inf_row = torch.isneginf(zf).all(dim=-1, keepdim=True) & (~has_nan)
    zf_safe = torch.where(valid_pos_inf_row | all_neg_inf_row | has_nan, torch.zeros_like(zf), zf)

    msl_fn = _try_get_msl_tsallis15_cap() if zf_safe.device.type == "mps" else None
    if msl_fn is not None:
        probs, _ = msl_fn(zf_safe)
    else:
        z_max = zf_safe.amax(dim=-1, keepdim=True)
        zs = zf_safe - z_max
        lo = torch.full_like(z_max, -2.0)
        hi = torch.zeros_like(z_max)
        lam = lo.clone()
        for _ in range(11):
            diff = (zs - lam).clamp(min=0.0)
            f_val = 0.25 * (diff * diff).sum(dim=-1, keepdim=True) - 1.0
            lo = torch.where(f_val >= 0.0, lam, lo)
            hi = torch.where(f_val <= 0.0, lam, hi)
            df = -0.5 * diff.sum(dim=-1, keepdim=True)
            nw = lam - f_val / df.clamp(max=-1e-8)
            lam = torch.where((nw >= lo) & (nw <= hi), nw, 0.5 * (lo + hi))
        u = (0.5 * (zs - lam)).clamp(min=0.0)
        probs = u * u
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    pos_inf_w = has_pos_inf.to(torch.float32)
    pos_inf_probs = pos_inf_w / pos_inf_w.sum(dim=-1, keepdim=True).clamp(min=1.0)
    uniform_probs = torch.full_like(probs, 1.0 / float(v_dim))
    probs = torch.where(valid_pos_inf_row, pos_inf_probs, probs)
    probs = torch.where(all_neg_inf_row | has_nan, uniform_probs, probs)

    if norm_dim != logits.ndim - 1:
        probs = probs.movedim(-1, norm_dim)
    return probs if orig_dtype == torch.float32 else probs.to(orig_dtype)


@torch.no_grad()
def _elem_pow2_split_f32(
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Element-wise exact IEEE-754 split `x = m * 2^exp` (`|m| in [0.5, 1.0)`), Zero-Sync & FTZ-free."""
    x_f32 = x if x.dtype == torch.float32 else x.float()
    bits = x_f32.contiguous().view(torch.int32)
    abs_bits = bits & 0x7FFFFFFF
    is_fin_nz = (abs_bits > 0) & (abs_bits < 0x7F800000)
    is_nonfin = abs_bits >= 0x7F800000
    is_norm = abs_bits >= 0x00800000

    m_norm = ((bits & (-2139095041)) | 0x3F000000).view(torch.float32)
    e_norm = (abs_bits >> 23) - 126

    sub_abs_safe = abs_bits.clamp(min=1, max=0x007FFFFF)
    sub_f = sub_abs_safe.to(torch.float32)
    sub_bits = sub_f.contiguous().view(torch.int32)
    sgn_bit = bits & (-2147483648)
    m_sub = (sgn_bit | (sub_bits & 0x007FFFFF) | 0x3F000000).view(torch.float32)
    e_sub = (sub_bits >> 23) - 275

    m = torch.where(is_fin_nz, torch.where(is_norm, m_norm, m_sub), torch.zeros_like(x_f32))
    exp = torch.where(is_fin_nz, torch.where(is_norm, e_norm, e_sub), torch.zeros_like(bits))
    return m, exp, is_fin_nz, is_nonfin


@torch.no_grad()
def _add_pow2_pair_f32(
    m_a: torch.Tensor,
    e_a: torch.Tensor,
    ok_a: torch.Tensor,
    m_b: torch.Tensor,
    e_b: torch.Tensor,
    ok_b: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact `2^E` addition of normalized `(m, e, ok)` pairs (`|m| in [0.5, 1.0)`), Zero-FTZ & Zero-Inf."""
    both_ok = ok_a & ok_b
    e_hi = torch.where(both_ok, torch.maximum(e_a, e_b), torch.where(ok_a, e_a, e_b))
    da = e_a - e_hi
    db = e_b - e_hi
    pa = ((da.clamp(min=-30, max=0).to(torch.int32) + 127) << 23).view(torch.float32)
    pb = ((db.clamp(min=-30, max=0).to(torch.int32) + 127) << 23).view(torch.float32)
    ta = torch.where(ok_a & (da >= -30), m_a * pa, torch.zeros_like(m_a))
    tb = torch.where(ok_b & (db >= -30), m_b * pb, torch.zeros_like(m_b))
    sm, se_rel, sok, _ = _elem_pow2_split_f32(ta + tb)
    return sm, e_hi + se_rel, sok


@torch.no_grad()
def _slice_along_n(val: Any, start: int, end: int, dim: int, total_n: int, target_ndim: int) -> Any:
    """Slices broadcastable tensor `val` along `dim` (right-aligned to `target_ndim`) if its size == `total_n`."""
    if not isinstance(val, torch.Tensor):
        return val
    d = dim + (val.ndim - target_ndim)
    if d < 0 or val.shape[d] != total_n:
        return val
    return val.narrow(d, start, end - start)


@torch.no_grad()
def _accum_pow2_hi_lo_f32(
    hm: torch.Tensor,
    he: torch.Tensor,
    hok: torch.Tensor,
    lm: torch.Tensor,
    le: torch.Tensor,
    lok: torch.Tensor,
    cm: torch.Tensor,
    ce: torch.Tensor,
    cok: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Updates 2-tier `(hi, lo)` `2^E` accumulator via error-free Knuth TwoSum (2 splits, Zero-FTZ)."""
    both_hc = hok & cok
    e_max = torch.where(both_hc, torch.maximum(he, ce), torch.where(hok, he, ce))
    dh = he - e_max
    dc = ce - e_max
    need_ts = both_hc & (dh >= -26) & (dc >= -26)

    ph = ((dh.clamp(min=-26, max=0).to(torch.int32) + 127) << 23).view(torch.float32)
    pc = ((dc.clamp(min=-26, max=0).to(torch.int32) + 127) << 23).view(torch.float32)
    th = torch.where(need_ts, hm * ph, torch.zeros_like(hm))
    tc = torch.where(need_ts, cm * pc, torch.zeros_like(cm))

    s1 = th + tc
    bv1 = s1 - th
    av1 = s1 - bv1
    e1 = (th - av1) + (tc - bv1)

    dl = le - e_max
    lo_near = need_ts & lok & (dl >= -80) & (dl <= 0)
    pl = ((dl.clamp(min=-80, max=0).to(torch.int32) + 127) << 23).view(torch.float32)
    tl = torch.where(lo_near, lm * pl, torch.zeros_like(lm))

    t = e1 + tl
    s_out = s1 + t
    bv2 = s_out - s1
    av2 = s_out - bv2
    err_out = (s1 - av2) + (t - bv2)

    promote = cok & ((~hok) | (ce > (he + 26)))
    in_lo = both_hc & (ce < (he - 26))
    add_b_m = torch.where(promote, hm, cm)
    add_b_e = torch.where(promote, he, ce)
    add_b_ok = torch.where(promote, hok, cok)
    both_lb = lok & add_b_ok
    e_hi_lb = torch.where(both_lb, torch.maximum(le, add_b_e), torch.where(lok, le, add_b_e))
    dla = le - e_hi_lb
    dlb = add_b_e - e_hi_lb
    pla = ((dla.clamp(min=-30, max=0).to(torch.int32) + 127) << 23).view(torch.float32)
    plb = ((dlb.clamp(min=-30, max=0).to(torch.int32) + 127) << 23).view(torch.float32)
    tla = torch.where(lok & (dla >= -30), lm * pla, torch.zeros_like(lm))
    tlb = torch.where(add_b_ok & (dlb >= -30), add_b_m * plb, torch.zeros_like(add_b_m))

    val_l = torch.where(need_ts, err_out, tla + tlb)
    e_ref_l = torch.where(need_ts, e_max, e_hi_lb)

    sm, se_rel, sok, _ = _elem_pow2_split_f32(s_out)
    lm_s, le_rel_s, lok_s, _ = _elem_pow2_split_f32(val_l)

    ts_hm = sm
    ts_he = e_max + se_rel
    ts_hok = sok

    lo_far = need_ts & lok & (dl < -80)
    lo_far_keep_hi = lo_far & (~sok)
    lo_far_keep_lo = lo_far & sok & (~lok_s)
    ts_hm = torch.where(lo_far_keep_hi, lm, ts_hm)
    ts_he = torch.where(lo_far_keep_hi, le, ts_he)
    ts_hok = torch.where(lo_far_keep_hi, lok, ts_hok)
    ts_lm = torch.where(lo_far_keep_hi, torch.zeros_like(lm), torch.where(lo_far_keep_lo, lm, lm_s))
    ts_le = torch.where(lo_far_keep_hi, torch.zeros_like(le), torch.where(lo_far_keep_lo, le, e_ref_l + le_rel_s))
    ts_lok = torch.where(lo_far_keep_hi, torch.zeros_like(lok), torch.where(lo_far_keep_lo, lok, lok_s))

    fb_hm = torch.where(promote, cm, hm)
    fb_he = torch.where(promote, ce, he)
    fb_hok = torch.where(promote, cok, hok)
    fb_lm = torch.where(promote | in_lo, lm_s, lm)
    fb_le = torch.where(promote | in_lo, e_ref_l + le_rel_s, le)
    fb_lok = torch.where(promote | in_lo, lok_s, lok)

    hm_n = torch.where(need_ts, ts_hm, fb_hm)
    he_n = torch.where(need_ts, ts_he, fb_he)
    hok_n = torch.where(need_ts, ts_hok, fb_hok)
    lm_n = torch.where(need_ts, ts_lm, fb_lm)
    le_n = torch.where(need_ts, ts_le, fb_le)
    lok_n = torch.where(need_ts, ts_lok, fb_lok)

    swap = lok_n & ((~hok_n) | (le_n > he_n))
    return (
        torch.where(swap, lm_n, hm_n),
        torch.where(swap, le_n, he_n),
        torch.where(swap, lok_n, hok_n),
        torch.where(swap, hm_n, lm_n),
        torch.where(swap, he_n, le_n),
        torch.where(swap, hok_n, lok_n),
    )


@torch.no_grad()
def _accum_pow2_hml_f32(
    hm: torch.Tensor, he: torch.Tensor, hok: torch.Tensor,
    mm: torch.Tensor, me: torch.Tensor, mok: torch.Tensor,
    lm: torch.Tensor, le: torch.Tensor, lok: torch.Tensor,
    cm: torch.Tensor, ce: torch.Tensor, cok: torch.Tensor,
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
]:
    """Updates 3-tier `(hi, mid, lo)` `2^E` accumulator (`72`-bit precision + separated sub-scale)."""
    in_mid_lo = hok & cok & (ce < (he - 26))
    promote_far = cok & hok & (ce > (he + 26))
    dem_m, dem_e, dem_ok = _add_pow2_pair_f32(lm, le, lok, mm, me, mok)
    a_hm = torch.where(in_mid_lo, mm, hm)
    a_he = torch.where(in_mid_lo, me, he)
    a_hok = torch.where(in_mid_lo, mok, hok)
    a_lm = torch.where(in_mid_lo, lm, torch.where(promote_far, dem_m, mm))
    a_le = torch.where(in_mid_lo, le, torch.where(promote_far, dem_e, me))
    a_lok = torch.where(in_mid_lo, lok, torch.where(promote_far, dem_ok, mok))
    r_hm, r_he, r_hok, r_lm, r_le, r_lok = _accum_pow2_hi_lo_f32(a_hm, a_he, a_hok, a_lm, a_le, a_lok, cm, ce, cok)
    out_hm = torch.where(in_mid_lo, hm, r_hm)
    out_he = torch.where(in_mid_lo, he, r_he)
    out_hok = torch.where(in_mid_lo, hok, r_hok)
    out_mm = torch.where(in_mid_lo, r_hm, r_lm)
    out_me = torch.where(in_mid_lo, r_he, r_le)
    out_mok = torch.where(in_mid_lo, r_hok, r_lok)
    out_lm = torch.where(in_mid_lo, r_lm, torch.where(promote_far, torch.zeros_like(lm), lm))
    out_le = torch.where(in_mid_lo, r_le, torch.where(promote_far, torch.zeros_like(le), le))
    out_lok = torch.where(in_mid_lo, r_lok, torch.where(promote_far, torch.zeros_like(lok), lok))

    swap_ml = out_lok & ((~out_mok) | (out_le > out_me))
    m_f = torch.where(swap_ml, out_lm, out_mm)
    e_mf = torch.where(swap_ml, out_le, out_me)
    ok_mf = torch.where(swap_ml, out_lok, out_mok)
    l_f = torch.where(swap_ml, out_mm, out_lm)
    e_lf = torch.where(swap_ml, out_me, out_le)
    ok_lf = torch.where(swap_ml, out_mok, out_lok)

    swap_hm = ok_mf & ((~out_hok) | (e_mf > out_he))
    h_f = torch.where(swap_hm, m_f, out_hm)
    e_hf = torch.where(swap_hm, e_mf, out_he)
    ok_hf = torch.where(swap_hm, ok_mf, out_hok)
    m_f2 = torch.where(swap_hm, out_hm, m_f)
    e_mf2 = torch.where(swap_hm, out_he, e_mf)
    ok_mf2 = torch.where(swap_hm, out_hok, ok_mf)
    return h_f, e_hf, ok_hf, m_f2, e_mf2, ok_mf2, l_f, e_lf, ok_lf


@torch.no_grad()
def _reduce_pow2_stack_hml_f32(
    m_stack: torch.Tensor,
    e_stack: torch.Tensor,
    ok_stack: torch.Tensor,
    n_bands: Optional[int] = None,
    band_width: int = 48,
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
]:
    """Reduces stacked `[L, ...]` normalized `(m, e, ok)` terms along `dim=0` into 3-tier `(hi, mid, lo)` `2^E` form."""
    L = m_stack.shape[0]
    target_shape = m_stack.shape[1:]
    dev = m_stack.device
    if L == 0 or m_stack.numel() == 0:
        zf = torch.zeros(target_shape, device=dev, dtype=torch.float32)
        zi = torch.zeros(target_shape, device=dev, dtype=torch.int32)
        zb = torch.zeros(target_shape, device=dev, dtype=torch.bool)
        return zf, zi, zb, zf, zi, zb, zf, zi, zb
    if L == 1:
        ok0 = ok_stack[0] & torch.isfinite(m_stack[0])
        zf = torch.zeros(target_shape, device=dev, dtype=torch.float32)
        zi = torch.zeros(target_shape, device=dev, dtype=torch.int32)
        zb = torch.zeros(target_shape, device=dev, dtype=torch.bool)
        return (
            torch.where(ok0, m_stack[0], zf),
            e_stack[0],
            ok0,
            zf,
            zi,
            zb,
            zf,
            zi,
            zb,
        )
    M_flat = m_stack.numel() // L
    if L * M_flat > 1_048_576 and M_flat > 1:
        m_chunk = max(1, 1_048_576 // L)
        if M_flat > m_chunk:
            ms_2d = m_stack.reshape(L, M_flat)
            es_2d = e_stack.reshape(L, M_flat)
            oks_2d = ok_stack.reshape(L, M_flat)
            hm_out = torch.empty((M_flat,), device=dev, dtype=torch.float32)
            he_out = torch.empty((M_flat,), device=dev, dtype=torch.int32)
            hok_out = torch.empty((M_flat,), device=dev, dtype=torch.bool)
            mm_out = torch.empty((M_flat,), device=dev, dtype=torch.float32)
            me_out = torch.empty((M_flat,), device=dev, dtype=torch.int32)
            mok_out = torch.empty((M_flat,), device=dev, dtype=torch.bool)
            lm_out = torch.empty((M_flat,), device=dev, dtype=torch.float32)
            le_out = torch.empty((M_flat,), device=dev, dtype=torch.int32)
            lok_out = torch.empty((M_flat,), device=dev, dtype=torch.bool)
            for s in range(0, M_flat, m_chunk):
                e = min(M_flat, s + m_chunk)
                chm, che, chok, cmm, cme, cmok, clm, cle, clok = _reduce_pow2_stack_hml_f32(
                    ms_2d.narrow(1, s, e - s),
                    es_2d.narrow(1, s, e - s),
                    oks_2d.narrow(1, s, e - s),
                    n_bands=n_bands,
                    band_width=band_width,
                )
                hm_out.narrow(0, s, e - s).copy_(chm)
                he_out.narrow(0, s, e - s).copy_(che)
                hok_out.narrow(0, s, e - s).copy_(chok)
                mm_out.narrow(0, s, e - s).copy_(cmm)
                me_out.narrow(0, s, e - s).copy_(cme)
                mok_out.narrow(0, s, e - s).copy_(cmok)
                lm_out.narrow(0, s, e - s).copy_(clm)
                le_out.narrow(0, s, e - s).copy_(cle)
                lok_out.narrow(0, s, e - s).copy_(clok)
            return (
                hm_out.reshape(target_shape),
                he_out.reshape(target_shape),
                hok_out.reshape(target_shape),
                mm_out.reshape(target_shape),
                me_out.reshape(target_shape),
                mok_out.reshape(target_shape),
                lm_out.reshape(target_shape),
                le_out.reshape(target_shape),
                lok_out.reshape(target_shape),
            )

    eff_bands = min(L, 20) if n_bands is None else min(L, max(1, int(n_bands)))
    eff_bw = max(int(band_width), 48)
    neg_inf = torch.full((1,) + target_shape, -1000000000, device=dev, dtype=torch.int32)
    zero_f = torch.zeros((), device=dev, dtype=torch.float32)
    rem = ok_stack & torch.isfinite(m_stack)
    m_safe = torch.where(rem, m_stack, zero_f)
    hm = torch.zeros(target_shape, device=dev, dtype=torch.float32)
    he = torch.zeros(target_shape, device=dev, dtype=torch.int32)
    hok = torch.zeros(target_shape, device=dev, dtype=torch.bool)
    mm = torch.zeros(target_shape, device=dev, dtype=torch.float32)
    me = torch.zeros(target_shape, device=dev, dtype=torch.int32)
    mok = torch.zeros(target_shape, device=dev, dtype=torch.bool)
    lm = torch.zeros(target_shape, device=dev, dtype=torch.float32)
    le = torch.zeros(target_shape, device=dev, dtype=torch.int32)
    lok = torch.zeros(target_shape, device=dev, dtype=torch.bool)

    n_sub_s = (eff_bw // 8) + 1

    for b_idx in range(eff_bands):
        has_b = rem.any(dim=0)
        b_max = torch.where(rem, e_stack, neg_inf).amax(dim=0, keepdim=True)
        b_max_0 = b_max.squeeze(0)
        in_b = rem & (e_stack >= (b_max - eff_bw))
        if b_idx + 1 < eff_bands:
            rem = rem & (~in_b)
        diff = e_stack - b_max
        if eff_bw <= 100:
            pow2_b = ((diff.clamp(min=-eff_bw, max=0).to(torch.int32) + 127) << 23).view(torch.float32)
            m_b = torch.where(in_b, m_safe * pow2_b, zero_f)
            sub_idx = ((-diff) // 8).clamp(min=0, max=n_sub_s - 1).reshape(L, M_flat).long()
            s_sub = (
                torch.zeros((n_sub_s, M_flat), device=dev, dtype=torch.float32)
                .scatter_add_(0, sub_idx, m_b.reshape(L, M_flat))
                .reshape((n_sub_s,) + target_shape)
            )
            if b_idx == 0:
                sh = s_sub[0]
                sm = torch.zeros_like(sh)
                sl = torch.zeros_like(sh)
                for s_i in range(1, n_sub_s):
                    x_s = s_sub[s_i]
                    t1 = sh + x_s
                    bv1 = t1 - sh
                    av1 = t1 - bv1
                    e1 = (sh - av1) + (x_s - bv1)
                    sh = t1
                    t2 = sm + e1
                    bv2 = t2 - sm
                    av2 = t2 - bv2
                    e2 = (sm - av2) + (e1 - bv2)
                    sm = t2
                    sl = sl + e2
                s_ml = sm + sl
                bv_ml = s_ml - sm
                av_ml = s_ml - bv_ml
                e_ml = (sm - av_ml) + (sl - bv_ml)
                s_hm = sh + s_ml
                bv_hm = s_hm - sh
                av_hm = s_hm - bv_hm
                e_hm = (sh - av_hm) + (s_ml - bv_hm)
                sm_r = e_hm + e_ml
                bv_r = sm_r - e_hm
                av_r = sm_r - bv_r
                sl_r = (e_hm - av_r) + (e_ml - bv_r)

                hm_0, he_rel0, hok_0, _ = _elem_pow2_split_f32(s_hm)
                mm_0, me_rel0, mok_0, _ = _elem_pow2_split_f32(sm_r)
                lm_0, le_rel0, lok_0, _ = _elem_pow2_split_f32(sl_r)
                he_0 = b_max_0 + he_rel0
                me_0 = b_max_0 + me_rel0
                le_0 = b_max_0 + le_rel0
                hok_0 = hok_0 & has_b
                mok_0 = mok_0 & has_b
                lok_0 = lok_0 & has_b

                sw_ml = lok_0 & ((~mok_0) | (le_0 > me_0))
                mm_1 = torch.where(sw_ml, lm_0, mm_0)
                me_1 = torch.where(sw_ml, le_0, me_0)
                mok_1 = torch.where(sw_ml, lok_0, mok_0)
                lm_1 = torch.where(sw_ml, mm_0, lm_0)
                le_1 = torch.where(sw_ml, me_0, le_0)
                lok_1 = torch.where(sw_ml, mok_0, lok_0)

                sw_hm = mok_1 & ((~hok_0) | (me_1 > he_0))
                hm = torch.where(sw_hm, mm_1, hm_0)
                he = torch.where(sw_hm, me_1, he_0)
                hok = torch.where(sw_hm, mok_1, hok_0)
                mm_2 = torch.where(sw_hm, hm_0, mm_1)
                me_2 = torch.where(sw_hm, he_0, me_1)
                mok_2 = torch.where(sw_hm, hok_0, mok_1)

                sw_ml2 = lok_1 & ((~mok_2) | (le_1 > me_2))
                mm = torch.where(sw_ml2, lm_1, mm_2)
                me = torch.where(sw_ml2, le_1, me_2)
                mok = torch.where(sw_ml2, lok_1, mok_2)
                lm = torch.where(sw_ml2, mm_2, lm_1)
                le = torch.where(sw_ml2, me_2, le_1)
                lok = torch.where(sw_ml2, mok_2, lok_1)
            else:
                s_band = s_sub.sum(dim=0)
                bm, be_rel, bok, _ = _elem_pow2_split_f32(s_band)
                band_m = bm
                band_e = b_max_0 + be_rel
                band_ok = bok & has_b

                empty_hi = (~hok) & band_ok
                in_lo = hok & band_ok & (band_e < (he - 47))
                in_mid = hok & band_ok & (~in_lo) & (band_e < (he - 23))
                in_hi = hok & band_ok & (band_e >= (he - 23))
                base_m = torch.where(in_lo, lm, torch.where(in_mid, mm, hm))
                base_e = torch.where(in_lo, le, torch.where(in_mid, me, he))
                base_ok = torch.where(in_lo, lok, torch.where(in_mid, mok, hok))
                sum_m, sum_e, sum_ok = _add_pow2_pair_f32(base_m, base_e, base_ok, band_m, band_e, band_ok)

                hm_n = torch.where(empty_hi, band_m, torch.where(in_hi, sum_m, hm))
                he_n = torch.where(empty_hi, band_e, torch.where(in_hi, sum_e, he))
                hok_n = torch.where(empty_hi, band_ok, torch.where(in_hi, sum_ok, hok))
                mm_n = torch.where(in_mid, sum_m, mm)
                me_n = torch.where(in_mid, sum_e, me)
                mok_n = torch.where(in_mid, sum_ok, mok)
                lm_n = torch.where(in_lo, sum_m, lm)
                le_n = torch.where(in_lo, sum_e, le)
                lok_n = torch.where(in_lo, sum_ok, lok)

                sw_hm = (~hok_n) & mok_n
                hm = torch.where(sw_hm, mm_n, hm_n)
                he = torch.where(sw_hm, me_n, he_n)
                hok = torch.where(sw_hm, mok_n, hok_n)
                mm = torch.where(sw_hm, hm_n, mm_n)
                me = torch.where(sw_hm, he_n, me_n)
                mok = torch.where(sw_hm, hok_n, mok_n)
                lm = lm_n
                le = le_n
                lok = lok_n
        else:
            sub_ranges: List[Tuple[int, int]] = []
            hi_sub = 0
            while hi_sub >= -eff_bw:
                lo_sub = max(-eff_bw, hi_sub - 7)
                sub_ranges.append((lo_sub, hi_sub))
                hi_sub = lo_sub - 1
            for lo_s, hi_s in sub_ranges:
                in_sub = in_b & (diff >= lo_s) & (diff <= hi_s)
                shift = diff - hi_s
                s_sub_l = torch.where(
                    in_sub, _safe_ldexp_torch(m_safe, shift.clamp(min=lo_s - hi_s)), zero_f
                ).sum(dim=0)
                bm, be_rel, bok, _ = _elem_pow2_split_f32(s_sub_l)
                be_sub = b_max_0 + hi_s + be_rel
                bok_sub = bok & has_b
                hm, he, hok, mm, me, mok, lm, le, lok = _accum_pow2_hml_f32(
                    hm, he, hok, mm, me, mok, lm, le, lok, bm, be_sub, bok_sub
                )
    return hm, he, hok, mm, me, mok, lm, le, lok


@torch.no_grad()
def _reduce_pow2_stack_f32(
    m_stack: torch.Tensor,
    e_stack: torch.Tensor,
    ok_stack: torch.Tensor,
    n_bands: Optional[int] = None,
    band_width: int = 48,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduces stacked `[L, ...]` normalized `(m, e, ok)` terms along `dim=0` in `2^E` space (0 sort, 20x48b default)."""
    hm, he, hok, mm, me, mok, lm, le, lok = _reduce_pow2_stack_hml_f32(
        m_stack, e_stack, ok_stack, n_bands=n_bands, band_width=band_width
    )
    tm, te, tok = _add_pow2_pair_f32(mm, me, mok, lm, le, lok)
    return _add_pow2_pair_f32(hm, he, hok, tm, te, tok)


@torch.no_grad()
def _peel_ozaki_f32(
    t: torch.Tensor,
    exp_offset: Optional[torch.Tensor],
    ok_mask: Optional[torch.Tensor],
    n_bands: int,
    bw: int = 96,
    reduce_dim: int = 0,
    w: int = 7,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Splits `t * 2^exp_offset` into `eff_bands` coarse bands x `n_sl` Sterbenz-exact `w`-bit Ozaki signed slices."""
    m, e_rel, ok_nz, _ = _elem_pow2_split_f32(t)
    e = e_rel if exp_offset is None else (e_rel + exp_offset)
    ok = ok_nz if ok_mask is None else (ok_nz & ok_mask)
    rdim = reduce_dim if reduce_dim >= 0 else (t.ndim + reduce_dim)
    b_shape = list(t.shape)
    b_shape[rdim] = 1
    eff_bands = min(int(n_bands), t.shape[rdim])
    n_sl = max(1, (int(bw) + 24 + int(w)) // int(w))
    if eff_bands <= 0:
        return (
            torch.zeros((0, n_sl) + tuple(t.shape), device=t.device, dtype=torch.float32),
            torch.zeros((0,) + tuple(b_shape), device=t.device, dtype=torch.int32),
            torch.zeros((0,) + tuple(b_shape), device=t.device, dtype=torch.bool),
            n_sl,
        )
    neg_inf = torch.full(tuple(b_shape), -1000000, device=t.device, dtype=torch.int32)
    zero_f = torch.zeros((), device=t.device, dtype=torch.float32)
    rem_ok = ok
    sl_list: List[torch.Tensor] = []
    bmax_list: List[torch.Tensor] = []
    has_list: List[torch.Tensor] = []
    scale0 = float(2 ** (w - 1))
    scale_step = float(2 ** w)
    for _ in range(eff_bands):
        has_b = rem_ok.any(dim=rdim, keepdim=True)
        b_max = torch.where(rem_ok, e, neg_inf).amax(dim=rdim, keepdim=True)
        in_b = rem_ok & (e >= (b_max - int(bw)))
        rem_ok = rem_ok & (~in_b)
        diff = e - b_max
        if bw <= 100:
            pow2_rel = ((diff.clamp(min=-bw, max=0).to(torch.int32) + 127) << 23).view(torch.float32)
            rem_val = torch.where(in_b, m * pow2_rel, zero_f) * scale0
        else:
            rem_val = torch.where(in_b, _safe_ldexp_torch(m, diff.clamp(min=-bw)), zero_f) * scale0
        bmax_list.append(b_max)
        has_list.append(has_b)
        band_slices: List[torch.Tensor] = []
        for _s in range(n_sl):
            d_s = torch.round(rem_val)
            band_slices.append(d_s)
            rem_val = (rem_val - d_s) * scale_step
        sl_list.append(torch.stack(band_slices, dim=0))
    return torch.stack(sl_list, dim=0), torch.stack(bmax_list, dim=0), torch.stack(has_list, dim=0), n_sl


def _choose_multiband_bw_w(
    a_exp: Optional[torch.Tensor],
    b_exp: Optional[torch.Tensor],
    bw_arg: int,
    n_bands_a: int,
    n_bands_b: int,
) -> Tuple[int, int, int, int]:
    """Selects coarse band width `bw`, Ozaki slice width `w=7`, and effective band counts."""
    bw_in = int(bw_arg)
    if bw_in == 50 and int(n_bands_a) >= 2 and int(n_bands_b) >= 2:
        bw = 96
        ea = max(1, (277 + bw - 1) // bw) if a_exp is None else max(1, (int(n_bands_a) * 50 + bw - 1) // bw)
        eb = max(1, (277 + bw - 1) // bw) if b_exp is None else max(1, (int(n_bands_b) * 50 + bw - 1) // bw)
        return bw, 7, min(int(n_bands_a), ea), min(int(n_bands_b), eb)
    max_ca = max(1, (277 + max(1, bw_in) - 1) // max(1, bw_in)) if a_exp is None else int(n_bands_a)
    max_cb = max(1, (277 + max(1, bw_in) - 1) // max(1, bw_in)) if b_exp is None else int(n_bands_b)
    return bw_in, 7, min(int(n_bands_a), max_ca), min(int(n_bands_b), max_cb)


@torch.no_grad()
def _peel_and_sum_subbands_hml_f32(
    t: torch.Tensor,
    exp_offset: Optional[torch.Tensor],
    ok_mask: Optional[torch.Tensor],
    n_bands: int,
    band_width: int,
    rdim: int,
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
]:
    """Peels `eff_bands` coarse bands and sums `8`-bit sub-bands into 3-tier `(hi, mid, lo)` form."""
    m, e_rel, ok_nz, _ = _elem_pow2_split_f32(t)
    e = e_rel if exp_offset is None else (e_rel + exp_offset)
    ok = ok_nz if ok_mask is None else (ok_nz & ok_mask)
    bw = int(band_width)
    eff_bands = min(int(n_bands), t.shape[rdim])
    if exp_offset is None:
        eff_bands = min(eff_bands, max(1, (277 + max(1, bw) - 1) // max(1, bw)))
    out_shape = list(t.shape)
    out_shape.pop(rdim)
    osh = tuple(out_shape)
    if eff_bands <= 0 or t.numel() == 0:
        zf = torch.zeros(osh, device=t.device, dtype=torch.float32)
        zi = torch.zeros(osh, device=t.device, dtype=torch.int32)
        zb = torch.zeros(osh, device=t.device, dtype=torch.bool)
        return zf, zi, zb, zf, zi, zb, zf, zi, zb

    b_shape = list(t.shape)
    b_shape[rdim] = 1
    neg_inf = torch.full(tuple(b_shape), -1000000, device=t.device, dtype=torch.int32)
    zero_f = torch.zeros((), device=t.device, dtype=torch.float32)

    if t.shape[rdim] > 512 and bw <= 120:
        w_oz = 7
        sl, bmax, has_b, n_sl = _peel_ozaki_f32(t, exp_offset, ok_mask, eff_bands, bw=bw, reduce_dim=rdim, w=w_oz)
        s_sl = sl.sum(dim=rdim + 2)
        sm_sl, se_rel, sok_sl, _ = _elem_pow2_split_f32(s_sl)
        sl_shift = torch.arange(
            -(w_oz - 1), -(w_oz - 1) - w_oz * n_sl, -w_oz, device=t.device, dtype=torch.int32
        ).view(1, n_sl, *([1] * len(osh)))
        bmax_s = bmax.squeeze(rdim + 1).unsqueeze(1)
        has_s = has_b.squeeze(rdim + 1).unsqueeze(1)
        m_stk = sm_sl.reshape(sl.shape[0] * n_sl, *osh)
        e_stk = (bmax_s + se_rel + sl_shift).reshape(sl.shape[0] * n_sl, *osh)
        ok_stk = (sok_sl & has_s).reshape(sl.shape[0] * n_sl, *osh)
        red_nb = 8 if exp_offset is None else max(20, eff_bands)
        return _reduce_pow2_stack_hml_f32(m_stk, e_stk, ok_stk, n_bands=red_nb, band_width=48)

    rem = ok
    m_list: List[torch.Tensor] = []
    e_list: List[torch.Tensor] = []
    ok_list: List[torch.Tensor] = []
    if bw <= 120:
        n_sub_p = (bw // 8) + 1
        use_vec = (n_sub_p * t.numel()) <= 1_048_576
        sub_id_p = (
            torch.arange(n_sub_p, device=t.device, dtype=torch.int32).view(n_sub_p, *([1] * m.ndim))
            if use_vec
            else None
        )
        for _ in range(eff_bands):
            has_b = rem.any(dim=rdim, keepdim=True)
            b_max = torch.where(rem, e, neg_inf).amax(dim=rdim, keepdim=True)
            b_max_s = b_max.squeeze(rdim)
            has_b_s = has_b.squeeze(rdim)
            in_b = rem & (e >= (b_max - bw))
            rem = rem & (~in_b)
            diff = e - b_max
            pow2_b = ((diff.clamp(min=-bw, max=0).to(torch.int32) + 127) << 23).view(torch.float32)
            m_b = torch.where(in_b, m * pow2_b, zero_f)
            sub_idx = ((-diff) // 8).clamp(min=0, max=n_sub_p - 1)
            if use_vec:
                assert sub_id_p is not None
                in_sub = in_b.unsqueeze(0) & (sub_idx.unsqueeze(0) == sub_id_p)
                s_sub = torch.where(in_sub, m_b.unsqueeze(0), zero_f).sum(dim=rdim + 1)
                bm, be_rel, bok, _ = _elem_pow2_split_f32(s_sub)
                m_list.append(bm)
                e_list.append(b_max_s.unsqueeze(0) + be_rel)
                ok_list.append(bok & has_b_s.unsqueeze(0))
            else:
                for s_i in range(n_sub_p):
                    s_sub_i = torch.where(in_b & (sub_idx == s_i), m_b, zero_f).sum(dim=rdim)
                    bm, be_rel, bok, _ = _elem_pow2_split_f32(s_sub_i)
                    m_list.append(bm.unsqueeze(0))
                    e_list.append((b_max_s + be_rel).unsqueeze(0))
                    ok_list.append((bok & has_b_s).unsqueeze(0))
        red_nb = 8 if exp_offset is None else max(20, eff_bands)
        return _reduce_pow2_stack_hml_f32(
            torch.cat(m_list, dim=0),
            torch.cat(e_list, dim=0),
            torch.cat(ok_list, dim=0),
            n_bands=red_nb,
            band_width=48,
        )

    sub_ranges: List[Tuple[int, int]] = []
    hi_s = 0
    while hi_s >= -bw:
        lo_s = max(-bw, hi_s - 7)
        sub_ranges.append((lo_s, hi_s))
        hi_s = lo_s - 1

    for _ in range(eff_bands):
        has_b = rem.any(dim=rdim, keepdim=True)
        b_max = torch.where(rem, e, neg_inf).amax(dim=rdim, keepdim=True)
        b_max_s = b_max.squeeze(rdim)
        has_b_s = has_b.squeeze(rdim)
        in_b = rem & (e >= (b_max - bw))
        rem = rem & (~in_b)
        diff = e - b_max
        for lo_s, hi_s in sub_ranges:
            in_sub = in_b & (diff >= lo_s) & (diff <= hi_s)
            shift = diff - hi_s
            s_sub = torch.where(
                in_sub, _safe_ldexp_torch(m, shift.clamp(min=lo_s - hi_s)), zero_f
            ).sum(dim=rdim)
            bm, be_rel, bok, _ = _elem_pow2_split_f32(s_sub)
            m_list.append(bm)
            e_list.append(b_max_s + hi_s + be_rel)
            ok_list.append(bok & has_b_s)

    red_nb = 12 if exp_offset is None else None
    return _reduce_pow2_stack_hml_f32(
        torch.stack(m_list, dim=0),
        torch.stack(e_list, dim=0),
        torch.stack(ok_list, dim=0),
        n_bands=red_nb,
        band_width=48,
    )


@torch.no_grad()
def _sum_pow2_no_ftz_raw(
    t: torch.Tensor,
    dim: Union[int, Tuple[int, ...]],
    keepdim: bool = False,
    exp_offset: Optional[torch.Tensor] = None,
    ok_mask: Optional[torch.Tensor] = None,
    n_bands: int = 18,
    band_width: int = 50,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multi-band element-wise `2^E` reduction returning `(acc_m, acc_e, acc_ok)` without Metal FTZ."""
    if isinstance(dim, tuple):
        if len(dim) == 0:
            m0, e0, ok0, _ = _elem_pow2_split_f32(t)
            if exp_offset is not None:
                e0 = e0 + exp_offset
            if ok_mask is not None:
                ok0 = ok0 & ok_mask
            return torch.where(ok0, m0, torch.zeros_like(m0)), e0, ok0
        dims = tuple(sorted(d if d >= 0 else (t.ndim + d) for d in dim))
        other_dims = [i for i in range(t.ndim) if i not in dims]
        perm = other_dims + list(dims)
        t_p = t.permute(perm)
        other_shape = [t.shape[i] for i in other_dims]
        red_size = 1
        for d in dims:
            red_size *= t.shape[d]
        t_flat = t_p.reshape(*other_shape, red_size)
        e_flat = None
        if exp_offset is not None:
            e_flat = exp_offset.expand_as(t).permute(perm).reshape(*other_shape, red_size)
        ok_flat = None
        if ok_mask is not None:
            ok_flat = ok_mask.expand_as(t).permute(perm).reshape(*other_shape, red_size)
        acc_m, acc_e, acc_ok = _sum_pow2_no_ftz_raw(
            t_flat, dim=-1, keepdim=False, exp_offset=e_flat, ok_mask=ok_flat, n_bands=n_bands, band_width=band_width
        )
        if keepdim:
            out_shape = list(t.shape)
            for d in dims:
                out_shape[d] = 1
            return acc_m.reshape(tuple(out_shape)), acc_e.reshape(tuple(out_shape)), acc_ok.reshape(tuple(out_shape))
        return acc_m, acc_e, acc_ok

    rdim = dim if dim >= 0 else (t.ndim + dim)
    if t.shape[rdim] == 0 or t.numel() == 0:
        out_shape = list(t.shape)
        if keepdim:
            out_shape[rdim] = 1
        else:
            out_shape.pop(rdim)
        osh = tuple(out_shape)
        return (
            torch.zeros(osh, device=t.device, dtype=torch.float32),
            torch.zeros(osh, device=t.device, dtype=torch.int32),
            torch.zeros(osh, device=t.device, dtype=torch.bool),
        )
    if t.shape[rdim] == 1:
        m0, e0, ok0, _ = _elem_pow2_split_f32(t)
        if exp_offset is not None:
            e0 = e0 + exp_offset
        if ok_mask is not None:
            ok0 = ok0 & ok_mask
        m0 = torch.where(ok0, m0, torch.zeros_like(m0))
        if keepdim:
            return m0, e0, ok0
        return m0.squeeze(rdim), e0.squeeze(rdim), ok0.squeeze(rdim)

    bw = int(band_width)
    eff_bands = min(int(n_bands), t.shape[rdim])
    if exp_offset is None:
        eff_bands = min(eff_bands, max(1, (277 + max(1, bw) - 1) // max(1, bw)))
    max_band_elems = 262_144
    if eff_bands * t.numel() > max_band_elems:
        split_dim: Optional[int] = None
        if t.ndim >= 2:
            candidates = [d for d in range(t.ndim) if d != rdim and t.shape[d] > 1]
            if candidates:
                split_dim = max(candidates, key=lambda d: t.shape[d])
        red_len = t.shape[rdim]
        red_slice_elems = max(1, t.numel() // max(1, red_len))
        if split_dim is not None:
            split_len = t.shape[split_dim]
            split_slice_elems = max(1, t.numel() // max(1, split_len))
            if (eff_bands * split_slice_elems <= max_band_elems) or (red_len == 1) or (split_slice_elems <= red_slice_elems):
                chunk = max(1, max_band_elems // max(1, eff_bands * split_slice_elems))
                if split_len > chunk:
                    out_shape_nk = list(t.shape)
                    out_shape_nk.pop(rdim)
                    osh_nk = tuple(out_shape_nk)
                    out_split_dim = split_dim if split_dim < rdim else (split_dim - 1)
                    out_m = torch.empty(osh_nk, device=t.device, dtype=torch.float32)
                    out_e = torch.empty(osh_nk, device=t.device, dtype=torch.int32)
                    out_ok = torch.empty(osh_nk, device=t.device, dtype=torch.bool)
                    for s in range(0, split_len, chunk):
                        e = min(split_len, s + chunk)
                        t_c = t.narrow(split_dim, s, e - s)
                        eo_c = _slice_along_n(exp_offset, s, e, split_dim, split_len, t.ndim)
                        ok_c = _slice_along_n(ok_mask, s, e, split_dim, split_len, t.ndim)
                        cm, ce, cok = _sum_pow2_no_ftz_raw(
                            t_c,
                            dim=rdim,
                            keepdim=False,
                            exp_offset=eo_c,
                            ok_mask=ok_c,
                            n_bands=n_bands,
                            band_width=band_width,
                        )
                        out_m.narrow(out_split_dim, s, e - s).copy_(cm)
                        out_e.narrow(out_split_dim, s, e - s).copy_(ce)
                        out_ok.narrow(out_split_dim, s, e - s).copy_(cok)
                    if keepdim:
                        return out_m.unsqueeze(rdim), out_e.unsqueeze(rdim), out_ok.unsqueeze(rdim)
                    return out_m, out_e, out_ok

        if red_len > 1:
            chunk = max(1, max_band_elems // max(1, eff_bands * red_slice_elems))
            if red_len > chunk:
                out_shape_nk = list(t.shape)
                out_shape_nk.pop(rdim)
                osh_nk = tuple(out_shape_nk)
                hm = torch.zeros(osh_nk, device=t.device, dtype=torch.float32)
                he = torch.zeros(osh_nk, device=t.device, dtype=torch.int32)
                hok = torch.zeros(osh_nk, device=t.device, dtype=torch.bool)
                mm = torch.zeros(osh_nk, device=t.device, dtype=torch.float32)
                me = torch.zeros(osh_nk, device=t.device, dtype=torch.int32)
                mok = torch.zeros(osh_nk, device=t.device, dtype=torch.bool)
                lm = torch.zeros(osh_nk, device=t.device, dtype=torch.float32)
                le = torch.zeros(osh_nk, device=t.device, dtype=torch.int32)
                lok = torch.zeros(osh_nk, device=t.device, dtype=torch.bool)
                for s in range(0, red_len, chunk):
                    e = min(red_len, s + chunk)
                    t_c = t.narrow(rdim, s, e - s)
                    eo_c = _slice_along_n(exp_offset, s, e, rdim, red_len, t.ndim)
                    ok_c = _slice_along_n(ok_mask, s, e, rdim, red_len, t.ndim)
                    if eff_bands * t_c.numel() <= max_band_elems:
                        chm, che, chok, cmm, cme, cmok, clm, cle, clok = _peel_and_sum_subbands_hml_f32(
                            t_c, eo_c, ok_c, n_bands, band_width, rdim
                        )
                        hm, he, hok, mm, me, mok, lm, le, lok = _accum_pow2_hml_f32(
                            hm, he, hok, mm, me, mok, lm, le, lok, chm, che, chok
                        )
                        hm, he, hok, mm, me, mok, lm, le, lok = _accum_pow2_hml_f32(
                            hm, he, hok, mm, me, mok, lm, le, lok, cmm, cme, cmok
                        )
                        hm, he, hok, mm, me, mok, lm, le, lok = _accum_pow2_hml_f32(
                            hm, he, hok, mm, me, mok, lm, le, lok, clm, cle, clok
                        )
                    else:
                        cm, ce, cok = _sum_pow2_no_ftz_raw(
                            t_c,
                            dim=rdim,
                            keepdim=False,
                            exp_offset=eo_c,
                            ok_mask=ok_c,
                            n_bands=n_bands,
                            band_width=band_width,
                        )
                        hm, he, hok, mm, me, mok, lm, le, lok = _accum_pow2_hml_f32(
                            hm, he, hok, mm, me, mok, lm, le, lok, cm, ce, cok
                        )
                tm, te, tok = _add_pow2_pair_f32(mm, me, mok, lm, le, lok)
                acc_m, acc_e, acc_ok = _add_pow2_pair_f32(hm, he, hok, tm, te, tok)
                if keepdim:
                    return acc_m.unsqueeze(rdim), acc_e.unsqueeze(rdim), acc_ok.unsqueeze(rdim)
                return acc_m, acc_e, acc_ok

    hm, he, hok, mm, me, mok, lm, le, lok = _peel_and_sum_subbands_hml_f32(
        t, exp_offset, ok_mask, n_bands, band_width, rdim
    )
    tm, te, tok = _add_pow2_pair_f32(mm, me, mok, lm, le, lok)
    acc_m, acc_e, acc_ok = _add_pow2_pair_f32(hm, he, hok, tm, te, tok)
    if keepdim:
        return acc_m.unsqueeze(rdim), acc_e.unsqueeze(rdim), acc_ok.unsqueeze(rdim)
    return acc_m, acc_e, acc_ok


@torch.no_grad()
def _sum_pow2_no_ftz(
    t: torch.Tensor,
    dim: Union[int, Tuple[int, ...]],
    keepdim: bool = False,
    exp_offset: Optional[torch.Tensor] = None,
    ok_mask: Optional[torch.Tensor] = None,
    n_bands: int = 18,
    band_width: int = 50,
) -> torch.Tensor:
    """Materializes `_sum_pow2_no_ftz_raw` into `float32` via `_ldexp_no_ftz_mps`."""
    acc_m, acc_e, acc_ok = _sum_pow2_no_ftz_raw(
        t, dim=dim, keepdim=keepdim, exp_offset=exp_offset, ok_mask=ok_mask, n_bands=n_bands, band_width=band_width
    )
    return torch.where(acc_ok, _ldexp_no_ftz_mps(acc_m, acc_e), torch.zeros_like(acc_m))


def _combine_pow2_terms_no_ftz(
    terms: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    zero_ref: torch.Tensor,
) -> torch.Tensor:
    """Combines `(mantissa_sc, exp_i32, ok_mask)` terms into float32 without Metal FTZ or `(+Inf)+(-Inf)=NaN`."""
    if not terms or zero_ref.numel() == 0:
        return torch.zeros_like(zero_ref)
    target_shape = zero_ref.shape
    m_list: List[torch.Tensor] = []
    e_list: List[torch.Tensor] = []
    ok_list: List[torch.Tensor] = []
    nf_list: List[torch.Tensor] = []
    nf_val_list: List[torch.Tensor] = []
    for sc_t, exp_t, ok_t in terms:
        sc_b = sc_t if sc_t.shape == target_shape else sc_t.expand(target_shape)
        exp_b = exp_t if exp_t.shape == target_shape else exp_t.expand(target_shape)
        ok_b = ok_t if ok_t.shape == target_shape else ok_t.expand(target_shape)
        mt, et_rel, okt_nz, nft = _elem_pow2_split_f32(sc_b)
        m_list.append(mt)
        e_list.append(et_rel + exp_b)
        ok_list.append(ok_b & okt_nz)
        nf_eff = ok_b & nft
        nf_list.append(nf_eff)
        nf_val_list.append(torch.where(nf_eff, sc_b, torch.zeros_like(sc_b)))

    m_all = torch.stack(m_list, dim=0)
    e_all = torch.stack(e_list, dim=0)
    ok_all = torch.stack(ok_list, dim=0)
    any_nf = torch.stack(nf_list, dim=0).any(dim=0)
    nf_sum = torch.stack(nf_val_list, dim=0).sum(dim=0)

    acc_m, acc_e, acc_ok = _reduce_pow2_stack_f32(
        m_all, e_all, ok_all, n_bands=None, band_width=48
    )
    out = torch.where(acc_ok, _ldexp_no_ftz_mps(acc_m, acc_e), torch.zeros_like(acc_m))
    return torch.where(any_nf, nf_sum, out)


@torch.no_grad()
def _matmul_t_multiband_n(
    a_sc: torch.Tensor,
    a_exp: Optional[torch.Tensor],
    a_ok: Optional[torch.Tensor],
    b_sc: torch.Tensor,
    post_exp: Optional[Union[int, torch.Tensor]] = None,
    scale_post: Optional[Union[float, torch.Tensor]] = 1.0,
    b_exp: Optional[torch.Tensor] = None,
    b_ok: Optional[torch.Tensor] = None,
    n_bands_a: int = 12,
    n_bands_b: int = 6,
    band_width: int = 50,
    return_raw: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Computes `(a_sc * 2^a_exp)^T @ (b_sc * 2^b_exp) * 2^post_exp * scale_post` across `N` (`dim=0`) FTZ-free."""
    N, R = a_sc.shape
    S = b_sc.shape[1]
    if N == 0 or R == 0 or S == 0:
        if return_raw:
            return (
                torch.zeros((R, S), device=a_sc.device, dtype=torch.float32),
                torch.zeros((R, S), device=a_sc.device, dtype=torch.int32),
                torch.zeros((R, S), device=a_sc.device, dtype=torch.bool),
            )
        return torch.zeros((R, S), device=a_sc.device, dtype=torch.float32)

    a_e = a_exp.unsqueeze(-1) if (a_exp is not None and a_exp.ndim == 1) else a_exp
    a_m = a_ok.unsqueeze(-1) if (a_ok is not None and a_ok.ndim == 1) else a_ok
    b_e = b_exp.unsqueeze(-1) if (b_exp is not None and b_exp.ndim == 1) else b_exp
    b_m = b_ok.unsqueeze(-1) if (b_ok is not None and b_ok.ndim == 1) else b_ok

    bw, w, max_ca, max_cb = _choose_multiband_bw_w(a_e, b_e, band_width, n_bands_a, n_bands_b)
    n_sl = max(1, (bw + 24 + w) // w)
    n_diag = 2 * n_sl - 1
    if n_diag * R * S > 1_572_864 and S > 1:
        S_chunk = max(1, 1_572_864 // max(1, n_diag * R))
        if S > S_chunk:
            if return_raw:
                out_m = torch.empty((R, S), device=a_sc.device, dtype=torch.float32)
                out_e = torch.empty((R, S), device=a_sc.device, dtype=torch.int32)
                out_ok = torch.empty((R, S), device=a_sc.device, dtype=torch.bool)
                for s0 in range(0, S, S_chunk):
                    s1 = min(S, s0 + S_chunk)
                    cm, ce, cok = _matmul_t_multiband_n(
                        a_sc,
                        a_exp,
                        a_ok,
                        b_sc.narrow(1, s0, s1 - s0),
                        post_exp=_slice_along_n(post_exp, s0, s1, 1, S, 2),
                        scale_post=_slice_along_n(scale_post, s0, s1, 1, S, 2),
                        b_exp=_slice_along_n(b_e, s0, s1, 1, S, 2),
                        b_ok=_slice_along_n(b_m, s0, s1, 1, S, 2),
                        n_bands_a=n_bands_a,
                        n_bands_b=n_bands_b,
                        band_width=band_width,
                        return_raw=True,
                    )
                    out_m.narrow(1, s0, s1 - s0).copy_(cm)
                    out_e.narrow(1, s0, s1 - s0).copy_(ce)
                    out_ok.narrow(1, s0, s1 - s0).copy_(cok)
                return out_m, out_e, out_ok
            out_f = torch.empty((R, S), device=a_sc.device, dtype=torch.float32)
            for s0 in range(0, S, S_chunk):
                s1 = min(S, s0 + S_chunk)
                cf = _matmul_t_multiband_n(
                    a_sc,
                    a_exp,
                    a_ok,
                    b_sc.narrow(1, s0, s1 - s0),
                    post_exp=_slice_along_n(post_exp, s0, s1, 1, S, 2),
                    scale_post=_slice_along_n(scale_post, s0, s1, 1, S, 2),
                    b_exp=_slice_along_n(b_e, s0, s1, 1, S, 2),
                    b_ok=_slice_along_n(b_m, s0, s1, 1, S, 2),
                    n_bands_a=n_bands_a,
                    n_bands_b=n_bands_b,
                    band_width=band_width,
                    return_raw=False,
                )
                out_f.narrow(1, s0, s1 - s0).copy_(cf)
            return out_f

    sa_est = min(int(n_bands_a), N, max_ca) * n_sl
    sb_est = min(int(n_bands_b), N, max_cb) * n_sl
    N_chunk = min(N, 128, max(1, 1_048_576 // max(1, sa_est * R + sb_est * S)))
    if N * max(R, S) > 32768:
        N_chunk = min(N_chunk, max(1, 32768 // max(1, max(R, S))))

    apply_scale = scale_post is not None and (isinstance(scale_post, torch.Tensor) or float(scale_post) != 1.0)
    is_unshifted = a_e is None and b_e is None and not isinstance(post_exp, torch.Tensor)
    red_bw = 96
    d0_shift = -2 * (w - 1)
    tile_min_nb = max(3, (2 * (n_sl - 1) * w + 24 + 95) // 96)

    def _run_chunk(
        ac: torch.Tensor,
        aec: Optional[torch.Tensor],
        amc: Optional[torch.Tensor],
        bc: torch.Tensor,
        bec: Optional[torch.Tensor],
        bmc: Optional[torch.Tensor],
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        cn = ac.shape[0]
        eff_a = min(int(n_bands_a), cn, max_ca)
        eff_b = min(int(n_bands_b), cn, max_cb)
        red_nb = 6 if is_unshifted else max(10, ((eff_a + eff_b) * bw + 95) // 96)
        a_sl, a_bmax, a_has, _ = _peel_ozaki_f32(ac, aec, amc, eff_a, bw, reduce_dim=0, w=w)
        b_sl, b_bmax, b_has, _ = _peel_ozaki_f32(bc, bec, bmc, eff_b, bw, reduce_dim=0, w=w)
        ca_cnt = a_sl.shape[0]
        cb_cnt = b_sl.shape[0]
        a_c_bmax = a_bmax.reshape(ca_cnt, 1, 1, R, 1)
        b_c_bmax = b_bmax.reshape(1, cb_cnt, 1, 1, S)
        a_c_has = a_has.reshape(ca_cnt, 1, 1, R, 1)
        b_c_has = b_has.reshape(1, cb_cnt, 1, 1, S)
        diag_shift = torch.arange(
            d0_shift, d0_shift - w * n_diag, -w, device=ac.device, dtype=torch.int32
        ).reshape(1, 1, n_diag, 1, 1)

        elem_out = R * S
        max_stack_elems = 524_288
        step_cb = max(1, min(cb_cnt, max_stack_elems // max(1, n_diag * elem_out)))
        step_ca = max(1, min(ca_cnt, max_stack_elems // max(1, step_cb * n_diag * elem_out)))

        def _build_tile(
            i0_c: int, i1_c: int, j0_c: int, j1_c: int, B_flat: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            kca = i1_c - i0_c
            kcb = j1_c - j0_c
            if (kca * kcb * n_sl * n_sl * elem_out) <= 524_288:
                A_c = a_sl[i0_c:i1_c].permute(2, 0, 1, 3).reshape(cn, kca * n_sl * R)
                P = torch.matmul(A_c.t(), B_flat).reshape(kca, n_sl, R, kcb, n_sl, S).permute(0, 3, 1, 4, 2, 5)
                if n_sl == 1:
                    P_diag = P.squeeze(3)
                else:
                    P_pad = torch.zeros((kca, kcb, n_sl, 2 * n_sl, R, S), device=ac.device, dtype=torch.float32)
                    P_pad[:, :, :, :n_sl].copy_(P)
                    P_diag = (
                        P_pad.reshape(kca, kcb, 2 * n_sl * n_sl, R, S)
                        .narrow(2, 0, n_sl * n_diag)
                        .reshape(kca, kcb, n_sl, n_diag, R, S)
                        .sum(dim=2)
                    )
            else:
                P_diag = torch.zeros((kca, kcb, n_diag, R, S), device=ac.device, dtype=torch.float32)
                for p in range(n_sl):
                    A_p = a_sl[i0_c:i1_c, p].permute(1, 0, 2).reshape(cn, kca * R)
                    P_p = torch.matmul(A_p.t(), B_flat).reshape(kca, R, kcb, n_sl, S).permute(0, 2, 3, 1, 4)
                    P_diag[:, :, p : p + n_sl].add_(P_p)
            if apply_scale:
                P_diag = P_diag * scale_post
            pm, pe_rel, pok_nz, _ = _elem_pow2_split_f32(P_diag)
            pe = pe_rel + a_c_bmax[i0_c:i1_c] + b_c_bmax[:, j0_c:j1_c] + diag_shift
            if post_exp is not None:
                pe = pe + post_exp
            pok = pok_nz & a_c_has[i0_c:i1_c] & b_c_has[:, j0_c:j1_c]
            return (
                pm.reshape(kca * kcb * n_diag, R, S),
                pe.reshape(kca * kcb * n_diag, R, S),
                pok.reshape(kca * kcb * n_diag, R, S),
            )

        single_tile = step_ca >= ca_cnt and step_cb >= cb_cnt
        hm_c = torch.zeros((R, S), device=ac.device, dtype=torch.float32)
        he_c = torch.zeros((R, S), device=ac.device, dtype=torch.int32)
        hok_c = torch.zeros((R, S), device=ac.device, dtype=torch.bool)
        mm_c = torch.zeros((R, S), device=ac.device, dtype=torch.float32)
        me_c = torch.zeros((R, S), device=ac.device, dtype=torch.int32)
        mok_c = torch.zeros((R, S), device=ac.device, dtype=torch.bool)
        lm_c = torch.zeros((R, S), device=ac.device, dtype=torch.float32)
        le_c = torch.zeros((R, S), device=ac.device, dtype=torch.int32)
        lok_c = torch.zeros((R, S), device=ac.device, dtype=torch.bool)
        for j0_c in range(0, cb_cnt, step_cb):
            j1_c = min(cb_cnt, j0_c + step_cb)
            kcb = j1_c - j0_c
            B_flat = b_sl[j0_c:j1_c].permute(2, 0, 1, 3).reshape(cn, kcb * n_sl * S)
            for i0_c in range(0, ca_cnt, step_ca):
                i1_c = min(ca_cnt, i0_c + step_ca)
                kca = i1_c - i0_c
                pm_s, pe_s, pok_s = _build_tile(i0_c, i1_c, j0_c, j1_c, B_flat)
                tile_nb = min(red_nb, tile_min_nb) if (kca == 1 and kcb == 1) else red_nb
                bhm, bhe, bhok, bmm, bme, bmok, blm, ble, blok = _reduce_pow2_stack_hml_f32(
                    pm_s, pe_s, pok_s, n_bands=tile_nb, band_width=red_bw
                )
                if single_tile:
                    return bhm, bhe, bhok, bmm, bme, bmok, blm, ble, blok
                hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c = _accum_pow2_hml_f32(
                    hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c, bhm, bhe, bhok
                )
                hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c = _accum_pow2_hml_f32(
                    hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c, bmm, bme, bmok
                )
                hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c = _accum_pow2_hml_f32(
                    hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c, blm, ble, blok
                )
        return hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c

    if N <= N_chunk:
        hm, he, hok, mm, me, mok, lm, le, lok = _run_chunk(a_sc, a_e, a_m, b_sc, b_e, b_m)
        tm, te, tok = _add_pow2_pair_f32(mm, me, mok, lm, le, lok)
        acc_m, acc_e, acc_ok = _add_pow2_pair_f32(hm, he, hok, tm, te, tok)
    else:
        hm = torch.zeros((R, S), device=a_sc.device, dtype=torch.float32)
        he = torch.zeros((R, S), device=a_sc.device, dtype=torch.int32)
        hok = torch.zeros((R, S), device=a_sc.device, dtype=torch.bool)
        mm = torch.zeros((R, S), device=a_sc.device, dtype=torch.float32)
        me = torch.zeros((R, S), device=a_sc.device, dtype=torch.int32)
        mok = torch.zeros((R, S), device=a_sc.device, dtype=torch.bool)
        lm = torch.zeros((R, S), device=a_sc.device, dtype=torch.float32)
        le = torch.zeros((R, S), device=a_sc.device, dtype=torch.int32)
        lok = torch.zeros((R, S), device=a_sc.device, dtype=torch.bool)
        for s in range(0, N, N_chunk):
            e = min(N, s + N_chunk)
            chm, che, chok, cmm, cme, cmok, clm, cle, clok = _run_chunk(
                a_sc.narrow(0, s, e - s),
                _slice_along_n(a_e, s, e, 0, N, 2),
                _slice_along_n(a_m, s, e, 0, N, 2),
                b_sc.narrow(0, s, e - s),
                _slice_along_n(b_e, s, e, 0, N, 2),
                _slice_along_n(b_m, s, e, 0, N, 2),
            )
            hm, he, hok, mm, me, mok, lm, le, lok = _accum_pow2_hml_f32(
                hm, he, hok, mm, me, mok, lm, le, lok, chm, che, chok
            )
            hm, he, hok, mm, me, mok, lm, le, lok = _accum_pow2_hml_f32(
                hm, he, hok, mm, me, mok, lm, le, lok, cmm, cme, cmok
            )
            hm, he, hok, mm, me, mok, lm, le, lok = _accum_pow2_hml_f32(
                hm, he, hok, mm, me, mok, lm, le, lok, clm, cle, clok
            )
        tm, te, tok = _add_pow2_pair_f32(mm, me, mok, lm, le, lok)
        acc_m, acc_e, acc_ok = _add_pow2_pair_f32(hm, he, hok, tm, te, tok)

    if return_raw:
        return acc_m, acc_e, acc_ok
    return torch.where(acc_ok, _ldexp_no_ftz_mps(acc_m, acc_e), torch.zeros_like(acc_m))


@torch.no_grad()
def _bmm_t_multiband_n(
    a_sc: torch.Tensor,
    a_exp: Optional[torch.Tensor],
    a_ok: Optional[torch.Tensor],
    b_sc: torch.Tensor,
    post_exp: Optional[Union[int, torch.Tensor]] = None,
    scale_post: Optional[Union[float, torch.Tensor]] = 1.0,
    b_exp: Optional[torch.Tensor] = None,
    b_ok: Optional[torch.Tensor] = None,
    n_bands_a: int = 6,
    n_bands_b: int = 12,
    band_width: int = 50,
    return_raw: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Batched `[E, N, R]^T @ [E, N, S]` across `N` (`dim=1`) via multi-band peeling, Zero-FTZ & Zero-Inf."""
    E, N, R = a_sc.shape
    S = b_sc.shape[2]
    if E == 0 or N == 0 or R == 0 or S == 0:
        if return_raw:
            return (
                torch.zeros((E, R, S), device=a_sc.device, dtype=torch.float32),
                torch.zeros((E, R, S), device=a_sc.device, dtype=torch.int32),
                torch.zeros((E, R, S), device=a_sc.device, dtype=torch.bool),
            )
        return torch.zeros((E, R, S), device=a_sc.device, dtype=torch.float32)

    bw, w, max_ca, max_cb = _choose_multiband_bw_w(a_exp, b_exp, band_width, n_bands_a, n_bands_b)
    n_sl = max(1, (bw + 24 + w) // w)
    n_diag = 2 * n_sl - 1
    sa_est = min(int(n_bands_a), N, max_ca) * n_sl
    sb_est = min(int(n_bands_b), N, max_cb) * n_sl
    if E > 1:
        e_chunk = max(
            1,
            min(
                E,
                1_048_576 // max(1, n_diag * R * S),
                32_768 // max(1, sa_est * R + sb_est * S),
            ),
        )
        if E > e_chunk:
            if return_raw:
                out_m = torch.empty((E, R, S), device=a_sc.device, dtype=torch.float32)
                out_e = torch.empty((E, R, S), device=a_sc.device, dtype=torch.int32)
                out_ok = torch.empty((E, R, S), device=a_sc.device, dtype=torch.bool)
                for es in range(0, E, e_chunk):
                    ee = min(E, es + e_chunk)
                    cm, ce, cok = _bmm_t_multiband_n(
                        a_sc.narrow(0, es, ee - es),
                        _slice_along_n(a_exp, es, ee, 0, E, 3),
                        _slice_along_n(a_ok, es, ee, 0, E, 3),
                        b_sc.narrow(0, es, ee - es),
                        post_exp=_slice_along_n(post_exp, es, ee, 0, E, 3),
                        scale_post=_slice_along_n(scale_post, es, ee, 0, E, 3),
                        b_exp=_slice_along_n(b_exp, es, ee, 0, E, 3),
                        b_ok=_slice_along_n(b_ok, es, ee, 0, E, 3),
                        n_bands_a=n_bands_a,
                        n_bands_b=n_bands_b,
                        band_width=band_width,
                        return_raw=True,
                    )
                    out_m.narrow(0, es, ee - es).copy_(cm)
                    out_e.narrow(0, es, ee - es).copy_(ce)
                    out_ok.narrow(0, es, ee - es).copy_(cok)
                return out_m, out_e, out_ok
            out_f = torch.empty((E, R, S), device=a_sc.device, dtype=torch.float32)
            for es in range(0, E, e_chunk):
                ee = min(E, es + e_chunk)
                cf = _bmm_t_multiband_n(
                    a_sc.narrow(0, es, ee - es),
                    _slice_along_n(a_exp, es, ee, 0, E, 3),
                    _slice_along_n(a_ok, es, ee, 0, E, 3),
                    b_sc.narrow(0, es, ee - es),
                    post_exp=_slice_along_n(post_exp, es, ee, 0, E, 3),
                    scale_post=_slice_along_n(scale_post, es, ee, 0, E, 3),
                    b_exp=_slice_along_n(b_exp, es, ee, 0, E, 3),
                    b_ok=_slice_along_n(b_ok, es, ee, 0, E, 3),
                    n_bands_a=n_bands_a,
                    n_bands_b=n_bands_b,
                    band_width=band_width,
                    return_raw=False,
                )
                out_f.narrow(0, es, ee - es).copy_(cf)
            return out_f

    N_chunk = min(N, 128, max(1, 1_048_576 // max(1, E * (sa_est * R + sb_est * S))))
    if E * N * max(R, S) > 32768:
        N_chunk = min(N_chunk, max(1, 32768 // max(1, E * max(R, S))))

    apply_scale = scale_post is not None and (isinstance(scale_post, torch.Tensor) or float(scale_post) != 1.0)
    is_unshifted = a_exp is None and b_exp is None and not isinstance(post_exp, torch.Tensor)
    red_bw = 96
    d0_shift = -2 * (w - 1)
    tile_min_nb = max(3, (2 * (n_sl - 1) * w + 24 + 95) // 96)

    def _run_chunk(
        ac: torch.Tensor,
        aec: Optional[torch.Tensor],
        amc: Optional[torch.Tensor],
        bc: torch.Tensor,
        bec: Optional[torch.Tensor],
        bmc: Optional[torch.Tensor],
        pe_c: Optional[Union[int, torch.Tensor]],
        sc_c: Optional[Union[float, torch.Tensor]],
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        cn = ac.shape[1]
        eff_a = min(int(n_bands_a), cn, max_ca)
        eff_b = min(int(n_bands_b), cn, max_cb)
        red_nb = 6 if is_unshifted else max(10, ((eff_a + eff_b) * bw + 95) // 96)
        a_sl, a_bmax, a_has, _ = _peel_ozaki_f32(ac, aec, amc, eff_a, bw, reduce_dim=1, w=w)
        b_sl, b_bmax, b_has, _ = _peel_ozaki_f32(bc, bec, bmc, eff_b, bw, reduce_dim=1, w=w)
        ca_cnt = a_sl.shape[0]
        cb_cnt = b_sl.shape[0]
        a_c_bmax = a_bmax.reshape(ca_cnt, 1, 1, E, R, 1)
        b_c_bmax = b_bmax.reshape(1, cb_cnt, 1, E, 1, S)
        a_c_has = a_has.reshape(ca_cnt, 1, 1, E, R, 1)
        b_c_has = b_has.reshape(1, cb_cnt, 1, E, 1, S)
        diag_shift = torch.arange(
            d0_shift, d0_shift - w * n_diag, -w, device=ac.device, dtype=torch.int32
        ).reshape(1, 1, n_diag, 1, 1, 1)

        elem_out = E * R * S
        max_stack_elems = 524_288
        step_cb = max(1, min(cb_cnt, max_stack_elems // max(1, n_diag * elem_out)))
        step_ca = max(1, min(ca_cnt, max_stack_elems // max(1, step_cb * n_diag * elem_out)))

        def _build_tile(
            i0_c: int, i1_c: int, j0_c: int, j1_c: int, B_flat: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            kca = i1_c - i0_c
            kcb = j1_c - j0_c
            if (kca * kcb * n_sl * n_sl * elem_out) <= 524_288:
                A_c = a_sl[i0_c:i1_c].permute(2, 3, 0, 1, 4).reshape(E, cn, kca * n_sl * R)
                P = torch.bmm(A_c.transpose(1, 2), B_flat).reshape(E, kca, n_sl, R, kcb, n_sl, S).permute(
                    1, 4, 2, 5, 0, 3, 6
                )
                if n_sl == 1:
                    P_diag = P.squeeze(3)
                else:
                    P_pad = torch.zeros((kca, kcb, n_sl, 2 * n_sl, E, R, S), device=ac.device, dtype=torch.float32)
                    P_pad[:, :, :, :n_sl].copy_(P)
                    P_diag = (
                        P_pad.reshape(kca, kcb, 2 * n_sl * n_sl, E, R, S)
                        .narrow(2, 0, n_sl * n_diag)
                        .reshape(kca, kcb, n_sl, n_diag, E, R, S)
                        .sum(dim=2)
                    )
            else:
                P_diag = torch.zeros((kca, kcb, n_diag, E, R, S), device=ac.device, dtype=torch.float32)
                for p in range(n_sl):
                    A_p = a_sl[i0_c:i1_c, p].permute(1, 2, 0, 3).reshape(E, cn, kca * R)
                    P_p = torch.bmm(A_p.transpose(1, 2), B_flat).reshape(E, kca, R, kcb, n_sl, S).permute(
                        1, 3, 4, 0, 2, 5
                    )
                    P_diag[:, :, p : p + n_sl].add_(P_p)
            if apply_scale:
                P_diag = P_diag * sc_c
            pm, pe_rel, pok_nz, _ = _elem_pow2_split_f32(P_diag)
            pe = pe_rel + a_c_bmax[i0_c:i1_c] + b_c_bmax[:, j0_c:j1_c] + diag_shift
            if pe_c is not None:
                pe = pe + pe_c
            pok = pok_nz & a_c_has[i0_c:i1_c] & b_c_has[:, j0_c:j1_c]
            return (
                pm.reshape(kca * kcb * n_diag, E, R, S),
                pe.reshape(kca * kcb * n_diag, E, R, S),
                pok.reshape(kca * kcb * n_diag, E, R, S),
            )

        single_tile = step_ca >= ca_cnt and step_cb >= cb_cnt
        hm_c = torch.zeros((E, R, S), device=ac.device, dtype=torch.float32)
        he_c = torch.zeros((E, R, S), device=ac.device, dtype=torch.int32)
        hok_c = torch.zeros((E, R, S), device=ac.device, dtype=torch.bool)
        mm_c = torch.zeros((E, R, S), device=ac.device, dtype=torch.float32)
        me_c = torch.zeros((E, R, S), device=ac.device, dtype=torch.int32)
        mok_c = torch.zeros((E, R, S), device=ac.device, dtype=torch.bool)
        lm_c = torch.zeros((E, R, S), device=ac.device, dtype=torch.float32)
        le_c = torch.zeros((E, R, S), device=ac.device, dtype=torch.int32)
        lok_c = torch.zeros((E, R, S), device=ac.device, dtype=torch.bool)
        for j0_c in range(0, cb_cnt, step_cb):
            j1_c = min(cb_cnt, j0_c + step_cb)
            kcb = j1_c - j0_c
            B_flat = b_sl[j0_c:j1_c].permute(2, 3, 0, 1, 4).reshape(E, cn, kcb * n_sl * S)
            for i0_c in range(0, ca_cnt, step_ca):
                i1_c = min(ca_cnt, i0_c + step_ca)
                kca = i1_c - i0_c
                pm_s, pe_s, pok_s = _build_tile(i0_c, i1_c, j0_c, j1_c, B_flat)
                tile_nb = min(red_nb, tile_min_nb) if (kca == 1 and kcb == 1) else red_nb
                bhm, bhe, bhok, bmm, bme, bmok, blm, ble, blok = _reduce_pow2_stack_hml_f32(
                    pm_s, pe_s, pok_s, n_bands=tile_nb, band_width=red_bw
                )
                if single_tile:
                    return bhm, bhe, bhok, bmm, bme, bmok, blm, ble, blok
                hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c = _accum_pow2_hml_f32(
                    hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c, bhm, bhe, bhok
                )
                hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c = _accum_pow2_hml_f32(
                    hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c, bmm, bme, bmok
                )
                hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c = _accum_pow2_hml_f32(
                    hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c, blm, ble, blok
                )
        return hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c

    if N <= N_chunk:
        hm, he, hok, mm, me, mok, lm, le, lok = _run_chunk(
            a_sc, a_exp, a_ok, b_sc, b_exp, b_ok, post_exp, scale_post
        )
        tm, te, tok = _add_pow2_pair_f32(mm, me, mok, lm, le, lok)
        acc_m, acc_e, acc_ok = _add_pow2_pair_f32(hm, he, hok, tm, te, tok)
    else:
        hm = torch.zeros((E, R, S), device=a_sc.device, dtype=torch.float32)
        he = torch.zeros((E, R, S), device=a_sc.device, dtype=torch.int32)
        hok = torch.zeros((E, R, S), device=a_sc.device, dtype=torch.bool)
        mm = torch.zeros((E, R, S), device=a_sc.device, dtype=torch.float32)
        me = torch.zeros((E, R, S), device=a_sc.device, dtype=torch.int32)
        mok = torch.zeros((E, R, S), device=a_sc.device, dtype=torch.bool)
        lm = torch.zeros((E, R, S), device=a_sc.device, dtype=torch.float32)
        le = torch.zeros((E, R, S), device=a_sc.device, dtype=torch.int32)
        lok = torch.zeros((E, R, S), device=a_sc.device, dtype=torch.bool)
        for s in range(0, N, N_chunk):
            e = min(N, s + N_chunk)
            chm, che, chok, cmm, cme, cmok, clm, cle, clok = _run_chunk(
                a_sc.narrow(1, s, e - s),
                _slice_along_n(a_exp, s, e, 1, N, 3),
                _slice_along_n(a_ok, s, e, 1, N, 3),
                b_sc.narrow(1, s, e - s),
                _slice_along_n(b_exp, s, e, 1, N, 3),
                _slice_along_n(b_ok, s, e, 1, N, 3),
                post_exp,
                scale_post,
            )
            hm, he, hok, mm, me, mok, lm, le, lok = _accum_pow2_hml_f32(
                hm, he, hok, mm, me, mok, lm, le, lok, chm, che, chok
            )
            hm, he, hok, mm, me, mok, lm, le, lok = _accum_pow2_hml_f32(
                hm, he, hok, mm, me, mok, lm, le, lok, cmm, cme, cmok
            )
            hm, he, hok, mm, me, mok, lm, le, lok = _accum_pow2_hml_f32(
                hm, he, hok, mm, me, mok, lm, le, lok, clm, cle, clok
            )
        tm, te, tok = _add_pow2_pair_f32(mm, me, mok, lm, le, lok)
        acc_m, acc_e, acc_ok = _add_pow2_pair_f32(hm, he, hok, tm, te, tok)

    if return_raw:
        return acc_m, acc_e, acc_ok
    return torch.where(acc_ok, _ldexp_no_ftz_mps(acc_m, acc_e), torch.zeros_like(acc_m))


@torch.no_grad()
def _matmul_k_multiband(
    a_sc: torch.Tensor,
    a_exp: Optional[torch.Tensor],
    a_ok: Optional[torch.Tensor],
    b_sc: torch.Tensor,
    post_exp: Optional[Union[int, torch.Tensor]] = None,
    scale_post: Optional[Union[float, torch.Tensor]] = None,
    b_exp: Optional[torch.Tensor] = None,
    b_ok: Optional[torch.Tensor] = None,
    n_bands_a: int = 12,
    n_bands_b: int = 6,
    band_width: int = 50,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes `(a_sc * 2^a_exp) @ (b_sc * 2^b_exp) * 2^post_exp * scale_post` across `K` (`dim=1` of `a`), returning `(m, exp, ok)`."""
    N, K = a_sc.shape
    D = b_sc.shape[1]
    if N == 0 or K == 0 or D == 0:
        return (
            torch.zeros((N, D), device=a_sc.device, dtype=torch.float32),
            torch.zeros((N, D), device=a_sc.device, dtype=torch.int32),
            torch.zeros((N, D), device=a_sc.device, dtype=torch.bool),
        )

    bw, w, max_ca, max_cb = _choose_multiband_bw_w(a_exp, b_exp, band_width, n_bands_a, n_bands_b)
    n_sl = max(1, (bw + 24 + w) // w)
    n_diag = 2 * n_sl - 1
    K_chunk = min(K, 128, max(1, 1_048_576 // max(1, min(int(n_bands_b), max_cb) * n_sl * D)))
    eff_a_est = min(int(n_bands_a), K_chunk, max_ca)
    N_chunk = min(N, max(1, 1_048_576 // max(1, eff_a_est * n_sl * K_chunk)))
    if N * max(K_chunk, D) > 32768:
        N_chunk = min(N_chunk, max(1, 32768 // max(1, max(K_chunk, D))))
    if n_diag * N_chunk * D > 1_572_864 and D > 1:
        D_chunk = max(1, 1_572_864 // max(1, n_diag * N_chunk))
        if D > D_chunk:
            out_m = torch.empty((N, D), device=a_sc.device, dtype=torch.float32)
            out_e = torch.empty((N, D), device=a_sc.device, dtype=torch.int32)
            out_ok = torch.empty((N, D), device=a_sc.device, dtype=torch.bool)
            for d0 in range(0, D, D_chunk):
                d1 = min(D, d0 + D_chunk)
                cm, ce, cok = _matmul_k_multiband(
                    a_sc,
                    a_exp,
                    a_ok,
                    b_sc.narrow(1, d0, d1 - d0),
                    post_exp=_slice_along_n(post_exp, d0, d1, 1, D, 2),
                    scale_post=_slice_along_n(scale_post, d0, d1, 1, D, 2),
                    b_exp=_slice_along_n(b_exp, d0, d1, 1, D, 2),
                    b_ok=_slice_along_n(b_ok, d0, d1, 1, D, 2),
                    n_bands_a=n_bands_a,
                    n_bands_b=n_bands_b,
                    band_width=band_width,
                )
                out_m.narrow(1, d0, d1 - d0).copy_(cm)
                out_e.narrow(1, d0, d1 - d0).copy_(ce)
                out_ok.narrow(1, d0, d1 - d0).copy_(cok)
            return out_m, out_e, out_ok

    apply_scale = scale_post is not None and (isinstance(scale_post, torch.Tensor) or float(scale_post) != 1.0)
    is_unshifted = a_exp is None and b_exp is None and not isinstance(post_exp, torch.Tensor)
    red_bw = 96
    d0_shift = -2 * (w - 1)
    tile_min_nb = max(3, (2 * (n_sl - 1) * w + 24 + 95) // 96)

    pre_b_sl = pre_b_bmax = pre_b_has = None
    if K <= K_chunk:
        eff_b0 = min(int(n_bands_b), K, max_cb)
        pre_b_sl, pre_b_bmax, pre_b_has, _ = _peel_ozaki_f32(b_sc, b_exp, b_ok, eff_b0, bw, reduce_dim=0, w=w)

    def _run_k_slice(
        ac_k: torch.Tensor,
        aec_k: Optional[torch.Tensor],
        amc_k: Optional[torch.Tensor],
        b_sl_k: torch.Tensor,
        b_bmax_k: torch.Tensor,
        b_has_k: torch.Tensor,
        pe_post_c: Optional[Union[int, torch.Tensor]],
        sc_post_c: Optional[Union[float, torch.Tensor]],
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        cn, kc = ac_k.shape
        eff_a = min(int(n_bands_a), kc, max_ca)
        eff_b = b_sl_k.shape[0]
        red_nb = 6 if is_unshifted else max(10, ((eff_a + eff_b) * bw + 95) // 96)
        a_sl, a_bmax, a_has, _ = _peel_ozaki_f32(ac_k, aec_k, amc_k, eff_a, bw, reduce_dim=1, w=w)
        ca_cnt = a_sl.shape[0]
        cb_cnt = b_sl_k.shape[0]
        a_c_bmax = a_bmax.reshape(ca_cnt, 1, 1, cn, 1)
        b_c_bmax = b_bmax_k.reshape(1, cb_cnt, 1, 1, D)
        a_c_has = a_has.reshape(ca_cnt, 1, 1, cn, 1)
        b_c_has = b_has_k.reshape(1, cb_cnt, 1, 1, D)
        diag_shift = torch.arange(
            d0_shift, d0_shift - w * n_diag, -w, device=ac_k.device, dtype=torch.int32
        ).reshape(1, 1, n_diag, 1, 1)

        elem_out = cn * D
        max_stack_elems = 524_288
        step_cb = max(1, min(cb_cnt, max_stack_elems // max(1, n_diag * elem_out)))
        step_ca = max(1, min(ca_cnt, max_stack_elems // max(1, step_cb * n_diag * elem_out)))

        def _build_tile(
            i0_c: int, i1_c: int, j0_c: int, j1_c: int, B_flat: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            kca = i1_c - i0_c
            kcb = j1_c - j0_c
            if (kca * kcb * n_sl * n_sl * elem_out) <= 524_288:
                A_c = a_sl[i0_c:i1_c].reshape(kca * n_sl * cn, kc)
                P = torch.matmul(A_c, B_flat).reshape(kca, n_sl, cn, kcb, n_sl, D).permute(0, 3, 1, 4, 2, 5)
                if n_sl == 1:
                    P_diag = P.squeeze(3)
                else:
                    P_pad = torch.zeros((kca, kcb, n_sl, 2 * n_sl, cn, D), device=ac_k.device, dtype=torch.float32)
                    P_pad[:, :, :, :n_sl].copy_(P)
                    P_diag = (
                        P_pad.reshape(kca, kcb, 2 * n_sl * n_sl, cn, D)
                        .narrow(2, 0, n_sl * n_diag)
                        .reshape(kca, kcb, n_sl, n_diag, cn, D)
                        .sum(dim=2)
                    )
            else:
                P_diag = torch.zeros((kca, kcb, n_diag, cn, D), device=ac_k.device, dtype=torch.float32)
                for p in range(n_sl):
                    A_p = a_sl[i0_c:i1_c, p].reshape(kca * cn, kc)
                    P_p = torch.matmul(A_p, B_flat).reshape(kca, cn, kcb, n_sl, D).permute(0, 2, 3, 1, 4)
                    P_diag[:, :, p : p + n_sl].add_(P_p)
            if apply_scale:
                P_diag = P_diag * sc_post_c
            pm, pe_rel, pok_nz, _ = _elem_pow2_split_f32(P_diag)
            pe = pe_rel + a_c_bmax[i0_c:i1_c] + b_c_bmax[:, j0_c:j1_c] + diag_shift
            if pe_post_c is not None:
                pe = pe + pe_post_c
            pok = pok_nz & a_c_has[i0_c:i1_c] & b_c_has[:, j0_c:j1_c]
            return (
                pm.reshape(kca * kcb * n_diag, cn, D),
                pe.reshape(kca * kcb * n_diag, cn, D),
                pok.reshape(kca * kcb * n_diag, cn, D),
            )

        single_tile = step_ca >= ca_cnt and step_cb >= cb_cnt
        hm_c = torch.zeros((cn, D), device=ac_k.device, dtype=torch.float32)
        he_c = torch.zeros((cn, D), device=ac_k.device, dtype=torch.int32)
        hok_c = torch.zeros((cn, D), device=ac_k.device, dtype=torch.bool)
        mm_c = torch.zeros((cn, D), device=ac_k.device, dtype=torch.float32)
        me_c = torch.zeros((cn, D), device=ac_k.device, dtype=torch.int32)
        mok_c = torch.zeros((cn, D), device=ac_k.device, dtype=torch.bool)
        lm_c = torch.zeros((cn, D), device=ac_k.device, dtype=torch.float32)
        le_c = torch.zeros((cn, D), device=ac_k.device, dtype=torch.int32)
        lok_c = torch.zeros((cn, D), device=ac_k.device, dtype=torch.bool)
        for j0_c in range(0, cb_cnt, step_cb):
            j1_c = min(cb_cnt, j0_c + step_cb)
            kcb = j1_c - j0_c
            B_flat = b_sl_k[j0_c:j1_c].permute(2, 0, 1, 3).reshape(kc, kcb * n_sl * D)
            for i0_c in range(0, ca_cnt, step_ca):
                i1_c = min(ca_cnt, i0_c + step_ca)
                kca = i1_c - i0_c
                pm_s, pe_s, pok_s = _build_tile(i0_c, i1_c, j0_c, j1_c, B_flat)
                tile_nb = min(red_nb, tile_min_nb) if (kca == 1 and kcb == 1) else red_nb
                bhm, bhe, bhok, bmm, bme, bmok, blm, ble, blok = _reduce_pow2_stack_hml_f32(
                    pm_s, pe_s, pok_s, n_bands=tile_nb, band_width=red_bw
                )
                if single_tile:
                    return bhm, bhe, bhok, bmm, bme, bmok, blm, ble, blok
                hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c = _accum_pow2_hml_f32(
                    hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c, bhm, bhe, bhok
                )
                hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c = _accum_pow2_hml_f32(
                    hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c, bmm, bme, bmok
                )
                hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c = _accum_pow2_hml_f32(
                    hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c, blm, ble, blok
                )
        return hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c

    def _run_chunk(
        ac: torch.Tensor,
        aec: Optional[torch.Tensor],
        amc: Optional[torch.Tensor],
        pe_post_c: Optional[Union[int, torch.Tensor]],
        sc_post_c: Optional[Union[float, torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if pre_b_sl is not None:
            assert pre_b_bmax is not None and pre_b_has is not None
            hm_k, he_k, hok_k, mm_k, me_k, mok_k, lm_k, le_k, lok_k = _run_k_slice(
                ac, aec, amc, pre_b_sl, pre_b_bmax, pre_b_has, pe_post_c, sc_post_c
            )
            tm_k, te_k, tok_k = _add_pow2_pair_f32(mm_k, me_k, mok_k, lm_k, le_k, lok_k)
            return _add_pow2_pair_f32(hm_k, he_k, hok_k, tm_k, te_k, tok_k)
        cn = ac.shape[0]
        hm_k = torch.zeros((cn, D), device=ac.device, dtype=torch.float32)
        he_k = torch.zeros((cn, D), device=ac.device, dtype=torch.int32)
        hok_k = torch.zeros((cn, D), device=ac.device, dtype=torch.bool)
        mm_k = torch.zeros((cn, D), device=ac.device, dtype=torch.float32)
        me_k = torch.zeros((cn, D), device=ac.device, dtype=torch.int32)
        mok_k = torch.zeros((cn, D), device=ac.device, dtype=torch.bool)
        lm_k = torch.zeros((cn, D), device=ac.device, dtype=torch.float32)
        le_k = torch.zeros((cn, D), device=ac.device, dtype=torch.int32)
        lok_k = torch.zeros((cn, D), device=ac.device, dtype=torch.bool)
        for ks in range(0, K, K_chunk):
            ke = min(K, ks + K_chunk)
            eff_b_k = min(int(n_bands_b), ke - ks, max_cb)
            b_sl_k, b_bmax_k, b_has_k, _ = _peel_ozaki_f32(
                b_sc.narrow(0, ks, ke - ks),
                _slice_along_n(b_exp, ks, ke, 0, K, 2),
                _slice_along_n(b_ok, ks, ke, 0, K, 2),
                eff_b_k,
                bw,
                reduce_dim=0,
                w=w,
            )
            chm, che, chok, cmm, cme, cmok, clm, cle, clok = _run_k_slice(
                ac.narrow(1, ks, ke - ks),
                _slice_along_n(aec, ks, ke, 1, K, 2),
                _slice_along_n(amc, ks, ke, 1, K, 2),
                b_sl_k,
                b_bmax_k,
                b_has_k,
                pe_post_c,
                sc_post_c,
            )
            hm_k, he_k, hok_k, mm_k, me_k, mok_k, lm_k, le_k, lok_k = _accum_pow2_hml_f32(
                hm_k, he_k, hok_k, mm_k, me_k, mok_k, lm_k, le_k, lok_k, chm, che, chok
            )
            hm_k, he_k, hok_k, mm_k, me_k, mok_k, lm_k, le_k, lok_k = _accum_pow2_hml_f32(
                hm_k, he_k, hok_k, mm_k, me_k, mok_k, lm_k, le_k, lok_k, cmm, cme, cmok
            )
            hm_k, he_k, hok_k, mm_k, me_k, mok_k, lm_k, le_k, lok_k = _accum_pow2_hml_f32(
                hm_k, he_k, hok_k, mm_k, me_k, mok_k, lm_k, le_k, lok_k, clm, cle, clok
            )
        tm_k, te_k, tok_k = _add_pow2_pair_f32(mm_k, me_k, mok_k, lm_k, le_k, lok_k)
        return _add_pow2_pair_f32(hm_k, he_k, hok_k, tm_k, te_k, tok_k)

    if N <= N_chunk:
        return _run_chunk(a_sc, a_exp, a_ok, post_exp, scale_post)

    out_m = torch.empty((N, D), device=a_sc.device, dtype=torch.float32)
    out_e = torch.empty((N, D), device=a_sc.device, dtype=torch.int32)
    out_ok = torch.empty((N, D), device=a_sc.device, dtype=torch.bool)
    for s in range(0, N, N_chunk):
        e = min(N, s + N_chunk)
        cm, ce, cok = _run_chunk(
            a_sc.narrow(0, s, e - s),
            _slice_along_n(a_exp, s, e, 0, N, 2),
            _slice_along_n(a_ok, s, e, 0, N, 2),
            _slice_along_n(post_exp, s, e, 0, N, 2),
            _slice_along_n(scale_post, s, e, 0, N, 2),
        )
        out_m.narrow(0, s, e - s).copy_(cm)
        out_e.narrow(0, s, e - s).copy_(ce)
        out_ok.narrow(0, s, e - s).copy_(cok)
    return out_m, out_e, out_ok


@torch.no_grad()
def _bmm_k_multiband(
    a_sc: torch.Tensor,
    a_exp: Optional[torch.Tensor],
    a_ok: Optional[torch.Tensor],
    b_sc: torch.Tensor,
    post_exp: Optional[Union[int, torch.Tensor]] = None,
    scale_post: Optional[Union[float, torch.Tensor]] = None,
    b_exp: Optional[torch.Tensor] = None,
    b_ok: Optional[torch.Tensor] = None,
    n_bands_a: int = 6,
    n_bands_b: int = 6,
    band_width: int = 50,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched `[E, N, K] @ [E, K, D]` across `K` (`dim=2` of `a`, `dim=1` of `b`), returning `(m, exp, ok)`."""
    E, N, K = a_sc.shape
    D = b_sc.shape[2]
    if E == 0 or N == 0 or K == 0 or D == 0:
        return (
            torch.zeros((E, N, D), device=a_sc.device, dtype=torch.float32),
            torch.zeros((E, N, D), device=a_sc.device, dtype=torch.int32),
            torch.zeros((E, N, D), device=a_sc.device, dtype=torch.bool),
        )

    bw, w, max_ca, max_cb = _choose_multiband_bw_w(a_exp, b_exp, band_width, n_bands_a, n_bands_b)
    n_sl = max(1, (bw + 24 + w) // w)
    n_diag = 2 * n_sl - 1
    if D > 256:
        D_chunk = 256
        out_m = torch.empty((E, N, D), device=a_sc.device, dtype=torch.float32)
        out_e = torch.empty((E, N, D), device=a_sc.device, dtype=torch.int32)
        out_ok = torch.empty((E, N, D), device=a_sc.device, dtype=torch.bool)
        for d0 in range(0, D, D_chunk):
            d1 = min(D, d0 + D_chunk)
            cm, ce, cok = _bmm_k_multiband(
                a_sc,
                a_exp,
                a_ok,
                b_sc.narrow(2, d0, d1 - d0),
                post_exp=_slice_along_n(post_exp, d0, d1, 2, D, 3),
                scale_post=_slice_along_n(scale_post, d0, d1, 2, D, 3),
                b_exp=_slice_along_n(b_exp, d0, d1, 2, D, 3),
                b_ok=_slice_along_n(b_ok, d0, d1, 2, D, 3),
                n_bands_a=n_bands_a,
                n_bands_b=n_bands_b,
                band_width=band_width,
            )
            out_m.narrow(2, d0, d1 - d0).copy_(cm)
            out_e.narrow(2, d0, d1 - d0).copy_(ce)
            out_ok.narrow(2, d0, d1 - d0).copy_(cok)
        return out_m, out_e, out_ok

    if E > 1:
        e_chunk = max(
            1,
            min(
                E,
                1_048_576 // max(1, min(int(n_bands_b), max_cb) * n_sl * min(K, 128) * D),
                1_572_864 // max(1, n_diag * D),
            ),
        )
        if E > e_chunk:
            out_m = torch.empty((E, N, D), device=a_sc.device, dtype=torch.float32)
            out_e = torch.empty((E, N, D), device=a_sc.device, dtype=torch.int32)
            out_ok = torch.empty((E, N, D), device=a_sc.device, dtype=torch.bool)
            for es in range(0, E, e_chunk):
                ee = min(E, es + e_chunk)
                cm, ce, cok = _bmm_k_multiband(
                    a_sc.narrow(0, es, ee - es),
                    _slice_along_n(a_exp, es, ee, 0, E, 3),
                    _slice_along_n(a_ok, es, ee, 0, E, 3),
                    b_sc.narrow(0, es, ee - es),
                    post_exp=_slice_along_n(post_exp, es, ee, 0, E, 3),
                    scale_post=_slice_along_n(scale_post, es, ee, 0, E, 3),
                    b_exp=_slice_along_n(b_exp, es, ee, 0, E, 3),
                    b_ok=_slice_along_n(b_ok, es, ee, 0, E, 3),
                    n_bands_a=n_bands_a,
                    n_bands_b=n_bands_b,
                    band_width=band_width,
                )
                out_m.narrow(0, es, ee - es).copy_(cm)
                out_e.narrow(0, es, ee - es).copy_(ce)
                out_ok.narrow(0, es, ee - es).copy_(cok)
            return out_m, out_e, out_ok

    K_chunk = min(K, 128, max(1, 2_097_152 // max(1, E * min(int(n_bands_b), max_cb) * n_sl * D)))
    eff_a_est = min(int(n_bands_a), K_chunk, max_ca)
    N_chunk = min(N, max(1, 1_048_576 // max(1, E * eff_a_est * n_sl * K_chunk)))
    if E * N * max(K_chunk, D) > 32768:
        N_chunk = min(N_chunk, max(1, 32768 // max(1, E * max(K_chunk, D))))
    if E * N_chunk * D > 8192:
        N_chunk = min(N_chunk, max(1, 8192 // max(1, E * D)))

    apply_scale = scale_post is not None and (isinstance(scale_post, torch.Tensor) or float(scale_post) != 1.0)
    is_unshifted = a_exp is None and b_exp is None and not isinstance(post_exp, torch.Tensor)
    red_bw = 96
    d0_shift = -2 * (w - 1)
    tile_min_nb = max(3, (2 * (n_sl - 1) * w + 24 + 95) // 96)

    pre_b_sl = pre_b_bmax = pre_b_has = None
    if K <= K_chunk:
        eff_b0 = min(int(n_bands_b), K, max_cb)
        pre_b_sl, pre_b_bmax, pre_b_has, _ = _peel_ozaki_f32(b_sc, b_exp, b_ok, eff_b0, bw, reduce_dim=1, w=w)

    def _run_k_slice(
        ac_k: torch.Tensor,
        aec_k: Optional[torch.Tensor],
        amc_k: Optional[torch.Tensor],
        b_sl_k: torch.Tensor,
        b_bmax_k: torch.Tensor,
        b_has_k: torch.Tensor,
        pe_post_c: Optional[Union[int, torch.Tensor]],
        sc_post_c: Optional[Union[float, torch.Tensor]],
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        cn = ac_k.shape[1]
        kc = ac_k.shape[2]
        eff_a = min(int(n_bands_a), kc, max_ca)
        eff_b = b_sl_k.shape[0]
        red_nb = 6 if is_unshifted else max(10, ((eff_a + eff_b) * bw + 95) // 96)
        a_sl, a_bmax, a_has, _ = _peel_ozaki_f32(ac_k, aec_k, amc_k, eff_a, bw, reduce_dim=2, w=w)
        ca_cnt = a_sl.shape[0]
        cb_cnt = b_sl_k.shape[0]
        a_c_bmax = a_bmax.reshape(ca_cnt, 1, 1, E, cn, 1)
        b_c_bmax = b_bmax_k.reshape(1, cb_cnt, 1, E, 1, D)
        a_c_has = a_has.reshape(ca_cnt, 1, 1, E, cn, 1)
        b_c_has = b_has_k.reshape(1, cb_cnt, 1, E, 1, D)
        diag_shift = torch.arange(
            d0_shift, d0_shift - w * n_diag, -w, device=ac_k.device, dtype=torch.int32
        ).reshape(1, 1, n_diag, 1, 1, 1)

        elem_out = E * cn * D
        max_stack_elems = 2_621_440
        step_cb = max(1, min(cb_cnt, max_stack_elems // max(1, n_diag * elem_out)))
        step_ca = max(1, min(ca_cnt, max_stack_elems // max(1, step_cb * n_diag * elem_out)))

        def _build_tile(
            i0_c: int, i1_c: int, j0_c: int, j1_c: int, B_flat: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            kca = i1_c - i0_c
            kcb = j1_c - j0_c
            elem_tile = kca * kcb * elem_out
            if (elem_tile * n_sl * n_sl) <= 1_048_576:
                A_c = a_sl[i0_c:i1_c].permute(2, 0, 1, 3, 4).reshape(E, kca * n_sl * cn, kc)
                P = torch.bmm(A_c, B_flat).reshape(E, kca, n_sl, cn, kcb, n_sl, D).permute(1, 4, 2, 5, 0, 3, 6)
                if n_sl == 1:
                    P_diag = P.squeeze(3)
                else:
                    P_pad = torch.zeros((kca, kcb, n_sl, 2 * n_sl, E, cn, D), device=ac_k.device, dtype=torch.float32)
                    P_pad[:, :, :, :n_sl].copy_(P)
                    P_diag = (
                        P_pad.reshape(kca, kcb, 2 * n_sl * n_sl, E, cn, D)
                        .narrow(2, 0, n_sl * n_diag)
                        .reshape(kca, kcb, n_sl, n_diag, E, cn, D)
                        .sum(dim=2)
                    )
            else:
                P_diag = torch.zeros((kca, kcb, n_diag, E, cn, D), device=ac_k.device, dtype=torch.float32)
                p_blk = 1
                for cand in (6, 4, 3, 2):
                    if cand * (cand + n_sl) * elem_tile <= 1_572_864:
                        p_blk = cand
                        break
                if p_blk > 1:
                    for p0 in range(0, n_sl, p_blk):
                        p1 = min(n_sl, p0 + p_blk)
                        kp = p1 - p0
                        A_p = a_sl[i0_c:i1_c, p0:p1].permute(2, 0, 1, 3, 4).reshape(E, kca * kp * cn, kc)
                        P_p = torch.bmm(A_p, B_flat).reshape(E, kca, kp, cn, kcb, n_sl, D).permute(
                            1, 4, 2, 5, 0, 3, 6
                        )
                        nd_blk = kp + n_sl - 1
                        w_pad = nd_blk + 1
                        P_pad = torch.zeros(
                            (kca, kcb, kp, w_pad, E, cn, D), device=ac_k.device, dtype=torch.float32
                        )
                        P_pad[:, :, :, :n_sl].copy_(P_p)
                        P_bdiag = (
                            P_pad.reshape(kca, kcb, kp * w_pad, E, cn, D)
                            .narrow(2, 0, kp * nd_blk)
                            .reshape(kca, kcb, kp, nd_blk, E, cn, D)
                            .sum(dim=2)
                        )
                        P_diag[:, :, p0 : p0 + nd_blk].add_(P_bdiag)
                else:
                    for p in range(n_sl):
                        A_p = a_sl[i0_c:i1_c, p].permute(1, 0, 2, 3).reshape(E, kca * cn, kc)
                        P_p = torch.bmm(A_p, B_flat).reshape(E, kca, cn, kcb, n_sl, D).permute(1, 3, 4, 0, 2, 5)
                        P_diag[:, :, p : p + n_sl].add_(P_p)
            if apply_scale:
                P_diag = P_diag * sc_post_c
            pm, pe_rel, pok_nz, _ = _elem_pow2_split_f32(P_diag)
            pe = pe_rel + a_c_bmax[i0_c:i1_c] + b_c_bmax[:, j0_c:j1_c] + diag_shift
            if pe_post_c is not None:
                pe = pe + pe_post_c
            pok = pok_nz & a_c_has[i0_c:i1_c] & b_c_has[:, j0_c:j1_c]
            return (
                pm.reshape(kca * kcb * n_diag, E, cn, D),
                pe.reshape(kca * kcb * n_diag, E, cn, D),
                pok.reshape(kca * kcb * n_diag, E, cn, D),
            )

        single_tile = step_ca >= ca_cnt and step_cb >= cb_cnt
        hm_c = he_c = hok_c = mm_c = me_c = mok_c = lm_c = le_c = lok_c = None
        for j0_c in range(0, cb_cnt, step_cb):
            j1_c = min(cb_cnt, j0_c + step_cb)
            kcb = j1_c - j0_c
            B_flat = b_sl_k[j0_c:j1_c].permute(2, 3, 0, 1, 4).reshape(E, kc, kcb * n_sl * D)
            for i0_c in range(0, ca_cnt, step_ca):
                i1_c = min(ca_cnt, i0_c + step_ca)
                kca = i1_c - i0_c
                pm_s, pe_s, pok_s = _build_tile(i0_c, i1_c, j0_c, j1_c, B_flat)
                tile_nb = min(red_nb, tile_min_nb) if (kca == 1 and kcb == 1) else red_nb
                bhm, bhe, bhok, bmm, bme, bmok, blm, ble, blok = _reduce_pow2_stack_hml_f32(
                    pm_s, pe_s, pok_s, n_bands=tile_nb, band_width=red_bw
                )
                if single_tile:
                    return bhm, bhe, bhok, bmm, bme, bmok, blm, ble, blok
                if hm_c is None:
                    hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c = (
                        bhm, bhe, bhok, bmm, bme, bmok, blm, ble, blok
                    )
                else:
                    assert he_c is not None and hok_c is not None
                    assert mm_c is not None and me_c is not None and mok_c is not None
                    assert lm_c is not None and le_c is not None and lok_c is not None
                    hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c = _accum_pow2_hml_f32(
                        hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c, bhm, bhe, bhok
                    )
                    hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c = _accum_pow2_hml_f32(
                        hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c, bmm, bme, bmok
                    )
                    hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c = _accum_pow2_hml_f32(
                        hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c, blm, ble, blok
                    )
        assert hm_c is not None and he_c is not None and hok_c is not None
        assert mm_c is not None and me_c is not None and mok_c is not None
        assert lm_c is not None and le_c is not None and lok_c is not None
        return hm_c, he_c, hok_c, mm_c, me_c, mok_c, lm_c, le_c, lok_c

    if pre_b_sl is not None:
        if N <= N_chunk:
            hm_k, he_k, hok_k, mm_k, me_k, mok_k, lm_k, le_k, lok_k = _run_k_slice(
                a_sc, a_exp, a_ok, pre_b_sl, pre_b_bmax, pre_b_has, post_exp, scale_post
            )
            tm_k, te_k, tok_k = _add_pow2_pair_f32(mm_k, me_k, mok_k, lm_k, le_k, lok_k)
            return _add_pow2_pair_f32(hm_k, he_k, hok_k, tm_k, te_k, tok_k)
        out_m = torch.empty((E, N, D), device=a_sc.device, dtype=torch.float32)
        out_e = torch.empty((E, N, D), device=a_sc.device, dtype=torch.int32)
        out_ok = torch.empty((E, N, D), device=a_sc.device, dtype=torch.bool)
        for s in range(0, N, N_chunk):
            e = min(N, s + N_chunk)
            hm_k, he_k, hok_k, mm_k, me_k, mok_k, lm_k, le_k, lok_k = _run_k_slice(
                a_sc.narrow(1, s, e - s),
                _slice_along_n(a_exp, s, e, 1, N, 3),
                _slice_along_n(a_ok, s, e, 1, N, 3),
                pre_b_sl,
                pre_b_bmax,
                pre_b_has,
                _slice_along_n(post_exp, s, e, 1, N, 3),
                _slice_along_n(scale_post, s, e, 1, N, 3),
            )
            tm_k, te_k, tok_k = _add_pow2_pair_f32(mm_k, me_k, mok_k, lm_k, le_k, lok_k)
            cm, ce, cok = _add_pow2_pair_f32(hm_k, he_k, hok_k, tm_k, te_k, tok_k)
            out_m.narrow(1, s, e - s).copy_(cm)
            out_e.narrow(1, s, e - s).copy_(ce)
            out_ok.narrow(1, s, e - s).copy_(cok)
        return out_m, out_e, out_ok

    hm_k = torch.empty((E, N, D), device=a_sc.device, dtype=torch.float32)
    he_k = torch.empty((E, N, D), device=a_sc.device, dtype=torch.int32)
    hok_k = torch.empty((E, N, D), device=a_sc.device, dtype=torch.bool)
    mm_k = torch.empty((E, N, D), device=a_sc.device, dtype=torch.float32)
    me_k = torch.empty((E, N, D), device=a_sc.device, dtype=torch.int32)
    mok_k = torch.empty((E, N, D), device=a_sc.device, dtype=torch.bool)
    lm_k = torch.empty((E, N, D), device=a_sc.device, dtype=torch.float32)
    le_k = torch.empty((E, N, D), device=a_sc.device, dtype=torch.int32)
    lok_k = torch.empty((E, N, D), device=a_sc.device, dtype=torch.bool)
    for ks in range(0, K, K_chunk):
        ke = min(K, ks + K_chunk)
        eff_b_k = min(int(n_bands_b), ke - ks, max_cb)
        b_sl_k, b_bmax_k, b_has_k, _ = _peel_ozaki_f32(
            b_sc.narrow(1, ks, ke - ks),
            _slice_along_n(b_exp, ks, ke, 1, K, 3),
            _slice_along_n(b_ok, ks, ke, 1, K, 3),
            eff_b_k,
            bw,
            reduce_dim=1,
            w=w,
        )
        if N <= N_chunk:
            chm, che, chok, cmm, cme, cmok, clm, cle, clok = _run_k_slice(
                a_sc.narrow(2, ks, ke - ks),
                _slice_along_n(a_exp, ks, ke, 2, K, 3),
                _slice_along_n(a_ok, ks, ke, 2, K, 3),
                b_sl_k,
                b_bmax_k,
                b_has_k,
                post_exp,
                scale_post,
            )
            if ks == 0:
                hm_k, he_k, hok_k, mm_k, me_k, mok_k, lm_k, le_k, lok_k = (
                    chm, che, chok, cmm, cme, cmok, clm, cle, clok
                )
            else:
                hm_k, he_k, hok_k, mm_k, me_k, mok_k, lm_k, le_k, lok_k = _accum_pow2_hml_f32(
                    hm_k, he_k, hok_k, mm_k, me_k, mok_k, lm_k, le_k, lok_k, chm, che, chok
                )
                hm_k, he_k, hok_k, mm_k, me_k, mok_k, lm_k, le_k, lok_k = _accum_pow2_hml_f32(
                    hm_k, he_k, hok_k, mm_k, me_k, mok_k, lm_k, le_k, lok_k, cmm, cme, cmok
                )
                hm_k, he_k, hok_k, mm_k, me_k, mok_k, lm_k, le_k, lok_k = _accum_pow2_hml_f32(
                    hm_k, he_k, hok_k, mm_k, me_k, mok_k, lm_k, le_k, lok_k, clm, cle, clok
                )
        else:
            for s in range(0, N, N_chunk):
                e = min(N, s + N_chunk)
                chm, che, chok, cmm, cme, cmok, clm, cle, clok = _run_k_slice(
                    a_sc.narrow(1, s, e - s).narrow(2, ks, ke - ks),
                    _slice_along_n(_slice_along_n(a_exp, s, e, 1, N, 3), ks, ke, 2, K, 3),
                    _slice_along_n(_slice_along_n(a_ok, s, e, 1, N, 3), ks, ke, 2, K, 3),
                    b_sl_k,
                    b_bmax_k,
                    b_has_k,
                    _slice_along_n(post_exp, s, e, 1, N, 3),
                    _slice_along_n(scale_post, s, e, 1, N, 3),
                )
                if ks == 0:
                    hm_k.narrow(1, s, e - s).copy_(chm)
                    he_k.narrow(1, s, e - s).copy_(che)
                    hok_k.narrow(1, s, e - s).copy_(chok)
                    mm_k.narrow(1, s, e - s).copy_(cmm)
                    me_k.narrow(1, s, e - s).copy_(cme)
                    mok_k.narrow(1, s, e - s).copy_(cmok)
                    lm_k.narrow(1, s, e - s).copy_(clm)
                    le_k.narrow(1, s, e - s).copy_(cle)
                    lok_k.narrow(1, s, e - s).copy_(clok)
                else:
                    shm = hm_k.narrow(1, s, e - s)
                    she = he_k.narrow(1, s, e - s)
                    shok = hok_k.narrow(1, s, e - s)
                    smm = mm_k.narrow(1, s, e - s)
                    sme = me_k.narrow(1, s, e - s)
                    smok = mok_k.narrow(1, s, e - s)
                    slm = lm_k.narrow(1, s, e - s)
                    sle = le_k.narrow(1, s, e - s)
                    slok = lok_k.narrow(1, s, e - s)
                    shm, she, shok, smm, sme, smok, slm, sle, slok = _accum_pow2_hml_f32(
                        shm, she, shok, smm, sme, smok, slm, sle, slok, chm, che, chok
                    )
                    shm, she, shok, smm, sme, smok, slm, sle, slok = _accum_pow2_hml_f32(
                        shm, she, shok, smm, sme, smok, slm, sle, slok, cmm, cme, cmok
                    )
                    shm, she, shok, smm, sme, smok, slm, sle, slok = _accum_pow2_hml_f32(
                        shm, she, shok, smm, sme, smok, slm, sle, slok, clm, cle, clok
                    )
                    hm_k.narrow(1, s, e - s).copy_(shm)
                    he_k.narrow(1, s, e - s).copy_(she)
                    hok_k.narrow(1, s, e - s).copy_(shok)
                    mm_k.narrow(1, s, e - s).copy_(smm)
                    me_k.narrow(1, s, e - s).copy_(sme)
                    mok_k.narrow(1, s, e - s).copy_(smok)
                    lm_k.narrow(1, s, e - s).copy_(slm)
                    le_k.narrow(1, s, e - s).copy_(sle)
                    lok_k.narrow(1, s, e - s).copy_(slok)
    tm_k, te_k, tok_k = _add_pow2_pair_f32(mm_k, me_k, mok_k, lm_k, le_k, lok_k)
    return _add_pow2_pair_f32(hm_k, he_k, hok_k, tm_k, te_k, tok_k)


@torch.no_grad()
def _dot_pow2_multiband(
    a: torch.Tensor,
    b: torch.Tensor,
    dim: int = -1,
    keepdim: bool = False,
    a_exp: Optional[torch.Tensor] = None,
    b_exp: Optional[torch.Tensor] = None,
    ok_mask: Optional[torch.Tensor] = None,
    n_bands: int = 12,
    band_width: int = 50,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Element-wise split + multi-band `2^E` dot reduction along `dim`, returning `(m, exp, ok)`."""
    bshape = _broadcast_two_shapes(tuple(a.shape), tuple(b.shape))
    b_ndim = len(bshape)
    rdim = dim if dim >= 0 else (b_ndim + dim)
    tot_elems = 1
    for sz in bshape:
        tot_elems *= sz
    if tot_elems == 0 or bshape[rdim] == 0:
        out_shape = list(bshape)
        if keepdim:
            out_shape[rdim] = 1
        else:
            out_shape.pop(rdim)
        osh = tuple(out_shape)
        return (
            torch.zeros(osh, device=a.device, dtype=torch.float32),
            torch.zeros(osh, device=a.device, dtype=torch.int32),
            torch.zeros(osh, device=a.device, dtype=torch.bool),
        )

    if tot_elems > 32768 and b_ndim >= 2:
        candidates = [d for d in range(b_ndim) if d != rdim and bshape[d] > 1]
        if candidates:
            split_dim = max(candidates, key=lambda d: bshape[d])
            split_len = bshape[split_dim]
            slice_elems = max(1, tot_elems // split_len)
            chunk = max(1, 32768 // slice_elems)
            if split_len > chunk:
                out_shape_nk = list(bshape)
                out_shape_nk.pop(rdim)
                osh_nk = tuple(out_shape_nk)
                out_split_dim = split_dim if split_dim < rdim else (split_dim - 1)
                out_m = torch.empty(osh_nk, device=a.device, dtype=torch.float32)
                out_e = torch.empty(osh_nk, device=a.device, dtype=torch.int32)
                out_ok = torch.empty(osh_nk, device=a.device, dtype=torch.bool)
                for s in range(0, split_len, chunk):
                    e = min(split_len, s + chunk)
                    cm, ce, cok = _dot_pow2_multiband(
                        _slice_along_n(a, s, e, split_dim, split_len, b_ndim),
                        _slice_along_n(b, s, e, split_dim, split_len, b_ndim),
                        dim=rdim,
                        keepdim=False,
                        a_exp=_slice_along_n(a_exp, s, e, split_dim, split_len, b_ndim),
                        b_exp=_slice_along_n(b_exp, s, e, split_dim, split_len, b_ndim),
                        ok_mask=_slice_along_n(ok_mask, s, e, split_dim, split_len, b_ndim),
                        n_bands=n_bands,
                        band_width=band_width,
                    )
                    out_m.narrow(out_split_dim, s, e - s).copy_(cm)
                    out_e.narrow(out_split_dim, s, e - s).copy_(ce)
                    out_ok.narrow(out_split_dim, s, e - s).copy_(cok)
                if keepdim:
                    return out_m.unsqueeze(rdim), out_e.unsqueeze(rdim), out_ok.unsqueeze(rdim)
                return out_m, out_e, out_ok

    am, ae, aok, _ = _elem_pow2_split_f32(a)
    bm, be, bok, _ = _elem_pow2_split_f32(b)
    prod_m = am * bm
    prod_e = ae + be
    if a_exp is not None:
        prod_e = prod_e + a_exp
    if b_exp is not None:
        prod_e = prod_e + b_exp
    prod_ok = aok & bok
    if ok_mask is not None:
        prod_ok = prod_ok & ok_mask
    return _sum_pow2_no_ftz_raw(
        prod_m, dim=dim, keepdim=keepdim, exp_offset=prod_e, ok_mask=prod_ok, n_bands=n_bands, band_width=band_width
    )


@torch.no_grad()
def _unit_vec_pow2_f32(
    x: torch.Tensor,
    dim: int = -1,
    exp_offset: Optional[torch.Tensor] = None,
    ok_mask: Optional[torch.Tensor] = None,
    n_bands: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact `2^E` L2 unit vector `(u_m, u_e, u_ok)` and norm `(nrm_m, nrm_e, valid)` (Zero-Sync, Zero-FTZ)."""
    rdim = dim if dim >= 0 else (x.ndim + dim)
    if x.numel() > 32768 and x.ndim >= 2:
        candidates = [d for d in range(x.ndim) if d != rdim and x.shape[d] > 1]
        if candidates:
            split_dim = max(candidates, key=lambda d: x.shape[d])
            split_len = x.shape[split_dim]
            slice_elems = max(1, x.numel() // split_len)
            chunk = max(1, 32768 // slice_elems)
            if split_len > chunk:
                nrm_shape = list(x.shape)
                nrm_shape[rdim] = 1
                nsh = tuple(nrm_shape)
                u_m = torch.empty(x.shape, device=x.device, dtype=torch.float32)
                u_e = torch.empty(x.shape, device=x.device, dtype=torch.int32)
                u_ok = torch.empty(x.shape, device=x.device, dtype=torch.bool)
                nrm_m = torch.empty(nsh, device=x.device, dtype=torch.float32)
                nrm_e = torch.empty(nsh, device=x.device, dtype=torch.int32)
                valid = torch.empty(nsh, device=x.device, dtype=torch.bool)
                for s in range(0, split_len, chunk):
                    e = min(split_len, s + chunk)
                    cum, cue, cuok, cnm, cne, cval = _unit_vec_pow2_f32(
                        x.narrow(split_dim, s, e - s),
                        dim=rdim,
                        exp_offset=_slice_along_n(exp_offset, s, e, split_dim, split_len, x.ndim),
                        ok_mask=_slice_along_n(ok_mask, s, e, split_dim, split_len, x.ndim),
                        n_bands=n_bands,
                    )
                    u_m.narrow(split_dim, s, e - s).copy_(cum)
                    u_e.narrow(split_dim, s, e - s).copy_(cue)
                    u_ok.narrow(split_dim, s, e - s).copy_(cuok)
                    nrm_m.narrow(split_dim, s, e - s).copy_(cnm)
                    nrm_e.narrow(split_dim, s, e - s).copy_(cne)
                    valid.narrow(split_dim, s, e - s).copy_(cval)
                return u_m, u_e, u_ok, nrm_m, nrm_e, valid

    if x.numel() == 0 or x.shape[rdim] == 0:
        nsh_e = list(x.shape)
        nsh_e[rdim] = 1
        return (
            torch.zeros_like(x, dtype=torch.float32),
            torch.zeros(x.shape, device=x.device, dtype=torch.int32),
            torch.zeros(x.shape, device=x.device, dtype=torch.bool),
            torch.zeros(tuple(nsh_e), device=x.device, dtype=torch.float32),
            torch.zeros(tuple(nsh_e), device=x.device, dtype=torch.int32),
            torch.zeros(tuple(nsh_e), device=x.device, dtype=torch.bool),
        )

    x_m, x_er, x_ok_nz, x_nf = _elem_pow2_split_f32(x)
    x_e = x_er if exp_offset is None else (x_er + exp_offset)
    all_fin = ~(x_nf.any(dim=rdim, keepdim=True))
    x_ok = x_ok_nz & all_fin
    if ok_mask is not None:
        x_ok = x_ok & ok_mask
    if x.shape[rdim] == 1:
        nrm_m = x_m.abs()
        nrm_e = x_e
        valid = x_ok & (nrm_m > 0.0)
        u_raw = torch.where(valid, x_m / torch.where(valid, nrm_m, torch.ones_like(nrm_m)), torch.zeros_like(x_m))
        u_m, u_er, u_ok_nz, _ = _elem_pow2_split_f32(u_raw)
        u_e = x_e - nrm_e + u_er
        u_ok = valid & u_ok_nz
        return u_m, u_e, u_ok, nrm_m, nrm_e, valid

    sq_m = x_m * x_m
    sq_e = 2 * x_e
    nrm_shape = list(x.shape)
    nrm_shape[rdim] = 1
    nsh = tuple(nrm_shape)
    neg_inf = torch.full(nsh, -1000000000, device=x.device, dtype=torch.int32)
    zero_f = torch.zeros((), device=x.device, dtype=torch.float32)
    has_nz = x_ok.any(dim=rdim, keepdim=True)
    b_max = torch.where(x_ok, sq_e, neg_inf).amax(dim=rdim, keepdim=True)
    diff = sq_e - b_max
    pow2_0 = ((diff.clamp(min=-23, max=0).to(torch.int32) + 127) << 23).view(torch.float32)
    s0 = torch.where(x_ok & (diff >= -23), sq_m * pow2_0, zero_f).sum(dim=rdim, keepdim=True)
    pow2_1 = (((diff + 24).clamp(min=-24, max=0).to(torch.int32) + 127) << 23).view(torch.float32)
    s1 = torch.where(x_ok & (diff >= -48) & (diff < -23), sq_m * pow2_1, zero_f).sum(dim=rdim, keepdim=True)
    s0_m, s0_er, s0_ok, _ = _elem_pow2_split_f32(s0)
    s1_m, s1_er, s1_ok, _ = _elem_pow2_split_f32(s1)
    nrm2_m, nrm2_e, nrm2_ok = _add_pow2_pair_f32(
        s0_m, b_max + s0_er, s0_ok & has_nz, s1_m, b_max - 24 + s1_er, s1_ok & has_nz
    )
    odd = (nrm2_e & 1) != 0
    nrm_raw = torch.sqrt(torch.where(odd, nrm2_m * 2.0, torch.where(nrm2_ok, nrm2_m, torch.ones_like(nrm2_m))))
    nrm_m, nrm_er, _, _ = _elem_pow2_split_f32(nrm_raw)
    nrm_e = torch.div(nrm2_e - odd.to(torch.int32), 2, rounding_mode="trunc") + nrm_er
    valid = all_fin & nrm2_ok & (nrm_m > 0.0)
    u_raw = torch.where(valid & x_ok, x_m / torch.where(valid, nrm_m, torch.ones_like(nrm_m)), torch.zeros_like(x_m))
    u_m, u_er, u_ok_nz, _ = _elem_pow2_split_f32(u_raw)
    u_e = x_e - nrm_e + u_er
    u_ok = valid & x_ok & u_ok_nz
    return u_m, u_e, u_ok, nrm_m, nrm_e, valid


@torch.no_grad()
def _safe_linear_pow2(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Post-backprop `2^E`-scaled linear projection immune to `3e38` overflow and Metal FTZ."""
    orig_dtype = x.dtype
    target_dtype = weight.dtype
    x_in = x if x.dtype == target_dtype else x.to(target_dtype)
    x_f32 = x_in if x_in.dtype == torch.float32 else x_in.float()
    w_f32 = weight if weight.dtype == torch.float32 else weight.float()

    x_all_fin, _, _, _, _ = _abs_amax_bits_and_pow2_torch(x_f32, dim=-1, keepdim=True)
    w_all_fin, _, _, _, _ = _abs_amax_bits_and_pow2_torch(w_f32, dim=None, keepdim=False)
    in_f = w_f32.shape[1]
    out_f = w_f32.shape[0]
    N = x_f32.shape[:-1].numel()
    if N == 0 or in_f == 0 or out_f == 0:
        out_f32 = torch.zeros((*x.shape[:-1], out_f), device=x.device, dtype=torch.float32)
    else:
        x_flat = x_f32.reshape(N, in_f)
        om, oe, ook = _matmul_k_multiband(
            x_flat,
            None,
            x_all_fin.reshape(N, 1),
            w_f32.t(),
            b_ok=w_all_fin,
            n_bands_a=6,
            n_bands_b=6,
        )
        out_f32 = torch.where(ook, _ldexp_no_ftz_mps(om, oe), torch.zeros_like(om)).reshape(
            *x.shape[:-1], out_f
        )
    if bias is not None and out_f > 0:
        b_f32 = bias if bias.dtype == torch.float32 else bias.float()
        out_f32 = _add_no_ftz_mps(out_f32, b_f32)
    return out_f32 if orig_dtype == torch.float32 else out_f32.to(orig_dtype)


@torch.no_grad()
def _router_logits_pow2(x_f32: torch.Tensor, w_r_f32: torch.Tensor, scale_r: float) -> torch.Tensor:
    """Post-backprop `2^E`-scaled router logits `x @ W_r^T / sqrt(D)` with overflow-safe `scores_hi` fallback."""
    E, in_f = w_r_f32.shape
    N = x_f32.shape[:-1].numel()
    if N == 0 or E == 0 or in_f == 0:
        return torch.zeros((*x_f32.shape[:-1], E), device=x_f32.device, dtype=torch.float32)

    x_flat = x_f32.reshape(N, in_f)
    x_all_fin, _, _, _, exp_x = _abs_amax_bits_and_pow2_torch(x_flat, dim=-1, keepdim=True)
    wr_all_fin, _, _, _, exp_wr = _abs_amax_bits_and_pow2_torch(w_r_f32, dim=None, keepdim=False)

    sm, se, sok = _matmul_k_multiband(
        x_flat, None, x_all_fin, w_r_f32.t(), scale_post=scale_r, b_ok=wr_all_fin, n_bands_a=6, n_bands_b=6
    )
    scores_raw = torch.where(sok, _ldexp_no_ftz_mps(sm, se), torch.zeros_like(sm))
    scores_fin = torch.isfinite(scores_raw).all(dim=-1, keepdim=True) & x_all_fin & wr_all_fin
    scores_sc = torch.where(sok, _ldexp_no_ftz_mps(sm, se - (exp_x + exp_wr)), torch.zeros_like(sm))
    scores_hi = (scores_sc - scores_sc.amax(dim=-1, keepdim=True)) * 1.0e4
    return torch.where(
        x_all_fin & wr_all_fin,
        torch.where(scores_fin, scores_raw, scores_hi),
        torch.zeros_like(scores_raw),
    ).reshape(*x_f32.shape[:-1], E)


@torch.no_grad()
def _l2_normalize_pow2_chunk(x_c: torch.Tensor, dim: int, eps_f: float) -> torch.Tensor:
    um, ue, uok, nrm_m, exp_nrm, valid = _unit_vec_pow2_f32(x_c, dim=dim)
    if eps_f > 0.5:
        if math.isfinite(eps_f):
            xm, xe, xok, x_nf = _elem_pow2_split_f32(x_c)
            all_fin = ~x_nf.any(dim=dim, keepdim=True)
            eps_m, eps_er, _, _ = _elem_pow2_split_f32(torch.full_like(nrm_m, eps_f))
            not_clamped = valid & ((exp_nrm > eps_er) | ((exp_nrm == eps_er) & (nrm_m > eps_m)))
            div_ok = all_fin
            eff_nrm_m = torch.where(not_clamped, nrm_m, eps_m)
            eff_nrm_e = torch.where(not_clamped, exp_nrm, eps_er)
            u_raw = torch.where(
                valid & xok, xm / torch.where(div_ok, eff_nrm_m, torch.ones_like(eff_nrm_m)), torch.zeros_like(xm)
            )
            um_c, ue_rc, uok_nzc, _ = _elem_pow2_split_f32(u_raw)
            um = torch.where(not_clamped, um, um_c)
            ue = torch.where(not_clamped, ue, xe - eff_nrm_e + ue_rc)
            uok = torch.where(not_clamped, uok, valid & xok & uok_nzc)
        else:
            uok = torch.zeros_like(uok)
    return torch.where(uok, _ldexp_no_ftz_mps(um, ue), torch.zeros_like(um))


@torch.no_grad()
def _safe_l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    """Zero-sync, `@torch.no_grad()`, `2^E` Sterbenz-Dekker L2 normalization immune to `3e38` overflow and Metal `1e-40` FTZ."""
    orig_dtype = x.dtype
    x_f32 = x if orig_dtype == torch.float32 else x.float()
    eps_f = float(eps)
    rdim = dim if dim >= 0 else (x_f32.ndim + dim)
    did_chunk = False
    if x_f32.numel() > 32768 and x_f32.ndim >= 2:
        candidates = [d for d in range(x_f32.ndim) if d != rdim and x_f32.shape[d] > 1]
        if candidates:
            split_dim = max(candidates, key=lambda d: x_f32.shape[d])
            split_len = x_f32.shape[split_dim]
            slice_elems = max(1, x_f32.numel() // split_len)
            chunk = max(1, 32768 // slice_elems)
            if split_len > chunk:
                did_chunk = True
                u = torch.empty(x_f32.shape, device=x_f32.device, dtype=torch.float32)
                for s in range(0, split_len, chunk):
                    e = min(split_len, s + chunk)
                    cu = _l2_normalize_pow2_chunk(x_f32.narrow(split_dim, s, e - s), rdim, eps_f)
                    u.narrow(split_dim, s, e - s).copy_(cu)
    if not did_chunk:
        u = _l2_normalize_pow2_chunk(x_f32, rdim, eps_f)
    return u if orig_dtype == torch.float32 else u.to(dtype=orig_dtype)


@torch.no_grad()
def _scache_modulate_pow2(
    slots: torch.Tensor,
    w_eff: torch.Tensor,
    z_t: torch.Tensor,
    scale_vec: Optional[torch.Tensor],
    has_scars_bool: torch.Tensor,
    has_z_bool: torch.Tensor,
    scale_val: float,
    use_gate: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused `@torch.no_grad()` `2^E`-scaled `SCache.modulate` immune to `3e38` overflow and Metal MPS subnormal FTZ."""
    orig_dtype = slots.dtype
    N = slots.shape[:-1].numel()
    if N == 0 or slots.shape[-1] == 0:
        return (
            torch.zeros_like(slots),
            torch.zeros_like(slots),
            torch.zeros(slots.shape[:-1], device=slots.device, dtype=orig_dtype),
        )

    D = w_eff.shape[0]
    s_f32 = slots if orig_dtype == torch.float32 else slots.float()
    s_flat = s_f32.reshape(N, D)

    sm, se, sok_nz, _ = _elem_pow2_split_f32(s_flat)
    s_all_fin, _, _, _, _ = _abs_amax_bits_and_pow2_torch(s_flat, dim=-1, keepdim=True)
    w_all_fin, _, _, _, _ = _abs_amax_bits_and_pow2_torch(w_eff, dim=None, keepdim=False)
    sok = sok_nz & s_all_fin

    dm, de, dok = _matmul_k_multiband(
        s_flat, None, s_all_fin & has_scars_bool, w_eff.t(), b_ok=w_all_fin, n_bands_a=6, n_bands_b=6
    )
    delta_f32 = torch.where(dok, _ldexp_no_ftz_mps(dm, de), torch.zeros_like(dm))
    delta_ovf = (dok & (~torch.isfinite(delta_f32))).any(dim=-1, keepdim=True)
    delta_safe = delta_f32.clamp(-_FLT32_MAX_F32, _FLT32_MAX_F32)
    ds_m, ds_e, ds_ok, _ = _elem_pow2_split_f32(delta_safe)
    d_eff_m = torch.where(delta_ovf, ds_m, dm)
    d_eff_e = torch.where(delta_ovf, ds_e, de)
    d_eff_ok = torch.where(delta_ovf, ds_ok, dok)

    if use_gate:
        us_m, us_e, us_ok, _, _, _ = _unit_vec_pow2_f32(s_flat, dim=-1)
        uz_m, uz_e, uz_ok, _, _, _ = _unit_vec_pow2_f32(z_t, dim=-1)
        cos_m, cos_e, cos_ok = _dot_pow2_multiband(
            us_m,
            uz_m.unsqueeze(0),
            dim=-1,
            keepdim=False,
            a_exp=us_e,
            b_exp=uz_e.unsqueeze(0),
            ok_mask=us_ok & uz_ok.unsqueeze(0),
            n_bands=12,
        )
        cos_raw = torch.where(cos_ok, _ldexp_no_ftz_mps(cos_m, cos_e), torch.zeros_like(cos_m))
        aff_f32 = torch.where(has_z_bool, cos_raw, torch.zeros_like(cos_raw))
        gt_m = torch.where(
            has_z_bool,
            torch.where(cos_ok & (cos_m > 0.0), cos_m, torch.zeros_like(cos_m)),
            torch.full_like(cos_m, 0.5),
        ).unsqueeze(-1)
        gt_e = torch.where(has_z_bool, cos_e, torch.ones_like(cos_e)).unsqueeze(-1)
        gt_ok = torch.where(
            has_z_bool,
            cos_ok & (cos_m > 0.0),
            torch.ones((N,), device=s_flat.device, dtype=torch.bool),
        ).unsqueeze(-1)
    else:
        aff_f32 = torch.zeros((N,), device=s_flat.device, dtype=torch.float32)
        gt_m = torch.full((N, 1), 0.5, device=s_flat.device, dtype=torch.float32)
        gt_e = torch.ones((N, 1), device=s_flat.device, dtype=torch.int32)
        gt_ok = torch.ones((N, 1), device=s_flat.device, dtype=torch.bool)

    if scale_vec is not None:
        sv_f32 = scale_vec if scale_vec.dtype == torch.float32 else scale_vec.float()
        sv_flat = sv_f32.reshape(N, 1)
        sv_all_fin = torch.isfinite(sv_flat).all(dim=-1, keepdim=True)
        sv_m, sv_e, sv_ok_nz, _ = _elem_pow2_split_f32(sv_flat)
        sv_ok = sv_ok_nz & sv_all_fin
    else:
        scale_f = float(scale_val)
        m_s, e_s = math.frexp(scale_f) if scale_f != 0.0 else (0.0, 0)
        sv_m = torch.full((N, 1), m_s, device=s_flat.device, dtype=torch.float32)
        sv_e = torch.full((N, 1), e_s, device=s_flat.device, dtype=torch.int32)
        sv_ok = torch.full((N, 1), m_s != 0.0, device=s_flat.device, dtype=torch.bool)

    inj_m, inj_er, inj_ok_nz, _ = _elem_pow2_split_f32(gt_m * sv_m * d_eff_m)
    inj_e = gt_e + sv_e + d_eff_e + inj_er
    inj_ok = has_scars_bool & d_eff_ok & gt_ok & sv_ok & inj_ok_nz

    raw_m, raw_e, raw_ok = _add_pow2_pair_f32(sm, se, sok, inj_m, inj_e, inj_ok)
    raw_sum = torch.where(raw_ok, _ldexp_no_ftz_mps(raw_m, raw_e), torch.zeros_like(raw_m))
    guided_f32 = torch.where(has_scars_bool, raw_sum.clamp(-_FLT32_MAX_F32, _FLT32_MAX_F32), s_flat)

    slots_guided = guided_f32.reshape(slots.shape)
    delta_out = delta_f32.reshape(slots.shape)
    aff_out = aff_f32.reshape(slots.shape[:-1])
    if orig_dtype != torch.float32:
        slots_guided = slots_guided.to(dtype=orig_dtype)
        delta_out = delta_out.to(dtype=orig_dtype)
        aff_out = aff_out.to(dtype=orig_dtype)
    return slots_guided, delta_out, aff_out


class SCache(nn.Module):
    """Módulo Universal de Memória de Cicatriz de Gradiente (Gradient Scar Cache - O(1)).

    Atributos Principais:
        W_scar: Matriz associativa Hebbiana de Fast-Weights [slot_dim, slot_dim].
        z_target: Vetor centróide geométrico do território de vitórias [slot_dim].
        g_target: Bússola consensual de direção de gradientes [slot_dim].
        scars_count: Contador total de cicatrizes consolidadas.
        total_surprise_accum: Acumulador de surpresa temporal (Shannon + Bellman).
    """

    VALID_MODES = ("none", "fast_weights", "dual_gradient", "hybrid")

    def __init__(
        self,
        slot_dim: int = 32,
        num_slots: int = 8,
        mode: str = "hybrid",
        decay: float = 0.995,
        scale: float = 0.15,
        resonance_beta: float = 0.20,
    ) -> None:
        super().__init__()
        assert mode in self.VALID_MODES, f"Modo '{mode}' inválido. Válidos: {self.VALID_MODES}"
        self.slot_dim = int(slot_dim)
        self.num_slots = int(num_slots)
        self.mode = str(mode).lower()
        self.decay = float(decay)
        self.scale = float(scale)
        self.resonance_beta = float(resonance_beta)

        self._batch_scale_override: Optional[torch.Tensor] = None
        self._batch_beta_override: Optional[torch.Tensor] = None
        self._has_scars_host: bool = False

        # Buffers estritamente constantes O(1)
        self.register_buffer("W_scar", torch.zeros(self.slot_dim, self.slot_dim, dtype=torch.float32))
        self.register_buffer("g_target", torch.zeros(self.slot_dim, dtype=torch.float32))
        self.register_buffer("z_target", torch.zeros(self.slot_dim, dtype=torch.float32))
        self.register_buffer("scars_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("total_surprise_accum", torch.zeros((), dtype=torch.float32))

    def sync_host_state(self) -> bool:
        """Sincroniza `_has_scars_host` a partir de `scars_count` (fronteira explícita Class B pós-mutação externa)."""
        self._has_scars_host = int(self.scars_count) > 0
        return self._has_scars_host

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self.sync_host_state()

    def reset_scars(self) -> None:
        """Limpa integralmente a memória de cicatriz para reinício Tabula Rasa limpo."""
        with torch.no_grad():
            self.W_scar.zero_()
            self.g_target.zero_()
            self.z_target.zero_()
            self.scars_count.zero_()
            self.total_surprise_accum.zero_()
            self._has_scars_host = False

    @contextmanager
    def batch_modulation_scope(
        self,
        scale_vec: Optional[torch.Tensor] = None,
        beta_vec: Optional[torch.Tensor] = None,
    ) -> Iterator[None]:
        """Aplica parâmetros estratificados de injeção por elemento do batch (ex: PPO vs Batedores)."""
        prev_scale = self._batch_scale_override
        prev_beta = self._batch_beta_override
        self._batch_scale_override = scale_vec
        self._batch_beta_override = beta_vec
        try:
            yield
        finally:
            self._batch_scale_override = prev_scale
            self._batch_beta_override = prev_beta

    @property
    def memory_bytes(self) -> int:
        """Retorna o consumo estrito de bytes na memória RAM."""
        if self.mode == "none":
            return 0
        if self.mode == "fast_weights":
            return int(self.W_scar.numel() * 4)
        if self.mode == "dual_gradient":
            return int(self.g_target.numel() * 4)
        # Modo hybrid: W_scar (dim^2) + g_target (dim) + z_target (dim)
        return int((self.W_scar.numel() + self.g_target.numel() + self.z_target.numel()) * 4)

    @property
    def has_fast_weights(self) -> bool:
        return self.mode in ("fast_weights", "hybrid")

    @property
    def has_resonance(self) -> bool:
        return self.mode in ("dual_gradient", "hybrid")

    @property
    def scar_norm_tensor(self) -> torch.Tensor:
        """Retorna a norma de Frobenius de W_scar (ou g_target) como tensor no device (0-sync)."""
        if self.has_fast_weights:
            w = self.W_scar if self.W_scar.dtype == torch.float32 else self.W_scar.float()
            return torch.linalg.vector_norm(w)
        g = self.g_target if self.g_target.dtype == torch.float32 else self.g_target.float()
        return torch.linalg.vector_norm(g)

    @property
    def scar_norm(self) -> float:
        """Retorna a norma de Frobenius da matriz associativa W_scar."""
        return float(self.scar_norm_tensor)

    def record_scar(
        self,
        slots: torch.Tensor,
        grad_slots: torch.Tensor,
        surprise: Union[float, torch.Tensor] = 1.0,
        orthogonal_projection: bool = True,
    ) -> None:
        """Acumula a cicatriz sináptica de uma vitória inédita com ponderação de surpresa.

        Args:
            slots: Representação latente dos slots no episódio de vitória [..., num_slots, slot_dim].
            grad_slots: Gradiente de perda nos slots de vitória [..., num_slots, slot_dim].
            surprise: Peso escalar de novidade temporal (Shannon + Bellman). Quando passado
                como `torch.Tensor`, executa o caminho assíncrono GPU zero-sync sem bloqueio
                de host (`_has_scars_host=True` ativa a leitura branchless mascarada no device,
                retornando `(slots, zeros, zeros)` com igualdade exata `slots_guided == slots`
                quando `surprise <= 1e-6`).
            orthogonal_projection: Se True, aplica PCGrad na direção consensual g_target.
        """
        if self.mode == "none" or slots.numel() == 0 or grad_slots.numel() == 0:
            return

        is_surp_tensor = isinstance(surprise, torch.Tensor)
        if not is_surp_tensor:
            surp_f = float(surprise)
            if not math.isfinite(surp_f) or surp_f <= 1e-6:
                return

        with torch.no_grad():
            dev = self.W_scar.device
            dW_pre: Optional[torch.Tensor] = None
            g_cons_pre: Optional[torch.Tensor] = None
            z_cons_pre: Optional[torch.Tensor] = None

            if slots.dim() > 2 and slots.shape[-2] == self.num_slots and self.num_slots > 0:
                z_resh = slots.reshape(-1, self.num_slots, self.slot_dim)
                g_resh = grad_slots.reshape(-1, self.num_slots, self.slot_dim)
                n_seq = z_resh.shape[0]
                n_chunk = max(1, 32768 // max(1, self.num_slots * self.slot_dim))
                if n_seq > n_chunk:
                    z_all_fin = torch.ones((), device=dev, dtype=torch.bool)
                    g_all_fin = torch.ones((), device=dev, dtype=torch.bool)
                    for s in range(0, n_seq, n_chunk):
                        e = min(n_seq, s + n_chunk)
                        z_all_fin = z_all_fin & torch.isfinite(z_resh.narrow(0, s, e - s)).all()
                        g_all_fin = g_all_fin & torch.isfinite(g_resh.narrow(0, s, e - s)).all()
                else:
                    z_all_fin = torch.isfinite(z_resh).all()
                    g_all_fin = torch.isfinite(g_resh).all()
                zm, ze, zok = _sum_pow2_no_ftz_raw(z_resh, dim=0, ok_mask=z_all_fin, n_bands=12)
                gm, ge, gok = _sum_pow2_no_ftz_raw(g_resh, dim=0, ok_mask=g_all_fin, n_bands=12)
                uz_m, uz_e, uz_ok, _, _, _ = _unit_vec_pow2_f32(zm, dim=-1, exp_offset=ze, ok_mask=zok)
                ug_m, ug_e, ug_ok, _, _, _ = _unit_vec_pow2_f32(gm, dim=-1, exp_offset=ge, ok_mask=gok)
                norm_z = torch.where(uz_ok, _ldexp_no_ftz_mps(uz_m, uz_e), torch.zeros_like(uz_m))
                norm_g = torch.where(ug_ok, _ldexp_no_ftz_mps(ug_m, ug_e), torch.zeros_like(ug_m))
                eff_slots = self.num_slots
            elif slots.dim() == 2 and slots.shape[0] == self.num_slots:
                z_slots = slots.float()
                g_slots = grad_slots.float()
                z_all_fin = torch.isfinite(z_slots).all()
                g_all_fin = torch.isfinite(g_slots).all()
                eff_slots = self.num_slots
                norm_z = _safe_l2_normalize(z_slots, dim=-1)
                norm_g = _safe_l2_normalize(g_slots, dim=-1)
            else:
                z_resh = slots.reshape(-1, self.slot_dim)
                g_resh = grad_slots.reshape(-1, self.slot_dim)
                eff_slots = max(1, z_resh.shape[0])
                n_chunk = max(1, 32768 // max(1, self.slot_dim))
                if z_resh.shape[0] > n_chunk:
                    n_rows = z_resh.shape[0]
                    z_all_fin = torch.ones((), device=dev, dtype=torch.bool)
                    g_all_fin = torch.ones((), device=dev, dtype=torch.bool)
                    if self.has_fast_weights:
                        dW_acc = torch.zeros((self.slot_dim, self.slot_dim), device=dev, dtype=torch.float32)
                    if self.has_resonance:
                        g_buf_pre = self.g_target if self.g_target.dtype == torch.float32 else self.g_target.float()
                        is_first_pre = self.scars_count == 0
                        hm_g = torch.zeros((self.slot_dim,), device=dev, dtype=torch.float32)
                        he_g = torch.zeros((self.slot_dim,), device=dev, dtype=torch.int32)
                        hok_g = torch.zeros((self.slot_dim,), device=dev, dtype=torch.bool)
                        lm_g = torch.zeros((self.slot_dim,), device=dev, dtype=torch.float32)
                        le_g = torch.zeros((self.slot_dim,), device=dev, dtype=torch.int32)
                        lok_g = torch.zeros((self.slot_dim,), device=dev, dtype=torch.bool)
                    hm_z = torch.zeros((self.slot_dim,), device=dev, dtype=torch.float32)
                    he_z = torch.zeros((self.slot_dim,), device=dev, dtype=torch.int32)
                    hok_z = torch.zeros((self.slot_dim,), device=dev, dtype=torch.bool)
                    lm_z = torch.zeros((self.slot_dim,), device=dev, dtype=torch.float32)
                    le_z = torch.zeros((self.slot_dim,), device=dev, dtype=torch.int32)
                    lok_z = torch.zeros((self.slot_dim,), device=dev, dtype=torch.bool)
                    for s in range(0, n_rows, n_chunk):
                        e = min(n_rows, s + n_chunk)
                        zc = z_resh.narrow(0, s, e - s).float()
                        gc = g_resh.narrow(0, s, e - s).float()
                        z_all_fin = z_all_fin & torch.isfinite(zc).all()
                        g_all_fin = g_all_fin & torch.isfinite(gc).all()
                        nzc = _safe_l2_normalize(zc, dim=-1)
                        ngc = _safe_l2_normalize(gc, dim=-1)
                        if self.has_fast_weights:
                            dW_acc.add_(torch.matmul(ngc.t(), nzc))
                        czm, cze, czok = _sum_pow2_no_ftz_raw(nzc, dim=0, n_bands=6)
                        hm_z, he_z, hok_z, lm_z, le_z, lok_z = _accum_pow2_hi_lo_f32(
                            hm_z, he_z, hok_z, lm_z, le_z, lok_z, czm, cze, czok
                        )
                        if self.has_resonance:
                            if orthogonal_projection:
                                gp_c = project_conflicting_gradients_per_slot(
                                    ngc, g_buf_pre.unsqueeze(0).expand_as(ngc)
                                )
                                gp_c = torch.where(is_first_pre, ngc, gp_c)
                            else:
                                gp_c = ngc
                            cgm, cge, cgok = _sum_pow2_no_ftz_raw(gp_c, dim=0, n_bands=6)
                            hm_g, he_g, hok_g, lm_g, le_g, lok_g = _accum_pow2_hi_lo_f32(
                                hm_g, he_g, hok_g, lm_g, le_g, lok_g, cgm, cge, cgok
                            )
                    if self.has_fast_weights:
                        dW_pre = dW_acc / float(max(1, eff_slots))
                    zm_f, ze_f, zok_f = _add_pow2_pair_f32(hm_z, he_z, hok_z, lm_z, le_z, lok_z)
                    z_cons_pre = torch.where(zok_f, _ldexp_no_ftz_mps(zm_f, ze_f), torch.zeros_like(zm_f))
                    if self.has_resonance:
                        gm_f, ge_f, gok_f = _add_pow2_pair_f32(hm_g, he_g, hok_g, lm_g, le_g, lok_g)
                        g_cons_pre = torch.where(gok_f, _ldexp_no_ftz_mps(gm_f, ge_f), torch.zeros_like(gm_f))
                    norm_z = torch.empty((0, self.slot_dim), device=dev, dtype=torch.float32)
                    norm_g = norm_z
                else:
                    z_slots = z_resh.float()
                    g_slots = g_resh.float()
                    z_all_fin = torch.isfinite(z_slots).all()
                    g_all_fin = torch.isfinite(g_slots).all()
                    norm_z = _safe_l2_normalize(z_slots, dim=-1)
                    norm_g = _safe_l2_normalize(g_slots, dim=-1)

            # Taxa adaptativa do EMA Convexo (0-sync, NaN/Inf-proof)
            base_rate = max(5e-4, min(0.05, 1.0 - float(self.decay)))
            is_first_mask = self.scars_count == 0
            is_first_f = is_first_mask.to(dtype=torch.float32)
            inputs_fin = z_all_fin & g_all_fin
            if is_surp_tensor:
                raw_surp = surprise.detach().to(device=dev, dtype=torch.float32).reshape(())
                is_fin_surp = torch.isfinite(raw_surp)
                surp_t = torch.where(is_fin_surp, raw_surp, torch.zeros_like(raw_surp))
                active_bool = is_fin_surp & (surp_t > 1e-6) & inputs_fin
                active_surp = active_bool.to(dtype=torch.float32)
                surp_factor_t = surp_t.clamp(0.05, 5.0) / 2.5
                eta_rest_t = (base_rate * surp_factor_t).clamp(max=0.05)
                eta_t = (is_first_f + (1.0 - is_first_f) * eta_rest_t) * active_surp
                inc_count = active_bool.to(dtype=torch.long)
                inc_surp = torch.where(active_bool, surp_t, torch.zeros_like(surp_t))
            else:
                surp_f = float(surprise)
                active_bool = inputs_fin
                active_surp = active_bool.to(dtype=torch.float32)
                surp_factor = min(max(surp_f, 0.05), 5.0) / 2.5
                eta_rest = min(0.05, base_rate * surp_factor)
                eta_t = (is_first_f + (1.0 - is_first_f) * eta_rest) * active_surp
                inc_count = active_bool.to(dtype=torch.long)
                inc_surp = torch.where(active_bool, torch.full_like(eta_t, surp_f), torch.zeros_like(eta_t))

            if self.has_fast_weights:
                dW = dW_pre if dW_pre is not None else hebbian_outer_product(norm_g, norm_z, num_slots=eff_slots)
                w_buf = self.W_scar if self.W_scar.dtype == torch.float32 else self.W_scar.float()
                w_next = (w_buf * (1.0 - eta_t) + dW * eta_t).to(dtype=self.W_scar.dtype)
                self.W_scar.copy_(torch.where(active_bool, w_next, self.W_scar))

            if self.has_resonance:
                g_buf = self.g_target if self.g_target.dtype == torch.float32 else self.g_target.float()
                if g_cons_pre is not None:
                    norm_g_c = _safe_l2_normalize(g_cons_pre, dim=-1)
                elif norm_g.shape[0] == 1:
                    if orthogonal_projection:
                        g_proj = project_conflicting_gradients_per_slot(
                            norm_g, g_buf.unsqueeze(0).expand_as(norm_g)
                        )
                        norm_g_c = torch.where(is_first_mask, norm_g[0], _safe_l2_normalize(g_proj[0], dim=-1))
                    else:
                        norm_g_c = norm_g[0]
                else:
                    if orthogonal_projection:
                        g_proj = project_conflicting_gradients_per_slot(
                            norm_g, g_buf.unsqueeze(0).expand_as(norm_g)
                        )
                        g_proj = torch.where(is_first_mask, norm_g, g_proj)
                    else:
                        g_proj = norm_g
                    g_consensus = _sum_pow2_no_ftz(g_proj, dim=0, n_bands=6)
                    norm_g_c = _safe_l2_normalize(g_consensus, dim=-1)
                g_next = (g_buf * (1.0 - eta_t) + norm_g_c * eta_t).to(dtype=self.g_target.dtype)
                self.g_target.copy_(torch.where(active_bool, g_next, self.g_target))

            # Atualiza o centróide do manifold z_target
            z_buf = self.z_target if self.z_target.dtype == torch.float32 else self.z_target.float()
            if z_cons_pre is not None:
                norm_z_c = _safe_l2_normalize(z_cons_pre, dim=-1)
            elif norm_z.shape[0] == 1:
                norm_z_c = norm_z[0]
            else:
                z_consensus = _sum_pow2_no_ftz(norm_z, dim=0, n_bands=6)
                norm_z_c = _safe_l2_normalize(z_consensus, dim=-1)
            z_next = (z_buf * (1.0 - eta_t) + norm_z_c * eta_t).to(dtype=self.z_target.dtype)
            self.z_target.copy_(torch.where(active_bool, z_next, self.z_target))

            self.scars_count.add_(inc_count)
            self.total_surprise_accum.add_(inc_surp.to(dtype=self.total_surprise_accum.dtype))
            self._has_scars_host = True

    @torch.no_grad()
    def modulate(
        self,
        slots: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Aplica a modulação Hebbiana Fast-Weights condicionada ao Gating de Manifold (`@torch.no_grad()`)."""
        if not self.has_fast_weights or not self._has_scars_host:
            return slots.detach(), None, None

        has_scars_bool = self.scars_count > 0
        w_eff = self.W_scar if self.W_scar.dtype == torch.float32 else self.W_scar.float()
        z_t = self.z_target if self.z_target.dtype == torch.float32 else self.z_target.float()

        scale_vec: Optional[torch.Tensor] = None
        if (
            self._batch_scale_override is not None
            and slots.dim() >= 2
            and slots.shape[0] == self._batch_scale_override.shape[0]
        ):
            scale_vec = (
                self._batch_scale_override.to(device=slots.device, dtype=torch.float32)
                .view(slots.shape[0], *([1] * (slots.dim() - 1)))
                .expand(*slots.shape[:-1], 1)
            )

        use_gate = self.mode == "hybrid"
        if use_gate:
            _, z_pos_fin, _, _, _ = _abs_amax_bits_and_pow2_torch(z_t, dim=-1, keepdim=True)
            z_norm = torch.linalg.vector_norm(z_t)
            has_z_bool = z_pos_fin.reshape(()) & (z_norm > 1e-6) & has_scars_bool
        else:
            has_z_bool = torch.zeros((), device=slots.device, dtype=torch.bool)

        slots_guided, delta, aff_out = _scache_modulate_pow2(
            slots, w_eff, z_t, scale_vec, has_scars_bool, has_z_bool, float(self.scale), use_gate
        )
        affinity = aff_out if use_gate else None
        return slots_guided, delta, affinity

    @staticmethod
    @torch.no_grad()
    def _align_resonance(
        target: torch.Tensor,
        resonance: torch.Tensor,
        num_slots: Optional[int] = None,
    ) -> torch.Tensor:
        """Alinha `resonance` ao shape de `target` sem colapsar dimensões de batch."""
        res = resonance.to(device=target.device, dtype=target.dtype)
        if res.dim() == 0:
            return torch.clamp(res, -1.0, 1.0)

        if num_slots is not None and num_slots > 1 and res.dim() >= 2 and res.shape[-1] == num_slots:
            res = res.mean(dim=-1)

        target_prefix = target.shape[:-1]
        match_k = 0
        max_k = min(res.dim(), len(target_prefix))
        while match_k < max_k and res.shape[match_k] == target_prefix[match_k]:
            match_k += 1

        if res.dim() > match_k:
            res = res.mean(dim=tuple(range(match_k, res.dim())))

        while res.dim() < target.dim():
            res = res.unsqueeze(-1)
        return torch.clamp(res, -1.0, 1.0)

    @torch.no_grad()
    def compute_resonance(self, delta_slots: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Calcula a similaridade direcional analítica entre o passo atual e a bússola g_target."""
        if delta_slots is None:
            return None
        if not self.has_resonance or not self._has_scars_host:
            return torch.zeros(delta_slots.shape[:-1], device=delta_slots.device, dtype=delta_slots.dtype)

        orig_dtype = delta_slots.dtype
        g_t = self.g_target if self.g_target.dtype == torch.float32 else self.g_target.float()
        d_f32 = delta_slots if orig_dtype == torch.float32 else delta_slots.float()
        norm_target = _safe_l2_normalize(g_t, dim=-1)
        norm_delta = _safe_l2_normalize(d_f32, dim=-1)
        rm, re, rok = _dot_pow2_multiband(
            norm_delta, norm_target, dim=-1, keepdim=False, n_bands=12
        )
        res_raw = torch.where(rok, _ldexp_no_ftz_mps(rm, re), torch.zeros_like(rm))
        res_f32 = torch.where(
            self.scars_count > 0,
            res_raw,
            torch.zeros(delta_slots.shape[:-1], device=delta_slots.device, dtype=torch.float32),
        )
        return res_f32 if orig_dtype == torch.float32 else res_f32.to(dtype=orig_dtype)

    @torch.no_grad()
    def modulate_logits(
        self,
        logits: torch.Tensor,
        resonance: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Modula a nitidez/temperatura da distribuição de logits com base na ressonância."""
        if not self.has_resonance or not self._has_scars_host or resonance is None:
            return logits.detach()

        clamped_res = self._align_resonance(logits, resonance, num_slots=self.num_slots)

        eff_beta: Any = self.resonance_beta
        if (
            self._batch_beta_override is not None
            and logits.dim() >= 2
            and logits.shape[0] == self._batch_beta_override.shape[0]
        ):
            eff_beta = self._batch_beta_override.to(device=logits.device, dtype=logits.dtype).view(
                logits.shape[0], *([1] * (logits.dim() - 1))
            )

        scale_factor = 1.0 + eff_beta * clamped_res
        return torch.where(self.scars_count > 0, logits * scale_factor, logits)

    @torch.no_grad()
    def modulate_scale(
        self,
        scale: torch.Tensor,
        resonance: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Modula a dispersão (sigma) de distribuições contínuas de forma simétrica."""
        if not self.has_resonance or not self._has_scars_host or resonance is None:
            return scale.detach()

        clamped_res = self._align_resonance(scale, resonance, num_slots=self.num_slots)

        eff_beta: Any = self.resonance_beta
        if (
            self._batch_beta_override is not None
            and scale.dim() >= 2
            and scale.shape[0] == self._batch_beta_override.shape[0]
        ):
            eff_beta = self._batch_beta_override.to(device=scale.device, dtype=scale.dtype).view(
                scale.shape[0], *([1] * (scale.dim() - 1))
            )

        modulated = (scale * torch.exp(-eff_beta * clamped_res)).clamp(min=1e-5)
        return torch.where(self.scars_count > 0, modulated, scale)


# Alias de conveniência
GradientScarMemory = SCache

"""Isometric Geodesic Expansion (`Edge -> Core`) & Live `KalmanBusState` Handoff (`v9.1-Elastic`).

Proves and implements Function-Preserving Isometric Hyperspherical Expansion:
  - Given ANY trained `ScarField-Edge` engine `(d_form_0, d_world_0, d_bus_0, ...)` (either live in RAM
    or cold-loaded from `.sfield.scar`), embeds it into a larger `ScarField-Core` configuration
    `(d_form_1, d_world_1, d_bus_1, ...)` (`d_1 >= d_0`) such that:
      1. Equatorial State Embedding (`S^{d_0-1} x {0} subset S^{d_1-1}`): Because `ScarField` uses exact
         `L2` unit-sphere projection WITHOUT `RMSNorm`, `||[h_0, 0]||_2 == ||h_0||_2 == 1.000000`.
      2. Exact `E_8` + Ternary Equator Scaling (`sqrt(I_0 / I_1)`): Placing norm `sqrt(I_0 / I_1)` on
         the active `64D` equatorial blocks and orthonormal Stiefel energy `sqrt(1 - I_0 / I_1)` on the
         orthogonal complement cancels `sqrt(I_1)` in both Conway-Sloane `E_8` encoding and `0.68 * RMS`
         ternary quantization, preserving exact `E_8` codewords and ternary trits on aligned blocks
          WHILE immediately backpropagating full-rank non-zero gradients into the new dimensions on `step = 1`!
      3. Asymmetric Lie-Algebra Saddle-Breaker on Extra Cycles (`U != 0, V = 0`): Extra symplectic
         macro-cycles initialize with Stiefel `U` and vacuum `V = 0` (`U V^T - V U^T == 0` -> exact
         identity `Phi_0(h) == h` at `step = 0` and non-zero `dL/dV != 0` at `step = 1`).
      4. Zero Matryoshka Tax After Expansion: Once expanded, all coordinates mix freely without
         triangular masks (`0%` structural capacity tax on `ScarField-Core`).
"""

from __future__ import annotations

import array
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from scar_codec.core import BiorthogonalObliqueProjector
from scar_field.cayley_geodesic import (
    HorizonCulledSymplecticGenerator,
    ReversibleSymplecticCayleyFlow,
    _biorth_uv_gauge_fwd,
)
from scar_field.elastic_mos import MoSGeodesicDomainBank
from scar_field.e8_lattice import (
    E8SphericalLinear,
    PackedE8TernaryMatrix,
    build_harmonic_unit_frame,
    fwht64_rademacher,
    pack_ternary_2bit,
    project_rows_to_unit_sphere,
    quantize_ternary_pure,
    svd_reduced_safe,
    unpack_ternary_2bit,
)
from scar_field.engine import ScarFieldConfig, ScarFieldEngine
from scar_field.harmonic_native_learning import (
    ReversibleBlockCayleyHarmonicMixer,
    UnifiedVoronoiVernierE8Updater,
    _pack_signed_i4_nibbles,
)
from scar_field.multihop_v10 import BipartiteSphericalCapMixer
from scar_field.proper_time_bus import (
    ChannelSelectiveKalmanScarBus,
    KalmanBusState,
    biorthogonal_shock_bank_insert_step_,
)


def _long_list_to_dev(vals: Sequence[int], dev: torch.device) -> torch.Tensor:
    if not vals:
        return torch.zeros((0,), dtype=torch.long, device=dev)
    return torch.frombuffer(bytearray(array.array("q", [int(x) for x in vals]).tobytes()), dtype=torch.long).to(dev)


def _bool_list_to_dev(vals: Sequence[bool], dev: torch.device) -> torch.Tensor:
    if not vals:
        return torch.zeros((0,), dtype=torch.bool, device=dev)
    return torch.frombuffer(bytearray(1 if v else 0 for v in vals), dtype=torch.bool).to(dev)


def _rand_unit_rows(rows: int, cols: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    return build_harmonic_unit_frame(rows, cols, device=device, dtype=torch.float32, generator=gen)


def _get_active_subvoronoi_updater(mod: E8SphericalLinear) -> Optional[UnifiedVoronoiVernierE8Updater]:
    crystal_src: E8SphericalLinear = getattr(mod, "_shared_crystal_source", None) or mod
    upd_ref = getattr(mod, "_fast_plasticity_updater_ref", None) or getattr(
        crystal_src, "_fast_plasticity_updater_ref", None
    )
    upd = upd_ref() if callable(upd_ref) else upd_ref
    if isinstance(upd, UnifiedVoronoiVernierE8Updater):
        return upd
    return None


@torch.no_grad()
def _install_preserved_subvoronoi_updater_(
    dst_mod: E8SphericalLinear,
    src_upd: UnifiedVoronoiVernierE8Updater,
    dst_vor: torch.Tensor,
    dst_gam_dev: torch.Tensor,
    dst_bp: Optional[torch.Tensor] = None,
    dst_ap: Optional[torch.Tensor] = None,
) -> UnifiedVoronoiVernierE8Updater:
    object.__setattr__(
        dst_mod,
        "_preserved_subvoronoi_state",
        (dst_vor, int(src_upd.vernier_bits), dst_gam_dev, dst_bp, dst_ap),
    )
    dst_upd = UnifiedVoronoiVernierE8Updater(
        dst_mod,
        vernier_bits=src_upd.vernier_bits,
        fast_scar_rank=int(src_upd.fast_scar_rank),
        ema_alpha=float(src_upd.ema_alpha),
        ridge=float(src_upd.ridge),
        tile_rows=int(src_upd.tile_rows),
        batch_tiles=int(src_upd.batch_tiles),
        forward_mode=src_upd.forward_mode,
        flush_mode=src_upd.flush_mode,
        progressive_flush_beta=float(src_upd.progressive_flush_beta),
    )
    object.__setattr__(dst_mod, "_owned_subvoronoi_updater", dst_upd)
    return dst_upd


@torch.no_grad()
def _pack_vernier_tensor(res_rot: torch.Tensor, vernier_bits: int) -> torch.Tensor:
    if int(vernier_bits) == 4:
        q = torch.round(res_rot / UnifiedVoronoiVernierE8Updater.VORONOI_DELTA_4BIT).clamp(-8.0, 7.0).to(torch.int8)
        return _pack_signed_i4_nibbles(q)
    return torch.round(res_rot / UnifiedVoronoiVernierE8Updater.VORONOI_DELTA_8BIT).clamp(-127.0, 127.0).to(torch.int8).contiguous()


@torch.no_grad()
def _extract_e8_expansion_state(
    mod: E8SphericalLinear,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    bool,
]:
    """Extracts `(w_unit, w_eq_uninflated, q_rot_pre, a_u, b_u, tau_t, gam_t, is_packed)`."""
    sqrt_i = math.sqrt(float(mod.in_features))
    crystal_src: E8SphericalLinear = getattr(mod, "_shared_crystal_source", None) or mod
    upd = _get_active_subvoronoi_updater(mod)
    dev_m = crystal_src.signs.device

    def _extract_scars(
        a_pk: Optional[torch.Tensor], b_pk: Optional[torch.Tensor], pk_gam_t: torch.Tensor
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        if mod.scar_rank <= 0:
            return None, None, pk_gam_t.new_zeros(())
        if mod.a_scar is not None and mod.b_scar is not None and mod.gamma_scar is not None:
            return (
                project_rows_to_unit_sphere(mod.a_scar.detach().float()),
                project_rows_to_unit_sphere(mod.b_scar.detach().float()),
                mod.gamma_scar.detach().float().reshape(()),
            )
        if crystal_src.a_scar is not None and crystal_src.b_scar is not None and crystal_src.gamma_scar is not None:
            return (
                project_rows_to_unit_sphere(crystal_src.a_scar.detach().float()),
                project_rows_to_unit_sphere(crystal_src.b_scar.detach().float()),
                crystal_src.gamma_scar.detach().float().reshape(()),
            )
        if a_pk is not None and b_pk is not None and a_pk.numel() > 0 and b_pk.numel() > 0:
            return (
                project_rows_to_unit_sphere(unpack_ternary_2bit(a_pk).reshape(mod.scar_rank, mod.in_features)),
                project_rows_to_unit_sphere(unpack_ternary_2bit(b_pk).reshape(mod.out_features, mod.scar_rank)),
                pk_gam_t.detach().float().reshape(()),
            )
        return None, None, pk_gam_t.new_zeros(())

    if crystal_src._frozen_packed is not None:
        pk = crystal_src._frozen_packed
        dev = crystal_src.signs.device
        lut = crystal_src.lut_e8.to(dev).float()
        c_t, a_pk, b_pk = pk.resolved_tensors(dev)
        tau_pk_t, gam_pk_t = pk.resolved_scalar_tensors(dev)
        q_rot_pre = lut[c_t.long()].reshape(mod.out_features, mod.in_features)
        w_eq_uninflated = fwht64_rademacher(q_rot_pre / sqrt_i, mod.signs.to(dev), inverse=True)
        if upd is not None and upd._uses_subvoronoi_forward:
            o_tot = mod.out_features
            chunk_r = upd.tile_rows * upd.batch_tiles
            signs_d = mod.signs.to(dev)
            v_del = upd._v_delta
            if upd.vor_u8_or_i8.device != dev:
                vor_d = upd.vor_u8_or_i8.to(dev)
            else:
                vor_d = upd.vor_u8_or_i8
            for r0 in range(0, o_tot, chunk_r):
                r1 = min(o_tot, r0 + chunk_r)
                sl = vor_d[r0:r1]
                if upd.vernier_bits == 4:
                    from scar_field.harmonic_native_learning import _unpack_signed_i4_nibbles

                    q_i16 = _unpack_signed_i4_nibbles(sl).to(torch.int16)
                else:
                    q_i16 = sl.to(torch.int16)
                w_eq_uninflated[r0:r1] = w_eq_uninflated[r0:r1] + fwht64_rademacher(
                    (q_i16.float() * v_del) / sqrt_i, signs_d, inverse=True
                )
        fast_ba = getattr(mod, "_fast_plasticity_ba", None)
        if fast_ba is not None and fast_ba[0].numel() > 0:
            w_eq_uninflated = w_eq_uninflated + (
                fast_ba[0].detach().to(dev).float() @ fast_ba[1].detach().to(dev).float()
            )
        elif upd is not None and upd.fast_scar_rank > 0 and upd.bp_f16 is not None and upd.ap_f16 is not None:
            w_eq_uninflated = w_eq_uninflated + (
                upd.bp_f16.detach().to(dev).float() @ upd.ap_f16.detach().to(dev).float()
            )
        w_unit = project_rows_to_unit_sphere(w_eq_uninflated)
        tau_t = (
            crystal_src.tau_base.detach().float().to(dev).reshape(())
            if crystal_src.tau_base is not None
            else tau_pk_t.detach().float().to(dev).reshape(())
        )
        gam_pk_t_eff = (
            upd._gamma_scar_dev.detach().float().to(dev).reshape(())
            if upd is not None
            else gam_pk_t.detach().float().to(dev).reshape(())
        )
        a_u, b_u, gam_t = _extract_scars(a_pk, b_pk, gam_pk_t_eff)
        return w_unit, w_eq_uninflated, q_rot_pre, a_u, b_u, tau_t, gam_t, True

    assert crystal_src.weight_sphere is not None and crystal_src.tau_base is not None
    w_unit = project_rows_to_unit_sphere(crystal_src.weight_sphere.detach().float())
    a_u, b_u, gam_t = _extract_scars(None, None, torch.zeros((), dtype=torch.float32, device=dev_m))
    return w_unit, w_unit, None, a_u, b_u, crystal_src.tau_base.detach().float().reshape(()), gam_t, False


@torch.no_grad()
def _extract_effective_e8_components(
    mod: E8SphericalLinear,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Extracts `(w_unit_std [O, I], a_unit [r, I], b_unit [O, r], tau_t, gam_t)` from live or mmap `mod`."""
    w_unit, _, _, a_u, b_u, tau_t, gam_t, _ = _extract_e8_expansion_state(mod)
    return w_unit, a_u, b_u, tau_t, gam_t


@torch.no_grad()
def _invalidate_e8_caches_(mod: E8SphericalLinear) -> None:
    mod._cached_q_key = None
    mod._cached_w_q_rot = None
    mod._cached_w_q_rot_bf16 = None
    mod._cached_nograd_key = None
    mod._cached_a_t = None
    mod._cached_b_t = None


@torch.no_grad()
def expand_e8_linear_isometric_(
    src_mod: E8SphericalLinear,
    dst_mod: E8SphericalLinear,
    out_map: Sequence[Tuple[int, int]],
    in_block_map: Sequence[Tuple[int, int]],
    gen: torch.Generator,
    zero_output_rows: Optional[Sequence[int]] = None,
    in_col_map: Optional[Sequence[Tuple[int, int]]] = None,
) -> None:
    """Embeds `src_mod [O_0, I_0]` into `dst_mod [O_1, I_1]` preserving equatorial forward action & waking `I_1 \\ I_0`."""
    dev = dst_mod.weight_sphere.device if dst_mod.weight_sphere is not None else dst_mod.signs.device
    o0, i0 = src_mod.out_features, src_mod.in_features
    o1, i1 = dst_mod.out_features, dst_mod.in_features
    if i1 < i0 or o1 < o0:
        raise ValueError(f"Destination E8 ({o1}, {i1}) must be >= source ({o0}, {i0})")

    w_u0, w_eq0_uninfl, q_rot0_pre, a_u0, b_u0, tau0_t, gam0_t, is_packed = _extract_e8_expansion_state(src_mod)
    w_u0 = w_u0.to(dev)
    w_eq0_uninfl = w_eq0_uninfl.to(dev)
    tau0_d = tau0_t.to(device=dev, dtype=torch.float32).reshape(())
    gam0_d = gam0_t.to(device=dev, dtype=torch.float32).reshape(())

    if in_col_map is not None:
        col_pairs = list(in_col_map)
    else:
        col_pairs = [(64 * b_s + j, 64 * b_d + j) for b_s, b_d in in_block_map for j in range(64)]

    src_cols_list = [c_s for c_s, _ in col_pairs]
    dst_cols_list = [c_d for _, c_d in col_pairs]
    dst_col_set = set(dst_cols_list)
    unmapped_dst_cols = [c for c in range(i1) if c not in dst_col_set]

    n_blk1 = i1 // 64
    touched_dst_blocks = {c_d // 64 for c_d in dst_cols_list}
    unmapped_dst_blocks = [b for b in range(n_blk1) if b not in touched_dst_blocks]

    # Identify exact aligned 64D blocks (`64*b + j -> 64*b + j` for all `j = 0..63`)
    pair_dict = dict(col_pairs)
    exact_aligned_blocks = set()
    for b in range(min(i0, i1) // 64):
        if all(pair_dict.get(64 * b + j, -1) == (64 * b + j) for j in range(64)):
            exact_aligned_blocks.add(b)
    has_shifted_block = len(col_pairs) != 64 * len(exact_aligned_blocks)

    active_cols_count = len(col_pairs)
    comp_cols_count = len(unmapped_dst_cols)

    crystal_src: E8SphericalLinear = getattr(src_mod, "_shared_crystal_source", None) or src_mod
    upd_src = _get_active_subvoronoi_updater(src_mod)
    if is_packed and crystal_src._frozen_packed is not None and comp_cols_count == 0 and not has_shifted_block:
        pk_s = crystal_src._frozen_packed
        c_u8_s, _, _ = pk_s.resolved_tensors(dev)
        dst_codes = torch.zeros((o1, i1 // 8), dtype=torch.uint8, device=dev)
        mapped_o_set = {o_d for _, o_d in out_map}
        zero_o_set = set(zero_output_rows or [])
        free_o = [o for o in range(o1) if (o not in mapped_o_set and o not in zero_o_set)]
        if free_o:
            w_free = _rand_unit_rows(len(free_o), i1, gen, dev)
            w_free_rot = fwht64_rademacher(w_free, dst_mod.signs.to(dev), inverse=False) * math.sqrt(float(i1))
            free_codes = dst_mod._assign_e8_codes(w_free_rot).to(torch.uint8).to(dev)
            for idx_f, o_f in enumerate(free_o):
                dst_codes[o_f] = free_codes[idx_f]
        for o_s, o_d in out_map:
            dst_codes[o_d] = c_u8_s[o_s]

        r0 = src_mod.scar_rank
        r1 = dst_mod.scar_rank
        has_src_scar_pk = bool(r0 > 0 and a_u0 is not None and b_u0 is not None)
        if r1 > 0:
            if has_src_scar_pk and a_u0 is not None and b_u0 is not None:
                r_copy = min(r0, r1)
                _, a_i8_0 = quantize_ternary_pure(a_u0.to(dev))
                _, b_i8_0 = quantize_ternary_pure(b_u0.to(dev))
                a_i8_1 = torch.zeros((r1, i1), dtype=torch.int8, device=dev)
                a_i8_1[:r_copy] = a_i8_0[:r_copy]
                if r1 > r_copy:
                    _, a_ext_i8 = quantize_ternary_pure(_rand_unit_rows(r1 - r_copy, i1, gen, dev))
                    a_i8_1[r_copy:] = a_ext_i8
                b_i8_1 = torch.zeros((o1, r1), dtype=torch.int8, device=dev)
                for o_s, o_d in out_map:
                    b_i8_1[o_d, :r_copy] = b_i8_0[o_s, :r_copy]
                if free_o and r1 > r_copy:
                    _, b_free_i8 = quantize_ternary_pure(_rand_unit_rows(len(free_o), r1 - r_copy, gen, dev))
                    for idx_f, o_f in enumerate(free_o):
                        b_i8_1[o_f, r_copy:] = b_free_i8[idx_f]
                a_pk_dst = pack_ternary_2bit(a_i8_1)
                b_pk_dst = pack_ternary_2bit(b_i8_1)
                gam_dst_t = gam0_d * math.sqrt(float(i1 * r1) / float(max(1, active_cols_count * r_copy)))
            else:
                a_pk_dst = pack_ternary_2bit(torch.zeros((r1, i1), dtype=torch.int8, device=dev))
                b_pk_dst = pack_ternary_2bit(torch.zeros((o1, r1), dtype=torch.int8, device=dev))
                gam_dst_t = gam0_d.new_zeros(())
        else:
            a_pk_dst = torch.zeros((0, i1 // 4), dtype=torch.uint8, device=dev)
            b_pk_dst = torch.zeros((o1, 0), dtype=torch.uint8, device=dev)
            gam_dst_t = gam0_d.new_zeros(())

        if dev.type == "cpu":
            pk_dst_obj = PackedE8TernaryMatrix(
                out_features=o1,
                in_features=i1,
                scar_rank=r1,
                codes_u8=dst_codes.cpu(),
                a_tern_packed=a_pk_dst.cpu(),
                b_tern_packed=b_pk_dst.cpu(),
                tau_base=float(tau0_d.item()),
                gamma_scar=float(gam_dst_t.item()),
            )
        else:
            pk_dst_obj = PackedE8TernaryMatrix(
                out_features=o1,
                in_features=i1,
                scar_rank=r1,
                codes_u8=dst_codes,
                a_tern_packed=a_pk_dst,
                b_tern_packed=b_pk_dst,
                tau_base=0.0,
                gamma_scar=0.0,
            )
            pk_dst_obj._tau_dev_override = tau0_d.detach().clone()
            pk_dst_obj._gamma_dev_override = gam_dst_t.detach().clone()
        dst_mod.load_frozen_packed(pk_dst_obj)
        if upd_src is not None and upd_src._uses_subvoronoi_forward:
            if upd_src.vernier_bits == 4:
                dst_vor = torch.full((o1, i1 // 2), 0x88, dtype=torch.uint8, device=dev)
            else:
                dst_vor = torch.zeros((o1, i1), dtype=torch.int8, device=dev)
            vor_s = upd_src.vor_u8_or_i8.detach().to(dev)
            for o_s, o_d in out_map:
                dst_vor[o_d] = vor_s[o_s]
            dst_bp: Optional[torch.Tensor] = None
            dst_ap: Optional[torch.Tensor] = None
            if upd_src.fast_scar_rank > 0 and upd_src.bp_f16 is not None and upd_src.ap_f16 is not None:
                dst_bp = torch.zeros((o1, upd_src.fast_scar_rank), dtype=torch.float16, device=dev)
                bp_s = upd_src.bp_f16.detach().to(dev)
                for o_s, o_d in out_map:
                    dst_bp[o_d] = bp_s[o_s]
                dst_ap = upd_src.ap_f16.detach().to(dev).clone()
            dst_gam = gam_dst_t.detach().to(dev, dtype=torch.float32).reshape(())
            _install_preserved_subvoronoi_updater_(dst_mod, upd_src, dst_vor, dst_gam, dst_bp, dst_ap)
        else:
            fast_ba = getattr(src_mod, "_fast_plasticity_ba", None)
            if fast_ba is not None and fast_ba[0].numel() > 0:
                bp_s = fast_ba[0].detach().to(dev)
                dst_bp_only = torch.zeros((o1, bp_s.shape[1]), dtype=bp_s.dtype, device=dev)
                for o_s, o_d in out_map:
                    dst_bp_only[o_d] = bp_s[o_s]
                object.__setattr__(dst_mod, "_fast_plasticity_ba", (dst_bp_only, fast_ba[1].detach().to(dev).clone()))
        _invalidate_e8_caches_(dst_mod)
        return

    assert dst_mod.weight_sphere is not None and dst_mod.tau_base is not None

    alpha_in = math.sqrt(float(active_cols_count) / float(i1))
    beta_in = math.sqrt(max(0.0, 1.0 - float(active_cols_count) / float(i1)))

    w_new = _rand_unit_rows(o1, i1, gen, dev)
    comp_noise = _rand_unit_rows(len(out_map), max(1, comp_cols_count), gen, dev) if comp_cols_count > 0 else None

    sqrt_i0 = math.sqrt(float(i0))
    if is_packed and q_rot0_pre is not None:
        w_q_rot0 = q_rot0_pre.to(dev)
        w_q_std0_unit = w_eq0_uninfl
    else:
        w_rot0 = fwht64_rademacher(w_u0, src_mod.signs.to(dev), inverse=False) * sqrt_i0
        _, w_q_rot0, _ = src_mod._assign_e8_codes_and_dequant(w_rot0, need_codes=False, need_dequant=True)
        assert w_q_rot0 is not None
        w_q_std0_unit = fwht64_rademacher((w_q_rot0.to(dev) / sqrt_i0), src_mod.signs.to(dev), inverse=True)

    w_q_std0_row_unit = w_q_std0_unit if (is_packed or comp_cols_count > 0) else project_rows_to_unit_sphere(w_q_std0_unit)
    has_src_scar = bool(src_mod.scar_rank > 0 and a_u0 is not None and b_u0 is not None)
    w_base0 = tau0_d * w_q_std0_unit
    w_actual0 = w_base0
    if has_src_scar and a_u0 is not None and b_u0 is not None:
        _, a_i8_0 = quantize_ternary_pure(a_u0.to(dev))
        _, b_i8_0 = quantize_ternary_pure(b_u0.to(dev))
        w_actual0 = w_actual0 + (gam0_d / math.sqrt(float(i0 * max(1, src_mod.scar_rank)))) * (
            b_i8_0.float() @ a_i8_0.float()
        )

    tau0_sign_t = torch.where(tau0_d < 0.0, -1.0, 1.0)
    tau0_abs_t = tau0_d.abs()
    if is_packed or comp_cols_count > 0:
        w_actual0_row_unit = tau0_sign_t * torch.where(
            tau0_abs_t > 1e-12,
            w_actual0 / tau0_abs_t.clamp(min=1e-12),
            project_rows_to_unit_sphere(w_actual0),
        )
    else:
        w_actual0_row_unit = tau0_sign_t * project_rows_to_unit_sphere(w_actual0)

    src_c_t = _long_list_to_dev(src_cols_list, dev)
    dst_c_t = _long_list_to_dev(dst_cols_list, dev)
    unmap_c_t = _long_list_to_dev(unmapped_dst_cols, dev) if comp_cols_count > 0 else None
    is_aligned_col = _bool_list_to_dev(
        [(c_s == c_d and (c_s // 64) in exact_aligned_blocks) for c_s, c_d in col_pairs],
        dev,
    )

    eq_col_mask = torch.zeros((1, i1), dtype=torch.float32, device=dev)
    if dst_c_t.numel() > 0:
        eq_col_mask[0, dst_c_t] = 1.0
    eq_row_mask = torch.zeros((o1, 1), dtype=torch.float32, device=dev)
    for _, o_d in out_map:
        eq_row_mask[o_d, 0] = 1.0
    eq_full_mask = eq_row_mask * eq_col_mask

    w_exact_eq = torch.zeros((o1, i1), dtype=torch.float32, device=dev)
    w_base0_eq = torch.zeros((o1, i1), dtype=torch.float32, device=dev)
    has_live_subvor = bool(
        (upd_src is not None and upd_src._uses_subvoronoi_forward)
        or (getattr(src_mod, "_fast_plasticity_ba", None) is not None)
    )
    if has_live_subvor:
        is_vac_src = w_eq0_uninfl.to(dev).abs().amax(dim=-1) == 0.0
    elif is_packed and q_rot0_pre is not None:
        is_vac_src = q_rot0_pre.to(dev).abs().amax(dim=-1) == 0.0
    else:
        is_vac_src = w_u0.abs().amax(dim=-1) == 0.0
    vac_dst_mask = torch.zeros((o1,), dtype=torch.bool, device=dev)
    for o_s, o_d in out_map:
        vac_dst_mask[o_d] = is_vac_src[o_s]
    if src_c_t.numel() > 0 and len(out_map) > 0:
        src_o_idx = _long_list_to_dev([o_s for o_s, _ in out_map], dev)
        dst_o_idx = _long_list_to_dev([o_d for _, o_d in out_map], dev)
        nv_m = (~is_vac_src[src_o_idx]).unsqueeze(-1)
        w_exact_eq[dst_o_idx.unsqueeze(-1), dst_c_t.unsqueeze(0)] = torch.where(
            nv_m,
            w_actual0[src_o_idx.unsqueeze(-1), src_c_t.unsqueeze(0)],
            w_exact_eq[dst_o_idx.unsqueeze(-1), dst_c_t.unsqueeze(0)],
        )
        w_base0_eq[dst_o_idx.unsqueeze(-1), dst_c_t.unsqueeze(0)] = torch.where(
            nv_m,
            w_base0[src_o_idx.unsqueeze(-1), src_c_t.unsqueeze(0)],
            w_base0_eq[dst_o_idx.unsqueeze(-1), dst_c_t.unsqueeze(0)],
        )

    z_orth_blk = (
        _rand_unit_rows(len(zero_output_rows), 64 * len(unmapped_dst_blocks), gen, dev)
        if (zero_output_rows and len(unmapped_dst_blocks) >= 1)
        else None
    )
    z_orth_col = (
        _rand_unit_rows(len(zero_output_rows), comp_cols_count, gen, dev)
        if (zero_output_rows and z_orth_blk is None and comp_cols_count > 0)
        else None
    )

    scale_i_ratio = math.sqrt(float(i1) / float(max(1, active_cols_count)))
    sqrt_i1 = math.sqrt(float(i1))

    def _build_base_candidate(
        shifted_row_unit: torch.Tensor,
        target_base_eq: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        w_cand = w_new.clone()
        has_rows = len(out_map) > 0
        for idx_m, (o_s, o_d) in enumerate(out_map):
            is_vac_o = is_vac_src[o_s]
            row = torch.zeros((i1,), dtype=torch.float32, device=dev)
            if src_c_t.numel() > 0:
                val_al = w_q_std0_unit[o_s, src_c_t] if is_packed else w_u0[o_s, src_c_t]
                val_sh = shifted_row_unit[o_s, src_c_t]
                row[dst_c_t] = alpha_in * torch.where(is_aligned_col, val_al, val_sh)
            eq_sq_t = (row * row).sum()
            if comp_cols_count > 0 and comp_noise is not None and unmap_c_t is not None:
                row_comp = row.clone()
                row_comp[unmap_c_t] = torch.sqrt((1.0 - eq_sq_t).clamp(min=0.0)) * comp_noise[idx_m]
                row_cand = torch.where(
                    eq_sq_t <= 1.0 - 1e-12,
                    row_comp,
                    project_rows_to_unit_sphere(row.unsqueeze(0)).squeeze(0),
                )
            else:
                if is_packed:
                    row_rot = fwht64_rademacher(row.unsqueeze(0), dst_mod.signs.to(dev), inverse=False).squeeze(0) * sqrt_i1
                    blks8 = row_rot.reshape(-1, 8)
                    vac_mask = blks8.abs().sum(dim=-1) < 1e-4
                    n_vac_t = vac_mask.float().sum().clamp(min=1.0)
                    deficit_t = (float(i1) - (row_rot * row_rot).sum()).clamp(min=0.0)
                    per_c_t = torch.sqrt(deficit_t / (8.0 * n_vac_t)).clamp(max=0.45)
                    pat_s = row.new_ones((8,))
                    pat_s[1::2] = -1.0
                    pat = per_c_t * pat_s
                    blks8_filled = torch.where(vac_mask.unsqueeze(-1), pat.unsqueeze(0), blks8)
                    row_filled = fwht64_rademacher(
                        blks8_filled.reshape(1, i1) / sqrt_i1, dst_mod.signs.to(dev), inverse=True
                    ).squeeze(0)
                    need_fill = (eq_sq_t > 1e-8) & (eq_sq_t < 1.0 - 1e-4) & vac_mask.any() & (per_c_t > 0.0)
                    row = torch.where(need_fill, row_filled, row)
                row_cand = project_rows_to_unit_sphere(row.unsqueeze(0)).squeeze(0)
            w_cand[o_d] = torch.where(is_vac_o, w_cand.new_zeros((i1,)), row_cand)

        if zero_output_rows:
            if z_orth_blk is not None:
                for idx_z, o_z in enumerate(zero_output_rows):
                    z_row = torch.zeros((i1,), dtype=torch.float32, device=dev)
                    off = 0
                    for b_u in unmapped_dst_blocks:
                        z_row[64 * b_u : 64 * (b_u + 1)] = z_orth_blk[idx_z, off : off + 64]
                        off += 64
                    w_cand[o_z] = project_rows_to_unit_sphere(z_row.unsqueeze(0)).squeeze(0)
            elif z_orth_col is not None and unmap_c_t is not None:
                for idx_z, o_z in enumerate(zero_output_rows):
                    z_row = torch.zeros((i1,), dtype=torch.float32, device=dev)
                    z_row[unmap_c_t] = z_orth_col[idx_z]
                    w_cand[o_z] = project_rows_to_unit_sphere(z_row.unsqueeze(0)).squeeze(0)
            else:
                for o_z in zero_output_rows:
                    w_cand[o_z].zero_()

        if has_shifted_block and has_rows and not (upd_src is not None and upd_src._uses_subvoronoi_forward):
            w_rot1_p = fwht64_rademacher(w_cand, dst_mod.signs.to(dev), inverse=False) * sqrt_i1
            _, w_q_r1, _ = dst_mod._assign_e8_codes_and_dequant(w_rot1_p, need_codes=False, need_dequant=True)
            assert w_q_r1 is not None
            w_q_s1 = fwht64_rademacher((w_q_r1.to(dev) / sqrt_i1), dst_mod.signs.to(dev), inverse=True)
            u_base_eq = w_q_s1 * eq_full_mask
            d_tau_t = (u_base_eq * u_base_eq).sum()
            tau_c_t = torch.where(
                d_tau_t > 1e-10,
                (target_base_eq * u_base_eq).sum() / d_tau_t.clamp(min=1e-12),
                tau0_d * scale_i_ratio,
            )
            return w_cand, tau_c_t, u_base_eq
        return w_cand, tau0_d * scale_i_ratio, None

    r0 = src_mod.scar_rank
    r1 = dst_mod.scar_rank
    has_dst_scar = r1 > 0 and dst_mod.a_scar is not None and dst_mod.b_scar is not None and dst_mod.gamma_scar is not None

    # Candidate A: Separate Base-Match (`w_q_std0_row_unit`) + Direct Isometric Scar Lift (`0` ternary re-quantization!)
    w_cand_a, tau_a_t, u_base_eq_a = _build_base_candidate(
        w_q_std0_row_unit if has_src_scar else w_actual0_row_unit,
        w_base0_eq if has_src_scar else w_exact_eq,
    )
    a_cand_a: Optional[torch.Tensor] = None
    b_cand_a: Optional[torch.Tensor] = None
    gam_a_t: torch.Tensor = gam0_d.new_zeros(())
    if has_dst_scar and has_src_scar and a_u0 is not None and b_u0 is not None:
        a_u0_d = a_u0.to(dev)
        b_u0_d = b_u0.to(dev)
        r_copy = min(r0, r1)
        a_new = torch.zeros((r1, i1), dtype=torch.float32, device=dev)
        a_comp = _rand_unit_rows(r_copy, max(1, comp_cols_count), gen, dev) if comp_cols_count > 0 else None
        for r_i in range(r_copy):
            if src_c_t.numel() > 0:
                a_new[r_i, dst_c_t] = alpha_in * a_u0_d[r_i, src_c_t]
            if comp_cols_count > 0 and a_comp is not None and unmap_c_t is not None:
                a_new[r_i, unmap_c_t] = beta_in * a_comp[r_i]
        if r1 > r_copy:
            if comp_cols_count > 0 and unmap_c_t is not None:
                a_ext = _rand_unit_rows(r1 - r_copy, comp_cols_count, gen, dev)
                for r_e in range(r1 - r_copy):
                    a_new[r_copy + r_e, unmap_c_t] = a_ext[r_e]
            else:
                a_new[r_copy:] = _rand_unit_rows(r1 - r_copy, i1, gen, dev)

        alpha_r = math.sqrt(float(r_copy) / float(r1))
        beta_r = math.sqrt(max(0.0, 1.0 - float(r_copy) / float(r1)))
        b_new = torch.zeros((o1, r1), dtype=torch.float32, device=dev)
        b_comp = _rand_unit_rows(len(out_map), max(1, r1 - r_copy), gen, dev) if r1 > r_copy else None
        for idx_m, (o_s, o_d) in enumerate(out_map):
            if r1 > r_copy and comp_cols_count > 0 and b_comp is not None:
                b_row = torch.cat((alpha_r * b_u0_d[o_s, :r_copy], beta_r * b_comp[idx_m]), dim=0)
            else:
                b_row = b_new.new_zeros((r1,))
                b_row[:r_copy] = b_u0_d[o_s, :r_copy]
            b_new[o_d] = torch.where(is_vac_src[o_s], b_new.new_zeros((r1,)), b_row)
        mapped_o_set = {o_d for _, o_d in out_map}
        zero_o_set = set(zero_output_rows or [])
        free_o = [o for o in range(o1) if (o not in mapped_o_set and o not in zero_o_set)]
        if free_o and r1 > r_copy:
            b_free = _rand_unit_rows(len(free_o), r1 - r_copy, gen, dev)
            for idx_f, o_f in enumerate(free_o):
                b_new[o_f, r_copy:] = b_free[idx_f]
        nrms_b = torch.linalg.vector_norm(b_new, ord=2, dim=-1, keepdim=True)
        b_new = torch.where(nrms_b > 1e-7, b_new / nrms_b.clamp(min=1e-7), b_new)
        a_cand_a = project_rows_to_unit_sphere(a_new)
        b_cand_a = b_new
        eff_r_scale = math.sqrt(float(i1 * r1) / float(max(1, active_cols_count * r_copy)))
        gam_a_t = gam0_d * eff_r_scale

    use_svd_b_t = gam0_d.new_zeros((), dtype=torch.bool)
    w_cand_b: Optional[torch.Tensor] = None
    tau_b_t: torch.Tensor = tau_a_t
    a_cand_b: Optional[torch.Tensor] = None
    b_cand_b: Optional[torch.Tensor] = None
    gam_b_t: torch.Tensor = gam0_d.new_zeros(())

    # Candidate B (Shifted-Block Closed-Form Equatorial SVD Scar Heal): compare exact quantized Frobenius residual vs Candidate A!
    if has_dst_scar and has_shifted_block and not (upd_src is not None and upd_src._uses_subvoronoi_forward):
        w_cand_b, tau_b_t, u_base_eq_b = _build_base_candidate(w_actual0_row_unit, w_exact_eq)
        if u_base_eq_b is not None:
            res_b = w_exact_eq - (tau_b_t * u_base_eq_b)
            u_f, s_f, vh_f = svd_reduced_safe(res_b)
            r_fit = min(r1, s_f.numel())
            s_sq = torch.sqrt(s_f[:r_fit].clamp(min=1e-10))
            b_dir = torch.zeros((o1, r1), dtype=torch.float32, device=dev)
            a_dir = torch.zeros((r1, i1), dtype=torch.float32, device=dev)
            b_dir[:, :r_fit] = u_f[:, :r_fit] * s_sq.unsqueeze(0)
            a_dir[:r_fit, :] = s_sq.unsqueeze(1) * vh_f[:r_fit, :]
            for o_z in (zero_output_rows or []):
                b_dir[o_z].zero_()
            b_dir = torch.where(vac_dst_mask.unsqueeze(-1), b_dir.new_zeros((1, 1)), b_dir)
            nrms_bd = torch.linalg.vector_norm(b_dir, ord=2, dim=-1, keepdim=True)
            b_dir = torch.where(nrms_bd > 1e-7, b_dir / nrms_bd.clamp(min=1e-7), b_dir)
            a_cand_b = project_rows_to_unit_sphere(a_dir)
            b_cand_b = b_dir
            _, a_i8_b = quantize_ternary_pure(a_cand_b)
            _, b_i8_b = quantize_ternary_pure(b_cand_b)
            s_mat_b = ((b_i8_b.float() @ a_i8_b.float()) / math.sqrt(float(i1 * r1))) * eq_full_mask
            denom_b_t = (s_mat_b * s_mat_b).sum()
            gam_b_t = torch.where(
                denom_b_t > 1e-10,
                (res_b * s_mat_b).sum() / denom_b_t.clamp(min=1e-12),
                gam0_d.new_zeros(()),
            )
            err_b_t = ((res_b - gam_b_t * s_mat_b) ** 2).sum()

            if u_base_eq_a is not None and a_cand_a is not None and b_cand_a is not None:
                _, a_i8_a = quantize_ternary_pure(a_cand_a)
                _, b_i8_a = quantize_ternary_pure(b_cand_a)
                s_mat_a = ((b_i8_a.float() @ a_i8_a.float()) / math.sqrt(float(i1 * r1))) * eq_full_mask
                denom_a_t = (s_mat_a * s_mat_a).sum()
                res_a = w_exact_eq - (tau_a_t * u_base_eq_a)
                gam_a_t = torch.where(
                    denom_a_t > 1e-10,
                    (res_a * s_mat_a).sum() / denom_a_t.clamp(min=1e-12),
                    gam_a_t,
                )
                err_a_t = ((res_a - gam_a_t * s_mat_a) ** 2).sum()
                use_svd_b_t = err_b_t < err_a_t
            else:
                use_svd_b_t = gam0_d.new_ones((), dtype=torch.bool)

    if w_cand_b is not None and a_cand_b is not None and b_cand_b is not None and a_cand_a is not None and b_cand_a is not None:
        dst_mod.weight_sphere.copy_(torch.where(use_svd_b_t, w_cand_b, w_cand_a))
        dst_mod.tau_base.copy_(torch.where(use_svd_b_t, tau_b_t, tau_a_t).to(dst_mod.tau_base.dtype).reshape_as(dst_mod.tau_base))
        assert dst_mod.a_scar is not None and dst_mod.b_scar is not None and dst_mod.gamma_scar is not None
        dst_mod.a_scar.copy_(torch.where(use_svd_b_t, a_cand_b, a_cand_a))
        dst_mod.b_scar.copy_(torch.where(use_svd_b_t, b_cand_b, b_cand_a))
        dst_mod.gamma_scar.copy_(torch.where(use_svd_b_t, gam_b_t, gam_a_t).to(dst_mod.gamma_scar.dtype).reshape_as(dst_mod.gamma_scar))
    elif w_cand_b is not None and a_cand_b is not None and b_cand_b is not None:
        dst_mod.weight_sphere.copy_(torch.where(use_svd_b_t, w_cand_b, w_cand_a))
        dst_mod.tau_base.copy_(torch.where(use_svd_b_t, tau_b_t, tau_a_t).to(dst_mod.tau_base.dtype).reshape_as(dst_mod.tau_base))
        assert dst_mod.a_scar is not None and dst_mod.b_scar is not None and dst_mod.gamma_scar is not None
        dst_mod.a_scar.copy_(torch.where(use_svd_b_t, a_cand_b, dst_mod.a_scar))
        dst_mod.b_scar.copy_(torch.where(use_svd_b_t, b_cand_b, dst_mod.b_scar))
        dst_mod.gamma_scar.copy_(torch.where(use_svd_b_t, gam_b_t, gam0_d.new_zeros(())).to(dst_mod.gamma_scar.dtype).reshape_as(dst_mod.gamma_scar))
    else:
        dst_mod.weight_sphere.copy_(w_cand_a)
        dst_mod.tau_base.copy_(tau_a_t.to(dst_mod.tau_base.dtype).reshape_as(dst_mod.tau_base))
        if has_dst_scar:
            assert dst_mod.a_scar is not None and dst_mod.b_scar is not None and dst_mod.gamma_scar is not None
            if a_cand_a is not None and b_cand_a is not None:
                dst_mod.a_scar.copy_(a_cand_a)
                dst_mod.b_scar.copy_(b_cand_a)
                dst_mod.gamma_scar.copy_(gam_a_t.to(dst_mod.gamma_scar.dtype).reshape_as(dst_mod.gamma_scar))
            else:
                dst_mod.gamma_scar.zero_()

    if upd_src is not None and upd_src._uses_subvoronoi_forward:
        w_base_dst = project_rows_to_unit_sphere(dst_mod.weight_sphere.detach().float().to(dev))
        pk_dst = dst_mod.to_packed(device=dev)
        dst_mod.load_frozen_packed(pk_dst)
        wq_rot_dst = dst_mod.lut_e8.to(dev)[pk_dst.codes_u8.to(dev).long()].reshape(o1, i1)
        w_rot_dst = fwht64_rademacher(w_base_dst, dst_mod.signs.to(dev), inverse=False) * sqrt_i1
        res_rot_dst = w_rot_dst - wq_rot_dst
        dst_vor = _pack_vernier_tensor(res_rot_dst, upd_src.vernier_bits)
        dst_gam = pk_dst.resolved_scalar_tensors(dev)[1].detach().clone()
        _install_preserved_subvoronoi_updater_(dst_mod, upd_src, dst_vor, dst_gam, None, None)

    _invalidate_e8_caches_(dst_mod)


@torch.no_grad()
def _copy_or_expand_e8_linear_(
    src_mod: E8SphericalLinear,
    dst_mod: E8SphericalLinear,
    out_map: Sequence[Tuple[int, int]],
    in_block_map: Sequence[Tuple[int, int]],
    gen: torch.Generator,
    zero_output_rows: Optional[Sequence[int]] = None,
    in_col_map: Optional[Sequence[Tuple[int, int]]] = None,
) -> None:
    """Preserves `_frozen_packed` on exact identity-geometry E8 layers; else performs isometric expansion."""
    o0, i0 = src_mod.out_features, src_mod.in_features
    o1, i1 = dst_mod.out_features, dst_mod.in_features
    crystal_src: E8SphericalLinear = getattr(src_mod, "_shared_crystal_source", None) or src_mod
    if (
        crystal_src._frozen_packed is not None
        and (not zero_output_rows)
        and o1 == o0
        and i1 == i0
        and dst_mod.scar_rank == src_mod.scar_rank
        and len(out_map) == o1
        and all(o_s == o_d for o_s, o_d in out_map)
        and len({o_d for _, o_d in out_map}) == o1
    ):
        if in_col_map is not None:
            col_id = (
                len(in_col_map) == i1
                and all(c_s == c_d for c_s, c_d in in_col_map)
                and len({c_d for _, c_d in in_col_map}) == i1
            )
        else:
            n_b = i1 // 64
            col_id = (
                len(in_block_map) == n_b
                and all(b_s == b_d for b_s, b_d in in_block_map)
                and len({b_d for _, b_d in in_block_map}) == n_b
            )
        if col_id:
            pk_s = crystal_src._frozen_packed
            upd_s = _get_active_subvoronoi_updater(src_mod)
            dev = dst_mod.signs.device
            if dev.type == "cpu":
                c_u8, a_pk, b_pk = pk_s.resolved_tensors(torch.device("cpu"))
                tau_pk_cpu, gam_pk_cpu = pk_s.resolved_scalar_tensors(torch.device("cpu"))
                tau_v = (
                    float(crystal_src.tau_base.detach().item())
                    if crystal_src.tau_base is not None
                    else float(tau_pk_cpu.item())
                )
                if (
                    src_mod._frozen_packed is None
                    and src_mod.scar_rank > 0
                    and src_mod.a_scar is not None
                    and src_mod.b_scar is not None
                    and src_mod.gamma_scar is not None
                ):
                    _, a_i8 = quantize_ternary_pure(src_mod.a_scar.detach().float())
                    _, b_i8 = quantize_ternary_pure(src_mod.b_scar.detach().float())
                    a_pk = pack_ternary_2bit(a_i8).detach().cpu()
                    b_pk = pack_ternary_2bit(b_i8).detach().cpu()
                    gam_v = float(src_mod.gamma_scar.item())
                else:
                    gam_v = float(upd_s._gamma_scar_dev.detach().item()) if upd_s is not None else float(gam_pk_cpu.item())
                pk_cp = PackedE8TernaryMatrix(
                    out_features=pk_s.out_features,
                    in_features=pk_s.in_features,
                    scar_rank=pk_s.scar_rank,
                    codes_u8=c_u8.detach().cpu().clone(),
                    a_tern_packed=a_pk.detach().cpu().clone(),
                    b_tern_packed=b_pk.detach().cpu().clone(),
                    tau_base=tau_v,
                    gamma_scar=gam_v,
                )
            else:
                c_u8, a_pk, b_pk = pk_s.resolved_tensors(dev)
                tau_pk_d, gam_pk_d = pk_s.resolved_scalar_tensors(dev)
                tau_t_d = (
                    crystal_src.tau_base.detach().float().to(dev).reshape(())
                    if crystal_src.tau_base is not None
                    else tau_pk_d.detach().float().to(dev).reshape(())
                )
                if (
                    src_mod._frozen_packed is None
                    and src_mod.scar_rank > 0
                    and src_mod.a_scar is not None
                    and src_mod.b_scar is not None
                    and src_mod.gamma_scar is not None
                ):
                    _, a_i8 = quantize_ternary_pure(src_mod.a_scar.detach().float())
                    _, b_i8 = quantize_ternary_pure(src_mod.b_scar.detach().float())
                    a_pk = pack_ternary_2bit(a_i8).detach().to(dev)
                    b_pk = pack_ternary_2bit(b_i8).detach().to(dev)
                    gam_t_d = src_mod.gamma_scar.detach().float().to(dev).reshape(())
                else:
                    gam_t_d = (
                        upd_s._gamma_scar_dev.detach().float().to(dev).reshape(())
                        if upd_s is not None
                        else gam_pk_d.detach().float().to(dev).reshape(())
                    )
                pk_cp = PackedE8TernaryMatrix(
                    out_features=pk_s.out_features,
                    in_features=pk_s.in_features,
                    scar_rank=pk_s.scar_rank,
                    codes_u8=c_u8.detach().to(dev).clone(),
                    a_tern_packed=a_pk.detach().to(dev).clone(),
                    b_tern_packed=b_pk.detach().to(dev).clone(),
                    tau_base=float(pk_s._tau_base_host),
                    gamma_scar=float(pk_s._gamma_scar_host),
                )
                pk_cp._tau_dev_override = tau_t_d.clone()
                pk_cp._gamma_dev_override = gam_t_d.clone()
            dst_mod.load_frozen_packed(pk_cp)
            fast_ba = getattr(src_mod, "_fast_plasticity_ba", None)
            if upd_s is not None and upd_s._uses_subvoronoi_forward:
                dst_vor = upd_s.vor_u8_or_i8.detach().to(dev).clone()
                dst_gam = upd_s._gamma_scar_dev.detach().to(dev).clone()
                dst_bp = (
                    fast_ba[0].detach().to(dev).clone()
                    if (fast_ba is not None and fast_ba[0].numel() > 0)
                    else (upd_s.bp_f16.detach().to(dev).clone() if upd_s.bp_f16 is not None else None)
                )
                dst_ap = (
                    fast_ba[1].detach().to(dev).clone()
                    if (fast_ba is not None and fast_ba[1].numel() > 0)
                    else (upd_s.ap_f16.detach().to(dev).clone() if upd_s.ap_f16 is not None else None)
                )
                _install_preserved_subvoronoi_updater_(dst_mod, upd_s, dst_vor, dst_gam, dst_bp, dst_ap)
            elif fast_ba is not None:
                object.__setattr__(
                    dst_mod,
                    "_fast_plasticity_ba",
                    (fast_ba[0].detach().to(dev).clone(), fast_ba[1].detach().to(dev).clone()),
                )
            _invalidate_e8_caches_(dst_mod)
            return

    expand_e8_linear_isometric_(
        src_mod,
        dst_mod,
        out_map=out_map,
        in_block_map=in_block_map,
        gen=gen,
        zero_output_rows=zero_output_rows,
        in_col_map=in_col_map,
    )


@torch.no_grad()
def _expand_symplectic_generator_(
    src_gen: HorizonCulledSymplecticGenerator,
    dst_gen: HorizonCulledSymplecticGenerator,
    bus_col_perm: Optional[Sequence[Tuple[int, int]]],
    gen: torch.Generator,
) -> None:
    """Expands `HorizonCulledSymplecticGenerator` preserving exact `SO(D)` action on `S^{D_0-1}`."""
    dev = dst_gen.scar_poles.device
    c0, t0, b0, r0 = src_gen.cond_dim, src_gen.target_dim, src_gen.bus_dim, src_gen.base_rank
    c1, t1, b1, r1 = dst_gen.cond_dim, dst_gen.target_dim, dst_gen.bus_dim, dst_gen.base_rank

    # Build 64D block map for `raw = cat(hc [cond_dim], bc [bus_dim], t_feat [4] + zero_pad)`
    # Note: in ScarField configurations (`d_form, d_world, d_bus` divisible by 64), `hc`, `bc`, and `t_feat`
    # sit on clean 64D block boundaries!
    if c0 % 64 != 0 or c1 % 64 != 0 or b0 % 64 != 0 or b1 % 64 != 0:
        raise ValueError("Symplectic generator isometric expansion requires cond_dim and bus_dim divisible by 64")

    in_col_map: List[Tuple[int, int]] = [(j, j) for j in range(c0)]
    if bus_col_perm is not None:
        in_col_map.extend((c0 + c_s, c1 + c_d) for c_s, c_d in bus_col_perm)
    else:
        in_col_map.extend((c0 + j, c1 + j) for j in range(b0))
    in_col_map.extend(((c0 + b0) + j, (c1 + b1) + j) for j in range(64))

    # Output mapping for `uv_base` reshaped as `[2, target_dim, base_rank]`
    out_map: List[Tuple[int, int]] = []
    r_shared = min(r0, r1)
    for uv_i in (0, 1):
        for d_i in range(t0):
            for r_i in range(r_shared):
                o_s = uv_i * (t0 * r0) + d_i * r0 + r_i
                o_d = uv_i * (t1 * r1) + d_i * r1 + r_i
                out_map.append((o_s, o_d))

    # Enforce exact zero output on `(d >= t0, r < r_shared)` (both U & V) AND on `(uv_i == 1, r >= r_shared)` (V-half of new ranks!)
    zero_rows: List[int] = []
    for uv_i in (0, 1):
        for d_i in range(t0, t1):
            for r_i in range(r_shared):
                zero_rows.append(uv_i * (t1 * r1) + d_i * r1 + r_i)
    for d_i in range(t1):
        for r_i in range(r_shared, r1):
            zero_rows.append(1 * (t1 * r1) + d_i * r1 + r_i)

    _copy_or_expand_e8_linear_(
        src_gen.base_e8,
        dst_gen.base_e8,
        out_map=out_map,
        in_block_map=(),
        gen=gen,
        zero_output_rows=zero_rows,
        in_col_map=in_col_map,
    )

    # Localized Spherical-Cap Scars (`E_0 -> E_1`)
    e0 = min(src_gen.num_scars, dst_gen.num_scars)
    e1 = dst_gen.num_scars

    poles_new = torch.zeros((e1, c1), dtype=torch.float32, device=dev)
    poles_new[:e0, :c0] = project_rows_to_unit_sphere(src_gen.scar_poles.detach().to(dev).float()[:e0])
    if e1 > e0:
        if c1 > c0:
            # Place new scar poles primarily in `c0:c1` (`cos <= 0.08 < kappa` at `step = 0` -> `0.0` shock!)
            ext_p = _rand_unit_rows(e1 - e0, c1 - c0, gen, dev)
            eq_p = _rand_unit_rows(e1 - e0, c0, gen, dev)
            poles_new[e0:, :c0] = 0.08 * eq_p
            poles_new[e0:, c0:] = math.sqrt(1.0 - 0.08 * 0.08) * ext_p
        else:
            poles_new[e0:] = _rand_unit_rows(e1 - e0, c1, gen, dev)
    dst_gen.scar_poles.copy_(project_rows_to_unit_sphere(poles_new))

    kap_new = torch.full((e1,), 0.25, dtype=torch.float32, device=dev)
    kap_new[:e0] = src_gen.scar_kappa.detach().to(dev).float()[:e0]
    if e1 > e0 and c1 == c0:
        kap_new[e0:] = 0.915  # quiet at `step = 0` when `c1 == c0`
    dst_gen.scar_kappa.copy_(kap_new)

    u_new = torch.zeros((e1, t1), dtype=torch.float32, device=dev)
    v_new = torch.zeros((e1, t1), dtype=torch.float32, device=dev)
    u_new[:e0, :t0] = project_rows_to_unit_sphere(src_gen.scar_u.detach().to(dev).float()[:e0])
    v_new[:e0, :t0] = project_rows_to_unit_sphere(src_gen.scar_v.detach().to(dev).float()[:e0])
    if e1 > e0:
        u_new[e0:] = _rand_unit_rows(e1 - e0, t1, gen, dev)
        v_new[e0:] = _rand_unit_rows(e1 - e0, t1, gen, dev)
    u_orth, v_orth = _biorth_uv_gauge_fwd(u_new, v_new, dst_gen._biorth_fb_a, dst_gen._biorth_fb_b)
    dst_gen.scar_u.copy_(u_orth)
    dst_gen.scar_v.copy_(v_orth)

    str_new = torch.full((e1,), 0.35 if c1 > c0 else 1e-4, dtype=torch.float32, device=dev)
    str_new[:e0] = src_gen.scar_strength.detach().to(dev).float()[:e0]
    dst_gen.scar_strength.copy_(str_new)


@torch.no_grad()
def initialize_cayley_flow_as_nonsaddle_identity_(
    flow: ReversibleSymplecticCayleyFlow,
    seed: int = 2026092,
) -> None:
    """Initializes a brand-new `ReversibleSymplecticCayleyFlow` to EXACT identity `Phi_0(h) == h` WITHOUT dead saddles!

    Uses the Symplectic Asymmetric Saddle-Breaker `(U_Stiefel != 0, V == 0)`:
      - `U`-half of `base_e8` (`0 .. D*r`) has unit Stiefel weights (`tau_base = 0.35 > 0`),
      - `V`-half of `base_e8` (`D*r .. 2*D*r`) has exact `0.0` (`codes_u8 = 0x00` vacuum via zeroed `V` rows? Wait:
        since `weight_sphere` rows are normalized to unit length in `ensure_cached_quantized`, we instead set
        `gamma_scar = 0.0` on `base_e8`, `tau_base = 0.0` on `base_e8`? NO: to avoid `(U=0, V=0)` saddle while
        keeping exact `0.0` at `step = 0` even when `comp_cols == 0`, we place active non-zero `scar_u` & `scar_v`
        with `scar_kappa = -0.15` (`gates > 0` everywhere!) and `scar_strength = +1e-7`? Even cleaner: see below!).
    """
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    for sub_gen in (flow.gen_form, flow.gen_world):
        dev = sub_gen.scar_poles.device
        # Exact `0.0` base drift at `step = 0`, paired with non-zero unit `weight_sphere`:
        # Because `grad_tau = <gy_2d @ w_q_rot, x_rot> / sqrt(I)`, wait: at `U=0, V=0` `gy_2d` would be `0` ONLY IF
        # `u_scar` and `v_scar` were ALSO zero! When `u_scar, v_scar` have tiny seed `1e-6` (or `base_e8` has
        # `tau_base = 0.0`), let's check: with `tau_base = 0.0`, `gamma_scar = 0.0`, and `scar_strength = 1e-6`
        # (`|Delta h| < 1e-6` -> `cos = 1.0000000`!), BOTH `gu_all` AND `gv_all` are NON-ZERO at `step = 1`,
        # driving non-zero `grad_tau` AND `grad_scar_strength` immediately on `step = 1`!
        assert sub_gen.base_e8.weight_sphere is not None and sub_gen.base_e8.tau_base is not None
        sub_gen.base_e8.weight_sphere.copy_(
            _rand_unit_rows(sub_gen.base_e8.out_features, sub_gen.base_e8.in_features, gen, dev)
        )
        sub_gen.base_e8.tau_base.fill_(0.0)
        if sub_gen.base_e8.gamma_scar is not None:
            sub_gen.base_e8.gamma_scar.fill_(0.0)
        _invalidate_e8_caches_(sub_gen.base_e8)

        sub_gen.scar_poles.copy_(_rand_unit_rows(sub_gen.num_scars, sub_gen.cond_dim, gen, dev))
        sub_gen.scar_kappa.fill_(-0.15)  # active cap so `gates > 0` everywhere from `step = 1`!
        su_0 = _rand_unit_rows(sub_gen.num_scars, sub_gen.target_dim, gen, dev)
        sv_0 = _rand_unit_rows(sub_gen.num_scars, sub_gen.target_dim, gen, dev)
        su_0, sv_0 = _biorth_uv_gauge_fwd(su_0, sv_0, sub_gen._biorth_fb_a, sub_gen._biorth_fb_b)
        sub_gen.scar_u.copy_(su_0)
        sub_gen.scar_v.copy_(sv_0)
        sub_gen.scar_strength.fill_(1e-8)  # `< 1e-4` amp (`cos > 0.99999`) & full-rank `step = 1` grad!


@torch.no_grad()
def expand_scarfield_geodesic_isometry(
    src_engine: ScarFieldEngine,
    dst_cfg: ScarFieldConfig,
    seed: int = 2026091,
) -> ScarFieldEngine:
    """Isometrically expands `src_engine` (`ScarField-Edge`) into `dst_cfg` (`ScarField-Core`).

    Preserves learned equatorial dynamics at `step = 0` (`0` wasted GPU training steps), unlocks
    unconstrained cross-channel mixing (`0%` Matryoshka tax), and registers the Stiefel `.uscar` bridge.
    """
    sc = src_engine.cfg
    if (
        dst_cfg.d_form < sc.d_form
        or dst_cfg.d_world < sc.d_world
        or dst_cfg.d_bus < sc.d_bus
        or dst_cfg.d_key < sc.d_key
        or dst_cfg.num_subspaces < sc.num_subspaces
        or dst_cfg.num_macro_cycles < sc.num_macro_cycles
    ):
        raise ValueError("Destination ScarFieldConfig dimensions/cycles must be >= source ScarFieldConfig")

    d_sub0 = sc.d_bus // sc.num_subspaces
    d_sub1 = dst_cfg.d_bus // dst_cfg.num_subspaces
    if d_sub1 < d_sub0:
        raise ValueError(f"Destination subspace dim d_sub ({d_sub1}) must be >= source d_sub ({d_sub0})")

    # Preserve exact proper-time frequency & repeat-phase anchors on the equatorial submanifold
    # (including identity reloads `d_form == sc.d_form` when `sc` already carries non-zero `ref_dim`!)
    cfg_work = ScarFieldConfig.from_dict(dst_cfg.to_dict())
    if cfg_work.proper_time_freq_ref_dim == 0:
        if sc.proper_time_freq_ref_dim > 0:
            cfg_work.proper_time_freq_ref_dim = sc.proper_time_freq_ref_dim
        elif cfg_work.d_form > sc.d_form:
            cfg_work.proper_time_freq_ref_dim = sc.d_form
    if cfg_work.proper_time_world_ref_dim == 0:
        if sc.proper_time_world_ref_dim > 0:
            cfg_work.proper_time_world_ref_dim = sc.proper_time_world_ref_dim
        elif cfg_work.d_world > sc.d_world:
            cfg_work.proper_time_world_ref_dim = sc.d_world
    if cfg_work.proper_time_key_ref_dim == 0:
        if sc.proper_time_key_ref_dim > 0:
            cfg_work.proper_time_key_ref_dim = sc.proper_time_key_ref_dim
        elif cfg_work.d_key > sc.d_key:
            cfg_work.proper_time_key_ref_dim = sc.d_key

    dev = next((p.device for p in src_engine.parameters()), src_engine.bus.inv_freq.device)
    gen = torch.Generator()
    gen.manual_seed(int(seed))

    dst_engine = ScarFieldEngine(cfg_work).to(dev)

    def _clone_oblique_projector_(
        proj: Optional[BiorthogonalObliqueProjector], target_d_key: int
    ) -> Optional[BiorthogonalObliqueProjector]:
        if proj is None:
            return None

        def _lift_basis(t: torch.Tensor) -> torch.Tensor:
            tf = t.detach().to(device=dev, dtype=torch.float32)
            if tf.ndim != 2:
                return tf.clone()
            if tf.shape[0] == target_d_key:
                return tf.clone()
            out = torch.zeros((target_d_key, tf.shape[1]), dtype=torch.float32, device=dev)
            n_copy = min(target_d_key, tf.shape[0])
            if n_copy > 0 and tf.shape[1] > 0:
                out[:n_copy, :] = tf[:n_copy, :]
            return out

        cloned = object.__new__(BiorthogonalObliqueProjector)
        cloned.basis_u_j = _lift_basis(proj.basis_u_j)
        cloned.dual_u_tilde_j = _lift_basis(proj.dual_u_tilde_j)
        cloned.signal_basis_u_s = _lift_basis(proj.signal_basis_u_s)
        cloned.ridge_lambda = float(proj.ridge_lambda)
        return cloned

    def _lift_jammer_basis_(jb: torch.Tensor, target_d_key: int) -> torch.Tensor:
        jb_f = jb.detach().to(device=dev, dtype=torch.float32)
        if jb_f.ndim == 2 and jb_f.shape[1] > 0:
            if jb_f.shape[0] == target_d_key:
                return jb_f.clone()
            out = torch.zeros((target_d_key, jb_f.shape[1]), dtype=torch.float32, device=dev)
            n_copy = min(target_d_key, jb_f.shape[0])
            if n_copy > 0:
                out[:n_copy, :] = jb_f[:n_copy, :]
            return out
        return torch.zeros((target_d_key, 0), dtype=torch.float32, device=dev)

    def _copy_bus_buffers_exact_(sb: ChannelSelectiveKalmanScarBus, db: ChannelSelectiveKalmanScarBus) -> None:
        db.inv_freq.copy_(sb.inv_freq.detach().to(dev))
        db.register_buffer("golden_u_lang", sb.golden_u_lang.detach().to(dev).clone(), persistent=True)
        db.register_buffer("biorth_jammer_basis", _lift_jammer_basis_(sb.biorth_jammer_basis, db.d_key), persistent=False)
        db._oblique_projector = _clone_oblique_projector_(sb._oblique_projector, db.d_key)
        db.oblique_ridge = sb.oblique_ridge
        db.state_dtype = sb.state_dtype
        db.w_fast_quant_mode = sb.w_fast_quant_mode
        db.uscar_store.cartridges = dict(sb.uscar_store.cartridges)
        db.uscar_store._stiefel_world_bridges = {
            k: v.detach().clone() for k, v in sb.uscar_store._stiefel_world_bridges.items()
        }
        db.uscar_store._stiefel_bus_bridges = {
            k: v.detach().clone() for k, v in sb.uscar_store._stiefel_bus_bridges.items()
        }

    def _clone_mos_domain_bank_(
        src_bank: Optional[MoSGeodesicDomainBank],
        col_map: Optional[List[Tuple[int, int]]],
    ) -> Optional[MoSGeodesicDomainBank]:
        if src_bank is None:
            return None
        dst_bank = MoSGeodesicDomainBank(
            d_form=cfg_work.d_form,
            d_world=cfg_work.d_world,
            d_bus=cfg_work.d_bus,
            top_k=src_bank.top_k,
        ).to(dev)
        dst_bank.enabled = bool(src_bank.enabled)
        dst_bank.set_pinned_domains(src_bank.pinned_domains)
        for d_name, s_spec in src_bank.specialists.items():
            d_spec = dst_bank.register_specialist(
                domain_name=d_name,
                scar_rank=int(s_spec.scar_rank),
            )
            d_spec.horizon_kappa.copy_(s_spec.horizon_kappa.detach().to(device=dev, dtype=d_spec.horizon_kappa.dtype))
            d_spec.gamma_form.copy_(s_spec.gamma_form.detach().to(device=dev, dtype=d_spec.gamma_form.dtype))
            d_spec.gamma_world.copy_(s_spec.gamma_world.detach().to(device=dev, dtype=d_spec.gamma_world.dtype))
            if col_map is None and sc.d_form == cfg_work.d_form and sc.d_world == cfg_work.d_world and sc.d_bus == cfg_work.d_bus:
                d_spec.domain_pole.copy_(s_spec.domain_pole.detach().to(dev))
                d_spec.u_form_scar.copy_(s_spec.u_form_scar.detach().to(dev))
                d_spec.a_form_scar.copy_(s_spec.a_form_scar.detach().to(dev))
                d_spec.b_form_scar.copy_(s_spec.b_form_scar.detach().to(dev))
                d_spec.u_world_scar.copy_(s_spec.u_world_scar.detach().to(dev))
                d_spec.a_world_scar.copy_(s_spec.a_world_scar.detach().to(dev))
                d_spec.b_world_scar.copy_(s_spec.b_world_scar.detach().to(dev))
            else:
                d_spec.domain_pole.zero_()
                d_spec.domain_pole[: sc.d_world] = project_rows_to_unit_sphere(
                    s_spec.domain_pole.detach().to(dev).float().unsqueeze(0)
                ).squeeze(0)
                d_spec.u_form_scar.zero_()
                d_spec.u_form_scar[:, : sc.d_form] = project_rows_to_unit_sphere(s_spec.u_form_scar.detach().to(dev).float())
                d_spec.a_form_scar.zero_()
                d_spec.a_form_scar[:, : sc.d_world] = project_rows_to_unit_sphere(s_spec.a_form_scar.detach().to(dev).float())
                d_spec.b_form_scar.zero_()
                d_spec.b_form_scar[: sc.d_form, :] = s_spec.b_form_scar.detach().to(dev).float()
                d_spec.b_form_scar.copy_(project_rows_to_unit_sphere(d_spec.b_form_scar))
                d_spec.u_world_scar.zero_()
                d_spec.u_world_scar[:, : sc.d_world] = project_rows_to_unit_sphere(s_spec.u_world_scar.detach().to(dev).float())
                d_spec.b_world_scar.zero_()
                d_spec.b_world_scar[: sc.d_world, :] = s_spec.b_world_scar.detach().to(dev).float()
                d_spec.b_world_scar.copy_(project_rows_to_unit_sphere(d_spec.b_world_scar))
                d_spec.a_world_scar.zero_()
                aw_src = project_rows_to_unit_sphere(s_spec.a_world_scar.detach().to(dev).float())
                d_spec.a_world_scar[:, : sc.d_form] = aw_src[:, : sc.d_form]
                if col_map is not None:
                    for c_s, c_d in col_map:
                        d_spec.a_world_scar[:, cfg_work.d_form + c_d] = aw_src[:, sc.d_form + c_s]
                else:
                    n_b = min(sc.d_bus, cfg_work.d_bus)
                    d_spec.a_world_scar[:, cfg_work.d_form : cfg_work.d_form + n_b] = aw_src[:, sc.d_form : sc.d_form + n_b]
                d_spec.a_world_scar.copy_(project_rows_to_unit_sphere(d_spec.a_world_scar))
        for p_m in dst_bank.parameters():
            p_m.requires_grad_(False)
        return dst_bank

    if sc == cfg_work:
        src_mods = dict(src_engine.named_modules())
        for name, d_mod in dst_engine.named_modules():
            if isinstance(d_mod, E8SphericalLinear):
                s_mod = src_mods[name]
                assert isinstance(s_mod, E8SphericalLinear)
                crystal_s: E8SphericalLinear = getattr(s_mod, "_shared_crystal_source", None) or s_mod
                if s_mod._frozen_packed is not None or crystal_s._frozen_packed is not None:
                    pk_s = s_mod._frozen_packed if s_mod._frozen_packed is not None else crystal_s._frozen_packed
                    assert pk_s is not None
                    upd_s = _get_active_subvoronoi_updater(s_mod)
                    if dev.type == "cpu":
                        c_u8, a_pk, b_pk = pk_s.resolved_tensors(torch.device("cpu"))
                        tau_pk_cpu, gam_pk_cpu = pk_s.resolved_scalar_tensors(torch.device("cpu"))
                        if (
                            s_mod._frozen_packed is None
                            and s_mod.scar_rank > 0
                            and s_mod.a_scar is not None
                            and s_mod.b_scar is not None
                            and s_mod.gamma_scar is not None
                        ):
                            _, a_i8 = quantize_ternary_pure(s_mod.a_scar.detach().float())
                            _, b_i8 = quantize_ternary_pure(s_mod.b_scar.detach().float())
                            a_pk = pack_ternary_2bit(a_i8).detach().cpu()
                            b_pk = pack_ternary_2bit(b_i8).detach().cpu()
                            gam_v = float(s_mod.gamma_scar.item())
                        else:
                            gam_v = (
                                float(upd_s._gamma_scar_dev.detach().item())
                                if upd_s is not None
                                else float(gam_pk_cpu.item())
                            )
                        tau_v = (
                            float(crystal_s.tau_base.detach().item())
                            if crystal_s.tau_base is not None
                            else float(tau_pk_cpu.item())
                        )
                        pk_cp = PackedE8TernaryMatrix(
                            out_features=pk_s.out_features,
                            in_features=pk_s.in_features,
                            scar_rank=pk_s.scar_rank,
                            codes_u8=c_u8.detach().cpu().clone(),
                            a_tern_packed=a_pk.detach().cpu().clone(),
                            b_tern_packed=b_pk.detach().cpu().clone(),
                            tau_base=tau_v,
                            gamma_scar=gam_v,
                        )
                    else:
                        c_u8, a_pk, b_pk = pk_s.resolved_tensors(dev)
                        tau_pk_d, gam_pk_d = pk_s.resolved_scalar_tensors(dev)
                        if (
                            s_mod._frozen_packed is None
                            and s_mod.scar_rank > 0
                            and s_mod.a_scar is not None
                            and s_mod.b_scar is not None
                            and s_mod.gamma_scar is not None
                        ):
                            _, a_i8 = quantize_ternary_pure(s_mod.a_scar.detach().float())
                            _, b_i8 = quantize_ternary_pure(s_mod.b_scar.detach().float())
                            a_pk = pack_ternary_2bit(a_i8).detach().to(dev)
                            b_pk = pack_ternary_2bit(b_i8).detach().to(dev)
                            gam_t_d = s_mod.gamma_scar.detach().float().to(dev).reshape(())
                        else:
                            gam_t_d = (
                                upd_s._gamma_scar_dev.detach().float().to(dev).reshape(())
                                if upd_s is not None
                                else gam_pk_d.detach().float().to(dev).reshape(())
                            )
                        tau_t_d = (
                            crystal_s.tau_base.detach().float().to(dev).reshape(())
                            if crystal_s.tau_base is not None
                            else tau_pk_d.detach().float().to(dev).reshape(())
                        )
                        pk_cp = PackedE8TernaryMatrix(
                            out_features=pk_s.out_features,
                            in_features=pk_s.in_features,
                            scar_rank=pk_s.scar_rank,
                            codes_u8=c_u8.detach().to(dev).clone(),
                            a_tern_packed=a_pk.detach().to(dev).clone(),
                            b_tern_packed=b_pk.detach().to(dev).clone(),
                            tau_base=float(pk_s._tau_base_host),
                            gamma_scar=float(pk_s._gamma_scar_host),
                        )
                        pk_cp._tau_dev_override = tau_t_d.clone()
                        pk_cp._gamma_dev_override = gam_t_d.clone()
                    d_mod.load_frozen_packed(pk_cp)
                    fast_ba = getattr(s_mod, "_fast_plasticity_ba", None)
                    if upd_s is not None and upd_s._uses_subvoronoi_forward:
                        dst_vor = upd_s.vor_u8_or_i8.detach().to(dev).clone()
                        dst_gam = upd_s._gamma_scar_dev.detach().to(dev).clone()
                        dst_bp = (
                            fast_ba[0].detach().to(dev).clone()
                            if (fast_ba is not None and fast_ba[0].numel() > 0)
                            else (upd_s.bp_f16.detach().to(dev).clone() if upd_s.bp_f16 is not None else None)
                        )
                        dst_ap = (
                            fast_ba[1].detach().to(dev).clone()
                            if (fast_ba is not None and fast_ba[1].numel() > 0)
                            else (upd_s.ap_f16.detach().to(dev).clone() if upd_s.ap_f16 is not None else None)
                        )
                        _install_preserved_subvoronoi_updater_(d_mod, upd_s, dst_vor, dst_gam, dst_bp, dst_ap)
                    elif fast_ba is not None:
                        object.__setattr__(
                            d_mod,
                            "_fast_plasticity_ba",
                            (fast_ba[0].detach().to(dev).clone(), fast_ba[1].detach().to(dev).clone()),
                        )
                    _invalidate_e8_caches_(d_mod)
                    continue
                w_u, a_u, b_u, tau_t_d, gam_t_d = _extract_effective_e8_components(s_mod)
                assert d_mod.weight_sphere is not None and d_mod.tau_base is not None
                d_mod.weight_sphere.copy_(w_u.to(dev))
                d_mod.tau_base.copy_(tau_t_d.to(device=dev, dtype=d_mod.tau_base.dtype).reshape_as(d_mod.tau_base))
                if d_mod.scar_rank > 0 and d_mod.a_scar is not None and d_mod.b_scar is not None and d_mod.gamma_scar is not None:
                    if a_u is not None and b_u is not None:
                        d_mod.a_scar.copy_(a_u.to(dev))
                        d_mod.b_scar.copy_(b_u.to(dev))
                        d_mod.gamma_scar.copy_(gam_t_d.to(device=dev, dtype=d_mod.gamma_scar.dtype).reshape_as(d_mod.gamma_scar))
                _invalidate_e8_caches_(d_mod)
        e8_prefixes = tuple(f"{nm}." for nm, m in dst_engine.named_modules() if isinstance(m, E8SphericalLinear))
        src_params = dict(src_engine.named_parameters())
        for pname, d_p in dst_engine.named_parameters():
            if not pname.startswith(e8_prefixes) and pname in src_params:
                d_p.copy_(src_params[pname].detach().to(device=dev, dtype=d_p.dtype))
        _copy_bus_buffers_exact_(src_engine.bus, dst_engine.bus)
        if src_engine.extra_buses is not None and dst_engine.extra_buses is not None:
            for sb, db in zip(src_engine.extra_buses, dst_engine.extra_buses):
                _copy_bus_buffers_exact_(sb, db)
        dst_engine._active_macro_cycles = int(src_engine._active_macro_cycles)
        dst_engine.mos_domain_bank = _clone_mos_domain_bank_(src_engine.mos_domain_bank, None)
        return dst_engine

    # 1. Expand `ByteShockFrontEnd` (`S^{d_form_0-1} -> S^{d_form_1-1}`, `S^{d_world_0-1} -> S^{d_world_1-1}`)
    v_n = min(sc.vocab_size, cfg_work.vocab_size)
    dst_engine.frontend.byte_form_poles.zero_()
    dst_engine.frontend.byte_form_poles[:v_n, : sc.d_form] = project_rows_to_unit_sphere(
        src_engine.frontend.byte_form_poles.detach().to(dev).float()[:v_n]
    )
    dst_engine.frontend.byte_world_poles.zero_()
    dst_engine.frontend.byte_world_poles[:v_n, : sc.d_world] = project_rows_to_unit_sphere(
        src_engine.frontend.byte_world_poles.detach().to(dev).float()[:v_n]
    )
    dst_engine.frontend.reflex_cap_poles.zero_()
    dst_engine.frontend.reflex_cap_poles[:v_n, : sc.d_form] = project_rows_to_unit_sphere(
        src_engine.frontend.reflex_cap_poles.detach().to(dev).float()[:v_n]
    )
    n_ng = min(src_engine.frontend.ngram_weights.numel(), dst_engine.frontend.ngram_weights.numel())
    dst_engine.frontend.ngram_weights[:n_ng] = src_engine.frontend.ngram_weights.detach().to(dev)[:n_ng]
    dst_engine.frontend.reflex_temp.copy_(src_engine.frontend.reflex_temp.detach().to(dev))

    # Build consistent bus channel embedding `c_old = g * d_sub0 + s -> c_new = g * d_sub1 + s`
    bus_col_map: List[Tuple[int, int]] = []
    for g_i in range(sc.num_subspaces):
        for s_i in range(d_sub0):
            bus_col_map.append((g_i * d_sub0 + s_i, g_i * d_sub1 + s_i))

    # 2. Expand `flow_percept` (`cond/bus = d_form`)
    _expand_symplectic_generator_(src_engine.flow_percept.gen_form, dst_engine.flow_percept.gen_form, None, gen)
    _expand_symplectic_generator_(src_engine.flow_percept.gen_world, dst_engine.flow_percept.gen_world, None, gen)

    # 3. Expand `ChannelSelectiveKalmanScarBus` (`bus` + all multi-hop `extra_buses`!)
    qkv_in_blocks: List[Tuple[int, int]] = []
    for blk in range(sc.d_form // 64):
        qkv_in_blocks.append((blk, blk))
    for blk in range(sc.d_world // 64):
        qkv_in_blocks.append(((sc.d_form // 64) + blk, (cfg_work.d_form // 64) + blk))

    dk0, db0, g0 = sc.d_key, sc.d_bus, sc.num_subspaces
    dk1, db1, g1 = cfg_work.d_key, cfg_work.d_bus, cfg_work.num_subspaces
    qkv_out_map: List[Tuple[int, int]] = []
    for i_q in range(dk0):
        qkv_out_map.append((i_q, i_q))
    for i_k in range(dk0):
        qkv_out_map.append((dk0 + i_k, dk1 + i_k))
    for c_s, c_d in bus_col_map:
        qkv_out_map.append((2 * dk0 + c_s, 2 * dk1 + c_d))
    for g_i in range(g0):
        qkv_out_map.append((2 * dk0 + db0 + g_i, 2 * dk1 + db1 + g_i))

    mapped_qkv_out = {o_d for _, o_d in qkv_out_map}
    zero_qkv_out = [o for o in range(2 * dk1 + db1) if o not in mapped_qkv_out]

    tri_in_blocks: List[Tuple[int, int]] = []
    if sc.d_world % 64 == 0 and cfg_work.d_world % 64 == 0:
        w_b0 = sc.d_world // 64
        w_b1 = cfg_work.d_world // 64
        for leg in range(3):
            for blk in range(w_b0):
                tri_in_blocks.append((leg * w_b0 + blk, leg * w_b1 + blk))
    else:
        for blk in range(src_engine.bus.tri_in_padded // 64):
            tri_in_blocks.append((blk, blk))

    mapped_tri_out = {c_d for _, c_d in bus_col_map}
    zero_tri_out = [o for o in range(db1) if o not in mapped_tri_out]

    def _expand_kalman_bus_isometric_(src_b: ChannelSelectiveKalmanScarBus, dst_b: ChannelSelectiveKalmanScarBus) -> None:
        _copy_or_expand_e8_linear_(
            src_b.qkv_e8,
            dst_b.qkv_e8,
            out_map=qkv_out_map,
            in_block_map=qkv_in_blocks,
            gen=gen,
            zero_output_rows=zero_qkv_out,
        )
        _copy_or_expand_e8_linear_(
            src_b.tri_compass_e8,
            dst_b.tri_compass_e8,
            out_map=bus_col_map,
            in_block_map=tri_in_blocks,
            gen=gen,
            zero_output_rows=zero_tri_out,
        )
        dst_b.ring_kappa.copy_(src_b.ring_kappa.detach().to(dev))
        dst_b.tier_mix.copy_(src_b.tier_mix.detach().to(dev))
        if g1 != g0:
            dst_b.tier_mix.data[0] = dst_b.tier_mix.data[0] * math.sqrt(float(g1) / float(g0))
        if src_b.biorth_slots > 0 and dst_b.biorth_slots > 0:
            dst_b.biorth_gain.copy_(src_b.biorth_gain.detach().to(dev))
            dst_b.biorth_kappa.copy_(src_b.biorth_kappa.detach().to(dev))
        n_inv = min(src_b.inv_freq.numel(), dst_b.inv_freq.numel())
        if n_inv > 0:
            dst_b.inv_freq[:n_inv].copy_(src_b.inv_freq.detach().to(dev)[:n_inv])
        k_lang = int(src_b.golden_u_lang.shape[1])
        u_lang_dst = torch.zeros((cfg_work.d_world, k_lang), dtype=torch.float32, device=dev)
        if k_lang > 0:
            u_lang_dst[: sc.d_world, :] = src_b.golden_u_lang.detach().to(dev).float()
        dst_b.register_buffer("golden_u_lang", u_lang_dst, persistent=True)
        dst_b.state_dtype = src_b.state_dtype
        dst_b.w_fast_quant_mode = src_b.w_fast_quant_mode
        dst_b.oblique_ridge = src_b.oblique_ridge
        dst_b.register_buffer("biorth_jammer_basis", _lift_jammer_basis_(src_b.biorth_jammer_basis, dk1), persistent=False)
        dst_b._oblique_projector = _clone_oblique_projector_(src_b._oblique_projector, dk1)
        if sc.d_world != cfg_work.d_world or sc.d_bus != cfg_work.d_bus:
            w_in_eq = torch.zeros((sc.d_world, cfg_work.d_world), dtype=torch.float32, device=dev)
            w_in_eq[:, : sc.d_world] = torch.eye(sc.d_world, dtype=torch.float32, device=dev)
            w_out_eq = torch.zeros((cfg_work.d_bus, sc.d_bus), dtype=torch.float32, device=dev)
            for c_s, c_d in bus_col_map:
                w_out_eq[c_d, c_s] = 1.0
            dst_b.uscar_store.register_interscale_stiefel_bridge(
                canon_d_world=sc.d_world,
                canon_d_bus=sc.d_bus,
                w_world_to_canon=w_in_eq,
                w_canon_bus_to_bus=w_out_eq,
            )
        for k_b, v_b in src_b.uscar_store._stiefel_world_bridges.items():
            dst_b.uscar_store._stiefel_world_bridges.setdefault(k_b, v_b.detach().clone())
        for k_b, v_b in src_b.uscar_store._stiefel_bus_bridges.items():
            dst_b.uscar_store._stiefel_bus_bridges.setdefault(k_b, v_b.detach().clone())
        for cid, cart in src_b.uscar_store.cartridges.items():
            dst_b.uscar_store.cartridges[cid] = cart

    _expand_kalman_bus_isometric_(src_engine.bus, dst_engine.bus)
    if dst_engine.extra_buses is not None:
        n_src_eb = len(src_engine.extra_buses) if src_engine.extra_buses is not None else 0
        last_src_bus = (
            src_engine.extra_buses[-1]
            if (src_engine.extra_buses is not None and n_src_eb > 0)
            else src_engine.bus
        )
        src_hop_gates = getattr(src_engine, "extra_bus_hop_gates", None)
        dst_hop_gates = getattr(dst_engine, "extra_bus_hop_gates", None)
        for idx_eb, dst_eb in enumerate(dst_engine.extra_buses):
            if src_engine.extra_buses is not None and idx_eb < n_src_eb:
                src_eb = src_engine.extra_buses[idx_eb]
                _expand_kalman_bus_isometric_(src_eb, dst_eb)
                is_zero_inv = src_eb.inv_freq.abs().amax() == 0.0
                dst_eb.inv_freq.copy_(torch.where(is_zero_inv, torch.zeros_like(dst_eb.inv_freq), dst_eb.inv_freq))
                if dst_hop_gates is not None and idx_eb < dst_hop_gates.numel():
                    if src_hop_gates is not None and idx_eb < src_hop_gates.numel():
                        dst_hop_gates.data[idx_eb].copy_(
                            src_hop_gates[idx_eb].detach().to(device=dst_hop_gates.device, dtype=dst_hop_gates.dtype)
                        )
                    else:
                        dst_hop_gates.data[idx_eb].fill_(1.0)
            else:
                _expand_kalman_bus_isometric_(last_src_bus, dst_eb)
                if dst_eb._oblique_projector is None and src_engine.bus._oblique_projector is not None:
                    dst_eb._oblique_projector = _clone_oblique_projector_(src_engine.bus._oblique_projector, dk1)
                    dst_eb.register_buffer(
                        "biorth_jammer_basis",
                        _lift_jammer_basis_(src_engine.bus.biorth_jammer_basis, dk1),
                        persistent=False,
                    )
                dst_eb.inv_freq.zero_()
                if dst_hop_gates is not None and idx_eb < dst_hop_gates.numel():
                    dst_hop_gates.data[idx_eb] = 1e-8

    # 4. Expand `flow`, `extra_flows`, and `cycle_mixers` (`BipartiteSphericalCapMixer` / `ReversibleBlockCayleyHarmonicMixer`)
    _expand_symplectic_generator_(src_engine.flow.gen_form, dst_engine.flow.gen_form, bus_col_map, gen)
    _expand_symplectic_generator_(src_engine.flow.gen_world, dst_engine.flow.gen_world, bus_col_map, gen)

    n_src_extra = len(src_engine.extra_flows) if src_engine.extra_flows is not None else 0
    if dst_engine.extra_flows is not None:
        for idx_ef, dst_ef in enumerate(dst_engine.extra_flows):
            if src_engine.extra_flows is not None and idx_ef < n_src_extra:
                src_ef = src_engine.extra_flows[idx_ef]
                _expand_symplectic_generator_(src_ef.gen_form, dst_ef.gen_form, bus_col_map, gen)
                _expand_symplectic_generator_(src_ef.gen_world, dst_ef.gen_world, bus_col_map, gen)
            else:
                initialize_cayley_flow_as_nonsaddle_identity_(dst_ef, seed=int(seed) + 101 + idx_ef)

    if dst_engine.cycle_mixers is not None:
        n_src_mix = len(src_engine.cycle_mixers) if src_engine.cycle_mixers is not None else 0
        for idx_mx, dst_mx in enumerate(dst_engine.cycle_mixers):
            if src_engine.cycle_mixers is not None and idx_mx < n_src_mix:
                src_mx = src_engine.cycle_mixers[idx_mx]
                if isinstance(src_mx, BipartiteSphericalCapMixer) and isinstance(dst_mx, BipartiteSphericalCapMixer):
                    h0, h1 = src_mx.d_hidden, dst_mx.d_hidden
                    up_in_cols = (
                        [(j, j) for j in range(sc.d_form)]
                        + [(sc.d_form + j, cfg_work.d_form + j) for j in range(sc.d_world)]
                        + [(sc.d_form + sc.d_world + c_s, cfg_work.d_form + cfg_work.d_world + c_d) for c_s, c_d in bus_col_map]
                    )
                    up_out = [(j, j) for j in range(h0)] + [(h0 + j, h1 + j) for j in range(h0)]
                    up_zero = [j for j in range(h0, h1)] + [h1 + j for j in range(h0, h1)]
                    _copy_or_expand_e8_linear_(
                        src_mx.up_gate_e8,
                        dst_mx.up_gate_e8,
                        out_map=up_out,
                        in_block_map=(),
                        gen=gen,
                        zero_output_rows=up_zero,
                        in_col_map=up_in_cols,
                    )
                    dn_in_cols = [(j, j) for j in range(h0)]
                    dn_out = [(j, j) for j in range(sc.d_form)] + [(sc.d_form + j, cfg_work.d_form + j) for j in range(sc.d_world)]
                    dn_mapped = {o_d for _, o_d in dn_out}
                    dn_zero = [o for o in range(dst_mx.padded_out) if o not in dn_mapped]
                    _copy_or_expand_e8_linear_(
                        src_mx.down_e8,
                        dst_mx.down_e8,
                        out_map=dn_out,
                        in_block_map=(),
                        gen=gen,
                        zero_output_rows=dn_zero,
                        in_col_map=dn_in_cols,
                    )
                    dst_mx.cap_kappa.data.fill_(0.85)
                    dst_mx.cap_kappa.data[:h0].copy_(src_mx.cap_kappa.detach().to(dev)[:h0])
                    dst_mx.gain_form.copy_(src_mx.gain_form.detach().to(dev))
                    dst_mx.gain_world.copy_(src_mx.gain_world.detach().to(dev))
                elif isinstance(src_mx, ReversibleBlockCayleyHarmonicMixer) and isinstance(
                    dst_mx, ReversibleBlockCayleyHarmonicMixer
                ):
                    per_b = 2 * src_mx.block_size * src_mx.block_rank + 1
                    zw_cols = [(j, j) for j in range(sc.d_form)] + [
                        (sc.d_form + c_s, cfg_work.d_form + c_d) for c_s, c_d in bus_col_map
                    ]
                    nw0 = src_mx.n_blocks_w * per_b
                    _copy_or_expand_e8_linear_(
                        src_mx.gen_w_e8,
                        dst_mx.gen_w_e8,
                        out_map=[(j, j) for j in range(nw0)],
                        in_block_map=(),
                        gen=gen,
                        zero_output_rows=list(range(nw0, dst_mx.gen_w_e8.out_features)),
                        in_col_map=zw_cols,
                    )
                    zf_cols = [(j, j) for j in range(sc.d_world)] + [
                        (sc.d_world + c_s, cfg_work.d_world + c_d) for c_s, c_d in bus_col_map
                    ]
                    nf0 = src_mx.n_blocks_f * per_b
                    _copy_or_expand_e8_linear_(
                        src_mx.gen_f_e8,
                        dst_mx.gen_f_e8,
                        out_map=[(j, j) for j in range(nf0)],
                        in_block_map=(),
                        gen=gen,
                        zero_output_rows=list(range(nf0, dst_mx.gen_f_e8.out_features)),
                        in_col_map=zf_cols,
                    )
                    dst_mx.cap_kappa_w.data[: src_mx.n_blocks_w].copy_(src_mx.cap_kappa_w.detach().to(dev))
                    dst_mx.cap_kappa_f.data[: src_mx.n_blocks_f].copy_(src_mx.cap_kappa_f.detach().to(dev))
            else:
                if isinstance(dst_mx, BipartiteSphericalCapMixer):
                    if dst_mx.up_gate_e8.tau_base is not None:
                        dst_mx.up_gate_e8.tau_base.fill_(0.01)
                    if dst_mx.up_gate_e8.gamma_scar is not None:
                        dst_mx.up_gate_e8.gamma_scar.fill_(0.0)
                    _invalidate_e8_caches_(dst_mx.up_gate_e8)
                    if dst_mx.down_e8.tau_base is not None:
                        dst_mx.down_e8.tau_base.fill_(0.85)
                    if dst_mx.down_e8.gamma_scar is not None:
                        dst_mx.down_e8.gamma_scar.fill_(0.0)
                    _invalidate_e8_caches_(dst_mx.down_e8)
                    dst_mx.gain_form.data.fill_(0.35)
                    dst_mx.gain_world.data.fill_(0.40)
                    dst_mx.cap_kappa.data.fill_(-0.15)
                elif isinstance(dst_mx, ReversibleBlockCayleyHarmonicMixer):
                    if dst_mx.gen_w_e8.tau_base is not None:
                        dst_mx.gen_w_e8.tau_base.fill_(0.05)
                    if dst_mx.gen_w_e8.gamma_scar is not None:
                        dst_mx.gen_w_e8.gamma_scar.fill_(0.0)
                    if dst_mx.gen_f_e8.tau_base is not None:
                        dst_mx.gen_f_e8.tau_base.fill_(0.05)
                    if dst_mx.gen_f_e8.gamma_scar is not None:
                        dst_mx.gen_f_e8.gamma_scar.fill_(0.0)
                    dst_mx.cap_kappa_w.data.fill_(-0.15)
                    dst_mx.cap_kappa_f.data.fill_(-0.15)
                    _invalidate_e8_caches_(dst_mx.gen_w_e8)
                    _invalidate_e8_caches_(dst_mx.gen_f_e8)

    # 5. Expand `SphericalCapSimplexHead` (`out_form_anchors`, `out_world_anchors`, `out_bus_anchors`, `value_pole`)
    dst_engine.head.out_form_anchors.zero_()
    dst_engine.head.out_form_anchors[:v_n, : sc.d_form] = project_rows_to_unit_sphere(
        src_engine.head.out_form_anchors.detach().to(dev).float()[:v_n]
    )
    dst_engine.head.out_world_anchors.zero_()
    dst_engine.head.out_world_anchors[:v_n, : sc.d_world] = project_rows_to_unit_sphere(
        src_engine.head.out_world_anchors.detach().to(dev).float()[:v_n]
    )
    dst_engine.head.out_bus_anchors.zero_()
    src_bus_a = project_rows_to_unit_sphere(src_engine.head.out_bus_anchors.detach().to(dev).float()[:v_n])
    for c_s, c_d in bus_col_map:
        dst_engine.head.out_bus_anchors[:v_n, c_d] = src_bus_a[:, c_s]
    dst_engine.head.mix_weights.copy_(src_engine.head.mix_weights.detach().to(dev))
    dst_engine.head.temp_scale.copy_(src_engine.head.temp_scale.detach().to(dev))
    dst_engine.head.bus_score_norm_tau = float(src_engine.head.bus_score_norm_tau)
    dst_engine.head.world_jammer_alpha = float(src_engine.head.world_jammer_alpha)
    dst_engine.cfg.bus_score_norm_tau = float(src_engine.head.bus_score_norm_tau)
    dst_engine.cfg.world_jammer_alpha = float(src_engine.head.world_jammer_alpha)
    src_jb = getattr(src_engine.head, "world_jammer_basis", None)
    if isinstance(src_jb, torch.Tensor) and src_jb.numel() > 0:
        jb_dst = torch.zeros((src_jb.shape[0], dc.d_world), dtype=torch.float32, device=dev)
        jb_dst[:, : sc.d_world] = src_jb.detach().to(dev).float()
        dst_engine.head.set_world_jammer_basis_(jb_dst, alpha=src_engine.head.world_jammer_alpha)
    if src_engine.head.enable_adaptive_cap and dst_engine.head.enable_adaptive_cap:
        dst_engine.head.cap_adapt_gain.copy_(src_engine.head.cap_adapt_gain.detach().to(dev))
    dst_engine.head.value_pole.zero_()
    dst_engine.head.value_pole[0, : sc.d_world] = project_rows_to_unit_sphere(
        src_engine.head.value_pole.detach().to(dev).float()
    )[0]

    dst_engine.mos_domain_bank = _clone_mos_domain_bank_(src_engine.mos_domain_bank, bus_col_map)
    dst_engine.assert_zero_legacy_modules()
    return dst_engine


@torch.no_grad()
def _lift_single_bus_state_isometric_(
    src_state: KalmanBusState,
    dst_st: KalmanBusState,
    dst_cfg: ScarFieldConfig,
    dev: torch.device,
) -> None:
    bsz = src_state.w_fast.shape[0]
    g0, d_sub0, dk0 = src_state.w_fast.shape[1], src_state.w_fast.shape[2], src_state.w_fast.shape[3]
    g1, d_sub1, dk1 = dst_st.w_fast.shape[1], dst_st.w_fast.shape[2], dst_st.w_fast.shape[3]
    dw0 = src_state.h_origin.shape[-1]
    dw1 = dst_st.h_origin.shape[-1]
    if g1 < g0 or d_sub1 < d_sub0 or dk1 < dk0 or dw1 < dw0:
        raise ValueError("lift_kalman_bus_state_isometric requires destination dims >= source dims (up-projection)")

    src_wf = src_state.unpack_w_fast(torch.float32).to(dev)
    wf_dst = dst_st.unpack_w_fast(torch.float32)
    wf_dst[:, :g0, :d_sub0, :dk0] = src_wf
    dst_st.pack_w_fast_(wf_dst)
    dst_st.k_prev[:, :dk0] = src_state.k_prev.to(device=dev, dtype=dst_st.k_prev.dtype)
    dst_st.has_prev_key.copy_(src_state.has_prev_key.to(dev))

    rb_copy = min(src_state.recent_bytes.shape[1], dst_st.recent_bytes.shape[1])
    if rb_copy > 0:
        dst_st.recent_bytes[:, -rb_copy:] = src_state.recent_bytes[:, -rb_copy:].to(dev)
    dst_st.recent_len = min(int(src_state.recent_len), dst_st.recent_bytes.shape[1])

    r_copy = min(src_state.ring_keys.shape[1], dst_st.ring_keys.shape[1])
    if r_copy > 0:
        dst_st.ring_keys[:, -r_copy:, :dk0] = src_state.ring_keys[:, -r_copy:, :].to(
            device=dev, dtype=dst_st.ring_keys.dtype
        )
        src_rv = src_state.ring_vals[:, -r_copy:, :].to(device=dev, dtype=dst_st.ring_vals.dtype)
        for g_i in range(g0):
            for s_i in range(d_sub0):
                dst_st.ring_vals[:, -r_copy:, g_i * d_sub1 + s_i] = src_rv[:, :, g_i * d_sub0 + s_i]
        dst_st.ring_valid[:, -r_copy:] = src_state.ring_valid[:, -r_copy:].to(dev)
    dst_st.ring_ptr = 0

    dst_st.proper_time.copy_(src_state.proper_time.to(device=dev, dtype=dst_st.proper_time.dtype))
    dst_st.h_origin[:, :dw0] = src_state.h_origin.to(device=dev, dtype=dst_st.h_origin.dtype)
    dst_st.has_origin.copy_(src_state.has_origin.to(dev))
    dst_st.h_prev[:, :dw0] = src_state.h_prev.to(device=dev, dtype=dst_st.h_prev.dtype)
    if dst_st.origin_sum_norm is not None:
        if src_state.origin_sum_norm is not None:
            dst_st.origin_sum_norm.copy_(src_state.origin_sum_norm.to(device=dev, dtype=dst_st.origin_sum_norm.dtype))
        else:
            dst_st.origin_sum_norm.copy_(src_state.has_origin.to(device=dev, dtype=dst_st.origin_sum_norm.dtype))
    if dst_st.origin_count is not None:
        if src_state.origin_count is not None:
            dst_st.origin_count.copy_(src_state.origin_count.to(device=dev, dtype=dst_st.origin_count.dtype))
        else:
            dst_st.origin_count.copy_(src_state.has_origin.to(device=dev, dtype=dst_st.origin_count.dtype))
    if dst_st.origin_frozen is not None:
        if src_state.origin_frozen is not None:
            dst_st.origin_frozen.copy_(src_state.origin_frozen.to(device=dev, dtype=dst_st.origin_frozen.dtype))
        else:
            dst_st.origin_frozen.zero_()
    if dst_st.f2_patch_age is not None:
        if src_state.f2_patch_age is not None:
            dst_st.f2_patch_age.copy_(src_state.f2_patch_age.to(device=dev, dtype=dst_st.f2_patch_age.dtype))
        else:
            dst_st.f2_patch_age.zero_()

    rep_copy = min(src_state.repulsive_ring.shape[1], dst_st.repulsive_ring.shape[1])
    if rep_copy > 0:
        dst_st.repulsive_ring[:, :rep_copy, :dw0] = src_state.repulsive_ring[:, :rep_copy, :].to(
            device=dev, dtype=dst_st.repulsive_ring.dtype
        )
    dst_st.repulsive_ptr = int(src_state.repulsive_ptr % max(1, dst_st.repulsive_ring.shape[1]))

    if (
        src_state.biorth_pend_keys is not None
        and src_state.biorth_pend_vals is not None
        and src_state.biorth_pend_sal is not None
        and dst_st.biorth_pend_keys is not None
        and dst_st.biorth_pend_vals is not None
        and dst_st.biorth_pend_sal is not None
    ):
        plen_c = min(int(src_state.biorth_pend_len), dst_st.biorth_pend_keys.shape[1])
        if plen_c > 0:
            dst_st.biorth_pend_keys[:, :plen_c, :dk0] = src_state.biorth_pend_keys[:, :plen_c, :].to(
                device=dev, dtype=dst_st.biorth_pend_keys.dtype
            )
            src_pv = src_state.biorth_pend_vals[:, :plen_c, :].to(device=dev, dtype=dst_st.biorth_pend_vals.dtype)
            for g_i in range(g0):
                for s_i in range(d_sub0):
                    dst_st.biorth_pend_vals[:, :plen_c, g_i * d_sub1 + s_i] = src_pv[:, :, g_i * d_sub0 + s_i]
            dst_st.biorth_pend_sal[:, :plen_c] = src_state.biorth_pend_sal[:, :plen_c].to(
                device=dev, dtype=dst_st.biorth_pend_sal.dtype
            )
        dst_st.biorth_pend_len = plen_c

    if (
        src_state.biorth_valid is not None
        and src_state.biorth_keys is not None
        and src_state.biorth_vals is not None
        and src_state.biorth_salience is not None
        and dst_st.biorth_keys is not None
        and dst_st.biorth_vals is not None
        and dst_st.biorth_salience is not None
        and dst_st.biorth_valid is not None
    ):
        m_src = src_state.biorth_keys.shape[1]
        for s_slot in range(m_src):
            val_b = src_state.biorth_valid[:, s_slot].to(dev)
            k_lifted = torch.zeros((bsz, dk1), dtype=dst_st.biorth_keys.dtype, device=dev)
            k_lifted[:, :dk0] = src_state.biorth_keys[:, s_slot, :].to(device=dev, dtype=dst_st.biorth_keys.dtype)
            v_lifted = torch.zeros((bsz, dst_cfg.d_bus), dtype=dst_st.biorth_vals.dtype, device=dev)
            src_bv = src_state.biorth_vals[:, s_slot, :].to(device=dev, dtype=dst_st.biorth_vals.dtype)
            v_lifted.view(bsz, g1, d_sub1)[:, :g0, :d_sub0].copy_(src_bv.view(bsz, g0, d_sub0))
            sal_lifted = torch.where(
                val_b,
                src_state.biorth_salience[:, s_slot].to(device=dev, dtype=dst_st.biorth_salience.dtype),
                torch.full((bsz,), -1.0, dtype=dst_st.biorth_salience.dtype, device=dev),
            )
            biorthogonal_shock_bank_insert_step_(
                dst_st.biorth_keys,
                dst_st.biorth_vals,
                dst_st.biorth_salience,
                dst_st.biorth_valid,
                k_lifted,
                v_lifted,
                sal_lifted,
                write_thresh=0.0,
                num_buckets=dst_cfg.biorth_buckets,
            )


@torch.no_grad()
def lift_kalman_bus_state_isometric(
    src_state: KalmanBusState,
    dst_engine: ScarFieldEngine,
) -> KalmanBusState:
    """Losslessly lifts a live `O(1)` `KalmanBusState` (`Edge -> Core`, including all multi-hop `extra_states`)."""
    bsz = src_state.w_fast.shape[0]
    dev = next((p.device for p in dst_engine.parameters()), dst_engine.bus.inv_freq.device)
    dst_st = dst_engine.init_state(bsz, device=dev)
    _lift_single_bus_state_isometric_(src_state, dst_st, dst_engine.cfg, dev)
    if src_state.extra_states is not None and dst_st.extra_states is not None:
        for s_es, d_es in zip(src_state.extra_states, dst_st.extra_states):
            _lift_single_bus_state_isometric_(s_es, d_es, dst_engine.cfg, dev)
    return dst_st

"""Closed-Form Spectral Initialization (`SVD -> Gosset E8`) + Bipartite `S_form perp S_world` (`ScarField v10 F3`).

Initializes a `100% Tabula-Rasa` `ScarFieldEngine` at `step = 0` from raw UTF-8 byte transitions
of the clean training stream (`0` external open-weight models, `0` inherited `v7/v8/v9` checkpoints):
  1. Short-horizon (`lag = 1, 2`) directed `PPMI` `SVD` seeds `frontend.byte_form_poles` (left singular
     frame) and `frontend.reflex_cap_poles` / `head.out_form_anchors` (right singular frame), endowing
     `step = 0` with valid UTF-8 multibyte continuation geometry and calibrated Tsallis-1.5 surprise `s_t`.
  2. Medium-horizon (`lag = 3, 5, 8, 12`) symmetric `PPMI` projected onto the orthogonal complement of
     the leading orthographic subspace (`P_form_perp M_world P_form_perp`) seeds `byte_world_poles`,
     `out_world_anchors`, and `out_bus_anchors` (`S_form perp S_world`), blended with a deterministic
     Haar-orthogonal frame so rare/control bytes remain full-rank and well-separated on `S^{D-1}`.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import torch

from scar_field.e8_lattice import E8SphericalLinear, build_harmonic_unit_frame, project_rows_to_unit_sphere
from scar_field.engine import ScarFieldEngine
from scar_field.riemannian_muon import heal_all_e8_scars


def _directed_ppmi_matrix(counts: np.ndarray, smooth: float = 1.0) -> np.ndarray:
    """Computes smoothed `256 x 256` Tsallis-1.5 Algebraic Positive Mutual Information (`2 * (sqrt(r) - 1)_+`, `0` `log()`!)."""
    c = counts.astype(np.float64) + smooth
    total = float(c.sum())
    p_ij = c / total
    p_i = p_ij.sum(axis=1, keepdims=True)
    p_j = p_ij.sum(axis=0, keepdims=True)
    ratio = np.maximum(p_ij / np.maximum(p_i * p_j, 1e-15), 0.0)
    pmi_q15 = 2.0 * (np.sqrt(ratio) - 1.0)
    return np.maximum(pmi_q15, 0.0)


def _embed_256_into_dim(mat_256: torch.Tensor, target_dim: int, gen: torch.Generator, iso_mix: float = 0.32) -> torch.Tensor:
    """Maps a `[256, r]` spectral factor onto `S^{target_dim - 1}` blended with a Harmonic-isometric basis."""
    v_cnt, r_dim = mat_256.shape
    assert v_cnt == 256
    # Orthonormal harmonic map from `R^{min(r_dim, target_dim)}` into `R^{target_dim}` (`0` Gaussians!)
    k = min(r_dim, target_dim)
    dim_m = max(target_dim, k)
    q_orth = build_harmonic_unit_frame(dim_m, dim_m, generator=gen)
    spec_proj = mat_256[:, :k].float() @ q_orth[:k, :target_dim]
    spec_unit = project_rows_to_unit_sphere(spec_proj)

    # Full-rank tight harmonic anchor basis so rare bytes (`0x00..0x1F`, `0x80..0xFF`) never collapse together
    iso_unit = build_harmonic_unit_frame(v_cnt, target_dim, generator=gen)

    active_row = (mat_256.norm(dim=-1, keepdim=True) > 1e-5).float()
    blended = active_row * ((1.0 - iso_mix) * spec_unit + iso_mix * iso_unit) + (1.0 - active_row) * iso_unit
    return project_rows_to_unit_sphere(blended)


@torch.no_grad()
def compute_bipartite_ppmi_frames(
    sample_byte_chunks: Sequence[bytes | bytearray | np.ndarray],
    orth_proj_rank: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Extracts `(F_left [256, 256], F_right [256, 256], W_sem [256, 256], telemetry)` from raw UTF-8 bytes."""
    c_form = np.zeros((256, 256), dtype=np.float64)
    c_world = np.zeros((256, 256), dtype=np.float64)
    total_bytes = 0

    for ch in sample_byte_chunks:
        arr = np.frombuffer(ch, dtype=np.uint8) if isinstance(ch, (bytes, bytearray)) else np.asarray(ch, dtype=np.uint8)
        n = int(arr.size)
        if n < 4:
            continue
        total_bytes += n
        # Directed short-horizon orthographic/syntactic transitions (`lag = 1, 2`)
        np.add.at(c_form, (arr[:-1], arr[1:]), 1.0)
        if n > 2:
            np.add.at(c_form, (arr[:-2], arr[2:]), 0.45)

        # Wider symmetric morpheme/concept co-occurrence (`lag = 3, 5, 8, 12`)
        for lag, w_lag in ((3, 1.0), (5, 0.85), (8, 0.70), (12, 0.55)):
            if n > lag:
                a_src, a_dst = arr[:-lag], arr[lag:]
                np.add.at(c_world, (a_src, a_dst), w_lag)
                np.add.at(c_world, (a_dst, a_src), w_lag)

    ppmi_f = torch.from_numpy(_directed_ppmi_matrix(c_form, smooth=0.5)).float()
    ppmi_w = torch.from_numpy(_directed_ppmi_matrix(c_world, smooth=0.5)).float()

    u_f, s_f, vh_f = torch.linalg.svd(ppmi_f, full_matrices=False)
    rt_sf = torch.sqrt(s_f.clamp(min=0.0)).unsqueeze(0)
    f_left = u_f * rt_sf
    f_right = vh_f.T * rt_sf

    # Enforce bipartite subspace separation: remove top `orth_proj_rank` orthographic modes from `ppmi_w`
    k_p = min(max(1, int(orth_proj_rank)), 64)
    u_top = u_f[:, :k_p]  # [256, k_p]
    proj_perp = torch.eye(256, dtype=torch.float32) - (u_top @ u_top.T)
    ppmi_w_perp = proj_perp @ ppmi_w @ proj_perp
    u_w, s_w, _ = torch.linalg.svd(ppmi_w_perp, full_matrices=False)
    w_sem = u_w * torch.sqrt(s_w.clamp(min=0.0)).unsqueeze(0)

    # Measure subspace leakage `<U_form_top, U_world_top>` (`-> 0.0` by construction!)
    subspace_leak = float(torch.linalg.matrix_norm(u_top.T @ u_w[:, :k_p], ord=2).item())
    telemetry = {
        "spectral_sample_bytes": float(total_bytes),
        "form_top1_singular_val": round(float(s_f[0].item()), 4),
        "world_perp_top1_singular_val": round(float(s_w[0].item()), 4),
        "form_vs_world_subspace_spectral_cos": round(subspace_leak, 6),
    }
    return f_left, f_right, w_sem, telemetry


@torch.no_grad()
def initialize_tabula_rasa_v10_spectral_(
    eng: ScarFieldEngine,
    sample_byte_chunks: Sequence[bytes | bytearray | np.ndarray],
    seed: int = 20261001,
) -> Dict[str, float]:
    """Seeds `eng` strictly Tabula-Rasa (`step = 0`) with closed-form `SVD -> Gosset E8` geometry."""
    eng.assert_zero_legacy_modules()
    dev = eng.frontend.byte_form_poles.device
    dtype = eng.frontend.byte_form_poles.dtype
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    # 1. Re-seed all `E8SphericalLinear` operators cleanly from `seed` via Harmonic Tight Frames (`0` Gaussians!)
    for mod in eng.modules():
        if isinstance(mod, E8SphericalLinear):
            if mod.weight_sphere is not None:
                w_harm = build_harmonic_unit_frame(mod.out_features, mod.in_features, generator=gen)
                mod.weight_sphere.copy_(w_harm.to(device=dev, dtype=dtype))
            if mod.a_scar is not None and mod.b_scar is not None:
                a_harm = build_harmonic_unit_frame(mod.scar_rank, mod.in_features, generator=gen)
                b_harm = build_harmonic_unit_frame(mod.out_features, mod.scar_rank, generator=gen)
                mod.a_scar.copy_(a_harm.to(device=dev, dtype=dtype))
                mod.b_scar.copy_(b_harm.to(device=dev, dtype=dtype))
            mod._cached_q_key = None
            mod._cached_w_q_rot = None
            mod._cached_w_q_rot_bf16 = None
            mod._cached_nograd_key = None
            mod._cached_a_t = None
            mod._cached_b_t = None

    # 2. Compute closed-form bipartite PPMI SVD frames from raw UTF-8 chunks
    f_left, f_right, w_sem, stats = compute_bipartite_ppmi_frames(sample_byte_chunks, orth_proj_rank=16)

    bf_poles = _embed_256_into_dim(f_left, eng.cfg.d_form, gen=gen, iso_mix=0.28).to(device=dev, dtype=dtype)
    # Share the same orthogonal harmonic rotation into `R^{d_form}` between `f_left` and `f_right` so `<bf_i, rf_j>`
    # preserves directed transition resonance `PPMI_form(i -> j)` at `step = 0`!
    gen_shared_f = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
    k_f = min(256, eng.cfg.d_form)
    dim_mf = max(eng.cfg.d_form, k_f)
    q_f = build_harmonic_unit_frame(dim_mf, dim_mf, generator=gen_shared_f)
    iso_f = build_harmonic_unit_frame(256, eng.cfg.d_form, generator=gen_shared_f)
    bf_coupled = project_rows_to_unit_sphere(0.75 * project_rows_to_unit_sphere(f_left[:, :k_f] @ q_f[:k_f, : eng.cfg.d_form]) + 0.25 * iso_f)
    rf_coupled = project_rows_to_unit_sphere(0.75 * project_rows_to_unit_sphere(f_right[:, :k_f] @ q_f[:k_f, : eng.cfg.d_form]) + 0.25 * iso_f)

    eng.frontend.byte_form_poles.copy_(bf_coupled.to(device=dev, dtype=dtype))
    eng.frontend.reflex_cap_poles.copy_(rf_coupled.to(device=dev, dtype=dtype))
    eng.head.out_form_anchors.copy_(rf_coupled.to(device=dev, dtype=dtype))

    # World & Bus poles live in the orthogonal semantic frame `w_sem` (`S_form perp S_world`)
    gen_w = torch.Generator(device="cpu").manual_seed(int(seed) + 53)
    bw_poles = _embed_256_into_dim(w_sem, eng.cfg.d_world, gen=gen_w, iso_mix=0.36).to(device=dev, dtype=dtype)
    eng.frontend.byte_world_poles.copy_(bw_poles)
    eng.head.out_world_anchors.copy_(bw_poles)

    gen_b = torch.Generator(device="cpu").manual_seed(int(seed) + 97)
    bb_poles = _embed_256_into_dim(w_sem, eng.cfg.d_bus, gen=gen_b, iso_mix=0.35).to(device=dev, dtype=dtype)
    eng.head.out_bus_anchors.copy_(bb_poles)

    # 3. Project/heal Gosset E8 substrate cleanly onto `1.000 bpw` lattice neighborhood
    healed_cnt = heal_all_e8_scars(eng)
    stats["healed_e8_operators"] = float(healed_cnt if isinstance(healed_cnt, int) else healed_cnt.get("num_healed_operators", 0))

    # Check maximum off-diagonal pole cosine (`< 0.92` ensures zero collapsed byte pairs!)
    sim_w = (bw_poles.float() @ bw_poles.float().T) - 2.0 * torch.eye(256, device=dev)
    stats["max_offdiag_world_pole_cos"] = round(float(sim_w.max().item()), 4)
    return stats

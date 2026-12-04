"""ScarField v10.0-P1 — Direct Biorthogonal Contrastive Pull-Push Geometry on `S_world x S_form`.

Implements Track `P1` from `SCARFIELD_V10_FRONTIER_RESEARCH_ROADMAP.md` (100% Pure Zero-Legacy,
Zero External Open-Weight Teachers, Zero `Softmax`/`exp`):
  1. **Concept-Coalescent Pull on `S^{D_w - 1}` (`L_world_pull`)**:
     Coalesces arbitrary surface paraphrases, telegraphic shorthands (`"dna 3d"`, `"nave 3d"`),
     and multilingual `(PT, EN, ES, FR)` phrasings of the same concept `c` onto a single tight
     spherical cap on `S_world` right at the prompt-to-generation boundary (`t_trig`).
  2. **Biorthogonal Spherical-Cap Repulsion on `S^{D_w - 1}` (`L_world_push`)**:
     Actively repels distinct concepts `(c_i != c_k)` whose prompt trajectories approach closer
     than `kappa_sep = 0.12` (`> 83.1 deg` geodesic separation), plus a hard-neighbor worst-case
     hinge eliminating adjacent-capsule collisions (e.g. `"dna 3d"` vs. `"espaçonave em 3D"`).
  3. **Bipartite Syntax/Language Separation on `S^{D_f - 1}` (`L_form_disentangle`)**:
     Clusters `h_form[t_trig]` by target language/mode (`PT, EN, ES, FR, Code`) while keeping
     `h_world[t_trig]` language-invariant, realizing true bipartite factorization `Form x World`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch

from scar_field.e8_lattice import project_rows_to_unit_sphere


class _LazyDeviceP1Metrics(Mapping):
    """Zero-Sync device-backed `P1` metrics dict; materializes host floats only on explicit access."""

    _KEYS = ("p1_loss", "world_pos_cos", "world_neg_mean_cos", "world_neg_max_cos")
    _DECIMALS = (5, 4, 4, 4)

    def __init__(self, metrics_t: torch.Tensor) -> None:
        self.device_metrics_tensor = metrics_t.detach().float().reshape(4)
        self._host_cache: Optional[Dict[str, float]] = None

    def flush_host(self) -> Dict[str, float]:
        if self._host_cache is None:
            vals = self.device_metrics_tensor.cpu().tolist()
            self._host_cache = {
                k: round(float(v), d) for k, v, d in zip(self._KEYS, vals, self._DECIMALS)
            }
        return dict(self._host_cache)

    def __getitem__(self, key: str) -> float:
        return self.flush_host()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._KEYS)

    def __len__(self) -> int:
        return len(self._KEYS)

    def __repr__(self) -> str:
        return repr(self.flush_host())


LANG_TO_ID: Dict[str, int] = {
    "pt": 0,
    "en": 1,
    "es": 2,
    "fr": 3,
    "code": 4,
}


@dataclass
class ContrastiveP1BatchMeta:
    """Per-row semantic concept & language metadata aligned with `[B, T]` training batches."""

    prompt_span_mask: torch.Tensor   # [B, T] float32 (`1.0` over active turn's User prompt bytes)
    trigger_indices: torch.Tensor    # [B] int64 (index of last prompt prefix byte before Assistant token 0)
    concept_ids: torch.Tensor        # [B] int64 (`>= 0` for canonical concepts; `-1` for OOC / generic PIN)
    lang_ids: torch.Tensor           # [B] int64 (`0=pt, 1=en, 2=es, 3=fr, 4=code, -1=none`)


def extract_bipartite_turn_poles(
    hw_seq: torch.Tensor,
    hf_seq: torch.Tensor,
    meta: ContrastiveP1BatchMeta,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extracts `(u_world [B, D_w], u_form [B, D_f])` on unit spheres at the active turn boundary."""
    bsz, seq_len, d_w = hw_seq.shape
    d_f = hf_seq.shape[-1]
    dev = hw_seq.device

    pm = meta.prompt_span_mask.to(device=dev, dtype=hw_seq.dtype).unsqueeze(-1)  # [B, T, 1]
    denom = pm.sum(dim=1).clamp(min=1.0)                                         # [B, 1]
    hw_span_mean = project_rows_to_unit_sphere((hw_seq * pm).sum(dim=1) / denom)

    trig = meta.trigger_indices.to(device=dev, dtype=torch.long).clamp(0, seq_len - 1)
    hw_trig = hw_seq.gather(1, trig.view(bsz, 1, 1).expand(bsz, 1, d_w)).squeeze(1)
    hf_trig = hf_seq.gather(1, trig.view(bsz, 1, 1).expand(bsz, 1, d_f)).squeeze(1)

    u_world = project_rows_to_unit_sphere(0.70 * hw_span_mean + 0.30 * hw_trig)
    u_form = project_rows_to_unit_sphere(hf_trig)
    return u_world, u_form


@torch.no_grad()
def compute_biorthogonal_contrastive_p1_loss(
    hw_seq: torch.Tensor,
    hf_seq: torch.Tensor,
    meta: ContrastiveP1BatchMeta,
    kappa_world_sep: float = 0.12,
    kappa_hard_neg: float = 0.22,
    kappa_form_pull: float = 0.55,
    kappa_form_sep: float = 0.15,
    async_mode: Optional[bool] = None,
) -> Tuple[torch.Tensor, Mapping[str, float]]:
    """Computes pure `C^1` spherical-cap Pull-Push loss on `(S_world, S_form)` with zero `Softmax`."""
    u_world, u_form = extract_bipartite_turn_poles(hw_seq, hf_seq, meta)
    dev = hw_seq.device
    c_ids = meta.concept_ids.to(device=dev, dtype=torch.long)
    l_ids = meta.lang_ids.to(device=dev, dtype=torch.long)
    bsz = int(c_ids.shape[0])

    eye_mask = torch.eye(bsz, dtype=torch.bool, device=dev)
    valid_c = c_ids >= 0
    valid_pair_c = valid_c.unsqueeze(1) & valid_c.unsqueeze(0) & (~eye_mask)

    gram_w = u_world @ u_world.T  # [B, B] exact cosines on `S^{D_w - 1}`
    pos_c_mask = valid_pair_c & (c_ids.unsqueeze(1) == c_ids.unsqueeze(0))
    neg_c_mask = valid_pair_c & (c_ids.unsqueeze(1) != c_ids.unsqueeze(0))

    pos_f = pos_c_mask.float()
    pos_cnt = pos_f.sum()
    has_pos = pos_cnt > 0.0
    mean_pos_cos_t = torch.where(has_pos, (gram_w * pos_f).sum() / pos_cnt.clamp(min=1.0), gram_w.new_ones(()))
    loss_w_pull = torch.where(has_pos, 1.0 - mean_pos_cos_t, gram_w.new_zeros(()))

    neg_f = neg_c_mask.float()
    neg_cnt = neg_f.sum()
    has_neg = neg_cnt > 0.0
    exc_sep = (gram_w - kappa_world_sep).clamp(min=0.0) * neg_f
    masked_neg_gram = torch.where(neg_c_mask, gram_w, -2.0)
    has_neg_row = neg_c_mask.any(dim=-1)
    row_hard_exc = torch.where(
        has_neg_row, (masked_neg_gram.max(dim=-1).values - kappa_hard_neg).clamp(min=0.0), 0.0
    )
    sep_cnt = (exc_sep > 0.0).float().sum()
    mean_sep_sq = torch.where(sep_cnt > 0.0, (exc_sep * exc_sep).sum() / sep_cnt.clamp(min=1.0), gram_w.new_zeros(()))
    hard_cnt = (row_hard_exc > 0.0).float().sum()
    mean_hard_sq = torch.where(
        hard_cnt > 0.0, (row_hard_exc * row_hard_exc).sum() / hard_cnt.clamp(min=1.0), gram_w.new_zeros(())
    )
    loss_w_push = torch.where(has_neg, mean_sep_sq + 0.85 * mean_hard_sq, gram_w.new_zeros(()))
    max_neg_cos_t = torch.where(has_neg, masked_neg_gram.amax(), gram_w.new_zeros(()))
    mean_neg_cos_t = torch.where(has_neg, (gram_w * neg_f).sum() / neg_cnt.clamp(min=1.0), gram_w.new_zeros(()))

    # Bipartite `S_form` language/register separation (`PT, EN, ES, FR, Code`)
    valid_l = l_ids >= 0
    valid_pair_l = valid_l.unsqueeze(1) & valid_l.unsqueeze(0) & (~eye_mask)
    gram_f = u_form @ u_form.T
    same_l_mask = valid_pair_l & (l_ids.unsqueeze(1) == l_ids.unsqueeze(0))
    diff_l_mask = valid_pair_l & (l_ids.unsqueeze(1) != l_ids.unsqueeze(0))

    same_f = same_l_mask.float()
    same_cnt = same_f.sum()
    def_f = (kappa_form_pull - gram_f).clamp(min=0.0) * same_f
    loss_same = torch.where(same_cnt > 0.0, (def_f * def_f).sum() / same_cnt.clamp(min=1.0), gram_f.new_zeros(()))

    diff_f = diff_l_mask.float()
    diff_cnt = diff_f.sum()
    exc_f = (gram_f - kappa_form_sep).clamp(min=0.0) * diff_f
    loss_diff = torch.where(diff_cnt > 0.0, (exc_f * exc_f).sum() / diff_cnt.clamp(min=1.0), gram_f.new_zeros(()))
    loss_f = loss_same + loss_diff

    loss_p1_total = 0.65 * loss_w_pull + 1.15 * loss_w_push + 0.25 * loss_f
    metrics_t = torch.stack((loss_p1_total.detach(), mean_pos_cos_t, mean_neg_cos_t, max_neg_cos_t))
    lazy = _LazyDeviceP1Metrics(metrics_t)
    use_async = (dev.type in ("cuda", "mps")) if async_mode is None else bool(async_mode)
    return loss_p1_total, (lazy if use_async else lazy.flush_host())


@torch.no_grad()
def compute_biorthogonal_contrastive_p1_discrepancies(
    hw_seq: torch.Tensor,
    hf_seq: torch.Tensor,
    meta: ContrastiveP1BatchMeta,
    kappa_world_sep: float = 0.12,
    kappa_hard_neg: float = 0.22,
    kappa_form_pull: float = 0.55,
    kappa_form_sep: float = 0.15,
    async_mode: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Mapping[str, float]]:
    """Closed-form `torch.no_grad()` Riemannian tangent discrepancies `(ghw_p1, ghf_p1, metrics)` for `P1`."""
    assert not torch.is_grad_enabled()
    bsz, seq_len, _ = hw_seq.shape
    dev = hw_seq.device

    u_world, u_form = extract_bipartite_turn_poles(hw_seq, hf_seq, meta)
    c_ids = meta.concept_ids.to(device=dev, dtype=torch.long)
    l_ids = meta.lang_ids.to(device=dev, dtype=torch.long)
    eye_mask = torch.eye(bsz, dtype=torch.bool, device=dev)

    valid_c = c_ids >= 0
    valid_pair_c = valid_c.unsqueeze(1) & valid_c.unsqueeze(0) & (~eye_mask)
    gram_w = u_world @ u_world.T
    pos_c = valid_pair_c & (c_ids.unsqueeze(1) == c_ids.unsqueeze(0))
    neg_c = valid_pair_c & (c_ids.unsqueeze(1) != c_ids.unsqueeze(0))

    gu_world = torch.zeros_like(u_world)
    pos_f = pos_c.float()
    pos_cnt = pos_f.sum()
    has_pos = pos_cnt > 0.0
    pos_row_cnt = pos_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean_pos_cos_t = torch.where(has_pos, (gram_w * pos_f).sum() / pos_cnt.clamp(min=1.0), gram_w.new_ones(()))
    loss_w_pull_t = torch.where(has_pos, 1.0 - mean_pos_cos_t, gram_w.new_zeros(()))
    gu_world.add_((pos_f @ u_world) / pos_row_cnt, alpha=-(2.0 * 0.65))

    neg_f = neg_c.float()
    neg_cnt = neg_f.sum()
    has_neg = neg_cnt > 0.0
    exc_mat = (gram_w - kappa_world_sep).clamp(min=0.0) * neg_f
    act_neg_row = (exc_mat > 0.0).float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    masked_neg_gram = torch.where(neg_c, gram_w, -2.0)
    max_neg_cos_t = torch.where(has_neg, masked_neg_gram.amax(), gram_w.new_zeros(()))
    mean_neg_cos_t = torch.where(has_neg, (gram_w * neg_f).sum() / neg_cnt.clamp(min=1.0), gram_w.new_zeros(()))

    # 1. Per-row active violating negative repulsion (`O(1)` per row, zero `O(B^2)` dilution!)
    gu_world.add_((exc_mat @ u_world) / act_neg_row, alpha=(2.0 * 1.15))

    # 2. Per-row Hardest-Negative Hinge (`exc_hard_row = (max_{j != i} cos_{ij} - kappa_hard_neg)_+`)
    has_neg_row = neg_c.any(dim=-1)
    row_hard_cos, row_hard_idx = masked_neg_gram.max(dim=-1)  # [B]
    row_exc_hard = torch.where(has_neg_row, (row_hard_cos - kappa_hard_neg).clamp(min=0.0), 0.0)  # [B]
    gu_world.add_(
        row_exc_hard.unsqueeze(-1) * u_world[row_hard_idx],
        alpha=(2.0 * 1.15 * 0.85),
    )
    sep_cnt = (exc_mat > 0.0).float().sum()
    sep_sq_t = torch.where(sep_cnt > 0.0, (exc_mat * exc_mat).sum() / sep_cnt.clamp(min=1.0), gram_w.new_zeros(()))
    hard_cnt = (row_exc_hard > 0.0).float().sum()
    hard_sq_t = torch.where(
        hard_cnt > 0.0, (row_exc_hard * row_exc_hard).sum() / hard_cnt.clamp(min=1.0), gram_w.new_zeros(())
    )
    loss_w_push_t = torch.where(has_neg, sep_sq_t + 0.85 * hard_sq_t, gram_w.new_zeros(()))

    gu_world = gu_world - (gu_world * u_world).sum(dim=-1, keepdim=True) * u_world

    # Bipartite `S_form` register clustering/separation
    valid_l = l_ids >= 0
    valid_pair_l = valid_l.unsqueeze(1) & valid_l.unsqueeze(0) & (~eye_mask)
    gram_f = u_form @ u_form.T
    same_l = valid_pair_l & (l_ids.unsqueeze(1) == l_ids.unsqueeze(0))
    diff_l = valid_pair_l & (l_ids.unsqueeze(1) != l_ids.unsqueeze(0))

    gu_form = torch.zeros_like(u_form)
    same_f = same_l.float()
    same_cnt = same_f.sum()
    def_mat = (kappa_form_pull - gram_f).clamp(min=0.0) * same_f
    s_row_cnt = (def_mat > 0.0).float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    loss_same_t = torch.where(same_cnt > 0.0, (def_mat * def_mat).sum() / same_cnt.clamp(min=1.0), gram_f.new_zeros(()))
    gu_form.add_((def_mat @ u_form) / s_row_cnt, alpha=-(4.0 * 0.25))

    diff_f = diff_l.float()
    diff_cnt = diff_f.sum()
    ef_mat = (gram_f - kappa_form_sep).clamp(min=0.0) * diff_f
    d_row_cnt = (ef_mat > 0.0).float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    loss_diff_t = torch.where(diff_cnt > 0.0, (ef_mat * ef_mat).sum() / diff_cnt.clamp(min=1.0), gram_f.new_zeros(()))
    gu_form.add_((ef_mat @ u_form) / d_row_cnt, alpha=(4.0 * 0.25))
    loss_f_t = loss_same_t + loss_diff_t

    gu_form = gu_form - (gu_form * u_form).sum(dim=-1, keepdim=True) * u_form

    # Broadcast `O(1)` per-token tangent discrepancies matching `ScarFieldHarmonicNativeTrainer`'s `1 / (B*T)` token average
    pm = meta.prompt_span_mask.to(device=dev, dtype=hw_seq.dtype).unsqueeze(-1)
    ghw_p1 = (0.70 * gu_world.unsqueeze(1)) * pm
    ghf_p1 = torch.zeros_like(hf_seq)

    trig = meta.trigger_indices.to(device=dev, dtype=torch.long).clamp(0, seq_len - 1)
    b_arange = torch.arange(bsz, device=dev)
    ghw_p1[b_arange, trig, :] += 0.30 * gu_world
    ghf_p1[b_arange, trig, :] += gu_form

    loss_tot_t = 0.65 * loss_w_pull_t + 1.15 * loss_w_push_t + 0.25 * loss_f_t
    metrics_t = torch.stack((loss_tot_t, mean_pos_cos_t, mean_neg_cos_t, max_neg_cos_t))
    lazy = _LazyDeviceP1Metrics(metrics_t)
    use_async = (dev.type in ("cuda", "mps")) if async_mode is None else bool(async_mode)
    return ghw_p1, ghf_p1, (lazy if use_async else lazy.flush_host())

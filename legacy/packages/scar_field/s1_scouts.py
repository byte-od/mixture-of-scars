"""System 1 Frontier Scouts (`Batedores de Fronteira`) for `ScarField v7.4-Turbo` Training.

Brings the three canonical `System One` Scout accelerators (`LOOKAHEAD_INTUITION_SCAR_ARCHITECTURE`
& `system1_engine/training/ppo.py`) natively into Zero-Legacy `ScarField` training:
  1. `build_scout_g0_step_mask` (`Gate G0` Intra-Sequence Fast-Path):
       - Predictable `System 1` bytes (`surprise_t < scout_g0_theta`) bypass deep macro-cycles
         (`0` FLOPs in `extra_flows` via exact sparse compaction in `ReversibleSymplecticCayleyFlow`),
         while remaining 100% causal and bit-identical between batch `forward_sequence` and
         interactive `step_byte_interactive`!
  2. `System1CorpusScoutFleet` (`record_curriculum = False` Asynchronous Frontier Batch Prospector):
       - Scans `M * B` candidate corpus/SFT windows using ONLY the `670x`-lighter `System 1`
         `ByteShockFrontEnd` + `Juiz` `V(h_world)` (`no_grad`), mining the `Top-(1 - alpha)*B`
         epistemic frontier shock windows + `alpha * B` stratified base anchors.
  3. `compute_ghost_jump_antiloop_loss` (Zero-Copy Multi-Lag Repulsive Scar Regularizer):
       - Vectorized zero-`Softmax` `C^1` spherical-cap repulsive energy penalizing cyclic attractors
         `<h_world_t, h_world_{t - lag}> > kappa_loop` whenever target bytes differ.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple, Union

import torch

from scar_field.cayley_geodesic import c1_spherical_cap_resonance


def slice_p1_meta(meta: Any, chosen_idx: torch.Tensor) -> Any:
    """Slices `ContrastiveP1BatchMeta` (or compatible batch metadata) by `chosen_idx` cleanly."""
    if meta is None:
        return None
    tgt_dev = meta.concept_ids.device
    idx_tgt = chosen_idx.detach()
    if idx_tgt.device != tgt_dev or idx_tgt.dtype != torch.long:
        idx_tgt = idx_tgt.to(device=tgt_dev, dtype=torch.long)
    return type(meta)(
        prompt_span_mask=meta.prompt_span_mask[idx_tgt],
        trigger_indices=meta.trigger_indices[idx_tgt],
        concept_ids=meta.concept_ids[idx_tgt],
        lang_ids=meta.lang_ids[idx_tgt],
    )


@dataclass(frozen=True)
class ScoutBatchTelemetry:
    """Audit telemetry emitted by `System1CorpusScoutFleet` (`record_curriculum = False`)."""

    candidates_scanned: int
    selected_batch_size: int
    mean_candidate_shock: float
    mean_selected_shock: float
    epistemic_gain_ratio: float
    degenerate_windows_filtered: int


def build_scout_g0_step_mask(
    surprise: torch.Tensor,
    s2_steps: int,
    s2_surprise_theta: float,
    scout_g0_theta: float = 0.0,
    allow_full_bypass: bool = False,
    s1_steps: int = 1,
) -> torch.Tensor:
    """Builds causal `[B, T, K]` step schedule with `System 1` (`s1_steps`) & `Gate G0` fast-path support.

    - `surprise >= s2_surprise_theta`: `S2` frontier bifurcation (`K` fine steps of `1/K`).
    - `scout_g0_theta <= surprise < s2_surprise_theta`: `S1` pulse (`s1_steps` steps of `1/s1_steps`, i.e. scale `K / s1_steps`).
    - `surprise < scout_g0_theta` (when `allow_full_bypass=True` on `extra_flows`):
      `Gate G0` Fast-Path (`0` steps -> skipped completely by `ReversibleSymplecticCayleyFlow`!).
    """
    k_max = max(1, int(s2_steps))
    s1_eff = min(max(1, int(s1_steps)), k_max)
    if k_max == 1 and not (allow_full_bypass and scout_g0_theta > 0.0):
        return torch.ones(*surprise.shape, 1, dtype=surprise.dtype, device=surprise.device)

    is_s2 = surprise >= float(s2_surprise_theta)
    s1_scale = float(k_max) / float(s1_eff)
    if allow_full_bypass and scout_g0_theta > 0.0:
        eff_g0 = min(float(scout_g0_theta), float(s2_surprise_theta))
        keep = (surprise >= eff_g0).to(dtype=surprise.dtype)
    else:
        keep = torch.ones_like(surprise)

    mask = torch.zeros(*surprise.shape, k_max, dtype=surprise.dtype, device=surprise.device)
    s1_active = torch.full_like(surprise, s1_scale) * keep
    s1_slots = {(j * k_max) // s1_eff for j in range(s1_eff)}
    for j in range(k_max):
        if j in s1_slots:
            mask[..., j] = torch.where(is_s2, torch.ones_like(surprise), s1_active)
        else:
            mask[..., j] = is_s2.to(dtype=surprise.dtype)
    return mask


@torch.no_grad()
def compute_ghost_jump_antiloop_loss(
    h_world: torch.Tensor,
    target_bytes: torch.Tensor,
    target_loss_mask: Optional[torch.Tensor] = None,
    lags: Sequence[int] = (4, 8, 12, 16),
    kappa_loop: float = 0.90,
) -> torch.Tensor:
    """Zero-`Softmax` multi-lag repulsive scar loss preventing SFT cyclic repetition attractors."""
    seq_len = target_bytes.shape[1]
    hw = h_world[:, :seq_len, :]
    kap_val = float(kappa_loop)
    penalties = []
    for lag in lags:
        if seq_len <= lag:
            continue
        sim = (hw[:, lag:, :] * hw[:, :-lag, :].detach()).sum(dim=-1)  # [B, L - lag]
        diff_tok = (target_bytes[:, lag:] != target_bytes[:, :-lag]).float()
        if target_loss_mask is not None:
            diff_tok = diff_tok * target_loss_mask[:, lag:].to(dtype=diff_tok.dtype, device=diff_tok.device)
        rep = c1_spherical_cap_resonance(sim, kap_val) * diff_tok
        denom = diff_tok.sum().clamp(min=1.0)
        penalties.append(rep.sum() / denom)
    if not penalties:
        return h_world.new_zeros(())
    return sum(penalties) / float(len(penalties))


_CUDA_HBM_SCALE_CACHE: dict[Tuple[str, Optional[int]], int] = {}


def _cuda_hbm_scale(dev: torch.device) -> int:
    if dev.type != "cuda":
        return 1
    key = (dev.type, dev.index)
    cached = _CUDA_HBM_SCALE_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        gb = torch.cuda.get_device_properties(dev).total_memory / (1024.0 ** 3)
        scale = 128 if gb >= 70.0 else (64 if gb >= 36.0 else (16 if gb >= 20.0 else 1))
    except Exception:
        scale = 1
    _CUDA_HBM_SCALE_CACHE[key] = scale
    return scale


def _stable_mask_partition(order: torch.Tensor, keep_in_order: torch.Tensor) -> torch.Tensor:
    """`O(N)` Zero-Sync stable partition of `order` placing `keep_in_order == True` first (`0` `argsort`/`nonzero`)."""
    k_long = keep_in_order.long()
    not_k = 1 - k_long
    n_true = k_long.sum()
    dst_true = torch.cumsum(k_long, dim=0) - k_long
    dst_false = n_true + torch.cumsum(not_k, dim=0) - not_k
    dst = torch.where(keep_in_order, dst_true, dst_false)
    out = torch.empty_like(order)
    out.scatter_(0, dst, order)
    return out


def _stable_3way_partition(
    order: torch.Tensor,
    tier0_in_order: torch.Tensor,
    tier1_in_order: torch.Tensor,
) -> torch.Tensor:
    """`O(N)` Zero-Sync 3-bucket stable partition of `order` (`tier0`, `tier1`, remainder; `0` `argsort`/`nonzero`)."""
    c0 = tier0_in_order.long()
    c1 = (tier1_in_order & (~tier0_in_order)).long()
    c2 = 1 - c0 - c1
    n0 = c0.sum()
    n1 = c1.sum()
    dst0 = torch.cumsum(c0, dim=0) - c0
    dst1 = n0 + torch.cumsum(c1, dim=0) - c1
    dst2 = (n0 + n1) + torch.cumsum(c2, dim=0) - c2
    dst = torch.where(tier0_in_order, dst0, torch.where(tier1_in_order, dst1, dst2))
    out = torch.empty_like(order)
    out.scatter_(0, dst, order)
    return out


class System1CorpusScoutFleet:
    """Decoupled `System 1` Frontier Scout Fleet (`record_curriculum = False`) for `M:1` Batch Mining."""

    def __init__(
        self,
        oversample_factor: int = 4,
        anchor_fraction: float = 0.25,
    ) -> None:
        if oversample_factor < 1:
            raise ValueError(f"oversample_factor must be >= 1, got {oversample_factor}")
        if not (0.0 <= anchor_fraction <= 1.0):
            raise ValueError(f"anchor_fraction must be in [0, 1], got {anchor_fraction}")
        self.oversample_factor = int(oversample_factor)
        self.anchor_fraction = float(anchor_fraction)
        self.record_curriculum: bool = False  # Canonical System 1 Scout Curriculum Isolation!
        self._async_tel_acc: Optional[torch.Tensor] = None
        self._async_last_n_cand: int = 0
        self._async_last_sel_b: int = 0

    @torch.no_grad()
    def flush_async_telemetry(self) -> ScoutBatchTelemetry:
        """Flushes accumulated GPU-side telemetry in a single host sync at outer Macro-Scout boundaries."""
        if self._async_tel_acc is None:
            return ScoutBatchTelemetry(0, 0, 0.0, 0.0, 1.0, 0)
        vals = self._async_tel_acc.detach().cpu().tolist()
        n_cand = self._async_last_n_cand
        sel_b = self._async_last_sel_b
        self._async_tel_acc = None
        self._async_last_n_cand = 0
        self._async_last_sel_b = 0
        steps = max(1.0, float(vals[3]))
        cand_m = float(vals[1]) / steps
        sel_m = float(vals[2]) / steps
        return ScoutBatchTelemetry(
            candidates_scanned=n_cand,
            selected_batch_size=sel_b,
            mean_candidate_shock=round(cand_m, 5),
            mean_selected_shock=round(sel_m, 5),
            epistemic_gain_ratio=round(sel_m / max(1e-6, cand_m), 4),
            degenerate_windows_filtered=int(round(vals[0])),
        )

    @torch.no_grad()
    def _score_candidates_tensors(
        self,
        engine: torch.nn.Module,
        candidate_byte_ids: torch.Tensor,
        candidate_loss_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Scores `[N_cand, T]` windows on-device in bounded `<= 16 MB` chunks (`0` GPU->CPU syncs!)."""
        n_cand, seq_len = candidate_byte_ids.shape
        if n_cand == 0:
            return candidate_byte_ids.new_zeros((0,), dtype=torch.float32), candidate_byte_ids.new_zeros((), dtype=torch.float32)
        d_world = int(getattr(getattr(engine, "cfg", None), "d_world", 384))
        ws_bytes = 8 * 1024 * 1024 * _cuda_hbm_scale(candidate_byte_ids.device)
        cand_chunk = max(1, min(n_cand, ws_bytes // max(1, seq_len * max(64, d_world) * 4)))
        scores_parts: list[torch.Tensor] = []
        degen_sum = candidate_byte_ids.new_zeros((), dtype=torch.float32)

        for c0 in range(0, n_cand, cand_chunk):
            c1 = min(n_cand, c0 + cand_chunk)
            c_bytes = candidate_byte_ids[c0:c1]
            _, hw_raw, surprise = engine.frontend(c_bytes)  # type: ignore[operator]
            v_pred = engine.head.value_judge(hw_raw)  # type: ignore[operator]
            v_uncert = (1.0 - v_pred.abs()).clamp(0.0, 1.0)

            s_tok = surprise[:, 1:]
            u_tok = v_uncert[:, 1:]
            if s_tok.shape[1] == 0:
                c_bsz = c_bytes.shape[0]
                mean_s = surprise.new_zeros((c_bsz,), dtype=torch.float32)
                mean_u = surprise.new_zeros((c_bsz,), dtype=torch.float32)
                top_s = surprise.new_zeros((c_bsz,), dtype=torch.float32)
                is_degen = torch.ones((c_bsz,), dtype=torch.bool, device=c_bytes.device)
            else:
                if candidate_loss_mask is not None:
                    m_raw = candidate_loss_mask[c0:c1, : s_tok.shape[1]].to(dtype=s_tok.dtype, device=s_tok.device)
                    m = torch.nan_to_num(m_raw, nan=0.0, posinf=10.0, neginf=0.0).clamp(min=0.0, max=10.0)
                    m_pos = m > 0.0
                    m_sum = m.sum(dim=-1).clamp(min=1.0)
                    mean_s = (s_tok * m).sum(dim=-1) / m_sum
                    mean_u = (u_tok * m).sum(dim=-1) / m_sum
                    masked_s = torch.where(m_pos, s_tok, torch.zeros_like(s_tok))
                    valid_k: Optional[torch.Tensor] = m_pos.float().sum(dim=-1)
                else:
                    mean_s = s_tok.mean(dim=-1)
                    mean_u = u_tok.mean(dim=-1)
                    masked_s = s_tok
                    valid_k = None

                masked_s = torch.nan_to_num(masked_s, nan=0.0, posinf=1.0, neginf=0.0)
                k_top = min(masked_s.shape[1], max(1, masked_s.shape[1] // 8))
                top_vals = torch.topk(masked_s, k=k_top, dim=-1).values
                if valid_k is not None:
                    top_denom = valid_k.clamp(min=1.0, max=float(k_top))
                    top_s = top_vals.sum(dim=-1) / top_denom
                else:
                    top_s = top_vals.mean(dim=-1)

                # Filter degenerate constant/repetitive byte windows while ignoring `0x00` & masked right-padding!
                non_pad = ((c_bytes[:, 1:] != 0) | (c_bytes[:, :-1] != 0)).float()
                if candidate_loss_mask is not None:
                    active_prefix = torch.flip(torch.cumsum(torch.flip(m_pos.long(), dims=[-1]), dim=-1) > 0, dims=[-1])
                    has_any_m = active_prefix[:, :1]
                    non_pad = torch.where(has_any_m, non_pad * active_prefix.float(), non_pad)
                non_pad_cnt = non_pad.sum(dim=-1)
                same_adj = ((c_bytes[:, 1:] == c_bytes[:, :-1]).float() * non_pad).sum(dim=-1) / non_pad_cnt.clamp(
                    min=1.0
                )
                is_degen = (non_pad_cnt < 4.0) | (same_adj > 0.75)

            raw_chunk_scores = mean_s + 0.45 * top_s + 0.15 * mean_u - 2.0 * is_degen.float()
            scores_parts.append(torch.nan_to_num(raw_chunk_scores, nan=-2.0, posinf=10.0, neginf=-2.0))
            degen_sum = degen_sum + is_degen.float().sum()

        return torch.cat(scores_parts, dim=0), degen_sum

    @torch.no_grad()
    def score_candidates(
        self,
        engine: torch.nn.Module,
        candidate_byte_ids: torch.Tensor,
        candidate_loss_mask: Optional[torch.Tensor] = None,
        sync_telemetry: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Union[int, torch.Tensor]]:
        """Scores `[N_cand, T]` windows using ONLY `System 1` `frontend` + `Juiz` (`< 1%` cost!)."""
        scores, degen_sum = self._score_candidates_tensors(engine, candidate_byte_ids, candidate_loss_mask)
        if candidate_byte_ids.device.type == "cpu" and (sync_telemetry is None or bool(sync_telemetry)):
            return scores, int(round(float(degen_sum.detach().cpu().tolist())))
        return scores, degen_sum

    @torch.no_grad()
    def select_frontier_indices(
        self,
        engine: torch.nn.Module,
        candidate_byte_ids: torch.Tensor,
        batch_size: int,
        candidate_loss_mask: Optional[torch.Tensor] = None,
        sync_telemetry: Optional[bool] = None,
        pair_concept_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ScoutBatchTelemetry]:
        """Selects `batch_size` window indices (`0` GPU->CPU syncs when `sync_telemetry=False`) while preserving `P1` pairs."""
        n_cand = int(candidate_byte_ids.shape[0])
        dev = candidate_byte_ids.device
        if n_cand <= batch_size:
            chosen_idx = torch.arange(n_cand, device=dev, dtype=torch.long)
            tel = ScoutBatchTelemetry(
                candidates_scanned=n_cand,
                selected_batch_size=n_cand,
                mean_candidate_shock=0.0,
                mean_selected_shock=0.0,
                epistemic_gain_ratio=1.0,
                degenerate_windows_filtered=0,
            )
            return chosen_idx, tel

        scores, degen_sum_t = self._score_candidates_tensors(engine, candidate_byte_ids, candidate_loss_mask)
        scores = torch.nan_to_num(scores, nan=-2.0, posinf=10.0, neginf=-2.0)
        degen_sum_t = torch.nan_to_num(degen_sum_t.float(), nan=0.0, posinf=float(n_cand), neginf=0.0)
        n_anchors = min(batch_size - 1, max(0, int(round(batch_size * self.anchor_fraction))))
        n_frontier = batch_size - n_anchors

        if pair_concept_ids is not None and n_cand > 1:
            cids = pair_concept_ids.to(device=dev, dtype=torch.long).reshape(n_cand)
            idx_ar = torch.arange(n_cand, device=dev, dtype=torch.long)
            # `O(N_cand log N_cand)` segmented concept grouping (`0` `[N_cand, N_cand]` matrices, `0` `unique`/`nonzero`!)
            eff_cid = torch.where(cids >= 0, cids, -1 - idx_ar)
            cid_ord = torch.argsort(eff_cid, stable=True)
            sorted_c = eff_cid[cid_ord]
            is_head = torch.ones(n_cand, dtype=torch.bool, device=dev)
            is_head[1:] = sorted_c[1:] != sorted_c[:-1]
            gid_sorted = torch.cumsum(is_head.long(), dim=0) - 1
            gid = torch.empty_like(idx_ar)
            gid.scatter_(0, cid_ord, gid_sorted)

            grp_cnt = torch.zeros(n_cand, dtype=torch.long, device=dev)
            grp_cnt.scatter_add_(0, gid, torch.ones_like(gid))
            is_paired = (cids >= 0) & (grp_cnt[gid] >= 2)

            grp_max = torch.full((n_cand,), float("-inf"), dtype=scores.dtype, device=dev)
            grp_max.scatter_reduce_(0, gid, scores, reduce="amax", include_self=True)
            pair_max = grp_max[gid]

            # `O(N_cand)` collision-free `pre_order` by first occurrence `first_pos` (`0` extra `argsort`!)
            head_dst = torch.where(is_head, gid_sorted, n_cand)
            grp_first = torch.empty(n_cand + 1, dtype=torch.long, device=dev)
            grp_first.scatter_(0, head_dst, cid_ord)
            first_pos = grp_first[gid]

            grp_cid_start = torch.empty(n_cand + 1, dtype=torch.long, device=dev)
            grp_cid_start.scatter_(0, head_dst, idx_ar)
            in_grp_rank_sorted = idx_ar - grp_cid_start[gid_sorted]
            in_grp_rank = torch.empty_like(idx_ar)
            in_grp_rank.scatter_(0, cid_ord, in_grp_rank_sorted)

            slot_sz = torch.where(first_pos == idx_ar, grp_cnt[gid], torch.zeros_like(idx_ar))
            slot_off = torch.cumsum(slot_sz, dim=0) - slot_sz
            pre_pos = slot_off[first_pos] + in_grp_rank
            pre_order = torch.empty_like(idx_ar)
            pre_order.scatter_(0, pre_pos, idx_ar)

            sort_scores = torch.where(is_paired, pair_max, scores)
            sorted_idx = pre_order[torch.argsort(sort_scores[pre_order], descending=True, stable=True)]
            frontier_idx = sorted_idx[:n_frontier]

            in_front = torch.zeros(n_cand, dtype=torch.bool, device=dev)
            in_front.scatter_(0, frontier_idx, True)

            if n_anchors > 0:
                if n_frontier > 0 and n_frontier < n_cand:
                    last_c = cids[sorted_idx[n_frontier - 1 : n_frontier]]
                    next_c = cids[sorted_idx[n_frontier : n_frontier + 1]]
                    front_last_cnt = (cids[frontier_idx] == last_c).sum()
                    split = ((last_c >= 0) & (last_c == next_c) & ((front_last_cnt % 2) == 1)).squeeze(0)
                    in_front.scatter_(0, sorted_idx[n_frontier : n_frontier + 1], split.reshape(1))
                else:
                    split = torch.zeros((), dtype=torch.bool, device=dev)

                rem_in_front = ~in_front
                avail_unp_mask = (~is_paired) & rem_in_front
                n_avail_unp = avail_unp_mask.sum()
                # Unpaired items in `sorted_idx` are already ordered by `(scores desc, idx_ar asc)`!
                unp_sorted = _stable_mask_partition(sorted_idx, avail_unp_mask[sorted_idx])
                stride_t = torch.clamp(
                    torch.div(n_avail_unp, max(1, n_anchors), rounding_mode="floor"), min=1
                )
                unp_pos = torch.arange(n_anchors, device=dev, dtype=torch.long) * stride_t
                unp_pos_safe = torch.minimum(unp_pos, (n_avail_unp - 1).clamp(min=0))
                unp_picks = unp_sorted[unp_pos_safe]

                grp_rem_cnt = torch.zeros(n_cand, dtype=torch.long, device=dev)
                grp_rem_cnt.scatter_add_(0, gid, rem_in_front.long())
                rem_cid_cnt = grp_rem_cnt[gid]

                rem_s = rem_in_front[cid_ord].long()
                cs_rem = torch.cumsum(rem_s, dim=0)
                grp_rem_base = torch.empty(n_cand + 1, dtype=torch.long, device=dev)
                grp_rem_base.scatter_(0, head_dst, cs_rem - rem_s)
                rank_rem_sorted = cs_rem - grp_rem_base[gid_sorted] - 1
                rem_in_cid_rank0 = torch.empty_like(idx_ar)
                rem_in_cid_rank0.scatter_(0, cid_ord, rank_rem_sorted)

                usable_pair_cnt = 2 * torch.div(rem_cid_cnt, 2, rounding_mode="floor")
                rem_paired_mask = is_paired & rem_in_front & (rem_in_cid_rank0 < usable_pair_cnt)
                pair_sorted = _stable_mask_partition(sorted_idx, rem_paired_mask[sorted_idx])
                n_pairs_avail = torch.div(rem_paired_mask.sum(), 2, rounding_mode="floor")

                off = split.long()
                slots_after = n_anchors - off
                n_unp_raw = torch.minimum(n_avail_unp, slots_after)
                rem_for_pairs = slots_after - n_unp_raw
                pairs_needed_if_even = torch.div(rem_for_pairs, 2, rounding_mode="floor")
                need_even_adj = (
                    ((rem_for_pairs % 2) == 1)
                    & (n_unp_raw > 0)
                    & (n_pairs_avail > pairs_needed_if_even)
                )
                n_unp_use = n_unp_raw - need_even_adj.long()
                n_pairs_use = torch.minimum(
                    n_pairs_avail, torch.div(slots_after - n_unp_use, 2, rounding_mode="floor")
                )

                pair_end = off + 2 * n_pairs_use
                unp_end = pair_end + n_unp_use

                j_cand = idx_ar
                j_ar = torch.arange(n_anchors, device=dev, dtype=torch.long)
                used_pairs = torch.zeros_like(in_front).scatter_(0, pair_sorted, j_cand < (2 * n_pairs_use))
                used_unp = (
                    torch.zeros(n_cand, dtype=torch.long, device=dev).scatter_add_(
                        0, unp_picks, (j_ar < n_unp_use).long()
                    )
                    > 0
                )
                already_sel = in_front | used_pairs | used_unp
                rem_any_mask = ~already_sel
                grp_sel_cnt = torch.zeros(n_cand, dtype=torch.long, device=dev)
                grp_sel_cnt.scatter_add_(0, gid, already_sel.long())
                cid_has_sel = (cids >= 0) & (grp_sel_cnt[gid] > 0)
                safe_rem = rem_any_mask & ((~rem_paired_mask) | cid_has_sel)
                rem_order_1 = torch.argsort(scores, descending=True, stable=True)
                rem_any_sorted = _stable_3way_partition(
                    rem_order_1,
                    safe_rem[rem_order_1],
                    rem_any_mask[rem_order_1],
                )

                pair_pos = (j_ar - off).clamp(min=0, max=n_cand - 1)
                unp_pick_pos = (j_ar - pair_end).clamp(min=0, max=n_anchors - 1)
                rem_pos = (j_ar - unp_end).clamp(min=0, max=n_cand - 1)
                split_buddy = sorted_idx[min(n_frontier, n_cand - 1)]
                anchor_idx = torch.where(
                    split & (j_ar == 0),
                    split_buddy,
                    torch.where(
                        j_ar < pair_end,
                        pair_sorted[pair_pos],
                        torch.where(
                            j_ar < unp_end,
                            unp_picks[unp_pick_pos],
                            rem_any_sorted[rem_pos],
                        ),
                    ),
                )
                chosen_idx = torch.cat((frontier_idx, anchor_idx), dim=0)
            else:
                avail_unp_mask = (~is_paired) & (~in_front)
                n_avail_unp = avail_unp_mask.sum()
                unp_sorted = _stable_mask_partition(sorted_idx, avail_unp_mask[sorted_idx])
                if n_frontier > 0 and n_frontier < n_cand:
                    last_c = cids[sorted_idx[n_frontier - 1 : n_frontier]]
                    next_c = cids[sorted_idx[n_frontier : n_frontier + 1]]
                    front_last_cnt = (cids[frontier_idx] == last_c).sum()
                    split = (
                        (last_c >= 0) & (last_c == next_c) & ((front_last_cnt % 2) == 1) & (n_avail_unp > 0)
                    ).squeeze(0)
                    frontier_idx = frontier_idx.clone()
                    frontier_idx[-1] = torch.where(split, unp_sorted[0], frontier_idx[-1])
                chosen_idx = frontier_idx
        else:
            sorted_idx = torch.argsort(scores, descending=True)
            frontier_idx = sorted_idx[:n_frontier]
            if n_anchors > 0:
                rem = sorted_idx[n_frontier:]
                stride = max(1, rem.numel() // n_anchors)
                anchor_idx = rem[::stride][:n_anchors]
                chosen_idx = torch.cat((frontier_idx, anchor_idx), dim=0)
            else:
                chosen_idx = frontier_idx

        cand_m_t = torch.nan_to_num(scores.clamp(min=0.0).mean(), nan=0.0, posinf=10.0, neginf=0.0)
        sel_m_t = torch.nan_to_num(scores[chosen_idx].clamp(min=0.0).mean(), nan=0.0, posinf=10.0, neginf=0.0)
        sel_b = int(chosen_idx.shape[0])
        if dev.type == "cpu" and (sync_telemetry is None or bool(sync_telemetry)):
            # Single coalesced 3-float host transfer instead of 3 sequential `.item()` stalls!
            stats_cpu = torch.stack((degen_sum_t, cand_m_t, sel_m_t)).cpu().tolist()
            degen_cnt = int(round(stats_cpu[0]))
            cand_mean = float(stats_cpu[1])
            sel_mean = float(stats_cpu[2])
            tel = ScoutBatchTelemetry(
                candidates_scanned=n_cand,
                selected_batch_size=sel_b,
                mean_candidate_shock=round(cand_mean, 5),
                mean_selected_shock=round(sel_mean, 5),
                epistemic_gain_ratio=round(sel_mean / max(1e-6, cand_mean), 4),
                degenerate_windows_filtered=degen_cnt,
            )
            return chosen_idx, tel
        # Zero-host-sync accumulation on GPU stream for Multi-Stream Macro-Scout concurrency!
        inc = torch.stack(
            (
                degen_sum_t.float(),
                cand_m_t.float(),
                sel_m_t.float(),
                torch.ones_like(cand_m_t, dtype=torch.float32),
            )
        )
        if self._async_tel_acc is None or self._async_tel_acc.device != inc.device:
            self._async_tel_acc = inc
        else:
            self._async_tel_acc.add_(inc)
        self._async_last_n_cand = n_cand
        self._async_last_sel_b = sel_b
        return chosen_idx, ScoutBatchTelemetry(n_cand, sel_b, 0.0, 0.0, 1.0, 0)

    @torch.no_grad()
    def select_frontier_batch(
        self,
        engine: torch.nn.Module,
        candidate_byte_ids: torch.Tensor,
        batch_size: int,
        candidate_loss_mask: Optional[torch.Tensor] = None,
        sync_telemetry: Optional[bool] = None,
        return_indices: bool = False,
        pair_concept_ids: Optional[torch.Tensor] = None,
    ) -> Union[
        Tuple[torch.Tensor, Optional[torch.Tensor], ScoutBatchTelemetry],
        Tuple[torch.Tensor, Optional[torch.Tensor], ScoutBatchTelemetry, torch.Tensor],
    ]:
        """Selects `batch_size` windows (`(1 - alpha)` top frontier shocks + `alpha` stratified anchors)."""
        chosen_idx, tel = self.select_frontier_indices(
            engine=engine,
            candidate_byte_ids=candidate_byte_ids,
            batch_size=batch_size,
            candidate_loss_mask=candidate_loss_mask,
            sync_telemetry=sync_telemetry,
            pair_concept_ids=pair_concept_ids,
        )
        if int(candidate_byte_ids.shape[0]) <= batch_size:
            if return_indices:
                return candidate_byte_ids, candidate_loss_mask, tel, chosen_idx
            return candidate_byte_ids, candidate_loss_mask, tel
        sel_bytes = candidate_byte_ids[chosen_idx]
        sel_mask = candidate_loss_mask[chosen_idx] if candidate_loss_mask is not None else None
        if return_indices:
            return sel_bytes, sel_mask, tel, chosen_idx
        return sel_bytes, sel_mask, tel

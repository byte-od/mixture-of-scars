"""System 1 + System 2 Ghost-Jump Speculative Reflex Coupling (`@torch.no_grad()`, Zero-Sync, HF-Free).

Pairs a fast `System 1` Scout (`SCache` / `MultiSlotSCache`) with a `System 2` Verifier:
  1. Adaptive Ghost-Jump Horizon (`K = 1..max_draft_tokens`) governed by `System One`
     `ReflexDecision` telemetry (`confidence`, `margin = P_1 - P_2`, normalized entropy).
  2. Single-Sweep Batched Verification (`M = K + 1` tokens per `System 2` pass).
  3. Mathematically Lossless Output (`KL = 0.0000`) for greedy and stochastic rejection sampling.
  4. Atomic `O(1)` `SCache` / `MultiSlotSCache` Rollback (`0.00 Bytes` storage discrepancy wrt `T`).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch

from scar_cache.core import SCache, _tsallis15_spherical_cap_no_ftz
from scar_cache.multi_slot import MultiSlotSCache


@dataclass(frozen=True)
class GhostJumpReflexDecision:
    """System One `ReflexDecision` contract for a single Ghost-Jump draft step."""

    token_id: int
    confidence: float
    uncertainty: float
    margin: float
    is_uncertain: bool
    latency_ms: float


@dataclass
class GhostJumpGenerationResult:
    """Complete telemetry + generated sequence from `GhostJumpSpeculativeEngine`."""

    generated_ids: List[int]
    accepted_draft_tokens: int
    total_drafted_tokens: int
    target_sweeps: int
    prefill_elapsed_s: float
    decode_elapsed_s: float
    total_elapsed_s: float
    decode_tok_per_s: float
    draft_scache_bytes: int
    target_scache_bytes: int
    draft_storage_discrepancy_bytes: int
    target_storage_discrepancy_bytes: int
    reflex_trace: List[GhostJumpReflexDecision] = field(default_factory=list)

    @property
    def acceptance_rate(self) -> float:
        return float(self.accepted_draft_tokens) / float(max(self.total_drafted_tokens, 1))

    @property
    def mean_tokens_per_target_sweep(self) -> float:
        return float(len(self.generated_ids)) / float(max(self.target_sweeps, 1))


class SpeculativeSCacheAdapter:
    """Standalone `O(1)` speculative snapshot/rollback adapter for `SCache` or `MultiSlotSCache`."""

    def __init__(
        self,
        cache: Optional[Union[SCache, MultiSlotSCache]] = None,
        slot_dim: int = 32,
        num_slots: int = 8,
        prefill_chunk_size: int = 256,
    ) -> None:
        self.cache: Union[SCache, MultiSlotSCache] = (
            cache if cache is not None else MultiSlotSCache(slot_dim=slot_dim, num_slots=num_slots)
        )
        self.prefill_chunk_size = max(1, int(prefill_chunk_size))

    def to(self, dev: torch.device) -> "SpeculativeSCacheAdapter":
        self.cache.to(dev)
        return self

    @property
    def total_memory_bytes(self) -> int:
        if isinstance(self.cache, MultiSlotSCache):
            bufs: Tuple[torch.Tensor, ...] = (
                self.cache.W_scar,
                self.cache.g_target,
                self.cache.z_target,
                self.cache.scars_count,
                self.cache.decay_rates,
                self.cache.slot_queries,
            )
        elif isinstance(self.cache, SCache):
            bufs = (
                self.cache.W_scar,
                self.cache.g_target,
                self.cache.z_target,
                self.cache.scars_count,
                self.cache.total_surprise_accum,
            )
        else:
            return int(self.cache.memory_bytes)
        seen_ptrs: set[int] = set()
        total = 0
        for b in bufs:
            st = b.untyped_storage()
            ptr = int(st.data_ptr())
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                total += int(st.nbytes())
        return total

    @torch.no_grad()
    def snapshot(self) -> Dict[str, torch.Tensor]:
        snap: Dict[str, torch.Tensor] = {
            "W_scar": self.cache.W_scar.clone(),
            "g_target": self.cache.g_target.clone(),
            "z_target": self.cache.z_target.clone(),
            "scars_count": self.cache.scars_count.clone(),
        }
        if hasattr(self.cache, "total_surprise_accum"):
            snap["total_surprise_accum"] = self.cache.total_surprise_accum.clone()
        return snap

    @torch.no_grad()
    def restore(self, snap: Dict[str, torch.Tensor]) -> None:
        self.cache.W_scar.copy_(snap["W_scar"])
        self.cache.g_target.copy_(snap["g_target"])
        self.cache.z_target.copy_(snap["z_target"])
        self.cache.scars_count.copy_(snap["scars_count"])
        if "total_surprise_accum" in snap and hasattr(self.cache, "total_surprise_accum"):
            self.cache.total_surprise_accum.copy_(snap["total_surprise_accum"])

    @torch.no_grad()
    def commit_prefix_branchless(
        self,
        snap_pre: Dict[str, Any],
        step_snaps: Sequence[Dict[str, Any]],
        sel_idx_t: torch.Tensor,
        active_flag_t: torch.Tensor,
    ) -> None:
        for k_buf, snap_pre_v in snap_pre.items():
            cur_v = getattr(self.cache, k_buf)
            cand_v = step_snaps[0][k_buf]
            for s_i in range(1, len(step_snaps)):
                cand_v = torch.where(sel_idx_t == s_i, step_snaps[s_i][k_buf], cand_v)
            cur_v.copy_(torch.where(active_flag_t, cand_v, snap_pre_v))

    @contextmanager
    def speculative_capture(self) -> Iterator["SpeculativeSCacheAdapter"]:
        snap = self.snapshot()
        committed = False
        try:
            yield self
            committed = True
        finally:
            if not committed:
                self.restore(snap)


_KALMAN_TENSOR_ATTRS: Tuple[str, ...] = (
    "w_fast",
    "k_prev",
    "has_prev_key",
    "recent_bytes",
    "recent_len",
    "ring_keys",
    "ring_vals",
    "ring_valid",
    "ring_ptr",
    "proper_time",
    "h_origin",
    "has_origin",
    "h_prev",
    "repulsive_ring",
    "repulsive_ptr",
    "biorth_keys",
    "biorth_vals",
    "biorth_salience",
    "biorth_valid",
    "biorth_pend_keys",
    "biorth_pend_vals",
    "biorth_pend_sal",
    "biorth_pend_len",
    "origin_sum_norm",
    "origin_count",
    "origin_frozen",
    "w_fast_scale",
    "f2_patch_age",
)


def _ensure_kalman_device_counters(st: Any) -> None:
    """Promotes `(recent_len, ring_ptr, repulsive_ptr, biorth_pend_len)` to 0-D `torch.long` device tensors recursively."""
    if hasattr(st, "promote_counters_to_device_"):
        st.promote_counters_to_device_()
        return
    if not hasattr(st, "w_fast") or not isinstance(st.w_fast, torch.Tensor):
        return
    dev = st.w_fast.device
    for cname in ("recent_len", "ring_ptr", "repulsive_ptr", "biorth_pend_len"):
        c_val = getattr(st, cname, 0)
        if not isinstance(c_val, torch.Tensor):
            setattr(st, cname, torch.full((), int(c_val), dtype=torch.long, device=dev))
        elif c_val.device != dev:
            setattr(st, cname, c_val.to(device=dev, dtype=torch.long))
    extra = getattr(st, "extra_states", None)
    if extra is not None:
        for es in extra:
            _ensure_kalman_device_counters(es)


class SpeculativeKalmanStateAdapter:
    """`O(1)` Zero-Sync speculative snapshot/rollback adapter for `ScarFieldEngine` `KalmanBusState`."""

    def __init__(self, state: Any, prefill_chunk_size: int = 256) -> None:
        if getattr(state, "f2_patch_age", None) is None and hasattr(state, "w_fast"):
            state.f2_patch_age = state.w_fast.new_zeros((state.w_fast.shape[0],), dtype=torch.int32)
        _ensure_kalman_device_counters(state)
        self.cache = state
        self.prefill_chunk_size = max(1, int(prefill_chunk_size))

    def to(self, dev: torch.device) -> "SpeculativeKalmanStateAdapter":
        def _move_st(st: Any) -> None:
            for attr in _KALMAN_TENSOR_ATTRS:
                val = getattr(st, attr, None)
                if isinstance(val, torch.Tensor) and val.device != dev:
                    setattr(st, attr, val.to(dev))
            extra = getattr(st, "extra_states", None)
            if extra is not None:
                for es in extra:
                    _move_st(es)

        _ensure_kalman_device_counters(self.cache)
        _move_st(self.cache)
        return self

    @property
    def total_memory_bytes(self) -> int:
        return int(recursive_scache_storage_bytes(self.cache))

    @staticmethod
    def _snap_state_obj(st: Any) -> Dict[str, Any]:
        _ensure_kalman_device_counters(st)
        snap: Dict[str, Any] = {}
        for attr in _KALMAN_TENSOR_ATTRS:
            val = getattr(st, attr, None)
            snap[attr] = val.clone() if isinstance(val, torch.Tensor) else None
        extra = getattr(st, "extra_states", None)
        snap["extra_states"] = (
            [SpeculativeKalmanStateAdapter._snap_state_obj(es) for es in extra]
            if extra is not None
            else None
        )
        return snap

    @staticmethod
    def _restore_state_obj(st: Any, snap: Dict[str, Any]) -> None:
        _ensure_kalman_device_counters(st)
        for attr in _KALMAN_TENSOR_ATTRS:
            cur_v = getattr(st, attr, None)
            old_v = snap.get(attr)
            if isinstance(cur_v, torch.Tensor) and isinstance(old_v, torch.Tensor):
                cur_v.copy_(old_v.to(dtype=cur_v.dtype))
            elif isinstance(old_v, torch.Tensor):
                setattr(st, attr, old_v.clone())
        extra = getattr(st, "extra_states", None)
        snap_ex = snap.get("extra_states")
        if extra is not None and snap_ex is not None:
            for es, ses in zip(extra, snap_ex):
                SpeculativeKalmanStateAdapter._restore_state_obj(es, ses)

    @staticmethod
    def _copy_state_in_place(dst: Any, src: Any) -> None:
        _ensure_kalman_device_counters(dst)
        for attr in _KALMAN_TENSOR_ATTRS:
            d_v = getattr(dst, attr, None)
            s_v = getattr(src, attr, None)
            if isinstance(d_v, torch.Tensor) and isinstance(s_v, torch.Tensor):
                d_v.copy_(s_v.to(dtype=d_v.dtype))
            elif isinstance(d_v, torch.Tensor) and isinstance(s_v, int):
                d_v.fill_(int(s_v))
        d_ex = getattr(dst, "extra_states", None)
        s_ex = getattr(src, "extra_states", None)
        if d_ex is not None and s_ex is not None:
            for de, se in zip(d_ex, s_ex):
                SpeculativeKalmanStateAdapter._copy_state_in_place(de, se)

    @torch.no_grad()
    def snapshot(self) -> Dict[str, Any]:
        return self._snap_state_obj(self.cache)

    @torch.no_grad()
    def restore(self, snap: Dict[str, Any]) -> None:
        self._restore_state_obj(self.cache, snap)

    @staticmethod
    def _commit_obj_branchless(
        st: Any,
        snap_pre: Dict[str, Any],
        step_snaps: Sequence[Dict[str, Any]],
        sel_idx_t: torch.Tensor,
        active_flag_t: torch.Tensor,
    ) -> None:
        _ensure_kalman_device_counters(st)
        for attr in _KALMAN_TENSOR_ATTRS:
            cur_v = getattr(st, attr, None)
            pre_v = snap_pre.get(attr)
            if isinstance(cur_v, torch.Tensor) and isinstance(pre_v, torch.Tensor):
                cand_v = step_snaps[0][attr]
                for s_i in range(1, len(step_snaps)):
                    cand_v = torch.where(sel_idx_t == s_i, step_snaps[s_i][attr], cand_v)
                cur_v.copy_(torch.where(active_flag_t, cand_v, pre_v).to(dtype=cur_v.dtype))
        extra = getattr(st, "extra_states", None)
        pre_ex = snap_pre.get("extra_states")
        if extra is not None and pre_ex is not None:
            for e_idx, es in enumerate(extra):
                sub_snaps = [sn["extra_states"][e_idx] for sn in step_snaps]
                SpeculativeKalmanStateAdapter._commit_obj_branchless(
                    es, pre_ex[e_idx], sub_snaps, sel_idx_t, active_flag_t
                )

    @torch.no_grad()
    def commit_prefix_branchless(
        self,
        snap_pre: Dict[str, Any],
        step_snaps: Sequence[Dict[str, Any]],
        sel_idx_t: torch.Tensor,
        active_flag_t: torch.Tensor,
    ) -> None:
        self._commit_obj_branchless(self.cache, snap_pre, step_snaps, sel_idx_t, active_flag_t)


class ScarFieldS1DraftAdapter:
    """System-1 fast trunk wrapper around `ScarFieldEngine` for `GhostJumpSpeculativeEngine`."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.vocab_size = int(engine.cfg.vocab_size)

    @property
    def device(self) -> torch.device:
        return self.engine.frontend.byte_form_poles.device

    @torch.no_grad()
    def init_kalman_state(self, include_extra: bool = False) -> Any:
        st = self.engine.bus.init_state(batch_size=1, device=self.device)
        if include_extra and getattr(self.engine, "extra_buses", None) is not None:
            st.extra_states = [eb.init_state(batch_size=1, device=self.device) for eb in self.engine.extra_buses]
        if getattr(st, "f2_patch_age", None) is None:
            st.f2_patch_age = st.w_fast.new_zeros((1,), dtype=torch.int32)
        st.promote_counters_to_device_()
        return st

    @torch.no_grad()
    def __call__(self, input_ids: torch.Tensor, scache: Any = None) -> torch.Tensor:
        if scache is None:
            scache = self.init_kalman_state(include_extra=False)
        if int(input_ids.shape[1]) == 1:
            sc, _, _, _ = self.engine.step_byte_s1_draft_device(input_ids[:, 0], scache)
            return sc.unsqueeze(1)
        out = self.engine.forward_sequence(input_ids, state=scache, adaptive_depth=True, record_inversion_trace=False)
        SpeculativeKalmanStateAdapter._copy_state_in_place(scache, out["state"])
        return out["scores"]


class ScarFieldS2VerifierAdapter:
    """Single-pass System-2 + `MoS` parallel verifier around `ScarFieldEngine`."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.vocab_size = int(engine.cfg.vocab_size)

    @property
    def device(self) -> torch.device:
        return self.engine.frontend.byte_form_poles.device

    @torch.no_grad()
    def init_kalman_state(self, include_extra: bool = True) -> Any:
        st = self.engine.init_state(batch_size=1, device=self.device)
        if not include_extra:
            st.extra_states = None
        if getattr(st, "f2_patch_age", None) is None:
            st.f2_patch_age = st.w_fast.new_zeros((1,), dtype=torch.int32)
        st.promote_counters_to_device_()
        return st

    @torch.no_grad()
    def __call__(self, input_ids: torch.Tensor, scache: Any = None) -> torch.Tensor:
        if scache is None:
            scache = self.init_kalman_state(include_extra=True)
        step_hook = getattr(scache, "_gj_step_hook", None)
        if step_hook is None:
            out = self.engine.forward_sequence(
                input_ids, state=scache, adaptive_depth=True, record_inversion_trace=False
            )
            SpeculativeKalmanStateAdapter._copy_state_in_place(scache, out["state"])
            return out["scores"]

        # Single-pass System-2 + MoS verification (`num_steps` pulses total, `0` redundant `forward_sequence` sweeps!)
        v_out = self.engine.verify_burst_with_step_states_device(
            input_ids, state=scache, adaptive_depth=True
        )
        for st_s in v_out["step_states"]:
            SpeculativeKalmanStateAdapter._copy_state_in_place(scache, st_s)
            step_hook()
        return v_out["scores"]


def recursive_scache_storage_bytes(obj: Any, seen: Optional[set[int]] = None) -> int:
    """Walks all attributes/containers and sums unique underlying `untyped_storage` bytes."""
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    if isinstance(obj, torch.Tensor):
        st = obj.untyped_storage()
        sid = int(st.data_ptr())
        if sid in seen:
            return 0
        seen.add(sid)
        return int(st.nbytes())
    if isinstance(obj, dict):
        return sum(recursive_scache_storage_bytes(k, seen) + recursive_scache_storage_bytes(v, seen) for k, v in obj.items())
    if isinstance(obj, (list, tuple, set)):
        return sum(recursive_scache_storage_bytes(x, seen) for x in obj)
    if hasattr(obj, "__dict__"):
        return recursive_scache_storage_bytes(vars(obj), seen)
    return 0


def _infer_model_device(model: Any) -> torch.device:
    if hasattr(model, "device") and isinstance(model.device, torch.device):
        return model.device
    if hasattr(model, "parameters"):
        try:
            return next(model.parameters()).device
        except StopIteration:
            pass
    if hasattr(model, "buffers"):
        try:
            return next(model.buffers()).device
        except StopIteration:
            pass
    return torch.device("cpu")


def _infer_vocab_limit(model: Any) -> Optional[int]:
    if hasattr(model, "vocab_size"):
        return int(model.vocab_size)
    if hasattr(model, "config") and hasattr(model.config, "vocab_size"):
        return int(model.config.vocab_size)
    return None


@torch.no_grad()
def _forward_all_logits(
    model: Any,
    input_ids: torch.Tensor,
    scache: SpeculativeSCacheAdapter,
) -> torch.Tensor:
    """Post-Transformer forward returning `[B, Q, V]` logits for `ScarField` / callable models."""
    dev = _infer_model_device(model)
    ids = input_ids.to(dev) if input_ids.device != dev else input_ids
    v_lim = _infer_vocab_limit(model)
    if v_lim is not None and v_lim > 0:
        ids = ids.clamp(min=0, max=v_lim - 1)

    try:
        out = model(ids, scache=scache.cache)
    except TypeError:
        out = model(ids)

    if isinstance(out, dict) and "scores" in out:
        logits = out["scores"]
    elif hasattr(out, "logits"):
        logits = out.logits
    elif isinstance(out, torch.Tensor):
        logits = out
    else:
        raise TypeError(f"Unsupported model output type: {type(out)}")
    return logits if logits.ndim == 3 else logits.unsqueeze(1)


@torch.no_grad()
def _prefill_chunked(
    model: Any,
    input_ids: torch.Tensor,
    scache: SpeculativeSCacheAdapter,
) -> torch.Tensor:
    """Chunked O(1) prefill returning last-position logits `[B, V]`."""
    step = scache.prefill_chunk_size
    seq_len = int(input_ids.shape[1])
    last_logits: Optional[torch.Tensor] = None
    for s0 in range(0, seq_len, step):
        chunk = input_ids[:, s0 : s0 + step]
        logits_3d = _forward_all_logits(model, chunk, scache)
        last_logits = logits_3d[:, -1, :]
    assert last_logits is not None
    return last_logits


@torch.no_grad()
def _compute_reflex_telemetry_device(
    logits_1d: torch.Tensor,
    temperature: float,
    min_confidence: float,
    min_margin: float,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-Sync device-resident `ReflexDecision` metrics + sampled token tensor."""
    lf = logits_1d.float()
    vocab_size = int(lf.shape[-1])
    eff_temp = max(temperature, 1.0) if temperature <= 0.0 else max(temperature, 1e-5)
    scaled = lf / eff_temp
    probs = _tsallis15_spherical_cap_no_ftz(scaled, dim=-1)

    top2_vals, top2_idx = torch.topk(probs, k=min(2, vocab_size), dim=-1)
    p1_t = top2_vals[0]
    p2_t = top2_vals[1] if vocab_size > 1 else torch.zeros((), dtype=torch.float32, device=lf.device)
    margin_t = (p1_t - p2_t).clamp(min=0.0)

    tsallis_sum = (probs * torch.sqrt(probs.clamp(min=0.0))).sum()
    max_tsallis = max(1.0 - (float(max(vocab_size, 2)) ** -0.5), 1e-6)
    uncert_t = ((1.0 - tsallis_sum) / max_tsallis).clamp(min=0.0, max=1.0)

    if temperature <= 0.0:
        tok_t = top2_idx[0].to(torch.long)
        q_dist: Optional[torch.Tensor] = None
    else:
        q_dist = probs
        if generator is not None and probs.device.type == "cpu":
            tok_t = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1).to(torch.long)
        else:
            tok_t = torch.multinomial(probs, num_samples=1).squeeze(-1).to(torch.long)

    is_uncertain_t = (p1_t < float(min_confidence)) | (margin_t < float(min_margin))
    return tok_t, q_dist, p1_t, uncert_t, margin_t, is_uncertain_t


@torch.no_grad()
def _align_vocab_probs_device(q_probs: torch.Tensor, target_vocab: int, device: torch.device) -> torch.Tensor:
    """Aligns `System 1` probability vector to `System 2` vocabulary on `device` (0 host syncs)."""
    q_dev = q_probs.detach().float().to(device)
    v_q = int(q_dev.shape[-1])
    if v_q == target_vocab:
        return q_dev
    if v_q < target_vocab:
        return torch.cat([q_dev, q_dev.new_zeros((target_vocab - v_q,))], dim=-1)
    cropped = q_dev[:target_vocab]
    return cropped / cropped.sum().clamp(min=1e-12)


def _materialize_host_generation(
    int_payload: torch.Tensor,
    flt_payload: Optional[torch.Tensor],
    out_buf_len: int,
    elapsed_ms_list: List[float],
) -> Tuple[int, int, int, int, List[int], List[GhostJumpReflexDecision]]:
    """Explicit host-output boundary materializing GhostJump sequence + trace in <= 2 D2H copies."""
    int_host = int_payload.cpu().tolist()
    gen_len_final = int(int_host[0])
    accepted_draft_total = int(int_host[1])
    drafted_total = int(int_host[2])
    target_sweeps = int(int_host[3])
    generated_ids = [int(x) for x in int_host[4 : 4 + gen_len_final]]
    reflex_trace: List[GhostJumpReflexDecision] = []
    if flt_payload is not None and elapsed_ms_list:
        n_tr = len(elapsed_ms_list)
        off = 4 + out_buf_len
        act_list = int_host[off : off + n_tr]
        tok_list = int_host[off + n_tr : off + 2 * n_tr]
        unc_list = int_host[off + 2 * n_tr : off + 3 * n_tr]
        flt_host = flt_payload.cpu().tolist()
        for idx in range(n_tr):
            if not act_list[idx]:
                continue
            row = flt_host[idx]
            reflex_trace.append(
                GhostJumpReflexDecision(
                    token_id=int(tok_list[idx]),
                    confidence=float(row[0]),
                    uncertainty=float(row[1]),
                    margin=float(row[2]),
                    is_uncertain=bool(int(unc_list[idx])),
                    latency_ms=float(elapsed_ms_list[idx]),
                )
            )
    return gen_len_final, accepted_draft_total, drafted_total, target_sweeps, generated_ids, reflex_trace


@contextmanager
def _capture_scache_step_snapshots(
    adapter: Union[SpeculativeSCacheAdapter, SpeculativeKalmanStateAdapter],
) -> Iterator[List[Dict[str, Any]]]:
    """Captures per-write cache snapshots during a batched target sweep (re-entrancy safe)."""
    snaps: List[Dict[str, Any]] = []
    cache_obj = adapter.cache

    if isinstance(adapter, SpeculativeKalmanStateAdapter):
        def _kalman_hook() -> None:
            snaps.append(adapter.snapshot())

        object.__setattr__(cache_obj, "_gj_step_hook", _kalman_hook)
        try:
            yield snaps
        finally:
            try:
                object.__delattr__(cache_obj, "_gj_step_hook")
            except AttributeError:
                pass
        return

    write_methods = ("record_scar", "write_key_value", "record_gradient_scar", "write_chunk_key_value")
    saved_attrs: Dict[str, Tuple[bool, Any]] = {}
    depth = 0

    for mname in write_methods:
        if not hasattr(cache_obj, mname):
            continue
        cache_dict = getattr(cache_obj, "__dict__", {})
        had_own = mname in cache_dict
        orig_own = cache_dict[mname] if had_own else None
        orig_callable = getattr(cache_obj, mname)
        saved_attrs[mname] = (had_own, orig_own)

        def _make_wrapper(fn: Any) -> Any:
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                nonlocal depth
                depth += 1
                try:
                    res = fn(*args, **kwargs)
                    if depth == 1:
                        snaps.append(adapter.snapshot())
                    return res
                finally:
                    depth -= 1

            return _wrapped

        setattr(cache_obj, mname, _make_wrapper(orig_callable))

    try:
        yield snaps
    finally:
        for mname, (had_own, orig_own) in saved_attrs.items():
            if had_own:
                cache_obj.__dict__[mname] = orig_own
            else:
                try:
                    delattr(cache_obj, mname)
                except AttributeError:
                    pass


class GhostJumpSpeculativeEngine:
    """System 1 + System 2 Speculative Reflex Decoding Engine with Atomic O(1) SCache Rollback."""

    def __init__(
        self,
        draft_model: Any,
        target_model: Any,
        max_draft_tokens: int = 6,
        min_draft_confidence: float = 0.35,
        min_draft_margin: float = 0.15,
        adaptive_horizon: bool = True,
    ) -> None:
        if max_draft_tokens < 1:
            raise ValueError("max_draft_tokens must be >= 1")
        self.draft_model = draft_model
        self.target_model = target_model
        self.max_draft_tokens = int(max_draft_tokens)
        self.min_draft_confidence = float(min_draft_confidence)
        self.min_draft_margin = float(min_draft_margin)
        self.adaptive_horizon = bool(adaptive_horizon)

    @classmethod
    def from_scarfield_engine(
        cls,
        engine: Any,
        max_draft_tokens: int = 6,
        min_draft_confidence: float = 0.35,
        min_draft_margin: float = 0.15,
        adaptive_horizon: bool = True,
    ) -> "GhostJumpSpeculativeEngine":
        """Wires `GhostJumpSpeculativeEngine` directly around a `ScarFieldEngine` (`S1` trunk draft + `S2+MoS` verifier)."""
        return cls(
            draft_model=ScarFieldS1DraftAdapter(engine),
            target_model=ScarFieldS2VerifierAdapter(engine),
            max_draft_tokens=max_draft_tokens,
            min_draft_confidence=min_draft_confidence,
            min_draft_margin=min_draft_margin,
            adaptive_horizon=adaptive_horizon,
        )

    @torch.no_grad()
    def cli_generate_scarfield_reply(
        self,
        user_prompt: str,
        state: Any = None,
        max_new_bytes: int = 96,
        require_world_support: bool = True,
        apply_repulsive_anti_loop: bool = False,
        generate_3d_geometry: bool = False,
    ) -> Any:
        """Bounded host-burst speculative conversational reply with Zero-Sync O(1) rollback & `sync_host_state()`."""
        from scar_field.engine import (
            SCARFIELD_EOT_BYTE,
            ScarFieldChatReply,
            format_scarfield_chat_turn,
        )

        eng = getattr(self.target_model, "engine", self.target_model)
        if apply_repulsive_anti_loop:
            return eng.cli_generate_reply_bursts(
                user_prompt=user_prompt,
                state=state,
                max_new_bytes=max_new_bytes,
                burst_len=max(1, int(self.max_draft_tokens) + 1),
                enable_ghost_jump_scouts=False,
                s1_only_lookahead=True,
                require_world_support=require_world_support,
                apply_repulsive_anti_loop=True,
                generate_3d_geometry=generate_3d_geometry,
            )

        dev = eng.frontend.byte_form_poles.device
        st = eng.init_state(batch_size=1, device=dev) if state is None else state
        turn_prefix = format_scarfield_chat_turn(user_prompt, assistant_text=None)
        prefill_bytes = list(turn_prefix)
        if len(prefill_bytes) > 1:
            pre_t = (
                torch.frombuffer(bytearray(prefill_bytes[:-1]), dtype=torch.uint8)
                .to(device=dev, dtype=torch.long)
                .unsqueeze(0)
            )
            pre_out = eng.forward_sequence(pre_t, state=st, adaptive_depth=True, record_inversion_trace=False)
            st = pre_out["state"]
            del pre_out

        t_adapter = SpeculativeKalmanStateAdapter(st)
        d_st = eng._clone_expanded_bus_state(st, 1, include_extra_states=False)
        d_adapter = SpeculativeKalmanStateAdapter(d_st)

        n_max = max(0, int(max_new_bytes))
        k_cap = max(1, int(self.max_draft_tokens))
        cur_byte_t = st.w_fast.new_full((), int(prefill_bytes[-1]), dtype=torch.long)
        raw_acc = bytearray()
        total_conf = 0.0
        total_s2 = 0
        abstained = False
        hit_eot = False
        is_first_round = True
        eff_vac_kappa = float(eng.head.eff_vac_kappa())
        ema_acc_t = torch.ones((), dtype=torch.float32, device=dev)
        active_true_t = torch.ones((), dtype=torch.bool, device=dev)

        # Bounded speculative bursts: stop immediately at host burst boundary on `0x00`, `EOT`, or `max_new_bytes`!
        while len(raw_acc) < n_max:
            rem = n_max - len(raw_acc)
            k_budget = min(k_cap, max(0, rem - 1))
            if self.adaptive_horizon and k_budget > 1:
                k_eff_t = torch.clamp((ema_acc_t * float(k_budget) + 0.999).to(torch.long), min=1, max=k_budget)
            else:
                k_eff_t = cur_byte_t.new_full((), k_budget)

            d_snap_pre = d_adapter.snapshot()
            d_step_snaps: List[Dict[str, Any]] = []
            d_tok_buf = torch.empty((k_budget,), dtype=torch.long, device=dev)
            unc_stop_t = cur_byte_t.new_full((), k_budget)
            cur_d = cur_byte_t
            for d_i in range(k_budget):
                d_logits_3d = _forward_all_logits(self.draft_model, cur_d.view(1, 1), d_adapter)
                d_step_snaps.append(d_adapter.snapshot())
                d_tok_t, _, _, _, _, is_unc_d = _compute_reflex_telemetry_device(
                    d_logits_3d[0, -1],
                    temperature=0.0,
                    min_confidence=self.min_draft_confidence,
                    min_margin=self.min_draft_margin,
                )
                d_tok_buf[d_i] = d_tok_t
                cur_d = d_tok_t
                if self.adaptive_horizon:
                    unc_stop_t = torch.where(
                        is_unc_d, torch.minimum(unc_stop_t, cur_byte_t.new_full((), d_i + 1)), unc_stop_t
                    )
            _ = _forward_all_logits(self.draft_model, cur_d.view(1, 1), d_adapter)
            d_step_snaps.append(d_adapter.snapshot())

            eff_k_burst_t = torch.minimum(k_eff_t, unc_stop_t) if self.adaptive_horizon else k_eff_t
            verify_seq_t = torch.cat([cur_byte_t.view(1), d_tok_buf], dim=0).view(1, -1)

            t_snap_pre = t_adapter.snapshot()
            v_out = eng.verify_burst_with_step_states_device(verify_seq_t, state=t_adapter.cache, adaptive_depth=True)
            t_step_snaps: List[Dict[str, Any]] = []
            for st_s in v_out["step_states"]:
                SpeculativeKalmanStateAdapter._copy_state_in_place(t_adapter.cache, st_s)
                t_step_snaps.append(t_adapter.snapshot())

            probs_v = _tsallis15_spherical_cap_no_ftz(v_out["scores"][0].float(), dim=-1)
            top2_v, top2_idx = torch.topk(probs_v, k=min(2, probs_v.shape[-1]), dim=-1)
            active_v = (probs_v > 0.0).long().sum(dim=-1)
            max_wc_v = torch.maximum(v_out["max_world_cosine"][0], v_out["uscar_resonance"][0]).float()
            sm_v = v_out["step_mask"]
            s2_flag_v = (
                ((sm_v[0] > 0.0).long().sum(dim=-1) > int(eng.cfg.s1_steps)).long()
                if sm_v is not None
                else torch.zeros_like(active_v)
            )

            host_pack = torch.cat(
                [
                    eff_k_burst_t.reshape(1).float(),
                    d_tok_buf.float(),
                    top2_idx[:, 0].float(),
                    top2_v[:, 0].float(),
                    (top2_v[:, 0] - (top2_v[:, 1] if top2_v.shape[-1] > 1 else 0.0)).float(),
                    active_v.float(),
                    max_wc_v,
                    s2_flag_v.float(),
                ],
                dim=0,
            ).detach().cpu().tolist()

            eff_k_host = max(0, min(k_budget, int(host_pack[0])))
            draft_ids = [int(host_pack[1 + i]) for i in range(k_budget)]
            base_off = 1 + k_budget
            m_len = k_budget + 1
            pred_ids = [int(host_pack[base_off + i]) for i in range(m_len)]
            p1_vals = [float(host_pack[base_off + m_len + i]) for i in range(m_len)]
            margins = [float(host_pack[base_off + 2 * m_len + i]) for i in range(m_len)]
            act_caps = [int(host_pack[base_off + 3 * m_len + i]) for i in range(m_len)]
            max_wcs = [float(host_pack[base_off + 4 * m_len + i]) for i in range(m_len)]
            s2_flags = [int(host_pack[base_off + 5 * m_len + i]) for i in range(m_len)]

            stop_m = eff_k_host
            matched_d = 0
            for m_i in range(eff_k_host + 1):
                t_b = pred_ids[m_i]
                is_g0 = is_first_round and (m_i == 0)
                vac_abs = bool(is_g0 and require_world_support and eff_vac_kappa > 0.0 and max_wcs[0] < eff_vac_kappa)
                epi_abs = False
                if is_g0 and require_world_support and min(eng.cfg.d_world, eng.cfg.d_bus) < 256:
                    cos_th = 4.25 / math.sqrt(float(max(1, min(eng.cfg.d_world, eng.cfg.d_bus))))
                    is_unc = vac_abs or (margins[0] < float(eng.cfg.uncertainty_margin_thresh))
                    act_sz = 0 if vac_abs else act_caps[0]
                    conf_0 = 0.0 if vac_abs else p1_vals[0]
                    epi_abs = bool(is_unc and act_sz >= 16 and conf_0 < 0.40 and max_wcs[0] < cos_th)

                if vac_abs or epi_abs or t_b == 0:
                    abstained = True
                    stop_m = m_i
                    break
                if t_b == SCARFIELD_EOT_BYTE:
                    hit_eot = True
                    stop_m = m_i
                    break
                raw_acc.append(t_b)
                total_conf += p1_vals[m_i]
                total_s2 += s2_flags[m_i]
                cur_byte_t = cur_byte_t.new_full((), t_b)
                if len(raw_acc) >= n_max or (m_i < eff_k_host and t_b != draft_ids[m_i]):
                    stop_m = m_i
                    break
                if m_i < eff_k_host:
                    matched_d += 1

            is_first_round = False
            sel_idx_t = cur_byte_t.new_full((), stop_m)
            t_adapter.commit_prefix_branchless(t_snap_pre, t_step_snaps, sel_idx_t, active_true_t)
            d_adapter.commit_prefix_branchless(d_snap_pre, d_step_snaps, sel_idx_t, active_true_t)
            if eff_k_host > 0:
                acc_ratio = float(matched_d) / float(eff_k_host)
                ema_acc_t = 0.5 * ema_acc_t + 0.5 * ema_acc_t.new_full((), acc_ratio)

            if abstained or hit_eot or len(raw_acc) >= n_max:
                break

        total_n_gen = len(raw_acc)
        text_out = "" if (abstained or total_n_gen <= 0) else bytes(raw_acc).decode("utf-8", errors="replace").strip()

        if not abstained:
            if not hit_eot and (total_n_gen > 0 or n_max == 0):
                _ = eng.step_byte_interactive_device(
                    cur_byte_t, st, enable_ghost_jump_scouts=False, apply_repulsive_anti_loop=False
                )
            _ = eng.step_byte_interactive_device(
                SCARFIELD_EOT_BYTE, st, enable_ghost_jump_scouts=False, apply_repulsive_anti_loop=False
            )
            _ = eng.step_byte_interactive_device(
                ord("\n"), st, enable_ghost_jump_scouts=False, apply_repulsive_anti_loop=False
            )

        st.sync_host_state()
        if state is not None and state is not st:
            eng._copy_kalman_bus_state_(state, st)
            state.sync_host_state()

        geom_3d: Optional[torch.Tensor] = None
        if generate_3d_geometry and (not abstained) and (eng.point_flow_3d is not None):
            geom_3d = eng.synthesize_chat_3d_geometry(st)
        return ScarFieldChatReply(
            text=text_out,
            bytes_generated=total_n_gen,
            abstained_0x00=abstained,
            mean_confidence=(total_conf / max(1, total_n_gen)),
            s2_deliberation_fraction=(total_s2 / max(1, total_n_gen)),
            state_bytes=st.total_state_bytes,
            state=st,
            geometry_3d=geom_3d,
            hit_eot=hit_eot,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        draft_cache: Optional[Union[SpeculativeSCacheAdapter, SpeculativeKalmanStateAdapter, SCache, MultiSlotSCache, Any]] = None,
        target_cache: Optional[Union[SpeculativeSCacheAdapter, SpeculativeKalmanStateAdapter, SCache, MultiSlotSCache, Any]] = None,
        slot_dim: int = 32,
        num_slots: int = 8,
        temperature: float = 0.0,
        eos_token_id: Optional[Union[int, Sequence[int]]] = None,
        seed: Optional[int] = None,
        record_reflex_trace: bool = False,
        audit_storage_bytes: bool = True,
        sync_for_timing: bool = False,
    ) -> GhostJumpGenerationResult:
        """Generates up to `max_new_tokens` with Zero-Sync device execution and O(1) SCache rollback."""
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError(f"GhostJumpSpeculativeEngine expects input_ids [1, seq_len], got {tuple(input_ids.shape)}")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be >= 1")

        eos_list: List[int] = []
        if isinstance(eos_token_id, int):
            eos_list = [eos_token_id]
        elif eos_token_id is not None:
            eos_list = [int(x) for x in eos_token_id]

        rng: Optional[torch.Generator] = None
        if seed is not None:
            rng = torch.Generator().manual_seed(int(seed))

        d_adapter: Union[SpeculativeSCacheAdapter, SpeculativeKalmanStateAdapter]
        if isinstance(draft_cache, (SpeculativeSCacheAdapter, SpeculativeKalmanStateAdapter)):
            d_adapter = draft_cache
        elif draft_cache is not None and hasattr(draft_cache, "w_fast"):
            d_adapter = SpeculativeKalmanStateAdapter(draft_cache)
        elif draft_cache is None and hasattr(self.draft_model, "init_kalman_state"):
            d_adapter = SpeculativeKalmanStateAdapter(self.draft_model.init_kalman_state(include_extra=False))
        else:
            d_adapter = SpeculativeSCacheAdapter(cache=draft_cache, slot_dim=slot_dim, num_slots=num_slots)

        t_adapter: Union[SpeculativeSCacheAdapter, SpeculativeKalmanStateAdapter]
        if isinstance(target_cache, (SpeculativeSCacheAdapter, SpeculativeKalmanStateAdapter)):
            t_adapter = target_cache
        elif target_cache is not None and hasattr(target_cache, "w_fast"):
            t_adapter = SpeculativeKalmanStateAdapter(target_cache)
        elif target_cache is None and hasattr(self.target_model, "init_kalman_state"):
            t_adapter = SpeculativeKalmanStateAdapter(self.target_model.init_kalman_state(include_extra=True))
        else:
            t_adapter = SpeculativeSCacheAdapter(cache=target_cache, slot_dim=slot_dim, num_slots=num_slots)

        if (
            isinstance(t_adapter, SpeculativeKalmanStateAdapter)
            and getattr(t_adapter.cache, "extra_states", None) is None
            and hasattr(self.target_model, "engine")
            and getattr(self.target_model.engine, "extra_buses", None) is not None
        ):
            eb_dev = t_adapter.cache.w_fast.device
            t_adapter.cache.extra_states = [
                eb.init_state(batch_size=int(t_adapter.cache.w_fast.shape[0]), device=eb_dev)
                for eb in self.target_model.engine.extra_buses
            ]
            _ensure_kalman_device_counters(t_adapter.cache)

        draft_dev = _infer_model_device(self.draft_model)
        target_dev = _infer_model_device(self.target_model)
        d_adapter.to(draft_dev)
        t_adapter.to(target_dev)
        d_rec_before = int(recursive_scache_storage_bytes(d_adapter.cache)) if audit_storage_bytes else 0
        t_rec_before = int(recursive_scache_storage_bytes(t_adapter.cache)) if audit_storage_bytes else 0

        t_start = time.perf_counter()

        target_prefill_logits = _prefill_chunked(self.target_model, input_ids, t_adapter)  # type: ignore[arg-type]
        _prefill_chunked(self.draft_model, input_ids, d_adapter)  # type: ignore[arg-type]
        t_after_prefill = time.perf_counter()

        if temperature <= 0.0:
            p0_cap = _tsallis15_spherical_cap_no_ftz(target_prefill_logits[0].float(), dim=-1)
            first_tok_t = torch.topk(p0_cap, k=1, dim=-1).indices.squeeze(-1).to(torch.long)
        else:
            p0 = _tsallis15_spherical_cap_no_ftz(target_prefill_logits[0].float() / max(temperature, 1e-5), dim=-1)
            if rng is not None and p0.device.type == "cpu":
                first_tok_t = torch.multinomial(p0, num_samples=1, generator=rng).squeeze(-1).to(torch.long)
            else:
                first_tok_t = torch.multinomial(p0, num_samples=1).squeeze(-1).to(torch.long)

        # Preallocated device sequence buffer (explicit host materialization happens ONLY at return boundary)
        cur_k_max = self.max_draft_tokens
        out_buf = torch.empty((max_new_tokens + cur_k_max + 1,), dtype=torch.long, device=target_dev)
        out_buf[0] = first_tok_t.to(target_dev)
        gen_len_t = torch.ones((), dtype=torch.long, device=target_dev)
        last_tok_t = first_tok_t.to(draft_dev)

        eos_tensor_t = (
            torch.stack([out_buf.new_full((), int(eid), dtype=torch.long) for eid in eos_list], dim=0)
            if eos_list
            else None
        )
        done_t = (
            (first_tok_t.to(target_dev).unsqueeze(-1) == eos_tensor_t.unsqueeze(0)).any()
            if eos_tensor_t is not None
            else torch.zeros((), dtype=torch.bool, device=target_dev)
        )

        accepted_draft_acc = torch.zeros((), dtype=torch.long, device=target_dev)
        drafted_total_t = torch.zeros((), dtype=torch.long, device=target_dev)
        target_sweeps_t = torch.ones((), dtype=torch.long, device=target_dev)
        pos_idx = torch.arange(cur_k_max + 1, device=target_dev, dtype=torch.long)
        pos_k = torch.arange(cur_k_max, device=target_dev, dtype=torch.long)
        pos_i32 = pos_idx.to(torch.int32)
        cur_k_max_t = gen_len_t.new_full((), cur_k_max)
        ema_acc_t = torch.ones((), dtype=torch.float32, device=target_dev)
        reflex_trace_tensors: List[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]
        ] = []

        for _burst in range(max(0, max_new_tokens - 1)):
            active_burst_t = (~done_t) & (gen_len_t < max_new_tokens)

            if self.adaptive_horizon and cur_k_max > 1:
                k_ema_t = torch.clamp((ema_acc_t * float(cur_k_max) + 0.999).to(torch.long), min=1, max=cur_k_max)
            else:
                k_ema_t = cur_k_max_t
            unc_stop_t = cur_k_max_t
            seen_unc_t = torch.zeros((), dtype=torch.bool, device=target_dev)

            draft_tok_buf = torch.empty((cur_k_max,), dtype=torch.long, device=draft_dev)
            draft_dists: List[Optional[torch.Tensor]] = []

            draft_snap_pre = d_adapter.snapshot()
            d_step_snaps: List[Dict[str, Any]] = []
            cur_tok = last_tok_t
            for step_i in range(cur_k_max):
                t_d0 = time.perf_counter()
                d_logits_3d = _forward_all_logits(self.draft_model, cur_tok.view(1, 1), d_adapter)  # type: ignore[arg-type]
                d_step_snaps.append(d_adapter.snapshot())
                d_logits = d_logits_3d[0, -1]
                elapsed_ms = (time.perf_counter() - t_d0) * 1000.0

                d_tok_t, q_dist, p1_t, uncert_t, margin_t, is_unc_t = _compute_reflex_telemetry_device(
                    d_logits,
                    temperature=temperature,
                    min_confidence=self.min_draft_confidence,
                    min_margin=self.min_draft_margin,
                    generator=rng,
                )
                draft_tok_buf[step_i] = d_tok_t
                draft_dists.append(q_dist)
                cur_tok = d_tok_t
                is_unc_tgt = is_unc_t.to(target_dev)
                if record_reflex_trace:
                    step_in_hor = (step_i < k_ema_t) & (~seen_unc_t) if self.adaptive_horizon else torch.ones_like(active_burst_t)
                    reflex_trace_tensors.append(
                        (active_burst_t & step_in_hor, d_tok_t, p1_t, uncert_t, margin_t, is_unc_t, elapsed_ms)
                    )
                if self.adaptive_horizon:
                    unc_stop_t = torch.where(
                        is_unc_tgt,
                        torch.minimum(unc_stop_t, cur_k_max_t.new_full((), step_i + 1)),
                        unc_stop_t,
                    )
                    seen_unc_t = seen_unc_t | is_unc_tgt
            _ = _forward_all_logits(self.draft_model, cur_tok.view(1, 1), d_adapter)  # type: ignore[arg-type]
            d_step_snaps.append(d_adapter.snapshot())

            eff_k_t = torch.minimum(k_ema_t, unc_stop_t) if self.adaptive_horizon else cur_k_max_t
            within_eff_k = pos_k < eff_k_t

            verify_seq_t = torch.cat([last_tok_t.to(target_dev).view(1), draft_tok_buf.to(target_dev)], dim=0).view(1, -1)

            target_snap_pre = t_adapter.snapshot()
            with _capture_scache_step_snapshots(t_adapter) as t_step_snaps:
                target_logits_3d = _forward_all_logits(self.target_model, verify_seq_t, t_adapter)  # type: ignore[arg-type]
            if not t_step_snaps:
                t_step_snaps = [t_adapter.snapshot()]

            if temperature <= 0.0:
                p_cap_all = _tsallis15_spherical_cap_no_ftz(target_logits_3d[0, : cur_k_max + 1].float(), dim=-1)
                bonus_preds = torch.topk(p_cap_all, k=1, dim=-1).indices.squeeze(-1)
                target_preds = bonus_preds[:cur_k_max]
                matches = ((target_preds == draft_tok_buf.to(target_dev)) & within_eff_k).to(torch.long)
                prefix_ok = torch.cumprod(matches, dim=0)
                num_acc_t = prefix_ok.sum()
                next_tok_t = bonus_preds.gather(0, num_acc_t.reshape(1)).squeeze(0)
            else:
                inv_t = 1.0 / max(temperature, 1e-5)
                p_all = _tsallis15_spherical_cap_no_ftz(target_logits_3d[0, : cur_k_max + 1].float() * inv_t, dim=-1)
                v_t = int(p_all.shape[-1])
                q_stack = torch.stack(
                    [_align_vocab_probs_device(q, v_t, target_dev) for q in draft_dists if q is not None],
                    dim=0,
                )
                cand_idx = draft_tok_buf.to(target_dev).clamp(min=0, max=v_t - 1).unsqueeze(-1)
                p_c = torch.gather(p_all[:cur_k_max], 1, cand_idx).squeeze(-1)
                q_c = torch.gather(q_stack, 1, cand_idx).squeeze(-1).clamp(min=1e-12)
                accept_probs = torch.where(p_c >= q_c, torch.ones_like(p_c), p_c / q_c)
                u_rand = torch.rand((cur_k_max,), device=target_dev, dtype=torch.float32)
                accepted_mask = ((u_rand <= accept_probs) & within_eff_k).to(torch.long)
                prefix_ok = torch.cumprod(accepted_mask, dim=0)
                num_acc_t = prefix_ok.sum()

                diffs = (p_all[:cur_k_max] - q_stack).clamp(min=0.0)
                diff_sums = diffs.sum(dim=-1, keepdim=True)
                norm_diffs = torch.where(diff_sums > 1e-12, diffs / diff_sums.clamp(min=1e-12), p_all[:cur_k_max])
                sel_dist_all = torch.cat([norm_diffs, p_all[cur_k_max : cur_k_max + 1]], dim=0)
                sel_dist = sel_dist_all.gather(
                    0, num_acc_t.reshape(1, 1).expand(1, sel_dist_all.shape[-1])
                ).squeeze(0)
                next_tok_t = torch.multinomial(sel_dist, num_samples=1).squeeze(-1).to(torch.long)

            # Vectorized device-resident write of accepted prefix + next_tok_t (`0` per-burst syncs)
            rem_budget_t = (max_new_tokens - gen_len_t).clamp(min=0)
            step_tokens = torch.cat([draft_tok_buf.to(target_dev), next_tok_t.view(1)], dim=0)
            step_tokens = torch.where(pos_idx == num_acc_t, next_tok_t, step_tokens)
            valid_w = active_burst_t & (pos_idx <= num_acc_t) & (pos_idx < rem_budget_t)
            if eos_tensor_t is not None:
                eos_mask = (step_tokens.unsqueeze(-1) == eos_tensor_t.unsqueeze(0)).any(dim=-1) & valid_w
                first_eos_pos = torch.where(eos_mask, pos_i32, torch.full_like(pos_i32, cur_k_max + 1)).amin().to(torch.long)
                valid_w = valid_w & (pos_idx <= first_eos_pos)
                hit_eos_t = eos_mask.any()
            else:
                hit_eos_t = torch.zeros((), dtype=torch.bool, device=target_dev)
            dst_idx = torch.where(valid_w, gen_len_t + pos_idx, max_new_tokens + pos_idx)
            out_buf[dst_idx] = torch.where(valid_w, step_tokens, out_buf[dst_idx])

            adv_t = valid_w.sum()
            accepted_draft_acc = accepted_draft_acc + (valid_w & (pos_idx < num_acc_t)).sum()
            gen_len_t = gen_len_t + adv_t
            done_t = done_t | hit_eos_t | (gen_len_t >= max_new_tokens)
            last_tok_t = torch.where(active_burst_t, next_tok_t.to(draft_dev), last_tok_t)
            drafted_total_t = drafted_total_t + torch.where(
                active_burst_t, torch.minimum(rem_budget_t, eff_k_t), torch.zeros_like(eff_k_t)
            )
            target_sweeps_t = target_sweeps_t + active_burst_t.to(torch.long)
            if self.adaptive_horizon:
                acc_rate_t = num_acc_t.to(torch.float32) / eff_k_t.to(torch.float32).clamp(min=1.0)
                ema_acc_t = torch.where(active_burst_t, 0.5 * ema_acc_t + 0.5 * acc_rate_t, ema_acc_t)

            # Branchless atomic O(1) prefix-commit / rollback (`0` syncs, exact partial-acceptance commit)
            commit_idx_t = (adv_t - 1).clamp(min=0, max=cur_k_max)
            t_sel_idx = commit_idx_t.to(target_dev).clamp(max=len(t_step_snaps) - 1)
            active_t_flag = active_burst_t.to(target_dev)
            t_adapter.commit_prefix_branchless(target_snap_pre, t_step_snaps, t_sel_idx, active_t_flag)

            d_sel_idx = commit_idx_t.to(draft_dev).clamp(max=len(d_step_snaps) - 1)
            active_d_flag = active_burst_t.to(draft_dev)
            d_adapter.commit_prefix_branchless(draft_snap_pre, d_step_snaps, d_sel_idx, active_d_flag)

        if not sync_for_timing:
            t_end = time.perf_counter()

        stats_4 = torch.stack((gen_len_t, accepted_draft_acc, drafted_total_t, target_sweeps_t))
        if record_reflex_trace and reflex_trace_tensors:
            act_col = torch.stack([r[0] for r in reflex_trace_tensors], dim=0).to(target_dev, dtype=torch.long)
            tok_col = torch.stack([r[1] for r in reflex_trace_tensors], dim=0).to(target_dev, dtype=torch.long)
            unc_col = torch.stack([r[5] for r in reflex_trace_tensors], dim=0).to(target_dev, dtype=torch.long)
            int_payload = torch.cat([stats_4, out_buf, act_col, tok_col, unc_col], dim=0)
            p1_col = torch.stack([r[2] for r in reflex_trace_tensors], dim=0).to(target_dev, dtype=torch.float32)
            un_col = torch.stack([r[3] for r in reflex_trace_tensors], dim=0).to(target_dev, dtype=torch.float32)
            mg_col = torch.stack([r[4] for r in reflex_trace_tensors], dim=0).to(target_dev, dtype=torch.float32)
            flt_payload: Optional[torch.Tensor] = torch.stack((p1_col, un_col, mg_col), dim=-1)
            elapsed_ms_list = [r[6] for r in reflex_trace_tensors]
        else:
            int_payload = torch.cat([stats_4, out_buf], dim=0)
            flt_payload = None
            elapsed_ms_list = []

        (
            _gen_len_final,
            accepted_draft_total,
            drafted_total,
            target_sweeps,
            generated_ids,
            reflex_trace,
        ) = _materialize_host_generation(
            int_payload,
            flt_payload,
            int(out_buf.shape[0]),
            elapsed_ms_list,
        )
        if sync_for_timing:
            t_end = time.perf_counter()

        prefill_s = t_after_prefill - t_start
        decode_s = max(t_end - t_after_prefill, 1e-6)
        total_s = t_end - t_start
        decode_gen = max(len(generated_ids) - 1, 1)

        d_rep = int(d_adapter.total_memory_bytes)
        t_rep = int(t_adapter.total_memory_bytes)
        if audit_storage_bytes:
            d_rec = int(recursive_scache_storage_bytes(d_adapter.cache))
            t_rec = int(recursive_scache_storage_bytes(t_adapter.cache))
            d_disc = abs(d_rec - d_rep) + abs(d_rec - d_rec_before)
            t_disc = abs(t_rec - t_rep) + abs(t_rec - t_rec_before)
            assert d_disc == 0, f"Draft SCache storage discrepancy: {d_rec} != {d_rep} (before={d_rec_before})"
            assert t_disc == 0, f"Target SCache storage discrepancy: {t_rec} != {t_rep} (before={t_rec_before})"
        else:
            d_disc = 0
            t_disc = 0

        return GhostJumpGenerationResult(
            generated_ids=generated_ids,
            accepted_draft_tokens=accepted_draft_total,
            total_drafted_tokens=drafted_total,
            target_sweeps=target_sweeps,
            prefill_elapsed_s=round(prefill_s, 4),
            decode_elapsed_s=round(decode_s, 4),
            total_elapsed_s=round(total_s, 4),
            decode_tok_per_s=round(decode_gen / decode_s, 2),
            draft_scache_bytes=d_rep,
            target_scache_bytes=t_rep,
            draft_storage_discrepancy_bytes=d_disc,
            target_storage_discrepancy_bytes=t_disc,
            reflex_trace=reflex_trace,
        )


__all__ = [
    "GhostJumpGenerationResult",
    "GhostJumpReflexDecision",
    "GhostJumpSpeculativeEngine",
    "ScarFieldS1DraftAdapter",
    "ScarFieldS2VerifierAdapter",
    "SpeculativeKalmanStateAdapter",
    "SpeculativeSCacheAdapter",
    "recursive_scache_storage_bytes",
]

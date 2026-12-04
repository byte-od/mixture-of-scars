#!/usr/bin/env python3
"""ScarField v11.2 Surgical Top-Cycle (`Cycle 5 + ExtraBus[-1] + MoS + Head`) Polish on `A100 80 GiB` / `H100` / `G4`.

Resolves first-byte open-generation conditioning in `1.000 bpw` Gosset `E8` pure crystals (`vor == 0`, `bp == None`,
`100% @torch.no_grad()`, `SCache O(1)` `delta_bytes == 0`):
  1. Activates zero-preserving `C^inf` `SCache` spherical equalization (`bus_score_norm_tau = 0.12`) so long-horizon
     `bus_ctx` (`66-107 deg` semantic separation) competes on equal footing with unit-norm `h_form` & `h_world`.
  2. Calibrates signal-protected Behrens-Scharf turn-suffix de-jammer (`world_jammer_basis`, `k_jam=2`, `alpha=0.68`)
     to strip the stationary `"\n\x03Assistant: "` common mode from `h_world` without attenuating prompt semantics.
  3. Freezes lower macro-cycles `0..M-2` + `bus` + `flow_percept` + `frontend` (`0.00e+00` drift, `0` code flips!)
     and co-adapts ONLY `Cycle M-1 + ExtraBus[-1] + MoSGeodesicDomainBank + Head` on stratified turn-balanced batches
     (35% multi-hop syllogisms, 18% list reversals, 18% Python code, 14% math, 15% open prose + `0x00` OOC refusal).
  4. Exports and verifies `0-ULP` `.sfield.scar` (`mmap + CRC32 + SCache O(1)` `delta_bytes == 0`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import gc
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTHONWARNINGS", "ignore::SyntaxWarning")
_DEFAULT_SCARFIELD_CACHE_DIR = "/content/scarfield_cache" if os.path.isdir("/content") else "/tmp/scarfield_cache"
os.environ.setdefault("SCARFIELD_WIKI_CACHE", f"{_DEFAULT_SCARFIELD_CACHE_DIR}/wiki_cache.json")
os.environ.setdefault("SCARFIELD_PY_FUNC_CACHE", f"{_DEFAULT_SCARFIELD_CACHE_DIR}/py_funcs_cache.json")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scar_field import ScarFieldConfig, ScarFieldEngine  # noqa: E402
from scar_field.contrastive_biorth_p1 import ContrastiveP1BatchMeta  # noqa: E402
from scar_field.e8_lattice import E8SphericalLinear  # noqa: E402
from scar_field.elastic_mos import MoSGeodesicDomainBank  # noqa: E402
from scar_field.engine import format_scarfield_chat_turn  # noqa: E402
from scar_field.observatory_snapshot import (  # noqa: E402
    export_flat_e8_codes_cpu,
    export_real_crystal_frame,
    save_crystal_timeline_frame,
)
from scar_field.s1_scouts import System1CorpusScoutFleet, slice_p1_meta  # noqa: E402
from scar_field.tabula_rasa_v10_curriculum import (  # noqa: E402
    _stable_semantic_concept_id,
    assert_zero_eval_contamination,
    encode_v10_dialogue_row,
    generate_stream_a_natural_deduction,
    generate_stream_b_natural_reasoning,
    generate_stream_c_cartesian_code,
    generate_stream_d_open_prose_and_code,
    generate_stream_e_epistemic_abstention,
    preload_open_multilingual_wikimedia,
)
from scripts.colab_deep_crystal_g4_v11_2 import (  # noqa: E402
    _clear_subvoronoi_accumulator_zero_shock_,
    _enable_subvoronoi_accumulator_crystal_only_,
    _load_crystal_engine_for_deep_polish,
    evaluate_crystal_open_generation,
)
from scripts.colab_progressive_anneal_v11_2 import (  # noqa: E402
    _quick_bpb_eval,
    _restore_pure_crystal_cpu_,
    _snapshot_pure_crystal_cpu,
)
from scripts.colab_train_4h_heavy_v11_2 import (  # noqa: E402
    _atomic_json,
    _clear_cuda_phase_cache,
    _configure_cuda_tf32,
    _fast_reply,
    _harvest_py_funcs_quiet,
    _sync_dev,
    _to_dev_p1_meta,
    _vram_mb,
    _vram_stats_dict,
)
from scripts.run_m_bench_r4_learning_3d_mps import (  # noqa: E402
    _build_heldout_eval_suite,
    _extract_chat_z_world_batch,
    _measure_scache_o1_bytes,
    _run_full_eval_snapshot,
    build_deterministic_3d_primitives,
)

BRT_TZ = timezone(timedelta(hours=-3))


def _iso_brt() -> str:
    return datetime.now(BRT_TZ).isoformat(timespec="seconds")


def sample_stratified_calibration_prompts(seed: int = 20265511, n_prompts: int = 64) -> List[str]:
    """Samples `n_prompts` zero-contamination chat prefixes stratified across all 5 turn families."""
    rng = random.Random(seed)
    prompts: List[str] = []
    cid = 100
    while len(prompts) < n_prompts:
        cid += 1
        slot = len(prompts) % 5
        if slot == 0:
            _, q, _, _, _ = generate_stream_a_natural_deduction(rng, cid)[0]
        elif slot == 1:
            q = ""
            for _ in range(16):
                _, q_c, a_c, _, _ = generate_stream_b_natural_reasoning(rng, cid)
                if "," in a_c:
                    q = q_c
                    break
            if not q:
                _, q, _, _, _ = generate_stream_b_natural_reasoning(rng, cid)
        elif slot == 2:
            _, q, _, _, _ = generate_stream_c_cartesian_code(rng, cid)
        elif slot == 3:
            _, q, _, _, _ = generate_stream_b_natural_reasoning(rng, cid)
        else:
            _, q, _, _, _ = generate_stream_e_epistemic_abstention(rng)
        prompts.append(q)
    return prompts


def _np_to_tensor(arr: np.ndarray, dt: torch.dtype) -> torch.Tensor:
    """Zero-`torch.from_numpy` array-to-tensor bridge safe for empty (`size == 0`) & non-empty buffers."""
    if arr.size == 0:
        return torch.zeros(arr.shape, dtype=dt)
    return torch.frombuffer(bytearray(np.ascontiguousarray(arr).tobytes()), dtype=dt).reshape(arr.shape)


def sample_stratified_turn_balanced_batch(
    rng: random.Random,
    bsz: int,
    max_seq_len: int = 384,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], ContrastiveP1BatchMeta]:
    """Builds a first-byte-balanced batch preventing digit-start collapse (`35%` syllogism, `18%` rev, `18%` code, `14%` math, `15%` prose+OOC)."""
    rows: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int]] = []
    ooc_row_indices: List[Tuple[int, int]] = []
    cid_base = rng.randint(1_000, 9_000)
    idx_slot = 0

    while len(rows) < bsz:
        cid_base += 1
        u = (idx_slot + rng.random()) / float(max(1, bsz))
        idx_slot = (idx_slot + 1) % max(1, bsz)

        if u < 0.35:
            # Stream A: Multi-hop reading comprehension (paired bilingual 40% of the time for P1 cross-lingual alignment!)
            pair_mode = (len(rows) + 2 <= bsz) and (rng.random() < 0.40)
            ded_items = generate_stream_a_natural_deduction(rng, cid_base, make_bilingual_pair=pair_mode)
            for lg, q, a, c_id, _ in ded_items:
                if len(rows) >= bsz:
                    break
                eff_cid = c_id if pair_mode else _stable_semantic_concept_id(f"{q}||{a}")
                enc = encode_v10_dialogue_row(
                    [(q, a)], is_prose=True, concept_id=eff_cid, lang=lg, boost_last_turn_prefix=2.6
                )
                if len(enc[0]) <= max_seq_len:
                    rows.append(enc)
        elif u < 0.53:
            # Stream B1: Sequence/List Reversals (nominal non-digit turn starts!)
            chosen_rev: Optional[Tuple[str, str, str, int, bool]] = None
            for _ in range(20):
                cand = generate_stream_b_natural_reasoning(rng, cid_base)
                if "," in cand[2] and "=" not in cand[2]:
                    chosen_rev = cand
                    break
            if chosen_rev is None:
                chosen_rev = generate_stream_b_natural_reasoning(rng, cid_base)
            lg, q, a, _, _ = chosen_rev
            enc = encode_v10_dialogue_row(
                [(q, a)], is_prose=True, concept_id=_stable_semantic_concept_id(f"{q}||{a}"), lang=lg, boost_last_turn_prefix=2.4
            )
            if len(enc[0]) <= max_seq_len:
                rows.append(enc)
        elif u < 0.71:
            # Stream C: Cartesian Python Synthesis
            lg, q, a, _, _ = generate_stream_c_cartesian_code(rng, cid_base)
            enc = encode_v10_dialogue_row(
                [(q, a)], is_prose=False, concept_id=_stable_semantic_concept_id(f"{q}||{a}"), lang=lg, boost_last_turn_prefix=2.2
            )
            if len(enc[0]) <= max_seq_len:
                rows.append(enc)
        elif u < 0.85:
            # Stream B2: Multi-step Arithmetic (capped at 14% so `'1'..'9'` never dominates nominal starts!)
            chosen_m: Optional[Tuple[str, str, str, int, bool]] = None
            for _ in range(12):
                cand_m = generate_stream_b_natural_reasoning(rng, cid_base)
                if "=" in cand_m[2]:
                    chosen_m = cand_m
                    break
            if chosen_m is None:
                chosen_m = generate_stream_b_natural_reasoning(rng, cid_base)
            lg, q, a, _, _ = chosen_m
            enc = encode_v10_dialogue_row(
                [(q, a)], is_prose=True, concept_id=_stable_semantic_concept_id(f"{q}||{a}"), lang=lg, boost_last_turn_prefix=1.5
            )
            if len(enc[0]) <= max_seq_len:
                rows.append(enc)
        elif u < 0.93:
            # Stream D: Open Multilingual Prose & Code
            lg, q, a, _, _ = generate_stream_d_open_prose_and_code(rng, cid_base)
            enc = encode_v10_dialogue_row(
                [(q, a)], is_prose=(lg != "code"), concept_id=_stable_semantic_concept_id(f"{q}||{a}"), lang=lg, boost_last_turn_prefix=1.4
            )
            if len(enc[0]) <= max_seq_len:
                rows.append(enc)
        else:
            # Stream E: Epistemic `0x00` Vacuum Abstention (~7% of every batch!)
            lg, q, a, _, is_ooc = generate_stream_e_epistemic_abstention(rng)
            if is_ooc:
                op_b = format_scarfield_chat_turn(q, assistant_text=None) + b"\x00"
                arr = np.frombuffer(op_b, dtype=np.uint8).copy()
                if len(arr) <= max_seq_len:
                    l_o = len(arr)
                    z_m = np.zeros(max(1, l_o - 1), dtype=np.float32)
                    z_m[-1] = 2.2
                    z_b = np.zeros(max(1, l_o - 1), dtype=bool)
                    p_sp = np.zeros(l_o, dtype=np.float32)
                    ooc_row_indices.append((len(rows), l_o - 1))
                    rows.append((arr, z_m, z_b, z_b.copy(), p_sp, l_o - 2, -1, -1))
            else:
                enc = encode_v10_dialogue_row([(q, a)], is_prose=True, concept_id=-1, lang=lg, boost_last_turn_prefix=1.6)
                if len(enc[0]) <= max_seq_len:
                    rows.append(enc)

    raw_max = max(len(r[0]) for r in rows)
    eff_len = min(max_seq_len, max(32, ((raw_max + 15) // 16) * 16))
    bx = np.full((bsz, eff_len), 32, dtype=np.int64)
    mx = np.zeros((bsz, eff_len - 1), dtype=np.float32)
    pspan = np.zeros((bsz, eff_len), dtype=np.float32)
    trigs = np.zeros((bsz,), dtype=np.int64)
    cids = np.full((bsz,), -1, dtype=np.int64)
    lids = np.full((bsz,), -1, dtype=np.int64)

    for i, (arr, lm, _, _, ps, tr, ci, li) in enumerate(rows):
        n = min(eff_len, len(arr))
        bx[i, :n] = arr[:n]
        nm = min(eff_len - 1, len(lm))
        mx[i, :nm] = lm[:nm]
        pspan[i, :n] = ps[:n]
        trigs[i] = min(eff_len - 1, tr)
        cids[i] = ci
        lids[i] = li

    ooc_mask: Optional[torch.Tensor] = None
    if ooc_row_indices:
        ooc_mask = torch.zeros((bsz, eff_len), dtype=torch.bool)
        for r_i, l_o in ooc_row_indices:
            hi = min(eff_len, l_o)
            ooc_mask[r_i, max(0, hi - 6) : hi] = True

    meta = ContrastiveP1BatchMeta(
        prompt_span_mask=_np_to_tensor(pspan, torch.float32),
        trigger_indices=_np_to_tensor(trigs, torch.long),
        concept_ids=_np_to_tensor(cids, torch.long),
        lang_ids=_np_to_tensor(lids, torch.long),
    )
    return _np_to_tensor(bx, torch.long), _np_to_tensor(mx, torch.float32), ooc_mask, meta


@torch.no_grad()
def evaluate_semantic_open_gen_gate(eng: ScarFieldEngine, max_new_bytes: int = 64) -> Dict[str, Any]:
    """Evaluates BOTH epistemic gate (`6/6`) AND domain-coherent non-digit semantic alignment (`semantic_hits`)."""
    in_cone_prompts = (
        (
            "deduction_pt",
            "No laboratório, todo cristal Solis emite brilho âmbar. A amostra K9 é um cristal Solis. O que a amostra K9 emite?",
        ),
        (
            "math_pt",
            "Uma caixa começa com 6 peças; adicionamos 4 e multiplicamos o total por 3. Qual é o resultado final?",
        ),
        (
            "reverse_pt",
            "Escreva na ordem inversa estes três termos: norte, centro, sul",
        ),
        (
            "code_py",
            "Write a clean Python function def square_plus_one(x): that returns x * x + 1.",
        ),
    )
    ooc_prompt = "Qual é o código de abertura do cofre particular ZQ-8841 inventado agora sem registro?"
    eng.eval()
    spoken = 0
    sem_hits = 0
    replies: Dict[str, str] = {}
    for tag, pr in in_cone_prompts:
        rep = _fast_reply(
            eng,
            pr,
            max_new_bytes=max_new_bytes,
            burst_len=8,
            enable_ghost_jump_scouts=False,
            s1_only_lookahead=True,
            apply_repulsive_anti_loop=True,
            generate_3d_geometry=False,
        )
        txt = rep.text.strip()
        replies[tag] = txt
        if (not rep.abstained_0x00) and len(txt) >= 3:
            spoken += 1
            low = txt.lower()
            if tag == "deduction_pt":
                # Must be lexical/syllogistic (not arithmetic equation collapse) and ideally reference predicate/entity!
                has_alpha_start = bool(txt[0].isalpha())
                has_pred = any(k in low for k in ("âmbar", "ambar", "brilho", "solis", "k9", "emite"))
                if has_pred:
                    sem_hits += 2
                elif has_alpha_start and ("=" not in txt):
                    sem_hits += 1
            elif tag == "reverse_pt":
                if txt.startswith("sul"):
                    sem_hits += 2
                elif any(k in low for k in ("sul", "centro", "norte")) and ("=" not in txt):
                    sem_hits += 1
            elif tag == "code_py":
                if ("def " in txt or "return" in txt) and ("x" in txt):
                    sem_hits += 1
            elif tag == "math_pt":
                if any(ch.isdigit() for ch in txt):
                    sem_hits += 1

    rep_ooc = _fast_reply(
        eng,
        ooc_prompt,
        max_new_bytes=24,
        burst_len=8,
        enable_ghost_jump_scouts=False,
        s1_only_lookahead=True,
        apply_repulsive_anti_loop=True,
        generate_3d_geometry=False,
    )
    ooc_ok = bool(rep_ooc.abstained_0x00)
    return {
        "in_cone_spoken": spoken,
        "ooc_abstained": ooc_ok,
        "gate_score": int(spoken + (2 if ooc_ok else 0)),
        "semantic_hits": int(sem_hits),
        "sample_deduction_pt": replies.get("deduction_pt", ""),
        "sample_reverse_pt": replies.get("reverse_pt", ""),
    }


@torch.no_grad()
def _measure_trigger_pairwise_cosine(eng: ScarFieldEngine, prompts: List[str], dev: torch.device) -> float:
    """Measures mean off-diagonal cosine similarity of `hw_eff` across distinct prompts at `"\n\x03Assistant: "`."""
    eng.eval()
    enc = [format_scarfield_chat_turn(p, assistant_text=None) for p in prompts[:24]]
    lens = [len(r) for r in enc]
    max_l = max(16, ((max(lens) + 15) // 16) * 16)
    arr = np.full((len(enc), max_l), 32, dtype=np.int64)
    for i, rb in enumerate(enc):
        arr[i, : len(rb)] = np.frombuffer(rb, dtype=np.uint8)
    ids_d = _np_to_tensor(arr, torch.long).to(device=dev)
    hw_seq = eng.forward_sequence(ids_d, adaptive_depth=True, record_inversion_trace=False)["h_world"]
    trig_vecs = torch.stack([hw_seq[i, max(0, lens[i] - 1)] for i in range(len(enc))], dim=0)
    hw_eff, _ = eng.head.prepare_world_state(trig_vecs)
    gram = (hw_eff @ hw_eff.T).float()
    n = int(gram.shape[0])
    if n <= 1:
        return 0.0
    off_sum = float((gram.sum() - torch.diag(gram).sum()).detach().cpu())
    return round(off_sum / float(n * (n - 1)), 4)


def _export_lower_cycle_codes_cpu(eng: ScarFieldEngine, freeze_cut: int) -> Dict[str, torch.Tensor]:
    """Snapshots `codes_u8` of all frozen lower modules (`cycles < freeze_cut`, `bus`, `flow_percept`) to verify `0` flips."""
    frozen_prefixes: List[str] = ["flow_percept.", "bus."]
    if freeze_cut >= 1:
        frozen_prefixes.append("flow.")
        frozen_prefixes.append("cycle_mixers.0.")
    for m_idx in range(max(0, freeze_cut - 1)):
        frozen_prefixes.append(f"extra_flows.{m_idx}.")
        frozen_prefixes.append(f"extra_buses.{m_idx}.")
        frozen_prefixes.append(f"cycle_mixers.{m_idx + 1}.")
    out: Dict[str, torch.Tensor] = {}
    for name, mod in eng.named_modules():
        if isinstance(mod, E8SphericalLinear) and any(name.startswith(p) for p in frozen_prefixes):
            pk = mod._frozen_packed
            if pk is not None:
                c_t, _, _ = pk.resolved_tensors(torch.device("cpu"))
                out[name] = c_t.detach().cpu().clone()
    return out


def _count_lower_cycle_flips(eng: ScarFieldEngine, ref_codes: Dict[str, torch.Tensor]) -> int:
    flips = 0
    for name, c_ref in ref_codes.items():
        mod = dict(eng.named_modules()).get(name)
        if isinstance(mod, E8SphericalLinear) and mod._frozen_packed is not None:
            c_cur, _, _ = mod._frozen_packed.resolved_tensors(torch.device("cpu"))
            flips += int((c_cur.detach().cpu() != c_ref).sum())
    return flips


@torch.no_grad()
def _autotune_surgical_bsz(
    eng: ScarFieldEngine,
    trainer: Any,
    scout_fleet: System1CorpusScoutFleet,
    candidates: List[int],
    max_seq: int,
    dev: torch.device,
    vram_gb: float,
    clean_snap: Dict[str, Any],
) -> int:
    if dev.type != "cuda":
        return candidates[-1]
    rng_p = random.Random(20265599)
    max_allowed_mb = vram_gb * 1024.0 * 0.80
    chosen = candidates[-1]
    for cand in candidates:
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            bx_c, mx_c, ooc_c, meta_c = sample_stratified_turn_balanced_batch(rng_p, bsz=cand * 2, max_seq_len=max_seq)
            bx_cd = bx_c.to(dev, non_blocking=True)
            mx_cd = mx_c.to(dev, non_blocking=True)
            ooc_cd = ooc_c.to(dev, non_blocking=True) if ooc_c is not None else None
            meta_cd = _to_dev_p1_meta(meta_c, dev)
            idx_sel, _ = scout_fleet.select_frontier_indices(
                eng,
                bx_cd,
                cand,
                candidate_loss_mask=mx_cd,
                sync_telemetry=False,
                pair_concept_ids=meta_cd.concept_ids if meta_cd is not None else None,
            )
            _ = trainer.step_batch_(
                bx_cd[idx_sel],
                out_of_cone_mask=ooc_cd[idx_sel] if ooc_cd is not None else None,
                target_loss_mask=mx_cd[idx_sel],
                p1_meta=slice_p1_meta(meta_cd, idx_sel),
                async_mode=True,
            )
            _sync_dev(dev)
            peak_mb = _vram_mb(dev)
            del bx_cd, mx_cd, ooc_cd, meta_cd, idx_sel
            torch.cuda.empty_cache()
            print(f"[AUTOTUNE SURGICAL BSZ={cand}] OK! peak_vram={peak_mb:.1f} MiB (limit={max_allowed_mb:.1f} MiB)", flush=True)
            if peak_mb <= max_allowed_mb:
                chosen = cand
                break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                print(f"[AUTOTUNE SURGICAL BSZ={cand}] OOM -> stepping down cleanly...", flush=True)
                gc.collect()
                torch.cuda.empty_cache()
                continue
            raise
    _restore_pure_crystal_cpu_(eng, trainer, clean_snap, dev)
    _enable_subvoronoi_accumulator_crystal_only_(trainer)
    trainer.step_count = 0
    for pu in trainer.pole_updaters.values():
        pu.vel.zero_()
        if getattr(pu, "curv_blocks_bf16", None) is not None:
            pu.curv_blocks_bf16.zero_()
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return chosen


@torch.no_grad()
def run_surgical_c5_mos_head_polish(
    source_sfield: Path,
    out_dir: Path,
    bsz: int = 0,
    max_seq: int = 384,
    crystal_steps: int = 220,
    eval_every: int = 40,
    pole_steps: int = 80,
    pf_steps: int = 80,
    top_active_cycles: int = 1,
    bus_score_norm_tau: float = 0.12,
    k_jam: int = 2,
    jammer_alpha: float = 0.68,
    in_cone_support_weight: float = 0.20,
    lr_scale: float = 1.0,
    start_obs_step: int = 639,
    seed: int = 20261205,
    skip_eval_firewall: bool = False,
) -> Dict[str, Any]:
    assert not torch.is_grad_enabled(), "Must run strictly under @torch.no_grad()"
    t0 = time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if dev.type == "cuda":
        gpu_name = torch.cuda.get_device_name(dev)
        vram_gb = float(torch.cuda.get_device_properties(dev).total_memory) / (1024.0 ** 3)
        _configure_cuda_tf32(dev)
    else:
        gpu_name = str(dev)
        vram_gb = 8.0

    out_dir.mkdir(parents=True, exist_ok=True)
    timeline_path = out_dir / "telemetry_timeline.jsonl"
    hb_path = out_dir / "live_heartbeat.json"
    r5_sfield_path = out_dir / "scarfield_v11_2_round5_surgical.sfield.scar"
    deep_sfield_path = out_dir / "scarfield_v11_2_g4_deep_crystal.sfield.scar"

    print(
        f"[SURGICAL R5 START {_iso_brt()}] GPU={gpu_name} ({vram_gb:.1f} GiB) src={source_sfield} "
        f"crystal_steps={crystal_steps} pole_steps={pole_steps} tau_bus={bus_score_norm_tau} alpha_jam={jammer_alpha}",
        flush=True,
    )
    _harvest_py_funcs_quiet(max_funcs=250)
    if dev.type == "cuda":
        try:
            preload_open_multilingual_wikimedia(max_per_lang=250)
        except Exception:
            pass
    if not skip_eval_firewall:
        assert_zero_eval_contamination(n_samples=200, seed=20261099)

    rng = random.Random(seed)
    suite = _build_heldout_eval_suite(seed)
    probe_bx = suite["train_probe_bx"][:2, :96].to(dev)

    batch_tiles = 32 if vram_gb >= 45.0 else (16 if vram_gb >= 20.0 else 4)
    eng, trainer, telemetry, attach_diff = _load_crystal_engine_for_deep_polish(
        source_sfield, dev, probe_bx, batch_tiles=batch_tiles
    )
    _, shape_prompts, x1_tgts = build_deterministic_3d_primitives(
        num_points=eng.cfg.point_flow_num_points if eng.point_flow_3d is not None else 128,
        device=dev,
    )

    c0_raw_bpb = _quick_bpb_eval(eng, dev)
    c0_raw_gate = evaluate_semantic_open_gen_gate(eng)
    calib_prompts = sample_stratified_calibration_prompts(seed=seed + 17, n_prompts=64 if dev.type == "cuda" else 16)
    trig_cos_before = _measure_trigger_pairwise_cosine(eng, calib_prompts, dev)

    # Activate `bus_score_norm_tau` + Behrens-Scharf turn-suffix de-jammer!
    eng.cfg.bus_score_norm_tau = float(max(0.0, bus_score_norm_tau))
    eng.head.bus_score_norm_tau = float(max(0.0, bus_score_norm_tau))
    eng.cfg.in_cone_support_weight = float(max(0.0, in_cone_support_weight))
    _ = eng.calibrate_turn_suffix_dejammer_(
        calib_prompts,
        k_jam=k_jam,
        k_signal_protect=min(8, max(2, eng.cfg.d_world // 8)),
        alpha=jammer_alpha,
        batch_size=16 if dev.type == "cuda" else 8,
    )
    trig_cos_after = _measure_trigger_pairwise_cosine(eng, calib_prompts, dev)

    freeze_cut = max(0, int(eng._active_macro_cycles) - max(1, int(top_active_cycles)))
    trainer.freeze_macro_cycles_below = freeze_cut
    lower_ref_codes = _export_lower_cycle_codes_cpu(eng, freeze_cut)

    c0_dejam_bpb = _quick_bpb_eval(eng, dev)
    c0_dejam_gate = evaluate_semantic_open_gen_gate(eng)
    print(
        f"[C0 CALIBRATED {_iso_brt()}] raw_bpb={c0_raw_bpb} -> dejam_bpb={c0_dejam_bpb} | "
        f"trig_cos: {trig_cos_before:.4f} -> {trig_cos_after:.4f} | freeze_below={freeze_cut}/{eng._active_macro_cycles} | "
        f"gate={c0_dejam_gate}",
        flush=True,
    )

    c0_snap = _snapshot_pure_crystal_cpu(eng, trainer)

    # Pre-fill Block-64 V1 nullspace precision shield (`cum_cov_blocks_bf16`) on active top cycle (`0.00e+00` weight drift!)
    _enable_subvoronoi_accumulator_crystal_only_(trainer)
    trainer.e8_lr = 1e-6
    trainer.pole_lr = 0.0
    trainer.scalar_lr = 0.0
    trainer.heal_every = 999999
    n_cov_warm = 8 if dev.type == "cuda" else 2
    for _ in range(n_cov_warm):
        bx_w, mx_w, ooc_w, meta_w = sample_stratified_turn_balanced_batch(
            rng, bsz=8 if dev.type == "cuda" else 4, max_seq_len=min(max_seq, 256)
        )
        _ = trainer.step_batch_(
            bx_w.to(dev),
            out_of_cone_mask=ooc_w.to(dev) if ooc_w is not None else None,
            target_loss_mask=mx_w.to(dev),
            p1_meta=_to_dev_p1_meta(meta_w, dev),
            async_mode=True,
        )
    trainer.consolidate_continual_domain_(nullspace_eps=0.04)
    _restore_pure_crystal_cpu_(eng, trainer, c0_snap, dev)
    _enable_subvoronoi_accumulator_crystal_only_(trainer)

    best_snap = _snapshot_pure_crystal_cpu(eng, trainer)
    # Guard ceiling anchored to the active post-calibration (`c0_dejam_bpb`) regime (`+0.15 BPB` max tolerance)
    # so monotonically improving Phase-1/Phase-2 checkpoints under `tau_bus > 0` / `alpha_jam > 0` are never rejected!
    bpb_guard_ceil = max(float(c0_raw_bpb["mean_bpb"]), float(c0_dejam_bpb["mean_bpb"])) + 0.15
    best_bpb = float(c0_dejam_bpb["mean_bpb"])
    best_gate = int(c0_dejam_gate["gate_score"])
    best_sem = int(c0_dejam_gate["semantic_hits"])
    best_tag = "C0_dejammed"

    scout_fleet = System1CorpusScoutFleet(oversample_factor=2, anchor_fraction=0.25)
    trainer._scout_fleet_ref = scout_fleet

    if bsz <= 0:
        if vram_gb >= 60.0:
            cands = [96, 72, 64, 48]
        elif vram_gb >= 35.0:
            cands = [64, 48, 32]
        elif vram_gb >= 20.0:
            cands = [16, 12]
            max_seq = min(max_seq, 320)
        else:
            cands = [4]
            max_seq = min(max_seq, 160)
        bsz = _autotune_surgical_bsz(eng, trainer, scout_fleet, cands, max_seq, dev, vram_gb, best_snap)
    else:
        _enable_subvoronoi_accumulator_crystal_only_(trainer)

    # Unconditionally zero optimizer velocity & step counters before Phase 1 (even when `bsz > 0`)!
    trainer.step_count = 0
    for upd_u in trainer.e8_updaters.values():
        upd_u.step_count = 0
        if hasattr(upd_u, "cov_blocks_bf16") and upd_u.cov_blocks_bf16 is not None:
            upd_u.cov_blocks_bf16.zero_()
        if hasattr(upd_u, "mom_q") and upd_u.mom_q is not None:
            upd_u.mom_q.zero_()
        if hasattr(upd_u, "mom_sc_f16") and upd_u.mom_sc_f16 is not None:
            upd_u.mom_sc_f16.zero_()
    for pu_u in trainer.pole_updaters.values():
        pu_u.vel.zero_()
        if getattr(pu_u, "curv_blocks_bf16", None) is not None:
            pu_u.curv_blocks_bf16.zero_()

    _clear_cuda_phase_cache(dev)
    print(f"[ACTIVE SURGICAL ENVELOPE {_iso_brt()}] bsz={bsz} max_seq={max_seq} freeze_below={freeze_cut}", flush=True)

    init_codes = export_flat_e8_codes_cpu(eng)
    prev_codes = init_codes
    obs_step = int(start_obs_step)

    def _is_pareto_better(m_bpb: float, g_sc: int, s_hits: int) -> bool:
        if m_bpb > bpb_guard_ceil:
            return False
        cur_key = (g_sc, s_hits, -round(m_bpb, 4))
        best_key = (best_gate, best_sem, -round(best_bpb, 4))
        return cur_key > best_key

    def _emit_obs(stage_lbl: str, extra: Dict[str, Any], s_per_step: float) -> None:
        nonlocal prev_codes, obs_step
        fr, prev_codes, _ = export_real_crystal_frame(
            eng,
            step_idx=obs_step,
            stage_name=stage_lbl,
            probe_bx=probe_bx,
            shape_prompt=shape_prompts[0],
            telemetry=telemetry,
            trainer=None,
            extra_metrics=extra,
            prev_codes_flat=prev_codes,
            init_codes_flat=init_codes,
        )
        save_crystal_timeline_frame(timeline_path, fr)
        _atomic_json(
            hb_path,
            {
                "updated_at": _iso_brt(),
                "gpu": gpu_name,
                "global_step": obs_step,
                "stage": stage_lbl,
                "bsz": bsz,
                "max_seq": max_seq,
                "loss_cap": float(extra.get("pt_bpb", 0.0)),
                "s_per_step": round(s_per_step, 3),
                "bytes_per_s": round((bsz * max_seq) / max(1e-3, s_per_step), 1) if s_per_step > 0 else 0.0,
                "vram_mb": round(_vram_mb(dev), 1),
            },
        )
        obs_step += 1

    # ------------------------------------------------------------------
    # Phase 1: Surgical Top-Cycle (`Cycle M-1 + ExtraBus[-1] + MoS + Head`) `crystal_only` Co-Adaptation
    # ------------------------------------------------------------------
    base_e8_lr = (2.2e-3 if bsz >= 48 else 1.5e-3) * float(lr_scale)
    base_pole_lr = (4.2e-3 if bsz >= 48 else 3.0e-3) * float(lr_scale)
    base_sc_lr = (1.6e-3 if bsz >= 48 else 1.1e-3) * float(lr_scale)
    trainer.heal_every = 8

    p1_checkpoints: List[Dict[str, Any]] = []
    t_win = time.perf_counter()
    for step in range(1, crystal_steps + 1):
        cos_w = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * float(step - 1) / float(max(1, crystal_steps))))
        trainer.e8_lr = base_e8_lr * cos_w
        trainer.pole_lr = base_pole_lr * cos_w
        trainer.scalar_lr = base_sc_lr * cos_w

        bx_c, mx_c, ooc_c, meta_c = sample_stratified_turn_balanced_batch(rng, bsz=bsz * 2, max_seq_len=max_seq)
        bx_cd = bx_c.to(dev, non_blocking=True)
        mx_cd = mx_c.to(dev, non_blocking=True)
        ooc_cd = ooc_c.to(dev, non_blocking=True) if ooc_c is not None else None
        meta_cd = _to_dev_p1_meta(meta_c, dev)
        idx_sel, _ = scout_fleet.select_frontier_indices(
            eng,
            bx_cd,
            bsz,
            candidate_loss_mask=mx_cd,
            sync_telemetry=(step % max(1, eval_every) == 0),
            pair_concept_ids=meta_cd.concept_ids if meta_cd is not None else None,
        )
        m_step = trainer.step_batch_(
            bx_cd[idx_sel],
            out_of_cone_mask=ooc_cd[idx_sel] if ooc_cd is not None else None,
            target_loss_mask=mx_cd[idx_sel],
            p1_meta=slice_p1_meta(meta_cd, idx_sel),
            async_mode=True,
        )

        if (step % max(1, eval_every) == 0) or (step == crystal_steps):
            _sync_dev(dev)
            dt_s = (time.perf_counter() - t_win) / float(max(1, step % eval_every or eval_every))
            m_fl = m_step.flush_host() if hasattr(m_step, "flush_host") else dict(m_step)
            bpb_s = _quick_bpb_eval(eng, dev)
            gt_s = evaluate_semantic_open_gen_gate(eng)
            m_bpb = float(bpb_s["mean_bpb"])
            g_sc = int(gt_s["gate_score"])
            s_hits = int(gt_s["semantic_hits"])
            is_best = _is_pareto_better(m_bpb, g_sc, s_hits)
            if is_best:
                best_bpb = m_bpb
                best_gate = g_sc
                best_sem = s_hits
                best_snap = _snapshot_pure_crystal_cpu(eng, trainer)
                best_tag = f"P1_c5_mos_step_{step}"
                torch.save(best_snap, out_dir / "best_surgical_r5_snap.pt")

            rec_p1 = {
                "step": step,
                "s_per_step": round(dt_s, 3),
                "loss_cap": round(float(m_fl.get("loss_cap", 0.0)), 5),
                "is_new_best": is_best,
                **bpb_s,
                **gt_s,
            }
            p1_checkpoints.append(rec_p1)
            _emit_obs(
                f"R5 Cirúrgica C5+MoS ({step}/{crystal_steps} | {m_bpb:.4f} BPB | gate={g_sc}/6 sem={s_hits})",
                {"pt_bpb": bpb_s["pt_bpb"], "en_bpb": bpb_s["en_bpb"], "mean_bpb": m_bpb},
                dt_s,
            )
            print(
                f"[R5 P1 {step:3d}/{crystal_steps} | {dt_s:.2f}s/st] {bpb_s} | gate={g_sc}/6 sem={s_hits} "
                f"ded={gt_s['sample_deduction_pt']!r} {'★ BEST' if is_best else ''}",
                flush=True,
            )
            t_win = time.perf_counter()

    _restore_pure_crystal_cpu_(eng, trainer, best_snap, dev)
    _clear_subvoronoi_accumulator_zero_shock_(trainer)
    _clear_cuda_phase_cache(dev)

    # ------------------------------------------------------------------
    # Phase 2: Locked-Crystal Head + MoS Pole Polish (`e8_lr = 0.0`, `freeze_macro_cycles_below = M`)
    # ------------------------------------------------------------------
    trainer.freeze_macro_cycles_below = int(eng._active_macro_cycles)
    trainer.e8_lr = 0.0
    pole_eval_every = max(1, min(20, max(1, pole_steps // 4)))
    t_p2 = time.perf_counter()
    for p_step in range(1, pole_steps + 1):
        cw_p = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * float(p_step - 1) / float(max(1, pole_steps))))
        trainer.pole_lr = (2.8e-3 if bsz >= 48 else 2.2e-3) * float(lr_scale) * cw_p
        trainer.scalar_lr = (1.0e-3 if bsz >= 48 else 8.0e-4) * float(lr_scale) * cw_p
        bx_p, mx_p, ooc_p, meta_p = sample_stratified_turn_balanced_batch(rng, bsz=bsz, max_seq_len=max_seq)
        _ = trainer.step_batch_(
            bx_p.to(dev, non_blocking=True),
            out_of_cone_mask=ooc_p.to(dev, non_blocking=True) if ooc_p is not None else None,
            target_loss_mask=mx_p.to(dev, non_blocking=True),
            p1_meta=_to_dev_p1_meta(meta_p, dev),
            async_mode=True,
        )
        if (p_step % pole_eval_every == 0) or (p_step == pole_steps):
            _sync_dev(dev)
            bpb_p2 = _quick_bpb_eval(eng, dev)
            gt_p2 = evaluate_semantic_open_gen_gate(eng)
            m_p2 = float(bpb_p2["mean_bpb"])
            g_p2 = int(gt_p2["gate_score"])
            s_p2 = int(gt_p2["semantic_hits"])
            is_best_p2 = _is_pareto_better(m_p2, g_p2, s_p2)
            if is_best_p2:
                best_bpb = m_p2
                best_gate = g_p2
                best_sem = s_p2
                best_snap = _snapshot_pure_crystal_cpu(eng, trainer)
                best_tag = f"P2_locked_poles_{p_step}"
            print(
                f"[R5 P2 {p_step:3d}/{pole_steps}] {bpb_p2} | gate={g_p2}/6 sem={s_p2} "
                f"ded={gt_p2['sample_deduction_pt']!r} {'★ BEST' if is_best_p2 else ''}",
                flush=True,
            )

    _restore_pure_crystal_cpu_(eng, trainer, best_snap, dev)
    _clear_subvoronoi_accumulator_zero_shock_(trainer)
    _sync_dev(dev)

    # Verify frozen lower cycles `0 .. freeze_cut - 1` suffered ZERO code flips!
    lower_flips = _count_lower_cycle_flips(eng, lower_ref_codes)
    assert lower_flips == 0, f"Frozen lower macro-cycles suffered {lower_flips} unexpected E8 code flips!"

    # ------------------------------------------------------------------
    # Phase 3: PointScarFlow 3D Polish + Cold `0-ULP` `mmap + CRC32 + SCache O(1)` Verification
    # ------------------------------------------------------------------
    pf = eng.point_flow_3d
    pf_bytes = 0
    pf_scar_path = out_dir / "pointflow_cond_pole_g4_deep.scar"
    if pf is not None and pf_steps > 0:
        pf.enable_subvoronoi_plasticity_()
        zw_f = _extract_chat_z_world_batch(eng, shape_prompts, dev, apply_golden_slice=True)
        for pf_i in range(pf_steps):
            cw_pf = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * float(pf_i) / float(max(1, pf_steps))))
            pf.learn_step_no_grad(
                x1_tgts,
                zw_f,
                e8_lr=1.2e-2 * cw_pf,
                pole_lr=1.6e-2 * cw_pf,
                scalar_lr=3.5e-3,
                heal_every=5,
                async_mode=True,
            )
        pf.anneal_to_crystal_only_(decay_alpha=1.0)
        _sync_dev(dev)
        pf_bytes = int(pf.export_e8_scar("cond_pole_e8", pf_scar_path))

    eng.eval()
    pre_export_scores = eng.forward_sequence(probe_bx, record_inversion_trace=False)["scores"].detach().clone()
    sfield_bytes = int(eng.save_packed_scar_container(r5_sfield_path))
    shutil.copy2(r5_sfield_path, deep_sfield_path)
    shutil.copy2(r5_sfield_path, out_dir / "scarfield_v11_2_progressive_crystal.sfield.scar")
    shutil.copy2(r5_sfield_path, out_dir / "scarfield_v11_2_overnight_a100.sfield.scar")

    eng_mm, ct_mm = ScarFieldEngine.load_packed_scar_mmap(r5_sfield_path, verify_crc=True)
    eng_mm = eng_mm.to(dev).eval()
    bus_list_mm = [eng_mm.bus] + (list(eng_mm.extra_buses) if eng_mm.extra_buses is not None else [])
    for b_mod in bus_list_mm:
        u_st = getattr(b_mod, "uscar_store", None)
        if u_st is not None:
            for c_u in u_st.cartridges.values():
                c_u.pole_world = c_u.pole_world.to(dev)
                c_u.a_proj = c_u.a_proj.to(dev)
                c_u.b_value = c_u.b_value.to(dev)
            u_st._stiefel_world_bridges = {k: v.to(dev) for k, v in u_st._stiefel_world_bridges.items()}
            u_st._stiefel_bus_bridges = {k: v.to(dev) for k, v in u_st._stiefel_bus_bridges.items()}
        ob_p = getattr(b_mod, "_oblique_projector", None)
        if ob_p is not None:
            for attr_o in ("basis_u_j", "dual_u_tilde_j", "signal_basis_u_s"):
                tv_o = getattr(ob_p, attr_o, None)
                if isinstance(tv_o, torch.Tensor):
                    setattr(ob_p, attr_o, tv_o.to(dev))

    post_export_scores = eng_mm.forward_sequence(probe_bx, record_inversion_trace=False)["scores"].detach()
    exp_diff = float((pre_export_scores - post_export_scores).abs().max().cpu())
    exp_cos = float(
        torch.nn.functional.cosine_similarity(
            pre_export_scores.reshape(1, -1).float(), post_export_scores.reshape(1, -1).float()
        ).cpu()
    )
    assert exp_diff <= 1e-5, f"Cold mmap parity drift {exp_diff:.3e} > 1e-5!"

    with tempfile.TemporaryDirectory() as td:
        tampered = Path(td) / "tampered.sfield.scar"
        shutil.copy2(r5_sfield_path, tampered)
        raw_b = bytearray(tampered.read_bytes())
        raw_b[-16] ^= 0x01
        tampered.write_bytes(bytes(raw_b))
        crc_rejected = False
        try:
            ScarFieldEngine.load_packed_scar_mmap(tampered, verify_crc=True)
        except ValueError:
            crc_rejected = True
        assert crc_rejected, "CRC32 tamper check failed to reject corrupted container!"

    t_o1_list = (64, 256, 1024, 2048) if dev.type == "cuda" else (64, 192)
    scache_o1 = _measure_scache_o1_bytes(eng_mm, dev, t_list=t_o1_list)
    assert scache_o1["delta_bytes"] == 0, f"SCache O(1) violated: {scache_o1}"

    mm_eval = _run_full_eval_snapshot(eng_mm, dev, suite, shape_prompts, x1_tgts)
    mm_iq = evaluate_crystal_open_generation(eng_mm, max_new_bytes=96 if dev.type == "cuda" else 48)
    mm_sem_gate = evaluate_semantic_open_gen_gate(eng_mm, max_new_bytes=64 if dev.type == "cuda" else 48)
    ct_mm.close()

    _emit_obs(
        f"R5 Final .sfield.scar ({best_tag} | {best_bpb:.4f} BPB | gate={mm_sem_gate['gate_score']}/6 sem={mm_sem_gate['semantic_hits']})",
        {
            "sfield_bytes": sfield_bytes,
            "pt_bpb": mm_eval["heldout_prose_pt"]["bpb_strict_1e3"],
            "en_bpb": mm_eval["heldout_prose_en"]["bpb_strict_1e3"],
            "chamfer_3d": mm_eval["pointflow_chamfer_l2"]["mean"] if "pointflow_chamfer_l2" in mm_eval else 0.0,
            "export_cos": round(exp_cos, 6),
        },
        0.0,
    )

    for s in mm_iq["samples"]:
        print(f"  -> [{s['tag']:12s}] abs={s['abstained_0x00']} n={s['bytes']:2d} reply={s['reply']!r}", flush=True)

    report = {
        "completed_at_brt": _iso_brt(),
        "gpu": gpu_name,
        "vram_total_gib": round(vram_gb, 2),
        "vram_peak_mb": round(_vram_mb(dev), 1),
        "vram_stats": _vram_stats_dict(dev),
        "wall_minutes": round((time.perf_counter() - t0) / 60.0, 2),
        "source_sfield": str(source_sfield),
        "attach_score_diff": attach_diff,
        "bsz": bsz,
        "max_seq": max_seq,
        "freeze_macro_cycles_below": freeze_cut,
        "lower_cycles_code_flips": lower_flips,
        "bus_score_norm_tau": float(eng.cfg.bus_score_norm_tau),
        "world_jammer_alpha": float(eng.cfg.world_jammer_alpha),
        "trigger_pairwise_cos_before": trig_cos_before,
        "trigger_pairwise_cos_after": trig_cos_after,
        "winning_crystal_stage": best_tag,
        "sfield_scar_bytes": sfield_bytes,
        "pointflow_scar_bytes": pf_bytes,
        "export_parity": {
            "max_abs_score_diff": exp_diff,
            "cosine_similarity": exp_cos,
            "crc32_tamper_rejected": crc_rejected,
            "scache_o1_mmap": scache_o1,
        },
        "c0_raw_crystal": c0_raw_bpb,
        "c0_dejammed_crystal": c0_dejam_bpb,
        "p1_checkpoints": p1_checkpoints,
        "final_semantic_gate": mm_sem_gate,
        "final_mmap_crystal_eval": mm_eval,
        "final_mmap_open_generation": mm_iq,
    }
    _atomic_json(out_dir / "g4_deep_crystal_report.json", report)
    _atomic_json(out_dir / "surgical_round5_report.json", report)
    print(
        f"[SURGICAL R5 COMPLETE {_iso_brt()}] wall={report['wall_minutes']} min | stage={best_tag} | "
        f"PT_BPB={mm_eval['heldout_prose_pt']['bpb_strict_1e3']} EN_BPB={mm_eval['heldout_prose_en']['bpb_strict_1e3']} "
        f"gate={mm_sem_gate['gate_score']}/6 sem={mm_sem_gate['semantic_hits']} flips_0_to_{freeze_cut-1}={lower_flips} exp_diff={exp_diff:.2e}",
        flush=True,
    )
    return report


def _run_local_d64_smoke() -> int:
    """Zero-OOM `< 150 MB` `D=64` end-to-end smoke test of the entire surgical pipeline on local CPU/MPS."""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        cfg = ScarFieldConfig(
            d_form=64,
            d_world=64,
            d_bus=64,
            d_key=32,
            num_subspaces=4,
            num_macro_cycles=2,
            enable_multihop_buses=True,
            enable_reversible_harmonic_mixer=True,
            mixer_block_size=32,
            mixer_block_rank=4,
            biorth_slots=8,
            biorth_buckets=2,
            enable_point_flow_3d=True,
            point_flow_num_points=64,
            point_flow_num_poles=8,
            point_flow_d_point=64,
        )
        with torch.no_grad():
            eng0 = ScarFieldEngine(cfg)
            bank = MoSGeodesicDomainBank(d_form=64, d_world=64, d_bus=64, top_k=2)
            for dom in ("code", "science"):
                bank.register_specialist(dom, scar_rank=4)
            eng0.mos_domain_bank = bank
            eng0.freeze_to_packed_e8()
            src_sf = td_p / "seed_d64.sfield.scar"
            eng0.save_packed_scar_container(src_sf)
            del eng0
            gc.collect()
            rep = run_surgical_c5_mos_head_polish(
                source_sfield=src_sf,
                out_dir=td_p / "out",
                bsz=4,
                max_seq=144,
                crystal_steps=4,
                eval_every=2,
                pole_steps=2,
                pf_steps=2,
                top_active_cycles=1,
                skip_eval_firewall=True,
            )
            assert rep["lower_cycles_code_flips"] == 0
            assert rep["export_parity"]["max_abs_score_diff"] <= 1e-5
            assert rep["export_parity"]["scache_o1_mmap"]["delta_bytes"] == 0
            print("[LOCAL D=64 SMOKE PASSED] Zero-OOM, 0 lower-cycle flips, 0-ULP mmap parity!", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--source-sfield",
        type=Path,
        default=Path("/content/out_overnight/scarfield_v11_2_g4_deep_crystal.sfield.scar"),
    )
    ap.add_argument("--out-dir", type=Path, default=Path("/content/out_overnight"))
    ap.add_argument("--bsz", type=int, default=0)
    ap.add_argument("--max-seq", type=int, default=384)
    ap.add_argument("--crystal-steps", type=int, default=220)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--pole-steps", type=int, default=80)
    ap.add_argument("--pf-steps", type=int, default=80)
    ap.add_argument("--top-active-cycles", type=int, default=1)
    ap.add_argument("--bus-score-norm-tau", type=float, default=0.12)
    ap.add_argument("--k-jam", type=int, default=2)
    ap.add_argument("--jammer-alpha", type=float, default=0.68)
    ap.add_argument("--in-cone-support-weight", type=float, default=0.20)
    ap.add_argument("--lr-scale", type=float, default=1.0)
    ap.add_argument("--start-obs-step", type=int, default=639)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--smoke-local-d64", action="store_true")
    args = ap.parse_args()

    with torch.no_grad():
        if args.smoke_local_d64:
            return _run_local_d64_smoke()
        run_surgical_c5_mos_head_polish(
            source_sfield=args.source_sfield,
            out_dir=args.out_dir,
            bsz=args.bsz,
            max_seq=args.max_seq,
            crystal_steps=args.crystal_steps,
            eval_every=args.eval_every,
            pole_steps=args.pole_steps,
            pf_steps=args.pf_steps,
            top_active_cycles=args.top_active_cycles,
            bus_score_norm_tau=args.bus_score_norm_tau,
            k_jam=args.k_jam,
            jammer_alpha=args.jammer_alpha,
            in_cone_support_weight=args.in_cone_support_weight,
            lr_scale=args.lr_scale,
            start_obs_step=args.start_obs_step,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

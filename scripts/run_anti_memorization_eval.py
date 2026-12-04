#!/usr/bin/env python3
"""CLI Runner for the Zero-Memorization Intelligence & Causal Integrity Audit (`ScarField v10`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scar_field import ScarFieldEngine, expand_scarfield_geodesic_isometry
from scar_field.anti_memorization_eval import evaluate_anti_memorization_intelligence
from scar_field.sovereign_v9_3_corpus import build_sovereign_v9_3_qa_pool
from scar_field.tabula_rasa_v10_curriculum import sample_raw_pairs_for_audit


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Zero-Memorization Intelligence Audit on a .sfield.scar checkpoint")
    ap.add_argument(
        "--scar",
        type=str,
        default=str(Path("/tmp/scar_outputs/scarfield_v11_1_harmonic_tabula_rasa/scarfield_v11_1_harmonic.sfield.scar")),
    )
    ap.add_argument(
        "--out",
        type=str,
        default=str(Path("/tmp/scar_outputs/scar_field_anti_memorization_audit.json")),
    )
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    scar_p = Path(args.scar)
    assert scar_p.exists(), f"Missing `{scar_p}`"

    qa_pairs, _ = build_sovereign_v9_3_qa_pool(REPO_ROOT)
    v10_pairs = sample_raw_pairs_for_audit(seed=20261099, n_samples=1500)
    train_ans = [a for _, _, a in qa_pairs] + [a for _, _, a in v10_pairs]

    # Expanded FP32 on Apple AMX CPU avoids Metal per-byte IPC latency (`~10x` faster than MPS for batch=1 step loops!)
    dev = torch.device("cpu")
    mm, ct = ScarFieldEngine.load_packed_scar_mmap(scar_p)
    if scar_p.stat().st_size < 20 * 1024 * 1024:
        eng = expand_scarfield_geodesic_isometry(mm, mm.cfg).to(dev).eval()
        ct.close()
    else:
        eng = mm.eval()

    res = evaluate_anti_memorization_intelligence(eng, training_answers_corpus=train_ans, device=dev, quick_mode=bool(args.quick))
    if dev.type != "mps":
        ct.close()

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    p = res["train_vs_step_causal_parity"]
    print(f"[ANTI-MEMORIZATION AUDIT] `{scar_p.name}` on `{dev}`:")
    print(f"  Genuine Intelligence Score : {res['genuine_intelligence_score']*100:.2f}%")
    print(f"  Nonce-World Deduction Acc  : {res['nonce_world_deduction_acc']*100:.2f}%")
    print(f"  Compositional State Acc    : {res['compositional_state_acc']*100:.2f}%")
    print(f"  Unseen Code Property Acc   : {res['unseen_code_property_acc']*100:.2f}%")
    print(f"  Nonce Epistemic Abstention : {res['nonce_epistemic_abstention_acc']*100:.2f}%")
    print(f"  Multi-Source Splices Caught: {res['multi_source_splice_failures']}")
    print(
        f"  Train vs Step Parity Cos   : overall={p['overall_score_cosine']:.6f} | "
        f"0..127={p['bytes_0_to_127_cosine']:.6f} | 128+={p['bytes_128_plus_cosine']:.6f} | "
        f"biorth_writes={p['step_byte_biorth_writes_count']}/{p['sequence_len_bytes']} ({p['biorth_write_density_pct']:.1f}%)"
    )


if __name__ == "__main__":
    main()

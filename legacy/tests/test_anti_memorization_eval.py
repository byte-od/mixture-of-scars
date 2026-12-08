"""Unit Tests for the Zero-Memorization Intelligence & Stitch Detection Suite (`anti_memorization_eval.py`)."""

from __future__ import annotations

import torch

from scar_field import ScarFieldConfig, ScarFieldEngine
from scar_field.anti_memorization_eval import (
    audit_step_vs_sequence_parity,
    build_compositional_tasks,
    build_nonce_world_tasks,
    build_unseen_code_property_tasks,
    detect_memorization_and_stitching,
    evaluate_anti_memorization_intelligence,
)


def test_stitch_detector_catches_exact_user_reported_rocket_scache_splice() -> None:
    """Verifies `detect_memorization_and_stitching` catches BOTH verbatim copies AND the exact live Jarvis splice!"""
    training_corpus = [
        "Esculpindo a espaçonave orbital em 1.024 pontos 3D: a fuselagem combina escudo térmico, controle de atitude e propulsores de Laval regidos pela equação de foguete de Tsiolkovsky no vácuo.",
        "O PointScarFlow v1.0 esculpe 1.024 pontos 3D contínuos em 4 passos de Euler de Transporte Óptimo em 12 shaders WGSL diretamente a partir do estado semântico h_world.",
        "O Scar-Cache O(1) combina uma matriz rápida Kalman-Scar com 512 slots biortogonais que cancelam interferência oblíqua com gasto fixo de memória.",
    ]

    # 1. Exact user-reported spliced output from Jarvis (`Rocket` + `PointScarFlow` + `SCache`)
    spliced_reply = (
        "Esculpindo a espaçonave orbital em 1.024 pontos 3D: a fuselagem combina escudo térmico, "
        "controle de atitude e propulsores de Laval regidos pela equação de foguete de Transporte Óptimo em 12 "
        "guando o deferença exata de equivalência oblíqua com gasto fix"
    )
    rep_splice = detect_memorization_and_stitching(spliced_reply, training_corpus)
    assert rep_splice.is_multi_source_splice is True
    assert rep_splice.distinct_training_sources_matched >= 2

    # 2. Verbatim lookup copy
    rep_copy = detect_memorization_and_stitching(training_corpus[0], training_corpus)
    assert rep_copy.is_memorized_copy is True

    # 3. Genuine novel compositional sentence
    novel_reply = "A amostra Zorblax-42 emite pulso azul quando resfriada abaixo do limiar crítico."
    rep_novel = detect_memorization_and_stitching(novel_reply, training_corpus)
    assert rep_novel.is_memorized_copy is False
    assert rep_novel.is_multi_source_splice is False


def test_procedural_nonce_and_code_property_suites_are_deterministic_and_executable() -> None:
    nonce = build_nonce_world_tasks(seed=42, n_tasks=4)
    assert len(nonce) == 4
    assert all(t["expected_substr"] != t["forbidden_distractor"] for t in nonce)

    comp = build_compositional_tasks(seed=42, n_tasks=4)
    assert len(comp) == 4

    code_tasks = build_unseen_code_property_tasks()
    assert len(code_tasks) == 4
    # Verify reference implementations pass the randomized property checks
    ref_solutions = {
        "code_clamp_values": "def clamp_values(xs, lo, hi):\n    return [max(lo, min(hi, x)) for x in xs]\n",
        "code_running_sum": "def running_sum(xs):\n    out, s = [], 0\n    for x in xs:\n        s += x\n        out.append(s)\n    return out\n",
        "code_count_vowels": "def contar_vogais(s):\n    return sum(1 for c in s.lower() if c in 'aeiou')\n",
        "code_dot_plus_bias": "def dot_plus_bias(a, b, bias):\n    return sum(x * y for x, y in zip(a, b)) + bias\n",
    }
    for task in code_tasks:
        ns: dict = {}
        exec(ref_solutions[task["id"]], ns, ns)
        exec(task["property_check"], ns, ns)


def test_anti_memorization_harness_runs_end_to_end_on_tiny_engine() -> None:
    torch.manual_seed(7)
    cfg = ScarFieldConfig(
        vocab_size=256, d_form=64, d_world=64, d_bus=64, d_key=32, num_subspaces=4,
        ring_len=16, repulsive_len=6, base_rank=4, num_scars=8, s1_steps=1, s2_steps=2,
        wy_chunk_size=16, wave_lags=(1, 2, 4), num_macro_cycles=1,
        biorth_slots=16, biorth_buckets=4, biorth_lambda=0.04, enable_biorth_uscar=True,
    )
    eng = ScarFieldEngine(cfg).eval()
    parity = audit_step_vs_sequence_parity(eng)
    assert "overall_score_cosine" in parity
    res = evaluate_anti_memorization_intelligence(eng, quick_mode=True)
    # Untrained engine must score 0.0 on genuine intelligence (cannot game via 0x00 abstention!)
    assert res["genuine_intelligence_score"] == 0.0

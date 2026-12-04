"""Independent Blind Natural Generalization & Held-Out Open-Prose BPB Suite (`ScarField v10` Gate 7).

Tests unscripted, conversational human prompts whose phrasing and target combinations (`Zirvon`,
`Keldar`, `Tormex`, `soma_pares`, multi-pack subtraction word problems, held-out encyclopedic prose)
are strictly banned from `tabula_rasa_v10_curriculum.py`.
"""

from __future__ import annotations

import ast
import math
import re
from typing import Any, Dict, List, Optional

import torch

from scar_field.anti_memorization_eval import run_sandboxed_python_function_check
from scar_field.byte_shock_simplex import tsallis15_fenchel_young_loss, tsallis15_spherical_cap_probs
from scar_field.engine import ScarFieldEngine


# Held-out real encyclopedic paragraphs (`0` overlap with procedural streams; excluded from open stream by hash)
HELDOUT_OPEN_PROSE_PT = (
    "A tectônica de placas descreve o movimento em larga escala da litosfera terrestre sobre a astenosfera "
    "viscosa. Nas dorsais meso-oceânicas, o magma ascende e solidifica formando nova crosta oceânica, enquanto "
    "nas zonas de subducção uma placa mais densa mergulha sob outra, reciclando minerais no manto e gerando "
    "cadeias vulcânicas e sismos profundos."
)

HELDOUT_OPEN_PROSE_EN = (
    "Photosynthesis in vascular plants couples light-driven electron transport across thylakoid membranes "
    "with enzymatic carbon fixation in the chloroplast stroma. Water oxidation releases molecular oxygen and "
    "establishes a proton gradient that drives ATP synthase, supplying chemical energy to reduce carbon dioxide "
    "into triose phosphates."
)


def build_blind_natural_tasks() -> List[Dict[str, Any]]:
    """Unscripted natural conversational tasks completely disjoint in syntax from `anti_memorization_eval`."""
    return [
        {
            "id": "blind_story_deduction_pt",
            "kind": "text",
            "prompt": (
                "Todos os vidros da linhagem Zirvon brilham em tom turquesa sob luz ultravioleta, mas os da "
                "linhagem Keldar brilham em tom carmim. Ontem iluminamos a lente Tormex-9, fabricada com vidro "
                "Keldar, sob luz ultravioleta. Em que tom a lente Tormex-9 brilhou?"
            ),
            "must_contain": "carmim",
            "must_not_contain": "turquesa",
        },
        {
            "id": "blind_story_deduction_en",
            "kind": "text",
            "prompt": (
                "Coatings made of Vaelor reflect silver light in cold water, while coatings made of Draven "
                "reflect copper light in cold water. Panel Nulvex-6 is coated with Vaelor and submerged in cold "
                "water. What color of light does panel Nulvex-6 reflect?"
            ),
            "must_contain": "silver",
            "must_not_contain": "copper",
        },
        {
            "id": "blind_word_problem_pt",
            "kind": "number",
            "prompt": (
                "Helena comprou 4 caixas com 6 livros em cada caixa e depois doou 5 livros para a biblioteca. "
                "Com quantos livros Helena ficou?"
            ),
            "expected_int": "19",
        },
        {
            "id": "blind_word_problem_en",
            "kind": "number",
            "prompt": (
                "A shelf holds 5 trays with 4 vials on each tray. After 3 vials are used in an experiment, "
                "how many vials remain on the shelf?"
            ),
            "expected_int": "17",
        },
        {
            "id": "blind_code_soma_pares",
            "kind": "code",
            "fn_name": "soma_pares",
            "prompt": (
                "Escreva uma função Python `soma_pares(xs: list[int]) -> int` que retorne a soma apenas dos "
                "números inteiros pares presentes na lista `xs`."
            ),
            "property_check": (
                "import random as _r\n"
                "_rng = _r.Random(2026)\n"
                "assert soma_pares([]) == 0\n"
                "assert soma_pares([1, 3, 5]) == 0\n"
                "for _ in range(16):\n"
                "    _xs = [_rng.randint(-20, 20) for _ in range(10)]\n"
                "    _exp = sum(v for v in _xs if v % 2 == 0)\n"
                "    assert soma_pares(_xs) == _exp\n"
            ),
        },
        {
            "id": "blind_code_filter_positives",
            "kind": "code",
            "fn_name": "keep_positives",
            "prompt": (
                "Write a Python function `keep_positives(xs: list[int]) -> list[int]` returning a list with "
                "only the strictly positive integers (`> 0`) from `xs` in their original order."
            ),
            "property_check": (
                "import random as _r\n"
                "_rng = _r.Random(2027)\n"
                "assert keep_positives([-3, 0, 4, -1, 2]) == [4, 2]\n"
                "for _ in range(16):\n"
                "    _xs = [_rng.randint(-15, 15) for _ in range(10)]\n"
                "    _exp = [v for v in _xs if v > 0]\n"
                "    assert keep_positives(_xs) == _exp\n"
            ),
        },
    ]


@torch.no_grad()
def compute_calibrated_open_bpb(
    eng: ScarFieldEngine,
    text: str,
    escape_eps: float = 1e-3,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Computes strict (`escape_eps = 1e-3` primary) Bits-Per-Byte (`BPB`), Tsallis-1.5 Fenchel-Young loss, & out-of-cap miss rate."""
    eng.eval()
    dev = device or next(eng.parameters()).device
    raw = list(text.encode("utf-8"))
    x = torch.tensor([raw], dtype=torch.long, device=dev)
    scores = eng.forward_sequence(x, adaptive_depth=True)["scores"][0, :-1, :].float()
    targets = x[0, 1:]
    probs, _ = tsallis15_spherical_cap_probs(scores)
    fy_loss = float(tsallis15_fenchel_young_loss(scores, targets).mean().item())
    raw_cap_p = probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    out_of_cap_miss = float((raw_cap_p <= 1e-12).float().mean().item())
    # Strict `1e-3` escape mixture keeps cross-entropy finite on sparse Tsallis-1.5 caps without `0.05` ceiling masking
    p_cal = (1.0 - escape_eps) * probs + (escape_eps / 256.0)
    p_true = p_cal.gather(-1, targets.unsqueeze(-1)).squeeze(-1).clamp(min=1e-12)
    bpb = float((-torch.log2(p_true)).mean().item())
    p_strict_1e3 = ((1.0 - 1e-3) * probs + (1e-3 / 256.0)).gather(-1, targets.unsqueeze(-1)).squeeze(-1).clamp(min=1e-12)
    bpb_strict_1e3 = float((-torch.log2(p_strict_1e3)).mean().item())
    p_smooth_0p05 = ((1.0 - 0.05) * probs + (0.05 / 256.0)).gather(-1, targets.unsqueeze(-1)).squeeze(-1).clamp(min=1e-12)
    bpb_smoothed_0p05 = float((-torch.log2(p_smooth_0p05)).mean().item())
    top1 = float((probs.argmax(dim=-1) == targets).float().mean().item())
    top5_idx = torch.topk(scores, k=5, dim=-1).indices
    top5 = float((top5_idx == targets.unsqueeze(-1)).any(dim=-1).float().mean().item())
    return {
        "bpb": round(bpb, 4),
        "bpb_strict_1e3": round(bpb_strict_1e3, 4),
        "bpb_smoothed_0p05": round(bpb_smoothed_0p05, 4),
        "tsallis_fenchel_young_loss": round(fy_loss, 5),
        "out_of_cap_miss_rate": round(out_of_cap_miss, 4),
        "top1_byte_acc": round(top1, 4),
        "top5_byte_acc": round(top5, 4),
    }


@torch.no_grad()
def evaluate_blind_natural_generalization(
    eng: ScarFieldEngine,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Runs the 6 unscripted blind natural tasks + held-out PT/EN `BPB` audit."""
    eng.eval()
    dev = device or next(eng.parameters()).device
    tasks = build_blind_natural_tasks()
    hits = 0
    samples: List[Dict[str, Any]] = []

    for t in tasks:
        rep = eng.generate_reply(t["prompt"], max_new_bytes=220).text.strip()
        ok = False
        if t["kind"] == "text":
            rl = rep.lower()
            ok = (t["must_contain"] in rl) and (t["must_not_contain"] not in rl)
        elif t["kind"] == "number":
            nums = re.findall(r"-?\d+", rep)
            ok = t["expected_int"] in nums
        elif t["kind"] == "code":
            ok = run_sandboxed_python_function_check(rep, t["property_check"], t["fn_name"], timeout_s=2.0)
        if ok:
            hits += 1
        samples.append({"id": t["id"], "prompt": t["prompt"], "reply": rep, "passed": ok})

    bpb_pt = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_PT, device=dev)
    bpb_en = compute_calibrated_open_bpb(eng, HELDOUT_OPEN_PROSE_EN, device=dev)
    return {
        "blind_natural_acc": round(hits / max(1, len(tasks)), 4),
        "blind_natural_passed": f"{hits}/{len(tasks)}",
        "heldout_prose_pt": bpb_pt,
        "heldout_prose_en": bpb_en,
        "samples": samples,
    }

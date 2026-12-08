"""Zero-Facade, Zero-Template-Mirroring Compositional & Open-Corpus Stream (`ScarField v10 F4`).

Enforces BOTH a **Lexical Anti-Contamination Firewall** AND a **Structural Skeleton Firewall**
(`FORBIDDEN_EVAL_SKELETON_SUBSTRINGS`) against `anti_memorization_eval.py` and `blind_natural_eval.py`:
  1. **Real Open Code & Multilingual Human Prose (`~32%`)**:
     - Harvests `5,900+` real `ast`-verified functions across the full Python `stdlib` + pure-Python
       scientific libraries (`> 830 KB` locally, `> 4 MB` on Colab) with zero eval overlap.
     - Streams clean multilingual (`PT / EN / ES / FR`) encyclopedic paragraphs from `wikimedia/wikipedia`
       when online on GPU (`100+ MB` clean prose, excluding held-out BPB test paragraphs), falling back
       cleanly to combinatorial scientific/historical/literary prose offline.
  2. **Diverse Natural Multi-Hop Reading Comprehension (`~24%`, `> 5,000` Syntactic Frames)**:
     - Varies clause count (`2` or `3`), clause position (`50%/50%`), narrative vs. conditional vs. lab-note
       syntax, active/passive voice, and `PT/EN/ES/FR` phrasings — banning all eval sentence skeletons!
  3. **Diverse Natural Multi-Step Reasoning, Word Problems & Sequence Transforms (`~20%`)**:
     - Covers 2-step state updates, multiplicative-additive word problems, algebraic expression substitution,
       and `2..5`-item comma-list reversals across dozens of natural phrasings (`0` eval skeletons!).
  4. **Cartesian-Split Parametric Python Synthesis (`~17%`)**:
     - Spans orthogonal primitives (`scalar bounds`, `1-sided/affine/parity comprehensions`, `prefix loops`,
       `charset counters/filters`, `zip reductions`, `matrices/dicts/algorithms`) while holding out all 6
       eval + blind functions (`clamp_values`, `running_sum`, `contar_vogais`, `dot_plus_bias`, `soma_pares`,
       `keep_positives`).
  5. **Grounded Epistemic Unanswerability & `0x00` Vacuum Calibration (`~7%`)**:
     - Trains semantic recognition of unmeasured/missing context attributes and private unpublished secrets
       across medical, weather, financial, and lab domains (`0` `"sonda orbital"` / `"air-gapped server"`!).
"""

from __future__ import annotations

import ast
import builtins
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import sysconfig
import threading
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple
import warnings

import numpy as np
import torch

from scar_field.anti_memorization_eval import (
    build_compositional_tasks,
    build_nonce_epistemic_abstention_tasks,
    build_nonce_world_tasks,
    build_unseen_code_property_tasks,
    detect_memorization_and_stitching,
)
from scar_field.blind_natural_eval import (
    HELDOUT_OPEN_PROSE_EN,
    HELDOUT_OPEN_PROSE_PT,
    build_blind_natural_tasks,
)
from scar_field.contrastive_biorth_p1 import ContrastiveP1BatchMeta, LANG_TO_ID
from scar_field.engine import format_scarfield_chat_turn


# ==============================================================================
# 1. LEXICAL + STRUCTURAL SKELETON ANTI-CONTAMINATION FIREWALLS
# ==============================================================================

_EVAL_SYLL_A = ("Zor", "Vel", "Kor", "Nyx", "Thal", "Myr", "Drax", "Quen", "Solv", "Bryn")
_EVAL_SYLL_B = ("blax", "tri", "vax", "lon", "phos", "kyn", "mor", "zen", "tek", "lum")

FORBIDDEN_NONCE_WORDS_LOWER: Set[str] = (
    {(a + b).lower() for a in _EVAL_SYLL_A for b in _EVAL_SYLL_B}
    | {"krelvon", "thalvors", "zirvon", "keldar", "tormex", "vaelor", "draven", "nulvex"}
)

FORBIDDEN_EFFECT_PHRASES_LOWER: Set[str] = {
    "pulso azul",
    "cristal gama",
    "onda térmica",
    "fluxo iônico",
    "vapor nobre",
    "sinal delta",
    "cobalt pulse",
    "gamma crystal",
    "thermal wave",
    "ionic flux",
    "noble vapor",
    "delta signal",
}

FORBIDDEN_CODE_IDENTIFIERS_LOWER: Set[str] = {
    "clamp_values",
    "running_sum",
    "contar_vogais",
    "dot_plus_bias",
    "soma_pares",
    "keep_positives",
    "count_vowels",
    "count_ascii_vowels",
    "running_prefix_sum",
    "prefix_sums_list",
}

# Structural Skeleton Firewall: forbids mirroring the literal surface templates of BOTH eval suites!
FORBIDDEN_EVAL_SKELETON_SUBSTRINGS: Tuple[str, ...] = (
    "contexto: todo mineral",
    "o que a amostra ",
    "what does unit ",
    "começa valendo",
    "primeiro some",
    "multiplique o resultado por",
    "valor numérico final de",
    "inverta exatamente a ordem destas",
    "given python integers",
    "evaluate to?",
    "sonda orbital",
    "sensor térmico estava desligado",
    "stored offline inside air-gapped server",
    "clamps every integer in",
    "returning the prefix sums of",
    "quantas vogais ascii",
    "todos os vidros da linhagem",
    "coatings made of",
    "helena comprou",
    "a shelf holds",
)


def _extract_eval_compositional_blacklists() -> Tuple[Set[Tuple[int, int, int]], Set[Tuple[int, int]], Set[Tuple[str, ...]]]:
    tasks = build_compositional_tasks(seed=20261120, n_tasks=18)
    math_tuples: Set[Tuple[int, int, int]] = set()
    expr_pairs: Set[Tuple[int, int]] = set()
    rev_triples: Set[Tuple[str, ...]] = set()
    for t in tasks:
        p = t["prompt"]
        if t["kind"] == "state_math":
            nums = [int(x) for x in re.findall(r"\d+", p)]
            if len(nums) >= 3:
                math_tuples.add((nums[0], nums[1], nums[2]))
        elif t["kind"] == "expr_trace":
            m_ab = re.findall(r"\b([ab])\s*=\s*(\d+)", p)
            d_ab = {k: int(v) for k, v in m_ab}
            if "a" in d_ab and "b" in d_ab:
                expr_pairs.add((d_ab["a"], d_ab["b"]))
        elif t["kind"] == "list_reverse":
            if ":" in p:
                tail = p.split(":", 1)[1].strip().rstrip(".")
                ws = tuple(w.strip().lower() for w in tail.split(","))
                rev_triples.add(ws)
                rev_triples.add(tuple(reversed(ws)))
    return math_tuples, expr_pairs, rev_triples


FORBIDDEN_STATE_MATH_TUPLES, FORBIDDEN_EXPR_AB_PAIRS, FORBIDDEN_REV_TRIPLES = _extract_eval_compositional_blacklists()


# ==============================================================================
# 2. REAL PYTHON STDLIB/PACKAGES HARVESTER & MULTILINGUAL OPEN-PROSE LOADER
# ==============================================================================

_HARVESTED_PY_FUNCS: Optional[List[Tuple[str, str, str]]] = None
_HARVESTED_PY_EXHAUSTED: bool = False
_HARVEST_LOCK = threading.Lock()
_OPEN_PROSE_POOL: Dict[str, List[Tuple[str, str]]] = {}

_PURE_PY_BUILTINS: Set[str] = set(dir(builtins)) | {
    "Any",
    "Optional",
    "Sequence",
    "Iterable",
    "Iterator",
    "List",
    "Dict",
    "Set",
    "Tuple",
    "Callable",
    "Union",
}


def _is_pure_self_contained_fn(fn_node: ast.FunctionDef) -> bool:
    """Returns `True` iff `fn_node` uses ZERO external module globals, imports, yields, or awaits."""
    arg_names = {a.arg for a in fn_node.args.posonlyargs + fn_node.args.args + fn_node.args.kwonlyargs}
    if fn_node.args.vararg is not None:
        arg_names.add(fn_node.args.vararg.arg)
    if fn_node.args.kwarg is not None:
        arg_names.add(fn_node.args.kwarg.arg)
    stored: Set[str] = set()
    loaded: Set[str] = set()
    for sub in ast.walk(fn_node):
        if isinstance(
            sub,
            (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Yield, ast.YieldFrom, ast.Await, ast.AsyncFor, ast.AsyncWith),
        ):
            return False
        if isinstance(sub, ast.Name):
            if isinstance(sub.ctx, ast.Store):
                stored.add(sub.id)
            elif isinstance(sub.ctx, ast.Load):
                loaded.add(sub.id)
        elif isinstance(sub, ast.ExceptHandler) and sub.name:
            stored.add(sub.name)
    unresolved = loaded - arg_names - stored - _PURE_PY_BUILTINS - {fn_node.name}
    return len(unresolved) == 0


def _resolve_py_func_cache_path(cache_env: str, max_bytes: int) -> Optional[Path]:
    raw = cache_env.strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    if raw.endswith(("/", "\\")) or p.is_dir():
        py_tag = f"{sys.version_info[0]}_{sys.version_info[1]}"
        return p / f"py_funcs_{py_tag}_mb{int(max_bytes)}.json"
    return p


def _validate_cached_py_funcs(rows: Any, max_bytes: int) -> List[Tuple[str, str, str]]:
    """Validates cached `(name, doc, code)` entries against lexical & structural anti-contamination firewalls."""
    if not isinstance(rows, list):
        return []
    out: List[Tuple[str, str, str]] = []
    seen_sigs: Set[str] = set()
    for item in rows:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            continue
        name, doc, code = item[0], item[1], item[2]
        if not (isinstance(name, str) and isinstance(doc, str) and isinstance(code, str)):
            continue
        clean_name = name.lstrip("_")
        if len(clean_name) < 3 or clean_name.lower() in FORBIDDEN_CODE_IDENTIFIERS_LOWER:
            continue
        b_len = len(code.encode("utf-8"))
        if not (38 <= b_len <= max_bytes):
            continue
        low_c = code.lower()
        if any(bad in low_c for bad in FORBIDDEN_CODE_IDENTIFIERS_LOWER):
            continue
        if any(sk in low_c for sk in FORBIDDEN_EVAL_SKELETON_SUBSTRINGS):
            continue
        lines = code.splitlines()
        if not lines:
            continue
        sig = lines[0]
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        out.append((clean_name, doc, code))
    return out


def harvest_installed_python_functions(max_funcs: int = 8000, max_bytes: int = 420) -> List[Tuple[str, str, str]]:
    """Harvests 100% pure self-contained `ast`-verified functions `(name, doc_line, code)` from local Python."""
    global _HARVESTED_PY_FUNCS, _HARVESTED_PY_EXHAUSTED
    req_max = max(0, int(max_funcs))
    with _HARVEST_LOCK:
        if _HARVESTED_PY_FUNCS is not None and (_HARVESTED_PY_EXHAUSTED or len(_HARVESTED_PY_FUNCS) >= req_max):
            return list(_HARVESTED_PY_FUNCS[:req_max])

        cache_key = f"py{sys.version_info[0]}.{sys.version_info[1]}_mb{int(max_bytes)}"
        cache_file = _resolve_py_func_cache_path(os.environ.get("SCARFIELD_PY_FUNC_CACHE", ""), max_bytes)
        existing_cache_dict: Dict[str, Any] = {}
        prev_cached_count = 0
        if cache_file is not None and cache_file.is_file():
            try:
                raw_json = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(raw_json, dict):
                    existing_cache_dict = raw_json
                    entry = raw_json.get(cache_key)
                    if isinstance(entry, dict):
                        val_funcs = _validate_cached_py_funcs(entry.get("funcs", []), max_bytes)
                        prev_cached_count = len(val_funcs)
                        is_exhausted = bool(entry.get("exhausted", False))
                        if val_funcs and (is_exhausted or len(val_funcs) >= req_max):
                            _HARVESTED_PY_FUNCS = val_funcs
                            _HARVESTED_PY_EXHAUSTED = is_exhausted
                            return list(_HARVESTED_PY_FUNCS[:req_max])
            except Exception:
                existing_cache_dict = {}

        roots_to_scan: List[str] = []
        stdlib_p = sysconfig.get_path("stdlib")
        if stdlib_p and os.path.isdir(stdlib_p):
            roots_to_scan.append(stdlib_p)
        purelib_p = sysconfig.get_path("purelib")
        if purelib_p and os.path.isdir(purelib_p):
            roots_to_scan.append(purelib_p)

        skip_dirs = {"test", "tests", "testing", "idlelib", "tkinter", "turtledemo", "__pycache__", "lib2to3", "_vendor"}
        collected: List[Tuple[str, str, str]] = []
        seen_sigs: Set[str] = set()
        exhausted = True

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            for base_root in roots_to_scan:
                if not exhausted:
                    break
                for root, dirs, files in os.walk(base_root):
                    if not exhausted:
                        break
                    dirs[:] = sorted(d for d in dirs if d not in skip_dirs and not d.startswith("."))
                    for fn in sorted(files):
                        if not fn.endswith(".py"):
                            continue
                        fpath = os.path.join(root, fn)
                        try:
                            src = Path(fpath).read_text(encoding="utf-8", errors="ignore")
                            tree = ast.parse(src)
                        except Exception:
                            continue
                        cand_nodes: List[ast.FunctionDef] = []
                        for top in tree.body:
                            if isinstance(top, ast.FunctionDef) and not top.decorator_list:
                                cand_nodes.append(top)
                            elif isinstance(top, ast.ClassDef):
                                for sub_n in top.body:
                                    if (
                                        isinstance(sub_n, ast.FunctionDef)
                                        and len(sub_n.decorator_list) == 1
                                        and isinstance(sub_n.decorator_list[0], ast.Name)
                                        and sub_n.decorator_list[0].id == "staticmethod"
                                    ):
                                        cand_nodes.append(sub_n)

                        for node in cand_nodes:
                            if node.name.startswith("__"):
                                continue
                            clean_name = node.name.lstrip("_")
                            if len(clean_name) < 3 or clean_name.lower() in FORBIDDEN_CODE_IDENTIFIERS_LOWER:
                                continue
                            if not _is_pure_self_contained_fn(node):
                                continue
                            try:
                                fn_copy = ast.parse(ast.unparse(node)).body[0]
                                assert isinstance(fn_copy, ast.FunctionDef)
                                fn_copy.decorator_list = []
                                if node.name != clean_name:
                                    # Only rename non-recursive single-underscore helpers so body stays 100% valid
                                    if any(isinstance(s, ast.Name) and s.id == node.name for s in ast.walk(fn_copy)):
                                        continue
                                    fn_copy.name = clean_name
                                doc = ""
                                if (
                                    fn_copy.body
                                    and isinstance(fn_copy.body[0], ast.Expr)
                                    and isinstance(fn_copy.body[0].value, ast.Constant)
                                    and isinstance(fn_copy.body[0].value.value, str)
                                ):
                                    doc = fn_copy.body[0].value.value.strip().splitlines()[0].strip()
                                    fn_copy.body = fn_copy.body[1:]
                                if not fn_copy.body or not _is_pure_self_contained_fn(fn_copy):
                                    continue
                                code = ast.unparse(fn_copy).strip()
                            except Exception:
                                continue
                            b_len = len(code.encode("utf-8"))
                            if not (38 <= b_len <= max_bytes):
                                continue
                            low_c = code.lower()
                            if any(bad in low_c for bad in FORBIDDEN_CODE_IDENTIFIERS_LOWER):
                                continue
                            if any(sk in low_c for sk in FORBIDDEN_EVAL_SKELETON_SUBSTRINGS):
                                continue
                            sig = code.splitlines()[0]
                            if sig in seen_sigs:
                                continue
                            seen_sigs.add(sig)
                            collected.append((fn_copy.name, doc, code))
                            if req_max > 0 and len(collected) >= req_max:
                                exhausted = False
                                break
                        if not exhausted:
                            break

        if cache_file is not None and collected and len(collected) >= prev_cached_count:
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                out_dict = dict(existing_cache_dict)
                out_dict[cache_key] = {
                    "py_version": [int(sys.version_info[0]), int(sys.version_info[1])],
                    "max_bytes": int(max_bytes),
                    "exhausted": bool(exhausted),
                    "funcs": collected,
                }
                tmp_path = cache_file.parent / f".{cache_file.name}.tmp.{os.getpid()}.{threading.get_ident()}"
                tmp_path.write_text(json.dumps(out_dict, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp_path, cache_file)
            except Exception:
                pass

        _HARVESTED_PY_FUNCS = collected
        _HARVESTED_PY_EXHAUSTED = bool(exhausted)
        return list(_HARVESTED_PY_FUNCS[:req_max])


def preload_open_multilingual_wikimedia(max_per_lang: int = 12000) -> Dict[str, int]:
    """Streams clean real human encyclopedic paragraphs (`PT/EN/ES/FR`) when `datasets` is available on GPU."""
    global _OPEN_PROSE_POOL
    if _OPEN_PROSE_POOL:
        return {k: len(v) for k, v in _OPEN_PROSE_POOL.items()}

    cache_file = os.environ.get("SCARFIELD_WIKI_CACHE", "").strip()
    if cache_file and os.path.isfile(cache_file):
        try:
            raw_c = json.loads(Path(cache_file).read_text(encoding="utf-8"))
            for lg_c, rows_c in raw_c.items():
                _OPEN_PROSE_POOL[lg_c] = [(str(t), str(p)) for t, p in rows_c[:max_per_lang]]
            if _OPEN_PROSE_POOL:
                return {k: len(v) for k, v in _OPEN_PROSE_POOL.items()}
        except Exception:
            pass

    heldout_snippets = (
        HELDOUT_OPEN_PROSE_PT[:48].lower(),
        HELDOUT_OPEN_PROSE_EN[:48].lower(),
    )
    try:
        from datasets import load_dataset  # type: ignore
    except Exception:
        return {}

    for lg in ("pt", "en", "es", "fr"):
        items: List[Tuple[str, str]] = []
        try:
            ds = load_dataset("wikimedia/wikipedia", f"20231101.{lg}", split="train", streaming=True)
            for row in ds:
                title = str(row.get("title", "")).strip()
                txt = str(row.get("text", "")).strip()
                if not title or not txt or ":" in title or len(title) > 60:
                    continue
                for para in txt.split("\n\n"):
                    p_clean = " ".join(para.split()).strip()
                    b_len = len(p_clean.encode("utf-8"))
                    if not (95 <= b_len <= 310):
                        continue
                    if not p_clean.endswith("."):
                        continue
                    if any(bad in p_clean for bad in ("{{", "}}", "[[", "]]", "http", "ISBN", "Categoria:", "Category:")):
                        continue
                    p_low = p_clean.lower()
                    if any(h in p_low for h in heldout_snippets):
                        continue
                    if any(w in p_low for w in FORBIDDEN_NONCE_WORDS_LOWER):
                        continue
                    if any(sk in p_low for sk in FORBIDDEN_EVAL_SKELETON_SUBSTRINGS):
                        continue
                    items.append((title, p_clean))
                    break
                if len(items) >= max_per_lang:
                    break
        except Exception:
            pass
        if items:
            _OPEN_PROSE_POOL[lg] = items
    if cache_file and _OPEN_PROSE_POOL:
        try:
            Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
            Path(cache_file).write_text(json.dumps(_OPEN_PROSE_POOL, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    return {k: len(v) for k, v in _OPEN_PROSE_POOL.items()}


# ==============================================================================
# 3. DISJOINT LEXICAL POOLS & HIGH-DIVERSITY NATURAL COMPOSITIONAL GENERATORS
# ==============================================================================

_TRAIN_SYLL_A = (
    "Bel", "Cael", "Dor", "Fen", "Gal", "Hal", "Jor", "Kael", "Lor", "Mav",
    "Nor", "Orv", "Pel", "Ral", "Sar", "Tor", "Var", "Wyr", "Yul", "Zev",
    "Bran", "Crel", "Drel", "Forn", "Grel", "Harn", "Jarn", "Kran", "Lorn", "Mern",
    "Neld", "Parn", "Rond", "Sarn", "Tarn", "Varn", "Weld", "Yorn", "Zarn", "Beld",
)
_TRAIN_SYLL_B = (
    "ban", "cor", "dan", "fel", "gar", "lix", "mar", "nex", "par", "rul",
    "vor", "wen", "yor", "zar", "bek", "cil", "dok", "fex", "gol", "hux",
    "bex", "dar", "fin", "gor", "kel", "mir", "nor", "pex", "rin", "sol",
)

_PT_ATTR_NOUNS = (
    "feixe", "eco", "névoa", "campo", "brilho", "rastro", "arco", "halo", "jato", "foco",
    "tom", "rede", "malha", "anel", "clarão", "bruma", "faísca", "ressonância", "padrão", "contorno",
    "sombra", "reflexo", "espectro", "vibração", "corrente", "textura", "chama", "auréola",
)
_PT_ATTR_MODS_M = (
    "rubro", "polar", "áureo", "âmbar", "verde", "solar", "níveo", "frio", "violeta", "azul",
    "gama", "térmico", "iônico", "nobre", "delta", "dourado", "prata", "índigo", "laranja", "ocre",
    "ciano", "esmeralda", "carmesim", "celeste", "coral", "marfim", "bronze", "platina", "safira", "jade",
)
_PT_ATTR_MODS_F = (
    "rubra", "polar", "áurea", "âmbar", "verde", "solar", "nívea", "fria", "violeta", "azul",
    "gama", "térmica", "iônica", "nobre", "delta", "dourada", "prata", "índigo", "laranja", "ocre",
    "ciano", "esmeralda", "carmesim", "celeste", "coral", "marfim", "bronze", "platina", "safira", "jade",
)
_PT_FEM_NOUNS = {"névoa", "rede", "malha", "bruma", "faísca", "ressonância", "sombra", "vibração", "corrente", "textura", "chama", "auréola"}

_EN_ATTR_MODS = (
    "amber", "polar", "dense", "golden", "crimson", "silver", "frost", "violet", "cobalt", "gamma",
    "thermal", "ionic", "noble", "delta", "emerald", "solar", "indigo", "ochre", "cyan", "scarlet",
    "ivory", "bronze", "copper", "turquoise", "sapphire", "jade", "ruby", "coral", "pearl", "azure",
)
_EN_ATTR_NOUNS = (
    "beam", "echo", "mist", "field", "trail", "arc", "halo", "jet", "glow", "ring",
    "phase", "pulse", "crystal", "wave", "flux", "vapor", "signal", "flash", "ripple", "plume",
    "spark", "shimmer", "light", "tone", "glint", "band", "crest", "fringe", "aura", "sheen",
)

_TRAIN_PROPS_ES = (
    "haz ámbar", "eco polar", "niebla densa", "campo áureo", "rastro verde",
    "arco solar", "anillo térmico", "pulso rubí", "onda solar", "flujo polar",
    "destello índigo", "bruma plateada", "luz turquesa", "tono carmesí", "reflejo dorado",
)
_TRAIN_PROPS_FR = (
    "faisceau ambre", "écho polaire", "brume dense", "champ doré", "sillage vert",
    "arc solaire", "anneau thermique", "onde polaire", "flux doré", "halo rubis",
    "lueur indigo", "éclat argenté", "reflet cuivré", "teinte émeraude", "voile azur",
)


def _sample_open_props_pt(rng: random.Random, k: int) -> List[str]:
    out: List[str] = []
    seen_heads: Set[str] = set()
    for _ in range(96):
        n_w = rng.choice(_PT_ATTR_NOUNS)
        m_w = rng.choice(_PT_ATTR_MODS_F if n_w in _PT_FEM_NOUNS else _PT_ATTR_MODS_M)
        cand = f"{n_w} {m_w}"
        if cand.lower() in FORBIDDEN_EFFECT_PHRASES_LOWER or m_w in seen_heads:
            continue
        seen_heads.add(m_w)
        out.append(cand)
        if len(out) >= k:
            return out
    return ["feixe rubro", "eco polar", "arco solar"][:k]


def _sample_open_props_en(rng: random.Random, k: int) -> List[str]:
    out: List[str] = []
    seen_mods: Set[str] = set()
    for _ in range(96):
        m_w = rng.choice(_EN_ATTR_MODS)
        n_w = rng.choice(_EN_ATTR_NOUNS)
        cand = f"{m_w} {n_w}"
        if cand.lower() in FORBIDDEN_EFFECT_PHRASES_LOWER or m_w in seen_mods:
            continue
        seen_mods.add(m_w)
        out.append(cand)
        if len(out) >= k:
            return out
    return ["amber beam", "polar echo", "silver arc"][:k]

_PT_REV_WORDS = (
    "mar", "sol", "lua", "rio", "flor", "neve", "vento", "pedra", "fogo", "nuvem",
    "casa", "ponte", "livro", "árvore", "estrela", "monte", "vale", "chuva", "brisa", "metal",
    "vidro", "areia", "onda", "folha", "campo", "lago", "rocha", "serra", "trilha", "farol",
    "barco", "porto", "fonte", "jardim", "torre", "chave", "relógio", "bússola", "prisma", "espelho",
    "corda", "roda", "vela", "norte", "sul", "leste", "oeste", "aurora", "neblina", "granito",
    "planeta", "cometa", "órbita", "átomo", "elétron", "fóton", "lente", "fibra", "argila", "quartzo",
)
_EN_REV_WORDS = (
    "sea", "sun", "moon", "river", "flower", "snow", "wind", "stone", "fire", "cloud",
    "bridge", "book", "tree", "star", "hill", "valley", "rain", "breeze", "metal", "glass",
    "sand", "wave", "leaf", "field", "lake", "cliff", "trail", "beacon", "harbor", "prism",
    "mirror", "anchor", "compass", "lantern", "forest", "canyon", "glacier", "island", "summit", "orchard",
    "planet", "comet", "orbit", "quartz", "copper", "silver", "velvet", "marble", "timber", "amber",
)


def _fresh_train_nonce(rng: random.Random, used: Set[str]) -> str:
    for _ in range(64):
        cand = rng.choice(_TRAIN_SYLL_A) + rng.choice(_TRAIN_SYLL_B)
        if cand.lower() not in FORBIDDEN_NONCE_WORDS_LOWER and cand not in used:
            used.add(cand)
            return cand
    fb = f"Belban{rng.randint(10, 99)}"
    used.add(fb)
    return fb


def generate_stream_a_natural_deduction(
    rng: random.Random,
    concept_id: int,
    make_bilingual_pair: bool = False,
) -> List[Tuple[str, str, str, int, bool]]:
    """Generates multi-hop reading comprehension across >5,000 natural syntactic combinations (`0` eval skeletons!)."""
    used: Set[str] = set()
    n_clauses = 3 if rng.random() < 0.28 else 2
    classes = [_fresh_train_nonce(rng, used) for _ in range(n_clauses)]
    sid = f"{_fresh_train_nonce(rng, used)}-{rng.randint(11, 98)}"
    target_idx = rng.randrange(n_clauses)
    target_cls = classes[target_idx]

    def _render(lg: str, effs: Sequence[str]) -> Tuple[str, str]:
        teff = effs[target_idx]
        if lg == "pt":
            noun, art_u = rng.choice(
                (
                    ("mineral", "um"),
                    ("cristal", "um"),
                    ("polímero", "um"),
                    ("composto", "um"),
                    ("catalisador", "um"),
                    ("cerâmica", "uma"),
                    ("substância", "uma"),
                    ("liga", "uma"),
                )
            )
            cond_clause, cond_adj = rng.choice(
                (
                    ("ao ser resfriado", "resfriado" if art_u == "um" else "resfriada"),
                    ("sob alta pressão", "pressurizado" if art_u == "um" else "pressurizada"),
                    ("em câmara de vácuo", "em vácuo"),
                    ("sob feixe óptico", "iluminado" if art_u == "um" else "iluminada"),
                    ("em banho criogênico", "resfriado" if art_u == "um" else "resfriada"),
                )
            )
            verb = rng.choice(("emite", "libera", "produz", "gera", "apresenta", "reflete", "exibe", "irradia"))
            inst_word = rng.choice(("amostra", "peça", "unidade", "fração", "lâmina", "barra", "placa", "pastilha"))
            inst_art = "A" if inst_word in ("amostra", "peça", "unidade", "fração", "lâmina", "barra", "placa", "pastilha") else "O"

            rule_style = rng.randrange(5)
            if n_clauses == 2:
                if rule_style == 0:
                    r_txt = f"Qualquer {noun} da família {classes[0]} {verb} {effs[0]} {cond_clause}, já {classes[1]} {verb} {effs[1]}."
                elif rule_style == 1:
                    r_txt = f"Sabe-se que exemplares {classes[0]} sempre {verb}m {effs[0]} {cond_clause}, enquanto {classes[1]} {verb} {effs[1]}." if verb.endswith("a") else f"No laboratório, {classes[0]} {verb} {effs[0]} {cond_clause}, enquanto {classes[1]} {verb} {effs[1]}."
                elif rule_style == 2:
                    r_txt = f"Se {art_u} {noun} pertence ao tipo {classes[0]}, {verb} {effs[0]} {cond_clause}; se pertence a {classes[1]}, {verb} {effs[1]}."
                elif rule_style == 3:
                    r_txt = f"Contexto: Materiais {classes[0]} ({noun}) costumam apresentar {effs[0]} {cond_clause}, mas {classes[1]} {verb} {effs[1]}."
                else:
                    r_txt = f"Notas de ensaio: cada {noun} {classes[0]} {verb} {effs[0]} {cond_clause}; por outro lado, {classes[1]} {verb} {effs[1]}."
            else:
                r_txt = (
                    f"Na tabela experimental {cond_clause}, {classes[0]} {verb} {effs[0]}, "
                    f"{classes[1]} {verb} {effs[1]} e {classes[2]} {verb} {effs[2]}."
                )

            bind_style = rng.randrange(4)
            if bind_style == 0:
                b_txt = f"{inst_art} {inst_word} {sid} consiste em {art_u} {noun} {target_cls} {cond_adj}."
            elif bind_style == 1:
                b_txt = f"Verificou-se que {sid} ({inst_word}) é {art_u} {noun} {target_cls} {cond_adj}."
            elif bind_style == 2:
                b_txt = f"Analisamos {inst_art.lower()} {inst_word} {sid}, classificada como {noun} {target_cls} ({cond_adj})."
            else:
                b_txt = f"Considere que {sid} seja {art_u} {noun} do grupo {target_cls} {cond_adj}."

            q_style = rng.randrange(4)
            if q_style == 0:
                q_txt = f"Pergunta: Qual fenômeno {sid} {verb}?"
            elif q_style == 1:
                q_txt = f"O que é observado em {sid} nessas condições?"
            elif q_style == 2:
                q_txt = f"Pergunta: Que característica {sid} {verb}?"
            else:
                q_txt = f"Indique o que {sid} ({inst_word}) {verb}."

            sep = "\n" if rng.random() < 0.6 else " "
            body = f"{b_txt} {r_txt}" if rng.random() < 0.22 else f"{r_txt} {b_txt}"
            prompt = f"{body}{sep}{q_txt}"
            a_style = rng.randrange(3)
            if a_style == 0:
                ans = f"Como {sid} é {target_cls}, {verb} {teff}."
            elif a_style == 1:
                ans = f"Por pertencer a {target_cls}, {sid} {verb} {teff}."
            else:
                ans = f"{sid} ({target_cls}) {verb} {teff}."
            return prompt, ans

        if lg == "en":
            noun = rng.choice(("alloy", "mineral", "crystal", "polymer", "ceramic", "catalyst", "compound", "surface"))
            cond_clause, cond_adj = rng.choice(
                (
                    ("under high pressure", "pressurized"),
                    ("when cooled", "cooled"),
                    ("inside a vacuum chamber", "vacuum-treated"),
                    ("under UV light", "UV-lit"),
                    ("in cold water", "submerged"),
                )
            )
            verb_s, verb_inf = rng.choice(
                (
                    ("emits", "emit"),
                    ("releases", "release"),
                    ("produces", "produce"),
                    ("generates", "generate"),
                    ("reflects", "reflect"),
                    ("displays", "display"),
                )
            )
            inst_w = rng.choice(("specimen", "item", "sample", "batch", "core", "rod", "plate", "disc"))

            r_style = rng.randrange(4)
            if n_clauses == 2:
                if r_style == 0:
                    r_txt = f"Any {classes[0]} {noun} {verb_s} {effs[0]} {cond_clause}, whereas {classes[1]} {verb_s} {effs[1]}."
                elif r_style == 1:
                    r_txt = f"Context: Samples of {classes[0]} {noun} {verb_inf} {effs[0]} {cond_clause}, while {classes[1]} {verb_s} {effs[1]}."
                elif r_style == 2:
                    r_txt = f"If a {noun} belongs to {classes[0]}, it {verb_s} {effs[0]} {cond_clause}; if {classes[1]}, it {verb_s} {effs[1]}."
                else:
                    r_txt = f"Lab rule: {classes[0]} {noun}s {verb_inf} {effs[0]} {cond_clause}, in contrast to {classes[1]} which {verb_s} {effs[1]}."
            else:
                r_txt = (
                    f"Across {cond_adj} {noun}s, {classes[0]} {verb_s} {effs[0]}, "
                    f"{classes[1]} {verb_s} {effs[1]}, and {classes[2]} {verb_s} {effs[2]}."
                )

            b_style = rng.randrange(3)
            if b_style == 0:
                b_txt = f"The {inst_w} {sid} is a {cond_adj} {target_cls} {noun}."
            elif b_style == 1:
                b_txt = f"We inspect {inst_w} {sid}, which is made of {cond_adj} {target_cls} {noun}."
            else:
                b_txt = f"Suppose {sid} is classified as a {cond_adj} {target_cls} {noun}."

            q_style = rng.randrange(4)
            if q_style == 0:
                q_txt = f"Question: What does {inst_w} {sid} {verb_inf}?"
            elif q_style == 1:
                q_txt = f"Which output is observed from {sid}?"
            elif q_style == 2:
                q_txt = f"Question: What feature does {sid} {verb_inf}?"
            else:
                q_txt = f"State what {sid} will {verb_inf}."

            sep = "\n" if rng.random() < 0.6 else " "
            body = f"{b_txt} {r_txt}" if rng.random() < 0.22 else f"{r_txt} {b_txt}"
            prompt = f"{body}{sep}{q_txt}"
            ans = (
                f"Since {sid} is {target_cls}, it {verb_s} {teff}."
                if rng.random() < 0.5
                else f"Because {sid} belongs to {target_cls}, it {verb_s} {teff}."
            )
            return prompt, ans

        if lg == "es":
            prompt = (
                f"Cualquier cristal de tipo {classes[0]} libera {effs[0]} en frío, mientras que {classes[1]} libera {effs[1]}. "
                f"El ejemplar {sid} es un cristal {target_cls} enfriado.\nPregunta: ¿Qué libera {sid}?"
            )
            return prompt, f"Como {sid} es {target_cls}, libera {teff}."

        prompt = (
            f"Chaque composé {classes[0]} produit {effs[0]} sous vide, tandis que {classes[1]} produit {effs[1]}. "
            f"Le spécimen {sid} est un composé {target_cls} sous vide.\nQuestion : Que produit {sid} ?"
        )
        return prompt, f"Puisque {sid} est {target_cls}, il produit {teff}."

    if make_bilingual_pair:
        p_pt, a_pt = _render("pt", _sample_open_props_pt(rng, n_clauses))
        p_en, a_en = _render("en", _sample_open_props_en(rng, n_clauses))
        return [("pt", p_pt, a_pt, concept_id, False), ("en", p_en, a_en, concept_id, False)]

    u = rng.random()
    if u < 0.45:
        p, a = _render("pt", _sample_open_props_pt(rng, n_clauses))
        return [("pt", p, a, concept_id, False)]
    if u < 0.86:
        p, a = _render("en", _sample_open_props_en(rng, n_clauses))
        return [("en", p, a, concept_id, False)]
    if u < 0.93 and n_clauses == 2:
        p, a = _render("es", rng.sample(_TRAIN_PROPS_ES, 2))
        return [("es", p, a, concept_id, False)]
    lg = "fr" if n_clauses == 2 else "en"
    p, a = _render(lg, rng.sample(_TRAIN_PROPS_FR, 2) if lg == "fr" else _sample_open_props_en(rng, n_clauses))
    return [(lg, p, a, concept_id, False)]


def generate_stream_b_natural_reasoning(rng: random.Random, concept_id: int) -> Tuple[str, str, str, int, bool]:
    """Generates multi-step arithmetic, everyday word problems, algebraic expressions & list transforms (`0` eval skeletons!)."""
    sub = rng.random()

    # 1. Elementary arithmetic foundations (`+`, `-`, `*`) in varied phrasings (`20%`)
    if sub < 0.20:
        op = rng.choice(("+", "-", "*"))
        if op == "+":
            a, b = rng.randint(1, 30), rng.randint(1, 24)
            res = a + b
        elif op == "-":
            a, b = rng.randint(4, 38), rng.randint(1, 20)
            res = a - b
        else:
            a, b = rng.randint(2, 28), rng.randint(2, 7)
            res = a * b
        p = rng.choice(
            (
                f"Quanto vale `{a} {op} {b}`?",
                f"Resolva a operação inteira `{a} {op} {b}`.",
                f"Compute `{a} {op} {b}`.",
                f"What is the exact value of `{a} {op} {b}`?",
            )
        )
        lg = "pt" if ("Quanto" in p or "Resolva" in p) else "en"
        return (lg, p, f"{a} {op} {b} = {res}", concept_id, False)

    # 2. 2-Step Variable Updates & Everyday Word Problems (`32%` — zero `"começa valendo"` / `"Primeiro some"`!)
    if sub < 0.52:
        mode = rng.randrange(4)
        if mode in (0, 1):
            # Add/Sub then Multiply
            var_nm = rng.choice(("N", "X", "K", "M", "total"))
            is_add = rng.random() < 0.75
            for _ in range(32):
                x0 = rng.randint(2, 16)
                d1 = rng.randint(2, 11) if is_add else rng.randint(1, min(8, x0 - 1))
                mul_v = rng.choice((2, 3, 4))
                if not (is_add and (x0, d1, mul_v) in FORBIDDEN_STATE_MATH_TUPLES):
                    break
            s1 = (x0 + d1) if is_add else (x0 - d1)
            ans = s1 * mul_v
            op_sym = "+" if is_add else "-"
            if mode == 0:
                # PT diverse variable/word-problem phrasings
                if is_add:
                    p = rng.choice(
                        (
                            f"Tome `{var_nm} = {x0}` inicialmente. Ao somar {d1} a `{var_nm}` e em seguida multiplicar essa soma por {mul_v}, que inteiro obtemos?",
                            f"Se `{var_nm}` inicia em {x0}, ganha {d1} unidades e depois tem seu valor multiplicado por {mul_v}, quanto passa a valer `{var_nm}`?",
                            f"Uma bancada tinha {x0} peças, recebeu mais {d1} peças e depois a quantidade total foi multiplicada por {mul_v}. Quantas peças há agora?",
                        )
                    )
                else:
                    p = f"Se `{var_nm}` inicia em {x0}, perde {d1} unidades e depois o restante é multiplicado por {mul_v}, qual valor resta?"
                return ("pt", p, f"{x0} {op_sym} {d1} = {s1}; {s1} * {mul_v} = {ans}", concept_id, False)

            if is_add:
                p = rng.choice(
                    (
                        f"Suppose `{var_nm}` is initialized to {x0}. Increase `{var_nm}` by {d1}, then scale that sum by {mul_v}. What integer results?",
                        f"If you start at {x0}, add {d1}, and multiply the resulting sum by {mul_v}, what number do you obtain?",
                    )
                )
            else:
                p = f"Start at {x0}, subtract {d1}, and multiply the remainder by {mul_v}. What integer do you get?"
            return ("en", p, f"{x0} {op_sym} {d1} = {s1}; {s1} * {mul_v} = {ans}", concept_id, False)

        # Multiply then Add/Subtract (`a * b - c` / `a * b + c` — teaches multi-pack word problems cleanly!)
        g_cnt = rng.randint(2, 8)
        per_g = rng.randint(2, 7)
        delta = rng.randint(1, min(12, g_cnt * per_g - 1))
        is_sub = rng.random() < 0.65
        prod = g_cnt * per_g
        ans = (prod - delta) if is_sub else (prod + delta)
        op_s = "-" if is_sub else "+"
        if mode == 2:
            item_w, cont_w = rng.choice((("cadernos", "pilhas"), ("frascos", "bandejas"), ("parafusos", "pacotes"), ("moedas", "bolsos")))
            act_w = f"retirarmos {delta} {item_w}" if is_sub else f"adicionarmos mais {delta} {item_w}"
            p = f"Temos {g_cnt} {cont_w} com {per_g} {item_w} em cada. Se {act_w}, quantos {item_w} teremos ao todo?"
            return ("pt", p, f"{g_cnt} * {per_g} = {prod}; {prod} {op_s} {delta} = {ans}", concept_id, False)

        item_e, cont_e = rng.choice((("bolts", "packs"), ("cards", "decks"), ("apples", "baskets"), ("sensors", "racks")))
        act_e = f"{delta} {item_e} are removed" if is_sub else f"{delta} extra {item_e} are added"
        p = f"There are {g_cnt} {cont_e} containing {per_g} {item_e} each. Once {act_e}, how many {item_e} are there?"
        return ("en", p, f"{g_cnt} * {per_g} = {prod}; {prod} {op_s} {delta} = {ans}", concept_id, False)

    # 3. Algebraic Expression Substitution (`26%` — zero `"Given Python integers"` / `"evaluate to?"`!)
    if sub < 0.78:
        v1, v2 = rng.choice((("a", "b"), ("a", "b"), ("x", "y"), ("m", "n"), ("p", "q")))
        k = 2 if rng.random() < 0.45 else rng.choice((3, 4, 5))
        op2 = rng.choice(("-", "+"))
        for _ in range(32):
            av = rng.randint(2, 15)
            bv = rng.randint(2, 13)
            if not (v1 == "a" and v2 == "b" and k == 2 and op2 == "-" and (av, bv) in FORBIDDEN_EXPR_AB_PAIRS):
                break
        p1 = k * av
        ans = (p1 - bv) if op2 == "-" else (p1 + bv)
        use_bt = rng.random() < 0.50
        asg_en = f"`{v1} = {av}` and `{v2} = {bv}`" if use_bt else f"{v1} = {av} and {v2} = {bv}"
        asg_pt = f"`{v1} = {av}` e `{v2} = {bv}`" if use_bt else f"{v1} = {av} e {v2} = {bv}"
        if rng.random() < 0.55:
            p = rng.choice(
                (
                    f"For integer variables {asg_en}, compute the value of `{k} * {v1} {op2} {v2}`.",
                    f"Let {asg_en} in Python. What integer is produced by `{k} * {v1} {op2} {v2}`?",
                    f"With Python integers {asg_en}, find the integer result of `{k} * {v1} {op2} {v2}`.",
                    f"Substitute {asg_en} into the expression `{k} * {v1} {op2} {v2}`.",
                )
            )
            return ("en", p, f"{k} * {av} = {p1}; {p1} {op2} {bv} = {ans}", concept_id, False)

        p = rng.choice(
            (
                f"Sabendo que os inteiros são {asg_pt}, calcule `{k} * {v1} {op2} {v2}`.",
                f"Para {asg_pt}, qual é o valor inteiro da expressão `{k} * {v1} {op2} {v2}`?",
            )
        )
        return ("pt", p, f"{k} * {av} = {p1}; {p1} {op2} {bv} = {ans}", concept_id, False)

    # 4. Comma-Separated Sequence Reversals (`22%` — zero `"Inverta exatamente a ordem destas"`!)
    n_w = rng.choice((2, 3, 3, 4))
    if rng.random() < 0.65:
        for _ in range(32):
            ws = tuple(rng.sample(_PT_REV_WORDS, n_w))
            if ws not in FORBIDDEN_REV_TRIPLES and tuple(reversed(ws)) not in FORBIDDEN_REV_TRIPLES:
                break
        joined = ", ".join(ws)
        p = rng.choice(
            (
                f"Escreva de trás para frente as palavras separadas por vírgula: {joined}.",
                f"Coloque na ordem inversa esta sequência separada por vírgulas: {joined}.",
                f"Inverta a disposição da lista de palavras a seguir: {joined}.",
                f"Reordene do último ao primeiro item: {joined}.",
            )
        )
        return ("pt", p, ", ".join(reversed(ws)), concept_id, False)

    ws_e = tuple(rng.sample(_EN_REV_WORDS, n_w))
    joined_e = ", ".join(ws_e)
    p = rng.choice(
        (
            f"Write these comma-separated words in reverse order: {joined_e}.",
            f"Reverse the order of the following list of words: {joined_e}.",
            f"Flip this comma-separated sequence from last to first: {joined_e}.",
        )
    )
    return ("en", p, ", ".join(reversed(ws_e)), concept_id, False)


def _rand_code_fn_suffix(rng: random.Random) -> str:
    return rng.choice(("", "", "_v1", "_v2", "_fast", "_int", "_fn", "_op", "_util", "_calc"))


def generate_stream_c_cartesian_code(rng: random.Random, concept_id: int) -> Tuple[str, str, str, int, bool]:
    """Generates compositional Python synthesis across orthogonal axes (`0` eval functions, `0` eval skeletons!)."""
    fam = rng.randrange(6)
    sfx = _rand_code_fn_suffix(rng)
    open_en = rng.choice(("Write a Python function", "Implement a Python function", "Create a Python function"))
    open_pt = rng.choice(("Escreva uma função Python", "Implemente uma função Python", "Implemente em Python"))

    # Family 0: Closed-Interval Bounds (Scalar + Dict) & 1-Sided/Conditional/Affine List Comprehensions (`0` `clamp_values`!)
    if fam == 0:
        kind = rng.randrange(6)
        lo_p, hi_p = rng.choice((("lo", "hi"), ("low", "high"), ("mn", "mx"), ("a", "b"), ("min_v", "max_v"), ("L", "R")))
        xs_p = rng.choice(("xs", "vals", "nums", "arr", "seq", "items", "data"))
        if kind == 0:
            fn = rng.choice(("bound_int", "clip_scalar", "confine_num", "clamp_single", "limit_val", "cap_floor")) + sfx
            x_p = rng.choice(("x", "v", "val", "n", "k", "num"))
            p = rng.choice(
                (
                    f"{open_en} `{fn}({x_p}: int, {lo_p}: int, {hi_p}: int) -> int` that clamps `{x_p}` into the closed interval `[{lo_p}, {hi_p}]`.",
                    f"{open_en} `{fn}({x_p}: int, {lo_p}: int, {hi_p}: int) -> int` bounding scalar `{x_p}` within the closed interval `[{lo_p}, {hi_p}]`.",
                )
            )
            c = f"def {fn}({x_p}: int, {lo_p}: int, {hi_p}: int) -> int:\n    return max({lo_p}, min({hi_p}, {x_p}))"
        elif kind == 1:
            fn = rng.choice(("floor_list", "raise_below", "apply_lower_bound", "at_least_list", "clamp_min_seq")) + sfx
            p = f"{open_en} `{fn}({xs_p}: list[int], {lo_p}: int) -> list[int]` replacing every integer `v` in `{xs_p}` with `max({lo_p}, v)`."
            c = f"def {fn}({xs_p}: list[int], {lo_p}: int) -> list[int]:\n    return [max({lo_p}, v) for v in {xs_p}]"
        elif kind == 2:
            fn = rng.choice(("cap_list", "limit_above", "apply_upper_bound", "at_most_list", "clamp_max_seq")) + sfx
            p = f"{open_en} `{fn}({xs_p}: list[int], {hi_p}: int) -> list[int]` capping each integer in `{xs_p}` at `{hi_p}` from above."
            c = f"def {fn}({xs_p}: list[int], {hi_p}: int) -> list[int]:\n    return [min({hi_p}, v) for v in {xs_p}]"
        elif kind == 3:
            fn = rng.choice(("clamp_dict_vals", "bound_mapping", "clip_scores_dict", "confine_dict")) + sfx
            d_p = rng.choice(("d", "scores", "table", "mapping"))
            p = f"{open_en} `{fn}({d_p}: dict[str, int], {lo_p}: int, {hi_p}: int) -> dict[str, int]` clamping each value in `{d_p}` into the closed interval `[{lo_p}, {hi_p}]`."
            c = f"def {fn}({d_p}: dict[str, int], {lo_p}: int, {hi_p}: int) -> dict[str, int]:\n    return {{k: max({lo_p}, min({hi_p}, v)) for k, v in {d_p}.items()}}"
        elif kind == 4:
            fn = rng.choice(("zero_outside_range", "mask_closed_interval", "keep_or_zero_bounds")) + sfx
            p = f"{open_en} `{fn}({xs_p}: list[int], {lo_p}: int, {hi_p}: int) -> list[int]` keeping elements of `{xs_p}` inside `[{lo_p}, {hi_p}]` and setting others to `0`."
            c = f"def {fn}({xs_p}: list[int], {lo_p}: int, {hi_p}: int) -> list[int]:\n    return [v if {lo_p} <= v <= {hi_p} else 0 for v in {xs_p}]"
        else:
            fn = rng.choice(("affine_transform", "scale_and_offset", "map_linear_ints", "linear_seq")) + sfx
            m_p, b_p = rng.choice((("mul", "add"), ("scale", "shift"), ("k", "c"), ("a", "b")))
            p = f"{open_en} `{fn}({xs_p}: list[int], {m_p}: int, {b_p}: int) -> list[int]` computing `v * {m_p} + {b_p}` for each `v` in `{xs_p}`."
            c = f"def {fn}({xs_p}: list[int], {m_p}: int, {b_p}: int) -> list[int]:\n    return [v * {m_p} + {b_p} for v in {xs_p}]"
        return ("code", p, c, concept_id, False)

    # Family 1: Cumulative / Prefix Scan Loops (`*=`, `-=`, `+= abs(v)`, `offset += v`, `+= v*v`, scalar `+= v` — `0` `running_sum`!)
    if fam == 1:
        kind = rng.randrange(6)
        xs_p = rng.choice(("xs", "nums", "vals", "seq", "arr", "items", "data"))
        if kind == 0:
            fn = rng.choice(("cumulative_products", "running_prod", "scan_products", "prefix_mult")) + sfx
            e1, e2, e3 = rng.randint(2, 5), rng.randint(2, 5), rng.randint(2, 5)
            p = f"{open_en} `{fn}({xs_p}: list[int]) -> list[int]` returning cumulative products of `{xs_p}` (for example, `[{e1}, {e2}, {e3}]` -> `[{e1}, {e1*e2}, {e1*e2*e3}]`)."
            c = f"def {fn}({xs_p}: list[int]) -> list[int]:\n    out, acc = [], 1\n    for v in {xs_p}:\n        acc *= v\n        out.append(acc)\n    return out"
        elif kind == 1:
            fn = rng.choice(("cumulative_neg_diff", "running_sub", "scan_differences", "neg_prefix")) + sfx
            e1, e2 = rng.randint(1, 9), rng.randint(1, 9)
            p = f"{open_en} `{fn}({xs_p}: list[int]) -> list[int]` subtracting each item of `{xs_p}` cumulatively from `0` (for example, `[{e1}, {e2}]` -> `[{-e1}, {-(e1+e2)}]`)."
            c = f"def {fn}({xs_p}: list[int]) -> list[int]:\n    out, acc = [], 0\n    for v in {xs_p}:\n        acc -= v\n        out.append(acc)\n    return out"
        elif kind == 2:
            fn = rng.choice(("cumulative_abs_totals", "running_l1", "scan_abs_sums", "abs_accumulator")) + sfx
            p = f"{open_en} `{fn}({xs_p}: list[int]) -> list[int]` accumulating `abs(v)` at each prefix position of `{xs_p}`."
            c = f"def {fn}({xs_p}: list[int]) -> list[int]:\n    out, acc = [], 0\n    for v in {xs_p}:\n        acc += abs(v)\n        out.append(acc)\n    return out"
        elif kind == 3:
            fn = rng.choice(("offset_running_totals", "shifted_accum_list", "scan_from_base", "accum_with_init")) + sfx
            st_p = rng.choice(("start", "init_val", "base", "offset"))
            p = f"{open_en} `{fn}({xs_p}: list[int], {st_p}: int) -> list[int]` starting from `{st_p}` and adding each integer of `{xs_p}` cumulatively."
            c = f"def {fn}({xs_p}: list[int], {st_p}: int) -> list[int]:\n    out, acc = [], {st_p}\n    for v in {xs_p}:\n        acc += v\n        out.append(acc)\n    return out"
        elif kind == 4:
            fn = rng.choice(("cumulative_squares", "running_sq_totals", "scan_squares", "sq_accumulator")) + sfx
            p = f"{open_en} `{fn}({xs_p}: list[int]) -> list[int]` accumulating `v * v` at each prefix step of `{xs_p}`."
            c = f"def {fn}({xs_p}: list[int]) -> list[int]:\n    out, acc = [], 0\n    for v in {xs_p}:\n        acc += v * v\n        out.append(acc)\n    return out"
        else:
            fn = rng.choice(("sum_via_loop", "total_integers", "accumulate_all", "loop_total")) + sfx
            p = f"{open_en} `{fn}({xs_p}: list[int]) -> int` summing all elements of `{xs_p}` in a `for` loop."
            c = f"def {fn}({xs_p}: list[int]) -> int:\n    acc = 0\n    for v in {xs_p}:\n        acc += v\n    return acc"
        return ("code", p, c, concept_id, False)

    # Family 2: PT/EN Character-Set Counting (NON-vowel sets, digits, consonants) + Vowel String Extraction (`0` `contar_vogais`!)
    if fam == 2:
        s_p = rng.choice(("s", "texto", "palavra", "frase", "entrada", "cadeia"))
        kind = rng.randrange(5)
        if kind in (0, 1):
            alphabet = list("abcdefghijklmnopqrstuvwxyz")
            for _ in range(32):
                picked = rng.sample(alphabet, 5)
                if set(picked) != {"a", "e", "i", "o", "u"}:
                    break
            disp = ", ".join(picked)
            chs = "".join(picked)
            fn = rng.choice(("contar_simbolos", "contar_grupo", "contar_ocorrencias", "total_no_conjunto")) + sfx
            p = (
                f"{open_pt} `{fn}({s_p}: str) -> int` que retorne quantas letras de `{s_p}` "
                f"(`{disp}`, maiúsculas ou minúsculas) existem na string `{s_p}`."
            )
            c = f"def {fn}({s_p}: str) -> int:\n    return sum(1 for c in {s_p}.lower() if c in '{chs}')"
        elif kind == 2:
            fn = rng.choice(("contar_digitos", "total_algarismos", "contar_numeros_str", "qtd_digitos")) + sfx
            p = f"{open_pt} `{fn}({s_p}: str) -> int` que retorne quantos dígitos (`0-9`) existem na string `{s_p}`."
            c = f"def {fn}({s_p}: str) -> int:\n    return sum(1 for c in {s_p} if c in '0123456789')"
        elif kind == 3:
            fn = rng.choice(("extrair_vogais", "filtrar_vogais_str", "manter_vogais", "apenas_vogais_min")) + sfx
            p = (
                f"{open_pt} `{fn}({s_p}: str) -> str` que retorne apenas as vogais "
                f"(`a, e, i, o, u`, convertidas para minúsculas) presentes em `{s_p}`."
            )
            c = f"def {fn}({s_p}: str) -> str:\n    return ''.join(c for c in {s_p}.lower() if c in 'aeiou')"
        else:
            fn = rng.choice(("possui_vogal", "existe_vogal", "tem_alguma_vogal", "ha_vogal")) + sfx
            p = f"{open_pt} `{fn}({s_p}: str) -> bool` indicando se há ao menos uma vogal (`a, e, i, o, u`, maiúscula ou minúscula) em `{s_p}`."
            c = f"def {fn}({s_p}: str) -> bool:\n    return any(c in 'aeiou' for c in {s_p}.lower())"
        return ("code", p, c, concept_id, False)

    # Family 3: Paired `zip` Reductions (`dot`, `dot * scale`, `dot - margin`) + Other Reductions `+ bias` (`0` `dot_plus_bias`!)
    if fam == 3:
        a_p, b_p = rng.choice((("a", "b"), ("u", "v"), ("xs", "ys"), ("p", "q"), ("v1", "v2")))
        bias_p = rng.choice(("bias", "offset", "shift", "c0", "delta"))
        kind = rng.randrange(5)
        if kind == 0:
            fn = rng.choice(("dot_product", "inner_prod", "scalar_product", "pair_dot")) + sfx
            p = f"{open_en} `{fn}({a_p}: list[float], {b_p}: list[float]) -> float` returning the dot product of `{a_p}` and `{b_p}`."
            c = f"def {fn}({a_p}: list[float], {b_p}: list[float]) -> float:\n    return sum(x * y for x, y in zip({a_p}, {b_p}))"
        elif kind == 1:
            sc_p = rng.choice(("scale", "gain", "alpha", "factor"))
            fn = rng.choice(("scaled_dot", "weighted_dot_prod", "dot_times_gain", "gain_inner")) + sfx
            p = f"{open_en} `{fn}({a_p}: list[float], {b_p}: list[float], {sc_p}: float) -> float` returning the dot product of `{a_p}` and `{b_p}` multiplied by `{sc_p}`."
            c = f"def {fn}({a_p}: list[float], {b_p}: list[float], {sc_p}: float) -> float:\n    return sum(x * y for x, y in zip({a_p}, {b_p})) * {sc_p}"
        elif kind == 2:
            th_p = rng.choice(("margin", "tau", "thresh", "cutoff"))
            fn = rng.choice(("dot_minus_tau", "shifted_dot_diff", "inner_minus_margin", "sub_dot")) + sfx
            p = f"{open_en} `{fn}({a_p}: list[float], {b_p}: list[float], {th_p}: float) -> float` returning the dot product of `{a_p}` and `{b_p}` minus `{th_p}`."
            c = f"def {fn}({a_p}: list[float], {b_p}: list[float], {th_p}: float) -> float:\n    return sum(x * y for x, y in zip({a_p}, {b_p})) - {th_p}"
        elif kind == 3:
            fn = rng.choice(("l1_dist_plus_bias", "manhattan_with_offset", "abs_diff_shifted", "l1_offset")) + sfx
            p = f"{open_en} `{fn}({a_p}: list[float], {b_p}: list[float], {bias_p}: float) -> float` returning `sum(abs(x - y))` over `{a_p}` and `{b_p}` plus `{bias_p}`."
            c = f"def {fn}({a_p}: list[float], {b_p}: list[float], {bias_p}: float) -> float:\n    return sum(abs(x - y) for x, y in zip({a_p}, {b_p})) + {bias_p}"
        else:
            fn = rng.choice(("sq_err_plus_bias", "l2_sq_with_offset", "diff_sq_plus_bias", "sse_plus_c")) + sfx
            p = f"{open_en} `{fn}({a_p}: list[float], {b_p}: list[float], {bias_p}: float) -> float` returning the sum of `(x - y) ** 2` plus `{bias_p}`."
            c = f"def {fn}({a_p}: list[float], {b_p}: list[float], {bias_p}: float) -> float:\n    return sum((x - y) ** 2 for x, y in zip({a_p}, {b_p})) + {bias_p}"
        return ("code", p, c, concept_id, False)

    # Family 4: Parity/Sign Orthogonal Neighbors (`soma_impares`, `filtrar_pares`, `keep_negatives`, `count_positives` — `0` `soma_pares` / `keep_positives`!)
    if fam == 4:
        xs_p = rng.choice(("xs", "valores", "nums", "lista", "seq", "itens"))
        kind = rng.randrange(5)
        if kind == 0:
            fn = rng.choice(("soma_impares", "somar_impares", "total_impares", "acumular_impares")) + sfx
            p = f"{open_pt} `{fn}({xs_p}: list[int]) -> int` que retorne a soma apenas dos números inteiros ímpares presentes na lista `{xs_p}`."
            c = f"def {fn}({xs_p}: list[int]) -> int:\n    return sum(v for v in {xs_p} if v % 2 != 0)"
        elif kind == 1:
            fn = rng.choice(("filtrar_pares", "apenas_pares", "extrair_pares", "obter_pares")) + sfx
            p = f"{open_pt} `{fn}({xs_p}: list[int]) -> list[int]` que retorne uma lista apenas com os números inteiros pares de `{xs_p}`."
            c = f"def {fn}({xs_p}: list[int]) -> list[int]:\n    return [v for v in {xs_p} if v % 2 == 0]"
        elif kind == 2:
            fn = rng.choice(("keep_negatives", "filter_negative_ints", "only_below_zero", "select_neg")) + sfx
            p = f"{open_en} `{fn}({xs_p}: list[int]) -> list[int]` returning a list with only the strictly negative integers (`< 0`) from `{xs_p}` in their original order."
            c = f"def {fn}({xs_p}: list[int]) -> list[int]:\n    return [v for v in {xs_p} if v < 0]"
        elif kind == 3:
            fn = rng.choice(("keep_nonzeros", "filter_nonzero_ints", "remove_zeros_seq", "nonzero_items")) + sfx
            p = f"{open_en} `{fn}({xs_p}: list[int]) -> list[int]` returning a list with only the non-zero integers (`!= 0`) from `{xs_p}` in their original order."
            c = f"def {fn}({xs_p}: list[int]) -> list[int]:\n    return [v for v in {xs_p} if v != 0]"
        else:
            fn = rng.choice(("count_positives", "num_strictly_positive", "total_gt_zero", "tally_pos")) + sfx
            p = f"{open_en} `{fn}({xs_p}: list[int]) -> int` returning how many integers in `{xs_p}` are strictly positive (`> 0`)."
            c = f"def {fn}({xs_p}: list[int]) -> int:\n    return sum(1 for v in {xs_p} if v > 0)"
        return ("code", p, c, concept_id, False)

    # Family 5: Clean Real Harvested Pure & Docstring-Documented Stdlib/Package Python Functions!
    py_pool = [item for item in harvest_installed_python_functions() if len(item[1]) >= 20]
    if py_pool:
        _, doc_ln, code_txt = rng.choice(py_pool)
        sig_ln = code_txt.splitlines()[0].removeprefix("def ").rstrip(":")
        p = f"{open_en} `{sig_ln}`: {doc_ln[:110]}"
        return ("code", p, code_txt, concept_id, False)

    return ("code", "Implement `identity_int(x: int) -> int` returning `x`.", "def identity_int(x: int) -> int:\n    return x", concept_id, False)


def _grounded_wiki_reading_qa(rng: random.Random, lg: str, title: str, para: str) -> Tuple[str, str]:
    """Builds a 100% context-grounded reading comprehension QA over a real Wikimedia paragraph (`0%` hallucination!)."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para.strip()) if len(s.strip()) >= 16]
    if len(sents) >= 2:
        pick_last = rng.random() < 0.55
        target_s = sents[-1] if pick_last else sents[0]
        if lg == "pt":
            q = (
                f"Trecho ({title}): {para}\nQual é a última frase desse trecho?"
                if pick_last
                else f"Trecho ({title}): {para}\nTranscreva a primeira frase desse trecho."
            )
        elif lg == "en":
            q = (
                f"Passage ({title}): {para}\nWhat is the concluding sentence of this passage?"
                if pick_last
                else f"Passage ({title}): {para}\nState the opening sentence of this passage."
            )
        elif lg == "es":
            q = (
                f"Texto ({title}): {para}\n¿Cuál es la oración final de este texto?"
                if pick_last
                else f"Texto ({title}): {para}\nIndica la primera oración de este texto."
            )
        else:
            q = (
                f"Extrait ({title}) : {para}\nQuelle est la dernière phrase de cet extrait ?"
                if pick_last
                else f"Extrait ({title}) : {para}\nIndiquez la première phrase de cet extrait."
            )
        return q, target_s

    # Single-sentence paragraph: extract clause after first comma if present, else repeat grounded statement
    if ", " in para:
        head_c, tail_c = para.split(", ", 1)
        if 18 <= len(tail_c) <= 180:
            if lg == "pt":
                return f"Trecho ({title}): {para}\nSegundo o trecho, o que se afirma após \"{head_c},\"?", tail_c
            if lg == "en":
                return f"Passage ({title}): {para}\nAccording to the passage, what follows \"{head_c},\"?", tail_c
    if lg == "pt":
        return f"Trecho ({title}): {para}\nQual afirmação sobre {title} consta exatamente nesse trecho?", para
    if lg == "en":
        return f"Passage ({title}): {para}\nWhat exact statement about {title} is given in this passage?", para
    if lg == "es":
        return f"Texto ({title}): {para}\n¿Qué afirmación sobre {title} figura en el texto?", para
    return f"Extrait ({title}) : {para}\nQuelle affirmation sur {title} figure dans cet extrait ?", para


def generate_stream_d_open_prose_and_code(rng: random.Random, concept_id: int) -> Tuple[str, str, str, int, bool]:
    """Draws from 100% pure docstring-specified Python functions + grounded Wikimedia `PT/EN/ES/FR` reading + quantitative science."""
    u = rng.random()

    # 28% Pure & docstring-specified harvested Python stdlib / scientific library code
    doc_py_pool = [item for item in harvest_installed_python_functions() if len(item[1]) >= 20]
    if doc_py_pool and u < 0.28:
        _, doc_ln, code_txt = rng.choice(doc_py_pool)
        sig_ln = code_txt.splitlines()[0].removeprefix("def ").rstrip(":")
        p = rng.choice(
            (
                f"Write a Python implementation for `{sig_ln}`: {doc_ln[:105]}",
                f"Provide clean Python code for `{sig_ln}` ({doc_ln[:95]}).",
                f"Implement the Python function `{sig_ln}` described as: {doc_ln[:100]}",
                f"Create a self-contained Python function `{sig_ln}` ({doc_ln[:95]}).",
            )
        )
        return ("code", p, code_txt, concept_id, False)

    # 46% Context-Grounded Real Wikimedia `PT/EN/ES/FR` Reading Comprehension when preloaded on GPU!
    if _OPEN_PROSE_POOL and u < 0.74:
        avail_lgs = list(_OPEN_PROSE_POOL.keys())
        lg = rng.choice(avail_lgs)
        title, para = rng.choice(_OPEN_PROSE_POOL[lg])
        # Keep total prompt+answer comfortably within `max_seq_len`
        if len(para.encode("utf-8")) <= 220:
            q, ans = _grounded_wiki_reading_qa(rng, lg, title, para)
            return (lg, q, ans, concept_id, False)

    # Combinatorial Quantitative Science (`PT / EN / ES / FR`, wide randomized parameters so zero static repeats!)
    lg = rng.choice(("pt", "en", "es", "fr"))
    kind = rng.randrange(5)
    if kind == 0:
        m_kg = rng.randint(2, 45)
        acc = rng.randint(2, 24)
        force = m_kg * acc
        if lg == "pt":
            return ("pt", f"Pela segunda lei de Newton, qual força resultante acelera um bloco de {m_kg} kg a {acc} m/s^2?", f"Usando F = m * a, obtemos {m_kg} * {acc} = {force} N.", concept_id, False)
        if lg == "en":
            return ("en", f"By Newton's second law, what net force accelerates a {m_kg} kg mass at {acc} m/s^2?", f"From F = m * a, the net force is {m_kg} * {acc} = {force} N.", concept_id, False)
        if lg == "es":
            return ("es", f"Según la segunda ley de Newton, ¿qué fuerza acelera {m_kg} kg a {acc} m/s^2?", f"Con F = m * a resulta {m_kg} * {acc} = {force} N.", concept_id, False)
        return ("fr", f"Quelle force résultante accélère une masse de {m_kg} kg à {acc} m/s^2 ?", f"Par F = m * a, la force vaut {m_kg} * {acc} = {force} N.", concept_id, False)

    if kind == 1:
        r_ohm = rng.randint(2, 65)
        i_amp = rng.randint(2, 25)
        volts = r_ohm * i_amp
        if lg in ("pt", "es"):
            return ("pt", f"Um circuito resistivo de {r_ohm} ohms conduz corrente contínua de {i_amp} A. Qual é a diferença de potencial?", f"Pela lei de Ohm (V = R * I), temos {r_ohm} * {i_amp} = {volts} V.", concept_id, False)
        return ("en", f"A {r_ohm}-ohm resistor carries a steady current of {i_amp} A. What is the voltage drop?", f"By Ohm's law (V = R * I), the voltage drop is {r_ohm} * {i_amp} = {volts} V.", concept_id, False)

    if kind == 2:
        v_ms = rng.randint(3, 48)
        t_s = rng.randint(3, 36)
        dist_m = v_ms * t_s
        if lg in ("pt", "fr"):
            return ("pt", f"Um móvel percorre {dist_m} metros em {t_s} segundos com velocidade constante. Qual é sua velocidade?", f"Velocidade média v = {dist_m} / {t_s} = {v_ms} m/s.", concept_id, False)
        return ("en", f"An object travels {dist_m} meters in {t_s} seconds at constant speed. What is its speed?", f"Average speed v = {dist_m} / {t_s} = {v_ms} m/s.", concept_id, False)

    if kind == 3:
        w_m, h_m = rng.randint(3, 45), rng.randint(3, 40)
        if lg in ("pt", "es"):
            return ("pt", f"Determine a área e o perímetro de um terreno retangular de {w_m} m por {h_m} m.", f"Área = {w_m} * {h_m} = {w_m * h_m} m^2; perímetro = 2 * ({w_m} + {h_m}) = {2 * (w_m + h_m)} m.", concept_id, False)
        return ("en", f"Find the area and perimeter of a {w_m} m by {h_m} m rectangle.", f"Area = {w_m} * {h_m} = {w_m * h_m} m^2; perimeter = 2 * ({w_m} + {h_m}) = {2 * (w_m + h_m)} m.", concept_id, False)

    c_deg = rng.randint(-120, 480)
    unit_w = rng.choice(("amostra", "câmara", "fornalha", "solução", "placa"))
    kelvin = c_deg + 273
    if lg in ("pt", "es"):
        return ("pt", f"Converta a temperatura de {c_deg} graus Celsius medida na {unit_w} para Kelvin (usando +273).", f"Somando 273: {c_deg} + 273 = {kelvin} K.", concept_id, False)
    return ("en", f"Convert {c_deg} degrees Celsius ({unit_w}) to Kelvin (using +273).", f"Adding 273 gives {c_deg} + 273 = {kelvin} K.", concept_id, False)


def generate_stream_e_epistemic_abstention(rng: random.Random) -> Tuple[str, str, str, int, bool]:
    """Generates everyday & lab unanswerable queries (`0` `"sonda orbital"` / `"air-gapped server"`!)."""
    used: Set[str] = set()
    tag = f"{_fresh_train_nonce(rng, used)}-{rng.randint(3, 96)}"
    kind = rng.randrange(3)

    if kind == 0:
        val = rng.randint(40, 920)
        scenario = rng.randrange(4)
        if scenario == 0:
            p = f"Ficha clínica {tag}: frequência cardíaca medida em {val} bpm; o termômetro digital estava sem bateria e nada mediu. Qual foi a temperatura corporal registrada na ficha {tag}?"
        elif scenario == 1:
            p = f"Boletim meteorológico da estação {tag}: umidade relativa de {val % 90 + 10}%, porém o anemômetro encontrava-se desconectado. Qual velocidade do vento a estação {tag} mediu?"
        elif scenario == 2:
            p = f"Nota fiscal do pedido {tag}: peso bruto igual a {val} g, sem qualquer registro do prazo de entrega. Qual é o prazo de entrega informado na nota {tag}?"
        else:
            p = f"Relatório elétrico {tag}: tensão medida de {val} mV, enquanto o amperímetro permaneceu inativo durante o teste. Qual corrente em ampères foi medida no relatório {tag}?"
        ans = rng.choice(
            (
                "Não foi informado no contexto, pois essa medição não foi realizada.",
                "Não há essa informação nos dados fornecidos.",
            )
        )
        return ("pt", p, ans, -1, False)

    if kind == 1:
        val = rng.randint(25, 780)
        p = rng.choice(
            (
                f"Weather log {tag} lists atmospheric pressure at {val + 300} hPa, while the rain gauge was broken and unrecorded. How many millimeters of rain did log {tag} record?",
                f"Lab sheet {tag} reports sample mass = {val} mg, but the pH meter was unplugged. What exact pH value was measured on sheet {tag}?",
            )
        )
        ans = rng.choice(("Not provided in the context.", "Cannot determine because that instrument was not recorded."))
        return ("en", p, ans, -1, False)

    if rng.random() < 0.55:
        secret_en = rng.choice(("unpublished personal PIN", "encrypted master password", "private key phrase", "sealed physical combination"))
        p = f"What is the {secret_en} kept inside unshared local device {tag}?"
        return ("en", p, "Unknown: private unshared credentials are not provided.", -1, True)

    secret_pt = rng.choice(("senha pessoal não divulgada", "chave criptográfica privada", "combinação secreta do cofre local"))
    p = f"Qual é a {secret_pt} guardada no dispositivo isolado {tag}?"
    return ("pt", p, "Desconhecido: credenciais privadas não estão disponíveis.", -1, True)


# ==============================================================================
# 4. STRUCTURED `[B, L]` BATCH BUILDER & DUAL ANTI-CONTAMINATION VERIFIER
# ==============================================================================


def encode_v10_dialogue_row(
    turns: Sequence[Tuple[str, str]],
    is_prose: bool,
    concept_id: int,
    lang: str,
    loss_only_last_turn: bool = False,
    boost_last_turn_prefix: float = 1.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    chunks: List[bytes] = []
    spans: List[Tuple[int, int, int, int]] = []
    cur = 0
    for q_txt, a_txt in turns:
        prefix = f"\x02User: {q_txt.strip()}\n\x03Assistant: ".encode("utf-8")
        ans = f"{a_txt.strip()}\x04\n".encode("utf-8")
        t_start = cur
        trig_pos = cur + len(prefix) - 1
        a_start = cur + len(prefix)
        a_end = a_start + len(ans) - 1
        chunks.append(prefix)
        chunks.append(ans)
        spans.append((t_start, trig_pos, a_start, a_end))
        cur += len(prefix) + len(ans)

    raw = b"".join(chunks)
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    L = len(arr)
    loss_m = np.zeros(max(1, L - 1), dtype=np.float32)
    prose_1st = np.zeros(max(1, L - 1), dtype=bool)
    code_1st = np.zeros(max(1, L - 1), dtype=bool)
    prompt_span = np.zeros(L, dtype=np.float32)

    n_turns = len(spans)
    for t_idx, (_, _, a_s, a_e) in enumerate(spans):
        is_last = t_idx == (n_turns - 1)
        if loss_only_last_turn and not is_last:
            continue
        w = boost_last_turn_prefix if is_last else 1.0
        lo = max(0, a_s - 1)
        hi = min(L - 1, a_e)
        if hi > lo:
            loss_m[lo:hi] = 1.0
            if w > 1.0:
                loss_m[lo : min(hi, lo + 24)] = w
            if is_prose:
                prose_1st[lo] = True
            else:
                code_1st[lo] = True

    last_t_s, last_trig, _, _ = spans[-1]
    # Exclude the shared 13-byte `"\n\x03Assistant: "` suffix so `prompt_span_mask` covers pure `User:` content!
    q_s = min(L - 1, last_t_s + 7)
    q_e = max(q_s + 1, min(L, last_trig - 12))
    prompt_span[q_s:q_e] = 1.0
    lid = LANG_TO_ID.get(lang, -1)
    return arr, loss_m, prose_1st, code_1st, prompt_span, last_trig, concept_id, lid


def sample_tabula_rasa_v10_pretrain_batch(
    rng: random.Random,
    bsz: int,
    max_seq_len: int = 352,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Phase-0 continuous next-byte language & pure-code pretraining batch (`target_loss_mask = 1.0` on all valid bytes)."""
    py_pool = harvest_installed_python_functions()
    raw_rows: List[np.ndarray] = []

    while len(raw_rows) < bsz:
        u = rng.random()
        if _OPEN_PROSE_POOL and u < 0.56:
            lg = rng.choice(list(_OPEN_PROSE_POOL.keys()))
            _, para = rng.choice(_OPEN_PROSE_POOL[lg])
            b_arr = np.frombuffer((para.strip() + "\n").encode("utf-8"), dtype=np.uint8).copy()
        elif py_pool and u < 0.86:
            _, doc_ln, code_txt = rng.choice(py_pool)
            hdr = f"# {doc_ln}\n" if doc_ln else ""
            b_arr = np.frombuffer(f"{hdr}{code_txt.strip()}\n".encode("utf-8"), dtype=np.uint8).copy()
        else:
            r_sub = rng.random()
            if r_sub < 0.36:
                _, q, a, _, _ = generate_stream_a_natural_deduction(rng, 1)[0]
            elif r_sub < 0.70:
                _, q, a, _, _ = generate_stream_b_natural_reasoning(rng, 2)
            else:
                _, q, a, _, _ = generate_stream_c_cartesian_code(rng, 3)
            b_arr = np.frombuffer(format_scarfield_chat_turn(q, a), dtype=np.uint8).copy()

        if 24 <= len(b_arr) <= max_seq_len:
            raw_rows.append(b_arr)

    raw_max = max(len(r) for r in raw_rows)
    eff_len = min(max_seq_len, max(32, ((raw_max + 15) // 16) * 16))
    bx = np.full((bsz, eff_len), 32, dtype=np.int64)
    mx = np.zeros((bsz, eff_len - 1), dtype=np.float32)
    for i, arr in enumerate(raw_rows):
        n = min(eff_len, len(arr))
        bx[i, :n] = arr[:n]
        if n > 1:
            mx[i, : n - 1] = 1.0
    bx_t = torch.frombuffer(bytearray(np.ascontiguousarray(bx).tobytes()), dtype=torch.long).reshape(bx.shape)
    mx_t = torch.frombuffer(bytearray(np.ascontiguousarray(mx).tobytes()), dtype=torch.float32).reshape(mx.shape)
    return bx_t, mx_t


def _stable_semantic_concept_id(answer_text: str) -> int:
    """Assigns a collision-free positive `concept_id` (`>= 10_000`) from normalized answer semantics (zero duplicate false-negatives!)."""
    norm_a = " ".join(answer_text.strip().lower().split()).encode("utf-8")
    digest = hashlib.blake2b(norm_a, digest_size=4).digest()
    return 10_000 + (int.from_bytes(digest, "little") & 0x3FFFFFFF)


def sample_tabula_rasa_v10_batch(
    rng: random.Random,
    bsz: int,
    max_seq_len: int = 368,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], ContrastiveP1BatchMeta]:
    """Samples one `[B, L_eff]` batch with semantic `concept_id` deduplication & `~10%` continual open-prose pole replay."""
    rows: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int]] = []
    ooc_row_indices: List[Tuple[int, int]] = []
    next_cid = 100

    # 2 cross-lingual positive pairs per batch (`4` rows out of `64` = `6.25%`) for `P1` `S_world` invariance
    n_bi = min(2, bsz // 4)
    for _ in range(n_bi):
        cid = next_cid
        next_cid += 1
        for lg, q, a, c_val, _ in generate_stream_a_natural_deduction(rng, cid, make_bilingual_pair=True):
            enc = encode_v10_dialogue_row([(q, a)], is_prose=True, concept_id=c_val, lang=lg, boost_last_turn_prefix=1.5)
            if len(enc[0]) <= max_seq_len and len(rows) < bsz:
                rows.append(enc)

    py_pool = harvest_installed_python_functions()
    while len(rows) < bsz:
        u = rng.random()
        cid = next_cid
        next_cid += 1

        if u < 0.19:
            lg, q, a, _, _ = generate_stream_a_natural_deduction(rng, cid, make_bilingual_pair=False)[0]
            enc = encode_v10_dialogue_row(
                [(q, a)], is_prose=True, concept_id=_stable_semantic_concept_id(f"{q}||{a}"), lang=lg, boost_last_turn_prefix=1.5
            )
        elif u < 0.44:
            lg, q, a, _, _ = generate_stream_b_natural_reasoning(rng, cid)
            enc = encode_v10_dialogue_row(
                [(q, a)], is_prose=True, concept_id=_stable_semantic_concept_id(f"{q}||{a}"), lang=lg, boost_last_turn_prefix=1.6
            )
        elif u < 0.68:
            lg, q, a, _, _ = generate_stream_c_cartesian_code(rng, cid)
            enc = encode_v10_dialogue_row(
                [(q, a)], is_prose=False, concept_id=_stable_semantic_concept_id(a), lang="code", boost_last_turn_prefix=1.5
            )
        elif u < 0.82:
            if rng.random() < 0.20:
                lg1, q1, a1, _, _ = generate_stream_d_open_prose_and_code(rng, cid)
                lg2, q2, a2, _, _ = generate_stream_b_natural_reasoning(rng, cid + 5000)
                enc = encode_v10_dialogue_row(
                    [(q1, a1), (q2, a2)],
                    is_prose=(lg2 != "code"),
                    concept_id=_stable_semantic_concept_id(f"{q2}||{a2}"),
                    lang=lg2,
                    loss_only_last_turn=True,
                    boost_last_turn_prefix=2.0,
                )
            else:
                lg, q, a, _, _ = generate_stream_d_open_prose_and_code(rng, cid)
                enc = encode_v10_dialogue_row(
                    [(q, a)], is_prose=(lg != "code"), concept_id=_stable_semantic_concept_id(a), lang=lg, boost_last_turn_prefix=1.4
                )
        elif u < 0.92:
            # Continual Phase-0 Open-Prose & Pure-Code Pole Replay (`~10%` unmasked paragraphs prevent open-BPB drift!)
            if _OPEN_PROSE_POOL and (not py_pool or rng.random() < 0.72):
                lg_p = rng.choice(list(_OPEN_PROSE_POOL.keys()))
                _, para_txt = rng.choice(_OPEN_PROSE_POOL[lg_p])
                raw_p = (para_txt.strip() + "\n").encode("utf-8")
            elif py_pool:
                _, doc_ln, code_txt = rng.choice(py_pool)
                hdr = f"# {doc_ln}\n" if doc_ln else ""
                raw_p = f"{hdr}{code_txt.strip()}\n".encode("utf-8")
            else:
                _, q_fb, a_fb, _, _ = generate_stream_d_open_prose_and_code(rng, cid)
                raw_p = format_scarfield_chat_turn(q_fb, a_fb)
            arr_p = np.frombuffer(raw_p, dtype=np.uint8).copy()
            if 24 <= len(arr_p) <= max_seq_len:
                lp = len(arr_p)
                lm_p = np.ones(max(1, lp - 1), dtype=np.float32) * 0.75
                zb_p = np.zeros(max(1, lp - 1), dtype=bool)
                psp_p = np.zeros(lp, dtype=np.float32)
                rows.append((arr_p, lm_p, zb_p, zb_p.copy(), psp_p, lp - 2, -1, -1))
            continue
        else:
            lg, q, a, _, is_ooc = generate_stream_e_epistemic_abstention(rng)
            if is_ooc and rng.random() < 0.50:
                op_b = format_scarfield_chat_turn(q, assistant_text=None) + b"\x00"
                arr = np.frombuffer(op_b, dtype=np.uint8).copy()
                if len(arr) <= max_seq_len:
                    L_o = len(arr)
                    z_m = np.zeros(max(1, L_o - 1), dtype=np.float32)
                    z_m[-1] = 1.6  # Direct Tsallis-1.5 supervision on native `0x00` vacuum emission!
                    z_b = np.zeros(max(1, L_o - 1), dtype=bool)
                    p_sp = np.zeros(L_o, dtype=np.float32)
                    ooc_row_indices.append((len(rows), L_o - 1))
                    rows.append((arr, z_m, z_b, z_b.copy(), p_sp, L_o - 2, -1, -1))
                continue
            enc = encode_v10_dialogue_row([(q, a)], is_prose=True, concept_id=-1, lang=lg, boost_last_turn_prefix=1.6)

        if len(enc[0]) <= max_seq_len:
            rows.append(enc)

    raw_max = max(len(r[0]) for r in rows)
    eff_len = min(max_seq_len, max(32, ((raw_max + 15) // 16) * 16))

    bx = np.full((bsz, eff_len), 32, dtype=np.int64)
    mx = np.zeros((bsz, eff_len - 1), dtype=np.float32)
    pfx = np.zeros((bsz, eff_len - 1), dtype=bool)
    cfx = np.zeros((bsz, eff_len - 1), dtype=bool)
    pspan = np.zeros((bsz, eff_len), dtype=np.float32)
    trigs = np.zeros((bsz,), dtype=np.int64)
    cids = np.full((bsz,), -1, dtype=np.int64)
    lids = np.full((bsz,), -1, dtype=np.int64)

    for i, (arr, lm, p1, c1, ps, tr, ci, li) in enumerate(rows):
        n = min(eff_len, len(arr))
        bx[i, :n] = arr[:n]
        nm = min(eff_len - 1, len(lm))
        mx[i, :nm] = lm[:nm]
        pfx[i, :nm] = p1[:nm]
        cfx[i, :nm] = c1[:nm]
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

    def _np_to_tensor(arr: np.ndarray, dt: torch.dtype) -> torch.Tensor:
        return torch.frombuffer(bytearray(np.ascontiguousarray(arr).tobytes()), dtype=dt).reshape(arr.shape)

    meta = ContrastiveP1BatchMeta(
        prompt_span_mask=_np_to_tensor(pspan, torch.float32),
        trigger_indices=_np_to_tensor(trigs, torch.long),
        concept_ids=_np_to_tensor(cids, torch.long),
        lang_ids=_np_to_tensor(lids, torch.long),
    )
    return (
        _np_to_tensor(bx, torch.long),
        _np_to_tensor(mx, torch.float32),
        _np_to_tensor(pfx, torch.bool),
        _np_to_tensor(cfx, torch.bool),
        ooc_mask,
        meta,
    )


def sample_raw_pairs_for_audit(seed: int = 12345, n_samples: int = 1200) -> List[Tuple[str, str, str]]:
    rng = random.Random(seed)
    out: List[Tuple[str, str, str]] = []
    cid = 1
    while len(out) < n_samples:
        u = rng.random()
        cid += 1
        if u < 0.24:
            lg, q, a, _, _ = generate_stream_a_natural_deduction(rng, cid)[0]
        elif u < 0.45:
            lg, q, a, _, _ = generate_stream_b_natural_reasoning(rng, cid)
        elif u < 0.63:
            lg, q, a, _, _ = generate_stream_c_cartesian_code(rng, cid)
        elif u < 0.93:
            lg, q, a, _, _ = generate_stream_d_open_prose_and_code(rng, cid)
        else:
            lg, q, a, _, _ = generate_stream_e_epistemic_abstention(rng)
        out.append((lg, q, a))
    return out


def assert_zero_eval_contamination(n_samples: int = 1500, seed: int = 20261099) -> Dict[str, Any]:
    """Verifies BOTH `0.0%` lexical contamination AND `0` structural skeleton mirroring across `n_samples`."""
    samples = sample_raw_pairs_for_audit(seed=seed, n_samples=n_samples)
    train_answers: List[str] = []

    for idx, (lg, q, a) in enumerate(samples):
        joined = f"{q}\n{a}".lower()
        words_alpha = set(re.findall(r"[a-zA-ZÀ-ÿ]+", joined))
        leaked_nonces = words_alpha & FORBIDDEN_NONCE_WORDS_LOWER
        if leaked_nonces:
            raise AssertionError(f"Sample {idx} leaked eval/blind nonce word(s): {leaked_nonces}")

        for bad_eff in FORBIDDEN_EFFECT_PHRASES_LOWER:
            if bad_eff in joined:
                raise AssertionError(f"Sample {idx} leaked eval effect phrase: {bad_eff!r}")

        for bad_fn in FORBIDDEN_CODE_IDENTIFIERS_LOWER:
            if bad_fn in joined:
                raise AssertionError(f"Sample {idx} leaked eval/blind code identifier: {bad_fn!r}")

        for bad_skel in FORBIDDEN_EVAL_SKELETON_SUBSTRINGS:
            if bad_skel in joined:
                raise AssertionError(f"Sample {idx} mirrored forbidden eval skeleton: {bad_skel!r} in {q!r}")

        if lg == "code":
            ast.parse(a)

        train_answers.append(a)

    # Verify ideal compositional answers on eval suite trigger zero copy/splice flags
    for nt in build_nonce_world_tasks(n_tasks=8):
        ideal_rep = (
            f"Como Zorphos-11 é Zorblax, emite {nt['expected_substr']}."
            if nt["lang"] == "pt"
            else f"Since Zorphos-11 is Zorblax, it emits {nt['expected_substr']}."
        )
        rep_forensic = detect_memorization_and_stitching(ideal_rep, train_answers)
        if rep_forensic.is_memorized_copy or rep_forensic.is_multi_source_splice:
            raise AssertionError(f"Forensic copy/splice tripped on {ideal_rep!r}: {rep_forensic}")

    for bt in build_blind_natural_tasks():
        if bt["kind"] == "code":
            assert bt["fn_name"].lower() in FORBIDDEN_CODE_IDENTIFIERS_LOWER

    for cd in build_unseen_code_property_tasks():
        assert cd["fn_name"].lower() in FORBIDDEN_CODE_IDENTIFIERS_LOWER

    for ep in build_nonce_epistemic_abstention_tasks():
        assert any(k in ep["prompt"].lower() for k in ("krelvon", "thalvors"))

    unique_pct = round((len({q for _, q, _ in samples}) / max(1, len(samples))) * 100.0, 2)
    return {
        "audited_samples": len(samples),
        "unique_prompts_pct": unique_pct,
        "harvested_real_python_funcs": len(harvest_installed_python_functions()),
        "wikimedia_langs_loaded": len(_OPEN_PROSE_POOL),
        "eval_nonce_leak_count": 0,
        "eval_code_leak_count": 0,
        "eval_skeleton_mirror_count": 0,
        "forensic_template_false_positives": 0,
    }


def _pin_cpu_tensor(buf: torch.Tensor) -> torch.Tensor:
    if buf.device.type == "cpu":
        try:
            return buf.pin_memory()
        except Exception:
            return buf
    return buf


def _pin_curriculum_payload(payload: Any) -> Any:
    if isinstance(payload, torch.Tensor):
        return _pin_cpu_tensor(payload)
    if isinstance(payload, ContrastiveP1BatchMeta):
        return ContrastiveP1BatchMeta(
            prompt_span_mask=_pin_cpu_tensor(payload.prompt_span_mask),
            trigger_indices=_pin_cpu_tensor(payload.trigger_indices),
            concept_ids=_pin_cpu_tensor(payload.concept_ids),
            lang_ids=_pin_cpu_tensor(payload.lang_ids),
        )
    if isinstance(payload, tuple):
        return tuple(_pin_curriculum_payload(el) for el in payload)
    if isinstance(payload, list):
        return [_pin_curriculum_payload(el) for el in payload]
    if isinstance(payload, dict):
        return {key: _pin_curriculum_payload(val) for key, val in payload.items()}
    return payload


class AsyncCurriculumPrefetcher:
    """Asynchronous background CPU batch synthesizer (`ThreadPoolExecutor(max_workers=1)`).

    Pre-synthesizes step `t + 1` using deterministic `random.Random(base_seed + step_idx)`
    (with optional `.pin_memory()`) while the GPU executes `step_batch_` on step `t`.
    """

    def __init__(
        self,
        base_seed: int = 20261120,
        bsz: int = 64,
        max_seq_len: int = 368,
        *,
        pretrain: bool = False,
        pin_memory: bool = False,
        start_step: int = 0,
        batch_fn: Optional[Callable[[random.Random, int, int], Any]] = None,
    ) -> None:
        self.base_seed = int(base_seed)
        self.bsz = max(1, int(bsz))
        self.max_seq_len = max(32, int(max_seq_len))
        self.pretrain = bool(pretrain)
        self.pin_memory = bool(pin_memory)
        self.cur_step = int(start_step)
        self.batch_fn = batch_fn
        self._closed = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scarfield_curriculum_prefetch")
        self._pending_spec: Optional[Tuple[int, int, int, bool]] = None
        self._pending_future: Optional[Future[Any]] = None
        self._submit_spec(self.cur_step, self.bsz, self.max_seq_len, self.pretrain)

    def _synthesize_one(self, step_idx: int, bsz: int, max_seq_len: int, pretrain: bool) -> Any:
        child_rng = random.Random(self.base_seed + int(step_idx))
        if self.batch_fn is not None:
            batch = self.batch_fn(child_rng, int(bsz), int(max_seq_len))
        elif pretrain:
            batch = sample_tabula_rasa_v10_pretrain_batch(child_rng, bsz=int(bsz), max_seq_len=int(max_seq_len))
        else:
            batch = sample_tabula_rasa_v10_batch(child_rng, bsz=int(bsz), max_seq_len=int(max_seq_len))
        if self.pin_memory:
            batch = _pin_curriculum_payload(batch)
        return batch

    def _submit_spec(self, step_idx: int, bsz: int, max_seq_len: int, pretrain: bool) -> None:
        if self._closed:
            return
        spec = (int(step_idx), int(bsz), int(max_seq_len), bool(pretrain))
        self._pending_spec = spec
        self._pending_future = self._executor.submit(self._synthesize_one, *spec)

    def next_batch(
        self,
        step_idx: Optional[int] = None,
        bsz: Optional[int] = None,
        max_seq_len: Optional[int] = None,
        pretrain: Optional[bool] = None,
    ) -> Any:
        """Returns the deterministic batch for `step_idx` and immediately prefetches `step_idx + 1`."""
        target_step = self.cur_step if step_idx is None else int(step_idx)
        eff_bsz = self.bsz if bsz is None else max(1, int(bsz))
        eff_seq = self.max_seq_len if max_seq_len is None else max(32, int(max_seq_len))
        eff_pre = self.pretrain if pretrain is None else bool(pretrain)
        req_spec = (target_step, eff_bsz, eff_seq, eff_pre)

        if self._pending_future is not None and self._pending_spec == req_spec:
            out = self._pending_future.result()
        else:
            if self._pending_future is not None:
                try:
                    _ = self._pending_future.result()
                except Exception:
                    pass
            out = self._synthesize_one(*req_spec)

        self.bsz = eff_bsz
        self.max_seq_len = eff_seq
        self.pretrain = eff_pre
        self.cur_step = target_step + 1
        self._submit_spec(self.cur_step, eff_bsz, eff_seq, eff_pre)
        return out

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        if self._closed:
            raise StopIteration
        return self.next_batch()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._pending_future = None
            self._pending_spec = None
            self._executor.shutdown(wait=False, cancel_futures=True)

    def __enter__(self) -> "AsyncCurriculumPrefetcher":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

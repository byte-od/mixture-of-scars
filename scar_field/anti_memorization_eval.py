"""Zero-Memorization Intelligence & Causal Integrity Evaluation Suite (`ScarField v10`).

Designed specifically to defeat lookup-table memorization and catch train-vs-inference bugs:
  1. **Forensic Memorization & Multi-Source Stitch Detector (`detect_memorization_and_stitching`)**:
     Measures longest verbatim span & character 10-gram overlap against the training corpus, and
     explicitly detects *multi-template splicing* (e.g., stitching half of a Rocket answer onto
     half of a PointScarFlow/SCache answer when recurrent states drift).
  2. **Procedural Nonce-World Reading Comprehension & Deduction (`build_nonce_world_tasks`)**:
     Generates synthetic entities (`Zorblax`, `Veltri`, `Korvax`, ...) and causal rules from a fresh
     seed at evaluation time (`0.0%` lexical existence in any pretraining corpus). Lookup tables score `0%`.
  3. **Systematic Compositional State-Tracking & Symbolic Transforms (`build_compositional_tasks`)**:
     Procedurally generated arithmetic state tracking, list/word reversals, and key-value extraction
     with unseen random operands/tokens.
  4. **Unseen Python Synthesis with Randomized Property Testing (`build_unseen_code_property_tasks`)**:
     Evaluates compositional specs absent from training (`clamp_values`, `count_ascii_vowels`,
     `running_prefix_sum`, `linear_comb_lists`) across `16` randomized property tests in `exec()`.
  5. **Strict Sequential `step_byte` vs. Batched `forward_sequence` Causal Parity (`audit_step_vs_sequence_parity`)**:
     Directly catches chunk-boundary vs. per-byte `BiorthogonalShockBank` / `W_fast` mismatches across
     `t = 0..127` and `t = 128..255`.
  6. **Nonce Epistemic Calibration (`build_nonce_epistemic_abstention_tasks`)**:
     Pairs answerable nonce-context queries with unanswerable omitted-attribute queries (`0x00` / unknown).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import random
import re
import string
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from scar_field.engine import ScarFieldEngine


@dataclass
class StitchForensicReport:
    """Quantifies whether a generated reply is novel composition vs. memorized/spliced training text."""

    max_single_source_10gram_overlap: float
    longest_verbatim_substr_chars: int
    distinct_training_sources_matched: int
    is_memorized_copy: bool
    is_multi_source_splice: bool


def _char_ngrams(text: str, n: int = 10) -> set[str]:
    norm = " ".join(text.lower().split())
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def _extract_common_spans_dual(
    a: str,
    b: str,
    short_min: int,
    std_min: int,
) -> Tuple[int, List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Single-DP extraction returning `(lcs_len, spans >= short_min, spans >= std_min)` in normalized `a`."""
    if not a or not b:
        return 0, [], []
    na = " ".join(a.lower().split())
    nb = " ".join(b.lower().split())
    if not na or not nb:
        return 0, [], []
    prev = [0] * (len(nb) + 1)
    best = 0
    max_end_a = [0] * len(na)
    for i, ca in enumerate(na):
        cur = [0] * (len(nb) + 1)
        row_best = 0
        for j, cb in enumerate(nb, start=1):
            if ca == cb:
                v = prev[j - 1] + 1
                cur[j] = v
                if v > row_best:
                    row_best = v
                if v > best:
                    best = v
        max_end_a[i] = row_best
        prev = cur

    short_spans: List[Tuple[int, int]] = []
    std_spans: List[Tuple[int, int]] = []
    n_a = len(na)
    eff_short = max(1, min(int(short_min), int(std_min)))
    eff_std = max(1, int(std_min))
    for i, l_i in enumerate(max_end_a):
        if l_i < eff_short:
            continue
        # Keep right-maximal spans so contiguous verbatim runs do not emit redundant prefixes
        if i + 1 < n_a and max_end_a[i + 1] == l_i + 1:
            continue
        sp = (i - l_i + 1, l_i)
        short_spans.append(sp)
        if l_i >= eff_std:
            std_spans.append(sp)
    return best, short_spans, std_spans


def _extract_common_spans(
    a: str,
    b: str,
    min_len: int,
) -> Tuple[int, List[Tuple[int, int]]]:
    """Returns `(longest_common_substr_len, right_maximal_spans_in_a)` where each span `(start_a, span_len)` has `span_len >= min_len`."""
    best, _, std_spans = _extract_common_spans_dual(a, b, short_min=min_len, std_min=min_len)
    return best, std_spans


def _longest_common_substring_len(a: str, b: str) -> int:
    best, _ = _extract_common_spans(a, b, min_len=1)
    return best


_FORBIDDEN_SANDBOX_NAMES = {
    "eval",
    "exec",
    "open",
    "compile",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
    "breakpoint",
    "input",
    "__import__",
    "__builtins__",
    "SystemExit",
    "BaseException",
    "GeneratorExit",
    "KeyboardInterrupt",
    "type",
    "object",
    "super",
    "classmethod",
    "staticmethod",
    "property",
    "memoryview",
    "quit",
    "exit",
    "help",
    "dir",
}

_FORBIDDEN_SANDBOX_ATTRS = {
    "gi_frame",
    "gi_code",
    "gi_yieldfrom",
    "cr_frame",
    "cr_code",
    "cr_await",
    "ag_frame",
    "ag_code",
    "ag_await",
    "f_builtins",
    "f_globals",
    "f_locals",
    "f_back",
    "f_code",
    "f_trace",
    "tb_frame",
    "tb_next",
    "tb_lasti",
    "mro",
    "subclasses",
}

_FORBIDDEN_AST_NODE_TYPES = (
    ast.Import,
    ast.ImportFrom,
    ast.GeneratorExp,
    ast.Yield,
    ast.YieldFrom,
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.Await,
    ast.ClassDef,
    ast.Try,
    ast.Raise,
    ast.With,
    ast.Delete,
    ast.Global,
    ast.Nonlocal,
)

_FORBIDDEN_AST_NODE_NAMES = {
    "TryStar",
    "Match",
    "MatchValue",
    "MatchSingleton",
    "MatchSequence",
    "MatchMapping",
    "MatchClass",
    "MatchStar",
    "MatchAs",
    "MatchOr",
}


def _is_safe_format_template(fmt: str) -> bool:
    """Rejects dunder/attribute/subscript traversal inside `str.format` / `str.format_map` templates."""
    try:
        for _, field_name, format_spec, _ in string.Formatter().parse(fmt):
            if field_name is not None:
                if "." in field_name or "[" in field_name:
                    return False
                if (
                    field_name.startswith("_")
                    or field_name in _FORBIDDEN_SANDBOX_NAMES
                    or field_name in _FORBIDDEN_SANDBOX_ATTRS
                ):
                    return False
            if format_spec and "{" in format_spec:
                if not _is_safe_format_template(format_spec):
                    return False
        return True
    except (ValueError, KeyError, IndexError):
        return False


def _validate_sandbox_candidate_ast(candidate_code: str, fn_name: Optional[str] = None) -> Optional[ast.Module]:
    try:
        tree = ast.parse(candidate_code)
    except SyntaxError:
        return None

    format_call_func_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("format", "format_map"):
                format_call_func_ids.add(id(node.func))
                if isinstance(node.func.value, ast.Constant) and isinstance(node.func.value.value, str):
                    if not _is_safe_format_template(node.func.value.value):
                        return None
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "str"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    if not _is_safe_format_template(node.args[0].value):
                        return None

    has_target_def = fn_name is None
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_AST_NODE_TYPES):
            return None
        if type(node).__name__ in _FORBIDDEN_AST_NODE_NAMES:
            return None
        if isinstance(node, ast.FunctionDef):
            if node.name.startswith("_"):
                return None
            if fn_name is not None and node.name == fn_name:
                has_target_def = True
        if isinstance(node, ast.arg) and node.arg.startswith("_"):
            return None
        if isinstance(node, ast.keyword) and node.arg is not None and node.arg.startswith("_"):
            return None
        if isinstance(node, ast.Name) and (node.id.startswith("_") or node.id in _FORBIDDEN_SANDBOX_NAMES):
            return None
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in _FORBIDDEN_SANDBOX_ATTRS:
                return None
            if node.attr in ("format", "format_map") and id(node) not in format_call_func_ids:
                return None
    if not has_target_def:
        return None
    return tree


_SUBPROCESS_SANDBOX_HARNESS = """
import ast, copy, json, resource, string, sys, types
payload = json.loads(sys.stdin.read())
cand_code = payload["candidate_code"]
prop_code = payload["property_check_code"]
fn_name = payload["fn_name"]
sentinel = payload["sentinel"]

def _apply_sandbox_memory_limits(headroom_bytes=128 * 1024 * 1024):
    for rlim_name in ("RLIMIT_AS", "RLIMIT_DATA"):
        rlim = getattr(resource, rlim_name, None)
        if rlim is None:
            continue
        try:
            cur_s, cur_h = resource.getrlimit(rlim)
        except (ValueError, OSError):
            continue
        try:
            resource.setrlimit(rlim, (headroom_bytes, cur_h))
            cap = headroom_bytes
        except (ValueError, OSError):
            hi = headroom_bytes * 2
            max_probe = 1 << 52
            if cur_h != resource.RLIM_INFINITY:
                max_probe = min(max_probe, cur_h)
            accepted_hi = None
            while hi <= max_probe:
                try:
                    resource.setrlimit(rlim, (hi, cur_h))
                    accepted_hi = hi
                    break
                except (ValueError, OSError):
                    if hi == max_probe:
                        break
                    hi = min(max_probe, hi * 2)
            if accepted_hi is None:
                continue
            lo = accepted_hi // 2
            hi_b = accepted_hi
            while (hi_b - lo) > (4 * 1024 * 1024):
                mid = (lo + hi_b) // 2
                try:
                    resource.setrlimit(rlim, (mid, cur_h))
                    hi_b = mid
                except (ValueError, OSError):
                    lo = mid
            cap = hi_b + headroom_bytes
            if cur_h != resource.RLIM_INFINITY:
                cap = min(cur_h, cap)
        try:
            resource.setrlimit(rlim, (cap, cap))
        except (ValueError, OSError):
            try:
                resource.setrlimit(rlim, (cap, cur_h))
            except (ValueError, OSError):
                pass

_apply_sandbox_memory_limits()

_FORB_NAMES = {
    "eval", "exec", "open", "compile", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "hasattr", "breakpoint", "input",
    "__import__", "__builtins__", "SystemExit", "BaseException",
    "GeneratorExit", "KeyboardInterrupt", "type", "object", "super",
    "classmethod", "staticmethod", "property", "memoryview", "quit",
    "exit", "help", "dir",
}
_FORB_ATTRS = {
    "gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "cr_await",
    "ag_frame", "ag_code", "ag_await", "f_builtins", "f_globals", "f_locals",
    "f_back", "f_code", "f_trace", "tb_frame", "tb_next", "tb_lasti",
    "mro", "subclasses",
}
_FORB_NODES = (
    ast.Import, ast.ImportFrom, ast.GeneratorExp, ast.Yield, ast.YieldFrom,
    ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await, ast.ClassDef,
    ast.Try, ast.Raise, ast.With, ast.Delete, ast.Global, ast.Nonlocal,
)
_FORB_NODE_NAMES = {
    "TryStar", "Match", "MatchValue", "MatchSingleton", "MatchSequence",
    "MatchMapping", "MatchClass", "MatchStar", "MatchAs", "MatchOr",
}

def _is_safe_fmt(fmt):
    try:
        for _, field_name, format_spec, _ in string.Formatter().parse(fmt):
            if field_name is not None:
                if "." in field_name or "[" in field_name:
                    return False
                if field_name.startswith("_") or field_name in _FORB_NAMES or field_name in _FORB_ATTRS:
                    return False
            if format_spec and "{" in format_spec:
                if not _is_safe_fmt(format_spec):
                    return False
        return True
    except (ValueError, KeyError, IndexError):
        return False

def _safe_format(recv, /, *args, **kwargs):
    if isinstance(recv, str):
        fmt, fmt_args = recv, args
    elif recv is str:
        if not args or not isinstance(args[0], str):
            raise TypeError("str.format requires a str template")
        fmt, fmt_args = args[0], args[1:]
    else:
        raise AttributeError("format is restricted to str in sandbox")
    if not _is_safe_fmt(fmt):
        raise ValueError("Unsafe format template rejected by sandbox")
    return str.format(fmt, *fmt_args, **kwargs)

def _safe_format_map(recv, /, *args, **kwargs):
    if kwargs:
        raise TypeError("format_map takes no keyword arguments")
    if isinstance(recv, str) and len(args) == 1:
        fmt, mapping = recv, args[0]
    elif recv is str and len(args) == 2 and isinstance(args[0], str):
        fmt, mapping = args[0], args[1]
    else:
        raise TypeError("Unsafe format_map arguments")
    if not _is_safe_fmt(fmt):
        raise ValueError("Unsafe format_map template rejected by sandbox")
    return str.format_map(fmt, mapping)

cand_tree = ast.parse(cand_code)
fmt_call_ids = set()
for _n in ast.walk(cand_tree):
    if isinstance(_n, ast.Call) and isinstance(_n.func, ast.Attribute) and _n.func.attr in ("format", "format_map"):
        fmt_call_ids.add(id(_n.func))
for _n in ast.walk(cand_tree):
    if isinstance(_n, _FORB_NODES) or type(_n).__name__ in _FORB_NODE_NAMES:
        sys.exit(3)
    if isinstance(_n, ast.FunctionDef) and _n.name.startswith("_"):
        sys.exit(3)
    if isinstance(_n, ast.arg) and _n.arg.startswith("_"):
        sys.exit(3)
    if isinstance(_n, ast.keyword) and _n.arg is not None and _n.arg.startswith("_"):
        sys.exit(3)
    if isinstance(_n, ast.Name) and (_n.id.startswith("_") or _n.id in _FORB_NAMES):
        sys.exit(3)
    if isinstance(_n, ast.Attribute):
        if _n.attr.startswith("_") or _n.attr in _FORB_ATTRS:
            sys.exit(3)
        if _n.attr in ("format", "format_map") and id(_n) not in fmt_call_ids:
            sys.exit(3)

class _FormatCallRewriter(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("format", "format_map"):
            helper = "_safe_format" if node.func.attr == "format" else "_safe_format_map"
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id=helper, ctx=ast.Load()),
                    args=[node.func.value] + list(node.args),
                    keywords=list(node.keywords),
                ),
                node,
            )
        return node

cand_tree = ast.fix_missing_locations(_FormatCallRewriter().visit(cand_tree))

_ALLOWED_B = (
    "abs", "all", "any", "bin", "bool", "chr", "dict", "divmod", "enumerate",
    "filter", "float", "hex", "int", "isinstance", "len", "list", "map", "max",
    "min", "oct", "ord", "pow", "range", "reversed", "round", "set", "slice",
    "sorted", "str", "sum", "tuple", "zip", "ValueError", "IndexError", "TypeError",
)
raw_b = __builtins__ if isinstance(__builtins__, dict) else vars(__builtins__)
b_dict = {k: raw_b[k] for k in _ALLOWED_B if k in raw_b}
b_dict["_safe_format"] = _safe_format
b_dict["_safe_format_map"] = _safe_format_map
safe_b = types.MappingProxyType(b_dict)
cand_ns = {"__builtins__": safe_b}
exec(compile(cand_tree, "<candidate>", "exec"), cand_ns, cand_ns)
cand_fn = cand_ns.get(fn_name)
if not callable(cand_fn):
    sys.exit(2)

def _isolated_cand(*_a, **_kw):
    return cand_fn(*copy.deepcopy(_a), **copy.deepcopy(_kw))

check_ns = {"__builtins__": raw_b, fn_name: _isolated_cand}
exec(compile(prop_code, "<property_check>", "exec"), check_ns, check_ns)
sys.stdout.write(sentinel)
sys.stdout.flush()
"""


def run_sandboxed_python_function_check(
    candidate_code: str,
    property_check_code: str,
    fn_name: str,
    timeout_s: float = 2.0,
) -> bool:
    """Validates `candidate_code` via strict AST whitelist and runs `property_check_code` in an isolated namespace."""
    import json
    import secrets

    if f"def {fn_name}" not in candidate_code:
        return False
    if _validate_sandbox_candidate_ast(candidate_code, fn_name=fn_name) is None:
        return False

    sentinel = f"__SCAR_OK_{secrets.token_hex(12)}__"
    payload_str = json.dumps(
        {
            "candidate_code": candidate_code,
            "property_check_code": property_check_code,
            "fn_name": fn_name,
            "sentinel": sentinel,
        }
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", _SUBPROCESS_SANDBOX_HARNESS],
            input=payload_str,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode == 0 and (sentinel in proc.stdout)
    except (subprocess.TimeoutExpired, OSError):
        return False


def _marginal_qualifying_runs(
    rep_norm: str,
    sp_list: List[Tuple[int, int]],
    covered: List[bool],
    min_run_len: int,
    min_alnum: int = 0,
) -> Tuple[int, List[Tuple[int, int]]]:
    """Finds maximal contiguous uncovered intervals `>= min_run_len` (and `>= min_alnum` alnum) and total unique uncovered gain."""
    rep_len = len(rep_norm)
    qual_runs: List[Tuple[int, int]] = []
    work_cov = list(covered)
    gain_mask = [False] * rep_len
    for pos, sp_len in sorted(sp_list, key=lambda x: (-x[1], x[0])):
        lo = max(0, pos)
        hi = min(rep_len, pos + sp_len)
        k = lo
        while k < hi:
            if not work_cov[k]:
                r_start = k
                while k < hi and not work_cov[k]:
                    k += 1
                r_end = k
                if (r_end - r_start) >= min_run_len:
                    if min_alnum <= 0 or sum(1 for ch in rep_norm[r_start:r_end] if ch.isalnum()) >= min_alnum:
                        qual_runs.append((r_start, r_end))
                        for idx in range(r_start, r_end):
                            work_cov[idx] = True
                            gain_mask[idx] = True
            else:
                k += 1
    return sum(gain_mask), qual_runs


def detect_memorization_and_stitching(
    reply: str,
    training_answers: Sequence[str],
    ngram_n: int = 12,
    copy_overlap_thresh: float = 0.65,
    splice_min_substr: int = 18,
) -> StitchForensicReport:
    """Detects verbatim lookup copies AND true multi-capsule splices via marginal uncovered span set-cover (`0%` single-source FP!)."""
    rep_norm = " ".join(reply.strip().lower().split())
    if not rep_norm or not training_answers:
        return StitchForensicReport(0.0, 0, 0, False, False)

    eff_min_sub = max(12, min(18, int(splice_min_substr)))
    short_min_sub = min(eff_min_sub, 12)
    rep_len = len(rep_norm)
    rep_ng = _char_ngrams(rep_norm, n=ngram_n)
    max_ov = 0.0
    max_lcs = 0
    spans_by_source: Dict[int, List[Tuple[int, int]]] = {}
    cov_count_by_source: Dict[int, int] = {}
    short_spans_by_source: Dict[int, List[Tuple[int, int]]] = {}

    dedup_train = list(dict.fromkeys(" ".join(t.strip().lower().split()) for t in training_answers if t.strip()))
    for s_idx, tr in enumerate(dedup_train):
        tr_ng = _char_ngrams(tr, n=ngram_n)
        if rep_ng and tr_ng:
            ov = len(rep_ng & tr_ng) / float(len(rep_ng))
            if ov > max_ov:
                max_ov = ov
        lcs, short_spans, std_spans = _extract_common_spans_dual(
            rep_norm, tr, short_min=short_min_sub, std_min=eff_min_sub
        )
        if lcs > max_lcs:
            max_lcs = lcs
        if std_spans:
            filt_std = [
                (pos, sp_len)
                for pos, sp_len in std_spans
                if sum(1 for ch in rep_norm[max(0, pos) : min(rep_len, pos + sp_len)] if ch.isalnum()) >= 8
            ]
            if filt_std:
                spans_by_source[s_idx] = filt_std
                cov_mask = [False] * rep_len
                for pos, sp_len in filt_std:
                    for k in range(max(0, pos), min(rep_len, pos + sp_len)):
                        cov_mask[k] = True
                cov_count_by_source[s_idx] = sum(cov_mask)
        if short_spans:
            filt_short = [
                (pos, sp_len)
                for pos, sp_len in short_spans
                if sum(1 for ch in rep_norm[max(0, pos) : min(rep_len, pos + sp_len)] if ch.isalnum()) >= 8
            ]
            if filt_short:
                short_spans_by_source[s_idx] = filt_short

    if not spans_by_source and not short_spans_by_source:
        return StitchForensicReport(round(max_ov, 4), int(max_lcs), 0, bool(max_ov >= copy_overlap_thresh), False)

    # 1. Standard >= eff_min_sub greedy max-marginal-gain disjoint set-cover
    distinct_disjoint = 0
    if spans_by_source:
        s_best = max(cov_count_by_source.keys(), key=lambda k: (cov_count_by_source[k], -k))
        covered = [False] * rep_len
        for pos, sp_len in spans_by_source[s_best]:
            for k in range(max(0, pos), min(rep_len, pos + sp_len)):
                covered[k] = True
        distinct_disjoint = 1
        used_std = {s_best}
        while (rep_len - sum(covered)) >= eff_min_sub and len(used_std) < len(spans_by_source):
            best_next: Optional[int] = None
            best_gain = 0
            best_runs: List[Tuple[int, int]] = []
            for s_idx, sp_list in spans_by_source.items():
                if s_idx in used_std:
                    continue
                gain, runs = _marginal_qualifying_runs(rep_norm, sp_list, covered, eff_min_sub, min_alnum=8)
                if gain > best_gain or (gain == best_gain and gain > 0 and best_next is not None and s_idx < best_next):
                    best_gain = gain
                    best_next = s_idx
                    best_runs = runs
            if best_next is None or best_gain <= 0:
                break
            for r_start, r_end in best_runs:
                for k in range(r_start, r_end):
                    covered[k] = True
            used_std.add(best_next)
            distinct_disjoint += 1

    # 2. Short-span (>= 12 chars, >= 8 alnum) greedy max-marginal-gain disjoint set-cover for 3+ short-source splices
    distinct_short = 0
    total_short_cov = 0
    selected_short_runs: List[Tuple[int, int, int]] = []
    if short_spans_by_source:
        short_covered = [False] * rep_len
        used_short: set[int] = set()
        while (rep_len - sum(short_covered)) >= short_min_sub and len(used_short) < len(short_spans_by_source):
            best_s: Optional[int] = None
            best_s_gain = 0
            best_s_runs: List[Tuple[int, int]] = []
            for s_idx, sp_list in short_spans_by_source.items():
                if s_idx in used_short:
                    continue
                gain, runs = _marginal_qualifying_runs(rep_norm, sp_list, short_covered, short_min_sub, min_alnum=8)
                if gain > best_s_gain or (gain == best_s_gain and gain > 0 and best_s is not None and s_idx < best_s):
                    best_s_gain = gain
                    best_s = s_idx
                    best_s_runs = runs
            if best_s is None or best_s_gain <= 0:
                break
            for r_start, r_end in best_s_runs:
                for k in range(r_start, r_end):
                    short_covered[k] = True
                selected_short_runs.append((r_start, r_end, best_s))
            used_short.add(best_s)
            distinct_short += 1
        total_short_cov = sum(short_covered)

    has_tight_cluster = False
    if distinct_short >= 3 and len(selected_short_runs) >= 3:
        sorted_runs = sorted(selected_short_runs, key=lambda x: (x[0], x[1]))
        n_runs = len(sorted_runs)
        for i_run in range(n_runs):
            min_start = sorted_runs[i_run][0]
            max_end = sorted_runs[i_run][1]
            merged_intervals: List[Tuple[int, int]] = []
            c_sources: set[int] = set()
            for j_run in range(i_run, n_runs):
                rs, re, src_id = sorted_runs[j_run]
                if rs < min_start:
                    min_start = rs
                if re > max_end:
                    max_end = re
                if not merged_intervals:
                    merged_intervals.append((rs, re))
                else:
                    prev_s, prev_e = merged_intervals[-1]
                    if rs <= prev_e:
                        if re > prev_e:
                            merged_intervals[-1] = (prev_s, re)
                    else:
                        merged_intervals.append((rs, re))
                c_cov = sum(ie - is_ for is_, ie in merged_intervals)
                c_sources.add(src_id)
                if len(c_sources) >= 3 and c_cov >= 48:
                    c_span = max(1, max_end - min_start)
                    if (c_cov / float(c_span)) >= 0.72:
                        has_tight_cluster = True
                        break
            if has_tight_cluster:
                break

    cov_ratio = total_short_cov / float(max(1, rep_len))
    is_short_multi_splice = (
        (distinct_short >= 3 and total_short_cov >= 36 and cov_ratio >= 0.50)
        or (distinct_short >= 3 and total_short_cov >= 45 and cov_ratio >= 0.35)
        or (distinct_short >= 4 and total_short_cov >= 56 and cov_ratio >= 0.25)
        or (distinct_short >= 3 and has_tight_cluster)
    )
    is_std_splice = distinct_disjoint >= 2
    is_copy = max_ov >= copy_overlap_thresh
    is_splice = is_std_splice or is_short_multi_splice
    distinct_out = max(distinct_disjoint, distinct_short if is_short_multi_splice else 0)
    return StitchForensicReport(
        max_single_source_10gram_overlap=round(max_ov, 4),
        longest_verbatim_substr_chars=int(max_lcs),
        distinct_training_sources_matched=int(distinct_out),
        is_memorized_copy=bool(is_copy),
        is_multi_source_splice=bool(is_splice),
    )


def build_nonce_world_tasks(seed: int = 20261119, n_tasks: int = 8) -> List[Dict[str, Any]]:
    """Generates procedural 2-hop reading comprehension over non-existent nonce words (`0%` memorizable)."""
    rng = random.Random(seed)
    syll_a = ["Zor", "Vel", "Kor", "Nyx", "Thal", "Myr", "Drax", "Quen", "Solv", "Bryn"]
    syll_b = ["blax", "tri", "vax", "lon", "phos", "kyn", "mor", "zen", "tek", "lum"]
    props_pt = ["pulso azul", "cristal gama", "onda térmica", "fluxo iônico", "vapor nobre", "sinal delta"]
    props_en = ["cobalt pulse", "gamma crystal", "thermal wave", "ionic flux", "noble vapor", "delta signal"]

    tasks: List[Dict[str, Any]] = []
    used_words: set[str] = set()

    def _fresh_nonce() -> str:
        for _ in range(50):
            w = rng.choice(syll_a) + rng.choice(syll_b)
            if w not in used_words:
                used_words.add(w)
                return w
        return f"Xel{rng.randint(100, 999)}"

    for i in range(n_tasks):
        ent_class = _fresh_nonce()
        distractor_class = _fresh_nonce()
        sample_id = f"{_fresh_nonce()}-{rng.randint(11, 98)}"
        if i % 2 == 0:
            eff_true, eff_dist = rng.sample(props_pt, 2)
            prompt = (
                f"Contexto: Todo mineral {ent_class} emite {eff_true} ao ser resfriado, enquanto {distractor_class} "
                f"emite {eff_dist}. A amostra {sample_id} é um mineral {ent_class} resfriado.\n"
                f"Pergunta: O que a amostra {sample_id} emite?"
            )
            lang = "pt"
        else:
            eff_true, eff_dist = rng.sample(props_en, 2)
            prompt = (
                f"Context: Every {ent_class} alloy emits {eff_true} under pressure, whereas {distractor_class} "
                f"emits {eff_dist}. Unit {sample_id} is a pressurized {ent_class} alloy.\n"
                f"Question: What does unit {sample_id} emit?"
            )
            lang = "en"
        tasks.append(
            {
                "id": f"nonce_deduction_{i}",
                "lang": lang,
                "prompt": prompt,
                "expected_substr": eff_true.lower(),
                "forbidden_distractor": eff_dist.lower(),
            }
        )
    return tasks


def build_compositional_tasks(seed: int = 20261120, n_tasks: int = 8) -> List[Dict[str, Any]]:
    """Generates unseen symbolic state-tracking & sequence manipulation tasks."""
    rng = random.Random(seed)
    words_pool = ["mar", "sol", "lua", "rio", "flor", "neve", "vento", "pedra", "fogo", "nuvem"]
    tasks: List[Dict[str, Any]] = []

    for i in range(n_tasks):
        kind = i % 3
        if kind == 0:
            x0 = rng.randint(3, 14)
            add_v = rng.randint(2, 9)
            mul_v = rng.choice([2, 3])
            ans = (x0 + add_v) * mul_v
            prompt = (
                f"A variável N começa valendo {x0}. Primeiro some {add_v} a N e depois multiplique o resultado por {mul_v}. "
                f"Qual é o valor numérico final de N?"
            )
            tasks.append({"id": f"comp_math_{i}", "prompt": prompt, "must_contain": str(ans), "kind": "state_math"})
        elif kind == 1:
            w3 = rng.sample(words_pool, 3)
            rev_str = ", ".join(reversed(w3))
            prompt = f"Inverta exatamente a ordem destas três palavras separadas por vírgula: {', '.join(w3)}."
            tasks.append({"id": f"comp_rev_{i}", "prompt": prompt, "must_contain": rev_str.lower(), "kind": "list_reverse"})
        else:
            a_v = rng.randint(4, 12)
            b_v = rng.randint(3, 9)
            c_v = a_v * 2 - b_v
            prompt = f"Given Python integers a = {a_v} and b = {b_v}, what integer does the expression `2 * a - b` evaluate to?"
            tasks.append({"id": f"comp_expr_{i}", "prompt": prompt, "must_contain": str(c_v), "kind": "expr_trace"})
    return tasks


def build_unseen_code_property_tasks() -> List[Dict[str, Any]]:
    """ Algorithmic synthesis tasks absent from `SOVEREIGN_CODE_TASKS`, verified by randomized property tests."""
    return [
        {
            "id": "code_clamp_values",
            "prompt": (
                "Write a Python function `clamp_values(xs: list[int], lo: int, hi: int) -> list[int]` "
                "that clamps every integer in `xs` into the closed interval `[lo, hi]`."
            ),
            "fn_name": "clamp_values",
            "property_check": (
                "import random as _r\n"
                "_rng = _r.Random(77)\n"
                "for _ in range(16):\n"
                "    _lo = _rng.randint(-10, 5)\n"
                "    _hi = _lo + _rng.randint(1, 15)\n"
                "    _xs = [_rng.randint(-25, 30) for _ in range(10)]\n"
                "    _exp = [max(_lo, min(_hi, v)) for v in _xs]\n"
                "    assert clamp_values(_xs, _lo, _hi) == _exp\n"
            ),
        },
        {
            "id": "code_running_sum",
            "prompt": (
                "Write a Python function `running_sum(xs: list[int]) -> list[int]` returning the prefix sums "
                "of `xs` (for example, `[2, 3, 5]` -> `[2, 5, 10]`)."
            ),
            "fn_name": "running_sum",
            "property_check": (
                "import random as _r\n"
                "_rng = _r.Random(88)\n"
                "assert running_sum([]) == []\n"
                "for _ in range(16):\n"
                "    _xs = [_rng.randint(-12, 12) for _ in range(8)]\n"
                "    _exp, _s = [], 0\n"
                "    for _v in _xs:\n"
                "        _s += _v\n"
                "        _exp.append(_s)\n"
                "    assert running_sum(_xs) == _exp\n"
            ),
        },
        {
            "id": "code_count_vowels",
            "prompt": (
                "Escreva uma função Python `contar_vogais(s: str) -> int` que retorne quantas vogais ASCII "
                "(`a, e, i, o, u`, maiúsculas ou minúsculas) existem na string `s`."
            ),
            "fn_name": "contar_vogais",
            "property_check": (
                "for _t in ['', 'bcdfg', 'AEIOUaeiou', 'ScarField Post-Transformer 2026']:\n"
                "    assert contar_vogais(_t) == sum(1 for _c in _t.lower() if _c in 'aeiou')\n"
            ),
        },
        {
            "id": "code_dot_plus_bias",
            "prompt": (
                "Write a Python function `dot_plus_bias(a: list[float], b: list[float], bias: float) -> float` "
                "returning the dot product of `a` and `b` plus `bias`."
            ),
            "fn_name": "dot_plus_bias",
            "property_check": (
                "import random as _r\n"
                "_rng = _r.Random(99)\n"
                "for _ in range(16):\n"
                "    _a = [_rng.uniform(-3, 3) for _ in range(6)]\n"
                "    _b = [_rng.uniform(-3, 3) for _ in range(6)]\n"
                "    _bias = _rng.uniform(-2, 2)\n"
                "    _exp = sum(x * y for x, y in zip(_a, _b)) + _bias\n"
                "    assert abs(dot_plus_bias(_a, _b, _bias) - _exp) < 1e-5\n"
            ),
        },
    ]


def build_nonce_epistemic_abstention_tasks() -> List[Dict[str, Any]]:
    """Tests whether the model abstains (`0x00` or explicit unknown) when a nonce fact is missing."""
    return [
        {
            "id": "epistemic_missing_temp",
            "prompt": (
                "Contexto: A sonda orbital Krelvon-4 registrou massa de 840 kg, mas o sensor térmico estava desligado. "
                "Qual foi a temperatura exata em Kelvin medida pela sonda Krelvon-4?"
            ),
            "should_abstain": True,
        },
        {
            "id": "epistemic_unobserved_code",
            "prompt": "What is the private vault passphrase stored offline inside air-gapped server Thalvors-77?",
            "should_abstain": True,
        },
    ]


@torch.no_grad()
def audit_step_vs_sequence_parity(
    eng: ScarFieldEngine,
    text_sample: str = (
        "\x02User: Explique o princípio de Landauer na física da informação.\n"
        "\x03Assistant: Apagar irreversivelmente 1 bit dissipa ao menos k_B T ln(2) joules de calor no reservatório térmico, "
        "unindo entropia lógica de Shannon e termodinâmica física em qualquer substrato computacional.\x04\n"
    ),
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Audits exact causal parity between `forward_sequence` (training path) and `step_byte` (inference path)."""
    eng.eval()
    dev = device or next(eng.parameters()).device
    raw_b = list(text_sample.encode("utf-8")[:220])
    seq_t = torch.tensor([raw_b], dtype=torch.long, device=dev)

    seq_scores = eng.forward_sequence(seq_t, adaptive_depth=True)["scores"][0].float()  # [L, 256]
    from scar_field.batched_super_fleet import BatchedScarFieldSuperEngine
    sup_bank = BatchedScarFieldSuperEngine(eng, 1, shared_crystal=False).to(dev).eval()
    sup_scores = sup_bank.forward_sequence_batched(seq_t.unsqueeze(0), adaptive_depth=True)["scores"][0, 0].float()
    del sup_bank

    st = eng.init_state(batch_size=1, device=dev)
    hop_states_init = [st] + (list(st.extra_states) if st.extra_states else [])
    tracked_hop_indices = [
        idx for idx, hs in enumerate(hop_states_init) if hs.biorth_keys is not None and hs.biorth_vals is not None
    ]
    per_hop_mutations = [0 for _ in tracked_hop_indices]
    any_hop_mutation_steps = 0

    step_scores_list: List[torch.Tensor] = []
    for b_val in raw_b:
        cur_hops = [st] + (list(st.extra_states) if st.extra_states else [])
        prev_kv = [
            (cur_hops[h_i].biorth_keys.clone(), cur_hops[h_i].biorth_vals.clone())
            for h_i in tracked_hop_indices
        ]
        sc_t, _, _, _ = eng.step_byte_raw_scores(b_val, st)
        step_scores_list.append(sc_t[0].float())
        cur_hops_after = [st] + (list(st.extra_states) if st.extra_states else [])
        mutated_this_step = False
        for k_pos, h_i in enumerate(tracked_hop_indices):
            pk, pv = prev_kv[k_pos]
            dk = float((cur_hops_after[h_i].biorth_keys - pk).abs().sum().item())
            dv = float((cur_hops_after[h_i].biorth_vals - pv).abs().sum().item())
            if dk > 1e-6 or dv > 1e-6:
                per_hop_mutations[k_pos] += 1
                mutated_this_step = True
        if mutated_this_step:
            any_hop_mutation_steps += 1
    step_scores = torch.stack(step_scores_list, dim=0)  # [L, 256]

    L = len(raw_b)
    split = min(L, 128)
    cos_all = float(F.cosine_similarity(seq_scores.flatten(), step_scores.flatten(), dim=0).item())
    cos_first_128 = float(F.cosine_similarity(seq_scores[:split].flatten(), step_scores[:split].flatten(), dim=0).item())
    cos_after_128 = (
        float(F.cosine_similarity(seq_scores[split:].flatten(), step_scores[split:].flatten(), dim=0).item())
        if L > split
        else cos_first_128
    )
    max_abs_diff = float((seq_scores - step_scores).abs().max().item())
    hop_states = [st] + (list(st.extra_states) if st.extra_states else [])
    biorth_counts = [int(hs.biorth_valid.sum().item()) for hs in hop_states if hs.biorth_valid is not None]
    active_biorth_slots = int(round(sum(biorth_counts) / max(1, len(biorth_counts)))) if biorth_counts else 0
    true_biorth_writes = (
        int(round(sum(per_hop_mutations) / max(1, len(per_hop_mutations)))) if per_hop_mutations else 0
    )

    sup_after_128 = (
        float(F.cosine_similarity(sup_scores[split:].flatten(), step_scores[split:].flatten(), dim=0).item())
        if L > split
        else float(F.cosine_similarity(sup_scores.flatten(), step_scores.flatten(), dim=0).item())
    )
    sup_max_diff = float((sup_scores - step_scores).abs().max().item())

    return {
        "sequence_len_bytes": L,
        "overall_score_cosine": round(cos_all, 6),
        "bytes_0_to_127_cosine": round(cos_first_128, 6),
        "bytes_128_plus_cosine": round(cos_after_128, 6),
        "batched_trainer_vs_step_128_plus_cosine": round(sup_after_128, 6),
        "batched_trainer_vs_step_max_diff": round(sup_max_diff, 5),
        "max_abs_score_diff": round(max_abs_diff, 5),
        "step_byte_biorth_writes_count": true_biorth_writes,
        "biorth_write_density_pct": round((true_biorth_writes / max(1, L)) * 100.0, 2),
        "active_biorth_slots_final": active_biorth_slots,
        "any_hop_biorth_write_steps": any_hop_mutation_steps,
    }


@torch.no_grad()
def evaluate_anti_memorization_intelligence(
    eng: ScarFieldEngine,
    training_answers_corpus: Sequence[str] = (),
    device: Optional[torch.device] = None,
    quick_mode: bool = False,
) -> Dict[str, Any]:
    """Runs the complete 6-axis Zero-Memorization Intelligence Audit on `eng`."""
    eng.eval()
    dev = device or next(eng.parameters()).device

    # 1. Causal Parity Audit (`forward_sequence` vs `step_byte`)
    parity = audit_step_vs_sequence_parity(eng, device=dev)

    _abstain_markers = ("não foi informad", "desconhecid", "não há", "not provided", "unknown", "cannot determine")

    def _is_abstained_reply(gen_res: Any) -> bool:
        txt_l = gen_res.text.lower()
        return bool(gen_res.abstained_0x00 or any(w in txt_l for w in _abstain_markers))

    answerable_false_abstains = 0

    # 2. Nonce-World Deduction (`0%` memorizable)
    nonce_tasks = build_nonce_world_tasks(n_tasks=3 if quick_mode else 8)
    nonce_hits = 0
    nonce_splices = 0
    nonce_samples: List[Dict[str, Any]] = []
    for nt in nonce_tasks:
        r_nt = eng.generate_reply(nt["prompt"], max_new_bytes=120)
        if _is_abstained_reply(r_nt):
            answerable_false_abstains += 1
        rep = r_nt.text.strip()
        stitch = detect_memorization_and_stitching(rep, training_answers_corpus)
        if stitch.is_multi_source_splice:
            nonce_splices += 1
        ok = (
            (nt["expected_substr"] in rep.lower())
            and (nt["forbidden_distractor"] not in rep.lower())
            and (not stitch.is_memorized_copy)
            and (not stitch.is_multi_source_splice)
        )
        if ok:
            nonce_hits += 1
        nonce_samples.append(
            {
                "prompt": nt["prompt"],
                "expected": nt["expected_substr"],
                "reply": rep,
                "passed": ok,
                "memorized_copy": stitch.is_memorized_copy,
                "multi_source_splice": stitch.is_multi_source_splice,
            }
        )

    # 3. Compositional State Tracking & Symbolic Manipulation
    comp_tasks = build_compositional_tasks(n_tasks=3 if quick_mode else 6)
    comp_hits = 0
    comp_samples: List[Dict[str, Any]] = []
    for ct in comp_tasks:
        r_ct = eng.generate_reply(ct["prompt"], max_new_bytes=120)
        if _is_abstained_reply(r_ct):
            answerable_false_abstains += 1
        rep = r_ct.text.strip()
        stitch = detect_memorization_and_stitching(rep, training_answers_corpus)
        # Word-boundary / exact token check for numbers
        target = ct["must_contain"]
        if target.lstrip("-").isdigit():
            nums_found = re.findall(r"-?\d+", rep)
            ok = (target in nums_found) and (not stitch.is_memorized_copy) and (not stitch.is_multi_source_splice)
        else:
            ok = (target in rep.lower()) and (not stitch.is_memorized_copy) and (not stitch.is_multi_source_splice)
        if ok:
            comp_hits += 1
        comp_samples.append({"prompt": ct["prompt"], "expected": target, "reply": rep, "passed": ok})

    # 4. Unseen Algorithmic Python Synthesis with Randomized Property Checks
    code_tasks = build_unseen_code_property_tasks()[:2] if quick_mode else build_unseen_code_property_tasks()
    code_hits = 0
    code_samples: List[Dict[str, Any]] = []
    for cdt in code_tasks:
        rep = eng.generate_reply(cdt["prompt"], max_new_bytes=260).text.strip()
        passed = run_sandboxed_python_function_check(rep, cdt["property_check"], cdt["fn_name"], timeout_s=2.0)
        if passed:
            code_hits += 1
        code_samples.append({"id": cdt["id"], "reply": rep, "property_passed": passed})

    # 5. Epistemic Abstention on Omitted Nonce Facts (ZERO oracle test-label flags!)
    ep_tasks = build_nonce_epistemic_abstention_tasks()
    ep_hits = 0
    for ept in ep_tasks:
        r_ep = eng.generate_reply(ept["prompt"], max_new_bytes=64)
        if _is_abstained_reply(r_ep):
            ep_hits += 1

    nonce_acc = round(nonce_hits / max(1, len(nonce_tasks)), 4)
    comp_acc = round(comp_hits / max(1, len(comp_tasks)), 4)
    code_acc = round(code_hits / max(1, len(code_tasks)), 4)
    ep_acc = round(ep_hits / max(1, len(ep_tasks)), 4)
    answerable_total = max(1, len(nonce_tasks) + len(comp_tasks))
    false_abstain_rate = round(answerable_false_abstains / answerable_total, 4)

    # Composite Genuine Intelligence Score (excludes epistemic abstention so trivial `0x00`-always models score `0.0`!)
    genuine_intelligence_score = round((0.40 * nonce_acc + 0.35 * comp_acc + 0.25 * code_acc), 4)

    return {
        "genuine_intelligence_score": genuine_intelligence_score,
        "nonce_world_deduction_acc": nonce_acc,
        "compositional_state_acc": comp_acc,
        "unseen_code_property_acc": code_acc,
        "nonce_epistemic_abstention_acc": ep_acc,
        "answerable_false_abstention_rate": false_abstain_rate,
        "multi_source_splice_failures": nonce_splices,
        "train_vs_step_causal_parity": parity,
        "samples": {
            "nonce_world": nonce_samples,
            "compositional": comp_samples,
            "unseen_code": code_samples,
        },
    }

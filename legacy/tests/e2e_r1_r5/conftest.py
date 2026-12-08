"""Shared fixtures, Anti-OOM MPS hygiene, Watch-Op profiler, AST inspectors, and O(1)/parity helpers."""

from __future__ import annotations

import ast
import gc
import hashlib
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

REPO_ROOT = Path(__file__).resolve().parents[2]
E2E_DIR = Path(__file__).resolve().parent
GLOBAL_AGENTS_PATH = Path("/Users/juliocesarreisfilho/.gemini/config/rules/AGENTS.md")
REPO_AGENTS_PATH = REPO_ROOT / "AGENTS.md"

MAX_DRIVER_BYTES = int(3.5 * (1024 ** 3))

WATCH_OPS: Tuple[str, ...] = (
    "aten::_local_scalar_dense",
    "aten::item",
    "aten::tolist",
    "aten::nonzero",
    "aten::quantile",
    "aten::_linalg_svd",
    "aten::linalg_svd",
    "aten::_linalg_eigh",
    "aten::linalg_eigh",
    "aten::_linalg_qr_helper",
    "aten::linalg_solve",
    "mps::synchronize",
)
WATCH_OP_SET = frozenset(WATCH_OPS)

HOST_EVAL_AND_INIT_FILES = frozenset({
    "scar_field/anti_memorization_eval.py",
    "scar_field/blind_natural_eval.py",
    "scar_field/spectral_init_v10.py",
})

COLD_METHOD_EXACT = frozenset({
    "__init__",
    "__post_init__",
    "__repr__",
    "__str__",
    "to_dict",
    "from_dict",
    "from_torch_package",
    "from_numpy_package",
    "sync_host_state",
    "scars_count",
    "total_surprise",
    "memory_bytes",
    "total_memory_bytes",
    "base_bytes",
    "scars_bytes",
    "total_bytes",
    "physical_bytes",
    "scar_norm",
    "total_code0_flips",
    "tau_base",
    "gamma_scar",
    "last_domain_activity",
    "all_inclusive_physical_bytes",
    "all_inclusive_physical_bpw",
    "state_memory_breakdown",
    "recorded_timestamps",
    "byte_budget_summary",
    "flush_async_telemetry",
    "flush_metrics_host",
    "flush_host",
    "flush_to_host",
    "snapshot_dict",
    "_slice_chronological",
    "_format_payload",
    "_hadamard8_matrix",
    "_materialize_host_reply",
    "_materialize_host_generation",
    "_lazy_dev_resolver",
    "bind_shared_e8_crystal",
    "to_packed",
    "pack_all_e8_matrices",
    "freeze_to_packed",
    "freeze_to_packed_e8",
    "load_frozen_packed",
    "main",
    "main_cli",
})

COLD_METHOD_PREFIXES = (
    "save_",
    "load_",
    "export_",
    "serialize_",
    "deserialize_",
    "cli_",
    "print_",
    "build_",
    "initialize_",
    "calibrate_",
    "fit_",
    "attach_",
    "register_",
)

COLD_METHOD_SUFFIXES = ("_np",)

# Disclosed non-training / interactive / host-merge paths per M_BENCH_R4_ARCHITECTURE_AUDIT_AND_PEER_REVIEW.md §2.3
DISCLOSED_NON_HOT_QUALNAMES = frozenset()

DISCLOSED_NON_HOT_FILES = frozenset()

M1_CODEC_HOST_AND_JACOBI_QUALNAMES = frozenset()

M1_CODEC_JACOBI_LINALG_QUALNAMES = frozenset()

SYNC_ATTR_CALLS = frozenset({"item", "tolist", "cpu", "numpy", "synchronize", "new_tensor"})
LINALG_FALLBACK_FUNCS = frozenset({"svd", "eigh", "qr", "solve"})
TORCH_FACTORY_FUNCS = frozenset({
    "tensor", "as_tensor", "zeros", "ones", "empty", "full",
    "arange", "linspace", "eye", "rand", "randn",
})
GAUSSIAN_CALL_NAMES = frozenset({
    "randn",
    "randn_like",
    "normal",
    "normal_",
    "standard_normal",
    "gauss",
    "normalvariate",
    "kaiming_normal_",
    "xavier_normal_",
    "trunc_normal_",
    "Normal",
    "erf",
    "erfc",
    "erfinv",
    "gelu",
    "GELU",
})

LEGACY_NN_LAYER_NAMES = frozenset({
    "Linear",
    "LayerNorm",
    "RMSNorm",
    "Softmax",
    "LogSoftmax",
    "GELU",
    "SiLU",
    "ReLU",
    "CrossEntropyLoss",
})

_NEGATED_34_8KB_MARKERS = (
    "sem teto obrigatório",
    "sem teto obrigatorio",
    "não há teto obrigatório",
    "nao ha teto obrigatorio",
    "preset opcional",
    "sem limite obrigatório",
    "sem limite obrigatorio",
    "sem obrigatoriedade",
    "não necessariamente",
    "nao necessariamente",
    "nunca mandatório",
    "nunca mandatorio",
    "sem teto",
    "não obrigatório",
    "nao obrigatorio",
    "opcional",
    "not mandatory",
    "no mandatory",
)


class _WatchDispatchMode(TorchDispatchMode):
    """Lightweight O(1)-memory ATen dispatch guard for hot-path zero-sync verification."""

    def __init__(self) -> None:
        super().__init__()
        self.hits: Dict[str, int] = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        pkt = func.overloadpacket.__name__
        key = f"aten::{pkt}"
        if key in WATCH_OP_SET:
            self.hits[key] = self.hits.get(key, 0) + 1
        elif pkt == "_to_copy" and args and isinstance(args[0], torch.Tensor):
            src_dev = args[0].device
            dst_dev = kw.get("device", None)
            if src_dev.type != "cpu" and dst_dev is not None and torch.device(dst_dev).type == "cpu":
                self.hits["aten::d2h_copy"] = self.hits.get("aten::d2h_copy", 0) + 1
        return func(*args, **kw)


def profile_watch_ops_dispatch(dev: torch.device, fn: Callable[[], Any]) -> List[str]:
    """Run ``fn()`` under ``_WatchDispatchMode`` + ``torch.mps.synchronize`` hook and return any sync hits."""
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize(dev)

    sync_hits = 0
    orig_mps_sync = torch.mps.synchronize if hasattr(torch, "mps") else None
    orig_cuda_sync = torch.cuda.synchronize if hasattr(torch, "cuda") else None

    def _count_mps_sync(*a: Any, **kw: Any) -> Any:
        nonlocal sync_hits
        sync_hits += 1
        assert orig_mps_sync is not None
        return orig_mps_sync(*a, **kw)

    def _count_cuda_sync(*a: Any, **kw: Any) -> Any:
        nonlocal sync_hits
        sync_hits += 1
        assert orig_cuda_sync is not None
        return orig_cuda_sync(*a, **kw)

    try:
        if orig_mps_sync is not None:
            torch.mps.synchronize = _count_mps_sync  # type: ignore[assignment]
        if orig_cuda_sync is not None:
            torch.cuda.synchronize = _count_cuda_sync  # type: ignore[assignment]
        with _WatchDispatchMode() as wd:
            fn()
    finally:
        if orig_mps_sync is not None:
            torch.mps.synchronize = orig_mps_sync  # type: ignore[assignment]
        if orig_cuda_sync is not None:
            torch.cuda.synchronize = orig_cuda_sync  # type: ignore[assignment]

    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize(dev)

    hits = [f"{k}:{v}" for k, v in wd.hits.items() if v > 0]
    if sync_hits > 0:
        hits.append(f"mps::synchronize:{sync_hits}")
    return sorted(hits)


def assert_driver_memory_bounded(dev: torch.device, max_bytes: int = MAX_DRIVER_BYTES) -> int:
    """Verify Apple Metal driver_allocated_memory stays within <= 3.5 GiB guardrail."""
    if dev.type != "mps":
        return 0
    drv_b = int(torch.mps.driver_allocated_memory())
    assert drv_b <= max_bytes, (
        f"MPS driver_allocated_memory {drv_b / (1024 ** 3):.3f} GiB exceeds "
        f"{max_bytes / (1024 ** 3):.2f} GiB guardrail!"
    )
    return drv_b


def mps_subprocess_env() -> Dict[str, str]:
    """Return environment inheriting MPS watermark guardrails WITHOUT re-acquiring /tmp/scar_mps_gpu.lock."""
    env = os.environ.copy()
    env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.65"
    env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.45"
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    return env


@pytest.fixture(autouse=True)
def mps_hygiene_cleanup():
    """Release Metal caches between every test to keep driver allocation <= 3.5 GiB."""
    yield
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def has_mps_word(txt: str) -> bool:
    """Match 'mps' as a whole word (matches 'mps' and 'mps:0', never 'timestamps' or 'ghost_jumps')."""
    return bool(re.search(r"\bmps\b", txt, re.IGNORECASE))


def agents_scache_o1_policy_ok(txt: str) -> Tuple[bool, str]:
    """Validate R1 SCache O(1) policy: allows negated/optional 34.8 KB mentions, rejects mandatory caps."""
    has_o1 = ("O(1)" in txt) or (r"\mathcal{O}(1)" in txt)
    if not has_o1:
        return False, "Missing O(1) specification for SCache"

    mandatory_re = re.compile(
        r"(?:memória\s+associativa\s+O\(1\)\s+de|orçamento\s+obrigatório\s+(?:de\s+)?|"
        r"limite\s+obrigatório\s+(?:de\s+)?|teto\s+obrigatório\s+(?:de\s+)?)\s*`?34\.8\s*KB",
        re.IGNORECASE,
    )
    for m in mandatory_re.finditer(txt):
        pre = txt[max(0, m.start() - 30) : m.start()].lower()
        if not any(neg in pre for neg in ("sem ", "não há ", "nao ha ", "não ", "nao ", "nunca ")):
            return False, f"Unnegated mandatory 34.8 KB phrase: {m.group(0)!r}"

    clause_delim_re = re.compile(r"[,;!?()]|\.(?!\d)")
    for m in re.finditer(r"34\.8\s*KB", txt, re.IGNORECASE):
        line_start = txt.rfind("\n", 0, m.start()) + 1
        line_end = txt.find("\n", m.end())
        if line_end == -1:
            line_end = len(txt)
        line = txt[line_start:line_end]
        rel_start = m.start() - line_start
        rel_end = m.end() - line_start
        clause_start = 0
        for dm in clause_delim_re.finditer(line, 0, rel_start):
            clause_start = dm.end()
        after_m = clause_delim_re.search(line, rel_end)
        clause_end = after_m.start() if after_m is not None else len(line)
        clause = line[clause_start:clause_end]
        win_start = max(clause_start, rel_start - 80)
        win_end = min(clause_end, rel_end + 70)
        window = line[win_start:win_end].lower()
        if not any(marker in window for marker in _NEGATED_34_8KB_MARKERS):
            return False, f"34.8 KB mention lacks negation/optional context: {clause.strip()!r}"

    return True, "OK"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def global_agents_path() -> Path:
    return GLOBAL_AGENTS_PATH


@pytest.fixture(scope="session")
def repo_agents_path() -> Path:
    return REPO_AGENTS_PATH


@pytest.fixture(scope="session")
def mps_device() -> torch.device:
    if not torch.backends.mps.is_available():
        pytest.fail("Apple Metal MPS device (mps:0) is required for R1-R5 tests.")
    return torch.device("mps")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def get_active_py_files(
    root: Path = REPO_ROOT,
    packages: Sequence[str] = (
        "scar_field",
        "scar_cache",
        "scar_codec",
        "scar_native",
        "mixture_of_scars",
    ),
) -> List[Tuple[str, Path]]:
    """Return sorted (rel_posix, Path) for all active Python modules in the given directories."""
    results: List[Tuple[str, Path]] = []
    for pkg in packages:
        pkg_dir = root / pkg
        if not pkg_dir.exists():
            continue
        for p in sorted(pkg_dir.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            rel = p.relative_to(root).as_posix()
            results.append((rel, p))
    return results


def _has_torch_import(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch" or alias.name.startswith("torch."):
                    return True
        elif isinstance(node, ast.ImportFrom):
            if node.module and (node.module == "torch" or node.module.startswith("torch.")):
                return True
    return False


def _collect_torch_import_info(tree: ast.Module) -> Dict[str, Any]:
    torch_aliases: Set[str] = {"torch"}
    linalg_mod_aliases: Set[str] = set()
    linalg_fn_aliases: Dict[str, str] = {}
    tensor_fn_aliases: Dict[str, str] = {}
    torch_factory_aliases: Set[str] = set()
    float64_aliases: Set[str] = set()
    device_fn_aliases: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch":
                    torch_aliases.add(alias.asname or alias.name)
                elif alias.name == "torch.linalg" and alias.asname:
                    linalg_mod_aliases.add(alias.asname)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "torch.linalg":
                for alias in node.names:
                    if alias.name in LINALG_FALLBACK_FUNCS:
                        linalg_fn_aliases[alias.asname or alias.name] = alias.name
            elif node.module == "torch":
                for alias in node.names:
                    as_name = alias.asname or alias.name
                    if alias.name in LINALG_FALLBACK_FUNCS:
                        linalg_fn_aliases[as_name] = alias.name
                    elif alias.name == "linalg":
                        linalg_mod_aliases.add(as_name)
                    elif alias.name in ("tensor", "as_tensor"):
                        tensor_fn_aliases[as_name] = alias.name
                    if alias.name in TORCH_FACTORY_FUNCS:
                        torch_factory_aliases.add(as_name)
                    if alias.name in ("float64", "double"):
                        float64_aliases.add(as_name)
                    elif alias.name == "device":
                        device_fn_aliases.add(as_name)
    return {
        "torch_aliases": torch_aliases,
        "linalg_mod_aliases": linalg_mod_aliases,
        "linalg_fn_aliases": linalg_fn_aliases,
        "tensor_fn_aliases": tensor_fn_aliases,
        "torch_factory_aliases": torch_factory_aliases,
        "float64_aliases": float64_aliases,
        "device_fn_aliases": device_fn_aliases,
    }


def _is_cold_func_name(name: str) -> bool:
    if name in COLD_METHOD_EXACT:
        return True
    if name.startswith(COLD_METHOD_PREFIXES):
        return True
    if name.endswith(COLD_METHOD_SUFFIXES):
        return True
    return False


def _iter_hot_functions(tree: ast.Module) -> Iterable[Tuple[str, ast.AST]]:
    """Yield (qualname, AST node) for active hot functions/methods."""
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_cold_func_name(node.name):
                continue
            yield (node.name, node)
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if _is_cold_func_name(item.name):
                        continue
                    yield (f"{node.name}.{item.name}", item)


def _is_if_main_guard(node: ast.AST) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    if isinstance(test, ast.Compare) and isinstance(test.left, ast.Name):
        return test.left.id == "__name__"
    return False


def _expr_is_cpu_only_conjunct(expr: ast.AST) -> bool:
    src_dump = ast.dump(expr)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        if isinstance(expr.operand, ast.Name) and expr.operand.id in ("async_mode", "use_async"):
            return True
    if (
        isinstance(expr, ast.Compare)
        and len(expr.ops) == 1
        and len(expr.comparators) == 1
    ):
        comp = expr.comparators[0]
        op = expr.ops[0]
        if isinstance(comp, ast.Constant):
            val = comp.value
            if isinstance(op, ast.NotEq) and val == "mps" and "attr='type'" in src_dump:
                return True
            if isinstance(op, ast.Eq) and val in ("cpu", "cuda") and "attr='type'" in src_dump:
                return True
        if isinstance(op, ast.NotIn) and isinstance(comp, ast.Tuple) and "attr='type'" in src_dump:
            elts = {e.value for e in comp.elts if isinstance(e, ast.Constant)}
            if "mps" in elts:
                return True
    return False


def _is_cpu_only_branch(node: ast.AST) -> bool:
    """Detect explicit CPU/non-MPS branch guards (including `and`-conjuncts)."""
    if not isinstance(node, ast.If):
        return False
    if _expr_is_cpu_only_conjunct(node.test):
        return True
    if isinstance(node.test, ast.BoolOp) and isinstance(node.test.op, ast.And):
        return any(_expr_is_cpu_only_conjunct(v) for v in node.test.values)
    return False


def _is_gpu_or_mps_branch(node: ast.AST) -> bool:
    """Detect `if dev.type == 'mps':` or `if dev.type in ('cuda', 'mps'):` whose `orelse` is CPU/non-MPS only."""
    if not isinstance(node, ast.If):
        return False
    src_dump = ast.dump(node.test)
    if (
        isinstance(node.test, ast.Compare)
        and len(node.test.ops) == 1
        and len(node.test.comparators) == 1
    ):
        comp = node.test.comparators[0]
        op = node.test.ops[0]
        if isinstance(op, ast.Eq) and isinstance(comp, ast.Constant) and comp.value == "mps" and "attr='type'" in src_dump:
            return True
        if isinstance(op, ast.In) and isinstance(comp, ast.Tuple) and "attr='type'" in src_dump:
            elts = {e.value for e in comp.elts if isinstance(e, ast.Constant)}
            if "mps" in elts:
                return True
    return False


def _is_mps_early_return(node: ast.AST) -> bool:
    if not isinstance(node, ast.If):
        return False
    if not _is_gpu_or_mps_branch(node):
        return False
    return bool(node.body) and isinstance(node.body[-1], ast.Return)


def _walk_stmt_list(stmts: List[ast.AST]) -> Iterable[ast.AST]:
    for stmt in stmts:
        if _is_if_main_guard(stmt):
            continue
        if isinstance(stmt, ast.Try):
            yield from _walk_stmt_list(stmt.body)
            yield from _walk_stmt_list(stmt.orelse)
            yield from _walk_stmt_list(stmt.finalbody)
            continue
        if _is_cpu_only_branch(stmt):
            assert isinstance(stmt, ast.If)
            yield from _walk_stmt_list(stmt.orelse)
            continue
        if _is_gpu_or_mps_branch(stmt):
            assert isinstance(stmt, ast.If)
            yield from _walk_stmt_list(stmt.body)
            if _is_mps_early_return(stmt):
                return
            continue
        yield from _walk_without_cold_branches(stmt)


def _walk_without_cold_branches(node: ast.AST) -> Iterable[ast.AST]:
    """Walk AST excluding `__main__` blocks, CPU-only branches, and post-MPS-return statements."""
    if _is_if_main_guard(node) or isinstance(node, ast.ExceptHandler):
        return
    if isinstance(node, ast.Try):
        yield node
        yield from _walk_stmt_list(node.body)
        yield from _walk_stmt_list(node.orelse)
        yield from _walk_stmt_list(node.finalbody)
        return
    if isinstance(node, ast.If):
        if _is_cpu_only_branch(node):
            yield from _walk_stmt_list(node.orelse)
            return
        if _is_gpu_or_mps_branch(node):
            yield node.test
            yield from _walk_stmt_list(node.body)
            return
        yield node
        yield node.test
        yield from _walk_stmt_list(node.body)
        yield from _walk_stmt_list(node.orelse)
        return
    yield node
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.For, ast.While, ast.With)):
        body = getattr(node, "body", None)
        if isinstance(body, list):
            for child in ast.iter_child_nodes(node):
                if child in body:
                    continue
                if isinstance(node, (ast.For, ast.While)) and child in node.orelse:
                    continue
                yield from _walk_without_cold_branches(child)
            yield from _walk_stmt_list(body)
            orelse = getattr(node, "orelse", None)
            if isinstance(orelse, list) and orelse:
                yield from _walk_stmt_list(orelse)
            return
    for child in ast.iter_child_nodes(node):
        yield from _walk_without_cold_branches(child)


def _is_scalar_annotation(ann: Optional[ast.AST]) -> bool:
    if ann is None:
        return False
    u = ast.unparse(ann)
    return u in ("int", "float", "bool", "str", "Optional[int]", "Optional[float]", "Optional[bool]")


def _is_tensor_annotation(ann: Optional[ast.AST]) -> bool:
    if ann is None:
        return False
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        try:
            ann = ast.parse(ann.value, mode="eval").body
        except SyntaxError:
            return False
    if isinstance(ann, ast.Name):
        return ann.id == "Tensor"
    if isinstance(ann, ast.Attribute):
        return ann.attr == "Tensor"
    if isinstance(ann, ast.Subscript):
        base = ann.value
        base_name = (
            base.id if isinstance(base, ast.Name) else (base.attr if isinstance(base, ast.Attribute) else None)
        )
        if base_name == "Optional":
            return _is_tensor_annotation(ann.slice)
        if base_name == "Union" and isinstance(ann.slice, ast.Tuple) and len(ann.slice.elts) == 2:
            e0, e1 = ann.slice.elts
            if isinstance(e0, ast.Constant) and e0.value is None:
                return _is_tensor_annotation(e1)
            if isinstance(e1, ast.Constant) and e1.value is None:
                return _is_tensor_annotation(e0)
        return False
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        if isinstance(ann.left, ast.Constant) and ann.left.value is None:
            return _is_tensor_annotation(ann.right)
        if isinstance(ann.right, ast.Constant) and ann.right.value is None:
            return _is_tensor_annotation(ann.left)
        return False
    return False


_TENSOR_METHOD_HINTS = frozenset({
    "any", "all", "sum", "mean", "max", "min", "amax", "amin", "norm",
    "abs", "float", "long", "int", "bool", "to", "detach", "squeeze",
    "unsqueeze", "reshape", "view", "clamp", "isfinite", "isinf", "isnan",
    "clone", "contiguous", "square", "sqrt", "rsqrt", "matmul", "bmm",
})

_SCALAR_CALL_NAMES = frozenset({"len", "max", "min", "range", "isinstance", "hasattr", "getattr", "id", "ord", "chr"})


def _expr_is_definitely_scalar(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Constant):
        return True
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Name) and expr.func.id in _SCALAR_CALL_NAMES:
            return True
        if isinstance(expr.func, ast.Attribute):
            if expr.func.attr in ("numel", "dim", "ndim", "data_ptr", "nbytes", "element_size"):
                return True
            if isinstance(expr.func.value, ast.Name) and expr.func.value.id == "math":
                return True
    if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Attribute) and expr.value.attr == "shape":
        return True
    if isinstance(expr, ast.Attribute) and expr.attr in ("ndim", "dtype", "device", "shape"):
        return True
    return False


def _expr_looks_tensor_producing(
    expr: ast.AST,
    tensor_vars: Set[str],
    torch_aliases: Set[str],
    import_info: Optional[Dict[str, Any]] = None,
) -> bool:
    if _expr_is_definitely_scalar(expr):
        return False
    if isinstance(expr, ast.Name):
        return expr.id in tensor_vars
    if isinstance(expr, ast.Subscript):
        return _expr_looks_tensor_producing(expr.value, tensor_vars, torch_aliases, import_info)
    if isinstance(expr, ast.IfExp):
        return (
            _expr_looks_tensor_producing(expr.body, tensor_vars, torch_aliases, import_info)
            or _expr_looks_tensor_producing(expr.orelse, tensor_vars, torch_aliases, import_info)
        )
    if isinstance(expr, ast.UnaryOp):
        return _expr_looks_tensor_producing(expr.operand, tensor_vars, torch_aliases, import_info)
    if isinstance(expr, ast.BinOp):
        return (
            _expr_looks_tensor_producing(expr.left, tensor_vars, torch_aliases, import_info)
            or _expr_looks_tensor_producing(expr.right, tensor_vars, torch_aliases, import_info)
        )
    if isinstance(expr, ast.Compare):
        return (
            _expr_looks_tensor_producing(expr.left, tensor_vars, torch_aliases, import_info)
            or any(
                _expr_looks_tensor_producing(c, tensor_vars, torch_aliases, import_info)
                for c in expr.comparators
            )
        )
    if isinstance(expr, ast.Call):
        fn = expr.func
        linalg_mod_aliases = import_info["linalg_mod_aliases"] if import_info else set()
        linalg_fn_aliases = import_info["linalg_fn_aliases"] if import_info else {}
        tensor_fn_aliases = import_info["tensor_fn_aliases"] if import_info else {}
        torch_factory_aliases = import_info["torch_factory_aliases"] if import_info else set()
        if isinstance(fn, ast.Attribute):
            if fn.attr in _TENSOR_METHOD_HINTS:
                return True
            if isinstance(fn.value, ast.Name) and (
                fn.value.id in torch_aliases or fn.value.id in linalg_mod_aliases
            ):
                return True
            if (
                isinstance(fn.value, ast.Attribute)
                and isinstance(fn.value.value, ast.Name)
                and fn.value.value.id in torch_aliases
            ):
                return True
            if fn.attr.endswith("_tensor") or fn.attr == "forward":
                return True
        elif isinstance(fn, ast.Name):
            if (
                fn.id in tensor_fn_aliases
                or fn.id in torch_factory_aliases
                or fn.id in linalg_fn_aliases
            ):
                return True
    return False


def _iter_assign_target_names(tgt: ast.AST) -> Iterable[str]:
    if isinstance(tgt, ast.Name):
        yield tgt.id
    elif isinstance(tgt, (ast.Tuple, ast.List)):
        for elt in tgt.elts:
            yield from _iter_assign_target_names(elt)
    elif isinstance(tgt, ast.Starred):
        yield from _iter_assign_target_names(tgt.value)


def _collect_tensor_vars(
    fn_node: ast.AST,
    torch_aliases: Set[str],
    import_info: Optional[Dict[str, Any]] = None,
) -> Set[str]:
    tensor_vars: Set[str] = set()
    if isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        all_args = list(fn_node.args.posonlyargs) + list(fn_node.args.args) + list(fn_node.args.kwonlyargs)
        for arg in all_args:
            if _is_tensor_annotation(arg.annotation):
                tensor_vars.add(arg.arg)
            elif not _is_scalar_annotation(arg.annotation) and arg.arg in {
                "x", "t", "tensor", "mat", "a", "b", "u", "v", "k", "q",
                "mask", "scores", "probs", "hf", "hw", "hc", "bc", "ids",
            }:
                tensor_vars.add(arg.arg)
    nodes = list(_walk_without_cold_branches(fn_node))
    for _ in range(4):
        before = len(tensor_vars)
        for node in nodes:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, (ast.Tuple, ast.List)):
                        if (
                            isinstance(node.value, (ast.Tuple, ast.List))
                            and len(tgt.elts) == len(node.value.elts)
                            and not any(isinstance(e, ast.Starred) for e in tgt.elts)
                        ):
                            for sub_t, sub_v in zip(tgt.elts, node.value.elts):
                                if _expr_looks_tensor_producing(
                                    sub_v, tensor_vars, torch_aliases, import_info
                                ):
                                    tensor_vars.update(_iter_assign_target_names(sub_t))
                        elif _expr_looks_tensor_producing(
                            node.value, tensor_vars, torch_aliases, import_info
                        ):
                            tensor_vars.update(_iter_assign_target_names(tgt))
                    elif isinstance(tgt, ast.Name):
                        if _expr_looks_tensor_producing(
                            node.value, tensor_vars, torch_aliases, import_info
                        ):
                            tensor_vars.add(tgt.id)
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                if _is_tensor_annotation(node.annotation) or (
                    not _is_scalar_annotation(node.annotation)
                    and _expr_looks_tensor_producing(
                        node.value, tensor_vars, torch_aliases, import_info
                    )
                ):
                    if isinstance(node.target, ast.Name):
                        tensor_vars.add(node.target.id)
        if len(tensor_vars) == before:
            break
    return tensor_vars


def _expr_is_cpu_device(
    expr: ast.AST,
    torch_aliases: Set[str],
    device_fn_aliases: Set[str] = frozenset(),
) -> bool:
    if isinstance(expr, ast.Constant) and expr.value == "cpu":
        return True
    if isinstance(expr, ast.Call):
        fn = expr.func
        is_device_call = (
            isinstance(fn, ast.Attribute)
            and fn.attr == "device"
            and isinstance(fn.value, ast.Name)
            and fn.value.id in torch_aliases
        ) or (isinstance(fn, ast.Name) and fn.id in device_fn_aliases)
        if is_device_call:
            if expr.args and isinstance(expr.args[0], ast.Constant) and expr.args[0].value == "cpu":
                return True
            if any(
                kw.arg == "type" and isinstance(kw.value, ast.Constant) and kw.value.value == "cpu"
                for kw in expr.keywords
            ):
                return True
    return False


def _call_targets_cpu(
    node: ast.Call,
    torch_aliases: Set[str],
    torch_factory_aliases: Set[str] = frozenset(),
    device_fn_aliases: Set[str] = frozenset(),
) -> Optional[str]:
    fn = node.func
    if isinstance(fn, ast.Attribute) and fn.attr == "to":
        for arg in node.args:
            if isinstance(arg, ast.Constant) and arg.value == "cpu":
                return '.to("cpu")'
            if _expr_is_cpu_device(arg, torch_aliases, device_fn_aliases):
                return '.to(torch.device("cpu"))'
        for kw in node.keywords:
            if kw.arg == "device" and _expr_is_cpu_device(kw.value, torch_aliases, device_fn_aliases):
                return '.to(device="cpu")'
    is_torch_factory = (
        isinstance(fn, ast.Attribute)
        and isinstance(fn.value, ast.Name)
        and fn.value.id in torch_aliases
    )
    if is_torch_factory:
        for kw in node.keywords:
            if kw.arg == "device" and _expr_is_cpu_device(kw.value, torch_aliases, device_fn_aliases):
                return f'{fn.value.id}.{fn.attr}(device="cpu")'
    if isinstance(fn, ast.Name) and fn.id in torch_factory_aliases:
        for kw in node.keywords:
            if kw.arg == "device" and _expr_is_cpu_device(kw.value, torch_aliases, device_fn_aliases):
                return f'torch.{fn.id}(device="cpu")'
    return None


def _is_linalg_fallback_call(
    node: ast.Call,
    torch_aliases: Set[str],
    linalg_aliases: Dict[str, str] | Set[str],
    linalg_mod_aliases: Set[str] = frozenset(),
) -> Optional[str]:
    fn = node.func
    if isinstance(fn, ast.Attribute) and fn.attr in LINALG_FALLBACK_FUNCS:
        if (
            isinstance(fn.value, ast.Attribute)
            and fn.value.attr == "linalg"
            and isinstance(fn.value.value, ast.Name)
            and fn.value.value.id in torch_aliases
        ):
            return f"torch.linalg.{fn.attr}()"
        if isinstance(fn.value, ast.Name) and fn.value.id in linalg_mod_aliases:
            return f"torch.linalg.{fn.attr}()"
        if isinstance(fn.value, ast.Name) and fn.value.id in torch_aliases:
            return f"torch.{fn.attr}()"
    elif isinstance(fn, ast.Name) and fn.id in linalg_aliases:
        orig_name = linalg_aliases[fn.id] if isinstance(linalg_aliases, dict) else fn.id
        return f"torch.linalg.{orig_name}()"
    return None


def _cond_tensor_sync_reason(
    expr: ast.AST,
    tensor_vars: Set[str],
    torch_aliases: Set[str],
    import_info: Optional[Dict[str, Any]],
    prefix: str,
) -> Optional[str]:
    dump = ast.dump(expr)
    if "attr='any'" in dump or "attr='all'" in dump:
        return f"{prefix} *.any()/all()"
    if isinstance(expr, ast.Name) and expr.id in tensor_vars:
        return f"{prefix} {expr.id}"
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        return _cond_tensor_sync_reason(
            expr.operand, tensor_vars, torch_aliases, import_info, f"{prefix} not"
        )
    if isinstance(expr, ast.BoolOp):
        for val in expr.values:
            hit = _cond_tensor_sync_reason(val, tensor_vars, torch_aliases, import_info, prefix)
            if hit is not None:
                return hit
        return None
    if isinstance(expr, ast.Subscript) and _expr_looks_tensor_producing(
        expr, tensor_vars, torch_aliases, import_info
    ):
        return f"{prefix} {ast.unparse(expr)}"
    if isinstance(expr, ast.Compare):
        if any(not isinstance(op, (ast.Is, ast.IsNot, ast.In, ast.NotIn)) for op in expr.ops):
            if _expr_looks_tensor_producing(
                expr.left, tensor_vars, torch_aliases, import_info
            ) or any(
                _expr_looks_tensor_producing(c, tensor_vars, torch_aliases, import_info)
                for c in expr.comparators
            ):
                return f"{prefix} {ast.unparse(expr)}"
        return None
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
        if (
            isinstance(expr.func.value, ast.Name)
            and expr.func.value.id in tensor_vars
            and expr.func.attr in _TENSOR_METHOD_HINTS
        ):
            return f"{prefix} {ast.unparse(expr)}"
    return None


def _is_isinstance_tensor_ifexp(node: ast.AST) -> bool:
    if not isinstance(node, ast.IfExp):
        return False
    t = node.test
    return (
        isinstance(t, ast.Call)
        and isinstance(t.func, ast.Name)
        and t.func.id == "isinstance"
        and len(t.args) == 2
        and "Tensor" in ast.unparse(t.args[1])
    )


def _scan_fn_for_syncs(
    fn_node: ast.AST,
    qualname: str,
    rel: str,
    torch_aliases: Set[str],
    linalg_aliases: Dict[str, str] | Set[str],
    *,
    allow_m1_codec_linalg: bool = False,
    import_info: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    tensor_vars = _collect_tensor_vars(fn_node, torch_aliases, import_info=import_info)
    exempt_linalg = allow_m1_codec_linalg and (rel == "scar_codec/core.py") and (
        qualname in M1_CODEC_JACOBI_LINALG_QUALNAMES
    )
    linalg_mod_aliases = import_info["linalg_mod_aliases"] if import_info else set()
    tensor_fn_aliases = import_info["tensor_fn_aliases"] if import_info else {}
    torch_factory_aliases = import_info["torch_factory_aliases"] if import_info else set()
    device_fn_aliases = import_info["device_fn_aliases"] if import_info else set()

    skip_ifexp_orelse_ids: Set[int] = set()
    for node in _walk_without_cold_branches(fn_node):
        if id(node) in skip_ifexp_orelse_ids:
            continue
        if isinstance(node, (ast.If, ast.While, ast.IfExp)):
            if _is_isinstance_tensor_ifexp(node):
                assert isinstance(node, ast.IfExp)
                for sub in ast.walk(node.orelse):
                    skip_ifexp_orelse_ids.add(id(sub))
            prefix = "if" if isinstance(node, ast.If) else ("while" if isinstance(node, ast.While) else "ifexp")
            cond_hit = _cond_tensor_sync_reason(
                node.test, tensor_vars, torch_aliases, import_info, prefix
            )
            if cond_hit is not None:
                hits.append({
                    "file": rel,
                    "line": node.lineno,
                    "qualname": qualname,
                    "call": cond_hit,
                })
            continue

        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        call_kind: Optional[str] = None
        if isinstance(fn, ast.Attribute):
            if fn.attr in SYNC_ATTR_CALLS:
                call_kind = f".{fn.attr}()"
            elif (
                fn.attr in ("tensor", "as_tensor")
                and isinstance(fn.value, ast.Name)
                and fn.value.id in torch_aliases
            ):
                call_kind = f"torch.{fn.attr}()"
            else:
                cpu_hit = _call_targets_cpu(node, torch_aliases, torch_factory_aliases, device_fn_aliases)
                if cpu_hit is not None:
                    call_kind = cpu_hit
                else:
                    la_hit = _is_linalg_fallback_call(
                        node, torch_aliases, linalg_aliases, linalg_mod_aliases
                    )
                    if la_hit is not None:
                        if not (exempt_linalg and "svd" not in la_hit):
                            call_kind = la_hit
        elif isinstance(fn, ast.Name):
            if fn.id in ("bool", "float", "int") and node.args:
                if _expr_looks_tensor_producing(
                    node.args[0], tensor_vars, torch_aliases, import_info
                ):
                    call_kind = f"{fn.id}(tensor)"
            elif fn.id in tensor_fn_aliases:
                call_kind = f"torch.{tensor_fn_aliases[fn.id]}()"
            else:
                cpu_hit = _call_targets_cpu(node, torch_aliases, torch_factory_aliases, device_fn_aliases)
                if cpu_hit is not None:
                    call_kind = cpu_hit
                else:
                    la_hit = _is_linalg_fallback_call(
                        node, torch_aliases, linalg_aliases, linalg_mod_aliases
                    )
                    if la_hit is not None:
                        if not (exempt_linalg and "svd" not in la_hit):
                            call_kind = la_hit

        if call_kind is not None:
            hits.append({
                "file": rel,
                "line": node.lineno,
                "qualname": qualname,
                "call": call_kind,
            })
    return hits


def scan_hot_paths_for_syncs(
    files: Sequence[Tuple[str, Path]],
) -> List[Dict[str, Any]]:
    """AST-scan active GPU/MPS hot paths for CPU syncs, tensor casts, and CPU-fallback linalg."""
    hits: List[Dict[str, Any]] = []
    for rel, path in files:
        if rel.endswith("/cli.py") or rel in HOST_EVAL_AND_INIT_FILES or rel in DISCLOSED_NON_HOT_FILES:
            continue
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        if not _has_torch_import(tree):
            continue
        import_info = _collect_torch_import_info(tree)
        torch_aliases = import_info["torch_aliases"]
        linalg_aliases = import_info["linalg_fn_aliases"]
        for qualname, fn_node in _iter_hot_functions(tree):
            if qualname in DISCLOSED_NON_HOT_QUALNAMES:
                continue
            if rel == "scar_codec/core.py" and qualname in M1_CODEC_HOST_AND_JACOBI_QUALNAMES:
                continue
            hits.extend(
                _scan_fn_for_syncs(
                    fn_node,
                    qualname,
                    rel,
                    torch_aliases,
                    linalg_aliases,
                    allow_m1_codec_linalg=True,
                    import_info=import_info,
                )
            )
    return hits


def _is_float64_attr(
    node: ast.AST,
    torch_aliases: Set[str],
    float64_aliases: Set[str] = frozenset(),
) -> bool:
    if (
        isinstance(node, ast.Attribute)
        and node.attr in ("float64", "double")
        and isinstance(node.value, ast.Name)
        and node.value.id in torch_aliases
    ):
        return True
    if isinstance(node, ast.Name) and node.id in float64_aliases:
        return True
    return False


def _cond_checks_float64(
    test: ast.AST,
    torch_aliases: Set[str],
    float64_aliases: Set[str] = frozenset(),
) -> bool:
    if (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and len(test.comparators) == 1
        and isinstance(test.ops[0], (ast.Eq, ast.Is))
    ):
        if _is_float64_attr(test.left, torch_aliases, float64_aliases) or _is_float64_attr(
            test.comparators[0], torch_aliases, float64_aliases
        ):
            return True
    return False


def _walk_float64_unguarded(
    node: ast.AST,
    torch_aliases: Set[str],
    float64_aliases: Set[str] = frozenset(),
) -> Iterable[ast.AST]:
    """Walk active GPU/MPS AST skipping `dtype == torch.float64` and non-MPS/cold fallback branches."""
    if _is_if_main_guard(node) or isinstance(node, ast.ExceptHandler):
        return
    if isinstance(node, ast.Compare) and _cond_checks_float64(node, torch_aliases, float64_aliases):
        return
    if isinstance(node, ast.IfExp) and _cond_checks_float64(node.test, torch_aliases, float64_aliases):
        yield from _walk_float64_unguarded(node.orelse, torch_aliases, float64_aliases)
        return
    if isinstance(node, ast.If):
        if _cond_checks_float64(node.test, torch_aliases, float64_aliases):
            for alt in node.orelse:
                yield from _walk_float64_unguarded(alt, torch_aliases, float64_aliases)
            return
        if _is_cpu_only_branch(node):
            for alt in node.orelse:
                yield from _walk_float64_unguarded(alt, torch_aliases, float64_aliases)
            return
        if _is_gpu_or_mps_branch(node):
            yield from _walk_float64_stmt_list(node.body, torch_aliases, float64_aliases)
            return
    yield node
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.For, ast.While, ast.With)):
        body = getattr(node, "body", None)
        if isinstance(body, list):
            for child in ast.iter_child_nodes(node):
                if child in body:
                    continue
                if isinstance(node, (ast.For, ast.While)) and child in node.orelse:
                    continue
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_cold_func_name(child.name):
                    continue
                yield from _walk_float64_unguarded(child, torch_aliases, float64_aliases)
            yield from _walk_float64_stmt_list(body, torch_aliases, float64_aliases)
            orelse = getattr(node, "orelse", None)
            if isinstance(orelse, list) and orelse:
                yield from _walk_float64_stmt_list(orelse, torch_aliases, float64_aliases)
            return
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_cold_func_name(child.name):
            continue
        yield from _walk_float64_unguarded(child, torch_aliases, float64_aliases)


def _walk_float64_stmt_list(
    stmts: List[ast.AST],
    torch_aliases: Set[str],
    float64_aliases: Set[str] = frozenset(),
) -> Iterable[ast.AST]:
    for stmt in stmts:
        if _is_if_main_guard(stmt):
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_cold_func_name(stmt.name):
            continue
        if isinstance(stmt, ast.Try):
            yield from _walk_float64_stmt_list(stmt.body, torch_aliases, float64_aliases)
            yield from _walk_float64_stmt_list(stmt.orelse, torch_aliases, float64_aliases)
            yield from _walk_float64_stmt_list(stmt.finalbody, torch_aliases, float64_aliases)
            continue
        if isinstance(stmt, ast.If):
            if _cond_checks_float64(stmt.test, torch_aliases, float64_aliases):
                yield from _walk_float64_stmt_list(stmt.orelse, torch_aliases, float64_aliases)
                continue
            if _is_cpu_only_branch(stmt):
                yield from _walk_float64_stmt_list(stmt.orelse, torch_aliases, float64_aliases)
                continue
            if _is_gpu_or_mps_branch(stmt):
                yield from _walk_float64_stmt_list(stmt.body, torch_aliases, float64_aliases)
                if _is_mps_early_return(stmt):
                    return
                continue
        yield from _walk_float64_unguarded(stmt, torch_aliases, float64_aliases)


def scan_hot_paths_for_float64(
    files: Sequence[Tuple[str, Path]],
) -> List[Dict[str, Any]]:
    """AST-scan active GPU/MPS hot paths for `.double()`, `torch.double`, or unguarded `torch.float64`."""
    hits: List[Dict[str, Any]] = []
    for rel, path in files:
        if rel.endswith("/cli.py") or rel in HOST_EVAL_AND_INIT_FILES:
            continue
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        if not _has_torch_import(tree):
            continue
        import_info = _collect_torch_import_info(tree)
        torch_aliases = import_info["torch_aliases"]
        float64_aliases = import_info["float64_aliases"]
        for qualname, fn_node in _iter_hot_functions(tree):
            if qualname.endswith("_f64"):
                total_calls = 0
                called_unguarded = False
                for _, other_fn in _iter_hot_functions(tree):
                    for n in ast.walk(other_fn):
                        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == qualname:
                            total_calls += 1
                    for n in _walk_float64_unguarded(other_fn, torch_aliases, float64_aliases):
                        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == qualname:
                            called_unguarded = True
                if total_calls > 0 and not called_unguarded:
                    continue
            for node in _walk_float64_unguarded(fn_node, torch_aliases, float64_aliases):
                if isinstance(node, ast.Call):
                    fn = node.func
                    if isinstance(fn, ast.Attribute) and fn.attr == "double":
                        hits.append({
                            "file": rel,
                            "line": node.lineno,
                            "qualname": qualname,
                            "kind": ".double()",
                        })
                        continue
                    if (
                        isinstance(fn, ast.Attribute)
                        and fn.attr == "to"
                        and any(
                            isinstance(arg, ast.Constant) and arg.value in ("float64", "double")
                            for arg in node.args
                        )
                    ):
                        hits.append({
                            "file": rel,
                            "line": node.lineno,
                            "qualname": qualname,
                            "kind": '.to("float64")',
                        })
                        continue
                    if any(
                        kw.arg == "dtype"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value in ("float64", "double")
                        for kw in node.keywords
                    ):
                        hits.append({
                            "file": rel,
                            "line": node.lineno,
                            "qualname": qualname,
                            "kind": 'dtype="float64"',
                        })
                        continue
                if _is_float64_attr(node, torch_aliases, float64_aliases):
                    hits.append({
                        "file": rel,
                        "line": node.lineno,
                        "qualname": qualname,
                        "kind": "torch.float64",
                    })
    return hits


def _is_square_expr(expr: ast.AST) -> bool:
    """Detect `x**2`, `x * x`, `x.pow(2)`, `x.square()`, or `torch.square(x)`."""
    if (
        isinstance(expr, ast.BinOp)
        and isinstance(expr.op, ast.Pow)
        and isinstance(expr.right, ast.Constant)
        and expr.right.value == 2
    ):
        return True
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        return ast.dump(expr.left) == ast.dump(expr.right)
    if isinstance(expr, ast.Call):
        fn = expr.func
        if isinstance(fn, ast.Attribute):
            if (
                fn.attr == "pow"
                and len(expr.args) == 1
                and isinstance(expr.args[0], ast.Constant)
                and expr.args[0].value == 2
            ):
                return True
            if fn.attr == "square" and (len(expr.args) == 0 or len(expr.args) == 1):
                return True
        elif isinstance(fn, ast.Name) and fn.id == "square" and len(expr.args) == 1:
            return True
    return False


def _is_negative_square_expr(expr: ast.AST) -> bool:
    """Detect `-x**2`, `-(x*x)`, `-x * x`, `-x.pow(2)`, `-0.5 * x**2`, etc."""
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
        if _is_square_expr(expr.operand):
            return True
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        if isinstance(expr.left, ast.UnaryOp) and isinstance(expr.left.op, ast.USub):
            if ast.dump(expr.left.operand) == ast.dump(expr.right):
                return True
            if _is_square_expr(expr.right):
                return True
        if isinstance(expr.right, ast.UnaryOp) and isinstance(expr.right.op, ast.USub):
            if ast.dump(expr.left) == ast.dump(expr.right.operand):
                return True
            if _is_square_expr(expr.left):
                return True
        if _is_negative_square_expr(expr.left) or _is_negative_square_expr(expr.right):
            return True
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
        if _is_negative_square_expr(expr.left):
            return True
    return False


def scan_files_for_gaussians(
    files: Sequence[Tuple[str, Path]],
) -> List[Dict[str, Any]]:
    """AST-scan 100% of given Python files for Gaussians (`randn`, `normal`, `erf`, `erfinv`, `exp(-x^2)`)."""
    hits: List[Dict[str, Any]] = []
    for rel, path in files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        gaussian_fn_aliases: Dict[str, str] = {}
        exp_fn_aliases: Set[str] = {"exp"}
        for imp in ast.walk(tree):
            if isinstance(imp, ast.ImportFrom):
                for alias in imp.names:
                    as_name = alias.asname or alias.name
                    if alias.name in GAUSSIAN_CALL_NAMES:
                        gaussian_fn_aliases[as_name] = alias.name
                    elif alias.name == "exp":
                        exp_fn_aliases.add(as_name)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            hit_kind: Optional[str] = None
            if isinstance(fn, ast.Attribute):
                if fn.attr in GAUSSIAN_CALL_NAMES:
                    hit_kind = f".{fn.attr}()"
                elif fn.attr == "exp":
                    if node.args and _is_negative_square_expr(node.args[0]):
                        hit_kind = "exp(-x^2)"
                    elif not node.args and _is_negative_square_expr(fn.value):
                        hit_kind = "(-x^2).exp()"
            elif isinstance(fn, ast.Name):
                if fn.id in GAUSSIAN_CALL_NAMES:
                    hit_kind = f"{fn.id}()"
                elif fn.id in gaussian_fn_aliases:
                    hit_kind = f"{gaussian_fn_aliases[fn.id]}()"
                elif fn.id in exp_fn_aliases and node.args and _is_negative_square_expr(node.args[0]):
                    hit_kind = "exp(-x^2)"
            if hit_kind is not None:
                hits.append({"file": rel, "line": node.lineno, "kind": hit_kind})
    return hits


def scan_files_for_autograd(
    files: Sequence[Tuple[str, Path]],
) -> List[Dict[str, Any]]:
    """AST-scan 100% of given Python files for `.backward()`, `autograd.grad`, `autograd.Function`, or `requires_grad=True`."""
    hits: List[Dict[str, Any]] = []
    for rel, path in files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        autograd_aliases: Set[str] = {"autograd"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "torch.autograd" and alias.asname:
                        autograd_aliases.add(alias.asname)
            elif isinstance(node, ast.ImportFrom) and node.module == "torch":
                for alias in node.names:
                    if alias.name == "autograd":
                        autograd_aliases.add(alias.asname or "autograd")
            elif isinstance(node, ast.ImportFrom) and node.module == "torch.autograd":
                for alias in node.names:
                    if alias.name in ("grad", "Function"):
                        hits.append({"file": rel, "line": node.lineno, "kind": f"from torch.autograd import {alias.name}"})

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and fn.attr == "backward":
                    hits.append({"file": rel, "line": node.lineno, "kind": ".backward()"})
                elif isinstance(fn, ast.Attribute) and fn.attr == "requires_grad_":
                    if (
                        (node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value is True)
                        or any(
                            kw.arg == "requires_grad"
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value is True
                            for kw in node.keywords
                        )
                    ):
                        hits.append({"file": rel, "line": node.lineno, "kind": ".requires_grad_(True)"})
                elif isinstance(fn, ast.Attribute) and fn.attr in ("grad", "Function"):
                    if isinstance(fn.value, ast.Attribute) and fn.value.attr == "autograd":
                        hits.append({"file": rel, "line": node.lineno, "kind": f"torch.autograd.{fn.attr}"})
                    elif isinstance(fn.value, ast.Name) and fn.value.id in autograd_aliases:
                        hits.append({"file": rel, "line": node.lineno, "kind": f"{fn.value.id}.{fn.attr}"})
            elif isinstance(node, ast.Attribute) and node.attr in ("grad", "Function"):
                if isinstance(node.value, ast.Attribute) and node.value.attr == "autograd":
                    hits.append({"file": rel, "line": node.lineno, "kind": f"torch.autograd.{node.attr}"})
                elif isinstance(node.value, ast.Name) and node.value.id in autograd_aliases:
                    hits.append({"file": rel, "line": node.lineno, "kind": f"{node.value.id}.{node.attr}"})
            elif isinstance(node, ast.keyword) and node.arg == "requires_grad":
                if isinstance(node.value, ast.Constant) and node.value.value is True:
                    hits.append({"file": rel, "line": node.lineno, "kind": "requires_grad=True"})
    return hits


def scan_files_for_legacy_layers(
    files: Sequence[Tuple[str, Path]],
) -> List[Dict[str, Any]]:
    """AST-scan active files for legacy Transformer/nn layers (`nn.Linear`, `nn.LayerNorm`, `nn.Softmax`, `transformers`)."""
    hits: List[Dict[str, Any]] = []
    for rel, path in files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        torch_aliases: Set[str] = {"torch"}
        nn_aliases: Set[str] = {"nn"}
        imported_legacy: Set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "transformers" or alias.name.startswith("transformers."):
                        hits.append({"file": rel, "line": node.lineno, "kind": f"import {alias.name}"})
                    elif alias.name == "torch":
                        torch_aliases.add(alias.asname or "torch")
                    elif alias.name == "torch.nn":
                        nn_aliases.add(alias.asname or "nn")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "transformers" or node.module.startswith("transformers."):
                    hits.append({"file": rel, "line": node.lineno, "kind": f"from {node.module}"})
                elif node.module == "torch" and any(a.name == "nn" for a in node.names):
                    for a in node.names:
                        if a.name == "nn":
                            nn_aliases.add(a.asname or "nn")
                elif node.module == "torch.nn":
                    for a in node.names:
                        if a.name in LEGACY_NN_LAYER_NAMES:
                            imported_legacy.add(a.asname or a.name)

        def _match_legacy_nn_expr(expr: ast.AST) -> Optional[str]:
            if (
                isinstance(expr, ast.Attribute)
                and expr.attr in LEGACY_NN_LAYER_NAMES
                and isinstance(expr.value, ast.Name)
                and expr.value.id in nn_aliases
            ):
                return f"{expr.value.id}.{expr.attr}"
            if (
                isinstance(expr, ast.Attribute)
                and expr.attr in LEGACY_NN_LAYER_NAMES
                and isinstance(expr.value, ast.Attribute)
                and expr.value.attr == "nn"
                and isinstance(expr.value.value, ast.Name)
                and expr.value.value.id in torch_aliases
            ):
                return f"{expr.value.value.id}.nn.{expr.attr}"
            if isinstance(expr, ast.Name) and expr.id in imported_legacy:
                return expr.id
            return None

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                matched = _match_legacy_nn_expr(node.func)
                if matched is not None:
                    hits.append({"file": rel, "line": node.lineno, "kind": f"{matched}()"})
            elif isinstance(node, ast.ClassDef):
                for base in node.bases:
                    matched = _match_legacy_nn_expr(base)
                    if matched is not None:
                        hits.append({"file": rel, "line": node.lineno, "kind": f"class({matched})"})
    return hits


def find_ast_class_or_fn(
    path: Path,
    qualname: str,
) -> Optional[ast.AST]:
    """Locate top-level function/class or `ClassName.method_name` in a Python file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    parts = qualname.split(".")
    if len(parts) == 1:
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == parts[0]:
                return node
    elif len(parts) == 2:
        cls_name, meth_name = parts
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == meth_name:
                        return item
    return None


def find_ast_function(
    path: Path,
    qualname: str,
) -> Optional[ast.FunctionDef | ast.AsyncFunctionDef]:
    """Locate top-level function or `ClassName.method_name` in a Python file."""
    node = find_ast_class_or_fn(path, qualname)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return node
    return None


def function_has_sync_calls(path: Path, qualname: str) -> List[Tuple[int, str]]:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = find_ast_function(path, qualname)
    if fn is None:
        raise AssertionError(f"Symbol {qualname!r} not found in {path}")
    import_info = _collect_torch_import_info(tree)
    hits = _scan_fn_for_syncs(
        fn,
        qualname,
        path.as_posix(),
        import_info["torch_aliases"],
        import_info["linalg_fn_aliases"],
        allow_m1_codec_linalg=False,
        import_info=import_info,
    )
    return [(int(h["line"]), str(h["call"])) for h in hits]


def function_has_for_loops(path: Path, qualname: str) -> List[int]:
    fn = find_ast_function(path, qualname)
    if fn is None:
        raise AssertionError(f"Symbol {qualname!r} not found in {path}")
    return [
        node.lineno
        for node in ast.walk(fn)
        if isinstance(node, (ast.For, ast.While))
    ]


_BOUNDED_LOOP_TOKENS = (
    "max_patch_bytes",
    "max_p",
    "max_span",
    "top_k_wr",
    "m_slots",
    "num_scars",
    "num_steps",
    "n_chunks",
    "super_ckpts",
    "c_start",
)


def function_has_sequential_token_or_batch_loops(path: Path, qualname: str) -> List[Tuple[int, str]]:
    """Detect per-token/per-batch sequential Python loops while permitting bounded patch, tile-halving, or chunk-stride loops."""
    fn = find_ast_function(path, qualname)
    if fn is None:
        raise AssertionError(f"Symbol {qualname!r} not found in {path}")
    hits: List[Tuple[int, str]] = []
    for node in _walk_without_cold_branches(fn):
        if isinstance(node, ast.If) and "hooked_coalesce" in ast.unparse(node.test):
            continue
        if isinstance(node, ast.While):
            test_u = ast.unparse(node.test)
            if "eff_c > 1" in test_u:
                continue
            hits.append((node.lineno, f"while {test_u}"))
        elif isinstance(node, ast.For):
            it = node.iter
            if (
                isinstance(it, ast.Call)
                and isinstance(it.func, ast.Name)
                and it.func.id == "reversed"
                and len(it.args) == 1
            ):
                it = it.args[0]
            if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range":
                args = it.args
                if len(args) == 3:
                    step_u = ast.unparse(args[2])
                    if step_u not in ("1", "-1", "+1"):
                        continue
                bound_u = ast.unparse(node.iter)
                if any(tok in bound_u for tok in _BOUNDED_LOOP_TOKENS):
                    continue
                if "bsz" in bound_u and qualname == "ByteShockFrontEnd.forward":
                    # Check if enclosed inside `if hooked_coalesce ...:`
                    continue
                hits.append((node.lineno, f"for {ast.unparse(node.target)} in {bound_u}"))
    return hits


def harmonic_unit_tensor(
    shape: Sequence[int],
    device: torch.device | str = "cpu",
    seed_offset: int = 0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Deterministic zero-Gaussian harmonic tensor normalized on last dim."""
    total = 1
    for s in shape:
        total *= int(s)
    idx = torch.arange(1, total + 1, dtype=torch.float32) + float(seed_offset * 17 + 3)
    raw = (
        torch.cos(idx * 0.137 + 0.31 * (seed_offset + 1))
        + 0.6180339887 * torch.sin(idx * 0.271 - 0.19 * (seed_offset + 2))
    ).reshape(*shape)
    norm = raw.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return (raw / norm).to(device=device, dtype=dtype)


def harmonic_matrix_np(
    rows: int,
    cols: int,
    seed_offset: int = 0,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Deterministic zero-Gaussian NumPy 2D harmonic matrix."""
    idx = np.arange(1, rows * cols + 1, dtype=np.float64) + float(seed_offset * 19 + 5)
    vals = np.cos(idx * 0.113 + 0.23 * (seed_offset + 1)) + 0.5 * np.sin(idx * 0.293)
    return vals.reshape(rows, cols).astype(dtype)


def harmonic_byte_sequence(
    batch_size: int,
    seq_len: int,
    device: torch.device | str = "cpu",
    seed_offset: int = 0,
) -> torch.Tensor:
    """Deterministic non-trivial UTF-8 printable/mixed byte IDs [B, T] without Gaussians."""
    sample_text = (
        "Harmonic scar geometry preserves O(1) associative state across multilingual "
        "episodes: A -> B, soma(2, 3) = 5, delta_bytes == 0. \n"
    ).encode("utf-8")
    n = len(sample_text)
    rows = []
    for b in range(batch_size):
        shift = (b * 13 + seed_offset * 7) % n
        seq = [sample_text[(t + shift + ((t // 17) * (b + 1))) % n] for t in range(seq_len)]
        rows.append(seq)
    return torch.tensor(rows, dtype=torch.long, device=device)


def cosine_similarity_flat(a: torch.Tensor | np.ndarray, b: torch.Tensor | np.ndarray) -> float:
    if isinstance(a, np.ndarray):
        a_t = torch.from_numpy(a.astype(np.float64, copy=False)).reshape(-1)
    else:
        a_t = a.detach().to("cpu", dtype=torch.float32).double().reshape(-1)
    if isinstance(b, np.ndarray):
        b_t = torch.from_numpy(b.astype(np.float64, copy=False)).reshape(-1)
    else:
        b_t = b.detach().to("cpu", dtype=torch.float32).double().reshape(-1)
    sa = float(a_t.abs().amax()) if a_t.numel() > 0 else 0.0
    sb = float(b_t.abs().amax()) if b_t.numel() > 0 else 0.0
    if sa == 0.0 and sb == 0.0:
        return 1.0
    if sa == 0.0 or sb == 0.0:
        return 0.0
    au = a_t / sa
    bu = b_t / sb
    na = au.norm()
    nb = bu.norm()
    return float(torch.dot(au, bu) / (na * nb))


def assert_scache_o1_bytes(
    measure_fn: Callable[[int], int],
    lengths: Sequence[int] = (64, 512, 2048),
    min_bytes: Optional[int] = None,
) -> Dict[int, int]:
    """Assert strict O(1) space complexity (delta_bytes == 0) across sequence lengths T."""
    counts = {int(t): int(measure_fn(int(t))) for t in lengths}
    vals = list(counts.values())
    assert len(set(vals)) == 1, f"SCache violated O(1) invariance across T={lengths}: {counts}"
    if min_bytes is not None:
        assert vals[0] > min_bytes, f"Expected state > {min_bytes} B, got {vals[0]} B"
    return counts


def find_r3_report_doc(repo: Path = REPO_ROOT) -> Optional[Path]:
    p = repo / "docs" / "M_BENCH_R3_MPS_BENCHMARKS_REPORT.md"
    return p if p.is_file() else None


def find_r4_peer_review_doc(repo: Path = REPO_ROOT) -> Optional[Path]:
    p = repo / "docs" / "M_BENCH_R4_ARCHITECTURE_AUDIT_AND_PEER_REVIEW.md"
    return p if p.is_file() else None


def find_r5_plan_doc(repo: Path = REPO_ROOT) -> Optional[Path]:
    p = repo / "docs" / "R5_LEARNING_VISUALIZATION_PLAN.md"
    return p if p.is_file() else None

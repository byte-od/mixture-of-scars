"""Zero-exemption E2E harness, ATen/MPS dispatch & op-count profilers, AST scanners, and harmonic builders."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import gc
import hashlib
import os
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, TypeVar
from pathlib import Path
import warnings

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

T = TypeVar("T")

REPO_ROOT = Path(__file__).resolve().parents[2]
E2E_BOTTLENECKS_DIR = Path(__file__).resolve().parent
GLOBAL_AGENTS_PATH = Path("/Users/juliocesarreisfilho/.gemini/config/rules/AGENTS.md")
REPO_AGENTS_PATH = REPO_ROOT / "AGENTS.md"

MAX_DRIVER_BYTES: int = int(3.5 * (1024 ** 3))

# Zero-exemption policy: no non-boundary file or qualname exemptions permitted.
DISCLOSED_NON_HOT_QUALNAMES: Tuple[str, ...] = ()
DISCLOSED_NON_HOT_FILES: Tuple[str, ...] = ()

WATCH_OPS: Tuple[str, ...] = (
    "aten::_local_scalar_dense",
    "aten::item",
    "aten::tolist",
    "aten::nonzero",
    "aten::is_nonzero",
    "aten::lift_fresh",
    "aten::lift_fresh_copy",
    "aten::quantile",
    "aten::_unique2",
    "aten::unique_dim",
    "aten::unique_consecutive",
    "aten::histc",
    "aten::bincount",
    "aten::_linalg_svd",
    "aten::linalg_svd",
    "aten::_linalg_eigh",
    "aten::linalg_eigh",
    "aten::_linalg_qr_helper",
    "aten::linalg_qr",
    "aten::linalg_solve",
    "aten::geqrf",
    "aten::median",
    "aten::nanmedian",
    "aten::kthvalue",
    "aten::mode",
    "mps::synchronize",
)
WATCH_OP_SET = frozenset(WATCH_OPS)

HOST_ONLY_FILES = frozenset({
    "scar_field/anti_memorization_eval.py",
    "scar_field/blind_natural_eval.py",
    "scar_field/spectral_init_v10.py",
})

EXPLICIT_HOST_BOUNDARY_EXACT = frozenset({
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
    "all_inclusive_physical_bytes",
    "all_inclusive_physical_bpw",
    "state_memory_breakdown",
    "recorded_timestamps",
    "byte_budget_summary",
    "scar_norm",
    "total_code0_flips",
    "tau_base",
    "gamma_scar",
    "last_domain_activity",
    "flush_async_telemetry",
    "flush_metrics_host",
    "flush_host",
    "flush_to_host",
    "snapshot_dict",
    "to_host_dict",
    "summary_dict",
    "_slice_chronological",
    "_format_payload",
    "_hadamard8_matrix",
    "_materialize_host_reply",
    "_materialize_host_generation",
    "_lazy_dev_resolver",
    "main",
    "main_cli",
    "run_tier1",
    "run_tier2",
})

EXPLICIT_HOST_BOUNDARY_PREFIXES = (
    "save_",
    "load_",
    "export_",
    "serialize_",
    "deserialize_",
    "cli_",
    "print_",
    "initialize_",
    "fit_",
)

EXPLICIT_HOST_BOUNDARY_SUFFIXES = ("_np", "_cpu_ref", "_reference")

SYNC_ATTR_CALLS = frozenset({
    "item",
    "tolist",
    "cpu",
    "numpy",
    "synchronize",
    "new_tensor",
    "nonzero",
    "is_nonzero",
    "unique",
    "unique_consecutive",
    "quantile",
    "nanquantile",
    "histc",
    "bincount",
    "median",
    "nanmedian",
    "kthvalue",
    "mode",
})

TORCH_SYNC_FUNCS = frozenset({
    "nonzero",
    "unique",
    "unique_consecutive",
    "quantile",
    "nanquantile",
    "from_numpy",
    "histc",
    "bincount",
    "median",
    "nanmedian",
    "kthvalue",
    "mode",
    "tensor",
    "as_tensor",
})

LINALG_FALLBACK_FUNCS = frozenset({
    "svd",
    "eigh",
    "qr",
    "solve",
    "cholesky",
    "cholesky_ex",
    "solve_triangular",
    "inv",
    "pinv",
    "lstsq",
    "lu_factor",
})

TORCH_FACTORY_FUNCS = frozenset({
    "tensor",
    "as_tensor",
    "zeros",
    "ones",
    "empty",
    "full",
    "arange",
    "linspace",
    "eye",
    "rand",
    "randn",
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
    "MultiheadAttention",
    "Transformer",
    "LSTM",
    "GRU",
    "GELU",
    "SiLU",
    "ReLU",
    "CrossEntropyLoss",
})

LEGACY_FUNCTIONAL_NAMES = frozenset({
    "linear",
    "layer_norm",
    "rms_norm",
    "softmax",
    "log_softmax",
    "gelu",
    "silu",
    "relu",
    "cross_entropy",
    "multi_head_attention_forward",
    "scaled_dot_product_attention",
})

LEGACY_TORCH_FUNCS = frozenset({"softmax", "log_softmax", "layer_norm"})

FP32_UNPACK_OPS = frozenset({
    "index",
    "embedding",
    "index_select",
    "gather",
    "take",
    "bitwise_and",
    "bitwise_right_shift",
    "empty",
    "empty_strided",
    "empty_like",
    "zeros",
    "zeros_like",
    "ones",
    "ones_like",
    "full",
    "full_like",
    "_to_copy",
    "expand",
    "repeat",
    "mul",
    "sub",
    "add",
    "div",
    "where",
    "scatter",
    "scatter_add",
    "masked_fill",
    "masked_scatter",
    "cat",
    "stack",
})

LEGACY_IMPORT_PREFIXES = ("transformers", "tiktoken", "sentencepiece")


@dataclass(frozen=True)
class Violation:
    file: str
    lineno: int
    qualname: str
    token: str


@dataclass
class DispatchProfile:
    result: Any
    total_ops: int
    op_counts: Dict[str, int]
    watch_hits: List[str]
    large_fp32_allocs: List[Tuple[str, Tuple[int, ...]]]


def pytest_configure(config: pytest.Config) -> None:
    """Register all custom markers used in `tests/e2e_bottlenecks`."""
    config.addinivalue_line("markers", "tier1: Tier 1 bottleneck feature verification")
    config.addinivalue_line("markers", "tier2: Tier 2 boundary & IEEE-754 extreme verification")
    config.addinivalue_line("markers", "tier3: Tier 3 pairwise cross-feature combinations")
    config.addinivalue_line("markers", "tier4: Tier 4 real-world end-user workloads")
    config.addinivalue_line("markers", "tier5: Tier 5 adversarial peer-review & gap regression verification")
    config.addinivalue_line("markers", "mps: Requires Apple Metal MPS (mps:0)")
    config.addinivalue_line("markers", "static_ast: Static AST architecture & Zero-Sync audit")


def _check_watch_hit(
    pkt: str,
    args: Tuple[Any, ...],
    kw: Dict[str, Any],
    hits: Dict[str, int],
) -> None:
    key = f"aten::{pkt}"
    if (
        key in WATCH_OP_SET
        or pkt.startswith("_linalg_")
        or (pkt.startswith("linalg_") and pkt not in ("linalg_vector_norm", "linalg_cross"))
    ):
        hits[key] = hits.get(key, 0) + 1
    elif pkt == "_to_copy" and args and isinstance(args[0], torch.Tensor):
        src_dev = args[0].device
        dst_dev = kw.get("device", None)
        if src_dev.type != "cpu" and dst_dev is not None and torch.device(dst_dev).type == "cpu":
            hits["aten::d2h_copy"] = hits.get("aten::d2h_copy", 0) + 1
    elif pkt == "copy_" and len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
        if args[0].device.type == "cpu" and args[1].device.type != "cpu":
            hits["aten::d2h_inplace_copy"] = hits.get("aten::d2h_inplace_copy", 0) + 1


class _WatchDispatchMode(TorchDispatchMode):
    """ATen/MPS dispatch monitor capturing syncs, CPU fallbacks, and D2H copies."""

    def __init__(self) -> None:
        super().__init__()
        self.hits: Dict[str, int] = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        pkt = func.overloadpacket.__name__
        _check_watch_hit(pkt, args, kw, self.hits)
        return func(*args, **kw)


def _iter_tensors(obj: Any) -> Iterable[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            if isinstance(item, torch.Tensor):
                yield item


class _OpCountDispatchMode(TorchDispatchMode):
    """Counts total ATen dispatches, watch hits, and unpacked large FP32 weight allocations."""

    def __init__(self, track_fp32_numel: Optional[int] = None) -> None:
        super().__init__()
        self.total_ops: int = 0
        self.op_counts: Dict[str, int] = {}
        self.hits: Dict[str, int] = {}
        self.track_fp32_numel = track_fp32_numel
        self.large_fp32_allocs: List[Tuple[str, Tuple[int, ...]]] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        pkt = func.overloadpacket.__name__
        key = f"aten::{pkt}"
        self.total_ops += 1
        self.op_counts[key] = self.op_counts.get(key, 0) + 1
        _check_watch_hit(pkt, args, kw, self.hits)
        out = func(*args, **kw)
        if self.track_fp32_numel is not None and pkt in FP32_UNPACK_OPS:
            for t in _iter_tensors(out):
                if (
                    t.dtype == torch.float32
                    and t.ndim >= 2
                    and int(t.numel()) >= int(self.track_fp32_numel)
                ):
                    self.large_fp32_allocs.append((key, tuple(int(s) for s in t.shape)))
        return out


def _sync_active_device(dev: Optional[torch.device] = None) -> None:
    if dev is not None:
        if dev.type == "mps" and torch.backends.mps.is_available():
            torch.mps.synchronize()
        elif dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(dev)
        return
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def profile_watch_ops_dispatch(
    fn: Callable[[], T],
    *,
    dev: Optional[torch.device] = None,
) -> Tuple[T, List[str]]:
    """Run `fn()` inside `_WatchDispatchMode` + `mps::synchronize` interceptor."""
    _sync_active_device(dev)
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
            result = fn()
    finally:
        if orig_mps_sync is not None:
            torch.mps.synchronize = orig_mps_sync  # type: ignore[assignment]
        if orig_cuda_sync is not None:
            torch.cuda.synchronize = orig_cuda_sync  # type: ignore[assignment]

    _sync_active_device(dev)
    hits = [f"{k}:{v}" for k, v in wd.hits.items() if v > 0]
    if sync_hits > 0:
        hits.append(f"mps::synchronize:{sync_hits}")
    return result, sorted(hits)


def profile_dispatch_ops(
    fn: Callable[[], T],
    *,
    track_fp32_numel: Optional[int] = None,
    dev: Optional[torch.device] = None,
) -> DispatchProfile:
    """Profile total ATen/MPS ops, watch hits, and optional large FP32 allocations."""
    _sync_active_device(dev)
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
        with _OpCountDispatchMode(track_fp32_numel=track_fp32_numel) as od:
            result = fn()
    finally:
        if orig_mps_sync is not None:
            torch.mps.synchronize = orig_mps_sync  # type: ignore[assignment]
        if orig_cuda_sync is not None:
            torch.cuda.synchronize = orig_cuda_sync  # type: ignore[assignment]

    _sync_active_device(dev)
    hits = [f"{k}:{v}" for k, v in od.hits.items() if v > 0]
    if sync_hits > 0:
        hits.append(f"mps::synchronize:{sync_hits}")
    return DispatchProfile(
        result=result,
        total_ops=int(od.total_ops),
        op_counts=dict(od.op_counts),
        watch_hits=sorted(hits),
        large_fp32_allocs=list(od.large_fp32_allocs),
    )


def assert_zero_watch_ops(fn: Callable[[], T], *, label: str = "", dev: Optional[torch.device] = None) -> T:
    result, hits = profile_watch_ops_dispatch(fn, dev=dev)
    assert hits == [], f"[{label or 'assert_zero_watch_ops'}] Expected zero WATCH_OPS, got: {hits}"
    return result


def parse_watch_hit_counts(hits: Sequence[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for item in hits:
        k, _, v = item.rpartition(":")
        out[k] = int(v)
    return out


def assert_driver_memory_bounded(
    dev: Optional[torch.device] = None,
    max_bytes: int = MAX_DRIVER_BYTES,
) -> int:
    """Assert Apple Metal `driver_allocated_memory() <= 3.5 GiB` (calls sync strictly outside profiled blocks)."""
    if dev is not None and dev.type != "mps":
        return 0
    if not torch.backends.mps.is_available():
        return 0
    torch.mps.synchronize()
    drv_b = int(torch.mps.driver_allocated_memory())
    assert drv_b <= max_bytes, (
        f"MPS driver_allocated_memory {drv_b / (1024 ** 3):.3f} GiB exceeds "
        f"{max_bytes / (1024 ** 3):.2f} GiB guardrail!"
    )
    return drv_b


def assert_mps_fallback_disabled() -> None:
    val = os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    assert val == "0", f"PYTORCH_ENABLE_MPS_FALLBACK must be '0', got {val!r}"


def mps_subprocess_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.65"
    env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.45"
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    return env


def assert_no_mps_fallback_warnings(caught: Sequence[warnings.WarningMessage]) -> None:
    bad = [
        str(w.message)
        for w in caught
        if ("falling back to cpu" in str(w.message).lower())
        or ("mpsfallback" in str(w.message).lower())
        or ("mps fallback" in str(w.message).lower())
    ]
    assert bad == [], f"MPS CPU fallback warnings emitted: {bad}"


@pytest.fixture(autouse=True)
def mps_hygiene_cleanup():
    yield
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


@pytest.fixture
def enforce_no_mps_fallback():
    assert_mps_fallback_disabled()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield caught
    assert_no_mps_fallback_warnings(caught)


@pytest.fixture(scope="session")
def mps_device() -> torch.device:
    if not torch.backends.mps.is_available():
        pytest.skip("Apple Metal MPS device (mps:0) is unavailable.")
    return torch.device("mps")


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    out: List[Tuple[str, Path]] = []
    for pkg in packages:
        pkg_dir = Path(root) / pkg
        if pkg_dir.is_file() and pkg_dir.suffix == ".py":
            out.append((pkg_dir.relative_to(REPO_ROOT).as_posix(), pkg_dir))
            continue
        if not pkg_dir.exists():
            continue
        for p in sorted(pkg_dir.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            out.append((p.relative_to(REPO_ROOT).as_posix(), p))
    return out


def _resolve_root_files(roots: Sequence[Path]) -> List[Tuple[str, Path]]:
    files: List[Tuple[str, Path]] = []
    seen: Set[Path] = set()
    for r in roots:
        rp = Path(r).resolve()
        if rp.is_file() and rp.suffix == ".py":
            if rp not in seen:
                seen.add(rp)
                try:
                    rel = rp.relative_to(REPO_ROOT).as_posix()
                except ValueError:
                    rel = rp.as_posix()
                files.append((rel, rp))
        elif rp.is_dir():
            for p in sorted(rp.rglob("*.py")):
                if "__pycache__" in p.parts:
                    continue
                if p not in seen:
                    seen.add(p)
                    try:
                        rel = p.relative_to(REPO_ROOT).as_posix()
                    except ValueError:
                        rel = p.as_posix()
                    files.append((rel, p))
    return files


# ---------------------------------------------------------------------------
# Hardened Zero-Exemption AST Scanners
# ---------------------------------------------------------------------------

def _is_explicit_host_boundary(name: str) -> bool:
    if name in EXPLICIT_HOST_BOUNDARY_EXACT:
        return True
    if name.startswith(EXPLICIT_HOST_BOUNDARY_PREFIXES):
        return True
    if name.endswith(EXPLICIT_HOST_BOUNDARY_SUFFIXES):
        return True
    return False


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
    torch_sync_aliases: Dict[str, str] = {}
    device_sync_aliases: Dict[str, str] = {}
    torch_factory_aliases: Set[str] = set()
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
            elif node.module in ("torch.mps", "torch.cuda"):
                for alias in node.names:
                    if alias.name == "synchronize":
                        device_sync_aliases[alias.asname or alias.name] = f"{node.module}.synchronize"
            elif node.module == "torch":
                for alias in node.names:
                    as_name = alias.asname or alias.name
                    if alias.name in LINALG_FALLBACK_FUNCS:
                        linalg_fn_aliases[as_name] = alias.name
                    elif alias.name == "linalg":
                        linalg_mod_aliases.add(as_name)
                    if alias.name in TORCH_SYNC_FUNCS:
                        torch_sync_aliases[as_name] = alias.name
                    if alias.name in TORCH_FACTORY_FUNCS:
                        torch_factory_aliases.add(as_name)
                    if alias.name == "device":
                        device_fn_aliases.add(as_name)
    return {
        "torch_aliases": torch_aliases,
        "linalg_mod_aliases": linalg_mod_aliases,
        "linalg_fn_aliases": linalg_fn_aliases,
        "torch_sync_aliases": torch_sync_aliases,
        "device_sync_aliases": device_sync_aliases,
        "torch_factory_aliases": torch_factory_aliases,
        "device_fn_aliases": device_fn_aliases,
    }


def _iter_active_functions(tree: ast.Module) -> Iterable[Tuple[str, ast.AST]]:
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_explicit_host_boundary(node.name):
                continue
            yield (node.name, node)
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if _is_explicit_host_boundary(item.name):
                        continue
                    yield (f"{node.name}.{item.name}", item)


def _is_if_main_guard(node: ast.AST) -> bool:
    if not isinstance(node, ast.If):
        return False
    t = node.test
    return isinstance(t, ast.Compare) and isinstance(t.left, ast.Name) and t.left.id == "__name__"


def _expr_is_cpu_device_guard(expr: ast.AST) -> bool:
    """Strict CPU-only device guard (ONLY `*.device.type == 'cpu'`, NO `!= 'mps'` or `not async_mode`!)."""
    src_dump = ast.dump(expr)
    if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and len(expr.comparators) == 1:
        comp = expr.comparators[0]
        op = expr.ops[0]
        if isinstance(op, ast.Eq) and isinstance(comp, ast.Constant) and comp.value == "cpu" and "attr='type'" in src_dump:
            return True
    return False


def _is_cpu_only_branch(node: ast.AST) -> bool:
    if not isinstance(node, ast.If):
        return False
    if _expr_is_cpu_device_guard(node.test):
        return True
    if isinstance(node.test, ast.BoolOp) and isinstance(node.test.op, ast.And):
        return any(_expr_is_cpu_device_guard(v) for v in node.test.values)
    return False


def _is_gpu_or_mps_branch(node: ast.AST) -> bool:
    if not isinstance(node, ast.If):
        return False
    src_dump = ast.dump(node.test)
    if isinstance(node.test, ast.Compare) and len(node.test.ops) == 1 and len(node.test.comparators) == 1:
        comp = node.test.comparators[0]
        op = node.test.ops[0]
        if isinstance(op, ast.In) and isinstance(comp, (ast.Tuple, ast.List, ast.Set)) and "attr='type'" in src_dump:
            elts = {e.value for e in comp.elts if isinstance(e, ast.Constant)}
            if {"cuda", "mps"}.issubset(elts):
                return True
    return False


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
            if stmt.body and isinstance(stmt.body[-1], ast.Return):
                return
            continue
        yield from _walk_active_ast(stmt)


def _walk_active_ast(node: ast.AST) -> Iterable[ast.AST]:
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
                yield from _walk_active_ast(child)
            yield from _walk_stmt_list(body)
            orelse = getattr(node, "orelse", None)
            if isinstance(orelse, list) and orelse:
                yield from _walk_stmt_list(orelse)
            return
    for child in ast.iter_child_nodes(node):
        yield from _walk_active_ast(child)


_TENSOR_METHOD_HINTS = frozenset({
    "any", "all", "sum", "mean", "max", "min", "amax", "amin", "norm",
    "abs", "float", "long", "int", "bool", "to", "detach", "squeeze",
    "unsqueeze", "reshape", "view", "clamp", "isfinite", "isinf", "isnan",
    "clone", "contiguous", "square", "sqrt", "rsqrt", "matmul", "bmm",
})
_SCALAR_CALL_NAMES = frozenset({"len", "max", "min", "range", "isinstance", "hasattr", "getattr", "id", "ord", "chr"})


def _is_scalar_annotation(ann: Optional[ast.AST]) -> bool:
    if ann is None:
        return False
    return ast.unparse(ann) in ("int", "float", "bool", "str", "Optional[int]", "Optional[float]", "Optional[bool]")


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
        bname = base.id if isinstance(base, ast.Name) else (base.attr if isinstance(base, ast.Attribute) else None)
        if bname == "Optional":
            return _is_tensor_annotation(ann.slice)
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        return _is_tensor_annotation(ann.left) or _is_tensor_annotation(ann.right)
    return False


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
            or any(_expr_looks_tensor_producing(c, tensor_vars, torch_aliases, import_info) for c in expr.comparators)
        )
    if isinstance(expr, ast.Call):
        fn = expr.func
        linalg_mod_aliases = import_info["linalg_mod_aliases"] if import_info else set()
        linalg_fn_aliases = import_info["linalg_fn_aliases"] if import_info else {}
        torch_factory_aliases = import_info["torch_factory_aliases"] if import_info else set()
        if isinstance(fn, ast.Attribute):
            if fn.attr in _TENSOR_METHOD_HINTS:
                return True
            if isinstance(fn.value, ast.Name) and (fn.value.id in torch_aliases or fn.value.id in linalg_mod_aliases):
                return True
            if isinstance(fn.value, ast.Attribute) and isinstance(fn.value.value, ast.Name) and fn.value.value.id in torch_aliases:
                return True
            if fn.attr.endswith("_tensor") or fn.attr == "forward":
                return True
        elif isinstance(fn, ast.Name):
            if fn.id in torch_factory_aliases or fn.id in linalg_fn_aliases:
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
    nodes = list(_walk_active_ast(fn_node))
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
                                if _expr_looks_tensor_producing(sub_v, tensor_vars, torch_aliases, import_info):
                                    tensor_vars.update(_iter_assign_target_names(sub_t))
                        elif _expr_looks_tensor_producing(node.value, tensor_vars, torch_aliases, import_info):
                            tensor_vars.update(_iter_assign_target_names(tgt))
                    elif isinstance(tgt, ast.Name):
                        if _expr_looks_tensor_producing(node.value, tensor_vars, torch_aliases, import_info):
                            tensor_vars.add(tgt.id)
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                if _is_tensor_annotation(node.annotation) or (
                    not _is_scalar_annotation(node.annotation)
                    and _expr_looks_tensor_producing(node.value, tensor_vars, torch_aliases, import_info)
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
        is_dev = (
            isinstance(fn, ast.Attribute)
            and fn.attr == "device"
            and isinstance(fn.value, ast.Name)
            and fn.value.id in torch_aliases
        ) or (isinstance(fn, ast.Name) and fn.id in device_fn_aliases)
        if is_dev:
            if expr.args and isinstance(expr.args[0], ast.Constant) and expr.args[0].value == "cpu":
                return True
            if any(kw.arg == "type" and isinstance(kw.value, ast.Constant) and kw.value.value == "cpu" for kw in expr.keywords):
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
    if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id in torch_aliases:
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
    linalg_aliases: Dict[str, str],
    linalg_mod_aliases: Set[str] = frozenset(),
) -> Optional[str]:
    fn = node.func
    if isinstance(fn, ast.Attribute) and fn.attr in LINALG_FALLBACK_FUNCS:
        if isinstance(fn.value, ast.Attribute) and fn.value.attr == "linalg" and isinstance(fn.value.value, ast.Name) and fn.value.value.id in torch_aliases:
            return f"torch.linalg.{fn.attr}()"
        if isinstance(fn.value, ast.Name) and fn.value.id in linalg_mod_aliases:
            return f"torch.linalg.{fn.attr}()"
        if isinstance(fn.value, ast.Name) and fn.value.id in torch_aliases:
            return f"torch.{fn.attr}()"
    elif isinstance(fn, ast.Name) and fn.id in linalg_aliases:
        return f"torch.linalg.{linalg_aliases[fn.id]}()"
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
        return _cond_tensor_sync_reason(expr.operand, tensor_vars, torch_aliases, import_info, f"{prefix} not")
    if isinstance(expr, ast.BoolOp):
        for val in expr.values:
            hit = _cond_tensor_sync_reason(val, tensor_vars, torch_aliases, import_info, prefix)
            if hit is not None:
                return hit
        return None
    if isinstance(expr, ast.Subscript) and _expr_looks_tensor_producing(expr, tensor_vars, torch_aliases, import_info):
        return f"{prefix} {ast.unparse(expr)}"
    if isinstance(expr, ast.Compare):
        if any(not isinstance(op, (ast.Is, ast.IsNot, ast.In, ast.NotIn)) for op in expr.ops):
            if _expr_looks_tensor_producing(expr.left, tensor_vars, torch_aliases, import_info) or any(
                _expr_looks_tensor_producing(c, tensor_vars, torch_aliases, import_info) for c in expr.comparators
            ):
                return f"{prefix} {ast.unparse(expr)}"
        return None
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
        if isinstance(expr.func.value, ast.Name) and expr.func.value.id in tensor_vars and expr.func.attr in _TENSOR_METHOD_HINTS:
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
    import_info: Dict[str, Any],
) -> List[Violation]:
    hits: List[Violation] = []
    torch_aliases = import_info["torch_aliases"]
    linalg_aliases = import_info["linalg_fn_aliases"]
    linalg_mod_aliases = import_info["linalg_mod_aliases"]
    torch_sync_aliases = import_info["torch_sync_aliases"]
    device_sync_aliases = import_info.get("device_sync_aliases", {})
    torch_factory_aliases = import_info["torch_factory_aliases"]
    device_fn_aliases = import_info["device_fn_aliases"]

    tensor_vars = _collect_tensor_vars(fn_node, torch_aliases, import_info=import_info)
    skip_ifexp_orelse_ids: Set[int] = set()
    for node in _walk_active_ast(fn_node):
        if id(node) in skip_ifexp_orelse_ids:
            continue
        if isinstance(node, (ast.If, ast.While, ast.IfExp)):
            if _is_isinstance_tensor_ifexp(node):
                assert isinstance(node, ast.IfExp)
                for sub in ast.walk(node.orelse):
                    skip_ifexp_orelse_ids.add(id(sub))
            prefix = "if" if isinstance(node, ast.If) else ("while" if isinstance(node, ast.While) else "ifexp")
            cond_hit = _cond_tensor_sync_reason(node.test, tensor_vars, torch_aliases, import_info, prefix)
            if cond_hit is not None:
                hits.append(Violation(file=rel, lineno=node.lineno, qualname=qualname, token=cond_hit))
            continue

        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        call_kind: Optional[str] = None
        if isinstance(fn, ast.Attribute):
            if fn.attr in SYNC_ATTR_CALLS:
                call_kind = f".{fn.attr}()"
            elif fn.attr in TORCH_SYNC_FUNCS and isinstance(fn.value, ast.Name) and fn.value.id in torch_aliases:
                call_kind = f"torch.{fn.attr}()"
            else:
                cpu_hit = _call_targets_cpu(node, torch_aliases, torch_factory_aliases, device_fn_aliases)
                if cpu_hit is not None:
                    call_kind = cpu_hit
                else:
                    call_kind = _is_linalg_fallback_call(node, torch_aliases, linalg_aliases, linalg_mod_aliases)
        elif isinstance(fn, ast.Name):
            if fn.id in ("bool", "float", "int") and node.args:
                if _expr_looks_tensor_producing(node.args[0], tensor_vars, torch_aliases, import_info):
                    call_kind = f"{fn.id}(tensor)"
            elif fn.id in torch_sync_aliases:
                call_kind = f"torch.{torch_sync_aliases[fn.id]}()"
            elif fn.id in device_sync_aliases:
                call_kind = f"{device_sync_aliases[fn.id]}()"
            else:
                cpu_hit = _call_targets_cpu(node, torch_aliases, torch_factory_aliases, device_fn_aliases)
                if cpu_hit is not None:
                    call_kind = cpu_hit
                else:
                    call_kind = _is_linalg_fallback_call(node, torch_aliases, linalg_aliases, linalg_mod_aliases)

        if call_kind is not None:
            hits.append(Violation(file=rel, lineno=node.lineno, qualname=qualname, token=call_kind))
    return hits


def scan_all_active_paths_for_syncs(
    roots: Sequence[Path],
    *,
    allow_codec_jacobi_helpers: bool = False,
) -> List[Violation]:
    """Zero-exemption AST scan across all active non-host-boundary functions in `roots`."""
    del allow_codec_jacobi_helpers  # Zero exemptions enforced.
    files = _resolve_root_files(roots)
    hits: List[Violation] = []
    for rel, path in files:
        if rel.endswith("/cli.py") or rel in HOST_ONLY_FILES or rel in DISCLOSED_NON_HOT_FILES:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if not _has_torch_import(tree):
            continue
        import_info = _collect_torch_import_info(tree)
        for qualname, fn_node in _iter_active_functions(tree):
            if qualname in DISCLOSED_NON_HOT_QUALNAMES:
                continue
            hits.extend(_scan_fn_for_syncs(fn_node, qualname, rel, import_info))
    return hits


def scan_files_for_autograd(roots: Sequence[Path]) -> List[Violation]:
    files = _resolve_root_files(roots)
    hits: List[Violation] = []
    for rel, path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        torch_aliases: Set[str] = {"torch"}
        autograd_aliases: Set[str] = {"autograd"}
        grad_ctrl_aliases: Dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "torch":
                        torch_aliases.add(alias.asname or "torch")
                    elif alias.name == "torch.autograd" and alias.asname:
                        autograd_aliases.add(alias.asname)
            elif isinstance(node, ast.ImportFrom) and node.module == "torch":
                for alias in node.names:
                    as_name = alias.asname or alias.name
                    if alias.name == "autograd":
                        autograd_aliases.add(as_name)
                    elif alias.name in ("enable_grad", "set_grad_enabled"):
                        grad_ctrl_aliases[as_name] = alias.name
            elif isinstance(node, ast.ImportFrom) and node.module == "torch.autograd":
                for alias in node.names:
                    if alias.name in ("grad", "Function"):
                        hits.append(Violation(rel, node.lineno, "<module>", f"from torch.autograd import {alias.name}"))
                    elif alias.name in ("enable_grad", "set_grad_enabled"):
                        grad_ctrl_aliases[alias.asname or alias.name] = alias.name
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("torch.optim"):
                hits.append(Violation(rel, node.lineno, "<module>", f"from {node.module}"))

        def _is_true_grad_arg(call_node: ast.Call) -> bool:
            if call_node.args and isinstance(call_node.args[0], ast.Constant) and call_node.args[0].value is True:
                return True
            return any(
                kw.arg == "mode" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                for kw in call_node.keywords
            )

        def _is_torch_or_autograd_obj(expr: ast.AST) -> bool:
            if isinstance(expr, ast.Name):
                return expr.id in torch_aliases or expr.id in autograd_aliases
            if isinstance(expr, ast.Attribute) and expr.attr == "autograd":
                return isinstance(expr.value, ast.Name) and expr.value.id in torch_aliases
            return False

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and fn.attr == "backward":
                    hits.append(Violation(rel, node.lineno, "<call>", ".backward()"))
                elif isinstance(fn, ast.Attribute) and fn.attr == "requires_grad_":
                    if (
                        (node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value is True)
                        or any(kw.arg == "requires_grad" and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in node.keywords)
                    ):
                        hits.append(Violation(rel, node.lineno, "<call>", ".requires_grad_(True)"))
                elif isinstance(fn, ast.Attribute) and fn.attr == "enable_grad":
                    if _is_torch_or_autograd_obj(fn.value):
                        hits.append(Violation(rel, node.lineno, "<call>", f"{ast.unparse(fn)}()"))
                elif isinstance(fn, ast.Attribute) and fn.attr == "set_grad_enabled":
                    if _is_torch_or_autograd_obj(fn.value) and _is_true_grad_arg(node):
                        hits.append(Violation(rel, node.lineno, "<call>", f"{ast.unparse(fn)}(True)"))
                elif isinstance(fn, ast.Name) and fn.id in grad_ctrl_aliases:
                    orig = grad_ctrl_aliases[fn.id]
                    if orig == "enable_grad":
                        hits.append(Violation(rel, node.lineno, "<call>", "enable_grad()"))
                    elif orig == "set_grad_enabled" and _is_true_grad_arg(node):
                        hits.append(Violation(rel, node.lineno, "<call>", "set_grad_enabled(True)"))
                elif isinstance(fn, ast.Attribute) and fn.attr in ("grad", "Function"):
                    if isinstance(fn.value, ast.Attribute) and fn.value.attr == "autograd":
                        hits.append(Violation(rel, node.lineno, "<call>", f"torch.autograd.{fn.attr}"))
                    elif isinstance(fn.value, ast.Name) and fn.value.id in autograd_aliases:
                        hits.append(Violation(rel, node.lineno, "<call>", f"{fn.value.id}.{fn.attr}"))
            elif isinstance(node, ast.Attribute) and node.attr in ("grad", "Function"):
                if isinstance(node.value, ast.Attribute) and node.value.attr == "autograd":
                    hits.append(Violation(rel, node.lineno, "<attr>", f"torch.autograd.{node.attr}"))
                elif isinstance(node.value, ast.Name) and node.value.id in autograd_aliases:
                    hits.append(Violation(rel, node.lineno, "<attr>", f"{node.value.id}.{node.attr}"))
            elif isinstance(node, ast.Assign):
                if isinstance(node.value, ast.Constant) and node.value.value is True:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Attribute) and tgt.attr == "requires_grad":
                            hits.append(Violation(rel, node.lineno, "<assign>", f"{ast.unparse(tgt)} = True"))
            elif isinstance(node, ast.AnnAssign):
                if (
                    node.value is not None
                    and isinstance(node.value, ast.Constant)
                    and node.value.value is True
                    and isinstance(node.target, ast.Attribute)
                    and node.target.attr == "requires_grad"
                ):
                    hits.append(Violation(rel, node.lineno, "<assign>", f"{ast.unparse(node.target)} = True"))
            elif isinstance(node, ast.keyword) and node.arg == "requires_grad":
                if isinstance(node.value, ast.Constant) and node.value.value is True:
                    hits.append(Violation(rel, node.lineno, "<kw>", "requires_grad=True"))
    return hits


def _is_square_expr(expr: ast.AST) -> bool:
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Pow) and isinstance(expr.right, ast.Constant) and expr.right.value == 2:
        return True
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        return ast.dump(expr.left) == ast.dump(expr.right)
    if isinstance(expr, ast.Call):
        fn = expr.func
        if isinstance(fn, ast.Attribute):
            if fn.attr == "pow" and len(expr.args) == 1 and isinstance(expr.args[0], ast.Constant) and expr.args[0].value == 2:
                return True
            if fn.attr == "square" and len(expr.args) in (0, 1):
                return True
        elif isinstance(fn, ast.Name) and fn.id == "square" and len(expr.args) == 1:
            return True
    return False


def _flatten_mult_factors(expr: ast.AST) -> Tuple[int, List[ast.AST]]:
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
        sign, factors = _flatten_mult_factors(expr.operand)
        return -sign, factors
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.UAdd):
        return _flatten_mult_factors(expr.operand)
    if isinstance(expr, ast.Constant) and isinstance(expr.value, (int, float)) and not isinstance(expr.value, bool):
        if expr.value < 0:
            return -1, [ast.Constant(value=abs(expr.value))]
        return 1, [expr]
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        sl, fl = _flatten_mult_factors(expr.left)
        sr, fr = _flatten_mult_factors(expr.right)
        return sl * sr, fl + fr
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
        sl, fl = _flatten_mult_factors(expr.left)
        sr, _ = _flatten_mult_factors(expr.right)
        return sl * sr, fl
    return 1, [expr]


def _is_negative_square_expr(expr: ast.AST) -> bool:
    sign, factors = _flatten_mult_factors(expr)
    if sign >= 0:
        return False
    if any(_is_square_expr(f) for f in factors):
        return True
    non_const_dumps = [ast.dump(f) for f in factors if not isinstance(f, ast.Constant)]
    return len(non_const_dumps) != len(set(non_const_dumps))


def scan_files_for_gaussians(roots: Sequence[Path]) -> List[Violation]:
    files = _resolve_root_files(roots)
    hits: List[Violation] = []
    for rel, path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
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
                hits.append(Violation(rel, node.lineno, "<gaussian>", hit_kind))
    return hits


def scan_files_for_legacy_facades(roots: Sequence[Path]) -> List[Violation]:
    files = _resolve_root_files(roots)
    hits: List[Violation] = []
    for rel, path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        torch_aliases: Set[str] = {"torch"}
        nn_aliases: Set[str] = {"nn"}
        functional_aliases: Set[str] = {"F"}
        imported_legacy: Set[str] = set()
        imported_legacy_fn: Set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(alias.name == p or alias.name.startswith(p + ".") for p in LEGACY_IMPORT_PREFIXES):
                        hits.append(Violation(rel, node.lineno, "<import>", f"import {alias.name}"))
                    elif alias.name == "torch":
                        torch_aliases.add(alias.asname or "torch")
                    elif alias.name == "torch.nn":
                        nn_aliases.add(alias.asname or "nn")
                    elif alias.name == "torch.nn.functional" and alias.asname:
                        functional_aliases.add(alias.asname)
            elif isinstance(node, ast.ImportFrom) and node.module:
                if any(node.module == p or node.module.startswith(p + ".") for p in LEGACY_IMPORT_PREFIXES):
                    hits.append(Violation(rel, node.lineno, "<import>", f"from {node.module}"))
                elif node.module == "torch":
                    for a in node.names:
                        as_name = a.asname or a.name
                        if a.name == "nn":
                            nn_aliases.add(as_name)
                        elif a.name in LEGACY_TORCH_FUNCS:
                            imported_legacy_fn.add(as_name)
                elif node.module == "torch.nn":
                    for a in node.names:
                        as_name = a.asname or a.name
                        if a.name in LEGACY_NN_LAYER_NAMES:
                            imported_legacy.add(as_name)
                        elif a.name == "functional":
                            functional_aliases.add(as_name)
                elif node.module == "torch.nn.functional":
                    for a in node.names:
                        if a.name in LEGACY_FUNCTIONAL_NAMES:
                            imported_legacy_fn.add(a.asname or a.name)

        def _match_nn(expr: ast.AST) -> Optional[str]:
            if isinstance(expr, ast.Attribute) and expr.attr in LEGACY_NN_LAYER_NAMES and isinstance(expr.value, ast.Name) and expr.value.id in nn_aliases:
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

        def _match_functional(expr: ast.AST) -> Optional[str]:
            if isinstance(expr, ast.Attribute):
                if expr.attr in LEGACY_FUNCTIONAL_NAMES:
                    if isinstance(expr.value, ast.Name) and expr.value.id in functional_aliases:
                        return f"{expr.value.id}.{expr.attr}"
                    if (
                        isinstance(expr.value, ast.Attribute)
                        and expr.value.attr == "functional"
                        and isinstance(expr.value.value, ast.Name)
                        and expr.value.value.id in nn_aliases
                    ):
                        return f"{expr.value.value.id}.functional.{expr.attr}"
                    if (
                        isinstance(expr.value, ast.Attribute)
                        and expr.value.attr == "functional"
                        and isinstance(expr.value.value, ast.Attribute)
                        and expr.value.value.attr == "nn"
                        and isinstance(expr.value.value.value, ast.Name)
                        and expr.value.value.value.id in torch_aliases
                    ):
                        return f"{expr.value.value.value.id}.nn.functional.{expr.attr}"
                if expr.attr in LEGACY_TORCH_FUNCS and isinstance(expr.value, ast.Name) and expr.value.id in torch_aliases:
                    return f"{expr.value.id}.{expr.attr}"
            elif isinstance(expr, ast.Name) and expr.id in imported_legacy_fn:
                return expr.id
            return None

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                matched = _match_nn(node.func)
                if matched is not None:
                    hits.append(Violation(rel, node.lineno, "<legacy_nn>", f"{matched}()"))
                else:
                    matched_fn = _match_functional(node.func)
                    if matched_fn is not None:
                        hits.append(Violation(rel, node.lineno, "<legacy_fn>", f"{matched_fn}()"))
            elif isinstance(node, ast.ClassDef):
                for base in node.bases:
                    matched = _match_nn(base)
                    if matched is not None:
                        hits.append(Violation(rel, node.lineno, "<legacy_nn>", f"class({matched})"))
    return hits


def scan_files_for_metal_compile_shader_active(path: Path) -> bool:
    """Verify `scar_field/metal_kernels.py` exists and compiles real MSL shaders via `torch.mps.compile_shader`."""
    p = Path(path)
    if not p.is_file():
        return False
    src = p.read_text(encoding="utf-8")
    tree = ast.parse(src)
    has_compile_shader = False
    has_msl_kernel_string = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "compile_shader":
            has_compile_shader = True
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and node.args[1].value == "compile_shader":
                has_compile_shader = True
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "kernel void " in node.value and "metal::" in node.value or ("kernel void " in node.value and "as_type<uint>" in node.value):
                has_msl_kernel_string = True
    return has_compile_shader and has_msl_kernel_string


# ---------------------------------------------------------------------------
# Deterministic Harmonic Input & Config Builders (Zero-Gaussian)
# ---------------------------------------------------------------------------

def make_harmonic_tensor(
    shape: Sequence[int],
    *,
    seed_phase: float = 0.37,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "mps",
    unit_norm: bool = True,
) -> torch.Tensor:
    """Deterministic zero-Gaussian prime-harmonic `cos/sin` tensor."""
    total = 1
    for s in shape:
        total *= int(s)
    if total == 0:
        return torch.zeros(tuple(int(s) for s in shape), dtype=dtype, device=device)
    idx = torch.arange(1, total + 1, dtype=torch.float32) + float(seed_phase * 17.0)
    raw = (
        torch.cos(idx * 0.137 + 0.31 * (seed_phase + 1.0))
        + 0.6180339887 * torch.sin(idx * 0.271 - 0.19 * (seed_phase + 2.0))
    ).reshape(*shape)
    if unit_norm and len(shape) >= 1 and int(shape[-1]) > 0:
        nrm = raw.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        raw = raw / nrm
    return raw.to(device=device, dtype=dtype)


def make_structured_utf8_batch(
    batch_size: int,
    seq_len: int,
    *,
    step_idx: int = 0,
    device: torch.device | str = "mps",
) -> torch.Tensor:
    domains = (
        b"def scar_step(x, k): return (x * k + 1) & 255  # Gosset E8 crystal pulse\n",
        b"SUM(1..8)=36 | 2^8=256 | 7*13=91 | 19*11=209 | cos(0)=1.000 | O(1) SCache\n",
        b"EN: The spherical crystal converges cleanly. PT: O cristal esferico converge bem.\n",
        b"Q: What is the state space? A: Constant O(1) matrix independent of sequence T.\n",
    )
    rows: List[List[int]] = []
    for b in range(batch_size):
        pat = domains[(b + step_idx) % len(domains)]
        offset = ((b * 7) + (step_idx * 3)) % len(pat)
        shifted = pat[offset:] + pat[:offset]
        rep = (shifted * ((seq_len // len(shifted)) + 2))[:seq_len]
        rows.append(list(rep))
    return torch.tensor(rows, dtype=torch.long, device=device)


def make_t1d_config_and_trainer(
    device: torch.device | str = "mps",
    *,
    vernier_bits: int = 8,
    fast_scar_rank: int = 16,
    cycles: int = 3,
    d_dim: int = 128,
    seed: int = 20261127,
):
    from scar_field.engine import ScarFieldConfig, ScarFieldEngine

    torch.manual_seed(seed)
    cfg = ScarFieldConfig(
        d_form=d_dim,
        d_world=d_dim,
        d_bus=d_dim,
        d_key=d_dim,
        num_macro_cycles=cycles,
        plasticity_vernier_bits=vernier_bits,
        plasticity_fast_scar_rank=fast_scar_rank,
        plasticity_forward_mode="subvoronoi_vernier",
    )
    eng = ScarFieldEngine(cfg).to(device)
    for p in eng.parameters():
        p.requires_grad_(False)
    trainer = eng.create_harmonic_native_trainer(
        e8_lr=1.6e-2,
        pole_lr=2.0e-2,
        scalar_lr=5.0e-3,
        heal_every=5,
        vernier_bits=vernier_bits,
        fast_scar_rank=fast_scar_rank,
        batch_tiles=4,
        use_unified_voronoi_vernier=True,
    )
    return cfg, eng, trainer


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
    return float(torch.dot(au, bu) / (au.norm() * bu.norm()))


def assert_scache_o1_bytes(
    measure_fn: Callable[[int], int],
    lengths: Sequence[int] = (64, 512, 2048),
    min_bytes: Optional[int] = None,
) -> Dict[int, int]:
    counts = {int(t): int(measure_fn(int(t))) for t in lengths}
    vals = list(counts.values())
    assert len(set(vals)) == 1, f"SCache violated O(1) invariance across T={lengths}: {counts}"
    if min_bytes is not None:
        assert vals[0] > min_bytes, f"Expected state > {min_bytes} B, got {vals[0]} B"
    return counts

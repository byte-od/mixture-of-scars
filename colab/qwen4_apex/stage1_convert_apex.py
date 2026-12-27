#!/usr/bin/env python3
"""
colab/qwen4_apex/stage1_convert_apex.py

Colab A100 High-RAM (40 GB & 80 GB) & G4 Blackwell (96 GB) Stage-1 Analytical
Sovereign Converter for Qwen/Qwen4-35B-A3B -> Apex Backbone + Twisted-E8 (.qw4.scar):

  Auto-Adaptive Memory Modes (`--mode auto`):
    - `full` (VRAM >= 74 GiB & RAM >= 140 GiB: A100 80 GB / RTX PRO 6000 96 GB):
        Dynamic surgical device_map built from actual model skeleton (pinning 38.15 GiB
        PLE embedding in host RAM, 0 nonexistent keys), `model.model(...)` without full
        `[B, T, V]` logits materialization (-1.90 GiB BF16 VRAM) + zero-spike sparse
        `tsallis15_topk_sparse_gpu` (-3.1 GiB FP64 VRAM!), **1 SINGLE 40-layer forward
        pass on A100 80 GB** via resident GPU H_dn + async double-buffered `pinned_triu`
        flushing overflow layers to host RAM on a background CPU thread, and complete
        teacher unload before GPU Block-8 LDLQ packing.
    - `streaming` (VRAM < 74 GiB or RAM < 140 GiB: A100 40 GB High-RAM 83.5 GiB!):
        Zero-OOM 1-layer-at-a-time streaming directly from HF safetensors using a meta
        `text_cfg` skeleton, in-place sharded PLE loading (no 2x cat RAM spike), GPU-
        resident `captured_h` + deduplicated kwargs, and immediate Xet cache purge.

  Mathematical & Engineering Guarantees (100% @torch.no_grad(), Zero STE, Zero Softmax, Zero SiLU):
    - Root heads: RAW_FP16 exact finite `embed_tokens` & `lm_head` (0 B wired embed in Mac LRU!)
    - 40 Dense layers: libscar_codec INT4_BLK64 + FWHT_WIDE + coupled-2 INT4_SCAR r=8 + col_spikes=8
      (encoded in parallel with GPU expert quantization, `SCAR_NUM_THREADS` capped to prevent thrashing!)
    - 40 Shared experts: 0.0-ULP SwiGLU D_e (with `imp * sp` on down_proj!) + INT4_BLK64 + col_spikes=4
    - 10,240 Routed experts (auto-batched G=64 on A100 80GB / G4, G=32 on A100 40GB):
        * Exact 0.0-ULP Sterbenz-Dekker SwiGLU D_e (+ exact H_dn' = D_e H_dn D_e!)
        * Overflow/subnormal-immune FP64 Weighted Bilateral Ruiz + Rademacher + strided Kronecker FWHT
        * Shared scale-normalized Block-8 Cholesky LDLQ (1 Cholesky shared across Triple & Race4!)
        * Exact Raw-Error LDLQ + Tensor-Core `tf32x3` Triton SRAM Beam-16 (fused 4-rot Race-4!)
        * Pipelined background `pack_moe_slab` + `writer.append` thread (overlaps Layer L I/O with Layer L+1 GPU!)
    - Canonical descriptor order (`SCAR_QW4_SUB_MOE_GATE` BEFORE `SCAR_QW4_SUB_MOE_SLAB`).
    - Uniformly sampled anchors across ALL batches (`--anchor-tokens-per-layer 4096`) with disjoint
      held-out tail + automatic atomic backup of `.qw4.scar` files AND `stage1_distill_cache` to Drive!

Strictly isolated outside `native/`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from scar_codec_bridge import (
    APEX_DENSE_SC2D_SUBS,
    APEX_EXPERT_CODEC_NAMES,
    APEX_RAW_FP16_PROMOTED_SUBS,
    CODEC_NAME_TO_MODE,
    DISTILL_ANCHORS_FILE,
    DISTILL_TOP128_FILE,
    SCAR_APEX_COL_IMP_ALPHA_F32,
    SCAR_FLT_MAX_F32,
    SCAR_MOE_PROJ_DOWN,
    SCAR_MOE_PROJ_GATE_UP,
    SCAR_MOE_PROJ_SHARED_DOWN,
    SCAR_MOE_PROJ_SHARED_GATE,
    SCAR_MOE_PROJ_SHARED_UP,
    SCAR_QW4_FLAG_HAS_ENGRAM_EXT,
    SCAR_QW4_FLAG_HAS_SCACHE_10,
    SCAR_QW4_ROOT_LAYER,
    SCAR_QW4_SUB_DN_IN_QKV,
    SCAR_QW4_SUB_DN_IN_Z,
    SCAR_QW4_SUB_DN_OUT_PROJ,
    SCAR_QW4_SUB_EMBED_TOKENS,
    SCAR_QW4_SUB_LM_HEAD,
    SCAR_QW4_SUB_MOE_GATE,
    SCAR_QW4_SUB_MOE_SLAB,
    SCAR_QW4_SUB_PLE_KEY_PROJ,
    SCAR_QW4_SUB_PLE_VALUE_PROJ,
    SCAR_QW4_SUB_QSA_O_PROJ,
    SCAR_QW4_SUB_QSA_Q_PROJ,
    SCAR_QW4_TKIND_LAYER_MOE_SLAB,
    SCAR_QW4_TKIND_RAW_FP16,
    SCAR_QW4_TKIND_RAW_FP32,
    SCAR_QW4_TKIND_RAW_I64,
    SCAR_QW4_TKIND_SC2D_BLOB,
    SCAR_SCI2D_CODEC_INT4_BLK64,
    SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ,
    SCAR_SCI2D_SUBFLAG_FP16_SCALES,
    SCAR_SCI2D_SUBFLAG_FWHT_WIDE,
    Qw4StreamWriterCtx,
    ScarCodecLib,
    backup_files_to_drive,
    classify_qwen4_tensor,
    free_disk_gib,
    purge_hf_hub_cache,
    purge_hf_xet_cache,
    scar_sci2d_fwht_wide_width,
    verify_drive_mount,
)
from twisted_e8_gpu import (
    align_moe_gate_topk_tsallis15_gpu,
    apply_block_fwht_to_hessian,
    block8_cholesky_ldlq_factors_batched,
    build_sc2d_rademacher_signs_gpu,
    build_twisted_q_matrices,
    c1_swiglu_packed_2e_gpu,
    f32_to_f16_finite_bytes,
    fwht_lastdim,
    grouped_xtx_accum_gpu,
    load_e8_lut_gpu,
    moe_route_topk_tsallis15_gpu,
    precompute_twisted_dictionaries,
    quantize_twisted_e8_ldlq_batched_gpu,
    swiglu_pow2_smooth_gpu,
    tsallis15_topk_sparse_gpu,
    verify_gpu_math_against_c11,
    weighted_bilateral_ruiz_gpu,
)

# =============================================================================
# 1. Hardware Detection, Config Helpers & Cached Symmetric Triu Packing
# =============================================================================

_TRIU_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}
_HAS_GROUPED_MM: bool = hasattr(torch, "_grouped_mm")


def _default_pack_workers() -> int:
    ncpu = os.cpu_count() or 4
    return max(2, min(4, ncpu // 2))


def _get_triu_indices(n: int, device: torch.device) -> torch.Tensor:
    key = (n, str(device))
    if key not in _TRIU_CACHE:
        _TRIU_CACHE[key] = torch.triu_indices(n, n, device=device)
    return _TRIU_CACHE[key]


@torch.no_grad()
def pack_sym_triu(M: torch.Tensor) -> torch.Tensor:
    """Pack symmetric [..., n, n] tensor into upper triangle [..., n*(n+1)//2] (0.0-ULP exact, -50% RAM)."""
    n = M.shape[-1]
    iu = _get_triu_indices(n, M.device)
    return M[..., iu[0], iu[1]].contiguous()


@torch.no_grad()
def unpack_sym_triu(packed: torch.Tensor, n: int) -> torch.Tensor:
    """Unpack symmetric [..., n*(n+1)//2] tensor back to full [..., n, n]."""
    out = torch.zeros((*packed.shape[:-1], n, n), dtype=packed.dtype, device=packed.device)
    iu = _get_triu_indices(n, packed.device)
    out[..., iu[0], iu[1]] = packed
    out[..., iu[1], iu[0]] = packed
    return out


def detect_hardware_gb() -> Tuple[str, float, float, float]:
    """Return (gpu_name, vram_gib, ram_gib, free_disk_gib)."""
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gib = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    try:
        ram_gib = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)
    except (ValueError, AttributeError, OSError):
        ram_gib = 16.0
    return gpu_name, vram_gib, ram_gib, free_disk_gib()


def resolve_execution_mode(req_mode: str, vram_gib: float, ram_gib: float) -> str:
    if req_mode in ("full", "streaming"):
        return req_mode
    if vram_gib >= 74.0 and ram_gib >= 140.0:
        return "full"
    return "streaming"


def resolve_expert_batch(req_batch: int, vram_gib: float) -> int:
    if req_batch > 0:
        return req_batch
    if vram_gib >= 70.0:
        return 64
    if vram_gib >= 36.0:
        return 32
    return 16


def resolve_local_snapshot_dir(model_id: str) -> str:
    """
    Resolve an already-cached HuggingFace snapshot dir WITHOUT triggering `IncompleteSnapshotError`
    on `huggingface_hub >= 1.x` (since `AutoModelForCausalLM.from_pretrained` skips unused visual/MTP/README files!).
    """
    if os.path.isdir(model_id):
        return os.path.abspath(model_id)
    from huggingface_hub import hf_hub_download
    for fname in ("model.safetensors.index.json", "model.safetensors", "config.json"):
        try:
            p = hf_hub_download(model_id, filename=fname, local_files_only=True)
            return os.path.dirname(os.path.abspath(p))
        except Exception:
            continue
    raise FileNotFoundError(f"Unable to locate cached safetensors snapshot for '{model_id}'")


def download_text_snapshot_dir(model_id: str) -> str:
    """
    Download/resolve snapshot for streaming mode strictly for text-backbone shards:
      - Sets `HF_XET_CHUNK_CACHE_SIZE_BYTES=0` BEFORE importing `huggingface_hub` so Xet never doubles disk!
      - Downloads `model.safetensors.index.json` first and builds an exact `allow_patterns` list
        excluding pure `visual.*` and `mtp.*` shards (crucial on 167 GiB A100-40GB disks!).
    """
    if os.path.isdir(model_id):
        return os.path.abspath(model_id)
    os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
    from huggingface_hub import hf_hub_download, snapshot_download

    allow_patterns: Optional[List[str]] = None
    try:
        idx_p = hf_hub_download(model_id, filename="model.safetensors.index.json")
        with open(idx_p, "r", encoding="utf-8") as f:
            wmap: Dict[str, str] = json.load(f).get("weight_map", {})
        if wmap:
            text_shards = sorted({
                shard for key, shard in wmap.items()
                if not (key.startswith("visual.") or key.startswith("model.visual.") or key.startswith("mtp."))
            })
            all_shards = set(wmap.values())
            skipped = len(all_shards) - len(text_shards)
            if text_shards:
                allow_patterns = ["*.json", "*.py", "*.txt", "*.tiktoken", "*.model"] + text_shards
                if skipped > 0:
                    print(f"[Stage 1/streaming] Skipping {skipped}/{len(all_shards)} non-text (visual/MTP) safetensors shard(s)!")
    except Exception:
        allow_patterns = None

    if allow_patterns is not None:
        snap = snapshot_download(model_id, allow_patterns=allow_patterns)
    else:
        snap = snapshot_download(model_id, ignore_patterns=["*.md", "tokenizer-compat/*", "*visual*", "*mtp*"])
    purge_hf_xet_cache(tag="Stage 1/streaming")
    return snap


def _submod(obj: Any, name: str) -> Any:
    """Safe submodule lookup (handles HF layers where optional attributes like `layer.ple` are None!)."""
    return getattr(obj, name, None)


def _extract_qwen4_dims(cfg: Any) -> Dict[str, Any]:
    """
    Single-source Qwen4 text_config unwrapper & dimension extractor.
    Note: official HF `Qwen4ExpTextConfig.ple_layer_ids` is 1-indexed (`[2]` -> 0-indexed layer 1!).
    """
    text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else getattr(cfg, "text_config", cfg)
    num_layers = int(getattr(text_cfg, "num_hidden_layers", 40))
    layer_types = list(getattr(text_cfg, "layer_types", []))
    ple_ids_raw = getattr(text_cfg, "ple_layer_ids", None)
    if ple_ids_raw:
        ple_layers = sorted(int(x) - 1 for x in ple_ids_raw if 1 <= int(x) <= num_layers)
    else:
        ple_0 = getattr(text_cfg, "ple_layer_indices", None) or getattr(text_cfg, "engram_layer_ids", None)
        ple_layers = sorted(int(x) for x in ple_0 if 0 <= int(x) < num_layers) if ple_0 else [1]
    return {
        "text_cfg": text_cfg,
        "num_layers": num_layers,
        "d_model": int(getattr(text_cfg, "hidden_size", 2048)),
        "vocab_size": int(getattr(text_cfg, "vocab_size", 248320)),
        "num_experts": int(getattr(text_cfg, "num_experts", getattr(text_cfg, "num_local_experts", 256))),
        "moe_top_k": int(getattr(text_cfg, "num_experts_per_tok", 8)),
        "moe_inter": int(getattr(text_cfg, "moe_intermediate_size", 512)),
        "tie_word_embeddings": bool(getattr(text_cfg, "tie_word_embeddings", False)),
        "layer_types": layer_types,
        "ple_layers": ple_layers,
    }


def _check_not_fp8_tensor(name: str, t: torch.Tensor) -> None:
    """Fail-closed on FP8 weights (1:1 match to scar_qw4_convert.c:qw4_cache_resolve)."""
    if "float8" in str(t.dtype).lower():
        raise ValueError(f"Unsupported FP8 weight dtype ({t.dtype}) on tensor '{name}' (fail-closed)")


# =============================================================================
# 2. Benchmark-Disjoint Multi-Domain Calibration Corpus Builder
#    (Interleaved seed docs + WikiText-103, with 100% disjoint held-out tail!)
# =============================================================================

_CALIB_SEED_DOCUMENTS: Tuple[str, ...] = (
    """/* Lock-free MPMC bounded queue and IEEE-754 compensated summation */
#include <stdint.h>
#include <stddef.h>
#include <math.h>

typedef struct { double hi; double lo; } CompensatedSum;

static inline CompensatedSum two_sum(double a, double b) {
    double s = a + b;
    double bb = s - a;
    double e = (a - (s - bb)) + (b - bb);
    return (CompensatedSum){ s, e };
}

double neumaier_dot(const float* x, const float* y, size_t n) {
    double sum = 0.0, comp = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double p = (double)x[i] * (double)y[i];
        double t = sum + p;
        if (fabs(sum) >= fabs(p)) comp += (sum - t) + p;
        else                      comp += (p - t) + sum;
        sum = t;
    }
    return sum + comp;
}
""",
    """def dijkstra_shortest_paths(adj: dict[int, list[tuple[int, float]]], src: int) -> dict[int, float]:
    import heapq
    dist = {src: 0.0}
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue
        for v, w in adj.get(u, ()):
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist

def longest_increasing_subsequence(nums: list[int]) -> int:
    import bisect
    tails: list[int] = []
    for x in nums:
        idx = bisect.bisect_left(tails, x)
        if idx == len(tails):
            tails.append(x)
        else:
            tails[idx] = x
    return len(tails)
""",
    """Theorem (Block Cholesky Schur Complement): Let H in R^{n x n} be symmetric positive definite
partitioned into k x k diagonal blocks. Factoring H = L D L^T with unit block-lower-triangular L
and symmetric positive-definite block-diagonal D = blkdiag(D_0, ..., D_{m-1}) yields the exact
quadratic decomposition e H e^T = sum_b (e_b + sum_{j>b} e_j L_{j,b}) D_b (e_b + sum_{j>b} e_j L_{j,b})^T.
Consequently, sequential right-to-left lattice quantization with feedback target
tilde_w_b = w_b + sum_{j>b} (w_j - hat_w_j) L_{j,b} minimizes the exact global Hessian metric.

Corollary (Bregman Fenchel-Young Convexity): For any strictly convex regularizer Omega on the simplex,
the Fenchel-Young loss L_Omega(z, p*) = Omega*(z) + Omega(p*) - <z, p*> is non-negative, convex in z,
vanishes if and only if p* = nabla Omega*(z), and satisfies nabla_z L_Omega(z, p*) = nabla Omega*(z) - p*.
""",
    """Arquitetura de Sistemas Distribuídos e Memória Hierárquica:
Em processadores modernos de memória unificada, a largura de banda efetiva depende diretamente da
localidade espacial e temporal das estruturas de dados. Estruturas alinhadas a linhas de cache de
64 bytes e páginas virtuais de 16 KiB minimizam falhas de TLB e amplificação de leitura em SSD NVMe.
Quando tabelas de consulta compactas de 2 KiB permanecem residentes na memória compartilhada do núcleo
gráfico, cada bloco de 64 elementos é decodificado em registradores sem pressões adicionais de DRAM.

Exemplo de registro estruturado de telemetria industrial:
{"sensor_id": "TURB-04", "pressao_kpa": 1014.2, "temperatura_c": 68.5, "status": "nominal", "alertas": []}
{"sensor_id": "BOMBA-11", "pressao_kpa": 842.7, "temperatura_c": 74.1, "status": "calibracao", "alertas": ["vibracao_leve"]}
""",
    """Atmospheric dynamics across mid-latitude ocean basins are governed by the balance between
pressure-gradient forces, Coriolis acceleration, and baroclinic instability. Satellite altimetry
paired with autonomous profiling floats reveals how mesoscale eddies transport heat and salinity
across subtropical gyres on timescales ranging from weeks to several years.

Step-by-step analytical verification:
1. Identify the conserved invariants of the coupled differential system before discretizing time.
2. Check boundary conditions at extreme regimes (very small amplitudes, steep shock gradients, and long horizons).
3. Validate numerical convergence by halving the step size and confirming quadratic error reduction.
""",
    """SELECT department, COUNT(*) AS active_projects, ROUND(AVG(budget_usd), 2) AS mean_budget
FROM engineering_projects
WHERE status = 'active' AND started_at >= DATE '2024-01-01'
GROUP BY department
HAVING COUNT(*) >= 3
ORDER BY mean_budget DESC;

pub fn binary_gcd(mut u: u64, mut v: u64) -> u64 {
    if u == 0 { return v; }
    if v == 0 { return u; }
    let shift = (u | v).trailing_zeros();
    u >>= u.trailing_zeros();
    loop {
        v >>= v.trailing_zeros();
        if u > v { core::mem::swap(&mut u, &mut v); }
        v -= u;
        if v == 0 { return u << shift; }
    }
}
""",
)


def build_calibration_batches(
    tokenizer: Any,
    total_tokens: int,
    seq_len: int,
    batch_size: int,
    hf_dataset: str = "auto",
) -> List[torch.Tensor]:
    """
    Build deterministic [batch_size, seq_len] multi-domain calibration batches totaling ~total_tokens:
      - Interleaves multi-domain prose (WikiText-103), math reasoning (GSM8K), code instructions
        (Python/C/Rust/SQL/JSON), and PT/EN `<|im_start|>` chat across the first 80% of batches,
        and reserves the final 20% strictly for distinct unseen WikiText-103 documents (when online)
        so Stage-2A's held-out gate stays 100% disjoint!
    """
    stride = batch_size * seq_len
    need_tokens = max(total_tokens, stride)

    seed_tokens: List[int] = []
    seed_cap = min(max(stride, int(need_tokens * 0.15)), 32768)
    idx = 0
    while len(seed_tokens) < seed_cap:
        doc = _CALIB_SEED_DOCUMENTS[idx % len(_CALIB_SEED_DOCUMENTS)]
        chat_doc = (
            f"<|im_start|>user\nAnalyze and explain excerpt #{idx + 1}:\n{doc}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>Reviewing structure, invariants, and edge cases for excerpt #{idx + 1}.</think>\n"
            f"{doc}<|im_end|>\n"
        )
        ids = tokenizer.encode(chat_doc, add_special_tokens=False)
        if ids:
            seed_tokens.extend(ids)
        idx += 1

    wiki_tokens: List[int] = []
    extra_streams: List[List[int]] = []
    if hf_dataset != "offline":
        try:
            from datasets import load_dataset
            for ds_name, ds_cfg, split, col in (
                ("Salesforce/wikitext", "wikitext-103-raw-v1", "train", "text"),
                ("wikitext", "wikitext-103-raw-v1", "train", "text"),
            ):
                if len(wiki_tokens) >= need_tokens:
                    break
                try:
                    ds = load_dataset(ds_name, ds_cfg, split=split, streaming=True)
                    buf: List[str] = []
                    for row in ds:
                        t = row.get(col, "")
                        if len(t) >= 80:
                            buf.append(t)
                            if len(buf) >= 16:
                                ids = tokenizer.encode("\n\n".join(buf), add_special_tokens=False)
                                if ids:
                                    wiki_tokens.extend(ids)
                                buf.clear()
                                if len(wiki_tokens) >= need_tokens:
                                    break
                    if buf and len(wiki_tokens) < need_tokens:
                        ids = tokenizer.encode("\n\n".join(buf), add_special_tokens=False)
                        if ids:
                            wiki_tokens.extend(ids)
                    print(f"[Calib] Streamed {len(wiki_tokens):,} WikiText tokens using {ds_name}/{ds_cfg}")
                    break
                except Exception as exc:
                    print(f"[Calib] Optional dataset {ds_name} skipped ({exc}); trying fallback...")

            # Stream open ungated Math (GSM8K) + Code instructions so Hessians cover non-WikiText subspaces!
            mc_quota = int(need_tokens * 0.15)
            for label, ds_name, ds_cfg, split, fmt_fn in (
                (
                    "GSM8K-math", "openai/gsm8k", "main", "train",
                    lambda r: (
                        f"<|im_start|>user\n{r.get('question', '')}<|im_end|>\n"
                        f"<|im_start|>assistant\n<think>Solving step by step.</think>\n{r.get('answer', '')}<|im_end|>\n"
                    ),
                ),
                (
                    "Python-code", "iamtarun/python_code_instructions_18k_alpaca", None, "train",
                    lambda r: (
                        f"<|im_start|>user\n{r.get('instruction', '')}\n{r.get('input', '')}<|im_end|>\n"
                        f"<|im_start|>assistant\n<think>Writing clean code.</think>\n{r.get('output', '')}<|im_end|>\n"
                    ),
                ),
            ):
                ds_toks: List[int] = []
                try:
                    ds = (
                        load_dataset(ds_name, ds_cfg, split=split, streaming=True)
                        if ds_cfg is not None else load_dataset(ds_name, split=split, streaming=True)
                    )
                    buf = []
                    for row in ds:
                        txt = fmt_fn(row)
                        if len(txt) >= 60:
                            buf.append(txt)
                            if len(buf) >= 16:
                                ids = tokenizer.encode("".join(buf), add_special_tokens=False)
                                if ids:
                                    ds_toks.extend(ids)
                                buf.clear()
                                if len(ds_toks) >= mc_quota:
                                    break
                    if buf and len(ds_toks) < mc_quota:
                        ids = tokenizer.encode("".join(buf), add_special_tokens=False)
                        if ids:
                            ds_toks.extend(ids)
                    if ds_toks:
                        extra_streams.append(ds_toks)
                    print(f"[Calib] Streamed {len(ds_toks):,} {label} tokens using {ds_name}")
                except Exception as exc:
                    print(f"[Calib] Optional {label} dataset {ds_name} skipped ({exc}); continuing.")
        except ImportError:
            print("[Calib] `datasets` unavailable; using built-in deterministic multi-domain corpus.")

    # Round-robin interleave seed (C/Rust/SQL/PT/JSON) + Math (GSM8K) + Code in 256-tok slices so every batch is balanced!
    all_dom_streams = [s for s in ([seed_tokens] + extra_streams) if s]
    domain_tokens: List[int] = []
    stream_pos = [0] * len(all_dom_streams)
    while any(stream_pos[i] < len(all_dom_streams[i]) for i in range(len(all_dom_streams))):
        for i, st in enumerate(all_dom_streams):
            p = stream_pos[i]
            if p < len(st):
                domain_tokens.extend(st[p:p + 256])
                stream_pos[i] = p + 256
    token_pool: List[int] = []
    train_target = int(need_tokens * 0.8)
    n_tr_batches = train_target // stride
    train_pool_cap = (n_tr_batches * stride) if n_tr_batches > 0 else train_target
    chunk_d = (
        min(int(stride * 0.45), max(256, len(domain_tokens) // max(1, n_tr_batches)))
        if (domain_tokens and n_tr_batches > 0) else 0
    )
    chunk_w = max(1, stride - chunk_d)
    est_dom_used = min(len(domain_tokens), max(1, n_tr_batches) * chunk_d) if chunk_d > 0 else 0
    need_wiki_for_disjoint_tail = max(stride, need_tokens - est_dom_used)

    if len(wiki_tokens) >= need_wiki_for_disjoint_tail:
        d_pos = 0
        w_pos = 0
        while len(token_pool) < train_pool_cap:
            rem_tr = train_pool_cap - len(token_pool)
            if chunk_d > 0 and d_pos < len(domain_tokens):
                take_d = min(chunk_d, rem_tr, len(domain_tokens) - d_pos)
                token_pool.extend(domain_tokens[d_pos:d_pos + take_d])
                d_pos += take_d
                rem_tr -= take_d
            if rem_tr > 0 and w_pos < len(wiki_tokens):
                take_w = min(chunk_w, rem_tr, len(wiki_tokens) - w_pos)
                token_pool.extend(wiki_tokens[w_pos:w_pos + take_w])
                w_pos += take_w
            elif rem_tr > 0:
                break
        # Strictly unseen disjoint WikiText-103 tail starting on an exact batch boundary!
        rem = need_tokens - len(token_pool)
        if rem > 0 and w_pos < len(wiki_tokens):
            token_pool.extend(wiki_tokens[w_pos:w_pos + rem])
    else:
        token_pool.extend(wiki_tokens)
        token_pool.extend(domain_tokens)

    v_idx = 0
    while len(token_pool) < need_tokens:
        d0 = _CALIB_SEED_DOCUMENTS[v_idx % len(_CALIB_SEED_DOCUMENTS)]
        d1 = _CALIB_SEED_DOCUMENTS[(v_idx * 5 + 3) % len(_CALIB_SEED_DOCUMENTS)]
        ids = tokenizer.encode(f"\n### Section {v_idx + 1} (stride={(v_idx * 37) % 997})\n{d0}\n---\n{d1}\n", add_special_tokens=False)
        if ids:
            token_pool.extend(ids)
        v_idx += 1

    n_steps = max(1, min(len(token_pool) // stride, (need_tokens + stride - 1) // stride))
    return [
        torch.tensor(token_pool[s * stride:(s + 1) * stride], dtype=torch.long).reshape(batch_size, seq_len)
        for s in range(n_steps)
    ]


# =============================================================================
# 3. Shared Safetensors Reader, Dynamic Surgical Device Map & Core Helpers
# =============================================================================

class _SafetensorsReader:
    """Lightweight 4-slot shard cache over HF safetensors files with fail-closed FP8 guard."""

    def __init__(self, snap_dir: str):
        self.snap_dir = snap_dir
        idx_path = os.path.join(snap_dir, "model.safetensors.index.json")
        if os.path.isfile(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                self.weight_map: Dict[str, str] = json.load(f)["weight_map"]
        else:
            single = os.path.join(snap_dir, "model.safetensors")
            from safetensors import safe_open
            with safe_open(single, framework="pt", device="cpu") as sf:
                self.weight_map = {k: "model.safetensors" for k in sf.keys()}
        self._handles: Dict[str, Any] = {}

    def get_tensor(self, name: str) -> torch.Tensor:
        from safetensors import safe_open
        shard = self.weight_map[name]
        if shard not in self._handles:
            if len(self._handles) >= 4:
                oldest = next(iter(self._handles))
                del self._handles[oldest]
            self._handles[shard] = safe_open(os.path.join(self.snap_dir, shard), framework="pt", device="cpu")
        t = self._handles[shard].get_tensor(name)
        _check_not_fp8_tensor(name, t)
        return t

    def clear_handles(self) -> None:
        self._handles.clear()


def _move_tree(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=False)
    if isinstance(obj, tuple):
        return tuple(_move_tree(x, device) for x in obj)
    if isinstance(obj, list):
        return [_move_tree(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tree(v, device) for k, v in obj.items()}
    return obj


def build_surgical_device_map(dims: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build an exact surgical device_map pinning 38.15 GiB PLE embedding in host RAM and all
    other real submodules on GPU 0. Prefers introspecting a 0-byte meta skeleton of `text_cfg`
    (fallback handles HF `indexed_attention` / `full_attention` vs `linear_attention` accurately!).
    """
    try:
        from transformers import AutoModelForCausalLM
        with torch.device("meta"):
            skel = AutoModelForCausalLM.from_config(dims["text_cfg"], trust_remote_code=True)
        dm: Dict[str, Any] = {}
        for top_name, top_mod in skel.named_children():
            if top_mod is None:
                continue
            if top_name != "model":
                dm[top_name] = 0
                continue
            for m_name, m_mod in top_mod.named_children():
                if m_mod is None:
                    continue
                if m_name != "layers":
                    dm[f"model.{m_name}"] = 0
                    continue
                for l_idx, layer in enumerate(m_mod):
                    for l_name, l_mod in layer.named_children():
                        if l_mod is None:
                            continue
                        if l_name == "ple":
                            for p_name, p_mod in l_mod.named_children():
                                if p_mod is None:
                                    continue
                                dm[f"model.layers.{l_idx}.ple.{p_name}"] = "cpu" if p_name == "ple_embedding" else 0
                        else:
                            dm[f"model.layers.{l_idx}.{l_name}"] = 0
        del skel
        if dm:
            return dm
    except Exception as exc:
        print(f"[Stage 1] Meta skeleton device_map introspection skipped ({exc}); using config-derived map.")

    num_layers = dims["num_layers"]
    layer_types = dims["layer_types"]
    ple_set = set(dims["ple_layers"])
    dm = {"model.embed_tokens": 0}
    for l in range(num_layers):
        if l < len(layer_types):
            # Official Qwen4ExpTextConfig uses "linear_attention" vs "indexed_attention" (not "full_attention"!)
            attn_name = "linear_attn" if "linear" in str(layer_types[l]).lower() else "self_attn"
        else:
            attn_name = "self_attn" if (l % 4 == 3) else "linear_attn"
        dm[f"model.layers.{l}.{attn_name}"] = 0
        dm[f"model.layers.{l}.mlp"] = 0
        dm[f"model.layers.{l}.attn_hyper_connection"] = 0
        dm[f"model.layers.{l}.mlp_hyper_connection"] = 0
        if l in ple_set:
            dm[f"model.layers.{l}.ple.ple_embedding"] = "cpu"
            dm[f"model.layers.{l}.ple.key_proj"] = 0
            dm[f"model.layers.{l}.ple.value_proj"] = 0
            dm[f"model.layers.{l}.ple.norm_key"] = 0
            dm[f"model.layers.{l}.ple.norm_query"] = 0
            dm[f"model.layers.{l}.ple.norm_conv"] = 0
            dm[f"model.layers.{l}.ple.conv1d"] = 0
    dm["model.rotary_emb"] = 0
    dm["model.hyper_connection_mixer"] = 0
    dm["lm_head"] = 0
    return dm


def install_ple_cpu_bridge(ple_mod: Any, gpu_dev: torch.device) -> None:
    """
    Pin `ple.ple_embedding` strictly in host RAM and bridge GPU<->CPU tensors cleanly:
      - CRITICAL: snapshots any `accelerate` `AlignDevicesHook.weights_map` references BEFORE
        stripping hooks (`remove_hook_from_module(..., recurse=True)`), and restores any still-`meta`
        tensor directly from `weights_map` onto `"cpu"` (handles `accelerate` builds where
        `original_devices[name] == meta` causes `detach_hook` to leave tensors on `meta`!).
      - Verifies zero `meta` parameters/buffers remain and keeps all `ple_embedding` tensors on CPU.
    """
    ple_emb = _submod(ple_mod, "ple_embedding")
    if ple_emb is None:
        return

    saved_wmaps: List[Tuple[torch.nn.Module, Any]] = []
    for sub in ple_emb.modules():
        hk = getattr(sub, "_hf_hook", None)
        if hk is not None and getattr(hk, "weights_map", None) is not None:
            saved_wmaps.append((sub, hk.weights_map))

    try:
        from accelerate.hooks import remove_hook_from_module
        remove_hook_from_module(ple_emb, recurse=True)
    except Exception:
        pass

    # Recover any offloaded weights that accelerate's detach_hook left on `meta`
    for sub, wmap in saved_wmaps:
        for pname, p in list(sub._parameters.items()):
            if p is not None and p.device.type == "meta" and pname in wmap:
                val = wmap[pname]
                sub._parameters[pname] = torch.nn.Parameter(val.to("cpu"), requires_grad=False)
        for bname, b in list(sub._buffers.items()):
            if b is not None and b.device.type == "meta" and bname in wmap:
                sub._buffers[bname] = wmap[bname].to("cpu")

    for pname, p in ple_emb.named_parameters():
        if p.device.type == "meta":
            raise RuntimeError(
                f"PLE parameter 'ple_embedding.{pname}' is still on 'meta' after removing accelerate hooks!"
            )
        if p.device.type != "cpu":
            p.data = p.data.to("cpu")
    for bname, b in ple_emb.named_buffers():
        if b.device.type == "meta":
            raise RuntimeError(
                f"PLE buffer 'ple_embedding.{bname}' is still on 'meta' after removing accelerate hooks!"
            )
        if b.device.type != "cpu":
            b.data = b.data.to("cpu")

    orig_forward = ple_emb.forward

    def bridged_forward(*args: Any, **kwargs: Any) -> Any:
        cpu = torch.device("cpu")
        out = orig_forward(*_move_tree(args, cpu), **_move_tree(kwargs, cpu))
        return _move_tree(out, gpu_dev)

    ple_emb.forward = bridged_forward


def _extract_expert_gate_up_weight(experts_mod: Any, E: int, D: int) -> torch.Tensor:
    """Zero-copy view of fused 3D gate_up_proj [E, 2*inter, D] (NO .contiguous() +20 GiB OOM bomb!)."""
    w = _submod(experts_mod, "gate_up_proj")
    if isinstance(w, (torch.nn.Parameter, torch.Tensor)):
        if w.ndim == 3 and w.shape[0] == E:
            return w if w.shape[2] == D else w.transpose(1, 2)
    if hasattr(experts_mod, "__len__") and len(experts_mod) == E:
        return torch.stack([experts_mod[e].gate_up_proj.weight for e in range(E)], dim=0)
    raise RuntimeError("Unable to resolve mlp.experts.gate_up_proj weight layout")


def _tensor_to_raw_bytes(t: torch.Tensor, kind: int) -> Tuple[Any, int, int]:
    """Memory-lean Law-1 finite serialization into raw LE bytes/bytearray (portable int16)."""
    if kind == SCAR_QW4_TKIND_RAW_I64:
        t64 = t.detach().cpu().to(torch.int64).contiguous()
        return t64.numpy().astype("<i8").tobytes(), int(t64.numel()), 1

    if t.ndim == 1:
        rows, cols = int(t.shape[0]), 1
    elif t.ndim == 2:
        rows, cols = int(t.shape[0]), int(t.shape[1])
    elif t.ndim == 3 and kind == SCAR_QW4_TKIND_RAW_FP16:
        rows, cols = int(t.shape[0]), int(t.shape[1] * t.shape[2])
    else:
        raise ValueError(f"Unexpected ndim={t.ndim} for kind={kind}")

    if kind == SCAR_QW4_TKIND_RAW_FP32:
        tf = t.detach().cpu().to(torch.float32).contiguous()
        torch.nan_to_num_(tf, nan=0.0, posinf=SCAR_FLT_MAX_F32, neginf=-SCAR_FLT_MAX_F32)
        return tf.numpy().astype("<f4").tobytes(), rows, cols

    if kind == SCAR_QW4_TKIND_RAW_FP16:
        t_cpu = t.detach().cpu().reshape(rows, cols)
        if rows <= 32768:
            return f32_to_f16_finite_bytes(t_cpu), rows, cols
        buf = bytearray(rows * cols * 2)
        mv = memoryview(buf)
        chunk = 32768
        for r0 in range(0, rows, chunk):
            r1 = min(rows, r0 + chunk)
            mv[r0 * cols * 2:r1 * cols * 2] = f32_to_f16_finite_bytes(t_cpu[r0:r1])
        mv.release()
        return buf, rows, cols

    raise ValueError(f"Unsupported raw kind={kind}")


def _index_safetensors_weights(
    reader: _SafetensorsReader,
    num_layers: int,
    num_experts: int,
    tie_word_embeddings: bool = False,
) -> Dict[str, Any]:
    """Fail-closed safetensors classifier (1:1 parity with scar_qw4_convert.c)."""
    root_items: List[Tuple[str, str, int]] = []
    layer_non_moe: Dict[int, List[Tuple[str, str, int]]] = defaultdict(list)
    layer_moe: Dict[int, Dict[str, Any]] = defaultdict(lambda: {"2d_gu": {}, "2d_dn": {}, "shared": {}})
    has_qsa = False
    has_ple_shards = False
    embed_name: Optional[str] = None
    has_lm_head = False

    def _put_unique(d: Dict[Any, str], key: Any, val: str, ctx: str) -> None:
        if key in d:
            raise ValueError(f"Duplicate MoE weight in {ctx}: '{val}' conflicts with '{d[key]}' (fail-closed)")
        d[key] = val

    for name in sorted(reader.weight_map.keys()):
        act, l_idx, sub_id, aux_idx = classify_qwen4_tensor(name, num_layers)
        if act == "DROP":
            continue
        if act == "UNKNOWN":
            raise ValueError(f"Unclassified safetensors weight (fail-closed): '{name}'")
        if act == "PLE_SHARD":
            has_ple_shards = True
            continue
        if sub_id in (SCAR_QW4_SUB_QSA_Q_PROJ, SCAR_QW4_SUB_QSA_O_PROJ):
            has_qsa = True
        if l_idx == SCAR_QW4_ROOT_LAYER:
            if sub_id == SCAR_QW4_SUB_EMBED_TOKENS:
                embed_name = name
            elif sub_id == SCAR_QW4_SUB_LM_HEAD:
                has_lm_head = True
            root_items.append((name, act, sub_id))
        elif act == "MOE_3D_GATE_UP":
            _put_unique(layer_moe[l_idx], "3d_gu", name, f"layer {l_idx}")
        elif act == "MOE_3D_DOWN":
            _put_unique(layer_moe[l_idx], "3d_dn", name, f"layer {l_idx}")
        elif act == "MOE_2D_GATE_UP":
            _put_unique(layer_moe[l_idx]["2d_gu"], aux_idx, name, f"layer {l_idx} 2d_gu")
        elif act == "MOE_2D_DOWN":
            _put_unique(layer_moe[l_idx]["2d_dn"], aux_idx, name, f"layer {l_idx} 2d_dn")
        elif act == "MOE_SHARED_GATE":
            _put_unique(layer_moe[l_idx]["shared"], SCAR_MOE_PROJ_SHARED_GATE, name, f"layer {l_idx} shared")
        elif act == "MOE_SHARED_UP":
            _put_unique(layer_moe[l_idx]["shared"], SCAR_MOE_PROJ_SHARED_UP, name, f"layer {l_idx} shared")
        elif act == "MOE_SHARED_DOWN":
            _put_unique(layer_moe[l_idx]["shared"], SCAR_MOE_PROJ_SHARED_DOWN, name, f"layer {l_idx} shared")
        else:
            layer_non_moe[l_idx].append((name, act, sub_id))

    if not has_lm_head and tie_word_embeddings and embed_name is not None:
        root_items.append((embed_name, "SC2D", SCAR_QW4_SUB_LM_HEAD))

    expected_eids = set(range(num_experts))
    for l_idx, mref in layer_moe.items():
        sh = mref["shared"]
        if len(sh) not in (0, 3):
            raise ValueError(f"Layer {l_idx}: partial shared_expert weights ({sorted(sh.keys())}) — fail-closed!")
        has_3d = ("3d_gu" in mref) or ("3d_dn" in mref)
        has_2d = (len(mref["2d_gu"]) > 0) or (len(mref["2d_dn"]) > 0)
        if has_3d and num_experts == 0:
            raise ValueError(f"Layer {l_idx}: 3D MoE experts present with num_experts=0 — fail-closed!")
        if has_3d and has_2d:
            raise ValueError(f"Layer {l_idx}: mixed 3D and 2D MoE experts in the same layer — fail-closed!")
        if has_3d and not ("3d_gu" in mref and "3d_dn" in mref):
            raise ValueError(f"Layer {l_idx}: incomplete 3D MoE experts pair — fail-closed!")
        if has_2d and (set(mref["2d_gu"].keys()) != expected_eids or set(mref["2d_dn"].keys()) != expected_eids):
            raise ValueError(
                f"Layer {l_idx}: 2D MoE expert IDs must form exact bijection 0..{num_experts - 1} — fail-closed!"
            )
        if len(sh) == 3 and not (has_3d or has_2d):
            raise ValueError(f"Layer {l_idx}: shared_expert present without routed experts — fail-closed!")

    qw4_flags = (SCAR_QW4_FLAG_HAS_SCACHE_10 if has_qsa else 0) | (SCAR_QW4_FLAG_HAS_ENGRAM_EXT if has_ple_shards else 0)
    return {
        "root_items": root_items,
        "layer_non_moe": layer_non_moe,
        "layer_moe": layer_moe,
        "qw4_flags": qw4_flags,
    }


def _write_root_tensors(
    reader: _SafetensorsReader,
    widx: Dict[str, Any],
    writers: Dict[str, Qw4StreamWriterCtx],
) -> None:
    """Single-source root tensor writer (embed_tokens & lm_head promoted to RAW_FP16)."""
    for name, act, sub_id in widx["root_items"]:
        t = reader.get_tensor(name)
        kind = SCAR_QW4_TKIND_RAW_FP32 if act == "RAW_F32" else SCAR_QW4_TKIND_RAW_FP16
        raw_b, r, c = _tensor_to_raw_bytes(t, kind)
        for w in writers.values():
            w.append(SCAR_QW4_ROOT_LAYER, sub_id, kind, r, c, raw_b)
        del t, raw_b


@torch.no_grad()
def _collect_distill_top128_chunk(
    h_flat: torch.Tensor,
    lm_head: Any,
    vocab_size: int,
    take_n: int,
    pre_norm_flat: Optional[torch.Tensor],
    distill_ids: List[torch.Tensor],
    distill_probs: List[torch.Tensor],
    distill_h_pre: List[torch.Tensor],
    norm_mod: Any = None,
) -> int:
    """
    Single-source zero-spike sparse Top-128 Tsallis-1.5 teacher logit collector.
    Micro-chunks `lm_head` in slices of 128 positions so transient `[128, V]` logits VRAM
    stays < 130 MiB even on 1-batch short runs (`take_n == 4096`)!
    """
    N_pos = int(h_flat.shape[0])
    take_d = min(take_n, N_pos)
    if take_d <= 0:
        return 0
    step_d = max(1, N_pos // take_d)
    sel_d = torch.arange(0, N_pos, step_d, device=h_flat.device)[:take_d]
    top_k = min(128, vocab_size)
    ids_parts: List[torch.Tensor] = []
    prob_parts: List[torch.Tensor] = []
    pre_parts: List[torch.Tensor] = []
    for s0 in range(0, int(sel_d.numel()), 128):
        sel_c = sel_d[s0:s0 + 128]
        h_sel = h_flat[sel_c]
        h_for_head = norm_mod(h_sel) if norm_mod is not None else h_sel
        z_sel = lm_head(h_for_head).to(torch.float32)
        top_p, top_i, _ = tsallis15_topk_sparse_gpu(z_sel, top_k=top_k, dim=-1)
        ids_parts.append(top_i.to(torch.int32).cpu())
        prob_parts.append(top_p.to(torch.float16).cpu())
        if pre_norm_flat is not None:
            pre_parts.append(pre_norm_flat[sel_c].to(torch.float16).cpu())
        elif norm_mod is not None:
            pre_parts.append(h_sel.to(torch.float16).cpu())
        del z_sel, h_sel, h_for_head
    distill_ids.append(torch.cat(ids_parts, dim=0) if len(ids_parts) > 1 else ids_parts[0])
    distill_probs.append(torch.cat(prob_parts, dim=0) if len(prob_parts) > 1 else prob_parts[0])
    if pre_parts:
        distill_h_pre.append(torch.cat(pre_parts, dim=0) if len(pre_parts) > 1 else pre_parts[0])
    return int(sel_d.numel())


def _save_distill_cache(
    cache_dir: str,
    dims: Dict[str, Any],
    anchors_x: List[torch.Tensor],
    anchors_y: List[torch.Tensor],
    anchors_tids: List[torch.Tensor],
    anchors_tw: List[torch.Tensor],
    has_teacher_gate: List[bool],
    distill_ids: List[torch.Tensor],
    distill_probs: List[torch.Tensor],
    distill_h_pre: List[torch.Tensor],
) -> None:
    """Single-source Stage-2A distillation cache writer."""
    os.makedirs(cache_dir, exist_ok=True)
    torch.save({
        "num_layers": dims["num_layers"], "d_model": dims["d_model"],
        "num_experts": dims["num_experts"], "moe_top_k": dims["moe_top_k"],
        "moe_inter": dims["moe_inter"],
        "x_mlp": anchors_x, "y_mlp": anchors_y,
        "topk_ids": anchors_tids, "topk_w": anchors_tw,
        "has_teacher_gate": has_teacher_gate,
    }, os.path.join(cache_dir, DISTILL_ANCHORS_FILE))
    if distill_ids:
        torch.save({
            "top128_ids": torch.cat(distill_ids, dim=0),
            "top128_probs": torch.cat(distill_probs, dim=0),
            "h_pre_norm": torch.cat(distill_h_pre, dim=0) if distill_h_pre else None,
        }, os.path.join(cache_dir, DISTILL_TOP128_FILE))


def _verify_qw4_outputs(codec: ScarCodecLib, out_paths: Dict[str, str], tag: str) -> None:
    """Single-source post-commit CRC32 verification loop."""
    for p in out_paths.values():
        info = codec.verify_qw4_file(p, verify_crc=True)
        print(f"[{tag}] VERIFIED CRC32 OK -> {p} ({info['total_bytes'] / (1024 ** 3):.2f} GiB)")


def _register_layer_calib_hooks(
    layer: Any,
    l: int,
    dense_diag_h: Dict[Tuple[int, int], torch.Tensor],
    dense_counts: Dict[Tuple[int, int], int],
    shared_diag_h: Dict[Tuple[int, int], torch.Tensor],
    shared_counts: Dict[Tuple[int, int], int],
) -> List[Any]:
    """
    Single-source GPU-resident diagonal Hessian hook registration:
      - In-place `xf.square_()` (no 32 MiB temp!) + deduplicates shared-input pairs
        (`in_proj_qkv`/`in_proj_z`, `key_proj`/`value_proj`, `shared.gate_proj`/`shared.up_proj`)!
    """
    def make_diag_hk(store: Dict[Tuple[int, int], torch.Tensor], cnt_store: Dict[Tuple[int, int], int], keys: Tuple[Tuple[int, int], ...]):
        def _hk(_m: Any, ins: Tuple[Any, ...]) -> None:
            x = ins[0]
            if not isinstance(x, torch.Tensor):
                return
            xf = x.detach().reshape(-1, x.shape[-1]).to(torch.float32)
            torch.nan_to_num_(xf, nan=0.0, posinf=0.0, neginf=0.0)
            xf.square_()
            ds = xf.sum(dim=0, dtype=torch.float64)
            n_tok = int(xf.shape[0])
            k0 = keys[0]
            if k0 not in store:
                store[k0] = ds
            else:
                store[k0].add_(ds)
            cnt_store[k0] += n_tok
            for k_alias in keys[1:]:
                store[k_alias] = store[k0]
                cnt_store[k_alias] = cnt_store[k0]
        return _hk

    hooks: List[Any] = []
    la = _submod(layer, "linear_attn")
    if la is not None:
        hooks.append(la.in_proj_qkv.register_forward_pre_hook(
            make_diag_hk(dense_diag_h, dense_counts, ((l, SCAR_QW4_SUB_DN_IN_QKV), (l, SCAR_QW4_SUB_DN_IN_Z)))
        ))
        hooks.append(la.out_proj.register_forward_pre_hook(
            make_diag_hk(dense_diag_h, dense_counts, ((l, SCAR_QW4_SUB_DN_OUT_PROJ),))
        ))
    sa = _submod(layer, "self_attn")
    if sa is not None:
        hooks.append(sa.q_proj.register_forward_pre_hook(
            make_diag_hk(dense_diag_h, dense_counts, ((l, SCAR_QW4_SUB_QSA_Q_PROJ),))
        ))
        hooks.append(sa.o_proj.register_forward_pre_hook(
            make_diag_hk(dense_diag_h, dense_counts, ((l, SCAR_QW4_SUB_QSA_O_PROJ),))
        ))
    pl = _submod(layer, "ple")
    if pl is not None:
        hooks.append(pl.key_proj.register_forward_pre_hook(
            make_diag_hk(dense_diag_h, dense_counts, ((l, SCAR_QW4_SUB_PLE_KEY_PROJ), (l, SCAR_QW4_SUB_PLE_VALUE_PROJ)))
        ))
    mlp = _submod(layer, "mlp")
    se = _submod(mlp, "shared_expert") if mlp is not None else None
    if se is not None:
        hooks.append(se.gate_proj.register_forward_pre_hook(
            make_diag_hk(shared_diag_h, shared_counts, ((l, SCAR_MOE_PROJ_SHARED_GATE), (l, SCAR_MOE_PROJ_SHARED_UP)))
        ))
        hooks.append(se.down_proj.register_forward_pre_hook(
            make_diag_hk(shared_diag_h, shared_counts, ((l, SCAR_MOE_PROJ_SHARED_DOWN),))
        ))
    return hooks


def _diag_sums_to_rms(
    diag_h: Dict[Tuple[int, int], torch.Tensor],
    counts: Dict[Tuple[int, int], int],
) -> Dict[Tuple[int, int], torch.Tensor]:
    """Single-source GPU->CPU RMS converter executed ONCE after calibration."""
    return {
        k: torch.sqrt((d / max(1, counts[k])).clamp_min(1e-24)).to(device="cpu", dtype=torch.float32).contiguous()
        for k, d in diag_h.items()
    }


@torch.no_grad()
def _normalize_layer_hessians(
    H_gu: torch.Tensor,
    H_gu_diag: torch.Tensor,
    H_dn: torch.Tensor,
    gu_cnt: float,
    exp_cnt: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized single-source Hessian normalization + dead-expert (cnt < 4) fallback."""
    dev = H_gu.device
    cnt_d = exp_cnt.to(dev)
    H_gu_n = H_gu / max(1.0, float(gu_cnt))
    denom = cnt_d.to(torch.float32).clamp_min(1.0)
    H_gd_n = H_gu_diag / denom.unsqueeze(-1)
    H_dn_n = H_dn / denom.view(-1, *([1] * (H_dn.ndim - 1)))

    active = cnt_d >= 4
    if bool(active.any().item()) and not bool(active.all().item()):
        dead = ~active
        H_dn_n[dead] = H_dn_n[active].mean(dim=0)
        H_gd_n[dead] = torch.diagonal(H_gu_n)
    return H_gu_n, H_gd_n, H_dn_n


@torch.no_grad()
def _compute_layer_corr_and_diag(H_gu_layer: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute unit-diagonal layer correlation matrix `corr` (16 MiB) ONCE per layer (saves 480 GB HBM!)."""
    layer_d = torch.diagonal(H_gu_layer).clamp_min(1.0e-30)
    inv_sqrt_l = torch.rsqrt(layer_d)
    corr = H_gu_layer * inv_sqrt_l.unsqueeze(0) * inv_sqrt_l.unsqueeze(1)
    torch.nan_to_num_(corr, nan=0.0, posinf=0.0, neginf=0.0)
    return corr, layer_d


@torch.no_grad()
def _accumulate_layer_mlp_hessians_gpu(
    x_raw: torch.Tensor,
    yf: torch.Tensor,
    gate_weight_raw: torch.Tensor,
    w_gu_all: torch.Tensor,
    moe_top_k: int,
    moe_inter: int,
    h_gu_gpu: torch.Tensor,
    h_gu_diag_gpu: torch.Tensor,
    h_dn_gpu: torch.Tensor,
    exp_cnt_gpu: torch.Tensor,
    pending_anchors_gpu: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    layer_id: int,
    anchor_cur_cnt: int,
    anchor_per_batch: int,
    anchor_cap: int,
    teacher_gate_tuple: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[int, int]:
    """
    Fast GPU Hessian & Deferred-Flush Anchor Accumulator:
      - Buffers sampled anchors on GPU (stacked & flushed ONCE per batch!).
      - Uses PyTorch native `torch._grouped_mm` for the 256-expert BF16 `x_sorted @ w_gu_all` GEMM
        (collapsing 655K serial tiny GEMMs -> 2,560 single full-occupancy kernels, with safe fallback!)
        + 1 single 2D-strided fused Triton `c1_swiglu_packed_2e_gpu` launch per layer-batch!
    Returns (N_tok, added_anchors).
    """
    global _HAS_GROUPED_MM
    N_tok = int(x_raw.shape[0])
    E = int(gate_weight_raw.shape[0])
    xf = x_raw.to(torch.float32)
    torch.nan_to_num_(xf, nan=0.0, posinf=0.0, neginf=0.0)
    h_gu_gpu.addmm_(xf.T, xf)

    if teacher_gate_tuple is not None and teacher_gate_tuple[0].shape[0] == N_tok:
        topk_idx = teacher_gate_tuple[0].long()
        topk_w_cur = teacher_gate_tuple[1].to(torch.float32)
    else:
        z_route = xf @ gate_weight_raw.detach().to(torch.float32).T
        topk_w_cur, topk_idx = moe_route_topk_tsallis15_gpu(z_route, moe_top_k)

    added_anc = 0
    if anchor_cur_cnt < anchor_cap and anchor_per_batch > 0:
        take_n = min(anchor_cap - anchor_cur_cnt, anchor_per_batch, N_tok)
        stride_a = max(1, N_tok // take_n)
        sel = torch.arange(0, N_tok, stride_a, device=xf.device)[:take_n]
        yf_sel = yf[sel].to(torch.float32)
        torch.nan_to_num_(yf_sel, nan=0.0, posinf=0.0, neginf=0.0)
        pending_anchors_gpu.append((
            layer_id,
            xf[sel].to(torch.float16),
            yf_sel.to(torch.float16),
            topk_idx[sel].to(torch.int16),
            topk_w_cur[sel].to(torch.float16),
        ))
        added_anc = int(sel.numel())

    xf2 = xf.square()
    for k in range(moe_top_k):
        h_gu_diag_gpu.index_add_(0, topk_idx[:, k], xf2)
    del xf2

    flat_e = topk_idx.reshape(-1)
    flat_t = torch.arange(N_tok, device=xf.device).unsqueeze(1).expand(N_tok, moe_top_k).reshape(-1)
    order = torch.argsort(flat_e)
    sorted_t = flat_t[order]
    counts = torch.bincount(flat_e, minlength=E)
    exp_cnt_gpu.add_(counts)

    xf_w = xf.to(w_gu_all.dtype)
    x_sorted = xf_w[sorted_t]
    offs = counts.cumsum(0).to(torch.int32)
    gu_all: Optional[torch.Tensor] = None
    counts_cpu: Optional[List[int]] = None

    if _HAS_GROUPED_MM and x_sorted.is_cuda and x_sorted.shape[0] > 0 and w_gu_all.dtype in (torch.bfloat16, torch.float16):
        try:
            gu_all = torch._grouped_mm(x_sorted, w_gu_all.transpose(-1, -2), offs=offs)
        except Exception as exc:
            print(f"[Stage 1] torch._grouped_mm unavailable ({exc}); using per-expert matmul fallback.")
            _HAS_GROUPED_MM = False
            gu_all = None

    if gu_all is None:
        counts_cpu = counts.cpu().tolist()
        gu_all = torch.empty((int(x_sorted.shape[0]), 2 * moe_inter), dtype=w_gu_all.dtype, device=xf.device)
        cursor = 0
        for e_id, cnt in enumerate(counts_cpu):
            if cnt == 0:
                continue
            s0, s1 = cursor, cursor + cnt
            cursor = s1
            torch.matmul(x_sorted[s0:s1], w_gu_all[e_id].T, out=gu_all[s0:s1])

    # 1 SINGLE full-occupancy 2D-strided fused Triton kernel across ALL 256 experts!
    sw_all = c1_swiglu_packed_2e_gpu(gu_all)
    del gu_all, x_sorted
    # Single-launch GPU grouped symmetric `X^T X` accumulation (ZERO mid-forward `counts.cpu()` sync!)
    if not grouped_xtx_accum_gpu(sw_all, offs, h_dn_gpu):
        if counts_cpu is None:
            counts_cpu = counts.cpu().tolist()
        cursor = 0
        for e_id, cnt in enumerate(counts_cpu):
            if cnt == 0:
                continue
            sw_e = sw_all[cursor:cursor + cnt]
            cursor += cnt
            h_dn_gpu[e_id].addmm_(sw_e.T, sw_e)
    del sw_all
    return N_tok, added_anc


def _flush_pending_anchors_to_cpu(
    pending_anchors_gpu: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    anchor_x: List[List[torch.Tensor]],
    anchor_y: List[List[torch.Tensor]],
    anchor_tids: List[List[torch.Tensor]],
    anchor_tw: List[List[torch.Tensor]],
) -> None:
    """Stack equal-sized layer anchors on GPU and flush in 4 bulk D2H transfers per batch (vs 160 syncs!)."""
    if not pending_anchors_gpu:
        return
    n0 = int(pending_anchors_gpu[0][1].shape[0])
    if len(pending_anchors_gpu) > 1 and all(int(item[1].shape[0]) == n0 for item in pending_anchors_gpu):
        xs = torch.stack([it[1] for it in pending_anchors_gpu], dim=0).cpu()
        ys = torch.stack([it[2] for it in pending_anchors_gpu], dim=0).cpu()
        tis = torch.stack([it[3] for it in pending_anchors_gpu], dim=0).cpu()
        tws = torch.stack([it[4] for it in pending_anchors_gpu], dim=0).cpu()
        for idx, (lid, _, _, _, _) in enumerate(pending_anchors_gpu):
            anchor_x[lid].append(xs[idx])
            anchor_y[lid].append(ys[idx])
            anchor_tids[lid].append(tis[idx])
            anchor_tw[lid].append(tws[idx])
    else:
        for lid, xa, ya, ti, tw in pending_anchors_gpu:
            anchor_x[lid].append(xa.cpu())
            anchor_y[lid].append(ya.cpu())
            anchor_tids[lid].append(ti.cpu())
            anchor_tw[lid].append(tw.cpu())
    pending_anchors_gpu.clear()


def _try_extract_teacher_gate_tuple(out_v: Any, moe_top_k: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Capture teacher `(selected_experts, routing_weights)` directly if exposed by `mlp.gate.forward`."""
    if not isinstance(out_v, tuple) or len(out_v) < 2:
        return None
    int_t = None
    flt_t = None
    for item in out_v:
        if not isinstance(item, torch.Tensor):
            continue
        if item.ndim == 2 and item.shape[-1] == moe_top_k:
            if item.dtype in (torch.int32, torch.int64, torch.int16):
                int_t = item.detach()
            elif item.is_floating_point():
                flt_t = item.detach()
    if int_t is not None and flt_t is not None and int_t.shape == flt_t.shape:
        w = flt_t.to(torch.float32)
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
        return (int_t, w)
    return None


@torch.no_grad()
def _pack_single_layer_apex(
    l: int,
    num_layers: int,
    d_model: int,
    num_experts: int,
    moe_top_k: int,
    moe_inter: int,
    codec: ScarCodecLib,
    reader: _SafetensorsReader,
    widx: Dict[str, Any],
    writers: Dict[str, Qw4StreamWriterCtx],
    codec_names: Sequence[str],
    e8_lut: torch.Tensor,
    U2_raw: torch.Tensor,
    U3_raw: torch.Tensor,
    dense_col_rms: Dict[Tuple[int, int], torch.Tensor],
    shared_col_rms: Dict[Tuple[int, int], torch.Tensor],
    H_gu_l: torch.Tensor,
    H_gu_exp_diag_l: torch.Tensor,
    H_dn_l: torch.Tensor,
    exp_tok_cnt_l: torch.Tensor,
    x_anc_l: torch.Tensor,
    tids_anc_l: torch.Tensor,
    tw_anc_l: torch.Tensor,
    align_routers: bool,
    expert_batch: int,
    beam_k: int,
    damp_frac: float,
    dense_pool: ThreadPoolExecutor,
    pack_pool: ThreadPoolExecutor,
    write_pool: ThreadPoolExecutor,
    prev_write_fut: Optional[Future],
    device: torch.device,
    preloaded_experts: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    max_fb_energy: float = 0.50,
) -> Future:
    """
    Single-source per-layer Apex packing with 3-way pipeline overlap:
      - `dense_pool(1)` encodes dense/shared SC2D blobs on CPU while GPU runs routed experts!
      - `pack_pool` seals precomputed Twisted-E8 blobs in parallel on CPU!
      - `write_pool(1)` pipelines Layer L's `pack_moe_slab` + `writer.append` behind Layer L+1 GPU
        (strictly awaiting `prev_write_fut` first so descriptor/file ordering is 100% deterministic!).
    """
    tl = time.perf_counter()
    moe_gate_name: Optional[str] = None

    # 1. Submit dense & shared `encode_extended_sc2d` jobs FIRST so they overlap 100% with GPU packing!
    non_moe_jobs: List[Tuple[str, int, Any]] = []
    for name, act, sub_id in widx["layer_non_moe"][l]:
        if sub_id == SCAR_QW4_SUB_MOE_GATE:
            moe_gate_name = name
            continue
        t = reader.get_tensor(name)
        if act == "RAW_I64":
            raw_b, r, c = _tensor_to_raw_bytes(t, SCAR_QW4_TKIND_RAW_I64)
            non_moe_jobs.append(("RAW", sub_id, (SCAR_QW4_TKIND_RAW_I64, r, c, raw_b)))
        elif act == "RAW_F32":
            raw_b, r, c = _tensor_to_raw_bytes(t, SCAR_QW4_TKIND_RAW_FP32)
            non_moe_jobs.append(("RAW", sub_id, (SCAR_QW4_TKIND_RAW_FP32, r, c, raw_b)))
        elif act == "RAW_F16" or sub_id in APEX_RAW_FP16_PROMOTED_SUBS:
            raw_b, r, c = _tensor_to_raw_bytes(t, SCAR_QW4_TKIND_RAW_FP16)
            non_moe_jobs.append(("RAW", sub_id, (SCAR_QW4_TKIND_RAW_FP16, r, c, raw_b)))
        elif act == "SC2D":
            if t.ndim != 2:
                raise ValueError(f"Layer {l} sub={sub_id} SC2D weight '{name}' must be 2D, got shape={tuple(t.shape)}")
            rows, cols = int(t.shape[0]), int(t.shape[1])
            tf = t.detach().cpu().to(torch.float32).contiguous()
            imp = dense_col_rms.get((l, sub_id), None)
            is_dense = sub_id in APEX_DENSE_SC2D_SUBS and cols >= 64 and rows >= 32
            fut = dense_pool.submit(
                codec.encode_extended_sc2d,
                tf, rows, cols, SCAR_SCI2D_CODEC_INT4_BLK64,
                1, 0, 1,
                8 if is_dense else 0,
                1 if is_dense else 0,
                8 if is_dense else 0,
                imp,
                SCAR_APEX_COL_IMP_ALPHA_F32 if imp is not None else 0.0,
                2 if is_dense else 1,
            )
            non_moe_jobs.append(("SC2D", sub_id, (rows, cols, fut)))
        del t

    mref = widx["layer_moe"].get(l, {})
    shared_futs: List[Tuple[int, Any]] = []
    has_shared = 0
    sh_map = mref.get("shared", {})
    if len(sh_map) == 3:
        has_shared = 1
        w_sg = reader.get_tensor(sh_map[SCAR_MOE_PROJ_SHARED_GATE]).to(torch.float32)
        w_su = reader.get_tensor(sh_map[SCAR_MOE_PROJ_SHARED_UP]).to(torch.float32)
        w_sd = reader.get_tensor(sh_map[SCAR_MOE_PROJ_SHARED_DOWN]).to(torch.float32)
        # Smooth directly on CPU (12 MiB/layer -> avoids 160 unnecessary GPU round-trip syncs!)
        w_sgu_cat = torch.cat([w_sg, w_su], dim=0)
        w_sgu_sm, w_sd_sm, _, sp_sh_cpu = swiglu_pow2_smooth_gpu(w_sgu_cat, w_sd)
        sh_inter = int(w_sg.shape[0])
        for pkind, mat in (
            (SCAR_MOE_PROJ_SHARED_GATE, w_sgu_sm[:sh_inter].contiguous()),
            (SCAR_MOE_PROJ_SHARED_UP, w_sgu_sm[sh_inter:].contiguous()),
            (SCAR_MOE_PROJ_SHARED_DOWN, w_sd_sm.contiguous()),
        ):
            imp = shared_col_rms.get((l, pkind), None)
            if imp is not None and pkind == SCAR_MOE_PROJ_SHARED_DOWN:
                imp = (imp * sp_sh_cpu).contiguous()
            rr, cc = int(mat.shape[0]), int(mat.shape[1])
            shared_futs.append((pkind, dense_pool.submit(
                codec.encode_extended_sc2d,
                mat, rr, cc, SCAR_SCI2D_CODEC_INT4_BLK64,
                1, 0, 1, 0, 0,
                4 if (cc >= 64 and rr >= 32) else 0,
                imp, SCAR_APEX_COL_IMP_ALPHA_F32 if imp is not None else 0.0, 1,
            )))
        del w_sg, w_su, w_sd, w_sgu_cat, w_sgu_sm, w_sd_sm

    # 2. Prepare moe_gate (verbatim lossless RAW_FP16 by default; opt-in --align-routers with margin guard!)
    moe_gate_payload: Optional[Tuple[int, int, Any]] = None
    if moe_gate_name is not None:
        w_gate_raw = reader.get_tensor(moe_gate_name)
        if align_routers and x_anc_l.numel() > 0 and tids_anc_l.numel() > 0:
            w_gate_al, _, _ = align_moe_gate_topk_tsallis15_gpu(
                w_gate_raw.to(device=device, dtype=torch.float32),
                x_anc_l.to(device=device, dtype=torch.float32),
                tids_anc_l.to(device=device, dtype=torch.long),
                tw_anc_l.to(device=device, dtype=torch.float32),
            )
            raw_g, rg, cg = _tensor_to_raw_bytes(w_gate_al.cpu(), SCAR_QW4_TKIND_RAW_FP16)
            del w_gate_al
        else:
            raw_g, rg, cg = _tensor_to_raw_bytes(w_gate_raw, SCAR_QW4_TKIND_RAW_FP16)
        moe_gate_payload = (rg, cg, raw_g)
        del w_gate_raw

    # 3. GPU Routed-Expert Quantization (reuses preloaded GPU experts in streaming mode to save 60 GiB I/O!)
    if preloaded_experts is not None and num_experts > 0:
        w_gu_all, w_dn_all = preloaded_experts
        if w_gu_all.ndim != 3 or int(w_gu_all.shape[0]) != num_experts or w_dn_all.ndim != 3 or int(w_dn_all.shape[0]) != num_experts:
            raise ValueError(f"Layer {l}: invalid preloaded MoE tensor shapes gu={tuple(w_gu_all.shape)} dn={tuple(w_dn_all.shape)}")
        gu_need_t = (w_gu_all.shape[1] == d_model and w_gu_all.shape[2] != d_model)
        dn_need_t = (w_dn_all.shape[2] == d_model and w_dn_all.shape[1] != d_model)
    elif num_experts > 0 and "3d_gu" in mref and "3d_dn" in mref:
        w_gu_all = reader.get_tensor(mref["3d_gu"])
        w_dn_all = reader.get_tensor(mref["3d_dn"])
        if w_gu_all.ndim != 3 or int(w_gu_all.shape[0]) != num_experts or w_dn_all.ndim != 3 or int(w_dn_all.shape[0]) != num_experts:
            raise ValueError(f"Layer {l}: invalid 3D MoE tensor shapes gu={tuple(w_gu_all.shape)} dn={tuple(w_dn_all.shape)} (expected E={num_experts})")
        gu_need_t = (w_gu_all.shape[1] == d_model and w_gu_all.shape[2] != d_model)
        dn_need_t = (w_dn_all.shape[2] == d_model and w_dn_all.shape[1] != d_model)
    elif num_experts > 0 and len(mref.get("2d_gu", {})) == num_experts and len(mref.get("2d_dn", {})) == num_experts:
        w_gu_all = torch.stack([reader.get_tensor(mref["2d_gu"][e]) for e in range(num_experts)], dim=0)
        w_dn_all = torch.stack([reader.get_tensor(mref["2d_dn"][e]) for e in range(num_experts)], dim=0)
        gu_need_t = dn_need_t = False
    else:
        w_gu_all = w_dn_all = None
        gu_need_t = dn_need_t = False

    snr_sig_gpu = torch.zeros((), dtype=torch.float64, device=device)
    snr_noi_gpu = {c: torch.zeros((), dtype=torch.float64, device=device) for c in codec_names}
    wsnr_sig_gpu = torch.zeros((), dtype=torch.float64, device=device)
    wsnr_noi_gpu = {c: torch.zeros((), dtype=torch.float64, device=device) for c in codec_names}
    any_twisted = any(CODEC_NAME_TO_MODE[c] != SCAR_SCI2D_CODEC_INT4_BLK64 for c in codec_names)
    slab_futs_by_codec: Dict[str, List[Tuple[int, int, Any]]] = {c: [] for c in codec_names}

    if w_gu_all is not None and w_dn_all is not None:
        gu_r = int(w_gu_all.shape[2] if gu_need_t else w_gu_all.shape[1])
        gu_c = int(w_gu_all.shape[1] if gu_need_t else w_gu_all.shape[2])
        dn_r = int(w_dn_all.shape[2] if dn_need_t else w_dn_all.shape[1])
        dn_c = int(w_dn_all.shape[1] if dn_need_t else w_dn_all.shape[2])
        fw_gu = scar_sci2d_fwht_wide_width(gu_c)
        fw_dn = scar_sci2d_fwht_wide_width(dn_c)
        rad_gu = build_sc2d_rademacher_signs_gpu(gu_c, fw_gu if fw_gu > 0 else 64, fw_gu > 0, device) if any_twisted else None
        rad_dn = build_sc2d_rademacher_signs_gpu(dn_c, fw_dn if fw_dn > 0 else 64, fw_dn > 0, device) if any_twisted else None
        subf_gu = SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ | SCAR_SCI2D_SUBFLAG_FP16_SCALES | (SCAR_SCI2D_SUBFLAG_FWHT_WIDE if fw_gu > 0 else 0)
        subf_dn = SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ | SCAR_SCI2D_SUBFLAG_FP16_SCALES | (SCAR_SCI2D_SUBFLAG_FWHT_WIDE if fw_dn > 0 else 0)

        H_gu_gpu = H_gu_l.to(device=device, dtype=torch.float32)
        corr_gu, layer_d_gu = _compute_layer_corr_and_diag(H_gu_gpu)
        del H_gu_gpu
        h_dn_is_packed = (H_dn_l.ndim == 2)

        for e0 in range(0, num_experts, expert_batch):
            e1 = min(num_experts, e0 + expert_batch)
            G = e1 - e0
            w_gu_b = w_gu_all[e0:e1].to(device=device, dtype=torch.float32)
            w_dn_b = w_dn_all[e0:e1].to(device=device, dtype=torch.float32)
            if gu_need_t:
                w_gu_b = w_gu_b.transpose(1, 2).contiguous()
            if dn_need_t:
                w_dn_b = w_dn_b.transpose(1, 2).contiguous()

            h_dn_raw = H_dn_l[e0:e1].to(device=device, dtype=torch.float32)
            h_dn_b = unpack_sym_triu(h_dn_raw, moe_inter) if h_dn_is_packed else h_dn_raw
            del h_dn_raw

            w_gu_sm, w_dn_sm, h_dn_sm, _ = swiglu_pow2_smooth_gpu(w_gu_b, w_dn_b, h_dn_b)
            del w_gu_b, w_dn_b, h_dn_b
            assert h_dn_sm is not None

            exp_diags_b = H_gu_exp_diag_l[e0:e1].to(device=device, dtype=torch.float32)
            use_exp_b = (exp_tok_cnt_l[e0:e1] >= 32).to(device=device)
            d_eff_gu = torch.where(use_exp_b.unsqueeze(-1), exp_diags_b.clamp_min(1.0e-30), layer_d_gu.unsqueeze(0).expand(G, gu_c))
            imp_gu_b = torch.sqrt(d_eff_gu)
            imp_dn_b = torch.sqrt(torch.diagonal(h_dn_sm, dim1=-2, dim2=-1).clamp_min(0.0))

            if "int4" in codec_names:
                w_gu_c, w_dn_c = w_gu_sm.cpu(), w_dn_sm.cpu()
                igu_c, idn_c = imp_gu_b.cpu(), imp_dn_b.cpu()
                for g in range(G):
                    eid = e0 + g
                    slab_futs_by_codec["int4"].append((eid, SCAR_MOE_PROJ_GATE_UP, dense_pool.submit(
                        codec.encode_extended_sc2d, w_gu_c[g], gu_r, gu_c, SCAR_SCI2D_CODEC_INT4_BLK64,
                        1, 0, 1 if fw_gu > 0 else 0, 0, 0, 0, igu_c[g], SCAR_APEX_COL_IMP_ALPHA_F32, 1,
                    )))
                    slab_futs_by_codec["int4"].append((eid, SCAR_MOE_PROJ_DOWN, dense_pool.submit(
                        codec.encode_extended_sc2d, w_dn_c[g], dn_r, dn_c, SCAR_SCI2D_CODEC_INT4_BLK64,
                        1, 0, 1 if fw_dn > 0 else 0, 0, 0, 0, idn_c[g], SCAR_APEX_COL_IMP_ALPHA_F32, 1,
                    )))

            if any_twisted:
                assert rad_gu is not None and rad_dn is not None
                ruiz_gu = weighted_bilateral_ruiz_gpu(w_gu_sm, col_imp=imp_gu_b)
                ruiz_dn = weighted_bilateral_ruiz_gpu(w_dn_sm, col_imp=imp_dn_b)
                del w_gu_sm, w_dn_sm, imp_dn_b

                w_gu_rot = fwht_lastdim(ruiz_gu["W_eq"] * rad_gu.view(1, 1, gu_c), fw_gu if fw_gu > 0 else 64)
                del ruiz_gu["W_eq"]
                # Separate per-expert O(1) normalization BEFORE multiplying (prevents 1e20 * 1e20 = +Inf overflow!)
                imp_norm = imp_gu_b / imp_gu_b.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-30)
                cs_gu_norm = ruiz_gu["col_scale"] / ruiz_gu["col_scale"].abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-30)
                sd_cs_gu = imp_norm * cs_gu_norm * rad_gu.view(1, gu_c)
                del imp_gu_b, imp_norm, cs_gu_norm
                sd_cs_gu = sd_cs_gu / sd_cs_gu.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-30)
                h_gu_scaled = corr_gu.unsqueeze(0) * sd_cs_gu.unsqueeze(-1)
                h_gu_scaled.mul_(sd_cs_gu.unsqueeze(-2))
                h_gu_rot = apply_block_fwht_to_hessian(h_gu_scaled, fw_gu if fw_gu > 0 else 64)
                del h_gu_scaled, sd_cs_gu

                w_dn_rot = fwht_lastdim(ruiz_dn["W_eq"] * rad_dn.view(1, 1, dn_c), fw_dn if fw_dn > 0 else 64)
                del ruiz_dn["W_eq"]
                # FP64 diagonal mean prevents FP32 sum overflow at extreme |H_dn| >= 1e36!
                h_dn_scale = torch.diagonal(h_dn_sm, dim1=-2, dim2=-1).to(torch.float64).mean(dim=-1).clamp_min(1.0e-30)
                cs_dn = ruiz_dn["col_scale"] * rad_dn.view(1, dn_c)
                cs_dn = cs_dn / cs_dn.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-30)
                h_dn_norm = (h_dn_sm.to(torch.float64) / h_dn_scale.view(G, 1, 1)).to(torch.float32)
                h_dn_norm.mul_(cs_dn.unsqueeze(-1)).mul_(cs_dn.unsqueeze(-2))
                h_dn_rot = apply_block_fwht_to_hessian(h_dn_norm, fw_dn if fw_dn > 0 else 64)
                del h_dn_sm, h_dn_norm, h_dn_scale, cs_dn

                # Condition-controlled Ledoit-Wolf LDLQ (unified ridge units across H_gu & H_dn!):
                #   - H_gu (d_model=2048 outlier manifold): strong damping >= 0.25 + hard feedback ceiling!
                #   - H_dn (per-expert 512x512): exact Ledoit-Wolf ridge alpha/(1-alpha) == C/cnt, floored by damp_frac,
                #     pure isotropic (1e6 -> L=I) for cold experts (< 64 tokens) + hard feedback ceiling max_fb_energy!
                damp_gu_eff = max(float(damp_frac), 0.25)
                shared_ldlq_gu = block8_cholesky_ldlq_factors_batched(
                    h_gu_rot, damp_frac=damp_gu_eff, max_fb_energy=max_fb_energy
                )
                del h_gu_rot
                cnt_b = exp_tok_cnt_l[e0:e1].to(device=device, dtype=torch.float32)
                lw_ridge_dn = torch.maximum(
                    torch.full_like(cnt_b, float(damp_frac)),
                    float(dn_c) / cnt_b.clamp_min(1.0),
                )
                damp_dn_vec = torch.where(cnt_b < 64.0, 1.0e6, lw_ridge_dn)
                shared_ldlq_dn = block8_cholesky_ldlq_factors_batched(
                    h_dn_rot, damp_frac=damp_dn_vec, max_fb_energy=max_fb_energy
                )
                snr_sig_gpu.add_((torch.bmm(w_dn_rot, h_dn_rot) * w_dn_rot).sum(dtype=torch.float64))
                wsnr_sig_gpu.add_((w_dn_rot * w_dn_rot).sum(dtype=torch.float64))

                gpu_results: List[Tuple[str, int, Dict[str, Any], Dict[str, Any]]] = []
                for cname in codec_names:
                    cmode = CODEC_NAME_TO_MODE[cname]
                    if cmode == SCAR_SCI2D_CODEC_INT4_BLK64:
                        continue
                    q_gu = quantize_twisted_e8_ldlq_batched_gpu(
                        w_gu_rot, shared_ldlq_gu, cmode, e8_lut, U2_raw, U3_raw,
                        beam_k=beam_k, return_w_hat=False,
                    )
                    q_dn = quantize_twisted_e8_ldlq_batched_gpu(
                        w_dn_rot, shared_ldlq_dn, cmode, e8_lut, U2_raw, U3_raw,
                        beam_k=beam_k, return_w_hat=True,
                    )
                    e_dn_rot = w_dn_rot - q_dn["W_hat_rot"]
                    snr_noi_gpu[cname].add_((torch.bmm(e_dn_rot, h_dn_rot) * e_dn_rot).sum(dtype=torch.float64))
                    wsnr_noi_gpu[cname].add_((e_dn_rot * e_dn_rot).sum(dtype=torch.float64))
                    del q_dn["W_hat_rot"], e_dn_rot
                    gpu_results.append((cname, cmode, q_gu, q_dn))

                del shared_ldlq_gu, shared_ldlq_dn, w_gu_rot, w_dn_rot, h_dn_rot

                # Transfer quantized results to CPU buffers for parallel C11 packing in pack_pool
                rm_gu_c = ruiz_gu["row_m_f16"].cpu()
                re_gu_c = ruiz_gu["row_exp2"].cpu()
                cm_gu_c = ruiz_gu["col_m_f16"].cpu()
                ce_gu_c = ruiz_gu["col_exp2"].cpu()
                rm_dn_c = ruiz_dn["row_m_f16"].cpu()
                re_dn_c = ruiz_dn["row_exp2"].cpu()
                cm_dn_c = ruiz_dn["col_m_f16"].cpu()
                ce_dn_c = ruiz_dn["col_exp2"].cpu()
                del ruiz_gu, ruiz_dn

                cpu_results = []
                for cname, cmode, q_gu, q_dn in gpu_results:
                    cpu_results.append((
                        cname, cmode,
                        q_gu["codes_u8"].cpu(),
                        q_gu["scales_f16"].cpu(),
                        q_gu["e8_shells_u16"].cpu() if q_gu["e8_shells_u16"] is not None else None,
                        q_dn["codes_u8"].cpu(),
                        q_dn["scales_f16"].cpu(),
                        q_dn["e8_shells_u16"].cpu() if q_dn["e8_shells_u16"] is not None else None,
                    ))
                del gpu_results

                for cname, cmode, c_gu, s_gu, sh_gu, c_dn, s_dn, sh_dn in cpu_results:
                    for g in range(G):
                        eid = e0 + g
                        slab_futs_by_codec[cname].append((eid, SCAR_MOE_PROJ_GATE_UP, pack_pool.submit(
                            codec.pack_precomputed_sc2d,
                            gu_r, gu_c, cmode, subf_gu,
                            rm_gu_c[g], re_gu_c[g], cm_gu_c[g], ce_gu_c[g],
                            c_gu[g], s_gu[g], sh_gu[g] if sh_gu is not None else None,
                        )))
                        slab_futs_by_codec[cname].append((eid, SCAR_MOE_PROJ_DOWN, pack_pool.submit(
                            codec.pack_precomputed_sc2d,
                            dn_r, dn_c, cmode, subf_dn,
                            rm_dn_c[g], re_dn_c[g], cm_dn_c[g], ce_dn_c[g],
                            c_dn[g], s_dn[g], sh_dn[g] if sh_dn is not None else None,
                        )))
                del cpu_results
            else:
                del w_gu_sm, w_dn_sm, h_dn_sm, imp_gu_b, imp_dn_b

        del w_gu_all, w_dn_all, corr_gu, layer_d_gu

    sig_val = float(snr_sig_gpu.item())
    noi_vals = {cn: float(snr_noi_gpu[cn].item()) for cn in codec_names}
    wsig_val = float(wsnr_sig_gpu.item())
    wnoi_vals = {cn: float(wsnr_noi_gpu[cn].item()) for cn in codec_names}
    snr_str = " | ".join(
        f"{cn}=int4"
        if CODEC_NAME_TO_MODE[cn] == SCAR_SCI2D_CODEC_INT4_BLK64
        else (
            f"{cn}=H:{10.0 * math.log10(sig_val / max(noi_vals[cn], 1e-30)):.2f}dB/"
            f"W:{10.0 * math.log10(wsig_val / max(wnoi_vals[cn], 1e-30)):.2f}dB"
            if (sig_val > 0.0 and wsig_val > 0.0) else f"{cn}=n/a"
        )
        for cn in codec_names
    )

    # 4. Pipeline Layer L's slab sealing + POSIX disk append onto `write_pool(1)` (overlaps with Layer L+1 GPU!)
    #    Await previous layer's write_fut first so at most 1 layer's slabs stay in RAM!
    if prev_write_fut is not None:
        prev_write_fut.result()

    def _finalize_and_write_layer() -> None:
        for jkind, sub_id, payload in non_moe_jobs:
            if jkind == "RAW":
                tkind, r, c, raw_b = payload
                for w in writers.values():
                    w.append(l, sub_id, tkind, r, c, raw_b)
            else:
                rows, cols, fut = payload
                blob = fut.result()
                for w in writers.values():
                    # Freshly C11-sealed by encode_extended_sc2d (post-commit verify_qw4_file re-checks disk end-to-end!)
                    w.append(l, sub_id, SCAR_QW4_TKIND_SC2D_BLOB, rows, cols, blob, verify_inner=False)

        if moe_gate_payload is not None:
            rg, cg, raw_g = moe_gate_payload
            for w in writers.values():
                w.append(l, SCAR_QW4_SUB_MOE_GATE, SCAR_QW4_TKIND_RAW_FP16, rg, cg, raw_g)

        if any(slab_futs_by_codec.values()):
            shared_entries = [(num_experts, pkind, fut.result()) for pkind, fut in shared_futs]
            for cname, fut_entries in slab_futs_by_codec.items():
                resolved = [(eid, pkind, fut.result()) for eid, pkind, fut in fut_entries]
                all_entries = resolved + shared_entries
                # Every entry was freshly C11-self-validated by pack_precomputed_sc2d/encode_extended_sc2d;
                # post-commit _verify_qw4_outputs verifies outer + parallel inner disk CRCs end-to-end!
                slab = codec.pack_moe_slab(num_experts, has_shared, moe_top_k, all_entries, d_model=d_model, verify_inner=False)
                writers[cname].append(
                    l, SCAR_QW4_SUB_MOE_SLAB, SCAR_QW4_TKIND_LAYER_MOE_SLAB,
                    num_experts, len(all_entries), slab, aux0=has_shared, verify_inner=False,
                )
        print(f"  [Stage 1] Layer {l:2d}/{num_layers - 1} sealed in {time.perf_counter() - tl:.1f}s | H-SNR(down): {snr_str}")

    return write_pool.submit(_finalize_and_write_layer)


def _validate_and_dedup_codecs(codec_names: Sequence[str]) -> List[str]:
    out: List[str] = []
    for c in codec_names:
        if c not in APEX_EXPERT_CODEC_NAMES:
            raise ValueError(f"Unsupported Apex expert codec '{c}'; allowed={sorted(APEX_EXPERT_CODEC_NAMES)}")
        if c not in out:
            out.append(c)
    if not out:
        raise ValueError("At least one valid Apex expert codec must be specified in --codecs")
    return out


def _open_apex_writers(
    codec: ScarCodecLib,
    out_dir: str,
    codec_names: Sequence[str],
    qw4_flags: int,
    d_model: int,
    num_layers: int,
    vocab_size: int,
    num_experts: int,
    moe_top_k: int,
) -> Tuple[Dict[str, str], Dict[str, Qw4StreamWriterCtx]]:
    validated = _validate_and_dedup_codecs(codec_names)
    os.makedirs(out_dir, exist_ok=True)
    max_desc = max(4096, num_layers * 32 + 64)
    out_paths: Dict[str, str] = {}
    writers: Dict[str, Qw4StreamWriterCtx] = {}
    try:
        for cname in validated:
            fname = (
                "qwen4_35b_apex_triple_e8.qw4.scar" if cname == "triple-e8"
                else "qwen4_35b_apex_race4_e8_init.qw4.scar" if cname == "race4-e8"
                else f"qwen4_35b_apex_{cname.replace('-', '_')}.qw4.scar"
            )
            p = os.path.join(out_dir, fname)
            out_paths[cname] = p
            writers[cname] = Qw4StreamWriterCtx(
                codec, p, qw4_flags, d_model, num_layers, vocab_size, num_experts, moe_top_k, max_descriptors=max_desc
            )
    except BaseException:
        for w in writers.values():
            w.abort()
        raise
    return out_paths, writers


# =============================================================================
# 4. Mode A (`full`): 1-SINGLE-PASS Async Double-Buffered Pipeline (A100 80GB / G4 96GB!)
# =============================================================================

@torch.no_grad()
def run_stage1_full_mode(
    codec: ScarCodecLib,
    model_id: str,
    out_dir: str,
    cache_dir: str,
    codec_names: Sequence[str],
    calib_tokens: int,
    seq_len: int,
    batch_size: int,
    expert_batch: int,
    beam_k: int,
    damp_frac: float,
    hf_dataset: str,
    anchor_tokens_per_layer: int = 4096,
    distill_logit_positions: int = 4096,
    align_routers: bool = False,
    max_fb_energy: float = 0.50,
) -> Dict[str, str]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("--mode full requires a CUDA GPU (use --mode streaming on CPU-only hosts).")
    t0 = time.perf_counter()
    gpu_dev = torch.device("cuda:0")
    vram_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[Stage 1/full] Loading {model_id} | {torch.cuda.get_device_name(0)} ({vram_total_gb:.1f} GiB VRAM)")

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    dims = _extract_qwen4_dims(cfg)
    num_layers = dims["num_layers"]
    d_model = dims["d_model"]
    vocab_size = dims["vocab_size"]
    num_experts = dims["num_experts"]
    moe_top_k = dims["moe_top_k"]
    moe_inter = dims["moe_inter"]

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    dm = build_surgical_device_map(dims)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map=dm, trust_remote_code=True,
    )
    model.eval()
    # Immediately resolve local snapshot via hf_hub_download (ZERO IncompleteSnapshotError!),
    # fail-fast validate safetensors layout & post-download disk headroom BEFORE calibrating!
    snap_dir = resolve_local_snapshot_dir(model_id)
    reader = _SafetensorsReader(snap_dir)
    widx = _index_safetensors_weights(reader, num_layers, num_experts, tie_word_embeddings=dims["tie_word_embeddings"])
    purge_hf_xet_cache(tag="Stage 1/full")
    post_dl_disk = free_disk_gib(out_dir if os.path.isdir(out_dir) else None)
    if post_dl_disk < 18.0 * len(codec_names) + 2.0:
        raise RuntimeError(
            f"[Stage 1/full] Insufficient free disk AFTER model download ({post_dl_disk:.1f} GiB < "
            f"{18.0 * len(codec_names) + 2.0:.1f} GiB needed for {codec_names})!"
        )

    for l in range(num_layers):
        pl = _submod(model.model.layers[l], "ple")
        if pl is not None:
            install_ple_cpu_bridge(pl, gpu_dev)
            print(f"[Stage 1/full] Layer {l} PLE CPU bridge active (accelerate hooks stripped; ngram_embedding stays in host RAM)")
    gc.collect()
    torch.cuda.empty_cache()

    free_b, total_b = torch.cuda.mem_get_info(gpu_dev)
    vram_free_gb = free_b / (1024 ** 3)
    vram_alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    print(
        f"[Stage 1/full] Loaded in {time.perf_counter() - t0:.1f}s | "
        f"VRAM alloc={vram_alloc_gb:.2f} GiB | real free={vram_free_gb:.2f}/{total_b / (1024 ** 3):.1f} GiB"
    )

    batches = build_calibration_batches(tok, calib_tokens, seq_len, batch_size, hf_dataset=hf_dataset)
    n_batches = len(batches)
    anchor_per_batch = max(1, math.ceil(anchor_tokens_per_layer / max(1, n_batches)))
    distill_per_batch = max(1, math.ceil(distill_logit_positions / max(1, n_batches)))
    print(
        f"[Stage 1/full] Calibration: {n_batches} batches x [{batch_size}, {seq_len}] = {n_batches * batch_size * seq_len:,} tokens "
        f"(anchors={anchor_tokens_per_layer}/layer @ {anchor_per_batch}/batch)"
    )

    triu_len = (moe_inter * (moe_inter + 1)) // 2
    H_dn_triu_cpu = torch.zeros((num_layers, num_experts, triu_len), dtype=torch.float32)
    H_gu_cpu = torch.zeros((num_layers, d_model, d_model), dtype=torch.float32)
    H_gu_exp_diag_cpu = torch.zeros((num_layers, num_experts, d_model), dtype=torch.float32)
    gu_layer_cnt = torch.zeros((num_layers,), dtype=torch.int64)
    exp_tok_cnt = torch.zeros((num_layers, num_experts), dtype=torch.int64)

    dense_diag_h: Dict[Tuple[int, int], torch.Tensor] = {}
    dense_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    shared_diag_h: Dict[Tuple[int, int], torch.Tensor] = {}
    shared_counts: Dict[Tuple[int, int], int] = defaultdict(int)

    anchor_x: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    anchor_y: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    anchor_tids: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    anchor_tw: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    anchor_cnts: List[int] = [0] * num_layers
    pending_anchors_gpu: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    layer_saw_teacher_gate: List[bool] = [False] * num_layers

    distill_ids: List[torch.Tensor] = []
    distill_probs: List[torch.Tensor] = []
    distill_h_pre: List[torch.Tensor] = []
    distill_collected = 0

    hdn_gb = (num_experts * moe_inter * moe_inter * 4) / (1024 ** 3)
    hgu_all_gb = (num_layers * (d_model * d_model + num_experts * d_model) * 4) / (1024 ** 3)
    scratch_gb = hdn_gb * 2.1  # 1 reusable H_dn + 2 double-buffered packed triu slots
    n_resident = max(0, min(num_layers, int((vram_free_gb - 6.0 - hgu_all_gb - scratch_gb) // max(hdn_gb, 1e-6))))
    use_scratch = n_resident < num_layers
    print(
        f"[Stage 1/full] 1-PASS Calibration Plan: {n_resident}/{num_layers} H_dn GPU-resident "
        f"({n_resident * hdn_gb:.2f} GiB) + {num_layers - n_resident} overflow via async double-buffered pinned triu"
    )

    h_gu_gpu = {l: torch.zeros((d_model, d_model), dtype=torch.float32, device=gpu_dev) for l in range(num_layers)}
    h_gu_diag_gpu = {l: torch.zeros((num_experts, d_model), dtype=torch.float32, device=gpu_dev) for l in range(num_layers)}
    exp_cnt_gpu = {l: torch.zeros((num_experts,), dtype=torch.int64, device=gpu_dev) for l in range(num_layers)}
    h_dn_resident = {l: torch.zeros((num_experts, moe_inter, moe_inter), dtype=torch.float32, device=gpu_dev) for l in range(n_resident)}
    h_dn_scratch = torch.zeros((num_experts, moe_inter, moe_inter), dtype=torch.float32, device=gpu_dev) if use_scratch else None

    # Async double-buffered pinned host slots + background copy stream + 1-worker CPU add thread!
    copy_stream = torch.cuda.Stream(device=gpu_dev) if use_scratch else None
    pinned_slots = [torch.empty((num_experts, triu_len), dtype=torch.float32, pin_memory=True) for _ in range(2)] if use_scratch else []
    slot_futs: List[Optional[Future]] = [None, None]
    slot_idx = [0]

    gu_w_cache: Dict[int, torch.Tensor] = {}
    last_gate_out: Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]] = {l: None for l in range(num_layers)}
    last_pre_norm_h: List[Optional[torch.Tensor]] = [None]
    norm_mod = _submod(model.model, "norm")
    hooks: List[Any] = []

    if norm_mod is not None:
        def _norm_hk(_m: Any, ins: Tuple[Any, ...]) -> None:
            if isinstance(ins[0], torch.Tensor):
                last_pre_norm_h[0] = ins[0].detach()
        hooks.append(norm_mod.register_forward_pre_hook(_norm_hk))

    with ThreadPoolExecutor(max_workers=1) as triu_cpu_pool:
        for l in range(num_layers):
            layer = model.model.layers[l]
            hooks.extend(_register_layer_calib_hooks(layer, l, dense_diag_h, dense_counts, shared_diag_h, shared_counts))
            mlp = _submod(layer, "mlp")
            if mlp is not None:
                gu_w_cache[l] = _extract_expert_gate_up_weight(mlp.experts, num_experts, d_model)

                def make_gate_hk(lid: int):
                    def _ghk(_m: Any, _ins: Tuple[Any, ...], out_v: Any) -> None:
                        tup = _try_extract_teacher_gate_tuple(out_v, moe_top_k)
                        last_gate_out[lid] = tup
                        if tup is not None:
                            layer_saw_teacher_gate[lid] = True
                    return _ghk

                hooks.append(mlp.gate.register_forward_hook(make_gate_hk(l)))

                def make_mlp_hk(lid: int, mmod: Any):
                    def _hk(_m: Any, ins: Tuple[Any, ...], out_v: Any) -> None:
                        x_raw = ins[0].detach().reshape(-1, d_model)
                        yf = (out_v[0] if isinstance(out_v, tuple) else out_v).detach().reshape(-1, d_model)
                        is_res = lid < n_resident
                        if is_res:
                            hdn_buf = h_dn_resident[lid]
                        else:
                            assert h_dn_scratch is not None
                            h_dn_scratch.zero_()
                            hdn_buf = h_dn_scratch
                        nt, added = _accumulate_layer_mlp_hessians_gpu(
                            x_raw, yf, mmod.gate.weight, gu_w_cache[lid],
                            moe_top_k, moe_inter,
                            h_gu_gpu[lid], h_gu_diag_gpu[lid], hdn_buf, exp_cnt_gpu[lid],
                            pending_anchors_gpu, lid, anchor_cnts[lid],
                            anchor_per_batch, anchor_tokens_per_layer,
                            teacher_gate_tuple=last_gate_out[lid],
                        )
                        anchor_cnts[lid] += added
                        if not is_res:
                            assert copy_stream is not None
                            si = slot_idx[0]
                            slot_idx[0] = 1 - si
                            if slot_futs[si] is not None:
                                slot_futs[si].result()
                                slot_futs[si] = None
                            packed_gpu = pack_sym_triu(hdn_buf)
                            packed_gpu.record_stream(copy_stream)
                            ev_ready = torch.cuda.Event()
                            ev_ready.record()
                            with torch.cuda.stream(copy_stream):
                                copy_stream.wait_event(ev_ready)
                                pinned_slots[si].copy_(packed_gpu, non_blocking=True)
                                ev_copied = torch.cuda.Event()
                                ev_copied.record(copy_stream)
                            # Background CPU thread waits ONLY for `ev_copied` and adds into H_dn_triu_cpu[lid]!
                            @torch.no_grad()
                            def _bg_add(target_lid: int, s_i: int, ev_c: torch.cuda.Event, _keep_gpu: torch.Tensor) -> None:
                                ev_c.synchronize()
                                H_dn_triu_cpu[target_lid].add_(pinned_slots[s_i])
                            slot_futs[si] = triu_cpu_pool.submit(_bg_add, lid, si, ev_copied, packed_gpu)
                        last_gate_out[lid] = None
                        gu_layer_cnt[lid] += nt
                    return _hk

                hooks.append(mlp.register_forward_hook(make_mlp_hk(l, mlp)))

        tp0 = time.perf_counter()
        for bi, ids_cpu in enumerate(batches):
            ids = ids_cpu.to(gpu_dev, non_blocking=True)
            out = model.model(input_ids=ids, use_cache=False)
            if distill_collected < distill_logit_positions:
                h_last = out.last_hidden_state if hasattr(out, "last_hidden_state") else (out[0] if isinstance(out, tuple) else out)
                h_flat = h_last.detach().reshape(-1, d_model)
                pre_flat = last_pre_norm_h[0].reshape(-1, d_model) if last_pre_norm_h[0] is not None else None
                distill_collected += _collect_distill_top128_chunk(
                    h_flat, model.lm_head, vocab_size,
                    min(distill_per_batch, distill_logit_positions - distill_collected),
                    pre_flat, distill_ids, distill_probs, distill_h_pre,
                )
                del h_last, h_flat, pre_flat
            _flush_pending_anchors_to_cpu(pending_anchors_gpu, anchor_x, anchor_y, anchor_tids, anchor_tw)
            last_pre_norm_h[0] = None
            del out, ids
            if (bi + 1) % 8 == 0 or (bi + 1) == n_batches:
                tok_done = (bi + 1) * batch_size * seq_len
                print(
                    f"  [full 1-pass] batch {bi + 1:3d}/{n_batches} | "
                    f"{tok_done:,} tok | {tok_done / max(time.perf_counter() - tp0, 1e-3):.0f} tok/s"
                )

        for sf in slot_futs:
            if sf is not None:
                sf.result()

    for hk in hooks:
        hk.remove()
    for l in range(num_layers):
        if l < n_resident:
            H_dn_triu_cpu[l].copy_(pack_sym_triu(h_dn_resident[l]).cpu())
        H_gu_cpu[l].copy_(h_gu_gpu[l].cpu())
        H_gu_exp_diag_cpu[l].copy_(h_gu_diag_gpu[l].cpu())
        exp_tok_cnt[l].copy_(exp_cnt_gpu[l].cpu())
    del h_dn_resident, h_dn_scratch, pinned_slots, h_gu_gpu, h_gu_diag_gpu, exp_cnt_gpu, gu_w_cache

    dense_col_rms = _diag_sums_to_rms(dense_diag_h, dense_counts)
    shared_col_rms = _diag_sums_to_rms(shared_diag_h, shared_counts)
    del dense_diag_h, shared_diag_h

    del model, tok, batches
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Stage 1/full] Teacher UNLOADED in {time.perf_counter() - t0:.1f}s | VRAM={torch.cuda.memory_allocated() / (1024 ** 3):.2f} GiB")

    anchors_x_cat = [torch.cat(v, dim=0) if v else torch.empty(0, d_model, dtype=torch.float16) for v in anchor_x]
    anchors_y_cat = [torch.cat(v, dim=0) if v else torch.empty(0, d_model, dtype=torch.float16) for v in anchor_y]
    anchors_tids_cat = [torch.cat(v, dim=0) if v else torch.empty(0, moe_top_k, dtype=torch.int16) for v in anchor_tids]
    anchors_tw_cat = [torch.cat(v, dim=0) if v else torch.empty(0, moe_top_k, dtype=torch.float16) for v in anchor_tw]
    _save_distill_cache(
        cache_dir, dims, anchors_x_cat, anchors_y_cat, anchors_tids_cat, anchors_tw_cat,
        layer_saw_teacher_gate, distill_ids, distill_probs, distill_h_pre,
    )

    # Phase 1B Packing (capped SCAR_NUM_THREADS + 3-way pipeline overlap; reader & widx already validated!)
    e8_lut = load_e8_lut_gpu(codec, gpu_dev)
    Q_mats = build_twisted_q_matrices(gpu_dev)
    U2_raw, U3_raw = precompute_twisted_dictionaries(e8_lut, Q_mats)
    out_paths, writers = _open_apex_writers(
        codec, out_dir, codec_names, widx["qw4_flags"], d_model, num_layers, vocab_size, num_experts, moe_top_k
    )
    pack_workers = _default_pack_workers()
    try:
        with ThreadPoolExecutor(max_workers=1) as dense_pool, \
             ThreadPoolExecutor(max_workers=pack_workers) as pack_pool, \
             ThreadPoolExecutor(max_workers=1) as write_pool:
            print(f"[Stage 1/full] Writing {len(widx['root_items'])} root tensors (embed_tokens & lm_head = RAW_FP16)...")
            _write_root_tensors(reader, widx, writers)

            prev_wf: Optional[Future] = None
            for l in range(num_layers):
                H_gu_l, H_gd_l, H_dn_triu_l = _normalize_layer_hessians(
                    H_gu_cpu[l], H_gu_exp_diag_cpu[l], H_dn_triu_cpu[l],
                    float(gu_layer_cnt[l].item()), exp_tok_cnt[l],
                )
                prev_wf = _pack_single_layer_apex(
                    l, num_layers, d_model, num_experts, moe_top_k, moe_inter,
                    codec, reader, widx, writers, codec_names, e8_lut, U2_raw, U3_raw,
                    dense_col_rms, shared_col_rms, H_gu_l, H_gd_l, H_dn_triu_l, exp_tok_cnt[l],
                    anchors_x_cat[l], anchors_tids_cat[l], anchors_tw_cat[l],
                    align_routers and layer_saw_teacher_gate[l],
                    expert_batch, beam_k, damp_frac, dense_pool, pack_pool, write_pool, prev_wf, gpu_dev,
                    max_fb_energy=max_fb_energy,
                )
                del H_gu_l, H_gd_l, H_dn_triu_l
            if prev_wf is not None:
                prev_wf.result()
        for w in writers.values():
            w.commit()
    except BaseException:
        for w in writers.values():
            w.abort()
        raise

    _verify_qw4_outputs(codec, out_paths, "Stage 1/full")
    print(f"[Stage 1/full] COMPLETE in {(time.perf_counter() - t0) / 60.0:.2f} min!")
    return out_paths


# =============================================================================
# 5. Mode B (`streaming`): Zero-OOM 1-Layer-at-a-Time Pipeline (A100 40GB High-RAM!)
# =============================================================================

def _resolve_safetensors_key(reader: _SafetensorsReader, full_key: str) -> str:
    """Resolve weight keys across standard, `model.`, and `model.language_model.` prefixes (incl. lm_head!)."""
    if full_key in reader.weight_map:
        return full_key
    if full_key.startswith("model."):
        alt = full_key.replace("model.", "model.language_model.", 1)
        if alt in reader.weight_map:
            return alt
    else:
        for pfx in ("model.", "model.language_model."):
            cand = pfx + full_key
            if cand in reader.weight_map:
                return cand
    return ""


def _find_sharded_weight_keys(reader: _SafetensorsReader, full_key: str) -> List[str]:
    """Locate `...ngram_embedding.shard_0.weight .. shard_N.weight` shards in exact numeric order."""
    if not full_key.endswith(".weight"):
        return []
    stem = full_key[:-len(".weight")]
    candidates = [stem, stem.replace("model.", "model.language_model.", 1)]
    for cand in candidates:
        pfx = cand + ".shard_"
        matched: List[Tuple[int, str]] = []
        for k in reader.weight_map.keys():
            if k.startswith(pfx) and k.endswith(".weight"):
                idx_s = k[len(pfx):-len(".weight")]
                if idx_s.isdigit():
                    matched.append((int(idx_s), k))
        if matched:
            matched.sort(key=lambda x: x[0])
            return [k for _, k in matched]
    return []


def _load_submodule_from_safetensors(
    mod: torch.nn.Module,
    prefix: str,
    reader: _SafetensorsReader,
    device: torch.device,
    dtype: torch.dtype,
    cpu_subprefixes: Tuple[str, ...] = (),
    fallback_weight_map: Optional[Dict[str, str]] = None,
    text_cfg: Optional[Any] = None,
    layer_idx: Optional[int] = None,
) -> None:
    """Materialize a meta-device submodule directly from safetensors (in-place sharded PLE, fail-closed)."""
    for name, param in list(mod.named_parameters()):
        full_key = f"{prefix}.{name}"
        resolved = _resolve_safetensors_key(reader, full_key)
        use_cpu = any(name.startswith(cp) for cp in cpu_subprefixes)
        target_dev = torch.device("cpu") if use_cpu else device

        t: Optional[torch.Tensor] = None
        if resolved:
            raw_t = reader.get_tensor(resolved)
            if raw_t.dtype in (torch.float16, torch.bfloat16) or (raw_t.dtype == torch.float32 and raw_t.ndim >= 2):
                t = raw_t.to(device=target_dev, dtype=dtype)
            else:
                t = raw_t.to(device=target_dev)
            del raw_t
        else:
            shard_keys = _find_sharded_weight_keys(reader, full_key)
            if shard_keys:
                t = torch.empty(param.shape, dtype=dtype, device=target_dev)
                row_off = 0
                for sk in shard_keys:
                    sh = reader.get_tensor(sk)
                    nrows = int(sh.shape[0])
                    t[row_off:row_off + nrows].copy_(sh.to(dtype=dtype))
                    row_off += nrows
                    del sh
                    reader.clear_handles()
                if row_off != int(param.shape[0]):
                    raise RuntimeError(f"Sharded param {full_key} row count mismatch: loaded {row_off} vs expected {param.shape[0]}")
            elif fallback_weight_map and name in fallback_weight_map:
                fb_key = _resolve_safetensors_key(reader, fallback_weight_map[name])
                if fb_key:
                    t = reader.get_tensor(fb_key).to(device=target_dev, dtype=dtype)

        if t is None:
            if param.is_meta:
                raise RuntimeError(f"Missing required safetensors weight for meta parameter '{full_key}' (fail-closed!)")
            continue

        parts = name.split(".")
        parent = mod
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], torch.nn.Parameter(t, requires_grad=False))

    # Lightweight leaf-only non-persistent buffer reconstruction (NEVER instantiates full DecoderLayer/PLE/experts!)
    for name, buf in list(mod.named_buffers()):
        full_key = f"{prefix}.{name}"
        resolved = _resolve_safetensors_key(reader, full_key)
        use_cpu = any(name.startswith(cp) for cp in cpu_subprefixes)
        target_dev = torch.device("cpu") if use_cpu else device
        parts = name.split(".")
        parent = mod
        for p in parts[:-1]:
            parent = getattr(parent, p)
        is_pers = parts[-1] not in getattr(parent, "_non_persistent_buffers_set", ())
        if resolved:
            t = reader.get_tensor(resolved).to(device=target_dev)
            parent.register_buffer(parts[-1], t, persistent=is_pers)
        elif buf.is_meta:
            parent_is_heavy = (
                any(
                    sn in ("ple_embedding", "experts")
                    or sn.endswith(".ple_embedding")
                    or sn.endswith(".experts")
                    for sn, _ in parent.named_modules()
                )
                or sum(int(p.numel()) for p in parent.parameters()) > 64_000_000
                or any(heavy in name for heavy in ("ple_embedding", "experts"))
            )
            if not is_pers and text_cfg is not None and not parent_is_heavy:
                rebuilt_buf = None
                p_cls = type(parent)
                for ctor_call in (
                    (lambda: p_cls(config=text_cfg, layer_idx=layer_idx)) if layer_idx is not None else None,
                    (lambda: p_cls(text_cfg, layer_idx)) if layer_idx is not None else None,
                    (lambda: p_cls(config=text_cfg)),
                    (lambda: p_cls(text_cfg)),
                ):
                    if ctor_call is None:
                        continue
                    try:
                        tmp_sub = ctor_call()
                        cand = tmp_sub._buffers.get(parts[-1])
                        if cand is not None and not cand.is_meta:
                            rebuilt_buf = cand.detach().to(device=target_dev)
                        del tmp_sub
                        if rebuilt_buf is not None:
                            break
                    except Exception:
                        continue
                if rebuilt_buf is not None:
                    parent.register_buffer(parts[-1], rebuilt_buf, persistent=False)
                    continue
            raise RuntimeError(f"Missing required safetensors buffer for meta buffer '{full_key}' (fail-closed!)")

    for name, p in mod.named_parameters():
        if p.is_meta:
            raise RuntimeError(f"Parameter '{prefix}.{name}' remained on meta device after load!")
    for name, b in mod.named_buffers():
        if b.is_meta:
            raise RuntimeError(f"Buffer '{prefix}.{name}' remained on meta device after load!")


def _unload_submodule_to_meta(mod: torch.nn.Module) -> None:
    """Release all VRAM & CPU RAM of a materialized submodule back to 0-byte meta tensors (preserving persistent flags!)."""
    for name, p in list(mod.named_parameters()):
        parts = name.split(".")
        parent = mod
        for pt in parts[:-1]:
            parent = getattr(parent, pt)
        setattr(parent, parts[-1], torch.nn.Parameter(torch.empty(p.shape, dtype=p.dtype, device="meta"), requires_grad=False))
    for name, b in list(mod.named_buffers()):
        parts = name.split(".")
        parent = mod
        for pt in parts[:-1]:
            parent = getattr(parent, pt)
        is_pers = parts[-1] not in getattr(parent, "_non_persistent_buffers_set", ())
        parent.register_buffer(parts[-1], torch.empty(b.shape, dtype=b.dtype, device="meta"), persistent=is_pers)


class _SpyStop(Exception):
    pass


@torch.no_grad()
def run_stage1_streaming_mode(
    codec: ScarCodecLib,
    model_id: str,
    out_dir: str,
    cache_dir: str,
    codec_names: Sequence[str],
    calib_tokens: int,
    seq_len: int,
    batch_size: int,
    expert_batch: int,
    beam_k: int,
    damp_frac: float,
    hf_dataset: str,
    anchor_tokens_per_layer: int = 4096,
    distill_logit_positions: int = 4096,
    align_routers: bool = False,
    max_fb_energy: float = 0.50,
) -> Dict[str, str]:
    """Zero-OOM 1-Layer-at-a-Time Streaming Pipeline for A100 40 GB High-RAM (83.5 GiB RAM)."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    gpu_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    vram_gib = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    keep_h_on_gpu = torch.cuda.is_available() and vram_gib >= 16.0

    print(f"[Stage 1/streaming] Resolving text-only snapshot for {model_id} ...")
    snap_dir = download_text_snapshot_dir(model_id)
    post_dl_disk = free_disk_gib(out_dir if os.path.isdir(out_dir) else None)
    if post_dl_disk < 18.0 * len(codec_names) + 2.0:
        raise RuntimeError(
            f"[Stage 1/streaming] Insufficient free disk AFTER download ({post_dl_disk:.1f} GiB < "
            f"{18.0 * len(codec_names) + 2.0:.1f} GiB needed for {codec_names})! "
            "On a 167 GiB A100-40GB disk, emit 1 codec per run (e.g. `--codecs triple-e8 --purge-hf-cache`)."
        )
    cfg = AutoConfig.from_pretrained(snap_dir, trust_remote_code=True)
    dims = _extract_qwen4_dims(cfg)
    text_cfg = dims["text_cfg"]
    num_layers = dims["num_layers"]
    d_model = dims["d_model"]
    vocab_size = dims["vocab_size"]
    num_experts = dims["num_experts"]
    moe_top_k = dims["moe_top_k"]
    moe_inter = dims["moe_inter"]

    tok = AutoTokenizer.from_pretrained(snap_dir, trust_remote_code=True)
    batches = build_calibration_batches(tok, calib_tokens, seq_len, batch_size, hf_dataset=hf_dataset)
    n_batches = len(batches)
    anchor_per_batch = max(1, math.ceil(anchor_tokens_per_layer / max(1, n_batches)))
    distill_per_batch = max(1, math.ceil(distill_logit_positions / max(1, n_batches)))
    print(f"[Stage 1/streaming] Calibration: {n_batches} batches x [{batch_size}, {seq_len}] = {n_batches * batch_size * seq_len:,} tokens")

    reader = _SafetensorsReader(snap_dir)
    widx = _index_safetensors_weights(reader, num_layers, num_experts, tie_word_embeddings=dims["tie_word_embeddings"])
    e8_lut = load_e8_lut_gpu(codec, gpu_dev)
    Q_mats = build_twisted_q_matrices(gpu_dev)
    U2_raw, U3_raw = precompute_twisted_dictionaries(e8_lut, Q_mats)

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(text_cfg, trust_remote_code=True)
    model.eval()

    _load_submodule_from_safetensors(model.model.embed_tokens, "model.embed_tokens", reader, gpu_dev, torch.bfloat16)
    rot_mod = _submod(model.model, "rotary_emb")
    if rot_mod is not None:
        rot_cls = type(rot_mod)
        try:
            model.model.rotary_emb = rot_cls(config=text_cfg, device=gpu_dev)
        except TypeError:
            model.model.rotary_emb = rot_cls(config=text_cfg).to(gpu_dev)

    ple_layers_actual = [l for l in range(num_layers) if _submod(model.model.layers[l], "ple") is not None]
    ple_probe = ple_layers_actual[0] if ple_layers_actual else None
    last_ple_layer = ple_layers_actual[-1] if ple_layers_actual else -1
    qsa_probe = next(
        (l for l in range(num_layers) if _submod(model.model.layers[l], "self_attn") is not None and l != ple_probe),
        next((l for l in range(num_layers) if _submod(model.model.layers[l], "self_attn") is not None), None),
    )
    lin_probe = next((l for l in range(num_layers) if _submod(model.model.layers[l], "linear_attn") is not None and l != ple_probe), 0)
    stop_layer = max([p for p in (0, lin_probe, ple_probe, qsa_probe) if p is not None])

    h_store_dev = gpu_dev if keep_h_on_gpu else torch.device("cpu")
    captured_h: List[torch.Tensor] = []
    kw_linear: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []
    kw_ple: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []
    kw_qsa: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []

    def _strip_hidden(args_in: Tuple[Any, ...], kwargs_in: Dict[str, Any], target_dev: torch.device) -> Tuple[torch.Tensor, Tuple[Any, ...], Dict[str, Any]]:
        if len(args_in) > 0 and isinstance(args_in[0], torch.Tensor):
            h = args_in[0].detach().to(target_dev)
            rest_a = _move_tree(args_in[1:], target_dev)
            rest_k = {k: _move_tree(v, target_dev) for k, v in kwargs_in.items() if k != "hidden_states"}
        else:
            h = kwargs_in["hidden_states"].detach().to(target_dev)
            rest_a = _move_tree(args_in, target_dev)
            rest_k = {k: _move_tree(v, target_dev) for k, v in kwargs_in.items() if k != "hidden_states"}
        return h, rest_a, rest_k

    orig_layer_forwards = {}
    for l_p in range(stop_layer + 1):
        layer_m = model.model.layers[l_p]
        orig_layer_forwards[l_p] = layer_m.forward

        def make_spy(lid: int):
            def _spy(*args: Any, **kwargs: Any) -> Any:
                need_rec = (
                    lid == 0
                    or (lid == lin_probe and len(kw_linear) < 1)
                    or (ple_probe is not None and lid == ple_probe)
                    or (qsa_probe is not None and lid == qsa_probe and len(kw_qsa) < 1)
                )
                if need_rec:
                    # Keep PLE per-batch kwargs on CPU (only small input_ids differ; saves 0.3-2.0 GiB VRAM!),
                    # while kw_linear / kw_qsa ALWAYS reside on `h_store_dev` (even if qsa_probe == ple_probe)!
                    is_ple_only = (ple_probe is not None and lid == ple_probe and lid != 0)
                    tdev = torch.device("cpu") if is_ple_only else h_store_dev
                    h_c, ra, rk = _strip_hidden(args, kwargs, tdev)
                    if lid == 0:
                        captured_h.append(h_c)
                    if lid == lin_probe and len(kw_linear) < 1:
                        kw_linear.append((_move_tree(ra, h_store_dev), _move_tree(rk, h_store_dev)) if is_ple_only else (ra, rk))
                    if ple_probe is not None and lid == ple_probe:
                        kw_ple.append((ra, rk) if is_ple_only else (_move_tree(ra, torch.device("cpu")), _move_tree(rk, torch.device("cpu"))))
                    if qsa_probe is not None and lid == qsa_probe and len(kw_qsa) < 1:
                        kw_qsa.append((_move_tree(ra, h_store_dev), _move_tree(rk, h_store_dev)) if is_ple_only else (ra, rk))
                if lid == stop_layer:
                    raise _SpyStop()
                return args[0] if len(args) > 0 else kwargs["hidden_states"]
            return _spy

        layer_m.forward = make_spy(l_p)

    for ids_cpu in batches:
        try:
            model.model(input_ids=ids_cpu.to(gpu_dev), use_cache=False)
        except _SpyStop:
            pass

    for l_p, orig_fn in orig_layer_forwards.items():
        model.model.layers[l_p].forward = orig_fn
    _unload_submodule_to_meta(model.model.embed_tokens)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(
        f"[Stage 1/streaming] Captured {len(captured_h)} exact batches on {h_store_dev} "
        f"(shape={tuple(captured_h[0].shape)}, size={sum(x.numel()*x.element_size() for x in captured_h)/(1024**2):.1f} MiB)"
    )

    out_paths, writers = _open_apex_writers(
        codec, out_dir, codec_names, widx["qw4_flags"], d_model, num_layers, vocab_size, num_experts, moe_top_k
    )
    anchor_x_all: List[torch.Tensor] = []
    anchor_y_all: List[torch.Tensor] = []
    anchor_tids_all: List[torch.Tensor] = []
    anchor_tw_all: List[torch.Tensor] = []
    layer_saw_teacher_gate: List[bool] = [False] * num_layers
    pack_workers = _default_pack_workers()

    try:
        with ThreadPoolExecutor(max_workers=1) as dense_pool, \
             ThreadPoolExecutor(max_workers=pack_workers) as pack_pool, \
             ThreadPoolExecutor(max_workers=1) as write_pool:
            print(f"[Stage 1/streaming] Writing {len(widx['root_items'])} root tensors (embed_tokens & lm_head = RAW_FP16)...")
            _write_root_tensors(reader, widx, writers)

            prev_wf: Optional[Future] = None
            for l in range(num_layers):
                layer_m = model.model.layers[l]
                is_ple = _submod(layer_m, "ple") is not None
                is_qsa = _submod(layer_m, "self_attn") is not None
                cpu_subs = ("ple.ple_embedding",) if is_ple else ()

                _load_submodule_from_safetensors(
                    layer_m, f"model.layers.{l}", reader, gpu_dev, torch.bfloat16,
                    cpu_subprefixes=cpu_subs, text_cfg=text_cfg, layer_idx=l,
                )
                if is_ple:
                    install_ple_cpu_bridge(layer_m.ple, gpu_dev)

                dense_diag_h: Dict[Tuple[int, int], torch.Tensor] = {}
                dense_counts: Dict[Tuple[int, int], int] = defaultdict(int)
                shared_diag_h: Dict[Tuple[int, int], torch.Tensor] = {}
                shared_counts: Dict[Tuple[int, int], int] = defaultdict(int)
                h_gu_gpu = torch.zeros((d_model, d_model), dtype=torch.float32, device=gpu_dev)
                h_gu_diag_gpu = torch.zeros((num_experts, d_model), dtype=torch.float32, device=gpu_dev)
                h_dn_gpu = torch.zeros((num_experts, moe_inter, moe_inter), dtype=torch.float32, device=gpu_dev)
                exp_cnt_gpu = torch.zeros((num_experts,), dtype=torch.int64, device=gpu_dev)
                gu_tok_total = 0
                anc_x_l: List[List[torch.Tensor]] = [[]]
                anc_y_l: List[List[torch.Tensor]] = [[]]
                anc_tids_l: List[List[torch.Tensor]] = [[]]
                anc_tw_l: List[List[torch.Tensor]] = [[]]
                anc_cnt_l = [0]
                pending_l: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
                last_gate_l: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None]

                hooks = _register_layer_calib_hooks(layer_m, l, dense_diag_h, dense_counts, shared_diag_h, shared_counts)
                mlp = _submod(layer_m, "mlp")
                w_gu_mod: Optional[torch.Tensor] = None
                if mlp is not None:
                    w_gu_mod = _extract_expert_gate_up_weight(mlp.experts, num_experts, d_model)

                    def _gate_hk(_m: Any, _ins: Tuple[Any, ...], out_v: Any) -> None:
                        tup = _try_extract_teacher_gate_tuple(out_v, moe_top_k)
                        last_gate_l[0] = tup
                        if tup is not None:
                            layer_saw_teacher_gate[l] = True

                    hooks.append(mlp.gate.register_forward_hook(_gate_hk))

                    def _mlp_hk(_m: Any, ins: Tuple[Any, ...], out_v: Any) -> None:
                        nonlocal gu_tok_total
                        assert w_gu_mod is not None
                        x_raw = ins[0].detach().reshape(-1, d_model)
                        yf = (out_v[0] if isinstance(out_v, tuple) else out_v).detach().reshape(-1, d_model)
                        nt, added = _accumulate_layer_mlp_hessians_gpu(
                            x_raw, yf, mlp.gate.weight, w_gu_mod,
                            moe_top_k, moe_inter,
                            h_gu_gpu, h_gu_diag_gpu, h_dn_gpu, exp_cnt_gpu,
                            pending_l, 0, anc_cnt_l[0],
                            anchor_per_batch, anchor_tokens_per_layer,
                            teacher_gate_tuple=last_gate_l[0],
                        )
                        gu_tok_total += nt
                        anc_cnt_l[0] += added
                        last_gate_l[0] = None

                    hooks.append(mlp.register_forward_hook(_mlp_hk))

                kw_src = kw_ple if (is_ple and kw_ple) else (kw_qsa if (is_qsa and kw_qsa) else kw_linear)
                kw_on_cpu = is_ple or (not keep_h_on_gpu)
                for bi in range(len(captured_h)):
                    h_gpu = captured_h[bi] if keep_h_on_gpu else captured_h[bi].to(gpu_dev)
                    ra, rk = kw_src[bi] if len(kw_src) == len(captured_h) else kw_src[0]
                    ra_g = _move_tree(ra, gpu_dev) if kw_on_cpu else ra
                    rk_g = _move_tree(rk, gpu_dev) if kw_on_cpu else rk
                    out_l = layer_m(h_gpu, *ra_g, **rk_g)
                    h_next = out_l[0] if isinstance(out_l, tuple) else out_l
                    captured_h[bi] = h_next.detach() if keep_h_on_gpu else h_next.detach().cpu()
                    _flush_pending_anchors_to_cpu(pending_l, anc_x_l, anc_y_l, anc_tids_l, anc_tw_l)
                    del out_l, h_next

                for hk in hooks:
                    hk.remove()
                # Preserve already-GPU-resident 3D MoE experts across unload (eliminates 60 GiB redundant disk/PCIe I/O!)
                preloaded_exp: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                mlp_u = _submod(layer_m, "mlp")
                if mlp_u is not None:
                    ex_u = _submod(mlp_u, "experts")
                    w_gu_p = _submod(ex_u, "gate_up_proj") if ex_u is not None else None
                    w_dn_p = _submod(ex_u, "down_proj") if ex_u is not None else None
                    if (
                        isinstance(w_gu_p, (torch.nn.Parameter, torch.Tensor))
                        and isinstance(w_dn_p, (torch.nn.Parameter, torch.Tensor))
                        and w_gu_p.ndim == 3 and w_dn_p.ndim == 3
                        and int(w_gu_p.shape[0]) == num_experts and int(w_dn_p.shape[0]) == num_experts
                    ):
                        preloaded_exp = (w_gu_p.detach(), w_dn_p.detach())
                del hooks, w_gu_mod
                _unload_submodule_to_meta(layer_m)
                if l == last_ple_layer and kw_ple:
                    kw_ple.clear()
                if is_ple:
                    gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                exp_cnt_cpu = exp_cnt_gpu.cpu()
                H_gu_n, H_gd_n, H_dn_n = _normalize_layer_hessians(
                    h_gu_gpu, h_gu_diag_gpu, h_dn_gpu, float(gu_tok_total), exp_cnt_cpu
                )
                del h_gu_gpu, h_gu_diag_gpu, h_dn_gpu, exp_cnt_gpu

                dense_rms_l = _diag_sums_to_rms(dense_diag_h, dense_counts)
                shared_rms_l = _diag_sums_to_rms(shared_diag_h, shared_counts)
                del dense_diag_h, shared_diag_h

                x_cat = torch.cat(anc_x_l[0], dim=0) if anc_x_l[0] else torch.empty(0, d_model, dtype=torch.float16)
                y_cat = torch.cat(anc_y_l[0], dim=0) if anc_y_l[0] else torch.empty(0, d_model, dtype=torch.float16)
                tids_cat = torch.cat(anc_tids_l[0], dim=0) if anc_tids_l[0] else torch.empty(0, moe_top_k, dtype=torch.int16)
                tw_cat = torch.cat(anc_tw_l[0], dim=0) if anc_tw_l[0] else torch.empty(0, moe_top_k, dtype=torch.float16)
                anchor_x_all.append(x_cat)
                anchor_y_all.append(y_cat)
                anchor_tids_all.append(tids_cat)
                anchor_tw_all.append(tw_cat)

                prev_wf = _pack_single_layer_apex(
                    l, num_layers, d_model, num_experts, moe_top_k, moe_inter,
                    codec, reader, widx, writers, codec_names, e8_lut, U2_raw, U3_raw,
                    dense_rms_l, shared_rms_l, H_gu_n, H_gd_n, H_dn_n, exp_cnt_cpu,
                    x_cat, tids_cat, tw_cat, align_routers and layer_saw_teacher_gate[l],
                    expert_batch, beam_k, damp_frac, dense_pool, pack_pool, write_pool, prev_wf, gpu_dev,
                    preloaded_experts=preloaded_exp, max_fb_energy=max_fb_energy,
                )
                del preloaded_exp, H_gu_n, H_gd_n, H_dn_n
                reader.clear_handles()
            if prev_wf is not None:
                prev_wf.result()

        for w in writers.values():
            w.commit()
    except BaseException:
        for w in writers.values():
            w.abort()
        raise

    norm_mod = _submod(model.model, "norm")
    if norm_mod is not None:
        _load_submodule_from_safetensors(norm_mod, "model.norm", reader, gpu_dev, torch.bfloat16)
    hc_mixer = _submod(model.model, "hyper_connection_mixer")
    if hc_mixer is not None:
        _load_submodule_from_safetensors(hc_mixer, "model.hyper_connection_mixer", reader, gpu_dev, torch.bfloat16)
    lm_fb = {"weight": "model.embed_tokens.weight"} if dims["tie_word_embeddings"] else None
    _load_submodule_from_safetensors(model.lm_head, "lm_head", reader, gpu_dev, torch.bfloat16, fallback_weight_map=lm_fb)

    distill_ids: List[torch.Tensor] = []
    distill_probs: List[torch.Tensor] = []
    distill_h_pre: List[torch.Tensor] = []
    distill_collected = 0
    for bi in range(len(captured_h)):
        if distill_collected >= distill_logit_positions:
            break
        h_fin = captured_h[bi].to(gpu_dev)
        if hc_mixer is not None and (h_fin.ndim == 4 or h_fin.shape[-1] != d_model):
            hc_out = hc_mixer(h_fin)
            h_fin = hc_out[0] if isinstance(hc_out, tuple) else hc_out
        if int(h_fin.shape[-1]) != d_model:
            raise RuntimeError(f"Post-mixer hidden dim mismatch: got {tuple(h_fin.shape)}, expected last dim {d_model}")
        h_flat = h_fin.reshape(-1, d_model)
        distill_collected += _collect_distill_top128_chunk(
            h_flat, model.lm_head, vocab_size,
            min(distill_per_batch, distill_logit_positions - distill_collected),
            None, distill_ids, distill_probs, distill_h_pre, norm_mod=norm_mod,
        )
        del h_fin, h_flat

    _save_distill_cache(
        cache_dir, dims, anchor_x_all, anchor_y_all, anchor_tids_all, anchor_tw_all,
        layer_saw_teacher_gate, distill_ids, distill_probs, distill_h_pre,
    )

    del model, captured_h, kw_linear, kw_ple, kw_qsa
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    _verify_qw4_outputs(codec, out_paths, "Stage 1/streaming")
    print(f"[Stage 1/streaming] COMPLETE in {(time.perf_counter() - t0) / 60.0:.2f} min!")
    return out_paths


# =============================================================================
# 6. Shared Synthetic Mini-Qwen4 Builder (DRY for stage1 & stage2a --self-test!)
# =============================================================================

def _det_bf16_mat(shape: Tuple[int, ...], scale: float = 0.05) -> torch.Tensor:
    n = 1
    for s in shape:
        n *= s
    return (torch.sin(torch.arange(n, dtype=torch.float32) * 0.13 + len(shape)) * scale).reshape(shape).to(torch.bfloat16)


def _build_synthetic_mini_qwen4_safetensors(
    snap_dir: str,
    D: int = 512,
    V: int = 64,
    L: int = 2,
    E: int = 4,
    inter: int = 512,
) -> Dict[str, torch.Tensor]:
    """Single-source deterministic mini-Qwen4 safetensors generator (includes shared_expert + shared_expert_gate!)."""
    from safetensors.torch import save_file
    os.makedirs(snap_dir, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _det_bf16_mat((V, D)),
        "model.norm.weight": torch.zeros(D, dtype=torch.float32),
        "lm_head.weight": _det_bf16_mat((V, D)),
    }
    for l in range(L):
        pfx = f"model.layers.{l}"
        tensors[f"{pfx}.input_layernorm.weight"] = torch.zeros(D, dtype=torch.float32)
        tensors[f"{pfx}.post_attention_layernorm.weight"] = torch.zeros(D, dtype=torch.float32)
        tensors[f"{pfx}.self_attn.q_proj.weight"] = _det_bf16_mat((D, D))
        tensors[f"{pfx}.self_attn.k_proj.weight"] = _det_bf16_mat((D // 2, D))
        tensors[f"{pfx}.self_attn.v_proj.weight"] = _det_bf16_mat((D // 2, D))
        tensors[f"{pfx}.self_attn.o_proj.weight"] = _det_bf16_mat((D, D))
        tensors[f"{pfx}.mlp.gate.weight"] = _det_bf16_mat((E, D))
        tensors[f"{pfx}.mlp.shared_expert_gate.weight"] = _det_bf16_mat((1, D), 0.1)
        tensors[f"{pfx}.mlp.shared_expert.gate_proj.weight"] = _det_bf16_mat((inter, D))
        tensors[f"{pfx}.mlp.shared_expert.up_proj.weight"] = _det_bf16_mat((inter, D))
        tensors[f"{pfx}.mlp.shared_expert.down_proj.weight"] = _det_bf16_mat((D, inter))
        tensors[f"{pfx}.mlp.experts.gate_up_proj"] = _det_bf16_mat((E, 2 * inter, D))
        tensors[f"{pfx}.mlp.experts.down_proj"] = _det_bf16_mat((E, D, inter))
    save_file(tensors, os.path.join(snap_dir, "model.safetensors"))
    return tensors


@torch.no_grad()
def run_stage1_self_test(lib_path: Optional[str] = None) -> None:
    import tempfile

    codec = ScarCodecLib(lib_path)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    verify_gpu_math_against_c11(codec, device)

    M = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    M = 0.5 * (M + M.T)
    assert torch.equal(unpack_sym_triu(pack_sym_triu(M), 4), M)

    with tempfile.TemporaryDirectory() as td:
        snap = os.path.join(td, "snap")
        out_dir = os.path.join(td, "out")
        D, V, L, E, inter, K = 512, 64, 2, 4, 512, 2
        tensors = _build_synthetic_mini_qwen4_safetensors(snap, D=D, V=V, L=L, E=E, inter=inter)

        reader = _SafetensorsReader(snap)
        widx = _index_safetensors_weights(reader, L, E)
        e8_lut = load_e8_lut_gpu(codec, device)
        Q_mats = build_twisted_q_matrices(device)
        U2_raw, U3_raw = precompute_twisted_dictionaries(e8_lut, Q_mats)
        out_paths, writers = _open_apex_writers(
            codec, out_dir, ("triple-e8", "race4-e8", "int4"), widx["qw4_flags"], D, L, V, E, K
        )
        with ThreadPoolExecutor(max_workers=1) as d_pool, \
             ThreadPoolExecutor(max_workers=2) as p_pool, \
             ThreadPoolExecutor(max_workers=1) as w_pool:
            _write_root_tensors(reader, widx, writers)
            prev_wf: Optional[Future] = None
            for l in range(L):
                x_a = _det_bf16_mat((64, D), 0.2).to(torch.float16)
                z = x_a.to(torch.float32) @ tensors[f"model.layers.{l}.mlp.gate.weight"].to(torch.float32).T
                tw_a, tids_a = moe_route_topk_tsallis15_gpu(z, K)
                h_dn_packed = pack_sym_triu(torch.eye(inter, dtype=torch.float32).unsqueeze(0).expand(E, inter, inter).clone())
                prev_wf = _pack_single_layer_apex(
                    l, L, D, E, K, inter, codec, reader, widx, writers, ("triple-e8", "race4-e8", "int4"),
                    e8_lut, U2_raw, U3_raw, {}, {},
                    torch.eye(D, dtype=torch.float32),
                    torch.ones((E, D), dtype=torch.float32),
                    h_dn_packed,
                    torch.full((E,), 64, dtype=torch.int64),
                    x_a, tids_a.to(torch.int16), tw_a.to(torch.float16),
                    False, 2, 16, 0.01, d_pool, p_pool, w_pool, prev_wf, device,
                )
            if prev_wf is not None:
                prev_wf.result()
        for w in writers.values():
            w.commit()
        for p in out_paths.values():
            info = codec.verify_qw4_file(p, verify_crc=True)
            assert info["num_layers"] == L and info["d_model"] == D
        # Also verify pure `--codecs int4` (`any_twisted == False`) branch explicitly!
        int4_dir = os.path.join(td, "out_int4_only")
        p_i4, w_i4 = _open_apex_writers(codec, int4_dir, ("int4",), widx["qw4_flags"], D, 1, V, E, K)
        with ThreadPoolExecutor(max_workers=1) as d_pool, \
             ThreadPoolExecutor(max_workers=2) as p_pool, \
             ThreadPoolExecutor(max_workers=1) as w_pool:
            _write_root_tensors(reader, widx, w_i4)
            x_a = _det_bf16_mat((64, D), 0.2).to(torch.float16)
            z = x_a.to(torch.float32) @ tensors["model.layers.0.mlp.gate.weight"].to(torch.float32).T
            tw_a, tids_a = moe_route_topk_tsallis15_gpu(z, K)
            wf_i4 = _pack_single_layer_apex(
                0, 1, D, E, K, inter, codec, reader, widx, w_i4, ("int4",),
                e8_lut, U2_raw, U3_raw, {}, {},
                torch.eye(D, dtype=torch.float32), torch.ones((E, D), dtype=torch.float32),
                pack_sym_triu(torch.eye(inter, dtype=torch.float32).unsqueeze(0).expand(E, inter, inter).clone()),
                torch.full((E,), 64, dtype=torch.int64),
                x_a, tids_a.to(torch.int16), tw_a.to(torch.float16),
                False, 2, 16, 0.01, d_pool, p_pool, w_pool, None, device,
            )
            wf_i4.result()
        for w in w_i4.values():
            w.commit()
        assert codec.verify_qw4_file(p_i4["int4"], verify_crc=True)["num_layers"] == 1
    print("[stage1_convert_apex] --self-test PASS (Triple-E8 + Race4-E8 + INT4-only, 3-Way Pipelined Sealing, Law-1 CRC32 OK!)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Colab A100/G4 Stage-1 Sovereign Apex Twisted-E8 Converter")
    ap.add_argument("--self-test", action="store_true", help="Run GPU/C11 parity & synthetic E2E self-test")
    ap.add_argument("--mode", default="auto", choices=["auto", "full", "streaming"])
    ap.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--out-dir", default="/content/apex_out")
    ap.add_argument("--cache-dir", default="/content/stage1_distill_cache")
    ap.add_argument("--drive-dir", default="", help="Optional Google Drive dir to copy verified outputs + distill cache")
    ap.add_argument("--purge-hf-cache", action="store_true", help="Free ~114 GiB HF+Xet cache after CRC32 verify & before Drive copy")
    ap.add_argument("--codecs", default="triple-e8,race4-e8", help="Comma-separated: triple-e8,race4-e8,dual-e8,int4")
    ap.add_argument("--calib-tokens", type=int, default=0, help="0 = auto (262144 in full, 65536 in streaming)")
    ap.add_argument("--seq-len", type=int, default=0, help="0 = auto (2048 in full, 1024 in streaming)")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--expert-batch", type=int, default=0, help="0 = auto (64 on >=70 GiB VRAM, 32 on >=36 GiB, 16 otherwise)")
    ap.add_argument("--anchor-tokens-per-layer", type=int, default=4096, help="Uniformly sampled anchors per layer for Stage 2A")
    ap.add_argument("--align-routers", action="store_true", help="Opt-in margin-guarded Top-K Tsallis-1.5 router alignment")
    ap.add_argument("--beam-k", type=int, default=16)
    ap.add_argument("--damp-frac", type=float, default=0.15, help="Baseline Ledoit-Wolf LDLQ damping (default 0.15)")
    ap.add_argument("--max-fb-energy", type=float, default=0.50, help="Hard ceiling on max_j ||L_{>j,j}||_2^2 (0=off)")
    ap.add_argument("--hf-dataset", default="auto", choices=["auto", "offline"])
    ap.add_argument("--lib-path", default=None)
    args = ap.parse_args()

    # Process-wide zero-autograd enforcement (covers background worker threads too!)
    torch.set_grad_enabled(False)

    # Cap C11 internal pthread count BEFORE loading libscar_codec so dense_pool + pack_pool + main never oversubscribe!
    ncpu = os.cpu_count() or 4
    pack_w = _default_pack_workers()
    os.environ.setdefault("SCAR_NUM_THREADS", str(max(2, ncpu - pack_w - 2)))

    if args.self_test:
        run_stage1_self_test(args.lib_path)
        return

    # Fail-closed CLI & Drive mount validation BEFORE downloading 106 GiB teacher!
    if args.drive_dir:
        verify_drive_mount(args.drive_dir, tag="Stage 1")
    if os.path.realpath(args.out_dir).startswith("/content/drive"):
        print(f"[Stage 1] WARNING: --out-dir '{args.out_dir}' is on DriveFS FUSE; write to local /content/apex_out and use --drive-dir for backup!")
    codec_names = _validate_and_dedup_codecs([c.strip() for c in args.codecs.split(",") if c.strip()])
    if not (1 <= args.beam_k <= 241):
        raise ValueError(f"--beam-k must be in [1, 241], got {args.beam_k}")
    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.calib_tokens < 0:
        raise ValueError(f"--calib-tokens must be >= 0, got {args.calib_tokens}")
    if args.seq_len < 0:
        raise ValueError(f"--seq-len must be >= 0, got {args.seq_len}")
    if args.expert_batch < 0:
        raise ValueError(f"--expert-batch must be >= 0, got {args.expert_batch}")
    if args.anchor_tokens_per_layer < 0:
        raise ValueError(f"--anchor-tokens-per-layer must be >= 0, got {args.anchor_tokens_per_layer}")
    if not math.isfinite(args.damp_frac) or args.damp_frac <= 0.0:
        raise ValueError(f"--damp-frac must be finite and > 0, got {args.damp_frac}")
    if not math.isfinite(args.max_fb_energy) or args.max_fb_energy < 0.0:
        raise ValueError(f"--max-fb-energy must be finite and >= 0, got {args.max_fb_energy}")

    gpu_name, vram_gib, ram_gib, disk_gib = detect_hardware_gb()
    mode = resolve_execution_mode(args.mode, vram_gib, ram_gib)
    calib_tokens = args.calib_tokens if args.calib_tokens > 0 else (262144 if mode == "full" else 65536)
    seq_len = args.seq_len if args.seq_len > 0 else (2048 if mode == "full" else 1024)
    expert_batch = resolve_expert_batch(args.expert_batch, vram_gib)
    print(
        f"[Stage 1] Hardware: GPU={gpu_name} ({vram_gib:.1f} GiB VRAM) | "
        f"RAM={ram_gib:.1f} GiB | Free Disk={disk_gib:.1f} GiB | Mode={mode} | "
        f"codecs={codec_names} | calib_tokens={calib_tokens:,} (seq_len={seq_len}) | "
        f"expert_batch={expert_batch} | damp_frac={args.damp_frac} | max_fb_energy={args.max_fb_energy} | "
        f"SCAR_NUM_THREADS={os.environ.get('SCAR_NUM_THREADS')}"
    )
    min_out_gib = 18.0 * len(codec_names)
    if disk_gib < min_out_gib:
        raise RuntimeError(
            f"Insufficient free disk ({disk_gib:.1f} GiB < {min_out_gib:.1f} GiB needed for {codec_names})!"
        )
    if disk_gib < 160.0 and len(codec_names) > 1:
        print(
            f"[Stage 1] WARNING: Free disk {disk_gib:.1f} GiB < 160 GiB with {len(codec_names)} codecs; "
            f"if downloading fresh on a 167 GiB A100-40GB disk, prefer 1 codec per run (`--codecs triple-e8 --purge-hf-cache`)!"
        )
    elif disk_gib < 150.0 and not args.purge_hf_cache:
        print(f"[Stage 1] WARNING: Free disk {disk_gib:.1f} GiB < 150 GiB; consider passing --purge-hf-cache!")

    codec = ScarCodecLib(args.lib_path)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    verify_gpu_math_against_c11(codec, dev)

    if mode == "full":
        out_paths = run_stage1_full_mode(
            codec, args.model_id, args.out_dir, args.cache_dir, codec_names,
            calib_tokens, seq_len, args.batch_size, expert_batch, args.beam_k, args.damp_frac,
            args.hf_dataset, anchor_tokens_per_layer=args.anchor_tokens_per_layer,
            align_routers=args.align_routers, max_fb_energy=args.max_fb_energy,
        )
    else:
        out_paths = run_stage1_streaming_mode(
            codec, args.model_id, args.out_dir, args.cache_dir, codec_names,
            calib_tokens, seq_len, args.batch_size, expert_batch, args.beam_k, args.damp_frac,
            args.hf_dataset, anchor_tokens_per_layer=args.anchor_tokens_per_layer,
            align_routers=args.align_routers, max_fb_energy=args.max_fb_energy,
        )

    if args.purge_hf_cache:
        purge_hf_hub_cache(tag="Stage 1")

    if args.drive_dir:
        backup_targets = list(out_paths.values())
        if os.path.isdir(args.cache_dir):
            backup_targets.append(args.cache_dir)
        backup_files_to_drive(backup_targets, args.drive_dir, tag="Stage 1")


if __name__ == "__main__":
    main()

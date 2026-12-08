# Legacy Historical Archive (`legacy/`)

> **FROZEN ARCHIVE — SUPERSEDED 100% BY [`../native/`](../native/)**

This directory preserves the historical Python / PyTorch / NumPy / WebGPU research prototypes (`v0.4`–`v11.2`, `ScarCodec v6.5`), training scripts, tests, documentation, and pre-v9 artifacts from the exploratory phases of **Mixture of Scars (MoS)** and **Scar-Cache (SCache O(1))**.

Per [`AGENTS.md`](../AGENTS.md), **all active development, training, inference, scientific compression, and evaluation run exclusively on the 100% sovereign native stack in [`native/`](../native/)** (`C11 SIMD`, `Apple Metal Zero-Copy`, `NVIDIA CUDA 80GB C++20/PTX/WMMA`), with zero Python, PyTorch, NumPy, or autograd dependencies.

## Archived Contents
- `packages/` — Legacy Python packages (`scar_cache`, `scar_codec`, `scar_field`, `scar_lean`, `scar_native`, `mixture_of_scars`).
- `scripts/`, `tests/`, `adversarial/`, `examples/` — Legacy Python runners, benchmarks, and pytest suites.
- `data/` — Legacy PointScar v1 synthetic manifold targets (`pointscar_v1_manifold_targets.{json,npz}`).
- `docs/` — Historical v2–v11.2 architecture/benchmark markdown reports (superseded by `native/ROADMAP.md` and `docs/PLANO_MIGRACAO_NATIVA_TITAN.md`).
- `artifacts/` — Legacy pre-v9 experiment logs and checkpoints.
- `pyproject.toml`, `uv.lock` — Historical Python packaging manifests.

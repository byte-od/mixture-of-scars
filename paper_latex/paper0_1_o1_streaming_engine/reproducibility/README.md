# Paper 0.1 — Single-Command Artifact Evaluation & Reproducibility Suite

This directory reproduces **every number, table, ablation, and vector figure** in:

> **Constant-RAM $O(1)$ Continuous Streaming Memory with Biorthogonal Associative Recall and Memory-Mapped Cartridge Spillover**
> Julio Cesar Reis Filho (ORCID `0009-0002-0030-5296`), Independent Researcher / Byte-OD — DOI: `10.5281/zenodo.25308166`

## 1. Prerequisites

- **C11 compiler** (`clang` or `gcc` with `-std=c11 -O3 -ffp-contract=off`) and `make`
- **Native library** `native/build/libscar_codec.{dylib,so}` (automatically built by `Makefile` if absent; zero third-party C dependencies beyond standard OS math/libc)
- **Python 3.10+ & `uv`** (used strictly inside `reproducibility/` for SHA-256 dataset verification, Python baseline competitors — Frequent Directions, Vitter Reservoir, Isolation Forest — and vector PDF figure generation; zero Python exists inside `native/`)

Reference host used for the manuscript numbers:
- Apple M2 (8-core arm64), 16 GiB RAM, Darwin 27.0.0 (macOS APFS NVMe), Apple clang 21.0.0.

## 2. Single-Command Reproduction

From `paper_latex/paper0_1_o1_streaming_engine/reproducibility/`:

```bash
make reproduce
```

This executes four deterministic stages:
1. `make data` — runs `download_streaming_datasets.py`, fetching and strictly verifying pinned SHA-256 checksums across all 22 public files (63.83 MiB: SMD `machine-1-1`/`2-1`/`3-2`, SKAB `valve1`/`valve2`/`other`, NAB CloudWatch & Machine Temperature + `combined_windows.json`, PhysioNet EEG `S001R04`, MIT-BIH 119, NASA Space Shuttle, and EarthScope 2024 Noto) into `out/manifest_streaming.tsv`. Every file includes an official upstream HTTPS URL so `make reproduce` succeeds from a fresh clone.
2. `make native` — compiles `bench_paper01_native.c` with `-std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror`, links directly against `native/build/libscar_codec`, and runs all 7 native C11 experiments (`Exp 1`, `Exp 1b`, `Exp 2`, `Exp 3`, `Exp 4`, `Exp 5`, `Exp 6`, `Exp 7`).
3. `make competitors` — runs `bench_paper01_competitors.py` via `uv run` on the exact same streams, labels, and 50% channel masks to evaluate Frequent Directions (Liberty 2013), Causal EWMA Z-Score, Surprise-Gated NN-Proto, Vitter Reservoir Sampling (25 trials), Causal Isolation Forest (`scikit-learn`), and Fixed FIFO Ring.
4. `make figures` — runs `generate_paper01_figures.py` reading strictly from `out/*.tsv` to produce all four vector PDFs in `../figures/` (and high-DPI PNG previews in `out/fig_previews/`).

To verify existing local datasets without network access:
```bash
python3 download_streaming_datasets.py --verify-only
```

## 3. Exact Output-to-Manuscript Mapping

| Generated File | Manuscript Element | Description |
| :--- | :--- | :--- |
| `out/manifest_streaming.tsv` | Table 2 / Appendix A | SHA-256 provenance of all 22 public files (63.83 MiB) |
| `out/exp1_horizon_rss.tsv` | Table 3 & Fig. 1(a–c) | $T=10^4 \to 10^7$ (2.38 GiB / 2.56 GB) constant arena/RSS, tail latency, early-fault retention |
| `out/exp1b_uscar_spillover.tsv` | Section 5.1 & Fig. 1(c) | Tier-1 RAM ($M=12$, 30,656 B / 29.9 KiB) $\to$ Tier-2 `.uscar v2` online RRR spillover (18/18 verified evicted Walsh faults) |
| `out/exp2_scale_adversarial.tsv` | Table 7 & Fig. 3(c) | 400-decade $2^E$ equivariance ($10^{-300}\dots 10^{100}$), post-burst relax, anti-DC, IEEE-754 poisoning |
| `out/exp3_uscar_scaling_wipe.tsv` | Table 6 & Fig. 3(a–b) | `.uscar v2` `mmap` scaling ($N=16\dots 4096$, uniform $r_{\mathrm{eff}}=4$), true Primal ($n=64$) vs. Dual ($n=4$) mint, RAM `0x00` wipe vs. `fsync` vs. `F_FULLFSYNC` |
| `out/exp3_law1_tamper.tsv` | Section 5.3 | Fail-closed Law-1 adversarial container tampering suite (6/6 rejected) |
| `out/exp4_public_streams_native.tsv` | Tables 4–5 & Fig. 2 | Native C11 latency, bytes, and retrospective partial-cue recall across 14 public streams |
| `out/competitors_anomaly_detection.tsv` | Table 4 & Fig. 2(a) | Strictly causal AUROC / PR-AUC (AP) / F1 vs. EWMA, Frequent Directions, Isolation Forest (disjoint prefix split) |
| `out/competitors_partial_recall.tsv` | Table 5 & Fig. 2(b) | 50%-masked unobserved-channel recall vs. FD, NN-Proto, Reservoir, FIFO |
| `out/exp5_c11_ablation.tsv` | Table 8 & Fig. 4(a) | 8-variant real C11 component & threshold ablation across 4 public streams |
| `out/exp6_arena_scaling_grid.tsv` | Fig. 4(b) & Section 6.2 | $(C, M)$ arena size, calm vs. anomaly ingest & recall latency grid ($C \in [8,256]$, $M \in [16,128]$) |
| `out/exp7_bus_o1_horizon.tsv` | Section 5.1 | `ScarBusStateO1` multi-window byte-stream invariance ($\Delta = 0$ B up to 65,536 B) |

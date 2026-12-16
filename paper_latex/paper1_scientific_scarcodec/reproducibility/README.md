# Paper 1 Artifact Evaluation & Reproducibility Harness

This directory provides a self-contained, path-independent reproduction suite for **Paper 1** (*Self-Contained Scientific Array Compression with O(1) Row-Strip Access, Built-In Bitmask Isolation, and Oblique Pre-Conditioning Across 25 Public Physical Archives (1992--2026)*).

All native compression, parsing, DSP, and GPU kernels live strictly in [`../../../native/`](../../../native/) with **zero third-party runtime dependencies** (linking only standard OS/GPU libraries). External market competitors (`ZFP 1.0.1`, `SZ3 3.4.0`, `SPERR 0.8.5`, `C-Blosc2 3.6.1`) and Matplotlib plotting scripts are strictly isolated inside this directory.

## Quick Reproduction (Fresh-Clone Order)

```bash
# 1. Download (if missing) and FIPS 180-4 SHA-256 verify all 25 public physical archives (82.85 MB SI)
python3 download_archives.py

# 2. Build the native C11/SIMD (and Apple Metal Zero-Copy on macOS) libraries & run verification gates
make -C ../../../native all
make -C ../../../native -f Makefile.physics clean gates

# 3. Run the full single-commit reproduction (native C11 + ablation + multi-run timings + external baselines + vector PDF figures)
#    Using uv (recommended) or any Python 3.11+ virtualenv with requirements.txt installed:
uv run --with-requirements requirements.txt make reproduce
```

## Outputs (`out/`)
- `out/native_v3_results.tsv`, `out/competitors_v3.tsv` — Modern Era v3 (2021--2026) iso-ratio, strict $L_\infty$, 40 Hz seismic STA/LTA, LIGO `Behrens--Scharf` pre-compression ceilings & merger cosines, and LIGO `float64` strain.
- `out/native_v2_results.tsv`, `out/competitors_v2.tsv` — Classic / Legacy v2 (1992--2016) iso-ratio, strict $L_\infty$, `GW150914` H1/L1 raw vs. post-conditioning recovery, and controlled 18-decade `[32x77]` competitor comparison.
- `out/raw_nan_native.tsv`, `out/raw_nan_competitors.tsv` — All 5/5 raw-`NaN` observatory FITS archives (`Spitzer`, `Bolocam`, `JWST 2D`, `JWST 3D`, `eROSITA DR1`) including finite-pixel RMSE (`fin_rmse`) and `SPERR` subprocess `SIGABRT` verification.
- `out/ablation_c11.tsv` — 6-step C11 component ablation ladder across 4 real observatory archives + bilateral $2^E$ ablation on the controlled 18-decade `[32x77]` matrix.
- `out/timing_stats.tsv`, `out/seek_competitors.tsv`, `cuda_recorded_results.tsv` — Multi-run timing statistics (`warmups`, `repeats`, `median`, `iqr`, `min`, `max`) covering CPU 1T/8T, Apple Metal Zero-Copy (matched `k_spec=4` and `k_spec=8`), recorded H100/L4 CUDA kernel-only measurements, pure-C `libzfp 1.0.1` (`4x4`, equal-element `4x16`, `1x64`), `SZ3`/`SPERR` full-chunk & Zarr-tiled sub-chunks, and `.uscar v2` RAM `mmap` `0x00` erasure.
- `out/scache_results.tsv` — Transparent $\mathcal{O}(1)$ `SCache` evaluation (`delta_bytes = 0`, exact logical persistent / total arena bytes) vs. `Frequent Directions SVD` and an equal-slot surprise-gated nearest-prototype reservoir across PhysioNet EEG (both high-surprise and unbiased uniform-stride), MIT-BIH 119 (444 PVCs), and NASA Space Shuttle Class-5 (809 faults).
- `../figures/fig{1..4}_*.pdf` — Vector PDF figures (TrueType FontType 42) generated directly from `out/*.tsv`, `cuda_recorded_results.tsv`, and `out/fig_dumps/*.f32` (runs cleanly on both macOS and Linux).

# Mixture of Scars (MoS) · Scar-Cache (SCache O(1)) · Sovereign Native Stack (`native/`)

**100% Sovereign Native C11/SIMD, Apple Metal Zero-Copy & NVIDIA CUDA 80GB C++20/PTX/WMMA Ecosystem** — Zero Python, Zero PyTorch, Zero NumPy, Zero Autograd, Zero KV-Cache $\mathcal{O}(T)$, Zero Gaussian Initialization, Zero External Libraries.

[![Sovereign Native CI](https://github.com/byte-od/mixture-of-scars/actions/workflows/native_ci.yml/badge.svg)](https://github.com/byte-od/mixture-of-scars/actions/workflows/native_ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24172784.svg)](https://doi.org/10.5281/zenodo.24172784)

---

## 1. Sovereign Native Architecture (`native/`)

All active AI engines, training kernels, scientific codecs, binary containers, CLIs, and benchmarks live exclusively in [`native/`](native/) across four sovereign layers:

| Layer | Directory | Target & Role |
| :--- | :--- | :--- |
| **`libscar_titan_cuda`** | [`native/src/cuda/`](native/src/cuda/) | **100% NVIDIA CUDA 80GB (`sm_75..sm_120`)** post-backprop reversible symplectic training (`UVV(8,16)` Vernier Voronoi, `ATLS` rank-deflated healing, `2-Slice FP16 Dekker-WMMA`, `Chunkwise WY` SRAM $\mathcal{O}(1)$, `RRR -> .uscar v2`, `S1 Frontier Scouts`, `scar_train`) + crystallized CUDA inference & scientific gather/projection (`scar_scientific_cuda.cu`). |
| **`libscar_metal_infer`** | [`native/src/metal/`](native/src/metal/) | **Apple Silicon Zero-Copy Metal (`MTLBuffer bytesNoCopy`)** inference over `.sfield.scar v9`, `.uscar v2`, `SC2DSCAR v2` (`< 1.5 GiB`, indirect GPU dispatch, AOT `scar.metallib`, FTZ-immune IEEE-754 subnormal unscaling, `Behrens–Scharf` oblique projector). |
| **`libscar_codec`** | [`native/src/c99/`](native/src/c99/), [`native/src/physics/`](native/src/physics/), [`native/include/`](native/include/) | Sterbenz–Dekker $2^E$ arithmetic, `Gosset E8` (`1.000 bpw` Conway–Sloane $\mathcal{O}(8)$ + `0x00` vacuum + $H_8$), `D4 VQ4` (`LUT256`), `FWHT-64`, `2-bit` $C^1$ rational ternary scars, `64B`-aligned `CRC32` `mmap` containers (`.scar v6` `SC2DSCAR v1/v2/v3`, `SCARNDv1`, `.sfield.scar v9`, `.uscar v2` with `< 1 ms` GDPR `0x00` erasure `uscar_v2_wipe_gdpr_0x00`, `.stel`, `SZR6 v1/v2`), `ScarPhysicalSCacheO1` ($\Delta\text{bytes} = 0$), `GoldenSlice`/`Behrens–Scharf`, zero-dependency Physics Lab (`scar-physics-bench`), 7-axis isometric promoter, and reference C11 SIMD engine. |
| **`libscar_corpus`** | [`native/src/corpus/`](native/src/corpus/) | `mmap` `.scarshard` UTF-8 corpus packer/sampler, bipartite `PPMI-1.5` (`Jacobi-SVD`) spectral seed, and linear $\mathcal{O}(N)$ Suffix Automaton. |

### Core Algorithmic Guarantees
- **Strictly $\mathcal{O}(1)$ `SCache` (`ScarBusStateO1`, $\Delta\text{bytes} = 0$ as $T \to \infty$):** Pre-allocated constant-size recurrent state & `Chunkwise WY` SRAM scan with zero linear $K, V$ cache growth.
- **100% Post-Backprop (`@no_grad`, Zero Autograd / Zero Tape):** Reversible symplectic `Cayley–Woodbury` (`Schur 2×2` + Strang tiling), `Reverse Chunkwise WY Adjoint`, Riemannian tangent pullback $\langle \nabla_w, w \rangle = 0$, `Riemannian Muon`, and discrete `Gosset E8` + `2-bit` ternary scar transitions.
- **100% Zero-Sync GPU Hot Paths:** Zero blocking host-device syncs inside active forward/training/scan/routing loops (`CUDA 80GB` & `Apple Metal`).
- **100% Zero-Gaussian from $T = 0$:** Deterministic normalized hyperspherical harmonic frames (`FWHT-64`, golden-ratio Fresnel chirps + `MGS2 QR`, `GF(8)` Bent/Kerdock MUB, `Noble-8 QMC` irrational dither, `PPMI-1.5`).
- **Canonical Native Evaluation:** Exact Fenchel–Young `Tsallis-1.5` loss (zero Softmax/cross-entropy), epistemic vacuum abstention (`0x00`), organ telemetry (`F2`, `Gate G0/S1/S2`, `.uscar v2`), `VirtualGhostJumpDelta` speculative lookahead audited by $\mathcal{O}(N)$ Suffix Automaton LCS, and atomic `best` + `final` crystal export.

---

## 2. Quick Start (Zero Dependencies — Bare `clang`/`nvcc` + `make`)

### macOS (Apple Silicon — C11 SIMD + Apple Metal Zero-Copy)
```bash
# Build all C11/SIMD libraries, Apple Metal Zero-Copy dylib, CLIs & test binaries
make -C native all

# Run the complete 5-Gate Sovereign Verification Suite
# (Headers C11/C++20, 8x CUDA sm_80 syntax, Static Sovereignty, ASan+UBSan+Alignment, -O3 + Metal)
zsh .agents/skills/scar-native-engineering/scripts/verify_native_gates.sh --full
```

### Linux (`x86_64` AVX2/FMA + Optional NVIDIA CUDA 80GB)
```bash
# Host C11/SIMD libraries, CLIs, and tests
make -C native c99 test_c99

# NVIDIA CUDA 80GB training & inference (when nvcc is installed)
make -C native -j8 cuda
./native/build/test_titan_cuda
```

### Sovereign Native CLIs (`native/build/`)
- **`scar-cli`** — Universal container CLI (`compress`/`decompress`/`gather`/`info` across `.scar v6` 1D/2D `v1/v2/v3`, `--sci2d` with 0-ULP lossless default & `--max-spikes` lossy opt-in, `--nd` `SCARNDv1`, `--zarr` `SZR6 v1/v2`, `.sfield.scar v9`, `.uscar v2`, `.stel`, `.scarshard`, plus `build-v9`, `pack-shard`, `infer`, and `point3d`).
- **`scar_lean` (`scar_lean_metal` / `scar_lean_cuda` / `scar_lean_cpu`)** — Sovereign inference, canonical `Tsallis-1.5` `eval`, `bench`, and local reference training.
- **`scar_train`** (`CUDA`) — Autonomous `Scar Lean -> Titan` 80GB GPU trainer (`UVV(8,16)`, `ATLS`, `RRR -> .uscar v2`, `--val-shard`, `--resume`, atomic `best`+`final` export).
- **`scar-physics-bench`** — Zero-dependency scientific Physics Lab benchmark & FIPS 180-4 SHA-256 auditor (deterministic `.txt` + verified `SCARTEL1` `.stel` binary telemetry; zero JSON output).
- **`scar_expand_isometric`** — 7-axis zero-shock isometric crystal promoter (`Lean -> Titan`, `logit_cos == 1.0000000`).

---

## 3. Verified Sovereign Physics Lab Benchmarks (10 Public Archives · 16 SHA-256 Files)

Run locally (requires raw public archives in `data/public_physical_benchmarks/` matching `manifest_expanded_v2_sha256.json`):
```bash
make -C native -f Makefile.physics clean gates
```

Measured on Apple M2 (`-O3`, `4.78s`, **`70,900` adversarial assertions, `0` failures**, `0` external shared libraries via `otool -L`):

| Benchmark | Format / Domain | Sovereign Native Result |
| :--- | :--- | :--- |
| **1. NASA Spitzer IRAC** `[513×1025]` | FITS Astronomy | `VQ4 10.78x` (`RMSE=8.3235`, `0.32–0.42 µs` `O(1)` gather) · `E8 17.49x` (`RMSE=19.2331`) · $L_\infty \le 12$: `5.41x` |
| **2. CSO Bolocam GPS** `[638×640]` | FITS Sub-mm | `VQ4 10.42x` (`RMSE=0.05145`) · `E8 16.14x` (`RMSE=0.13092`, `zero_bleed=0.0`) |
| **3. ROSAT All-Sky X-Ray** `[240×480]` | FITS X-Ray | `VQ4 8.36x` (`RMSE=31.4550`) · `E8 11.78x` (`RMSE=61.4285`, `zero_bleed=0.0`) |
| **4. FCRAO L1448 3D** `[53×105×105]` | FITS 3D Cube | `SCARNDv1 19.17x` (`RMSE=0.13462 K`) |
| **5. NOAA OISST 3D** `[12×180×360]` | NetCDF-3 Climate | `SCARNDv1 19.64x` (`Ocean RMSE=0.3410 °C`, `Land/Antarctica bleed=0.000000 °C`) |
| **6. IRIS Tohoku Mw 9.1** `[336×640]` | GeoCSV Seismic | `VQ4 10.52x` (`RMSE=30351.2`) · `E8 16.59x` (`RMSE=91911.7`) · $L_\infty \le 5000$: honest `RAW_BYPASS` `1.00x` |
| **7. MIT-BIH 119 Holter** `[2030×640]` | WFDB-212 ECG | `VQ4 11.64x` (`SNR=20.65 dB`) · `E8 18.60x` · IEC $\pm 50\,\mu\text{V}$: `1.30x` |
| **8a. PhysioNet 64-Ch EEG** | EDF+C `SCache O(1)` | `BIORTH=0.9885` vs `FD=0.9776` ($\Delta\text{bytes}=0$) |
| **8b. NASA Shuttle Class-5** | PKZIP `SCache O(1)` | `BIORTH=0.5554` vs `FD=-0.3303` ($\Delta\text{bytes}=0$) |
| **9a. LIGO GW150914 H1** ($10^{-19}$) | GZIP Strain + `P_biorth` | `Behrens–Scharf + VQ4` `merger_cos=0.78508` (`10.40x`) |
| **9b. Oblique -60 dB RFI** ($31.8^\circ$) | Subspace Nulling | `Behrens P_biorth 100.0%` (`cos=0.99999`) vs `Orth P_perp 27.7%` |

### Sovereign CUDA 80GB Post-Backprop Training & Crystal Convergence

Byte-level UTF-8 training (`ByteShockFrontEnd` + `F2` `CSR` compaction `T -> T_pulsos`, `0` BPE, `0` autograd tape, `0` shadow `[O, I]` weights, `100%` Zero-Sync hot loop) on post-`M5.3`/`M7-1` `2-Slice FP16 Dekker-WMMA` kernels (see [colab_cuda_80gb_runbook.md](.agents/skills/scar-native-engineering/references/colab_cuda_80gb_runbook.md) §6 for full historical baselines, `sm_120` `-Xptxas -O0` caveats, and campaign checklist):

| Profile | `B × T` (UTF-8/step) | Expected `A100/H100 80GB` (`-O3` `Dekker-WMMA`) | Total Preset VRAM (`SCache` $\mathcal{O}(1)$) | Exported `.sfield.scar v9` (`0.0-ULP`) |
| :--- | :---: | :---: | :---: | :---: |
| **`Scar Lean` `D=256, M=1`** (`quick_smoke`, `E=4, K=1`) | `32 × 2048` (`64 KiB`) | **~`0.4 – 1.2 s/step`** (~`55 – 160 KiB/s`) | **`~9.6 GiB`** | — |
| **`Scar Lean` `D=512, M=2`** (`E=8, K=1`, `medium_512mb`) | `32 × 1024..2048` (`32–64 KiB`) | **~`1.5 – 6.5 s/step`** (~`9 – 21 KiB/s`, `~1.5–2x` faster on `H100`) | **`~26.5 GiB`** (`61.21 MiB` active state @ `16×256`) | **`7.60 MiB`** |
| **`Titan UVV(8,16) + V1 + ATLS`** (`D=512 -> 1024`, `E=8..16`) | `8..24 × 1024..2048` (`8–48 KiB`) | **~`3.5 – 9.0 s/step`** (`6x–10x` over pre-`M5.3`) | **`~43.8 GiB`** (`heavy_80gb`, `~17.8–18.5 bpw`) | **`44.26 MiB`** |

- **Measured Convergence & Cross-Hardware Parity (`TinyStories`, `D=512`):** `SCache_dB == 0` verified up to `T = 200,000`; `val_cap_loss 2.925 -> 0.075` (`top-1` `1.62% -> 60.13%`) in the first `40` steps (`640 KiB` seen); physical crystal self-annealing to `0` `E8_flips` by step `520` (`best_val_cap_loss = 0.0739`, `val_top1_acc = 65.51%`, `val_cap_recall = 99.44%`); `0.0-ULP` export (`logit_cos = 1.00000000`, `max_abs_diff = 0.0`); continuous streaming gain ($L_{\text{FY,stream}} = 0.778546 < L_{\text{FY,reset}} = 0.780072$); and `160/160` byte-exact `CUDA <-> Apple Metal Zero-Copy` inference.

---

## 4. Repository Layout

- [`native/`](native/) — **Active 100% sovereign codebase** (C11 SIMD, Apple Metal Zero-Copy, NVIDIA CUDA 80GB, CLIs, tests, `Makefile`, `CMakeLists.txt`, `Makefile.physics`, [`ROADMAP.md`](native/ROADMAP.md)).
- [`AGENTS.md`](AGENTS.md) & [`.agents/skills/scar-native-engineering/`](.agents/skills/scar-native-engineering/) — Architectural integrity charter, mechanical anti-regression playbook, automated verification gates, and CUDA stub headers.
- [`data/public_physical_benchmarks/`](data/public_physical_benchmarks/) — SHA-256 verification manifests (`manifest_sha256.json`, `manifest_expanded_v2_sha256.json`).
- [`artifacts/scar_lean_colab/`](artifacts/scar_lean_colab/) & [`artifacts/scar_titan_colab/`](artifacts/scar_titan_colab/) — Sovereign `.sfield.scar v9` / `.uscar v2` / `.stel` crystal checkpoints and training logs.
- [`docs/PLANO_MIGRACAO_NATIVA_TITAN.md`](docs/PLANO_MIGRACAO_NATIVA_TITAN.md) & [`docs/UNIFIED_SCAR_OPERATORS_AND_8_SOLUTIONS.md`](docs/UNIFIED_SCAR_OPERATORS_AND_8_SOLUTIONS.md) — Sovereign migration and unified scar operator architectural specifications.
- [`paper_latex/`](paper_latex/) — Research manuscript LaTeX sources.
- [`legacy/`](legacy/) — **Frozen historical Python/PyTorch research prototypes** (`scar_codec`, `scar_field`, `scar_cache`, `scar_lean`, `scar_native`, `mixture_of_scars`, old scripts/tests/docs/artifacts), fully superseded by `native/`.

---

## 5. License & Citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for BibTeX / Zenodo citation details.

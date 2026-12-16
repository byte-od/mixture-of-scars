# Mixture of Scars (MoS) · Scar-Cache (SCache O(1)) · Sovereign Native Stack (`native/`)

**100% Sovereign Native C11/SIMD, Apple Metal Zero-Copy & NVIDIA CUDA 80GB C++20/PTX/WMMA Ecosystem** — Zero Python, Zero PyTorch, Zero NumPy, Zero Autograd, Zero KV-Cache $\mathcal{O}(T)$, Zero Gaussian Initialization, Zero External Libraries.

[![Sovereign Native CI](https://github.com/byte-od/mixture-of-scars/actions/workflows/native_ci.yml/badge.svg)](https://github.com/byte-od/mixture-of-scars/actions/workflows/native_ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Paper 1 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25297999.svg)](https://doi.org/10.5281/zenodo.25297999)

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

## 3. Verified Sovereign Physics Lab Benchmarks (8 Solutions · 25 Public SHA-256 Archives · 82.85 MB)

Run locally (requires raw public archives in `data/public_physical_benchmarks/` matching `manifest_expanded_v2_sha256.json` and `manifest_modern_v3_sha256.json`; use `paper_latex/paper1_scientific_scarcodec/reproducibility/download_archives.py` to fetch and verify all 25 archives):
```bash
make -C native -f Makefile.physics clean gates
```

Measured on Apple M2 (`-O3 -ffp-contract=off`, **`20/20` adversarial gates, `47,214` runtime assertions across `1,018` static checks, `0` failures**, `25/25` SHA-256 files active across `16` Classic v2 + `9` Modern Era v3 archives, `0` external shared libraries via `otool -L` `8/8`, no CPU/Metal/CUDA cross-backend FMA parity required):

| Physics Lab Solution | Benchmark / Domain | Sovereign Native Result |
| :--- | :--- | :--- |
| **1. `.scar v6` 1D & `SC2DSCAR v3` Bilateral Ruiz** | `Tohoku` 1D · `[32×77]` `1e-12` vs `1e+6` · `Spitzer` | 1D `VQ4 9.12x` / `E8 12.76x` · `v3` `[32×77]` 18-decade `3.67x` (`row0 1e-12 rel_rmse=0.01530`, `0` trans-row bleed) · `Spitzer 6.77x` (`0-malloc` arena) |
| **2. `SC2DSCAR v2` 2D Biorthogonal + `ADAPTIVE_D4` + `POPCNT_NANMASK`** | `JWST 2D`, `eROSITA DR1`, `Spitzer`, `Bolocam`, `ROSAT`, `Noto/Tohoku`, `MIT-BIH` | `JWST 2D`: `VQ4 8.50x` (`RMSE=0.474`, `Top-32=1.21`, `1,469/1,469` raw `NaN`s) · `eROSITA DR1`: `VQ4 9.89x` (`RMSE=0.00738`, `Top-32=0.283`, `1.59M/1.59M` raw `NaN`s `8.77x`), `E8 14.34x` · `Spitzer`: `VQ4 10.78x` (`RMSE=8.134`), `ADAPTIVE_D4 10.56x` (`RMSE=8.104`), `E8 17.49x`, $L_\infty \le 12$: `5.41x` · `Bolocam`: `10.42x`/`16.14x` (`20,399/20,399` raw `NaN`s `10.36x`/`16.76x`) · `ROSAT`: `8.36x`/`11.78x` (`Top-32=237.2`, `bleed=0.0`) · `MIT-BIH`: `11.64x`, IEC $\pm 50\,\mu\text{V}$ `1.30x` |
| **3. `ScarBlockViewV6` Zero-Copy `mmap` Gather $\mathcal{O}(1)$** | `NASA Spitzer` & `SRG/eROSITA` (`CPU C11` & `Apple Metal bytesNoCopy`) | CPU C11 1T (median 9 repeats): `Spitzer E8 0.378 µs/blk`, `VQ4 0.430 µs/blk`; `eROSITA E8 0.334 µs/blk` · **Apple Metal Zero-Copy (`4096` blk batch):** `Spitzer E8 0.135 µs/blk`, `VQ4 0.305 µs/blk`; `eROSITA E8 0.232 µs/blk` |
| **4. `SCARNDv1` 3D/N-D Spectral-Tucker & $\mathcal{O}(k_{\text{spec}})$ Strip** | `JWST MRS 3D` · `NOAA OISST v2/v2.1 3D` · `FCRAO 3D` | `JWST MRS [544×35×33]`: `42.59x` (`valid-FOV RMSE=22.87`, strip `8.68 µs`) · `NOAA v2.1 [12×360×720]`: `20.96x` (`Ocean RMSE=0.348 °C`, `Land bleed=0.000000 °C`, strip `1.89 µs`) · `NOAA v2`: `19.64x` (`0.338 °C`, `bleed=0.000 °C`) · `FCRAO`: `19.17x` (`RMSE=0.1346 K`) |
| **5. `SZR6 v2` 14-Dtype Strided `Zarr v3`** | `F64` `LIGO O4a GW230529` & `GW150914` · `C64` FFT · `I64` BE · Strided | `F64 LIGO O4a`: `20.74x` (`rel_rmse=0.03088`, `6.23x` better than `ZFP fixed-rate`) · `C64 FFT`: `9.51x` (`rel_rmse=0.03057`) · `I64 BE`: `EXACT` · `ScarStrideView` in-place: `EXACT` |
| **6. `ScarPhysicalSCacheO1` ($\Delta\text{bytes}=0$) + `.uscar v2` `RRR` + GDPR `0x00`** | `PhysioNet EEG` (`S001R04`) · `NASA Shuttle` · `MIT-BIH 444 PVCs` | `EEG` uniform stride (`N=336`): `SCache=0.7998` > `FD=0.7895` > `NN-Proto=0.6838` (high-surp `N=33`: `0.9885` vs `FD=0.9777`) · `Shuttle`: `SCache=+0.5554` vs `FD=-0.3303` (`NN-Proto=+0.6202`) · `MIT-BIH 444 PVCs`: `FD=0.9952`, `NN-Proto=0.9938`, `Tsallis-1.5=0.9766` · `.uscar v2` `RRR`: `evicted_recall_cos=1.0000`, `0x00_ooc=EXACT`, **RAM `0x00` wipe median `49.0 µs` (`CRC_OK`)** |
| **7. `ScarObliqueProjector` (Branches `A/B/C/AUTO`) & Metal/CUDA GPU** | `LIGO O4a/GWTC-3/O1` ($10^{-19}$) · `-60 dB` RFI · `100×` Blind Coexistence | `GW230529/GW200129 H1/L1`: `cos=0.703 / 0.780 / 0.854` (`9.99x`, `92.1–94.7%` of BS ceiling) · `GW150914 H1/L1`: `0.781 / 0.729` (`10.40x`) · `-60 dB` RFI: `Behrens 100.0%` (`cos=0.99999`) vs `Orth 27.7%` · `Branch C Blind OSP`: `jammer_amp_ratio=1.0000x`, `thermal_gain=1.00x` · **Metal ZC `[1024×4096]`:** `5.25–7.18 GB/s` dec / `521 MB/s` enc · **CUDA H100/L4 (kernel-only L2-hot):** `141.9 GB/s` 2D dec / `44.3 GB/s` 3D proj |
| **8. Zero-Dep Physics Lab DSP & Controlled Testbeds** | `EarthScope Noto 2024` & `Tohoku` `STA/LTA` · `2D Burgers` · `50k` Stream | `Noto 2024 40 Hz BHZ` `STA/LTA` (`8.57x`): `profile_cos=0.99809` (`delta=-19` smp vs `SPERR +5`, `ZFP -967`) · `2D Burgers [256×256]`: `VQ4 9.39x` / `E8 14.84x` · `50,000`-frame horizon: `SCache 4/4` (`early_fault_cos=1.0000`, `delta=0`) vs `Ring-512 0/4` |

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
- [`data/public_physical_benchmarks/`](data/public_physical_benchmarks/) — SHA-256 verification manifests (`manifest_sha256.json`, `manifest_expanded_v2_sha256.json`, `manifest_modern_v3_sha256.json` covering all 25 public archives, 82.85 MB).
- [`artifacts/scar_lean_colab/`](artifacts/scar_lean_colab/) & [`artifacts/scar_titan_colab/`](artifacts/scar_titan_colab/) — Sovereign `.sfield.scar v9` / `.uscar v2` / `.stel` crystal checkpoints and training logs.
- [`docs/PLANO_MIGRACAO_NATIVA_TITAN.md`](docs/PLANO_MIGRACAO_NATIVA_TITAN.md) & [`docs/UNIFIED_SCAR_OPERATORS_AND_8_SOLUTIONS.md`](docs/UNIFIED_SCAR_OPERATORS_AND_8_SOLUTIONS.md) — Sovereign migration and unified scar operator architectural specifications.
- [`paper_latex/`](paper_latex/) — Research manuscript LaTeX sources.
- [`legacy/`](legacy/) — **Frozen historical Python/PyTorch research prototypes** (`scar_codec`, `scar_field`, `scar_cache`, `scar_lean`, `scar_native`, `mixture_of_scars`, old scripts/tests/docs/artifacts), fully superseded by `native/`.

---

## 5. License & Citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for BibTeX and Paper 1 Zenodo DOI (`10.5281/zenodo.25297999`) citation details.

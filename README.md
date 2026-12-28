# Mixture of Scars (MoS) · Scar-Cache (SCache O(1)) · Scientific ScarCodec (`native/`)

**Self-Contained Native C11/SIMD, Apple Metal Zero-Copy & NVIDIA CUDA 80GB (C++20/PTX/WMMA) Stack** — Zero third-party dependencies, zero Python/PyTorch/NumPy in `native/`, zero autograd tape, strictly $O(1)$ associative streaming state ($\Delta\text{bytes} = 0$ as $T \to \infty$), and zero Gaussian initialization.

[![Native CI](https://github.com/byte-od/mixture-of-scars/actions/workflows/native_ci.yml/badge.svg)](https://github.com/byte-od/mixture-of-scars/actions/workflows/native_ci.yml)
[![Release v7.2.3](https://img.shields.io/badge/Release-v7.2.3-brightgreen)](https://github.com/byte-od/mixture-of-scars/releases/tag/v7.2.3)
[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25393860.svg)](https://doi.org/10.5281/zenodo.25393860)
[![Paper 0 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25334547.svg)](https://doi.org/10.5281/zenodo.25334547)
[![Paper 0.1 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25308166.svg)](https://doi.org/10.5281/zenodo.25308166)
[![Paper 1 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25297999.svg)](https://doi.org/10.5281/zenodo.25297999)
[![Interactive Benchmarks](https://img.shields.io/badge/Live_Lab-byte--od.github.io-0A66C2)](https://byte-od.github.io)
[![Security Policy](https://img.shields.io/badge/Security-Policy-informational)](SECURITY.md)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

> **Published Zenodo Preprints (Julio Cesar Reis Filho · Byte-OD · ORCID [`0009-0002-0030-5296`](https://orcid.org/0009-0002-0030-5296)):**
> - **Paper 0 (Mathematics):** *Unified Numerical Operators for Finite-Precision Geometry* — DOI [`10.5281/zenodo.25334547`](https://doi.org/10.5281/zenodo.25334547) ([reproducibility](paper_latex/paper0_unified_mathematics/reproducibility/))
> - **Paper 0.1 (Streaming O(1)):** *Constant-RAM O(1) Continuous Streaming Memory with Biorthogonal Associative Recall and Memory-Mapped Cartridge Spillover* — DOI [`10.5281/zenodo.25308166`](https://doi.org/10.5281/zenodo.25308166) ([reproducibility](paper_latex/paper0_1_o1_streaming_engine/reproducibility/))
> - **Paper 1 (Scientific Codec):** *Self-Contained Scientific Array Compression with O(1) Row-Strip Access, Built-In Bitmask Isolation, and Oblique Pre-Conditioning Across 25 Public Physical Archives (1992–2026)* — DOI [`10.5281/zenodo.25297999`](https://doi.org/10.5281/zenodo.25297999) ([reproducibility](paper_latex/paper1_scientific_scarcodec/reproducibility/))

---

## 1. Native Architecture (`native/`)

All active scientific codecs, streaming memory engines, GPU training kernels, binary containers, CLIs, and verification suites live in [`native/`](native/) across four layers linking only standard OS/GPU libraries:

| Layer | Directory | Target & Role |
| :--- | :--- | :--- |
| **`libscar_core` & `libscar_codec`** | [`native/src/core/`](native/src/core/), [`native/src/codec/`](native/src/codec/), [`native/include/core/`](native/include/core/), [`native/include/codec/`](native/include/codec/) | Sterbenz–Dekker $2^E$ arithmetic, `Gosset E8` (`1.000 bpw` Conway–Sloane $O(8)$ + `0x00` vacuum + $H_8$), `D4 VQ4` (`LUT256`), `FWHT-64`, `2-bit` $C^1$ rational ternary scars, `64B`-aligned `CRC32` `mmap` containers (`.scar v6` `SC2DSCAR v1/v2/v3`, `SCARNDv1`, `.uscar v2` with `< 1 ms` RAM `0x00` erasure `uscar_v2_wipe_gdpr_0x00`, `.stel`, `SZR6 v1/v2`), `ScarPhysicalSCacheO1` ($\Delta\text{bytes} = 0$), `GoldenSlice` / `Behrens–Scharf` oblique projector, and self-contained Physics Lab (`scar-physics-bench`). |
| **`libscar_titan` & `libscar_qw4`** | [`native/src/ai/titan/`](native/src/ai/titan/), [`native/src/ai/poc/`](native/src/ai/poc/), [`native/include/ai/`](native/include/ai/) | Strictly isolated domain engines: **Titan** (`.sfield.scar v9/10`, `.scarshard` UTF-8 corpus packer, bipartite `PPMI-1.5` `Jacobi-SVD` spectral seed, 7-axis isometric promoter, reference C11 SIMD engine) and **PoC `Qwen4-35B-SCache`** (`libscar_qw4`, isolated from core/codec/titan; HTTP/SSE/ChatML agent layer in `src/ai/poc/serve/` compiled strictly outside all shared libraries). |
| **`libscar_{codec,titan,qw4}_metal`** | [`native/src/core/metal/`](native/src/core/metal/), [`native/src/codec/metal/`](native/src/codec/metal/), [`native/src/ai/titan/metal/`](native/src/ai/titan/metal/), [`native/src/ai/poc/metal/`](native/src/ai/poc/metal/) | **Apple Silicon Zero-Copy Metal (`MTLBuffer bytesNoCopy`)** in 3 independent domain libraries & `.metallib`s (`scar_{codec,titan,qw4}.metallib` with runtime `MTLMathModeSafe` MSL fallback): scientific encode/decode/gather/projection (`SC2DSCAR v2`, `SCARNDv1`, `SZR6 v2`), Titan inference (`.sfield.scar v9`, `.uscar v2`), and PoC `SCARQW41` inference. |
| **`libscar_{scientific,qw4}_cuda`** | [`native/src/core/cuda/`](native/src/core/cuda/), [`native/src/codec/cuda/`](native/src/codec/cuda/), [`native/src/ai/poc/cuda/`](native/src/ai/poc/cuda/) | **NVIDIA CUDA (`sm_75..sm_120`)** scientific `ScarCodec` GPU encode/decode/gather/projection (`SC2DSCAR v2`, `SCARNDv1`, `SZR6 v2`, oblique projector) and `SCARQW41` inference. *(Note: the commercial B2B **Scar Titan** CUDA 80GB training engine now resides exclusively in Byte-OD's private B2B repository `byte-od/scar_b2b`.)* |

### Core Architectural Properties
- **Strictly $O(1)$ `SCache` (`ScarPhysicalSCacheO1` & `ScarBusStateO1`, $\Delta\text{bytes} = 0$ as $T \to \infty$):** Single pre-allocated 64B-aligned arena with zero dynamic heap growth across unbounded streaming horizons, paired with `.uscar v2` `mmap` cartridge spillover.
- **Post-Backprop Reversible Learning (`@no_grad`, Zero Autograd Tape):** Reversible symplectic `Cayley–Woodbury` (`Schur 2×2` + Strang tiling), `Reverse Chunkwise WY Adjoint`, Riemannian tangent pullback $\langle \nabla_w, w \rangle = 0$, `Riemannian Muon`, and discrete `Gosset E8` + `2-bit` ternary scar transitions.
- **Zero-Sync GPU Hot Paths:** Zero blocking host-device synchronizations inside active forward/training/scan/routing loops (`CUDA 80GB` & `Apple Metal`).
- **Zero-Gaussian Initialization from $T = 0$:** Deterministic normalized hyperspherical harmonic frames (`FWHT-64`, golden-ratio Fresnel chirps + `MGS2 QR`, `GF(8)` Bent/Kerdock MUB, `Noble-8 QMC` irrational dither, `PPMI-1.5`).
- **100% Post-Transformer Readout & Generation (Zero `argmax`, Zero `Softmax`):** Exact Fenchel–Young `Tsallis-1.5` sparse spherical cap, genuine epistemic vacuum abstention (`0x00`), deterministic 128-bit Split-Modular `Noble-8 QMC` sampling (zero PRNG/Gaussian), `VirtualGhostJumpDelta` speculative lookahead with cosine anti-loop audited by $O(N)$ Suffix Automaton LCS, organ telemetry (`F2`, `Gate G0/S1/S2`, `.uscar v2`), and atomic dual `best` + `final` crystal export.

---

## 2. Quick Start (Bare `clang` / `nvcc` + `make` or `CMake`)

> **Want to test `ScarCodec` on your own `.fits`, `.nc`, `.npy`, or `.bin` files in 60 seconds?**
> See the dedicated **[ScarCodec Scientific Quickstart (`English`)](docs/QUICKSTART_CODEC.md)** · **[Guia Rápido (`Português`)](docs/QUICKSTART_CODEC.pt.md)** (`scar-cli bench-file`, `scar-cli compress`, `cmake --install`, and `pkg-config`).

### macOS (Apple Silicon — C11 SIMD + Apple Metal Zero-Copy)
```bash
# Build all C11/SIMD libraries, Apple Metal Zero-Copy dylib, CLIs & test binaries
make -C native all

# Run the complete 5-Gate Verification Suite
# (Domain-scoped Headers C11/C++20, 2x CUDA sm_80/sm_89/sm_120 LLVM IR Law-6, Static Audit + 14-Shard DRY Catalog, ASan+UBSan+Alignment, -O3 + Metal)
zsh .agents/skills/scar-native-engineering/scripts/verify_native_gates.sh --full
```

### Linux (`x86_64` AVX2/FMA + Optional NVIDIA CUDA 80GB)
```bash
# Host C11/SIMD libraries, CLIs, and tests
make -C native c99 test_c99

# NVIDIA CUDA Scientific ScarCodec library (when nvcc is installed)
make -C native -j8 cuda
```

### Native CLIs (`native/build/`)
- **`scar-cli`** — Universal container & scientific benchmark CLI (`bench-file`/`compress`/`decompress`/`gather`/`info` with direct magic-byte `.fits`/`.nc`/`.npy` & raw `.bin` input, `.scar v6` 1D/2D `v1/v2/v3`, `--sci2d` with 0-ULP lossless default & `--max-spikes` lossy opt-in, `--nd` `SCARNDv1`, `--zarr` `SZR6 v1/v2`, `.sfield.scar v9`, `.uscar v2`, `.stel`, `.scarshard`, plus `build-v9`, `pack-shard`, `infer`, and `point3d`).
- **`scar_lean` (`scar_lean_metal` / `scar_lean_cpu`)** — Native reference inference, canonical `Tsallis-1.5` `eval`, and `bench`.
- **`scar-physics-bench`** — Self-contained Physics Lab benchmark & FIPS 180-4 SHA-256 auditor (deterministic `.txt` + verified `SCARTEL1` `.stel` binary telemetry).
- **`scar-qw4-convert` / `scar-qw4-infer`** — External `Qwen4-35B-SCache` open-core conversion & Apple Metal/CPU Zero-Copy inference PoC.
- **`scar_expand_isometric`** — 7-axis zero-shock isometric crystal promoter (`logit_cos == 1.0000000`).

> **Open-Core Boundary (`Apache-2.0` vs. Byte-OD B2B):** This repository (`byte-od/mixture-of-scars`) is the **Apache-2.0 Open-Source Core** for `ScarCodec`, `Physics Lab`, `ScarPhysicalSCacheO1` ($\Delta\text{bytes} = 0$), `.uscar v2`, `Qwen4-SCache` PoC, and Zenodo paper reproducibility. Commercial **Scar Titan** B2B CUDA 80GB training (`scar_train`, Wave 7+ accelerations, and commercial model weights) is maintained exclusively in Byte-OD's private B2B repository.

---

## 3. Verified Scientific & Systems Benchmarks (25 Public SHA-256 Archives · 82.85 MB)

Run locally after fetching the SHA-256-verified archives via `paper_latex/paper1_scientific_scarcodec/reproducibility/download_archives.py`:
```bash
make -C native -f Makefile.physics clean gates
```

Measured on Apple M2 (`-O3 -ffp-contract=off`, **`22/22` adversarial gates, `48,127` runtime assertions, `0` failures**, `25/25` SHA-256 files active across `16` Classic v2 + `9` Modern Era v3 archives, `0` external shared libraries via `otool -L`):

| Subsystem | Benchmark / Domain | Verified Native Result |
| :--- | :--- | :--- |
| **1. `.scar v6` 1D & `SC2DSCAR v3` Bilateral Ruiz** | `Tohoku` 1D · `[32×77]` `1e-12` vs `1e+6` · `Spitzer` | 1D `VQ4 9.12x` / `E8 12.76x` · `v3` `[32×77]` 18-decade `3.67x` (`row0 1e-12 rel_rmse=0.01530`, `0` trans-row bleed) · `Spitzer 6.77x` (`0-malloc` arena) |
| **2. `SC2DSCAR v2` 2D Biorthogonal + `ADAPTIVE_D4` + `POPCNT_NANMASK`** | `JWST 2D`, `eROSITA DR1`, `Spitzer`, `Bolocam`, `ROSAT`, `Noto/Tohoku`, `MIT-BIH` | `JWST 2D`: `VQ4 8.50x` (`RMSE=0.474`, `Top-32=1.21`, `1,469/1,469` raw `NaN`s) · `eROSITA DR1`: `VQ4 9.89x` (`RMSE=0.00738`, `Top-32=0.283`, `1.59M/1.59M` raw `NaN`s `8.77x`), `E8 14.34x` · `Spitzer`: `VQ4 10.78x` (`RMSE=8.134`), `ADAPTIVE_D4 10.56x` (`RMSE=8.104`), `E8 17.49x` · `Bolocam`: `10.42x`/`16.14x` (`20,399/20,399` raw `NaN`s) · `ROSAT`: `8.36x`/`11.78x` (`bleed=0.0`) · `MIT-BIH`: `11.64x` |
| **3. `ScarBlockViewV6` Zero-Copy `mmap` Gather $O(1)$** | `NASA Spitzer` & `SRG/eROSITA` (`CPU C11` & `Apple Metal bytesNoCopy`) | CPU C11 1T (median 9 repeats): `Spitzer E8 0.378 µs/blk`, `VQ4 0.430 µs/blk`; `eROSITA E8 0.334 µs/blk` · **Apple Metal Zero-Copy (`4096` blk batch):** `Spitzer E8 0.135 µs/blk`, `VQ4 0.305 µs/blk`; `eROSITA E8 0.232 µs/blk` |
| **4. `SCARNDv1` 3D/N-D Spectral-Tucker & $O(k_{\text{spec}})$ Strip** | `JWST MRS 3D` · `NOAA OISST v2/v2.1 3D` · `FCRAO 3D` | `JWST MRS [544×35×33]`: `42.59x` (`valid-FOV RMSE=22.87`, strip `8.68 µs`) · `NOAA v2.1 [12×360×720]`: `20.96x` (`Ocean RMSE=0.348 °C`, `Land bleed=0.000000 °C`, strip `1.89 µs`) · `NOAA v2`: `19.64x` (`0.338 °C`, `bleed=0.000 °C`) · `FCRAO`: `19.17x` (`RMSE=0.1346 K`) |
| **5. `SZR6 v2` 14-Dtype Strided `Zarr v3`** | `F64` `LIGO O4a GW230529` & `GW150914` · `C64` FFT · `I64` BE · Strided | `F64 LIGO O4a`: `20.74x` (`rel_rmse=0.03088`, `6.23x` lower RMSE than `ZFP fixed-rate`) · `C64 FFT`: `9.51x` (`rel_rmse=0.03057`) · `I64 BE`: `EXACT` · `ScarStrideView` in-place: `EXACT` |
| **6. `ScarPhysicalSCacheO1` ($\Delta\text{bytes}=0$) + `.uscar v2` `RRR`** | $T = 10^7$ Horizon · `SMD`, `SKAB`, `NAB`, `Shuttle`, `EEG`, `MIT-BIH`, `Noto` | Fixed `72.1 KiB` (`73,856 B`) arena over `2.38 GiB` (`T = 10^7`) stream (`402.6 MiB/s`, `0.625 µs` p50, `ΔRSS = 0 B`, `4/4` early faults at `0.99903` cos); `29.9 KiB` Tier-1 + `.uscar v2` spillover lifts `18/18` evicted recall `0.0000 -> 1.0000`; `7/12` highest causal AD AUROC; sub-ms RAM `0x00` wipe (`0.102–0.953 ms` median) |
| **7. `ScarObliqueProjector` & Metal/CUDA GPU** | `LIGO O4a/GWTC-3/O1` ($10^{-19}$) · `-60 dB` RFI · `100×` Blind Coexistence | `GW230529/GW200129 H1/L1`: `cos=0.703 / 0.780 / 0.854` (`9.99x`) · `-60 dB` RFI: `Behrens 100.0%` (`cos=0.99999`) vs `Orth 27.7%` · **Metal ZC `[1024×4096]`:** `5.25–7.18 GB/s` dec / `521 MB/s` enc · **CUDA H100/L4 (kernel-only L2-hot):** `141.9 GB/s` 2D dec / `44.3 GB/s` 3D proj |
| **8. Physics Lab DSP & Controlled Testbeds** | `EarthScope Noto 2024` `STA/LTA` · `2D Burgers` · `50k` Stream | `Noto 2024 40 Hz BHZ` `STA/LTA` (`8.57x`): `profile_cos=0.99809` (`delta=-19` smp vs `SPERR +5`, `ZFP -967`) · `2D Burgers [256×256]`: `VQ4 9.39x` / `E8 14.84x` |

### NVIDIA CUDA 80GB Post-Backprop Training & Crystal Convergence

Byte-level UTF-8 training (`ByteShockFrontEnd` + `F2` `CSR` compaction `T -> T_pulsos`, `0` BPE, `0` autograd tape, `0` shadow `[O, I]` weights, `100%` Zero-Sync hot loop) on `2-Slice FP16 Dekker-WMMA` kernels (see [`colab_cuda_80gb_runbook.md`](.agents/skills/scar-native-engineering/references/colab_cuda_80gb_runbook.md)):

| Profile | `B × T` (UTF-8/step) | Expected `A100/H100 80GB` (`-O3` `Dekker-WMMA`) | Total Preset VRAM (`SCache` $O(1)$) | Exported `.sfield.scar v9` (`0.0-ULP`) |
| :--- | :---: | :---: | :---: | :---: |
| **`Scar Lean` `D=256, M=1`** (`quick_smoke`, `E=4, K=1`) | `32 × 2048` (`64 KiB`) | **~`0.4 – 1.2 s/step`** (~`55 – 160 KiB/s`) | **`~9.6 GiB`** | — |
| **`Scar Lean` `D=512, M=2`** (`E=8, K=1`, `medium_512mb`) | `32 × 1024..2048` (`32–64 KiB`) | **~`1.5 – 6.5 s/step`** (~`9 – 21 KiB/s`, `~1.5–2x` faster on `H100`) | **`~26.5 GiB`** (`61.21 MiB` active state @ `16×256`) | **`7.60 MiB`** |
| **`Titan UVV(8,16) + V1 + ATLS`** (`D=512 -> 1024`, `E=8..16`) | `8..24 × 1024..2048` (`8–48 KiB`) | **~`3.5 – 9.0 s/step`** | **`~43.8 GiB`** (`heavy_80gb`) | **`44.26 MiB`** |

---

## 4. Research Roadmap & Publications (`paper_latex/`)

See [`paper_latex/PAPER_ROADMAP.md`](paper_latex/PAPER_ROADMAP.md) for full scope separation across the publication series:
- **Paper 0 (Published — Zenodo [`10.5281/zenodo.25334547`](https://doi.org/10.5281/zenodo.25334547)):** Unified Numerical Operators for Finite-Precision Geometry (8 formal theorems, closed-form proofs, `H8` Dead-Zone + `E8-MultiShell`, Noble-8 `sqrt(7)-2`, single-command C11 suite).
- **Paper 0.1 (Published — Zenodo [`10.5281/zenodo.25308166`](https://doi.org/10.5281/zenodo.25308166)):** Constant-RAM $O(1)$ Continuous Streaming Memory (`ScarPhysicalSCacheO1` + `.uscar v2` `mmap` spillover) across 14 public streaming archives (`SMD`, `SKAB`, `NAB`, `Shuttle`, `MIT-BIH`, `EEG`, `Noto`) and $T=10^7$ horizons.
- **Paper 1 (Published — Zenodo [`10.5281/zenodo.25297999`](https://doi.org/10.5281/zenodo.25297999)):** Scientific Array Compression (`SC2DSCAR`, `SCARNDv1`, `SZR6 v2`, `Behrens–Scharf` oblique pre-conditioning) across 25 public observatory archives (1992–2026).
- **Papers 2a/2b, 3 & 4–7 (Frontiers A–D — In Progress / Planned):** Sovereign post-backprop `MoS + SCache` AI (`Paper 2a`), external `Qwen3-32B` operators (`Paper 2b`), fail-closed cybersecurity & `< 1 ms` AEAD/Woodbury unlearning (`Paper 3`), and Frontiers A–D (`Papers 4–7`: symplectic integrators, federated `SCache`, unified-memory hardware co-design, and general $\alpha \in (1,2]$ Bregman–Tsallis thermodynamics).

---

## 5. Repository Layout

- [`native/`](native/) — **Active native codebase** (C11 SIMD, Apple Metal Zero-Copy, NVIDIA CUDA 80GB, CLIs, tests, `Makefile`, `CMakeLists.txt`, `Makefile.physics`, [`ROADMAP.md`](native/ROADMAP.md)).
- [`paper_latex/`](paper_latex/) — Research manuscripts, vector figures, and single-command reproducibility suites.
- [`data/public_physical_benchmarks/`](data/public_physical_benchmarks/) — SHA-256 verification manifests covering all 25 public archives (82.85 MB).
- [`artifacts/scar_lean_colab/`](artifacts/scar_lean_colab/) & [`artifacts/scar_titan_colab/`](artifacts/scar_titan_colab/) — Crystallized `.sfield.scar v9` / `.uscar v2` / `.stel` checkpoints and logs.
- [`docs/`](docs/) — Architectural and unified scar operator specifications.
- [`.agents/skills/scar-native-engineering/`](.agents/skills/scar-native-engineering/) — Engineering playbook, modular DRY symbol catalog, automated 5-gate verification script, and CUDA stub headers.
- [`legacy/`](legacy/) — **Frozen historical Python/PyTorch research prototypes**, fully superseded by `native/`.

---

## 6. License, Open-Core Model, Security & Citation

| Tier | License | Scope |
| :--- | :---: | :--- |
| **Open-Source Core** *(this repository)* | **`Apache-2.0`** | Complete zero-dependency native stack in [`native/`](native/): `libscar_codec` (`.scar v6`, `SC2DSCAR v2/v3`, `SCARNDv1`, `SZR6 v1/v2`, `E8`/`D4`, `Behrens–Scharf`), single-node `SCache` $O(1)$ & `.uscar v2`, `Apple Metal Zero-Copy`, single-GPU `NVIDIA CUDA` post-backprop training/inference (`scar_train`, `scar_lean`), open scientific plugins (`Zarr v3` / `HDF5` / `LibPressio`), and full paper reproducibility suites. See [LICENSE](LICENSE) and [NOTICE](NOTICE). |
| **Enterprise & Commercial Extensions** *(Byte-OD private)* | **Commercial / Dual** | Regulated/industrial connectors (`IEC 61850`, `OPC-UA`, `SEG-Y`, `DICOM`, X-ray security screening, HTTP-Range/satellite delta-sync), Paper 3 production security (`ChaCha20-Poly1305` AEAD envelopes, off-FTL ratcheted KEKs, verifiable GDPR/LGPD crypto-shredding, `DualPH` / `eBPF` / `WAF` daemons), Paper 5 multi-node federated `SCache` & multi-tenant unlearning, multi-GPU distributed training, commercial pretrained crystals, RTOS/FPGA ports, and SLA support. |

- **Commercial Inquiries & Pilots:** Email `reisfilho1116@gmail.com` or open a [Collaboration / Pilot Inquiry](.github/ISSUE_TEMPLATE/commercial_pilot.yml).
- **Security & Governance:** See [SECURITY.md](SECURITY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [CONTRIBUTING.md](CONTRIBUTING.md).
- **Citation:** See [CITATION.cff](CITATION.cff) for BibTeX, Software Archive DOI (`10.5281/zenodo.25393860`), and Zenodo Paper DOIs (`10.5281/zenodo.25334547`, `10.5281/zenodo.25308166`, `10.5281/zenodo.25297999`).

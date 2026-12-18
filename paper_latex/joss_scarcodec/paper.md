---
title: 'ScarCodec & SCache: A Zero-Dependency Native C11, Apple Metal, and NVIDIA CUDA Library for O(1)-Seekable Scientific Compression and Constant-RAM Streaming Telemetry'
tags:
  - C
  - C++
  - Apple Metal
  - NVIDIA CUDA
  - scientific data compression
  - streaming telemetry
  - Zarr
  - random access
authors:
  - name: Julio Cesar Reis Filho
    orcid: 0009-0002-0030-5296
    corresponding: true
    affiliation: 1
affiliations:
  - name: Independent Researcher (Byte-OD), Brazil
    index: 1
date: 18 December 2026
bibliography: paper.bib
---

# Summary

`ScarCodec` & `SCache` (`native/` in `byte-od/mixture-of-scars`, archived at Zenodo DOI `10.5281/zenodo.25393860`) is a self-contained, zero-third-party-dependency native software library and CLI suite written in ISO C11/SIMD (Arm NEON and x86\_64 AVX2/FMA), Apple Metal Zero-Copy (`MTLBuffer bytesNoCopy`), and NVIDIA CUDA (`sm_75`–`sm_120`). Production binaries link strictly against standard operating system and GPU runtime libraries (`libc`, `libm`, `libpthread`, Apple `Metal`/`Foundation`, and CUDA runtime), with zero Python, PyTorch, NumPy, or external compression library dependencies.

The library addresses two coupled bottlenecks in observational physics, earth science, biomedical instrumentation, and continuous telemetry:

1. **Random-access scientific array compression (`libscar_codec`, `scar-cli`):** Bilateral $2^E$-equilibrated lattice-shock codecs (`SC2DSCAR v2/v3` 2D, `SCARNDv1` 3D/N-D spectral-Tucker, and `SZR6 v1/v2` 14-dtype strided Zarr v3 containers) combining Conway–Sloane $O(8)$ Gosset $E_8$ / $D_4$ vector quantization [@ConwaySloane1982], 2-bit rational ternary residual scars, built-in `POPCNT` zero/NaN isolation bitmasks, optional Behrens–Scharf oblique interferometric pre-conditioning [@BehrensScharf1994], and single-block $O(1)$ `mmap` gather (`ScarBlockViewV6`).
2. **Strictly constant-RAM streaming associative memory (`ScarPhysicalSCacheO1`, `.uscar v2`):** A fixed-size, 64-byte-aligned associative streaming engine ($\Delta\text{bytes} = 0$ as horizon $T \to \infty$) pairing a multi-bucket biorthogonal dual-wheel cache with optional memory-mapped `.uscar v2` cartridge spillover, sparse Tsallis-1.5 readout [@Peters2019] with explicit `0x00` epistemic vacuum abstention, and sub-millisecond RAM erasure (`uscar_v2_wipe_gdpr_0x00`).

# Statement of need

Modern scientific observatories, climate grids, seismometers, and gravitational-wave detectors generate floating-point arrays spanning dozens of orders of magnitude, often containing irregular valid-pixel footprints, raw IEEE-754 `NaN` borders, narrowband detector interference, and sharp impulsive peaks. Existing high-ratio scientific compressors separate random access from global rate-distortion and mask integrity:

- Entropy-coded full-chunk predictors and wavelet coders such as `SZ3` [@Zhao2021] and `SPERR` [@Li2023] achieve strong full-array rate-distortion on smooth finite data, but require inflating an entire chunk to read a single slice, can leak nonzero error across masked land/vacuum borders without an external sidecar bitmask, and—in the case of `SPERR`—abort on raw FITS arrays containing uncleaned `NaN`s.
- Fixed-rate block transform coders such as `ZFP` [@Lindstrom2014] provide fast random access, but do not preserve raw `NaN` masks in lossy mode and can attenuate sharp impulsive peaks or bleed across masked boundaries.
- Meanwhile, streaming anomaly detection and associative telemetry systems frequently rely on growing buffers, heavy Python/JVM stacks, or SVD sketches whose memory and runtime footprints are ill-suited to embedded, edge, or long-horizon ($T \ge 10^7$) deployments.

`ScarCodec` & `SCache` fills this gap by providing a single portable, fail-closed C11 ABI (`scar_api.h`, `scar_scientific_codec.h`) with native Apple Metal and NVIDIA CUDA backends that unifies $O(1)$ random-access block gather, built-in mask/NaN isolation, exact `0-ULP` lossless defaults with opt-in bounded-error lossy compression, and strictly $O(1)$-RAM continuous streaming telemetry. Where smooth finite full-chunk compression is the sole goal, `SZ3`, `SPERR`, and variable-rate `ZFP` remain complementary and often achieve higher compression ratios; `ScarCodec` specifically targets workflows requiring $O(1)$ slice/block access, exact masked-boundary isolation, raw `NaN` resilience, and zero-dependency native deployment.

# Software architecture and core capabilities

All production code resides in `native/` and compiles cleanly with bare `clang`/`gcc` + `make` or `CMake`:

- **`libscar_codec` (`native/src/c99/`, `native/src/physics/`, `native/include/`):** Implements FTZ-immune Sterbenz–Dekker $2^E$ scaling, bilateral FP64 Ruiz equilibration (`[-300, +130]` decades), Gosset $E_8$ (including dyadic `E8-MultiShell`) and $D_4$ `VQ4` block quantizers, Fast Walsh–Hadamard (`FWHT-64`) transforms, fail-closed Law-1 container validation (`magic/version` $\to$ `hdr_crc32` $\to$ 64-bit bounds $\to$ global interval disjointness `scar_spans64_verify_disjoint` $\to$ `payload_crc32` $\to$ IEEE-754 finitude), `ScarBlockViewV6` $O(1)$ gather, `ScarPhysicalSCacheO1`, `.uscar v2` cartridge management, and atomic `O_CREAT|O_EXCL|O_NOFOLLOW` writers.
- **`libscar_metal_infer` (`native/src/metal/`):** Apple Silicon Zero-Copy Metal (`MTLBuffer bytesNoCopy`) kernels for `SC2DSCAR v2` encode/decode/gather, `SCARNDv1` 3D spectral-Tucker decode/projection, `SZR6 v2`, Behrens–Scharf oblique projection, and `SCache` inference with FTZ-immune IEEE-754 subnormal unscaling.
- **`libscar_titan_cuda` (`native/src/cuda/`):** NVIDIA CUDA (`sm_75`–`sm_120`) scientific decode/projection kernels (`scar_scientific_cuda.cu`) and zero-sync post-backprop reversible symplectic training/inference engines (`scar_train`, `scar_lean_cuda`) using 2-Slice FP16 `Dekker-WMMA`, `Chunkwise WY` $O(1)$ SRAM scans, and deterministic 128-bit `Noble-8` quasi-Monte Carlo sampling.
- **Command-line tools (`native/src/cli/`, `native/tools/`):** `scar-cli` (universal `compress`, `decompress`, `gather`, `info`, `pack-shard`), `scar-physics-bench` (self-contained FIPS 180-4 SHA-256 scientific benchmark runner emitting `.stel` binary telemetry), `scar_lean`, and `scar_train`.

# Verification, benchmarks, and reproducibility

The codebase is continuously verified by an automated 5-gate pipeline (`verify_native_gates.sh` and GitHub Actions `native_ci.yml` on macOS Apple Silicon and Ubuntu x86\_64) covering `-Wall -Wextra -Wconversion -Wshadow -Werror`, CUDA `sm_80`/`sm_89`/`sm_120` syntax and LLVM IR shared-memory verification, static zero-dependency/DRY catalog auditing (`1,277` canonical symbols, `0` external shared libraries via `otool -L` and `ldd`), `ASan+UBSan+Alignment`, and full C11/Metal runtime test suites.

Empirical evaluations and formal numerical theorems are archived with single-command reproducibility scripts across three companion Zenodo records:

- **Mathematical operators [@ReisFilho2026Math]:** Formal finite-precision proofs and C11 verification for $2^E$ equilibration, $H_8$/`E8-MultiShell`, rational ternary scars, Cayley–Woodbury flows, Behrens–Scharf bounds, Tsallis-1.5 Fenchel–Young duality, $\mathbb{F}_2$ CRC32 updates, and 128-bit `Noble-8` Kronecker sequences.
- **Constant-RAM streaming engine [@ReisFilho2026SCache]:** Audited across 14 public streaming archives (`SMD`, `SKAB`, `NAB`, NASA Shuttle, MIT-BIH, PhysioNet EEG, EarthScope Noto), demonstrating `72.1 KiB` fixed arena over `2.38 GiB` ($T = 10^7$ frames, `402.6 MiB/s`, `0.625 µs` median latency, $\Delta\text{RSS} = 0\text{ B}$) and `0.0000 -> 1.0000` evicted-pattern recall recovery via `.uscar v2` spillover.
- **Scientific compression [@ReisFilho2026Codec]:** Audited across 25 SHA-256-verified public physical archives (`82.85 MB`, 1992–2026, including NASA JWST MIRI 2D/3D, SRG/eROSITA DR1, NOAA OISST v2/v2.1, EarthScope Noto 2024, and LIGO O4a/GWTC-3), demonstrating `0.334–0.430 µs/block` CPU and `0.135–0.305 µs/block` Metal Zero-Copy $O(1)$ gather, `100%` raw 2D FITS `NaN` preservation in a single seekable container, `0.000000 °C` land bleed on NOAA OISST v2.1, and `141.9 GB/s` device-resident H100 2D decode.

# AI usage disclosure

AI coding assistants were used during development for refactoring, boilerplate generation, adversarial test brainstorming, and documentation drafting. All mathematical derivations, C11/Metal/CUDA implementations, compiler-level audits, and empirical benchmark executions were reviewed, executed, and verified by the human author using deterministic local and CI test suites.

# Acknowledgements

The author thanks the NASA/IPAC, STScI/JWST, MPE/eROSITA, NOAA, EarthScope/IRIS, LIGO/GWOSC, and PhysioNet teams for maintaining open, checksum-verifiable public scientific archives.

# References

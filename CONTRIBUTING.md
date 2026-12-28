# Contributing to Sovereign Native Mixture of Scars (`native/`)

Thank you for contributing to the **Sovereign Native Mixture of Scars (MoS), Scar-Cache (SCache O(1)), and Scientific ScarCodec** ecosystem in [`native/`](native/).

## Governance & Support
Maintained by **Julio Cesar Reis Filho** (*Byte-OD, Independent Researcher*).
- **Issues & Bug Reports:** Submit via [GitHub Issues](https://github.com/byte-od/mixture-of-scars/issues) with OS, architecture (`arm64`/`x86_64`), compiler (`clang`/`nvcc`), and a minimal C11/CUDA repro or SHA-256 input checksum.
- **Pull Requests:** Welcome for C11/SIMD kernels, Apple Metal shaders, NVIDIA CUDA 80GB kernels, scientific format parsers, container hardening, and documentation. Historical Python prototypes in `legacy/` are frozen and do not accept new features.

## Local Development & Verification

All active code resides strictly in [`native/`](native/) with **zero external library dependencies** (no Python, PyTorch, NumPy, cuBLAS, or autograd).

```bash
git clone https://github.com/byte-od/mixture-of-scars.git
cd mixture-of-scars

# Complete 5-Gate Sovereign Native Verification Suite
# (Domain-scoped C11/C++20 headers -Werror, 2x CUDA sm_80/sm_89/sm_120 syntax, Static Sovereignty, ASan+UBSan+Alignment, -O3 + Metal)
zsh .agents/skills/scar-native-engineering/scripts/verify_native_gates.sh --full

# Standalone Physics Lab gates (requires 16 SHA-256 public files in data/public_physical_benchmarks/)
make -C native -f Makefile.physics clean gates
```

## Non-Negotiable Architectural & Engineering Standards (`AGENTS.md §§1–6`)

1. **100% Sovereign `native/`:** Zero Python/PyTorch/NumPy/JSON-output/autograd/tape dependencies.
2. **Strictly $\mathcal{O}(1)$ `SCache` & Zero-Sync GPU Hot Paths:** `ScarBusStateO1` and `Chunkwise WY` must preserve $\Delta\text{bytes} = 0$ as $T \to \infty$; GPU hot paths (`CUDA 80GB` & `Apple Metal`) must contain zero blocking host-device syncs.
3. **Zero Gaussian Initialization from $T = 0$:** Use deterministic normalized hyperspherical harmonic frames (`FWHT-64`, golden-ratio Fresnel chirps + `MGS2 QR`, `GF(8)` Bent/Kerdock, `Noble-8 QMC`, `PPMI-1.5`).
4. **Passo 0 DRY Reuse & Container Law-1:** Reuse canonical primitives in `native/include/core/scar_math_2e_core.inc`, `native/include/core/scar_operator_core.h`, and `libscar_core`/`libscar_codec`; validate every untrusted `mmap` container in strict Law-1 order (`magic/version -> hdr_crc32 -> alignment/bounds -> scar_spans64_verify_disjoint -> payload_crc32 -> numeric finitude`).
5. **Adversarial Peer Review & IEEE-754 Extremes:** Every PR must pass `-ffp-contract=off -Wall -Wextra -Werror`, `ASan+UBSan+Alignment`, extreme-value tests (`±FLT_MAX`, `1e-42f`, `±0.0f`, `NaN`, `±Inf`, `±DBL_MAX`), and independent adversarial review (`AGENTS.md §6`).
6. **AI Assistance Disclosure:** In accordance with JOSS policy, contributors using AI tools should disclose the tool and confirm thorough human/automated verification in their Pull Request description.

## License
All contributions are submitted and licensed under the [Apache License, Version 2.0](LICENSE) (Section 5 — Submission of Contributions). See [NOTICE](NOTICE) for attribution details.

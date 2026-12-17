# Paper 0 — Single-Command Numerical Verification & Reproducibility Suite

This directory reproduces **every numerical verification table, bound check, and vector figure** in:

> **Unified Numerical Operators for Finite-Precision Geometry: Exact $2^E$ Equilibration, Gosset $E_8$ Multi-Shell Quantization, Symplectic Cayley–Woodbury Flows, Oblique Projectors, and Sparse Tsallis-1.5 Simplices**
> Julio Cesar Reis Filho (ORCID `0009-0002-0030-5296`), Independent Researcher / Byte-OD — DOI: `10.5281/zenodo.25334547`

## 1. Prerequisites

- **C11 compiler** (`clang` or `gcc` with `-std=c11 -O3 -ffp-contract=off`) and `make`
- **Native library** `native/build/libscar_codec.{dylib,so}` (automatically built via `native/Makefile` if absent; zero third-party C dependencies beyond `libc`/`libm`)
- **Python 3.10+ with `matplotlib` and `numpy`** (installed directly via `pip install -r requirements.txt` or automatically resolved via optional `uv`; used strictly inside `generate_paper0_figures.py` to render vector PDF figures from the C11-emitted TSV files; zero Python exists inside `native/` or `bench_paper0_math.c`)

## 2. Single-Command Reproduction

```bash
make reproduce
```

Safe under `make -j` (stages execute in strict serialized order). The pipeline runs:
1. `make native` — compiles `bench_paper0_math.c` (`-std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror`) against `libscar_codec` and executes all **8 theorem verification suites**, writing 9 TSV tables into `out/`:
   - `out/exp1_2e_bit_exact.tsv` (Theorem 1: 277 binary32 exponent bins, 120,225 bit-exact `uint64` `ldexp`, bilateral Ruiz monotonicity, 73-decade pullback tangency)
   - `out/exp2_e8_deadzone_multishell.tsv` (Theorem 2: 200,000 Conway–Sloane $\mathcal{O}(8)$ optimality checks, 225/240 $H_8$ Dead-Zone verification, `E8-MultiShell` 0-ULP SQNR & radial efficiency)
   - `out/exp3_c1_ternary_smoothness.tsv` (Theorem 3: rational $C^1$ ternary exact Lipschitz peak $\frac{2^{4/3}}{3}\tau^{-2/3}$, FD match, subnormal/`FLT_MAX` safety)
   - `out/exp4_cayley_woodbury_symplectic.tsv` (Theorem 4: orthogonality, adversarial singular-$A$ fallback, 128-layer $\mathcal{O}(1)$ reversal, Woodbury vs. dense $\mathcal{O}(D^3)$ timing)
   - `out/exp5_behrens_scharf_branchc.tsv` (Theorem 5: exact $1/\sin^2\theta_{\min}$ thermal noise bound, ridge convexity, Branch C blind contraction across $\mathrm{SJR} \in [10^{-2}, 10^4]$)
   - `out/exp6_tsallis15_fenchel_young.tsv` & `out/exp6b_tsallis15_bisection.tsv` (Theorem 6: shift-invariant bisection convergence, exact Fenchel–Young identities, gradient check, tied `FLT_MAX` stability)
   - `out/exp7_gf2_crc32_and_spans.tsv` (Theorem 7: bit-exact $\mathrm{GF}(2)$ incremental CRC32 $\mathcal{O}(\log N)$ scaling & worst-case $\mathcal{O}(N \log N)$ disjoint-span verification)
   - `out/exp8_zero_gaussian_frames.tsv` (Theorem 8: FWHT-64 orthogonality, Fresnel–MGS2 orthonormality, GF(8) Kerdock coherence vs. Welch bound, Noble-8 QMC 1D discrepancy & candid 2D $(\alpha_0, \alpha_3)$ audit)
2. `make figures` — renders the 4 publication-grade vector PDFs directly from `out/*.tsv` into `../figures/`.

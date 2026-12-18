# Paper 0 — Single-Command Numerical Verification & Reproducibility Suite

This directory reproduces **every numerical verification table, bound check, and vector figure** in:

> **Unified Numerical Operators for Finite-Precision Geometry: Exact $2^E$ Equilibration, Gosset $E_8$ Multi-Shell Quantization, Symplectic Cayley–Woodbury Flows, Oblique Projectors, and Sparse Tsallis-1.5 Simplices**
> Julio Cesar Reis Filho (ORCID `0009-0002-0030-5296`), Independent Researcher / Byte-OD — Version 2.0 (superseding v1.0, DOI: `10.5281/zenodo.25334547`)

## 1. Prerequisites

- **C11 compiler** (`clang` or `gcc` with `-std=c11 -O3 -ffp-contract=off`) and `make`
- **Native library** `native/build/libscar_codec.{dylib,so}` (automatically built via `native/Makefile` if absent; zero third-party C dependencies beyond `libc`/`libm`)
- **Python 3.10+ with `matplotlib` and `numpy`** (installed directly via `pip install -r requirements.txt` or automatically resolved via optional `uv`; used strictly inside `generate_paper0_figures.py` to render vector PDF figures from the C11-emitted TSV files; zero Python exists inside `native/` or `bench_paper0_math.c`)

## 2. Single-Command Reproduction

```bash
make reproduce
```

Safe under `make -j` (stages execute in strict serialized order). The pipeline runs:
1. `make native` — compiles `bench_paper0_math.c` (`-std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror`) against `libscar_codec` and executes all **8 theorem verification suites**, writing 12 TSV tables into `out/`:
   - `out/exp1_2e_bit_exact.tsv` (Theorem 1: 277 binary32 exponent bins, 120,225 bit-exact `uint64` `ldexp`, bilateral Ruiz monotonicity, 73-decade pullback tangency, DAZ-CLZ integer extraction vs. $2^{22}$ legacy DAZ error, binary16 RNE overshoot ceiling $1 + 2^{-11}$)
   - `out/exp2_e8_deadzone_multishell.tsv` (Theorem 2: 200,000 Conway–Sloane $\mathcal{O}(8)$ FP64 & fast-FP32 optimality checks, 225/240 $\mathcal{H}_8$ Dead-Zone verification, shipped `E8-MultiShell` 0-ULP SQNR & radial efficiency, $\mathbb{Z}_2$ antipodal asymmetry $\Delta\|x-Q(x)\|_2^2 = 8c-10$, 1-sparse $3.0103$\,dB ceiling, Lloyd–Max spinor collapse check)
   - `out/exp3_c1_ternary_smoothness.tsv` & `out/exp3b_c1_hardened_and_jump.tsv` (Theorem 3: rational $C^5 \setminus C^6$ 6th-derivative jump $\mp 720/\tau^4$, exact Lipschitz peak $\frac{2^{4/3}}{3}\tau^{-2/3}$, shipped hardened derivative $\psi_{\tau,\mathrm{hard}}'$ with $\psi_{\tau,\mathrm{hard}}'(0)=1/14$, negative derivative of naive linear perturbation, subnormal/`FLT_MAX` safety)
   - `out/exp4_cayley_woodbury_symplectic.tsv` & `out/exp4b_cayley_splitting.tsv` (Theorem 4: orthogonality, adversarial singular-$A$ fallback, $\|\Omega\| = 10^{16}$ stiffness bypass, 128-layer $\mathcal{O}(1)$ reversal, Woodbury vs. dense $\mathcal{O}(D^3)$ timing, Lie–Trotter $\mathcal{O}(\Delta t^2)$ vs. 2-call symmetric Strang $\mathcal{O}(\Delta t^3)$)
   - `out/exp5_behrens_scharf_branchc.tsv` (Theorem 5: exact closed-form spectral norm equality $\|B_m(\lambda)\|_2^2$, mode-wise ambient MMSE ridge $\lambda_m^*$ vs. target-projected $\lambda_{m,\mathrm{tgt}}^*$, ridge convexity, Branch C blind contraction across $\mathrm{SJR} \in [10^{-2}, 10^4]$)
   - `out/exp6_tsallis15_fenchel_young.tsv` & `out/exp6b_tsallis15_bisection.tsv` (Theorem 6: shift-invariant bisection vs. reference active-set quadratic solver, exact Fenchel–Young & Bregman--dual-slack identity $L_{\mathrm{FY}} = D_{\Omega_{1.5}} + [\lambda^*-z_y]_+$, sharp Top-1 calibration bound $0.39052429$, gradient check, tied `FLT_MAX` stability)
   - `out/exp7_gf2_crc32_and_spans.tsv` (Theorem 7: bit-exact $\mathbb{F}_2$ incremental CRC32 $\mathcal{O}(\log N)$ scaling, worst-case $\mathcal{O}(N \log N)$ disjoint-span verification, and constructive $\mathbb{F}_2$-malleability proof: rank 32 at $L=4$\,B vs. 255/255 colliding masks at $L=5$\,B)
   - `out/exp8_zero_gaussian_frames.tsv` & `out/exp8b_noble8_2d_points.tsv` (Theorem 8: FWHT-64 orthogonality, Fresnel–MGS2 orthonormality, GF(8) modulated coherence vs. Welch bound, shipped 128-bit Split-Modular 24-prime Noble-8 QMC 1D discrepancy & 2D/XOR/lattice/$n=2^{55}$ audit vs. legacy v1 binary64)
2. `make figures` — renders the 4 publication-grade vector PDFs directly from `out/*.tsv` into `../figures/`.

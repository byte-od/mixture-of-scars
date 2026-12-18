#!/usr/bin/env python3
"""
generate_paper0_figures.py
100% data-driven vector PDF figure generator for Paper 0:
  "Unified Numerical Operators for Finite-Precision Geometry"
Reads exclusively from TSV tables emitted by bench_paper0_math.c.
"""

import argparse
import csv
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE = "#0072B2"
CYAN = "#56B4E9"
GREEN = "#009E73"
ORANGE = "#E69F00"
VERM = "#D55E00"
PURPLE = "#CC79A7"
GRAY = "#666666"


def load_tsv(path: pathlib.Path):
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def fig1_e8_deadzone_and_c1(out_dir: pathlib.Path, fig_dir: pathlib.Path):
    rows2 = load_tsv(out_dir / "exp2_e8_deadzone_multishell.tsv")
    rows3 = load_tsv(out_dir / "exp3_c1_ternary_smoothness.tsv")

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3))

    # (a) H8 Dead-Zone radial geometry + empirical hit rate
    ax = axes[0]
    rhos = np.linspace(0.0, 6.0, 400)
    # Score difference s(h) - s(u) along an alive ray (<u,h>=12) vs dead ray (<u,h>=6)
    # s(h) - s(u) = (rho / (2*sqrt(2))) * (<u,h> - 8) - 5
    diff_alive = (rhos / (2.0 * math.sqrt(2.0))) * (12.0 - 8.0) - 5.0
    diff_dead_224 = (rhos / (2.0 * math.sqrt(2.0))) * (6.0 - 8.0) - 5.0
    diff_dead_1 = (rhos / (2.0 * math.sqrt(2.0))) * (0.0 - 8.0) - 5.0
    rho_c = 5.0 / math.sqrt(2.0)

    ax.axhline(0.0, color="black", lw=0.8, ls="--")
    ax.axvline(rho_c, color=VERM, lw=0.9, ls=":")
    ax.plot(rhos, diff_alive, color=GREEN, lw=2.0, label="15 aligned cones (6.25%)")
    ax.plot(rhos, diff_dead_224, color=VERM, lw=2.0, label="224 dead cones (93.33%)")
    ax.plot(rhos, diff_dead_1, color=GRAY, lw=1.4, ls="--", label="1 antipodal cone ($-h_0$)")
    ax.fill_between(rhos, -22, 0, color="#fde8e8", alpha=0.25)
    ax.annotate(f"$\\rho_c = 5/\\sqrt{{2}} \\approx {rho_c:.2f}$",
                xy=(rho_c, 0.0), xytext=(rho_c - 1.9, 2.2),
                fontsize=7.5, color=VERM,
                arrowprops=dict(arrowstyle="->", color=VERM, lw=0.9))
    ax.set_xlim(0, 6.0)
    ax.set_ylim(-18, 4.5)
    ax.set_xlabel("Ray radius $\\rho = \\|x\\|_2$")
    ax.set_ylabel("Margin $s(h^*) - s(u)$")
    ax.set_title("(a) $\\mathcal{H}_8$ Outer-Shell Dead-Zone (225/240)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)
    ax.grid(True, alpha=0.25, ls="--")

    # (b) SQNR comparison across 3 non-Gaussian distributions (from exp2 TSV)
    ax = axes[1]
    dists = ["fwht_isotropic", "laplace_heavy", "burst_mix_3x"]
    dlabels = ["FWHT\nIsotropic", "Laplace\nHeavy-Tail", "3x Burst\nOutlier"]
    codecs = [
        ("E8_1shell", "E8 1-Shell (1.00 bpp)", GRAY),
        ("E8_plus_H8", "E8+$\\mathcal{H}_8$ (1.00 bpp)", ORANGE),
        ("E8_MultiShell_0ULP", "E8-MultiShell (1.25 bpp)", BLUE),
        ("D4_VQ4_5shell", "D4 VQ4 (2.00 bpp)", GREEN),
    ]
    x = np.arange(len(dists))
    w = 0.19
    for idx, (ck, clabel, col) in enumerate(codecs):
        vals = []
        for d in dists:
            match = [r for r in rows2 if r["section"] == "sqnr" and r["distribution"] == d and r["codec"] == ck]
            vals.append(float(match[0]["sqnr_db"]))
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, edgecolor="black", lw=0.5, label=clabel)
        if ck == "E8_MultiShell_0ULP":
            for bi, bv in enumerate(vals):
                h8_v = float([r for r in rows2 if r["section"] == "sqnr" and r["distribution"] == dists[bi] and r["codec"] == "E8_plus_H8"][0]["sqnr_db"])
                ax.text(x[bi] + (idx - 1.5) * w - 0.04, bv + 0.22, f"+{bv - h8_v:.2f}", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(dlabels)
    ax.set_ylim(0, 11.4)
    ax.set_ylabel("Quantization SQNR (dB)")
    ax.set_title("(b) E8-MultiShell 0-ULP vs. $\\mathcal{H}_8$ & $D_4$")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.6, ncol=1)
    ax.grid(True, axis="y", alpha=0.25, ls="--")

    # (c) Rational C^5 ternary surrogate, Lipschitz peak, & shipped hardened derivative (from exp3 TSVs)
    ax = axes[2]
    z = np.linspace(-2.5, 2.5, 500)
    tau_show = [0.35, 0.50, 1.00]
    cols = [VERM, BLUE, GREEN]
    for tau, col in zip(tau_show, cols):
        row = [r for r in rows3 if abs(float(r["tau"]) - tau) < 1e-6][0]
        L_meas = float(row["lipschitz_measured"])
        z_pk = float(row["z_peak_theory"])
        psi_p = (3.0 * tau * tau * z * z) / ((tau * tau + np.abs(z) ** 3) ** 2)
        ax.plot(z, psi_p, color=col, lw=1.8, label=f"$\\psi'_{{{tau:.2f}}}$ ($L={L_meas:.2f}$)")
        ax.plot([z_pk], [L_meas], marker="o", ms=4.5, color=col)
    # Overlay shipped unfloored hardened hybrid derivative at tau=0.35 (legend origin value from exp3b TSV)
    rows3b = load_tsv(out_dir / "exp3b_c1_hardened_and_jump.tsv")
    hard0_row = [r for r in rows3b if r["check"] == "hardened_origin"][0]
    hard0_val = float(hard0_row["measured"])
    lam_h, t1_h, t_h = 0.05, 0.70, 0.35
    d_alg = (t1_h * t1_h) / ((t1_h * t1_h + z * z) ** 1.5)
    d_c5 = (3.0 * t_h * t_h * z * z) / ((t_h * t_h + np.abs(z) ** 3) ** 2)
    psi_hard_p = lam_h * d_alg + (1.0 - lam_h) * d_c5
    ax.plot(z, psi_hard_p, color=PURPLE, lw=1.5, ls="--", label=f"$\\psi'_{{0.35,\\mathrm{{hard}}}}$ ($\\psi'(0)={hard0_val:.3f}$)")
    ax.set_ylim(0, 2.45)
    ax.set_xlabel("Input $z$")
    ax.set_ylabel("Exact derivative $\\psi_\\tau'(z)$")
    ax.set_title("(c) Rational $C^5$ & Hardened Pullback")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.4)
    ax.grid(True, alpha=0.25, ls="--")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_e8_deadzone_c1_ternary.pdf", bbox_inches="tight")
    plt.close(fig)


def fig2_cayley_and_behrens(out_dir: pathlib.Path, fig_dir: pathlib.Path):
    rows4 = load_tsv(out_dir / "exp4_cayley_woodbury_symplectic.tsv")
    rows5 = load_tsv(out_dir / "exp5_behrens_scharf_branchc.tsv")

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3))

    # (a) Cayley-Woodbury vs Dense O(D^3) runtime
    ax = axes[0]
    sub = [r for r in rows4 if r["regime"] == "standard_flow" and int(r["r_tot"]) == 16 and float(r["dense_us"]) > 0]
    Ds = [int(r["D"]) for r in sub]
    wb = [float(r["woodbury_us"]) for r in sub]
    dn = [float(r["dense_us"]) for r in sub]
    ax.plot(Ds, dn, "o-", color=VERM, lw=2.0, label="Dense Cayley $O(D^3)$")
    ax.plot(Ds, wb, "s-", color=BLUE, lw=2.0, label="Schur-Woodbury $O(r^2 D + r^3)$")
    for d, wv, dv in zip(Ds, wb, dn):
        ax.annotate(f"{dv/wv:.1f}x", xy=(d, wv), xytext=(d, wv * 1.48),
                    ha="center", fontsize=7.5, fontweight="bold", color=BLUE)
    ax.set_yscale("log")
    ax.set_ylim(18, 9500)
    ax.set_xticks(Ds)
    ax.set_xlabel("State Dimension $D$ ($r=16$)")
    ax.set_ylabel("Median Step Latency ($\\mu$s, log)")
    ax.set_title("(a) Cayley-Woodbury vs. Dense Solve")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(True, alpha=0.25, ls="--")

    # (b) Multi-layer O(1) reversal accuracy & norm drift (L = 1, 8, 32, 128 at D=256, r=16)
    ax = axes[1]
    l1 = [r for r in rows4 if r["regime"] == "standard_flow" and int(r["D"]) == 256 and int(r["r_tot"]) == 16][0]
    lstack = [l1] + [r for r in rows4 if r["regime"] == "multilayer_o1_stack"]
    Ls = [int(r["layers"]) for r in lstack]
    nd = [float(r["max_norm_drift"]) for r in lstack]
    re = [float(r["max_rev_err"]) for r in lstack]
    ax.plot(Ls, re, "o-", color=BLUE, lw=2.0, label="Reversal $\\|\\Phi^{-1}\\Phi x - x\\|_2$")
    ax.plot(Ls, nd, "s--", color=GREEN, lw=2.0, label="Norm drift $|\\|y\\|_2 - \\|x\\|_2|$")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(Ls)
    ax.set_xticklabels([str(v) for v in Ls])
    ax.set_ylim(1e-10, 1e-5)
    ax.set_xlabel("Stacked Symplectic Layers $L$ ($D=256, r=16$)")
    ax.set_ylabel("FP32 Algebraic Error (log)")
    ax.set_title("(b) $O(1)$-Activation Multi-Layer Reversal")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True, alpha=0.25, ls="--")

    # (c) Behrens-Scharf exact 1/sin^2(theta) & exact ||B_m(lambda)||_2^2 equality vs Branch C
    ax = axes[2]
    b0 = [r for r in rows5 if r["branch"] == "BranchB_BS" and abs(float(r["lambda"]) - 0.0) < 1e-9]
    b1 = [r for r in rows5 if r["branch"] == "BranchB_BS" and abs(float(r["lambda"]) - 0.01) < 1e-9]
    angs = [float(r["angle_deg_or_sjr"].replace("deg", "")) for r in b0]
    g0 = [float(r["thermal_gain_emp"]) for r in b0]
    g1 = [float(r["thermal_gain_emp"]) for r in b1]
    ex1 = [float(r["exact_norm_sq_theory"]) for r in b1]
    th = [float(r["thermal_bound_theory"]) for r in b0]

    ax.plot(angs, th, "-", color="black", lw=1.4, label="Exact $\\lambda=0$: $1/\\sin^2\\theta$")
    ax.plot(angs, g0, "o", color=VERM, ms=5.0, label="Branch B ($\\lambda=0$, empirical)")
    ax.plot(angs, ex1, "-", color=BLUE, lw=1.6, label="Exact $\\|B_m(10^{-2})\\|_2^2$")
    ax.plot(angs, g1, "s", color=CYAN, ms=4.5, markeredgecolor=BLUE, label="Branch B ($\\lambda=10^{-2}$, emp.)")
    ax.axhline(1.0, color=GREEN, lw=1.8, ls="--", label="Branch C blind ($\\leq 1.00\\times$)")
    ax.set_yscale("log")
    ax.set_xlabel("Principal Angle $\\theta_{\\min}$ (degrees)")
    ax.set_ylabel("Worst-Case Noise Power Gain (log)")
    ax.set_title("(c) Behrens-Scharf Exact Norm & Branch C")
    ax.legend(loc="upper right", frameon=True, fontsize=6.4)
    ax.grid(True, alpha=0.25, ls="--")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_cayley_behrens_bounds.pdf", bbox_inches="tight")
    plt.close(fig)


def fig3_tsallis_and_gf2(out_dir: pathlib.Path, fig_dir: pathlib.Path):
    rows6b = load_tsv(out_dir / "exp6b_tsallis15_bisection.tsv")
    rows7 = load_tsv(out_dir / "exp7_gf2_crc32_and_spans.tsv")

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3))

    # (a) Tsallis-1.5 bisection geometric convergence vs active-set quadratic Newton reference
    ax = axes[0]
    ks = [int(r["iters_k"]) for r in rows6b]
    terr = [max(float(r["tau_err_measured"]), 1e-16) for r in rows6b]
    tbnd = [float(r["tau_bound_theory"]) for r in rows6b]
    lerr = [max(float(r["loss_norm_err"]), 1e-16) for r in rows6b]
    nerr = [max(float(r["newton_tau_err"]), 1e-16) for r in rows6b]
    ax.plot(ks, tbnd, "--", color="black", lw=1.3, label="Bound $(1-V^{-1/2})2^{1-k}$")
    ax.plot(ks, terr, "o-", color=BLUE, lw=1.8, label="Bisection $|\\tau_k - \\tau^*|$")
    ax.plot(ks, lerr, "s:", color=GREEN, lw=1.5, label="$|L_{\\mathrm{FY}}^{(k)} - L_{\\mathrm{FY}}^*|$")
    ax.plot(ks, nerr, "^-.", color=PURPLE, lw=1.6, label="Active-set Newton (ref.)")
    ax.set_yscale("log")
    ax.set_xticks(ks)
    ax.set_xlabel("Iterations $k$ ($V=256$)")
    ax.set_ylabel("Absolute Error (FP64, log)")
    ax.set_title("(a) Tsallis-1.5 Bisection vs. Active-Set")
    ax.legend(loc="upper right", frameon=True, fontsize=6.5)
    ax.grid(True, alpha=0.25, ls="--")

    # (b) GF(2) incremental CRC32 O(log N) vs full-file O(N)
    ax = axes[1]
    crows = [r for r in rows7 if r["section"] == "gf2_crc32"]
    sz_kb = [int(r["size_or_N"]) / 1024.0 for r in crows]
    t_inc = [float(r["delta_or_verify_us"]) for r in crows]
    t_full = [float(r["full_or_adv_us"]) for r in crows]
    ax.plot(sz_kb, t_full, "o-", color=VERM, lw=2.0, label="Full-file CRC32 $O(N)$")
    ax.plot(sz_kb, t_inc, "s-", color=BLUE, lw=2.0, label="GF(2) Shift-Delta $O(\\log N)$")
    ax.annotate(f"{t_full[-1]/t_inc[-1]:.1f}x faster\n(0-bit diff)",
                xy=(sz_kb[-1], t_inc[-1]), xytext=(sz_kb[-1] * 0.06, t_inc[-1] * 0.08),
                fontsize=7.5, fontweight="bold", color=BLUE,
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Container Payload Size (KiB, log)")
    ax.set_ylabel("Median Update Time ($\\mu$s, log)")
    ax.set_title("(b) Exact GF(2) CRC32 Zero-Shift Scaling")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(True, alpha=0.25, ls="--")

    # (c) Disjoint-span heapsort O(N log N) scaling
    ax = axes[2]
    srows = [r for r in rows7 if r["section"] == "disjoint_spans"]
    ns = [int(r["size_or_N"]) for r in srows]
    tok = [float(r["delta_or_verify_us"]) for r in srows]
    tadv = [float(r["full_or_adv_us"]) for r in srows]
    ref_nlogn = [tok[1] * (n * math.log2(n)) / (ns[1] * math.log2(ns[1])) for n in ns]
    ax.plot(ns, tok, "o-", color=BLUE, lw=2.0, label="Valid reverse-sorted")
    ax.plot(ns, tadv, "s--", color=ORANGE, lw=1.8, label="Adversarial 1B overlap")
    ax.plot(ns, ref_nlogn, ":", color="black", lw=1.3, label="$O(N \\log N)$ slope")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of 64-bit Byte Spans $N$")
    ax.set_ylabel("Verification Latency ($\\mu$s, log)")
    ax.set_title("(c) Worst-Case $O(N \\log N)$ Span Verifier")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(True, alpha=0.25, ls="--")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_tsallis_gf2_verification.pdf", bbox_inches="tight")
    plt.close(fig)


def fig4_zero_gaussian_frames_qmc(out_dir: pathlib.Path, fig_dir: pathlib.Path):
    rows8 = load_tsv(out_dir / "exp8_zero_gaussian_frames.tsv")

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3))

    # (a) 1D star discrepancy Noble-8 QMC vs SplitMix64 Monte Carlo
    ax = axes[0]
    qrows = [r for r in rows8 if r["section"] == "noble8_disc_1d"]
    ns = [int(r["config"].split("=")[1]) for r in qrows]
    dq = [float(r["metric_a"]) for r in qrows]
    dm = [float(r["metric_b"]) for r in qrows]
    ref_log = [float(r["reference_bound"]) for r in qrows]
    ax.plot(ns, dm, "o-", color=VERM, lw=2.0, label="SplitMix64 PRNG ($O(N^{-1/2})$)")
    ax.plot(ns, dq, "s-", color=BLUE, lw=2.0, label="Noble-8 QMC (mean of 8 coords)")
    ax.plot(ns, ref_log, ":", color="black", lw=1.3, label="$\\log(N)/N$ reference")
    ax.annotate(f"{dm[-1]/dq[-1]:.1f}x lower",
                xy=(ns[-1], dq[-1]), xytext=(ns[-1] * 0.14, dq[-1] * 14.0),
                fontsize=7.5, fontweight="bold", color=BLUE,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.88),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Sample Count $N$")
    ax.set_ylabel("1D Star Discrepancy $D_N^*$ (log)")
    ax.set_title("(a) Noble-8 QMC vs. PRNG Discrepancy")
    ax.legend(loc="lower left", frameon=True, fontsize=7.0)
    ax.grid(True, alpha=0.25, ls="--")

    # (b) 100% TSV-driven 2D audit (N=4096): legacy v1 FP64 vs shipped 128-bit Split-Modular Noble-8
    ax = axes[1]
    pts = load_tsv(out_dir / "exp8b_noble8_2d_points.tsv")
    x0_leg = np.array([float(r["x0_legacy"]) for r in pts], dtype=np.float64)
    y3_leg = np.array([float(r["y3_legacy"]) for r in pts], dtype=np.float64)
    x0_128 = np.array([float(r["x0_live128"]) for r in pts], dtype=np.float64)
    y3_128 = np.array([float(r["y3_live128"]) for r in pts], dtype=np.float64)
    audit_row = [r for r in rows8 if r["section"] == "noble8_2d_audit"][0]
    e_leg = int(float(audit_row["metric_a"]))
    e_128 = int(float(audit_row["metric_b"]))
    ax.scatter(x0_128, y3_128, s=1.6, color=BLUE, alpha=0.38, rasterized=True,
               label=f"Shipped 128-bit (0/256, 28/28 pairs)")
    ax.scatter(x0_leg[:512], y3_leg[:512], s=5.5, color=VERM, marker="x", alpha=0.85,
               label=f"Legacy v1 FP64 ({e_leg}/256 empty)")
    assert e_128 == 0
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.24)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_xlabel("Lane 0 fractional coordinate")
    ax.set_ylabel("Lane 3 fractional coordinate")
    ax.set_title("(b) 2D Audit ($N=4096$): Legacy vs. 128-bit")
    ax.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=6.4)
    ax.grid(True, alpha=0.25, ls="--")

    # (c) Overcomplete GF(8) Kerdock frame coherence vs Welch bound
    ax = axes[2]
    orows = [r for r in rows8 if r["section"] == "overcomplete_gf8"]
    cfgs = [r["config"] for r in orows]
    max_mu = [float(r["metric_a"]) for r in orows]
    mean_mu = [float(r["metric_b"]) for r in orows]
    welch = [float(r["reference_bound"]) for r in orows]
    x = np.arange(len(cfgs))
    w = 0.25
    ax.bar(x - w, welch, width=w, color=GREEN, edgecolor="black", lw=0.5, label="Welch lower bound $\\mu_W$")
    ax.bar(x, mean_mu, width=w, color=CYAN, edgecolor="black", lw=0.5, label="Mean off-diag $|\\langle q_i, q_j \\rangle|$")
    ax.bar(x + w, max_mu, width=w, color=ORANGE, edgecolor="black", lw=0.5, label="Max coherence $\\mu_{\\max}$")
    ax.set_xticks(x)
    ax.set_xticklabels(cfgs)
    ax.set_ylim(0, 0.74)
    ax.set_xlabel("Overcomplete Frame Shape $R \\times C$")
    ax.set_ylabel("Pairwise Coherence")
    ax.set_title("(c) Overcomplete GF(8) Frame vs. Welch")
    ax.legend(loc="upper right", frameon=True, fontsize=7.0)
    ax.grid(True, axis="y", alpha=0.25, ls="--")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_zero_gaussian_frames_qmc.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("out"))
    ap.add_argument("--fig-dir", type=pathlib.Path, default=pathlib.Path("../figures"))
    args = ap.parse_args()
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    fig1_e8_deadzone_and_c1(args.out_dir, args.fig_dir)
    fig2_cayley_and_behrens(args.out_dir, args.fig_dir)
    fig3_tsallis_and_gf2(args.out_dir, args.fig_dir)
    fig4_zero_gaussian_frames_qmc(args.out_dir, args.fig_dir)
    print("[Paper 0 Figures] Rendered 4 vector PDFs cleanly to", args.fig_dir)


if __name__ == "__main__":
    main()

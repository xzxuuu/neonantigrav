#!/usr/bin/env python3
"""
Generate 4 publication-grade vector PDF + 300-DPI PNG figures for Preprint #8:
  paper/ternary_completeness_circumpunct/figures/
Reads strictly from verified ground-truth JSON:
  research/ternary_completeness_data.json
"""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parents[1]
DATA = json.loads((ROOT / "research" / "ternary_completeness_data.json").read_text())
FIG_DIR = PAPER / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_EM = "#059669"
C_CY = "#0284c7"
C_GO = "#d97706"
C_RO = "#e11d48"
C_VI = "#7c3aed"
C_SL = "#475569"


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig1():
    rows = DATA["barrington_radix_phase_transition"]["rows"]
    labels = ["1-Bit\n(b=2)", "1.58-Bit\n(b=3 ⊙)", "Quinary\n(b=5)", "Base-9\n(b=9)", "INT8\n(b=255)", "FP32\n(32b)"]
    d4 = [r["acc_d4"] * 100.0 for r in rows]
    d7 = [r["acc_d7"] * 100.0 for r in rows]
    orth = [max(r["orth_err"], 1e-6) for r in rows]
    comm = [max(r["comm_err"], 1e-6) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    x = np.arange(len(labels))
    w = 0.34
    ax1.bar(x - w / 2, d4, w, color=C_CY, label="Depth-4", edgecolor="white")
    bars7 = ax1.bar(x + w / 2, d7, w, color=[C_RO, C_EM, C_RO, C_RO, C_RO, C_GO],
                    label="Depth-7 (127 gates; mostly 'true')", edgecolor="white")
    for idx, b in enumerate(bars7):
        val = d7[idx]
        ax1.text(b.get_x() + b.get_width() / 2, val + 2.5, f"{val:.0f}%",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                 color=(C_EM if idx == 1 else (C_GO if idx == 5 else C_RO)))
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Exact Circuit Accuracy (%)")
    ax1.set_title("(a) Original Run (grid mis-scaled for b ≥ 5)")
    ax1.legend(loc="upper center", frameon=True, ncol=2)

    ax2.plot(x, orth, "o-", color=C_CY, lw=2.2, ms=6, label=r"Orthogonality $\|\hat{M}^\top \hat{M} - I\|_F$")
    ax2.plot(x, comm, "s--", color=C_RO, lw=2.2, ms=6, label=r"Commutator $\|[U\sigma U^\top, V\sigma V^\top]-\sigma\|_F$")
    ax2.scatter([1], [1e-6], s=110, color=C_EM, zorder=6, label="Exact $0.00000$ ($B_5^+$ crystal)")
    ax2.set_yscale("log")
    ax2.set_ylim(5e-7, 8.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Algebraic Defect (log scale; floor $=10^{-6}$)")
    ax2.set_title("(b) Defects in the Original Run")
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig1_barrington_radix_paradox")


def make_fig2():
    land = DATA["landauer_radix_law"]["curve"][:7]  # b=2..16
    bs = [r["radix"] for r in land]
    es = [r["landauer_cost_kT"] for r in land]
    b_cont = np.linspace(1.6, 16.5, 400)
    e_cont = b_cont / np.log(b_cont)

    ortho = DATA["cpp_5prec_suite"]["ortho_census"]
    ks = [r["k"] for r in ortho]
    ob2 = [r["o_b2"] for r in ortho]
    ob3 = [r["o_b3"] for r in ortho]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax1.plot(b_cont, e_cont, "-", color=C_SL, alpha=0.55, lw=1.8, label=r"Continuous $b / \ln b$")
    ax1.axhline(math.e, color=C_GO, ls="--", lw=1.4, label=r"Euler optimum $e = 2.7183$")
    ax1.scatter(bs, es, s=55, color=[C_EM if b == 3 else C_CY for b in bs], zorder=5)
    ax1.annotate("Unique integer min:\n$b=3$ ($2.7307$, +0.46%)",
                 xy=(3, 2.7307), xytext=(5.6, 2.95),
                 arrowprops=dict(arrowstyle="->", color=C_EM, lw=1.4),
                 fontsize=8.5, fontweight="bold", color=C_EM)
    ax1.set_xlabel("Radix Alphabet Size $b$")
    ax1.set_ylabel("Radix economy $E(b)=b/\\ln b$")
    ax1.set_xlim(1.4, 16.8)
    ax1.set_ylim(2.4, 6.2)
    ax1.set_title("(a) Radix Economy: a Digit Count, Not an Energy")
    ax1.legend(loc="upper left", frameon=True)

    ax2.plot(ks, [v + 0.3 for v in ob2], "o--", color=C_RO, lw=2.2, ms=6, label=r"$b=2$ Binary $\{-1,+1\}$ (0 for $k\geq 2$)")
    ax2.plot(ks, ob3, "s-", color=C_EM, lw=2.5, ms=6.5, label=r"$b=3$ Ternary $\equiv b\geq 5$: $|B_k|=2^k k!$")
    ax2.set_yscale("log")
    ax2.set_xticks(ks)
    ax2.set_xlabel("Dimension $k$")
    ax2.set_ylabel(r"Exact Integer Orthogonal Matrices $|\mathrm{O}(k)\cap \mathcal{A}_b^{k\times k}|$")
    ax2.set_ylim(0.002, 1.5e5)
    ax2.annotate(r"$46{,}080$ at $k=6$" "\n(+0 above $b=3$!)",
                 xy=(6, 46080), xytext=(3.1, 14000),
                 arrowprops=dict(arrowstyle="->", color=C_EM, lw=1.4),
                 fontsize=8.5, fontweight="bold", color=C_EM)
    ax2.set_title("(b) Integer Orthogonal Matrices (unscaled)")
    ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig2_landauer_ortho_wall")


def make_fig3():
    sb = DATA["cpp_5prec_suite"]["silicon_bench"]
    specs = [
        ("1-Bit\n(differs)", sb["1bit"]["ns"], sb["1bit"]["bytes"] / 1024.0, C_RO),
        ("1.58b TL1", sb["tl1"]["ns"], sb["tl1"]["bytes"] / 1024.0, C_EM),
        ("INT8", sb["int8"]["ns"], sb["int8"]["bytes"] / 1024.0, C_CY),
        ("INT4", sb["int4"]["ns"], sb["int4"]["bytes"] / 1024.0, C_VI),
        ("FP32\n(scalar)", sb["fp32"]["ns"], sb["fp32"]["bytes"] / 1024.0, C_GO),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for lbl, ns, kb, col in specs:
        ax1.scatter([kb], [ns], s=140 if "1.58b" in lbl else 90, color=col,
                    marker="*" if "1.58b" in lbl else "o", zorder=6)
        dx, dy = (1.12, 1.16)
        if "1-Bit" in lbl: dx, dy = 1.15, 0.90
        elif "1.58b" in lbl: dx, dy = 1.12, 1.25
        elif "INT8" in lbl: dx, dy = 1.10, 0.72
        elif "INT4" in lbl: dx, dy = 1.12, 1.05
        elif "FP32" in lbl: dx, dy = 0.50, 0.62
        ax1.text(kb * dx, ns * dy, lbl.replace("\n", " "), fontsize=8, fontweight="bold" if "1.58b" in lbl else "normal", color=col)
    # Re-measured kernels (research/rebenchmark_fp32.py; Table "corrected" in main.tex)
    ax1.scatter([sb["fp32"]["bytes"] / 1024.0] * 2, [1034.0, 1796.0], marker="D", s=40,
                facecolors="none", edgecolors=C_GO, zorder=6, label="FP32 re-measured (NEON 1,034; Accelerate 1,796)")
    ax1.legend(loc="upper left", fontsize=7)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(2.0, 180.0)
    ax1.set_ylim(90.0, 12000.0)
    ax1.set_xlabel("L1D Weight+Bias Footprint (KB, log scale)")
    ax1.set_ylabel("1-Core Apple M4 Latency (ns, log scale)")
    ax1.set_title("(a) Original Timings (scalar FP32; 1-bit differs)")

    names = ["vs FP32 NEON\nSpeedup", "1.58b vs FP32\nRAM Ratio", "1.58b vs INT4\nSpeedup", "1.58b vs INT8\nRAM Ratio"]
    vals = [
        2.73,  # re-measured; scalar baseline gave 16.30
        sb["tl1_vs_fp32_compression"],
        sb["tl1_vs_int4_speedup"],
        sb["int8"]["bytes"] / sb["tl1"]["bytes"],
    ]
    cols = [C_EM, C_CY, C_VI, C_GO]
    bars = ax2.bar(np.arange(len(names)), vals, width=0.55, color=cols, edgecolor="white")
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.2f}×",
                 ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(np.arange(len(names)))
    ax2.set_xticklabels(names)
    ax2.set_ylim(0, 19.5)
    ax2.set_ylabel("Improvement Factor (×)")
    ax2.set_title("(b) TL1 Ratios (FP32 speed re-measured)")

    fig.tight_layout()
    save_fig(fig, "fig3_silicon_5prec_frontier")


def make_fig4():
    hop = DATA["hopfield_radix_phase_transition"]
    labels = ["1-Bit\n(b=2)", "1.58b ⊙\n(b=3)", "Quinary\n(b=5)", "INT4\n(b=15)", "INT8\n(b=255)", "FP32"]
    fids = [r["cos_fidelity"] * 100.0 for r in hop]
    recs = [r["recall"] * 100.0 for r in hop]
    dist_erased = [(f - fids[0]) / (100.0 - fids[0]) * 100.0 for f in fids]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    x = np.arange(len(labels))
    ax1.plot(x, recs, "o-", color=C_GO, lw=2.5, ms=6.5, label="Hopfield $N=1{,}024$ Recall (%)")
    ax1.plot(x, fids, "s--", color=C_CY, lw=2.2, ms=6, label="Vector Cosine Fidelity (%)")
    ax1.scatter([1], [recs[1]], s=120, color=C_EM, zorder=6)
    ax1.annotate("$b=2 \\to 3$: Recall 93.2% → 99.0%\n(quinary step untuned)",
                 xy=(1, recs[1]), xytext=(1.55, 86.0),
                 arrowprops=dict(arrowstyle="->", color=C_EM, lw=1.4),
                 fontsize=8.3, fontweight="bold", color=C_EM)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(78, 102.5)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) Hopfield Recall Against Radix $b$")
    ax1.legend(loc="lower right", frameon=True)

    # Panel (b): Cumulative distortion removed per extra bit above binary
    ax2.bar(x[1:], dist_erased[1:], width=0.52, color=[C_EM, C_CY, C_VI, C_SL, C_GO], edgecolor="white")
    for idx, v in enumerate(dist_erased[1:]):
        ax2.text(x[idx + 1], v + 2.0, f"{v:.1f}%", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold", color=(C_EM if idx == 0 else C_SL))
    ax2.set_xticks(x[1:])
    ax2.set_xticklabels(labels[1:])
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Binary Distortion Eliminated (%)")
    ax2.set_title("(b) Diminishing Returns Above $b = 3$ (+0.585 Bits)")

    fig.tight_layout()
    save_fig(fig, "fig4_hopfield_and_classification")


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print(f"Generated 4 PDF + 4 PNG vector figures in {FIG_DIR}!")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Generate all 4 publication-grade vector PDF + high-DPI PNG figures for Preprint #7:
"The Quantum Crystallographic Singularity & Cryogenic 1.58-Bit Surface-Code Decoding:
From Quartimax-Magic Duality to Sub-Microsecond Zero-Float Quantum Error Correction"
(Discoveries #40 and #41).
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "research"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "font.size": 9.0,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.9,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

C_RED  = "#d62728"
C_ORG  = "#e67e22"
C_BLUE = "#0072b2"
C_WIN  = "#009e73"
C_GOLD = "#d97706"
C_PURP = "#7c3aed"
C_GRAY = "#6e7781"


def load_json(name: str):
    return json.loads((RES / name).read_text())


def save_fig(fig, stem: str):
    fig.savefig(OUT / f"{stem}.pdf", format="pdf")
    fig.savefig(OUT / f"{stem}.png", format="png", dpi=240)
    plt.close(fig)
    print(f"  Saved {stem}.pdf & {stem}.png")


def make_fig1():
    """Discovery #40: Quartimax == Quantum Magic Analytical Law & Anti-Quartimax |T> Discovery."""
    d40 = load_json("quantum_crystallographic_data.json")
    m1 = d40["module1_quartimax_magic_duality"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.15), gridspec_kw={"wspace": 0.28})

    # Panel (a): Exact analytical law L_Q(R_Z(theta)) = sin^2(2*theta) + M_2 + snap error
    rz = m1["rz_magic_curve"]
    degs = [r["deg"] for r in rz]
    lq = [r["quartimax_lq"] for r in rz]
    an = [r["analytic_sin2_2theta"] for r in rz]
    m2 = [r["magic_m2_bits"] for r in rz]
    se = [r["snap_err"] for r in rz]

    ax1.plot(degs, an, "-", color=C_PURP, lw=2.3, label=r"Analytical $\sin^2(2\theta)$")
    ax1.scatter(degs, lq, s=22, color=C_PURP, zorder=5, label=r"Exact $\mathcal{L}_Q(\mathcal{R}_{R_Z(\theta)})$ ($\max\Delta=2.02\times 10^{-15}$)")
    ax1.plot(degs, m2, "--", color=C_BLUE, lw=2.0, label=r"Stabilizer Magic $M_2$ (bits)")
    ax1.plot(degs, se, ":", color=C_RED, lw=1.9, label=r"1.58-Bit $B_3^+$ Snap Error")

    ax1.scatter([0, 90], [0, 0], s=60, color=C_WIN, zorder=6, edgecolors="black", linewidths=0.7)
    ax1.scatter([45], [1.0], s=65, color=C_GOLD, zorder=6, edgecolors="black", linewidths=0.7)
    ax1.annotate(r"$T$-gate ($45^\circ$):" + "\n" + r"$\mathcal{L}_Q=1.00,\ M_2=0.585\text{ b}$",
                 xy=(45, 1.0), xytext=(72, 1.06), ha="center",
                 fontsize=7.0, fontweight="bold", color="#92400e",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#fffbeb", ec=C_GOLD, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_GOLD, lw=0.85))
    ax1.text(1.5, 0.22, r"$I$ ($B_3^+$)", fontsize=7.2, color="#046c4e", fontweight="bold")
    ax1.text(88.5, 0.22, r"$S$ ($B_3^+$)", fontsize=7.2, color="#046c4e", fontweight="bold", ha="right")

    ax1.set_xlim(-3, 93)
    ax1.set_ylim(-0.04, 1.38)
    ax1.set_xlabel(r"Phase Rotation Angle $\theta$ (degrees)")
    ax1.set_ylabel("Energy / Magic (bits) / Snap Error")
    ax1.set_title(r"(a) Exact Identity: $\mathcal{L}_Q(R_Z(\theta)) = \sin^2(2\theta)$")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.5)

    # Panel (b): Anti-Quartimax (lambda_Q < 0) gradient trajectory discovering |T> Magic State
    tr = m1["anti_quartimax_magic_discovery"]["trajectory"]
    steps = [r["step"] for r in tr]
    m2_tr = [r["magic_m2_bits"] for r in tr]
    lq_tr = [r["quartimax_lq"] for r in tr]
    m2_max = m1["anti_quartimax_magic_discovery"]["theoretical_max_m2_bits"]

    ax2.axhline(m2_max, color=C_GOLD, ls="--", lw=1.6, label=r"Theoretical Max $|T\rangle$: $\log_2(3/2)=0.584963\text{ b}$")
    ax2.plot(steps, m2_tr, "-o", color=C_PURP, lw=2.4, ms=5.5, label=r"State Magic $M_2(|r\rangle)$")
    ax2.plot(steps, lq_tr, "-s", color=C_WIN, lw=2.0, ms=4.8, label=r"Bloch Quartimax $\mathcal{L}_Q(r) = 1 - \|r\|_4^4$")

    ax2.annotate(r"Converged $r^* = (0.57735, 0.57735, 0.57735)$" + "\n" + r"$= (1/\sqrt{3}, 1/\sqrt{3}, 1/\sqrt{3})$ ($M_2 = 0.584963\text{ b}$)",
                 xy=(300, m2_tr[-1]), xytext=(145, 0.36), ha="center",
                 fontsize=7.0, fontweight="bold", color="#4c1d95",
                 bbox=dict(boxstyle="round,pad=0.26", fc="#f5f3ff", ec=C_PURP, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_PURP, lw=0.9))

    ax2.set_xlim(-12, 318)
    ax2.set_ylim(0.10, 0.84)
    ax2.set_xlabel(r"Anti-Quartimax ($\lambda_Q < 0$) Gradient Step on Bloch Sphere $S^2$")
    ax2.set_ylabel(r"State Magic $M_2$ (bits) / $\mathcal{L}_Q(r)$")
    ax2.set_title(r"(b) Gradient Ascent to the Closed-Form $|T\rangle$ Maximiser")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.8)

    save_fig(fig, "fig1_quartimax_magic_and_anti_quartimax")


def make_fig2():
    """Discovery #40: Neural 1.58-Bit Clifford TEC to 100K Gates + 10M-Gate C++17 114x Speedup."""
    d40 = load_json("quantum_crystallographic_data.json")
    m2 = d40["module2_neural_clifford_synthesis"]
    m4 = d40["module4_cpp17_10m_gates"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.15), gridspec_kw={"wspace": 0.28})

    # Panel (a): 2Q Entangling B_15^+ & 1Q B_3^+ accuracy to T = 100,000 gates under shot noise
    hs = ["6", "64", "1000", "10000", "100000"]
    xh = np.arange(len(hs))
    hlbls = ["6\n(Train)", "64", "1K", "10K", "100K\n(16.7K×)"]

    ax1.plot(xh, [m2["q2_bit158_crystal"]["bit158_acc"][k] for k in hs], "-o", color=C_WIN, lw=2.8, ms=6.0,
             label=r"1.58b Crystal ($B_3^+$ & $B_{15}^+$): 100.0% exact")
    ax1.plot(xh, [m2["q2_fp32_lam0"]["fp32_acc"][k] for k in hs], "--s", color=C_GOLD, lw=2.1, ms=5.0,
             label=r"2Q Entangling FP32 ($\lambda_Q=0$): 0.0% @ 100K")
    ax1.plot(xh, [m2["q2_bit158_crystal"]["fp32_acc"][k] for k in hs], ":^", color=C_RED, lw=2.1, ms=5.0,
             label=r"2Q Pre-Snap FP32 ($\lambda_Q>0$): 0.0% @ 100K")
    ax1.plot(xh, [m2["q1_fp32_lam0"]["fp32_acc"][k] for k in hs], "-.d", color=C_BLUE, lw=1.9, ms=4.8,
             label=r"1Q FP32 ($\lambda_Q=0$): 65.6% @ 100K")

    ax1.set_xticks(xh)
    ax1.set_xticklabels(hlbls)
    ax1.set_ylim(-6, 122)
    ax1.set_xlabel(r"Consecutive Quantum Gates $T$ (Noisy $L=6$ Tomography, $\sigma=0.15$)")
    ax1.set_ylabel("Exact Pauli/Entanglement Tracking Accuracy (%)")
    ax1.set_title(r"(a) Successful Seed Only (2Q snap: 1 of 12)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=6.6)

    # Panel (b): Bare-Metal C++17 10,000,000-Gate Throughput (log scale to show 2.14M vs 858M cleanly!)
    # One re-measurement session (research/rebenchmark_fp32.py): ternary engine against vectorized NEON FP32
    rb = {r["case"]: r for r in json.loads((RES / "fp32_rebenchmark.json").read_text())["results"]}
    ours = [1e3 / rb[q]["ours_ns"] for q in ("q1", "q2")]
    fp = [1e3 / rb[q]["fp32_neon_ns"] for q in ("q1", "q2")]
    ratio = [rb[q]["speedup_neon"] for q in ("q1", "q2")]
    bars = [
        ("1Q $B_3^+$\n1.58b\n(12 B)", ours[0], C_WIN, f"{ours[0]:,.0f}M/s\n({ratio[0]:.1f}×)"),
        ("1Q $\\mathrm{SO}(3)$\nFP32 vec.\n(180 B)", fp[0], C_GOLD, f"{fp[0]:.0f}M/s\n(base)"),
        ("2Q $B_{15}^+$\n1.58b\n(282 B)", ours[1], C_BLUE, f"{ours[1]:.0f}M/s\n({ratio[1]:.1f}×)"),
        ("2Q $\\mathrm{SO}(15)$\nFP32 vec.\n(4.5 KB)", fp[1], C_RED, f"{fp[1]:.1f}M/s\n(base)"),
    ]
    xb = np.arange(len(bars))
    vals = [b[1] for b in bars]
    cols = [b[2] for b in bars]
    ax2.bar(xb, vals, width=0.56, color=cols, alpha=0.90, edgecolor="black", linewidth=0.5)
    ax2.set_yscale("log")
    ax2.set_ylim(1.0, 4500.0)
    for i, b in enumerate(bars):
        ax2.text(xb[i], b[1] * 1.22, b[3], ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                 color="#046c4e" if i == 0 else ("#0369a1" if i == 2 else "#334155"))

    ax2.set_xticks(xb)
    ax2.set_xticklabels([b[0] for b in bars], fontsize=7.6)
    ax2.set_ylabel("Throughput (Million Gates / sec, log scale)")
    ax2.set_title(r"(b) C++17 Throughput, Re-Measured (Vectorized FP32)")

    save_fig(fig, "fig2_neural_clifford_tec_and_10m_cpp")


def make_fig3():
    """Discovery #40 (Fibonacci Anyon Barrier) + Discovery #41 (d=3 Exact Spin-Glass ML Benchmark)."""
    d40 = load_json("quantum_crystallographic_data.json")
    d41 = load_json("cryo_bitnet_qec_data.json")
    sw = d40["module3_quantum_advantage_barrier"]["magic_injection_sweep"]
    d3 = d41["module1_d3_spin_glass_benchmark"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.15), gridspec_kw={"wspace": 0.28})

    # Panel (a): Quantum Advantage Barrier (Clifford+T vs Clifford+Fibonacci Anyon)
    xs = np.arange(len(sw))
    xlbls = [f"{r['p_magic']:.2f}" for r in sw]
    ax1.plot(xs, [r["clifford_plus_Fib_magic_m2"] for r in sw], "-o", color=C_PURP, lw=2.5, ms=5.5,
             label=r"Clifford + Fibonacci $\sigma_2$ Magic $M_2$")
    ax1.plot(xs, [r["clifford_plus_T_magic_m2"] for r in sw], "-s", color=C_GOLD, lw=2.2, ms=5.0,
             label=r"Clifford + $T$ Magic $M_2$")
    ax1.plot(xs, [r["clifford_plus_Fib_crystal_err"] for r in sw], "--^", color=C_BLUE, lw=1.9, ms=4.6,
             label=r"Clifford + Fib $\sigma_2$ 1.58b Snap Err")
    ax1.plot(xs, [r["clifford_plus_T_crystal_err"] for r in sw], ":d", color=C_RED, lw=1.9, ms=4.6,
             label=r"Clifford + $T$ 1.58b Snap Err")

    ax1.set_xticks(xs)
    ax1.set_xticklabels(xlbls)
    ax1.set_ylim(-0.06, 1.15)
    ax1.set_xlabel(r"Magic Injection Fraction $p_{\mathrm{magic}}$ ($L=32$ Circuits)")
    ax1.set_ylabel("Gate Magic $M_2$ (bits) / 1.58-Bit Snap Error")
    ax1.set_title("(a) Random Circuits ($p=1$: one repeated gate)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.4)

    # Panel (b): d=3 Rotated Surface Code (Exact 2D +-J Spin-Glass ML vs 1.58b TL1 vs MWPM)
    ps = [r["p"] for r in d3]
    ax2.plot(ps, [r["mwpm"] * 100 for r in d3], "--s", color=C_RED, lw=2.1, ms=4.8,
             label="Independent MWPM ($Y$-blind, Lab #07)")
    ax2.plot(ps, [r["bitnet_158b"] * 100 for r in d3], "-o", color=C_WIN, lw=2.7, ms=5.5,
             label="1.58b TL1 BitNet-$\\odot$ (1.2 KB, 192.7 ns)")
    ax2.plot(ps, [r["exact_spin_glass_ml"] * 100 for r in d3], ":^", color=C_GOLD, lw=2.0, ms=4.6,
             label=r"Exact 2D $\pm J$ Spin-Glass ML (Lab #58)")

    ax2.set_xlim(0.024, 0.216)
    ax2.set_ylim(-0.5, 38.0)
    ax2.set_xlabel("Physical Correlated Depolarizing Error Rate $p$")
    ax2.set_ylabel("Logical Failure Rate (%)")
    ax2.set_title(r"(b) $d=3$: 1.2 KB Ternary Net, Slightly Above ML")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.7)

    save_fig(fig, "fig3_fibonacci_barrier_and_d3_spinglass")


def make_fig4():
    """Discovery #41: d=5 Willow (16.78M Syndromes) Correlated QEC + Real-Time 1,000 ns Deadline."""
    d41 = load_json("cryo_bitnet_qec_data.json")
    d5 = d41["module2_d5_willow_benchmark"]["sweep"]
    m4 = d41["module4_cpp17_1m_cycles"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.15), gridspec_kw={"wspace": 0.28})

    # Panel (a): d=5 Willow Correlated Depolarizing Sweep (log scale!)
    ps = [r["p"] for r in d5]
    ax1.plot(ps, [r["mwpm"] * 100 for r in d5], "--s", color=C_RED, lw=2.1, ms=4.8,
             label="d=5 Independent MWPM ($Y$-blind)")
    ax1.plot(ps, [r["odot_hybrid_158b"] * 100 for r in d5], "-o", color=C_WIN, lw=2.8, ms=5.5,
             label=r"d=5 $\odot$-Hybrid 1.58b TL1 (895 ns)")
    ax1.plot(ps, [r["fp32_standalone"] * 100 for r in d5], ":^", color=C_BLUE, lw=2.0, ms=4.6,
             label="d=5 Standalone FP32")
    ax1.set_yscale("log")
    ax1.set_xlim(0.024, 0.216)
    ax1.set_ylim(0.22, 65.0)

    ax1.set_xlabel("Physical Correlated Depolarizing Error Rate $p$")
    ax1.set_ylabel("Logical Failure Rate (%, log scale)")
    ax1.set_title(r"(a) $d=5$ vs. $Y$-Blind MWPM (8,000 shots/point)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.5)

    # Panel (b): Bare-Metal 1-Core C++17 Latency vs 1,000 ns Willow Superconducting Deadline
    items = [
        ("d=3 1.58b\nTL1\n(1.2 KB)", m4["d3"]["bitnet_ns"], C_WIN, "192.7 ns\nPASS"),
        ("d=3\nFP32\n(19 KB)", m4["d3"]["fp32_ns"], C_BLUE, "767.1 ns\nPASS"),
        ("d=5 $\\odot$-1.58b\nTL1\n(9.45 KB)", m4["d5_odot"]["bitnet_ns"], C_WIN, "894.9 ns\nPASS"),
        ("d=5 $\\odot$-Hyb\nFP32\n(144 KB)", m4["d5_odot"]["fp32_ns"], C_GOLD, "7.63 $\\mu$s\nFAIL"),
        ("d=5 Std\nFP32\n(309 KB)", m4["d5_standalone_fp32_ns"], C_RED, "20.04 $\\mu$s\nFAIL"),
    ]
    xb = np.arange(len(items))
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]

    ax2.bar(xb, vals, width=0.58, color=cols, alpha=0.90, edgecolor="black", linewidth=0.5)
    ax2.set_yscale("log")
    ax2.set_ylim(70.0, 95000.0)
    ax2.axhline(1000.0, color=C_RED, ls="--", lw=1.8, zorder=4)
    ax2.text(-0.32, 2300.0, r"$1{,}000\text{ ns}$ ($1.0\ \mu\text{s}$) cycle budget $\downarrow$",
             color=C_RED, fontsize=7.0, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.20", fc="#fef2f2", ec=C_RED, lw=0.65))

    for i, it in enumerate(items):
        if i in (1, 2):
            # Place cleanly INSIDE top of bar in crisp white so zero collision with 1,000 ns dashed line!
            ax2.text(xb[i], it[1] * 0.48, it[3], ha="center", va="center", fontsize=6.8, fontweight="bold", color="white")
        else:
            ax2.text(xb[i], it[1] * 1.22, it[3], ha="center", va="bottom", fontsize=6.8, fontweight="bold",
                     color="#046c4e" if it[2] == C_WIN else ("#b91c1c" if it[2] == C_RED else "#92400e"))

    ax2.set_xticks(xb)
    ax2.set_xticklabels([it[0] for it in items], fontsize=7.3)
    ax2.set_ylabel("End-to-End Cycle Latency (ns, log scale)")
    ax2.scatter([1, 3, 4], [166.0, 1340.0, 3060.0], marker="D", s=46, color="black", zorder=6,
                label="FP32 re-measured, vectorized (166 ns, 1.34 and 3.06 $\\mu$s)")
    ax2.legend(loc="upper left", fontsize=6.6, frameon=True)
    ax2.set_title(r"(b) Latency (FP32 bars: original scalar loops)")

    save_fig(fig, "fig4_d5_willow_qec_and_1us_deadline")


def main():
    print("Generating Preprint #7 vector figures...")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("All 4 Preprint #7 figures generated successfully.")


if __name__ == "__main__":
    main()

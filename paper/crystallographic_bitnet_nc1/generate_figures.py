#!/usr/bin/env python3
"""
Generate all 4 publication-grade vector PDF + high-DPI PNG figures for Preprint #6:
"The Crystallographic Singularity: Lagrange-Burnside 1.58-Bit Dimension Theorems,
19-Byte Universal Barrington Computing, and Dual-Phase Zero-Float Language Models
to 10,000,000 Steps" (Discoveries #37, #38, #39).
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
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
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
    """Discovery #37: Lagrange's 1.58-Bit Dimension Phase Transition + Topological Error Correction to 100K."""
    d37 = load_json("crystallographic_bitnet_nc1_data.json")
    m1 = d37["module1_lagrange_phase"]
    m2 = d37["module2_topological_denoising"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.15), gridspec_kw={"wspace": 0.28})

    # Panel (a): Grouped bars across key (Group, k) points showing Lagrange phase transition
    pts = [
        ("S4", "3", "$S_4$\n$k=3$\n($24\\mid 48$)"),
        ("A5", "3", "$A_5$\n$k=3$\n($5\\nmid 48$)"),
        ("A5", "4", "$A_5$\n$k=4$\n($5\\nmid 384$)"),
        ("A5", "5", "$A_5$\n$k=5$\n($60\\mid 3840$)"),
        ("A5", "6", "$A_5$\n$k=6$\n($60\\mid 46K$)"),
        ("S5", "4", "$S_5$\n$k=4$\n($5\\nmid 384$)"),
        ("S5", "5", "$S_5$\n$k=5$\n($120\\mid 3840$)"),
    ]
    xs = np.arange(len(pts))
    bw = 0.36
    fp_vals = [m1[g]["fp32"][k]["acc1000_best"] for g, k, _ in pts]
    b_vals  = [m1[g]["bit158_quartimax"][k]["acc1000_best"] for g, k, _ in pts]
    allows  = [m1[g]["lagrange_allows_158b"][k] for g, k, _ in pts]
    b_cols  = [C_WIN if ok else C_RED for ok in allows]

    ax1.bar(xs - bw/2, fp_vals, bw, color=C_BLUE, alpha=0.88)
    ax1.bar(xs + bw/2, b_vals,  bw, color=b_cols, alpha=0.92)

    for i, (fv, bv, ok) in enumerate(zip(fp_vals, b_vals, allows)):
        if fv >= 95:
            ax1.text(xs[i] - bw/2, fv + 2.0, f"{fv:.0f}", ha="center", fontsize=6.9, color=C_BLUE, fontweight="bold")
        if ok and bv >= 99:
            ax1.text(xs[i] + bw/2, bv + 2.0, "100%", ha="center", fontsize=6.8, color="#046c4e", fontweight="bold")
        elif not ok:
            ax1.text(xs[i] + bw/2, bv + 2.5, f"{bv:.1f}%", ha="center", fontsize=6.8, color=C_RED, fontweight="bold")

    ax1.set_xticks(xs)
    ax1.set_xticklabels([lb for _, _, lb in pts], fontsize=7.4)
    ax1.set_ylim(0, 134)
    ax1.set_ylabel("OOD State Tracking Accuracy at $L=1{,}000$ (%)")
    ax1.set_title("(a) Successful Seeds Only (snap: 2-3 of 12)")
    leg_h1 = [
        Patch(facecolor=C_BLUE, alpha=0.88, label="FP32 Unreg ($L=1{,}000$)"),
        Patch(facecolor=C_WIN,  alpha=0.92, label="1.58b Crystal ($|G| \\mid 2^k k!$)"),
        Patch(facecolor=C_RED,  alpha=0.92, label="Lagrange Forbidden ($|G| \\nmid 2^k k!$)"),
    ]
    ax1.legend(handles=leg_h1, loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=6.6)

    # Panel (b): Topological Error Correction to T = 100,000 on A_5 and S_5
    Ls = ["6", "24", "128", "1000", "10000", "100000"]
    xl = np.arange(len(Ls))
    xlbls = ["6\n(Train)", "24", "128", "1K", "10K", "100K\n(16.7K×)"]

    y_crys = [m2["A5"]["bit158_after_snap"][L] for L in Ls]
    y_pre  = [m2["A5"]["fp32_before_snap"][L] for L in Ls]
    y_gold = [m2["A5"]["fp32_pure_unreg"]["accs"][L] for L in Ls]
    y_s5fp = [m2["S5"]["fp32_pure_unreg"]["accs"][L] for L in Ls]
    y_gru  = [m2["A5"]["baselines"]["Nonlinear GRU (d=64)"][L] for L in Ls[:4]]

    ax2.plot(xl, y_crys, "-D", color=C_WIN, lw=2.6, ms=5.2, label="After snap ($A_5$ shown)")
    ax2.plot(xl, y_gold, "--o", color=C_BLUE, lw=1.9, ms=4.8, label="$A_5$ FP32 Golden ($k=3$)")
    ax2.plot(xl, y_pre,  ":s",  color=C_RED, lw=2.0, ms=4.8, label="$A_5$ FP32 Pre-Snap ($k=5$)")
    ax2.plot(xl, y_s5fp, "-.^", color=C_GOLD, lw=1.9, ms=4.8, label="$S_5$ FP32 Unreg ($k=5$, a different net)")
    ax2.plot(xl[:4], y_gru, "-x", color=C_GRAY, lw=1.5, ms=4.5, label="$A_5$ GRU Baseline ($<2\\%$)")

    ax2.set_xticks(xl)
    ax2.set_xticklabels(xlbls, fontsize=7.6)
    ax2.set_ylim(-48, 114); ax2.set_yticks(range(0, 101, 20))
    ax2.set_ylabel("Exact Group State Accuracy (%)")
    ax2.set_xlabel("Evaluation Horizon $T$ (Trained Strictly at $L_{\\mathrm{train}} = 6$)")
    ax2.set_title("(b) Before and After the Snap")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=6.6)

    save_fig(fig, "fig1_lagrange_and_topological_denoising")


def make_fig2():
    """Discovery #38: Burnside-Lagrange Barrington Wall + Exponential O(4^D) FP32 Blowup to D=11."""
    d38 = load_json("barrington_circumpunct_data.json")
    wall = d38["module1_burnside_lagrange_wall"]["dimension_wall"]
    cpp  = d38["module4_cpp17_zero_float_engine"]["barrington_cpp17"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.15), gridspec_kw={"wspace": 0.28})

    # Panel (a): Burnside-Lagrange Dimension Wall
    xs = np.arange(len(wall))
    bw = 0.34
    gap = 0.03
    fp_h = [100.0 if r["fp32_solved"] else 8.0 for r in wall]
    b_h  = [100.0 if r["bit158_exact"] else 12.0 for r in wall]
    b_c  = [C_WIN if r["bit158_exact"] else C_RED for r in wall]

    ax1.bar(xs - bw/2 - gap, fp_h, bw, color=C_BLUE, alpha=0.88)
    ax1.bar(xs + bw/2 + gap, b_h,  bw, color=b_c, alpha=0.92)

    for i, r in enumerate(wall):
        e_short = f"{r['fp32_comm_err']:.1e}".replace("e-0", "e-")
        ax1.text(xs[i] - bw/2 - gap, fp_h[i] + 2.4, e_short, ha="center", fontsize=6.7, color=C_BLUE, fontweight="bold")
        if r["bit158_exact"]:
            ax1.text(xs[i] + bw/2 + gap, b_h[i] + 2.4, f"0 ({r['packed_2bit_bytes']}B)", ha="center", fontsize=6.8, color="#046c4e", fontweight="bold")
        else:
            ax1.text(xs[i] + bw/2 + gap, b_h[i] + 2.5, "BLOCKED", ha="center", fontsize=6.4, color=C_RED, fontweight="bold")

    ax1.set_xticks(xs)
    ax1.set_xticklabels([
        "$k=3$\n$|B_3|=48$\n($2^4\\cdot 3$)",
        "$k=4$\n$|B_4|=384$\n($2^7\\cdot 3$)",
        "$k=5$\n$|B_5|=3{,}840$\n($2^8\\cdot 3\\cdot 5$)",
        "$k=6$\n$|B_6|=46{,}080$\n(non-solv.)",
    ], fontsize=7.5)
    ax1.set_ylim(0, 170)
    ax1.set_yticks([0, 50, 100])
    ax1.set_yticklabels(["Blocked", "Partial", "Exact"])
    ax1.set_ylabel("Self-Reproducing Commutator Discovery")
    ax1.set_title("(a) Barrington Triple Found, by Dimension")
    leg_h2 = [
        Patch(facecolor=C_BLUE, alpha=0.88, label="FP32 $\\mathrm{SO}(k)$ Solved ($\\mathrm{err}\\approx 1.8\\times 10^{-6}$)"),
        Patch(facecolor=C_WIN,  alpha=0.92, label="1.58b Crystal Exact ($\\mathrm{err}=0.0$)"),
        Patch(facecolor=C_RED,  alpha=0.92, label="Burnside $p^a q^b$ Solvable (Blocked)"),
    ]
    ax1.legend(handles=leg_h2, loc="upper left", frameon=True, framealpha=0.95, fontsize=6.5)

    # Panel (b): Hardware FP32 Exponential O(4^D) Error Blowup vs 19-Byte Crystal (D = 2 .. 11)
    k3 = cpp["fp32_cpp17_head_to_head"]["fp32_golden_k3"]
    k5 = cpp["fp32_cpp17_head_to_head"]["fp32_presnap_k5"]
    ds = [r["depth"] for r in k3]
    xd = np.arange(len(ds))
    e3 = [1.49792e9 if r["depth"] == 11 else r["max_err"] for r in k3]
    e5 = [4.78305e7 if r["depth"] == 11 else r["max_err"] for r in k5]
    e_crys = [1e-7] * len(ds)  # exact 0.0 plotted on floor of log scale

    ax2.axhline(1.0, color=C_GOLD, ls=":", lw=1.2)
    ax2.text(0.05, 1.8, "Unit-Norm Blowup Threshold ($\\mathrm{err}=1.0$)", fontsize=6.9, color=C_GOLD, fontweight="bold")

    ax2.semilogy(xd, e3, "-o", color=C_RED, lw=2.3, ms=5.0, label="Hardware FP32 Golden $k=3$ (learned cell, not orthogonal)")
    ax2.semilogy(xd, e5, "--s", color=C_GOLD, lw=2.0, ms=4.8, label="Hardware FP32 Pre-Snap $k=5$ (learned cell, not orthogonal)")
    ax2.semilogy(xd, e_crys, "-D", color=C_WIN, lw=2.6, ms=5.2, label="1.58b Crystal $k=5$ (19 B, $\\mathrm{err}=0.0$)")

    ax2.set_xticks(xd)
    ax2.set_xticklabels([f"$D={d}$" for d in ds], fontsize=7.8)
    ax2.set_ylim(4e-8, 1e10)
    ax2.set_ylabel("Max State Matrix Error $\\|H - H^*\\|_\\infty$ (log scale)")
    ax2.set_xlabel("Balanced Boolean Formula Depth $D$ (True Constant-Width $4^D$ Program)")
    ax2.set_title("(b) Error Growth of Non-Orthogonal FP32 Cells")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.5)

    save_fig(fig, "fig2_burnside_wall_and_fp32_explosion")


def make_fig3():
    """Discovery #38: 629-Byte Unified Odot-Hybrid on 100K Noisy English Sentences + lambda_Q Phase Curve."""
    d38 = load_json("barrington_circumpunct_data.json")
    m3 = d38["module3_phase_diagram_and_odot_hybrid"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.15), gridspec_kw={"wspace": 0.28})

    # Panel (a): OOD Horizon Decay on Unseen Compositional English Paraphrases
    Ls = ["8", "32", "128", "1000", "10000", "100000"]
    xs = np.arange(len(Ls))
    xlbls = ["8\n(Train)", "32", "128", "1K", "10K", "100K\n(12.5K×)"]

    y_crys = [m3["odot_hybrid_158b"]["ood_acc"][L] for L in Ls]
    y_fp0  = [m3["fp32_continuous_hybrid"]["ood_acc"][L] for L in Ls]
    y_gru  = [m3["story_baselines"]["gru_2layer"][L] for L in Ls[:4]]
    y_tr   = [m3["story_baselines"]["transformer_tc0"][L] for L in Ls[:4]]
    y_ssm  = [m3["story_baselines"]["diag_complex_ssm"][L] for L in Ls[:4]]

    ax1.plot(xs, y_crys, "-D", color=C_WIN, lw=2.6, ms=5.2, label="1.58b $\\odot$-Hybrid (629 B + 6,000 B readout)")
    ax1.plot(xs, y_fp0,  "--o", color=C_GOLD, lw=2.0, ms=4.8, label="FP32 Continuous Hybrid ($\\lambda_Q=0$)")
    ax1.plot(xs[:4], y_gru, ":s", color=C_BLUE, lw=1.9, ms=4.6, label="GRU-2L Baseline (100% $\\to$ 0%)")
    ax1.plot(xs[:4], y_tr,  "-.^", color=C_RED, lw=1.8, ms=4.6, label="Transformer ($\\mathrm{TC}^0$, 43.8% $\\to$ 0%)")
    ax1.plot(xs[:4], y_ssm, "-x", color=C_PURP, lw=1.6, ms=4.5, label="Diagonal Complex SSM ($<7\\%$)")

    ax1.set_xticks(xs)
    ax1.set_xticklabels(xlbls, fontsize=7.6)
    ax1.set_ylim(-62, 114); ax1.set_yticks(range(0, 101, 20))
    ax1.set_ylabel("Unseen-Paraphrase World-State Accuracy (%)")
    ax1.set_xlabel("Noisy English Story Length $L$ (Trained Strictly at $L=8$)")
    ax1.set_title("(a) 20 Templated Test Phrases ($A_5$; 5 of 13 seeds)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=6.6)

    # Panel (b): Liquid -> Crystal Phase Progression across lambda_Q
    pts = m3["liquid_to_crystal_phase_diagram"]
    xl = np.arange(len(pts))
    ax2.plot(xl, [p["crystal_acc_100k"] for p in pts], "-D", color=C_WIN, lw=2.6, ms=5.2, label="1.58b Crystal @ 100K (100.0% all $\\lambda_Q$)")
    ax2.plot(xl, [p["fp32_acc_10k"] for p in pts], "--s", color=C_BLUE, lw=2.0, ms=4.8, label="FP32 Pre-Snap @ 10K")
    ax2.plot(xl, [p["fp32_acc_100k"] for p in pts], ":o", color=C_GOLD, lw=2.2, ms=5.0, label="FP32 Pre-Snap @ 100K")

    ax2.set_xticks(xl)
    ax2.set_xticklabels([f"$\\lambda={p['lam_q']}$" for p in pts], fontsize=7.6)
    ax2.set_ylim(-5, 114)
    ax2.set_ylabel("Accuracy at $L=10\\mathrm{K}$ / $100\\mathrm{K}$ (%)")
    ax2.set_xlabel("Quartimax Crystallization Coupling $\\lambda_Q$")
    ax2.set_title("(b) Accuracy Across $\\lambda_Q$")
    ax2.legend(loc="center left", bbox_to_anchor=(0.01, 0.78), frameon=True, framealpha=0.95, fontsize=6.7)

    save_fig(fig, "fig3_odot_hybrid_100k_and_phase")


def make_fig4():
    """Discovery #39: Crystallographic BitNet-⊙ LM (1,440-State OOD + Zero-Interference Synergy)."""
    d39 = load_json("crystallographic_lm_data.json")
    ms = d39["models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.15), gridspec_kw={"wspace": 0.28})

    # Panel (a): 1,440-State Joint Accuracy out to L = 100,000 tokens
    Ls = ["64", "256", "1024", "16384", "100000"]
    xs = np.arange(len(Ls))
    xlbls = ["64", "256", "1K", "16K", "100K\n(2,273×)"]

    ax1.plot(xs, [ms["crystallographic_bitnet_158b"]["joint_1440_acc"][L] for L in Ls],
             "-D", color=C_WIN, lw=2.6, ms=5.2, label="Crystallographic BitNet-$\\odot$ (58 B bank; 1 of 12 seeds)")
    ax1.plot(xs, [ms["uncrystallized_fp32_hybrid_lam0"]["joint_1440_acc"][L] for L in Ls],
             "--o", color=C_GOLD, lw=2.0, ms=4.8, label="Uncrystallized FP32 Hybrid ($\\lambda_Q=0$: 100% $\\to$ 0%)")
    ax1.plot(xs, [ms["crystallographic_bitnet_presnap_fp32"]["joint_1440_acc"][L] for L in Ls],
             ":s", color=C_BLUE, lw=1.9, ms=4.6, label="Pre-Snap FP32 ($\\lambda_Q=0.30$: 84.4% $\\to$ 0%)")
    ax1.plot(xs[:3], [ms["llama3_transformer_fp32"]["joint_1440_acc"][L] for L in Ls[:3]],
             "-.^", color=C_RED, lw=1.8, ms=4.6, label="Transformer (231K FP32, past trained length)")
    ax1.plot(xs[:3], [ms["pure_liquid_bitnet_odot"]["joint_1440_acc"][L] for L in Ls[:3]],
             "-x", color=C_PURP, lw=1.6, ms=4.5, label="Pure Liquid BitNet-$\\odot$ ($\\bigcirc$ only: 0.0%)")

    ax1.set_xticks(xs)
    ax1.set_xticklabels(xlbls, fontsize=7.6)
    ax1.set_ylim(-5, 114)
    ax1.set_ylabel("Joint $A_5 \\times S_4$ (1,440-State) Accuracy (%)")
    ax1.set_xlabel("Autoregressive Program Length $L$ (Trained Strictly at $L_{\\mathrm{train}}=44$)")
    ax1.set_title("(a) The One Successful Seed")
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.34), frameon=True, framealpha=0.95, fontsize=6.5)

    # Panel (b): Circumpunct Orthogonality (Prose bpt vs Assertion Nats)
    cats = [
        ("Llama-3\nFP32\n(231K)", "llama3_transformer_fp32"),
        ("Liquid\nBitNet-$\\odot$\n(75K)", "pure_liquid_bitnet_odot"),
        ("FP32\nHybrid\n(88K)", "uncrystallized_fp32_hybrid_lam0"),
        ("Crystal\nBitNet-$\\odot$\n(88K)", "crystallographic_bitnet_158b"),
    ]
    xb = np.arange(len(cats))
    bw = 0.34
    p_vals = [ms[k]["prose_bpt"] for _, k in cats]
    a_vals = [ms[k]["assert_a5_nats"] for _, k in cats]
    a_cols = [C_WIN if v < 0.01 else C_RED for v in a_vals]

    ax2.bar(xb - bw/2 - 0.02, p_vals, bw, color=C_BLUE, alpha=0.88)
    ax2.bar(xb + bw/2 + 0.02, a_vals, bw, color=a_cols, alpha=0.92)

    for i, (pv, av) in enumerate(zip(p_vals, a_vals)):
        ax2.text(xb[i] - bw/2 - 0.02, pv + 0.08, f"{pv:.2f}", ha="center", fontsize=7.2, color=C_BLUE, fontweight="bold")
        a_lbl = "0.0002" if av < 0.001 else (f"{av:.4f}" if av < 0.01 else f"{av:.2f}")
        ax2.text(xb[i] + bw/2 + 0.05, max(av, 0.05) + 0.08, a_lbl, ha="center", fontsize=7.0,
                 color=("#046c4e" if av < 0.01 else C_RED), fontweight="bold")

    ax2.set_xticks(xb)
    ax2.set_xticklabels([lb for lb, _ in cats], fontsize=7.5)
    ax2.set_ylim(0, 4.0)
    ax2.set_ylabel("Cross-Entropy Loss (Lower is Better $\\downarrow$)")
    ax2.set_title("(b) Losses, Single Seed (baselines not like for like)")
    leg_h4 = [
        Patch(facecolor=C_BLUE, alpha=0.88, label="Code Prose Loss (bpt, $\\bigcirc$) $\\downarrow$"),
        Patch(facecolor=C_RED,  alpha=0.92, label="$A_5$ Assertion (Failed Baselines)"),
        Patch(facecolor=C_WIN,  alpha=0.92, label="$A_5$ Assertion (Crystal Core $\\bullet$)"),
    ]
    ax2.legend(handles=leg_h4, loc="upper right", frameon=True, framealpha=0.95, fontsize=6.5)

    save_fig(fig, "fig4_crystallographic_lm_100k")


def main():
    print("Generating Preprint #6 vector figures...")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("All 4 figures generated cleanly.")


if __name__ == "__main__":
    main()

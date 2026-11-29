#!/usr/bin/env python3
"""
Generate all 4 publication-grade vector (PDF + 300-DPI PNG) figures for:
  "Ricci–Schatten Duality, Non-Associative Moufang Loops, and F_2 Cohomological
   Barriers in Neural Grokking"
directly from the verified JSON telemetry of NeonAntigrav Discoveries #04–#07.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "research"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Clean ICML / NeurIPS / Nature publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

# Colorblind-safe Okabe-Ito inspired publication palette
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_ORANGE = "#E69F00"
C_RED = "#D55E00"
C_PURPLE = "#882255"
C_SKY = "#56B4E9"
C_GRAY = "#64748B"


def save_fig(fig, stem: str):
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=260)
    plt.close(fig)
    print(f"  wrote {OUT / stem}.pdf & .png")


def make_fig1():
    d4 = json.load(open(RES / "causal_grokking_geometry_data.json"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))

    # (a) Norm-Pinned Sphere vs AdamW grokking time T95
    groups = ["$\\mathbb{Z}_{31}$ (Sphere)", "$\\mathbb{Z}_{31}$ (AdamW)", "$S_4$ (Sphere)", "$S_4$ (AdamW)"]
    base_t = [
        d4["Z_31"]["arms"]["sphere_base"]["summary"]["mean_t95"],
        d4["Z_31"]["arms"]["adamw_base"]["summary"]["mean_t95"],
        d4["S_4"]["arms"]["sphere_base"]["summary"]["mean_t95"],
        d4["S_4"]["arms"]["adamw_base"]["summary"]["mean_t95"],
    ]
    base_s = [
        d4["Z_31"]["arms"]["sphere_base"]["summary"]["std_t95"],
        d4["Z_31"]["arms"]["adamw_base"]["summary"]["std_t95"],
        d4["S_4"]["arms"]["sphere_base"]["summary"]["std_t95"],
        d4["S_4"]["arms"]["adamw_base"]["summary"]["std_t95"],
    ]
    pro_t = [
        d4["Z_31"]["arms"]["sphere_pro"]["summary"]["mean_t95"],
        d4["Z_31"]["arms"]["adamw_pro"]["summary"]["mean_t95"],
        d4["S_4"]["arms"]["sphere_pro"]["summary"]["mean_t95"],
        d4["S_4"]["arms"]["adamw_pro"]["summary"]["mean_t95"],
    ]
    pro_s = [
        d4["Z_31"]["arms"]["sphere_pro"]["summary"]["std_t95"],
        d4["Z_31"]["arms"]["adamw_pro"]["summary"]["std_t95"],
        d4["S_4"]["arms"]["sphere_pro"]["summary"]["std_t95"],
        d4["S_4"]["arms"]["adamw_pro"]["summary"]["std_t95"],
    ]
    x = np.arange(len(groups))
    w = 0.34
    ax1.bar(x - w/2, base_t, w, yerr=base_s, capsize=3.5, color=C_GRAY, alpha=0.82, label="Baseline ($\\lambda = 0$)")
    ax1.bar(x + w/2, pro_t, w, yerr=pro_s, capsize=3.5, color=C_TEAL, alpha=0.92, label="Pro-Ricci ($\\lambda > 0$)")
    speedups = [b / p for b, p in zip(base_t, pro_t)]
    for i, sp in enumerate(speedups):
        ax1.text(x[i] + w/2, pro_t[i] + pro_s[i] + 45, f"{sp:.2f}×", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold", color=C_TEAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=8.3)
    ax1.set_ylabel("Grokking Epoch $T_{95}$ (lower = faster)")
    ax1.set_ylim(0, 1820)
    ax1.set_title("(a) Tangential Pro-Ricci Speedup (0/7 Anti-Ricci Groks)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94)

    # (b) Z_31 Norm-Pinned Sphere & Pure-Ricci Simplex Degeneracy Trajectories
    arms_plot = [
        ("sphere_pro", "Sphere + Pro-Ricci ($T_{95}=400$)", C_TEAL, "-"),
        ("sphere_base", "Sphere Baseline ($T_{95}=863$)", C_BLUE, "-"),
        ("sphere_anti", "Sphere + Anti-Ricci (0/4 grok)", C_RED, "--"),
        ("pure_ricci", "Pure Ricci, $wd=0$ (Simplex 4.2%)", C_ORANGE, ":"),
    ]
    for ak, lbl, col, ls in arms_plot:
        traj = d4["Z_31"]["arms"][ak]["rep_traj"]
        eps = [p["ep"] for p in traj]
        tes = [p["te"] * 100.0 for p in traj]
        ax2.plot(eps, tes, label=lbl, color=col, linestyle=ls, linewidth=2.1)
    ax2.axhline(95.0, color="#94A3B8", linestyle=":", linewidth=1.0)
    ax2.set_xlabel("Training Epoch ($\\mathbb{Z}_{31}$, 45% train split)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_ylim(-3, 107)
    ax2.set_title("(b) Radial–Tangential Split on $\\mathbb{Z}_{31}$ ($\\langle\\nabla S_{\\mathrm{eff}}, E_c\\rangle = 2\\times 10^{-16}$)")
    ax2.legend(loc="lower right", bbox_to_anchor=(0.99, 0.08), frameon=True, framealpha=0.94, fontsize=7.6)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig1_causal_ricci")


def make_fig2():
    d5 = json.load(open(RES / "beyond_groups_grokking_data.json"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.95))

    # (a) 7 Order-32 Algebras: Full Acc vs Quotient Acc
    order = d5["ladder_order"]
    labels = ["$\\mathbb{Z}_{32}$\n(Abelian)", "$D_{16}$\n(Dihedral)", "$Q_{32}$\n(Quat.)", "$M_{32}$\n(Moufang\nNA!)", "$O_{32}$\n(Octonion\ndeg 3)", "$S_{32}$\n(Sedenion\ndeg 4)", "$L_{32}$\n(Latin\nControl)"]
    full_te = [d5["ladder"][k]["summary"]["mean_te"] * 100.0 for k in order]
    full_sd = [d5["ladder"][k]["summary"]["std_te"] * 100.0 for k in order]
    quot_te = [d5["ladder"][k]["summary"]["mean_quot"] * 100.0 for k in order]

    x = np.arange(len(order))
    w = 0.36
    ax1.bar(x - w/2, quot_te, w, color=C_SKY, alpha=0.85, label="Abelian Quotient ($\\mathbb{F}_2^k$)")
    bar_cols = [C_BLUE, C_BLUE, C_BLUE, C_TEAL, C_RED, C_RED, C_GRAY]
    ax1.bar(x + w/2, full_te, w, yerr=full_sd, capsize=3, color=bar_cols, alpha=0.92, label="Full Table (Sign + Quot.)")
    for i, v in enumerate(full_te):
        ax1.text(x[i] + w/2, v + full_sd[i] + 2.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.7)
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_ylim(0, 128)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_title("(a) Order-32 Ladder: Moufang $M_{32}$ vs. $\\mathbb{F}_2$ Wall")
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=7.8)

    # (b) Cayley-Dickson F2 ANF Degree & 3-Cocycle Density
    coh = d5["cayley_dickson_cohomology"]
    syms = [f"$\\mathbb{{{c['symbol']}}}$\n(dim {c['dim']})" for c in coh]
    degs = [c["f2_degree"] for c in coh]
    c3_pct = [c["cocycle_3_frac"] * 100.0 for c in coh]

    x2 = np.arange(len(coh))
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2.bar(x2 - 0.18, degs, 0.34, color=C_PURPLE, alpha=0.85, label="$\\mathbb{F}_2$ ANF Degree of Sign")
    ax2_r.bar(x2 + 0.18, c3_pct, 0.34, color=C_ORANGE, alpha=0.88, label="Nonzero 3-Cocycle Frac. (%)")
    for i, (dg, cf) in enumerate(zip(degs, c3_pct)):
        ax2.text(x2[i] - 0.18, dg + 0.12, f"deg {dg}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_PURPLE)
        ax2_r.text(x2[i] + 0.18, cf + 1.4, f"{cf:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#B45309")
    ax2.axhline(2.5, color=C_RED, linestyle="--", linewidth=1.2)
    ax2.text(0.50, 2.62, "Quad / Bilin Barrier (deg $\\geq 3$)", ha="center", color=C_RED, fontsize=8.0, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(syms, fontsize=8.5)
    ax2.set_ylabel("Boolean ANF Degree", color=C_PURPLE)
    ax2_r.set_ylabel("Associator 3-Cocycle Support (%)", color="#B45309")
    ax2.set_ylim(0, 5.0)
    ax2_r.set_ylim(0, 56)
    ax2.set_title("(b) Cayley–Dickson $\\mathbb{F}_2$ Cohomological Staircase")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.94, fontsize=7.8)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig2_moufang_cohomology")


def make_fig3():
    d6 = json.load(open(RES / "schatten_octonion_grokking_data.json"))
    d7 = json.load(open(RES / "grand_unification_grokking_data.json"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.95))

    # (a) Discovery #06 Octonion Schatten-(2/d) Goldilocks Shootout
    order = d6["arch_order"]
    lbls = ["Quad\nMLP", "Deep-2\nReLU", "Bilin\nd=1 ($S_2$)", "Bilin\nd=2 ($S_1$)", "Bilin\nd=3 ($S_{2/3}$)", "Bilin\nReLU", "Latin $L_{32}$\n(d=2 Ctrl)"]
    means = [d6["octonion_shootout"][k]["summary"]["mean_te"] * 100.0 for k in order] + [d6["latin_control"]["mean_te"] * 100.0]
    stds = [d6["octonion_shootout"][k]["summary"]["std_te"] * 100.0 for k in order] + [d6["latin_control"]["std_te"] * 100.0]
    ranks = [d6["octonion_shootout"][k]["summary"]["mean_eff_rank"] for k in order] + [d6["latin_control"]["mean_eff_rank"]]
    cols = [C_GRAY, C_GRAY, C_SKY, C_TEAL, C_ORANGE, C_BLUE, C_RED]

    x = np.arange(len(lbls))
    ax1.bar(x, means, 0.62, yerr=stds, capsize=3.5, color=cols, alpha=0.90)
    for i, (m, sd, rk) in enumerate(zip(means, stds, ranks)):
        ax1.text(x[i], min(109, m + sd + 2.2), f"{m:.1f}%\n(r={rk:.1f})", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=7.6)
    ax1.set_ylabel("Octonion $O_{32}$ Test Accuracy (%)")
    ax1.set_ylim(0, 122)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_title("(a) Schatten-$(2/d)$ Goldilocks Curve (55% Train)")

    # (b) Discovery #07 Ricci-Schatten Duality on O32 & S32 (+ Latin Control)
    cats = ["Octonion $O_{32}$ (deg 3)", "Sedenion $S_{32}$ (deg 4)"]
    anti_m = [d7["ricci_schatten_duality"][a]["arms"]["anti"]["summary"]["mean_te"] * 100.0 for a in ["O32", "S32"]]
    anti_s = [d7["ricci_schatten_duality"][a]["arms"]["anti"]["summary"]["std_te"] * 100.0 for a in ["O32", "S32"]]
    base_m = [d7["ricci_schatten_duality"][a]["arms"]["base"]["summary"]["mean_te"] * 100.0 for a in ["O32", "S32"]]
    base_s = [d7["ricci_schatten_duality"][a]["arms"]["base"]["summary"]["std_te"] * 100.0 for a in ["O32", "S32"]]
    pro_m = [d7["ricci_schatten_duality"][a]["arms"]["pro"]["summary"]["mean_te"] * 100.0 for a in ["O32", "S32"]]
    pro_s = [d7["ricci_schatten_duality"][a]["arms"]["pro"]["summary"]["std_te"] * 100.0 for a in ["O32", "S32"]]

    x2 = np.arange(len(cats))
    w = 0.24
    ax2.bar(x2 - w, anti_m, w, yerr=anti_s, capsize=3.5, color=C_RED, alpha=0.88, label="Anti-Ricci + $S_1$")
    ax2.bar(x2, base_m, w, yerr=base_s, capsize=3.5, color=C_GRAY, alpha=0.85, label="Schatten-1 Base")
    ax2.bar(x2 + w, pro_m, w, yerr=pro_s, capsize=3.5, color=C_TEAL, alpha=0.95, label="Pro-Ricci + $S_1$ Duality")
    for i in range(2):
        ax2.text(x2[i] + w, pro_m[i] + pro_s[i] + 2.2, f"{pro_m[i]:.1f}±{pro_s[i]:.1f}%",
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_TEAL)
        ax2.text(x2[i], base_m[i] + base_s[i] + 2.2, f"{base_m[i]:.1f}%",
                 ha="center", va="bottom", fontsize=7.5, color="#334155")
    lat_m = d7["latin_duality_control"]["mean_te"] * 100.0
    ax2.axhline(lat_m, color=C_PURPLE, linestyle="--", linewidth=1.3, label=f"Latin $L_{{32}}$ Control ({lat_m:.1f}%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=8.8)
    ax2.set_ylabel("Test Accuracy (%) (4 Seeds)")
    ax2.set_ylim(0, 136)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_title("(b) Ricci–Schatten Duality: 4/4 $O_{32}$ @ 98.9% (15.8× Less Std)")
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=7.4)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig3_schatten_duality")


def make_fig4():
    d7 = json.load(open(RES / "grand_unification_grokking_data.json"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))

    # (a) Simple Non-Solvable A5 Plancherel Equipartition
    a5 = d7["simple_A5"]
    keys = ["triv_1D", "ico_3D", "ico_3Dp", "std_4D", "sym_5D"]
    lbls = ["$1_A$\n(1D)", "$3_A$ ($\\phi$)\n(3D)", "$3'_A$ ($\\bar{\\phi}$)\n(3D)", "$4_A$\n(4D)", "$5_A$\n(5D)"]
    pred = [a5["plancherel_pred"][k] * 100.0 for k in keys]
    obs = [a5["plancherel_obs"][k] * 100.0 for k in keys]

    x = np.arange(len(keys))
    w = 0.35
    ax1.bar(x - w/2, pred, w, color=C_GRAY, alpha=0.80, label="Plancherel Theory $d_\\rho^2/(|A_5|-1)$")
    ax1.bar(x + w/2, obs, w, color=C_ORANGE, alpha=0.92, label="Observed Energy ($\\Pi_{\\mathrm{PW}}=97.6\\%$)")
    for i, (pr, ob) in enumerate(zip(pred, obs)):
        ax1.text(x[i] + w/2, ob + 1.0, f"{ob:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#B45309")
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=8.3)
    ax1.set_ylabel("Spectral Energy Share (%)")
    ax1.set_ylim(0, 52)
    ax1.set_title("(a) Simple $A_5$ Plancherel Law (3/3 @ 99.93%, $\\rho=\\pm 1$)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.8)

    # (b) 4-Head Self-Attention Transformer on Order-32 Algebras
    tf_ord = d7["tf_order"]
    tf_lbls = ["$\\mathbb{Z}_{32}$\n(Group)", "$O_{32}$\n(Octonion)", "$S_{32}$\n(Sedenion)", "$M_{32}$\n(Moufang)", "$L_{32}$\n(Latin)"]
    tf_quot = [d7["transformer_order32"][k]["summary"]["mean_quot"] * 100.0 for k in tf_ord]
    tf_full = [d7["transformer_order32"][k]["summary"]["mean_te"] * 100.0 for k in tf_ord]

    x2 = np.arange(len(tf_ord))
    ax2.bar(x2 - w/2, tf_quot, w, color=C_SKY, alpha=0.88, label="Abelian Quotient Acc")
    ax2.bar(x2 + w/2, tf_full, w, color=[C_TEAL, C_RED, C_RED, C_ORANGE, C_GRAY], alpha=0.92, label="Full Test Acc")
    for i, (q, f) in enumerate(zip(tf_quot, tf_full)):
        ax2.text(x2[i] - w/2 - 0.04, q + 2.0, f"{q:.1f}%", ha="center", va="bottom", fontsize=7.1, color=C_BLUE)
        ax2.text(x2[i] + w/2 + 0.04, f + 2.0, f"{f:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(tf_lbls, fontsize=8.4)
    ax2.set_ylabel("4-Head Transformer Test Accuracy (%)")
    ax2.set_ylim(0, 118)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_title("(b) 4-Head Transformer Confirms Quotient–Cocycle Wall")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.8)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig4_a5_and_transformer")


if __name__ == "__main__":
    print("Generating publication figures from verified Discoveries #04-#07 JSONs...")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("All 4 vector PDF + PNG figures generated cleanly!")

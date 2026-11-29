#!/usr/bin/env python3
"""
Generate all 4 publication-grade vector (PDF + 260-DPI PNG) figures for Preprint #3:
  "Test-Time Thinking and the 2D Space-Depth Extrapolation Law: Isometric SO(k) Depth,
   Spherical Geodesic ⊙-Gating, and 31M-Parameter Joint Space-Depth Scaling"
directly from the verified JSON telemetry of Discoveries #22 & #29.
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

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_ORANGE = "#E69F00"
C_RED = "#D55E00"
C_PURPLE = "#882255"
C_GRAY = "#64748B"


def save_fig(fig, stem: str):
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=260)
    plt.close(fig)
    print(f"  wrote {OUT / stem}.pdf & .png")


def make_fig1():
    """Discovery #22 Modules 1 & 2: 64x Depth Extrapolation on Pointer Chasing & Non-Abelian A_5."""
    d22 = json.loads((RES / "testtime_depth_extrap_data.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.95))

    ds = ["1", "2", "4", "8", "16", "32", "64", "128", "256"]
    x = np.arange(len(ds))
    m1 = d22["module1_pointer_chasing"]
    for k, lbl, col, ls, mk, lw in [
        ("Looped Exact Isometric ⊙ (|λ|=1)", "Exact Isometric $\\odot$ (100% @ 256 · norm=1.0)", C_TEAL,   "-",  "o", 2.7),
        ("Looped Polar-Approx (NS-5)",        "Polar-Approx NS-5 (29.3% @ 256)",                  C_BLUE,   "--", "s", 2.1),
        ("Looped Transformer (Attn+SwiGLU)",  "Looped Transformer (8.9% @ 256)",                  C_RED,    "-.", "^", 2.1),
        ("Looped Unconstrained GL(d)",        "Unconstrained $GL(d)$ (8.0% @ 256)",               C_ORANGE, ":",  "D", 2.0),
    ]:
        ys = [m1[k]["mean_accs"][D] for D in ds]
        ax1.plot(x, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=lw)
    ax1.axvline(2.0, color=C_PURPLE, linestyle=":", linewidth=1.2)
    ax1.text(2.12, 58, "Train\n$D \\leq 4$", color=C_PURPLE, fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ds)
    ax1.set_xlabel("Zero-Shot Thinking Depth $D$ (Trained ONLY $D \\leq 4$)")
    ax1.set_ylabel("Unseen $N=12$ Pointer Acc (%)")
    ax1.set_ylim(-5, 112)
    ax1.set_title("(a) Pointer Chasing: $64\\times$ Depth Requires Exact $|\\lambda|\\equiv 1$")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.6)

    m2 = d22["module2_a5_depth"]
    for k, lbl, col, ls, mk, lw in [
        ("Looped Cartan-SO(4) (|λ|=1)", "Looped Cartan-$SO(4)$ (91.2% mean · 94.5% best)", C_TEAL,   "-",  "o", 2.7),
        ("Looped Unconstrained GL(4)",  "Unconstrained $GL(4)$ (5.9% @ 256)",               C_ORANGE, "--", "D", 2.0),
        ("Looped Residual MLP",         "Looped Residual MLP (1.9% @ 256)",                 C_RED,    "-.", "^", 2.0),
    ]:
        ys = [m2[k]["mean_accs"][D] for D in ds]
        ax2.plot(x, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=lw)
    ax2.plot(x, [m2["Looped Cartan-SO(4) (|λ|=1)"]["best_seed_accs"][D] for D in ds],
             color=C_TEAL, linestyle=":", linewidth=1.5, alpha=0.85, label="Cartan-$SO(4)$ Best Seed (94.5%)")
    ax2.axvline(2.0, color=C_PURPLE, linestyle=":", linewidth=1.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ds)
    ax2.set_xlabel("Zero-Shot Thinking Depth $D$ on Non-Abelian $A_5$")
    ax2.set_ylabel("Vertical $A_5$ Composition Acc (%)")
    ax2.set_ylim(-5, 112)
    ax2.set_title("(b) Vertical Barrington $\\mathsf{NC}^1$ $A_5$: $99.9\\%$ @ $D{=}64$, $94.5\\%$ @ $D{=}256$")
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), frameon=True, framealpha=0.94, fontsize=6.6)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig1_isometric_pointer_a5")


def make_fig2():
    """Discovery #22 Module 3: 2x2 Space x Depth Factorization & Contraction on enwik8 (258k)."""
    d22 = json.loads((RES / "testtime_depth_extrap_data.json").read_text())
    m3 = d22["module3_enwik8_2d_grid"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.95))

    corners = ["in_dist_T128_D4", "depth_4x_T128_D16", "space_8x_T1024_D4", "joint_32x_T1024_D16"]
    xlbls = ["In-Dist\n(128, D4)", "4× Depth\n(128, D16)", "8× Space\n(1K, D4)", "32× Joint\n(1K, D16)"]
    x = np.arange(len(corners))
    w = 0.19
    arms = [
        ("Looped Triple-⊙ (SO4+Geo+Muon)", "Looped Triple-$\\odot$ (2.888 @ 32×!)", C_TEAL),
        ("Looped Llama-3 + Geodesic-⊙",    "Llama-3 + Geodesic-$\\odot$ (3.399)",   C_BLUE),
        ("Looped Llama-3 (Naive)",         "Llama-3 Naive (5.013)",                 C_RED),
        ("Looped Cartan-SO(4) (Naive)",    "Cartan-$SO(4)$ Naive (5.611)",          C_ORANGE),
    ]
    for ai, (k, lbl, col) in enumerate(arms):
        ys = [m3[k]["corners"][c] for c in corners]
        ax1.bar(x + (ai - 1.5) * w, ys, w, color=col, alpha=0.92, label=lbl)
    ax1.annotate("4.36× Lower PPL\nvs. Naive Llama-3!", xy=(3 - 1.5 * w, 2.95), xytext=(1.62, 4.45),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.4),
                 fontsize=7.3, fontweight="bold", color=C_TEAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlbls)
    ax1.set_ylabel("enwik8 Val Bits-per-Byte (bpb $\\downarrow$)")
    ax1.set_ylim(2.4, 6.05)
    ax1.set_title("(a) Exact $2\\times 2$ Space $\\times$ Depth Factorization (258k Params)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.5)

    # (b) Step deltas delta_1..delta_16 (log scale)
    ks = np.arange(1, 17)
    for k, lbl, col, ls, mk in [
        ("Looped Cartan-SO(4) (Naive)",    "Cartan-$SO(4)$ Naive ($\\delta_{16}=950.4$)",   C_ORANGE, "--", "D"),
        ("Looped Llama-3 (Naive)",         "Llama-3 Naive ($\\delta_{16}=199.4$)",          C_RED,    "-.", "^"),
        ("Looped Triple-⊙ (SO4+Geo+Muon)", "Looped Triple-$\\odot$ ($\\delta_{16}=0.0026$)",C_TEAL,   "-",  "o"),
        ("Looped Llama-3 + Geodesic-⊙",    "Llama-3 Geodesic ($\\delta_{16}\\to 0$)",       C_BLUE,   ":",  "s"),
    ]:
        ys = [max(1e-4, v) for v in m3[k]["step_deltas_d1_to_16"]]
        ax2.plot(ks, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=3.8, linewidth=2.1)
    ax2.set_yscale("log")
    ax2.set_xticks([1, 4, 8, 12, 16])
    ax2.set_xlabel("Thinking Loop Iteration $k$")
    ax2.set_ylabel("Step Delta $\\delta_k = \\|h_k - h_{k-1}\\|$ (log)")
    ax2.set_ylim(5e-5, 3000)
    ax2.set_title("(b) Banach Contraction vs. Naive Divergence (enwik8)")
    ax2.legend(loc="center right", frameon=True, framealpha=0.94, fontsize=6.6)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig2_enwik8_2d_factorization")


def make_fig3():
    """Discovery #29: 31M-Param WikiText-103 2D Space x Depth Extrapolation (NVIDIA A40)."""
    d29 = json.loads((RES / "looped_30m_2d_data.json").read_text())
    arms = d29["arms"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.95))

    specs = [
        ("Looped Pure SO(16) (0% KV + Geodesic ⊙)", "Looped Pure $SO(16)$ (0% KV · Geo $\\odot$)", C_TEAL,   "-",  "o", 2.6),
        ("Looped 1:1 SO(16)+NoPE (50% + Geo ⊙)",    "Looped 1:1 $SO(16)$+NoPE (Geo $\\odot$)",      C_BLUE,   "-",  "s", 2.4),
        ("Looped Llama-3 (RoPE + Geodesic ⊙)",      "Looped Llama-3 (RoPE + Geo $\\odot$)",          C_PURPLE, "--", "D", 2.1),
        ("Looped Llama-3 (RoPE + Naive Depth)",     "Looped Llama-3 (RoPE + Naive)",                 C_RED,    "-.", "^", 2.1),
    ]

    # (a) 8x Space Extrapolation at D=8 (16 effective layers -> 16x joint Space x Depth!)
    Ts = ["512", "1024", "2048", "4096"]
    x1 = np.arange(len(Ts))
    for k, lbl, col, ls, mk, lw in specs:
        ys = [arms[k]["grid_ppl"][T]["8"] for T in Ts]
        ax1.plot(x1, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=lw)
    ax1.annotate("390.1 PPL @ (4K, D8)!\n1.70× lower vs. Naive L3\n(0% KV · 31.37M params)",
                 xy=(3.0, 390.08), xytext=(0.95, 422.0),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.4),
                 fontsize=7.1, fontweight="bold", color=C_TEAL)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(["512\n(1×)", "1K\n(2×)", "2K\n(4×)", "4K\n(8×)"])
    ax1.set_xlabel("Zero-Shot Context $T$ at $D=8$ ($16$ Effective Layers)")
    ax1.set_ylabel("WikiText-103 Val Perplexity (PPL $\\downarrow$)")
    ax1.set_ylim(360, 745)
    ax1.set_title("(a) $16\\times$ Joint Space $\\times$ Depth: $T=512\\to 4\\mathrm{K}$ at $D=8$")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.5)

    # (b) 4x Zero-Shot Depth Scaling at T=4,096 (D = 2 -> 4 -> 8 -> 16 = 32 effective layers!)
    Ds = ["2", "4", "8", "16"]
    x2 = np.arange(len(Ds))
    for k, lbl, col, ls, mk, lw in specs:
        ys = [arms[k]["grid_ppl"]["4096"][D] for D in Ds]
        ax2.plot(x2, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=lw)
    ax2.annotate("529.5 PPL @ 32× (4K, D16)!\n#1 Overall (1.47× vs. Naive)",
                 xy=(3.0, 529.52), xytext=(1.05, 435.0),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.4),
                 fontsize=7.1, fontweight="bold", color=C_BLUE)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["D=2\n(4L)", "D=4\n(8L·tr)", "D=8\n(16L·2×)", "D=16\n(32L·4×)"])
    ax2.set_xlabel("Zero-Shot Thinking Loops $D$ at $T=4{,}096$ ($8\\times$ Space)")
    ax2.set_ylabel("WikiText-103 Val Perplexity (PPL $\\downarrow$)")
    ax2.set_ylim(360, 830)
    ax2.set_title("(b) $4\\times$ Depth Extrapolation at $T=4\\mathrm{K}$ ($D=2\\to 16$)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.5)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig3_31m_gpu_2d_grid")


def make_fig4():
    """Discovery #29: 31M-Scale Banach Contraction Deltas & 4-Corner Bar Comparison."""
    d29 = json.loads((RES / "looped_30m_2d_data.json").read_text())
    arms = d29["arms"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.95))

    ks = np.arange(1, 17)
    for k, lbl, col, ls, mk in [
        ("Looped Llama-3 (RoPE + Naive Depth)",     "Llama-3 Naive ($\\delta_{16}=0.0455$)",         C_RED,    "-.", "^"),
        ("Looped Pure SO(16) (0% KV + Geodesic ⊙)", "Pure $SO(16)$ Geo ($\\delta_{16}=0.00285$)",   C_TEAL,   "-",  "o"),
        ("Looped 1:1 SO(16)+NoPE (50% + Geo ⊙)",    "1:1 $SO(16)$+NoPE Geo ($\\delta_{16}=0.00230$)",C_BLUE,   "-",  "s"),
        ("Looped Llama-3 (RoPE + Geodesic ⊙)",      "Llama-3 Geo ($\\delta_{16}=0.00229$)",          C_PURPLE, "--", "D"),
    ]:
        ys = arms[k]["step_deltas_d1_to_16"]
        ax1.plot(ks, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=3.8, linewidth=2.1)
    ax1.set_yscale("log")
    ax1.annotate("19.8× Tighter Banach\nFixed-Point Contraction!", xy=(16, 0.0023), xytext=(7.2, 0.011),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.3),
                 fontsize=7.3, fontweight="bold", color=C_BLUE)
    ax1.set_xticks([1, 4, 8, 12, 16])
    ax1.set_xlabel("Thinking Loop Iteration $k$ (31M WikiText-103, A40)")
    ax1.set_ylabel("Relative Step Delta $\\delta_k$ (log scale)")
    ax1.set_ylim(1.2e-3, 2.0)
    ax1.set_title("(a) 31M-Scale Banach Contraction: Geodesic-$\\odot$ vs. Naive")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.6)

    # (b) 4-corner grouped bar summary
    groups = [
        ("In-Dist\n(512, D4)",  lambda r: r["grid_ppl"]["512"]["4"]),
        ("8× Space\n(4K, D4)",  lambda r: r["grid_ppl"]["4096"]["4"]),
        ("16× Joint\n(4K, D8)", lambda r: r["grid_ppl"]["4096"]["8"]),
        ("32× Joint\n(4K, D16)",lambda r: r["grid_ppl"]["4096"]["16"]),
    ]
    x2 = np.arange(len(groups))
    w = 0.19
    bar_arms = [
        ("Looped Pure SO(16) (0% KV + Geodesic ⊙)", "Pure $SO(16)$ Geo", C_TEAL),
        ("Looped 1:1 SO(16)+NoPE (50% + Geo ⊙)",    "1:1 $SO(16)$+NoPE", C_BLUE),
        ("Looped Llama-3 (RoPE + Geodesic ⊙)",      "Llama-3 Geo",        C_PURPLE),
        ("Looped Llama-3 (RoPE + Naive Depth)",     "Llama-3 Naive",      C_RED),
    ]
    for ai, (k, lbl, col) in enumerate(bar_arms):
        ys = [fn(arms[k]) for _, fn in groups]
        ax2.bar(x2 + (ai - 1.5) * w, ys, w, color=col, alpha=0.92, label=lbl)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([g[0] for g in groups])
    ax2.set_ylabel("WikiText-103 Val Perplexity (PPL $\\downarrow$)")
    ax2.set_ylim(300, 845)
    ax2.set_title("(b) 4-Corner 2D Space $\\times$ Depth Summary (31M Params)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.6, ncol=2)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig4_banach_contraction_31m")


if __name__ == "__main__":
    print("Generating Preprint #3 publication figures from Discoveries #22 & #29 JSONs...")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("All 4 vector PDF + PNG figures generated cleanly!")

#!/usr/bin/env python3
"""
Generate all 4 publication-grade vector (PDF + 260-DPI PNG) figures for Preprint #2:
  "Cartan–Dieudonné SO(4) State-Space Models: Shattering the Illusion of State,
   Emergent Platonic Solids, and 8x Zero-Shot Context Extrapolation Beyond Llama-3"
directly from the verified JSON telemetry of NeonAntigrav Discoveries #16-#20.
"""

import json
import math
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
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

# Colorblind-safe Okabe-Ito publication palette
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
    """Discovery #17: Barrington NC^1 A_5 OOD Extrapolation (L=6->1000) & Emergent Golden Icosahedron."""
    d17 = json.loads((RES / "barrington_so_ssm_data.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.95))

    # (a) 5-Paradigm OOD Extrapolation Curve on A_5 (L=6 -> 1,000)
    lens = d17["fine_lengths"]
    x = np.arange(len(lens))
    curves = [
        ("lie_so3",  "Lie $SO(3)$ $\\odot$-SSM (180p · 100% @ 1000)", C_TEAL,   "-",  "o"),
        ("lie_so4",  "Lie $SO(4)$ $\\odot$-SSM (360p · 100% @ 1000)", C_ORANGE, "--", "s"),
        ("gl_k4",    "Unconstrained $GL(4)$ ($|\\lambda|\\neq 1$ drift)", C_BLUE,   "-",  "^"),
        ("diag_ssm", "Diagonal SSM / Mamba-1 (Illusion ~2%)",         C_RED,    ":",  "D"),
        ("gru",      "Nonlinear GRU ($d=64$, ~1%)",                   C_GRAY,   "-.", "v"),
    ]
    for k, lbl, col, ls, mk in curves:
        ys = [d17["ood_curves"][k]["accs"][str(L)] for L in lens]
        ax1.plot(x, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=2.0)
    ax1.axvline(0.05, color=C_PURPLE, linestyle=":", linewidth=1.2)
    ax1.text(0.18, 52, "Train\n$L=6$", color=C_PURPLE, fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(L) for L in lens])
    ax1.set_xlabel("Zero-Shot Evaluation Length $L$ (Trained ONLY on $L=6$)")
    ax1.set_ylabel("Barrington $\\mathsf{NC}^1$ $A_5$ Acc (%)")
    ax1.set_ylim(-4, 110)
    ax1.set_title("(a) Barrington $\\mathsf{NC}^1$ $A_5$ Extrapolation ($166\\times$ OOD)")
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), frameon=True, framealpha=0.94, fontsize=7.2)

    # (b) Emergent Golden-Ratio Character Trace Spectrum + 3D Icosahedron Inset
    a5p = d17["platonic_emergence"]["A5_icosahedron"]
    th = a5p["exact_theory"]
    obs = a5p["traces"]
    x2 = np.arange(len(th))
    w = 0.35
    ax2.bar(x2 - w/2, [t["count"] for t in th], w, color=C_GRAY, alpha=0.80, label="Exact Icosahedral Theory")
    ax2.bar(x2 + w/2, [o["count"] for o in obs], w, color=C_ORANGE, alpha=0.92, label=f"Learned $SO(3)$ (hom={a5p['hom_err']:.4f})")
    for i, o in enumerate(obs):
        ax2.text(x2[i] + w/2, o["count"] + 0.5, f"{o['count']}×", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#B45309")
    xlbls = [f"{obs[i]['trace']:.4f}\n({th[i]['trace']:.3f})" for i in range(len(th))]
    ax2.set_xticks(x2)
    ax2.set_xticklabels(xlbls, fontsize=7.4)
    ax2.set_xlabel("Learned Trace $\\mathrm{Tr}(M(g))$ (Exact Theory Below)")
    ax2.set_ylabel("Conjugacy Class Multiplicity")
    ax2.set_ylim(0, 29.5)
    ax2.set_title("(b) Emergent Golden Ratio ($\\bar{\\phi}=-0.618034$) & Icosahedron")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.4)

    # Inset: exact 3D projection of the backprop-discovered 12-vertex, 30-edge Golden Icosahedron!
    ax_in = ax2.inset_axes([0.70, 0.56, 0.29, 0.42])
    ax_in.set_facecolor("#F8FAFC")
    solid = a5p["solid_3d"]
    verts = np.array(solid["vertices"])
    # Fixed clean 3D viewing rotation
    ay, ax_r = 0.55, 0.38
    Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(ax_r), -math.sin(ax_r)], [0, math.sin(ax_r), math.cos(ax_r)]])
    vp = (verts @ Ry.T) @ Rx.T
    for i, j in solid["edges"]:
        z_avg = 0.5 * (vp[i, 2] + vp[j, 2])
        ax_in.plot([vp[i, 0], vp[j, 0]], [vp[i, 1], vp[j, 1]],
                   color=C_ORANGE if z_avg > 0 else "#94A3B8",
                   linewidth=1.1 if z_avg > 0 else 0.65, alpha=0.9 if z_avg > 0 else 0.5)
    ax_in.scatter(vp[:, 0], vp[:, 1], s=14, c=C_BLUE, zorder=5)
    ax_in.set_xlim(-1.25, 1.25)
    ax_in.set_ylim(-1.25, 1.25)
    ax_in.set_aspect("equal")
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    for sp in ax_in.spines.values():
        sp.set_visible(True)
        sp.set_color("#CBD5E1")
    ax_in.set_title("12V / 30E Orbit", fontsize=7.2, pad=2, fontweight="bold")

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig1_barrington_platonic")


def make_fig2():
    """Discovery #18: Non-Abelian S_4 State Tracking & ⊙ Pareto Frontier (enwik8 vs MQAR)."""
    d18 = json.loads((RES / "cartan_so4_hybrid_data.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.95))

    # (a) Non-Abelian S_4 Sequential Prefix Tracking (t=1..6)
    xs = np.arange(1, 7)
    lines = [
        ("pure_so4",  "Pure Cartan-$SO(4)$ ($t=6$: 91.6%!)", C_TEAL,   "-",  "o"),
        ("hyb_so4",   "Hybrid $SO(4)$+Attn ($t=4$: 87.5%)",  C_PURPLE, "-",  "s"),
        ("pure_attn", "Pure-$\\odot$ Attn ($t=6$: 7.5%)",     C_BLUE,   "--", "^"),
        ("hyb_diag",  "Hybrid Diag+Attn ($t=4$: 53.1%)",      C_ORANGE, "-.", "D"),
        ("pure_diag", "Pure Diag-SSM $M=I$ ($t=3$: 19.3%)",   C_RED,    ":",  "v"),
    ]
    for k, lbl, col, ls, mk in lines:
        ys = d18["s4_state_2L"][k]["summary"]["pos_accs"]
        ax1.plot(xs, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=4.6, linewidth=2.1)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"$t={t}$" for t in xs])
    ax1.set_xlabel("Prefix Step $t$ on Non-Abelian $S_4$ ($g_1 \\cdots g_t$)")
    ax1.set_ylabel("Test Accuracy (%) (2 Seeds)")
    ax1.set_ylim(-4, 108)
    ax1.set_title("(a) Non-Abelian $S_4$ State Tracking (+87.4 pts vs Diag)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.2)

    # (b) ⊙ Pareto Frontier: MQAR Recall (%) vs enwik8 Val bpb (inverted y-axis: top-right = ideal)
    p_keys = ["pure_so4", "hyb_so4", "pure_attn"]
    px = [d18["mqar_2L"][k]["summary"]["mean_acc"] for k in p_keys]
    py = [d18["enwik8_4L"][k]["summary"]["mean_bpb"] for k in p_keys]
    ax2.plot(px, py, color=C_PURPLE, linestyle="--", linewidth=1.4, alpha=0.55, label="$\\odot$ Pareto Frontier")

    pts = [
        ("pure_so4",  "Pure Cartan-$SO(4)$ (0% KV)\n2.602 bpb", C_TEAL,   (10, -4),  "left"),
        ("pure_diag", "Pure Diag-SSM (0% KV)\n2.837 bpb",       C_ORANGE, (10, -2),  "left"),
        ("hyb_so4",   "Hybrid $SO(4)$+Attn (50% KV)\n2.797 bpb · 99.8% MQAR", C_PURPLE, (-14, 24), "right"),
        ("hyb_diag",  "Hybrid Diag+Attn (50% KV)\n2.816 bpb",   C_BLUE,   (-14, -22), "right"),
        ("pure_attn", "Pure-$\\odot$ Attn (100% KV)\n3.170 bpb",C_RED,    (-12, 4), "right"),
    ]
    for k, lbl, col, (dx, dy), ha in pts:
        mx = d18["mqar_2L"][k]["summary"]["mean_acc"]
        my = d18["enwik8_4L"][k]["summary"]["mean_bpb"]
        ax2.scatter([mx], [my], s=68, color=col, edgecolor="white", linewidth=1.0, zorder=5)
        arrow = dict(arrowstyle="-", color="#94A3B8", lw=0.9) if k in ("hyb_so4", "hyb_diag") else None
        ax2.annotate(lbl, (mx, my), xytext=(dx, dy), textcoords="offset points",
                     arrowprops=arrow, ha=ha, va="center", fontsize=7.3, fontweight="bold", color="#1E293B")
    ax2.set_xlim(0, 108)
    ax2.set_ylim(3.26, 2.50)  # Inverted: lower bpb (better) is UP!
    ax2.set_xlabel("Multi-Query Associative Recall MQAR (%)")
    ax2.set_ylabel("enwik8 Val bpb (↑ Better / Lower bpb)")
    ax2.set_title("(b) $\\odot$ Pareto Frontier: enwik8 Byte-LM vs. MQAR")
    ax2.text(105, 2.55, "★ IDEAL", ha="right", color=C_TEAL, fontsize=8.0, fontweight="bold")

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig2_pareto_s4_mqar")


def make_fig3():
    """Discovery #19: Converged Llama-3 (RoPE+SwiGLU) vs Cartan-SO(4) 8x Extrap & Induction-Sandwich Law."""
    d19 = json.loads((RES / "llama3_vs_cartan_so4_data.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.95))

    # (a) 8x Zero-Shot Context Extrapolation (T=128 -> 1,024) on Converged enwik8 (4.92M bytes)
    lens = ["128", "256", "512", "1024"]
    x = np.arange(len(lens))
    lines = [
        ("pure_so4",      "Pure Cartan-$SO(4)$ (0% KV · $\\Delta=-0.039$!)", C_TEAL,   "-",  "o"),
        ("hyb_3to1_so4",  "3:1 $SO(4)$ [S,RoPE,S,S] (25% KV)",              C_BLUE,   "-",  "s"),
        ("hyb_3to1_diag", "3:1 Diag [D,RoPE,D,D] (25% KV)",                 C_ORANGE, "--", "D"),
        ("llama3_rope",   "Llama-3 RoPE+SwiGLU (100% KV)",                  C_RED,    "-",  "^"),
        ("rope_odot",     "RoPE + Pure-$\\odot$ (100% KV)",                 C_PURPLE, ":",  "v"),
    ]
    for k, lbl, col, ls, mk in lines:
        ext = d19["enwik8_converged"][k]["summary"]["mean_extrap"]
        ys = [ext[L] for L in lens]
        ax1.plot(x, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=2.1)
    ax1.annotate("4.83× Lower PPL\n(2.100 vs 4.372)", xy=(3, 2.13), xytext=(1.92, 3.18),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3),
                 fontsize=7.6, fontweight="bold", color=C_TEAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["128 (1×)", "256 (2×)", "512 (4×)", "1,024 (8×)"])
    ax1.set_xlabel("Zero-Shot Eval Context Length $T$ (Trained ONLY at $T=128$)")
    ax1.set_ylabel("enwik8 Val bpb (lower = better)")
    ax1.set_ylim(1.95, 4.70)
    ax1.set_title("(a) Converged enwik8 (4.92M Bytes): $8\\times$ OOD Extrapolation")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.2)

    # (b) Induction-Sandwich Layer-Placement Law on MQAR (3L, 2 Seeds)
    order = ["pos_L0", "no_attn", "pos_L1", "pos_L2", "full_rope"]
    lbls = ["RoPE @ L0\n[R, S, S]", "0% KV\n[S, S, S]", "Sandwich L1\n[S, R, S]", "RoPE @ L2\n[S, S, R]", "Full Llama-3\n[R, R, R]"]
    cols = [C_RED, C_ORANGE, C_TEAL, C_BLUE, C_GRAY]
    means = [d19["mqar_sandwich"][k]["summary"]["mean_acc"] for k in order]
    stds = [d19["mqar_sandwich"][k]["summary"]["std_acc"] for k in order]
    x2 = np.arange(len(order))
    ax2.bar(x2, means, 0.58, yerr=stds, capsize=3.5, color=cols, alpha=0.92)
    for i, (m, sd) in enumerate(zip(means, stds)):
        ax2.text(x2[i], m + sd + 2.2, f"{m:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.annotate("+82.5 pts!\n(0 extra params)", xy=(2, 96), xytext=(0.45, 78),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.4),
                 fontsize=7.8, fontweight="bold", color=C_TEAL)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lbls, fontsize=8.0)
    ax2.set_ylabel("MQAR Associative Recall (%) (2 Seeds)")
    ax2.set_ylim(0, 116)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_title("(b) Induction-Sandwich Law: Layer-0 $SO(4)$ Binds $(k,v)$")

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig3_llama3_8x_extrap")


def make_fig4():
    """Discovery #20: Subword BPE-1024 Rank Preservation & Mechanistic SO(4) Syntax-Rotation Anatomy."""
    d20 = json.loads((RES / "bpe_so4_mechanistic_data.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.95))

    # (a) BPE-1024 Natural Mid-Layer Rank Preservation (L0 -> L4) without S_2
    xs = np.arange(5)
    lines = [
        ("pure_so4_bpe", "Pure Cartan-$SO(4)$ (L2=38.3 · 7.4×!)", C_TEAL,   "-",  "o"),
        ("hyb_so4_bpe",  "3:1 $SO(4)$ Sandwich (BPE 2.811 Win!)", C_BLUE,   "-",  "s"),
        ("hyb_diag_bpe", "3:1 Diag Hybrid (BPE 2.897)",           C_ORANGE, "--", "D"),
        ("llama3_bpe",   "Llama-3 SwiGLU (BPE 3.133 · L2=5.2)",   C_RED,    "-",  "^"),
    ]
    for k, lbl, col, ls, mk in lines:
        rl = d20["bpe_results"][k]["summary"]["r_layers"]
        ax1.plot(xs, rl, label=lbl, color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=2.1)
    ax1.annotate("7.4× Higher L2 Rank\n(Zero explicit $S_2$!)", xy=(2.05, 38.33), xytext=(2.58, 33.0),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3),
                 fontsize=7.6, fontweight="bold", color=C_TEAL)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["L0 (Emb)", "L1", "L2", "L3", "L4 (Out)"])
    ax1.set_xlabel("Network Depth on Real BPE-1024 Wikipedia")
    ax1.set_ylabel("Natural Effective Rank $r_{\\mathrm{eff}} = \\exp(S_2)$")
    ax1.set_ylim(0, 62)
    ax1.set_title("(a) BPE-1024: Natural $SO(4)$ Rank Preservation (No $S_2$)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.2)

    # (b) Mechanistic Layer-0 SO(4) Geodesic Character Rotations (Top 5 vs Gentlest 5)
    top5 = d20["so4_anatomy"]["top_rotating_chars_L0"][:5]
    bot5 = d20["so4_anatomy"]["gentlest_chars_L0"][:5]
    all_c = top5 + bot5
    y = np.arange(len(all_c))[::-1]
    vals = [c["mean_angle_deg"] for c in all_c]
    gams = [c["mean_gamma"] for c in all_c]
    cols = [C_RED] * 5 + [C_TEAL] * 5
    ax2.barh(y, vals, height=0.66, color=cols, alpha=0.90)
    for yi, v, g in zip(y, vals, gams):
        ax2.text(v + 1.2, yi, f"{v:.1f}° ($\\gamma$={g:.2f})", va="center", ha="left", fontsize=7.3, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"'{c['char']}'" for c in all_c], fontsize=8.4, family="monospace", fontweight="bold")
    ax2.set_xlim(90, 198)
    ax2.set_xlabel("Layer-0 Geodesic $SO(4)$ Angle $\\theta = \\arccos((\\mathrm{Tr}\\,M-2)/2)$")
    ax2.set_title("(b) Emergent Wikipedia Syntax: '[' 169.2° & Whitespace $\\gamma$=0.24")

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig4_bpe_rank_syntax")


def make_fig5():
    """Discovery #21: Triple-⊙ Polar Optimization (Muon) — enwik8 8x OOD, L2 Rank Rescue & Fisher-Rao Efficiency."""
    d21 = json.loads((RES / "thermo_muon_speedlimit_data.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.95))

    # (a) Real enwik8 (4L, 400 steps, 2 seeds): AdamW vs Hybrid Muon across T=128..1024
    lens = ["128", "256", "512", "1024"]
    x = np.arange(len(lens))
    m3 = d21["module3_enwik8_thermo"]
    series = [
        ("Llama-3 + AdamW",                   "Llama-3 + AdamW (L2 rk=8.7)",             C_RED,    "--", "^", 2.0),
        ("Llama-3 + Muon",                    "Llama-3 + Muon (L2 rk=35.3 · 4.0×!)",     C_ORANGE, "-",  "D", 2.2),
        ("Cartan-SO(4) + AdamW",              "Cartan-$SO(4)$ + AdamW (L2 rk=25.1)",     C_BLUE,   "--", "s", 2.1),
        ("Triple-Odot (Cartan-SO(4) + Muon)", "Triple-$\\odot$ ($SO(4)$+Muon · L2=36.9)", C_TEAL,   "-",  "o", 2.6),
    ]
    for key, lbl, col, ls, mk, lw in series:
        ys = [m3[key]["mean_extrap_bpb"][L] for L in lens]
        ax1.plot(x, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=5.0, linewidth=lw)
    ax1.annotate("Muon fixes $T=128$ rank,\nnot RoPE $8\\times$ drift!", xy=(3.0, 3.88), xytext=(1.75, 3.02),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.3),
                 fontsize=7.4, fontweight="bold", color=C_ORANGE)
    ax1.annotate("2.459 bpb ($2.72\\times$ lower PPL\nvs. Llama-3 + Muon!)", xy=(3.0, 2.4589), xytext=(1.25, 2.22),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.4),
                 fontsize=7.5, fontweight="bold", color=C_TEAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["$T=128$\n(train)", "$T=256$\n($2\\times$)", "$T=512$\n($4\\times$)", "$T=1{,}024$\n($8\\times$)"])
    ax1.set_ylabel("Validation Bits-per-Byte (bpb $\\downarrow$)")
    ax1.set_ylim(2.12, 4.35)
    ax1.set_title("(a) enwik8: Muon Rescues Llama-3 at $T=128$, Triple-$\\odot$ Wins $8\\times$")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.9)

    # (b) Moufang M_32 Fisher-Rao Efficiency & Automatic S_2 + enwik8 L2 Rank Comparison
    m32 = d21["module2_grokking_speed_limit"]["M32"]
    cats = ["$M_{32}$ Geodesic\n$\\eta_{\\mathrm{FR}}$ (%)", "$M_{32}$ Auto $S_2(E)$\n(% of $\\ln 31$)", "Llama-3 L2\nEff. Rank", "$SO(4)$ L2\nEff. Rank"]
    ceil_m32 = np.log(31.0)
    adam_vals = [
        m32["All-AdamW"]["mean_eta_fr_pct"],
        100.0 * m32["All-AdamW"]["mean_s2_e"] / ceil_m32,
        m3["Llama-3 + AdamW"]["mean_layer2_rank"],
        m3["Cartan-SO(4) + AdamW"]["mean_layer2_rank"],
    ]
    muon_vals = [
        m32["All-Muon"]["mean_eta_fr_pct"],
        100.0 * m32["All-Muon"]["mean_s2_e"] / ceil_m32,
        m3["Llama-3 + Muon"]["mean_layer2_rank"],
        m3["Triple-Odot (Cartan-SO(4) + Muon)"]["mean_layer2_rank"],
    ]
    x2 = np.arange(len(cats))
    w = 0.34
    b1 = ax2.bar(x2 - w / 2, adam_vals, width=w, color=C_PURPLE, alpha=0.88, label="AdamW")
    b2 = ax2.bar(x2 + w / 2, muon_vals, width=w, color=C_TEAL, alpha=0.92, label="Muon (Polar $UV^\\top$)")
    for i, (av, mv) in enumerate(zip(adam_vals, muon_vals)):
        ax2.text(x2[i] - w / 2, av + 1.8, f"{av:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_PURPLE)
        ax2.text(x2[i] + w / 2, mv + 1.8, f"{mv:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_TEAL)
    ax2.annotate("+13.8 pts $\\eta_{\\mathrm{FR}}$\n($2.41\\times$ faster $T_{95}$)", xy=(0.17, 63.0), xytext=(-0.44, 83.0),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
                 fontsize=7.2, fontweight="bold", color=C_TEAL)
    ax2.annotate("$4.04\\times$ rank\nrescue!", xy=(2.17, 41.0), xytext=(2.05, 62.0),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
                 fontsize=7.2, fontweight="bold", color=C_TEAL)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=7.8)
    ax2.set_ylabel("Percentage (%) / Effective Rank $r_{\\mathrm{eff}}$")
    ax2.set_ylim(0, 114)
    ax2.set_title("(b) Polar Gradient $S_2$: Straighter Grokking & Rank Rescue")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.4)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig5_triple_odot_muon")


def make_fig6():
    """Discoveries #24 & #25: Iso-Parameter Holographic Capacity Law (0%-KV MQAR) & Vectorized Triton SO(4/8/16) vs FlashAttn-2."""
    d24 = json.loads((RES / "holographic_sok_capacity_data.json").read_text())
    d25 = json.loads((RES / "triton_so16_jubilee_data.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.05))

    # (a) Iso-Parameter Holographic Capacity Phase Transition on 0%-KV MQAR (336,320 exact params)
    m1 = d24["module1_capacity_phase"]
    ms = ["4", "8", "12"]
    x = np.arange(len(ms))
    series = [
        ("Cartan-SO(16) (2×16)", "Pure $SO(16)$ (2×16 · 512 slots)", C_TEAL,   "-",  "o", 2.6),
        ("Cartan-SO(8) (4×8)",   "Pure $SO(8)$ (4×8 · 256 slots)",   C_BLUE,   "-",  "s", 2.3),
        ("Cartan-SO(4) (8×4)",   "Pure $SO(4)$ (8×4 · 128 slots)",   C_ORANGE, "--", "D", 2.0),
        ("Cartan-SO(2) (16×2)",  "Pure $SO(2)$ (16×2 · 64 slots)",   C_GRAY,   ":",  "v", 1.8),
        ("Diag-SSM (4×8)",       "Diag-SSM (4×8 · 256 slots)",       C_PURPLE, "-.", "^", 1.8),
        ("DeltaNet (4×8)",       "DeltaNet (4×8 · 256 slots)",       C_RED,    "--", "x", 1.9),
    ]
    for k, lbl, col, ls, mk, lw in series:
        ys = [m1[k]["by_M"][M]["mean_acc"] for M in ms]
        ax1.plot(x, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=5.0, linewidth=lw)
    ax1.annotate("99.9% @ M=8 · 99.3% @ M=12\n(0% KV · 0 extra params!)",
                 xy=(2.0, 99.29), xytext=(0.48, 86.0),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.4),
                 fontsize=7.1, fontweight="bold", color=C_TEAL)
    ax1.annotate("DeltaNet: 18.4%→15.4%", xy=(1.0, 18.42), xytext=(0.12, 51.0),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1),
                 fontsize=7.0, fontweight="bold", color=C_RED)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["$M=4$ pairs", "$M=8$ pairs", "$M=12$ pairs"])
    ax1.set_xlabel("MQAR Key–Value Pairs $M$ (Zero Attention, Iso-Param 336k)")
    ax1.set_ylabel("0%-KV Associative Recall (%)")
    ax1.set_ylim(-4, 112)
    ax1.set_title("(a) Iso-Parameter Holographic Capacity Law ($k \\geq M$)")
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), frameon=True, framealpha=0.95, fontsize=6.4, ncol=1)

    # (b) Vectorized 2D-Tile Triton SO(4/8/16) vs FlashAttention-2 on NVIDIA A40 (Fwd+Bwd ms, log-log)
    bench = d25["module1_triton_sok"]["benchmark"]
    Ts = [b["T"] for b in bench]
    x2 = np.arange(len(Ts))
    ax2.plot(x2, [b["flash_fb_ms"] for b in bench], label="FlashAttention-2 (PyTorch SDPA, $O(T^2)$)", color=C_RED, linestyle="--", marker="^", markersize=5.2, linewidth=2.3)
    ax2.plot(x2, [b["so16_fb_ms"] for b in bench],  label="Triton $SO(16)$ (2D-tile, 673 MB @ 16K)",   color=C_PURPLE, linestyle="-", marker="D", markersize=4.8, linewidth=2.1)
    ax2.plot(x2, [b["so8_fb_ms"] for b in bench],   label="Triton $SO(8)$ (1.28× faster @ 16K!)",      color=C_BLUE,   linestyle="-", marker="s", markersize=4.8, linewidth=2.2)
    ax2.plot(x2, [b["so4_fb_ms"] for b in bench],   label="Triton $SO(4)$ (2.36× faster @ 16K!)",      color=C_TEAL,   linestyle="-", marker="o", markersize=5.0, linewidth=2.5)
    ax2.set_yscale("log")
    ax2.annotate("2.36× faster\nthan FlashAttn-2!", xy=(5.0, 16.0), xytext=(3.45, 2.35),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3),
                 fontsize=7.3, fontweight="bold", color=C_TEAL)
    ax2.annotate("1.28× faster\n(30.9 vs 39.6 ms)", xy=(4.95, 31.2), xytext=(2.55, 36.0),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2),
                 fontsize=7.1, fontweight="bold", color=C_BLUE)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["512", "1K", "2K", "4K", "8K", "16K"])
    ax2.set_xlabel("Sequence Length $T$ (NVIDIA A40 48 GB, $B=4, d=512$)")
    ax2.set_ylabel("Forward + Backward Latency (ms, log scale)")
    ax2.set_ylim(0.38, 82.0)
    ax2.set_title("(b) Vectorized Fused Triton $SO(k)$ vs. FlashAttention-2")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.7)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig6_holographic_triton_gpu")


def make_fig7():
    """Discoveries #26 & #28: 32.8M-Token Deep Convergence (16x OOD to 8K) vs Best-Tuned Llama-3-50M & 32x (8K) Zero-Pos Passkey."""
    d26 = json.loads((RES / "reviewer2_stress_data.json").read_text())
    d28 = json.loads((RES / "nope_so16_passkey_data.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.05))

    # (a) 32.8M-Token Deep Convergence & 16x OOD Extrapolation (T=512 -> 8,192, NVIDIA A40)
    m2 = d26["module2_deep_33m_16x"]
    l3_key = [k for k in m2 if "Llama-3" in k][0]
    lens = ["512", "1024", "2048", "4096", "8192"]
    x = np.arange(len(lens))
    curves = [
        (l3_key,                                  "Best-Tuned Llama-3-50M (Muon 0.01 · 100% KV)", C_RED,  "--", "^", 2.3),
        ("3:1 Cartan-SO(16)-47M + Muon (25% KV)", "3:1 Cartan-$SO(16)$-47M (25% KV · 1.84×)",      C_BLUE, "-",  "s", 2.3),
        ("Pure Cartan-SO(16)-46M + Muon (0% KV)", "Pure Cartan-$SO(16)$-46M (0% KV · 1.90×!)",     C_TEAL, "-",  "o", 2.7),
    ]
    for k, lbl, col, ls, mk, lw in curves:
        ys = [m2[k]["extrap_ppl"][L] for L in lens]
        ax1.plot(x, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=5.0, linewidth=lw)
    ax1.annotate("50.84 PPL @ 8K (16× OOD!)\n1.90× lower PPL vs. Tuned Llama-3\n(4.71M fewer params · 0% KV)",
                 xy=(4.0, 50.84), xytext=(1.25, 62.5),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.4),
                 fontsize=7.2, fontweight="bold", color=C_TEAL)
    ax1.annotate("96.49 PPL\n(+17.0 drift)", xy=(4.0, 96.49), xytext=(2.82, 99.0),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
                 fontsize=7.2, fontweight="bold", color=C_RED)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["512\n(1×)", "1K\n(2×)", "2K\n(4×)", "4K\n(8×)", "8K\n(16×)"])
    ax1.set_xlabel("Zero-Shot Eval Context $T$ (32.8M WT-103 Toks, $T_{\\mathrm{train}}=512$)")
    ax1.set_ylabel("WikiText-103 Validation Perplexity (PPL $\\downarrow$)")
    ax1.set_ylim(44, 114)
    ax1.set_title("(a) 32.8M-Token Deep Showdown vs. Best-Tuned Llama-3-50M")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.7)

    # (b) Zero-Position 3:1 Cartan-SO(16) + NoPE: 100.0% Exact Passkey @ 32x (8K) (Discovery #28)
    m1 = d28["module1_passkey_16x_32x"]
    p_lens = ["256", "512", "1024", "2048", "4096", "8192"]
    x2 = np.arange(len(p_lens))
    p_curves = [
        ("3:1 SO(16) + NoPE (25% KV)", "3:1 $SO(16)$ + NoPE (25% KV · 100% @ 8K!)", C_TEAL,   "-",  "o", 2.9),
        ("Llama-3 (NoPE, 100% KV)",    "Llama-3 NoPE (100% KV · fails enwik8)",     C_BLUE,   "--", "s", 2.1),
        ("3:1 SO(16) + RoPE (25% KV)", "3:1 $SO(16)$ + RoPE (25% KV · 0% @ 4K)",    C_ORANGE, "-.", "D", 2.0),
        ("Llama-3 (RoPE, 100% KV)",    "Llama-3 RoPE (100% KV · 0% @ 8K)",          C_RED,    "--", "^", 2.1),
    ]
    for k, lbl, col, ls, mk, lw in p_curves:
        ys = [m1[k]["exact_acc"][L] for L in p_lens]
        ax2.plot(x2, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=lw)
    ax2.annotate("100.0% Exact @ 8K (32×!)\n100.0% needle attn mass\n(0 pos encodings · 25% KV)",
                 xy=(5.0, 100.0), xytext=(2.45, 56.0),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.4),
                 fontsize=7.1, fontweight="bold", color=C_TEAL)
    ax2.annotate("Llama-3 NoPE: 75.0%\n(but 3.099 bpb on enwik8!)",
                 xy=(5.0, 75.0), xytext=(2.70, 32.0),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1),
                 fontsize=6.9, fontweight="bold", color=C_BLUE)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["256\n(1×)", "512\n(2×)", "1K\n(4×)", "2K\n(8×)", "4K\n(16×)", "8K\n(32×)"])
    ax2.set_xlabel("Zero-Shot Passkey Context $T$ (Curriculum Train $T \\leq 256$)")
    ax2.set_ylabel("Exact 4-Digit Passkey Accuracy (%)")
    ax2.set_ylim(-5, 114)
    ax2.set_title("(b) Zero-Position 3:1 $SO(16)$ + NoPE: 100% Exact @ 32× (8K)")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.4)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig7_50m_deep_passkey")


if __name__ == "__main__":
    print("Generating Preprint #2 publication figures from Discoveries #16-#26 JSONs...")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    print("All 7 vector PDF + PNG figures generated cleanly!")

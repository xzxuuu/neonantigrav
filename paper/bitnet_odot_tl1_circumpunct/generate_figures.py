#!/usr/bin/env python3
"""
Generate all 4 publication-grade vector PDF + high-DPI PNG figures for Preprint #5:
"The 5-Zero Architecture: Sub-1 MB 1.58-Bit Cartan-SO(16) Language Models,
Coxeter Root Resonance, Zero-Multiplier TL1 NEON, and the Fast-Weight Recovery Law"
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

C_L3   = "#d62728"
C_BL3  = "#e67e22"
C_SO16 = "#0072b2"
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
    d34 = load_json("bitnet_odot_data.json")
    m1 = d34["module1_enwik8_8x"]
    m2 = d34["module2_s4_group_8x"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.15), gridspec_kw={"wspace": 0.28})

    lens = ["128", "256", "512", "1024"]
    xs = np.arange(len(lens))
    xlbls = ["128\n(1×)", "256\n(2×)", "512\n(4×)", "1,024\n(8×)"]

    curves = [
        ("FP32 Llama-3 (100% KV)",              C_L3,   "--o", "FP32 Llama-3 (6,375 KB, 100% KV)"),
        ("BitNet b1.58 Llama-3 (100% KV)",      C_BL3,  ":s",  "BitNet Llama-3 (348 KB, 1.58b)"),
        ("BitNet-⊙ Pure SO(16) (5 Zeros!)",     C_WIN,  "-D",  "BitNet-⊙ Pure SO(16) (285 KB, 5×0!)"),
        ("BitNet-⊙ 3:1 SO(16)+NoPE (25% KV)",   C_GOLD, "-.^", "BitNet-⊙ 3:1 SO(16)+NoPE (301 KB)"),
        ("FP32 Pure SO(16) (0% KV)",            C_SO16, "-v",  "FP32 Pure SO(16) (5,174 KB, 0% KV)"),
    ]
    for key, col, fmt, lbl in curves:
        ys = [m1[key]["extrap_bpc"][L] for L in lens]
        lw = 2.5 if "5 Zeros" in key else 1.85
        ax1.plot(xs, ys, fmt, color=col, lw=lw, ms=5.0, label=lbl)

    ax1.annotate("2.767 bpc\n(6,375 KB)", xy=(3, 2.7669), xytext=(2.18, 2.79),
                 fontsize=7.3, fontweight="bold", color=C_L3,
                 arrowprops=dict(arrowstyle="->", color=C_L3, lw=0.9))
    ax1.annotate("2.509 bpc (−0.258 vs L3!)\n284.6 KB (22.4× smaller)", xy=(3, 2.5094), xytext=(0.05, 2.71),
                 fontsize=7.3, fontweight="bold", color="#046c4e",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#ecfdf5", ec=C_WIN, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_WIN, lw=1.0))
    ax1.annotate("2.309", xy=(3, 2.309), xytext=(2.75, 2.265), fontsize=7.3, fontweight="bold", color=C_SO16)

    ax1.set_xticks(xs)
    ax1.set_xticklabels(xlbls)
    ax1.set_ylim(2.24, 2.86)
    ax1.set_xlim(-0.18, 3.22)
    ax1.set_ylabel("Official enwik8 Zero-Shot BPC (↓)")
    ax1.set_xlabel("Context Length $T$ (Trained Strictly at $T_{\\mathrm{train}}=128$)")
    ax1.set_title("(a) 5-Zero BitNet-⊙: 8× Extrapolation & 22.4× Weight Dominance")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=6.9)

    slens = ["32", "64", "128", "256"]
    sx = np.arange(len(slens))
    slbls = ["32\n(1×)", "64\n(2×)", "128\n(4×)", "256\n(8×)"]

    y_bl3 = [m2["BitNet b1.58 Llama-3 (RoPE)"]["accs"][L] for L in slens]
    y_fso = [m2["FP32 Exact Iso Cartan-SO(8)"]["accs"][L] for L in slens]
    y_bso = [m2["BitNet-⊙ Exact Iso Cartan-SO(8)"]["accs"][L] for L in slens]

    ax2.axhline(100.0 / 24.0, color=C_GRAY, ls="--", lw=1.2)
    ax2.text(0.05, 5.1, "Chance ($1/24 = 4.17\\%$)", fontsize=7.3, color=C_GRAY)

    ax2.plot(sx, y_bl3, "--o", color=C_L3, lw=1.9, ms=4.8, label="BitNet b1.58 Llama-3 (RoPE, 26.6 KB)")
    ax2.plot(sx, y_fso, "-^", color=C_SO16, lw=2.0, ms=5.0, label="FP32 Exact Iso Cartan-SO(8) (147.8 KB)")
    ax2.plot(sx, y_bso, "-D", color=C_WIN, lw=2.6, ms=5.4, label="BitNet-⊙ Exact Iso Cartan-SO(8) (8.7 KB, 1.58b)")

    for i, v in enumerate(y_bso):
        ax2.text(sx[i], v + 1.15, f"{v:.1f}%", ha="center", fontsize=7.4, fontweight="bold", color="#046c4e")
    ax2.annotate("Coxeter $W(A_3)$ Root Resonance:\nTernary $\\{-1,0,+1\\}$ beats FP32!",
                 xy=(1, 22.8), xytext=(0.15, 16.0),
                 fontsize=7.2, fontweight="bold", color="#046c4e",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#ecfdf5", ec=C_WIN, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_WIN, lw=1.0))

    ax2.set_xticks(sx)
    ax2.set_xticklabels(slbls)
    ax2.set_ylim(0, 31.5)
    ax2.set_xlim(-0.20, 3.22)
    ax2.set_ylabel("Exact $S_4$ Group State Accuracy (% ↑)")
    ax2.set_xlabel("Sequence Length $T$ (600 Muon Steps, $T_{\\mathrm{train}}=32$)")
    ax2.set_title("(b) Coxeter/Weyl Resonance on Non-Abelian $S_4 \\cong W(A_3)$")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.9)

    save_fig(fig, "fig1_bitnet_5zero_and_coxeter")


def make_fig2():
    d35 = load_json("fx2_cmix_bitnet_odot_data.json")
    d36 = load_json("fx2_cmix_bitnet_v2_data.json")
    d33 = load_json("enwik8_100mb_so16_data.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.20), gridspec_kw={"wspace": 0.28})

    names = [
        "D#34\n16-Wt\n(4.1M)",
        "D#35\nSDOT2B\n(3.9M)",
        "D#30\nINT8\n(4.1M)",
        "D#35\nTL1*\n(3.9M)",
        "D#36\nTL1*\n(3.9M v2)",
        "D#35\nSDOT2B\n(1.85M)",
        "D#35\nTL1*\n(1.85M)",
    ]
    vals = [
        d35["module2_neon_kernels"]["d34_baseline_16wt_410m_tok_s"],
        d35["module2_neon_kernels"]["b39_sdot2b"]["tok_s"],
        d35["module2_neon_kernels"]["d30_int8_sdot_410m_tok_s"],
        d35["module2_neon_kernels"]["b39_tl1"]["tok_s"],
        d36["module2_models"]["v2_390m"]["tl1"]["tok_s"],
        d35["module2_neon_kernels"]["b18_sdot2b"]["tok_s"],
        d35["module2_neon_kernels"]["b18_tl1"]["tok_s"],
    ]
    cols = [C_L3, C_PURP, C_SO16, C_WIN, "#059669", "#8b5cf6", C_GOLD]
    xs = np.arange(len(names))
    bars = ax1.bar(xs, [v / 1000.0 for v in vals], width=0.58, color=cols, edgecolor="#1e293b", lw=0.6)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{v/1000:.1f}k",
                 ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax1.axhline(21.7875, color=C_SO16, ls=":", lw=1.2)
    ax1.annotate("Hardware INT8 SDOT (21.8k)\n(beaten by 0-mul TL1*!)",
                 xy=(2, 22.0), xytext=(0.05, 34.5),
                 fontsize=7.2, fontweight="bold", color=C_SO16,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#eff6ff", ec=C_SO16, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_SO16, lw=0.95))
    ax1.set_xticks(xs)
    ax1.set_xticklabels(names, fontsize=7.2)
    ax1.set_ylim(0, 53)
    ax1.set_ylabel("Strict 1-Core Apple M4 Throughput (k tok/s ↑)")
    ax1.set_title("(a) Zero-Multiplier TL1* NEON LUT Beats Hardware INT8 SDOT")

    groups = [
        "INT8 SO(16)\n3.90M (D#33)",
        "BitNet-⊙ 3.90M\n1.58b (D#35/36)",
        "BitNet-⊙ 1.85M\n1.58b (D#35/36)",
        "BitNet-⊙ v2 3.90M\nT=256 (D#36)",
    ]
    st_vals = [
        d33["module2_200kb_warm10m"]["fx2_cmix_SO16_static"]["standalone_nn_bpc"],
        d35["module3_warm10m"]["bitnet_390m_static"]["standalone_nn_bpc"],
        d35["module3_warm10m"]["bitnet_185m_static"]["standalone_nn_bpc"],
        np.nan,
    ]
    fw1_vals = [
        d33["module2_200kb_warm10m"]["fx2_cmix_SO16_online_fw"]["standalone_nn_bpc"],
        d35["module3_warm10m"]["bitnet_390m_online_fw"]["standalone_nn_bpc"],
        d35["module3_warm10m"]["bitnet_185m_online_fw"]["standalone_nn_bpc"],
        np.nan,
    ]
    fw2_vals = [
        np.nan,
        d36["module1_zero_retrain_ablation"]["d35_390m_dual_v3_warm"]["standalone_nn_bpc"],
        d36["module1_zero_retrain_ablation"]["d35_185m_dual_v3_warm"]["standalone_nn_bpc"],
        d36["module3_eval200kb"]["v2_390m_warm"]["standalone_nn_bpc"],
    ]

    gx = np.arange(len(groups))
    w = 0.25
    for i in range(len(groups)):
        if not np.isnan(st_vals[i]):
            ax2.bar(gx[i] - w, st_vals[i], width=w, color="#cbd5e1", edgecolor="#475569", lw=0.7,
                    label="Static NN (0 online adapt)" if i == 0 else None)
            ax2.text(gx[i] - w, st_vals[i] + 0.008, f"{st_vals[i]:.3f}", ha="center", fontsize=6.9, color="#334155")
        if not np.isnan(fw1_vals[i]):
            ax2.bar(gx[i], fw1_vals[i], width=w, color=C_SO16, edgecolor="#1e293b", lw=0.6,
                    label="+Single-τ ΔW_fw (0 extra B)" if i == 0 else None)
            ax2.text(gx[i], fw1_vals[i] + 0.008, f"{fw1_vals[i]:.3f}", ha="center", fontsize=6.9, fontweight="bold", color=C_SO16)
        if not np.isnan(fw2_vals[i]):
            x_pos = gx[i] + w if i < 3 else gx[i]
            ax2.bar(x_pos, fw2_vals[i], width=w, color=C_WIN, edgecolor="#1e293b", lw=0.6,
                    label="+Dual-τ ΔW_fast+ΔW_slow (0 B)" if i == 1 else None)
            ax2.text(x_pos, fw2_vals[i] + 0.008, f"{fw2_vals[i]:.3f}", ha="center", fontsize=6.9, fontweight="bold", color="#046c4e")

    ax2.axhline(2.00, color=C_GOLD, ls="--", lw=1.2)
    ax2.text(-0.45, 2.009, "2.00 bpc standalone", fontsize=7.1, color=C_GOLD, fontweight="bold")
    ax2.annotate("−0.1256 bpc (2.89× vs INT8!)\n96.0% tax erased w/ Dual-τ",
                 xy=(1 + w, 1.915), xytext=(-0.44, 2.135),
                 fontsize=7.0, fontweight="bold", color="#046c4e",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#ecfdf5", ec=C_WIN, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_WIN, lw=0.95))
    ax2.annotate("1.8515 bpc\n(beats INT8 1.895!)",
                 xy=(3, 1.862), xytext=(2.46, 1.925),
                 fontsize=7.0, fontweight="bold", color="#046c4e",
                 bbox=dict(boxstyle="round,pad=0.20", fc="#ecfdf5", ec=C_WIN, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_WIN, lw=0.95))

    ax2.set_xticks(gx)
    ax2.set_xticklabels(groups, fontsize=7.1)
    ax2.set_ylim(1.78, 2.23)
    ax2.set_ylabel("Standalone Neural enwik8 BPC (↓, Zero cmix)")
    ax2.set_title("(b) The 1.58-Bit Fast-Weight Recovery Law (0 Extra Bytes)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.7)

    save_fig(fig, "fig2_tl1_neon_and_fw_recovery")


def make_fig3():
    d33 = load_json("enwik8_100mb_so16_data.json")
    d35 = load_json("fx2_cmix_bitnet_odot_data.json")
    d36 = load_json("fx2_cmix_bitnet_v2_data.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.25), gridspec_kw={"wspace": 0.30})

    items = [
        ("D#35 BitNet-L3 4.79M",        d35["module3_warm10m"]["fx2_cmix_BitNet_Llama3"]["bpc"], C_L3),
        ("D#33 FP32 Llama-3 4.79M",     d33["module2_200kb_warm10m"]["fx2_cmix_T"]["bpc"],       "#e11d48"),
        ("D#35 BitNet-⊙ 3.90M (V2)",    d35["module3_warm10m"]["bitnet_390m_online_fw"]["bpc"],  C_GRAY),
        ("D#33 INT8 SO(16) (3.72 MB)",  d33["module2_200kb_warm10m"]["fx2_cmix_SO16_online_fw"]["bpc"], C_SO16),
        ("D#36 Fast 1.85M (439 KB)",    d36["module1_zero_retrain_ablation"]["d35_185m_dual_v3_warm"]["bpc"], C_PURP),
        ("D#35 + Dual-FW (0-retrain)",  d36["module1_zero_retrain_ablation"]["d35_390m_dual_v2_warm"]["bpc"], "#6366f1"),
        ("D#35 + Conf-MixV3 (0-ret.)",  d36["module1_zero_retrain_ablation"]["d35_390m_single_v3_warm"]["bpc"], "#3b82f6"),
        ("D#35 + Dual-FW+V3 (0-ret.)",  d36["module1_zero_retrain_ablation"]["d35_390m_dual_v3_warm"]["bpc"], "#0ea5e9"),
        ("Looped 3L×2 (477 KB)*",       d36["module3_eval200kb"]["looped_204m_warm"]["bpc"],     C_GOLD),
        ("BitNet-⊙ v2 3.90M (857 KB)*", d36["module3_eval200kb"]["v2_390m_warm"]["bpc"],         C_WIN),
    ]
    ys = np.arange(len(items))
    bars = ax1.barh(ys, [it[1] for it in items], height=0.66, color=[it[2] for it in items], edgecolor="#1e293b", lw=0.5)
    ax1.axvline(1.80, color=C_GOLD, ls="--", lw=1.2)
    ax1.text(1.804, 8.95, "1.80 bpc\nbarrier", fontsize=7.2, color=C_GOLD, fontweight="bold", va="center")
    for b, it in zip(bars, items):
        ax1.text(it[1] + 0.003, b.get_y() + b.get_height() / 2, f"{it[1]:.4f}",
                 va="center", fontsize=7.2, fontweight="bold" if "*" in it[0] else "normal")
    ax1.set_yticks(ys)
    ax1.set_yticklabels([it[0] for it in items], fontsize=7.3)
    ax1.invert_yaxis()
    ax1.set_xlim(1.70, 1.945)
    ax1.set_xlabel("Official 200 KB enwik8 Warm BPC (↓, Blind SHA-256 Verified)")
    ax1.set_title("(a) Causal Ablation & Sub-1.75 bpc Breakthrough")

    gen_lbls = [
        "D#31\nv1 INT8\n(940K)",
        "D#32\nv2 INT8\n(1.7M)",
        "D#33\nv3 INT8\n(3.7M)",
        "D#35\nBitNet\n(862K)",
        "D#36 1M\nv2 3.9M\n(857K)",
        "D#36\nLooped\n(477K)",
        "D#36\nv2 3.9M*\n(857K)",
    ]
    proj_mb = [276.0, 273.3, 231.4, 230.7, 225.8, 221.7, 219.3]
    gcols = [C_GRAY, C_GRAY, C_SO16, "#6366f1", "#0ea5e9", C_GOLD, C_WIN]
    gx = np.arange(len(gen_lbls))
    gb = ax2.bar(gx, proj_mb, width=0.58, color=gcols, edgecolor="#1e293b", lw=0.6)
    for b, v in zip(gb, proj_mb):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}",
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.axhline(220.0, color=C_WIN, ls="--", lw=1.3)
    ax2.text(6.35, 268.0, "--- 220 MB Hutter barrier\n(Real bytes: stream + LZMA\nweights + dict + 25.5 KB bin)",
             ha="right", va="top", fontsize=7.1, color="#046c4e",
             bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec=C_WIN, lw=0.8))
    ax2.set_xticks(gx)
    ax2.set_xticklabels(gen_lbls, fontsize=7.0)
    ax2.set_ylim(205, 287)
    ax2.set_ylabel("Weight-Counted 1 GB enwik9 Projection (MB ↓)")
    ax2.set_title("(b) End-to-End 1 GB Hutter Trajectory (#31 → #36)")

    save_fig(fig, "fig3_ablation_and_hutter_pareto")


def make_fig4():
    d36 = load_json("fx2_cmix_bitnet_v2_data.json")
    s1 = d36["module3_stress1mb"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.05), gridspec_kw={"wspace": 0.28})
    xs = [c["raw_kb_end"] for c in s1["v2_390m"]["chunks"]]

    ax1.axhline(1.80, color=C_GOLD, ls="--", lw=1.2)
    ax1.text(500, 1.804, "1.80 bpc barrier", ha="center", fontsize=7.2, color=C_GOLD, fontweight="bold")

    ax1.plot(xs, [c["cum_bpc"] for c in s1["fast_185m"]["chunks"]],   "-^", color=C_PURP, lw=1.9, ms=4.5,
             label="Fast BitNet-⊙ 1.85M (439 KB, 5.80 h → 1.8568)")
    ax1.plot(xs, [c["cum_bpc"] for c in s1["looped_204m"]["chunks"]], "-s", color=C_GOLD, lw=2.0, ms=4.5,
             label="Looped 2× BitNet-⊙ 1.99M (477 KB, 9.77 h → 1.8264)")
    ax1.plot(xs, [c["cum_bpc"] for c in s1["v2_390m"]["chunks"]],     "-D", color=C_WIN,  lw=2.5, ms=5.0,
             label="BitNet-⊙ v2 3.90M (857 KB, 9.78 h → 1.7994)")

    ax1.annotate("1.7044 cum bpc\n@ 400 KB", xy=(400, 1.7044), xytext=(450, 1.680),
                 fontsize=7.2, fontweight="bold", color="#046c4e",
                 arrowprops=dict(arrowstyle="->", color=C_WIN, lw=0.9))
    ax1.annotate("1.7994 bpc\n(224,929 B)", xy=(1000, 1.7994), xytext=(775, 1.725),
                 fontsize=7.3, fontweight="bold", color="#046c4e",
                 arrowprops=dict(arrowstyle="->", color=C_WIN, lw=1.0))

    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"{k}K" if k < 1000 else "1.0M" for k in xs], fontsize=7.4)
    ax1.set_ylim(1.66, 1.92)
    ax1.set_xlabel("Cumulative Unseen Official enwik8 Stream (bytes 95.0M..96.0M)")
    ax1.set_ylabel("Cumulative Blind Lossless BPC (↓)")
    ax1.set_title("(a) Full 1.0 MB Blind SHA-256 Stress Test (Cumulative)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.8)

    ax2.plot(xs, [c["chunk_nn_bpc"] for c in s1["v2_390m"]["chunks"]], "--o", color=C_SO16, lw=1.8, ms=4.4,
             label="v2 3.90M Standalone 1.58-Bit NN (mean 1.9149)")
    ax2.plot(xs, [c["chunk_bpc"] for c in s1["looped_204m"]["chunks"]], ":s", color=C_GOLD, lw=1.8, ms=4.2,
             label="Looped 2× 477 KB Mixed Chunk BPC (mean 1.8264)")
    ax2.plot(xs, [c["chunk_bpc"] for c in s1["v2_390m"]["chunks"]], "-D", color=C_WIN, lw=2.4, ms=4.8,
             label="v2 3.90M 857 KB Mixed Chunk BPC (mean 1.7994)")

    ax2.annotate("1.5978 bpc\n(Chunk 3)", xy=(300, 1.5978), xytext=(105, 1.585),
                 fontsize=7.2, fontweight="bold", color="#046c4e",
                 bbox=dict(boxstyle="round,pad=0.20", fc="#ecfdf5", ec=C_WIN, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_WIN, lw=0.95))

    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{k}K" if k < 1000 else "1.0M" for k in xs], fontsize=7.4)
    ax2.set_ylim(1.54, 2.08)
    ax2.set_xlabel("100 KB Held-Out Wikipedia Chunk Boundary (SHA 9fb4d776b32de68d)")
    ax2.set_ylabel("Per-100 KB Chunk BPC (↓)")
    ax2.set_title("(b) Zero-Drift Rolling 100 KB Chunk Dynamics (1.0 MB)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.8)

    save_fig(fig, "fig4_stress_1mb_blind_sha256")


if __name__ == "__main__":
    print("Generating polished Preprint #5 publication figures...")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Done.")

#!/usr/bin/env python3
"""
Generate all 4 publication-grade vector PDF + high-DPI PNG figures for Preprint #4:
"Lossless Neural Compression at 1-Core L1-Cache Speed: Bare-Metal ARM64 NEON INT8
Cartan-SO(16) Models with Online Fast-Weight Readout and 64x Zero-Position Extrapolation"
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
    "font.size": 9.2,
    "axes.titlesize": 9.6,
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

C_L3 = "#d62728"
C_ROPE = "#9467bd"
C_SO8 = "#ff7f0e"
C_SO16 = "#0072b2"
C_WIN = "#009e73"
C_GRAY = "#6e7781"


def load_json(name: str):
    return json.loads((RES / name).read_text())


def save_fig(fig, stem: str):
    fig.savefig(OUT / f"{stem}.pdf", format="pdf")
    fig.savefig(OUT / f"{stem}.png", format="png", dpi=240)
    plt.close(fig)
    print(f"  Saved {stem}.pdf & {stem}.png")


def make_fig1():
    d30 = load_json("tricennial_unified_50m_data.json")
    fg = d30["module1_grand_unified_47m"]
    ref = d30["d26_reference_33m_a40"]
    pk = d30["module2_passkey_64x_gpu"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.1), gridspec_kw={"wspace": 0.30})

    lens = ["512", "1024", "2048", "4096", "8192", "16384", "32768"]
    xs = np.arange(len(lens))
    lbls = ["512\n(1×)", "1K\n(2×)", "2K\n(4×)", "4K\n(8×)", "8K\n(16×)", "16K\n(32×)", "32K\n(64×)"]

    ax1.axvspan(4.0, 6.25, color="#fef3c7", alpha=0.55, zorder=0)
    ax1.text(6.14, 101.0, "D#30 32×–64×\nFrontier", ha="right", va="top", fontsize=7.6,
             color="#92400e", fontweight="bold")

    y_l3 = [ref["tuned_llama3_50m"]["extrap_ppl"][L] for L in lens[:5]]
    y_r3 = [ref["hyb_3to1_rope_47m"]["extrap_ppl"][L] for L in lens[:5]]
    y_p16 = [ref["pure_so16_46m"]["extrap_ppl"][L] for L in lens[:5]]
    y_u = [fg["extrap_ppl"][L] for L in lens]

    ax1.plot(xs[:5], y_l3, "--o", color=C_L3, lw=2.0, ms=4.8, label="Tuned Llama-3-50M (100% KV, D#26)")
    ax1.plot(xs[:5], y_r3, ":s", color=C_ROPE, lw=1.8, ms=4.4, label="3:1 SO(16)+RoPE-47M (25% KV, D#26)")
    ax1.plot(xs[:5], y_p16, "-^", color=C_SO16, lw=1.9, ms=4.6, label="Pure SO(16)-46M (0% KV, D#26)")
    ax1.plot(xs, y_u, "-D", color=C_WIN, lw=2.6, ms=5.2, label="Grand Unified 3:1 SO(16)+NoPE-47M (D#30)")

    ax1.annotate("96.49 (1.82× worse)", xy=(4, 96.49), xytext=(0.45, 97.0),
                 fontsize=7.7, fontweight="bold", color=C_L3,
                 arrowprops=dict(arrowstyle="->", color=C_L3, lw=1.0))
    ax1.annotate("53.38 PPL @ 32K\n(1.36 GB VRAM)", xy=(6, 53.38), xytext=(4.30, 81.5),
                 fontsize=7.5, fontweight="bold", color="#046c4e",
                 arrowprops=dict(arrowstyle="->", color=C_WIN, lw=1.1))
    ax1.annotate("52.92", xy=(4, 52.92), xytext=(3.82, 46.8), fontsize=7.6, fontweight="bold", color=C_WIN)

    ax1.set_xticks(xs)
    ax1.set_xticklabels(lbls)
    ax1.set_ylim(44, 105)
    ax1.set_xlim(-0.25, 6.28)
    ax1.set_ylabel("Zero-Shot WikiText-103 Perplexity (↓)")
    ax1.set_xlabel("Context Length $T$ (Trained Strictly at $T_{\\mathrm{train}}=512$)")
    ax1.set_title("(a) 47M Grand Unified: 64× Extrapolation to 32K")
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.44), frameon=True, framealpha=0.94, fontsize=7.1)

    plens = ["256", "512", "1024", "2048", "4096", "8192", "16384"]
    px = np.arange(len(plens))
    plbls = ["256\n(1×)", "512\n(2×)", "1K\n(4×)", "2K\n(8×)", "4K\n(16×)", "8K\n(32×)", "16K\n(64×)"]

    p_l3 = [pk["Llama-3 (RoPE + SwiGLU, 100% KV)"]["exact_acc"][L] for L in plens]
    p_nope = [pk["3:1 Cartan-SO(16) + NoPE (25% KV)"]["exact_acc"][L] for L in plens]
    p_ss = [pk["3:1 Cartan-SO(16) + NoPE-SSMax (25%)"]["exact_acc"][L] for L in plens]

    ax2.plot(px, p_l3, "--o", color=C_L3, lw=2.1, ms=4.8, label="Llama-3 (RoPE + SwiGLU, 100% KV)")
    ax2.plot(px, p_ss, "-.^", color=C_SO16, lw=1.9, ms=4.6, label="3:1 Cartan-SO(16) + NoPE-SSMax (25% KV)")
    ax2.plot(px, p_nope, "-D", color=C_WIN, lw=2.6, ms=5.2, label="3:1 Cartan-SO(16) + NoPE (25% KV)")

    ax2.annotate("100.0% Exact (192/192)\nZero Positional Encodings!", xy=(6, 100.0), xytext=(2.6, 80.0),
                 fontsize=7.6, fontweight="bold", color="#046c4e",
                 arrowprops=dict(arrowstyle="->", color=C_WIN, lw=1.1))
    ax2.annotate("97.9%", xy=(6, 97.92), xytext=(5.48, 88.5), fontsize=7.5, fontweight="bold", color=C_SO16)
    ax2.annotate("0.0% (Collapsed)", xy=(6, 0.0), xytext=(3.6, 13.0),
                 fontsize=7.6, fontweight="bold", color=C_L3,
                 arrowprops=dict(arrowstyle="->", color=C_L3, lw=1.0))

    ax2.set_xticks(px)
    ax2.set_xticklabels(plbls)
    ax2.set_ylim(-6, 112)
    ax2.set_xlim(-0.25, 6.28)
    ax2.set_ylabel("Zero-Shot Exact 4-Digit Passkey Recall (%)")
    ax2.set_xlabel("Haystack Length $T$ (Trained Strictly at $T \\leq 256$)")
    ax2.set_title("(b) 64× (16,384-Token) GPU Passkey Retrieval (A40)")
    ax2.legend(loc="center left", bbox_to_anchor=(0.01, 0.42), frameon=True, framealpha=0.94, fontsize=7.2)

    save_fig(fig, "fig1_grand_unified_64x")


def make_fig2():
    d30 = load_json("tricennial_unified_50m_data.json")
    neon = d30["module3_neon_int8_cpu"]
    m256 = neon["models"]["Pure SO(16) (d=256, 6L, D#27 Benchmark)"]
    m160 = neon["models"]["Pure SO(16) (d=160, 4L, Hutter 770K)"]
    tr = neon["trained_enwik8_so16_parity"]
    d33 = load_json("enwik8_100mb_so16_data.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.1), gridspec_kw={"wspace": 0.30})

    labels_a = ["L3 8K\nPT 1c", "SO16 6L\nPT FP32", "SO16 6L\nC++ FP", "SO16 6L\nNEON I8", "SO16 4L\n+Soft", "SO16 4L\nNEON I8"]
    vals_a = [
        neon["llama3_8k_1core_ref_tok_s"],
        m256["pytorch_fp32_tok_s"],
        m256["cpp_fp32_tok_s"],
        m256["cpp_int8_tok_s"],
        tr["cpp_int8_stream_tok_s"],
        m160["cpp_int8_tok_s"],
    ]
    cols_a = [C_L3, C_GRAY, C_ROPE, C_SO16, C_SO8, C_WIN]
    xa = np.arange(len(labels_a))
    bars = ax1.bar(xa, vals_a, width=0.56, color=cols_a, edgecolor="#1f2937", lw=0.7)
    ax1.set_yscale("log")
    ax1.set_ylim(180, 240000)
    for b, v in zip(bars, vals_a):
        txt = f"{v/1000:.1f}k" if v >= 1000 else f"{v:.0f}"
        ax1.text(b.get_x() + b.get_width()/2, v * 1.18, txt, ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold")
    ax1.annotate("66.1× vs Llama-3 8K\n(18.1× vs PyTorch)", xy=(3, m256["cpp_int8_tok_s"]),
                 xytext=(0.55, 52000), fontsize=7.6, fontweight="bold", color=C_SO16,
                 arrowprops=dict(arrowstyle="->", color=C_SO16, lw=1.0))
    ax1.set_xticks(xa)
    ax1.set_xticklabels(labels_a, fontsize=7.8)
    ax1.set_ylabel("Strict 1-Core CPU Throughput (tok/s, log)")
    ax1.set_title("(a) Bare-Metal ARM64 NEON SDOT Speed (Apple M4)")

    labels_b = ["L3 8K\nPT 1c", "D#27\nPT 6L", "D#33\n3.9M+FW", "D#32\n1.85M", "D#31\n1.01M", "D#30\n6L I8", "D#30\n4L+Soft"]
    vals_b = [
        185.5, 50.6,
        d33["module2_200kb_warm10m"]["fx2_cmix_SO16_online_fw"]["enwik9_hrs_1core"],
        5.92, 3.17,
        m256["cpp_int8_enwik9_hrs"],
        tr["cpp_int8_enwik9_hrs_with_softmax"],
    ]
    cols_b = [C_L3, C_GRAY, C_WIN, C_SO16, "#2ca02c", C_ROPE, C_SO8]
    xb = np.arange(len(labels_b))
    bars2 = ax2.bar(xb, vals_b, width=0.56, color=cols_b, edgecolor="#1f2937", lw=0.7)
    ax2.axhline(50.0, color="#b45309", ls="--", lw=1.5, zorder=4)
    ax2.text(6.35, 54.0, "Hutter Prize 50h 1-Core Limit", ha="right", va="bottom",
             fontsize=7.7, fontweight="bold", color="#b45309")
    for b, v in zip(bars2, vals_b):
        txt = f"{v:.1f}h" if v >= 10 else f"{v:.2f}h"
        ax2.text(b.get_x() + b.get_width()/2, v + 3.5, txt, ha="center", va="bottom",
                 fontsize=7.5, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=7.6)
    ax2.set_ylim(0, 212)
    ax2.set_ylabel("Projected 1 GB enwik9 Time (Hours, 1 Core)")
    ax2.set_title("(b) End-to-End 1-Core Decode vs. 50h Limit")

    save_fig(fig, "fig2_neon_sdot_1core_speed")


def make_fig3():
    d33 = load_json("enwik8_100mb_so16_data.json")
    b = d33["baselines_200kb"]
    c = d33["module1_200kb_cold"]
    w = d33["module2_200kb_warm10m"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.1), gridspec_kw={"wspace": 0.30})

    labels = ["gzip\n-9", "lzma\n-9", "bzip2\n-9", "cmix-v3\n20-bit", "cmix-T\nLlama-3", "SO(16)\nStatic", "SO(16)\n+ΔW_fw"]
    vals = [
        b["gzip9_bpc"], b["lzma9_bpc"], b["bzip2_9_bpc"],
        w["fx2_cmix_0"]["bpc"], w["fx2_cmix_T"]["bpc"],
        w["fx2_cmix_SO16_static"]["bpc"], w["fx2_cmix_SO16_online_fw"]["bpc"],
    ]
    cols = [C_GRAY, "#8c96a0", C_ROPE, C_SO8, C_L3, C_SO16, C_WIN]
    xs = np.arange(len(labels))
    bars = ax1.bar(xs, vals, width=0.56, color=cols, edgecolor="#1f2937", lw=0.7)
    ax1.axhline(2.00, color="#b45309", ls="--", lw=1.5, zorder=4)
    ax1.text(6.42, 2.025, "2.00 bpc (SHATTERED!)", ha="right", va="bottom",
             fontsize=7.6, fontweight="bold", color="#b45309")
    for bar, v in zip(bars, vals):
        ax1.text(bar.get_x() + bar.get_width()/2, v + 0.025, f"{v:.3f}", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylim(1.55, 3.05)
    ax1.set_ylabel("Lossless Compression (bpc, ↓ Better)")
    ax1.set_title("(a) Official 100 MB enwik8 Test (200 KB, Warm)")

    groups = ["Standalone\nNeural", "Cold Test\n+ cmix-v3", "10 MB Warm\n+ cmix-v3"]
    l3_v = [c["fx2_cmix_T"]["standalone_nn_bpc"], c["fx2_cmix_T"]["bpc"], w["fx2_cmix_T"]["bpc"]]
    so_v = [c["fx2_cmix_SO16_online_fw"]["standalone_nn_bpc"], c["fx2_cmix_SO16_online_fw"]["bpc"], w["fx2_cmix_SO16_online_fw"]["bpc"]]
    xg = np.arange(len(groups))
    bw = 0.34
    ax2.bar(xg - bw/2, l3_v, width=bw, color=C_L3, edgecolor="#1f2937", lw=0.7, label="Llama-3 (4.79M, 4,384 KB INT8, 100% KV)")
    ax2.bar(xg + bw/2, so_v, width=bw, color=C_WIN, edgecolor="#1f2937", lw=0.7, label="Pure SO(16) +ΔW_fw (3.90M, 3,593 KB, 0% KV)")
    ax2.axhline(2.00, color="#b45309", ls="--", lw=1.4, zorder=4)
    ax2.text(2.42, 2.008, "2.00 bpc", ha="right", va="bottom", fontsize=7.6, fontweight="bold", color="#b45309")
    for i in range(len(groups)):
        ax2.text(xg[i] - bw/2, l3_v[i] + 0.008, f"{l3_v[i]:.4f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax2.text(xg[i] + bw/2, so_v[i] + 0.008, f"{so_v[i]:.4f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax2.text(xg[i], 2.092, f"Δ={so_v[i]-l3_v[i]:.4f}", ha="center", va="bottom", fontsize=7.8,
                 fontweight="bold", color="#046c4e")
    ax2.set_xticks(xg)
    ax2.set_xticklabels(groups, fontsize=8.2)
    ax2.set_ylim(1.70, 2.14)
    ax2.set_ylabel("Lossless Compression (bpc, ↓ Better)")
    ax2.set_title("(b) SO(16) Beats Llama-3 Across All 3 Regimes")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.2)

    save_fig(fig, "fig3_enwik8_100mb_sub2bpc")


def make_fig4():
    d32 = load_json("fx2_cmix_so16_v2_data.json")
    d33 = load_json("enwik8_100mb_so16_data.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.1), gridspec_kw={"wspace": 0.30})

    g_lbls = ["D#32 50KB\n(1.85M)", "D#32 100KB\n(1.85M)", "D#33 Cold\n(3.90M)", "D#33 Warm\n(3.90M)"]
    st_v = [
        d32["module1_50kb_cold"]["fx2_cmix_SO16_static"]["standalone_nn_bpc"],
        d32["module2_100kb_cold"]["fx2_cmix_SO16_static"]["standalone_nn_bpc"],
        d33["module1_200kb_cold"]["fx2_cmix_SO16_static"]["standalone_nn_bpc"],
        d33["module2_200kb_warm10m"]["fx2_cmix_SO16_static"]["standalone_nn_bpc"],
    ]
    fw_v = [
        d32["module1_50kb_cold"]["fx2_cmix_SO16_online_fw"]["standalone_nn_bpc"],
        d32["module2_100kb_cold"]["fx2_cmix_SO16_online_fw"]["standalone_nn_bpc"],
        d33["module1_200kb_cold"]["fx2_cmix_SO16_online_fw"]["standalone_nn_bpc"],
        d33["module2_200kb_warm10m"]["fx2_cmix_SO16_online_fw"]["standalone_nn_bpc"],
    ]
    xg = np.arange(len(g_lbls))
    bw = 0.34
    ax1.bar(xg - bw/2, st_v, width=bw, color=C_SO16, edgecolor="#1f2937", lw=0.7, label="Static INT8 NEON Readout")
    ax1.bar(xg + bw/2, fw_v, width=bw, color=C_WIN, edgecolor="#1f2937", lw=0.7, label="+ Bare-Metal C++ Online ΔW_head (0 Extra Bytes)")
    for i in range(len(g_lbls)):
        ax1.text(xg[i] - bw/2, st_v[i] + 0.014, f"{st_v[i]:.3f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
        ax1.text(xg[i] + bw/2, fw_v[i] + 0.014, f"{fw_v[i]:.3f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
        ax1.text(xg[i], max(st_v[i], fw_v[i]) + 0.068, f"−{st_v[i]-fw_v[i]:.3f}", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color="#b45309")
    ax1.set_xticks(xg)
    ax1.set_xticklabels(g_lbls, fontsize=7.8)
    ax1.set_ylim(1.75, 2.74)
    ax1.set_ylabel("Standalone Neural Compression (bpc, ↓)")
    ax1.set_title("(a) C++17 NEON Online Fast-Weight Gain (0 Bytes)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.2)

    stages = ["gzip\n-9", "bzip2\n-9", "D#27\nSO16", "D#31\nv1", "D#32\nv2", "D#33\nCold", "D#33\nWarm"]
    yv = [3.2234, 2.9283, 2.5838, 2.2003, 2.1721, 1.8392, 1.8215]
    xp = np.arange(len(stages))
    ax2.plot(xp, yv, "-o", color=C_WIN, lw=2.4, ms=6.0, mfc="#ffffff", mew=2.0)
    ax2.axhline(2.00, color="#b45309", ls="--", lw=1.4)
    ax2.text(0.08, 2.025, "2.00 bpc Barrier", fontsize=7.7, fontweight="bold", color="#b45309")
    for i, v in enumerate(yv):
        ax2.text(xp[i], v + 0.068, f"{v:.3f}", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold", color="#111827")
    ax2.annotate("−0.351 bpc leap\n(1.9 MB → 100 MB)", xy=(5.0, 1.82), xytext=(1.55, 1.66),
                 fontsize=7.6, fontweight="bold", color="#046c4e",
                 arrowprops=dict(arrowstyle="->", color=C_WIN, lw=1.1))
    ax2.set_xticks(xp)
    ax2.set_xticklabels(stages, fontsize=7.8)
    ax2.set_ylim(1.55, 3.45)
    ax2.set_ylabel("Verified Lossless Compression (bpc, ↓)")
    ax2.set_title("(b) End-to-End Hutter Compression Evolution")

    save_fig(fig, "fig4_online_fw_and_scaling")


if __name__ == "__main__":
    print("Regenerating polished vector figures for Preprint #4...")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Done!")

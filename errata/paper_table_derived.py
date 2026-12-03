"""
Explicit table-to-data mappings for check_paper_tables.py, written by hand.

Each entry is (paper, table number, regex that picks exactly one row of that
table, {index of the decimal number in the row: value}). A value is either read
straight from a saved file in research/ or computed by the formula shown. Table
numbers count the \\midrule...\\bottomrule blocks of a main.tex from 1. A comma
group such as 5{,}118.3 counts as one number.
"""
import json
import math
from functools import lru_cache
from pathlib import Path

RESEARCH = Path(__file__).resolve().parents[1] / "research"


@lru_cache(maxsize=None)
def _load(name):
    return json.loads((RESEARCH / f"{name}_data.json").read_text())


def g(name, path):
    node = _load(name)
    for step in path.split("|"):
        node = node[int(step)] if isinstance(node, list) else node[step]
    return node


# Automatic matches found wrong on review (2026-12-03): the saved value only
# coincided with the printed one. (paper, regex for the row, printed number).
REJECTED = [
    # d_FR of the SO(4) row was matched to a bpb of another study
    ("cartan_so4_circumpunct", r"SO\(4\).*AdamW.*2\.893", "2.893"),
    # "total overhead" matched to the raw 2-bit block size of the same model
    ("bitnet_odot_tl1_circumpunct", r"Fast BitNet", "438.8"),
    # the zero-retrain row's projection matched to the v2 model's 1 MB projection
    ("bitnet_odot_tl1_circumpunct", r"Dual-FW\+V2 \(0-ret", "225.8"),
]


def specs():
    out = []

    def add(paper, table, row, cols):
        out.append((paper, table, row, cols))

    # BitNet preprint: Delta = bpc(1,024) - bpc(128)
    P = "bitnet_odot_tl1_circumpunct"
    for row, arm in [
        (r"\{FP32 Llama-3\}", "FP32 Llama-3 (100% KV)"),
        (r"\{BitNet b1.58 Llama-3\}", "BitNet b1.58 Llama-3 (100% KV)"),
        (r"\{FP32 Pure", "FP32 Pure SO(16) (0% KV)"),
        (r"BitNet-\$\\odot\$ Pure", "BitNet-⊙ Pure SO(16) (5 Zeros!)"),
        (r"BitNet-\$\\odot\$ 3:1", "BitNet-⊙ 3:1 SO(16)+NoPE (25% KV)"),
    ]:
        b = f"module1_enwik8_8x|{arm}|extrap_bpc|"
        add(P, 1, row, {2: g("bitnet_odot", b + "1024"),
                        3: g("bitnet_odot", b + "1024") - g("bitnet_odot", b + "128")})

    # BitNet preprint, ablation and configurations: warm bpc, NN-alone bpc, hours, 1 GB MB
    def abl(key, field):
        return g("fx2_cmix_bitnet_v2", f"module1_zero_retrain_ablation|{key}|{field}")

    for row, key in [(r"Dual-FW\+V3 \(0-ret", "d35_390m_dual_v3_warm"),
                     (r"Dual-FW\+V2 \(0-ret", "d35_390m_dual_v2_warm")]:
        # column 0 of these rows is the "3.90" of the model name
        add(P, 3, row, {2: abl(key, "bpc")})
    add(P, 3, r"Single-FW\+V3 \(0-ret", {2: abl("d35_390m_single_v3_warm", "bpc"),
                                         3: abl("d35_390m_single_v3_warm", "standalone_nn_bpc"),
                                         4: abl("d35_390m_single_v3_warm", "enwik9_hrs_1core")})
    # those three rows' 1 GB projection = bpc x 1.25e8 bytes + the 857.4 KB overhead
    over_mb = g("fx2_cmix_bitnet_v2", "headline|v2_390m_overhead_kb") * 1024 / 1e6
    for row, key in [(r"Dual-FW\+V3 \(0-ret", "d35_390m_dual_v3_warm"),
                     (r"Dual-FW\+V2 \(0-ret", "d35_390m_dual_v2_warm"),
                     (r"Single-FW\+V3 \(0-ret", "d35_390m_single_v3_warm")]:
        add(P, 3, row, {-1: abl(key, "bpc") * 125 + over_mb})
    fast = g("fx2_cmix_bitnet_v2", "headline|fast_185m_1mb_bpc")
    add(P, 3, r"Fast BitNet", {2: abl("d35_185m_dual_v3_warm", "bpc"), 4: fast,
                               6: abl("d35_185m_dual_v3_warm", "enwik9_hrs_1core"),
                               7: g("fx2_cmix_bitnet_v2", "headline|fast_185m_1mb_hrs")})

    # SO(4) preprint: change = T1024 - T128, PPL ratio = 2^(Llama - arm) at T=1,024
    P = "cartan_so4_circumpunct"
    base = "enwik8_converged|%s|summary|mean_extrap|%s"
    llama = g("llama3_vs_cartan_so4", base % ("llama3_rope", "1024"))
    for row, arm in [(r"Pure Cartan-\$\\SO\(4\)\$", "pure_so4"), (r"3:1 \$\\SO\(4\)\$", "hyb_3to1_so4"),
                     (r"3:1 Diag", "hyb_3to1_diag"), (r"Pure-\$\\odot\$\} \(0 act", "rope_odot"),
                     (r"4L \\texttt\{RoPE \+ SwiGLU", "llama3_rope")]:
        v = {t: g("llama3_vs_cartan_so4", base % (arm, t)) for t in ("128", "1024")}
        add(P, 3, row, {-2: v["1024"] - v["128"], -1: 2 ** (llama - v["1024"])})

    # SO(16) vs attention at 32.8M tokens: PPL by length and ratio at 8K
    key = "module2_deep_33m_16x|"
    l3 = "Tuned Llama-3-50M (Llama-3 Muon (0.01 / 1.5e-3))"
    for row, arm, skip in [(r"Best-of-4", l3, 0), (r"Pure Cartan", "Pure Cartan-SO(16)-46M + Muon (0% KV)", 0),
                           (r"3:1 Cartan", "3:1 Cartan-SO(16)-47M + Muon (25% KV)", 0)]:
        ppl = {t: g("reviewer2_stress", key + f"{arm}|extrap_ppl|{t}")
               for t in ("512", "1024", "2048", "4096", "8192")}
        cols = {-7: g("reviewer2_stress", key + f"{arm}|curve|2|val_ppl"),
                -6: ppl["512"], -5: ppl["1024"], -4: ppl["2048"], -3: ppl["4096"], -2: ppl["8192"],
                -1: g("reviewer2_stress", key + f"{l3}|extrap_ppl|8192") / ppl["8192"]}
        add(P, 7, row, cols)

    # Passkey / enwik8 table of #28
    for row, arm in [(r"3:1 SO\(16\) \+ NoPE\}", "3:1 SO(16) + NoPE (25% KV)"),
                     (r"NoPE-SSMax", "3:1 SO(16) + NoPE-SSMax (25% KV)"),
                     (r"Llama-3 \(NoPE", "Llama-3 (NoPE, 100% KV)"),
                     (r"3:1 SO\(16\) \+ RoPE", "3:1 SO(16) + RoPE (25% KV)"),
                     (r"Llama-3 \(RoPE", "Llama-3 (RoPE, 100% KV)")]:
        m = f"module1_passkey_16x_32x|{arm}|"
        b = f"module2_enwik8_8x_ood|{arm}|mean_extrap_bpb|"
        add(P, 8, row, {0: g("nope_so16_passkey", m + "tok_acc|4096"),
                        1: g("nope_so16_passkey", m + "exact_acc|4096"),
                        2: g("nope_so16_passkey", m + "tok_acc|8192"),
                        3: g("nope_so16_passkey", m + "exact_acc|8192"),
                        4: g("nope_so16_passkey", m + "needle_attn_mass_pct|4096"),
                        5: g("nope_so16_passkey", b + "128"),
                        6: g("nope_so16_passkey", b + "1024")})

    # NEON engine speeds and speed-ups (tok/s ratios)
    P = "hutter_neon_so16_circumpunct"
    neon = "module3_neon_int8_cpu|models|%s|%s"
    ref = g("tricennial_unified_50m", "module3_neon_int8_cpu|llama3_8k_1core_ref_tok_s")
    for row, arm in [(r"Pure SO\(8\)\} \(\$d=256", "Pure SO(8)  (d=256, 6L, D#27 Benchmark)"),
                     (r"Pure SO\(16\)\} \(\$d=256", "Pure SO(16) (d=256, 6L, D#27 Benchmark)"),
                     (r"Pure SO\(8\)\} \(\$d=160", "Pure SO(8)  (d=160, 4L, Hutter 770K)"),
                     (r"Pure SO\(16\)\} \(\$d=160", "Pure SO(16) (d=160, 4L, Hutter 770K)")]:
        v = {f: g("tricennial_unified_50m", neon % (arm, f)) for f in
             ("pytorch_fp32_tok_s", "cpp_fp32_tok_s")}
        i8 = g("tricennial_unified_50m", neon % (arm, "cpp_int8_tok_s"))
        # columns 0-1 are the model's width/parameter figures, then state KB
        add(P, 2, row, {"-6": v["pytorch_fp32_tok_s"], "-5": v["cpp_fp32_tok_s"], "-4": i8,
                        "-2": i8 / v["pytorch_fp32_tok_s"], "-1": i8 / ref})

    # Ricci preprint: mean and spread of test accuracy and T95, speed-up = baseline T95 / arm T95
    P = "ricci_schatten_grokking"
    for table_row, grp, arm, base_arm in [
        (r"AdamW Baseline.*wd=0\.5", "Z_31", "adamw_base", "adamw_base"),
        (r"AdamW \+ Pro-Ricci.*\+0\.5\$", "Z_31", "adamw_pro", "adamw_base"),
        (r"Sphere Baseline.*R=16", "Z_31", "sphere_base", "sphere_base"),
        (r"Sphere \+ Pro-Ricci\}? *& \$R=16", "Z_31", "sphere_pro", "sphere_base"),
        (r"AdamW Baseline.*wd=1\.4", "S_4", "adamw_base", "adamw_base"),
        (r"AdamW \+ Pro-Ricci.*\+0\.8\$", "S_4", "adamw_pro", "adamw_base"),
        (r"Sphere Baseline.*R=15", "S_4", "sphere_base", "sphere_base"),
        (r"Sphere \+ Pro-Ricci\}? *& \$R=15", "S_4", "sphere_pro", "sphere_base"),
    ]:
        s = lambda a, f: g("causal_grokking_geometry", f"{grp}|arms|{a}|summary|{f}")
        cols = {"-5": s(arm, "mean_t95"), "-4": s(arm, "std_t95"),
                "-3": 100 * s(arm, "mean_te"), "-2": 100 * s(arm, "std_te"),
                "-1": s(base_arm, "mean_t95") / s(arm, "mean_t95")}
        add(P, 1, table_row, cols)
    return out

"""
Explicit table-to-data mappings for check_paper_tables.py, written by hand.

Each entry is (paper, table number, regex that picks exactly one row of that
table, {index of the decimal number in the row: value}). A value is either read
straight from a saved file in research/ or computed by the formula shown. Table
numbers count the \\midrule...\\bottomrule blocks of a main.tex from 1. A comma
group such as 5{,}118.3 counts as one number. A row regex may be (regex, k, n):
exactly n rows must match and the k-th (from 0) is meant.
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

    # ---- added 2026-12-03: arm rows of further tables ----
    def pm(s, mean="mean_te", std="std_te"):
        return 100 * s[mean], 100 * s[std]

    # Ricci preprint, rows without a T95 (Z_31 block first, then S_4)
    P = "ricci_schatten_grokking"
    for k, grp in enumerate(("Z_31", "S_4")):
        for row, arm in [(r"Control \(\$wd=0", "control"), (r"Pure Ricci \(\$wd=0", "pure_ricci"),
                         (r"AdamW \+ Anti-Ricci", "adamw_anti"), (r"Sphere \+ Anti-Ricci", "sphere_anti")]:
            te, sd = pm(g("causal_grokking_geometry", f"{grp}|arms|{arm}|summary"))
            add(P, 1, (row, k, 2), {-2: te, -1: sd} if arm.endswith("anti") else {0: te, 1: sd})

    # Order-32 ladder (#05): T95 mean and spread, best-so-far and final test accuracy
    for row, key in [(r"^\s*\$\\Z_\{32\}", "Z32"), (r"^\s*\$D_\{16\}", "D16"), (r"^\s*\$Q_\{32\}", "Q32"),
                     (r"M_\{32\}\$\}", "M32"), (r"^\s*\$O_\{32\}", "O32"), (r"^\s*\$S_\{32\}", "S32"),
                     (r"^\s*\$L_\{32\}", "L32")]:
        s = g("beyond_groups_grokking", f"ladder|{key}|summary")
        te, sd = pm(s)
        cols = {-2: te, -1: sd}
        if s.get("n_grokked"):
            cols.update({-5: s["mean_t95"], -4: s["std_t95"]})
        add(P, 2, row, cols)

    # Readout depth (#06): mean, spread and effective rank
    for row, key in [(r"Quadratic MLP", "quad"), (r"Deep-2 ReLU", "deep2_relu"), (r"Bilinear \$d=1\$", "bilin_d1"),
                     (r"Bilinear \$d=2\$\}", "bilin_d2"), (r"Bilinear \$d=3\$", "bilin_d3"),
                     (r"Bilinear \+ ReLU", "bilin_relu")]:
        s = g("schatten_octonion_grokking", f"octonion_shootout|{key}|summary")
        te, sd = pm(s)
        runs = _load("schatten_octonion_grokking")["octonion_shootout"][key]["runs"]
        # "Peak" = highest test accuracy of any seed at any evaluation (E829)
        add(P, 3, row, {-4: te, -3: sd, -2: 100 * max(r["best_te"] for r in runs), -1: s["mean_eff_rank"]})

    latin = _load("schatten_octonion_grokking")["latin_control"]
    add(P, 3, r"Latin \$L_\{32\}\$ Control", {-4: 100 * latin["mean_te"], -3: 100 * latin["std_te"],
                                              -2: 100 * max(r["best_te"] for r in latin["runs"]),
                                              -1: latin["mean_eff_rank"]})

    # Loop-family transformers (#07, right-hand table)
    for row, key in [(r"^\s*\$\\Z_\{32\}", "Z32"), (r"^\s*\$O_\{32\}", "O32"), (r"^\s*\$S_\{32\}", "S32"),
                     (r"^\s*\$M_\{32\}", "M32"), (r"^\s*\$L_\{32\}", "L32")]:
        s = g("grand_unification_grokking", f"transformer_order32|{key}|summary")
        add(P, 5, row, {-3: 100 * s["mean_quot"], -2: 100 * s["mean_te"], -1: 100 * s["mean_best_te"]})

    # Testtime preprint: pointer chasing and A5 depth (accuracy at D = 4, 16, 64, 256)
    P = "testtime_depth_circumpunct"
    for row, mod, arm in [
        (r"Looped Exact Isometric", "module1_pointer_chasing", "Looped Exact Isometric ⊙ (|λ|=1)"),
        (r"Looped Polar-Approx", "module1_pointer_chasing", "Looped Polar-Approx (NS-5)"),
        (r"Looped Transformer \(", "module1_pointer_chasing", "Looped Transformer (Attn+SwiGLU)"),
        (r"Looped Unconstrained \$\\GL\(d\)", "module1_pointer_chasing", "Looped Unconstrained GL(d)"),
        (r"Looped Cartan-\$\\SO\(4\)", "module2_a5_depth", "Looped Cartan-SO(4) (|λ|=1)"),
        (r"Looped Unconstrained \$\\GL\(4\)", "module2_a5_depth", "Looped Unconstrained GL(4)"),
        (r"Looped Residual MLP", "module2_a5_depth", "Looped Residual MLP"),
    ]:
        node = _load("testtime_depth_extrap")[mod][arm]  # arm names contain "|"
        acc = node["mean_accs"]
        cols = {i: acc[d] for i, d in enumerate(("4", "16", "64", "256"))}
        if "SO(4)" in arm and mod == "module2_a5_depth":
            cols[4] = node["best_seed_accs"]["256"]
        add(P, 1, row, cols)

    # Testtime preprint, enwik8 2-D grid: (T, D) corners
    for row, arm in [(r"Looped Llama-3 \(Naive\)", "Looped Llama-3 (Naive)"),
                     (r"Looped Llama-3 \+ Geodesic", "Looped Llama-3 + Geodesic-⊙"),
                     (r"Looped Cartan-\$\\SO\(4\)\$ \(Naive\)", "Looped Cartan-SO(4) (Naive)"),
                     (r"Looped Triple", "Looped Triple-⊙ (SO4+Geo+Muon)")]:
        c = g("testtime_depth_extrap", f"module3_enwik8_2d_grid|{arm}|corners")
        add(P, 2, row, {0: c["in_dist_T128_D4"], 1: c["depth_4x_T128_D16"], 2: c["space_8x_T1024_D4"],
                        3: c["joint_32x_T1024_D16"]})

    # Cartan preprint: #18 saved runs (bpb mean and spread)
    P = "cartan_so4_circumpunct"
    for row, arm in [(r"^\s*Pure \$\\SO\(4\)\$", "pure_so4"), (r"Pure Diag-SSM", "pure_diag"),
                     (r"Hybrid \$\\SO\(4\)\$\+Attn", "hyb_so4"), (r"Hybrid Diag-SSM", "hyb_diag"),
                     (r"^\s*Attention +&", "pure_attn")]:
        s = g("cartan_so4_hybrid", f"enwik8_4L|{arm}|summary")
        mq = g("cartan_so4_hybrid", f"mqar_2L|{arm}|summary")
        st = g("cartan_so4_hybrid", f"s4_state_2L|{arm}|summary")
        nums = {0: s["mean_bpb"], 1: s["std_bpb"]}
        if arm != "pure_diag" and arm != "pure_so4":
            nums.update({2: mq["mean_acc"], 3: mq["std_acc"], -2: st["pos_accs"][5], -1: st["pos_accs"][3]})
        add(P, 2, row, nums)

    # Cartan preprint: #19 longer windows
    for row, arm in [(r"Pure Cartan-\$\\SO\(4\)", "pure_so4"), (r"3:1 \$\\SO\(4\)", "hyb_3to1_so4"),
                     (r"3:1 Diag", "hyb_3to1_diag"), (r"RoPE \+ \\texttt\{Pure", "rope_odot"),
                     (r"4L \\texttt\{RoPE \+ SwiGLU", "llama3_rope")]:
        s = g("llama3_vs_cartan_so4", f"enwik8_converged|{arm}|summary")
        e = s["mean_extrap"]
        cols = {0: e["128"], -5: e["256"], -4: e["512"], -3: e["1024"]}
        if arm != "rope_odot":  # that row has no spread
            cols[1] = s["std_128"]
        add(P, 3, row, cols)

    # Cartan preprint: #20 BPE-1024 runs
    for row, arm in [(r"3:1 \$\\SO\(4\)", "hyb_so4_bpe"), (r"^\s*Pure \$\\SO\(4\)", "pure_so4_bpe"),
                     (r"3:1 Diag", "hyb_diag_bpe"), (r"Attention \(", "llama3_bpe")]:
        s = g("bpe_so4_mechanistic", f"bpe_results|{arm}|summary")
        cols = {-10: s["mean_bpb"]["128"], -9: s["std_128_bpb"], -8: s["mean_bpb"]["512"],
                -7: s["mean_bpb"]["1024"], -6: abs(s["drift_8x_bpb"])}
        cols.update({-5 + i: r for i, r in enumerate(s["r_layers"])})
        add(P, 4, row, cols)

    # BitNet preprint: warm 200 KB, other columns of Table 3 from the #36 / #35 / #33 files
    P = "bitnet_odot_tl1_circumpunct"
    for row, key in [(r"D\\#35 \$3\.90\\text\{M\}\$ \+ Single-FW", "d35_390m_single_v3_warm"),
                     (r"D\\#35 \$3\.90\\text\{M\}\$ \+ Dual-FW\+V2", "d35_390m_dual_v2_warm")]:
        add(P, 3, row, {2: abl(key, "bpc")})

    # Hutter preprint: NEON engine table, hours column and the trained model
    P = "hutter_neon_so16_circumpunct"
    t = "module3_neon_int8_cpu|trained_enwik8_so16_parity|"
    add(P, 2, r"Trained \\texttt\{enwik8\}", {-3: g("tricennial_unified_50m", t + "cpp_int8_enwik9_hrs_with_softmax"),
                                              -4: g("tricennial_unified_50m", t + "cpp_int8_stream_tok_s")})

    # Cartan preprint: speed-limit table (#21)
    P = "cartan_so4_circumpunct"
    for row, arm in [(r"^\s*Attention \+ AdamW", "Llama-3 + AdamW"), (r"^\s*Attention \+ Muon", "Llama-3 + Muon"),
                     (r"^\s*\$\\SO\(4\)\$ \+ AdamW", "Cartan-SO(4) + AdamW"),
                     (r"^\s*\$\\SO\(4\)\$ \+ Muon", "Triple-Odot (Cartan-SO(4) + Muon)")]:
        s = _load("thermo_muon_speedlimit")["module3_enwik8_thermo"][arm]
        cols = dict(enumerate([
            s["mean_extrap_bpb"]["128"], s["std_128"], s["mean_extrap_bpb"]["1024"], abs(s["delta_8x"]),
            s["mean_d_fr"], s["mean_L_fr"], s["mean_eta_fr_pct"], s["mean_layer2_rank"], s["mean_wall_s"]]))
        # Not mapped: the saved mean is a 4-decimal rounding that ends in 5 at the printed place, so
        # either neighbour can be the correct print (2.893 from 2.8935; 36.5 from 36.55).
        if arm == "Cartan-SO(4) + AdamW":
            del cols[4]
        if arm == "Llama-3 + Muon":
            del cols[8]
        add(P, 5, row, cols)

    # Cartan preprint: capacity table (#24, #25): recall at M = 4, 8, 12, overwrite, BOS S4, enwik8 at 1,024
    h = _load("holographic_sok_capacity")
    for row, arm in [(r"Cartan-\$\\SO\(2\)\$", "Cartan-SO(2) (16×2)"), (r"Cartan-\$\\SO\(4\)\$", "Cartan-SO(4) (8×4)"),
                     (r"Cartan-\$\\SO\(8\)\$", "Cartan-SO(8) (4×8)"), (r"Cartan-\$\\SO\(16\)\$", "Cartan-SO(16) (2×16)"),
                     (r"^\s*Diag-SSM \(\$4", "Diag-SSM (4×8)"), (r"^\s*DeltaNet \(\$4", "DeltaNet (4×8)")]:
        by = h["module1_capacity_phase"][arm]["by_M"]
        acc = [by[m]["mean_acc"] for m in ("4", "8", "12")]
        # numbers 0-1 of some rows belong to the model name, so count from the recall columns
        extra = []
        if arm.startswith(("Diag", "DeltaNet")):
            t = h["module2_three_pillars"][arm]
            extra = [t["overwrite_mqar"]["mean_acc"], t["s4_tracking"]["t6_acc"]]
        else:
            iso = h["module3_enwik8_iso_k"]["Pure " + arm]["mean_extrap_bpb"]["1024"]
            k = arm.split()[0].split("-")[1]
            bos = _load("triton_so16_jubilee")["module3_bos_s4"].get(k)
            if k in ("SO(8)", "SO(16)"):
                extra = [h["module2_three_pillars"]["Pure " + arm.split()[0]]["overwrite_mqar"]["mean_acc"]]
            if bos:
                extra += [bos["mean_t6"]] + ([bos["best_t6"]] if k == "SO(16)" else [])  # "100\\% best" has no decimal
            extra += [iso]
        vals = acc + extra
        add(P, 6, row, {i - len(vals): v for i, v in enumerate(vals)})

    # Testtime preprint: looped 32M-parameter runs (#29), perplexity at (T, D) and the D = 16 step delta
    P = "testtime_depth_circumpunct"
    for row, arm in [(r"Looped Pure \$\\SO\(16\)", "Looped Pure SO(16) (0% KV + Geodesic ⊙)"),
                     (r"Looped 1:1", "Looped 1:1 SO(16)+NoPE (50% + Geo ⊙)"),
                     (r"\{RoPE\} \+ Geodesic", "Looped Llama-3 (RoPE + Geodesic ⊙)"),
                     (r"\+ Naive\)", "Looped Llama-3 (RoPE + Naive Depth)")]:
        a = _load("looped_30m_2d")["arms"][arm]
        d = a["step_deltas_d1_to_16"]
        add(P, 4, row, {-5: a["grid_ppl"]["512"]["4"], -4: a["grid_ppl"]["4096"]["4"],
                        -3: a["grid_ppl"]["4096"]["8"], -2: a["grid_ppl"]["4096"]["16"],
                        -1: d[-1] if isinstance(d, list) else d})

    # Quantum preprint: gate crystals (#40) and decoder timings (#41)
    P = "quantum_crystallographic_qec"
    q = _load("quantum_crystallographic")
    for row, key, gate in [(r"1\\mathrm\{Q\}\$ Clifford \(", "q1_fp32_lam0", "q1"),
                           (r"1\\mathrm\{Q\}\$ Clifford Crystal", "q1_bit158_crystal", "q1"),
                           (r"2\\mathrm\{Q\}\$ Entangling \(", "q2_fp32_lam0", "q2"),
                           (r"2\\mathrm\{Q\}\$ Entangling Crystal", "q2_bit158_crystal", "q2")]:
        a = q["module2_neural_clifford_synthesis"][key]
        t = q["module4_cpp17_10m_gates"][gate]
        crystal = "crystal" in key
        cols = {-6 if crystal else -5: a["aligned_quartimax"]}
        if crystal:  # "(was X)" is the saved speed-up against the scalar loop
            cols.update({-5: a["fp32_acc"]["100000"], -4: a["bit158_acc"]["100000"], -3: t["mgates_s"],
                         -1: t["speedup"]})
        else:
            cols.update({-4: a["fp32_acc"]["100000"], -3: a["bit158_acc"]["100000"], -2: t["fp32_mgates_s"]})
        add(P, 2, row, cols)
    hw = _load("cryo_bitnet_qec")["module3_cryogenic_hardware_audit"]
    for i, row in enumerate([r"d=3\$ \\texttt\{FP32\}", r"d=3\$ \$1\.58", r"d=5\$ Standalone",
                             r"d=5\$ \$\\odot\$-Hybrid \\texttt", r"d=5\$ Cryogenic"]):
        lat, err = hw[i]["latency_ns"], 100 * hw[i]["err_p05"]
        # rows 1-3 also print the ratio to the 1 us budget: 1000/latency where it passes, latency/1000 where not
        cols = [{-2: lat, -1: err}, {-3: lat, -2: 1000 / lat, -1: err}, {-3: lat, -2: lat / 1000, -1: err},
                {-3: lat, -2: lat / 1000, -1: err}, {-2: lat, -1: err}][i]
        add(P, 3, row, cols)

    # Hutter preprint: 200 KB compression table (#33)
    P = "hutter_neon_so16_circumpunct"
    e = _load("enwik8_100mb_so16")
    cold, warm, base = e["module1_200kb_cold"], e["module2_200kb_warm10m"], e["baselines_200kb"]
    for row, key in [(r"gzip -9", "gzip9_bpc"), (r"lzma -9", "lzma9_bpc"), (r"bzip2 -9", "bzip2_9_bpc")]:
        # the warm column of the classical rows repeats the cold figure (no warm-up was given to them)
        add(P, 3, row, {0: base[key], 1: base[key]})
    # model rows: cold, warm, NN-alone bpc; INT8 weight size; hours. The online row's NN-alone figure is the cold one.
    meta = e["models_meta"]
    nn = lambda src, arm: src[arm]["standalone_nn_bpc"]
    both = lambda arm: [cold[arm]["bpc"], warm[arm]["bpc"]]
    add(P, 3, r"fx2-cmix-T\}", dict(zip((1, 2, 3, 4), both("fx2_cmix_T") + [nn(warm, "fx2_cmix_T"),
                                                                          meta["llama3_int8_lzma_kb"]])))
    arm = "fx2_cmix_SO16_static"
    add(P, 3, r"fx2-cmix-SO16\} Static", dict(zip((1, 2, 3, 4, 5), both(arm) + [
        nn(warm, arm), meta["so16_int8_lzma_kb"], warm[arm]["enwik9_hrs_1core"]])))
    arm = "fx2_cmix_SO16_online_fw"
    add(P, 3, r"Online \$\\Delta", dict(zip((0, 1, 2, 3, 4), both(arm) + [
        nn(cold, arm), meta["so16_int8_lzma_kb"], warm[arm]["enwik9_hrs_1core"]])))

    # BitNet preprint: #34 length table
    P = "bitnet_odot_tl1_circumpunct"
    for row, arm in [(r"\{FP32 Llama-3\}", "FP32 Llama-3 (100% KV)"),
                     (r"\{BitNet b1.58 Llama-3\}", "BitNet b1.58 Llama-3 (100% KV)"),
                     (r"\{FP32 Pure", "FP32 Pure SO(16) (0% KV)"),
                     (r"BitNet-\$\\odot\$ Pure", "BitNet-⊙ Pure SO(16) (5 Zeros!)"),
                     (r"BitNet-\$\\odot\$ 3:1", "BitNet-⊙ 3:1 SO(16)+NoPE (25% KV)")]:
        a = _load("bitnet_odot")["module1_enwik8_8x"][arm]
        add(P, 1, row, {0: a["extrap_bpc"]["128"], 1: a["extrap_bpc"]["512"], 4: a["weights"]["lzma_block_kb"],
                        -1: a["weights"]["pct_zero"]})
    return out

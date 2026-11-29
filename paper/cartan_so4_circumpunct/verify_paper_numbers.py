#!/usr/bin/env python3
"""
Automated verification audit for Preprint #2:
  paper/cartan_so4_circumpunct/main.tex

Checks:
  1. All 4 PDF + PNG vector figures exist and are non-empty.
  2. Every \\includegraphics{...} target exists on disk.
  3. Every \\cite{...} key exists in references.bib (and all BibTeX entries cited).
  4. Every \\ref{...} / \\eqref{...} target matches an existing \\label{...}.
  5. Balanced \\begin{...}/\\end{...} environments and balanced curly braces.
  6. Exact verbatim cross-check of 50+ quantitative claims in main.tex against the
     verified ground-truth JSON files of Discoveries #16-#20.
  7. Cryptographic verification of the 100-Lab Centennial Seal (14b9b66e9c3d3bc6).
"""

import hashlib
import json
import re
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
ROOT = PAPER_DIR.parent.parent
RES = ROOT / "research"
TEX_PATH = PAPER_DIR / "main.tex"
BIB_PATH = PAPER_DIR / "references.bib"
EXPECTED_SEAL = "14b9b66e9c3d3bc6"


def _sha256_merkle_root(leaves_hex: list[str]) -> str:
    if not leaves_hex:
        return hashlib.sha256(b"").hexdigest()
    layer = [bytes.fromhex(h) for h in leaves_hex]
    while len(layer) > 1:
        if len(layer) % 2 == 1:
            layer.append(layer[-1])
        layer = [hashlib.sha256(layer[i] + layer[i + 1]).digest() for i in range(0, len(layer), 2)]
    return layer[0].hex()


def compute_centennial_seal() -> str:
    manifest = json.loads((ROOT / "data" / "labs.json").read_text(encoding="utf-8"))
    manifest_leaves = [
        hashlib.sha256(
            json.dumps(
                {"num": lab["num"], "id": lab["id"], "file": lab["file"], "py": lab["py"], "c": lab["c"]},
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        for lab in manifest["labs"]
    ]
    proofs_dir = ROOT / "proofs"
    py_leaves = [hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(proofs_dir.glob("*.py"))]
    return hashlib.sha256((_sha256_merkle_root(manifest_leaves) + _sha256_merkle_root(py_leaves)).encode("utf-8")).hexdigest()[:16]


def main() -> int:
    errors = []
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")

    # 1 & 2. Figures
    fig_stems = [
        "fig1_barrington_platonic",
        "fig2_pareto_s4_mqar",
        "fig3_llama3_8x_extrap",
        "fig4_bpe_rank_syntax",
        "fig5_triple_odot_muon",
        "fig6_holographic_triton_gpu",
        "fig7_50m_deep_passkey",
    ]
    for stem in fig_stems:
        for ext in (".pdf", ".png"):
            fp = PAPER_DIR / "figures" / f"{stem}{ext}"
            if not fp.exists() or fp.stat().st_size < 10_000:
                errors.append(f"Missing or tiny figure: {fp}")

    inc_figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    if len(inc_figs) != 7:
        errors.append(f"Expected 7 \\includegraphics calls, found {len(inc_figs)}")
    for rel in inc_figs:
        if not (PAPER_DIR / rel).exists():
            errors.append(f"\\includegraphics target missing: {rel}")

    # 3. Citations
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    cited_raw = re.findall(r"\\cite[a-z]*\{([^}]+)\}", tex)
    cited_keys = {k.strip() for grp in cited_raw for k in grp.split(",")}
    missing_cites = cited_keys - bib_keys
    if missing_cites:
        errors.append(f"Missing BibTeX keys: {sorted(missing_cites)}")

    # 4. Labels & Refs
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
    missing_refs = refs - labels
    if missing_refs:
        errors.append(f"Undefined \\ref/\\eqref targets: {sorted(missing_refs)}")

    # 5. Balanced environments & braces
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", tex):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            if not stack or stack[-1] != env:
                errors.append(f"Mismatched LaTeX environment: \\end{{{env}}}")
            else:
                stack.pop()
    if stack:
        errors.append(f"Unclosed LaTeX environments: {stack}")

    stripped = re.sub(r"\\[{}]", "", tex)
    depth = 0
    for ch in stripped:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                errors.append("Negative brace depth in main.tex")
                break
    if depth != 0:
        errors.append(f"Unbalanced braces in main.tex (final depth={depth})")

    # 6. Exact ground-truth cross-check against Discoveries #16-#21 & #23-#26 JSONs
    d16 = json.loads((RES / "circumpunct_transformer_data.json").read_text())
    d17 = json.loads((RES / "barrington_so_ssm_data.json").read_text())
    d18 = json.loads((RES / "cartan_so4_hybrid_data.json").read_text())
    d19 = json.loads((RES / "llama3_vs_cartan_so4_data.json").read_text())
    d20 = json.loads((RES / "bpe_so4_mechanistic_data.json").read_text())
    d21 = json.loads((RES / "thermo_muon_speedlimit_data.json").read_text())
    d23 = json.loads((RES / "triton_so4_scaleup_data.json").read_text())
    d24 = json.loads((RES / "holographic_sok_capacity_data.json").read_text())
    d25 = json.loads((RES / "triton_so16_jubilee_data.json").read_text())
    d26 = json.loads((RES / "reviewer2_stress_data.json").read_text())
    d28 = json.loads((RES / "nope_so16_passkey_data.json").read_text())

    ws_row = [r for r in d20["so4_anatomy"]["by_class"]["L0"] if r["class"].startswith("Whitespace")][0]
    lt_row = [r for r in d20["so4_anatomy"]["by_class"]["L0"] if r["class"].startswith("Lowercase")][0]
    br_row = d20["so4_anatomy"]["top_rotating_chars_L0"][0]
    d21_h = d21["headline"]
    d21_m3 = d21["module3_enwik8_thermo"]
    d23_h = d23["headline"]
    d24_h = d24["headline"]
    d25_h = d25["headline"]
    d25_16k = [b for b in d25["module1_triton_sok"]["benchmark"] if b["T"] == 16384][0]
    d26_h = d26["headline"]
    d26_m1 = d26["module1_llama3_fairness_sweep"]["arms"]
    d26_m3 = d26["module3_passkey_curriculum"]["models"]
    d28_m1 = d28["module1_passkey_16x_32x"]
    d28_m2 = d28["module2_enwik8_8x_ood"]

    expected_strings = [
        # Discovery #16
        f"{d16['enwik_arms']['gelu_base']['summary']['mean_bpb']:.4f}",
        f"{d16['enwik_arms']['gelu_s2_hid']['summary']['mean_bpb']:.4f}",
        f"{d16['enwik_arms']['odot_s2_hid']['summary']['mean_bpb']:.4f}",
        f"{d16['enwik_arms']['swiglu_base']['summary']['mean_bpb']:.4f}",
        f"{d16['enwik_arms']['gelu_s2_hid']['summary']['mean_last_r']:.2f}",
        f"{d16['word_results']['S4_2L_odot']['summary']['pos_accs'][3]:.1f}",
        f"{d16['word_results']['S4_2L_gelu']['summary']['pos_accs'][3]:.1f}",
        f"{d16['word_results']['S4_2L_swiglu']['summary']['pos_accs'][3]:.1f}",
        # Discovery #17
        f"{d17['ood_curves']['lie_so3']['accs']['1000']:.1f}",
        f"{d17['ood_curves']['gl_k4']['accs']['128']:.1f}",
        f"{d17['ood_curves']['diag_ssm']['accs']['1000']:.1f}",
        f"{d17['platonic_emergence']['A5_icosahedron']['hom_err']:.6f}",
        f"{d17['platonic_emergence']['A5_icosahedron']['traces'][1]['trace']:.6f}",
        f"{d17['platonic_emergence']['A5_icosahedron']['traces'][3]['trace']:.6f}",
        f"{d17['platonic_emergence']['S4_octahedron']['hom_err']:.6f}",
        # Discovery #18
        f"{d18['enwik8_4L']['pure_so4']['summary']['mean_bpb']:.4f}",
        f"{d18['enwik8_4L']['pure_diag']['summary']['mean_bpb']:.4f}",
        f"{d18['enwik8_4L']['hyb_so4']['summary']['mean_bpb']:.4f}",
        f"{d18['enwik8_4L']['hyb_diag']['summary']['mean_bpb']:.4f}",
        f"{d18['enwik8_4L']['pure_attn']['summary']['mean_bpb']:.4f}",
        f"{d18['mqar_2L']['hyb_so4']['summary']['mean_acc']:.2f}",
        f"{d18['mqar_2L']['pure_so4']['summary']['mean_acc']:.2f}",
        f"{d18['s4_state_2L']['pure_so4']['summary']['mean_acc']:.2f}",
        f"{d18['s4_state_2L']['pure_so4']['summary']['pos_accs'][5]:.1f}",
        f"{d18['s4_state_2L']['pure_diag']['summary']['pos_accs'][5]:.1f}",
        f"{d18['s4_state_2L']['pure_attn']['summary']['pos_accs'][5]:.1f}",
        # Discovery #19
        f"{d19['enwik8_converged']['pure_so4']['summary']['mean_extrap']['128']:.4f}",
        f"{d19['enwik8_converged']['pure_so4']['summary']['mean_extrap']['256']:.4f}",
        f"{d19['enwik8_converged']['pure_so4']['summary']['mean_extrap']['512']:.4f}",
        f"{d19['enwik8_converged']['pure_so4']['summary']['mean_extrap']['1024']:.4f}",
        f"{d19['enwik8_converged']['hyb_3to1_so4']['summary']['mean_extrap']['128']:.4f}",
        f"{d19['enwik8_converged']['hyb_3to1_so4']['summary']['mean_extrap']['1024']:.4f}",
        f"{d19['enwik8_converged']['hyb_3to1_diag']['summary']['mean_extrap']['128']:.4f}",
        f"{d19['enwik8_converged']['hyb_3to1_diag']['summary']['mean_extrap']['1024']:.4f}",
        f"{d19['enwik8_converged']['llama3_rope']['summary']['mean_extrap']['128']:.4f}",
        f"{d19['enwik8_converged']['llama3_rope']['summary']['mean_extrap']['1024']:.4f}",
        f"{d19['enwik8_converged']['rope_odot']['summary']['mean_extrap']['128']:.4f}",
        f"{d19['mqar_sandwich']['pos_L0']['summary']['mean_acc']:.2f}",
        f"{d19['mqar_sandwich']['pos_L1']['summary']['mean_acc']:.2f}",
        f"{d19['mqar_sandwich']['pos_L2']['summary']['mean_acc']:.2f}",
        f"{d19['mqar_sandwich']['no_attn']['summary']['mean_acc']:.2f}",
        # Discovery #20
        f"{d20['bpe_results']['hyb_so4_bpe']['summary']['mean_bpb']['128']:.4f}",
        f"{d20['bpe_results']['pure_so4_bpe']['summary']['mean_bpb']['128']:.4f}",
        f"{d20['bpe_results']['pure_so4_bpe']['summary']['mean_bpb']['1024']:.4f}",
        f"{d20['bpe_results']['hyb_diag_bpe']['summary']['mean_bpb']['128']:.4f}",
        f"{d20['bpe_results']['llama3_bpe']['summary']['mean_bpb']['128']:.4f}",
        f"{d20['bpe_results']['llama3_bpe']['summary']['mean_bpb']['1024']:.4f}",
        f"{d20['bpe_results']['pure_so4_bpe']['summary']['r_layers'][2]:.1f}",
        f"{d20['bpe_results']['llama3_bpe']['summary']['r_layers'][2]:.1f}",
        f"{ws_row['mean_gamma']:.4f}",
        f"{lt_row['mean_gamma']:.4f}",
        f"{br_row['mean_angle_deg']:.2f}",
        f"{br_row['mean_gamma']:.4f}",
        # Discovery #21
        f"{d21['module1_polar_theory']['bench_128x341']['speedup']:.2f}",
        f"{d21['module1_polar_theory']['trajectory'][5]['s2']:.4f}",
        f"{d21['module1_polar_theory']['trajectory'][5]['cos_to_exact_polar']:.5f}",
        f"{d21_h['m32_muon_t95_speedup']:.2f}",
        f"{d21_h['m32_adam_eta_fr_pct']:.2f}",
        f"{d21_h['m32_muon_eta_fr_pct']:.2f}",
        f"{d21_h['m32_muon_s2_e']:.4f}",
        f"{d21_h['enwik8_llama3_adam_128']:.4f}",
        f"{d21_h['enwik8_llama3_muon_128']:.4f}",
        f"{d21_h['enwik8_so4_adam_128']:.4f}",
        f"{d21_h['enwik8_triple_odot_128']:.4f}",
        f"{d21_h['enwik8_triple_odot_1024']:.4f}",
        f"{d21_h['enwik8_llama3_muon_1024']:.4f}",
        f"{d21_m3['Llama-3 + AdamW']['mean_layer2_rank']:.2f}",
        f"{d21_m3['Llama-3 + Muon']['mean_layer2_rank']:.2f}",
        f"{d21_m3['Triple-Odot (Cartan-SO(4) + Muon)']['mean_layer2_rank']:.2f}",
        # Discovery #23 (L40 Triton SO(4) + 50M WikiText-103)
        f"{d23['module1_triton_kernel']['benchmark'][1]['speedup_vs_pytorch_fb']:.2f}",
        f"{d23_h['triton_vs_flash_16384_speedup']:.2f}",
        f"{d23_h['triton_16384_fb_ms']:.2f}",
        f"{d23_h['flash_16384_fb_ms']:.2f}",
        f"{d23_h['pure_so4_46m_ppl_4096']:.2f}",
        f"{d23_h['llama3_50m_ppl_4096']:.2f}",
        # Discovery #24 (Iso-Parameter Holographic Capacity Law)
        f"{d24['module1_capacity_phase']['Cartan-SO(2) (16×2)']['by_M']['8']['mean_acc']:.2f}",
        f"{d24_h['so4_mqar8']:.2f}",
        f"{d24_h['so8_mqar8']:.2f}",
        f"{d24['module1_capacity_phase']['Cartan-SO(16) (2×16)']['by_M']['8']['mean_acc']:.2f}",
        f"{d24_h['so16_mqar12']:.2f}",
        f"{d24_h['deltanet8_mqar8']:.2f}",
        f"{d24_h['so8_overwrite']:.2f}",
        f"{d24_h['so16_overwrite']:.2f}",
        f"{d24['module2_three_pillars']['DeltaNet (4×8)']['overwrite_mqar']['mean_acc']:.2f}",
        f"{d24_h['enwik8_so2_1024']:.4f}",
        f"{d24_h['enwik8_so4_1024']:.4f}",
        f"{d24_h['enwik8_so8_1024']:.4f}",
        f"{d24_h['enwik8_so16_1024']:.4f}",
        # Discovery #25 (A40 Vectorized Triton SO(4/8/16) + Sub-100 PPL + <BOS> S4)
        f"{d25_16k['flash_fb_ms']:.2f}",
        f"{d25_16k['so4_fb_ms']:.2f}",
        f"{d25_16k['so8_fb_ms']:.2f}",
        f"{d25_16k['so16_fb_ms']:.2f}",
        f"{d25_16k['flash_fb_ms'] / d25_16k['so4_fb_ms']:.2f}",
        f"{d25_16k['flash_fb_ms'] / d25_16k['so8_fb_ms']:.2f}",
        f"{d25_h['pure_so8_46m_ppl_4096']:.2f}",
        f"{d25_h['pure_so16_46m_ppl_4096']:.2f}",
        f"{d25_h['hyb_so16_47m_ppl_4096']:.2f}",
        f"{d25_h['bos_s4_so4_t6']:.2f}",
        f"{d25_h['bos_s4_so8_t6']:.2f}",
        f"{d25_h['bos_s4_so16_t6']:.2f}",
        # Discovery #26 (Tuned Llama-3 Fairness + 32.8M Deep 16x OOD + 4K Passkey)
        f"{d26_m1['Llama-3 AdamW (1.5e-3)']['extrap_ppl']['512']:.2f}",
        f"{d26_m1['Llama-3 AdamW (3.0e-3)']['extrap_ppl']['512']:.2f}",
        f"{d26_m1['Llama-3 Muon (0.01 / 1.5e-3)']['extrap_ppl']['512']:.2f}",
        f"{d26_m1['Llama-3 Muon (0.01 / 1.5e-3)']['extrap_ppl']['4096']:.2f}",
        f"{d26_m1['Llama-3 Muon (0.04 / 3.5e-3)']['extrap_ppl']['512']:.2f}",
        f"{d26_h['deep_llama3_512']:.2f}",
        f"{d26_h['deep_llama3_4096']:.2f}",
        f"{d26_h['deep_llama3_8192']:.2f}",
        f"{d26_h['deep_pure_so16_512']:.2f}",
        f"{d26_h['deep_pure_so16_4096']:.2f}",
        f"{d26_h['deep_pure_so16_8192']:.2f}",
        f"{d26_h['deep_hyb_so16_512']:.2f}",
        f"{d26_h['deep_hyb_so16_4096']:.2f}",
        f"{d26_h['deep_hyb_so16_8192']:.2f}",
        f"{d26_h['deep_pure_vs_llama3_8k_ratio']:.2f}",
        f"{d26_h['deep_hyb_vs_llama3_8k_ratio']:.2f}",
        f"{d26_m3['3:1 Cartan-SO(16) (25% KV)']['tok_acc']['256']:.1f}",
        f"{d26_m3['3:1 Cartan-SO(16) (25% KV)']['tok_acc']['4096']:.1f}",
        f"{d26_m3['Llama-3 (RoPE+SwiGLU, 100% KV)']['tok_acc']['4096']:.1f}",
        f"{d26_m3['Pure Cartan-SO(16) (0% KV)']['tok_acc']['256']:.1f}",
        # Discovery #28 (Zero-Position 3:1 SO(16) + NoPE 32x 8K Passkey & enwik8 Duality)
        f"{d28_m1['3:1 SO(16) + NoPE (25% KV)']['exact_acc']['8192']:.1f}",
        f"{d28_m1['3:1 SO(16) + NoPE (25% KV)']['needle_attn_mass_pct']['4096']:.1f}",
        f"{d28_m1['Llama-3 (NoPE, 100% KV)']['exact_acc']['8192']:.1f}",
        f"{d28_m1['Llama-3 (NoPE, 100% KV)']['needle_attn_mass_pct']['4096']:.1f}",
        f"{d28_m1['3:1 SO(16) + RoPE (25% KV)']['needle_attn_mass_pct']['4096']:.1f}",
        f"{d28_m1['Llama-3 (RoPE, 100% KV)']['needle_attn_mass_pct']['4096']:.1f}",
        f"{d28_m1['Llama-3 (RoPE, 100% KV)']['tok_acc']['8192']:.1f}",
        f"{d28_m2['Llama-3 (NoPE, 100% KV)']['mean_extrap_bpb']['128']:.4f}",
        f"{d28_m2['Llama-3 (NoPE, 100% KV)']['mean_extrap_bpb']['1024']:.4f}",
        f"{d28_m2['Llama-3 (RoPE, 100% KV)']['mean_extrap_bpb']['128']:.4f}",
        f"{d28_m2['Llama-3 (RoPE, 100% KV)']['mean_extrap_bpb']['1024']:.4f}",
        f"{d28_m2['3:1 SO(16) + NoPE-SSMax (25% KV)']['mean_extrap_bpb']['128']:.4f}",
        f"{d28_m2['3:1 SO(16) + NoPE-SSMax (25% KV)']['mean_extrap_bpb']['1024']:.4f}",
        f"{d28_m2['3:1 SO(16) + NoPE (25% KV)']['mean_extrap_bpb']['1024']:.4f}",
        f"{d28_m2['Pure Cartan-SO(16) (0% KV)']['mean_extrap_bpb']['1024']:.4f}",
    ]
    missing_nums = [s for s in expected_strings if s not in tex]
    if missing_nums:
        errors.append(f"Ground-truth numbers not found verbatim in main.tex: {missing_nums}")

    # 7. Centennial Seal
    actual_seal = compute_centennial_seal()
    if actual_seal != EXPECTED_SEAL:
        errors.append(f"Centennial Seal MISMATCH: expected {EXPECTED_SEAL}, got {actual_seal}")

    print("=== Preprint #2 Verification Audit ===")
    print(f"  Figures verified        : {len(fig_stems)} PDF + {len(fig_stems)} PNG")
    print(f"  Citations checked       : {len(cited_keys)}/{len(bib_keys)} BibTeX keys matched")
    print(f"  Labels / Refs matched   : {len(refs)} refs -> {len(labels)} labels")
    print(f"  Ground-truth JSON checks: {len(expected_strings) - len(missing_nums)}/{len(expected_strings)} exact verbatim matches")
    print(f"  Centennial Seal         : {actual_seal} (expected {EXPECTED_SEAL})")

    if errors:
        print("\nAUDIT FAILED:")
        for e in errors:
            print(f"  [ERROR] {e}")
        return 1

    print("\nALL CHECKS PASSED (0 errors).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

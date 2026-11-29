#!/usr/bin/env python3
"""
Automated verification audit for Preprint #3:
  paper/testtime_depth_circumpunct/main.tex

Checks:
  1. All 4 PDF + PNG vector figures exist and are non-empty.
  2. Every \\includegraphics{...} target exists on disk.
  3. Every \\cite{...} key exists in references.bib.
  4. Every \\ref{...} / \\eqref{...} target matches an existing \\label{...}.
  5. Balanced \\begin{...}/\\end{...} environments and balanced curly braces.
  6. Exact verbatim cross-check of 55+ quantitative claims in main.tex against the
     verified ground-truth JSON files of Discoveries #22 & #29.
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
        "fig1_isometric_pointer_a5",
        "fig2_enwik8_2d_factorization",
        "fig3_31m_gpu_2d_grid",
        "fig4_banach_contraction_31m",
    ]
    for stem in fig_stems:
        for ext in (".pdf", ".png"):
            fp = PAPER_DIR / "figures" / f"{stem}{ext}"
            if not fp.exists() or fp.stat().st_size < 10_000:
                errors.append(f"Missing or tiny figure: {fp}")

    inc_figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    if len(inc_figs) != 4:
        errors.append(f"Expected 4 \\includegraphics calls, found {len(inc_figs)}")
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

    # 6. Ground-truth JSON checks across Discoveries #22 & #29
    d22 = json.loads((RES / "testtime_depth_extrap_data.json").read_text())
    d29 = json.loads((RES / "looped_30m_2d_data.json").read_text())

    p1 = d22["module1_pointer_chasing"]
    a5 = d22["module2_a5_depth"]
    e2 = d22["module3_enwik8_2d_grid"]
    g29 = d29["arms"]

    expected_strings = [
        # Discovery #22 Module 1 (Pointer Chasing)
        f"{p1['Looped Exact Isometric ⊙ (|λ|=1)']['mean_accs']['256']:.1f}",
        f"{p1['Looped Polar-Approx (NS-5)']['mean_accs']['64']:.2f}",
        f"{p1['Looped Polar-Approx (NS-5)']['mean_accs']['256']:.2f}",
        f"{p1['Looped Transformer (Attn+SwiGLU)']['mean_accs']['4']:.2f}",
        f"{p1['Looped Transformer (Attn+SwiGLU)']['mean_accs']['16']:.2f}",
        f"{p1['Looped Transformer (Attn+SwiGLU)']['mean_accs']['256']:.2f}",
        f"{p1['Looped Transformer (Attn+SwiGLU)']['median_norm_ratio']['256']:.2f}",
        f"{p1['Looped Unconstrained GL(d)']['mean_accs']['256']:.2f}",
        # Discovery #22 Module 2 (Vertical A5)
        f"{a5['Looped Cartan-SO(4) (|λ|=1)']['mean_accs']['64']:.2f}",
        f"{a5['Looped Cartan-SO(4) (|λ|=1)']['mean_accs']['256']:.2f}",
        f"{a5['Looped Cartan-SO(4) (|λ|=1)']['best_seed_accs']['256']:.2f}",
        f"{a5['Looped Unconstrained GL(4)']['mean_accs']['256']:.2f}",
        f"{a5['Looped Residual MLP']['mean_accs']['256']:.2f}",
        # Discovery #22 Module 3 (enwik8 2x2 Space x Depth)
        f"{e2['Looped Llama-3 (Naive)']['corners']['in_dist_T128_D4']:.4f}",
        f"{e2['Looped Llama-3 (Naive)']['corners']['depth_4x_T128_D16']:.4f}",
        f"{e2['Looped Llama-3 (Naive)']['corners']['space_8x_T1024_D4']:.4f}",
        f"{e2['Looped Llama-3 (Naive)']['corners']['joint_32x_T1024_D16']:.4f}",
        f"{e2['Looped Llama-3 + Geodesic-⊙']['corners']['in_dist_T128_D4']:.4f}",
        f"{e2['Looped Llama-3 + Geodesic-⊙']['corners']['depth_4x_T128_D16']:.4f}",
        f"{e2['Looped Llama-3 + Geodesic-⊙']['corners']['space_8x_T1024_D4']:.4f}",
        f"{e2['Looped Llama-3 + Geodesic-⊙']['corners']['joint_32x_T1024_D16']:.4f}",
        f"{e2['Looped Cartan-SO(4) (Naive)']['corners']['in_dist_T128_D4']:.4f}",
        f"{e2['Looped Cartan-SO(4) (Naive)']['corners']['depth_4x_T128_D16']:.4f}",
        f"{e2['Looped Cartan-SO(4) (Naive)']['corners']['space_8x_T1024_D4']:.4f}",
        f"{e2['Looped Cartan-SO(4) (Naive)']['corners']['joint_32x_T1024_D16']:.4f}",
        f"{e2['Looped Triple-⊙ (SO4+Geo+Muon)']['corners']['in_dist_T128_D4']:.4f}",
        f"{e2['Looped Triple-⊙ (SO4+Geo+Muon)']['corners']['depth_4x_T128_D16']:.4f}",
        f"{e2['Looped Triple-⊙ (SO4+Geo+Muon)']['corners']['space_8x_T1024_D4']:.4f}",
        f"{e2['Looped Triple-⊙ (SO4+Geo+Muon)']['corners']['joint_32x_T1024_D16']:.4f}",
        f"{e2['Looped Triple-⊙ (SO4+Geo+Muon)']['corners']['drift_joint_2d']:.4f}",
        f"{d22['headline']['enwik_2d_corner_ppl_ratio_vs_llama3_naive']:.2f}",
        f"{d22['headline']['enwik_2d_corner_ppl_ratio_vs_llama3_geo']:.2f}",
        f"{e2['Looped Triple-⊙ (SO4+Geo+Muon)']['step_deltas_d1_to_16'][-1]:.4f}",
        f"{e2['Looped Cartan-SO(4) (Naive)']['step_deltas_d1_to_16'][-1]:.2f}",
        # Discovery #29 (31M WikiText-103 GPU 2D Space x Depth)
        f"{g29['Looped Pure SO(16) (0% KV + Geodesic ⊙)']['params_m']:.2f}",
        f"{g29['Looped Pure SO(16) (0% KV + Geodesic ⊙)']['grid_ppl']['512']['4']:.2f}",
        f"{g29['Looped Pure SO(16) (0% KV + Geodesic ⊙)']['grid_ppl']['4096']['4']:.2f}",
        f"{g29['Looped Pure SO(16) (0% KV + Geodesic ⊙)']['grid_ppl']['4096']['8']:.2f}",
        f"{g29['Looped Pure SO(16) (0% KV + Geodesic ⊙)']['grid_ppl']['4096']['16']:.2f}",
        f"{g29['Looped Pure SO(16) (0% KV + Geodesic ⊙)']['step_deltas_d1_to_16'][-1]:.5f}",
        f"{g29['Looped 1:1 SO(16)+NoPE (50% + Geo ⊙)']['params_m']:.2f}",
        f"{g29['Looped 1:1 SO(16)+NoPE (50% + Geo ⊙)']['grid_ppl']['512']['4']:.2f}",
        f"{g29['Looped 1:1 SO(16)+NoPE (50% + Geo ⊙)']['grid_ppl']['4096']['4']:.2f}",
        f"{g29['Looped 1:1 SO(16)+NoPE (50% + Geo ⊙)']['grid_ppl']['4096']['8']:.2f}",
        f"{g29['Looped 1:1 SO(16)+NoPE (50% + Geo ⊙)']['grid_ppl']['4096']['16']:.2f}",
        f"{g29['Looped 1:1 SO(16)+NoPE (50% + Geo ⊙)']['step_deltas_d1_to_16'][-1]:.5f}",
        f"{g29['Looped Llama-3 (RoPE + Geodesic ⊙)']['params_m']:.2f}",
        f"{g29['Looped Llama-3 (RoPE + Geodesic ⊙)']['grid_ppl']['512']['4']:.2f}",
        f"{g29['Looped Llama-3 (RoPE + Geodesic ⊙)']['grid_ppl']['4096']['4']:.2f}",
        f"{g29['Looped Llama-3 (RoPE + Geodesic ⊙)']['grid_ppl']['4096']['8']:.2f}",
        f"{g29['Looped Llama-3 (RoPE + Geodesic ⊙)']['grid_ppl']['4096']['16']:.2f}",
        f"{g29['Looped Llama-3 (RoPE + Geodesic ⊙)']['step_deltas_d1_to_16'][-1]:.5f}",
        f"{g29['Looped Llama-3 (RoPE + Naive Depth)']['params_m']:.2f}",
        f"{g29['Looped Llama-3 (RoPE + Naive Depth)']['grid_ppl']['512']['4']:.2f}",
        f"{g29['Looped Llama-3 (RoPE + Naive Depth)']['grid_ppl']['4096']['4']:.2f}",
        f"{g29['Looped Llama-3 (RoPE + Naive Depth)']['grid_ppl']['4096']['8']:.2f}",
        f"{g29['Looped Llama-3 (RoPE + Naive Depth)']['grid_ppl']['4096']['16']:.2f}",
        f"{g29['Looped Llama-3 (RoPE + Naive Depth)']['step_deltas_d1_to_16'][-1]:.5f}",
    ]
    missing_nums = [s for s in expected_strings if s not in tex]
    if missing_nums:
        errors.append(f"Ground-truth numbers not found verbatim in main.tex: {missing_nums}")

    # 7. Centennial Seal
    actual_seal = compute_centennial_seal()
    if actual_seal != EXPECTED_SEAL:
        errors.append(f"Centennial Seal MISMATCH: expected {EXPECTED_SEAL}, got {actual_seal}")

    print("=== Preprint #3 Verification Audit ===")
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

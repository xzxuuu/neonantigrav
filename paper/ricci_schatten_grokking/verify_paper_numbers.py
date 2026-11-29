#!/usr/bin/env python3
"""
Automated verification audit for the LaTeX preprint:
  paper/ricci_schatten_grokking/main.tex

Checks:
  1. All 4 PDF + PNG vector figures exist and are non-empty.
  2. Every \\includegraphics{...} target exists on disk.
  3. Every \\cite{...} key exists in references.bib.
  4. Every \\ref{...} / \\eqref{...} target matches an existing \\label{...}.
  5. Balanced \\begin{...}/\\end{...} environments and balanced curly braces.
  6. Exact cross-check of 35+ quantitative claims in main.tex against the
     verified ground-truth JSON files of Discoveries #04-#07.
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
    py_leaves = [
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(proofs_dir.glob("*.py"))
    ]
    merkle_manifest = _sha256_merkle_root(manifest_leaves)
    merkle_proofs = _sha256_merkle_root(py_leaves)
    return hashlib.sha256((merkle_manifest + merkle_proofs).encode("utf-8")).hexdigest()[:16]


def main() -> int:
    errors = []
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")

    # 1 & 2. Figures & \includegraphics
    fig_stems = [
        "fig1_causal_ricci",
        "fig2_moufang_cohomology",
        "fig3_schatten_duality",
        "fig4_a5_and_transformer",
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

    # 4. Labels and refs
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
    missing_refs = refs - labels
    if missing_refs:
        errors.append(f"Undefined \\ref/\\eqref targets: {sorted(missing_refs)}")

    # 5. Balanced environments and braces
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", tex):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            if not stack or stack[-1] != env:
                errors.append(f"Mismatched LaTeX environment: \\end{{{env}}} (stack={stack[-3:]})")
            else:
                stack.pop()
    if stack:
        errors.append(f"Unclosed LaTeX environments: {stack}")

    # Strip escaped braces \{ and \} before brace balance check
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

    # 6. Exact ground-truth numerical cross-check against Discoveries #04-#07 JSONs
    d4 = json.loads((RES / "causal_grokking_geometry_data.json").read_text())
    d5 = json.loads((RES / "beyond_groups_grokking_data.json").read_text())
    d6 = json.loads((RES / "schatten_octonion_grokking_data.json").read_text())
    d7 = json.loads((RES / "grand_unification_grokking_data.json").read_text())

    expected_strings = [
        # Discovery #04
        f"{d4['grad_verification']['fd_error']:.2e}".replace("e-10", r" \times 10^{-10}"),
        f"{d4['grad_verification']['radial_orthogonality']:.3e}".replace("e-16", r" \times 10^{-16}"),
        f"{d4['Z_31']['arms']['sphere_pro']['summary']['mean_t95']:.1f}",
        f"{d4['Z_31']['arms']['sphere_base']['summary']['mean_t95']:.1f}",
        f"{d4['Z_31']['arms']['adamw_pro']['summary']['mean_t95']:.1f}",
        f"{d4['Z_31']['arms']['adamw_base']['summary']['mean_t95']:.1f}",
        f"{d4['Z_31']['arms']['pure_ricci']['summary']['mean_te']*100:.2f}",
        f"{d4['Z_31']['arms']['pure_ricci']['summary']['mean_S_eff']:.4f}",
        f"{d4['Z_31']['arms']['pure_ricci']['summary']['mean_delta_sym']:.4f}",
        f"{d4['S_4']['arms']['sphere_pro']['summary']['mean_t95']:.1f}",
        f"{d4['S_4']['arms']['sphere_base']['summary']['mean_t95']:.1f}",
        f"{d4['S_4']['arms']['sphere_anti']['summary']['mean_te']*100:.2f}",
        # Discovery #05
        f"{d5['ladder']['M32']['summary']['mean_t95']:.1f}",
        f"{d5['ladder']['Z32']['summary']['mean_t95']:.1f}",
        f"{d5['ladder']['D16']['summary']['mean_t95']:.1f}",
        f"{d5['ladder']['Q32']['summary']['mean_t95']:.1f}",
        f"{d5['ladder']['O32']['summary']['mean_te']*100:.2f}",
        f"{d5['ladder']['S32']['summary']['mean_te']*100:.2f}",
        f"{d5['ladder']['L32']['summary']['mean_te']*100:.2f}",
        f"{d5['m32_anatomy']['final_d8_pw_purity']*100:.2f}",
        f"{d5['m32_anatomy']['assoc_violation_pct']:.1f}",
        f"{d5['cayley_dickson_cohomology'][2]['cocycle_3_frac']*100:.2f}",
        f"{d5['cayley_dickson_cohomology'][3]['cocycle_3_frac']*100:.2f}",
        # Discovery #06
        f"{d6['octonion_shootout']['quad']['summary']['mean_te']*100:.2f}",
        f"{d6['octonion_shootout']['deep2_relu']['summary']['mean_te']*100:.2f}",
        f"{d6['octonion_shootout']['bilin_d1']['summary']['mean_te']*100:.2f}",
        f"{d6['octonion_shootout']['bilin_d2']['summary']['mean_te']*100:.2f}",
        f"{d6['octonion_shootout']['bilin_d3']['summary']['mean_te']*100:.2f}",
        f"{d6['octonion_shootout']['bilin_relu']['summary']['mean_te']*100:.2f}",
        f"{d6['latin_control']['mean_te']*100:.2f}",
        # Discovery #07
        f"{d7['ricci_schatten_duality']['O32']['arms']['pro']['summary']['mean_te']*100:.2f}",
        f"{d7['ricci_schatten_duality']['O32']['arms']['base']['summary']['mean_te']*100:.2f}",
        f"{d7['ricci_schatten_duality']['O32']['arms']['anti']['summary']['mean_te']*100:.2f}",
        f"{d7['ricci_schatten_duality']['O32']['arms']['pro']['summary']['mean_t95']:.1f}",
        f"{d7['ricci_schatten_duality']['S32']['arms']['pro']['summary']['mean_te']*100:.2f}",
        f"{d7['ricci_schatten_duality']['S32']['arms']['base']['summary']['mean_te']*100:.2f}",
        f"{d7['latin_duality_control']['mean_te']*100:.2f}",
        f"{d7['simple_A5']['mean_te']*100:.2f}",
        f"{d7['simple_A5']['mean_pw_purity']*100:.2f}",
        f"{d7['simple_A5']['max_plancherel_err']*100:.2f}",
        f"{d7['transformer_order32']['O32']['summary']['mean_quot']*100:.2f}",
        f"{d7['transformer_order32']['O32']['summary']['mean_te']*100:.2f}",
        f"{d7['transformer_order32']['S32']['summary']['mean_quot']*100:.2f}",
        f"{d7['transformer_order32']['S32']['summary']['mean_te']*100:.2f}",
    ]
    missing_nums = [s for s in expected_strings if s not in tex]
    if missing_nums:
        errors.append(f"Ground-truth numbers not found verbatim in main.tex: {missing_nums}")

    # 7. Centennial Seal invariance check
    actual_seal = compute_centennial_seal()
    if actual_seal != EXPECTED_SEAL:
        errors.append(f"Centennial Seal MISMATCH: expected {EXPECTED_SEAL}, got {actual_seal}")

    print("=== Preprint Verification Audit ===")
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

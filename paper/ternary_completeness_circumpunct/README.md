# Preprint #8 · *Why 1.58 Bits?: Notes on Balanced Ternary Weights*

LaTeX draft (central claim withdrawn, see [ERRATA.md](../../ERRATA.md)) packaging **NeonAntigrav Discovery #50** (`research/ternary_completeness_data.json`) citing the original snapshot's Centennial Seal (`14b9b66e9c3d3bc6`).

## Contents
- `main.tex` — LaTeX draft with Theorems 1–3, Proposition 4, tables and limitations.
- `references.bib` — Complete BibTeX bibliography.
- `generate_figures.py` — Regenerates all 4 vector PDF + 300-DPI PNG figures directly from `research/ternary_completeness_data.json`.
- `verify_paper_numbers.py` — Checks that selected numbers appear in the text and that figures, BibTeX keys, refs and the seal resolve.
- `figures/` — 4 vector PDF + 4 high-DPI PNG publication figures.

## Reproduce & Audit

```bash
python3 paper/ternary_completeness_circumpunct/generate_figures.py
python3 paper/ternary_completeness_circumpunct/verify_paper_numbers.py
```

To compile to PDF (when TeX Live / MacTeX is installed):
```bash
cd paper/ternary_completeness_circumpunct
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

**Audit 2026-12-03:** the text states the findings of `ERRATA.md` E815–E820 (unbalanced test circuits, quinary above ternary with a tuned step, a 1-bit kernel computing another function, `{S,K}` not irreducible), and the figure titles were redrawn to match. LaTeX compiles with Tectonic 0.17.0; a PDF built earlier is out of date.

The verifier's Centennial Seal check fails on the current tree because the lab audit edited `proofs/*.py`; the expected value is that of the original snapshot.

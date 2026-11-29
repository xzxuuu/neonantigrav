# Preprint #8 · *Why 1.58 Bits?: The Ternary Completeness, Error-Correction, and Landauer–Yoneda Theorem*

Flagship Golden Jubilee LaTeX manuscript packaging **NeonAntigrav Discovery #50** (`research/ternary_completeness_data.json`) under the immutable **100-Lab Centennial Seal (`14b9b66e9c3d3bc6`)**.

## Contents
- `main.tex` — Complete arXiv/NeurIPS/ICLR-ready LaTeX manuscript with Theorems 1–3, Proposition 4, verified Tables 1–2, and Limitations.
- `references.bib` — Complete BibTeX bibliography.
- `generate_figures.py` — Regenerates all 4 vector PDF + 300-DPI PNG figures directly from `research/ternary_completeness_data.json`.
- `verify_paper_numbers.py` — Automated verbatim audit cross-checking every reported number, figure, BibTeX key, LaTeX ref, and Centennial Seal (`0` errors).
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

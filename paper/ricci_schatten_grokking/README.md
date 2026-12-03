# Entropy and Readout Interventions, a Non-Associative Moufang Loop, and an Octonion Stall in Neural Grokking

LaTeX draft (see [ERRATA.md](../../ERRATA.md), E4) synthesizing **NeonAntigrav Discoveries #04–#07**.

## Package Contents
- `main.tex` — Self-contained LaTeX manuscript (Abstract, Theorems 1–4, Tables 1–4, Figures 1–4, honest Limitations & Reproducibility section, and Appendix).
- `references.bib` — Clean BibTeX bibliography (18 verified references, 100% cited).
- `figures/fig1_causal_ricci.{pdf,png}` — Discovery #04 entropy-term runs on the original 4 and 3 seeds (ERRATA.md E429–E435).
- `figures/fig2_moufang_cohomology.{pdf,png}` — Order-32 tables (non-associative Moufang $M_{32}$ groks $3/3$ in $141.7$ epochs) and the computed Cayley–Dickson $\mathbb{F}_2$ ANF degrees ($\mathbb{C},\mathbb{H} \to 2$, $\mathbb{O} \to 3$, $\mathbb{S} \to 4$), not shown to cause the stall (E4, E436–E442).
- `figures/fig3_schatten_duality.{pdf,png}` — Readout depth on $O_{32}$ (original 3 seeds) and the entropy term added to the two-matrix readout (original 4 seeds: octonions $98.86\%$, sedenions $82.48\%$; Latin $4.12\%$) (E443–E456).
- `figures/fig4_a5_and_transformer.{pdf,png}` — Original runs: $A_5$ energy shares next to $d_\rho^2/59$ and a 4-head Transformer (E457–E462).
- The figures were redrawn on 2026-12-03 with the earlier labels removed.
- `generate_figures.py` — Programmatically regenerates all 4 vector PDF + 260-DPI PNG figures directly from `../../research/*_data.json`.
- `verify_paper_numbers.py` — Automated audit checking all 4 PDF/PNG figures, balanced LaTeX environments/braces, `\cite`/`\ref` integrity, 44 verbatim ground-truth JSON cross-checks, and recomputes the Centennial Seal. That last check fails by design on current files: the lab audit edited `proofs/*.py`, and `14b9b66e9c3d3bc6` matches only the files at git tag `sealed-original` (ERRATA.md).

## Compiling to PDF (Overleaf / arXiv / Local TeX Live)
Upload the `paper/ricci_schatten_grokking/` folder directly to Overleaf or arXiv, or compile locally with TeX Live:
```bash
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Regenerating Figures & Auditing Numbers
```bash
python3 generate_figures.py && python3 verify_paper_numbers.py
```

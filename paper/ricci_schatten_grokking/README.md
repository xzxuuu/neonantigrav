# Ricci–Schatten Duality, Non-Associative Moufang Loops, and an Octonion Stall in Neural Grokking

LaTeX draft (see [ERRATA.md](../../ERRATA.md), E4) synthesizing **NeonAntigrav Discoveries #04–#07**.

## Package Contents
- `main.tex` — Self-contained LaTeX manuscript (Abstract, Theorems 1–4, Tables 1–4, Figures 1–4, honest Limitations & Reproducibility section, and Appendix).
- `references.bib` — Clean BibTeX bibliography (18 verified references, 100% cited).
- `figures/fig1_causal_ricci.{pdf,png}` — Discovery #04 entropy-term runs on the original 4 and 3 seeds. The wording inside the image predates the 2026-11-30 correction (ERRATA.md E429–E435): necessity and "Simplex Degeneracy" are withdrawn.
- `figures/fig2_moufang_cohomology.{pdf,png}` — Order-32 tables (non-associative Moufang $M_{32}$ groks $3/3$ in $141.7$ epochs) and the computed Cayley–Dickson $\mathbb{F}_2$ ANF degrees ($\mathbb{C},\mathbb{H} \to 2$, $\mathbb{O} \to 3$, $\mathbb{S} \to 4$), not shown to cause the stall. Wording inside the image predates the corrections (ERRATA.md E4, E436–E442).
- `figures/fig3_schatten_duality.{pdf,png}` — Readout depth on $O_{32}$ (original 3 seeds; wording inside the image predates the correction, ERRATA.md E443–E450) and Ricci–Schatten Duality ($4/4$ octonions @ $98.86\% \pm 0.68\%$, $15.8\times$ lower variance; sedenions @ $82.48\%$; Latin control @ $4.12\%$).
- `figures/fig4_a5_and_transformer.{pdf,png}` — Simple non-solvable $A_5$ Plancherel equipartition ($3/3$ @ $99.93\%$, $\Pi_{\mathrm{PW}} = 97.63\%$) and 4-head self-attention Transformer showing a similar stall (not audited).
- `generate_figures.py` — Programmatically regenerates all 4 vector PDF + 260-DPI PNG figures directly from `../../research/*_data.json` (zero hardcoded numbers).
- `verify_paper_numbers.py` — Automated audit checking all 4 PDF/PNG figures, balanced LaTeX environments/braces, `\cite`/`\ref` integrity, 44 verbatim ground-truth JSON cross-checks, and invariance of the 100-Lab Centennial Seal (`14b9b66e9c3d3bc6`).

## Compiling to PDF (Overleaf / arXiv / Local TeX Live)
Upload the `paper/ricci_schatten_grokking/` folder directly to Overleaf or arXiv, or compile locally with TeX Live:
```bash
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Regenerating Figures & Auditing Numbers
```bash
python3 generate_figures.py && python3 verify_paper_numbers.py
```

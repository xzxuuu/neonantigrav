# Cartan–Dieudonné $\mathrm{SO}(k)$ State-Space Models: Shattering the Illusion of State, Holographic Capacity, Fused Triton Kernels, and $16\times$ Zero-Shot Extrapolation Beyond Tuned Llama-3-50M

Complete arXiv / NeurIPS / ICLR-ready LaTeX preprint package synthesizing **NeonAntigrav Discoveries `#16–#30`**.

## Package Contents
- `main.tex` — Self-contained LaTeX manuscript (Abstract, Theorems with proofs, Tables, Figures 1–7, candid Limitations & Reproducibility section, and Appendix).
- `references.bib` — 23 verified BibTeX references (`23/23` cited).
- `figures/fig1_barrington_platonic.{pdf,png}` — length curves on $A_5$ (`L=6 → 1,000`, one chosen run per model) and the icosahedral traces of a successful `SO(3)` seed (see ERRATA E536–E546).
- `figures/fig2_pareto_s4_mqar.{pdf,png}` — saved Discovery #18 runs: $S_4$ prefix accuracy, and `enwik8` bpb (poor initialisation) against `MQAR` (see ERRATA E547–E556).
- `figures/fig3_llama3_8x_extrap.{pdf,png}` — saved Discovery #19 runs: `enwik8` at longer windows (unwindowed attention) and layer order on `MQAR` (see ERRATA E557–E565).
- `figures/fig4_bpe_rank_syntax.{pdf,png}` — Discovery #20: effective rank by depth in the saved BPE-1024 runs, and Layer-0 $\mathrm{SO}(4)$ angles by character (one seed; see ERRATA E566–E573).
- `figures/fig5_triple_odot_muon.{pdf,png}` — Muon runs (see ERRATA E574–E582) & Reviewer-2 stress-test ablations.
- `figures/fig6_holographic_triton_gpu.{pdf,png}` — Holographic $\mathrm{SO}(k)$ capacity scaling & fused Triton $\mathrm{SO}(4)/\mathrm{SO}(16)$ GPU kernels.
- `figures/fig7_50m_deep_passkey.{pdf,png}` — 50M Tricennial unified scale-up, NoPE passkey retrieval, and $16\times$ zero-shot context extrapolation beyond tuned Llama-3-50M.
- `generate_figures.py` — Programmatically regenerates all 7 vector PDF + high-DPI PNG figures directly from `../../research/*_data.json`.
- `verify_paper_numbers.py` — Automated audit checking all 7 PDF/PNG figures, `23/23` BibTeX keys, `32` refs → `42` labels, **135/135 exact verbatim JSON cross-checks**, and invariance of the 100-Lab Centennial Seal (`14b9b66e9c3d3bc6`).

## Compiling to PDF
```bash
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Regenerating Figures & Auditing Numbers
```bash
python3 generate_figures.py && python3 verify_paper_numbers.py
```

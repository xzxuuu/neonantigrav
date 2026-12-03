# Cartan–Dieudonné $\mathrm{SO}(k)$ State-Space Models: Group Word Problems, Small Language Models, Fused Triton Kernels, and One-Seed 50M-Parameter Runs

LaTeX draft (not ready for submission; claims narrowed after audit, see [ERRATA.md](../../ERRATA.md)) synthesizing **NeonAntigrav Discoveries `#16–#26` and `#28`**.

## Package Contents
- `main.tex` — Self-contained LaTeX manuscript (Abstract, Theorems with proofs, Tables, Figures 1–7, candid Limitations & Reproducibility section, and Appendix).
- `references.bib` — 23 BibTeX references (`23/23` cited).
- `figures/fig1_barrington_platonic.{pdf,png}` — length curves on $A_5$ (`L=6 → 1,000`, one chosen run per model) and the icosahedral traces of a successful `SO(3)` seed (see ERRATA E536–E546).
- `figures/fig2_pareto_s4_mqar.{pdf,png}` — saved Discovery #18 runs: $S_4$ prefix accuracy, and `enwik8` bpb (poor initialisation) against `MQAR` (see ERRATA E547–E556).
- `figures/fig3_llama3_8x_extrap.{pdf,png}` — saved Discovery #19 runs: `enwik8` at longer windows (unwindowed attention) and layer order on `MQAR` (see ERRATA E557–E565).
- `figures/fig4_bpe_rank_syntax.{pdf,png}` — Discovery #20: effective rank by depth in the saved BPE-1024 runs, and Layer-0 $\mathrm{SO}(4)$ angles by character (one seed; see ERRATA E566–E573).
- `figures/fig5_triple_odot_muon.{pdf,png}` — Muon runs (see ERRATA E574–E582).
- `figures/fig6_holographic_triton_gpu.{pdf,png}` — $\mathrm{SO}(k)$ block-size runs & fused Triton $\mathrm{SO}(4)/\mathrm{SO}(16)$ GPU kernels.
- `figures/fig7_50m_deep_passkey.{pdf,png}` — one-seed 50M runs against the best of four Llama-3-50M recipes, and the NoPE passkey task. Redrawn on 2026-12-03 (ERRATA E611–E618, E627–E634).
- `generate_figures.py` — Programmatically regenerates all 7 vector PDF + high-DPI PNG figures directly from `../../research/*_data.json`.
- `verify_paper_numbers.py` — Automated audit checking all 7 PDF/PNG figures, `23/23` BibTeX keys, `32` refs → `42` labels, **135/135 exact verbatim JSON cross-checks**, and recomputes the Centennial Seal. That last check fails by design on current files: the lab audit edited `proofs/*.py`, and `14b9b66e9c3d3bc6` matches only the files at git tag `sealed-original` (ERRATA.md).

## Compiling to PDF
```bash
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Regenerating Figures & Auditing Numbers
```bash
python3 generate_figures.py && python3 verify_paper_numbers.py
```

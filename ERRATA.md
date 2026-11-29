# Errata (2026-11-29)

An independent review found claims in this repository that do not survive testing. This file records what was withdrawn or corrected, and what is still open.

```bash
python3 errata/checks.py
```

reproduces E1–E7 from the repository (needs NumPy and PyTorch).

## Withdrawn or corrected

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E1 | Only ternary survives depth 7 on the learned Barrington triple; 5-level, 9-level and INT8 collapse | Artifact. Their grid step was `max\|M\|/half`, leaving ±1 off the grid. With step `1/half`, 5- and 9-level score 100%. With SVD re-orthogonalisation, INT8 scores 97–100% over 32 random circuits. The real principle is the snapping radius: rounding recovers `M*` when `max\|Δ\| < 1/(2m)`. INT4, listed at 0% in Table 2, was never run | Preprint 8 |
| E2 | A C++17 census "exhaustively confirms" the integer-orthogonality theorem | The program prints closed-form values and enumerates nothing. The theorem is a textbook fact and holds (enumerated for k ≤ 4) | Preprint 8; comment in `research/ternary_completeness_cpu.cpp` |
| E3 | Dual numbers are the sole three-element alternative outside integral domains; `b/ln b` is a Landauer energy | `{0,1,(1,0)}` and `{0,1,(1,−1)}` in ℝ×ℝ are also closed. `{−1,0,1}` matches 𝔽₃ only multiplicatively. Landauer's bound is `kT` per nat for every radix; `b/ln b` is a component count | Preprint 8 |
| E4 | A quadratic MLP cannot represent a sign cocycle of F₂ degree ≥ 3, which explains the octonion/sedenion stall | At the same width, H=200, it fits the full O32 and S32 tables with 100% accuracy (all 1,024 pairs, no hold-out). The stall is real in the recorded runs; **its cause is open** | Preprint 1 |
| E5 | All 24 elements of S₄ are products of two reflections under `diag(ρ(g), det ρ(g), 1,1,1)` | The six 4-cycles need four. The statement is true for the cube-rotation embedding | Preprint 5 |
| E6 | Exact isometry is necessary for unbounded depth, and contraction for equilibrium; the geodesic gate's residual decays | Both conditions are sufficient only. A damped gate with a rotating block has a constant residual | Preprint 3 |
| E7 | (omission) Ternary d=5 decoder beats MWPM on 10/10 noise levels | The point estimates do, but its threshold is **12.73% vs MWPM 13.59%** and its suppression factor 1.94 vs 2.07 (p=0.05). Per-point unpaired z ≤ 1.16; no paired test | Preprint 7 |

## E8. Speedups over FP32 are overstated (not yet re-benchmarked)

The `FP32` kernels are scalar float reductions, which `clang -O3` does not vectorize. Single runs on one Apple M4, allowing vectorization (`-ffast-math`; for the ternary engine a pragma on the FP32 function only):

| Engine | Scalar FP32 (as run) | Vectorized FP32 |
|---|---|---|
| Ternary #50 | 14.3× | 2.8× |
| 3D QEC #43 | 51.5× | 10.7× |
| Ising #49 | 14.2× | 2.6× |
| Hopfield #45 | 13.2× | 4.7× |
| Chern #46 | 11.4× | 2.2× |
| OAM #48 | 10.8× | 1.7× |
| Modular #47 | 5.1× | 1.4× |

The input files for these engines are not in the repository. **Every FP32 speedup quoted anywhere in this repository should be treated as unreliable** until re-measured against an optimised baseline. This includes papers, README, ROADMAP, the web app and explorers; only Preprint 8 carries an inline notice.

## Still open

- **Verification does not test correctness.** `verify_paper_numbers.py` checks that selected strings appear somewhere in a `.tex` file; edited results still pass. The Centennial seal covers five fields of `data/labs.json` and the bytes of `proofs/*.py`, not labs, research or papers, and the script never compares against an expected value. 55 of the 102 proof scripts contain no assertion.
- **Statements still labelled theorem without proof:** the induction-sandwich, Triton and NoPE statements (Preprint 2), 2D space–depth factorization (Preprint 3). The fast-weight recovery argument (Preprint 5) is heuristic, and the `O(√N)` regret claim (Preprint 4) is not proved.
- **Baselines:** "Llama-3" means a very small byte-level model with no scaled-RoPE or sliding-window control; classical compressors were run without the warm-up context the method receives, and the projected enwik9 size is larger than `xz -9e`; several classifier comparisons use naive estimators on synthetic noise.
- **Not corrected in place:** figures with titles or labels drawn inside them, `research/` scripts, explorers and JSON (including their docstrings), `labs/`, `proofs/` and `data/` (left untouched so the seal still matches), older wording in `ROADMAP.md` and `README.md`, and the web app's descriptions and “Verified” badges (five discovery cards carry a correction note).
- **Reproducibility and publication:** hardcoded local paths, weights and data outside the repository, no requirements file or licence, no human author or AI-assistance statement.
- **Not examined:** long training runs, GPU experiments, most research scripts, LaTeX compilation, and the physics in the labs.

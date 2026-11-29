# Errata (2026-11-29)

An independent review found claims in this repository that do not survive testing. This file records what was withdrawn or corrected, and what is still open.

```bash
python3 errata/checks.py
```

reproduces E1–E7 from the repository (needs NumPy and PyTorch). E8 has its own harness, below.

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

## E8. Speedups over FP32 were measured against scalar loops

The `FP32` kernels were scalar float reductions, which `clang -O3` does not vectorize. Eleven C++ engines have been re-measured against two vectorized baselines: hand-written NEON (`research/fp32_neon.hpp`) and Apple Accelerate. Each engine keeps its scalar kernel and times it in the same run. Medians of 7 runs, Apple M4, one core. A value below 1 means `FP32` is **faster** than the integer kernel.

| Comparison | First reported | Scalar FP32 (re-run) | vs NEON | vs Accelerate | **vs best vectorized** |
|---|---|---|---|---|---|
| #50 ternary MLP vs FP32 | 16.30× | 15.57× | 2.73× | 4.75× | **2.73×** |
| #43 3D space-time decoder vs FP32 RNN | 51.49× | 50.57× | 7.22× | 2.62× | **2.62×** |
| #49 Ising classifier | 14.17× | 13.94× | 1.57× | 1.39× | **1.39×** |
| #45 Hopfield memory, N=4096 | 11.01× | 13.05× | 4.16× | 4.14× | **4.14×** |
| #46 Chern classifier | 10.11× | 11.57× | 1.31× | 1.16× | **1.16×** |
| #48 OAM classifier | 11.07× | 10.87× | 1.22× | 1.08× | **1.08×** |
| #47 modular-curve classifier | 4.69× | 4.70× | 1.00× | 1.70× | **1.00×** |
| #41 d=3 decoder vs same net in FP32 | 3.98× | 4.15× | 0.92× | 6.81× | **0.92×** |
| #41 d=5 hybrid vs same net in FP32 | 8.52× | 8.80× | 1.58× | 2.25× | **1.58×** |
| #41 d=5 hybrid vs larger standalone FP32 net | 22.39× | 21.15× | 3.97× | 3.61× | **3.61×** |
| #40 1-qubit Clifford composition (3x3) | 7.28× | 8.13× | 4.14× | 46.12× | **4.14×** |
| #40 2-qubit Clifford composition (15x15) | 114.01× | 113.29× | 15.66× | 143.62× | **15.66×** |
| #42 24-cell composition (4x4) | 0.31× | 0.33× | 0.34× | 2.30× | **0.34×** |
| #38 Barrington steps vs FP32 k=3 | 6.90× | 9.44× | 0.72× | 15.38× | **0.72×** |
| #38 Barrington steps vs FP32 k=5 | 14.30× | 16.58× | 1.69× | 12.51× | **1.69×** |

- The scalar column is close to the first reported figures, so the harness measures the same thing they did.
- Integer kernels stayed bit-exact in every run. Fast and scalar `FP32` agree on every test input, except at Barrington depth 11, where the `FP32` state has diverged and its answers are noise.
- For the ternary engine, native `INT8` takes 0.94× the ternary time, so it is slightly faster.
- These are still upper bounds: a more specialised `FP32` kernel could do better, and no `INT8` baseline was added to the other engines.
- Not re-measured: speedups over PyTorch, Triton or a Transformer with a KV cache (Preprints 2, 4, 5).
- `research/*.json` keeps the original measurements. Re-running an experiment script now records the NEON baseline, not Accelerate (except Barrington, whose standard output is unchanged), and the manuscript checkers would then need the new values.

```bash
python3 research/rebenchmark_fp32.py --inputs <directory holding the weight exports and specs>
```

The inputs are not in the repository; their SHA-256 hashes are recorded in `research/fp32_rebenchmark.json`.

## Still open

- **Verification does not test correctness.** `verify_paper_numbers.py` checks that selected strings appear somewhere in a `.tex` file; edited results still pass. The Centennial seal covers five fields of `data/labs.json` and the bytes of `proofs/*.py`, not labs, research or papers, and the script never compares against an expected value. 55 of the 102 proof scripts contain no assertion.
- **Statements still labelled theorem without proof:** the induction-sandwich, Triton and NoPE statements (Preprint 2), 2D space–depth factorization (Preprint 3). The fast-weight recovery argument (Preprint 5) is heuristic, and the `O(√N)` regret claim (Preprint 4) is not proved.
- **Baselines:** "Llama-3" means a very small byte-level model with no scaled-RoPE or sliding-window control; classical compressors were run without the warm-up context the method receives, and the projected enwik9 size is larger than `xz -9e`; several classifier comparisons use naive estimators on synthetic noise.
- **Not corrected in place:** figures with titles or labels drawn inside them, `research/` scripts, explorers and JSON (including their docstrings), `labs/`, `proofs/` and `data/` (left untouched so the seal still matches), older wording in `ROADMAP.md` and `README.md`, and the web app's descriptions and “Verified” badges (five discovery cards carry a correction note).
- **Reproducibility and publication:** hardcoded local paths, weights and data outside the repository, no requirements file or licence, no human author or AI-assistance statement.
- **Not examined:** long training runs, GPU experiments, most research scripts, LaTeX compilation, and the physics in the labs.

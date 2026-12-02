# Errata (2026-11-29)

An independent review found claims in this repository that do not survive testing. This file records what was withdrawn or corrected, and what is still open.

```bash
python3 errata/checks.py
```

reproduces E1–E7 from the repository (needs NumPy and PyTorch). E8 has its own harness, below. E9–E16 come from a second review:

```bash
python3 errata/checks_second_review.py
python3 errata/check_verifiers.py
```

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
- **Addendum, flagship ternary network:** `errata/tc_fair_kernels.cpp` (four-row-blocked NEON `FP32`, `SDOT` `INT8`) gives `FP32` / ternary = **2.0×** rather than 2.73×, and `INT8` takes **0.72×** the ternary time rather than 0.94×. Predictions match the original kernels on all 2,000 inputs. The other engines were not re-checked with tighter kernels.
- Not re-measured: speedups over PyTorch, Triton or a Transformer with a KV cache (Preprints 2, 4, 5).
- `research/*.json` keeps the original measurements. Re-running an experiment script now records the NEON baseline, not Accelerate (except Barrington, whose standard output is unchanged), and the manuscript checkers would then need the new values.

```bash
python3 research/rebenchmark_fp32.py --inputs <directory holding the weight exports and specs>
```

The inputs are not in the repository; their SHA-256 hashes are recorded in `research/fp32_rebenchmark.json`.

## Second review

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E9 | `#44` is a zero-knowledge STARK with 129-bit post-quantum soundness and 26,214× constraint compression | `fri_verify` only checks low degree of a committed vector and **accepts an all-zero one with no computation behind it**. No trace or constraint check; challenges come from F_65537 with no extension; no blinding was found. The ratio divides assumed constants | App card, explorer, source headers, roadmap notice |
| E10 | The 1,228-byte d=3 decoder is a good, near-optimal design | One 64-byte lookup table is exact maximum likelihood at all ten noise levels. The network appearing below ML at two levels is sampling noise | Preprint 7, app card, explorer |
| E11 | Any decoder slower than 1 µs per round accumulates an exponential backlog | The constraint is throughput. [The Willow experiment](https://arxiv.org/abs/2408.13687) reports 63 µs average latency at distance 5 with a 1.1 µs cycle. (Literature, not covered by a script) | Preprint 7, app cards |
| E12 | The 1 MB blind test ran in 9.78 h | It decoded in 35 s. 9.78 h is that rate extrapolated to 1 GB | Preprint 5, app card, explorer |
| E13 | Sub-1 MB archive at 1.75–1.80 bits per character | Payload only. On the 1 MB test, payload plus archive is 1.10 MB. Training used 30 MB against a 10 MB warm-up for classical baselines, and the projected 219.3 MB exceeds a tuned `xz` at 197.3 MB ([benchmark](https://mattmahoney.net/dc/text.html); indicative only) | Preprint 5, app card, explorer |
| E14 | The capstone script runs an A₅ test to length 10,000, `FACT 4 = 24` and Cayley embeddings for S₃, D₄, A₅ | No code does any of these | Script docstring and comments |
| E15 | (omission) A universal Barrington triple is discovered from noise | Best of five restarts. Only 3 of 20 seeds give an exact solution (1 of the 5 used); 0 of 20 without the Quartimax term, too few to claim an effect | Preprint 8, app card |
| E16 | Every number in the manuscripts is verified | The verifiers caught 49 of 320 deliberately corrupted table digits (15%) on the original snapshot and 52 (16%) after these corrections | Preprints 4 and 5 |

## Lab audit: fixes

From a later audit of the 100 labs (branch `lab-audit`). Only labs 1, 2, 3, 4, 5, 6, 8, 7, 9, 10, 11, 12, 13, 14, 15, 16, 18, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99 and 100 are recorded here so far.

**Seal.** Proof scripts are now being corrected. The Centennial seal `14b9b66e9c3d3bc6` covers the bytes of `proofs/*.py` as they stood at commit `62e18cc` (git tag `sealed-original`). The current files no longer match it, so manuscript checks that recompute the seal fail; run them on that tag to reproduce the sealed state. The seal shown on the lab 100 page is that historical value.

### Lab 1 (Poincaré mirror and zeta zeros)

What holds: `w = 1/z` is an isometry of the two disk metrics, and with 30 zeros the 13 tallest peaks of `−Σcos(γₙ ln x)` on [1.4, 24.5] are at prime powers.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E21 | “PSL(2,ℤ) mirror + spectral duality” | `z → 1/z` has determinant −1: it is in PGL(2,ℤ), not PSL(2,ℤ). No duality links the two panels | Page footer |
| E22 | “γ₁..γ_N interfering → peaks lock onto primes”, shown for every N, with dots drawn at the primes | Peaks are at prime **powers**, and only with enough zeros: 2 of 6 at N=1, 12 of 13 at N=24 (the old default), 13 of 13 at N=30 | Page now finds the peaks and counts them live; default N=30 |
| E23 | Script: zeros accurate to better than 1e-5 | Up to 9.3e-4 near t=100 (median of a sample 5e-5) | Script comment; script now checks against mpmath |
| E24 | “Blow-up”, “modular geodesics” | A decorative ring and lines, and ordinary disk-model geodesics. No blow-up or modular group is computed | Slider label and source comments |

### Lab 2 (zeta-zero statistics and the tree embedding)

What holds: the zero spacings repel like GUE matrices, the form factor shows a ramp and plateau while Poisson levels do not, and the binary tree embeds far better in ℍ² than in ℝ².

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E25 | Plotted zeta form factor at τ = 1.14 is 1.85 | The script gives 2.3725. With the typed value the printed r = 0.818 did not match the plotted array | Page data; the script now compares every page array with its own output |
| E26 | “r = 0.818” shows a match with the GUE “wormhole ramp” | It is the correlation with the formula min(τ,1); the sampled GUE curve scores 0.976 on the same measure, and r is a weak test | Page shows both, computed from its arrays |
| E27 | The ℍ² tree “cuts distortion 35×” | 35× compares with classical MDS, which does not minimise this error. A direct flat fit reaches 21.6%, so about 27×. The ℍ² figure also depends on the chosen edge length 2.8 | Page footer, app text; script computes the flat fit |
| E28 | “GUE Black Hole”, “Wormhole”, “Exact Theory” | Random Hermitian matrices; no black hole or wormhole is modelled. The dashed spacing curve is the Wigner surmise, an approximation | Page labels |

### Lab 3 (E₈ roots)

What holds, and it is most of the lab: 240 roots and 6,720 edges, a 30-fold Coxeter-plane picture whose 8 ring radii reproduce the E₈ Ising mass ratios, m₂/m₁ = φ, e^{π√163} − (640320³+744) = −7.5×10⁻¹³ and π⁴/384.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E29 | Script field `outer_to_inner_ring_ratios_phi`, “exact ratio φ” | It paired ring i with ring i+4 and printed 2.96, 1.99, 1.96, 1.99. The golden pairs are (1,2), (3,6), (4,7), (5,8) | Script, `proofs/e8_results.json`; now asserted |
| E30 | “8 golden rings”, shown at every tilt | Only at 0° are the points on those rings | Page header follows the tilt |
| E31 | “Moonshine”, “Ramanujan” | No moonshine object is computed, only the j-expansion is quoted; the usual credit of the near-integer to Ramanujan is doubtful (from memory) | Lab title and app text |

### Lab 4 (Gaussian primes and the celestial sphere)

What holds: the √2 walk is trapped (100 primes, r ≤ 11.70), n²+n+41 gives 40 primes, and a boost acts on the sky as a Möbius map preserving circles.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E32 | Ulam view: a “quadratic diagonal from center” for n²+n+41 | In a spiral starting at 1 the points are on slanted lines that miss the centre. The central diagonal appears in a spiral starting at 41 | Page now draws the spiral from 41; asserted in the script |
| E33 | Steps 2 and √8 “escape”, with primes “beyond the moat” | Both walks are also trapped: 720 primes to r = 45.31 and 2,996 to r = 93.47. The page counted only what was inside its box | Page computes the whole walk |
| E34 | Script: largest radius 43.46 and 51.86 for those steps | Cut off by the script’s ±40 box; 45.31 and 93.47 | Script has no box; asserted |
| E35 | “SO⁺(3,1) ≅ PSL(2,ℂ) to 1.2e-16” | The isomorphism is a theorem; the number checks one boost direction on 60 points | App text |

### Lab 5 (Apollonian and Ford circles)

What holds: integer curvatures, tangency, the (−1,2,2,3) centres b·z in ℤ[i], and Ford circles tangent exactly when |ps − qr| = 1.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E36 | The drawn gaskets (−1,2,2,3) and (−2,3,6,7) | The lower half was missing: the generator kept only strictly larger curvatures and so dropped the mirror twin and everything under it | Page and script |
| E37 | “863 exact integer circles” | 1,723 in the complete (−1,2,2,3) packing with b ≤ 600 | App text; asserted in the script |
| E38 | Tagged “Heegner −163”; “Complex Descartes ℤ[i]” over all three gaskets | ℤ[i] belongs to ℚ(√−1); nothing here involves −163. Only the first gasket, as placed, has Gaussian-integer b·z | Tag and spine text removed; page heading |
| E39 | “D ≈ 1.306” beside the circle count | A known value, not computed on the page | Page says “known” |

### Lab 6 (elliptic curve and zero-knowledge demo)

What holds: the curve, its prime order 67, the group law, the Schnorr identity and the random-challenge soundness bound.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E40 | “CHEATER (1 bad edge)” | The cheating colouring has 3 bad edges, caught with probability 3/16 per random round | Page counts them |
| E41 | “Soundness X%” after any challenges | The bound needs random challenges; clicking one good edge 60 times showed 97.9% against a cheater | Page counts only Auto rounds |
| E42 | “0 bits leaked”, “0-bit-leak”, also with Peek on | The page models no commitments and picks the permutation after the challenge, so it is not a zero-knowledge protocol | Page and app text |
| E43 | P + Q drawn as a finite point when P = −Q | The sum is the point at infinity | Page |

### Lab 8 (Page curve and Krylov complexity)

What holds: the random-circuit Page curve matches Page’s formula, and the random-matrix Krylov complexity (peak 22.2) reproduces.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E44 | “Chaotic 22.22 vs Integrable 3.35” | The runs started from different states, and the “integrable” chain was disordered. From the same start the disordered chain peaks at 13.3; a clean chain started on one site exceeds the random-matrix curve, so this is not a general chaos test | Page data and labels; script, which records the counter-example |
| E45 | “Quantum Island Switches On”, “black hole”, “wormhole” | No island, gravity or radiation physics is computed: a random-circuit qubit model | Page labels |
| E46 | Script’s “theoretical plateau D/2 = 23.5” | Over the script’s own time window the late-time mean is 21.1, and nothing derives 23.5 for this model | Field removed |

### Lab 7 (surface code)

What holds: the page’s decoder is exact minimum-weight matching, and below threshold larger codes do suppress errors.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E47 | “At p=3%: 1.80% → 0.83% → 0.09% (20×)” | 400,000 trials per point give 1.435% → 0.621% → 0.269%, 5.3×. The old d = 7 value was 2 failures in 2,200 shots | Page chart and footer, app text; script runs 400,000 trials and checks the page |
| E48 | “p_c ≈ 9.8%”, “Willow” geometry | Nothing computed 9.8%; these curves cross near 9.4%. This is code-capacity noise (X errors, perfect syndromes), not Willow’s circuit-level setting | Page and app text |
| E49 | Badge “Logical State: INTACT” whenever there are no defects | A full row of flips has no defects and is a logical X | Page checks the logical parity |
| E50 | Script: “exact MWPM” | Exact up to 14 defects, greedy above (0.7% of d = 7 shots at p = 14%, none at 3%) | Script docstring and output |

### Lab 9 (Fibonacci braids and the Bell test)

What holds: the braid matrices, the Yang–Baxter relation, the fusion dimensions and the CHSH value 2√2.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E51 | “99.29%” Hadamard braid | It was the unsquared trace overlap, and the braid split |0⟩ 38/62. An exhaustive search gives 99.96% at 13 crossings (53/47), and a 14-crossing NOT at 99.77% | Page words, labels; script now searches exhaustively and checks the page |
| E52 | The two panels shown as one topic | The Bell pair is not produced by braiding | Page now says so |

### Lab 10 (Grover and Shor)

What holds: Grover’s rotation formula and the QFT spectra were computed correctly.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E53 | “r = 6 → 21 = 3 × 7” | The period was typed into the page; nothing read it from the spectrum | Page now measures and uses continued fractions |
| E54 | Script: period “via continued fractions” | For 21 and 35 it took one peak’s denominator and brute-forced multiples of it. Q = 256 was also below the required N² | Script samples outcomes; Q ≥ N² |
| E55 | Grover “err = 3.3×10⁻¹⁶” | A typed constant: the page had no state vector to compare | Page computes the state vector |

### Lab 11 (Cornu spiral and which-path)

What holds: the Fresnel spiral and the complementarity relation are textbook results, drawn correctly.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E56 | “Feynman sum”, “Exact Fresnel phase = 45°” | One intermediate point only; the drawn sum is truncated, so its phase differs from 45° by up to about 10° | Page shows the drawn phase |
| E57 | “Observer 50%” at 45° | The slider is the detector angle; at 45° V = D = 0.71 | Page labels |
| E58 | Script comment: “partial trace” | None was performed; D² + V² was sin² + cos² | Script now builds the states and traces the detector out |

### Lab 12 (tunnelling and the Wigner function)

What holds: the split-operator solver is unitary and the Wigner formulas are right.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E59 | “99.64% tunneling, 102× detune collapse” | Those belong to a two-level starting state used only by the script. The page’s packet gives 98.9% and 4.7%, 21× | App text; script runs both and asserts them |
| E60 | “⟨E⟩≈1.7” | The page’s packet has ⟨E⟩ = 1.86 | Page computes it |
| E61 | Tilt slider reading | It changed the potential under a running state, so results depended on history | Slider now restarts the run |

### Lab 13 (quantum walk and foraging)

What holds: the quantum walk spreads ballistically (σ/T → 0.5412), full decoherence restores the classical spread, and Lévy flights find more than Brownian motion.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E62 | “5.41× classical speedup” | A ratio of spreads at T = 100 that grows like √T, not a speed-up factor | App text; script field renamed |
| E63 | “Power-law jumps beat local diffusion” | A searcher that never turns finds more still: the gain is from turning less | Page adds the straight searcher; script checks the ordering |

### Lab 14 (Penrose tiling and the butterfly)

What holds: the deflation tiling with thick/thin → φ, the Harper spectrum and the localisation transition at λ = 1.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E64 | The “10-Fold Bragg” view | Four typed rings of dots, the same at every generation, with “ring ratios = φ” (one was 1.34) and |k| = 53.24 | Page computes the diffraction of its own vertices; the strongest peak at generation 5 is near |k| = 86 |
| E65 | Butterfly drawn from one Bloch phase | Bands appeared as single points | Exact band edges from two matrices per flux |
| E66 | “Golden Cantor D_B ≈ 0.55”, “IPR jumps 150×” | Band-width scaling gives 0.498. 150× compared the ends of the sweep, and values above λ = 1 depended on round-off | Page text and IPR data (generic phase); script |
| E67 | Script’s Fat/Thin | The labels were swapped, so it printed a ratio tending to 0.618 | Script |

### Lab 15 (Hopf fibration and Berry phase)

What holds: fibres link once and γ = −Ω/2; the two panels are one structure.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E68 | “Lk = +1” over the drawn fibres | The page swapped two axes, mirroring the figure, so the drawn curves had linking number −1 | Page uses a rotation |
| E69 | Precessing vector next to the phase | It circled the opposite way to the loop whose phase was shown | Page |

### Lab 16 (Mexican hat and vortices)

What holds: the dynamics conserves the U(1) charge, ω = √2μ, and winding is quantised.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E70 | “false vacuum φ=0” | φ = 0 is the maximum of this potential; a false vacuum is a metastable minimum | Page |
| E71 | “Noether drift 4.0×10⁻¹⁵” | Typed from a different run | Page shows the live change |
| E72 | Vortex arrow lengths | A fixed tanh, badly wrong for winding 2 | Page solves the radial equation |
| E73 | “Higgs”, “cosmic string” | No gauge field: the global model | Page text |
| E74 | Script vortex profile | Solved with μ = 1 while the rest used μ = 1.5 | Script |

### Lab 18 (spiral waves and knots)

What holds: the Barkley spirals with ±1 cores, and the Jones polynomials as listed for each named knot.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E75 | Right and left trefoil, cinquefoil drawings | Each trefoil button drew the other one, and the cinquefoil was mirrored | Page curves |
| E76 | “Kauffman state sum” | The page did none: polynomials were typed beside unrelated curves | Page computes them from the curve |
| E77 | “BZ” spirals | Barkley’s generic excitable-medium model, not a model of the BZ chemistry | Page heading and text |

### Lab 17 (Möbius, torus and boosts)

What holds: the lab’s mathematics holds.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E78 | “Möbius 720° normal flip” | The normal flips at 360° and is restored at 720° | App text and labels |
| E79 | Torus “coloured by Gaussian curvature” | Colour strength followed |cos v|, not |K| | Page |

### Lab 19 (topological insulators)

What holds: winding and Chern numbers, edge states and their chirality.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E80 | “Trivial”, “insulating” at m = 0 and ±2 | The bulk gap is zero there | Page |
| E81 | W typed from the clean threshold, also with noise on | With noise it disagreed with the actual bonds near the transition | Page computes it from the bonds |
| E82 | “disorder-proof” edge states | Holds deep in the phase; near w = v the 20-site chain’s states are not at zero | Page and app text |

### Lab 20 (Foucault pendulum and geodesics)

What holds: the holonomy −360° sin λ and the geodesic equations.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E83 | “Hill K>0” | The Gaussian hill has negative curvature beyond radius 1 | Page |
| E84 | “Panthéon” caption at every latitude, “°/day” | Only Paris; the turn is per sidereal day | Page |
| E85 | “to 1.78e-15 rad”; speed conserved “to machine precision” | The first was the best of the script’s rows; speed drifts about 5e-10 | App text and docstring |

### Lab 21 (black hole light paths)

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E86 | The readout Δφ is the deflection of the chosen light ray | The path was followed only from r = 15M to r = 16.5M. At b = 8.5M it showed 13.5° (true 44.1°), at the default 5.22M 268.7° (true 286.3°) | Page now integrates from infinity to infinity; script checks it by quadrature |
| E87 | The shadow is drawn from the ray tracing | It was drawn 13.6% wider than tall: the two image axes had different scales. A Schwarzschild shadow is round | Page |
| E88 | “Raytraced … photon ring” and “relativistic / Doppler disk” | A glow was painted at b ≈ b_c, second disk crossings were brightened by a typed ×1.45, the Doppler factor was a tuned Newtonian one without gravitational redshift, and the disk started inside the innermost stable orbit (5.3M < 6M) | Glow and boost removed; g⁴ for circular orbits from 6M; profile and stripes labelled invented |
| E89 | “Sub-ring demag = 0.04321 (exact e^−π)”, a “b_c” button and a “Face-on” button | The figure was typed; the button set b = 5.20, which escapes; “face-on” meant 8° | Figure computed on the page; button renamed; face-on is 0° |

### Lab 22 (Maxwell solver and vortex light)

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E90 | “FDTD symplectic energy drift 2.7×10⁻¹⁶” in the page footer | Typed. It is the script’s figure for a closed lossless cavity; the page’s solver is driven and absorbing, and its energy is not conserved | Page shows the live energy and says so; figure attributed to the script |
| E91 | “Whispering-gallery resonator” trapping rim modes | The disk was driven at a fixed 0.32 radians per step and no rim mode formed. The disk does have them: at 0.1824 an order-12 mode holds over 90% of the intensity in the outer third of the radius | Page now drives at 0.1824; script checks both frequencies |
| E92 | The two panels show the same vortex | The simulated wave turned clockwise on screen, the formula anticlockwise | Page; the order is now measured from the simulated field |
| E93 | “Helical Poynting flux” | Hand-drawn sinusoids whose pitch did not depend on ℓ; no Poynting vector is computed | Side view now draws the ℓ wavefront helices (each turns once in ℓ wavelengths); wording removed |

### Lab 23 (hydrogen and the Runge–Lenz vector)

The page’s wavefunctions and orbit integration were correct.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E94 | “Virial 1e-17” | That is the best of six rows; the errors run up to 1.5×10⁻¹⁵ (all round-off) | `data/` description |
| E95 | Script: “exact Einstein precession Δφ = 6πε/(a(1−e²))” | It is the first-order formula. At ε = 0.035 the script itself measured 94.4° against 54.2° | Script wording and checks; page now shows measured, exact and first-order advance and says ε = 0.032 is a very strong field |
| E96 | Dragging ε keeps showing an orbit of eccentricity 0.55 | The planet kept its state, so the orbit’s shape depended on when the slider was moved | Page restarts the orbit |

### Lab 24 (caustics and the Arago spot)

The caustic curves and the diffraction theory were correct.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E97 | “86.9× dark shadow” | 86.9 came from a 40-point grid that missed the darkest ring (a fine grid finds 313×). The shadow as a whole (r < 0.85) averages 0.085 I₀, about 12× below the spot at F = 3.5 | `data/` description; page now shows the average |
| E98 | “I(0) = … (exact!)” and a fixed “Center = 1.00 I₀” label | A 112-point quadrature showed 1.01 at 35 slider positions (F ≥ 4.3), beside the fixed label | Page: finer integration, both figures computed |
| E99 | “1.5 cusps”, “2.5 cusps” in chord mode | (m − 1) cusps holds for whole m only | Page readout |
| E100 | “Tangency 1.6e-16” | The test only checked that a point lay on a line, which the chord points do by construction. The curves are right; the test now also checks direction | Script; figure dropped from the description |

### Lab 25 (gravitational-wave chirp and the microwave background)

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E101 | The page plots the CMB acoustic power spectrum | The curve was a hand-tuned formula. At the “Planck” setting its second peak was half the measured height and its third 1.7× too high | Curve removed. The page now computes the acoustic scale and compares it with Planck 2018’s measured peaks; the baryon effect is shown separately as an idealised oscillator |
| E102 | “Ringdown (~250 Hz)” | The readout jumped from 104 to 250 Hz while the drawn wave never sped up. The audio used a different frequency law | Page: one continuous waveform; merger and ringdown labelled sketches |
| E103 | Ring of test masses, and the script’s “exact” area 1 − h² | The displacement is h/2, so the area is 1 − h²/4. The 0.19 s and 28.1 M☉ are source-frame; a detector sees 0.165 s and 30.6 M☉ | Page and script |
| E104 | Script’s “exact” odd/even peak ratios | They used an unexplained factor 1.45 | Script now states the idealised result (1 + 6R)² as such |

### Lab 26 (Ising model and period doubling)

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E105 | “Fisher info peaks 8.3× at T_c” | Typed. It was the script’s largest heat capacity divided by its value at T = 1.6, on a 24×24 lattice, with the maximum at T = 2.36. The ratio depends on the chosen baseline | Page and `data/`; page now compares |M| with Onsager’s value |
| E106 | The script shows δ → 4.6692 | Its period-64 bracket missed the root, giving a last ratio of 3.808. The constant itself is right | Script; page now computes δ for two maps |
| E107 | “λ = +0.04, edge of chaos” at r∞ | λ(r∞) = 0. The readout used the nearest of 220 samples with 64 iterations; its sign was wrong at some positions | Page computes λ at the cursor’s r |
| E108 | “r₁ = 1+√5”, “Hopfield CFT”, “⊙ Critical CFT” | 1+√5 is the superstable period-2 parameter (the first doubling is at r = 3); there is no Hopfield network; the label came from the slider alone | Page and `data/` |

### Lab 27 (round drum and Sinai billiard)

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E109 | “Circle (Integrable)” billiard | The page’s circle did not keep angular momentum: each bounce pulled the ray inward, and \|L\| fell from 0.243 to nearly 0 in five minutes. Rays now reflect exactly where they meet a wall, and \|L\| is shown | Page |
| E110 | “⟨r⟩ = 0.395” and “⟨r⟩ = 0.543 (4.9%)”, also beside the live ray readout | Both were typed, and the second was computed for an obstacle of radius 0.42 while the page draws 0.38. The page now computes both from level lists for the shapes shown (0.394 and 0.520) and draws the spacing histograms. The script’s disk list also skipped two levels | Page, script |
| E111 | “Poisson → GOE repulsion transition” | Two separate shapes are compared; nothing is varied. The link from ray behaviour to level statistics is conjectured (Berry–Tabor; Bohigas–Giannoni–Schmit) | Page and `data/` |
| E112 | “Chladni nodal lines” | These are membrane modes, not a stiff plate’s. Painting every pixel with small amplitude also filled a central disk (radius 0.37 at m = 7). The exact nodal circles and diameters are drawn instead | Page |

### Lab 28 (Kuramoto model and chimeras)

K_c = 2, R = √(1 − 2/K) for infinitely many oscillators, and the coexistence of in-step and out-of-step parts on the ring are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E113 | Dots labelled “N=300 Sim” and “At K=4.0: Sim R=0.7088” beside a live swarm | Stored from a separate Python run with 300 oscillators; the swarm shown has 100. The page now settles and averages its own 100 at each K | Page |
| E114 | “(Phase-Locked)” whenever K > 2 | It reported the slider, not the swarm. The readout now gives R now, its average and the formula | Page |
| E115 | “Abrams–Strogatz α=1.457” | Abrams and Strogatz’s cosine coupling is used, but 1.457 is the lag Kuramoto and Battogtokh used with an exponential coupling; Abrams and Strogatz’s example had 1.39 | Page, script comment |
| E116 | “Chimera gap: R_coh=1.00 vs R_chaos=0.20”; “symmetry breaking” with no other outcome shown | The numbers were typed (now live). A start with all phases nearly equal stays in step under the same rules, which the new button shows | Page and `data/` |

### Lab 29 (three bodies and the Lorenz attractor)

The figure-eight orbit, the Lorenz volume contraction −(σ + 1 + β) and the dimension D_KY ≈ 2.06 are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E117 | “Perturb (+3% Chaos)” | With the true force the nudged figure-eight stays bound and regular; it is a stable orbit. The break-up came from a softening term added only in that mode. The term is gone, and the button shows the orbit surviving | Page, `data/` |
| E118 | Energy readout in that mode and after break-ups | It swung widely for an isolated system (unsoftened formula on softened motion, steps too coarse for close passes). The integrator now shortens its step near close passes | Page |
| E119 | “Lagrange △” shown as an orbit, flying apart unannounced | The equal-mass triangle is exact but unstable. It is now labelled as a nudged triangle and the instability is stated | Page, `data/` |
| E120 | “closure err = 3×10⁻⁶” | It was the Python script’s step error, not the page’s. The page now computes its own | Page |
| E121 | Lorenz readout “Locked” / “SPLIT WINGS” | It only tested whether the gap exceeded 8. It now gives the gap and which wing each point is on, with a log plot of the gap | Page |
| E122 | Script prints λ₁ = 0.834, D = 2.054 | Its run was too short (t = 60). Now t = 500: 0.900 and 2.061 | Script |

### Lab 30 (vortices and double pendulum)

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E17 | The page's two vortex clusters merge into one (“Vortex Merger 2→1”, “Inverse Cascade: 2 → 1”) | What looked like merging was an artifact of a stepper that moved one vortex at a time. Stepped together, the cluster centres stay 1.03–1.04 apart for 36,000 frames (10 minutes at 60 frames/s) and begin exchanging vortices only after about 10.5 minutes | Page labels and source comments; lab title in `data/` |
| E18 | The page shows “2D Euler / Navier–Stokes vortices” | It advances softened point vortices. There is no vorticity field and no viscosity | Page heading and source comments |
| E19 | “2D Navier–Stokes 6× vortex merger” | The figures are from the script's own run, not the page. It stops at t = 5.6 with two vorticity maxima still present (one remains from t ≈ 10 if continued). The 6× is ω at the midpoint, which starts in the gap; peak ω falls 27% | Page text; `data/` description; script wording and output names |
| E20 | Double pendulum energy drift is 10⁻⁹ | That is the script's low-energy regular run. The chaotic run beside it drifts 1.5×10⁻⁴ in the script and 3.5×10⁻⁴ at the page's step, over 14 s | Page footer |
| E123 | Pendulum gap “Δθ” | It subtracted unwrapped angles, so after a few flips it read tens of radians. Angles are now compared on the circle | Page |
| E124 | Footer “E drift 3.5×10⁻⁴ … split at t ≈ 8.8 s” | Typed, and shown also beside the small swing. Both are now measured live for the pair on screen | Page |

The first round of fixes to this lab left the script wording and the lab title in `proofs/atlas_graph_lab.py` alone because of the Centennial seal. Both are corrected now.

### Lab 31 (KdV solitons and the FPUT chain)

The elastic collision, its phase shift and the FPUT return (6% and then 99% at α = 0.25) are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E125 | The cosine wave on screen | With 128 points and a step of 0.012 it was wrong by about the height of the wave after 40 time units (some 15–20 s on screen). With 256 points and a step of 0.004 it matches a finer run | Page |
| E126 | “I₂ conserved”; “I₁ = 0 drift” | “Conserved” was a fixed word beside a live number; the first invariant cannot drift by construction. The page now reports how much ∫u² changed | Page, `data/` |
| E127 | “Mode 1 bleeds to 6% — then snaps back to 99.1%” while the α slider moves | True only at α = 0.25. The line is now computed for the chosen α (at α = 0.10 it returns only to 56% in the same time; at α = 0 nothing leaves) | Page |
| E128 | “1965 Zabusky–Kruskal cosine”; script docstring “32-Mass Chain” | The cosine run uses other parameters than theirs, and the chain has 16 masses | Page, script |

### Lab 32 (rock–paper–scissors and the spatial prisoner’s dilemma)

xyz conservation when the game is zero-sum, spiralling in or out otherwise, and about 30% cooperation from a random start at b = 1.85 against none well mixed are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E129 | “Space rescues cooperation (31% …)” over the opening one-defector pattern | On the 65×65 grid shown, cooperation died at generation 33 and the panel stayed solid red. On a 99×99 grid it survives (about 30%, checked to generation 2000) | Page |
| E130 | That caption while the b slider moves | It was fixed text. The share is now only shown live, beside the well-mixed value | Page, `data/` |
| E131 | Script: “Sharp extinction threshold past b = 2.0” | At b = 2.05 a few percent remain from a random start. The script’s one-defector row printed 0 because of its grid size | Script |

### Lab 33 (shaken pendulum and Paul trap)

The threshold ω_c = √(2gL)/a, the averaged potential, the Mathieu equations and the edge q = 0.908 are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E132 | “Trapped (q < .908)” | Typed from q alone; it stayed on screen after the ion had gone through an electrode and been removed. The status now reports the computed stability and, separately, whether the ion is still inside | Page |
| E133 | “Oscillating RF saddle traps ion for 0 < q < 0.908” for the trap drawn | That range is where the motion stays bounded, not where it fits inside finite electrodes. Near either end the ion hits one. The ion now starts closer to the centre, and hits are on the true electrode surfaces | Page, `data/` |
| E134 | “Upright STABLE” beside a hanging pendulum | It described the upright position, from the slider. Both the stability (now computed) and where the bob is are shown | Page |

### Lab 34 (cellular automata and Gray–Scott patterns)

The Rule 90 dimension log₂3 and the three seeded Gray–Scott patterns are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E135 | “Turing 1952: Morphogenesis”, “diffusion-driven Turing instability”, lab title “Turing Spots” | None of the three settings has a Turing instability. From faint noise the pattern chemical dies out; the patterns need a large seed. A “Faint noise” button now shows this | Page, title and `data/`, `app.js` |
| E136 | “Turing 1936: Binary Universe” over cellular automata | Turing’s 1936 paper is about Turing machines | Page |
| E137 | “H₄ = 3.79 · zlib = 0.37” and the other readouts | Typed, and not those of the picture shown. Both numbers are now measured from it | Page |
| E138 | The proof script supports the instability; its Rule 90 statistics | Its own output put the fastest growth at wave number 0, and its Rule 90 row was all zeros (on a ring of 256 cells the rule dies out). It now tests the page’s three settings and measures Rule 90 on 257 cells | Script |

### Lab 35 (Mandelbrot and Julia sets)

The preset parameters, the golden Siegel orbit, the connected-or-dust link and the count 314,157 at c = ¼ + 10⁻¹⁰ are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E139 | “Exact Unit Circle” at c = 0, and every other picture | Each window was stretched to the canvas: the circle was about 1.4 times wider than tall at 1024 px. Both axes now use one scale | Page |
| E140 | “Inside 𝓜 / Connected” while dragging | Decided after 160 steps: c = 0.2501, which escapes at step 312, read as inside. Now 20,000 steps, and the reading says what was computed | Page |
| E141 | “Totally Disconnected Cantor Dust” drawn with filled patches | The picture stopped at 72 steps while the critical orbit escapes at 75. The limit now follows the escape step | Page |
| E142 | “Dave Boll’s π = 314,157”; “π Cusp” preset beside the 10⁻¹⁰ figures | 314,157 is a step count; √ε·N approximates π. The preset has ε = 0.004 (√ε·N = 3.04). Both are now computed on the page | Page, `data/` |

### Lab 36 (Conway’s Life and percolation)

The B3/S23 rule, the pulsar, the live top-to-bottom test and p_c ≈ 0.5927 are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E143 | “R-Pentomino: 5 bits → 370 peak (gen 636)” | On the endless plane the peak is 319 at generation 821, settling at 116. 370 came from the script’s wrap-around grid, and the page’s own board gave yet another figure. Both now use an endless plane | Page, script, `data/` |
| E144 | “Gosper Gun” | On the 64×52 wrap-around board the gliders came back and wrecked the gun after about 170 generations. The board is now a window on an endless plane | Page |
| E145 | “D_f = 1.892” | Typed, and measured on every site connected to the top row. For the cluster that actually joins top to bottom the script gets 1.857 at these sizes; the page now estimates it from its own samples | Page, script, `data/` |
| E146 | “p_c” button shows 0.593 with the slider elsewhere; “exact 91/48” | Slider and button now agree; 91/48 is proved for the triangular lattice and only expected here | Page |

### Lab 37 (Aztec diamond and random matrices)

The exact domino shuffling, the circle of radius n/√2 as the large-n boundary and the circular and elliptic laws are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E147 | “n = 40 (100% frozen outside n/√2)” | Right at the circle about 98% are frozen (n = 36); the script’s 100% was measured 7% further out, and the page uses n = 36. The page now counts the share for the tiling shown | Page, script, `data/` |
| E148 | “±1 Coin Flips” | The matrix is not a ±1 matrix: it is a combination of two Hermitian matrices built from coin flips | Page, `data/` |
| E149 | “Exact Wigner semicircle density curve” | An outline at an arbitrary height. It is now drawn on the same scale as a histogram of the eigenvalues | Page |

### Lab 38 (radial SLE and the Gaussian free field)

The single slit map, the dimension formula 1 + κ/8, the lattice names at κ = 2, 3, 4, 6, the field’s logarithmic correlations and the live top-5% share are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E150 | The drawn SLE_κ curve, from an “exact Loewner slit map” | Each new point skipped its own map, and rounding then often picked the mirror root: the curve made long straight jumps and returned to the rim, even at κ = 3 where it cannot. The script had the same fault. Both are composed correctly now | Page, script |
| E151 | Model names while the slider moves | κ = 1.8 or 3.2 was called “Loop-Erased RW” or “Ising”. Names now appear only at κ = 2, 3, 4, 6 | Page |
| E152 | “Gold line = h = 0 (SLE₄ contour)” | It marked every sign change, about 40% of all pixels. SLE₄ is a level line only with fixed boundary values, which this periodic field does not have. The marking is removed | Page, `data/` |
| E153 | “Slope −1/(2π)”; “R² = 0.99975” | Typed. The page now computes its lattice’s correlation slope (−0.1589) | Page, `data/` |
| E154 | “γ”; “Random 2D spacetime metric” | The slider’s γ was √(2π) times smaller than in the usual convention (its 1.6 was 0.64). It now uses the usual one. What is drawn is a random area weight, not a metric | Page |
| E155 | Script: “exact_tip_radius_check”, an ODE check “< 1e-14”, dimensions against Beffara; title “(#50)” | The check could not fail, the error is about 1e-7, and the box counts do not measure the dimension. This is lab 38 | Script, title, `data/` |

### Lab 39 (fifths and Fourier circles)

The 23.46-cent comma, every cents readout, the good scale sizes 5, 12, 41, 53 and the circle sums are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E156 | “Parseval err: 5.6×10⁻¹⁷” | Typed from the script’s 256-point run, while the page kept only 73 of its frequencies. The page now uses all 160 and computes the figure for the shape shown | Page, `data/` |
| E157 | “M circles · X% energy”, reaching “100.00%” | It was the share of the kept frequencies, rounded up. It is now the share of the curve’s own energy, never rounded to 100 | Page |
| E158 | “Any curve = nested Euler circles”; the spiral marks 5, 12, 53 | Closed curves, in the limit of many circles. 41 is now marked too | Page |

### Lab 40 (golden-angle seeds and the cycloid)

The golden-angle spacing and its spirals, the descent times 0.936 and 1.258 s with the 25.6% saving, and the equal-time property are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E159 | “Rational spoke capture” at every non-golden angle | Shown for the √2 and π angles, which are irrational and give spirals. The label now lists the neighbour steps found on the seeds shown | Page |
| E160 | “Nudge α by 0.2° to shatter Fibonacci spirals (21, 34)” | The spacing worsens, but at −0.2° the 21 spirals survive | Page |
| E161 | Legend “Arc 1.02s, Par 1.05s” | The arc and parabola beads actually arrived at 1.009 and 1.031 s: their time tables were inaccurate at the start from rest. Fixed, and the legend is computed | Page |
| E162 | “EXACT SIMULTANEOUS HIT!” | The beads followed the closed-form formula, so the arrival was built in. Each is now integrated along the track and its arrival time shown | Page |

### Lab 41 (Voronoi cells and optimal transport)

The exact assignment, its cost, the random-matching comparison, the live E/E_hex and six-sided share are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E163 | “Brenier W₂ geodesic” on the right panel; “0 crossings” | The panel drew nothing, because of a type error, and “0 crossings” was typed; for ••→○ the optimal matching has 52 crossing paths. Both were fixed in an earlier round | Page (earlier fix) |
| E164 | “0 monotonicity violations”; script docstring “0 spacetime collisions” | Typed, and collisions were never computed. The page now counts non-monotone pairs and the closest two particles ever come | Page, script |
| E165 | “Random noise crystallizes into 6-sided honeycomb” | The cells become mostly six-sided (about 70%), at a local optimum | Page |
| E166 | “Lloyd W₂ hits 2.86% of Fejes Tóth hex floor; 0/7140 violations” | It means a few per cent above the bound, and both figures are from the script’s larger runs, not the page | `data/` |

### Lab 42 (Hamming code and Shannon capacity)

The code, the Venn decoder, the perfect packing, C(p) = 1 − H₂(p) and the capacity crossing at p = 0.088 are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E167 | “Live 32-block race” | It counted random flips without encoding or decoding, with separate noise for the two rows. Blocks are now encoded, decoded and compared, under the same noise | Page |
| E168 | “19.4× error drop” | That is the ratio at p = 0.01 only; at the page’s default p = 0.05 it is 4.2× | `data/` |

### Lab 43 (Joukowsky wing)

The conformal map, the streamlines, the stagnation points, Γ, the Kutta–Joukowski lift ρUΓ and the zero drag are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E169 | “C_L” = 2π sin(α + β) | The thin-wing formula. From the page’s own Γ and chord the coefficient is 2Γ/(U × chord): 1.58, not 1.42, at the default | Page |
| E170 | Air tracers round the wing | They moved at the true speed times \|dζ/dz\|²: almost still near the tail, 2.7 times too fast at mid-chord | Page |
| E171 | Surface pressure near the tail | The speed there was a typed 0.5 or 8.0. It is now the limit value | Page |
| E172 | Script: lift and drag are zero when Γ = 0 | Its own output was 0.026 and 0.16, from integrating through the singular tail. The force is now also taken on a contour away from the wing, where it is zero | Script |
| E173 | “Kutta cancels TE blowup to 4.16e-17” | Zero by construction, since Γ is solved for it | `data/` |

### Lab 44 (prolate operator and hyperbolic attention)

That the operator has no primes in it, that dot-product attention does poorly on the tree, and that distance-based and curved heads do much better are right and kept.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E174 | The plotted values 2√(−Eₙ) | Artefacts of cutting the operator to a 520-state basis; they moved with the basis size (n = 20 at λ = √2: 93.6, converged 78.2). The levels are now computed directly, in the page and the script | Page, script, `proofs/prolate_lorentz_results.json` |
| E175 | The zeta zeros lie between λ = 1 and λ = √2 | λ = √2 rises with the zeros at the same average rate; λ = 1 falls far below. The levels follow the smooth zero count, not individual zeros | Page, `data/` |
| E176 | “r = 0.99897” | Any smoothly rising sequence scores that well against the zeros. The page gives the mean gap instead | Page, `data/` |
| E177 | “77.4% vs 29.0% dot”, “Geo ℍ²” curve | The geodesic model was in no script, and flat distance attention, which did best, was left out of the header. Four heads are now trained in the page | Page, script |
| E178 | “Learned Hyperbolic Keys (Noise → ⊙)”; depth radii | Fixed typed points, 31 of 63 nodes, with no training shown. The disk and radii now come from the head training on screen | Page |
| E179 | “emerged unsupervised” | The heads are trained on ancestor targets built from the tree | Page |

The boundary behaviour chosen far out for the levels was not checked against the Connes–Moscovici paper.

### Lab 45 (superposition and score-based sampling)

The trained pentagon, octahedron and icosahedron weights and the exact sampling equation are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E180 | “62.06° vs 63.43° ideal” and the other angle readouts | Typed. They are mean angles to the nearest direction, now computed and named as such | Page |
| E181 | “Emergent” icosahedron | It is a chosen run: only 3 of 12 random starts give that shape (it is the lowest-loss one) | Page, script, `data/` |
| E182 | “Diffuse Noise → ⊙”, “⊙ Crystallized” from t = 0.7 | The ⊙ target is written into the page, not learned, and at t = 0.7 the noise is still as large as the signal. The readout now gives both sizes | Page |

### Lab 46 (self-reference and word statistics)

The counts, the topic ring, the fitted figures as stated for their ranges and the live Z combinator are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E183 | “37,774 session tokens”, “Our Own Output” | Letter strings from the whole source of 34 web pages and scripts, mostly code; not any model’s tokens | Page, `data/` |
| E184 | “Zipf α = 0.855”, “Heaps β = 0.668 (⅔)” | The exponent holds for ranks 5–250 only (0.7–1.1 elsewhere), and the Heaps figure depends on the order of the files (0.52–0.67) | Page |
| E185 | “Quine eval(Q) ≡ Q: true”; “Hover” | Fixed text with no quine on the page, and no hover handler. The page now runs a quine | Page |

### Lab 47 (active inference)

The agent’s tracking of the target, the controls and Landauer’s bound as a statement are right and kept.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E186 | “Live Variational Free Energy F(t)” in nats | It used the true position, which an agent cannot know, and had no KL or surprise term. F is now computed from the reading and the belief, and plotted with the surprise it bounds | Page, script |
| E187 | “34.5× lower than passive”; “34.5× lower surprise” | Typed, from one run: over 200 starts it ranged from 12 to 545, the live page averaged about 14, and the other particle was charged for a belief it never updated. Both averages are now live and the particle perceives the same way | Page, script, `data/` |
| E188 | “Landauer Q_min = … (… bits)” | Nothing is erased and the total grew with the frame count. Removed; the principle is stated, and the lab is renamed | Page, `data/` |
| E189 | “Green = Active Inference · Pink = Passive” | The theme draws the agent amber and the other particle green. They are now told apart by shape | Page |

### Lab 48 (Hopfield memory and attention)

Energy descent in both forms, the 0.138 limit as a large-network result, the attention identity and the split at β = 2 are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E190 | “Below capacity (≤0.138)” | 0.138 is the large-network limit for random patterns. Here recall from 30% noise fails often even with 3 pictures and usually with 8. The page now measures the success rate | Page |
| E191 | “72.5× capacity” | A tested load divided by 0.138; the attention form keeps every pattern (400,000 numbers against 19,900 weights), so the two are not comparable | Script, `data/` |

### Lab 49 (grokking modular addition)

The recorded training run, the late jump in test accuracy, purity rising before it and the clock in the plotted pair are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E192 | “Train hits 100% at Ep 105” | At 105 it is 99.74%; the first logged 100% is epoch 140. The line is now read from the run’s record | Page |
| E193 | “41 integers self-organize into a circular clock” | True of the pair of neurons plotted, which were chosen from the 7 (of 96) using that frequency and rescaled. This is now stated | Page, `data/` |
| E194 | Script docstring “p = 53, 40% train”, “Lab #46” | The run uses p = 41 and 45%; this is lab 49 | Script |

### Lab 50 (grid cells and place cells)

The self-organising hexagonal pattern (from most starts) and the true position being the strongest spot are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E195 | “Hex Lattice (6-fold)” | The label switched on at step 45 whatever the pattern was; some starts end square or striped. The sheet’s gridness is now measured and shown | Page |
| E196 | “3 Moser scales kill all 35 false ghosts”; “36 ambiguous clones!” | Typed. With one grid there are about 40 equal false spots; with three, about 17 remain, the strongest 32% of the true one. Both are now counted | Page, `data/` |
| E197 | “Place-Cell Decoder” | Nothing is decoded: all three grids are given a peak at the true position | Page |
| E198 | Script: gridness +0.600; “unique” place cell | The rotation was about a point half a pixel off centre (corrected, +0.76), and its threshold removed the ghosts that the page shows | Script, `data/` |

### Lab 51 (tokens on the sphere)

The clumping into a few long-lived groups, the energy never being seen to fall, and the tetrahedron, octahedron and icosahedron at the default β are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E199 | Sinkhorn balances “rows & columns to exact 1.000”; “Max Col Mass” 1.000 | Rows were off by up to 0.027 (0.05 at β = 14); the column figure was 1 because column scaling came last. Now a symmetric scaling, with the largest error shown | Page, script |
| E200 | “Sinkhorn OT +25% rank” | One start at one time. From 30 starts the median gain is +9% at depth 2 and +4% at depth 40, where softmax is higher in 12. A softmax copy now runs alongside | Page, script, `data/` |
| E201 | “before final rank-1 collapse”; “Zero free-energy violations”; Platonic solids “spontaneously” | The default run stays at 3 clumps to depth 600 (2 by depth 10,000). The energy sentence was fixed text; falls are now counted, and monotonicity is not proved for this rule. The tetrahedron and octahedron do not form at β = 8 | Page, `data/` |
| E202 | β is “1/√d_k”; “LayerNorm = P_{x⊥}”; “immortal swirling orbits” | β runs to 14, so it is not 1/√d_k; P_{x⊥} is the tangent projection, not the normalisation; the rotating tokens move but still clump, and at α = 0 they stop | Page |

### Lab 52 (free probability and the BBP transition)

The outlier at θ + 1/θ with overlap 1 − 1/θ², the arcsine law for two rotated ±1 matrices and the fourth moment 2 − 1/K are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E203 | “100% invisible”, “zero trace” below θ = 1, also in “attention heads”; “θ+1/θ to 0.0008” | True only as N → ∞ (overlap about 0.09 at θ = 1, N = 500); the threshold is 1 while the noise edge is 2; nothing here concerns attention heads; 0.0008 was the best row of 0.001–0.008 | Page, script, `data/` |
| E204 | “watch three classical coin spikes melt”; arcsine 1/(π√(4−x²)) | The axis cut the spikes to equal height, hiding their 1:2:1 weights; the plotted sum (A+B)/√2 has density 1/(π√(2−x²)) | Page |
| E205 | One curve for all K ≥ 3 | It was the semicircle, the K → ∞ limit. The law for each K is now drawn | Page, script |
| E206 | “rotated ±1 matrices” at in-between ψ | The summands were mixtures without eigenvalues ±1. Their eigenvectors are now rotated partway, so each stays ±1; in-between values still have no law of their own | Page |

### Lab 53 (modular j and Sato–Tate)

The j picture, the special integer values, the computed τ(n), Deligne’s bound and the semicircle fit are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E207 | “Δ(τ) = η²⁴” and “E₄(τ)” colourings | Both coloured the value at the reduced point τ₀. They are weight 12 and 4 forms, so away from the fundamental domain that is a different function (at 0.32+0.42i, Δ is 0.165, not 0.000077). The factor (cτ+d)ᵏ is now applied and shown | Page, script |
| E208 | Script: “modular invariance verified” | The evaluator moved both points to the same place first, so the test could not fail. It now uses the series at each point | Script |
| E209 | “KS = 0.0156”; “exact same semicircle law” for primes and random matrices | The Kolmogorov–Smirnov distance is 0.0160; the primes follow the semicircle only as p grows, and nothing random is involved. Also: d = −163 showed a spurious imaginary part, and Deligne’s proof is 1974, the medal 1978 | Page, script, `data/` |

### Lab 54 (contextuality and magic states)

The square, the 8/9 classical limit, the quantum strategy winning every time, the witness 6 against 4, and the 15→1 error map with its 14.15% threshold are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E210 | The 15→1 protocol shown distilling the state on the (1,1,1) axis | That family uses the 5-qubit code. The 15-qubit code takes T\|+⟩ (edge axis), now drawn | Page, script |
| E211 | “Bound magic” between 14.15% and 21.13%; classically simulable above 21.13% | For these inputs the octahedron is reached at 14.64%; in the window below, other protocols work (Reichardt 2005) | Page, script |
| E212 | “Contextuality outside the Stabilizer Octahedron fuels universal quantum computing” | The square itself uses only stabilizer states and Pauli measurements, so for qubits contextuality is not that marker. The tabs are now said to be separate | Page |
| E213 | Quantum win rate 100% and “WIN!” | The page chose Bob’s answer to match Alice’s, so it could not lose. Probabilities are now computed from the Bell pairs, with Bob measuring the transposes (with the labelled observables: 5/9) | Page, script |

### Lab 55 (renormalization group flow)

The percolation rule and its exponent, the computed fixed point and eigenvalues of the two-coupling map, and the block-spin behaviour above, below and at T_c are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E214 | “Exact” percolation and two-coupling renormalization | Both are approximations; the map puts the critical coupling at K₂ = 0 at 0.244 (exact 0.275). Said, and the fixed point and eigenvalues are now computed on the page | Page, script, `data/` |
| E215 | “irrelevant couplings vanish by 121× per step”; any K₂ collapses onto “the exact same” curve | K₂ goes to −0.007, not zero; what shrinks 121× is the offset in one direction near the fixed point. The collapse is partly built in (the new K₂ ignores the old), and is only approximate | Page |
| E216 | At T_c “fractal clusters are scale-invariant”; “C(T_c)=0.708” from blocking | One picture is noisy. The chart now averages: C stays roughly level while the magnetization creeps up; 0.708 is the value before blocking. The two tabs use different lattices | Page, `data/` |

### Lab 56 (Kerr black hole)

The local energy split with E_B < 0, the gain (√(2/r₀) − 1)/2, the area increase, the 29.29% limit, the photon orbits and the shadow outline are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E217 | A gain at any r₀ inside the ergosphere | The orbits often do not exist: below the marginally bound radius the particle cannot arrive, and further in photon A falls in. This construction needs a > 0.828. The page now says which case each setting is | Page, script |
| E218 | “+18.4% gain” at a = 0.998, r₀ = 1.07 | No such orbits (r_mb = 1.09). The largest at that spin is 17.7%; the quoted error 8.9e−16 belonged to another row | Page, script, `data/` |
| E219 | Drawn trajectories; “Doppler Boosted”; “frame-dragging exceeds c” | The paths were hand-drawn curves (now computed geodesics); no emission or Doppler shift was computed; the accurate statement is that nothing there can stand still | Page |

### Lab 57 (Schrödinger bridge)

The Cole–Hopf linearisation, the Gaussian bridge formula, the W₂² limit and the steered walkers finding both slits are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E220 | Bridge cost against the “exact W₂² floor” | For Asymmetric Merge the solver had not converged and showed costs below the floor (1.74, and 1.58 in the chart, against 1.81). It now runs until the marginals match; the floor is the exact optimal cost on the grid | Page, script |
| E221 | ε = 0.02 gives “exact non-crossing” transport lines with “zero excess entropy”; “Diffusion Models = Schrödinger Bridges” | About 5% of path pairs are still out of order (now shown) and the cost is still above W₂². The models are related, not equal | Page |
| E222 | “vs ~0% uncontrolled” | Fixed text: with the target moved near the start, unsteered walkers do arrive. Both rates are now computed for the arena in view | Page |
| E223 | Steered walkers threading “smoothly”; “to 1.4e-7” | Some were lost to coarse time steps (now smaller), and at low noise the pull is weak. 1.4e-7 was the best row of rows up to 3.8e-7 | Page, `data/` |

### Lab 58 (spin glasses and random 3-SAT)

The frustrated squares and their gauge invariance, the 19 stable states of the 16-spin sample, and the fall in P(SAT) with a rise in search effort near the threshold are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E224 | “Parisi RSB” for the 2D anneal and the 16-spin sample | The 2D model is believed to have no spin-glass phase above zero temperature; at 16 spins the stable states are less ultrametric than random ones. Nothing shows replica symmetry breaking | Page, script, `data/` |
| E225 | Unsatisfied bonds are the “irreducible conflict” | They count the present thermal state (above zero even with no frustration) | Page |
| E226 | “4.3× peak”; search “explodes”; “NP-HARD PEAK”; “NP-Hardness = Spin-Glass Freezing” | The rise in mean nodes is 2.3× (about 2× on the page); 4.3× compared a 90th percentile. NP-hardness is about worst cases | Page, `data/` |
| E227 | Script: WalkSAT jamming; N = 28, 80 formulas | There is no WalkSAT; the code uses N = 44 and 40 formulas | Script |

### Lab 59 (high-dimensional geometry)

The volume peak at d = 5, the inner sphere radius, the 1% skin, the 1/√d cosines and the Johnson–Lindenstrauss behaviour are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E228 | “V_d < 1e-180” for d above 250 | At d = 255 to 289 it is larger than that. The volume is now computed in logarithms | Page |
| E229 | “95% within 90° ± x” | A large-d approximation (±90° shown at d = 2, exact ±85.5°). Now the exact band | Page |
| E230 | “std 0.06248 vs 0.06250”; “Exact theory” | One lucky draw: single draws give 0.050–0.073. 1/√(2k) is a large-k value | Page, script, `data/` |
| E231 | “Why LLM Superposition works”; all volume “retreats”, distances “survive”; the sphere picture | A suggested reason, not a demonstration; the skin share and distances are statements in the limit or approximations; the picture is a schematic | Page |

### Lab 60 (Josephson junctions and SQUID)

The SQUID interference law and screened curves, the hysteresis and the existence of quantized Shapiro steps are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E232 | ⟨V⟩/Ω readouts and “Step n=1!”; “Exact √(i²−1)” | The average covered 4.58 drive periods and was read at a neighbouring bias: the n = 1 plateau showed 0.955–0.980 and the preset 0.941 instead of 0.980. Now whole periods, at the bias shown | Page |
| E233 | Tilted washboard | The slope was capped far below the true value and the energy was drawn upside down, so the ball appeared to climb. Drawn with the true total current | Page |
| E234 | “n=1,2 to 5.1e−4” | n = 2 was 1.1e−3, for other drive settings than the page’s. Script now uses the page’s settings | Script, `data/` |
| E235 | “Identically to a double-slit”; “Fluxoid winding”; “defining the Volt worldwide” | A double slit follows cos², not \|cos\|; n is the nearest whole number of flux quanta; Josephson arrays realise the volt | Page |

### Lab 61 (rotary positions, induction head, sparse autoencoder)

The relative-position identity, the induction circuit copying every time, its sharp loss when the first head is removed, and the in-browser autoencoder finding all 8 directions are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E236 | Slow clocks pass 90° “around Δ ≈ 2,000 (K turns negative!)”; “1M context” buttons | K first turns negative at 725, from the middle bands; the slowest clock reaches 90° near 11,800. No long-context performance is shown. Both distances are now computed | Page, script |
| E237 | Ablation: copying “collapses to random chance” | [B] stays the top answer about 20–25% of the time on the page (19% in the script), above chance, because it is in the context. The circuit’s weights are set by hand | Page, script, `data/` |
| E238 | “Bright diagonal = monosemantic”; 8 of 8 recovered | The diagonal is bright by choice of atom; 12 untrained random atoms already “recover” about 5.4 of 8; each sample has one feature | Page |
| E239 | Script: 16/16 recovered, R² > 0.98, ablation ~6% | One seed: 8 to 16 across nine; R² about 0.91; ablation 19% | Script, `data/` |

### Lab 62 (scaling laws, double descent, edge of stability)

The optimum of the fitted Chinchilla formula, the double-descent risk curves and their ridge version, the live Hessian eigenvalue, and sharpness holding near 2/η at η = 0.2 are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E240 | “Halve η” and λ_max “immediately climb to the new 4/η ceiling” | It rose from 10.6 to 14.3 over 750 steps, with a ceiling of 20 (script: 0.86 of it) | Page, script |
| E241 | Sharpness “rides right along the wall”; badge “climbing to 2/η” | True at η = 0.2; at 0.125 and 0.1 it later sits at 0.87 and 0.81 of the line. The badge now reads the recent curve. Not every seed behaves alike | Page, script, `data/` |
| E242 | “21.4× ridge suppression” at γ = 0.98; “1.50% error” | The figure came from γ = 1.02; theory gives 18× at 0.98; the average leaves out the points next to γ = 1 | Script, `data/` |
| E243 | “SVD Monte Carlo”; “Llama-3 Overtrain”; “Exact KKT” | No SVD is used, and points above the chart were not drawn; no Llama-3 allocation is modelled; the optimum is exact only for the fitted formula | Page |

### Lab 63 (HiPPO memory, state-space duality, best-of-k and GRPO)

The HiPPO-LegS reconstruction (R² = 0.9994 from 32 numbers on a smooth signal), the equality of the gated recurrence with 1-semiseparable masked attention (6.66e-15) and the best-of-k values with a checker are right and kept.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E244 | A “Majority Vote (No Verifier)” curve | It was a typed exponential. A vote depends on how wrong answers cluster: with all alike it falls from 25% to 13% at k = 64, with all different it rises to 91%. Both are now computed. Best of k is exactly k/(k+3) | Page, script |
| E245 | Gold columns are the “Salient Write Gate” | A token’s own gate never reached its column, so a large Δ only erased older columns. The input is now weighted by (1 − a), as the copy demo already did, so a marked token is written and older ones erased. The “fixed gate” mode also used a large gate on the target, and two different fixed values | Page, script |
| E246 | “18.5×” (page 18×) cleaner selective copy; “vs exponential decay” | The gate was set by hand from the target’s position. No single fixed gate can keep more than 0.005 of a value 77 steps back. No decay-based reconstruction is computed; the shaded envelope used 0.975 against 0.97 in the text | Page, script, `data/` |
| E247 | “Beats 10× Large”; GRPO lifts accuracy “to >90%” with “emergent” CoT elongation and an “Aha” shift | Two chosen difficulty spreads, no model or size; the crossing is at k = 6. The training is a five-armed bandit (83–95% over seeds). Length grows only because longer arms were given higher success rates; with the rates swapped it falls to about 17 tokens, which a new button shows | Page, script, `data/` |

### Lab 64 (vowels, word spaces and byte-pair encoding)

The vowel-deletion arithmetic on the word lists, the exact counting of divisions, byte-pair encoding as run, and the remark that Greek writers used Phoenician letters for guttural sounds as vowels are kept.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E248 | The Hamlet line has 29,286 “valid dictionary parses” (the page showed 119,168) | Both counted fragments and non-words. With real words only there are 6, with fragments 4,032; a button now shows both. The listed “competing parses” did not spell the string; they are now computed | Page, script, `data/` |
| E249 | Hebrew keeps 90.4% and English 55.4% of word identity, so Semitic can drop vowels and Greek could not | The lists were hand-built. 208 ordinary English words keep 90.5%, as much as the Hebrew list; that list is now shown beside them. Hebrew y (a consonant) is no longer deleted (91.5%); one non-word was removed | Page, script, `data/` |
| E250 | “Exact” case entropy 1.00 → 0.00 bit; the case toggle shows the same manuscript | Typed, not computed, and removed. The Sonnet preset changed its words with the toggle | Page, script |
| E251 | A lineage Phoenician → Hebrew square → Greek Α; Roman inscriptions had “NO spaces” | Greek comes from Phoenician directly; the square script is a separate branch. Roman inscriptions often separated words with points (stated from general knowledge, not checked against a source) | Page |
| E252 | BPE 2.45× and −32.3%, “rate–distortion”, Hebrew lower fertility | The page’s text gives 2.30×; the coding is lossless; counting the merge list leaves no net gain; the texts differ, so languages are not compared. The slider now stops when no pair repeats | Page, script, `data/` |

### Lab 65 (gematria, equal sums, letter pairs and verb patterns)

The letter values and classical equalities, Archimedes’ 10⁶³, N_eff = 417.6 for the letter model, and the 231 pairs with their grouping and spectrum are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E253 | “Just 24 random words already exceed a 50% chance” of a shared sum, in 1,597 bins | At 24 the exact chance is 48.6%; 25 are needed. Only 976 sums can occur. The “words” are random letter strings with typed frequencies. The page now computes the chance exactly instead of by an approximation | Page, script, `data/` |
| E254 | Greek “Digital Root” of ΑΛΗΘΕΙΑ shown as 28; Atbash “f(f(w)) ≡ w exact” | The digital root of 64 is 1; 28 is the sum of the reduced letters, now labelled so. Atbash is exact only on the 22 base letters | Page, script, `data/` |
| E255 | Hitpa’el of ז-כ-ר shown as התזכר; 67,914 root × pattern slots | The standard form moves the ת and turns it into ד (הזדכר, from general knowledge). The old count also forbade a repeated last pair, which Hebrew allows: 71,148 | Page, script, `data/` |
| E256 | Diophantus “turned final sigma into the first algebraic unknown”; ℵ₀ links the letter to set theory; Aleph “structurally” splits into 26 | The origin of the sign is debated; ℵ₀ is a choice of symbol; the split is a traditional reading | Page |

### Lab 66 (word-form tree, Great Vowel Shift, Shakespeare word counts)

Neighbor joining on the spelling distances (German with English, the Romance languages together), the vowel distances that follow from the typed positions (460 Hz mean, meat/meet 175 → 0 Hz) and the Heaps fit are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E257 | A PIE-rooted phylogeny of “20 Swadesh cognates”, Latin as ancestor | Several rows are not cognates; spelling is compared, not sound; the tree is unrooted and Latin is a leaf. German+English survives all 500 resamples of the words, the four modern Romance languages about 3 in 5 | Page, script, `data/` |
| E258 | “Latin pedis … undergoes *p→f and *d→t to produce native English foot”; “61.9% French compression” | English foot does not come from Latin; both come from an older form (from general knowledge). The percentage used wrong sound counts (43% with corrected ones, on four chosen words) and is dropped from the app | Page, script, `data/` |
| E259 | At 1400 the rhyme cards showed 1600 sounds and “reason = raisin!”; prove/love “exact”; the drift was typed | The cards now apply only around 1600; the mean is computed from the typed points | Page |
| E260 | Zipf chart names “the” (35) as the top word; R² = 0.9975 as a finding; 1.85×; “Menzerath–Altmann split” | The top word is “and” (27). Shuffled words fit as well. The eight pairs shown give 1.69×. That law concerns something else | Page, script, `data/` |

### Lab 67 (toy geometry of meaning)

The orthogonal Procrustes fit (8/8 held-out points, ‖WᵀW−I‖ ≤ 4.2e-15) on its synthetic data and the tail law of the Zipf series (slope 0.348 at α = 1.35) are right and kept.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E261 | Hebrew, Greek and Latin concept clouds rotated onto English (“how an LLM sees language”) | No language data: copies of one hand-made cloud, so the shared shape is built in. On the page the three buttons used the same points and changed only labels; each now has its own rotation and noise, and a button feeds wrong pairs, which gives 0/8 | Page, script, `data/` |
| E262 | Attention collapses entropy “>98%” | 94.4%. Nothing is learned and the context words are not read: the added vectors are placed at the chosen sense. An empty context now leaves the senses equal | Page, script, `data/` |
| E263 | “Analogy Cosine = 0.991” | Static text, and the arrows are drawn parallel by hand. In the script the offset is added by construction | Page, script |
| E264 | Zipf’s law “sets” and “directly generates” the Chinchilla exponent; “exact … theorem” | The series result needs the assumption that excess loss is the uncovered frequency, and α = 1.35 was chosen to give 0.35 | Page, script, `data/` |

### Lab 68 (Hodgkin–Huxley, FitzHugh–Nagumo and the cable)

The 1952 equations and the threshold (−59.9 vs +37.2 mV), the 5 ms refractory block, FitzHugh–Nagumo’s first Hopf point (0.3313), the 12.26 m/s cable speed at 6.3 °C, its √diameter scaling and head-on annihilation are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E265 | “68.3 Hz Type-II Hopf onset” | 68.3 Hz is the rate at I = 10. A held step first gives repeated firing near I = 6.3, at about 51 Hz; rest becomes unstable near 9.8 | Page, script, `data/` |
| E266 | “Depol. Block (1.15)” | At 1.15 the model oscillates; block starts at I = 1.419, which was above the slider. The slider now reaches 1.6 and the preset is 1.50 | Page, script |
| E267 | Conduction speed 122.2 m/s after Clear then Collision; a typed 12.3 shown before any spike; clicks on the phase plane started elsewhere | Two different spikes were timed as one. Speed is now shown only for a single spike launched into a resting axon, and the click position allows for the plot margins | Page, script |
| E268 | TTX gives “passive” decay; “Exact RK4” | The K⁺ channels still respond to voltage; the integration is numerical. The 18.5 °C speed in the script is now computed (18.6 m/s) rather than printed | Page, script |

### Lab 69 (toy protein folding and Levinthal’s paradox)

The 15,037 shapes, the single lowest shape of HPHPHPHPHHPH (E = −5), the 36 of the contrast sequence, T = 0.285–0.287 and 0.322–0.323 from the enumeration, and the 1.63e27-year and 97.3 μs figures are right and kept.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E269 | “Exact” level counts typed into the page (9850, 3790, 1098, 263, 35, 1) | The counts are 9824, 3700, 1218, 270, 24, 1, so occupancy and specific heat were wrong. The page now enumerates the shapes itself, for both sequences | Page, script |
| E270 | A spin-glass landscape with five dots for “36 traps”, beside the other sequence’s numbers | It was drawn by hand. Both sequences now use the same computed picture and their own numbers | Page, script |
| E271 | The unique-fold sequence was “discovered”; r(Q,E) marks the funnel | It was picked: 18 of 792 sequences with seven H beads have one lowest shape. The correlation does not separate the two sequences | Page, script, `data/` |
| E272 | A bias gives a 5.3×10³⁸ speedup; “less than a single hydrogen bond” | That divided two different models. Within Zwanzig’s model ε = 0 takes 8.2e24 years and ε = 2 takes 97.3 μs. The hydrogen-bond remark is removed | Page, script, `data/` |

### Lab 70 (Turing patterns and Eigen’s error threshold)

Re λ(0) = −0.100, d_c = 8.568, the unstable band and k* = 0.486, the Gray–Scott patterns and the Eigen figures (q_c = 0.1087, 49.4% → 0.0003%) are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E273 | An “emergent” 1D Turing wave | It was a drawn cosine with a typed amplitude. The page now simulates the equations on a line: flat below d_c, a standing pattern above it (wavelength 11.6 at ratio 20) | Page, script |
| E274 | The 2D FFT “matches” k* with 0.494 | One seed. Seeds 70–75 give 0.49 to 0.55, with wavenumber steps of about 0.17 | Script, `data/` |
| E275 | An activator–inhibitor pair; Gray–Scott patterns as Turing’s instability | Schnakenberg is activator–substrate; the Gray–Scott background is stable and its patterns grow from painted patches | Page |
| E276 | “RNA Virus Edge (q = 0.10)”; the threshold “explains why DNA error correction had to evolve” | A one-peak toy of about 20 sites; real per-base error rates are far smaller (from general knowledge). The claims are now stated as ideas it has motivated | Page |

### Lab 71 (Busy Beaver, a toy halting probability and description length)

The step champions for 1–5 states, the 1,093 programs, the Kraft sum 0.8665, Ω₁₄ = 0.780579 with 328 loops, and π’s H = 1.00 with a short rule are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E277 | “Σ(3) = 5” | 5 is what the 3-state step champion leaves; Σ(3) = 6, reached by another machine (now run by the script) | Page, script |
| E278 | The toy machine’s Ω is “Martin-Löf random” and approached “uncomputably slowly” | Halting is decidable for this one-counter machine, so its Ω is computable; no halter needs more than 7 steps. The page now decides every program | Page, script, `data/` |
| E279 | “True K(x)” of 12, 16, 40, 120 and 2,048 bits; random bits as “Chaitin Ω”, “incompressible” | K cannot be computed and the numbers were typed. The random bits are pseudo-random, not Ω. Counting gives at least 99.8% (not 99.90%) incompressible by 10 bits or more | Page, script |
| E280 | The “π paradox” shows why K is uncomputable; the header runs BB(5) | π only shows that symbol statistics miss short rules. “Run To Halt” now runs the 5-state champion for all 47,176,870 steps | Page, script |

### Lab 72 (Yoneda, string diagrams, adjunctions and monads)

The Yoneda counts (3 of 324 and 3 of 27), the naturality squares, the interchange, snake, trace and Yang–Baxter identities, the Galois checks and the monad laws are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E281 | “3 / N” typed; “See why 321 of 324 maps fail!” on every preset | The page now counts the natural families itself and the note follows the preset (24 of 27 on ℤ₃) | Page, script |
| E282 | “TRIANGLE IDENTITIES = 0.00e+00”, “‖Uncurry(Curry f) − f‖ = 0”, unit-law ticks | These were typed. The page now builds the matrices and checks the lists | Page, script |
| E283 | Teleportation transmits with “fidelity = 1.000000”; deforming keeps contractions invariant; Eckmann–Hilton | The snake identity is one Bell outcome (probability 1/4); the slider moves only the drawing; the interchange law is functoriality of ⊗ | Page, script, `data/` |
| E284 | Loop value −1/φ “connects directly to Fibonacci anyons”; meaning in an LLM “just as” Yoneda | Fibonacci anyons have +φ; −1/φ is its conjugate. The language comparison is an analogy | Page, `data/` |

### Lab 73 (λ-calculus, Curry–Howard and homotopy type theory)

All the reduction counts (6, 7, 16, 21 against 14, 123 in S and K, 3,873 for the factorial), the typed terms, the two-world model against Peirce’s law and π₁(S¹) ≅ ℤ are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E285 | “INHABITED · TYPE-CHECKED ✓” | The page has no type checker; the script does | Page |
| E286 | Every Hilbert-style intuitionistic proof becomes S and K; Peirce “requires a Boolean topos” | The first holds for the implication-only fragment; Peirce holds in any Boolean algebra | Page |
| E287 | The helix shows the lifted endpoint m + n | Dots were drawn only from −4 to 4, so 20 of 81 settings had none and long paths left the canvas. The helix now runs from −8 to 8 | Page, script |
| E288 | π₁(S¹) ≅ ℤ “purely inside type theory”; “BOUNDARY ERR = 0.00e+00”; one example as Church–Rosser | The proof uses univalence; the boundary figure was typed; one term illustrates the theorem | Page, script |

### Lab 74 (ordinals, the hydra, Goodstein and Ramsey)

The battle lengths (3, 11, 23 chops), the strict fall of the ordinals, the Goodstein terms, R(3,3) = 6, the Paley colouring on 17 points, W(2,3) = 9 and the unprovability theorems are right and kept.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E289 | Growth when the chopped head’s “parent has a grandparent”; n copies | The rule applies when the head has a grandparent; copies are capped at 18 and Auto-Slay takes the leftmost head | Page |
| E290 | A dashed “parallel ordinal” curve | It was a straight ramp unrelated to the ordinals. It is removed; the page now compares each ordinal with the one before | Page, script |
| E291 | The graph on 17 points is “proving R(4,4) = 18” | A colouring gives R(4,4) ≥ 18 only; equality needs a separate upper bound | Page, script |
| E292 | “K₃ FORCED” on five points; typed counts | Twelve colourings of K₅ have no one-colour triangle. The counts (32,768, 1,024, 2,380) are now made by the page | Page, script |

### Lab 75 (Dee’s Monas, the Sigillum and Enochian)

The heptagon cubic and diagonal identity, C(10,5) = 252, the Enochian counts (H₁ = 4.074, H(X₂|X₁) = 3.371, 39.5% vowels) are right and kept.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E293 | All seven planetary signs emerge (“7/7 verified”), in a “1:2:3” construction | The test could not fail; the proportions were not 1:2:3; the crescent was drawn inside the circle, hiding Mercury. Sun, Moon, Mercury and Venus can now be read off; Mars, Jupiter and Saturn are marked as parts only. Theorem numbers without a source are removed | Page, script, `data/` |
| E294 | Wrapped diagonals “partition all 49 cells” as Dee’s design | Wrapped diagonals partition any square table | Page, script |
| E295 | The statistics “prove” the text is not random; “Zipfian”; a “natural language band” | Shuffled letters already give 3.65 bits, so 0.28 bits are due to order; the Zipf exponent is 0.31; the shaded band was set by hand | Page, script |
| E296 | Fingerprint closest to Early Modern English and Latin, between them and glossolalia | The script’s own distances put the random text closest; no glossolalia sample exists | Page, script |

### Lab 76 (I Ching hypercube and the Tree of Life)

The Q₆ spectrum, the King Wen pairing (28 reversals, 4 complements), the Gray-code and binary-order distances, λ₂ = 1.2805, Tiphareth first on all four centralities and the casting odds are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E297 | A “Petrie projection” showing 64 hexagrams to click | It put them on 49 points, hiding 15. A different projection now keeps all 64 apart | Page, script |
| E298 | Node “spectral telemetry” and Fiedler colouring | Typed, and wrong for 9 of 10 nodes. All are now computed from the 22 paths | Page, script |
| E299 | A “pillar antisymmetric mode” among the standing waves | The typed vector was not an eigenvector. The lowest antisymmetric eigenvector (λ = 3.753) is shown | Page, script |
| E300 | p = 8.9×10⁻⁴⁵ without qualification | It is the chance under a random order of a rule chosen after seeing it | Page, `data/` |

### Lab 77 (Metatron’s cube, 24-cell, Flower of Life and Sri Yantra)

The 13 circles and 78 lines, the cube, octahedron and star-tetrahedron fits, the icosahedron’s need for φ, the 24-cell figures, the vesica area and the junction coincidences are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E301 | “EXACT ICOSAHEDRON” over the highlighted figure | Only part of the icosahedron’s 30 edges were drawn. All 30 are now | Page, script |
| E302 | Metatron’s cube as the D₄/F₄ 24-cell; vesica triangles “of height √3” | The 24-cell’s 13-point shadow has ratio √3 with a twist, a different figure; each triangle has height (√3/2)R | Page |
| E303 | “Bindu centred”; “V−E+F = 2” and typed “<10⁻¹⁴” as checks | The point is inside the small triangle, off its centre; Euler’s formula does not test the junctions; the integral error is now computed | Page, script, `data/` |
| E304 | The junctions “famously hard”, solved to 5.55e-17 | Each junction is defined as an intersection, so zero error is automatic | Page, `data/` |

### Lab 78 (Kepler, girih shapes and Llull’s wheels)

The speed ratios and intervals (Earth 16:15 to 0.23%, Saturn 5:4 to 0.31%), the solids’ sphere ratios, the five girih areas and Llull’s 36 pairs and 84 triples are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E305 | A “Darb-i Imam rosette” with an “exact edge-to-edge fit” | All ten surrounding tiles were turned 18°, too small and overlapping. It is now a decagon ringed by ten pentagons, which fit exactly, and is not called a copy of any building | Page, script |
| E306 | “Golden strapwork”, “Robinson triangulation”, φ² as the girih inflation; “proved” aperiodic | The lines are decoration and spokes; no girih substitution is computed; a finite patch cannot prove a pattern never repeats | Page, script, `data/` |
| E307 | Kepler’s model within 5.5–17.4%; every interval matched “within” | Those compare mean distances; Kepler’s shells had thickness (tetrahedron 1.0%, octahedron 12.5%). Mercury and Mars miss their intervals by 71 and 53 cents | Page, script, `data/` |
| E308 | 3×C(9,3) = 252 “cyclic triads” (= Dee); wheels “directly inspiring” Turing machines and token synthesis | Nine letters give 168 cyclic triples and 729 wheel settings; Leibniz studied Llull, the later links are not supported | Page, script, `data/` |

### Lab 79 (digit reversal, palindromes and 252)

The 12 × 21 = 252 result, the carry-free rule, the 1089 and 9801 identities, the pentagon angles, the tau values, the reverse-and-add counts (987 of 1,000; 24 steps at 89) and the base-2 theorem are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E309 | “NO (carry breaks mirror)” beside “PALINDROME” | Carry-free is enough, not necessary: in base 8, (3,3), (3,6) and (4,7) carry and are still palindromes | Page, script |
| E310 | “Six-way” convergence on 252; τ(2) as the 4D kissing number | Five rows are listed and they are coincidences, as is the 24 | Page, `data/` |
| E311 | 196 “(LYCHREL!)”, “Diverges”; 89 as the record | Whether 196 reaches a palindrome is open; 24 steps is the most below 1,000 | Page, `data/` |
| E312 | The script “verifies the 4-step template” of the base-2 orbit | It did not. The pattern 10 1ⁿ⁺¹ 01 0ⁿ⁺¹ is now checked for n up to 40; “360 cases” was 450 | Script |

### Lab 80 (holography: Ryu–Takayanagi, a toy code and BTZ)

The geodesic lengths against the boundary formula (7.79e−12), the two-interval transition at 90°, the five-qubit tensor’s 20 cuts and 10 recoveries, Δθ* = 307.7°, and the 3+1-D loop-gravity value γ = 0.237533 are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E313 | Mutual information “jumps”; a “discontinuous” transition | It is continuous. What switches is the minimal surface, and with it the slope | Page, script |
| E314 | Loop-gravity spin punctures on the BTZ horizon with its area | BTZ is 2+1-dimensional; that area spectrum is 3+1-dimensional. The spins are moved to a separate panel; the other state counting (γ = 0.274) is mentioned | Page, script, `data/` |
| E315 | The centre survives 55% erasure | One chosen pattern does; a 30% pattern already stops the reconstruction rule. Six tensors, not the infinite code | Page, script, `data/` |
| E316 | A “mathematical theorem” that bulk points emerge; script formulae with multiplicity 2j+1 and 32 points | AdS/CFT is a conjecture; the code uses multiplicity 2 and 64 points. The black-hole picture is marked schematic | Page, script |

### Lab 81 (Chladni figures, drum modes and sums of waves)

The degenerate mixing at fixed frequency, u+ ⊥ u−, the Bessel zeros and overtone ratios, and the Weyl count 55 against 56.17 are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E317 | A live “Nodal Domains” count and “2× / unique” degeneracy | The 60×60 count was low for (2,5)−, (4,7)+, (1,4)+ and (3,8)−; degeneracy was typed from m = n, though (5,5) shares its frequency with (1,7), (7,1). m = n at α = −45° is u ≡ 0. All are now computed; counts that differ between two grids are shown as a range | Page, script |
| E318 | A “Chladni plate” with grains on “exact Helmholtz nodal lines” | These are membrane modes with free edges; a stiff plate obeys a fourth-order equation. The sand rule builds the collection in. The central bolt drawing, which had no counterpart in the model, is removed | Page, script, `data/` |
| E319 | “Faraday” quasicrystals “mathematically identical” to Penrose and girih diffraction | N cosines have only N or 2N Fourier spots and no water dynamics. N = 5, 7, 8, 12 are quasiperiodic. For even N the phase slider only rescales the picture (blank at 90°) | Page, script, `data/` |
| E320 | Typed residuals (3.64e−16, 3.87e−16, 1.37e−14) as verification; “gold” drum curves as exact nodal lines | Both Laplacians were written as −k² times the same terms, so the test could not fail; it is now a finite-difference test. The gold marked small values (a solid disc for (5,2)); exact circles and diameters are now drawn | Page, script, `data/` |

### Lab 82 (tuning, commas and the Tonnetz)

The comma values, the continued fraction, the 53-TET errors, the torus count, the P/L/R group and cycles, λ₂ = 3−√5 and the six roughness valleys are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E321 | 19-TET and 31-TET “CF Champion ✓” | Neither is a convergent, and neither improves the best fifth; they have better thirds. The marked set is now computed (5, 12, 41, 53) | Page, script |
| E322 | “Western harmony lives on a 2-torus” | The lattice closes only when commas are set to zero (12-tone equal temperament). Said so | Page, `data/` |
| E323 | Valleys are “zero partial beating” and “prove” Sethares’s “theorem” | D is not zero there (0.17 at the fifth, 2.65 times less than at √2). A fitted model illustrating an observation | Page, `data/` |
| E324 | A stored “Harmonic Shift max 0.0004” shown for every timbre; a stretched octave at 2.27 off the plot; rounded preset ratios | Valleys are computed per timbre, the plot reaches 2.4, presets use exact ratios, and the 6× magnified spiral gap says so | Page |

### Lab 83 (time-frequency boxes, D4 and scattering)

The uncertainty bound with Gaussian equality, Hann 0.5131, Laplace 0.7071, the D4 orthonormality and vanishing moments, the 2.79× on the burst signal, exact shift invariance and Mallat’s stability theorem are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E325 | “Equal-area Heisenberg cells” | Fixed screen rectangles with unequal areas on a logarithmic axis. They are now computed from the filters, all 2σ_t × 2σ_f = 1/π | Page, script |
| E326 | Boxcar product 8.876; Laplace 0.7083 | The boxcar product diverges (the number was the grid); Laplace is 1/√2 = 0.7071 | Page, script, `data/` |
| E327 | “D4 beats FFT” (also shown when it lost) | True for the burst signal at most budgets; at K = 31 Fourier is better on two of the other signals. The badge now says which wins | Page, `data/` |
| E328 | “58.6% → 3.9%, 15×”, “> 55% error”, “why deep CNNs outperform raw FFT” | The page’s signal gives 34.8% and 3.7%, and |FFT| summed in the same bands gives 3.6%. The control is now shown; the claim about networks is removed. The 58.6% came from a different signal in the script | Page, script, `data/` |

### Lab 84 (phononic crystals, a negative-index model and an SSH chain)

The diatomic bands and Bragg gap, −100.7 dB through 12 ideal cells, the wall mode with 97.8% within ±3 sites, the double-negative window and n = −1 at ω = 1.2195 are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E329 | A “disorder-immune topological acoustic mode” | The pitch is fixed because all 41 resonators are given the same pitch and the length is odd; this holds for any couplings, with or without a wall. With on-site values set by the springs the wall mode sits at ω² = 1.39 and moves under disorder. A button now shows it | Page, script, `data/` |
| E330 | “No domain-wall mode” in the trivial preset; winding and badge chosen by k₁ < k₂ | The same pinned mode is there, at an end. Its place and the winding are now computed | Page, script |
| E331 | “Passband … 0.0%” above the optical branch; typed “Bloch Proof Err” and “Veselago Aberration” | It is a stop band. The first error is now computed; the second is replaced by the reflection per face | Page |
| E332 | “Strong negative n ≈ −2.3”; “matched … perfect double focus” | n = −3.38 there. At n = −1 only the index matches (impedance 0.74, about 2% reflected per face), and the picture is ray optics | Page, `data/` |

### Lab 85 (replicator flows and the spatial Prisoner’s Dilemma)

The Lyapunov identity, the Jacobian readouts, the invariant at ε = 0, the shared-payoff climb, the Hawk–Dove, Stag Hunt and Prisoner’s Dilemma results and Nowak–May’s kaleidoscope for 1.8 < b < 2 are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E333 | Retaliators drive Hawks extinct; “Retaliator ESS ✓” | The Hawk–Dove 50/50 mix stays stable (two of the three orbits drawn end there). Pure Retaliator ties with Dove and is not an ESS. Where each orbit ends is now computed | Page, script, `data/` |
| E334 | A typed “Fisher Proof Err 2.30e−15” on games where the law does not apply; the Prisoner’s Dilemma called asymmetric | The gap is computed live and is large when payoffs are not shared. The Dilemma is a symmetric game with A ≠ Aᵀ | Page |
| E335 | “Defector Takeover” for b > 2; “Chaotic Kaleidoscope” at 2.00 | From a single Defector at 2.15 most Cooperators survive; the labels now give ranges only | Page, script |
| E336 | “48×48 … 26.0%”, “kaleidoscope 61.5%” | The page grid is 51×51 (about 32% from a random mix at 1.85); 61.5% was one passing generation | `data/` |

### Lab 86 (random community matrices and Lotka–Volterra webs)

The eigenvalue solver, May’s disc, the Allesina–Tang ellipse and its 1/(1+ρ) bound, the single-draw values and the two-species invariant are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E337 | A plot of “Stability Probability” | It drew a typed logistic formula. The shares are now sampled with the page’s solver (60 draws, S = 44) | Page, script |
| E338 | “Bunin persistent chaos … endless turnover” at σ_g = 3.2; badge “unique fixed point” up to 2.0 | With 24 species most webs at 3.2 settle (3 of 20 still moving at t = 600–720). The badge now reports the run, and says when abundances hit the cap. The threshold is written one way, σ_g = √2 | Page, script, `data/` |
| E339 | Allesina and Tang “solved the paradox” | Structure moves the bound; the 1/√S limit stays | Page |
| E340 | Typed drift 3.43e−12 and “100→0%”; orbits clamped into the window; eigenvalues outside the frame dropped | Drift and share are computed, orbits are clipped rather than bent, outliers are drawn on the frame | Page, script |

### Lab 87 (a model flock and two nematic defects)

The order–disorder change with noise, the ±½ windings, the disc force −ζπR for +½ and zero for −½ are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E341 | A “200-bird” flock that “breaks Mermin–Wagner” | The page runs 180 birds. Frozen birds order too at low noise (Φ ≈ 0.95 at η = 0.3), so order in this box does not show that motion causes it. The theorem concerns equilibrium; flocks are outside its assumptions. Low-noise runs also started already aligned; headings now start random | Page, script, `data/` |
| E342 | Fluctuation lines “∼N^0.80 (Toner–Tu)” and “∼N^0.50”; “Fano = 28.56× Poisson” as scaling | Two segments drawn at typed slopes; the 28.56 was one box size in one script run. The panel now plots ΔN against ⟨N⟩ from the running flock, with the exact curve for independent birds, and says it is no scaling test | Page, script, `data/` |
| E343 | “Verified” Φ(η) curve with a critical point at 2.6; “critical banding” | Typed points from other parameters; no η_c or bands were measured. The curve is now this page’s model (moving and frozen), checked by the script | Page, script |
| E344 | A vortex mill emerging from flocking | An added force pulls every bird to a ring, with walls. It can now be removed (mean rotation falls from about 0.72 to 0.16). The script’s own mill also needed birds started circling | Page, script, `data/` |
| E345 | Defects “self-propel” or are “immobile”; torus pairs “attract and annihilate”; N(+½) = N(−½) as a verification | The number is a net force on a disc (it grows with R), not a velocity. The torus is passive smoothing with no activity, and the equality holds for any periodic field. Typed error tiles are now computed | Page, script |

### Lab 88 (epidemics on contact networks)

The SIR first integral, the final-size equation, the herd threshold, the ordering of λ_max across the three graph types and the advantage of vaccinating hubs are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E346 | Hub vaccination drops R_eff “below 1” | At the starting sliders the estimate falls from about 8 to about 3.5. The wording now says so; a button runs 300 random outbreaks per strategy to test the effect | Page, script |
| E347 | An epidemic survives “iff” spreading exceeds 1/λ_max; “click any node to vaccinate or infect” | 1/λ_max is a mean-field estimate. Clicking only vaccinates or unvaccinates. The recovery slider now shows the chance per step it uses, and the small-world graph rewires each edge once, not twice | Page |
| E348 | Typed drift 3.10e−13; peak read from a run cut off at t = 54 | The drift is computed and the run continues until the epidemic fades | Page |
| E349 | “Verified” small-world curves and λ_max bars; “−58% path, 77% clustering”; “−61% vs −15%, 4.1×” | Curves and bars were typed, and the figures were single seeds. The page now averages 20 graphs: path 49%, clustering 87% at p = 0.05; hub removal −66%, random −16% | Page, script, `data/` |
| E350 | Scale-free λ_max → ∞ presented as shown | A limit result quoted for infinite networks; a 120-node graph does not show it | Page, script |

### Lab 89 (good and bad lattice bases, toy LWE and LLL)

LLL’s behaviour, the Babai comparison, decryption at σ = 1.5, the failure of naive elimination and the 9×9 attack are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E351 | “Security verdict: SAFE PQ ZONE” for the n = 16 key; “PQ safe” band; “Goldilocks” | Plain LLL recovers the whole secret. The page now runs that attack on its own key on request | Page, script, `data/` |
| E352 | At the default “H ≈ 0.015” and Babai fails “>98%” | At the default shear H ≈ 0.064; the failure rate is now computed on the page (about 96%) | Page, script |
| E353 | “Fibonacci (det = −1)”; LLL gives a “near-orthogonal” basis | The determinant’s sign alternates with k; the reduced hexagonal basis meets at 60° | Page, script |
| E354 | Typed bit-security bars (“ML-KEM-768 quantum ~2^186”, “128-bit PQ safe”), “Verified Python benchmarks”, LLL factor 1.0219ⁿ putting ML-KEM beyond reach | Nothing computed these. Replaced by measured success of this attack against n; security of real parameters is stated as a conjecture | Page, `data/` |

### Lab 90 (a toy STARK: quotient degree and FRI folding)

The exact division, the degree jump from 8 to 63 on tampering, the four folds and the script’s SHA-256 Merkle tree are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E355 | “43 queries < 2⁻¹²⁸”; “128-bit post-quantum soundness achieved” | Challenges are single elements of F_65537: a degree-63 word built for the right first challenge is accepted, about 1 in 65536, whatever the query count. The page now shows that word | Page, script, `data/` |
| E356 | The cascade checks degree ≤ 8 at rate 1/8 | Four folds to a constant accept every degree up to 15 (rate 1/4). A degree-12 test word was added | Page, script, `data/` |
| E357 | “60/60 collinearity checks” as verification; a degree-7 bound “forces 64/64” | The fold/line equality is an identity true for any word. The bound forces at least 57 of 64; all 64 differ in this instance | Page, script |
| E358 | A “6-hop Merkle path ✓” on the page; “164× faster”; “zero-knowledge” header | The page built no tree (the row was a non-cryptographic hash); the speed-up came from an assumed cost model; nothing here is zero-knowledge | Page |

### Lab 91 (BB84, E91 and key rates)

The intercept–resend error rate p/4, the 11.0% and 7.15% thresholds, S = 2√2·V and the curves are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E359 | “Any eavesdropper leaves an unmistakable 25% error scar”; “guaranteed by the laws of physics”, “unconditionally secure” | 25% is for intercept–resend of every photon; the security statements are asymptotic and assume a device model and an authenticated channel | Page, `data/` |
| E360 | Status “BB84 OK” between Q = 11% and 14.6% | The BB84-type rate is zero there too; the status now follows the rates | Page, script |
| E361 | “99.999% caught in 40 test bits”; verdicts from a few dozen bits | That is the chance of at least one error on a noiseless line; the 11% rule stops full interception about 98.4% of the time. The verdict now uses a 95% interval and can say “undecided” | Page, script |
| E362 | Secure “even if Eve built the detectors”; below S = 2 “Eve can spoof the key” | The device-independent bound assumes collective attacks and closed loopholes; at S ≤ 2 the Bell test certifies nothing. h₂(Q) is a bound on the best attack, not what the simulated Eve learns | Page, `data/` |

### Lab 92 (class numbers and the discriminant −163)

The census of nine class-number-one fields, the class groups, the prime run for 41, j = −640320³ and the near-integer for −163 are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E363 | e^(π√7) = “4118.9999…”, e^(π√11) = “33511.9941…” | They are 4071.932… and 33506.143…; the table is now checked against 60-digit arithmetic | Page, script |
| E364 | Typed gaps and bars: gap 47.7 for −7, positive “digits of 9s” for −7 and −11, one 9 for −19 | The gap is 47.07; −log₁₀ of the gap is negative for −7 and −11; −19 has no 9 after the point | Page, script |
| E365 | Rabinowitsch stated with h(1 − 4A) = 1 alone; at A = 7 the page showed “h = 1” beside a broken run | 1 − 4A must also be a fundamental discriminant (−27 is not) | Page, script |
| E366 | e^(π√163) “ends in” twelve 9s; the near-integer “uniting” class field theory with the Monster | The twelve 9s follow the decimal point. The near-integer needs only integrality of j and a tiny q | Page, `data/` |
| E367 | “Exact cube c³ + 744” with c negative | The integer shown is \|c\|³ + 744 | Page |

### Lab 93 (2D turbulence)

The Taylor–Green benchmark, the conservation of energy and enstrophy without viscosity, the decaying run (k_E 7.59→3.12, energy kept far better than enstrophy) and Fjørtoft’s algebra are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E368 | A “VERIFIED 96×96 DNS SPECTRUM” | The points were drawn from the two typed slopes plus a hand-added bump. The tab now plots the script’s computed E(k) and fits it on the page | Page, script |
| E369 | The forced run “locks” slopes −1.791 and −2.888 (k⁻⁵/³, k⁻³) | One seed, energy still rising; other seeds give −1.59 to −1.81 and a shorter range gives −3.3. The measured fluxes do point the two predicted ways | Page, script, `data/` |
| E370 | Fjørtoft “proves” 2D turbulence “CANNOT cascade energy downscale” | It gives the split for three scales; scales 1, 12, 14 send 73% to the smaller one. The presets are not Fourier triads | Page |
| E371 | The live forced mode | Independent kicks to k and −k made the vorticity complex (imaginary part as large as the real part), spoiling E, Z and E(k). Kicks are now conjugate pairs | Page |
| E372 | Okubo–Weiss “cores 40.2%” as a sign of coherent vortices | A random-phase field has Q < 0 on about 42% of the area | Page, script, `data/` |
| E373 | 3D turbulence has one inviscid invariant | Energy and helicity; helicity has no fixed sign | Page |
| E374 | 2D flows invert energy “into Jupiter’s Great Red Spot” | The spot’s origin is not established and nothing here models it | Page |

Added: a control run with advection switched off, beside the live k_E.

### Lab 94 (black-hole horizons and evaporation)

The Kruskal diagram and its four regions, the free-fall times from 6M, the redshift laws, the Hawking temperature, the Planck integrals and M(t) are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E375 | “Approx Radius r” for the event P | The formula did not invert the Kruskal relation (3.17M shown for 2.37M). The radius is now exact | Page, script |
| E376 | A static “τ_hor = 14.83M · τ_sing = 16.32M” and paragraph; a clock rate √(1−2M/r) beside the falling astronaut | They held only at r₀=6, and that rate is a static clock’s. All now follow the slider; the falling rate is (1−2M/r)/√(1−2M/r₀) | Page, script |
| E377 | Distant time from a coarse sum; “Jump to r = 2M” | Closed form now; the button lands on 2M | Page, script |
| E378 | Evaporating diagram: Hawking rays, event P | Three rays ran past future null infinity and P could be put outside the spacetime. Past cone and constant-t curves, which the controls promised, are drawn | Page, script |
| E379 | “Exact Page Time 64.64%”, “S_BH = 50.0% S₀” as a fixed pill, “information returning”, “island phase” | 64.64% is when half the horizon entropy is gone in an assumed curve; with Page’s factor for real emission it is about 53.8%. Nothing computes islands or information | Page, script, `data/` |
| E380 | Every light ray at 45° | Radial rays; angles are suppressed | Page |
| E381 | Script “verifies” non-traversability, a 45° test and a first law | The first could not fail, the second was x − x, the third multiplied two typed expressions. Replaced; docstring τ_hor was 14.37, not 14.83 | Script |

### Lab 95 (Schwinger, Unruh, Casimir)

E_c, the WKB action πE_c/E, the Unruh temperature and wedge entropy, the ideal Casimir pressure and ζ(−1), ζ(−3) are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E382 | A plot labelled “log₁₀ Γ(E)” | It omitted the E² prefactor (a factor 400 between 0.1 and 2 E_c) | Page, script |
| E383 | Dirac-sea picture: field points along x, electron moves along x | The electron is pushed against the field; the axis now says the field points left. The drawn barrier width is now ∝ 1/E | Page, script |
| E384 | Animated pairs at typed rates; at 0.25 E_c they appeared 41% as often as at E_c | Appearances now follow the computed rate; the true ratio there is about 5×10⁻⁶ | Page, script |
| E385 | “E = E_c (Magnetar)”, a threshold, the vacuum “boils into plasma”, “every Feynman diagram order is zero” | Magnetars have super-critical magnetic fields; there is no threshold or plasma here; only the pair rate has no power series | Page |
| E386 | Casimir “−1.28 atm at 10 nm” as a measurable pressure | That is for perfect mirrors; a gold-like plasma model gives 8% of it (44% at 100 nm). Now computed and drawn | Page, script, `data/` |
| E387 | Hyperbola at small a; two, three or four “allowed” modes depending on d; “|α|²−|β|² = 1 ✓” | The hyperbola was clipped away below a = 0.44; every n is allowed at every d; the last is an identity, replaced by n̄(1) | Page, script |

### Lab 96 (lattice gauge theory)

Gauge invariance of loops, the exact 2D plaquette and area law, Wegner’s duality and the 3D transition near β≈0.7614 are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E388 | A “VERIFIED · \|ΔS\| = 0.00e+00” pill and readouts typed in; “links scrambled” estimated | ΔS, ΔW and the number of changed links are now measured after each transformation | Page, script |
| E389 | Flux tube breaking at 5.3 fm (preset 6.8 fm) | Lattice QCD finds about 1.25 fm (Bali et al. 2005). The tab is a drawing with that distance put in, and now says so | Page, script |
| E390 | A “VERIFIED 8×8×8” table | Typed constants, two points never computed. The table is now the script’s output | Page, script |
| E391 | Area law → perimeter law shown by W(2,2) | One loop size cannot separate them; the Creutz ratio χ(2,2) is now computed and plotted | Page, script |
| E392 | “Explains quark confinement from first principles”; “exact β_c” | Toy theories, no SU(3) and no proof; β_c rests on a numerical Ising value | Page |
| E393 | “0.03% plaquette error, χ(2,2) 0.0% error” | Each was taken at its better coupling; the other values are 0.52% and 8.9% | `data/` |

### Lab 97 (persistent homology)

The live 𝔽₂ homology, the preset Betti numbers, the 18-gon birth and death, the bottleneck distance and every checked case of d_B ≤ 2d_H are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E394 | “Stability verdict: PROVEN” | The page checks one sample; the proof is the theorem’s | Page |
| E395 | Stability for Rips diagrams credited to Cohen-Steiner, Edelsbrunner and Harer 2007 | That paper treats functions; the Rips form is due to Chazal et al. 2009. Points may also match to the diagonal | Page, script, `data/` |
| E396 | “Grow balls around each point to build” the Rips complex; “true shape of noisy data” | The Rips complex fills a triangle when its balls meet in pairs only; long bars being signal is a rule of thumb | Page |
| E397 | A legend for a shaded “plateau window”; typed “0 / 402” for ∂²=0 | No shading is drawn; ∂²=0 is now counted for the cloud on screen | Page, script |

### Lab 98 (Ricci flow)

The 2D rounding of the sphere, the round S³ law, the dumbbell’s neckpinch against the surviving fat peanut, the rise of ℱ and 𝒲 and the discrete flow are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E398 | “Perelman surgery” producing “two disconnected round S³ spheres” | A crude cut at a fixed grid point: the peak curvature jumps up (page 141→433, script 181→543). One lobe is computed, the other its mirror. It is now called a cartoon | Page, script, `data/` |
| E399 | ✂ reported “SURGERY DONE ✓” on any shape, even at t=0 on the fat peanut | It now refuses unless a neck has pinched | Page, script |
| E400 | “Canonical neighborhood theorem guarantees” capping into round spheres; “Hamilton’s No Local Collapsing theorem” | The theorem describes high-curvature regions as necks, caps or closed pieces; no local collapsing is Perelman’s | Page |
| E401 | “234,000×” beside the live flow; “UNIFORM ROUND S² (K ≡ 1.000)”; Gauss–Bonnet as a check | The factor is now computed for the shape shown; the badge appears while K still varies and now shows the range; Gauss–Bonnet holds by construction | Page, script |
| E402 | “Uniformizes every surface topology”, “Hyperbolic genus 2” | Three small meshes; the genus-2 result is a flat metric with cone points | Page, `data/` |
| E403 | “R → 25.4” after surgery | That value is at the middle of a different domain, 0.06 later; the peak just after the cut is 543 | Script, `data/` |

### Lab 99 (flow matching, pendulum models, neural ODEs)

The closed-form velocity and continuity equation, the 69.2% lower transport cost, the straightness figures, the adjoint and change-of-variables checks, and the Hamiltonian fit’s zero divergence, 25.9× drift ratio and correlation are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E404 | The page’s world models “learn” H_θ from noisy data | Both were typed formulas, the second with an anti-damping term written in. The page now fits both to noisy data, as the script does, with a new-data button | Page, script |
| E405 | “Linear probe R² 1.0000”, a trained latent world model | No probe was fitted, and a fixed linear mixing of anything inverts exactly (pure noise also gives 1). Nothing is trained on latent coordinates | Page, script, `data/` |
| E406 | Reflow lands “straight on the target ring” in one step; “razor-sharp 1-to-4-step” transport | The regression reflow misses the modes at any step count; the exact 1-rectified flow is best at 4 steps. Sample quality is now shown | Page, script, `data/` |
| E407 | “6.3× sharper at NFE=4” than VP-diffusion | That was each method’s error against its own endpoint; to the modes it is 0.62 against 0.73, and 1-rectified gets 0.33 | Page, script, `data/` |
| E408 | “25.9× lower energy drift” as the figure | One data draw; ten others give 3.6× to 47× | Page, script, `data/` |
| E409 | “Symplectic world models internalize exact energy conservation”; “✓” on any value | A Hamiltonian model keeps its learned energy, not the true one; the marks are removed and the three named flow fields are called hand-written | Page |

### Lab 100 (the atlas of the 100 labs)

The graph counts, λ₂ = 0.28488, the Cheeger bounds, triangles, curvature range, path lengths, spectral dimension, PageRank and heat-kernel figures and the sealed hashes of the original files are right and unchanged.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E410 | “102/102 proofs verified”, “self-audit passed”, “verified proof inspector” | The atlas checks that files exist and hashes them; it runs none. Card text is shown as the lab’s own summary | Page, script, `data/`, app |
| E411 | A button that “re-runs the live self-referential audit”; a “proof compiler” | It reprinted stored text. It now recomputes edges, triangles, λ₂ and PageRank in the browser and says whether they agree | Page, script |
| E412 | “+90.5% vs 50-lab” and a typed λ₂ history from 50 to 100 labs | The values cannot be rebuilt. The chart now shows λ₂ of today’s graph kept to labs 1..N (0.176 at 50), which is not a history | Page, script, `data/`, app |
| E413 | The seal shown as matching today’s files | The files have changed since sealing. The sealed value is kept and today’s hash is shown beside it | Page, script, `data/` |
| E414 | h = 0.2204 as the Cheeger constant; ⟨r⟩ = 0.538 “GOE 0.531!”; “550+ cross-domain bridges” | 0.2204 is an upper bound from a sweep cut; rewired graphs with the same degrees give 0.47–0.58; there are 494 listed links, 314 between constellations | Page, script, `data/` |
| E415 | A heat-kernel pulse e⁻ᵗᴸ; “entropy growth”; a stale 5×5 tag matrix | The animation is a lazy random walk; the entropy decreases; the matrix now reflects lab 5’s removed tag | Page, script, `data/` |

## Discovery audit

The research discoveries, taken in order. `research/TRIAGE.md` is the earlier first pass over all 50.

```bash
python3 -B errata/discovery_checks.py
```

### Discovery 1 (Gaussian primes and persistent homology)

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E416 | A −5.9σ persistent-entropy gap of Gaussian primes against a Poisson null | −5.9σ is against the **parity** null (points with a+b odd). Against Poisson the saved value is +4.7σ | App card |
| E417 | A D₄ + periodic-sieve ablation shows the sieve explains the gap | The primes have 8-fold symmetry; the parity null did not, which makes its spread about 3× too small. A symmetric parity null gives −2.6σ at radius 20 (−1.7σ if it keeps the primes ±1±i, as the sieve null does) and −0.7σ at radius 45, with no odd-prime sieve. At radius 20 the sieve null's candidates are 95% primes, so agreement with it is close to circular | App card, explorer, script header |
| E418 | The moat table gives the origin component's reach for steps 4, √18 and √20 | Those rows are about 1,060, the search radius: the component was cut off. Rows up to √10 stop well inside it | Explorer, script header |
| E419 | Only 3 birth and 6 death scales, z = −15.1σ against Poisson, shown as a property of the primes | Any set of lattice points has distances √integer. The lattice nulls also have only about 4–6 birth scales; the Poisson comparison is lattice against continuum | Explorer |

**What survives.** The primes’ H₁ statistics reproduce (89 loops, total persistence 88.7, entropy 4.32), and the saved |z| ≤ 1.7 against the D₄ + sieve null is as recorded; every step with odd squared length touches ±1±i; the reaches for steps √2, 2, √8 and √10 are finite computations. The attribution is right: OpenAI's [openai/math](https://github.com/openai/math) lists “Bounded-Step Walks on Gaussian Primes” (26 September 2026) with a Lean formalization of the moat conjecture. It is a claimed proof, not checked here, and gives no explicit bound; this discovery neither uses nor tests it.

### Concept pass on labs 1–8

Beyond individual claims, each of these pages now states its one idea, how to see it, and what is theorem, conjecture, construction or illustration, and says whether paired panels are linked. Changes in substance: lab 1 draws the spiral’s image under 1/z and loses a control that meant nothing; lab 2 says the GUE agreement is the Montgomery–Odlyzko conjecture; lab 6 adds a Schnorr proof joining its two panels; lab 8 gives its two unrelated models separate sliders. The links *between* labs (spine tags and the 494 bridges) have not been reviewed.

### Discovery 2 (embedding geometry during grokking on ℤ₃₁)

The saved JSON reproduces exactly from the script. The check reruns it on 11 seeds (137, as published, and 0–9; each sets the split and the initial weights).

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E420 | Weight decay drives monotone laws (Spearman ρ = ±1.0000, 100% monotone) that mark grokking, while wd = 0 is frozen | Over the same epochs 80–840 the wd = 0 control, which never groks, has the same ρ = ±1.000 and 100% monotone steps for all three functionals; checked at every single epoch for seed 137, and ρ ≥ 0.995 on all 11 seeds. What differs is the size: S_eff rises 3.257 → 3.377 against 3.265, and the diagonal Fourier share 0.787 → 0.966 against 0.800. The wd = 2.4 run, which also groks, is not monotone afterwards (ρ 0.27–0.92 from memorisation to the last epoch) | App card, explorer, script header |
| E421 | Three independent “Lyapunov” functionals | Two. The circulant defect δ and the diagonal Fourier share Π satisfy δ² = 1 − Π, since projecting onto circulant matrices keeps the Fourier diagonal. The effective rank, also listed, is exp(S_eff) | App card, explorer, script header |
| E422 | The functionals “fire +29.7% pre-onset before test accuracy jumps” | 29.7% is the share of S_eff’s change up to epoch 3200 already made at epoch 360, the first checkpoint with test accuracy ≥ 20% (it was 21.7%). It needs the future value, and no threshold or prediction rule was defined or tested. Across the 11 seeds it is 12–34%; the weight norm gives 36–44% by the same formula | App card, explorer, script header |
| E423 | A Ricci-like uniformization flow with Lyapunov laws, “mirroring Perelman’s second law”; the ep 840 heatmap has δ = 0.278 | No Ricci flow is computed and no Lyapunov function is proved. The script’s Perelman-style W is not monotone and falls (−1.034 → −1.121). The value at epoch 840 is δ = 0.308 | App card, explorer, script header, ROADMAP label |

**What survives.** All three grokking runs shown reach at least 99% test accuracy; the wd = 0 control ends at 0.6% (0.0–2.1% on the other seeds), within the 3200 epochs run. With wd = 1.2, S_eff and the Fourier share rise almost without exception over the memorise-to-grok window (ρ ≥ 0.97 on all 11 seeds), and the final Gram matrix is far more circulant than the control’s (share 0.960–0.971 against 0.779–0.828). The script had already recorded that its W, curvature and persistence quantities show no clean trend. Scale invariance of these quantities holds by construction.

Not examined: Preprint 1 covers Discoveries 4–7 and does not repeat these numbers, but it reports ρ = ±1.000 for similar trajectories on A₅, and the Discovery 3 text builds on this one; neither was tested here.

### Discovery 3 (embedding geometry during grokking on S₄ and D₁₆)

The published seeds (42 for S₄, 77 for D₁₆) reproduce the saved trajectories. The check reruns each group on 10 further seeds (0–9; each sets the split and the initial weights), with and without weight decay.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E424 | The representations learn Plancherel energy equipartition d_ρ²/(\|G\|−1) | True by construction of any isotropic random embedding: the expected energy in an isotypic subspace is proportional to its dimension d_ρ². Untrained embeddings match it (S₄ shares off by at most 1.4 points on the published seed). Training does not bring the shares closer: the grokked S₄ run is nearer than the wd = 0 control on only a minority of the 11 seeds. No equipartition law was tested | App card, explorer, script header |
| E425 | S_eff, δ_bi and Π_PW follow monotone laws (ρ = ±1.0000, “100% monotonic”) inherited from Discovery 2 | Over the same window the wd = 0 control, which never groks, has ρ = ±1.000 for S_eff and δ_bi on all 11 seeds of both groups, and for Π_PW on all S₄ seeds and the published D₁₆ seed (two other D₁₆ seeds break it for the lumped Π_PW, not for the per-irrep one). “+0.9957” is the S₄ grokking run, whose control has +1.000. D₁₆'s window is 8 checkpoints. What differs is the size of the change | App card, explorer, script header |
| E426 | Π_PW = 99.9% (D₁₆) and 99.0% (S₄) measures arrival at the exact bi-invariant Peter–Weyl metric | Π_PW is the share of the Gram matrix inside the isotypic blocks. It is high before training (random embeddings: about 90% on S₄, 97% on D₁₆), and block-diagonal is weaker than bi-invariant (1 − Π_PW ≤ δ_bi²). The final δ_bi is 0.18 and 0.13, not 0. For D₁₆ the code uses two blocks (all 1D irreps, all 2D irreps) instead of one per irrep; per irrep the final value is 98.7% and the random value about 83% | App card, explorer, script header |
| E427 | “+49.1% pre-onset”, an early warning “before test accuracy moves” | 49.1% is the share of S₄'s Π_PW change up to epoch 2600 already made at epoch 280, the first checkpoint with test accuracy ≥ 25%; it was then 38%. It needs the future value, and no threshold or prediction rule was defined. Across the 11 seeds it is 12–56% (D₁₆: 25–42%) | App card, explorer, script header |
| E428 | “Universality”, “exact” bi-invariant metric, “chirality”, a “frozen” wd = 0 Gram matrix | Three small groups and one MLP architecture do not show universality. No left/right chirality was tested. The wd = 0 Gram matrix is not frozen: it drifts in the same direction. No Ricci flow or Lyapunov function is computed | Explorer, script header |

**What survives.** All 11 seeds of each group grok with weight decay 1.2 (S₄ 95.7–99.6%, D₁₆ 100%), while wd = 0 memorises the training set and ends at 1.3–5.2% (S₄) and 3.7–12.1% (D₁₆) test accuracy within the epochs run. With weight decay the Gram matrix ends far closer to bi-invariant on every seed (δ_bi 0.15–0.19 against 0.29–0.35 on S₄; 0.13–0.15 against 0.37–0.41 on D₁₆), with a higher block share (per irrep: 0.987–0.990 against 0.923–0.949 on S₄, 0.986–0.989 against 0.862–0.893 on D₁₆) and a higher spectral entropy. These two contrasts are the content of the discovery. That grokked networks on finite groups use irreducible representations is prior work cited by Preprint 1 (Chughtai et al.; Stander et al.), not checked here.

Not examined: Preprint 1 covers Discoveries 4–7 and does not repeat the Discovery 3 figures. It does apply the same d_ρ²/(\|G\|−1) comparison and monotone-ρ reading to A₅ (and monotone ρ to M₃₂), so E424 and E425 are likely to matter there; and its written definition of Π_PW (energy summed over all isotypic projectors) would equal 1 identically. None of this was tested or changed here.

### Discovery 4 (an entropy-gradient intervention in grokking on ℤ₃₁ and S₄)

The saved JSON reproduces exactly from the script (all 56 runs). The check reruns the main comparisons on 20 further seeds (0–19; each sets the split and the initial weights). T₉₅ is the first epoch, checked every 25, with test accuracy ≥ 95%; a run that never gets there within 2200 epochs counts as slower than any that does.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E429 | “Exact radial–tangential orthogonality” ⟨∇S_eff, E_c⟩ = 0 as a theorem that decouples the two forces | The identity is correct and holds for every differentiable scale-invariant function (Euler). It concerns the gradient, not the step taken: Adam rescales each coordinate. It does not by itself separate the effects in training | App card, explorer, script header, Preprint 1 |
| E430 | 2.16× speed-up on ℤ₃₁ and 1.48× on S₄ | Ratios of mean T₉₅ over 4 and 3 seeds. Over 20 other seeds at the same λ = 0.5, the ratio of medians is 1.44 and 1.41 (575 → 400, 1075 → 762); earlier on 20/20 ℤ₃₁ seeds, on 15 of 20 S₄ seeds. On S₄ λ = 0.1 and 2 give no clear gain (9 earlier/7 later, 8/11). The “9.1× lower variance” was a ratio of standard deviations; over 20 seeds it is about 3× on ℤ₃₁ and absent on S₄ | App card, explorer, script header, Preprint 1 |
| E431 | “Proves norm-pinned necessity (0/7 groks)” | The term is not necessary: with norms pinned and no term, 19/20 (ℤ₃₁) and 18/20 (S₄) runs grok. The 0/7 used strong negative λ, which drives the spectrum toward low rank (S₄ sphere: effective rank about 1, training accuracy 14%). At λ = −0.05, 13/20 and 18/20 still grok | App card, explorer, script header, Preprint 1 |
| E432 | The speed-up as an effect of the tangential force, with no step-size control | On ℤ₃₁, doubling the learning rate of the run without the term gives median T₉₅ 325, earlier than the term (400) on all 20 seeds. On S₄ doubling hurts (6/20 grok) | App card, explorer, Preprint 1 |
| E433 | “Simplex Degeneracy”: without radial pressure the term yields a regular simplex with “zero algebraic structure” and chance generalisation | The first half is right: S_eff is maximal exactly on a regular simplex, so δ = 0 and 100% purity follow by construction. The second is false: AdamW + term ends on the same maximal Gram matrix (δ < 0.002) and exceeds 95% test accuracy on all 20 seeds of both groups. The explorer also said Sphere + term reaches δ ≈ 0.001; its δ is 0.11–0.16 | Explorer, script header, Preprint 1 |
| E434 | “Falsifies pure-tangential sufficiency”; “radial and tangential forces are both necessary” | With free norms and wd = 0 no run grokked within 2200 epochs at λ = 0.05, 0.5 or 2, nor at λ = 0 (5 seeds each). That is an observation about these settings. The tangential term is not necessary (E431) | App card, explorer, Preprint 1 |
| E435 | “Ricci flow”, curvature smoothing, “causal geometry of grokking”; PyTorch | No curvature is computed and no Ricci flow is run: the term is gradient ascent on a spectral entropy. Adding it is a real intervention, so its measured effect is causal; that says nothing about how grokking happens without it. The #04 code is NumPy | App card, explorer, script header, Preprint 1 |

**What survives.** The identity and its finite-difference check. On pinned-norm ℤ₃₁, adding +λ∇S_eff, which uses no group table, makes grokking earlier at every strength tried (λ = 0.1, 0.25, 0.5, 1, 2 over 20 seeds; the check asserts 0.1, 0.5 and 2), and a random tangential perturbation of the same gradient norm, redrawn each step, does not (median 538, 11 earlier and 7 later than no term). With AdamW weight decay the gain is smaller (ℤ₃₁ median 1312 → 1125; S₄ 875 → 812). On S₄ at λ = 0.5 pinned runs grok earlier and all 20 grok. Whether this effect is new was not checked in the literature.

Not examined: learning rate, radius and λ were not tuned per arm, so “doubling does more” is not a search for the best baseline. Preprint 1 sections on Discoveries 5–7 were not audited. Noticed only: #07's “Ricci–Schatten duality” uses the same term and “Ricci” name, with 4 seeds and one λ of each sign, and Preprint 1's reproducibility line formerly said PyTorch for #05 and #06 too, whose scripts do not import it. The figure fig1 still has the old wording drawn inside it.

### Discovery 5 (order-32 tables: a Moufang loop and the octonion stall)

The saved JSON reproduces exactly from the script (checked in full once; the check compares the M₃₂ seed-42 trajectory and T₉₅). The figures below come from reruns over seeds 0–19 (base setting), 0–9 or 0–4 (variations); each seed sets the split and the initial weights. T₉₅ is the first epoch, checked every 25, with test accuracy ≥ 95%. Base setting: 55% of pairs, width 200, weight decay 1.2, learning rate 0.0055, 2200 epochs. The check reruns a subset; the full grid is not part of it.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E436 | M₃₂ groks in 142 epochs, “2× faster than ℤ₃₂”, and faster than D₁₆ and Q₃₂ | Kept, with a smaller factor and its conditions. Over 20 seeds the median T₉₅ is 150 against 275 (ℤ₃₂), 200 (D₁₆) and 725 (Q₈×ℤ₄), earlier on 20/20 seeds against each; the median is also smallest at half and double learning rate, weight decay 0.6 and 2.4, and 40% and 70% data. Equal settings matter: D₁₆ with doubled learning rate (125) is earlier than M₃₂ without | App card, explorer, Preprint 1 |
| E437 | “ρ = ±1.0000 metric uniformisation” of M₃₂ | With weight decay off the rank correlations with epoch are the same (S_eff ≥ 0.999, δ_bi ≤ −0.9999, 11 seeds); those runs reach 86–94% test accuracy. With weight decay δ_bi ends at 0.10–0.12, without at 0.27–0.30 | App card, explorer, script header, Preprint 1 |
| E438 | “99.85% D₈ coset Peter–Weyl purity”; 82% in the 2-D irreps; the network “discovers the Chein doubling” | The code computes a block purity of each half’s Gram matrix with the 1-D irreps lumped and the 2-D irreps lumped. Untrained embeddings score 97.8% (96.4–98.8, 1000 draws) and 80.0% 2-D share; the trained share (82%, 81–84% over seeds) is close to that. Weight-decay-0 runs end at 98.8–99.3% against 99.85–99.93%. Preprint 1’s written Π_PW sums over all irreps and equals 1 identically, and its δ_bi formula is not the one computed | App card, explorer, script header and summary, Preprint 1 |
| E439 | A “sharp 100%-quotient / 50% (or ~42%) cocycle barrier” | The quotient is learned and the sign is not at the base setting (O₃₂, S₃₂: 0/20 seeds each; mean full accuracy 45.5%, 40.3%; also 0/5 at width 800, 10 000 epochs or doubled learning rate). The level is not a constant: for O₃₂, weight decay 0.3 → 2.4 gives 23.9% → 58.2%, 70% data 82.6%, and 80% data groks 5/5; S₃₂ ends at 74.4% at 90%. Guessing a sign gives 50% | App card, explorer, script header, Preprint 1 |
| E440 | The 𝔽₂ ANF degree ≥ 3 creates the wall (“Cohomological Barrier”) | Not shown. There are only two examples of degree ≥ 3; the capacity argument was already withdrawn (E4); O₃₂ groks with more data; and the associative Q₈×ℤ₄ (degree 2) at 40% data also learns the quotient (99.0%) without the sign (81.0%, 0/10 grok) | App card, explorer, script header, Preprint 1 |
| E441 | “Q₃₂: generalized quaternion group (faithful 2D irreps)”; a “uniformly shuffled” Latin square “at chance” | The table is Q₈×ℤ₄, which has no faithful irrep. The one Latin square is built from random row matchings, not sampled uniformly; its test accuracy (0.5% mean, 20 seeds) is below the 1/32 = 3.1% chance level | Preprint 1 |
| E442 | “Proves” that associativity is not required; the theorem’s proof that the degree rises by one at each doubling | One run of a non-associative loop is an example, which is enough for “not required” but is an experiment, not a proof. The theorem’s degrees, monomial counts and coboundary densities for k ≤ 4 are right (recomputed independently); they are established by that computation, not by the sketched induction | Explorer, Preprint 1 |

**What survives.** M₃₂ (16 128 non-associative triples, Moufang identities verified) groks and is the earliest of the four order-32 tables that grok, on every seed at equal settings. At the base setting the octonion and sedenion tables learn their XOR quotient early and not their sign, on every seed. The Cayley–Dickson computations (degrees 2, 2, 3, 4; coboundary 0, 0, 168/512, 1848/4096) and the associator counts are exact. Whether any of this is new was not searched in the literature.

Not examined: why M₃₂ is early or why O₃₂ and S₃₂ stall; other Moufang loops; step size and weight decay were varied one at a time, not tuned per table. Preprint 1 sections on Discoveries 6–7 were not audited. Noticed only: they call the stall a “barrier” that Schatten regularisation “shatters”, report Latin-square results as “at chance” at 3–4%, apply Π_PW and monotone-ρ readings to A₅, and the figure fig2 has the old wording drawn inside it.

### Discovery 6 (depth-d factored bilinear readout on the octonion table)

The saved JSON reproduces from the script (37 of 37 runs: test accuracy, best accuracy, T₉₅ and effective rank identical). The figures below come from reruns of the script's own trainer over seeds 0–9 or 0–4. Published setting: octonion table, 55% of pairs, width 200, learning rate 0.004, weight decay 2.0 (d = 1, 2) or 2.2 (d = 3, Bilinear-ReLU), 3200 epochs; the quadratic MLP used 1.2 and 0.005. Accuracies are test accuracy at the last epoch. The check reruns a subset; the full grid is not part of it.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E443 | A depth-d Schatten-(2/d) identity, “verified to 2.39e-16” | The identity min (1/d)Σ‖W_k‖² = ‖W_eff‖^{2/d}_{S_{2/d}} is known, not new (d = 2: Srebro and co-authors; general d: Dai, Karzand and Srebro 2021). The numerical test only confirms that the constructed balanced factorisation attains the value, not that it is the minimum; 2.39e-16 is the d = 1 error. Gunasekar et al. 2018 and Arora et al. 2019, cited for it, study gradient descent without this weight-decay statement. Attributions are from memory; the papers were not re-read | Explorer, script header, Preprint 1 |
| E444 | Training therefore minimises the Schatten-(2/d) quasi-norm | The identity describes the minimum of the regulariser, not what AdamW with decoupled decay reaches, and the embeddings are decayed too. The factors' norm sum over the variational minimum is 1.04 (d = 2) and 1.01 (d = 3) at the published settings, from 3.8 and 4.8 at initialisation, so close; at weight decay 4, where d = 2 does best, it is 1.37, and at weight decay 0 it is 1.44. No experiment isolates the penalty as the cause of any accuracy | Card, explorer, script header, Preprint 1 |
| E445 | d = 2 “leaps +50.62 points over quadratic MLPs” | That comparison changes architecture (bilinear against (E_a + E_b)²), weight decay and learning rate, not only depth. The advantage is real but smaller: the best quadratic MLP found reaches 61% (weight decay 3, learning rate 0.01), the best d = 1 71% (weight decay 2, learning rate 0.016), d = 2 96% (weight decay 4, 10 seeds, 9 reach 95%). At equal settings d = 2 beats d = 1 on 10 of 10 seeds (means 93.7 and 62.3). Raising d = 1's learning rate, with weight decay fixed or lr × wd fixed, does not close the gap. Without weight decay d = 2 (22%) is below d = 1 (35%) | Card, explorer, script header, Preprint 1 |
| E446 | d = 2 beats Bilinear-ReLU (93.1 against 88.0%) | Only at those settings. At weight decay 4 Bilinear-ReLU reaches 95.7% and d = 2 96.1% over 10 seeds, 9 of 10 reaching 95% in each | Card, explorer, Preprint 1 |
| E447 | A “Goldilocks” peak at d = 2; d = 3 over-compresses and is “bistable” | The three published d = 3 seeds were favourable: over 10 seeds it averages 68.8% (0 reach 95%, values between 55 and 90%, no two separate groups seen) against 93.7% for d = 2. But at weight decay 4 and learning rate 0.008, d = 3 averages 93.8% (4 of 5 reach 95%). The peak is a property of the settings, which were not tuned per depth | Card, explorer, script header, Preprint 1 |
| E448 | d = 3 compresses below “the true octonion sign rank of 8”, causing failure; rank “locks onto 8” | 8 is the rank of the 8 × 8 Cayley–Dickson sign matrix, not a shown lower bound on the readout. The published d = 3 seed 42 reaches 97.8% with 7 singular values above 1% of the largest and effective rank 4.5; a d = 2 seed reaches 99.8% with effective rank 5.1; the d = 2 runs keep 9 to 11 such values at the published setting | Explorer, script header, Preprint 1 |
| E449 | The Latin square stays dead “under the identical d = 2 / d = 3 machinery”; “proves” only real structure is unlocked, “zero leakage” | Only d = 3 was run (2400 epochs). Reruns of d = 1, 2, 3 over 5 seeds give 3.6, 4.5 and 4.1%, near the 1/32 = 3.1% chance level, so “at chance” is right. A random square gives held-out pairs almost no regularity to learn, so this rules out a leak but says nothing about Schatten norms | Card, explorer, script header and summary, Preprint 1 |
| E450 | Depth “shatters” a cohomological octonion “wall” without extra expressivity | There is no fixed wall (E439) and its cause is not shown (E4, E440). The same function class holds for the bilinear d = 1, 2, 3 models only. The script header's “~60%, ~88–90%, ~97–99%” did not match its own data (61, 93, 83). The training-fraction sweep is one seed per point with an untuned quadratic baseline, which itself reaches 97.7% on the octonions at 75% | Card, explorer, script header, Preprint 1 |

**What survives.** Writing the readout of the bilinear model as two matrices instead of one raises octonion test accuracy by about 30 points at equal settings on every one of 10 seeds, with the same function class, and the best two-matrix model found stays about 25 points above the best one-matrix model and 35 above the best quadratic MLP found. The variational identity is correct. The Latin control is at chance.

Not examined: why the factorisation helps (an explicit nuclear-norm penalty on a single matrix was not tried); tuning was a small grid (weight decay 0.5–8, learning rate 0.002–0.016, mostly one at a time, joint only for some arms), so none of the “best” figures is a search for the optimum, and d = 2 was not tuned jointly; Preprint 1's Discovery 7 sections. Noticed only, for #07: its “duality” runs build on d = 2 at weight decay 2, where weight decay 4 alone gives 96% over 10 seeds; its text calls rank 8.37 a lock onto the sign rank (see E448) and its Latin control 4.12% “at chance”.

### Discovery 7 (entropy term on a two-matrix readout, A₅, and a small Transformer)

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E451 | A “Ricci–Schatten duality” and “grand unification” that closes every peer-review gap of #02–#06 | Module 1 adds the #04 loss term to the #06 model: two regularisers used together. Modules 2 and 3 are separate experiments that share no mechanism with it. No duality, no curvature, no Ricci flow | App card, explorer, script header and summary, Preprint 1 (title, abstract, introduction, conclusion), README, ROADMAP |
| E452 | The combination drives octonions to 4/4 groks at 98.86% where the readout alone fails; “+44.8 pts vs quad” on sedenions | Holds at the default settings over 10 seeds (97.9% against 88.1%; 9/10 against 1/10 reach 95%). But without the term, learning rate 0.016 solves the table too: 97.7%, 10/10, median T₉₅ 1040 against 1120. The +44.8 compared different architectures, settings and runs | App card, explorer, Preprint 1 |
| E453 | “15.8× lower variance” | A ratio of standard deviations (10.72 / 0.68) over 4 seeds. Over 10 seeds it is about 5× at the default settings, and about 1× against the baseline at learning rate 0.016 | App card, explorer, Preprint 1 |
| E454 | The λ = −0.3 ablation shows the positive sign is what matters | At λ = −0.3 the embeddings collapse (S_eff 0.12–0.30 against 2.8–3.4 on seeds 0–9), so its failure says little. The random tangential push below is the informative control | Explorer, script header, Preprint 1 |
| E455 | Readout effective rank “locks onto” the octonion sign rank 8 (8.37) | Accurate octonion runs have mean ranks from about 5 to 9 across settings; the sedenion runs with the term have rank 8.6 on average although the 16 × 16 sign matrix has rank 16. See E448 | App card, explorer, script header, Preprint 1 |
| E456 | Latin square: “zero leakage”, at chance | Near, slightly above, the 1/32 = 3.1% level: 4.1% published, about 4.0% over 10 seeds with and without the term. The script printed “grok 0/3 … ZERO LEAKAGE” as fixed text | Script, Preprint 1 |
| E457 | A₅ embeddings obey “Plancherel equipartition” d_ρ²/59 within 5.33% | Untrained random embeddings have these shares in expectation (1000 draws: worst irrep off by 0.7% on average, at most 1.9%). Grokked runs are off by 3.0–8.5% (mean 6.7%) and weight-decay-0 runs by 2.7% on average: training moves away from the prediction | App card, explorer, script header, Preprint 1 |
| E458 | “ρ = ±1.000” trajectories; S_eff → log 59 and δ_bi → 0; an “all-or-nothing first-order” transition | The correlations are with epoch, not accuracy as the preprint wrote, and with weight decay 0 (never groks) they are exactly ±1 on 13/13 seeds. Grokked runs end at S_eff 4.02 (log 59 = 4.08; untrained 3.96) and δ_bi 0.28 (untrained 0.44). A₅ has no non-trivial quotient, so no quotient plateau could appear; the order of the transition was not tested | App card, explorer, script header, Preprint 1 |
| E459 | 97.63% “Peter–Weyl purity” | The preprint's written Π_PW equals 1 for every embedding. The code computes a block purity of the Gram matrix: untrained 86.9%, weight decay 0 about 91%, grokked 97.6% | Explorer, script header, Preprint 1 |
| E460 | A 4-head Transformer “confirms the exact Quotient–Cocycle Wall” | At the same settings, over 5 seeds, it also fails on the group D₁₆ (27% mean) and on Q₈×ℤ₄ (57%, quotient 97%), neither with a Cayley–Dickson sign; O₃₂ and S₃₂ average 37% and 34%, not the MLP's levels. The stall of O₃₂/S₃₂ itself persists (below) | App card, explorer, script header, Preprint 1 |
| E461 | Its M₃₂ failure reflects the positional asymmetry needed for the Chein twist | Not shown. D₁₆ fails similarly, and M₃₂ reaches 90% at 80% data (3 seeds) | Explorer, Preprint 1 |
| E462 | Reproducible runs with fixed seeds; “every figure and table” generated from JSON | Transformer runs do not repeat bit for bit: a rerun of the published script moved test accuracy by up to 0.16 on a seed. The other modules repeat closely, not exactly (module 1 within 0.7 points at λ = 0 and 0.5, 2.2 at −0.3). “Quotient accuracy” is the best over checkpoints. The preprint's tables are typed by hand | Script header, Preprint 1 |
| E463 | Preprint 1 as a whole: a theory of grokking from radial and tangential forces | The title, introduction, limitations and conclusion carried the claims above. A duplicated, broken caption line left by the #06 correction (it repeated the 15.8× claim and unbalanced the braces) is removed | Preprint 1 |

**What survives.** With the settings of #06's two-matrix model (learning rate 0.004, weight decay 2, 2800 epochs), adding the entropy term raises mean test accuracy over seeds 0–9 from 88.1% to 97.9% on O₃₂ and from 65.7% to 82.8% on S₃₂; a random tangential push of the same gradient norm lowers it (73.1%, 61.4%). On S₃₂ the best baseline found is 69.8% (5 seeds), and the term reaches 90.0% at weight decay 4 (10 seeds), never 95%. On O₃₂ with both tuned, the term reaches 95% sooner: median T₉₅ 520 at weight decay 4 (10/10), against 720 for the earliest baseline found. Weight decay and the quadratic MLP grok A₅ on 13/13 seeds and not without weight decay (0/13, 9–19% test). The Transformer groks ℤ₃₂ (5/5) and learns the O₃₂/S₃₂ quotient without the sign; neither table groks at 80% data, at 6000 epochs, or at the weight decays (0.2–4) and learning rates (0.001–0.01) tried (3 seeds each).

Not examined: why the entropy term helps; tuning was a small grid (weight decay 1–8 with learning rate 0.004–0.032 for the baseline, four settings with the term, λ 0.1–2), so no “best” figure is a search for an optimum; other Transformer architectures; priority (that grokking on A₅ was studied by Chughtai et al. is from memory). Figures fig3 and fig4 still have the old wording drawn inside them. LaTeX was not compiled. Later discoveries that reuse the “Ricci–Schatten” name were not audited.

### Discovery 8 (LLL as “curvature flow”, a Cartan energy and a Kyber “cliff”)

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E464 | “Proves the exact Iwasawa–Weyl Pythagorean decomposition E_Riem = E_Cartan + E_shear” | The script defines `E_shear = E_Riem − E_Cartan`, so the sum is an identity. That `E_shear ≥ 0` is a known theorem (Kostant's convexity theorem: the log Gram-Schmidt profile is majorised by the log eigenvalues; from memory, not looked up) and it is 0 for orthogonal bases. “Cartan” is also a misnomer: `E_Cartan` is the Iwasawa A-part, while `E_Riem` uses the singular values | App card, explorer, script header and summary |
| E465 | “E_Cartan decreases with 100.00% strict monotonicity” at 53,372 Lovász swaps, as a finding | A swap keeps ℓ_{k−1} + ℓ_k and replaces ℓ_{k−1} by ℓ′ = log(d_k + μ²d_{k−1}), which lies in [ℓ_k, ℓ_{k−1}) for δ ≤ 1. The change −(ℓ_{k−1} − ℓ′)(ℓ′ − ℓ_k) is algebra (a Robin Hood transfer; the textbook LLL potential ∏ d_i^(n−i) gives the same kind of argument), and the check only tests the code. For δ = 1.6 it fails on sampled profiles. The count used a tolerance of 1e-11, so ties count as decreases. Deep insertion is not a pair swap and decreases E_Cartan at only 81–99% of its steps (81% on the q-ary n = 24 lattices) | App card, explorer, script header and summary |
| E466 | “Curvature flow” on the CAT(0) space SLₙ(ℝ)/SO(n); “307× drop” | The nonpositive curvature of the symmetric space is classical. Nothing here computes a curvature, and there is no flow, only discrete swap steps. `E_Riem` is a squared distance from the identity coset. The 307× is the initial skewed q-ary basis against its LLL-reduced one (789 → 2.6 on average) | App card, explorer, script header |
| E467 | “Cartan/Greedy pivoting cuts swaps 2.7×–3.5×”, “O(1)” | The swap counts are right and reproduce. Output quality is equal to within about 2% in the shortest vector (79.2 against 78.4 on n = 24, and 1.6% longer on the knapsack lattice, 4.34 against 4.27; it is equal on E₈ and E₈⊕E₈); δ = 0.99 for all rows, so the comparison is at the same δ. But a swap count is not a cost. Each greedy step tests all n − 1 conditions (about 23 per swap against 2 for n = 24), so the rule is not O(1). The 3× lower wall time seen here holds because this code recomputes the QR after every swap; with incremental updating the gain is not measured. Deep insertion needs fewer swaps than the standard order on all four families, and fewer than the greedy ones on three (counted as insertions, at a different cost). Which violated pair to swap is a known freedom (LLL terminates in any order); whether greedy choice is published was not searched. The growth with dimension is from 4 seeds at 5 dimensions | App card, explorer, script header |
| E468 | “Kyber q=3329 LWE” lattices | The “Kyber” family is a plain q-ary lattice (uniform A modulo 3329) with no secret; the toy LWE has dimension 21 (12 samples, 8 unknowns), uniform A and σ up to 100. Kyber uses module lattices of dimension ≥ 512 with σ about 1. Dimension ≤ 28 says nothing about Kyber's security | App card, explorer, script header |
| E469 | “Kyber LWE security cliff at the exact Δℓ zero crossing”, “post-quantum secure” for σ ≥ 75 | Recovery falls where the planted vector stops being the shortest: ‖target‖ is 54, 99, 134, 201, 282 at σ = 14, 28, 40, 55, 75 against a Gaussian-heuristic shortest vector of 130–140; recovery is 10, 10, 9, 2, 0 of 10. That is the unique-shortest-vector threshold. The gap ln(‖b₂*‖/‖b₁*‖) decays to the no-planted-vector level (+0.02 on 20 lattices, range −0.07 to +0.23) and does not cross zero where recovery fails: at σ = 55 the two recovered runs average −0.02. “Secure” means only that this LLL fails on this toy | App card, explorer, script header and summary |
| E470 | Reproducibility | The saved JSON reproduces byte for byte from the script (169 s on one core). Only text labels were changed in the regenerated file (titles, swap-order names, the “Kyber” family name) | Script, JSON |

**What survives.** Over 8 seeds, four lattice families, δ = 0.99: choosing the violated pair greedily (smallest new ‖b_{k−1}*‖, or largest drop of E_Cartan) needs 2.7×–3.5× fewer swaps than the forward-and-back order at about equal output quality, and fewer wall-clock seconds in this implementation. The closed form for ΔE_Cartan holds to 1.4e-9 (it is algebra), volume is conserved, and E_shear ≥ 0 (Kostant). Scrambled E₈ is reduced to norm √2 on all 8 seeds. The toy LWE recovers the planted vector at σ ≤ 28 and fails at σ ≥ 75.

Not examined: priority for greedy swap selection; cost with an incremental Gram-Schmidt update or floating-point LLL; larger dimensions and BKZ; real Kyber parameters; the lab pages and `proofs/lattice_pq_crypto_lab.py` (Lab 89). No manuscript reports #08.

### Discovery 9 (toric-code matching threshold and syndrome winding percolation)

The saved numbers are right as outputs of the script; the readings below are not. The reruns used the script's own samplers and decoder, with seeds and sizes in the text; the large runs are not saved in the repository.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E471 | “MWPM (10.30%) and H₁ winding (10.30%) coincide” | Two exact ties at the grid point p = 0.103: failures are 69/220 at L = 8, 12 and 16, windings 165/220 at L = 8 and 16, so the interpolation returns the grid point. The same file gives 11.02% and 8.2% from L = 10 and 14. With 6,000 trials per point at L = 8, 12, 16, a finite-size fit gives MWPM 10.30 ± 0.08% (pairwise crossings 10.0–10.4%). Winding at r = 2 crosses at 10.15% for every pair of L = 32, 64, 128 | App card, explorer, script |
| E472 | Winding percolation as a “decoder-free” threshold that tracks the decoder | The linking radius r = 2 is a free choice and sets the answer. At r = 1 nothing winds at the sizes tried (syndrome density stays below ½; site percolation needs 0.59), r = 2 gives 10.15%, r = 3 about 5.7%. At the r = 2 crossing the syndrome density is 0.298, near the 0.289 at which independently placed sites wind at the same radius: it is a percolation threshold of the chosen graph | App card, explorer, script |
| E473 | The 10.30% itself, and “exact” literature values | It agrees with the known independent-flip matching threshold of about 10.31% (Wang, Harrington and Preskill; from memory), so it is a reproduction. That figure is a numerical estimate, not exact. The 10.9% the script calls “DKLP optimal” is the optimal-decoder threshold (from memory) and has no shown link to the gap zero | App card, script |
| E474 | “2-qubit bursts INVERT the ordering (p_c 9.5% < p_wind 13.05%)” | At r = 2, burst winding (13.3% at L = 32–128) is above MWPM (9.25%). At r = 3 it is 7.1%, below MWPM, the same order as independent noise. The “inversion” is a statement about r | App card, explorer, script |
| E475 | The two thresholds compared at the same p | In the burst model p is not the error rate per qubit, which is q = [1 − (1−p)(1−p/2)²]/2. The burst threshold p = 9.25 ± 0.09% is q = 8.7%, against 10.3% for independent flips. The drop is real. It is expected for a matcher with unit weights that ignores the correlation; no correlation-aware decoder was run, and the explanation by lower syndrome density was not tested | App card, explorer, script header |
| E476 | “Both β₀ and β₁ invert sign” against equal-density Poisson “right across threshold”; “hyperuniform” syndromes | The null is the same number of uniformly placed points. With 1,500 samples per p at L = 14, the β₀ excess is negative at every p tried and goes to zero (−0.09 ± 0.02 at 15%, −0.008 ± 0.009 at 25%); the saved +0.11 and +0.05 are noise from 80 samples. The β₁ excess does change sign, near 9–10%, too weakly to place. The excess of close pairs at low p follows from s = ∂e. Neighbouring syndromes have positive covariance ((1−2p)⁶ − (1−2p)⁸)/4, so the field is not hyperuniform | App card, explorer, script summary |
| E477 | H₀ entropy “inversion” 8.99% and gap “melting” 11.64% as critical points | Both are zeros of small differences against the null at one size, and they move with L: the gap zero is about 12.5%, 11.6%, 11.0% at L = 8, 16, 24, the entropy zero below 8.5% at L = 8 and about 9.3%, 9.7% at L = 16, 24 (600–1,500 samples per point) | Explorer, script summary |
| E478 | Explorer: at p = 10.3% “the cyan VR web percolates around the torus”; script header: L up to 20, 200 and 160 trials | The saved p = 10.3% snapshot has no winding loop (snapshots were chosen by decoding outcome). The run used L = 8, 12, 16 with 220 trials, and 180 in module 2 | Explorer, script header |
| E479 | Reproducibility | The saved JSON reproduces byte for byte from the script (138 s, one core). Only the title changed in the regenerated file | Script, JSON |

**What survives.** The matching decoder is correct as far as checked and reproduces the independent-noise threshold of about 10.3% (here 10.30 ± 0.08%). Under the script's 2-qubit burst model, matching with unit weights has a lower threshold, about 8.7% error per qubit. Syndrome clusters at r = 2 start to wind near 10.15% on independent noise, close to but not equal to the matching threshold. Adjacent-pair excess and the β₁ sign change against uniformly placed points are real at low and high p.

Not examined: the anisotropic model (not rerun; the explorer shows only the saved small run); correlation-aware or weighted matching; priority; sizes above L = 16 for matching; other burst shapes, measurement noise or Z errors. No manuscript reports #09.

### Discovery 10 (E₈ quantisation of small byte Transformers on enwik8)

The corpus is the first 2,000,000 bytes of enwik8 (hash checked against the backed-up file). The networks are trained and scored on those same bytes; as a two-part code that is legitimate for the weight-plus-data totals, and not for anything presented as prediction of new text. The original script was rerun once on the GPU (627 s) with its output redirected. The synthetic module reproduced exactly; the network figures moved in the third decimal or so (small model, E₈ against scalar: the order flipped). The saved JSON is unchanged. The audit's extra runs (extended scale grid, rotated-scalar control, three fine-tune seeds, unseen bytes 2.0M–2.4M, PPM with full history) used that rerun's weights and are not saved in the repository.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E480 | “Proves the 4.74 dB Incoherence–Entropy Paradox” | 4.74 adds +3.12 dB (fixed codebook of shells m ≤ 4, scale 0.75) to −1.62 dB (entropy-coded shells, change in SNR − 6.02 × rate, scale 1.0): two codes, two scales, two measures. Each direction is real on this one **synthetic** source (Gaussian with 1.5% of entries ten times larger): at equal rate (2 bits) the rotation costs 1.7 dB (1.1 at 1 bit), and with the fixed codebook, best scale of each, it gains 3.2–3.3 dB (3 seeds). Nothing is proved. Rotations spreading outliers, to the good for fixed codebooks and to the bad for entropy coding of sparse sources, is textbook (from memory). The trained weights are not such a source (kurtosis 3.34 per row-normalised matrix) | App card, explorer, script header and summary |
| E481 | “3-regime PTQ”, “FWHT+E₈ crushes scalar by 1.26 bpb” | The margin is at 1.72 bits per weight, where the three totals are 7.60–8.86 bits per byte (data 7.3–8.6, near no model at all) against 2.29 for lzma. The regimes are one model and one seed. The rotation is not specific to E₈: at 3.9 bits scalar quantisation after the same rotation ties raw E₈ (2.94 each, audit rerun), and at 2.6 it recovers most of the rotated-E₈ gain over scalar | App card, explorer |
| E482 | E₈ gives “+0.65 dB everywhere”, cuts PTQ cost by 0.09–1.26 bpb, worth 1.6–2.0 MB on enwik9 | +0.65 dB is the lattice gain on Gaussian data, textbook. On the trained weights the code must also send its shell frequencies: about 0.23 bits per weight at 4.9 bits, which removes the gain at the high-rate end. At each method's best grid point on 2 MB **scalar is lowest**: 2.920, FWHT+E₈ 2.937, raw E₈ 2.947 (the optimum is inside the grid; extending it did not move the scalar or raw-E₈ best). No measurement concerns enwik9; the MB figures compare 4.0 with 2.59 bits at unequal quality | App card, explorer, script header |
| E483 | “mini-cmix PPM-4 survival (1.911 bpb)”; PPM “has exact same history as Transformer” | 1.911 is the mix with the **scalar**-quantised network, data bits only, on bytes 400K–600K, which the network was trained on. With its weight bits it is 2.61, above PPM alone (2.24). PPM was warmed on 200 KB only. Audit rerun: with full history PPM is 2.19 (not 2.24) and the gain 0.29 (not 0.33); on unseen bytes 2.2M–2.4M PPM 2.31 → mix 2.06, a gain of 0.25 (E₈ fine-tuned network: 0.18) | App card, explorer, script comment and summary |
| E484 | “Naive STE reverses E₈ PTQ through D₈ ↔ D₈+½ coset jumps” | The ordering is observed: before the fine-tune E₈ is lower than scalar at 1.25 (4.83 vs 5.21 saved, 400 KB), after it scalar is lower (2.84 vs 3.00, 2 MB), and it stayed so in 3 further fine-tune seeds at 1.25 and 3 at 2.3 from one base model. The fine-tune improves E₈ too; it does not damage it. Coset changes and gradient noise were never measured, so the mechanism is withdrawn | App card, explorer, script docstring |
| E485 | “Natural-language rank floor (73.9% collapse)”; “49% fewer MACs” | The factored model differs from the dense one in learning rate, weight decay, an entropy penalty and seed as well as in factorisation (one run each). Its FP32 cost is 2.35 against 2.11; no floor was established. The 49% saving is at rank 35%, where the quantised data cost is 4.73 bpb; at full rank, where the explorer's 2.35 is measured, the saving is zero. 73.9% was 73.2% on rerun | App card, explorer, script summary |
| E486 | enwik9 “simulator” (with “BEATS 99.42 MB THRESHOLD”), corpus “scaling law”, “winning recipe” | The simulator evaluated typed constants (data cost 0.7794, penalties, hours), nothing measured. The scaling curve divides 2 MB weight bytes by larger N and keeps the data cost fixed. The recipe (GPTQ rounding, rank compression of FFN layers) was never run. The record figures quoted were not checked here | Simulator and recipe removed; curve labelled as arithmetic |
| E487 | “1-core CPU speed 2.5 ms/KB”, “CPU determinism”, Hutter objective | No thread limit is set. The timing is a batched forward pass, not sequential decoding. “Determinism” is two identical calls in one process. Code lengths are ideal entropies: no arithmetic coder, decoder or archive exists | Explorer, script |
| E488 | “Official enwik8[:2M]” | True: it is the first 2 MB. The script reads it from a hard-coded path outside the repository and, if that is missing, silently uses `data/labs.json` instead | Recorded here only |

**What survives.** The E₈ decoder and shell counts N(2m) = 240 σ₃(m) are correct (counted directly for m ≤ 8; a classical theorem). On Gaussian data entropy-coded E₈ shells beat scalar by about 0.65 dB, as theory says. On the synthetic outlier source the rotation helps a small fixed codebook and hurts the entropy-coded one. On the trained network, raw E₈ costs about 0.09 bpb less than scalar at 3.0–3.9 bits per weight (equal rate, one model); at the best settings scalar is slightly ahead. After a 350-step fine-tune scalar is ahead of E₈. Mixing the network with order-4 PPM lowers the data cost by about 0.25 bpb on unseen bytes, before counting weights. The script's two stated negative results (the fine-tune reversal and the weaker factored model) stand as observations.

Not examined: other model seeds or sizes; held-out comparisons for the factored model; the cause of the fine-tune reversal; rounding the per-row scales to the 16 bits they are charged; the online adapter's hand-set rates; priority. No manuscript reports #10. Discovery #15's script and JSON (`circumpunct_occam_*`) repeat “4.74 dB gap on enwik8”, which is wrong on both counts (not a gap, not on enwik8); left for #15's audit.


### Discovery 11 (magic, Krylov spread and spectral statistics in doped Clifford circuits and a disordered chain)

A rerun of the unchanged script reproduced the saved JSON exactly (all values except the runtime). Checks: `d11_complexity_saturation_and_controls`.

| # | Claim | What is the case | Where it appeared |
|---|---|---|---|
| E489 | “Proves the 3-tier hierarchy 0 ≪ O(1) ≪ Θ(N)” | Nothing is proved. The linear law for magic is not just an extrapolation from N = 5–8: the saved magic curves lie within 0.033 of the average formula for Clifford circuits doped with k T gates, ζ_k = ζ_H + (1 − ζ_H) f^k, ζ_H = 4/(D+3), f = (3D²−3D−4)/(4(D²−1)), known from earlier work (from memory). It gives about 2.05 T gates per qubit for the hand-chosen 85% target and 1.20 for 50%. The first tier (high entanglement with no T gates) is a known property of stabilizer states; here it is 89–98% of the Page value | App card, explorer, script header |
| E490 | “CUE chaos saturates at ~2–4 T-gates with only 13.6% magic”; “low-magic chaotic phase” with “sub-Haar stabilizer rank” | The spacing ratio at a fixed T count does not depend on N (audit rerun N = 5–10: about 0.55–0.59 at 2 T, 0.59–0.60 at 4 T; the check repeats N = 5–7). The form factor lags: at 2 T it is 1.3–1.9 times the random-unitary value at times 5–16, at 4 T 1.1–1.25, at 8 T about 1.0 (N = 5–9; the check repeats 5–7). 13.6% is read where the interpolated ⟨r⟩ first reaches a hand-chosen 0.56, near 2 T; its fall as 1/N is that fixed T count divided by the register size. Only eigenvalue statistics were measured; other chaos probes (out-of-time-order correlators) are reported to need Θ(N) T gates (Leone, Oliviero, Zhou, Hamma, “Quantum chaos is quantum”, from memory), so “chaos” without qualification is withdrawn. Stabilizer rank and simulation cost were not computed | App card, explorer |
| E491 | “Holographic |TFD⟩ Krylov peak tracks RMT, not magic” | The state weights every eigenvector equally, so the curve depends only on the eigenphases: it follows the spectrum by construction. The useful content is a match with random unitaries (peak ratio 1.261 at 24 T, 1.261 for random unitaries, 1.06 for independent phases, N = 6). The zero-T value 1.74 ± 2.01 comes from degenerate Clifford spectra and means nothing. No holographic or gravity model is involved | App card, explorer, script |
| E492 | “The Krylov peak vanishes at W_c ≈ 2.3” (1.10 → 0.95) | The ratio is the maximum up to t = 250 over the infinite-time value, and t = 250 is too short. Up to t = 2000 it is 1.06 at W = 2.4 and 1.05 at W = 7.5, above 1, and close to independent levels with the same density of states (1.04). The ergodic end (about 1.11 against 1.03 for the control) does stand out. No crossing and no transition point follow from these data | App card, explorer |
| E493 | “Extensive magic survives deep MBL, 29.1% against 2.4% entanglement (12×)” | An unentangled product state in the same local (mean-field) fields has about the same magic: at W = 10, π/8 disorder 0.29 against 0.27, Z disorder 0.135 against 0.12; at W = 50 they agree to 0.01. Under π/8 disorder the large-W value is 0.256 of Haar from the tilt alone, set by the chosen axis, and single-qubit rotations change it without changing entanglement. The 12× divides two differently normalised numbers. The explorer's “opposite quadrants” caption was wrong: both sweeps follow similar paths | App card, explorer, script |
| E494 | Néel plateau collapses “23.5× on N = 10”; the form-factor ramp “disappears completely for W ≥ 2.4” | The N = 10 plateau was summed over a Krylov space cut at 200 of 1024 states: for one realisation at W = 0.1 the full space gives 111, the cut 40. The N = 8 plateau is not monotonic (50 at W = 1.6–2.4, 38 at 0.1). The saved W = 2.4 form factor still dips to 0.07 and returns to about 1 | Explorer |
| E495 | “Four corners verified to 1e-12”, with spacing ratios | The magic values of the product and Clifford states are checked. The spacing ratios 0.312, 0.386 and 0.600 of three of the four states are typed constants | Script, JSON |

**What survives.** The exact magic, entanglement and spectrum computations and the saved JSON. In doped Clifford circuits, eigenvalue statistics (spacing ratio, form factor, and hence the Krylov curve of the uniform state) reach random-unitary values after a few T gates with no growth visible over these sizes, while magic needs a number of T gates linear in N. In the disordered chain at N = 8 and 10 the spacing ratio falls towards the Poisson value and mid-spectrum entanglement falls from 0.81–0.89 of Page to 0.01 or less. The two pictures are known in outline (from memory; priority was not checked).

Not examined: sizes above N = 10; out-of-time-order or other higher-order chaos probes; whether the scrambling depth between T gates is enough to match uniformly random Cliffords (only the agreement of magic with the average formula supports it); the location of any localisation transition; magic minimised over local bases. No manuscript reports #11. Discovery #15's script and JSON (`circumpunct_occam_*`) repeat the 3-tier law, “|TFD⟩ Krylov peak” and “MBL keeps 29.1% Magic”; left for #15's audit.


### Discovery 12 (Ollivier–Ricci curvature, triangle-coupled Kuramoto dynamics and winding states)

A rerun of the unchanged script reproduced the saved JSON exactly, apart from the runtime and one lab title that has since changed in `data/labs.json`. Checks: `d12_ricci_surgery_hysteresis_and_traps`. “Audit run” marks numbers from wider runs that the check does not repeat.

| # | Claim | What is the case | Where it appeared |
|---|---|---|---|
| E496 | Equal-budget surgery on κ<0 edges cuts K_c by 50.4% | K_c is where the mean order parameter first reaches a hand-chosen R = 0.65, on one graph with 6 frequency draws. The uniform curve is nearly flat there. In the same saved curves K at R = 0.5 is 1.58 uniform and 2.10 after surgery (33% worse). Over 5 graphs (8 draws each) K goes 1.36 → 2.27 at R = 0.5, 3.74 → 3.18 at 0.65 (−15%), and at 0.8 uniform weights fall short by K = 8.5 on 4 of 5 while surgery reaches it at 4.01. With no community frequency offset (audit run) the effect at 0.65 is nil (1.34 → 1.33) and at 0.8 modest (1.88 → 1.67). “Anti-Ricci >6.5” is the end of the K grid | App card, explorer |
| E497 | Curvature predicts phase strain and bridges better than other measures, and the surgery is “curvature” surgery | Boosting high-betweenness edges does about as well (5 graphs: 1.99, 3.09, 3.82 at R = 0.5, 0.65, 0.8), and so does boosting between-community edges picked from the labels (2.01, 3.26, 4.22). Bridge AUROC exceeds 0.998 for betweenness too. In the saved JSON the rank correlation with strain is 0.486 for κ_OR and 0.482 for the degree product; over 6 graphs (audit run) common-neighbour count matches κ_OR (0.50 and 0.49) | App card, explorer |
| E498 | Surgery fails on the “expander” lab graph, so it requires a modular cut | The lab-graph run has one graph, 5 frequency draws, one coupling and no community frequency offset. Over 20 draws, low-κ boosting does about what random 15% boosting does at K₁ = 1.5 (0.390 and 0.395; uniform 0.440), and at 2.5 it matches uniform (0.825 and 0.819) and beats random (0.773). No second expander or non-expander was compared. λ₂ = 0.285 (normalised Laplacian) is computed nowhere in the script | App card, explorer |
| E499 | Triangle coupling gives “explosive 1st-order” hysteresis, 158× wider (ΔK = 1.90) | In the saved sweeps the backward branch of the lab graph and of the random graph never falls below R = 0.5, so the “backward threshold” is the left end of the grid. 158× divides that cut-off value by a pairwise width of 0.012, which is noise about zero. Extending the sweep to −4 gives widths 2.2–2.8 over 4 frequency draws and at most 0.09 without triangles (audit run to −8, 8 draws: 2.3–3.3). So the hysteresis is real and larger. No finite-size study supports “first-order”. The random graph (147 triangles) has a wider loop than the clustered one (570), so the script header's smooth-versus-explosive curvature law does not hold | App card, explorer, script |
| E500 | A “frustrated chimera trap”: triangle-free negative bridges pin global coherence | The two communities are given mean frequencies ∓0.55. The largest local-minus-global gap along the sweep is 0.87 without the triangle term and 0.67 with K₂ = 5 (8 draws) | Explorer, script |
| E501 | Filling the β₁ = 1 hole eliminates winding traps (48.3% → 0.0%) | The “filled disk” adds a 37th node joined to all 36 ring nodes, changing the dynamics. Triangles do not enter these runs (K₂ = 0): removing every 2-simplex from the ring's complex raises β₁ from 1 to 37 and changes nothing | App card, explorer, script |
| E502 | Hodge β₁ governs winding traps | A planar triangulated disk with a 36-node rim, β₁ = 0 and no hub traps 33% of starts (unchanged from 1500 to 12000 steps in the audit run). A hub on every 6th ring node (β₁ = 6) traps about half. A 4-cycle (β₁ = 1) traps none | App card, explorer, `living_systems_may_vicsek_explorer.html` |
| E503 | Explorer captions: bridge and intra-community mean κ −0.517 and +0.118; “9 independent ℤ² winding sectors”; “60.8% hyperbolic cross-domain bridges” | The saved means are −0.707 and +0.020. β₁ = 2 gives two independent winding numbers; 9 value pairs were observed. 60.8% is the share of edges with κ<0, not of cross-domain links | Explorer |

**What survives.** The curvature, Hodge and Kuramoto computations and the saved JSON. κ_OR separates the between-community edges of this block model almost perfectly. With opposed community frequencies, moving a fixed coupling budget onto those edges lets the system reach high coherence at much lower coupling, at the price of lower coherence at weak coupling. The triangle term produces a wide hysteresis loop on all three graphs tried. A ring with next-neighbour links has stable winding states and a hub joined to every node removes them. The lab-graph curvature extremes and β₁ = 78 are as computed. Community detection by curvature, abrupt transitions and bistability from higher-order coupling, and twisted states on rings are published (from memory; priority was not checked).

Not examined: other boost factors or fractions; larger graphs or finite-size scaling; other frequency distributions; whether another frequency assignment on the lab graph changes E498; Watts–Strogatz and random graphs beyond one instance each; published rewiring methods. No manuscript reports #12. Discovery #15's script (`circumpunct_occam_discovery.py`) repeats “Hodge β₁ cycles & simplicial K₂ hysteresis” as a label; left for #15's audit.

### Discovery 13 (random community matrices, Lotka–Volterra damping, spatial rock–paper–scissors and Vicsek flocks)

A rerun of the unchanged script reproduced the saved JSON exactly (all values except the runtime). Checks: `d13_damping_mixing_and_vortex_baselines`. “Audit run” marks numbers from runs that the check does not repeat.

| # | Claim | What is the case | Where it appeared |
|---|---|---|---|
| E504 | “Structured 3-body damping rescues May instability”, cutting blow-up from 100% to 0% by “taming collapse into bounded chaos” | The term −η xᵢ Σ xⱼ²/S only ever lowers growth and grows faster than the interactions, so bounding runaway growth is built into it. On 40 paired webs at σ = 2.2 and 3.0 there is also no blow-up with a tenth of the strength, with random coefficients, or with each species damping only itself (−0.1 xᵢ² or −2.5 xᵢ²). The last has no cross-species term, keeps more species (0.78 against 0.35 at σ = 2.2) and leaves no run still moving. Extra pairwise competition with coefficient 2.5 does not do as well (blow-up 0.07 and 0.70): the order of the term matters, its “structure” does not. No blow-up is not stability: in the saved σ = 3.0 row, 70% of runs are still varying and none counts as stable. “Chaos” is a temporal standard deviation above 0.02 over a window of 11 time units; at t = 320 the share still moving falls from 0.40 to about 0.2 (audit run). May's linear criterion is not touched | App card, explorer, script |
| E505 | “Random 3-body tensors falsify higher-order stabilization” | The random tensor has mean zero, so it contains no damping, and its strength is not matched to the damping term. A damping term with random coefficients bounds every run (E504) | App card, explorer, script |
| E506 | Cutting inter-module links gives “λ_max / 2” and 90% against 0% under equal budget: a “modularity conservation law, no free lunch” | The cut removes interaction variance: it multiplies σ by 0.48. An unstructured web with that σ does as well or better (100 webs: blow-up 0.00 against 0.00 at σ = 1.8, 0.00 against 0.03 at 2.2). At equal root-mean-square, four blocks are worse than none (0.69 against 0.25, 0.92 against 0.58). “0%” in the saved table is the share of 10 runs counted stable, set beside 20% for the unstructured base. No conservation law was derived or tested. That modularity does not by itself raise the stability bound is published (Grilli, Rogers, Allesina 2016, from memory) | App card, explorer |
| E507 | “How biological systems defeat May's cliff”; predator–prey structure “pushes it 4× higher”, onset “≈3.20” | The factor 4 is 1/(1+γ) of the Allesina–Tang ellipse. The nonlinear web needs no help to pass the linear threshold, because species die out: random pairwise webs at σ = 1.5 are all linearly unstable, none blows up and 51% of species survive. The script printed the end of the grid (3.20) as an onset for predator–prey, which has none. The explorer said γ = −0.75 compresses the spectrum “vertically”; it narrows it horizontally and stretches it vertically | App card, explorer, script |
| E508 | Spiral vortices “protect 100% biodiversity until diffusion annihilates them” | The count is of 2×2 plaquettes holding all three species, so it is zero once a species is gone: the correlation is by construction. In runs where three survive it does not fall towards zero (about 20–40 on the 22×22 grid). No spiral wave or wavelength was identified or measured; this lattice rule (replacement only, no empty sites) is reported not to form clear spirals (He, Mobilia, Täuber 2010, from memory) | App card, explorer, script |
| E509 | An “exact extinction cliff”: 100% → 0% at D ≥ 12 | The location depends on run length and size. Coexistence at D = 0.75 is 0.94 after 180 sweeps and 0.12 after 2,880; at D = 3 it is 0 after 720 (audit run). On a 44×44 grid every run keeps three species at D = 12 after 180 sweeps. The swap step updates many overlapping pairs at once, so it creates and destroys individuals (net about 2–6 per batch) instead of only moving them. With non-overlapping swaps coexistence still falls with D, sooner (D = 6: 0 against 0.12–0.25). D counts swap batches; swaps attempted per predation attempt are 0.7 D. The mobility threshold is Reichenbach, Mobilia and Frey's result for a model with reproduction and empty sites, not reproduced here | App card, explorer, script |
| E510 | “74× velocity-vortex unbinding” (0.3 → 22.3) | 22.3 is what independent random headings give on the same 8×8 grid (20.7 ± 3.9). 0.3 is two windings in six snapshots (0.0 at η = 0.25), so the ratio has no meaning. Windings rise as order is lost; no pairing, binding or unbinding was measured | App card, explorer, script |
| E511 | “Sharp criticality η_c = 0.55” with a clustering peak and “traveling density bands” there | 0.55 is the grid point of largest susceptibility at N = 200 (8 seeds, longer runs: 2.10 against 1.62 at 0.45). At N = 800 the larger value is at 0.45 (7.2 against 3.9). The script's own clustering maximum is at η = 0.05. The “+10.2% hump” at 0.45 is small in longer runs (8.0% against 7.3% at 0.35, audit run), and +31.2% at η = 0.05 becomes 17.8%: it depends on run length. No bands were measured. β₁ of single snapshots is not monotone (5.2–15.5, Poisson 17.6). The script header says N = 256; it runs N = 200 | App card, explorer, script |

**What survives.** The saved JSON and the eigenvalue, Lotka–Volterra, lattice and flocking computations. The sampled spectra follow the elliptic law (mean error of the largest real part 0.09). Nonlinear webs persist past the linear threshold with fewer species. A negative term of higher order than the interactions prevents runaway growth, even a weak one. In the lattice game, at a fixed run length and size, faster swapping lowers the chance that all three species remain. In the flock, polarisation falls and plaquette windings rise as noise grows, and ordered flocks are more clustered than random points. May's bound, the elliptic law, the mobility effect and the Vicsek transition are published (from memory; priority was not checked).

Not examined: other community sizes or abundances; Lyapunov exponents or longer runs for the gLV dynamics beyond one; random tensors with a matched mean; extinction times against size for the lattice game; a Vicsek finite-size study (two seeds at N = 800) or the order of the transition; β₁ over many snapshots. No manuscript reports #13. Discovery #15's script (`circumpunct_occam_discovery.py`) repeats “vortices govern survival” and “Vicsek 74× defect unbinding”; left for #15's audit.

### Discovery 14 (black-hole quasinormal-mode pseudospectra, overtones and horizon echoes)

A rerun of the unchanged script reproduced the saved JSON exactly (all values except the runtime). Checks: `d14_roundoff_convergence_and_causality`. “Audit run” marks numbers from runs that the check does not repeat. Frequencies are Mω.

| # | Claim | What is the case | Where it appeared |
|---|---|---|---|
| E512 | An “8-digit match to Leaver” for the discretisation, with overtones n=0…3 | At N=96 in float64 the errors are 6.2×10⁻⁹, 3.9×10⁻⁷, 0.029 and 0.20: the saved n=2 and n=3 values are not those modes. This is roundoff. In 40-digit arithmetic (audit run) the same grid gives 6.2×10⁻⁹, 8.3×10⁻⁹, 5.6×10⁻⁹ and 2.1×10⁻⁸, and float64 itself does better on a smaller grid (6.3×10⁻⁷ for n=2 at N=48). “6.17×10⁻⁹” is the n=0 figure alone, at the level of rounding in the 8-digit reference | App card, explorer, script |
| E513 | At ε=10⁻⁸ the n=2 overtone moves 1,660,971× farther than n=0; overtones are “shattered” by O(1) | The saved n=2 and n=3 shifts are roundoff. On the script's N=88 matrix, reordering rows and columns alone “moves” n=2 by 0.025, and ε=10⁻¹⁴ by 0.020, more than the saved 0.0045 at ε=10⁻⁸. In 40-digit arithmetic (N=96, Newton-tracked, audit run) the shifts of n=0, 1, 2 at ε=10⁻⁸ are 2.7×10⁻⁹, 2.8×10⁻⁷ and 3.7×10⁻⁵ (ratio about 14,000); at 10⁻⁵ the ratio is 8,400, at 10⁻³ it is 810. N=64 and N=96 agree for n≤2. n=3 does not agree between them for ε≥10⁻⁶. The ripple's amplitude in the potential term q is 12ε, not ε | App card, explorer, script |
| E514 | A “10¹⁰× condition-number blow-up”, κ₀=446 to κ₂=1.14×10¹², and an “exact” pseudospectrum | The values depend on the grid. κ₀ is 19, 47, 107, 446 at N=32, 48, 64, 96 and keeps rising; in 40 digits κ₃ goes from 4.2×10⁸ (N=32) to 4.3×10¹⁷ (N=96), and the saved κ₂ and κ₃ are also affected by roundoff (40-digit κ₂ at N=96: 1.5×10¹³). The plotted σ_min grid is at N=42; at Mω=0.37−0.3i log₁₀σ_min is −6.3, −7.9, −9.8 at N=42, 64, 96. κ_n rises with n at every grid tried. That the energy-norm pseudospectrum of this problem does not converge with N is published (Boyanov et al. 2024, from memory) | App card, explorer |
| E515 | Causality keeps the prompt ringdown “100.000% invariant”, “even at ε=10⁻²” | The bump used sits at r*=−14 (units of 2M), inside the potential barrier: its signal cannot reach the observer before the 42M window ends, so even ε=1 changes that window by only 0.1%. Move it and the answer changes: at r*=−4, ε=1 changes the window by 40%; at r*=+6 and +18, ε=10⁻² changes it by 7% and 5%, and ε=1 by more than 90%. A wall at r*=−10 with R=0.65 changes it by 13% (audit run). Overlap hides this: 99.8% overlap goes with a 7% difference | App card, explorer, script |
| E516 | Frequency-domain destruction and time-domain invariance are shown for the same perturbation (“decoupling paradox”) | Two different perturbations were compared: the ripple at r=8M for the frequencies, the near-horizon Gaussian for the waveform. Putting the ripple itself into the time evolution gives a prompt change of 0.6% at ε=10⁻² (overlap 99.998%) and 0.06% at 10⁻³ (audit run). So the mild statement holds for that ripple. It is not shown as a general protection (E515) | App card, explorer, script |
| E517 | SNR₉₅ of 7.2, 57.8 and 1,441 as detectability for GW150914, LIGO O5 and Einstein Telescope / LISA | Each is 2.326 divided by ‖Δh‖/‖h‖ for two exactly known toy waveforms in white noise. No detector noise curve, masses, antenna response, parameter marginalisation or data enters; the wall position and R are hand-chosen; “SNR 10” was a label. The “Monte Carlo verification” draws from the assumed Gaussian, so it can only confirm the formula. AUROC 95% is not a detection threshold used in gravitational-wave searches. The “dirty” figure depends on position: about 39 for the same ε at r*=+6 (audit run). The wall boundary at R=0 itself differs from the open boundary by 0.5% (SNR₉₅ 479) | App card, explorer, script |
| E518 | “Exact” operator, boundaries, norm, evolution and echo scaling; a ringdown fit good to 0.22% | These are discretisations; the boundaries are first-order. Echo amplitude linear in R follows from the linear wave equation. The 0.22% is for one window: other windows give Re Mω from 0.355 to 0.376 (audit run). “GW150914”, “Nariai arcs” and an AUROC “cliff” have no support in the code; the curves are smooth | Explorer, script |
| E519 | The script header gives q(σ)=ℓ(ℓ+1)−(1−s²)σ | The code, correctly, uses ℓ(ℓ+1)+(1−s²)σ | Script |

**What survives.** The saved JSON reproduces. The operator is the right one: in exact enough arithmetic its n=0…3 eigenvalues agree with Leaver. The fundamental mode's shift under this ripple is linear in ε, and higher overtones move much farther (n=1 about 100×, n=2 about 10⁴× at small ε). κ_n rises with n at fixed grid. The 1+1D evolution gives a ringdown near the n=0 frequency; the same ripple changes that waveform only slightly. A reflecting wall produces delayed pulses proportional to R, moving the wall 8 units inward in r* delays them by 32M, and the echo figures are stable under halving the grid step (audit run). The SNR₉₅ values are correct for the stated idealised problem. Quasinormal-mode spectral instability (Nollert 1996; Jaramillo, Macedo, Al Sheikh 2021), instability even of the fundamental under distant bumps (Cheung et al. 2022), the comparative robustness of the time-domain signal (Barausse, Cardoso, Pani 2014; Berti et al. 2022) and horizon echoes (Cardoso, Franzin, Pani 2016) are published. All references are from memory; priority was not checked.

Not examined: other ℓ or spin; the ripple's shifts at ε=10⁻² in high precision; whether n=3 converges on larger grids; other ripple shapes or random perturbations; a converged pseudospectrum in a higher-order norm; the pole branch along the imaginary axis; echo templates against real or coloured noise; the Δt = 4M|ln δ| formula beyond the one wall shift. No manuscript reports #14. Discovery #15's script (`circumpunct_occam_discovery.py`) repeats “1,660,971× overtone shift vs 100.000% causal prompt invariance”; left for #15's audit.

### Discovery 15 (a Rényi-2 penalty, small bilinear models, a degree-4 readout and a cross-discovery table)

A rerun of the committed script did not reproduce the saved JSON bit for bit: the pinned-norm ℤ₃₁ arms were made with 2200 epochs while the script ran 1800 (E527); other arms differ slightly in some seeds, with the same grok counts in the 60% sedenion arm. “Audit run” marks numbers over 10 or 20 seeds (0–19, each setting split and weights) that the check does not repeat. “Reach 95%” means at some checkpoint. Checks: `d15_penalty_small_models_and_degree4`.

| # | Claim | What is the case | Where it appeared |
|---|---|---|---|
| E520 | The “Circumpunct principle”: a law ⊙ = (• ⊥ ○) with an “exact radial orthogonality” | ⊙ is a name. S₂ = −log(‖K‖²/Tr(K)²) is the Rényi-2 entropy of the centred Gram spectrum, with maximum log(n−1) on a regular simplex; the inverse participation ratio and frame-potential/Welch bounds behind it are classical (from memory). ⟨∇S₂, E_c⟩ = 0 holds for every differentiable scale-invariant function (Euler, as E429) and concerns the gradient, not the AdamW step. The closed-form gradient is right | App card, explorer, script header |
| E521 | S₂ “replaces” the eigendecomposition term, “6.16× faster” | It is a different function (S₂ ≤ S_eff), so it is a substitute, not a faster computation of the same term. The 2–6× times the penalty alone; 6.16× is at n=256, which no training run uses. Whole runs were about 1.2× (O₃₂) and 1.1× (ℤ₃₁) faster. Pinned-norm ℤ₃₁ at 2200 epochs (audit run, λ=0.6 for both): S₂ reaches 95% on 10/20 seeds and S_eff on 8, earlier on 10 and later on none; without a term 0/20. O₃₂ at 59,200 parameters: 9/10 each, median epoch 1150 against 1125. λ was not tuned per term | App card, explorer, script |
| E522 | O₃₂ “compressed 23.1×” to 2,560 parameters, beating the full model “in accuracy, variance, and speed” with the new term | 23.1 is a ratio to a much wider model than the task needs, at a different weight decay; 2,560 is still 2.5 times the number of entries. Accuracy does hold (audit run: 99.6% against 97.3–97.7%), at no fewer epochs (median 1275 against 1125–1150). The result is not S₂'s: with S_eff 10/10 seeds reach 95% (99.9%). Without a term, the saved setting reaches 95% on 2/10 seeds, learning rate 0.01 on 7/10 (best found; weight decay 0.25–4, four learning rates, 8000 epochs) | App card, explorer, script header |
| E523 | “Sub-table grokking” on ℤ₃₁ (410 parameters, 99.3%) and M₃₂ (976) by the Circumpunct method | The 99.3% is the arm **without** the penalty; with it the same model ended at 85.3% (2/3 reach 95%). Audit run, 20 seeds, reach 95% without/with the penalty: 222 parameters 16/8, 312: 14/1, 410: 20/8. A smaller λ=0.05 reaches 95% often (17/20) but never ends there. M₃₂ does well either way (19/20 without, 18/20 with; the term is earlier, median 750 against 1225). The ℤ₃₁ model is commutative by construction, and on average 43% of its held-out pairs have the mirrored pair in training | App card, explorer, script |
| E524 | Fewer parameters than entries is “True MDL compression” | A count of floats is not a description length. 410 float32 weights are 13,120 bits against 4,761 for the ℤ₃₁ table; 976 are 31,232 against 5,120 for M₃₂. No quantised or coded model was measured. (The ℤ₃₁ table also has a one-line description.) | App card, explorer, script |
| E525 | The degree-4 readout “shatters” the sedenion wall (3/3 at 96.2%); the header “proves why” bilinear models stop near 82% | The bilinear arm ran only at 55% of pairs, weight decay 2, 2800 epochs; the 3/3 is at 60%, where no bilinear model was run, and 96.2% is the mean best checkpoint (final 95.8%). Audit run, 10 seeds, 3800 epochs, 60%: degree-4 reaches 95% on 6/10, mean 95.4% (93.2–98.5); bilinear at weight decay 4 on 2/10, mean 92.9% (87.8–96.1); other bilinear settings (weight decay 2, 3, 6, 8, a doubled learning rate) were no better. At 55%: 91.9% against 90.2%. So the degree-4 model is somewhat better at the settings tried, and there is no fixed ceiling. The capacity argument was already withdrawn (E4, E439). Degree-4 without the penalty (weight decay 2, 60%) reaches 70.0% (0/10). The over-factorised arm changes width, rank, weight decay and λ at once, so it says nothing about simplicity. The Latin control is 5.9% (header: about 4%; chance 3.1%) | App card, explorer, script header |
| E526 | The table “unifies all 15 discoveries across all 8 constellations” | Typed by hand, it omits #01–#03 and #08, and pairs two words per entry with no shared quantity or test. Its rows repeated claims since withdrawn: #04 (E429–E434), #05–#07 (E439, E451–E453), #09 (E471, E472), #10 (“4.74 dB gap on enwik8”, E480), #11 (E489, E491, E493), #12 (E496, E501, E502), #13 (E508, E510), #14 (E513, E515, E516) | Explorer, script, JSON |
| E527 | Explorer simulator showing “pure tangential flow ∇S₂” with “Radial ΔR 0.000000”; captions; reproducibility | The simulator uses a hand-chosen pairwise force, not ∇S₂, and the ΔR text was typed. The sub-table chart and a headline tile showed the no-penalty value beside the penalty claim; one sedenion bar (#05, 37.67%) is typed from another setting. The saved ℤ₃₁ sphere arms used 2200 epochs; the script now does too. ROADMAP listed #15 as “Thermodynamic Muon speed limits”, which is #21's subject | Explorer, script, ROADMAP |

**What survives.** The S₂ formula, its gradient and the radial identity. S₂ is a cheap eigendecomposition-free penalty that on pinned-norm ℤ₃₁ does at least as well as the Shannon term. A 2,560-parameter bilinear model with a spectral penalty learns O₃₂ at 55% data on every seed tried, more accurately than the 59,200-parameter one. Very small models learn the ℤ₃₁ and M₃₂ tables from part of the pairs. A degree-4 readout does a few points better than the bilinear models tried on S₃₂. A random Latin square stays near chance. Priority was not checked.

Not examined: λ tuned per penalty; quantised or coded model size; full-table accuracy of the small models; tuning of the degree-4 model beyond one change of weight decay (4: mean 95.0%, 6/10 reach 95%), longer sedenion runs or other degree-4 forms; a seed split separate from the initialisation; why the penalty hurts the tied ℤ₃₁ models. Figures were not re-derived for #16, whose card builds on “the 1-line Circumpunct law”; left for its audit. No manuscript reports #15.

### Discovery 16 (bilinear MLPs, an S₂ penalty and prefix products in small Transformers)

The saved enwik8 arms rerun within about 0.007 bpb (not bit for bit). “Audit run” marks numbers from reruns that are not in the data file; the check repeats only a few. Enwik8 bits per byte are on the 8,192 validation bytes the script scores unless marked “all” (all 150,000). Checks: `d16_init_scale_penalty_collapse_and_group_control`.

| # | Claim | What is the case | Where it appeared |
|---|---|---|---|
| E528 | A language model on “real Wikipedia” reaching 3.245 bpb, validated on 150k unseen bytes | Only 8,192 validation bytes are scored; on all 150k the same models are about 0.12 bpb higher. The tied N(0,1) embedding makes the first loss 80–85 nats (uniform: 5.5). Every arm trails an order-2 count model fitted on the same training bytes (3.06; order 3: 2.46; all bytes 3.21 and 2.74). Audit run, std-0.02 initialisation, 600 steps, 2 seeds: GeLU 2.73, SwiGLU 2.53, bilinear 2.46 (all: 2.89, 2.75, 2.69). The arms compare early training from a poor start. | Card, explorer, script, paper |
| E529 | Bilinear + S₂ “beats GeLU (−0.211) and SwiGLU (−0.072)”; S₂ “improves all 3 architectures” | The −0.211 is mostly the MLP form (without any penalty −0.195), and SwiGLU is compared without the penalty (with it the gap is −0.053). In the saved 2 seeds the penalty is worse on seed 42 for bilinear and SwiGLU. Audit run, saved setup, 5 seeds, all bytes: without → with S₂: GeLU 3.593 → 3.531 (better 5/5), bilinear 3.446 → 3.406 (4/5), SwiGLU 3.495 → 3.462 (4/5). The gain holds in this setup. With 2,400 steps and std-0.02 initialisation (1 seed) the three unpenalised MLPs are level on all bytes: 2.275, 2.284, 2.276. No learning-rate tuning was done for any of them. | Card, explorer, paper |
| E530 | “Zero activation” Pure-⊙ | The MLP has no elementwise activation, but u⊙v is its nonlinearity: a gated linear unit with no gate function (the “bilinear” variant of Shazeer 2020; from memory). Attention softmax and LayerNorm remain. Parameter counts match the GeLU model within 0.4%. | Card, explorer, script, paper |
| E531 | Standard GPTs “collapse” to rank 4.5 and S₂ “rescues” it 6.2× (card: 8.8×); Anti-S₂ gives “total rank-1 collapse” | r_eff = exp(S₂) of 256 hidden states is the participation ratio of their covariance spectrum, and the penalty maximises it (on the first sequence of each batch), so its rise is not a separate finding. 6.2× is GeLU; bilinear and SwiGLU are 5.3× and 5.1×. Anti-S₂’s 1.1 is one direction carrying 93–95% of the variance: after the final LayerNorm r_eff is 4.5–5.8 against 4.9–5.1 for the baseline, and it costs 0.01–0.05 bpb on all bytes (2 seeds). The mean cosine stays 0.97 with or without the penalty. With std-0.02 initialisation the unpenalised models have r_eff 8–11 at that layer and 17–19 after the LayerNorm, and mean cosine 0.18. | Card, explorer, script, paper |
| E532 | S₂ is a general remedy (“rank thermostat”) | Audit run, std-0.02 initialisation, λ = 0.05: GeLU and bilinear end at 4.96 bpb on both seeds (order-0 count model: 4.95), still so at 2,400 steps; SwiGLU 3.14 and 3.99 against 2.53. λ = 0.005 and 0.0005, GeLU and bilinear, 2 seeds: no collapse, mean within 0.01 bpb of no penalty, although at 0.005 r_eff roughly doubles. Why the larger weight fails was not tested. | Card, explorer |
| E533 | A λ “Goldilocks” optimum near 0.03–0.05 | The saved sweep (1 seed, 500 steps) has its lowest bpb among λ ≥ 0 at λ = 0: 3.428, against 3.435, 3.448, 3.446 for 0.01, 0.03, 0.05. Only r_eff rises with λ. | Script, explorer |
| E534 | Bilinear MLPs “double the horizon”; a 2^D law that “scales cleanly with depth”; SiLU “distorts” multiplication; S₂ above |S₄| = 24 hurts (“rank-matching principle”) | Holds: in 2 layers the bilinear model is ahead at position 4 (saved 91.0% against GeLU 15.7% and SwiGLU 41.8%; audit run, 8 seeds, 72.8 / 15.2 / 26.6, bilinear below 50% on 3 seeds; at 3,000 steps, 3 seeds, 93.7 / 43.8 / 50.7). Not a law: with 1 layer GeLU is far ahead at position 3 (67.9% against 25.9%, 3,000 steps); the saved 3-layer bilinear is below the 2-layer one at position 4 (71.2 against 91.0), and at 3,000 steps slightly above (97.4 against 93.7) with one seed of three solving all six positions. The SiLU explanation was not tested. With S₂ one saved seed is worse (70.7) and one better (96.7) than without. | Card, explorer, script, paper |
| E535 | A₅ shows Barrington’s NC¹ wall; “TC⁰ ⊊ NC¹ Verified” | All A₅ runs fall to 2–4% at position 3 (chance 1.7%). Audit run with the same budget: the dihedral group of order 60 (solvable) gives 1.9–4.9% and the cyclic group of order 60 gives 2.5–5.4% there, GeLU and bilinear alike. So the fall is not from non-solvability; 8,000 training words cover at most 3.7% of the 216,000 triples. Barrington’s theorem concerns words of unbounded length, and TC⁰ ≠ NC¹ is an open problem (from memory); no experiment at length 5 bears on it. | Card, explorer, script, paper |

**What survives.** The bilinear MLP trains, matched in size to the GeLU one, and in the saved setup it and SwiGLU are ahead of GeLU at 600 steps (5 seeds). In that setup the S₂ penalty lowers bpb a little on average and raises the penalised participation ratio about 5–6×; the embedding-table version does neither (2 seeds). With std-0.02 initialisation the gated MLPs are still ahead at 600 steps (2 seeds). On S₄ in two layers the bilinear MLP reaches position 4 far more often than GeLU or SwiGLU.

**Not examined:** learning-rate or schedule tuning per MLP; more than one seed or longer than 2,400 steps with the std-0.02 initialisation; λ between 0.005 and 0.05 there, or a penalty on more than one sequence; why the penalty collapses the small-scale models; why bilinear layers help on S₄ at depth 2 but not depth 1; whether more data or steps lets any model pass position 3 on the order-60 groups; novelty (not searched). #18, #19, #20 and #24 build byte models with the same tied, default-initialised embedding (read, not run): their enwik8 figures may be affected and are left to their audits. #17 reads #16’s saved S₄/A₅ numbers. `verify_paper_numbers.py` matches its 135 strings; it still fails on the Centennial seal, as before this change.

### Discovery 17 (SO(k) state-space models on group word problems)

Check: `d17_selected_seeds_forced_solid_and_baselines` (about 20 s). The saved A₅ SO(3) runs reproduce exactly on PyTorch 2.10.0, CPU. Settings not in `research/barrington_so_ssm_data.json` come from audit reruns of a few seconds to a minute each.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E536 | SO(3) and SO(4) reach 100% at L=1,000 on A₅ | These are chosen seeds. The length curve uses seed 137 for SO(3) and seed 42 for the baselines; SO(3) seed 42 is at chance. Seeds (of 5) with at least 95% at L=1,000: SO(3) 3, SO(4) 1, SO(5) 0. The 3-seed table's SO(4) mean at L=1,000 is 47.8% | Card, explorer, script, paper |
| E537 | “Exact |λ|≡1” gives 100% at any length (“infinite horizon”) | Orthogonality keeps the state's norm, not its accuracy: learned rotations are approximate and errors add up. The plotted SO(4) model scores 66% at L=3,000 and 8% at 10,000 (120 sequences each). On ℤ₃₁, SO(2) scores 0% at L=1,000 on 4 of 5 seeds | Card, explorer, script, paper |
| E538 | Accuracy “snaps” at the smallest faithful dimension; SO(4) 5/5, escaping an RP³ cut locus | SO(5) fails on every seed at L=128, ℤ₃₁ fails in SO(3) though SO(3) contains SO(2), and SO(4) is 3/5 at L=128, not 5/5. Representability does give a lower bound (S₄ and A₅ fail in k≤2). No test of a cut-locus mechanism exists | Explorer, script, paper |
| E539 | The icosahedron, octahedron and golden ratio “emerge”; φ̄ to 6 figures | A model that multiplies one rotation per token and reads the group element linearly solves the task by learning a representation. A faithful representation of A₅ in SO(3) is the icosahedral rotation group and of this S₄ one the cube's, so traces and solids follow from success. The analysis picks the solid: orbiting a 5-, 3- or 2-fold axis of the same matrices gives 12, 20 or 30 points. The −0.618034 is a mean of 12 traces that are each off by up to 4·10⁻⁴; the φ mean is off by 7·10⁻⁵ | Card, explorer, script, paper |
| E540 | Backpropagation does this from pure noise | In about a third of starts. A₅ in SO(3): 4 of 10 seeds with the script's penalty (λ=0.5 on the spread of the 60 matrices, not stated in card, explorer or paper), 3 of 10 without; the others stay at chance even at the training length. The matrices shown are the lowest-defect successful seed | Card, explorer, script, paper |
| E541 | Diagonal “Mamba-1” SSM shows the commutative wall; solves abelian ℤ₃₁ | It solves ℤ₃₁ only at the training length (5.6% at L=24), so its length failure is not about commutation. SO(2) on ℤ₃₁ is itself a one-mode diagonal model. The tested model adds an input term, so its steps do not commute, and it has none of Mamba's other parts. That commuting linear transitions cannot represent A₅ is true and known; a version with the added term removed also stays at chance | Card, explorer, script, paper |
| E542 | A GRU cannot learn A₅ (1.2%) | Undertrained: 1,600 steps. With d=128 and 20,000 steps it reaches 99.7–99.8% at L=6 (2 seeds), then 52–60% at L=24 and at most 7.6% at L=128. It did not extrapolate | Card, explorer, script, paper |
| E543 | Unconstrained GL(4) learns A₅ and then drifts because |λ|≠1 | It had a lower learning rate, weight decay and fewer steps than SO(k), and it never learned the group law (defect 1.7–2.8), so its fall is not drift of a learned representation. Other learning rates, orthogonal initialisation and 10,000 steps were tried: **none of 26 runs exceeded 40% at L=128** | Card, explorer, script, paper |
| E544 | This breaks Barrington's NC¹ wall, which stops the other models | A fixed group's word problem needs a constant amount of state read left to right; NC¹-completeness concerns circuit depth and is no barrier to a recurrence. With these settings other groups of order 60 are *harder* for the SO(k) model: dihedral D₃₀ in SO(3) and cyclic ℤ₆₀ in SO(2) or SO(3) reach 95% at L=6 on no seed (5 each, with and without the penalty), while D₃₀ in SO(4) does on 4 of 5. The Transformer figure from #16 is no barrier either (E534) | Card, explorer, script, paper |
| E545 | “180-float” model | 180 free rotation angles per task, stored as 540 numbers, plus a 600-parameter readout: 1,140 parameters | Card, explorer, script, paper |
| E546 | A new paradigm | From memory, not re-checked: matrix-exponential orthogonal RNNs (expRNN, Lezcano-Casado and Martínez-Rubio 2019; unitary RNNs, Arjovsky et al. 2016), networks learning group representations (Chughtai et al. 2023) and the “illusion of state” for commuting SSMs (Merrill et al. 2024) are published | Card, script |

**What survives:** an SO(k) recurrence trained only at L=6 can learn S₄ and A₅ (and ℤ₃₁) and then stay at 100% far beyond the training length. The three successful A₅ SO(3) seeds checked were still at 100% at L=100,000 (200 sequences each); their matrices are near an exact representation (projecting to one leaves defect about 10⁻¹⁵), which would be exact at any length in exact arithmetic. Neither the GRU, the diagonal nor the unconstrained model extrapolated in any setting tried. The saved numbers, trace counts and solids are as reported for the runs they come from.

**Not examined:** tuning of the SO(k) learning rate, penalty or steps; why seeds fail; how long the SO(3) models last beyond L=100,000; real Mamba or S4 layers; gated or normalised matrix recurrences; longer GRU training than above or training on longer sequences; the Transformer baseline beyond what #16's audit covered; ℤ₃₁ and S₄ beyond the saved runs.

### Discovery 18 (two-reflection SO(4) state mixer: enwik8, recall, S₄)

Check: `d18_two_reflections_init_counts_and_unconstrained_control` (about 8 s). Rows marked “audit” come from scratchpad reruns on MPS (about an hour in total) that are not in the saved data. A rerun of the saved enwik8 setup reproduces its 8,192-byte figures within 0.02 bpb.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E547 | The Cartan–Dieudonné theorem gives the SO(4) transitions H(u₁)H(u₂); “Lie SO(k) state tracking” from #17 | The theorem needs up to four reflections for O(4). Two give only rotations that fix a plane (a 5-dimensional set in the 6-dimensional SO(4)). The step matrix is diag(g)·M, a contraction, and has an input term: not #17’s recurrence | Card, explorer, script, paper |
| E548 | “Linear-time”, “100% GPU-native” O(log T) scan | The scan is causal and equals the loop to float32 precision, with O(log T) depth. It does O(T log T) matrix products (1,538 against 127 at T=128). In the saved runs pure SO(4) trained 3.9× slower than attention (82.8 against 21.3 s). No incremental inference was written or timed | Card, explorer, script, paper |
| E549 | The enwik8 shootout ranks the mixers; SO(4) −0.568 bpb against attention, −0.235 against diagonal | Same tied N(0,1) embedding as #16 (E528): first loss 78–86 nats against 5.5 for uniform. Audit, all weight matrices std 0.02, 450 steps, all 150k bytes, 2 seeds: attention 3.39, hybrid diagonal 2.67, hybrid SO(4) 2.64, diagonal 2.60, SO(4) 2.61. At 1,800 steps (1 seed): 2.56, 2.35, 2.34, 2.33, 2.38. **The SO(4) lead over the diagonal model does not survive.** (Std 0.02 for the embedding alone, leaving positions at 1, was worse than the saved setup and is not a fair test.) | Card, explorer, script, paper |
| E550 | “150k val”, “parameter-matched” | `eval_bpb` scores the first 8,192 bytes. On all 150k the saved setup gives (audit) attention 3.32, hybrids 2.98 and 3.01, diagonal 3.05, SO(4) 2.87. Parameters run from 657,280 to 837,376. On the scored 8,192 bytes an order-2 count model gets 3.06 bpb (attention trails it) and order 3 gets 2.46 (every saved arm trails it) | Card, explorer, script, paper |
| E551 | Non-commutative rotations are why SO(4) wins; they “break the barrier” on S₄ | The same mixer with an unconstrained 4×4 transition, scaled to the same Frobenius norm, gets 100% at all six positions on 8 of 8 seeds (audit); SO(4) gets 87.5% at position 6 (71–100; saved 2 seeds 83.4 and 99.9). On enwik8 it is also ahead of SO(4) in the saved setup (2.83 against 2.87) and at 450 steps with std 0.02 (2.55 against 2.61). A 128-unit GRU, with more parameters, reaches 75% at 600 steps and 99.8% at 2,400 (3 seeds) | Card, explorer, script, paper |
| E552 | Diagonal SSM (“M=I, commutative”) shows the non-abelian barrier | It keeps only positive real decays, and the input term makes its steps non-commuting. On the abelian ℤ₂₄ it also fails (34.5% at position 6, 3 seeds, one seed 84%; SO(4) 88.5%). With signed decays it is still weak on S₄ (26% at 2,400 steps). So the gap is not evidence about commutation | Card, explorer, script, paper |
| E553 | Hybrid SO(4)+attention is the “Pareto knee” | The diagonal hybrid recalls at least as well (99.94 against 99.75%; 100 against 99.96% on 3 more seeds); its enwik8 gap of 0.019 bpb is within the seed spread; pure SO(4) scored better than either hybrid in the same saved table | Card, explorer, script, paper |
| E554 | “Exact KV-cache memory dichotomy” on recall | Pure recurrences with this small state stay at 12–18% even at 2,400 steps (a 128-unit GRU too, audit). That is a limit of these states, not of recurrence without a KV cache: #24 reports solving it with larger blocks (not audited here). SO(4) is no better than diagonal (saved 12.1 against 17.7%) | Card, explorer, script, paper |
| E555 | “Crushes Transformers” | The attention model has 2 layers (4 on enwik8) with learned positions, and on enwik8 started at 86 nats. On S₄ it stays near 8% at position 6 even at 2,400 steps (audit); that is a result about this model, not about Transformers | Card, explorer, script, paper |
| E556 | A new architecture | From memory, not re-checked: linear recurrences with matrix state and data-dependent transitions (gated linear attention, DeltaNet, Mamba-2), associative scans for them (S5), and Householder parametrisations of orthogonal RNNs (Mhammedi et al. 2017) are published | Script |

**What survives:** the two-reflection construction needs no matrix exponential or solve, and the scan is correct and causal. In this small setup the SO(4) mixer tracks S₄ prefixes far further than the positive-decay diagonal mixer and the 2-layer attention model, on more seeds than saved and with longer training. The saved numbers reproduce. Pure recurrences with this state size fail the 8-pair recall task while attention and both hybrids solve it.

**Not examined:** learning-rate or schedule tuning for any arm; std-0.02 enwik8 beyond 1,800 steps or more than one seed there; a parameter-matched comparison; a single reflection or products of four; real S4, Mamba or DeltaNet layers; deeper attention on S₄; S₄ at longer lengths; a speed comparison at long T; recall with larger states (left to #24’s audit). #19, #20 and #24 build on this mixer and the same embedding (read, not run). A conclusion sentence of Preprint 2 still carried #17’s withdrawn Barrington and “emergent solids” wording and is corrected now; its title, abstract opening and introduction keep the “Illusion of State” framing. `verify_paper_numbers.py` matches its 135 strings; it still fails on the Centennial seal, as before this change. No LaTeX here; not compiled.

### Discovery 19 (small RoPE byte model against SO(4) mixers: longer windows and layer order)

Check: `d19_window_counts_causality_and_diagonal_recall` (about 15 s). Rows marked “audit” come from scratchpad reruns on MPS (about an hour in total, partly in parallel) that are not in the saved data. A rerun of the saved setup at seed 42 gives, for the attention model at T = 128, 256, 512, 1,024: 2.41, 2.92, 3.67, 4.37 (saved 2.42, 2.89, 3.59, 4.28).

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E557 | Beats “Llama-3” at “deep convergence” | The baseline is a 4-layer, 128-wide byte model (RoPE, RMSNorm, SwiGLU) with 819,840 parameters, against 672,512 for the SO(4) model. Every saved curve is still falling at step 800 (by more than 0.04 bpb over the last 160 steps). The 4.92M “bytes” are samples from the first 1.8M | Card, explorer, script, paper |
| E558 | Pure SO(4) wins by 0.31 bpb (2.140 against 2.449) | The tied `nn.Embedding` keeps its N(0,1) default; first loss is 98–117 nats in the audit reruns (5.5 for uniform). Audit, all embedding and linear weights std 0.02, 800 steps, 2 seeds, T = 128: attention 2.08, SO(4) 2.08, diagonal 2.05, unconstrained transition 2.03. On all 150k validation bytes: 2.35, 2.36, 2.33, 2.34. **The SO(4) lead over attention does not survive** | Card, explorer, script, paper |
| E559 | “32,768 val bytes each” (paper, script comment) | Each T scores 8,192 bytes: 4 batches of 2,048. On all 150k the saved setup at seed 42 gives (audit) attention 2.67, SO(4) 2.44 at T = 128 | Script, paper |
| E560 | “Llama-3 explodes” at 8× length (+1.92 bpb); SO(4) has “4.83× lower perplexity” | RoPE attention was run, unrestricted, over distances it never saw in training. Audit: the same weights with a 128-key sliding window give 2.41, 2.39, 2.38, 2.38 at T = 128 to 1,024 (std 0.02, 2 seeds, at T = 1,024: 2.03, against 3.46 unwindowed and 2.04 for SO(4)). No retraining, no change to the weights. RoPE position interpolation and rescaling methods exist (from memory); they were not tried | Card, explorer, script, paper |
| E561 | SO(4) “improves monotonically” to 8× length | Every T scores the same bytes, and a causal model’s output before position 128 does not depend on T (checked). Longer windows leave fewer bytes with a short context: at T = 128 the first 16 positions cost 2.4–2.6 bpb against 1.9–2.1 for positions 64–127. Windowed attention “improves monotonically” too, as do the diagonal and unconstrained recurrences (audit: diagonal 2.05 → 2.00) | Card, explorer, script, paper |
| E562 | These scores show strong language modelling | Byte count models (Witten–Bell, fitted on the same 1.8M bytes) get 2.144 (order 4) and 2.077 (order 5) on the scored bytes. Order 5 beats every saved arm at T = 128; order 4 beats saved attention by 0.30 | Card, explorer, script |
| E563 | Zero-activation Pure-⊙ beats SwiGLU inside RoPE by 0.144 bpb | One seed against a 2-seed mean, from the poor initialisation. Audit, std 0.02, 2 seeds: ⊙ 2.05, SwiGLU 2.08, within the seed spread (SwiGLU’s two seeds differ by 0.06) | Explorer, paper |
| E564 | “Induction-Sandwich Law”, “Theorem”: attention first is “information-theoretically unable”; SO(4) first binds pairs by non-commutative rotation (+82.5 points) | The saved numbers are right. Audit, 5 seeds: [R,S,S] 16.8% (15.7% at 1,800 steps, 2 seeds), [S,R,S] 99.8%, **[D,R,D] 99.9%, unconstrained [F,R,F] 100.0%**, two layers [S,R] 99.8% and [D,R] 100.0%, [R,R] 100.0%. So rotation and non-commutativity are not needed. Nothing is information-theoretically impossible for the network; the true statement is narrow: a first attention layer on token-only inputs has a score for position s that does not depend on the token at s−1. Needing a previous-token step before a matching step is the known induction-head composition (Elhage et al. 2021, Olsson et al. 2022; from memory). A fixed one-step shift added before a single attention layer gets 40%, so the form of the first step matters. The all-recurrent [S,S,S] ranges from 16% to 47% by seed (mean 32%; saved 2 seeds 43.6%) | Card, explorer, script, paper (now a proposition about one layer) |
| E565 | SO(4) is what extrapolates; “0% KV” against 100%; 3:1 SO(4) beats 3:1 diagonal by 0.54 bpb at T = 1,024 | With std 0.02 the diagonal and unconstrained mixers are ahead of SO(4) at every T. The hybrids’ growth comes with their one unwindowed attention layer: with std 0.02 at T = 1,024 the ranking of the hybrids is reversed (diagonal 2.02, SO(4) 2.09, 2 seeds), and with a 128-key window they are 1.97 and 1.98. Windowed attention also has bounded memory. Pure SO(4) took 2.8× as long to train as attention (180 against 65 s). As in E547–E548, two reflections give only simple rotations and the scan does O(T log T) work | Card, explorer, script, paper |

**What survives:** the saved numbers reproduce. In these small models a recurrence trained at T = 128 can be run at T = 1,024 without losing accuracy, with or without orthogonality, while unrestricted RoPE attention trained at 128 cannot. In a 3-layer stack with one attention layer, putting it first fails, and any of the three mixers before it is enough.

**Not examined:** learning-rate or schedule tuning; longer training than 800 steps on enwik8; a parameter-matched comparison; windows beyond 1,024; sliding windows other than 128 keys; RoPE interpolation or rescaling; speed or memory of incremental inference; real Llama, Mamba or DeltaNet layers. The BPE results (#20) and the Muon runs (#21) use unwindowed attention (read, not run); #21, #23 and #24 import #19’s blocks. `verify_paper_numbers.py` matches its 135 strings; it still fails on the Centennial seal, as before this change. No LaTeX here; not compiled.

### Discovery 20 (small BPE-1024 models, residual-stream rank, and Layer-0 SO(4) rotations)

Audit reruns (from scratchpad scripts, not saved in the repository, MPS) used the script's tokenizer, blocks, schedule and scored tokens. Reruns of the saved attention setup gave 2.87 and 3.05 where the JSON has 2.97 and 3.29, so the training is not bit-reproducible. All bpb values below are on the script's nominal scale (E567) unless marked.

| # | Claim | What the check shows | Where |
|---|---|---|---|
| E566 | 3:1 SO(4) beats “Llama-3” by 0.322 bpb with 10.8× less spread | The baseline is a 4-layer, 128-wide model with 918,144 parameters (hybrid 807,648), 550 steps, curves still falling. The tied `nn.Embedding` keeps N(0,1); first loss is about 123 nats for attention (6.9 for uniform). Audit, embedding and linear weights std 0.02, 2 seeds, T = 128: attention 2.66, SO(4) hybrid 2.46, **diagonal hybrid 2.45**; four recurrent layers: SO(4) 2.52, diagonal 2.47, unconstrained 4×4 2.46. Attention with the product MLP is 2.72, so the MLP is not the reason. What is left: recurrences are about 0.2 bpb ahead of the attention-only stack at 550 steps; rotations add nothing. “10.8×” is a ratio of two 2-seed spreads that the small initialisation removes (attention 2.65, 2.68; hybrid 2.44, 2.48) | Card, explorer, script, paper |
| E567 | Bits per byte | `bpb = nats / (bytes-per-token × ln 2)` uses the 2.221 of all 135,063 validation tokens, while only the first 8,192 are scored; they average 2.333. Every saved bpb is about 5% above the true value on the scored tokens (saved attention 2.98 true, SO(4) hybrid 2.68). Rankings are unchanged | Explorer, script, paper |
| E568 | These scores show subword generalisation | Witten–Bell token count models fitted on the same 684,623 training tokens, same 8,192 scored tokens, same nominal scale: order 1 (bigram) 2.93, **order 2 (trigram) 2.62**, below every saved arm (best 2.81). A byte order-4 model on the same bytes gets 2.59 true bpb, below every saved arm’s true value. The std-0.02 reruns (2.45–2.52) do beat them | Card, explorer, paper |
| E569 | Pure SO(4) “monotonically improves” and wins 8× length | Every T scores the same tokens (as E561), and attention is unwindowed. Audit, std 0.02: attention 2.66 → 3.14 at T = 1,024, and **2.65 with a 128-key window on the same weights**. SO(4) hybrid 2.46 → 2.55, windowed 2.44; diagonal hybrid 2.45 → 2.48, windowed 2.44. At T = 1,024 diagonal (2.45) and unconstrained (2.44) recurrences are below SO(4) (2.51) | Card, explorer, paper |
| E570 | Exact SO(4) orthogonality “naturally preserves 7.4×” the rank | 38.3 against 5.2 is one layer (L2) of five. At the last layer the saved pure SO(4) model is **lower** than attention (1.57 against 1.96). Audit, std 0.02, r_eff at L2 (2 seeds): attention 8, SO(4) 40, diagonal 39, unconstrained 37. Orthogonality is not the cause. Attention is already low at depth before any training (std 0.02: 17 at L2, 3.0 at L4; recurrences rise instead). The metric uses 256 vectors of one batch; on 2,048 the pattern is the same at L2 (13, 52, 56, 54) | Card, explorer, script, paper |
| E571 | Syntax classes learn distinct rotation angles; whitespace is “clockwork” at 129.9° ± 0.2° | A Layer-0 angle and gate depend on the current byte alone: 256 fixed values. The ±0.2° is the difference between space and newline in that seed (space ranges 108°–144° over 8 seeds). For two independent random directions in R⁴ the mean angle is 126.5°; untrained models average 126–127° over all bytes, trained ones 119°–130°, and the saved class means are 122°–131° | Card, explorer, script, paper |
| E572 | “[” learns a 169.2° near-involution that pushes a wiki-link into an orthogonal state | The value is a mean over 8 heads of one seed, and the top of 33 characters with at least 20 occurrences. Audit, 8 trained runs (5 saved initialisation, 3 std 0.02): 138°–167°, always above the average (mean 147°), but top in only 3 (ranks 5, 5, 6, 7, 7 otherwise). Untrained models reach 152°–157° on their largest byte. 169° is not 180°, two reflections give only a planar rotation (as E547), and nothing measured what the rotation is used for | Card, explorer, paper |
| E573 | A 3.0× whitespace “state reset” learned by Layer-0 SO(4) | The saved numbers stand and the effect is robust (see below). 3.0 is a ratio of γ (0.69 against 0.24), not of forgetting rates (0.76 against 0.31). **It does not need SO(4)**: a diagonal transition learns it too. “Word-boundary” and “syntax circuit” are readings; no intervention was run | Card, explorer, script, paper |

**What survives:** the saved numbers are the script's. The tokenizer is learned inside the training range and the validation bytes are disjoint from it. At 550 steps on this task, models with recurrent mixers score about 0.2 nominal bpb below a 4-layer attention stack, also from a small initialisation. The trace identity for the angle of a two-reflection rotation is correct and elementary. **In every trained byte model examined, the space byte has the lowest Layer-0 gate of 33 common characters**: 8 SO(4) runs (0.22–0.29, letters 0.69–0.74) and 2 diagonal runs (0.23, 0.29; letters 0.63, 0.65). Untrained models do not show it (0.80 for both). With shuffled training bytes (1 run) space is still lowest but at 0.57 against 0.73, so part of the effect is frequency and part needs byte order.

**Not examined:** longer training (whether the attention stack catches up), learning-rate tuning, a parameter-matched comparison, a larger vocabulary or another tokenizer, windows other than 128, Layer-3 angles and gates (the saved figures are one seed), any ablation of the gate or rotation, and novelty of the space-gate observation. `verify_paper_numbers.py` matches its 135 strings; it still fails on the Centennial seal, as before this change. No LaTeX here; not compiled.

### Discovery 21 (Muon on grokking and small byte models, Fisher–Rao path lengths)

Audit reruns (from scratchpad scripts, not saved in the repository) used the script's models, optimizer class, data splits and 8,192 scored bytes; grokking on CPU, enwik8 on MPS. The saved grokking runs of M₃₂ (AdamW and Muon) reproduce step for step; the enwik8 reruns of saved settings are close but not bit-identical. “Attention” is the small RoPE+SwiGLU byte model the script calls Llama-3.

| # | Claim | What the check shows | Where |
|---|---|---|---|
| E574 | `arg max S₂ = UVᵀ`; Muon “is literally” Welch isotropy S₂ in gradient space | S₂ reaches its maximum log r at **every** c·(semi-orthogonal matrix), including ones orthogonal to UVᵀ, so it picks no direction. UVᵀ is the maximiser nearest to G (the orthogonal Procrustes / polar factor), a standard fact and the description Muon was published with. S₂ is not used by the update. Five Newton–Schulz steps only approximate it: singular values span 0.69–1.13 of the target at condition number 10 | Card, explorer, script, paper |
| E575 | A “thermodynamic speed limit of learning”, “verified” on 24 grokking runs and 8 enwik8 runs | `A·K ≥ L² ≥ d²` is Cauchy–Schwarz plus the triangle inequality: it holds for any sequence of distributions, random ones included, so it cannot fail. No time scale, entropy production or training dynamics enters; the cited stochastic-thermodynamic bound is not tested. The script checks it on the grokking runs only, not on enwik8 | Card, explorer, script, paper |
| E576 | A test-velocity “grokking soliton” fires at T₉₅ | In the saved traces the test velocity peaks at step 100 (AdamW, T₉₅ = 1,640) and 300 (Muon, T₉₅ = 620), where the train velocity is also large. At T₉₅ it is 0.5 of a peak of 27.0, and 1.9 of 13.8. There is no pulse there | Explorer, script, paper |
| E577 | Muon groks 2.41× faster on M₃₂ (and AdamW stalls on Z₃₁) | One setting per optimizer, never tuned. Both have weight decay 0.25, multiplied by lr 0.015 (Muon) and 0.004 (AdamW): Muon decays 3.75× faster per step. Audit, mean T₉₅ on 20 new seeds, M₃₂: saved settings AdamW 1,354, Muon 642; **AdamW with matched decay 571**. Tuned on seeds 42–44 and evaluated on the new seeds: first grid AdamW 83, Muon 424; extended grid **AdamW 42, Muon 300**. Z₃₁: saved AdamW 0/20, Muon 877; matched decay 14/20 at 1,189 (Muon still better there); tuned AdamW 68, Muon 323. Both best learning rates are the largest tried (AdamW 0.256, Muon 0.48) and T₉₅ is checked every 20 steps, so this does not rank the optimizers in general. It removes the saved speed-up as evidence | Card, explorer, script, paper |
| E578 | Muon “straightens” learning: η_FR +13.8 points | On M₃₂ only (+5.7 on Z₃₁). η does not track learning: on Z₃₁ momentum SGD never groks and has the highest η (58.8% against Muon’s 43.5%); on M₃₂ the Muon-on-embeddings arm groks sooner than AdamW with a lower η. It also depends on the sampling interval (M₃₂ seed 42, every 1 / 20 / 100 steps: Muon 54.8 / 58.6 / 61.9%) | Card, explorer, paper |
| E579 | Muon automatically “locks” S₂(E) onto the ETF ceiling | An untrained 32 × 64 Gaussian already has S₂ ≈ 3.03 against a ceiling of 3.43; SGD and AdamW stay near it. A near-flat spectrum is not an equiangular frame. Grokking does not need it (tuned AdamW groks with S₂ below 3.0) and it does not imply grokking (Z₃₁ Muon-on-embeddings: 3.38, 0/3) | Card, explorer, paper |
| E580 | Newton–Schulz is 6.65× faster than SVD | One CPU timing of one 128 × 341 matrix against an approximate result. Audit: 9.7×, 7.0× and 4.7× with 1, 4 and 8 threads; 5.7× at 128 × 128; slower than SVD (0.6×) at 64 × 16. Not timed on the GPU the language models trained on | Card, explorer, paper |
| E581 | “Triple-⊙” (SO(4) + Muon) wins at T = 128 and at 8× length with 2.72× lower perplexity; Muon cuts seed variance 77× | The tied `nn.Embedding` keeps N(0,1); first values are 139 and 166 bits per byte (uniform: 8). Audit, embedding and linear weights std 0.02, 2 seeds, T = 128: attention AdamW 2.68, attention Muon 2.44, SO(4) AdamW 2.53, SO(4) Muon 2.43. **The two Muon models tie.** T = 1,024: 3.37, 3.83, 2.51, 2.40 with attention unwindowed; a 128-key window on the same weights gives attention 2.63 (AdamW) and **2.39 (Muon)**. In the saved-initialisation rerun (1 seed) the window takes attention + Muon from 3.85 to 2.46. “77×” is a ratio of two 2-seed spreads (0.217, 0.0028) of which the first is not seen from std 0.02. An order-5 byte count model (Witten–Bell, same training bytes, same 8,192 scored bytes) gets 2.39 bpb, below every saved arm (2.49 or higher) | Card, explorer, paper |
| E582 | Muon “rescues” attention’s Layer-2 rank 4.04× | One layer of four. The two saved AdamW seeds are 12.9 and 4.6. Saved-initialisation rerun (seed 42), after blocks 1–4: AdamW 13.9, 12.9, 10.9, 8.4; Muon 25.1, 33.9, 20.9, 10.9. From std 0.02 (2 seeds): AdamW 19, 24, 26, 22; Muon 34, 43, 46, 32; untrained 32, 33, 26, 21. A higher rank under Muon is real at every block (1.3–1.8×, SO(4) too); the factor 4 and the word “collapse” are not supported by it | Card, explorer, script, paper |

**What survives:** the saved numbers are the script's, and the M₃₂ ones reproduce exactly. At the saved learning rates Muon groks sooner than that AdamW setting on both tables. On enwik8 at 400 steps, Muon (lr 0.02) on the internal matrices beats AdamW (lr 2.5e-3) from std-0.02 weights by 0.23 bpb with attention and 0.10 with SO(4) (2 seeds); AdamW at lr 1e-2 did worse (1 seed each: 3.04, 2.63). Muon was applied to the attention matrices as well as to the SO(4) and MLP matrices, so that comparison is even-handed. It gives a higher effective rank after every block. Muon added 6–12% wall time. The polar-factor statement is correct as a known fact, and the Fisher–Rao inequality is correct as an identity. The paper's theorem is now a proposition stating only these.

**Not examined:** learning rates beyond the grids above, other grokking tasks or models, an AdamW grid or schedule on enwik8 beyond one extra rate, longer training, windows other than 128, whether η_FR or the S₂ change relate to anything at other settings, and the stochastic-thermodynamics literature. Preprint 3 contains no Discovery #21 text and was not changed. `verify_paper_numbers.py` for Preprint 2 matches its 135 strings (32 refs, 42 labels); it still fails on the Centennial seal, as before this change. No LaTeX here; not compiled.

### Discovery 22 (looped models at greater depth and longer context)

Audit runs (from scratchpad scripts, not saved in the repository) used the script's model classes, data splits and 4,096 scored bytes per length; synthetic tasks on CPU, enwik8 on MPS (2 seeds). Reruns of the saved gated enwik8 settings give 2.88 and 2.90 against the saved 2.89 and 2.91. “Attention” is the small RoPE+SwiGLU byte model the script calls Llama-3.

| # | Claim | What the check shows | Where |
|---|---|---|---|
| E583 | “Exact isometric” looped operator: 100% pointer chasing at 64× the training depth | The model is handed the solution. It writes the input permutation as M = Σ q_{P(i)} q_iᵀ in an orthonormal frame and applies M D times to q_u, which is q_{P^D(u)} exactly. **With no training and the readout set to the frame it scores 100% at D = 1, 4, 64, 256 and 1,024** (3 seeds). Training only learns the 12-way readout. The GL(d) and NS-5 arms use untied key and value maps and the Transformer must learn the lookup | Card, explorer, script, paper, figure |
| E584 | MLP (1.9%) and GL(4) (5.9%) collapse on A₅ at D = 256 | They had not learned the task at the **training** depths: about 2% at D = 1 and 2 (chance 1.7%). Their 18–27% at D = 4 and 8 is about the rate for answering s₀ (26.7% at D = 4). GL(4) was trained at lr 1e-2 and SO(4) at 2.5e-2 | Card, explorer, script, paper, figure |
| E585 | Rotation depth beats unconstrained depth on A₅ | **Survives, with fairer baselines** (3 seeds each; accuracy at D = 64 / 256). GL(4) at lr 2.5e-2, 750 steps: D = 1 100%, D = 2 99–100%, D = 4 75–100%, then 28–34% / 0.6–4%. 3,000 steps: 29–32% / 0.6–19%. Unconstrained 4×4 matrices initialised as the SO(4) arm's, 750 and 3,000 steps: 19–34% / 0.6–19%. MLP at its own lr for 6,000 steps: D ≤ 4 100%, then 15–22% / 11–15%. SO(4) rerun: 99.6–100% / 86–95%. Only these settings were tried. A₅ is a group of rotations, so an exact solution lies inside the constrained model | Card, explorer, paper |
| E586 | A deep “NC¹-complete” computation of (ab)^(D/2) at D = 256 | The task is s₀g₁g₂g₁… from three given elements. Element orders in A₅ are 1, 2, 3, 5, so the answer is periodic in D with period dividing 60: the D = 256 target equals the D = 16 target. A hardness result for the general word problem says nothing about this fixed alternation | Paper |
| E587 | A clean 2×2 Space × Depth factorization on enwik8 | Not one factor at a time: the gated arms also had loss at every depth 1–4 (ungated: one random depth in 2–4, final output only), extra parameters and renormalisation; the mixer arms also differ in the MLP; all four use Muon. Controls from std-0.02 weights, bpb at T = 128, D = 4 → 16. Gate + all-depth loss: attention 2.43 → 2.52, SO(4) 2.60 → 2.63. Gate + final loss: 2.46 → 2.57, 2.66 → 2.72. No gate + all-depth loss: 2.49 → 3.21, 2.62 → 3.81. No gate + final loss: 2.57 → 3.35, 2.66 → 4.04. **The gate, not the supervision, keeps depth stable**; renormalisation without a gate was not tried | Card, explorer, script, paper, figure |
| E588 | Only SO(4) + gate is stable in both axes; attention fails in space; 4.36× lower perplexity at the 32× corner | Attention was not windowed at long lengths. With a 128-key window on the same weights (std 0.02, gated), attention scores 2.38 and 2.47 at (1,024, 4) and (1,024, 16), against SO(4)'s 2.57 and 2.59; unwindowed 3.50 and 3.57. At the saved initialisation the windowed rerun scores 2.85 at both, against SO(4)'s saved 2.89. At the training length gated attention was already ahead in the saved data (2.895 against 2.909), and from std 0.02 by 0.17 bpb. 4.36× compares with the ungated attention arm run at D = 16 after training at D ≤ 4. Every length scores the same 4,096 bytes, so a small gain with T is expected from the longer context | Card, explorer, script, paper, figure |
| E589 | The looped byte models as evidence about enwik8 | The tied `nn.Embedding` keeps N(0,1): rerun first losses are 47–144 bits per byte (uniform: 8; 7.9–8.0 from std 0.02). From std 0.02 the best cells improve by about 0.5 bpb. **An order-5 byte count model (Witten–Bell, same training bytes, same scored bytes) gets 2.19 bpb**, below every network cell, saved (2.89 or more) or audit (2.38 or more) | Card, explorer, script, paper |
| E590 | A “Two-Regime Spectral Law”; “Banach contraction”; theorems for the gate and the factorization | The two conditions are textbook sufficient conditions (E6: neither is necessary). The gate theorem's norm statement is the definition of RMSNorm, and its equations are #29's gate, not the one #22 ran. Only step norms were measured (absolute, not relative as the paper said; ungated states are not renormalised, so their norms are on another scale); no Lipschitz bound is shown. The factorization “theorem” with “if and only if” had no proof and E588 is against it | Card, explorer, script, paper |

**What survives:** the saved numbers are the script's. Forcing the group-product model's matrices into SO(4) makes it degrade far more slowly with depth than the unconstrained models tried (91% against at most 19% at D = 256). A gated, renormalised residual update with an input injection keeps these looped byte models' loss within 0.11 bpb of its D = 4 value at D = 16 (within 0.001 at the saved initialisation), where ungated loops lose 0.7–2.4 bpb. At the saved initialisation SO(4) + gate does hold its loss from T = 128 to 1,024 without a window, which unwindowed attention does not. An exact permutation operator applied repeatedly is exact, as it must be.

**Not examined:** other learning rates, task sizes or seeds for the synthetic tasks; tuned pointer-chasing baselines (including a tied but non-orthogonal operator); renormalisation without a gate; longer training, other windows or an attention SO(4) comparison at matched MLP; the ~4× block-parameter remark; Discovery #29 and its sections of Preprint 3, which share the unwindowed attention arms and the gate-versus-naive confounds in some form (read only for the gate equation). Preprint 2 has no Discovery #22 text. `verify_paper_numbers.py` for Preprint 3 matches its 58 strings (15 refs, 20 labels); it still fails on the Centennial seal, as before this change. No LaTeX here; not compiled.

### Discovery 23 (SO(4) Triton kernel and ~46–51M-parameter WikiText-103 runs)

This is a GPU discovery and no GPU was available: nothing was retrained or retimed. The findings come from the saved JSON, #26's saved JSON, the script, and the kernel bodies run on the CPU through a stand-in for `triton.language` (check `d23_…`). “Attention” is the 8-layer RoPE + SwiGLU model the script calls Llama-3, with `F.scaled_dot_product_attention` (labelled FlashAttention-2; the backend was not recorded).

| # | Claim | What the check shows | Where |
|---|---|---|---|
| E591 | The Triton kernel beats FlashAttention-2 (1.57×) and runs 29.9× faster than naive PyTorch | Forward + backward it is **slower than SDPA at six of seven lengths**: T = 256, 512, 1,024, 2,048, 4,096, 8,192 by 2.49×, 1.04×, 2.10×, 2.91×, 1.89×, 1.14×; faster only at 16,384. Forward only: the same pattern. 29.9× is the largest of four ratios (19.8, 29.9, 20.1, 13.5). Timings are one measurement of 15 iterations and noisy (the scan takes 0.90 ms at 256 and 0.54 ms at 512) | Card, explorer, script, paper |
| E592 | A like-for-like comparison on a d = 512 mixer; 31.5% less VRAM | The scan has 128 q/k/v/output channels (32 heads × 4), attention 512 (8 × 64); the 512 matched is the number of state slots. At 16K the timed inputs are 96 MiB against 192 MiB, and peak memory counts them and their gradients. The two are also different operators (a gated linear recurrence against softmax attention) | Card, explorer, script, paper |
| E593 | 16 registers, “zero intermediate HBM copies”, chunk-checkpointed backward; strict relative error 2.95e-7 | The state is **written to memory at every step**, forward and no-grad included; `CHUNK_SIZE` is never used; the scan is sequential in T. The relative error was printed and not saved; the JSON has absolute errors up to 1.1e-5 (fp32, T = 128; training and timing used bf16 inputs). The kernel maths itself is right: in float64 both passes match autograd to 1e-14 | Card, explorer, script |
| E594 | SO(4) models “crush Llama-3-50M + Muon” by 2.02× | One untuned setting (Muon lr 0.02, AdamW 2.5e-3). #26 reran the same model, optimiser code and scored validation bytes at lr 0.01 / 1.5e-3: **137.4 and 170.5 PPL at T = 512 and 4,096 with 7.37M tokens, against 197.4 and 231.8 with 10.65M** (another GPU and a larger training pool). The SO(4) arms were not tuned either and no equal-budget comparison exists, so no ordering of the architectures is established. The arms also differ in MLP (SwiGLU against product) and parameters (50.6M against 47.1M and 45.9M), and each is one seed. Attention was not windowed beyond 512; no weights were saved, so the windowed control of #19–#22 could not be run | Card, explorer, script, paper |
| E595 | Pure SO(4) “monotonically improves” with context | All four lengths score the same 32,768 tokens, so longer windows only give each token more history. The change is 118.0 → 116.4 PPL (1.3%); the 3:1 model goes 115.0, 114.3, 114.2, 114.5 | Card, explorer |
| E596 | “Retires the two remaining frontier objections”; “~$0.12” | Neither the speed (E591) nor the baseline (E594) objection is retired. As whole models the attention model trained faster: 1.18× the 3:1 model's tokens/s and 1.24× the pure one's (timed including the periodic evaluations). The cost is not in the saved data. The script header said 600 steps / 9.83M tokens; it ran 650 / 10.65M | Card, explorer, script |

**What survives:** the saved numbers are the script's. The Triton forward and backward kernel computes the SO(4) recurrence and its exact gradient, is more than an order of magnitude faster than the naive PyTorch scan at every length timed, and was faster than SDPA at T = 16,384 on this GPU, at a quarter of the channel width. The pure SO(4) model has no KV cache. Both SO(4)-containing models train on real WikiText-103 at 46–47M parameters, and their loss stays flat from T = 512 to 4,096, where the unwindowed attention model's rises. Parameter counts match the code.

**Not examined (needs a GPU):** retiming at matched widths, with repeats, or against a confirmed FlashAttention backend; the bf16 gradient error; retraining at a tuned or equal budget for every arm; more seeds; sliding-window attention at long lengths; a matched-MLP comparison; the layer-4 effective ranks; the model's Muon scaling. Discoveries #25 and #26 (their kernels, timings and sweeps) are only quoted here; in Preprint 2 only the #23 sentences were changed. Preprint 2 was not compiled.

### Discovery 24 (SO(k) block size and 0%-KV recall)

The saved JSON is the script's own run (2 seeds, Apple Silicon). The audit reran a few recall arms on the CPU with the same model class, data, optimiser and schedule (`errata/d24_recall_rerun.py`, results in `errata/d24_recall_rerun.json`); the two reruns of saved settings tried (DeltaNet 4×8 and SO(16), seed 42, 480 steps) give 18.57% and 99.92%, as saved to within 0.01. Nothing on `enwik8` was retrained. Check `d24_…`.

| # | Claim | What the check shows | Where |
|---|---|---|---|
| E597 | An “iso-parameter capacity law” with a sharp k ≥ M phase transition; Preprint 2 states it as a theorem (recall of M pairs requires k ≥ M and snaps to about 100% once it holds) | **False.** The proof bounds the rank of one head's state, but the readout sums over heads, so the key space has dimension n_h·k = 32 whatever k is. 16 heads of SO(2) with M_t = I, key chunks from rows of a 32×32 Hadamard matrix and the same value in every head recall 31 pairs exactly (a hand-set construction, not training). The saved numbers show no step at k = M: 97.5% at k = M = 8, 71.4% at k = 8, M = 12, 90.8% at k = M = 4. What follows from the architecture is only the parameter count, the state size 32k and the (k−2)-dimensional subspace each step fixes | Card, explorer, script, paper (theorem → proposition and withdrawn remark), figure |
| E598 | SO(16) “crushes DeltaNet” by 81.5 points (MQAR-8) and 79.6 (overwrite) | **Withdrawn.** The DeltaNet arm (4×8) held 256 state numbers against 512, had 4.6% fewer parameters, and had not learned in 480 steps: 30.0, 18.4 and 15.4% on MQAR-4, -8, -12 and 18.9% on overwrite, against 27.5, 15.4, 11.2 and 19.3% for guessing a value from the sequence. Same code at 2,400 steps: **98.60 and 98.61%** on MQAR-8, and 96.24% on overwrite (one seed); lr 1e-3, 98.01%. DeltaNet 2×16 (SO(16)'s state) at 480 steps: **98.03 and 18.00%** (99.74, 99.82 at 2,400); overwrite 82.72 and 18.76%. Accuracy sits on a plateau and then jumps, so a fixed short budget measures when the jump happens. The card's “98.5% vs 18.4%” set SO(16)'s overwrite score against DeltaNet's MQAR score | Card, explorer, script, paper, figure |
| E599 | Recall needs “non-commutative Layer-0 SO(k) rotation”; the diagonal SSM is limited; SO(16) wins with “zero Delta rule” | A diagonal recurrence 2×16 (no rotation, 319,936 parameters) at 480 steps reaches **99.32 and 91.15%** on MQAR-8. On overwrite it gets 48.90 and 47.11%, so at that budget SO(16) (98.5%) is clearly ahead there. Rotations are not necessary for 8-pair recall; whether they help beyond learning speed is not settled | Card, script, paper |
| E600 | State slots multiply “4× for free (64 → 512)” at “zero cost” | 64 → 512 is 8×. Parameters are equal across the SO(k) arms; the state, the head count (16 → 2) and the compute are not. The saved enwik8 training time per run grows from 71.8 to 175.1 s. Diag-SSM and DeltaNet were not parameter-matched | Card, explorer, paper |
| E601 | enwik8 improves at every doubling of k to a “new 0%-KV record” of 2.4183 bpb at “8× OOD” | The 2-seed means do fall (T = 1,024: 2.4813, 2.4679, 2.4473, 2.4183). At T = 128 the k = 2 → 4 step (0.012) is inside k = 4's seed spread (std 0.017); per-seed values were not saved. Every length scores the same 8,192 bytes, so the fall with T is more history. One untuned Muon setting, 360 steps, tied default-initialised embedding (the fault of E558; not rerun here). The record claim has no matched comparison behind it | Card, explorer, paper |
| E602 | “Three-pillar 0%-KV unification” | The third pillar, S₄ tracking, is at chance (4.2%) at t = 6 for every arm (3.6–6.2%). Cartan-Delta SO(8) overwrite is 46.3 ± 27.3% over 2 seeds | Script |

**What survives:** the saved numbers are the script's, and the reruns tried reproduce them. The SO(k) arms have identical parameters, and with 480 steps their recall rises with block size (MQAR-8 4.3, 30.9, 97.5, 99.9%). SO(2) and SO(4) are still low on MQAR-8 after 2,400 steps (11.8 and 13.2%; 45.7 and 60.1%), so for the rotation models block size matters beyond the short budget. SO(16) learns MQAR-8, MQAR-12 and overwrite with no attention and no KV cache, and did so on both seeds at 480 steps, more reliably than the diagonal or DeltaNet arms of equal state (most clearly on overwrite). The mean enwik8 loss of these small models falls with k.

**Not examined:** learning-rate or schedule tuning per arm; SO(8) or SO(16) at 2,400 steps; more than 2 seeds anywhere; DeltaNet or diagonal 2×16 on MQAR-4 or -12; the diagonal 4×8 arm with more steps; SO(8) on MQAR-12 beyond a partial run (one seed, 83.6% at step 1,200 of a 2,400-step schedule, stopped); an attention baseline on these tasks; a real DeltaNet layer (the arm here adds a per-channel forget gate); any enwik8 rerun, a std-0.02 embedding, classical baselines or sliding windows there; #25's larger-scale repeat and its `<BOS>` S₄ column in Preprint 2 (only quoted); novelty (not searched). Preprint 2's title still says “Holographic Capacity”. It was not compiled. `verify_paper_numbers.py` matches its 135 strings (32 refs, 42 labels); it still fails on the Centennial seal, as before this change. Only figure 6 was kept from the figure rebuild.

### Discovery 25 (SO(4/8/16) Triton kernels, ~46M-parameter WikiText-103 runs, `<BOS>` S₄)

The GPU parts were not rerun (no NVIDIA GPU); they are checked against the saved JSON and the code. The `<BOS>` S₄ test was rerun on the CPU with the same data, initialisation, optimiser and steps, the Triton scan written as a PyTorch loop, 8 seeds and a no-`<BOS>` control (`errata/d25_s4_rerun.py`, `.json`). Seeds 42 and 43 are the saved run's, but CPU results do not match the GPU run seed by seed (SO(4) 96.0 and 96.7% against a saved mean of 95.1 and best of 100). Check `d25_…`.

| # | Claim | What the check shows | Where |
|---|---|---|---|
| E603 | The kernel “beats FlashAttention-2” by 2.36× (SO(4)) and 1.28× (SO(8)) at 16K; “strict O(T) scaling” beats it | Only at long lengths. Forward + backward at T = 512 … 16,384, SO(4) is faster than SDPA attention at 8,192 and 16,384 only, SO(8) at 16,384 only, SO(16) at none (0.76× at 16K); at shorter lengths the scans are 1.12× to 6.9× slower. One measurement of 12 iterations per point; attention takes 0.89 ms at 512 and 0.54 ms at 1,024 | Card, explorer, script, paper, figure |
| E604 | A like-for-like, “iso-parameter” timing against FlashAttention-2; state held in registers; less VRAM | The scans carry 128 q/k/v/output channels, attention 512 (8 × 64); the backend is neither forced nor recorded. The three scans have 512, 1,024 and 2,048 state numbers. The state is written to memory at every step, in `bf16` for `bf16` inputs, so the timed backward starts from rounded states (gradient error in that mode not measured). Peak memory includes inputs and their gradients, which are half the size for the scans | Card, explorer, script, paper (theorem → proposition) |
| E605 | Strict FP32 gradient error ≤ 4.03e-7 | **Holds** for the saved test (T = 64, two batches, two heads; 4.03e-7, 2.79e-7, 3.16e-7). The recurrence and hand-written backward, transcribed to float64, match autograd to below 1e-12 for k = 4, 8, 16 | Kept |
| E606 | An “Iso-Parameter Holographic Scaling Law”: PPL 116.4 → 100.7 → 95.2 “at zero cost” | The numbers are as saved and the three SO(k) arms have 45,926,400 parameters. State per layer is 512, 1,024, 2,048 and the head count 32, 16, 8; the SO(4) point is #23's run on another GPU with other kernel code; one seed each, one budget, all curves still falling by more than 10 PPL over the last 130 steps. Three points do not make a law. Every length scores the same 32,768 tokens, so the 1.6% fall from T = 512 to 4,096 is more history. “Sub-100” is GPT-2-token perplexity, not comparable with word-level WikiText figures | Card, explorer, script, paper |
| E607 | 2.44× lower PPL than Llama-3-50M (3:1: 2.48×) | **Withdrawn as a margin.** The 231.8 is #23's attention arm at one untuned setting, another GPU, 50.6M parameters, unwindowed past T = 512 (E594). #26's retuned attention model reached 170.5 with fewer tokens (7.37M), which would make the ratio 1.79 at T = 4,096; budgets are then unequal, and the SO(k) arms were never tuned. 2.48× is 2.47× from the saved numbers | Card, explorer, script, paper |
| E608 | `<BOS>` Pure SO(8) is the “universal 0%-KV sweet spot” (97.5%, 100% best) | **Withdrawn.** The saved 2-seed means are 95.13 (SO(4)), 97.50 (SO(8)), 46.70% (SO(16)); “best 100%” is the better of two. On 8 seeds the means are **97.0, 51.5, 38.3%**, with 7, 4 and 1 seeds reaching 90% at t = 6; SO(8)'s other four seeds end at 4–11%. The sweet spot also combined #24's MQAR figure, a timing at another width (E603) and a perplexity above SO(16)'s | Card, explorer, script, paper |
| E609 | Adding `<BOS>` resolves S₄ for position-free SO(k) | **Supported, now with a control the script lacked.** Without `<BOS>` all 24 runs are at chance at t = 6 (3.1–4.9%), although positions 1 and 2 are above 99%; with it SO(4) averages 97.0%. Length 6 only, trained and tested at the same length; why the token helps was not tested | Card, explorer, paper |
| E610 | “Live-verified”, $0.145 cloud spend, 25-line kernel; `<BOS>` with 3 seeds (paper) | The saved data hold the GPU name and 659 s wall time, not a cost, logs or weights. The paper's appendix said 3 seeds; the run used 2 | Card, explorer, paper |

**What survives:** the saved numbers are the script's. One Triton kernel pair handles k = 4, 8, 16 with correct gradients, and at 16,384 the SO(4) and SO(8) scans ran faster than SDPA attention at their narrower width. At equal parameter counts, perplexity at this budget fell as block size and state grew. A `<BOS>` token takes length-6 S₄ tracking from chance to high accuracy, most reliably with SO(4).

**Not examined:** any GPU rerun (timings, backend, `bf16` gradient error, the 46M models); equal-width or equal-state comparisons; tuning of any language-model arm; more than one language-model seed; windowed attention; S₄ at longer lengths, longer budgets for the failed SO(8)/SO(16) seeds, or attention, diagonal or DeltaNet baselines with `<BOS>`; the “MQAR-12 unification” the script header used to name (no such test is in the script); novelty (not searched). Preprint 2's title was not changed and it was not compiled. `verify_paper_numbers.py` matches its 135 strings (32 refs, 42 labels); it still fails on the Centennial seal, as before. Only figure 6 was kept from the figure rebuild.

### Discovery 26 (tuned Llama-3 sweep, 33M-token WikiText-103 runs to 8K, curriculum passkey)

The GPU parts were not rerun (no NVIDIA GPU); they are checked against the saved JSON and the scripts. The curriculum passkey test (the card's 100% and 2.97×) ran on Apple MPS, not the A40; its Llama-3 and 3:1 arms were rerun on the CPU with two other seeds (`errata/d26_passkey_rerun.py`, `.json`). Check `d26_…`.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E611 | A “tuned” Llama-3-50M: the “fairness sweep” found its strongest recipe, so the comparison is fair | **The sweep is real and a clear improvement on #23 (137.4 against 197.4 PPL), but it is short and the other side was never swept.** Four recipes, 450 steps (7.37M tokens), one seed: AdamW at 1.5e-3 and 3e-3, Muon at 0.01 / 1.5e-3 and 0.04 / 3.5e-3. The winner is the lower of only two Muon settings, so the optimum may lie lower still (0.02 was not tried for Llama-3 here either). The SO(16) arms ran one setting (Muon 0.02, AdamW 2.5e-3, carried over from #23) and were never swept at all. “Muon beats AdamW by 77 PPL” holds at this budget (214.3 against 137.4; 287.2 against 170.5 at 4K) | Card, explorer, script, paper |
| E612 | Pure SO(16) “improves monotonically to 50.84 PPL at 16× OOD”, 1.90× below Llama-3 at 8K (3:1: 1.84×) | The ratios are right from the saved numbers (96.49 / 50.84 = 1.90, 96.49 / 52.44 = 1.84), but the 8K score is two sequences, the first 16,384 validation tokens; the other lengths score the first 32,768. The lengths do not score the same text, so the fall from 54.9 (4K) to 50.8 (8K) is partly different text, not only more context. The ratio is **1.42 at the trained length (512)**, 1.65 at 4K and 1.90 at 8K, with Llama-3 unwindowed past 512 (no weights saved, so no windowed control, E560-E588), one seed, and a 50.6M against a 45.9M parameter model with a different MLP (SwiGLU against product). The margin is a margin over this attention model at an unequal tuning effort, not over “Llama-3” | Card, explorer, script, paper |
| E613 | Pure SO(16) reaches Llama-3's final PPL after 19.7M tokens (72.34); “4.71M fewer parameters” | **Holds** as saved: 72.34 at step 1,200 (19.66M tokens) against 79.53 after 32.77M, though the two sides did not get equal tuning effort (E611). The parameter gap is 4,717,568, which is 4.72M, not 4.71M | Kept; “4.72M” |
| E614 | “3:1 SO(16) … 2.97× higher recall @ 4K (25.5% vs 8.6%)” | **Per-token accuracy, not recall.** The test copies a 4-token key, each token scored alone; 25.52 / 8.59 = 2.97 is 98 against 33 correct tokens out of 384 (96 passkeys at 4K for the RoPE arms), one seed. **Exact 4-token recall at 4K is 0.0% for both** (0 of 96). The key tokens come from 32 symbols, so chance is 3.1% per token. Llama-3 is **ahead at 512 and 1,024** on both metrics (token accuracy 96.9 against 92.5 and 79.2 against 70.7; exact 88.5 against 72.9 and 44.8 against 27.1); the 3:1 model is ahead at 2K and 4K only. “100.0% exact @ 256” is 192 of 192 against Llama-3's 188 of 192, one seed; four answers do not separate them. The two models differ in size (702K against 813K parameters), MLP and mixers, Llama-3 got no tuning here (AdamW 3e-3 for every arm) and no length-extension method | Card, explorer, script, paper |
| E615 | The Pure SO(16) arm “candidly distinguishes Dense MQAR (99.9%) from Sparse Haystacks (2.9%)”: a boundary of 0%-KV models | **A training failure, not a boundary.** Pure SO(16) scores 1.8–3.0% per token at every length, **including 256, the length it trained at**, with chance at 3.1%; the Convex copy has identical numbers at every length, so it did not learn either (nothing in the data says the setting was tuned). It shows that this configuration did not fit the task in 1,050 steps, not that 0%-KV models cannot do it. #24's recall results (E597-E602) are the evidence on dense recall. “99.9%” is not in the saved data | Card, explorer, paper |
| E616 | The passkey claims stand on the same test as the rest of the GPU run | The A40 passkey run (train at T = 512, same task, 4L d = 256) is in the JSON and is not mentioned on the card: **exact 0.0% for all three arms at every length, token accuracies 3.0–3.9% (chance), identical for Llama-3 and 3:1.** The 100% and 2.97× come from the other run: a smaller model, trained to T ≤ 256, on Apple MPS, one seed | Card, explorer, paper |
| E617 | The 4K advantage of the 3:1 model | **Survives, smaller and noisy.** CPU reruns with seeds 1 and 2 (same code, curriculum and eval counts): Llama-3 at 4K 13.0 and 13.8% (saved run 8.6), 3:1 21.4 and 20.3% (saved 25.5): ratios **1.64 and 1.47**, not 2.97. Exact recall at 4K 4.2 and 1.0% for 3:1, 0.0% for Llama-3. At 1K Llama-3 is again ahead (85.3 against 79.7, 71.1 against 63.8). Three seeds in all, small models, one task; the CPU runs were not the MPS ones, so results do not match seed by seed | Card, explorer, paper |
| E618 | $0.368 cloud spend; “zero strawman”; “eliminates every frontier scaling and fairness objection” | The saved data have the GPU name and 1,984 s wall time, not a cost or logs. “Eliminates every objection” and “proves” are not what the experiments show (E611, E612, E614). The paper's “Muon lr = 0.02 over-drove Llama-3” is supported (0.01 is better), the Llama-3 sweep is the only one done | Card, explorer, script, paper |

**What survives:** the saved numbers are the scripts'. Retuning the attention baseline at a 450-step budget moved it from 197.4 to 137.4 PPL (Muon 0.01 beats AdamW by 77). At 32.8M tokens and T_train = 512 the SO(16) model scores 56.1 and the 3:1 model 57.0 against 79.5 for that attention model (1.42×), with the same tendency at 4K and 8K and a 4.72M parameter saving. In the curriculum passkey test the 3:1 model keeps more per-token accuracy at 2K and 4K than the attention model, on three seeds (about 1.5–1.6× on the CPU seeds), while the attention model is better up to 1K.

**Not examined (needs a GPU or more work):** retraining with a sweep for the SO(16) arms, a lower Muon rate for Llama-3, or equal budgets; more language-model seeds; evaluating all lengths on the same text, more than two 8K sequences, and windowed attention; the 33M-token run at all (nothing was rerun); a long-length passkey with a method for extending RoPE; larger passkey sample sizes, other keys and distractors; a Pure SO(16) passkey model that trains; the dense-MQAR figure the card mentions. The explorer's chart code was not re-read beyond the lines changed. Preprint 2's #26 sentences were changed; #28's passkey claims (100% exact to 8K with NoPE) are not examined here, and the paper was not compiled.

### Discovery 27 (Hutter Prize feasibility: lossless coding of 50 KB, 1-core CPU speed, enwik9 projection)

The script's GPU/MPS parts were not rerun; the saved JSON and script were checked, and three things were recomputed on the CPU (`errata/d27_audit_basics.py`, `.json`: classical compressors primed with the training slice, token count and hours, weight sizes of the timing models; `errata/d27_seed_rerun.py`, `d27_seed_rerun_1.json`: both models retrained on the CPU with seed 1; a second seed was stopped, SO(16) taking 13 minutes per run). Check `d27_…`.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E619 | Pure SO(16) at 2.584 bpc “beats bzip2 (2.928), lzma (3.013), gzip (3.223) and Llama-3” | The cold-start figures reproduce (3.2234, 2.9283, 3.0131), but the models train on the 1.9 MB that precedes the 50 KB slice and the compressors do not. Primed with the same 1.9 MB (cost of the slice given the training text), **lzma codes it at 2.358 bpc and bzip2 at 2.513, both below 2.584** (zlib 3.040). The 727 KB of INT8 weights are also not in the 2.584: with them a 49 KB slice becomes a 742 KB archive. “16% smaller weights” than Llama-3 holds (726.6 against 864.8 KB) | Card, explorer, script, paper |
| E620 | “Held-out official enwik8”; SO(16) 2.597 vs Llama-3 2.725 (INT8, offline) | The slice is bytes 1,900,000–1,950,000 of the first 2 MB of enwik8, directly after the training text, not the benchmark's split; BPE merges come from its first 200 KB. Four models, d = 128, 420 steps, seed 42 (the docstring says d = 160), one run. **Llama-3 is scored in non-overlapping 128-token chunks (context 0–127, mean about 64) while the SO(k) models carry an unbounded state**, so the 0.128 bpc gap mixes architecture with context. A 256-window scheme is not a fix: it is worse for this model trained at T = 128 (2.79 against 2.75). On CPU seed 1 (offline FP32, no INT8 or online step) Llama-3 scores 2.7542 (saved 2.7438) and SO(16) 2.6414 (saved 2.6092): the gap is 0.113 bpc against 0.135, so it **holds on a second seed**, still with the unequal context | Card, explorer, script |
| E621 | Online adaptation: “SO(k) uniquely improves” (2.597 → 2.584), Llama-3 2.725 → 2.792 | As saved: SO(16) −0.013, SO(8) −0.020, looped +0.005, **Llama-3 +0.067 (worse)** with the same untuned lr 1.2e-3 for all, one seed, one slice; the gain is about half a percent. The adaptation runs through `compute_online_adaptive_probs` on the MPS device in train mode; **the online stream was never decoded**, so “lossless at 2.584” rests on the encoder side only | Card, explorer, script |
| E622 | “4/4 cryptographic SHA-256 verified” (`e77dc6af6eb79923`) on the 50 KB | The check decodes `te_toks[:500]`, about 1.1 KB, of the **INT8 stream without online adaptation**, one-token-at-a-time on the CPU. All four models share one prefix hash because it is the hash of those same bytes; the 50 KB slice hash is `03102d2c834c3bed`. The 2.584 stream and the 50 KB were not decoded. For Llama-3 the decoder uses 128-token chunks too | Card, explorer, paper |
| E623 | “3.63× faster” on one CPU core, “1,195 tok/s flat” | The 3.63 is the ratio at T = 8,192 only (1.17–1.2× at T = 128–256, 1.7–2.9× between). The SO(8)/(16) times are **one 250-step run (0.856, 0.837 ms) copied to every T**, so “flat” is by construction. The Llama-3 times come from one run each and are not monotone in T (2.45 ms at 512, 1.69 at 1024, 1.45 at 2048), a sign of noise as large as the effects. The models are untrained d = 256, 6-layer networks (random weights); the compression models are d = 128 and run in 128-token chunks, where the ratio is about 1.2. Only the Llama-3 KV step is measured with a preallocated random cache | Card, explorer, script, paper |
| E624 | “4,096× less memory” (8,192× for SO(8)), “24 KB L1 cache” | The arithmetic is right (98,304 KB / 24 KB) but compares **KV cache with recurrent state**. The weights of the same models are 16.4 MB (SO(16)) and 19.9 MB (Llama-3) in FP32, which fit neither L1 nor the 24 KB; total memory ratio about 5–6× | Card, explorer, paper |
| E625 | “51.1 hr/enwik9 vs Llama-3 185.5 hr” | Both assume **220M tokens**; the tokenizer here (BPE-1024) gives 2.1813 bytes per token, so enwik9 is **458M tokens: 106.6 hours (SO(16)), 386.6 (Llama-3 at 8K)**. 51.1 h “inside the 50–100 h limit” becomes about 107 h, above it. The ratio is unchanged. The timed model is not the one that was scored (d = 256 against 128) and no bpc was measured for it | Card, explorer, paper |
| E626 | “~181.7 MB at 46M scale, 28.4 MB ahead of Llama-3-50M”; path to < 99.42 MB | The 181.7 comes from #26's WikiText-103 cross-entropy at 8K (two sequences, E612) divided by ln 2 and an assumed 4.40 bytes per token, **applied to enwik9** (bpc 1.288, half of the 2.58 measured here on enwik8), plus weights at 0.45 bytes per parameter. Different corpus, tokenizer and model; this run's own enwik9 projections from its measured bpc are **323.7 MB (SO(16)) and 349.9 MB (Llama-3)**, 3.2–3.5 times the record, each extrapolated from a 50 KB slice. The 28.4 MB inherits #26's unwindowed, 2-sequence 8K numbers | Card, explorer, paper |

**What survives:** the arithmetic coder, BPE and the INT8/INT4 weight sizes are as saved; the cold classical figures reproduce; at this toy scale the SO(16) model codes the slice 0.13 bpc better than a chunked Llama-3 (0.11–0.13 bpc on two seeds, context unequal) and the weight file is 16% smaller; online adaptation helps SO(k) slightly and hurts Llama-3 at this rate; the single-step SO(16) cost is independent of context and about 1.2× to 3.6× below the Llama-3 KV step, and a 24 KB state against a 96 MB KV cache is a real difference.

**Not examined (needs more runs):** more than two seeds, a Llama-3 with a sliding window or longer chunks, tuning of either arm, a primed PPM/cmix-type baseline, decoding the full 50 KB and the online stream, repeated and trained-model timings, the INT4 Pareto points, and any actual enwik8/enwik9 run. The explorer's chart code was not re-read; the paper was not compiled; #30–#34's bare-metal NEON figures in the same preprint are unexamined.

### Discovery 28 (zero-position 3:1 SO(16) + NoPE: 100% exact passkey to 32× and the enwik8 “rescue”)

The script's MPS runs were not repeated in full; the saved JSON and script were checked, and three things were rerun on the CPU: `errata/d28_passkey_rerun.py` (the passkey curriculum with another seed: Llama-3 NoPE seeds 1 and 2, 2 minutes each; the 3:1 SO(16) + NoPE hybrid seed 1, 33 minutes; results `d28_passkey_rerun_*.json`) and `errata/d28_enwik_windows.py` (the two Llama-3 arms of Module 2 trained on the CPU and scored on the same text at two lengths, `d28_enwik_windows.json`). The SO(16) enwik8 arms were not retrained. Check `d28_…`.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E627 | “100.0% exact 4-digit recall … out to 16× (4K) & 32× (8K)” | As saved, and **it repeats**: the hybrid scores 100% token and exact accuracy at every length on a CPU seed 1 (needle mass 100% too). The counts are small: 192 passkeys up to 1K, 128 at 2K, **96 at 4K, 48 at 8K**, one training seed (42, MPS) plus this one rerun; 48 of 48 has a 95% lower bound of 93%. Chance is 1/32 per token and 32⁻⁴ for the four tokens, so this is not a chance effect | Card, explorer, script, paper |
| E628 | “vs 0.0% RoPE & 75.0% Llama-3 NoPE” | The **0.0% for RoPE holds** (0 of 48 at 8K). The 75.0% for Llama-3 NoPE is 36 of 48 on **one seed**; the same script on CPU seeds 1 and 2 gives **91.7% and 89.6% exact at 8K** (token accuracy 97.9%, 96.9%), 85.4% and 89.6% at 4K (saved 83.3%), and 86.0%, 85.7% needle mass at 4K (saved 48.6%). So position-free attention alone extrapolates to about 90%, and the hybrid's lead is about 8–10 points, not 25. The arms also differ in more than the positional encoding: SwiGLU against ⊙ MLPs, 812,672 against 702,176 parameters, one untuned recipe for all | Card, explorer, paper |
| E629 | “100% Layer-1 needle attention mass”; “shatters the wall”; SSMax “prevents 1/T dilution” | The task is **easy by construction**: haystack tokens are 0–63, key tokens 64–95, the marker is token 96 and occurs once, the query token 97, so a head can find the needle by content with no position at all (the same is true for the first stage of #26). The mass is the sum over a 6-token span, the **best of 4 heads**, averaged over four query positions, at layer 1, on the first 16 batches (32 sequences at 4K); for Llama-3 the probed layer 1 of 4 was not shown to be its retrieval layer. NoPE-SSMax and plain NoPE score the **same** 100% at every length, so the log-length scale is not shown to matter here. Untested: distractors that reuse the marker or key tokens, several needles, natural text, held-out needle positions, models that fail without SSMax | Card, explorer, script, paper |
| E630 | “rescues NoPE on real enwik8 by −0.947 bpb (2.152→2.363 bpb, 2.43× lower PPL than Llama-3 @ 8×)” | The three numbers are three different things. **−0.947 = 3.0990 − 2.1518**, Llama-3 NoPE against the SSMax hybrid at the **training length T=128**. **2.152→2.363 is the hybrid's own** T=128→1,024 (−0.947 is not 2.152−2.363). **2.43×** is 2^(3.6546−2.3709) at T=1,024 (2.43 and 2.43 against Llama-3 RoPE 3.6416 and NoPE 3.6546; 2.45 for SSMax). The ratios are as computed; “rescue” and “−0.947 bpb (2.43×)” in one tile are not a single measurement | Card, explorer, paper |
| E631 | The 8× “drift” of the hybrids (0.196–0.221 bpb) and “eliminating hybrid OOD drift” | Each length is scored on different bytes: `B_ev = max(4, 2048//L)` windows × 8 batches is **16,384 validation bytes for L = 128, 256, 512 and 32,768 for L = 1,024**. One Llama-3 RoPE trained on the CPU with the saved recipe scores **2.145 at T=128 on the first 16,384 bytes and 2.361 on the first 32,768**, 0.215 bpb of text effect at its training length (NoPE 3.094 and 3.206, 0.113). The hybrids' 0.2 bpb jump between 512 and 1,024 (it is also in pure SO(16): 2.112 → 2.331) is therefore **mostly text, not length**; their true drift is untested. The comparison at T=1,024 against Llama-3 is on the same text, and the Llama-3 length loss is real on equal text (RoPE 2.361 → 3.627, +1.27) | Card, explorer, script, paper |
| E632 | “Real official enwik8”; hybrid at T=128 “beats Llama-3 RoPE” (2.1518 vs 2.1573) | The data are the first 2 MB of enwik8 (`enwik2m.bin`): training bytes 0–1.8 M, validation 1.80–1.95 M, not the benchmark's split. Two seeds (42, 7), 400 steps, 4 layers, d = 128, Muon 0.012 for Llama-3 and 0.02 for the SO arms, neither swept. The T=128 difference of 0.0055 bpb is a third of the seed standard deviation (0.018–0.019); the **RoPE hybrid is better than the NoPE ones** (2.1497) | Card, explorer, paper |
| E633 | “ONLY 3:1 SO(16) + NoPE hits the ideal corner”; the NoPE layer rescues language | On enwik8 the **0%-KV pure SO(16) scores 2.3305 at T=1,024, below all three hybrids** (2.3632–2.3709) and 2.1482 at T=128 (as good as any hybrid); with RoPE (2.3708) or NoPE (2.3709) the attention layer changes nothing. The language result is carried by the SO(16) layers, as the card's “Layer-0” wording says, and the NoPE layer's measured contribution is the passkey (E627–E629). “Zero MLP nonlinearities” is a bilinear ⊙ MLP | Card, explorer, paper |
| E634 | Title: “Shattering the 16× & 32× Passkey Wall & Eliminating Hybrid OOD Drift”; “Duality Law” | Not supported in that form: the wall is a synthetic marker-token task that Llama-3 NoPE already passes at about 90% (E628), and the drift claim rests on differently scored text (E631). The “law” is two arms of one seed each | Script, card, paper |

**What survives:** the 3:1 SO(16) + NoPE hybrid answers a unique-marker passkey at 100% exact up to 8,192 tokens when trained on T ≤ 256, on two seeds (48 of 48 at 8K; 100% at every length on the CPU seed), where the RoPE arms collapse (0.0% at 8K) and Llama-3 NoPE is at 75–92%; the hybrid's needle attention is 100% in the best head on the first 4K sequences; at T=1,024 on the same text both hybrids and the pure SO(16) score 2.33–2.37 bpb against 3.64–3.65 for Llama-3 (2.43×, two seeds, 400 steps); the 3.099 → 2.152 gap at T=128 between NoPE with and without SO(16) layers is as saved.

**Not examined (needs more runs):** a second seed of the SO(16) + NoPE and RoPE-hybrid passkey on MPS (the CPU runs take 33 minutes), the SO(16) enwik8 arms on equal text per length, a Llama-3 with a sliding window or tuned recipe, distractors that share the marker's or key's vocabulary, multiple or unmarked needles, passkeys in natural text, and why Llama-3 NoPE reaches 75% on one seed and about 90% on two others. The explorer's chart code was not re-read; the paper was not compiled; the 64× / 16K passkey and the other results of #30 in the Hutter preprint are unexamined here.

### Discovery 29 (31M-parameter weight-tied looped cores on a Space × Depth grid: “1.70×”, “wins the 32× corner”, “19.8× tighter Banach contraction”)

The A40 runs were not repeated. The saved JSON and script were checked line by line, and the depth recipe was rerun small on the CPU: `errata/d29_looped_cpu.py` takes the script's `Looped2DLM` (RoPE blocks, naive and geodesic depth) unchanged and trains it at d=128 on bytes of `enwik2m.bin`, 400 steps, seeds 1 and 2, scored on the same 16,384 bytes at T = 128 and 512 and D = 1…16 (`d29_looped_cpu.json`, 2 minutes). The Triton SO(16) arms cannot run on the CPU and were not rerun. Check `d29_…`.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E635 | “Pure SO(16) … 390.08 PPL at 4K × D8 — 1.70× lower PPL than Naive Looped Llama-3 662.43” | The ratio is as saved (662.43 / 390.08 = 1.698), but it is made of two parts. **At T = 512 and D8 the same two arms are 509.05 and 392.19, a ratio of 1.30×**; the 8× longer window adds the other 1.31× because the naive arm degrades (488.66 → 637.71 at D4) and the SO(16) arm does not. Against the geodesic Llama-3 (564.42) the ratio is 1.45×, and the Pure SO(16) is also 1.38× better at 512 (541.62 vs 392.19). The arms are not trained to the same loss (in-distribution 388, 469, 489, 540 PPL), and they differ in more than the mixer: SwiGLU against ⊙ MLP, 32.03M against 31.37M parameters, Muon 0.01 / Adam 1.5e-3 (taken from #26, a short sweep, E611) for Llama-3 against 0.02 / 2.5e-3 for the SO(16) arms, which were never swept | Card, explorer, script, paper |
| E636 | “1:1 SO(16)+NoPE wins the extreme 32× (4K × D16) corner at 529.52 PPL (1.47×)” | True for the D16 column only. The 1.47× is against the **naive** arm (777.28); against the geodesic Llama-3 (563.91) it is **1.06×**, and it is the arm's own **D=4 that is best: 470.69**, 12% lower than at D16. The Pure SO(16) at D4 (386.65) is 1.37× better than the “winner”; the corner is “won” because the pure arm loses 47% when run 4× past its training depth (392.19 at D8 → 572.16 at D16, 512). Choosing the D16 column is the comparison | Card, explorer, paper |
| E637 | “Spherical Geodesic ⊙-Gating cuts the Banach step-delta 19.8× (δ₁₆ 0.0023 vs 0.0455)”; “locks the Banach fixed point”; “contracts 20× tighter” | The ratio is as saved (0.04553 / 0.00229 = 19.9; the 0.0023 is the geodesic **Llama-3**, the pure arm has 0.00285, i.e. 16×). δ_k is the relative step ‖h_k − h_{k−1}‖ / ‖h_k‖, averaged over tokens, **at T = 512 on 4 validation sequences**, of two different recurrences: an unnormalised residual stack (naive) and an RMS-normalised convex mix whose gate can keep the state where it is. It is a step size, not a contraction factor (no Lipschitz constant was estimated) and it **does not track quality**: the pure arm has δ₁₆ = 0.00285 and its PPL rises from 392.19 (D8) to 572.16 (D16), the hybrid 0.0023 and +8% (4K D8 → D16). CPU rerun, two seeds: the cut reproduces (δ₁₆ 0.059 / 0.060 naive, 0.0006 / 0.0009 geodesic, about 60–100×) and the geodesic model is 3–4% worse at D16 than D4 (naive 23–24%), so the gate makes more loops harmless, not useful | Card, explorer, script, paper |
| E638 | “Test-time thinking / stable in BOTH axes”; “improves across 8× Space”; “fixes Depth” | **No arm gets better with more loops: the best depth is the trained D=4 in all four arms at T = 512** (naive 488.66, geodesic Llama-3 539.77, pure 388.18, hybrid 468.62; D16 is +21%, +0.6%, +47%, +13%). At 4K the geodesic Llama-3 is 0.4% lower at D16 than D4 (566.39 → 563.91), within noise. D=1 gives CE ≥ 20 for the three geodesic arms, clipped by the script to exp(20) = 485,165,195.41, which is why the same number appears in 12 cells (the naive arm gives 1.4e8). “Improves across 8× Space” is 388.18 → 386.65 (0.4%) for the pure arm on **4 sequences at 4K**; the geodesic Llama-3 is 4.9% worse at 4K (D4) and the naive 30% worse | Card, explorer, script, paper |
| E639 | 1.47×, 1.70×, 19.8× as measurements | One training seed (42, `torch.manual_seed(42)`; the data sampler is seeded too), no repeat. **Every cell is scored on the same first 16,384 validation tokens** (`B_ev = 4096 // T` windows × 4 batches, `base = b · B_ev · T_ev`): the text is the same at all T (unlike #28, E631), but it is 32 sequences at 512 and **4 at 4096**, from the opening of the validation split. Differences of a few per cent (the 1.06× above, the 0.4% length change, 563.91 vs 564.42) are not resolved by it; the 1.30–1.70× ratios are larger than that, but one seed was not checked | Card, explorer, paper |
| E640 | “~30M params, 1,000 steps (16.38M tokens), RTX 4090”; PPL 390–777 | The saved run is 900 steps, **14.75M tokens**, an A40 (the docstring and the first lines of the script say 1,000 steps, 16.38M, a 4090). With a 50,257-token tied vocabulary (25.7 of 31–32M parameters are the embedding) this is early training: every curve is still falling steeply (pure SO(16) 2,776 → 773 → 471 → 388 PPL at quarters of the run; Llama-3 naive 1,911 → 783 → 562 → 489), so the ordering of arms is the ordering at 14.75M tokens, not of trained models, and the values are not comparable with #26's 50–100 PPL at 32M tokens | Script, card, explorer, paper |
| E641 | “Geodesic gating fixes Depth”; naive “collapses on both axes (488.7 → 777.3)” | The geodesic gate costs in-distribution quality: 539.77 against 488.66 for naive Llama-3 at (512, D4), and adds 0.53M parameters (32.55M vs 32.03M). What it removes is the depth loss (D16 +0.6% against +21%). The 488.7 → 777.3 is the 512-D4 to 4K-D16 corner, two effects in one number: naive loses 21% to depth and 30% to length. The geodesic Llama-3 still loses 4.9% to length (539.77 → 566.39) | Card, explorer, paper |

**What survives:** the saved numbers are the script's. On the first 16,384 validation tokens of WikiText-103 after 14.75M training tokens, the looped Pure SO(16) (0% KV, no position code) has the lowest in-distribution perplexity of the four (388.18 against 468.62–539.77), is flat in length from 512 to 4K (388.18 → 386.65 at D4, one seed), while the naive and geodesic Llama-3 lose 30% and 4.9% there, so at 4K × D4–D8 it is 1.45–1.65× below the Llama-3 arms. The geodesic gate keeps the state from moving and removes the loss from running 4× past the training depth for Llama-3 (D16 +0.6% against +21% naive, and also on the CPU rerun: 3–4% against 23–24%); the relative step size falls 16–20× at 30M and about 60–100× on the CPU model.

**Not examined (needs more runs):** a second seed or more validation tokens at 4K on the A40; SO(16) arms with a Muon/Adam sweep or the Llama-3 arms at the SO(16) rates; a run to convergence (the ordering may change when the curves flatten); a hybrid or pure arm trained at D ≤ 8 or 16 (the paper's own suggestion) to see whether loops can help at all; a Lipschitz or fixed-point estimate instead of the step size; a non-looped 8-layer control with the same parameters (the “4× fewer block weights” comparison has none). The Triton SO(16) arms were not rerun on any hardware here; the explorer's chart code was not re-read; the paper was not compiled; the A40 timings (tok/s, 992 s) were not checked.

### Discovery 30 (Grand Unified 47M 3:1 SO(16)+NoPE: “64× to 32K”, “100% passkey at 16K”, 1-core NEON INT8 “21,788 tok/s, 2.80 h enwik9”)

The A40 run was not repeated. The saved JSONs, the GPU script, the NEON bench script and the C++ source were read against each headline number, and two small things were rerun here: `errata/d30_neon_timing.py` builds `research/cartan_so_int8_cpu.cpp` and times it seven times on the same random-weight Pure SO(16) shapes as the bench (Apple M4, `d30_neon_timing.json`, one minute), and `errata/d30_passkey_cpu.py` runs the script's own passkey generator, curriculum and eval code on the CPU for a Llama-3 arm with **no position code** (seed 1, `d30_passkey_cpu_llama_nope_s1.json`; the Triton SO(16) arms cannot run on the CPU). Check `d30_…`.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E642 | “Monotonic 64× zero-shot extrapolation: 56.81 (512) → 52.92 (8K) → 53.38 (32K)”; “−3.43 PPL better than T=512” | **The lengths do not score the same text.** The eval is `B_ev = max(1, 8192 // T)` windows × `n_b = 4` batches (T ≤ 4K) or 2, from `base = b · B_ev · T`: 512, 1K, 2K, 4K and **16K** score the first **32,768** validation tokens, **8K scores the first 16,384** (2 sequences) and **32K the first 65,536** (2 sequences). On the one text the five lengths share the curve is flat: 56.81, 56.14, 55.95, 56.00, **56.32** (16K is +0.9% over 512 and above 8K, so it is not monotonic, and the card's own list goes down then up). The 52.92 and 53.38 are other text, the same ~7% dip every other 47M arm shows at 8K in #26 (Pure SO(16) 54.88 → 50.84, 3:1+RoPE 55.84 → 52.44) and the 400-step vanilla NoPE run here (128.34 → 121.56 → 128.49). “Improves with context” is not shown; “no loss out to 64×” is, on 2 sequences at 8K–32K | Card, explorer, script, paper |
| E643 | “1.82× vs Tuned Llama-3 96.49”; “unifies every winning discovery”; “deleting RoPE improves in-distribution PPL (56.81 vs 57.04)” | The ratio is as saved (96.49 / 52.92 = 1.82) but 96.49 is **#26's Llama-3 at 8K copied into this JSON** (not retrained here; 4-recipe 450-step sweep, one seed, unwindowed RoPE past 512, E611–E612), on the 2-sequence 16,384-token window. The same ratio is **1.40× at the trained length (79.53 / 56.81) and 1.61× at 4K** (90.37 / 56.00); Llama-3 was never run at 16K or 32K, so there is no ratio there. The flagship **does not beat #26's own Pure SO(16)**: 56.81 against 56.07 at 512 and 52.92 against 50.84 at 8K (4% worse), and against the 3:1+RoPE arm it is 0.4% better at 512 and 0.9% worse at 8K. One seed each; “unification” bought nothing measurable here, and 56.81 vs 57.04 is not a RoPE effect (SSMax was added in the same step, no ablation at 2,000 steps; the 400-step vanilla-NoPE run was a full 400-step schedule, not a checkpoint, so it does not compare with the flagship's step-400 value of 137.73) | Card, explorer, script, paper |
| E644 | “1.36 GB peak VRAM, 156k tok/s” at 32K | As saved, with its scope: **1,389.4 MiB (1.36 GiB), batch 1, bf16, `forward_hidden` only (no logits, no loss), weights included**, prefill timed over 3 repetitions at 16K and 32K. Scoring perplexity needs the vocabulary logits (the script chunks them 4,096 positions at a time), which this peak does not include; training memory is not measured. One timing per length on an A40, not rerun | Card, explorer, paper |
| E645 | “The 47M flagship achieves 100.0% exact passkey at 16,384 (192/192)” | **The passkey models are not the 47M flagship.** They are 0.76–0.78M-parameter, 4-layer, d = 128 models (3:1 means one attention layer in four), trained 1,050 steps on T ≤ 256 on a synthetic task, seed 42, **192 sequences per length**. 3:1 SO(16)+NoPE scores 192/192 at every length 256…16K; the SSMax variant (the one in the flagship) scores **97.92% (188/192)** at 16K and 98.44% at 256; Llama-3 RoPE scores 99.48% (191/192) at 256, 4.17% at 4K and 0.0% at 8K and 16K. No retrieval test was run on the 47M model | Card, explorer, script, paper |
| E646 | “100.0% vs 0.0%” as SO(16)+NoPE against Llama-3 | **It is NoPE against RoPE.** The generator is the easy one of #26/#28: haystack tokens 0–63, a 4-token key from 32 symbols, **one marker token (96)** and one query token (97), vocabulary 100, nothing resembling the marker in the haystack. A Llama-3 with RoPE removed (seed 1, CPU, same code and curriculum) scores **73.96% (142/192) exact at 16K**, 71.88% at 256 and 67.7–77.6% at every length between (flat in length; token accuracy 91–94%). So the collapse to “0.0%” is RoPE without any extension method, not Llama-3 attention, and the hybrid's own lead over a NoPE Llama is about 26 points here (100% against 74%), on one CPU seed of a recipe where the NoPE Llama learns the task less well than in #28's CPU reruns (89.6–91.7% at 8K); the saved run is one seed and 192 sequences, and the hybrid arm's SO(16) layers were not rerun (no Triton on the CPU). “64×” is 16,384 / 256 for this test | Card, explorer, script, paper |
| E647 | “21,788 tok/s (d=256, 6L) … 66.1× vs Llama-3 8K”, in the same sentence as the 47M model | The 21,788 tok/s is a **4.10M-parameter, untrained (seed-42 random-weight) Pure SO(16)** `d=256, 6L` timed once (400 warm-up, 4,000 tokens, 1 thread; speed does not depend on the weights). **It reproduces**: seven timings here give 19.4–19.7k int8 and 4.2–4.7k fp32 tok/s (a passkey job was running at the same time; the d=160 model 65.9–68.2k against 75.7k saved), so the engine is about as fast as saved, ±10%. It is not the 47M model (no 47M model was ever run on the CPU). The 66.1× is 21,788 / **329.4 tok/s, #27's PyTorch FP32 Llama-3 at 8K** (E625): a C++ INT8 engine against PyTorch eager FP32; the INT8-against-FP32 gain inside the same C++ engine is 4.2×, and Llama-3 was not run in the C++ engine | Card, explorer, paper |
| E648 | “2.80 h on enwik9” (and “1.01 h” incl. softmax) | Both use **220M tokens**; the bench's own held-out data give 50,000 B = 22,922 tokens, **2.1813 bytes per token (E625), so enwik9 is 458.4M tokens: 5.84 h at 21,788 tok/s, and 2.11 h at 60,263 tok/s**; Llama-3 at 8K is 386.6 h, not 185.5. The ratios are unchanged; the 2.80 h number is a projection of one random-weight timing and no enwik9 token was processed | Card, explorer, script, paper |
| E649 | “60,263 tok/s incl. softmax, 2.6716 vs 2.6654 bpc” “on real trained enwik8” | **A different model from the 21,788**: a 1.13M-parameter d = 160, 4-layer Pure SO(16) trained 340 steps on the first 1.9 MB of enwik8 and scored on **50,000 bytes (22,922 tokens)**, the same slice as #27. The parity holds as saved: C++ FP32 equals PyTorch FP32 at 4 decimals (2.6654, last-logit error 6.7e-6) and INT8 adds **+0.0062 bpc** (one model, one slice, cosine 0.9997). This is a numerical-fidelity check, not a compression result (no arithmetic coder, no round trip and no SHA check in #30; cold start, 2.67 bpc is far from a competitive number, E619–E623) | Card, explorer, paper |

**What survives.** The saved numbers are the script's and the docstring matches the run (2,000 steps, 32.77M tokens, seed 42, A40; unlike #29 no steps/GPU mismatch). The 47M 3:1 SO(16)+NoPE-SSMax model reaches 56.81 PPL at T = 512 after 32.77M tokens and loses nothing out to 64×: on the first 32,768 validation tokens it is 56.1–56.8 at 512 through 4K and 56.32 at 16K (no length extension method, 25% KV, 1.36 GiB for one 32K forward), and it is 1.40× below #26's tuned Llama-3 at 512, 1.61× at 4K and 1.82× at 8K (Llama-3 unwindowed, one seed). At 0.76M parameters the 3:1 SO(16)+NoPE model retrieves a 4-token key at 16K (64× the training length) in 192 of 192 sequences of the easy task, and the NoPE-SSMax variant in 188 of 192, while the RoPE Llama-3 fails past 2K. The NEON engine's speed (about 20k tok/s at d = 256/6L, 66k at d = 160/4L, rerun here), its 4-decimal FP32 parity with PyTorch and the +0.0062 bpc INT8 cost on 50,000 bytes are real.

**Not examined (needs more runs).** A second seed of the 47M flagship; the same text at every length (all lengths on the first 65,536 tokens, or the same windows for Llama-3) and Llama-3 at 16K/32K; a flagship-versus-#26-Pure-SO(16) run to see whether the 4% gap at 8K is noise; a retrieval test on the 47M model; the SO(16) and SSMax passkey arms on a CPU (the Triton kernel does not run there); a Llama-3 with NoPE and SSMax at 16K over several seeds; a distractor task that reuses marker tokens; a real C++ Llama-3 baseline (the 329.4 is PyTorch); the engine on the 47M model (never built); the A40 timings and VRAM peaks; the explorer's chart code and the paper were not compiled or re-read beyond the numbers.

### Discovery 31 (Circumpunct Hutter Prototype: lossless fx-cmix-SO(16) in 1-core C++17 NEON INT8, “6/6 blind SHA-256”, “2.2157 bpc crushing gzip/lzma/bzip2”, “3.17 h enwik9”)

The saved JSON, the Python script and the C++ codec were read against each headline number, and the whole pipeline was rerun here: `errata/d31_rerun.py` (output `d31_rerun.json`, about 8 minutes on the M4) times the codec as compiled by the script, runs gzip/bzip2/lzma cold and primed with the text the method sees, retrains both d = 160, 4-layer nets as the script does at seeds 42 and 1, and encodes/decodes the 50 KB slice (all 50,000 decoded bytes compared). Check `d31_…`.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E650 | “50 KB cold held-out 2.2157 bpc — crushing gzip −9 (3.223), lzma −9 (3.013), bzip2 −9 (2.928), fx-cmix-0 (2.879)” | The baselines are cold-start; the method is not. The nets are trained on the 1.9 MB immediately before the slice (`raw[:1.9M]`, slice `raw[1.9M:1.95M]`), and only the PPM tables and fx-lite are cold. The same classical tools primed with that text (prefix + slice minus prefix): **lzma 2.3578 bpc with the 1.9 MB, 2.4864 with 400 KB; bzip2 2.3699 with 400 KB; gzip 3.0501 with its 32 KB dictionary**. So 2.2157 is **6.0% below primed lzma** (2.2003 against 2.3494 for the 100 KB warm slice, 6.3%), not 26% below cold lzma, and the statistical engine fx-cmix-0 (2.879 cold, 2.5402 on the 100 KB warm slice) is **worse than primed bzip2/lzma** (2.37/2.36 and 2.41/2.35). The cold numbers are true as saved | Card, explorer, script, paper |
| E651 | “13,848 B” / “940 KB weights”; a compressor “crushing” baselines | The 13,848 B is the arithmetic-coded stream (a 4-byte length plus code). The trained weights (939.9 KB INT8 after LZMA, 962,458 B), the 1,644 B dictionary and the binary are outside it: **about 977,950 B with weights and dictionary for a 50,000-byte input, 156 bpc**. The weights are only paid back at enwik9 scale, and the script’s own projection there (2.2158 bpc × 125 + 1.02 MB overhead) is **278.0 MB (276.1 MB for the INT8 arm) against the 100.42 MB record, 2.75× larger**; the projection assumes the 100 KB bpc holds on 1 GB with 2¹⁸/2¹⁹-slot hash tables. No archive was built, and the prototype is not a prize-sized result | Card, explorer, script, paper |
| E652 | “6/6 blind SHA-256 round-trips” | **Holds, and is wider than #27’s check.** `decode_neon` regenerates all n symbols (the 4-byte header gives n), Python expands fx-lite and compares **every one of the 50,000 (100,000) bytes** with the raw slice and its SHA-256 (rerun: 50,000/50,000, FP32 and INT8). The scope: 6 = FP32 and INT8 × three slices of **one model** on **two** distinct streams (the 50 KB slice is the prefix of the 100 KB one), plus 3 statistical-only decodes; the decoder is given the weights and, for “warm”, the 300 KB history file as side inputs (not in the archive); the fx-lite expansion is Python outside the binary (36 MB/s raw, 28 s per GB, so it does not change the hours) | Card, explorer, script, paper |
| E653 | “85.6 KiB/s → 3.17 h for 1 GB enwik9, 15.8× under the 50 h limit” | The arithmetic is as saved, but the speed is the **100 KB cold** decode (87,650 B/s = 85.6 KiB/s), quoted beside the 2.2003 of the **warm** slice, whose own decode is 84.4 KiB/s and 3.21 h (50 KB cold: 84.6 KiB/s, 3.21 h); 1e9 / 87,650 / 3,600 = 3.17 h, 50 / 3.17 = 15.8. It is a **timing of 1.1 s (100 KB) or 0.58 s (50 KB) scaled by 10,000×–20,000×**; no enwik9 byte was processed, and the 50 h figure is the card’s. It **reproduces**: five decodes per seed give 0.576–0.593 s (84.0 and 84.6 KiB/s at 50 KB; the saved 50 KB value is 84.6) and a **1 MB fx stream decodes at 63.3 KiB/s of fx bytes, 3% slower** (about 3.3 h per GB). The timer excludes loading the weights and replaying the 300 KB warm history; the speed is that of a fixed-size model (PPM tables of 2¹⁸/2¹⁹ slots, d = 160/4-layer SO(16)), whose compression at 1 GB is unknown (E651) | Card, explorer, script, paper |
| E654 | “cold-start fx-cmix-T Llama-3 (2.273, 26% larger weights!)” | The numbers hold and **survive two reruns**: Llama-3 static 2.2734 saved, 2.2749 and 2.2654 here (seeds 42 and 1) against SO(16) static 2.2133 saved, 2.2016 and 2.1970, a 3.0% gap each time; weights 1,184 KB against 939.9 KB (26% larger, 1.27M against 1.01M parameters). Limits: the Llama-3 arm is scored with a sliding 128-token window (each token sees 64–192 bytes, SO(16) carries its state) after one 420-step recipe with its own untuned learning rates; the comparison is the static arm, not the online one (2.4829 and 2.3669, saved); and the mixed 2.2133 and 2.2734 are about 0.3 bpc below the standalone nets (2.496 and 2.606), so most of the result is the PPM/match mixer | Card, explorer, paper |
| E655 | “Δ = +0.0017 bpc INT8 overhead vs exact 4-decimal FP32 parity” | The +0.0017 is the **100 KB warm** slice (2.2003 − 2.1986), placed next to the 50 KB 2.2157 figure; on the 50 KB cold slice the saved cost is **+0.0024** (13,848 vs 13,833 B), +0.0025 on 100 KB cold, and the retrained models here give **+0.0035 and +0.0038** (2.2016 → 2.2051; 2.1970 → 2.2008). Real, small (0.1–0.2%) and one slice per model. “Exact 4-decimal FP32 parity” is only that the FP32 NEON codec writes the same bytes as the `encode_ext` run of the PyTorch log-probs (13,833 B both) | Card, explorer, script, paper |
| E656 | “official enwik8”, “warm … mimicking enwik9 steady state”, one number per arm | “Official enwik8” is its **first 2 MB** (`enwik2m.bin`), as in #28; the slice is held out but adjacent to the training text. “Warm” is the last 300,000 fx bytes (about 390 KB raw) of the training prefix replayed through the PPM/match tables only (the net state starts empty), so it is a 390 KB warm-up, not an enwik9 steady state, and it helps the SO(16) arm by only 1% (2.2228 → 2.2003) while fx-cmix-0 gains 9% (2.7898 → 2.5402). **One seed saved**; the reruns at two seeds spread the 50 KB INT8 figure over 2.2008–2.2157 (0.7%) without changing any ordering | Card, explorer, script |
| E657 | “fx-lite … 77.0% shrink”; “8 KB L1 state”; “940 KB weights” | “77.0%” is `len(fx)/len(raw)` = 0.7703 (38,513 of 50,000 B), so the transform **shrinks by 23.0%**, not 77.0%; the 1,644 B dictionary and 382 codes (126 + 256) are as saved, fitted on the training prefix only (bijective round trip checked on all 2 MB). The 8 KB state is true (4 layers × 2 heads × 16 × 16 floats) and the 940 KB is the LZMA size of the INT8 weights (1,005,728 parameters). The `cold50_d27_standalone_so16_bpc` 2.5838 in the JSON is a hard-coded number from #27, not a #31 run | Card, explorer, script, paper |

**What survives.** The saved numbers are the script’s and reproduce: the coded sizes of the 50 KB cold slice (13,848 B INT8, 13,833 B FP32) are within 0.7% over two retrainings, the lossless round trip is checked on every decoded byte, and the decode speed (84–86 KiB/s on 50–100 KB, 63 fx-KiB/s over a 1 MB stream) repeats on this Mac in one thread. The SO(16)-in-the-mixer arm beats the Llama-3 arm by 3% on two seeds with 26% fewer weight bytes, and the whole mixer beats cold gzip, bzip2 and lzma by 24–31% and the 400 KB–1.9 MB primed versions by about 6%, at a cost of 0.1–0.2% for INT8. The fx-lite transform is bijective with a 1,644 B dictionary and a 23% size reduction.

**Not examined (needs more runs).** An enwik9 or even 10 MB run (hash-table saturation, whether 2.2 bpc holds, memory and time at scale); primed classical tools with the best dictionary (the PPM mixer primed with the 1.9 MB, or cmix/paq-class baselines, which were not run); a byte-for-byte archive counting weights, dictionary and binary; a second decoder on a different machine; a Llama-3 arm without the sliding window or with a tuned learning rate; the slice at another position of the 100 MB file; more than two retraining seeds; the online arms (2.4829 and 2.3669) and the 100 KB cold/warm rows beyond the saved JSON; the explorer’s chart code and the paper were not compiled or re-read beyond the numbers.

### Discovery 32 (Online Fast-Weight fx2-cmix-SO(16) v2 in 1-core C++17 NEON: “−0.042 to −0.061 bpc free online gain”, “63.4% shrink”, “beats Llama-3 on ALL 3 slices”, “5.92 h enwik9”)

The saved JSON, the Python script and the C++ codec were read against each headline number, and the pipeline was rerun here: `errata/d32_rerun.py` (output `d32_rerun.json`, about 13 minutes on the M4) retrains the d = 192, 5-layer Llama-3 and Pure SO(16) nets as the script does (600 steps) at seeds 42 and 1, and for the 50 KB cold, 100 KB cold and 100 KB warm slices encodes the C++ mixer with the Llama-3 log-probs and the SO(16) static and online arms, decodes each three times for timing and compares every decoded byte with the raw slice; it also times a 1 MB fx stream. The classical primed baselines are those of `d31_rerun.json` (same slices). Check `d32_…`.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E658 | “2.1721 / 2.1886 / 2.2016 bpc”, beating the gzip/lzma/bzip2 and fx2-cmix-0 columns | The numbers hold and reproduce (50 KB cold online 2.1928 and 2.1939, 100 KB warm 2.1689 and 2.1674 at seeds 42 and 1; saved 2.2016 and 2.1721). The classical baselines are cold-start while the nets train on the 1.9 MB before the slice (#31, E650): lzma primed with it scores **2.3578** (50 KB) and **2.3494** (100 KB), bzip2 primed with 400 KB 2.3699, so the gain is **6.6% and 7.5%**, not the 25–32% against the cold tools; the statistical engine alone (fx2-cmix-0 2.8827 cold, 2.4612 warm) is worse than primed lzma/bzip2. v2 over #31’s v1 is small: 2.2016 against 2.2157 (0.6%) and 2.1721 against 2.2003 (1.3%), for 1.85M against 1.01M parameters, 13 against 8 models; the retrained v1 INT8 figures were 2.2008–2.2051 | Card, explorer, script, paper |
| E659 | “0 extra archive bytes”; sizes 13,760 / 27,358 / 27,151 B | The online readout adds no bytes, but none of the coded sizes counts the weights: **1,717.8 KB INT8-LZMA (1,759,027 B) + 8,248 B dictionary + 13,760 B = about 1,781,000 B for the 50,000-byte slice, 285 bpc** (143.6 bpc for the 100 KB warm slice). The script’s own enwik9 projection (2.1721 bpc × 125 + 1.83 MB) is **273.3 MB against the 100.42 MB record, 2.72× larger**; it assumes the 100 KB bpc holds at 1 GB. No archive was built | Card, explorer, script, paper |
| E660 | “−0.042 to −0.061 bpc free online gain”; “free online standalone gain” | The −0.0421 (50 KB) and −0.0607 (100 KB) are the **net alone** (`NN_BITS`, 2.3647→2.3226 and 2.4153→2.3546), not the coded output: in the mixed result the readout is worth **0.0038 (50 KB cold), 0.0094 (100 KB cold) and 0.0164 (100 KB warm)** bpc, 9–27% of the standalone gain (reruns 0.0054/0.0058, 0.0092/0.0121, 0.0146/0.0185 at seeds 42/1; the net-alone gain reproduces, 0.0437/0.0430 and 0.0598/0.0676). “Free” holds for archive bytes only: the online arm decodes **19–30% longer** (0.85→1.01 s at 50 KB, 1.85→2.40 s on warm; 4.94→5.92 h scaled; 19% on the reruns) and was measured on the same slice it adapts on, causally | Card, explorer, script, paper |
| E661 | “beats Llama-3 (2.26M) on ALL 3 slices with 18% fewer params (1.85M, 378 KB smaller INT8 weights)” | **Holds on both reruns, with limits.** Parameters 1,848,624 against 2,263,104 (18.3% fewer), weights 1,717.8 against 2,096.1 KB (378.3 KB). Online SO(16) beats Llama-3 on every slice at seeds 42 and 1: 2.1928/2.1939 against 2.2531/2.2939 (50 KB), 2.1833/2.1826 against 2.2403/2.2769 (100 KB cold), 2.1689/2.1674 against 2.2038/2.2231 (warm). But Llama-3 has no online arm (the comparison is online against static), and the static arm alone wins by only **0.6% on the saved warm slice** (2.1885 against 2.2026; 0.9% and 1.7% on the reruns), smaller than the 1.8% spread of Llama-3 itself over two seeds (2.2531/2.2939); the “3 slices” are two byte sets (50 KB is the prefix of 100 KB, cold and warm 100 KB are the same bytes); the Llama-3 arm is scored in a sliding 128-token window (E654) | Card, explorer, script, paper |
| E662 | “5.92 hours on 1 GB enwik9 on 1 core, 8.4× under the 50 h limit” | The arithmetic is as saved (1e9 / 46,889 B/s / 3600 = 5.92; 50 / 5.92 = 8.4), but 5.92 h is the **100 KB cold** online decode, quoted beside the warm 2.1721, whose saved decode is 40.7 KiB/s = **6.67 h** (7.5× under 50 h); it is a timing of 1.0–2.4 s **scaled by 10,000×–20,000×**, with no enwik9 byte processed. It reproduces: reruns decode 46.3–46.7 KiB/s (100 KB, 5.8–5.9 h) and 48.7–48.8 KiB/s (50 KB), and a 1 MB fx stream decodes at 30.7 fx-KiB/s online (36.3 static), about 5.3 h per raw GB at the training stream’s 0.5985 fx/raw ratio (5.9 h at the slice’s 0.66). The timer excludes loading the weights and replaying the 450,000-byte warm history; speed is that of a fixed model, compression at 1 GB is unknown (E659) | Card, explorer, script, paper |
| E663 | “2,166-code fx-v2 (63.4% shrink)” | “63.4%” is `len(fx)/len(raw)` = 0.6338 on the 50 KB slice (0.6612 on 100 KB, 0.5985 on the 1.9 MB training text): the transform **shrinks by 36.6%** (33.9% and 40.1%), as with #31’s 77.0% (E657). The 2,166 codes (118 + 2,048) and 8,248 B dictionary are as saved, fitted on the training prefix only (bijective on all 2 MB) | Card, explorer, script, paper |
| E664 | “6/6 blind SHA-256 PASS” | **Holds and is wide**: all 50,000 / 100,000 decoded bytes are compared with the raw slice (rerun: every decode of both modes, both seeds, `sha_ok_all_bytes` true). The 6 are static and online × three slices of **one model on two distinct byte streams**, plus three statistical-only decodes; the decoder is given the weights and, for “warm”, the 450,000-byte history file as side inputs (not in the archive); fx-v2 expansion is Python outside the binary (0.05 s for 1.9 MB of fx) | Card, explorer, script, paper |
| E665 | “Cracking the 2.0 bpc Barrier” (title, docstring “Sub-2.0 bpc”, “100% single-core feasible < 10 hours”); “warm … ~700 KB raw history”; “official enwik8”; baselines | **No slice reaches 2.0**: the best is 2.1721 (2.1674 on a rerun). “Warm” is the last 450,000 fx bytes (734,292 raw bytes, “~700 KB”) of the training stream replayed through the PPM/match tables only (the net starts empty); it helps 0.75% (2.1886 → 2.1721). “Official enwik8” is its first 2 MB (as in #28, #31); the slice is held out but adjacent to the training text. The gzip/lzma/bzip2 values in the JSON are hard-coded (3.2234/3.0131/2.9283 and 3.1318/2.8544/2.799, true as cold numbers), as are `d31_v1_*` 2.2157/2.2003; one seed saved | Card, explorer, script |

**What survives.** The saved numbers are the script’s and reproduce within 0.5% on two retrains (online 50 KB cold 2.1928/2.1939, 100 KB warm 2.1689/2.1674; coded sizes within 0.3%). The lossless round trip is checked on every decoded byte, in both modes, on every rerun slice. The online readout is a real zero-byte improvement (0.004–0.018 bpc on the mixed output, 0.043–0.068 on the net alone) at a 19–30% decode-time cost; SO(16) beats Llama-3 on all three slices at both seeds with 18% fewer parameters and 378 KB smaller weights; the decode speed (46–49 KiB/s online, 55–58 static) repeats in one thread, and the mixer beats cold classical tools by 25–32% and primed ones by 6–8%. fx-v2 is bijective with an 8,248 B dictionary and a 36.6% size reduction.

**Not examined (needs more runs).** An enwik9 or 10 MB run (hash-table saturation, whether 2.2 bpc holds); cmix/paq-class or PPM-primed baselines; a byte-for-byte archive counting weights, dictionary and binary; a second decoder machine; a Llama-3 arm with its own online readout, without the sliding window or with a tuned learning rate; the slice at another position of the 100 MB file; more than two retraining seeds; the fx2-cmix-0 and fx2-cmix-T rows beyond the saved JSON; the explorer’s chart code and the paper were not compiled or re-read beyond the numbers.

### Discovery 33 (Official 100 MB enwik8: “1.8215 bpc”, “full 90 MB training”, “−0.351 bpc data-scaling leap”, 20-bit cmix-v3, “10.00 h enwik9”, “6/6 SHA-256”)

The saved JSON, the Python script and the C++ codec were read against each headline number, and the pipeline was rerun here: `errata/d33_rerun.py` (output `d33_rerun.json`, about 20 minutes on the M4) retrains the d = 256, 6-layer Llama-3 and Pure SO(16) nets as the script does (1,200 steps on the 30 MB chunk set) at seed 1 (the script fixes 42), and for the cold and the 10 MB-warm slice encodes the Llama-3 log-probs through the C++ mixer, encodes the SO(16) static and online arms, decodes each (three times for the warm slice) and compares every decoded byte with the raw slice; it also computes the classical baselines cold and primed with the 100 KB / 1 MB / 10 MB that precede the slice. The 100,000,000-byte file is present locally. Check `d33_…`.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E666 | “Crushes gzip −1.027, lzma −0.710, bzip2 −0.636, cmix-v3 −0.282” | The numbers hold and reproduce (seed 1: online warm **1.8149**, cold 1.8278; static 1.8352; saved 1.8215 / 1.8392 / 1.8449). The classical baselines are cold-start, while the warm arm is given the 10 MB before the slice and the nets trained on 30 MB: **lzma primed with the 10 MB scores 2.0194** (1 MB: 2.219; bzip2 primed 2.3237, gzip with a 32 KB dictionary 2.8194), so the lead is **−0.198 bpc, 9.8%**, not −0.710 (28%). The statistical engine alone (“cmix-v3”, 13 models, 2.1033 warm) is **worse than primed lzma** (2.0194); it is a PPM/match mixer, not cmix. Against Llama-3 the lead is real but small: 1.8215 against 1.8728 (2.7%), seed 1 1.8149 against 1.8783 | Card, explorer, script, paper |
| E667 | “Full 90 MB training”, “scaling to 90 MB training”, “the 90 MB official split”, “REAL, FULL 100 MB” | The code encodes **six 5 MB chunks (30 MB, 18,926,189 fx bytes)** of the 90 MB split, and the 1,200 steps × 32 × 128 sample **4,915,200 fx bytes: 26% of those 30 MB, about 9% of the 90 MB** (with replacement). The fx-v2 dictionary is fitted on a 12 MB sample. The scoring slice is **200,000 bytes (0.2% of the file, 4% of the 5 MB test split)**; “1.8215 bpc on 100 MB enwik8” is a 200 KB figure. The file is the official one (SHA-256 2b49720e…c024a8 and SHA-1 57b8363b… match the published values) but is read from a hard-coded local path | Card, explorer, script, paper |
| E668 | “−0.351 bpc data-scaling leap” confirming #32’s data-ceiling diagnosis | The subtraction is right (2.1721 − 1.8215) but compares **different text and different models**: #33 scores bytes 95.0M–95.2M, #32 the 1.9–2.0 MB slice; lzma cold on a same-size 200 KB slice of the first 2 MB is 2.7139 against 2.5317 here, so the later text is 6.7% easier for lzma and **about 0.15 of the 0.351 is the text** (rough, by that ratio). The rest mixes a 3.9M against a 1.85M net, 1,200 against 600 steps, 18.9M against about 1.2M fx training bytes and the 10 MB warm history; no arm varies one of them, so the diagnosis is neither confirmed nor refuted | Card, explorer, script, paper |
| E669 | 45,537 B = “22.8% of raw”; “weight-counted 231.4 MB” | The 45,537 B excludes the **3,679,539 B of weights (3,593.3 KB) and the 8,308 B dictionary: 3,733,384 B (149 bpc) for the 200 KB slice**. The script’s projection (1.8215 × 125 + 3.758 MB overhead, of which 70,000 B for the binary is an assumed constant) **does count them**, as the card says, giving 231.4 MB: 2.30× the 100.42 MB record, assuming the 200 KB figure holds at 1 GB. No archive was built. The “warm” size needs the 10 MB (6,320,511 fx bytes) that precede the slice as a decoder input; only the cold 1.8392 stands alone | Card, explorer, script, paper |
| E670 | “1.8953 standalone beats Llama-3 2.0330 by −0.138”; online gain “free” | The 1.8953 is the **online-adapted** net alone (`NN_BITS`); Llama-3 has no online arm and is scored in a sliding 128-token window (E654): static against static it is 1.9388 against 2.0330 (−0.094), and on the coded output 1.8449 against 1.8728 (1.5%) static, 1.8215 (2.7%) online. The readout is worth **0.0434 on the net alone but 0.0144 (cold) / 0.0234 (warm) on the coded output** (seed 1: 0.0117 / 0.0203), costs 15% decode time (7.2 against 6.3 s), and was measured on the slice it adapts on. SO(16) stays ahead of Llama-3 at seed 1 (1.8149 against 1.8783; 1.883 against 2.0444 standalone), 18.5% fewer parameters, 790.7 KB smaller weights | Card, explorer, script, paper |
| E671 | “10.00 h on 1 GB enwik9 (5× under 50 h)”, “8.71 h static” | Arithmetic as saved (1e9 / 27.1 KiB/s = 10.00 h; 50/10.00 = 5), but it is the **7.2 s decode of 200 KB scaled 5,000×**; no enwik9 byte was processed. It reproduces (27.3 KiB/s online, 31.2 static on the rerun: 9.9 h and 8.7 h). The timer excludes loading the weights and replaying the 10 MB warm history through the tables (the process takes 9.9 s wall against 7.26 s timed) and the Python fx-v2 decode (0.27 s per 10 MB); the 20-bit tables saturate on a larger stream, so speed and bpc at 1 GB are unknown. The “185 h” Llama-3 bar in the explorer is #27’s PyTorch estimate | Card, explorer, script, paper |
| E672 | “6/6 blind SHA-256 PASS” | **Holds and is wide**: all 200,000 decoded bytes are compared with the raw slice (the script asserts equality; every rerun decode is `sha_ok_all_bytes` true). The 6 are stat, static and online × cold and warm of **one byte set** (the same SHA, d8714bbe393b07b4); `fx2-cmix-T` (Llama-3) is encoded only, never decoded; the decoder is given the weights and, for warm, the 10 MB history as side inputs | Card, explorer, script, paper |
| E673 | “fx-v2 … 61.8% shrink” (also paper line 44: “61.8%–63.4% shrink”) | “61.8%” is `len(fx)/len(raw)` = 123,623 / 200,000 = 0.6181, i.e. a **38.2% shrink** (and #32’s 63.4% is a 36.6% shrink, E663). The 2,166 codes and 8,308 B dictionary are as saved. Hard-coded in the script or explorer: `total_codes` 2166, `so16_state_kb` 24.0, the 70,000 B binary, “D#32 v2” 2.1721, the 185.5 h bar | Card, explorer, script, paper |

**What survives.** The saved numbers are the script’s and reproduce on one retrain (online warm 1.8149 against 1.8215, static 1.8352 against 1.8449, cold 1.8278 against 1.8392, coded sizes within 1.1%). The file is the official enwik8 and the slice is held out and disjoint from the training chunks (training chunks end at 80 MB, warm history 85–95 MB). Every decoded byte round-trips. The mixer is ahead of primed lzma by 9.8% and the 3.9M SO(16) ahead of the 4.8M Llama-3 by 2.7% (warm) at two seeds, both with 18.5% fewer parameters; the decode speed (27 KiB/s online, 31 static) repeats in one thread; the online readout is a real zero-byte gain of 0.012–0.023 bpc on the output.

**Not examined (needs more runs).** A run of the full 90 MB (or more steps over the same 30 MB) and the other 4.8 MB of the test split; an enwik9 or 10 MB-slice run (hash saturation, whether 1.8 bpc holds); cmix/paq-class primed baselines; a byte-for-byte archive with weights, dictionary and binary; a control that varies model size, steps, training bytes and slice one at a time (E668); a Llama-3 arm with its own online readout or tuned learning rate; more than two seeds; a second decoder machine; the explorer’s chart code and the paper were not compiled or re-read beyond the numbers.

### Discovery 34 (BitNet-⊙ ternary Cartan-SO(16): “284.6 KB beats FP32 Llama-3 with 22.4× smaller weights”, “extrapolates monotonically 8×”, “5-Zero architecture”, S₄ “Coxeter/Weyl resonance”, 2-bit NEON engine)

The saved JSON, the Python script and `bitnet_odot_cpu.cpp` were read against each headline number, and the pipeline was rerun here: `errata/d34_rerun.py` (output `d34_rerun.json`, about 15 minutes per seed on the M4) retrains the five Module 1 arms as the script does (460 steps, B = 32, T = 128, d = 192, 4 layers, BPE-1024 on the first 3.5 MB of enwik8) at seeds 1 and 2 (the script fixes 42), scores them on the script's own 8,192 validation tokens and on a larger disjoint slice (every window of 128 to 1,024 tokens over 222,645 tokens of bytes 96.0M–96.5M), and measures weight bytes; `errata/d34_rerun_s4_neon.py` (output `d34_rerun_s4_neon.json`) reruns Module 2 (S₄) for seeds 42, 1, 2, 3, 4, 5 and Module 3 (engine timings and parity on untrained and on a trained model). The 100,000,000-byte enwik8 file is present locally. Check `d34_…`.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E674 | “Beats full FP32 Llama-3 (2.7669 bpc) by −0.2575 bpc” | The subtraction is right and repeats (seed 1: 2.7813 against 2.5052; seed 2: 2.8287 against 2.5496), but it is a score **at 8× the training length** where the RoPE Llama-3 breaks (its own T = 128 → 1,024 drift is +0.38 to +0.45). **At the trained length the FP32 Llama-3 is better: 2.3569 against 2.5187 at T = 128 (−0.162; −0.116 and −0.175 at seeds 1 and 2) and still at 256 (2.4379 against 2.5121)**; the two cross between 256 and 512 at all three seeds. The card omits the FP32 SO(16) arm, which is **0.19–0.20 bpc (8%) better than the ternary one at every length and seed** (2.309 against 2.5094; 2.3124 against 2.5052; 2.346 against 2.5496). Each arm is trained once with its own hand-set learning rate (0.015 for the Llama-3s, 0.022 for SO(16)); SO(16) has 17% fewer parameters (1.64M against 1.97M) and takes 4–5× longer to train (195 s against 41 s) | Card, explorer, script |
| E675 | “22.4× smaller weights” (284.6 KB against 6,374.6 KB) | The quotient is right (6,374.6 / 284.6) but compares **FP32 against ternary-packed bytes**: it is the ternarisation, not the architecture. The BitNet b1.58 Llama-3 of the same script, trained on the same tokens, is **348.4 KB (LZMA) / 432 KB packed: the SO(16) is 1.22× smaller than it**, and 18.3× of the 22.4× is what the same ternarisation does to Llama-3. An INT8 Llama-3's matrices are 1,728 KB raw (6.1× the 284.6 KB). The figures are the BitLinear blocks only: with the INT8 embedding table both sides carry (about 190 KB compressed) it is 472.1 KB against 6,561.7 KB (**13.9×**), and the FP32 embedding table of the real model is another 768 KB. 284.6 KB is the 1.64M-parameter model at 1.58 bits (log₂3 = 1.585, so LZMA reaches the entropy of the three symbols); the ternary model is 8% worse than its FP32 twin (E674) | Card, explorer, script |
| E676 | “Extrapolates monotonically 8× on official enwik8 (2.5187 → 2.5094, Δ = −0.0093)” | The numbers are the script's, and the sign repeats: seed 1 −0.0083, seed 2 −0.0066 on the script's tokens; on the 222,645-token slice −0.0109 and −0.0090. It is **a 0.2–0.4% improvement, smaller than the seed spread of the level** (2.5187, 2.5135, 2.5562 at T = 128: 1.7%), and the FP32 SO(16) gets the same or more (−0.0112, −0.011, −0.010; slice −0.0146, −0.0127), so it is a property of the recurrence, not of ternary weights; the 3:1 hybrid is **not** monotone (+0.0024 saved; +0.0031 and +0.0012 on the rerun scripts' tokens). The five lengths are windows over the **same 8,192 tokens (about 18.8 KB of a 120 KB slice at byte 95.0M)**, so a shorter window also starts cold more often and no per-position curve separates context from restart. The model is trained on 1.88M tokens (460 × 32 × 128; the first 3.5 MB, 1.54M tokens, so about 1.2 epochs): “official enwik8” is the official file, 3.5 MB of it for training | Card, explorer, script |
| E677 | “33.3% exact zeros” | Exact after rounding (|w| < γ/2 for the absmean γ; no ties) and as saved (33.28%; 33.27%, 33.34% on the reruns), but **it is the quantiser's rate, not learned sparsity**: Gaussian initial weights give 30.9%, the BitNet Llama-3 arm 33.98%, the hybrid 33.25%. The engine is dense (every zero is multiplied), and the 1.585 bits per weight is the entropy of three about equally likely symbols | Card, explorer |
| E678 | “5-Zero architecture: 0 multiplies, 0 activations, 0 attention, 0 KV, 0 positional encodings” | **0 attention, 0 KV cache (a 24 KB recurrent state instead) and 0 positional encodings hold** for the SO(16) arm. “0 multiplies” does not: the engine's ternary matrix-vector product is `vdotq_s32` (INT8 multiply-accumulate; the weights are unpacked to ±1/0 and multiplied), and the INT8 activation quantiser, the per-tensor scale γ·x-scale, the RMS norms, the gate, the **elementwise u·v product that replaces the MLP activation**, the Householder updates and the readout are float multiplies (`bitnet_odot_cpu.cpp` lines 80–83, 115, 185–186, 206–210, 299). “0 activations” does not: the SO(16) gate is a sigmoid (`expf`, line 284), the inputs are quantised to INT8 per token (in training too), and the reflection vectors are normalised. What is true is narrower: 0 *weight* multiplications are *needed* (the weights are ternary), and the code does not use that; #35's later table-lookup kernel is its own claim | Card, explorer, script, kernel header |
| E679 | S₄: “24.02% → 9.36% … beating BitNet Llama-3 (3.82%) AND FP32 Cartan-SO(8) (13.62% → 6.76%)” | **Chance is 1/24 = 4.17%: the saved Llama-3 3.82% is chance, the 9.36% and 6.76% are about twice it, and on a rerun every arm is at chance.** Six seeds (42, 1, 2, 3, 4, 5), three arms, four lengths: all 72 accuracies lie between **3.37% and 4.79%** (means 4.18%, 4.27%, 4.19%; at the trained T = 32 too, 3.37–4.79%), so none of the three models leaves chance in 450 steps. The saved seed-42 numbers (24.02, 23.0, 17.31, 9.36 and 13.62 …) **did not reproduce at seed 42 or any other seed** (same code, torch 2.10 on MPS; the saved run's device is not recorded, so why is unknown); they are one run, evaluated on 128 sequences with last-half accuracy. In the saved run a model had learned something at T = 32 (24.02%) and decays with length; that is not “resonance”, and the card's “beating FP32” compares two single runs. (The earlier note on the S₄ embedding, E5, stands.) | Card, explorer, script |
| E680 | “Coxeter/Weyl root-system resonance”, “ternary projections snap onto root hyperplanes”, “2.5× faster convergence” | A name for a number, not a measured mechanism. The reflection vectors are `normalize(BitLinear(x))`: the ternary matrix multiplies a real-valued activation, so the vector is continuous, not a root of A₃ or any ternary vector; no hyperplane, Coxeter element or root was measured, and the claimed 24.02% does not reproduce (E679). The explorer's “2.5× Faster Convergence” pill has no convergence measurement behind it (24.02 / 9.36 = 2.57 is a ratio of accuracies at two lengths of one run) | Card, explorer |
| E681 | “Packs a 4.10M model into 938.2 KB L2 RAM (16.0× vs FP32, 757 KB LZMA) at 10,002–36,716 tok/s (cos = 0.999944)”; “6.11 h / 1.66 h enwik9” | **Speed and parity hold**: seven runs of the same binary give 9,947–10,008 and 36,806–36,893 tok/s; cos is 0.99968–0.99991 on three random 4.10M models, 0.99994–0.99997 on the 1.13M ones, and **0.999997 and 0.999996 on the two trained d = 192 models (top-1 equal)**, with 22,100–24,500 tok/s for those. But: the 4.10M and 1.13M models are **untrained random weights** (seed 42; no loss exists for them; the 757 KB LZMA is that of random ternary values), the timing is one 4,000-token loop over a 64-token sequence, parity is the last-token logits of that one sequence. **“16.0×” is 4 B / 0.25 B per weight by construction** (`fp32_block_kb` is defined as 4× the weights, the packed bytes as ¼). 938.2 KB is the packed matrices only (936 KB + row padding): the engine also holds the FP32 embedding table (1,024 KB), an INT8 copy of it for the head (256 KB), the norms and 24 KB of state: **about 2.25 MB resident, about 7× below the FP32 model's 16.0 MB**; the “L2” fit was not measured. The hours assume 220M tokens: the BPE-1024 of this script is 2.29 bytes per token, so enwik9 is 437M tokens and the same speeds give **12.1 h and 3.3 h**, for the forward pass alone (no mixer, no coder). “30.4× / 111.5× vs L3 8K” divides by 329.4 tok/s, #27's PyTorch FP32 Llama-3 | Card, explorer, script |
| E682 | Hard-coded numbers and wording in the script, explorer and card | In the script: the 329.4 tok/s divisor (#27's PyTorch model), 220,000,000 tokens, the hard-coded `~/.gemini` data path, seed 42 in all modules, a `/tmp` binary path, and a docstring title “Official 100 MB enwik8” for a 3.5 MB training prefix plus a 120 KB validation slice (only 8,192 tokens are scored). In the explorer: the 2.5187, 285 KB, 22.4×, 24.0% → 9.4%, 938 KB, 111.5× strings and the y-axis annotation are typed into the HTML or its JavaScript rather than read from the JSON. The saved JSON is the script's output and was not edited | Script header, explorer |

**What survives.** The saved Module 1 numbers reproduce on two retrains (ternary SO(16) 2.5135 and 2.5052 at 128 and 1,024 at seed 1, 2.5562 and 2.5496 at seed 2, against 2.5187 and 2.5094), the drift of the FP32 Llama-3 repeats (+0.38, +0.45) and the ternary SO(16) beats it beyond about 2–4× the training length at all three seeds, with 17% fewer parameters; the ternary model's 1.58 bits per weight and 284.6 KB LZMA block size are as stated (the BitNet Llama-3 is 348.4 KB, 22% larger, and 0.25 bpc worse at 1,024 but better at 128); the 33.3% zeros are exact; 0 attention, 0 KV cache and 0 positional encodings are true of the code; the engine's speed (10.0k and 36.8k tok/s) and its parity with PyTorch (0.99999 on trained models) repeat.

**Not examined (needs more runs).** More than three seeds or a larger-token Module 1 (460 steps is short; 1.2 epochs of 3.5 MB); a Llama-3 with a position code that extrapolates (NoPE, ALiBi) or with a sliding window, and tuned learning rates for both families (E674); per-position loss to separate context from window restart (E676); an INT8 and a ternary Llama-3 *engine* in the same C++ for a like-for-like speed; a trained 4.10M model, enwik9 itself and a coder on top (E681); why the saved S₄ numbers do not reproduce (device, library version) and whether longer or tuned S₄ training makes any arm leave chance (E679); the explorer's chart code was not re-read beyond its numbers, and the paper has no sentence on #34.

### Discovery 35 (BitNet-⊙ ternary SO(16) in fx-v2 + cmix-v3: “true zero-multiplier TL1 NEON kernel beats INT8 SDOT”, “2.89× bigger free recovery, erasing 80.8% of the ternary tax”, “861.7 KB total archive”, “230.7 MB / 9.33 h Pareto-dominates D#33”, “1.85M beats the FP32 Llama-3”, “9/9 blind SHA-256”)

The saved JSON, the Python script and `fx2_cmix_bitnet_odot_codec.cpp` were read against each headline number, and the pipeline was rerun here. `errata/d35_rerun.py timing` (output `d35_timing.json`) builds the codec and #30's INT8 engine, exports random-weight models of the shapes the card times and times TL1, SDOT2B and #30's INT8 SDOT 7 times each, interleaved, and counts multiplies; `errata/d35_rerun.py full` (output `d35_rerun.json`, about 40 minutes on the M4) retrains the 3.90M and 1.85M ternary nets as the script does (1,000 steps, B = 32, T = 128, 30 MB of fx chunks) at seed 1 (the script fixes 42) and an FP32 twin of the 3.90M net with the same recipe, runs cold and warm-10 MB static and online_fw with every decoded byte compared, times the kernels on the trained nets, and re-encodes with the weights reconstructed the way the archive stores them. The 100,000,000-byte enwik8 file is present locally (same file as #33). Check `d35_…`.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E683 | “True zero-multiplier 32-row tiled ARM64 NEON TL1 LUT kernel”; “Zero-Mul TL1”; “0-mul” | **The ternary matrix-vector products are multiplication-free** (`gemv_tl1_neon`: a table lookup `vqtbl1q_s8` and an add `vaddw_s8`, no `vdotq`), and they are 98.3% (3.90M) and 97.3% (1.85M) of the multiply-accumulates (3,835,392 against 65,536; 1,797,120 against 49,152). **The engine is not zero-multiplier:** the LM head is an INT8 `vdotq_s32` product (`gemv_head_int8`, the other 1.7% / 2.7%), the activation quantiser, the per-row output rescale (`vmulq_f32(…, vsc)`), the RMS norms, the gate sigmoid (`expf`), the SO(16) recurrence (a 16×16 state per head, `vfmaq`), the elementwise u·v product and the online readout are float multiplies. TL1 also quantises activations to ±63 (6 bits; the paper says INT7) against ±127: parity with PyTorch is cos 0.99993 against 0.999997 for the SDOT2B arm, max logit error 0.13 against 0.025 | Card, explorer, script header, paper |
| E684 | “22,458 tok/s at 3.90M, beating hardware INT8 SDOT 21,788 tok/s (cos = 0.999930)”, “45,835 tok/s at 1.85M” | **The speed is real and repeats, and TL1 is the faster kernel; the comparison is not like for like.** The 22,458 is one 8,192-token loop on the trained weights (so, unlike #30 and #34, not random weights); on the retrained seed-1 nets TL1 gives 22,254–23,788 (median 23.7k) and 45,722–45,957 tok/s, SDOT2B 16,549–16,579 and 33,740–33,905: TL1 is **1.36× the 2-bit-unpack SDOT2B arm of the same script, repeatably** (decoding the same 200 KB online: 6.72 s against 8.86 s). The 21,788 it “beats” is #30's different model (4.10M, a 1,024-way head, Pure SO(16) with its own MLP), a number typed into the script; **timed on this Mac in the same session** that engine gives 21,128–22,102 (median 21,745) and the TL1 engine on random 3.90M weights 23,469–25,717 (median 25,443), so TL1 is ahead of it by about 17% on the medians (6–22% over the range of runs), not by the card's 3%, and the models differ. The first of seven runs is 8% slower than the rest, so a single timing has that spread. SDOT2B is the 2-bit unpack of E683 plus a different activation range, not “hardware INT8 SDOT” | Card, explorer, script header, paper |
| E685 | “Online ΔW_fw unlocks a 2.89× bigger free recovery on 1.58-bit weights (−0.1256 bpc, erasing 80.8% of the ternary tax for 0 extra bytes)” | The arithmetic is the saved JSON's and **repeats**: seed 1 gives 2.0285 → 1.9040 = −0.1245 on the net alone (INT8 SO(16) seed 1, #33 rerun: −0.0430, ratio 2.9×), and the 1.85M net −0.1294 (saved −0.1331). **But −0.1256 is the net alone (`NN_BITS`), not the coded output:** the coded gain of the online arm is **−0.0522** (1.8904 → 1.8382; seed 1: 1.8900 → 1.8366, −0.0534), 42% of the headline, against −0.0234 for INT8 at seed 42 (−0.0203 at seed 1; 2.2–2.6×, not 2.89×). It is not free: the online arm decodes 15–16% longer (6.72 s against 5.78 s). The “80.8% of the tax” is (2.0405 − 1.9149) / (2.0405 − 1.9388) against #33's INT8 SO(16) static net, **a different recipe** (HutterLM, 1,200 steps, lr 0.018 against 1,000 steps, lr 0.022); on the coded output it is 63% (60% at seed 1), and the ternary model **still trails the INT8 one by 0.0167** (1.8382 against 1.8215; 0.0217 at seed 1). The same-recipe FP32 twin of the 3.90M net (seed 1) is 0.120 better as a static net (1.9081 against 2.0285 windowed) and 0.055 better coded (1.835 against 1.8900): the ternary net with the readout (1.8366) ends 0.0016 *behind* that FP32 net without one; what an FP32 net would gain from the readout is not measured here. The larger gain is a larger headroom on a weaker net, not a property of 1.58-bit weights | Card, explorer, script header, paper |
| E686 | “NEW 230.7 MB projected 1 GB enwik9 record … strictly Pareto-dominating D#33 INT8 231.4 MB / 10.00 h”; “1.8382 bpc” | The arithmetic is right (1.8382 × 125 + 0.882 = 230.7; 1.8215 × 125 + 3.718 = 231.4) and 1.8382 reproduces (1.8366 at seed 1). But **it is a projection of a 200 KB bpc to 1 GB** (a 125 MB-per-bpc line plus the weights), not a measured enwik9, and the 0.7 MB (0.3%) margin is the weights only: the ternary model is **worse in bpc by 0.9%** (1.8382 against 1.8215) and saves 2.84 MB of weights. **At seed 1 it disappears: 230.5 against 230.6 MB** (1.8366 and 1.8149), well inside the seed spread of either model (INT8 1.8215 / 1.8149; ternary 1.8382 / 1.8366). The time axis is one scaled 200 KB timing (E689). As in #33, the 100.42 MB record the projection is measured against is 2.3× smaller than 230.7 MB. “4.21× smaller than D#33” is the weight bytes 3.718 / 0.882 MB: INT8 against 1.585-bit storage (E687) | Card, explorer, script header, paper |
| E687 | “861.7 KB TOTAL self-contained archive overhead (824.5 KB LZMA weights + 8.1 KB dict + 29.1 KB stripped LZMA C++17 binary)” | **The weight bytes are real and the model survives being rebuilt from them:** 844,248 B is the LZMA-9 of the 2-bit-packed ternary blocks (762.8 KB, 1.585 bits per weight) with fp32 γ, fp16 norms and biases, plus the INT8-per-row embedding (61.4 KB); re-encoding with the embedding and norms reconstructed from those formats gives **the same coded size** (seed 1: 45,915 against 45,916 B for 3.90M, 46,721 against 46,718 B for 1.85M, decoded byte-exact). **The archive itself was never built or unpacked:** 29.8 KB is the LZMA of the 102,016-byte stripped binary compiled with `-mcpu=native` on this M4 (it needs an `xz` decoder to unpack and does not contain the fx-v2 decoder, which is the Python `FxV2Codec`, nor the 8.3 KB dict's loader), the warm runs need the preceding 10 MB as decoder input, and nothing assembles the three parts and decodes from them. Same family of limits as #33's “3.73 MB”: the byte counts are correct, “self-contained” is not shown | Card, explorer, script header, paper |
| E688 | “Even our 442.9 KB 1.85M model hits 1.8717 bpc in 5.31 h — beating full 4.79M FP32 Llama-3 (1.8728 bpc)” | **True as numbers and at the second seed (1.8687 against #33's rerun Llama-3 1.8783), but the margin is the online arm.** 1.8728 is #33's FP32 Llama-3 mixed with no online arm (scored in a sliding 128-token window, 1,200 steps, its own rate; #33 E670): the margin is **0.0011** at seed 42 (inside the 0.0055 seed spread of that model) and 0.0096 at seed 1. **The 1.85M net's own static coding is 1.9230 (1.9195 at seed 1), 0.050 behind the FP32 Llama-3**; the online readout gives it −0.051. The comparison in the same script, the ternary Llama-3 (static only, same 1,000 steps), is 1.9073 and loses to the 3.90M static 1.8904 by 0.017. The two nets have 1.85M and 4.79M parameters, so “beating” a larger FP32 model is true for the whole pipeline with a readout, not for the net | Card, explorer, script header, paper |
| E689 | “9.33 h” (3.90M), “5.31 h” (1.85M) for 1 GB; “1 core” | Each is the decode time of **one 200 KB slice (123,623 fx bytes) × 5,000**: 6.717 s → 9.33 h, 3.824 s → 5.31 h; seed 1 gives 6.63 s → 9.2 h and 3.82 s → 5.3 h. The timer starts after the engine load and the 10 MB warm replay (wall clock of the same warm decode: 9.18 s against 6.63 s, the 2.5 s being the one-off replay), one timing per cell in the saved run, and no enwik9 was run; the card's “10.00 h” for #33 is the same kind of number (E669). The `bench_kernels` hours (7.65 h, 3.75 h, 618.1M fx tokens) are forward passes only | Card, explorer, script header, paper |
| E690 | “Official 100 MB enwik8” “exact D#33 twins”; baselines in the explorer (lzma −9 2.5317, bzip2 2.4578, gzip 2.8488, cmix-v3 2.1033) | Training and test are #33's: 1,000 steps × 32 × 128 = 4.1M tokens (21.6% of the 18.9M fx bytes of the 30 MB subset of six 5 MB chunks, about 7% of the 90 MB), one seed (42), test = raw[95.0M:95.2M] disjoint from training (E667). The “twins” are not the same training: 1,000 steps and lr 0.022 for the ternary nets, 1,200 steps and lr 0.018 for the INT8 one. **The classical baselines the explorer plots are cold; primed with the preceding 10 MB (what the model gets), lzma is 2.0194 (#33 rerun) and the 1.8382 is 9.0% below it**, the 1.8717 of the 1.85M 7.3%. The ternary arm costs 0.9% in coded bpc against the INT8 one (E686) | Explorer, script header |
| E691 | “9/9 blind SHA-256 PASS (d8714bbe393b07b4)” | There are nine decodes (4 cold + 5 warm, including the SDOT2B check) and **all are the same 200,000-byte slice**, all compared byte for byte with the raw (the hash printed is that of the raw slice, `d8714bbe393b07b4`, the same as #33's); “blind” means the decoder is a separate process that gets only the file. The BitNet-L3 arm is only encoded, never decoded. A second text, another position or a longer stream would have been a second test | Card, explorer, paper |
| E692 | Wording and hard-coded numbers in the script, explorer, card and paper | In the script: 10,001.9 and 21,787.5 tok/s typed in (E684), the 893.6 s / 568.8 s training times typed in for the reload branch, a hard-coded `~/.gemini` data path, seed 42 in every arm, `/tmp` paths, “EXACT D#33 twins” (E690). In the explorer: the D#30 row is given D#33's 3,593.3 KB weights, the bzip2/lzma/gzip row sits in the warm/cold/nn columns (2.4578 / 2.5317 / 2.8488), and 22,458, 861.7, 230.7, 80.8% and 2.89× are typed in the HTML or its JavaScript rather than read from the JSON. The saved JSON is the script's output and was not edited. The Preprint-5 manuscript repeats the card's claims (and the `96.0%` dual-timescale claim, which is #36's and not examined here) | Script header, explorer, paper (annotated) |

**What survives.** The numbers reproduce on a seed-1 retrain: 1.8366 / 1.8687 warm online (against 1.8382 / 1.8717), 1.874 / 1.9329 cold, the net-alone online gain of −0.1245 / −0.1294 and its 2.9× ratio against INT8, 762.7 KB of LZMA blocks at 1.585 bits per weight, and every coded run's decoded bytes equal the slice. TL1 is a real and repeatable speed-up: 1.36× the SDOT2B arm of the same script on trained weights, 23.7k and 45.8k tok/s on this Mac, with the same coded size (45,956 against 45,953 B); the ternary block products are multiplication-free (98% of the multiply-accumulates). The archive's weight bytes are the right size and the model rebuilt from them codes the same bytes. The online readout is a real 0-byte gain on the coded output (−0.052), and the ternary pipeline is within 1% of the INT8 one in bpc with 4.2× fewer weight bytes.

**Not examined (needs more runs).** A real archive that is unpacked and decoded end to end (with the fx-v2 decoder and dict loader) and enwik9 itself; more than two seeds; an FP32 or INT8 twin that also gets the online readout (the same-recipe FP32 twin here is static only, so whether the ternary tax is “erased” by a readout is not isolated); the INT8 Llama-3 or an FP32 Llama-3 with its own online arm, unwindowed and tuned; cmix/paq baselines; other test bytes and the full 90 MB of training; a like-for-like TL1 against a vdot kernel on the same weights with the same 6-bit activations; and #36's dual-timescale numbers.

### Discovery 36 (Looped 2× BitNet-⊙ + dual-timescale fast-weights + 1.0 MB stress test: “erasing 96.0% of the 1.58-bit tax”, “zero-retrain 1.8382 → 1.7713”, “1.7472 bpc / 219.3 MB”, “1.7994 bpc on a full megabyte / 225.8 MB”, “1.8515 bpc standalone NN beating 3.72 MB INT8 1.8954”, “476.9 KB looped model at 1.7696 bpc”, “14/14 blind SHA-256”)

The saved JSON, the Python script and `fx2_cmix_bitnet_v2_codec.cpp` were read against each headline number, and the pipeline was rerun here. `errata/d36_rerun.py` (output `d36_rerun.json`) does three things. `train` retrains #36's own v2 3.90M (T = 256, 1,400 Muon steps, B = 16, the script's own recipe) at seed 1 (the script fixes 42; 1,338 s on the M4). `arms` runs the v2 codec on five 200,000-byte slices of enwik8 (bytes 95.0M, the slice the card scores, and 96.0M, 97.0M, 98.0M, 99.0M; warm = the 10 MB before 95.0M, as the card) with static, single_fw and dual_fw readouts, the v2 and v3 mixer, and a scratch copy of the codec in which the slow timescale is switched off (`D36_NOSLOW`); the dual_fw + v3 arm is also decoded and every byte compared. It runs on the seed-1 3.90M weights of #35's rerun and on the seed-1 v2 retrain, and also runs #35's own codec on the same weights. `stress` encodes the 1 MB slice chunked (as the card) and unchunked. The 100,000,000-byte enwik8 file is present locally. Check `d36_…`.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E693 | “Erasing 96.0% of the 1.58-bit tax” (dual-timescale readout 1.8995 vs INT8 1.8954 bpc) | **1.8995 and 1.8954 are both nets alone (`NN_BITS`), not the coded output, and the 96.0% appears nowhere in the script or the JSON; it is typed in the card, explorer and paper.** 1.8954 is #33's INT8 net of another recipe (1,200 steps, lr 0.018) with a *single*-timescale readout, 1.8995 is the ternary net with a dual one on a rewritten codec, so the two are not like for like (the nearest formula on the saved numbers, (2.0405 − 1.8995) / (2.0405 − 1.8954), gives 97.2%, and #35's 80.8% used another denominator). On the coded output the ternary-INT8 comparison cannot be made here: INT8 was never run in the v2 codec. What the reruns show is where the “erasure” comes from. At seed 1 (slice 95.0M) the ternary net with no readout and the v3 mixer, `static_v3`, codes **1.8296**, already below #33's INT8 static 1.8352 (old codec); the codec rewrite and the mixer account for far more than the readout (E694–E695). “Erased” is therefore a statement about a newer codec, not about 1.58-bit weights | Card, explorer, paper (annotated) |
| E694 | “With zero retraining, Dual-FW + MixerV3 + Match-12 drop D#35 3.90M from 1.8382 → 1.7713 bpc (−0.0669 free)”; “zero-retrain causal ablation” | **Half of the −0.0669 is a different codec, not an ablation arm.** The saved JSON's own first arm on the same weights and slice, `d35_390m_single_v2_warm`, is **1.8059**, not 1.8382; the explorer's table row “D#35 Single-FW + V2” prints 1.8382 and its progression chart starts there. Rerun, seed-1 weights, slice 95.0M: #35's codec (online_fw) 1.8366, the v2 codec's single_fw + v2 mixer 1.8042: **−0.0324 from rewriting the C++ (cmix and engine) alone**, and −0.033 the same on the mean of five slices (1.8773 → 1.8446), −0.032 on the v2 retrain. The three arms the card does ablate are real but small: saved dual alone −0.0065, v3 alone −0.0277, both −0.0346 (rerun, five slices: −0.0073, −0.0308, −0.0384). The v3 mixer helps with no readout at all (static 1.8982 → 1.8688, −0.029). “Free” means 0 archive bytes, not 0 time (E695); it is not a causal ablation, since the first step changes the codec and every arm is one run on one slice | Card, explorer, script header, paper (annotated) |
| E695 | “Dual-Timescale Online Fast-Weights (ΔW_fast + ΔW_slow)” as a free gain | **Real, small, and it holds on other slices.** Dual against single readout, coded: saved −0.0065 (v2 mixer) / −0.0069 (v3); rerun on five slices, seed-1 weights −0.0062 to −0.0083 (mean −0.0073 v2, −0.0076 v3) and on the v2 retrain −0.0061 to −0.0078 (v2 mixer), all decodes byte-exact. The saved dual net-alone gain is −0.0154 (1.9149 → 1.8995). **It costs decode time: +3.4% on average** (+1% to +7% over ten slice/model pairs, v3 mixer, decoding the same slice). The dual readout is also a retune: with the slow timescale switched off, the dual's fast constants alone (lr 0.28/(‖x‖² + 14), decay 0.9955) are *worse* than the single-timescale readout (1.8274 against 1.8138, v3, five slices; 1.8171 against 1.8042 on the tuned slice), so the gain is the slow term. The constants are hand-set in the C++; how they were chosen and on which bytes is not recorded, and the card scores them on the slice it ablates on (95.0M). The held-out slices (96–99M) show the gain is not specific to it, but no other model family, task or INT8 net was given the same readout | Card, explorer, paper (annotated) |
| E696 | “1.7472 bpc warm (43,679 B) → 219.3 MB 1 GB projection”; “1.7752 cold” | The number **reproduces on a retrain at seed 1**: 1.7488 (43,720 B; the retrain's recipe is the script's: 1,338 s against 1,369 s). **But it is the most favourable of the slices.** The five 200 KB slices give 1.7488 / 1.8780 / 1.8436 / 1.7174 / 1.7400 (mean **1.7856**; the same arm with the d35 weights: 1.7684 / 1.8962 / 1.8654 / 1.7398 / 1.7614, mean 1.8062), so the card's slice is 2.1% below the mean, and the projections (bpc × 125 MB + the 0.878 MB archive) are **224.1 MB** on that mean and 226.2 MB on the 1 MB run, against the card's 219.3 MB. The 219.3 is a projection of one 200 KB slice to 1 GB, as E686: the 125 MB-per-bpc line is the only link between a 200 KB test and enwik9. Baselines: lzma primed with the same 10 MB is 2.0194 on this slice (#33 rerun), so the 1.7472 is 13.5% below it, not the cold-baseline margin the explorer's chart implies | Card, explorer, script header, paper (annotated) |
| E697 | “1.7994 bpc across a full 1,000,000-byte (1.0 MB) stress test (224,929 B, 225.8 MB, 9.78 h, 35 s decode)”; “1.0 MB blind SHA 9fb4d776b32de68d” | **True as measured and it repeats** (v2 retrain, seed 1: 225,368 B = 1.8029, 226.2 MB; chunked and unchunked encodes are byte-identical in size). It is the representative figure of the card, 3% worse than the 200 KB one. Limits: the `raw_kb_end` of the per-chunk series are *nominal*: the encoder splits the 631,237 fx bytes into ten equal parts, so a “100 KB chunk” is 63,124 fx bytes, which is neither 100,000 raw bytes nor a text boundary, and the first “200 KB” of the stress run (1.7818) is not the same bytes as the 200 KB test (1.7472). “Dips to 1.5978 on chunk 3” is a stretch of enwik8 that is easier for every arm. The 9.78 h is the 35.2 s decode × 1,000 (E700). The card's earlier correction stays: 224,929 B plus 878,008 B of archive is more than the 1 MB input | Card, explorer, paper (annotated) |
| E698 | “1.8515 bpc standalone NN (zero cmix) beating D#33's 3.72 MB INT8 standalone 1.8954 by −0.0439” | The 1.8515 is the net's own log-loss on the slice **with the online dual readout adapting it** (NN_BITS), the 1.8954 is another model with a single readout; they are not the same recipe: #36's v2 net is trained at T = 256 for 1,400 steps with lr 0.022 and B = 16, #33's INT8 net at 1,200 steps, lr 0.018. The recipe matters more than the weight format: at seed 1 the *same ternary architecture* trained as in #35 (T = 128, 1,000 steps) is 1.8886 with the dual readout (slice 95.0M) and the v2 recipe 1.8489, **−0.040 on the net alone**, and −0.020 coded (1.7684 → 1.7488). Whether an INT8 net with the v2 recipe is better still was not run. “857.4 KB TOTAL” is 844,156 B (LZMA-9 weights) + 8,308 B (dict) + 25,544 B (LZMA of the 101,632-byte stripped binary, compiled with `-mcpu=native` on this M4); as in #35 (E687) the archive was never assembled or unpacked, the fx-v2 decoder is the Python `FxV2Codec`, and the warm runs need the preceding 10 MB as decoder input | Card, explorer, script header, paper (annotated) |
| E699 | “476.9 KB Looped 2× (3L × 2) BitNet-⊙ reaches 1.7696 bpc (221.7 MB) — beating unlooped D#35 3.90M & D#33 INT8 at 7.6× smaller archive” | The numbers are the saved JSON's. “Beating” is **0.0017 bpc (0.1%) against the zero-retrain D#35 net** (1.7696 against 1.7713, one run each on one slice, smaller than the 0.007 the dual readout alone gives) and the D#33 INT8 figure (1.8215) got neither the dual readout nor the v3 mixer nor Match-12 (E694–E695). On the 1 MB run the looped model is **worse than the unlooped v2** (1.8264 against 1.7994; 228,304 against 224,929 B, and the cold 200 KB 1.8160 against 1.7752), so the “sub-0.5 MB” model is a size/quality trade, not a win. “7.6×” is 3.718 MB / 0.488 MB, the INT8 weights against 1.585-bit ones. The looped model was **not retrained here** (the 3L × 2 net was not rerun at a second seed): one seed, as the card | Card, explorer, paper (annotated) |
| E700 | “9.63 / 9.78 h”, “5.50 / 5.80 h” for 1 GB on one core | The 200 KB figures are 6.931 s (3.90M), 6.91 s (looped) and 3.96 s (1.85M) × 5,000, the 1 MB ones 35.2, 35.2 and 20.9 s × 1,000, and the timer starts after the engine load and the 10 MB warm replay, one timing per cell (the rerun's decodes of the same slice take 6.7–7.6 s, a ±6% spread); nothing near 1 GB or enwik9 was run. Same family as E689 / E669 | Card, explorer, script header, paper (annotated) |
| E701 | “14/14 blind SHA-256 PASS”; wording and hard-coded numbers in the script, explorer, card and paper | There are 14 round trips, **eleven on the same 200,000-byte slice** (all seven ablation arms, four evaluation arms) **and three on the 1,000,000-byte slice that contains it**; all byte-exact (every one compares the decoded bytes with the raw, the hash printed is the raw slice's). The ablation loads `/tmp/d35_bitnet_390m.bin` and `/tmp/d35_bitnet_185m.bin`, files that are not in the repository, so “exact D#35 weights” cannot be checked from it (the reruns use the seed-1 retrain of #35's recipe and give the same pattern on both models). Seed 42 in every arm; a hard-coded `~/.gemini` path; the 96.0%, 219.3 / 225.8 MB, 1.7472, 1.8382 “D#35” rows, the chart arrays and the trajectory (276.0 → 219.3 MB, a mix of 200 KB projections and one 1 MB bar) are typed in the explorer, not read from the JSON; the explorer's “Zero-Mul TL1” is E683's claim (the INT8 head, float norms and gate stay). The saved JSON is the script's output and was not edited. The Preprint-5 manuscript repeats the card (the 96.0%, 1.75 bpc, 219.3 / 225.8 MB, the “causal ablation” and “weight-counted trajectory”) | Script header, explorer, card, paper (annotated) |

**What survives.** The numbers reproduce on a seed-1 retrain of #36's own recipe: 1.7488 bpc warm on the card's slice (against 1.7472), 1.8029 on the full megabyte (against 1.7994), 844,144 B of LZMA weights, and every coded run decoded byte-exact. The dual-timescale readout is a real gain over the single one on every one of five slices and two models (−0.006 to −0.008 coded, −0.015 on the net) with the slow timescale doing the work; the confidence-gated v3 mixer is a larger one (−0.028 coded with the readout, −0.029 static); a T = 256 training run buys −0.020 coded over #35's recipe; and the 1 MB test shows the pipeline holds on a megabyte (1.80–1.82 bpc). Under the same codec the v2 recipe's net is ahead of the #35-recipe net on every slice tried (−0.018 to −0.022 coded).

**Not examined (needs more runs).** An INT8 (or FP32) net run through the v2 codec with the dual readout and the v3 mixer, which is what “erasing the tax” needs; the looped model at a second seed and its 1 MB run's repeatability; more than one retrain seed of the v2 net; how the dual constants were chosen (a held-out sweep on its own); #35's original weights files and the zero-retrain run on them; a real archive unpacked and decoded together with the fx-v2 decoder; enwik9 itself and a primed cmix/paq baseline on the 1 MB slice; and the explorer's chart code beyond its numbers.

### Discovery 37 (Lagrange 1.58-bit dimension theorem, quartimax Lie crystallization: “strict A₅ gap k=3 vs k=5”, “100.0% @ T=100K on S₄/A₅/S₅”, “erasing 100% of FP32 drift, hom_max 0.000000”, “112 / 340 / 552 B”, “10,000,000 zero-float C++17 steps (1,666,666× OOD) at 12.4M–30.3M comps/s”, “3/3 exact match”)

The saved JSON, the script and `crystallographic_s5_cpu.cpp` were read against each headline number, and the pieces that fit a Mac were rerun. `errata/d37_rerun.py` has three stages (outputs `d37_rerun_arith.json`, `d37_rerun_train.json`, `d37_rerun_cpp.json`). `arith` checks the divisibility table, enumerates the ternary orthogonal matrices (k = 3 by all 3⁹ matrices, k = 4 over the rows of norm 1) and computes the byte counts. `train` runs the script's own `train_lie_quartimax` at seeds 100–105 for both recipes (`q_ramp` 0.9 and `q_const` 0.4) on S₄ (k = 3), A₅ (k = 5) and S₅ (k = 5), 36 snaps in all, checks every snapped set for an exact faithful representation over all |G|² pairs, evaluates the snap and the same net before it at L = 1,000 (256 sequences) and 100,000 (256 sequences, also in float64), and trains the unregularised FP32 twin at the crystal k and at k = 3 on the same seeds. `cpp` builds the script's C++ loop, runs it five times per group on the textbook matrices with no training (S₄: the 24 cube rotations; A₅, S₅: the permutation matrices) and times a plain Cayley-table loop with the same random stream. Check `d37_…`.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E702 | “Proves Lagrange's 1.58-Bit Dimension Theorem (|G| must divide 2^k k!)”; “strict gap on A₅: k_min^FP32 = 3 vs k_min^1.58b = 5” | **True and textbook, not a discovery.** An orthogonal ternary matrix has unit-norm rows, so each row has one ±1 entry: it is a signed permutation matrix, and B_k has order 2^k k! (enumerated here: 48 for k = 3, 384 for k = 4; the paper's own proof is these three lines). A faithful ternary representation is then a subgroup of B_k, so |G| divides 2^k k! by Lagrange's theorem. 5 divides 2^k k! only for k ≥ 5, so A₅ needs k = 5; A₅ ⊂ SO(3) is the icosahedral group. **The divisibility is necessary, not sufficient, and the explorer's “exact divisibility boundary appears” is not what the data show:** S₄ at k = 4 (24 | 384) reaches 10.94% and at k = 6 (24 | 46,080) 6.25%, S₅ at k = 6 (120 | 46,080) 2.34%, all at chance. The failures at the forbidden k (A₅ k = 3, 4; S₅ k = 3, 4) are not a test of the theorem, because the theorem makes success impossible for any method. “Weil local rigidity” as the reason the naive STE fails is an unproved attribution (the naive-STE numbers 6.64 / 3.12 / 2.73% are typed into the script as `naive_ste_failure_ref`; not rerun here) | Card, explorer, script header, paper (annotated) |
| E703 | “100.0% @ T=100K on S₄/A₅/S₅”; “exact”; “locks to T=100,000” | **True when the snap lands on an exact representation, and then by construction.** The three crystals are the textbook ones: S₄ k = 3 has traces 3, −1 (9), 0 (8), 1 (6) (the cube rotations), A₅ k = 5 has 5, 2 (20), 1 (15), 0 (24) (the permutation matrices on five points), S₅ k = 5 has the permutation traces times the sign (−3 (10), −1 (30), 0 (44), 1 (15), 2 (20), 5). A set of matrices that multiplies like the group is exact at every length, so 100.0% at 10⁵ (or 10⁷) says nothing beyond that the snap found one. **What is learned is whether it lands, and that is about one seed in five:** rerun seeds 100–105, both recipes, success (exact and faithful, 100.0% at 100K) in **2 of 12 for S₄** (`q_ramp` only), **2 of 12 for A₅** (`q_const` only), **3 of 12 for S₅** (2 `q_ramp`, 1 `q_const`); every failure is at chance (and several S₄ failures are exact but not faithful, i.e. a non-faithful representation of the 24-element group). The script tries up to six recipes/seeds per cell, stops at the first with ≥ 99.9%, and scores them on the same L = 1,000 evaluation set it reports (saved: S₄ k = 3, success on trial 6 of 6; A₅ k = 5, trial 2 of 2; S₅ k = 5, trial 1 of 1; the recipe order is hand-set per group). Not disclosed on the card | Card, explorer, script header, paper (annotated) |
| E704 | “FP32 @ 100K 1.56%” → “teleports to 100.0%”; “erasing 100% of continuous FP32 Lie drift”; “strictly beats Golden FP32 k=3 (32.81%)” | The 1.56% is **the same quartimax-regularised net before the snap, on 64 sequences at chance 1.67%**; the explorer's table puts this and, for S₄, the unregularised k = 3 FP32 (1.56%) in one column. **The snap is not what the S₅ result needs: the pre-snap net is already 100.0% at T = 100,000 in the saved run** (the paper's own table prints it) **and in the rerun (99.61 and 100.0% for the two `q_ramp` successes)**. Where the snap does rescue (A₅: 31.6% → 100.0% at 100K; S₄: 2.7% → 100.0%), it is rounding a net that is near a representation onto the exact one, with all-or-nothing results. The drift is not float32 round-off: the pre-snap nets give the same accuracy in float64 at 100K. The “Golden FP32 k = 3” baseline is a trained rotation net: 100% at L = 1,000 on 4 of 6 seeds (the script stops at the first success), 80–100% at 10K and **24–41% at 100K** (rerun 41.4 and 23.8%; saved 32.81%), so the FP32 k = 3 icosahedral net is not a failure at the horizon of its training, and the unregularised FP32 nets of S₅ (all seeds ≤ 2.3% at L = 1,000, k = 3 and 5) and A₅ at k = 5 (≤ 53%) never find a representation: that is a short-horizon training failure of the recipe (L = 6, 1,800–2,400 steps, no regulariser), not evidence about 32-bit precision. “hom_max = 0.000000” is exactness of the snapped set; no pre-snap hom_max is reported for the quartimax nets (the golden k = 3 net's 0.031 is a different object) | Card, explorer, script header, paper (annotated) |
| E705 | “hom_max = 0.000000, ortho = 0.0e+00, 100.0% dyadic Coxeter factorization, exact textbook integer character spectra” | **All true, all arithmetic.** The homomorphism check runs over all |G|² pairs (14,400 for S₅) and is a real full verification of the snapped set. The “Cartan–Dieudonné factorization” of every crystal into ternary Householder reflections is the standard decomposition of a signed permutation into transpositions (u = eᵢ − eⱼ, ‖u‖² = 2) and sign flips (u = eᵢ, ‖u‖² = 1); the function returns `None` on anything that is not a signed permutation, so 100% is not a measurement beyond the matrices being signed permutations. The character spectra are the textbook ones (E703) | Card, explorer, script header, paper (annotated) |
| E706 | “10,000,000 consecutive NC¹ compositions (1,666,666× OOD), zero floats, zero multiplications, 3/3 EXACT MATCH” | **The run is real and reproduces (five runs per group, all exact), but it is a test of an integer table, not of the learned model.** The same C++ with the *textbook* matrices (no training, no snap) matches exactly on S₄, A₅ and S₅. The loop multiplies the 10⁷ ternary matrices by add/subtract and, once at the end, finds the element whose matrix equals the product (one comparison per run, against the Cayley-table rollout in the same loop); it never evaluates the trained FP32 readout. 1,666,666× is 10⁷ / 6, the training length. “Zero multiplications” holds for the matrix product only: the random stream is a 64-bit multiply and a modulo per step. Nothing after the first few thousand steps is a different test: a group is closed | Card, explorer, script header, paper (annotated) |
| E707 | “12.4M–30.3M comps/sec” as a speed result | **Reproduces (idle M4, five runs: 29.2–32.7M, 12.4–12.8M, 11.8–11.9M for S₄, A₅, S₅; saved 30.31 / 12.55 / 12.35; one timing each in the script) but is the slow way to compose.** A plain Cayley-table loop with the same random stream does **445M steps/s** (S₄, A₅, S₅ alike), 14× the S₄ crystal and 37× the S₅ one; a signed-permutation lookup would be O(k) per step against the k³ ternary matrix product with branches. The first rerun under load (training running) gave 10–11M for S₅; the idle numbers are the ones quoted. No comparison against an FP32 run was made here | Card, explorer, script header, paper (annotated) |
| E708 | “S₄ 112 B, A₅ 340 B, full S₅ 552 B” | The numbers are the script's: LZMA-9 of the 2-bit-packed table of **all |G| matrices**. For S₄ the LZMA output (112 B) is **larger than the packed table (54 B)**, for A₅ 340 against 375 B, for S₅ 552 against 750 B. They are the size of a lookup table of the group, not of the information in the representation (two generators, 18 / 50 / 50 ternary values, fix it) and they leave out the **FP32 readout head**, which the Python evaluation uses (864 B S₄, 6,000 B A₅, 12,000 B S₅), and the Cayley table the C++ compares with (576 / 3,600 / 14,400 B). “Full 120-element S₅ in 552 B” therefore omits 20 times its own size | Card, explorer, script header, paper (annotated) |
| E709 | Baselines (“Diagonal Complex SSM / GRU < 8.2% at 1K”); “naive STE stalls” | Both baselines are trained once (900 steps, one seed, d = 32 / 64) and evaluated at lengths up to 1,000 only; they are at chance on A₅ and S₅ and the GRU holds 100% / 90.6% / 46.1% at L = 6 / 24 / 128 on S₄. The unregularised FP32 twin is covered by E704. The naive-STE figures are typed numbers (`naive_ste_failure_ref`), not computed by the script, and were not rerun | Script header, paper (annotated) |
| E710 | Hard-coded numbers, selection and scope in the explorer, card and paper | The explorer's table, charts and KPI labels are typed (they match the saved JSON, which is the script's output and was not edited). The paper's section repeats the card. The JSON's `fp32_before_snap` for S₄ (10.94% at 100K) and the explorer's S₄ “unreg FP32 1.56%” are different nets (the quartimax FP32 and the unregularised k = 3). The 100K evaluations use 64 sequences in the script (256 in the rerun) | Card, explorer, script header, paper (annotated) |

**What survives.** A great deal of this is exact and true: the Lagrange argument and the table of which k admit a faithful ternary representation (k = 5 for A₅ and S₅, k = 3 for S₄), the ternary orthogonal = signed permutation fact (enumerated), the snapped crystals being exact faithful representations (full |G|² homomorphism check, textbook traces, 100% factorisation), 100.0% at T = 100,000 and 10,000,000 integer steps with exact match wherever the snap lands (reruns: 100.0% at 100K for all 7 successes in 36 trainings, five exact C++ runs per group), the golden icosahedral FP32 k = 3 net reaching 100% at L = 1,000 on four of six seeds and decaying to 24–41% at 100K, and the quartimax-regularised FP32 net itself being exact at 100K on S₅ in the cases that work.

**Not examined (needs more runs).** The naive hard-STE failure (typed numbers), the snap at more seeds or longer training for the unregularised FP32 twin, a regulariser-only FP32 control without the snap, whether the recipes can be chosen without scoring on the evaluation set, the Diagonal SSM and GRU at more seeds and lengths, the explorer's chart code beyond its numbers, and an FP32 timing against which a speed claim could be made.

### Discovery 38 (Burnside–Barrington “k = 5 birth wall”, “neurally-discovered 19-byte universal NC¹ crystal (0 group labels)”, “512/512 4-bit adder in 1.21 ms”, “Depth-11, 7,002,142 steps/formula at 133.6M ops/s”, “FP32 explodes to 1.50×10⁹”, “629-byte zero-float ⊙-Hybrid, 100.0% @ 100K unseen English sentences at 4.77M sent/s”)

The saved JSON, the script and `barrington_circumpunct_cpu.cpp` were read against each headline number, and the pieces that fit a Mac were rerun (`errata/d38_rerun.py`, outputs `d38_rerun_cell.json`, `d38_rerun_fp.json`, `d38_rerun_cpp.json`, `d38_rerun_hybrid.json`; about 25 minutes on CPU). `cell` enumerates the signed-permutation Barrington cells of B₅ and trains the script's own AND-closure loss for 12 independent seeds at each k = 3…6 (with and without the quartimax term), plus the script's own 16 restart seeds and 16 more; `fp` pushes the learned k = 3 and k = 5 FP32 cells, the same cells orthogonalised, and an exact golden-ratio icosahedral cell through the C++ float32 engine to D = 11; `cpp` runs the int8 engine five times against a signed-permutation-vector loop; `hybrid` counts the structure of the sentence test set, runs a keyword rule on it, and retrains the ⊙-Hybrid (18 trainings at 13 seeds).

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E711 | “Burnside's p^a q^b theorem … B₃ (48 = 2⁴·3) and B₄ (384 = 2⁷·3) are solvable, forbidding universal 1.58-bit Barrington logic until k = 5” | **True and textbook, and Burnside is not needed.** B_k is the hyperoctahedral group Z₂ᵏ ⋊ S_k, solvable exactly when S_k is (k ≤ 4), which is the nineteenth-century fact that A₅ is simple; the orders 48 and 384 are two-prime orders, so Burnside also applies, but it is a sledgehammer. Barrington's construction needs σ in the commutator subgroup of the group the cell generates, so a solvable B_k cannot contain a cell (the paper's three-line proof), and B₅ ⊃ A₅ (permutation matrices) is the first that can. What is not tested here: nothing at k = 3, 4 can be a test, because the theorem forbids it (all 12 seeds fail there, 0 of 12 exact) | Card, explorer, script header, paper (annotated) |
| E712 | “Trained strictly on a single 2-bit AND gate (0 group labels), gradient descent + Quartimax Crystallization spontaneously discovers a 19-byte (75 ternary weights) universal NC¹ crystal” | **The loss is the Barrington construction, the answer is the textbook cell, and it was found in 1 of the script's 16 restarts.** The “AND truth table” the loss uses is the single identity [UσUᵀ, VσVᵀ] = σ (plus σ ≠ I): the group relation is the supervision, so “0 group labels” means no labelled elements. Every solution is a triple of signed permutations, and the cells can be **enumerated without training**: with σ a signed 5-cycle, B₅ has 384 conjugates of σ and 160 ordered pairs (α, β) among them with [α, β] = σ (found in under a second). The saved crystal generates a group of order 960 whose permutation parts are exactly the 60 even permutations (A₅ with sign patterns). **Seeds:** the script runs up to 16 restarts at k = 5 (quartimax 0.12) and keeps the first exact one; run singly, **1 of its 16 restart seeds (and 1 of 32 with 16 more) snaps to an exact cell, 0 of 12 of my independent seeds**, the others stopping at a commutator error of about 0.1 (the quartimax term prevents closure) before the snap. The unregularised FP32 cell closes at every k (12/12 at k = 3, 4, 5, 10/12 at k = 6, error ~2×10⁻⁶), so the “1.58-bit ignites at k = 5” is a one-restart-in-sixteen search for a signed-permutation cell that a table lookup finds directly | Card, explorer, script header, paper (annotated) |
| E713 | “19-byte” universal computer; “universal NC¹” | 75 ternary weights = ⌈75/4⌉ = 19 B is right as the 2-bit packing of three 5×5 matrices that hold 15 non-zero entries. Three signed permutations of B₅ carry log₂3840 ≈ 11.9 bits each (36 bits ≈ 5 B). The “universal” part is Barrington's 1989 theorem for any such cell; the C++ interpreter, the formula (program) and the gate library are outside the 19 B | Card, explorer, script header |
| E714 | “4-bit Full Adder (512/512 exact in 1.21 ms)”; “Depth-11 … 7,002,142 steps/formula … at 133.6M ops/s with 0.000000 error” | **All true, exact by construction, and timing reproduces except the adder.** The reference for the adder is the native `a + b + cin` (512 of 512); the formulas are compiled onto the three signed permutations by the textbook commutator rule, so any exact cell (the enumerated ones too) gives 0 error: integer arithmetic has no error to report. The depth runs are one random seed per depth (4 formulas at D = 11, 8 at D = 10; 7,002,142 is the mean of those 4). Five idle runs give **135.5–137.6M ops/s at D = 10–11** (saved 133.6 / 132.3), but the adder takes **0.49–0.55 ms**, not 1.212 ms (the saved figure is 2.4× slower than any idle run). A signed-permutation-vector loop with the same three generators, on the same cell and random walk (not a formula tree), does **259–266M steps/s**, 1.9× the engine's 136M, so “133.6M ops/s” is not a speed record for the representation | Card, explorer, script header, paper (annotated) |
| E715 | “hardware FP32 explodes to 1.50×10⁹ error”; “exponential O(4^D) blowup”; “FP32 Blows Up to 1.50e9 @ D=11 vs 0.0 Crystal” | **The number reproduces exactly (1,497,920,000 on a rerun; the saved JSON caps it at 9999 and the explorer types 1.49792e9) but it is not a property of FP32.** The learned float32 cell is not exactly orthogonal: its singular values reach 1 + 4.4×10⁻⁷ (k = 3) and 1 + 5.2×10⁻⁷ (k = 5). Seven million products of such a matrix drift in norm as (1 + ε)ⁿ, which is the blow-up. **The same learned cell orthogonalised (polar factor, same float32 engine) ends at 0.65 (k = 3) and 0.35 (k = 5) at D = 11; the exact golden-ratio icosahedral cell rounded to float32 ends at 0.081 (0.024 at D = 10), with all 4/4 formulas decided correctly.** The decision (nearest of σ and I) is correct for the learned FP32 cell too (4/4 at D = 11, 100% at every depth in the saved JSON); only the state error explodes. The “k = 5 pre-snap 4.78×10⁷” typed in the paper and explorer does not reproduce (1.95×10⁶ on the rerun, same spec digits; the JSON has no value, only the 9999 cap). The Python “FP32” curves of module 2 are numpy float64 on float32-valued weights, not FP32 arithmetic; only the C++ rows are float32 hardware | Card, explorer, script header, paper (annotated) |
| E716 | “runs 14.3× faster” / “6.9× faster than FP32” | The card already carries the E8 correction (FP32 k = 3 0.7×, k = 5 1.7×). The **explorer still repeated both** (banner, KPI label “14.3× > FP32”, note “6.9× faster … 14.3× faster”) and is corrected here; the paper's table already says “1.7× (was 14.3)” | Explorer, script header |
| E717 | “629-byte zero-float neuro-symbolic ⊙-Hybrid … 100.0% across 100,000 unseen English sentences” | **100.0% is real for the chosen seed and it is an easy, template task.** The 629 B = ⌈(2,240 router + 125 crystal ternary weights)/4⌉ = 592 B plus 37 int8 biases; it leaves out the FP32 readout head the Python scoring uses (25 × 60 = 6,000 B), the 65-word vocabulary / bag-of-words featuriser and the command-to-slot map, and the C++ run never uses the readout (it compares the final 5×5 matrix with the python-side product, one check per stream). “Unseen” means 4 held-out verb × target pairings per command, **20 test phrases against 40 training phrases, every test word already in the training vocabulary, no new words**, then 1–2 random distractor words from 16; the whole 100K-sentence test stream has **2,720 distinct sentences**, and a no-learning keyword rule on the target words classifies **20/20 test phrases**. Chance for the 60-state final answer is 1.67%. The ≥ 10K points are 8 sequences, ≤ 1K 64 (the script's own sizes). The “12,500× OOD” is 100,000 / 8 | Card, explorer, script header, paper (annotated) |
| E718 | Hybrid success and selection (“locks at 100.0%” for every λ_Q); “FP32 hybrid drifts to 0.0%” | **A seed lottery, with the winner scored on the test streams.** The script trains two seeds (7, 19) per λ_Q and keeps the one with the higher accuracy at 100K on the test sentences. Retrained here: at λ_Q = 0.12 and 0.25, seeds 1–5 snap to an exact set in **1 of 5 each** (seed 2), and at 0.25 seeds {7, 19, 6, 8, 9, 10, 11, 12} give **4 of 8** (19, 6, 9, 10; seed 7 does not), 5 of 13 in all; the failures are not a snapping problem alone: **the pre-snap FP32 net itself falls to 1.6–7.8% at L = 128–1,000 in those seeds**, and the crystal scores 9–41% at L = 8. The crystal is any five signed permutations, i.e. the textbook A₅ permutation matrices in some gauge (the script's `compose` table fixes the commands). The FP32 “drift to 0%” comparison is the λ_Q = 0 net (and its drift is the same non-orthogonality as E715) | Card, explorer, script header, paper (annotated) |
| E719 | Baselines (“Transformer 43.75% → 0.0%, GRU, Diagonal SSM”); speeds; typed numbers | The story baselines are trained once (one seed) and scored at L ≤ 1,000 in the saved JSON (the paper's “at L = 100,000” for them is not measured). 4.77M sent/s is one 21 ms run (not rerun: the trained router export is not saved). The explorer's table, charts and KPI labels, and the paper's Table, are typed (the explorer's 1.49792e9 and 4.78×10⁷ are not in the JSON); the formula baselines (Transformer, GRU at D ≤ 3) are not rerun | Script header, paper (annotated) |

**What survives.** Barrington's construction is correct and the implementation is exact: the saved cell is a genuine Barrington cell (σ of order 5, trace 0, [α, β] = σ over all of B₅'s 3,840 elements, enumerated here), the 4-bit adder is 512/512 against native addition, the depth-2…11 formulas are exact in integer arithmetic at about 135M ops/s (reproduced), and the hybrid does reach 100.0% on its 100,000-sentence stream when its seed lands (4 of 8 at λ_Q = 0.25). The Burnside/solvability argument is correct. The FP32 comparison reproduces as a number (1.4979×10⁹) and shows that a learned float32 cell is not an exact group element, which is the real point.

**Not examined (needs more runs).** The Transformer, GRU and SSM baselines at more seeds and depths, the 4.77M sent/s timing (the router export is not saved), the k = 5 pre-snap FP32 figure 4.78×10⁷ (the typed number is not reproduced), whether a regulariser that acts on orthogonality (Cayley or QR in float64) would let FP32 close the loop at any depth, why the quartimax term fails to close the commutator in 31 of 32 single restarts, and the explorer's chart code beyond its numbers.

### Discovery 39 (Dual-Phase Autoregressive 1.58-Bit BitNet-⊙ LM: “0 labels / 0 routers”, “isolates the 3 S₄ and 4 A₅ tokens, silencing 121/128”, “2.7142 bpt beating 2.64× larger FP32 Llama-3 3.3059 (−0.592)”, “100.0% exact A₅×S₄ (1,440 states) to L = 100,000 (2,272.7× OOD)”, “58 B zero-float bank at 415.9M tok/s, 3/3 EXACT”)

The saved JSON, the script and `crystallographic_lm_cpu.cpp` were read against each headline number, and the pieces that fit a Mac were rerun (`errata/d39_rerun.py`, outputs `d39_rerun_train.json`, `d39_rerun_base.json`, `d39_rerun_cpp.json`; about 25 minutes on CPU). `train` retrains the script's own recipe (λ_Q = 0.30, 2,200 steps) at 12 seeds (the script's 42, 7, 19, 101 and 1–6, 8, 9), snaps each, checks each head against the true Cayley graphs (a state → matrix map must be well defined and injective) and scores 64 / 1,024 / 16,384 / 100,000 tokens; `base` counts parameters, fits n-gram tables to the same corpus, ranks every token by its mutual information with the answer, and retrains the Llama and pure-liquid baselines at several seeds, budgets and evaluation lengths; `cpp` runs the C++ engine seven times (after one cold run) against transition-table and signed-permutation loops repeated 2,000 times.

| # | Claim | What is actually true | Where corrected |
|---|---|---|---|
| E720 | “trained strictly on L=44 … (0 command labels, 0 parser, 0 group labels)”; “Group-Lasso sparsity + 1-line head orthogonality spontaneously isolates all 3 S₄ tokens [36,37,38] in Head 1 and all 4 A₅ tokens [32–35] in Head 2, silencing 121/128 prose tokens … 0 false positives” | **Which tokens mutate is unlabelled; the group is not.** The loss weights the answer positions separately (`ce_a5`, `ce_s4`, weight 2.5, from per-position masks), and the target there is the id of the group element reached (`A5_BASE + state`, `S4_BASE + state`), i.e. the state labels of the 60 and 24 elements in a fixed enumeration; only the generators are unnamed. **The seven tokens are model-free identifiable:** the mutual information between a token's count before the query and the answer is 0.54–0.69 bits for 32–35 (A₅ answers, 18,697 sequences) and 0.61–0.63 bits for 36–38 (S₄, 17,720), against ≤ 0.08 bits for every other token; Group-Lasso picks the same seven because they are the only tokens that carry information about the label. **Seeds:** the saved token sets with no extra token (H1 = {36,37,38}, H2 = {32–35}, exactly) come out in **4 of 12 seeds** (1, 7, 3, 101); the others add tokens (the BOS token 125, token 12, …, up to 32 spurious tokens in seed 19) or split a group across both heads (seeds 4, 8, 42), so “0 false positives, 121/128 silenced” is the saved seed's, not a recipe's | Card, explorer, script header, paper (annotated) |
| E721 | “locks at 100.0% exact A₅×S₄ (1,440 states) out to L = 100,000 tokens (2,272.7× OOD)”; “snaps … onto exact 1.58-bit B₅ crystals” | **True for the saved seed, exact by construction when the snap lands, and the snap lands in 1 of 12 seeds.** `snap_to_bk` is a linear-assignment projection, so every snapped matrix is a signed permutation (12/12 seeds); whether they are a faithful representation of the group is the real event, and it holds (both heads, well defined and injective on 60 and 24 elements) only for seed 101. Seed 101 scores 100.0% at 64, 1,024, 16,384 and 100,000 tokens; **the other 11 seeds score 4.7–68.8% at L = 64 and 0–12.5% at 100K** (seed 9 12.5%, seed 3 6.25%, the rest 0.0%; chance for the joint answer is 1/1,440 = 0.07%). The script trains seeds 42, 7, 19, 101 in that order and stops at the first that scores 100.0% on its shared evaluation stream: **seed 101 is the fourth, and 42, 7 and 19 fail here (0.0% at 100K)**, so the headline is the best of four chosen on the reported stream. The stream is 16 sequences at 16K and 100K (64 at ≤ 1K), so one point is a step of 6.25%. The “2,272.7× OOD” is 100,000 / 44 | Card, explorer, script header, paper (annotated) |
| E722 | “where Llama-3, Liquid BitNet-⊙, and continuous FP32 Hybrid all collapse to 0.0%”; “FP32 Hybrid / Pre-Snap FP32 collapse” | The Llama and liquid baselines are **never run beyond L = 1,024** (the saved JSON, and the paper's table, have no 16K or 100K value for them; their 2048-position table cannot go further), and they are trained 900 steps against the hybrid's 2,200, at chance levels already at L = 64 (joint 0.0% and 1.56%, chance 0.07%). The λ = 0 and pre-snap hybrids are evaluated in **float64** (`ops1 = M1_fp.astype(np.float64)`) on learned, inexact rotations, so their decay to 0.0% at 16K–100K is the learned rotations' error accumulating, not FP32 round-off (the same reading as E704 and E715). The 14,790× assertion-loss ratio (2.5146 → 0.00017 nats) compares a model that cannot track the state at 900 steps with one that can | Script header, paper (annotated) |
| E723 | “2.7142 bpt … beating FP32 Llama-3 3.3059 by −0.592 bpt”; “2.64× smaller than 231K FP32 Llama-3” | **The numbers reproduce and the comparison is mostly the baseline's evaluation.** The “Llama-3” is `nn.TransformerEncoder` (2 layers, GELU, learned absolute positions), not Llama-3. Its 230,976 parameters include a **2048 × 64 position table of 131,072**, of which 44 positions are ever trained; without it the model has **99,904 parameters (1.14× the hybrid's 87,618)**, so the “2.64× smaller” is the table. The prose loss is scored at **L = 64 although training is L = 44**, so positions 44–63 carry untrained embeddings: three retrained seeds give **3.22–3.33 bpt at L = 64** (3.3059 saved) but **2.81, 2.84 and 2.82 at L = 44**, and 2.75 with 2,200 steps (at L = 64 it gets worse, 3.43). A **3-gram count table with no parameters scores 2.76 bpt** (uni-gram 5.21, bi-gram 3.04, 4-gram 2.98), so the corpus is close to its floor for the n-gram class. The hybrid is **2.72 ± 0.03 over the 12 seeds** (2.66–2.76; pre-snap 2.72 ± 0.02), the saved 2.7142 being inside that spread; the snap costs 0.002–0.019 bpt in the saved JSON (λ = 0 net 2.7122, pre-snap 2.6956, snapped 2.7142). Against the **pure liquid net** (saved 2.7686) the gain is real but small: six retrained runs score 2.754–2.788 (900 or 2,200 steps), about 0.05 bpt, two seed standard deviations | Card, explorer, script header, paper (annotated) |
| E724 | “58 bytes (175 ternary weights)”; “All 1,440 simultaneous states fit in 58 bytes”; “zero-float” | 58 B = ⌈175/4⌉ = 44 B of ternary weights for the **7 non-identity 5×5 matrices** + 2 B × 7 = 14 B of token map (the C++ prints it from these two terms). It leaves out the **FP32 readout `state_proj` (2 × 25 × 128 = 6,400 weights, 25,600 B)** the Python scoring uses, the 128 × 64 embeddings (32,768 B), the gauge matrices, the gates and the whole 87,618-parameter network (350,472 B as FP32); the engine uses none of them. A signed permutation of B₅ needs log₂ 3,840 = 11.9 bits, about 10 B for seven. The 1,440 is |A₅| × |S₄|; the C++ visits one trajectory | Card, explorer, script header, paper (annotated) |
| E725 | “100,000 tokens verified … 100% exact match”; “3/3 EXACT”; “LM_JOINT_1440_EXACT=1” | One stream of 100,000 tokens (a single sequence from the script's generator); the three flags are the A₅ head, the S₄ head and their AND, each the equality of the final signed permutation with the Python product of the same matrices (it checks the C++ loop, not a model prediction; the readout is never used). It would pass for any faithful snapped matrices, and for the textbook ones untrained | Card, explorer, script header |
| E726 | “250.4M tok/s dense and 415.9M tok/s sparse”; “zero multiplies” | One run of 0.40 ms and 0.24 ms for 100K tokens, a timing at the edge of what a single pass measures. After one cold run (104 / 217M tok/s), six reruns give **148–282M dense and 252–437M sparse**, rising as the core warms, so 415.9M is inside the sparse range and not a stable value. On the same snapped matrices and stream, repeated 2,000 times: a sparse signed-permutation loop **790–833M tok/s**, two per-head transition tables **390–400M**, the dense signed-permutation loop 288M, one 1,440-state joint table 248–257M. “Sparse” skips the identity tokens, which are 87.7% (H1) and 86.5% (H2) of the stream | Card, explorer, script header, paper (annotated) |
| E727 | Typed numbers and scope | The explorer's charts and table read the JSON; its banner, notes and KPI labels are typed text (2.64×, −0.592, 14,790×, 121/128, 3/3), and the paper's Table carries the saved values. The paper and card say the A₅/S₄ heads are “symmetric” and “homogeneous”; both are 5 × 5 B₅ heads and the groups are assigned by the seed, so Head 1 and Head 2 swap roles between seeds (seed 101: H1 = S₄, H2 = A₅; seeds 42 and 1: H1 = A₅). The pseudo-Python corpus is 12 prose templates plus the 7 mutating tokens and the query/answer tokens, i.e. a synthetic statistical source, not code | Script header, explorer |

**What survives.** The construction is correct and the implementation is exact: seed 101 snaps to a faithful signed-permutation representation of A₅ and S₄ (60 and 24 elements, well defined and injective, enumerated here), scores 100.0% on the 100,000-token stream at L = 64 to 100K, the C++ loop reproduces the final matrices exactly, and the seven mutating tokens are found, in 4 of 12 seeds exactly, with the crystal's prose loss at the λ = 0 net's level (2.72 ± 0.03 against 2.72 ± 0.02 before the snap). The hybrid is about 0.05 bpt better than the pure liquid net it extends and 0.04 under a 3-gram table, and the sparse engine is fast (252–437M tok/s here, a plain signed-permutation loop twice that). The idea of two B₅ heads reading one LM stays untouched.

**Not examined (needs more runs).** More seeds or a recipe that snaps more often (the quartimax ramp, the lasso weight and the 2,200 steps were not varied), a Llama-style baseline with RoPE and RMSNorm trained at the hybrid's budget and scored only on trained positions, SSM/GRU baselines at L = 16K–100K, longer-context behaviour of the prose loss, the true entropy floor of the corpus (a 3-gram table is only an upper bound), whether Head 1/Head 2 role swaps matter, the explorer's chart code beyond its numbers, and a repeated-stream timing of the engine on an unloaded machine with the original (not retrained) matrices.

## Still open

- **Short training budgets:** #24's DeltaNet arm had simply not learned in 480 steps (E598). Other recall comparisons at a few hundred steps may have the same fault (not checked).
- **Minor:** `app.js` has no `hashchange` listener; literal Markdown bold remains in two `.tex` files; `serve.py` also serves `.git`.
- **Verification does not test correctness.** `verify_paper_numbers.py` checks that selected strings appear somewhere in a `.tex` file; edited results still pass. The Centennial seal covers five fields of `data/labs.json` and the bytes of `proofs/*.py`, not labs, research or papers, and the script never compares against an expected value. 55 of the 102 proof scripts contain no assertion.
- **Statements still labelled theorem without proof:** the NoPE statement (Preprint 2; the induction-sandwich one is now a one-layer proposition, E564), nothing in Preprint 3 for Discovery #22, whose factorization is now a withdrawn remark (E590). The fast-weight recovery argument (Preprint 5) is heuristic, and the `O(√N)` regret claim (Preprint 4) is not proved.
- **Baselines:** "Llama-3" means a very small byte-level model (#19’s, #20’s and #21’s have had sliding-window controls, E560, E569 and E581, and #22’s, E588; #23’s could not, no weights being saved, and its optimiser setting was untuned, E594; #25 reused #23's untuned figure, E607; #26's attention arm is unwindowed past T = 512 and its sweep is short, E611-E612; #27's Llama-3 is scored in 128-token chunks, E620; #28's Llama-3 NoPE is one seed that sits 15 points below two others, E628; #29's four arms are trained once with no window control (its eval windows are the same text at every length, E639); #30's Llama-3 is #26's, one seed and unwindowed, with no run beyond 8K, E643; #31's is scored in a sliding 128-token window, one recipe, and trails SO(16) by 3% on two seeds, E654; #32’s likewise (0.6–4.4% depending on the arm and slice) on two seeds, with no online arm of its own, E661; #33’s likewise (2.7% warm, 1.5% static) at two seeds, E670; #34's FP32 Llama-3 is trained once with its own hand-set rate, loses to the ternary SO(16) only beyond 2–4× its trained length, and is compared by bytes with a ternary-packed model, E674–E675; #35's FP32 Llama-3 is #33's (windowed, no online arm) and its own ternary Llama-3 has no online arm either, so the 1.85M “beats it” only with the readout, E688; #36 has no Llama-3 arm, and its INT8 comparison (“erasing 96.0%”, “beating INT8 1.8954”) is against another recipe and codec, E693 and E698; #37’s FP32 baseline stops at its first success and its “FP32 drift” is the same net before its snap, E703–E704; #38’s FP32 baseline is a learned float32 cell whose 4×10⁻⁷ non-orthogonality gives the 1.5×10⁹ (an orthogonalised or exact golden cell stays below 1), E715; #39’s “FP32 Llama-3” is a 2-layer `nn.TransformerEncoder` whose 131,072-parameter position table is untrained beyond L = 44 and is scored at L = 64 (2.75–2.84 bpt at L = 44 against 3.31 at L = 64, 3-gram 2.76), E723; #40 onward have not; #24 has no attention arm); classical compressors were run without the warm-up context the method receives (#27: primed lzma and bzip2 beat the model, E619; #31: primed lzma 2.358 bpc against its 2.2157, E650; #33: primed lzma 2.019 against its 1.8215, E666; #35: the explorer plots cold lzma 2.5317 against a 1.8382 that is 9.0% below primed lzma, E690; #36: primed lzma 2.0194 against 1.7472, 13.5% below, E696), and the projected enwik9 size is larger than `xz -9e`; several classifier comparisons use naive estimators on synthetic noise.
- **Not corrected in place:** figures with titles or labels drawn inside them, `labs/`, `proofs/` and `data/` (proof scripts are now being corrected lab by lab, see the seal note above; the seal covers only identifier fields of `data/labs.json`), older wording in `ROADMAP.md` and `README.md`, and the web app's “Verified” labels. The discovery audit changed the scripts, explorers and app cards of #01–#25 (all 25 cards carry a correction note), but not every saved JSON was edited or every docstring and explorer line re-read. The scripts and explorers of #40–#50 were not changed by it; 10 of their cards carry a correction note from earlier reviews.
- **Reproducibility and publication:** hardcoded local paths, weights and data outside the repository, no requirements file or licence, no human author or AI-assistance statement.
- **Not examined:** long training runs, GPU experiments, most research scripts, LaTeX compilation, and, in these reviews, the physics in the labs (see the lab audit sections above for what the later audit has covered).

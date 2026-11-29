# Lab audit ledger: 8-lab pilot (2026-11-29)

One lab per constellation, drawn at random (Python `random.Random(20261129)`, constellations in manifest order).
Audited against `main` at `e643cf5`; `labs/` is identical in the Documents copy. Nothing in the project was changed.

Verdicts per claim: **Correct**, **Caveat** (true with a qualification the page does not give), **Wrong**.

## Progress: all 100 labs

| Overall | Count | Labs |
|---|---:|---|
| Sound (holds up) | 5 | 3, 17, 28, 42, 97 |
| Caveats | 35 | 1, 2, 9, 10, 11, 12, 13, 15, 16, 19, 20, 23, 31, 35, 39, 40, 45, 46, 49, 52, 55, 57, 59, 61, 65, 70, 72, 73, 74, 77, 79, 80, 82, 91, 95 |
| Materially wrong | 60 | 4, 5, 6, 7, 8, 14, 18, 21, 22, 24, 25, 26, 27, 29, 30, 32, 33, 34, 36, 37, 38, 41, 43, 44, 47, 48, 50, 51, 53, 54, 56, 58, 60, 62, 63, 64, 66, 67, 68, 69, 71, 75, 76, 78, 81, 83, 84, 85, 86, 87, 88, 89, 90, 92, 93, 94, 96, 98, 99, 100 |

*Materially wrong* means at least one headline claim or on-screen number is false; other parts of the lab may
hold. Lab 48 is counted that way here under this definition (the pilot table below called it overstated). The
two sets were graded by different sessions, so the line between Sound and Caveats may not be applied equally.

**Batch 1, Quantum (labs 7-12, 54, 60, 84, 91, 96):** full tables in [quantum/LEDGER.md](quantum/LEDGER.md).
Spot-checked afterwards against the original files: lab 60 washboard slope and the correct mean voltage; lab 91
status condition and key rate; lab 96 static "verified" pill; lab 84 typed error strings; lab 54 octahedron
thresholds; lab 7 shot count. None was contradicted. Other measured values there were not re-run.

New patterns from batch 1: a "verified" label that is static text or stays on when false; a property built into
the model and then reported as discovered; the right formula applied to the wrong object; the script and the page
running different parameters.

**Batch in order, labs 1-6 and 14-17:** full tables and cross-references in [batch-01-17/LEDGER.md](batch-01-17/LEDGER.md).
Spot-checked afterwards: lab 5 packing count (1,723 against a claimed 863) and the generator line that drops
the lower half; lab 6 cheating colouring has 3 bad edges, not 1. Both confirmed.

**Blind re-grade of lab 1:** same overall verdict (Caveats) and the same zero accuracy. The second session
graded one point more strictly and correctly: z -> 1/z has determinant -1, so it is not in PSL(2,Z).

**Batch in order, labs 18-24:** full tables in [batch-18-24/LEDGER.md](batch-18-24/LEDGER.md). Not spot-checked,
to save usage. Lab 22's double-slit fringes are marked unverified there.

**Batch in order, labs 26, 27, 29-33:** full tables in [batch-26-33/LEDGER.md](batch-26-33/LEDGER.md).
Grades for 26, 27 and 33 are marked borderline there. Spot-checked afterwards with separate code: lab 26 script
output (peak at T = 2.36, last δ = 3.808); lab 27 angular momentum decay; lab 29 +3% orbit with and without
softening; lab 30 dipole collapse; lab 32 extinction at generation 33 on 65×65; lab 33 ion escape times. None was
contradicted. Lab 26's λ readout, lab 30's merger and star runs, and lab 31 were not re-run.

New patterns from this batch: a numerical shortcut in the page's integrator produces the effect or destroys the
invariant on display (labs 27, 29, 30); a lattice or trap smaller than the effect needs (labs 32, 33).

**Batch in order, labs 35-42:** full tables in [batch-35-42/LEDGER.md](batch-35-42/LEDGER.md). Grades for 35, 37
and 40 are marked borderline there. Spot-checked afterwards: lab 36 R-pentomino peaks on all three boards
(319, 221, 370) and the cluster function that counts non-spanning clusters; lab 37 script's 1.07 factor against
the app claim; lab 38 missing map in the composition (by reading) and share of gold pixels (about 40%); lab 41
typed-array mapping that turns every target into 0. None was contradicted. Labs 35, 39, 40 and 42 were not re-run.

New pattern from this batch: a drawing fails silently (lab 41, no console error, readouts still correct), so a
sweep that only looks for errors and `NaN` text passes it.

**Batch in order, labs 43-47 and 49-51:** full tables in [batch-43-51/LEDGER.md](batch-43-51/LEDGER.md). Grades for
43, 49 and 51 are marked borderline there. Spot-checked afterwards: lab 43 both lift coefficients (1.583 and 1.424);
lab 44 eigenvalues still falling as the basis grows (n = 20, λ = √2: 93.6, 86.9, 84.4 at 520, 1040, 2080 states);
lab 47 free-energy line and colour override (by reading); lab 50 typed "36" string and hex-cell count (41.6); lab 51
Sinkhorn rows not exact (my random starts gave a smaller worst error, 0.017, than the ledger's 0.027 to 0.05). None
was contradicted. Labs 45, 46 and 49 were not re-run. The lab 46 check read a copy of the original build folder under
`~/.gemini`, outside the project.

New pattern from this batch: `shared/lab-bridge.js` replaces the chart colours, so page text that names a colour can
be wrong (lab 47). Not checked in other labs.

**Batch in order, labs 52, 53, 55-58, 61, 62:** full tables in [batch-52-62/LEDGER.md](batch-52-62/LEDGER.md).
Grades for 57, 58 and 61 are marked borderline there. Spot-checked afterwards: lab 53 colouring uses the reduced
point for all three functions (by reading); lab 56 a = 0.80 button starts inside the prograde photon orbit (1.68
against 1.81); lab 58 script ultrametric gaps and the source of the 4.3× (90th percentile, not the mean); lab 62
halve-rate runs, using the session's own check script. None was contradicted. Labs 52, 55, 57 and 61 were not re-run.

**Batch in order, labs 63-70:** full tables in [batch-63-70/LEDGER.md](batch-63-70/LEDGER.md). Grades for 63, 65,
68 and 70 are marked borderline there. Spot-checked afterwards: lab 69 energy-level counts by separate enumeration
(9824, 3700, 1218, 270, 24, 1); lab 63 typed majority-vote curve; lab 66 phoneme counts in the script and typed Zipf
footer; lab 67 static 0.991 badge and the 94.4% arithmetic; lab 68 preset against the slider range. None was
contradicted. Labs 64, 65 and 70 were not re-run. Historical and linguistic facts marked "from memory" in that ledger
were not looked up; labs 64, 66 and 68 have some Wrong rows that rest on them.

**Batch in order, labs 71-78:** full tables in [batch-71-78/LEDGER.md](batch-71-78/LEDGER.md). Grades for 74 and 77
are marked borderline there. Spot-checked afterwards with separate code: lab 76 cube projection (49 distinct points
for 64 vertices); lab 78 tiles 18° out of parallel on all 10 edges; lab 75 script's own distances (random is the
closest); lab 71 "Σ(3) = 5" string and typed K values. None was contradicted. Labs 72, 73, 74 and 77 were not re-run.
Items marked "memory" there were not checked against sources.

**Batch in order, labs 79-83 and 85-87:** full tables in [batch-79-87/LEDGER.md](batch-79-87/LEDGER.md). Grades for
80 and 82 are marked borderline there. Spot-checked afterwards: lab 81 nodal-domain counts by separate flood fill
(12, 18, 10, 22, and 16 for the default); lab 85 Hawk-Dove mix stable against Retaliators (by hand from the page's
matrix); lab 86 typed logistic curve; lab 87 180 agents under "200" labels. None was contradicted. Labs 79, 80, 82
and 83 were not re-run.

**Batch in order, labs 88-90, 92, 93:** full tables in [batch-88-93/LEDGER.md](batch-88-93/LEDGER.md). Run on a
tight usage budget: page code read from stripped extracts, drawing routines mostly not reviewed. Grades for 92 and 93
are marked borderline there. At merge time only lab 92's e^(π√7) (4071.93 against the page's 4118.9999) was
recomputed. Checked afterwards: lab 88 "below 1" sentence (by reading); lab 89 determinant +1 at k = 5 under a button
reading det = −1; lab 90 field size and the 2^-16 and 2^-86 arithmetic; lab 93 spectrum drawn from typed slopes and
the 26.7% upscale split. None was contradicted. Browser values in that ledger were not re-run.

**Batch in order, labs 94, 95, 98-100:** full tables in [batch-94-100/LEDGER.md](batch-94-100/LEDGER.md). Grades for
95 and 98 are marked borderline there. Spot-checked afterwards: lab 94 checkbox handler and approximate radius formula
(by reading); lab 98 curvature rise at surgery, using the session's own check script; lab 99 typed R² string and
anti-damping term; lab 100 button only increments a counter.
None was contradicted. Lab 95 was not re-run.

**Borderline grades.** Materially wrong, marked borderline: 26, 27, 33, 37, 43, 51, 58, 63, 68, 92, 93, 98. Caveats,
marked borderline: 15, 35, 40, 57, 61, 65, 70, 74, 77, 80, 82, 95 (could be Materially wrong) and 49 (could be Sound).
If every borderline grade moved, Materially wrong would lie between 48 and 72.

**Not spot-checked at all:** batch 18-24.

---

# 8-lab pilot

## Summary

| Lab | Title | Overall |
|----:|-------|---------|
| 97 | Persistent Homology (TDA) | Holds up |
| 28 | Kuramoto & Chimeras | Holds up |
| 1 | Poincaré Mirror & Zeta | Sound, with decoration and caveats |
| 59 | High-D Spheres & JL Lemma | Mathematics sound, small display errors |
| 13 | Quantum Walk & Lévy Flight | Quantum half correct; foraging interpretation misleading |
| 48 | Hopfield & Self-Attention | Formulas correct; capacity claims overstated |
| 25 | GW150914 Chirp & CMB Peaks | **CMB panel wrong**; chirp panel has errors |
| 34 | Rule 110 & Turing Spots | **Reaction-diffusion half mislabelled** |

## Lab 97: Persistent homology

| Claim | Verdict | Evidence |
|---|---|---|
| Live F2 homology of the Rips complex | Correct | Matches independent rank computation in 360 of 360 (cloud, scale) cases |
| Preset Betti numbers (circle 1 loop, figure-8 2, three clusters) | Correct | Run directly |
| 18-gon loop born at 2 sin(π/18), dies at √3 | Correct | 0.3473 to 1.7321; proof script asserts it |
| Bottleneck distance shown, and d_B ≤ 2 d_H | Correct | Equals true bottleneck distance in 450 of 450 perturbations; no violations |
| "Stability verdict: PROVEN" | Caveat | A numerical check of one case, not a proof |

## Lab 28: Kuramoto and chimeras

| Claim | Verdict | Evidence |
|---|---|---|
| K_c = 2 and R = √(1 − 2/K) (Lorentzian, γ = 1) | Correct | Standard result; proof script's simulation follows it |
| Coherent and incoherent regions coexist | Correct | 6 seeds at t = 2000: local order min about 0.10, max 1.00 |
| Footer numbers and reference dots | Caveat | Stored from a Python run with 300 oscillators; the live swarm has 100 |
| "Phase-Locked" label | Caveat | Shown for any K > 2 whatever the live R is |

Not checked: the attribution of the phase-lag value 1.457 to the Abrams-Strogatz kernel.

## Lab 1: Poincaré mirror and zeta zeros

| Claim | Verdict | Evidence |
|---|---|---|
| 30 stored zeta zeros | Correct | Largest error 4.8e-7 against mpmath |
| Sum of cos(γ ln x) peaks at primes and prime powers | Correct for 5 or more zeros | At 30 zeros every tall peak is near a prime power |
| "γ1..γN interfering, peaks lock onto primes" | Caveat | Also shown at N = 1, where 4 of 6 tall peaks are near no prime power. Dots are drawn at primes whether or not a peak is there |
| w = 1/z is an isometry of disk and exterior metrics | Correct | Standard; proof script confirms |
| "Blow-up", "PSL(2,ℤ) mirror", "modular geodesics" | Caveat | Decoration: nothing computes a blow-up or the modular group |
| Proof script: zeros accurate to better than 1e-5 | Wrong | Sampled errors up to 9.3e-4 (the count of 900 is right) |

## Lab 59: High-dimensional geometry

| Claim | Verdict | Evidence |
|---|---|---|
| Ball volume peaks at d = 5; central radius (√d − 1)/2, equal to 1/φ at 5, touching the box at 9; 1% shell 1 − 0.99^d | Correct | Recomputed |
| Random cosines about 1/√d; JL distortion about 1/√(2k) | Correct | Recomputed |
| "V_d < 1e-180" for d > 250 | Wrong | At d = 255, 271 and 289 (all reachable by slider) V_d is between about 1e-151 and 1e-179 |
| "95% within 90° ± x" | Wrong at small d | d = 2: shows ±90, exact ±85.5; d = 3: ±90, exact ±71.8; fine from about 10 |
| App card: JL std 0.06248 vs theory 0.06250 | Caveat | One lucky draw; 40 draws range 0.0587 to 0.0664 |
| Sphere-in-box picture | Caveat | A schematic, not a true cross-section |

## Lab 13: Quantum walk and Lévy flight

| Claim | Verdict | Evidence |
|---|---|---|
| Hadamard walk σ/T → 0.5412, horns near ±T/√2 | Correct | Page gives 0.5413 |
| Full decoherence gives the classical spread | Correct | σ = 7.97 against 8 |
| "5.41× classical speedup" (app card) | Caveat | A spread ratio at T = 100; it grows like √T |
| "Power-law jumps beat local diffusion" | Caveat, misleading | True (5.1 vs 1.9 targets), but a straight line with no jumps finds 7.3. The gain is from going straight. [Levernier et al.](https://arxiv.org/abs/2002.00278) give straight-line motion as optimal when targets are found once |

## Lab 48: Hopfield and attention

| Claim | Verdict | Evidence |
|---|---|---|
| Classical capacity α_c ≈ 0.138 | Correct as an infinite-size result | Standard |
| Modern Hopfield update is attention (no learned projections) | Correct | Formula in page and script |
| Six keys: symmetry breaks at β = 2 | Correct | Origin only at 1.9; six attractors at 2.5, 4.2, 6 |
| "Below capacity" indicator | Wrong as shown | Recall of the picture from 30% noise: 62% at P = 5, 29% at P = 8, 8% at P = 13, all labelled below capacity. Random patterns do better (92%, 72%, 30%) but still fail often; the three pictures are correlated |
| "72.5× capacity" (app card) | Wrong as a comparison | It is the load tested (10) divided by 0.138. Attention also stores every pattern: 400,000 numbers against 19,900 weights |

## Lab 25: Gravitational waves and the CMB

| Claim | Verdict | Evidence |
|---|---|---|
| Chirp mass 28.1; 0.19 s from 35 Hz; f ∝ τ^(-3/8) | Correct for source-frame masses | A detector sees redshifted masses, giving about 0.165 s |
| CMB spectrum at the "Planck" setting | **Wrong** | The curve is a hand-tuned formula. Its peaks are (227, 6160), (521, 1280), (817, 4235). [Planck](https://arxiv.org/abs/1807.06205) has about (221, 5730), (538, 2590), (810, 2500). The third value is from memory. Second peak half as high as it should be, third 1.7 times too high |
| "Ringdown (~250 Hz)" | Wrong as drawn | The readout jumps from 104 to 250 Hz while the drawn wave never speeds up |
| Strain on the ring of test masses; script's "exact" area 1 − h² | Wrong by a factor of 2 | The displacement is h/2, so the area is 1 − h²/4 |
| Script's "exact" odd/even peak ratios | Wrong | Uses an unexplained factor of 1.45 |
| Audio chirp | Caveat | Frequency follows τ^(-1/2), not τ^(-3/8) |

## Lab 34: Cellular automata and Gray-Scott patterns

| Claim | Verdict | Evidence |
|---|---|---|
| Rule 90 dimension log2 3 | Correct | Standard |
| "Turing 1952", "diffusion-driven Turing instability" | **Wrong** | None of the three presets can have a Turing instability. For "mitosis" and "spots" the only uniform state is stable; "coral" has others, but unstable even without diffusion. From 1% noise the pattern chemical decays to zero; patterns need the large seed |
| Proof script supports the instability | Wrong | Its own output puts the fastest growth at wavenumber 0, which is no Turing instability, and it still exits 0 |
| Proof script's Rule 90 statistics | Wrong | All zeros: Rule 90 dies out on a ring of 256 cells |
| "Turing 1936: Binary Universe" over cellular automata | Wrong | Turing's 1936 paper is about Turing machines |
| Entropy and compression readouts | Caveat | Typed in, not computed from the grid shown. Rule 110 label says compression 0.37; the grid on screen gives 0.76 |

## Page behaviour

All buttons and slider extremes on the eight pages were exercised with no script errors and no `NaN` or
`undefined` text. Audio output was disabled for this.

## Patterns worth watching in the other 92

1. Readouts and benchmark figures typed into the page instead of computed.
2. Hand-tuned curves presented as physics.
3. A well-known name attached to something the simulation does not do.
4. Proof scripts without assertions: both labs with wrong physics have none, so contradictions pass.

## Re-running the checks

From `lab-audit/checks`, in this order (needs Node, NumPy, SciPy, mpmath, NetworkX). They write only to `checks/out/`.

```bash
node t_js.js
```

```bash
python3 t1.py
```

```bash
python3 t2.py
```

```bash
node t3.js
```

```bash
python3 t3.py
```

Not in these scripts: the browser exercise, the volume-bound arithmetic, and the lab 1 proof-script zero accuracy.

## Limits

One reviewer, one pass. Eight random labs cannot give a precise error rate for 100. Physics judgements on
labs 25 and 34 rest on standard formulas that I computed here; they are worth a specialist's look.

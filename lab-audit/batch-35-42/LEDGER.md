# Audit ledger: labs 35-42 (audit only, no project file changed)

Verdicts: Correct / Caveat (true only with a qualification the page does not give) / Wrong / Unverified.
Overall: Sound / Caveats / Materially wrong. Audited on a scratch copy of `~/Desktop/neonantigrav`.

## Summary

| Lab | Page | Overall | Headline |
|---|---|---|---|
| 35 | mandelbrot_julia | Caveats (borderline) | "Exact Unit Circle ○" is drawn as an ellipse 1.43× wider than tall at 1024 px; numbers and theory hold |
| 36 | conway_percolation | **Materially wrong** | "370 peak (gen 636)" is a wrap-around artifact (true: 319 at gen 821); the page's own board peaks at 221; the Gosper gun wrecks itself |
| 37 | arctic_ginibre | **Materially wrong** (borderline) | App claim "100% frozen outside n/√2" is false (98%); the 100% was measured outside 1.07·n/√2 |
| 38 | sle_gff | **Materially wrong** | "Gold line = h=0 (SLE₄ contour)" paints 40% of all pixels; the SLE curve is built with a map missing |
| 39 | pythagoras_fourier | Caveats | Music numbers right; "Parseval err 5.6e-17" is typed and not computed from the epicycles shown |
| 40 | optima_phyllo_cycloid | Caveats (borderline) | Race and golden-angle numbers right; √2 and π angles are labelled "Rational spoke capture" |
| 41 | ot_voronoi | **Materially wrong** | The optimal-transport panel draws no transport at all (every target is NaN); "0 crossings" is typed and false for ••→○ |
| 42 | shannon_hamming | Sound | Code, capacity wall and error rates all reproduce |

Totals: Sound 1, Caveats 3, Materially wrong 4.

Borderline grades and what would change them:
- 35: Materially wrong if a stretched drawing under the words "Exact Unit Circle" counts as a headline claim.
- 37: Caveats if the app-card text (`data/labs.json`) is not counted, or said "outside 1.07·n/√2" or "≈99%". Nothing
  on the page itself is false at the headline level.
- 40: Materially wrong if the "Rational spoke capture" label counts as a headline claim.

## How to run the checks

From `lab-audit/batch-35-42/checks/`. Python needs numpy and scipy. Set `P` to the project (the checks only read it):

```bash
P=~/Desktop/neonantigrav/labs
python3 lab35_mandel.py; python3 lab35_render.py
python3 lab36_life.py; python3 lab36_perc.py
node lab37_page.js $P/arctic_ginibre_viz.html && python3 lab37_eig.py && rm lab37_eigs.json
node lab38_sle.js $P/sle_gff_viz.html; python3 lab38_independent.py; python3 lab38_gff.py
node lab39_fourier.js $P/pythagoras_fourier_viz.html
python3 lab40_checks.py
node lab41_blank_panel.js $P/ot_voronoi_viz.html; python3 lab41_crossings.py
mkdir -p /tmp/ot && node lab41_page.js $P/ot_voronoi_viz.html /tmp/ot && python3 lab41_scipy.py /tmp/ot
node lab42_checks.js $P/shannon_hamming_viz.html
```

`lab41_browser.js` is pasted into the browser console on the lab 41 page.

## Lab 35: mandelbrot_julia_viz.html / mandelbrot_pi_lab.py. Caveats (borderline)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Preset c values (golden Siegel, rabbit, dendrite c=i) and their tags | Correct | c = λ/2 − λ²/4 with λ=e^{2πi/φ} gives −0.390541−0.586788i; rabbit c has critical period 3; c=i is preperiodic |
| 2 | Golden Siegel overlay: orbit circles the fixed point | Correct | Page start point stays at \|z−z*\| in 0.124-0.146 over 20,000 steps |
| 3 | "c=0 (Unit ○)" / "Exact Unit Circle ○" | **Wrong** (picture) | The 3.7×2.96 window is stretched to fill the canvas. At 1024 px viewport (canvas 494×275) the filled disc measures 261×182 device px, ratio 1.43. Same stretch on every Julia and Mandelbrot picture; ratio is 1 only at canvas width 344 px |
| 4 | Footer: c=¼+10⁻¹⁰, N=314,157, √ε·N=3.14157 | Correct | Own iteration gives exactly N=314157 |
| 5 | "π Cusp (¼+ε)" preset | Caveat | Preset is ε=0.004: N=48, √ε·N=3.04. The footer figure is for a different ε |
| 6 | "Inside 𝓜 / Outside 𝓜", "Connected / Cantor Dust" while dragging | Caveat | Test is 160 iterations: c=0.2501 (escapes at 312) reads "Inside". 95 of 40,000 random window points are misreported this way |
| 7 | "Cantor Dust" preset: "Totally Disconnected" | Caveat (picture) | The set is totally disconnected, but with a 72-iteration cap 1,790 of 28,880 raster pixels are painted as filled interior (critical orbit escapes only at 75) |
| 8 | "Inside 𝓜: Connected · Outside 𝓜: Cantor Dust" | Correct | Fatou-Julia dichotomy (from memory) |
| 9 | labs.json: "Dave Boll's π = 314,157" | Caveat | 314,157 is N, not π |
| 10 | Script | Correct | Its rows reproduce. No assertions |

Checks: `lab35_mandel.py`, `lab35_render.py`; the ellipse measurement was made in the browser.

## Lab 36: conway_percolation_viz.html / conway_percolation_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Footer "R-Pentomino: 5 bits → 370 peak (gen 636)"; labs.json "5→370" | **Wrong** | Unbounded plane: peak **319 at gen 821**, 116 cells from gen 1103. 370 at 636 is what the script's 180×180 **wrap-around** grid gives, where debris re-enters and collides |
| 2 | Same footer, against what the page shows | **Wrong** | The page's board is a 64×52 torus: peak **221 at gen 148**, settles at 60. Confirmed by calling the page's `stepGol` in the browser |
| 3 | "Gosper Gun" | **Wrong** (after about 9 s) | On the wrap-around board the gliders come back and hit the gun: differs from the true gun from gen 172, gun no longer period-30 by gen 210 (page runs about 20 gens/s at 60 fps). Population then wanders (130, 216, 145, 233) instead of growing by 5 per 30 |
| 4 | "Pulsar ⊙" period 3 | Correct | 48 cells, returns after 3 steps |
| 5 | "B3/S23" rule | Correct | Page rule read and re-run |
| 6 | "Universal 2D Turing Machine" | Caveat | Life on the unbounded plane is Turing-universal (from memory). This 64×52 board is a finite-state machine, and nothing here shows universality |
| 7 | "p_c = 0.5927" | Correct | Square-lattice site threshold 0.592746 (from memory); L=60 spanning probability 0.51 at 0.593 |
| 8 | "⚡ SPANNING (n sites)" | Correct | Two-pass search keeps exactly the clusters touching top and bottom; computed live |
| 9 | "p_c" button | Caveat | Computes at p=0.593 and prints 0.593 while the slider thumb snaps to 0.595 |
| 10 | Footer "D_f = 1.892 vs exact 91/48 = 1.896"; labs.json "D_f = 1.892" | **Wrong** | Typed. The script's "spanning cluster" mass counts **every site connected to the top row**, including clusters that never span. With the actual spanning cluster and 2,000 samples per size D_f = 1.858 (script's quantity: 1.877). With the script's 25 samples the fit scatters by sd 0.02-0.03, so 1.892 is a favourable draw |
| 11 | "exact 91/48" | Caveat | Proven for the triangular lattice only; assumed universal for this square lattice (from memory) |
| 12 | Script | Caveat | No assertions; board size and wrap decide its Life numbers |

Checks: `lab36_life.py`, `lab36_perc.py`.

## Lab 37: arctic_ginibre_viz.html / arctic_ginibre_lab.py. Materially wrong (borderline)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | "Exact Propp shuffling" | Correct | Page code: 200 runs at n=36 all exact tilings; n=2 and n=3 uniform over all 8 and 64 tilings (χ²/df 0.46, 1.05) |
| 2 | "Frozen corners vs liquid center", circle of radius n/√2 | Correct | Frozen fraction outside the circle 0.982 (n=36); the circle is the n→∞ limit |
| 3 | labs.json "100% frozen outside n/√2" (n=40) | **Wrong** | Outside the circle: 98.3% of dominoes frozen, and all of them in only 14% of runs. The script's 1.0 is measured outside **1.07**·n/√2 (own: 99.91%, all frozen in 94% of runs) |
| 4 | labs.json "n = 40" | Caveat | The page runs n=36 |
| 5 | "n=36 · 10^200 tilings" | Correct | 2^{n(n+1)/2}=2^666; computed live |
| 6 | Circular law r=1; ellipse semi-axes 1±τ; semicircle at τ=±1 | Correct | Normalisation checked by hand. Page eigensolver agrees with numpy to 2.5e-11 over 70 matrices, all τ and both distributions |
| 7 | "±1 Coin Flips (Tao–Vu)"; labs.json "Circular Law (±1 coins)" | Caveat | The matrix whose eigenvalues are shown is not a ±1 matrix: it is (H+iK)/√2 built from two coin Hermitian matrices, so at τ=0 each real part is −1, 0, +1 (50% zeros). Universality still applies, but not to the stated ensemble |
| 8 | "exact Wigner semicircle density curve" (code comment; drawn at τ=±1) | Caveat | Outline has the right shape at an arbitrary height, with no density axis or histogram of the eigenvalues |
| 9 | Script's elliptic-law numbers (N=400) | Correct | Rerun: inside fraction 1.0, mean r² 0.50, semicircle 0.249. No assertions |

Checks: `lab37_page.js` then `lab37_eig.py`.

## Lab 38: sle_gff_viz.html / sle_gff_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | "Exact Loewner slit map" (single step) | Correct | h(f(z)) = e^{−dt}h(z) to 3e-17 |
| 2 | The drawn SLE_κ curve | **Wrong** | Vertex m should be f₀∘…∘f_m(e^{iθ_m}); the page omits f_m, so it maps a boundary point of the disc instead of the tip. Also, for boundary points the two roots have equal modulus and rounding picks the mirror one about 60% of the time. Result: long straight jumps and vertices back on the outer circle (visible in the browser at κ=3, where the curve cannot touch the rim). Longest/median segment 107 against 32 for correct composition; median vertex error 0.007, 95th percentile 0.07-0.09 |
| 3 | Gold final tip | **Wrong** | The last vertex is the image of the point 1, not of the driving point: mean distance 0.19 from the true tip at κ=3, and on the rim in 11% of paths |
| 4 | D_H = 1+κ/8 | Correct | Beffara (from memory); typed formula, not measured |
| 5 | Class names at κ=2, 3, 4, 6 | Correct | From memory (LERW, spin Ising, GFF level line, percolation) |
| 6 | Class names between them | **Wrong** | κ=1.8 and 2.2 "Loop-Erased RW", 2.8 and 3.2 "Ising", 3.8 and 4.2 "GFF Zero Contour", 5.8 and 6.2 "Percolation" (match window ±0.25/0.35) |
| 7 | "Exact (−Δ)⁻¹/² vacuum", C(r) ~ −(1/2π) ln r | Correct | Lattice covariance slope −0.15889 for r=2..16 (−1/2π = −0.15915) |
| 8 | "Slope −1/(2π)" readout; labs.json "R² = 0.99975" | Caveat | Readout is typed. Script reproduces R²=0.99975 with measured slope −0.1561; the periodic 128 grid makes the window matter (slope −0.112 for r=16..64) |
| 9 | "Gold line = h=0 (SLE₄ contour)", "Zero SLE₄" | **Wrong** | Gold marks every sign change: **40%** of all pixels, a speckle, not a line. SLE₄ is the level line under ±λ boundary values (Schramm-Sheffield, from memory); this is a periodic field with no boundary |
| 10 | "γ" in "Liouville Quantum Gravity e^{γh}" | Caveat | With this field's −(1/2π) ln r covariance, the slider's γ=1.6 is γ=0.64 in the usual convention (covariance −ln r), and the maximum 2.6 is 1.04 (convention from memory) |
| 11 | "Random 2D spacetime metric" | Caveat | The picture is the measure e^{γh} per pixel, unnormalised by any regularisation; no metric is computed |
| 12 | "Top 5% = X% mass" | Correct | Computed live (γ=0: 5%; 1.6: 40%; 2.6: 71%) |
| 13 | Script "exact_tip_radius_check: true" | **Wrong** | The expression is `... < 0.25 if kappa == 0 else True`: cannot fail for any κ>0 |
| 14 | Script docstring: ODE check "< 1e-14"; dimension "vs Beffara" | **Wrong** | Its own output: 1.1e-7; box dimensions 1.16 at κ=3 (1.375) and 1.31 at κ=6 (1.75). No assertions |

Checks: `lab38_sle.js` (page's functions), `lab38_independent.py` (own map), `lab38_gff.py`.

## Lab 39: pythagoras_fourier_viz.html / pythagoras_fourier_lab.py. Caveats

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | "+23.46¢ gap (never closes)"; k=53 +3.62¢ and other readouts | Correct | Recomputed for k=5, 12, 41, 53; live |
| 2 | "Best scales: 5, 12, 41, 53" | Correct | Denominators of the convergents of log₂3 (1, 2 and 306 omitted). The spiral highlights 5, 12, 53 but not 41 |
| 3 | "log₂3 = 1.584963 (= Sierpiński dim!)", "53 (Jing Fang)" | Correct | Sierpiński gasket; attribution from memory |
| 4 | "Hear Comma" | Correct | Frequencies 261.63 and 265.20 Hz (read with a stubbed audio context; not listened to) |
| 5 | Footer "Parseval err: 5.6×10⁻¹⁷"; labs.json same | Caveat | Typed from the script's 256-point run. The full 160-point DFT also gives 5.6e-17, but the page keeps only \|k\|≤36: for its default ★ those 73 coefficients miss 2.9e-5 of the energy |
| 6 | "M circles · X% energy" | Caveat | Percent of the energy in \|k\|≤36, not of the curve; differs by at most 0.01 point. "100.00%" at M=24 for ★ is 99.99% |
| 7 | "Σ c_k e^{ikt}" epicycles | Correct | DFT and chain sum read; largest-first ordering |
| 8 | "Any curve = nested Euler circles" | Caveat | Closed, reasonably regular curves, in the limit of infinitely many terms |
| 9 | Script | Correct | Rerun reproduces; no assertions |

Check: `lab39_fourier.js`.

## Lab 40: optima_phyllo_cycloid_viz.html / optima_phyllo_cycloid_lab.py. Caveats (borderline)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Golden angle 137.508°, spirals [21, 34, 55] | Correct | Script neighbour differences 21/34/55; golden gives the largest d_min on the slider range |
| 2 | "dₘᵢₙ · CV" readout | Correct | Live; the page's ±60-index neighbour window matches brute force at every case tried |
| 3 | "Rational spoke capture" | **Wrong** | Shown for every non-golden angle, including the √2 and π buttons, which are irrational. √2 gives an even spiral packing (d_min 1.49, CV 0.033, against golden 1.67, 0.009), not spokes |
| 4 | "Nudge α by 0.2° to shatter Fibonacci spirals (21, 34)" | Caveat | d_min falls 1.67→1.13; at −0.2° the 21-spirals survive (script's own differences are 21, 42) |
| 5 | Cycloid 0.9356 s, line 1.2578 s, "beats line by 25.6%" | Correct | Own θ₁=3.871303; 25.62% less time |
| 6 | Legend "Arc 1.02s Par 1.05s" | Correct | Quadrature 1.0222, 1.0461 (typed on the page) |
| 7 | Arc and parabola beads | Caveat | Their time tables use a midpoint rule through the starting singularity: they arrive at 1.0085 and 1.0307 s, not the printed times |
| 8 | Tautochrone, "T = π√(R/g) = 1.003s", four beads together | Correct | 1.00303 s. The beads follow the closed-form cosine, so the "EXACT SIMULTANEOUS HIT!" is built in, not simulated |
| 9 | Script | Correct | Rerun; RK4 arrivals agree. No assertions |

Check: `lab40_checks.py`.

## Lab 41: ot_voronoi_viz.html / ot_voronoi_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Right panel shows "Brenier W₂ geodesic (monotone)" for ○→⊙, □→○, ••→○ | **Wrong** | **Nothing is transported on screen.** `hungarian()` returns an `Int32Array`; `assign.map(j => B[j])` builds another `Int32Array`, turning every target point into 0, so `target[i][0]` is undefined and 168 of 252 arc calls per frame are NaN. No rays, particles or targets are drawn, only the faint source dots. In the browser: 0 bright pixels in the optimal mode, about 1,700 in "Rand" (whose permutation is a plain array). No console error |
| 2 | "0 crossings" | **Wrong** | Typed string. Squared-distance transport does not forbid crossing segments: the correct ••→○ assignment has **52** crossing pairs (0 for the other two). No two particles collide at equal times |
| 3 | "Exact Hungarian" | Correct | Page assignment cost equals scipy's optimum for all three presets (the bug is after the solve) |
| 4 | "0 monotonicity violations" | Caveat | True for the computed assignment (0 of 3,486 pairs) but typed, not checked on the page, and the drawing it refers to is absent |
| 5 | labs.json "0/7140 Brenier violations" | Caveat | The script's N=120; the page has N=84 |
| 6 | "W₂=…" and "Rand N× action" | Correct | Computed from the assignment indices, which are fine |
| 7 | "E/Eₕₑₓ" and "Hex %" | Correct | Live; second-moment formula and hexagonal constant 5/(18√3) checked |
| 8 | "Random noise crystallizes into 6-sided honeycomb" | Caveat | Over 40 scatters, interior six-sided share has median 70% (45-85%); E/E_hex 1.027-1.041. Relaxation stops at the 140-step cap |
| 9 | labs.json "Lloyd W₂ hits 2.86% of Fejes Tóth hex floor" | Caveat | Means 2.86% **above** the floor, from the script's N=72, 40-step run (page: N=54) |
| 10 | "Dual" (Delaunay) | Correct | Edges come from the clipped cells' shared bisectors (code read; not checked numerically) |
| 11 | Script | Caveat | Rerun reproduces. No assertions. Docstring's "0 spacetime collisions" is never computed |

Checks: `lab41_blank_panel.js` (the bug, one command), `lab41_browser.js`, `lab41_page.js`, `lab41_scipy.py`, `lab41_crossings.py`.

## Lab 42: shannon_hamming_viz.html / shannon_hamming_lab.py. Sound

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Hamming(7,4), perfect packing, "16×8 = 128 = 2⁷" | Correct | Page's encoder: 128 distinct vertices, d_min 3, 128/128 single-error recovery |
| 2 | Venn regions and "Broken circles pinpoint error" | Correct | Each node lies in exactly the circles of its position (A, B, AB, C, AC, BC, ABC) |
| 3 | "N flips (>d_min/2!)" after 2 errors and Fix | Correct | Decoder miscorrects to another codeword; message data never survives a double error (0/336) |
| 4 | C(p)=1−H₂(p), curve and "C=… b/use" | Correct | Live |
| 5 | "Rate 4/7 hits Shannon wall at p=0.088"; labs.json 0.08765 | Correct | Own bisection 0.087648. It bounds the best rate-4/7 codes, not this one, which fails at every p>0 |
| 6 | "Live 32-block race" | Caveat | Counts random flips (block good if 0 of 4, or ≤1 of 7) without encoding or decoding anything; the two rows see independent noise. The rule itself is right |
| 7 | labs.json "19.4× error drop" | Caveat | At p=0.01 only; at the page's default p=0.05 it is 4.2×, at p=0.1 2.3× |
| 8 | Script | Correct | Rerun reproduces, Monte Carlo agrees with the formula. No assertions |

Check: `lab42_checks.js`.

## Browser pass

All eight pages served from the scratch copy on port 8874 (server stopped afterwards), at one viewport, 1024 px
wide, dark theme. Every button was clicked and every slider set to both ends. Audio was stubbed before pressing
"Hear Comma". No script errors were caught during the interactions, and no `NaN`, `undefined` or `Infinity` appeared
in page text or canvas labels. Lab 41's NaN values are in drawing coordinates, which produce no error or text.

## Limits / not checked

- Citations marked "from memory" were not looked up. No web access was used.
- The error listener was attached after each page loaded; load-time console errors were not separately captured for
  every page.
- Not exercised: dragging the Mandelbrot crosshair and painting Life cells with a real pointer, light theme, narrow
  (mobile) widths, the pages inside the app shell (so canvas widths there, which set lab 35's stretch, are unmeasured).
- Lab 36: the Gosper gun and R-pentomino were run on the page's rule and board size, not timed on screen.
- Lab 37: uniformity of the shuffle was tested at n=2 and 3 only; larger n only for exact tiling.
- Lab 38: the SLE comparison measures the difference from the standard piecewise-constant tip composition; the fractal
  dimension of either curve was not measured. Correct SLE statistics were not tested.
- Lab 39: the audio was not heard.
- Lab 41: the Delaunay overlay was not checked numerically.
- Not read, as instructed: `ERRATA.md`, `errata/`, review files, other worktrees and sessions.

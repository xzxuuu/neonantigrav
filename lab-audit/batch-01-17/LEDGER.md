# Audit ledger: labs 1–6 and 14–17 (accuracy of theory and numbers)

Audit only. No project file was changed. Date: 2026-11-29.

Independence: I did not read `ERRATA.md`, `errata/`, other worktrees, other sessions' transcripts, or the files in the shared notes folder (they appear to be earlier audit results).

Scripts in `checks/` use paths relative to the repository root. "Memory" marks a citation I did not re-open in a primary source.

Verdicts: **Correct**, **Caveat** (true only with a qualification the page does not give), **Wrong**, **Unverified**.

## Summary

**Overall: 2 Sound, 4 Caveats, 4 Materially wrong.** Claim rows: 35 Correct, 30 Caveat, 20 Wrong, 0 Unverified.

| Lab | Title | Overall | Correct | Caveat | Wrong | Main point |
|---|---|---|---|---|---|---|
| 1 | Poincaré Mirror & Zeta | Caveats | 3 | 3 | 1 | Footer "PSL(2,ℤ) mirror": 1/z has determinant −1. |
| 2 | Riemann GUE & H² Tree | Caveats | 3 | 4 | 1 | One plotted point altered (1.85 vs 2.3725); "35×" is not like for like. |
| 3 | E₈ Mandala & Moonshine | Sound | 6 | 1 | 1 | Holds up. Only a script field mislabelled "phi". |
| 4 | Gaussian Moat & Penrose Sky | Materially wrong | 5 | 3 | 2 | Ulam caption claims a diagonal from the centre; there is none. |
| 5 | Apollonian ℤ[i] & Ford | Materially wrong | 4 | 1 | 4 | Half of two of the three gaskets is missing; "863" should be 1,723. |
| 6 | Elliptic Curves & ZK Proofs | Materially wrong | 1 | 4 | 3 | "1 bad edge" cheater has 3; soundness % wrong for user-picked edges. |
| 14 | Penrose & Hofstadter | Materially wrong | 2 | 4 | 6 | Bragg view is typed, not computed; D_B 0.55 should be about 0.50. |
| 15 | Hopf Fibration & Berry | Caveats | 4 | 3 | 1 | "Lk = +1" but the drawn fibres have Lk = −1. |
| 16 | Noether–Higgs Vortices | Caveats | 3 | 5 | 1 | "false vacuum" is a maximum; n=±2 profile is badly off. |
| 17 | Gauss–Bonnet & Minkowski | Sound | 4 | 2 | 0 | Holds up. "720° flip" wording only. |

---

## Lab 1 · Poincaré Mirror & Zeta (`labs/circumpunct_mirror.html`)

Overall: **Caveats**

Script note: `proofs/circumpunct_lab.py` (shared with lab 2) has no assertions and never computes the explicit-formula sum shown on this page. Its only lab-1 content is one inversion identity at one point.
Check: `node lab-audit/batch-01-17/checks/lab01.js`

| # | Claim | Class | Verdict | Evidence |
|---|---|---|---|---|
| 1.1 | `w = 1/z` is a hyperbolic isometry between disk and exterior disk | theorem | Correct | With metric 4\|dw\|²/(\|w\|²−1)² outside, \|dw\|=\|dz\|/\|z\|² and \|w\|²−1=(1−\|z\|²)/\|z\|², so the line elements are equal. The exterior metric is the pull-back, so this is true by construction. |
| 1.2 | Readout `z ⇄ 1/z`, \|z\| | numerical | Correct (one edge case) | Page values match 1/z at the drag points tried. At the exact centre pixel the clamp scales (0,0) and the readout shows `z = 0.00+0.00i ⇄ 1/z = 0.00+0.00i (\|z\|=0.20)`. |
| 1.3 | "30-zero Riemann Explicit Formula prime crystallizer": −Σcos(γₙ ln x) | simplification | Caveat | The 30 typed zeros match `mpmath.zetazero` to 4.8e-7. The sum is the oscillating part of ψ′(x) without the x^(−1/2) weight and main term; it peaks at prime **powers**, not only primes. At N=30 the 13 tallest peaks all lie within 0.25 of a prime power ≤23. The default is N=24, not 30. |
| 1.4 | Canvas label "γ₁..γ_N interfering → peaks lock onto primes" | numerical | Caveat | Text is fixed for every N. At N=1 only 2 of the 13 tallest peaks are near a prime power and the nearest peak to 23 is 5.0 away. It is true only for roughly N ≥ 15. |
| 1.5 | Footer "PSL(2,ℤ) mirror + spectral duality" | analogy presented as fact | **Wrong** | z→1/z has matrix [[0,1],[1,0]] with determinant −1: it is in PGL(2,ℤ), not PSL(2,ℤ). (The PSL(2,ℤ) element is z→−1/z.) Nothing computes a modular action, and no duality links the two panels. |
| 1.6 | "Blow-up 0→⊙" slider | analogy | Caveat | The slider only changes the radius of a drawn circle with 8 lines through it. No blow-up map or exceptional divisor is computed. |
| 1.7 | "inside Poincaré 𝔻 / in Inverse Disk 𝔻*", mirror circle \|z\|=1, spiral λ | definition / drawing | Correct | Region label follows \|z\|<1 (a point exactly on the circle is called 𝔻*). The spiral is r=e^{λt}; no numerical claim is attached. |

Cross-references: tag "GUE Spectral Spine"; app cross-links to gaussian (#4), apol (#5), prolate, joukowsky, modularj, scriptcomp, gematria, retrocity, adscft, h163, hawking, vacuum, centennial; guided tour "The Circumpunct Trail" (with caustic, monas, adscft, tda, centennial). Shares its script with lab 2.

## Lab 2 · Riemann GUE & H² Tree (`labs/circumpunct_lab_viz.html`)

Overall: **Caveats**. The one wrong value (2.3) appears only on hover and does not change the visible curve.

Everything on the page is typed-in data; nothing is computed in the browser. The script has no assertions.
Check: `python3 lab-audit/batch-01-17/checks/lab02.py` (zeros from mpmath, own tree embeddings) and `lab02_page_vs_script.py` (typed page arrays vs script output).

| # | Claim | Class | Verdict | Evidence |
|---|---|---|---|---|
| 2.1 | Zeta spacing histogram, 900 zeros; "P(s→0)→0" | numerical (Montgomery–Odlyzko is a conjecture) | Correct | Histogram rebuilt from mpmath zeros #30–929 (101.3–1336.7) equals the page array to 4 decimals. Fraction s<0.25 is 0.0056 vs Poisson 0.22. |
| 2.2 | "900 zeta zeros match GUE wormhole ramp (r = 0.818)" | numerical | Caveat | 0.818 reproduces from the script, but it is Pearson r against min(τ,1), the formula, not against the GUE simulation. r is a weak test: a bare step at τ=1 scores 0.765 and √τ scores 0.957 against the same target. The sampled GUE curve scores 0.976. The qualitative ramp-and-plateau is real. At low height the spacings differ measurably from the surmise (variance 0.145 vs 0.178; KS 0.0465 vs 5% critical 0.0454). |
| 2.3 | Plotted zeta form-factor data (hover readout) | numerical | **Wrong** (one point) | 71 of 72 values equal the script output. At τ=1.14 the page has **1.85**, the script gives **2.3725**. Hover shows `Zeta=1.85`. With the page's own array r is 0.855, not the printed 0.818. The chart clips at 1.65, so the curve looks the same either way. |
| 2.4 | Legend "Exact Theory" | theorem / approximation | Caveat | min(τ,1) is the exact large-N GUE form factor (memory: Mehta). The dashed spacing curve under the same legend is the Wigner surmise, a 2×2 approximation, not the exact N→∞ spacing law. |
| 2.5 | "GUE Black Hole", "Ramp (Wormhole)" | analogy | Caveat | The data are random complex Hermitian matrices and zeta zeros. The ramp–wormhole link belongs to JT gravity (memory: Saad–Shenker–Stanford 2019); no black hole or wormhole is modelled. |
| 2.6 | Poisson levels give no ramp | theorem | Correct | Page Poisson curve has r = −0.08 with min(τ,1) and stays near 1. |
| 2.7 | "Inversion w=1/z err 1.95×10⁻¹⁶" | numerical | Correct | Reproduces. It is round-off on an algebraic identity at one point, not a test of anything physical. |
| 2.8 | "127-node tree: ℝ² MDS 28.65%, ℍ² 0.81% (35×)"; "H² tree cuts distortion 35×" | numerical | Caveat | Both numbers reproduce (28.65%, 0.81%), but not like for like. (a) The metric is mean relative error, which classical MDS does not minimise: direct optimisation in ℝ² reaches 21.4%, giving about 26×. (b) The hyperbolic figure depends on a hand-chosen edge length τ=2.8 that the page does not mention: τ=1.0 gives 8.5%, τ=1.5 gives 3.4%. "Distortion" here is mean relative error; worst-case distortion of the ℍ² embedding is 1.12. |

Cross-references: tag "GUE Spectral Spine"; app cross-links to drum, page, arctic, prolate, slegff, freebbp, modularj, spinglass, langtree, mayecology, starks; guided tour "Primes, Moonshine & Post-Quantum Crypto" (gaussian, e8, h163, lattices, starks). Shares its script with lab 1.

## Lab 3 · E₈ Mandala & Moonshine (`labs/e8_mandala_viz.html`)

Overall: **Sound**

Check: `node lab-audit/batch-01-17/checks/lab03.js`

| # | Claim | Class | Verdict | Evidence |
|---|---|---|---|---|
| 3.1 | 240 roots, 6,720 edges, h = 30, 30-fold Coxeter-plane picture | theorem | Correct | Page builds 240 distinct norm²=2 roots and 6,720 inner-product-1 edges. Typed U1,U2,W1,W2 are orthonormal to 4 decimals; both planes give 8 radii × 30 roots and are 12°-rotation symmetric to 1.6e-5. |
| 3.2 | 8 ring radii match the E₈ Ising masses 1:1; m₂/m₁ = φ | theorem (Zamolodchikov masses; Coxeter-plane radii) | Correct | Ring radii/r₁ equal the closed-form masses to 8e-4 (typing precision). Typed masses are right to 4e-4. |
| 3.3 | "8 golden rings" | theorem | Correct | Four pairs in ratio φ: (1,2), (3,6), (4,7), (5,8). At tilts other than 0° (and 90°) the points are not on these rings, while the header stays. |
| 3.4 | "8D Tilt" blend | definition | Correct | The two planes are orthogonal, so every tilt is an orthogonal projection. The subtitle switches to "8D blend". Ring colours stay those of the first plane. |
| 3.5 | e^{π√163} − (640320³+744) = −7.5×10⁻¹³ | theorem + numerics | Correct | mpmath at 50 digits: −7.4993e-13. |
| 3.6 | Viazovska π⁴/384 = 25.367%; j(τ) = q⁻¹+744+196884q… | theorem | Correct | π⁴/384 = 0.253670; optimality is Viazovska's theorem and the j coefficients are standard (both memory). |
| 3.7 | "& Moonshine"; "Ramanujan" e^{π√163} | name attached | Caveat | No moonshine object is computed; it appears only as the typed j-expansion. The √163 near-integer is popularly but doubtfully credited to Ramanujan (memory). |
| 3.8 | Script field `outer_to_inner_ring_ratios_phi` and comment "exact ratio φ" (script only, not shown) | numerical | **Wrong** | The script prints 2.957, 1.989, 1.956, 1.989 under that name: it pairs ring i with i+4. No assertion catches it. The page itself is not affected. |

Cross-references: tags "Golden Ratio φ" and "Heegner −163"; app cross-links to ising, penrose, platonic, gaussian, crypto, modularj, rgflow, highdim, gematria, category, sriyantra, hydra, lattices, h163, centennial; guided tour "Primes, Moonshine & Post-Quantum Crypto".

## Lab 4 · Gaussian Moat & Penrose Sky (`labs/gaussian_celestial_viz.html`)

Overall: **Materially wrong** (the Ulam view's caption; the moat default and the celestial sphere hold up)

Check: `node lab-audit/batch-01-17/checks/lab04.js`

| # | Claim | Class | Verdict | Evidence |
|---|---|---|---|---|
| 4.1 | Gaussian primes in ℤ[i] | theorem | Correct | All 528 primes in the page's ±24 box agree with an independent test. |
| 4.2 | Step √2: "100 primes · trapped r≤11.70" | theorem / numerical | Correct | Independent BFS in a ±150 box: 100 primes, farthest −4+11i, \|z\|=11.705, never near the edge. |
| 4.3 | Steps 2 and √8: "448 / 516 primes · escapes box"; legend "● Beyond moat" | numerical | Caveat | "Escapes box" is literally true, but both walks are also trapped: step 2 has 720 primes out to \|42±17i\|=45.31; step √8 has 2,996 out to \|84±41i\|=93.47. The page counts are truncated by the box and the legend still says "Beyond moat". |
| 4.4 | Ulam view: "Discriminant −163 quadratic **diagonal from center ⊙**" | theorem applied to wrong object | **Wrong** | In the page's spiral (starting at 1) only 4 of the 40 highlighted values have \|x\|=\|y\|, and no 45° line holds more than 5. The points do line up, but on slanted lines (up to 11 collinear, slope −3) that miss the centre. A single diagonal from the centre appears in a spiral that starts at 41. |
| 4.5 | n²+n+41 gives 40 primes for n=0..39; d = −163; "Euler 40/40", 519 primes | theorem | Correct | All 40 prime and highlighted; π(3721)=519. "40/40" is typed text but true for this grid. |
| 4.6 | Boost z′ = e^(−η)z preserves every circle; "Circles: EXACT" | theorem | Correct | Stereographic images match full aberration to ≤1.9e-13 (relative) and stay circles to 2e-15 at β = −0.95, 0, 0.75, 0.95. |
| 4.7 | Readout e^(−η), γ | numerical | Correct | Match at all four β. |
| 4.8 | "SO⁺(3,1) ≅ PSL(2,ℂ) to 1.2e-16" | theorem + numerical | Caveat | The isomorphism is standard (memory). The 1.2e-16 reproduces but tests one z-boost on 60 points, not the isomorphism; the page runs no such check. |
| 4.9 | Star colour and size under boost | simplification | Caveat | Tint follows the Doppler factor γ(1+β cosθ) correctly in direction; brightness and size are styling, not relativistic beaming. |
| 4.10 | Script only: "max reachable radius" for step 2 and √8 (43.46/712, 51.86/1212) | numerical | **Wrong** | Truncated by the script's ±40 box (true: 45.31/720, 93.47/2996). No assertions. Not shown in the app. |

Cross-references: tag "Heegner −163"; app cross-links to mirror (#1), e8 (#3), apol, bh, crypto (#6), modularj, kerr, lattices, h163; guided tour "Primes, Moonshine & Post-Quantum Crypto".

## Lab 5 · Apollonian ℤ[i] & Ford (`labs/apollonian_ford_viz.html`)

Overall: **Materially wrong**

Check: `node lab-audit/batch-01-17/checks/lab05.js` (independent generator that applies all four reflections).

| # | Claim | Class | Verdict | Evidence |
|---|---|---|---|---|
| 5.1 | The drawing is the Apollonian gasket (−1,2,2,3) (default) and (−2,3,6,7) | theorem / numerical | **Wrong** | **The whole lower half is missing.** The generator keeps a child only if `bNew > ci.b`, which discards the mirror twin of equal curvature (the second 3 in (−1,2,2,3), the second 7 in (−2,3,6,7)) and everything under it. At b≤220 the page has 236 circles, 233 above the axis and **0 below**; the complete packing has 469. Same for (−2,3,6,7): 145 vs 287. (−6,11,14,15) is complete. |
| 5.2 | "863 exact integer circles" (`labs.json`) | numerical | **Wrong** | The complete (−1,2,2,3) packing with b≤600 has **1,723** circles including the outer one. `proofs/apollonian_ford_lab.py` has the same pruning rule and no assertions; its own curvature list shows one 3 and two 6s where there are two and four. |
| 5.3 | Readout "N circles" | numerical | **Wrong** (first two gaskets) | N counts the half-packing. |
| 5.4 | "Every nested circle has exact integer curvature b ∈ ℤ" | theorem | Correct | All three seeds satisfy Descartes' identity exactly; curvatures stay integers; no overlaps among drawn circles. |
| 5.5 | "Complex Descartes ℤ[i]", "0.0 err in ℤ[i]" | theorem for a special placement | Caveat | True for (−1,2,2,3): every bz is a Gaussian integer. False for the other two as placed: bz includes −0.5 (second gasket) and −0.8333 (third), under the same header. Hover shows bz only for the first. |
| 5.6 | "D ≈ 1.306" | literature value | Correct | Matches the known dimension 1.30569 (McMullen 1998; memory). It is typed, not computed. A counting-law fit on the complete packing gives 1.302; the script's fit on the half gives 1.292. |
| 5.7 | Ford: tangent iff \|ps−qr\|=1; mediants fill gaps; r=1/(2q²); b=2q²; "0 overlaps" | theorem | Correct | Integer and floating tests agree for every pair at Q = 3, 12, 24 and in the zoom: no overlaps, no mismatches. "0 overlaps" is typed but true. |
| 5.8 | "→ 1/φ: Fibonacci convergents" zoom | theorem | Correct | Highlighted fractions are Fibonacci ratios approaching 1/φ. In this view the Q slider does nothing (always Q=34), though it still moves. |
| 5.9 | Tag "Heegner −163 … and Apollonian ℤ[i] packings" | claimed connection | **Wrong** | ℤ[i] belongs to ℚ(√−1), discriminant −4. Nothing in this lab involves −163. |

Cross-references: tags "Golden Ratio φ" and "Heegner −163"; app cross-links to mirror (#1), phyllo, gaussian (#4), modularj, caustic.

## Lab 6 · Elliptic Curves & ZK Proofs (`labs/crypto_zk_viz.html`)

Overall: **Materially wrong** (ZK panel labels; the elliptic-curve panel holds up)

Check: `node lab-audit/batch-01-17/checks/lab06.js`

| # | Claim | Class | Verdict | Evidence |
|---|---|---|---|---|
| 6.1 | y² ≡ x³+7 (mod 79), prime order n = 67, k·G orbit, 67G = 𝒪, "secp-style" | theorem | Correct | Brute-force count 67; the 66 multiples are distinct and on the curve; 66G = −G. "Chaotically" is colour, and a 67-element group has no security. |
| 6.2 | Real curve: chord through P, Q, reflect to get P+Q | theorem | Caveat | Correct generically and for P = Q. When P = −Q the code uses the tangent at P and draws a finite "P+Q" (2P) instead of the point at infinity; dragging both points to the clamp x=1.65 on opposite branches reaches this. |
| 6.3 | "Prover: CHEATER (1 bad edge)" | numerical | **Wrong** | The cheating colouring has **3** bad edges: (2,3), (3,4), (1,3). Per random round it is caught with probability 3/16 (measured 0.184), not 1/16. |
| 6.4 | "Soundness X%" = 1 − (15/16)^rounds | theorem applied outside its hypothesis | **Wrong** (as shown for manual clicks) | The bound needs uniformly random challenges, but the user picks the edge. With the cheater, 60 clicks on one good edge show `Rounds: 60 · Soundness 97.9%`. With Auto the 15/16 figure is a valid worst-case bound. |
| 6.5 | "Reveals 0 bits of secret coloring" / "0 bits leaked" (GMW 3-colouring) | theorem, simplified | Caveat | Revealed colours are a uniform distinct pair after a fresh permutation. But there are no commitments: the page picks the permutation **after** seeing the challenge, which in a real protocol would let any prover cheat. Zero knowledge in GMW rests on commitments (computational ZK; memory). |
| 6.6 | "0 bits leaked" while Peek is on | readout stays on when false | **Wrong** | Peek shows all ten colours and the line still reads `0 bits leaked`. Peek is a demo aid, but the text does not change. |
| 6.7 | "100/100 Schnorr ZKP" (`labs.json`) | numerical | Caveat | Reproduces 100 honest passes (an algebraic identity). The page has no Schnorr protocol at all. The 67-element group makes the secret trivially searchable, and no zero-knowledge property is tested. |
| 6.8 | "0-bit-leak 3-coloring" (`labs.json`) and script soundness curve | numerical | Caveat | Script samples the colour-pair marginal on one edge (TV 0.0043) and assumes exactly 1 bad edge; it does not use or check the page's 3-bad-edge cheater. No assertions. |

Cross-references: no spine tag; app cross-links to shor, gaussian (#4), e8 (#3), contextuality, gematria, busybeaver, hydra, monas, lattices, starks, qkd, h163.

## Lab 14 · Penrose & Hofstadter (`labs/penrose_hofstadter_viz.html`)

Overall: **Materially wrong**

Check: `node lab-audit/batch-01-17/checks/lab14.js <dump.json> && python3 lab-audit/batch-01-17/checks/lab14.py <dump.json>`

| # | Claim | Class | Verdict | Evidence |
|---|---|---|---|---|
| 14.1 | P3 tiling; "Fat/Thin = …" → φ | theorem | Correct | Deflation gives only 36° and 108° half-rhombs, area preserved; computed readouts 1, 1.5, 1.6, 1.6154, 1.6176 for Gen 1–5. |
| 14.2 | Title "(5D → 2D)" | method attached | Caveat | The page uses triangle deflation. No 5D lattice or projection exists in the code (Penrose tilings do admit that construction; de Bruijn, memory). |
| 14.3 | "10-Fold Bragg" view as the diffraction of the tiling | hand-drawn | **Wrong** | The picture is four typed radii with typed dot sizes and opacities. It does not use the tiling and is identical at Gen 1 and Gen 5. The strongest peaks of the Gen-5 vertex set in the range scanned (\|kx\|, \|ky\| ≤ 90) are at \|k\|≈73 and 86. |
| 14.4 | "ring ratios = φ" | numerical | **Wrong** | The drawn radii 0.25, 0.405, 0.655, 0.88 have ratios 1.620, 1.617, **1.344**. |
| 14.5 | "10 exact peaks · \|k\|=53.24"; footer peak angles | numerical | **Wrong** (as a Bragg ring) | Typed. Maxima at 53 do exist with ten-fold symmetry, but their intensity is 0.006 of the central peak, against 0.14–0.22 at \|k\|≈73–86. 53.24 is the largest value only inside the script's scan window (10–55, along one axis). Ten-fold symmetry is guaranteed by the decagonal seed. |
| 14.6 | "Hofstadter's Butterfly" | theorem, simplified | Caveat | Eigenvalues match numpy to 7e-8, but only one Bloch phase (k=0) is plotted per p/q with q≤23, so the bands appear as single points. |
| 14.7 | Readout "α = 1/φ ≈ 0.6180 (Golden Cantor)" | readout stays on when false | **Wrong** | Shown for any cursor within ±0.012 of 1/φ (checked at 0.607 and 0.629). The highlighted levels are a q≤23 rational (13/21 at 1/φ), not a Cantor set. |
| 14.8 | "Golden Cantor D_B ≈ 0.55" | numerical | **Wrong** | Band-width scaling on golden approximants q=233–1597 gives **0.498** (literature ≈0.5; memory). 0.55 is a box count over 377 eigenvalues with five chosen box sizes; neighbouring choices give 0.30–0.67. The script comment "D_H = 0.5 (exact theorem!)" is also too strong: the proven result is dim ≤ 1/2 (Jitomirskaya–Krasovsky; memory). |
| 14.9 | "IPR jumps 150× across λ=1" | numerical | Caveat | 145× is the ratio between the sweep's end points λ=0.2 and 2.2. Between 0.92 and 1.08 it is 10.7×. |
| 14.10 | Plotted IPR curve (233/377 ring) | numerical | Caveat | Typed data. For λ≤1 it reproduces; above 1 the ring's n→−n symmetry makes near-degenerate pairs, so values depend on round-off (up to 3% on recompute). A generic phase gives 0.239 at λ=1.08 where the page plots 0.134. |
| 14.11 | Aubry–André transition at self-dual λ=1 | theorem | Correct | Recomputed IPR goes from about 1/N to order 1 across λ=1. |
| 14.12 | Script only: Fat/Thin | numerical | **Wrong** | The script labels the acute triangle "Fat", so its printed ratio tends to 0.618, contradicting its claim of φ. No assertion. The page labels them correctly. |

Cross-references: tag "Golden Ratio φ"; app cross-links to fib, e8 (#3), gridcells, freebbp, sriyantra, llullkepler, chladni, phononic.

## Lab 15 · Hopf Fibration & Berry (`labs/hopf_berry_viz.html`)

Overall: **Caveats** (the topology and the Berry phase formula hold; two sign conventions do not match the drawing). Judgement call: read strictly, the wrong sign in the panel header would make this Materially wrong; I treated the content as "the fibres link once".

Check: `node lab-audit/batch-01-17/checks/lab15.js`

| # | Claim | Class | Verdict | Evidence |
|---|---|---|---|---|
| 15.1 | Hopf fibration S¹→S³→S²; any two fibres link once | theorem | Correct | Gauss integral on the page's own sampled fibres gives \|Lk\| = 1.0000 for three pairs. |
| 15.2 | "Lk(γ₁,γ₂) = **+1**" | convention | **Wrong** (sign, for the picture shown) | `sampleHopfFiber` swaps two axes relative to the script ((x₁,x₃,x₂)), mirroring the figure. The curves as drawn, in a right-handed view, have Lk = **−1**. The script's +1.000097 is for its unswapped coordinates. |
| 15.3 | Footer: north → unit circle, south → axis | theorem | Correct | θ=0 gives the unit circle, θ=180° the vertical axis. |
| 15.4 | Shape of the tori at large θ | simplification | Caveat | Two clamps (`den ≥ 0.18`, radial compression beyond 2.4) move about a quarter of the points on the θ=150–165° torus off their stereographic positions. Topology is unaffected. |
| 15.5 | γ_B = −Ω/2 and e^{iγ} readout; "Equator e^{iπ}=−1" | theorem | Correct | Matches the Pancharatnam product for φ increasing at θ = 15, 60, 90, 120, 165°. |
| 15.6 | Precessing state vector next to the phase | analogy / convention | Caveat | The drawn vector circles with φ **decreasing**, for which γ = +Ω/2; the readout's imaginary part is for the opposite loop (invisible at θ=90°). A precessing spin also gains a dynamical phase; the dial is the static geometric phase, not something accumulated by the animation. |
| 15.7 | "Dirac monopole c₁ = 1" | theorem | Correct | Standard Chern number of the Hopf bundle up to orientation (memory). Typed, not computed. |
| 15.8 | "Fibres synced to Bloch-sphere Berry phase" | analogy | Caveat | The two panels share θ only. |

Cross-references: tag "Topological Invariants"; app cross-links to ssh, knot, maxwell, foucault, contextuality, category, lambdahott, squid; guided tour "Geometry: Euclid to Perelman" (gauss, foucault, hawking, tda, ricci).

## Lab 16 · Noether–Higgs Vortices (`labs/noether_higgs_viz.html`)

Overall: **Caveats**

Check: `node lab-audit/batch-01-17/checks/lab16.js`

| # | Claim | Class | Verdict | Evidence |
|---|---|---|---|---|
| 16.1 | Mexican-hat motion; live Q and E; Q conserved | theorem + numerical | Correct | Page integrator over 20,000 steps: Q drift ≤1.4e-14, E drift ≤1.1e-4, in all presets. |
| 16.2 | "Noether U(1) drift: 4.0×10⁻¹⁵" | numerical | Caveat | Typed from the script's run (dt=0.005, 8,000 steps, a different orbit). The page runs dt=0.014 and reaches 1.4e-14 on the Goldstone preset. Same order, not a live figure. |
| 16.3 | "Higgs ω_H = √2μ = 2.121" | theorem | Correct | Small radial oscillation of the page integrator: 2.1214. The large "Higgs (Radial)" preset (\|φ\| 0.51–1.32) is anharmonic, so it does not oscillate at exactly ω_H. |
| 16.4 | "Drop SSB (•→○)" | simplification | Caveat | No damping: the field never settles into the vacuum circle; \|φ\| keeps swinging between 0.05 and 1.42. This is one spatially uniform classical mode, not symmetry breaking in a field theory. |
| 16.5 | "false vacuum φ=0" | terminology | **Wrong** | φ=0 is the local **maximum** of this V (0.5625 vs 0 at the rim). A false vacuum is a metastable minimum. |
| 16.6 | "Higgs" modes and vortices | name attached | Caveat | No gauge field: this is the global U(1) (Goldstone) model. Vortices are global vortices, not Higgs-mechanism (Nielsen–Olesen) strings. |
| 16.7 | Winding n = +1, +2, −1; dipole net 0; core f(0)=0 | theorem | Correct | Drawn phases are nθ and θ₁−θ₂. The dipole and the n=2 vortex are not static solutions; both are drawn frozen. |
| 16.8 | "φ(x,y) = f(r)e^{inθ}" arrow lengths | simplification | Caveat | f is a fixed tanh(0.85r), not solved. For n=1 it is within 0.02 of the true profile; for n=±2 it is badly off (r=0.4: 0.33 drawn vs 0.05; the core should go as r²). |
| 16.9 | Script only: vortex profile | numerical | Caveat | Solves f″+f′/r−f/r²+f(1−f²)=0, which is μ=1, while the rest of the script and the page use μ=1.5. No assertions. |

Cross-references: tag "Topological Invariants"; app cross-links to ssh, maxwell, kerr, soliton, squid, vicsek, turbulence, lgt.

## Lab 17 · Gauss–Bonnet & Minkowski (`labs/gauss_minkowski_viz.html`)

Overall: **Sound**

Check: `node lab-audit/batch-01-17/checks/lab17.js`

| # | Claim | Class | Verdict | Evidence |
|---|---|---|---|---|
| 17.1 | Möbius strip normal reverses after one lap, returns after two; one side | theorem | Correct | Drawn arrow equals the finite-difference surface normal to 2e-9 px; n·n₀ = −1 at 2π, +1 at 4π. |
| 17.2 | "Möbius 720° normal flip" (`labs.json`), button "(720°)" | wording | Caveat | The flip happens at **360°**; 720° is when it is restored. |
| 17.3 | Torus ∬K dA = +4π − 4π = 0 | theorem (Gauss–Bonnet, χ=0) | Correct | Quadrature on the page's torus: +4.00000π, −4.00000π. The readout is typed text, true for any torus of revolution. |
| 17.4 | Torus coloured by Gaussian curvature | simplification | Caveat | Colour gives the sign correctly; opacity follows \|cos v\|, not \|K\|, which is 2.4× larger on the inner equator than on the outer. |
| 17.5 | Light cone, boosted axes, τ=1 event, γ and rapidity | theorem | Correct | Boost formulae correct; readouts match at β = −0.85, 0, 0.55, 0.85. |
| 17.6 | "0.6c ⊕ 0.8c = 0.946c · Interval err 8.9×10⁻¹⁶" | theorem + numerical | Correct | (1.4/1.48) = 0.9459; the error is round-off and reproduces from the script. Typed. |

Cross-references: tag "Topological Invariants"; app cross-links to bh, hydrogen, foucault, sriyantra, tonnetz, hawking, tda, ricci; guided tour "Geometry: Euclid to Perelman" (foucault, hopf (#15), hawking, tda, ricci).

---

## Browser sweep

Pages served from a scratch copy on port 8872 (since stopped), opened standalone in the built-in browser. `checks/browser-sweep.js` clicked every visible button and checkbox twice and drove every slider to both ends under each button state; canvas drags and hovers were done separately.

| Lab | Actions in sweep | Script errors | `NaN`/`undefined`/`Infinity` text | Non-finite canvas coordinates |
|---|---|---|---|---|
| 1 | 20 | none | none | 0 |
| 2 | 8 | none | none | 0 |
| 3 | 13 | none | none | 0 |
| 4 | 28 | none | none | 0 |
| 5 | 46 | none | none | 0 |
| 6 | 16 | none | none | 0 |
| 14 | 18 | none | none | 0 |
| 15 | 23 | none | none | 0 |
| 16 | 14 | none | none | 0 |
| 17 | 18 | none | none | 0 |

Seen on screen: lab 2 hover reads `Zeta=1.85` at τ=1.14; lab 4 Ulam caption; lab 5 default gasket with an empty lower half; lab 6 `CHEATER (1 bad edge)` with `0 bits leaked` while all colours show; lab 14 Bragg view.

## Failure patterns not on the starting list

1. **A pruning rule silently drops half the object** (lab 5): `bNew > ci.b` discards equal-curvature twins. The script repeats the rule, so page, script and `labs.json` agree with each other and are all wrong. Worth searching other generators for strict comparisons or de-duplication keys.
2. **One typed data point differs from its own script** (lab 2), while the headline statistic printed next to it belongs to the unaltered data.
3. **Axes swapped between script and page** (lab 15): the script verifies a sign that the mirrored drawing does not have.
4. **A label describing the demo's own setup is wrong** (lab 6): "1 bad edge" was never counted.
5. **A probability bound shown without its hypothesis** (lab 6): the user, not a random verifier, picks the challenges.
6. **A search or fit window decides the "result"** (lab 14): the |k| scan stops below the real Bragg peaks; the box sizes set the dimension to 0.55.

## Not checked

- Citations marked "memory" were not reopened; no web sources were consulted. Findings rated Wrong rest on my own calculations or on reading the code, except 1.5, 5.9 and 16.5, which rest on standard definitions.
- Pages were tested standalone, in the dark theme, at one desktop pane size. The `index.html` frame, theme switching, mobile layout and `shared/lab-bridge.js` were not tested.
- Cross-references come from the pages, `data/labs.json` (spine tags and `cross` pairs) and the tour list in `app.js`. `research/`, `paper/`, `data/synthesis.json` and `data/centennial_atlas.json` were not searched. None of the ten pages' own text names another lab.
- Labs 1/2: embedding precision at Sarkar edge lengths above 2.8 was not checked.
- Of the nine scripts, none asserts its headline claim (the only `assert` checks the shape of the E₈ root array). All nine ran and reproduced the numbers quoted in `labs.json`, including the wrong ones.

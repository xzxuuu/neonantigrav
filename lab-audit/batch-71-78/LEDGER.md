# Audit ledger: labs 71-78 (audit only, nothing modified)

Verdicts: Correct / Caveat (true only with a qualification the page does not give) / Wrong / Unverified.
Overall: Sound / Caveats / Materially wrong. "(memory)" = rests on recalled literature, not checked against a source.
Audited on a scratch copy of `~/Desktop/neonantigrav`. All eight proof scripts exit 0.

## Summary

| Lab | Page | Overall | Headline finding |
|---|---|---|---|
| 71 | busy_beaver | **Materially wrong** | "Σ(3)=5" (it is 6); the toy VM's Ω is computable, not "Martin-Löf random"; "True K(x)" bars are typed |
| 72 | category_yoneda | Caveats | Core maths holds; currying "0.00e+00" triangle checks are typed text; "321 of 324" stays on the 3/27 preset |
| 73 | lambda_hott | Caveats | All reduction counts confirmed; helix cannot draw endpoints with \|m+n\|>4; static "checked" badges |
| 74 | hydra_ordinals | Caveats (borderline) | Numbers confirmed; "proving R(4,4)=18" does not follow; "ordinal mirror" curve is a drawn ramp |
| 75 | dee_monas_enochian | **Materially wrong** | Extracted planet glyphs do not form the glyphs; no 1:2:3 proportion; script says Enochian is closest to English, its own output says random |
| 76 | iching_tree | **Materially wrong** | Typed centrality telemetry is wrong for 9 of 10 nodes; 64-vertex cube draws only 49 distinct points |
| 77 | metatron_sriyantra | Caveats (borderline) | "EXACT ICOSAHEDRON" figure has 24 of 30 edges; Bindu is not centred; vesica triangle height wrong |
| 78 | llull_girih_kepler | **Materially wrong** | "Edge-to-edge" Darb-i Imam rosette is misaligned by 18° on all 10 tiles; "Robinson triangulation" draws plain spokes |

Totals: Sound 0, Caveats 4 (72, 73, 74, 77), Materially wrong 4 (71, 75, 76, 78).

Borderline:
- **74** would be Materially wrong if the garbled hydra growth rule (row 3) or the schematic ordinal curve (row 6) counts as a headline claim.
- **77** would be Materially wrong if the icosahedron figure with 6 edges missing (row 5) counts as a false headline picture. The batch-18-24 treatment of wrong drawings would support that stricter reading.

## Reproducing

Check scripts are in `checks/`. Those that read page files take the repository root as an argument (default `.`).

```bash
cc -O3 -o "$TMPDIR/l71" lab-audit/batch-71-78/checks/lab71_bb.c && "$TMPDIR/l71"
python3 lab-audit/batch-71-78/checks/lab71_omega.py
python3 lab-audit/batch-71-78/checks/lab72_checks.py .
python3 lab-audit/batch-71-78/checks/lab73_reduce.py
python3 lab-audit/batch-71-78/checks/lab73_static_and_helix.py .
python3 lab-audit/batch-71-78/checks/lab74_checks.py
python3 lab-audit/batch-71-78/checks/lab75_enochian.py .
python3 lab-audit/batch-71-78/checks/lab76_checks.py .
python3 lab-audit/batch-71-78/checks/lab77_checks.py
python3 lab-audit/batch-71-78/checks/lab78_checks.py
```

`checks/browser_sweep.js` is the in-page sweep (instructions in its header).

## Lab 71: busy_beaver. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | S(1..4) = 1, 6, 21, 107; Σ(4)=13 | Correct | Page tables run to these; own exhaustive 3-state search gives S(3)=21 |
| 2 | BB(5) = 47,176,870 steps, 4,098 ones | Correct | Own C run of the page's table to halt. The script runs only 10,000 steps |
| 3 | On screen for BB(3): "Σ(3) = 5 (Lin–Rado)", badge "Σ = 5" | **Wrong** | 5 is what this step champion leaves. Σ(3)=6: exhaustive search of all 3-state 2-symbol machines. The script docstring says 6, its code asserts 5 |
| 4 | "Coq-proven July 2024"; BB(6) > 10↑↑15; BB(745) independent of ZFC | Caveat | (memory) Proof date right; 10↑↑15 is a true but superseded bound; independence needs "if ZFC is consistent" |
| 5 | Header: "Run … BB(5) (47.17M steps)" | Caveat | Selecting BB(5) runs 280 steps, "Run Full" adds 400, Play does 8 per 45 ms (about 3 days to halt) |
| 6 | 1,093 prefix-free programs, Kraft 0.8665, Ω_14 = 0.780579, 328 loops | Correct | Own enumeration |
| 7 | "Binary Expansion of Ω_T (Martin-Löf Random Real!)", "Uncomputably Slow Limit", curve "Yet Uncomputably Slow" | **Wrong** | The VM is one counter with INC/DEC/jump-if-nonzero: halting is decidable. Own complete decider agrees with simulation on every program to 22 bits. So this machine's Ω is computable, hence not random. Slowest halter at ≤14 bits takes 7 steps, so the curve is flat from T=7 |
| 8 | Knowing N bits of Ω decides halting of N-bit programs | Caveat | True of a universal prefix-free machine; here halting needs no oracle |
| 9 | Kraft canvas "Loops = …" | **Wrong** (low T) | It is Kraft minus halted-by-T: 0.411 at T=1 against a true non-halting mass of 0.086. The side readout correctly says "non-halting / >T" |
| 10 | "True Kolmogorov K(x)" ~12/16/40/120 bits and the "True K(x)/N" bar | **Wrong** | Typed constants (`trueK`, `kTxt`), while the panel itself says K is uncomputable. No such 120-bit program is exhibited |
| 11 | "IID Random / Chaitin Ω": Math.random bits, "MARTIN-LÖF INCOMPRESSIBLE", K≈2,048 | **Wrong** | Pseudo-random output has a short description (the generator state; V8 uses xorshift128+, memory). The bits are not Ω. Script does the same with `default_rng(71)` and prints "K(x) ~ 4,096 bits" |
| 12 | "99.90% of strings cannot be compressed by even 10 bits" | Caveat | Counting guarantees 99.80% for "by 10 or more"; 99.90% is for "by more than 10" |
| 13 | π: H=1.00, LZ78 ratio >1, K(first N bits)=O(log N) | Correct | Page shows 1.00 / 1.19 |
| 14 | "The π Paradox (why K(x) is uncomputable)"; script "PROVED … showing why K(x) is UNCOMPUTABLE" | Caveat | π's low K does not show K uncomputable. "Defeats every local compressor": only LZ78 (page) / zlib (script) tried |

## Lab 72: category_yoneda. Caveats

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Nat(Hom(A,−),F) ≅ F(A): 3/324 on C₄, 3/27 on Bℤ₃ | Correct | Own enumeration. The page's "3 / N" is typed; it only checks the squares for the chosen seed |
| 2 | "11/11 squares commute", perturbation breaks naturality | Correct | Computed live |
| 3 | "See why 321 of 324 maps fail!" | **Wrong** on Bℤ₃ | Static caption; there 24 of 27 fail |
| 4 | "Determined … just as an LLM token's meaning is determined by its relational web" | Caveat | An analogy, not a consequence of Yoneda |
| 5 | Interchange, snake, trace, loop = dim V | Correct | ‖LHS−RHS‖ computed live (≤1.3e-15) |
| 6 | "Quantum Teleportation = Snake Yanking, fidelity 1.000000" | Caveat | The identity is one post-selected Bell outcome (probability 1/4); the others need correction. No fidelity computed on the page (script does) |
| 7 | "watching contractions stay invariant" while deforming | Caveat | The matrices never depend on the isotopy slider |
| 8 | "(Eckmann–Hilton functoriality of ⊗)" for interchange | Caveat | This is bifunctoriality; Eckmann–Hilton is a different argument |
| 9 | Yang–Baxter at A=e^{iπ/5}, δ=−0.618=−1/φ | Correct | Recomputed |
| 10 | …"connects directly to Fibonacci Anyons" | Caveat | Fibonacci anyons have loop value +φ; −1/φ is its Galois conjugate, the non-unitary (Yang–Lee) case (memory) |
| 11 | Galois connection ⌈m/k⌉≤n ⇔ m≤kn; closure monad; list monad | Correct | 61,206 pairs = 6·101². Unit-law ticks "id_T ✓" are typed |
| 12 | "TRIANGLE IDENTITIES = 0.00e+00 ✓", "‖Uncurry(Curry f) − f‖ = 0.00e+00" | Caveat | The identities are true (script computes them) but the page computes nothing: all typed literals |
| 13 | labs.json figures; script "R(A) for all A" | Caveat (script) | Figures reproduced by script; it tests one A |

## Lab 73: lambda_hott. Caveats

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | PLUS 6, MULT 7, EXP 16, Church–Rosser 21 vs 14, (λx.2)Ω, SKI 123 | Correct | Own de Bruijn reducer and SK machine; page shows the same |
| 2 | Y FACT 4 → 24 in 3,873 β-steps (labs.json) | Correct | Recomputed |
| 3 | "Church–Rosser confluence" | Caveat | One example term, not a proof |
| 4 | STLC terms for the six inhabited types | Correct | By reading; script type-checks 7 terms with a real checker |
| 5 | "INHABITED · TYPE-CHECKED ✓" on the page | Caveat | Static; the page has no type checker |
| 6 | Kripke frame falsifies Peirce | Correct | Forcing argument checked; script computes it |
| 7 | "Every Hilbert-style intuitionistic proof translates into SKI via K and S alone" | Caveat | Implicational fragment only |
| 8 | Peirce "requires Boolean topos" | **Wrong** (minor) | A Boolean algebra is a thin cartesian closed category validating Peirce and is not a topos (4-element case computed) |
| 9 | π₁(S¹)≅ℤ "purely inside type theory" | Caveat | The encode–decode proof needs univalence (memory); the panel adds m+n |
| 10 | Helix with lifted paths and "● Lift Endpoint = m+n" | **Wrong** (drawing) | Dots drawn only for z in −4..4: no endpoint for 20 of 81 slider settings; at m=n=4 the cyan path runs off the top (screenshot seen) |
| 11 | "BOUNDARY ERR = 0.00e+00 ✓" (EH) | Caveat | Typed. The script's version cannot fail: compact bumps placed away from the edge by construction |
| 12 | Eckmann–Hilton: π_n abelian for n≥2 | Correct | Theorem; the animation illustrates, does not prove |

## Lab 74: hydra_ordinals. Caveats (borderline)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Hydra buttons: 3, 11, 23 chops; ω^ω peak 17 | Correct | Page and own engine, chopping leftmost. Other orders give 20-37 for ω^ω; the strategy is not stated |
| 2 | Ordinal strictly falls every chop; Kirby–Paris unprovability | Correct | (memory for the theorem). The log header attaches "unprovable in PA" to the descent itself; it is termination for all hydras |
| 3 | "Chopping a head whose parent has a grandparent sprouts n copies" | **Wrong** | The rule (and the code) applies when the **head** has a grandparent. As written, the ω² hydra would never regrow |
| 4 | n copies at step n | Caveat | Code caps at 18 copies; preset leftmost runs are unaffected, long manual play is not |
| 5 | Goodstein: G(3) in 5 steps; 4, 26, 41, 60…; G(4) ends after 3·2^402653211−3; >121M digits | Correct | Own accelerated computation |
| 6 | "┄ Parallel Ordinal < ε₀ (Strictly Decreasing!)" plotted curve | **Wrong** | A straight ramp `1 − i/(len+2)` (code comment: "qualitative"), unrelated to the ordinals |
| 7 | K₆: 0/32,768 free, minimum 2; K₅: 12 free | Correct | Own exhaustive scan. Page numbers are typed |
| 8 | Badge "N MONOCHROMATIC K₃ FORCED!" | **Wrong** on K₅ | A random K₅ colouring shows "1 … FORCED!" though 12 colourings have none |
| 9 | P(17): 0 mono K₄, unique witness | Correct | 0 recomputed; uniqueness (memory) |
| 10 | "…is the UNIQUE 2-coloring of K₁₇ avoiding K₄, proving R(4,4)=18!" | **Wrong** (reasoning) | A witness gives only R(4,4)≥18; the upper bound is a separate argument. labs.json correctly says ≥18 |
| 11 | W(2,3)=9: 6/256 free at 8, 0/512 at 9 | Correct | Recomputed; bead panel counts live |

## Lab 75: dee_monas_enochian. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | "Deconstruct … into all 7 classical planetary glyphs"; labs.json "All 7/7 … emerge" | **Wrong** (as drawn) | Screenshots: Jupiter is a crescent floating 1.08R above a separate cross; Mars is a circle on a stem with a hook, no spear/arrow; Saturn is a cross with a low arch. The Moon arc is drawn inside the Sun circle (lowest point 0.08R above its centre, only tips outside), so the Monas and Mercury show no crown. Glyph shapes: (memory) |
| 2 | Script: 7/7 verified | **Wrong** as a test | Glyphs are defined as subsets of the primitive set, so `issubset` cannot fail |
| 3 | "(1:2:3 exact Euclidean) ✓", title "1:2:3 PROPORTION" | **Wrong** | Drawing uses crossbar 2.1R, base 3.4R, half-bar 1.35R, horns 0.62R, moon 0.92R |
| 4 | Dee 1564; Monas contains the planetary symbols as Dee's thesis | Correct | (memory) |
| 5 | C(10,5)=252=7×12×3, 36=252/7 | Correct (arithmetic) | Numerology; no relation derived |
| 6 | "Theorem XXIV · Horizon Aeternitatis" and per-glyph theorem numbers | Unverified | No source available |
| 7 | 2cos(2π/7) cubic; 7-gon not constructible; 1/s=1/d₂+1/d₃; 1.80194, 2.24698 | Correct | Recomputed |
| 8 | "Dee embedded a 7×7 matrix whose cyclic diagonals partition all 49 cells into 7 angelic extractions" | **Wrong** | Wrapped diagonals partition **any** 7×7 grid. Only D0 reads as a whole name (STIMCVL); D1 is AZDOBN plus a stray I. The names being unwrapped diagonals of different lengths is (memory) |
| 9 | 21-letter alphabet `abcdefghilmnopqrstuvz` | Caveat | (memory) Dee's alphabet has X and one U/V; this list has both U and V and no X. The chart therefore omits X |
| 10 | "Authentic 1584 … Keys 1–2" | Caveat | (memory) The text also contains the opening of Key 3 ("micma goho …"). Lexicon glosses agree with memory |
| 11 | H₁=4.074, H(X₂\|X₁)=3.371, 39.5% vowels | Correct | Recomputed. Random: 22.1% script, 22.3% page (different generators) |
| 12 | "0.70-bit bigram drop … prove it is NOT random noise" | Caveat | With 716 letters the estimator is biased: shuffled Enochian already gives H₂≈3.65, so 0.42 of the 0.70 bits appear with no order at all (0.28 are real; no shuffle among 2,000 reached 3.37) |
| 13 | "0.70-bit drop (H₂ = 3.37 vs random 3.97)" | Caveat | 3.97−3.37 = 0.60; 0.70 is H₁−H₂. True uniform H₂ is 4.39; 3.97 is the same small-sample bias |
| 14 | "Zipfian function words" | **Wrong** | Zipf exponent 0.31 (script prints it); not Zipf-like |
| 15 | Script docstring: fingerprint "closest to Early Modern English & Latin" | **Wrong** | Its own output: D_JS random 0.092, English 0.145, Hebrew 0.181, Latin 0.184. Page shows random 0.0897 as the smallest. No assertion tests this |
| 16 | Rare letters "sit uniquely between Early Modern English and constructed glossolalia" | **Wrong** (unsupported) | There is no glossolalia corpus anywhere |
| 17 | "Natural Language Band" shaded; "NATURAL VOWEL BAND … STRUCTURED!" | Caveat | Hand-set rectangle and static badge |

## Lab 76: iching_tree. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Q₆: 64 vertices, 192 edges, λ=2k with C(6,k), λ₂=2 | Correct | Binomial spectrum standard; script computes it |
| 2 | King Wen: 28 reversals + 4 complements; 211 jumps | Correct | From the page's table, which matches the received order (memory) |
| 3 | p = 8.9×10⁻⁴⁵ | Caveat | Equals 32!·2³²/64!: chance under a uniformly random order of a rule chosen after seeing it |
| 4 | Gray 63 flips, binary order 120; Shao Yong, Leibniz 1703 | Correct | Recomputed; history (memory) |
| 5 | "Petrie projection … 64 hexagrams · CLICK VERTEX!" | **Wrong** | The projection used puts 64 vertices on 49 screen points (13 coincident groups, one of four), so 15 hexagrams are hidden and cannot be clicked. Not a Petrie projection |
| 6 | "Selected Sephirah Spectral Telemetry" (betweenness, closeness, eigenvector) | **Wrong** | Typed. At least one value is wrong for 9 of 10 nodes (all but the default, Tiphareth): e.g. betweenness node 2 0.0417 vs 0.0231, closeness 0.6429 vs 0.6000, eigenvector node 1 0.2039 vs 0.2201. The script computes the right ones but compares nothing |
| 7 | "Fiedler Mode ψ₂" colouring | **Wrong** (values) | Typed vector differs (Tiphareth 0.01, shown neutral, vs 0.07; Netzach −0.20 vs −0.26) |
| 8 | "Pillar Antisym Mode", described as one of the standing waves | **Wrong** | Typed vector is not a Laplacian eigenvector (residual 0.50 at unit norm) |
| 9 | λ₂=1.2805; 7 symmetric + 3 antisymmetric modes | Correct | Recomputed |
| 10 | Tiphareth degree 8, first on all 4 centralities | Correct | For this graph; (memory) other Tree variants have different paths, and the page names none |
| 11 | 22 paths = 3+7+12 as horizontal/vertical/diagonal | Caveat | Counts right for this drawing; which letter goes on which path matches no attribution I recall (memory) |
| 12 | Yarrow (1,5,7,3)/16, H=1.7490; coins H=1.8113; Old Yang 3× Old Yin | Correct | Recomputed; yarrow odds are the idealised model |

## Lab 77: metatron_sriyantra. Caveats (borderline)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | 13 circles, 78 lines | Correct | C(13,2) |
| 2 | Cube, octahedron, merkaba exact in the 1:2 lattice | Correct | Edge lists have the right 12 edges as 3-fold projections (by reading) |
| 3 | Icosahedron needs outer/inner = φ; 23.61% gap | Correct | Own 3-fold projection: ratio 1.618 |
| 4 | "EXACT ICOSAHEDRON ✓" (badge) with highlighted figure | **Wrong** (figure) | 24 edges drawn; the icosahedron has 30. Each outer vertex has 3 inner spokes, the page draws 2 |
| 5 | Title "Metatron's Cube (D₄/F₄ 24-Cell)"; F₄ 48 roots → 13 points = 1+6+6 | Caveat | The 13 points are right, but their ring ratio is √3 with a 30° twist; Metatron's is 2 with no twist. Not the same figure, and the page does not say so |
| 6 | 24-cell 24 vertices, 96 edges, W(F₄)=1152; D₄→12, dual→7 | Correct | Recomputed (order from memory) |
| 7 | Vesica area (2π/3−√3/2)R² = 1.228370 | Correct | "Quadrature error <1e-14" typed on page; script computes |
| 8 | Lens "encloses two equilateral triangles of height √3" | **Wrong** | Each has height √3/2·R; √3 is the lens length |
| 9 | 17 junctions (11 triple, 6 quadruple), err 5.55e-17 | Correct | Own arrangement count: 11 points with 3 segments, 6 with 4 |
| 10 | "Famously hard" concurrency solved exactly | Caveat | Every junction is defined as an intersection, so the residual is zero by construction. Whether this is the traditional yantra (18 marmas, 43 triangles) was not checked |
| 11 | "● Bindu (0,0) Centered in D₄ ✓" | **Wrong** | Inside, not centred: 0.023 from the base against 0.262 from the apex (centroid at −0.072). Static text |
| 12 | "Huet Continuous Family Parameter y₂" | Unverified | y₂ is this construction's own base height; no link to Huet's parametrisation shown. Kulaichev 1984 / Huet 2002 citations (memory) |
| 13 | "PSLG Euler Check V−E+F=2 ✓" | Caveat | Typed on page; holds for any connected planar graph, so it tests nothing about concurrency |

## Lab 78: llull_girih_kepler. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | ω_peri/ω_ap=((1+e)/(1−e))²; Earth 16:15 (0.23%), Saturn 5:4 (0.31%); other four rows | Correct | Recomputed; all six shown |
| 2 | "matching a … within N cents" for every planet | Caveat | Mercury misses by 71 cents, Mars by 53 |
| 3 | Platonic R/r and the five percentages against mean orbit ratios | Correct (arithmetic) | Recomputed |
| 4 | "Kepler's 1596 model came within 5.5%–17.4%" | **Wrong** | Kepler's spheres were thick shells spanning each orbit's eccentricity (memory), not mean radii. With shells (modern elements) the tetrahedron fits to 1.0% and dodecahedron to 7.4%, not 12.2% and 17.4% |
| 5 | "10-Fold Darb-i Imam Rosette" (code: "exact edge-to-edge fit!") | **Wrong** | All 10 surrounding tiles are 18° out of parallel with the decagon edge, 6% too small, and intrude into the decagon; screenshot shows overlaps and gaps |
| 6 | "Robinson Golden Triangulation" button | **Wrong** | Draws spokes from each tile centre; pentagon pieces are 72/54/54, not golden triangles |
| 7 | "Mid-edge strapwork" | **Wrong** | Girih lines meet edges at 54° (memory); drawn angles are 6.5°-85° |
| 8 | Five tile areas and L/S combinations | Correct | Areas match; signed combinations (bowtie 4L−2S) are area identities, not dissections |
| 9 | "PF λ = φ²" as the girih tiles' inflation matrix | Unverified | Script takes eigenvalues of a typed generic golden matrix [[2,1],[1,1]], not derived from girih tiles |
| 10 | Lu & Steinhardt "proved" 15th-century aperiodic quasicrystal tiling | Caveat | (memory) They report a near-perfect finite patch; a finite patch cannot prove aperiodicity |
| 11 | 1453 Darb-i Imam; "521 years before Penrose" | Correct | (memory) 1974−1453 |
| 12 | K₉ 36 pairs; C(9,3)=84; 9³=729 | Correct | |
| 13 | "Cyclic Triads 3×84 = 252" | **Wrong** (label) | Cyclic orders of 3 from 9 number 168; the three wheels give 729 settings, 504 without repeats |
| 14 | Wheels "yielding 3×C(9,3)=252 (= Dee!)" | Unverified | Whether a source counts 252 for the Fourth Figure was not checked; the equality with Dee's C(10,5) is a number coincidence |
| 15 | "directly inspiring Leibniz …, symbolic logic, Turing machines, … token synthesis" | **Wrong** | (memory) Leibniz yes; no direct line to Turing machines or token synthesis |

## Browser pass

All eight pages: every tab button, other buttons clicked twice, every slider at min and max, with AudioContext
stubbed (no sound). No script errors, no NaN/undefined/Infinity in page or canvas text, no non-finite drawing
coordinates. The drawing faults above (73 row 10, 75 row 1, 76 row 5, 77 row 4, 78 row 5) raise no error.
The server on port 8878 was stopped.

## Limits / not checked

- No sources were opened: every "(memory)" item is unverified against literature.
- Browser pass in the built-in pane at one small window size, dark theme only. Canvas clicks (hydra heads, graph
  edges, beads, hexagram vertices, tree nodes) and the light theme were not exercised; audio never played.
- Not every drawing was inspected by eye: screenshots cover the faults found and a few panels. Lab 72's
  canvases, lab 77's 24-cell and Flower of Life, and lab 78's orrery and wheels were checked by reading only.
- Lab 72's perturbation and animation controls, lab 73's AST drawing: read and clicked, not independently modelled.
- Script figures not recomputed independently: lab 72 teleport/currying errors, lab 76 Q6 eigenvalues,
  lab 73 17/17 and 49/49 winding checks, lab 78 decomposition error.
- Claim wording is condensed; quotes were taken from page source with styling stripped.

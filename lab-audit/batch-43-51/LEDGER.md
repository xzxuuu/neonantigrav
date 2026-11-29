# Audit ledger: labs 43-47, 49-51 (audit only, no project file modified)

Verdicts per claim: **Correct** / **Caveat** (true only with a qualification the page does not give) / **Wrong** /
**Unverified**. Overall: **Sound** / **Caveats** / **Materially wrong** (at least one headline claim or on-screen
number is false).

Run the checks from the root of a **copy** of the repository, with `L` = this folder:

    export L=/Users/m/Documents/neonantigrav/lab-audit/batch-43-51/checks PYTHONDONTWRITEBYTECODE=1

## Summary

| Lab | Page | Overall | Headline finding |
|---|---|---|---|
| 43 | joukowsky_lift | **Materially wrong** (borderline) | C_L readout is the thin-airfoil formula, 11% below this airfoil's L/(½ρU²·chord) |
| 44 | prolate_lorentz | **Materially wrong** | Plotted eigenvalues are unconverged (λ=√2, n=20: 93.6; true ≈ 78-81); "emerged unsupervised" false |
| 45 | platonic_diffusion | Caveats | Pentagon and octahedron robust; icosahedron appears in 6 of 24 seeds; "Crystallized" label comes early |
| 46 | strange_loop | Caveats | Numbers reproduce exactly, but the "words" are source code; Heaps β depends on file order |
| 47 | active_inference | **Materially wrong** | "Free energy" is a hand-weighted distance to the hidden target; 34.5× is typed; colour legend swapped |
| 49 | grokking_circle | Caveats (borderline Sound) | Real run, reproduces; ω=17 is one of many frequencies, not "the" clock |
| 50 | grid_place_cells | **Materially wrong** | "Kill all 35 false ghosts": 17 ghost spots remain; "36 clones" is really 43 |
| 51 | token_sphere | **Materially wrong** (borderline) | Sinkhorn rows are not "exact 1.000"; "+25% rank" holds for one start at one time |

**Totals (this batch): Sound 0, Caveats 3, Materially wrong 5.**

No script in this batch has a single `assert`.

Borderline grades:
- **43** would be Caveats if the readout said it was the thin-airfoil value 2π sin(α+β).
- **49** would be Sound if the page said ω=17 is one of several frequency circles.
- **51** would be Caveats if "+25%" were labelled as one start at t=20 and the description dropped "exact" for rows.

## Lab 43: joukowsky_lift_viz.html / joukowsky_lift_lab.py. Materially wrong (borderline)

Check: `python3 $L/lab43_joukowsky.py`

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | ζ = z + c²/z maps the shifted circle to a cambered airfoil; streamlines; stagnation points | Correct | Stream function, velocity and sin(θ−α) = −Γ/4πR re-derived by hand against the page code |
| 2 | Γ readout | Correct | 4πUR sin(α+β); 3.203 at default |
| 3 | **C_L readout** | **Wrong** | Page shows 2π sin(α+β). Its own Γ gives L/(½ρU²·chord) = 2Γ/(U·chord), chord 4.047: default 1.583 against 1.424 shown. Ratio 1.107-1.124 over the sliders. The script prints both (1.5831 vs 1.4243) |
| 4 | "Kutta OFF → trailing-edge blowup & lift collapse to 0" | Correct | Far-contour Blasius force is 0 at Γ=0. (With h=0, α=0 there is no blowup to see) |
| 5 | "Cyan = low P · Amber = high P" | Caveat | Colour is the sign of Cp only; where \|dζ/dz\| ≤ 0.04 the speed is a typed 0.5 (Kutta on) or 8.0 (off) |
| 6 | Air tracers in the airfoil panel | Caveat | Advected in the circle plane and mapped, so drawn speed = \|dζ/dz\|² × true speed: 0.002 near the trailing edge, 2.7 at θ=90° |
| 7 | Lift arrow | Caveat | Direction right; length clipped at Γ=4 (stops growing from about α=12° at h=0.10) |
| 8 | labs.json "Kutta cancels TE blowup to 4.16e-17" | Caveat | Reproduces, but it is \|dW/dz\| in the circle plane, zero by construction because Γ is solved for it |
| 9 | labs.json "L = ρUΓ exact to 8.88e-16" | Correct | Reproduces; own Blasius integral gives 3.20318 = ρUΓ, drag 4e-16 |
| 10 | Script docstring: lift = 0 and drag = 0 checked, Γ=0 case included | **Wrong** (script) | Its own Kutta-off output is lift 0.0255, drag 0.162: the surface integral runs through the singular trailing edge. True force is 0 |

## Lab 44: prolate_lorentz_viz.html / prolate_lorentz_lab.py. Materially wrong

Checks: `python3 $L/lab44_prolate.py .` (about a minute) and `python3 $L/lab44_attention.py .`

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Operator is Connes-Moscovici W_λ with no primes as input | Correct | Matrix algebra gives −∂((λ²−x²)∂) + (2πλx)² |
| 2 | **Plotted 2√(−Eₙ) for W_√2 and W_1** | **Wrong** | Truncation artefacts of a 520-state Hermite basis. Same code, M = 520 → 4160, n=20: λ=√2 93.6 → 81.2; λ=1 72.7 → 64.0. Basis-free shooting: ≈ 78-79 and ≈ 62-64. Leading semiclassics: 80.8 and 62.9. The M=520 values do not share a boundary phase, so they are not one operator's spectrum |
| 3 | The picture: zeta lies between λ=1 and λ=√2, with λ=√2 16 too high at n=20 | **Wrong** | Converged, λ=√2 sits on zeta (mean \|difference\| 1.0-1.4 over n ≤ 20) and λ=1 falls well below |
| 4 | "r = 0.99897" | **Wrong** as evidence of a match | It is the λ=1, M=520 value. Sequences that know nothing about zeta score as well: n^0.8 0.9986, n/log(n+3) 0.9996. The page's own λ=1 array gives 0.99906 (it is not the current script's output) |
| 5 | "77.4% vs 29.0% dot" | Caveat | 29.0% reproduces; the 77.4% geodesic model is **not in the script**. The metric (parent top-1) is not named. Euclidean **distance** attention beats it (84%, loss 1.34 vs 1.55) and is left out of the header. Own geodesic −d² over 5 seeds: 73% (65-84) |
| 6 | Loss curves, floor 1.1398 | Caveat | Dot, Lorentzian and distance arrays equal the script's; the "Geo ℍ²" curve has no source; the Lorentzian curve is drawn with no legend entry |
| 7 | "Learned Hyperbolic Keys (Noise → ⊙)" disk | Caveat | Static typed points, 31 of 63 nodes (depth 5 omitted); no noise or learning is shown |
| 8 | "Depth radii [0.32, 0.89, 1.83, 2.72, 3.22]" | Caveat | Match the drawn points; no script produces them (script's Lorentzian radii: 0.41, 0.75, 1.56, 3.15, 3.26, 3.33) |
| 9 | **"(emerged unsupervised)"** | **Wrong** | Trained by cross-entropy against ancestor targets built from the tree |

## Lab 45: platonic_diffusion_viz.html / superposition_platonic_lab.py. Caveats

Checks: `python3 $L/lab45_superposition.py .`, `python3 $L/lab45_ico_seeds.py .`, `python3 $L/own_recompute.py .`

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Pentagon (5→2D) | Correct | Page vectors = script output; every pairwise angle within 1.6°; 12/12 seeds |
| 2 | Octahedron (6→3D) | Correct | Within 0.6°; 12/12 seeds |
| 3 | Icosahedron (12→3D), "Emergent" | Caveat | Shown vectors are within 4.4° on all 66 pairs, but only 3/12 (6/24) seeds give this shape; the others miss by 30-47°. It is the lower-loss minimum (MSE 0.0503 vs 0.054), so a real optimum, not the usual outcome. Each solid has its own chosen seed and sparsity |
| 4 | "62.06° vs 63.43° ideal" and the other angle readouts | Caveat | Typed strings equal to script output; they are mean nearest-neighbour angles, which the page does not say |
| 5 | "trained purely on ReLU(WᵀWx+b) MSE" | Correct | Loss and gradient checked by finite difference |
| 6 | "Exact" score and dx = [½x + ½∇log p_t] dt | Correct | Variance-preserving probability-flow ODE with the exact mixture score |
| 7 | "Void → ⊙", "Diffuse Noise → ⊙" | Caveat | The ⊙ target (centre point plus 32-point ring) is typed into the page; nothing is learned |
| 8 | Phase label "⊙ Crystallized" for t < 0.7 | Caveat | At t=0.7 the noise std (0.71) equals the signal radius (0.71). By the end it has formed: core 0.22 (target 0.24), ring 0.71 (0.76) |

## Lab 46: strange_loop_viz.html / strange_loop_self_lab.py. Caveats

Check: `python3 $L/lab46_selfaudit.py . <copy of the build folder>` (copy `*.html` and `scratch/*.py` with `cp -p`
from `/Users/m/.gemini/antigravity/brain/7b1edf7f-4800-4cce-bc12-f565433ca6b0`). The 34 oldest-created files give
the page's figures exactly.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | "34 artifacts · 37,774 tokens · 2,750 unique terms" | Caveat | Exact. But the tokens are letter strings from HTML/JS/CSS/Python **source**: the commonest are ctx, const, math, var, border. Visible text and comments alone: 2,928 |
| 2 | Concept ring counts, edges, "quantum ↔ golden (10)", K₁₀ | Correct | Recounted; all 45 pairs present; ring order remap is right; survives dropping generic keywords ("black", "page", "score"...). Default view hides edges of weight < 4 |
| 3 | "Hover / Click Pillar" | **Wrong** (minor) | Click works on all ten; there is no hover handler |
| 4 | Zipf α = 0.855, R² = 0.981, H₁ = 9.15 bits | Caveat | Exact for ranks 5-250. α runs 0.71-1.00 with the window; visible text only gives 0.60 |
| 5 | "Heaps β = 0.668 (⅔)" | Caveat | Depends on the order files are concatenated: five shuffles give 0.52-0.66 |
| 6 | Z-combinator Fibonacci and ratios | Correct | Computed live |
| 7 | "Quine eval(Q) ≡ Q: true" | Caveat | Static text; the page runs no quine (the script's does reproduce its source) |
| 8 | labs.json "37,774 session tokens" | Caveat | Not session or model tokens (row 1) |

## Lab 47: active_inference_viz.html / active_inference_lab.py. Materially wrong

Check: `python3 $L/lab47_active.py .`; colour check in the browser (row 5).

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | **"Live Variational Free Energy F(t)", "F = … nats"** | **Wrong** | Computed as 0.35·(scaled prediction error) + 0.65·\|**true** offset\|², clipped at 18; passive is 0.65·d² + a typed 1.2. Uses the hidden state; no KL or −ln p(s); not nats |
| 2 | **"34.5× lower than passive"** (beside the live chart) | **Wrong** | Typed. The live page averages **13.8×** at default noise (31× at σ=0.05, 10× at 0.90). In the script it is seed 2026 in one run order: swap the order → 91.9; 200 seeds: median 119, range 12-545 |
| 3 | labs.json "34.5× lower surprise" | **Wrong** | The ratio is not of surprise: the passive agent is also charged prediction error for a belief it never updates |
| 4 | **"Landauer Q_min = … k_B T (… bits)"** | **Wrong** | "bits" is Σ ½log₂(1+\|Δμ\|²/σ²) per animation frame; nothing is erased, and the total grows with frame count. Only the ×ln 2 is right |
| 5 | **Footer "Green ⊙ = Active Inference · Pink = Passive"** | **Wrong** | The theme sets `--chart-2` amber and `--chart-4` green: the active agent is drawn **amber** (#fbbf24) and the **passive particle green** (#34d399). Recorded from the canvas fill styles |
| 6 | Footer formulas F = D_KL − ln p(s), ΔQ ≥ k_BT ln 2 | Correct as textbook (from memory) | Neither the F identity nor an erasure is computed |
| 7 | "Markov Blanket Agent" | Caveat | A low-pass filter μ += 0.22(s−μ) and a proportional controller x += 0.075μ. It does track the oasis |
| 8 | Drift, noise, jump, click-to-move | Correct | All respond |

## Lab 49: grokking_circle_viz.html / grokking_circle_lab.py. Caveats (borderline Sound)

Checks: `python3 $L/lab49_grokking.py .`, `python3 $L/lab49_seeds.py .`, `python3 $L/own_recompute.py .`

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | "(a+b) mod 41 · Real Training Run" | Correct | Page data identical to a fresh script run (except an omitted spectrum); own trainer gives the same accuracies |
| 2 | "Train hits 100% at Ep 105" | Caveat | 99.74% at 105; first logged 100% is epoch 140 |
| 3 | "Fourier purity rises before Test groks" | Correct | 0.19 → 0.40 by epoch 210 (test 6.7%); test passes 50% at 350 |
| 4 | "41 integers self-organized onto circular clock ⊙ (ω=17)" | Caveat | True of the plotted pair. The 96 neurons spread over many frequencies (20, 17, 15 have 7 each, 18 and 5 have 6); only 7 use ω=17 |
| 5 | "Raw Neurons (h₁, h₂)" | Caveat | The pair is chosen as purest and most orthogonal of those 7; each is centred and rescaled to unit RMS |
| 6 | Purity 93.0%, pair 96%/96%, CV 0.109 | Correct | Own DFT: 0.963, 0.959, phase difference −90° |
| 7 | labs.json "5.6% → 100% test", "96.3% pure clock" | Correct | 5.6% is epoch 200 (2.1% at epoch 1); 96.3% is the better of the two |
| - | Robustness (not claimed) | holds | Seeds 0-4 all grok (test 99% at epoch 735-875) |

## Lab 50: grid_place_cells_viz.html / grid_place_cells_lab.py. Materially wrong

Checks: `python3 $L/lab50_grid.py .`;
`node $L/lab50_page_dump.js . > /tmp/s.json && python3 $L/lab50_page_score.py /tmp/s.json .` (unseeded, so counts vary)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | "Noise self-organizes into hexagonal lattice" | Caveat | Usually. After 4000 steps from 40 random starts, gridness < 0.3 in 10-12 and negative in 2-6 (page code and own reimplementation). 32×32 does not fit an exact hex lattice |
| 2 | Canvas label "Hex Lattice (6-fold)" | **Wrong** | Switches on at step 45 whatever the pattern is; at step 65, 5-13 of 40 starts have negative gridness |
| 3 | "Drag to path-integrate", Drift | Caveat | Pattern moves, at 0.09-0.14 of the imposed shift and not proportionally. One population with a shifted kernel, not Burak-Fiete's directional populations (from memory) |
| 4 | **"3 Moser scales kill all 35 false ghosts"** | **Wrong** | At the default position 17 ghost spots remain in the room, strongest 32% of the true peak (the readout beside it says so); up to 57% elsewhere. Visible on screen |
| 5 | **"36 ambiguous clones!"** | **Wrong** | Typed. One module has 43 firing peaks in the 6×6 room at the default position (41-44 over positions; area / hex cell = 41.6) |
| 6 | "Max ghost: 84%", "ghost 32%" | Correct | Computed; own values 0.84 and 0.32 |
| 7 | "Unique ⊙" | Correct (weak sense) | The true position is always the strongest peak |
| 8 | "Place-Cell Decoder" | Caveat | All modules are built with zero phase at the animal's position; nothing is decoded |
| 9 | labs.json "(+0.600) & unique Place Cell" | Caveat | Script gives 0.6001 for one seed. Script thresholds at 0.62 (ghosts vanish), page at 0.16 (they do not) |

## Lab 51: token_sphere_viz.html / token_sphere_lab.py. Materially wrong (borderline)

Checks: `node $L/lab51_page.js .` (a few minutes), `python3 $L/lab51_script.py .`, `python3 $L/own_recompute.py .`

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | "high β: metastable concept staircase before final rank-1 collapse" | Caveat | Staircase yes. The default run sits at K=3, effective rank 1.95 from t≈30 to t=600; no collapse is shown |
| 2 | "Zero free-energy violations" | Correct | 0 drops in 150,000 page steps (β = 0.5, 1, 4, 8, 14, 20 seeds each). Static text; observed, not proved |
| 3 | "spontaneously crystallize into exact Platonic polyhedra" | Caveat | At the default β=3: 20/20 for N = 4, 6, 12. With the slider at β = 8 or 14 the tetrahedron and octahedron fail 0/20; the icosahedron fails at 0.5 and 14 |
| 4 | **Sinkhorn "balances rows & columns to exact 1.000"** | **Wrong** | 10 iterations: rows off by up to 0.027 at β=6.5 (0.05 at β=14). Columns are exact only because column scaling is the last step, so "Max Col Mass 1.000" is built in |
| 5 | "resisting attention-sink domination and rank collapse" | Caveat | Softmax's largest column mass is only 1.26 in the script's start; the rank advantage is early and small (row 6) |
| 6 | **labs.json "Sinkhorn OT +25% rank"** | **Wrong** | The script's start at t=20 (+9% at t=2, +5% at t=7). 30 other starts at t=20: median 0%, Sinkhorn lower in 11 |
| 7 | "immortal swirling orbits" | Caveat | Speed stays 0.47-0.93 for α ≥ 30° at t=100, but tokens still merge to 3 clusters at α=72°; the slider's α=0 end is static |
| 8 | "Inverse Temp β (1/√d_k)" | **Wrong** (label) | 1/√d_k ≤ 1; the slider runs 0.5-14 |
| 9 | "LayerNorm = P_{x⊥}" | Caveat | P_{x⊥} is the tangent projection; the normalisation is the radial rescale |
| 10 | K(t), effective rank, energy, min dot readouts | Correct | Computed from the tokens (cluster threshold 0.98 on the page, 0.985 in the script) |
| 11 | labs.json "0/1500 energy drops", "Icosahedron to 2.6e-11" | Correct | Reproduce; own integrator gives 2.6e-11 |

## Browser pass

All eight pages: every button, every slider at both ends and synthetic pointer events on each canvas
(`checks/browser_audit.js`). No script errors, no `NaN`/`undefined`/`Infinity` text, no non-finite drawing
coordinates; every canvas drew. No audio was started.

## Pattern worth checking in other labs

`shared/lab-bridge.js` overrides `--chart-1` to `--chart-4` (blue, amber, violet, green), so any page text that names a
colour based on the page's own fallback palette can be wrong (lab 47, row 5). Other labs were not checked for it.

## Limits / not checked

- The browser pane throttled animation, so long-run behaviour (45 end state, 50 sheet, 51 collapse) comes from
  running the page code in node or from reimplementations, not from watching the page.
- Dark theme, one window size, pages opened directly (not inside the app shell). Controls were driven from script;
  drag and hover results were not inspected visually.
- From memory, not looked up: the Connes-Moscovici 2022 statement, Burak-Fiete 2009, the grid-module ratio and Nobel
  attribution, Geshkovski et al., Elhage et al., Landauer, the free-energy identity.
- Lab 44: the paper's exact self-adjoint boundary condition was not reconstructed; shooting used two phase choices.
- Lab 46: needed the original build folder under `.gemini` (pages and scripts), copied into the scratchpad; only counts
  were printed. The 34-file set is reconstructed from file creation times.
- Seed sweeps for 45, 47 and 49 reuse the project's functions. Own reimplementations cover 43, 44 (shooting,
  attention), 45 (gradient), 49, 50 and 51.
- In the scratch copy only, hard-coded `.gemini` output paths in the prolate, superposition and grokking scripts were
  redirected. Lab 46's own script was not run. Nothing was installed or downloaded.
- ERRATA, review files, shared notes and other sessions' transcripts were not read.

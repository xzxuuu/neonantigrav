# Audit ledger: labs 52, 53, 55-58, 61, 62 (audit only, nothing modified)

Verdicts: **Correct** / **Caveat** (true only with a qualification the page does not give) / **Wrong** / **Unverified**.
Overall: **Sound** / **Caveats** / **Materially wrong** (at least one headline claim or on-screen number a user would
take away is false). "Borderline" means the grade rests on one judgement call, stated under the lab.

All work was done on a scratch copy of `~/Desktop/neonantigrav`; the 16 audited files are byte-identical in
`~/Documents/neonantigrav`. Scripts in `checks/` run from the repository root and write nothing.

## Summary

| Lab | Page | Overall | Headline finding |
|---|---|---|---|
| 52 | free_bbp | Caveats | Theory holds; "three classical coin spikes" drawn at equal height (clipped); K≥3 "free" curve is only the K→∞ limit |
| 53 | modular_j_satotate | **Materially wrong** | The Δ(τ) and E₄(τ) buttons colour a different function (value at the reduced point τ₀) |
| 55 | rg_flow | Caveats | Numbers reproduce; "exact" and "K₂ erased" overstate a truncation; C=0.708 is the unblocked value |
| 56 | kerr_ergosphere | **Materially wrong** | The "escaping" photon often cannot escape; the labs.json 18.4% split is impossible |
| 57 | schrodinger_bridge | Caveats (borderline) | Merge scenario: bridge cost shown below the "exact W₂² floor" |
| 58 | spinglass_sat | **Materially wrong** (borderline) | "RSB" claimed for a 2D EA anneal and N=16 SK; the script's own ultrametric test goes the wrong way |
| 61 | llm_interp | Caveats (borderline) | Ablation does not fall to "random chance"; the RoPE explanation is false for the slow clocks |
| 62 | scaling_eos | **Materially wrong** | "Halve η" does not climb to the new wall; sharpness does not ride the wall at 2 of 3 rates |

**Totals: Sound 0, Caveats 4 (52, 55, 57, 61), Materially wrong 4 (53, 56, 58, 62).**

Browser pass (all eight): no console errors on load; every visible button, slider (both ends) and canvas click
produced no script error, no `NaN`/`undefined`/`Infinity` text and no non-finite drawing coordinate
(`checks/browser_sweep.js`). None of the failures below shows up that way.

---

## Lab 52: free_bbp_viz.html / free_bbp_lab.py. Caveats

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | BBP: λ_max = θ+1/θ, overlap 1−1/θ² above θ_c=1; edge 2 below | Correct | Textbook; page secular-equation solver on a Dumitriu-Edelman GOE is the right construction; its dense eigensolver matches numpy to 2e-14 |
| 2 | labs.json "λ₁=θ+1/θ to 0.0008" | Caveat | Best row of the script's table (θ=1.25); other supercritical rows are 0.003-0.008. Own 16-draw means over 3 seeds miss by 0.001-0.024 |
| 3 | "100% invisible" / "zero trace in the top eigenvector" for θ ≤ 1 | Caveat | N→∞ only. Page (N=260) at θ=1: overlap 0.23 on the default matrix, up to 0.34 over 40 matrices |
| 4 | "weaker than the random bulk edge (θ ≤ 1)"; applies to "attention heads" | Caveat | The bulk edge is 2; the threshold is 1. Nothing in the lab concerns attention heads |
| 5 | "N = 260 exact Dumitriu–Edelman GOE + rank-1 secular solver"; λ and overlap readouts live | Correct | Computed from the sampled matrix |
| 6 | Voiculescu: two free ±1 spectra give arcsine; KS 0.0033 | Correct | Own Haar runs: KS 0.0028-0.0033 |
| 7 | "watch three classical coin spikes melt" ("Classical 2 Coins") | **Wrong** (picture) | Densities are about 1.8 / 3.65 / 1.8 but the axis clips at 0.85, so all three bars are the same height: the 1:2:1 weights are invisible |
| 8 | Arcsine Law written as 1/(π√(4−x²)) | Caveat | The page plots (A+B)/√2: the drawn curve is 1/(π√(2−x²)) on ±√2 |
| 9 | Yellow "Arcsine/Semicircle" curve for K≥3 | Caveat | Semicircle is the K→∞ limit. Free law at K=3 is Kesten-McKay: centre 0.260 vs 0.318 drawn, support ±1.63 not ±2 |
| 10 | "Non-Commutativity ψ", "rotated ±1 matrices" at 0<ψ<100 | Caveat | The summands are cos·D + sin·QDQᵀ, whose eigenvalues are not ±1; the slider blends matrices, it does not interpolate between two models of ±1 variables |
| 11 | m₄ = 2−1/K (free), 3−2/K (classical), C₃=5 vs 15 | Correct | Free cumulants; own N=800: m₄ 1.500, 1.753 for K=2, 4. Page single draws at N=76 scatter around it (K=12: 2.00 vs 1.92) |

Checks: `python3 checks/lab52_check.py` (drives `lab52_page.js`), `python3 checks/independent_numbers.py`.

## Lab 53: modular_j_satotate_viz.html. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | "Δ(τ) = η²⁴" colouring | **Wrong** | `buildDiskBitmap` reduces τ to τ₀ and evaluates Δ(τ₀). Δ has weight 12, not 0. At τ=0.32+0.42i page \|Δ\|=7.7e-5, true 0.165, phase −53° vs 35°. Wrong everywhere outside the fundamental domain |
| 2 | "E₄(τ) = Θ_E₈" colouring | **Wrong** | Same (weight 4): at that point page \|E₄\|=1.01, true 13.0. The identity E₄=Θ_E₈ itself is right; the picture is not E₄ |
| 3 | Klein j colouring, j readout invariant under PSL(2,ℤ) | Correct | Page value matches an unreduced 600-term series at three points |
| 4 | Heegner values 1728, 0, −15³, −96³, −640320³ | Correct | Match the standard values; script to ~1e-15, page to ~1e-9 or better, so the readouts round correctly |
| 5 | Readout at d=−163 | Caveat | Shows "−2.6254e+17 + 32.15i": spurious imaginary part from sin(π) round-off at a point where j is a real integer, and too few digits to see the integer |
| 6 | Script [1] "modular invariance j(γτ)=j(τ)", errors ~1e-15 | **Wrong** as a test | The evaluator reduces τ and γτ to the same point before evaluating, so it cannot fail. Its returned "E₄(τ)" for unreduced τ is E₄(τ₀) (same bug as the page; true values differ by \|cτ+d\|⁴ = 132 for the tested matrix) |
| 7 | τ(1..10000), x_p for 1,229 primes, Deligne max 0.9803 < 1 | Correct | Own σ-recursion for τ(n) matches the shipped `sato_tate_primes.json` to 5e-6 (its rounding); file equals a rerun |
| 8 | "KS = 0.0156" (page and labs.json) | Caveat | Uses midpoint ECDF only; the Kolmogorov-Smirnov sup distance is 0.0160 |
| 9 | Sato-Tate semicircle (2/π)√(1−x²), live KS/Deligne with the slider | Correct | Computed from the loaded table. The Sato-Tate theorem attribution is from memory |
| 10 | Script docstring "Deligne bound (Fields Medal 1974)" | **Wrong** (from memory) | The proof dates from 1974; the medal was 1978 |

Checks: `node checks/lab53_page.js`, `python3 -B checks/lab53_check.py`.
Not checked: the 0/3406 multiplicativity count (a theorem, and the τ values were verified).

## Lab 55: rg_flow_viz.html / rg_flow_lab.py. Caveats

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | R(p)=3p²−2p³, p_c=1/2, ν=1.355 vs 4/3 | Correct | Arithmetic and the cobweb agree |
| 2 | labs.json "Exact triangular percolation RG"; script "exact closed-form" 2-coupling RG | Caveat | Majority rule is an approximate RG; the (K₁,K₂) map is a truncated second-order cumulant |
| 3 | Fixed point (0.250, −0.007), λ₁=1.690, λ₂=0.0083, ν=1.047 | Correct (for this truncation) | Own geometry and bond counting reproduce all digits. Readouts are typed, but match |
| 4 | Accuracy of that map | Caveat | Not shown: critical K₁ at K₂=0 is 0.244 vs exact 0.275. Other truncations give a much larger λ₂ (about 0.23 with three couplings, from memory) |
| 5 | "irrelevant couplings vanish by 121× per step" | **Wrong** (wording) | K₂ does not vanish: it goes to −0.007 at the fixed point (e.g. 0.16 → −0.007 → +0.005). What shrinks 121× near the fixed point is the deviation along one eigendirection |
| 6 | "any K₂ collapses onto the same curve after 1-2 steps" | Caveat | Holds in this map (distance ~0.003 after one step), but is largely built in: K₂′ does not depend on K₂ at all (J₂₂=0 exactly), while K₂ still shifts K₁′ by 1.27 per unit |
| 7 | Block spins: below T_c → order, above → noise; at T_c scale-invariant | Caveat | Ensemble C(b=1,2,4,8) at T_c: L=64 0.712/0.704/0.713/0.733, L=256 0.708/0.696/0.696/0.699, roughly flat. The \|m\| curve on the same chart rises 0.60→0.78 at L=64; one snapshot is noisy |
| 8 | labs.json "Wolff block-spin C(T_c)=0.708≈√2/2" | Caveat | 0.708 is the b=1 (unblocked) NN correlation. The script's blocked values are 0.706, 0.723, 0.754 |
| 9 | Script docstring: C "stays scale-invariant" | Caveat | Its own table rises 0.708→0.754. 128×128 and T=2.90 in the docstring; code uses 64×64 and 2.95. No assertions |
| 10 | Equilibrate and presets give equilibrium states | Correct | \|m\| after the page's cluster count matches 20× more clusters at T=2.45, 2.95, 3.3 |

Checks: `python3 checks/lab55_rg.py`, `node checks/lab55_block.js`.

## Lab 56: kerr_ergosphere_viz.html / kerr_ergosphere_lab.py. Materially wrong

Method: equatorial radial potential R(r) = [E(r²+a²)−aL]² − Δ[μ²r²+(L−aE)²]; motion needs R ≥ 0.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | "Escaping Photon E_A … net gain" for the chosen (a, r₀) | **Wrong** | Photon A starts with p_r=0. If r₀ is inside the prograde photon orbit it cannot move outward and falls into the hole. Of 8,120 slider settings that display a gain, 3,523 (43%) are like this, including the **a=0.80 button** (r₀=1.68 < r_ph⁺=1.81, "+4.55% net gain!", drawn escaping). For a < 0.707 r_ph⁺ > 2M, so no setting can work |
| 2 | "In (E₀=1)" particle arriving from infinity | **Wrong** at many settings | It can reach periapsis r₀ only if r₀ ≥ the marginally bound radius. Page default (a=0.99, r₀=1.18 < 1.21) fails. A or the parent is impossible in 66% of gain settings |
| 3 | labs.json "E_B=−0.1836 → +18.4% gain" (a=0.998, r₀=1.07) | **Wrong** | r₀=1.07 < r_ph⁺=1.0739 and < r_mb=1.0914: R<0 just outside r₀ for both photon A and the parent. The page's slider cannot even reach it (minimum 1.10) |
| 4 | labs.json "4-mom err 8.9e-16" | **Wrong** (row) | That is the r₀=1.70 row (gain 4.2%). The quoted 18.4% row has 1.8e-12, 2,000× larger |
| 5 | Conservation, null norms, E_B<0 inside r<2M; gain = (√(2/r₀)−1)/2 | Correct (as local algebra) | Reproduces; it is the local split only, with no test that the orbits exist |
| 6 | δM − Ω_H δJ > 0, area increases; max 29.29%, 42× fusion; M_irr, E_rot readouts | Correct | Standard; computed live |
| 7 | r_ph± formulas and readouts (1.07 / 4.00) | Correct | Own double-root solve: r=1.0739, 3.9982 |
| 8 | Bardeen shadow, flat side at α=−2M as a→1, +7M, centroid shift | Correct | Own solve: b=+2.111, −6.997 at a=0.998; contour and shift computed |
| 9 | "Doppler Boosted" prograde side | **Wrong** | There is no emitter or Doppler computation; the brightness is a painted three-stop gradient |
| 10 | Trajectories on the canvas | Caveat | Hand-drawn interpolations in r and φ, not geodesics; not said |
| 11 | "frame-dragging exceeds c" | Caveat | Loose: no static observer exists inside r<2M |
| 12 | "No ergosphere at a=0" | Caveat | Also shown for 0<a<0.05; for small a the r₀ slider cannot reach a valid radius |

Checks: `node checks/lab56_penrose.js`, `python3 -B checks/lab56_headline.py`.

## Lab 57: schrodinger_bridge_viz.html / schrodinger_bridge_lab.py. Caveats (borderline)

Would be Materially wrong if claim 7 counts: it is confined to one of three scenarios.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Cole-Hopf linearises HJB; residual 6.7e-16 | Correct | Checked by hand; the residual is an identity evaluated with analytic derivatives |
| 2 | Gaussian bridge covariance (√(4s₀²s₁²+ε²)−ε)/2; W₂²=5.33 | Correct | Own Sinkhorn matches |
| 3 | labs.json "matches analytic cov to 1.4e-7" | Caveat | Best of five rows; others up to 3.8e-7 |
| 4 | labs.json "target hits 0.0% → 69.9%" | Correct (script) | 69.6-71.4% over 4 seeds. The page runs a different grid, slits, target width and step count: about 63% |
| 5 | "threads stochastic particles smoothly to the target"; HJB steering around the wall | Caveat | Default arena: 89% survive steered vs 93% unsteered. In theory the controlled process never hits; the deaths are mostly time-step error (10× more steps: 98%) |
| 6 | "vs ~0% uncontrolled" | **Wrong** when the target moves | Static text. Click the target to x=0.30 with control off: 27% mean hits (55% seen mid-run in the browser) |
| 7 | "Bridge Cost E[\|X₁−X₀\|²] (→ Exact W₂² Floor)" | **Wrong** for Asymmetric Merge | Sinkhorn is not converged (85 iterations; row marginals off by 0.065). At ε=0.02 readout 1.737 < floor 1.810 (converged 1.829). The chart (50 iterations) plunges to 1.576 below the dashed floor at every slider setting |
| 8 | Same readouts, Bimodal and Gaussian Shift | Correct | Match 4,000-iteration values to 0.002 |
| 9 | ε=0.02 gives "exact non-crossing Monge–Brenier … lines (zero excess entropy!)" | **Wrong** | About 5% of sampled endpoint pairs still cross and cost is still above W₂² |
| 10 | "Diffusion Models = Schrödinger Bridges" | Caveat | Related, not equal |
| 11 | "smells both slits" | Correct | 44% / 47% of agents pass through the two slits |

Checks: `node checks/lab57_page.js`, `node checks/lab57_refine.js`, `python3 -B checks/independent_numbers.py`.

## Lab 58: spinglass_sat_viz.html / spinglass_sat_lab.py. Materially wrong (borderline)

Would be Caveats if "RSB" is read as a loose label for "many metastable states".

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | labs.json "exact N=16 SK RSB (19 valleys)" | **Wrong** | 19 valleys (38 with spin flips) is correct, but local minima at N=16 are not replica symmetry breaking |
| 2 | Script "verify ultrametric" valleys | **Wrong** | Its own output: valley ultrametric gap 0.1455, random states 0.1133 (0.1045 over 200 draws): valleys are *less* ultrametric. Same in 58 of 60 disorder draws |
| 3 | "Parisi RSB", "RSB valley overlap" for the 2D ±J anneal | **Wrong** | The model is 2D Edwards-Anderson, with no finite-temperature spin-glass phase (from memory). \|q_AB\| is the overlap of two short 28-sweep anneals |
| 4 | "Unsatisfied Bonds · Irreducible conflict" | **Wrong** | It counts the current thermal state. Ferromagnet (p₋=0), where the irreducible number is 0: mean 5.3% at T=0.45, 29% at T=3 |
| 5 | Frustrated plaquettes ~50%; gauge flip leaves them unchanged | Correct | Identity; live counts |
| 6 | labs.json "gauge invariance (0/576 err)" | Caveat | Cannot fail: each g_i enters every plaquette twice. "0 Plaquettes Moved ✓" is typed (true) |
| 7 | Live DPLL; P(SAT) falls around α≈4.27 | Correct | Page solver agrees with brute force on 4,000 small formulas; N=36: P(SAT) 65% at 4.25 (finite size) |
| 8 | labs.json "4.3× peak at α_c≈4.27" | **Wrong** | Mean nodes peak/baseline is 2.3× (vs α=2) or 3.1× (vs α=3). 4.3× matches only 90th-percentile at α=4.10 over the lowest row, α=3 |
| 9 | "search explodes", "mountain", "NP-HARD PEAK" | Caveat | At N=36 mean nodes go 12 → 27 → 16: a factor of about 2. The regime label is a threshold on α |
| 10 | "NP-Hardness = Spin-Glass Freezing"; clusters shatter "right at" the cliff | Caveat | NP-hardness is worst-case; clustering sets in below α_c, about 3.86 (from memory) |
| 11 | Script docstring: WalkSAT jamming; N=28, 80 formulas | **Wrong** | No WalkSAT in the file; code uses N=44, 40 formulas. No assertions |

Checks: `python3 checks/lab58_sk.py`, `node checks/lab58_page.js`, `node checks/lab58_dpll_exact.js`.

## Lab 61: llm_interp_viz.html / llm_interp_lab.py. Caveats (borderline)

Would be Materially wrong if the explanatory cards (claims 3 and 5) count as headline claims.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | RoPE relative-shift invariance; kernel K(Δ) formula; live pill and dials | Correct | Orthogonality of rotations; computed |
| 2 | Raising the base extends coherent range | Caveat | Seen up to Δ=4,096; the "128K+" and "1M Context" button labels are not demonstrated |
| 3 | "slow clock hands wrap past 90° around Δ ≈ 2,000 (K(Δ) turns negative!)" | **Wrong** | Slowest clock at Δ=2,000 is at 15°; it reaches 90° at Δ≈11,800. K(2000)=+0.02; K first goes negative at 725 from the mid bands |
| 4 | Induction head copies [B] 100%, 99.9% | Caveat | Weights are set by hand, so copying is by construction; not said |
| 5 | Ablated: "copying collapses to random chance!" | **Wrong** | Page: 24% top-1 and mean P(B) 15.5% vs chance 8.3%; one browser sample showed "Top-1 = C ✓ 30.5%" while ablated. Script: 19% vs 6.25% |
| 6 | labs.json "collapses to 19% ablated" | Correct | Script output |
| 7 | Page SAE recovers 8/8; "12 arrows onto all 8 rays" | Correct | 300/300 runs, no atom off a ray |
| 8 | What the SAE demonstrates | Caveat | Each sample has exactly one feature and k=1, so it is clustering on 8 rays. "Untrained Random Init" already scores 5.4/8 "recovered", cos 0.946, R² 0.90 on average |
| 9 | "Bright Diagonal = Monosemantic" | Caveat | Columns are chosen as each feature's best atom, so the diagonal is bright by construction (also untrained) |
| 10 | labs.json "Top-K SAE recovers 16/16 (mean cos 0.9914)" | Caveat | Seed 137 as run. Nine seeds give 16, 16, 8, 16, 14, 9, 11, 14, 10 of 16: 16/16 in 3 of 9 |
| 11 | Script docstring: R² > 0.98, ablation ~6% | **Wrong** | Its output: R² 0.909, ablated 19%. No assertions |

Checks: `node checks/lab61_page.js`, `python3 -B checks/lab61_sae_seeds.py`.

## Lab 62: scaling_eos_viz.html / scaling_eos_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | "Halve η Live … λ_max immediately climb to the new 4/η ceiling" | **Wrong** | η 0.2→0.1 at step 70: λ 10.64 → 10.76 after 12 steps → 14.3 after 750, ceiling 20. At step 150: 13.0; at step 300: 11.0. Browser, step 80: 10.52 → 10.69 → 14.19 |
| 2 | "λ_max hits 2/η, then rides right along the wall" | **Wrong** at 2 of 3 buttons | Steps 362-720: η=0.2 1.02× wall; η=0.125 0.87× (13.8 of 16); η=0.1 0.81× (peaks 26, ends 15.6 of 20) |
| 3 | Badge "PROGRESSIVE SHARPENING (CLIMBING TO 2/η)" | **Wrong** | Shown for any ratio < 0.88, including η=0.1 at step 720 while λ has been falling for hundreds of steps |
| 4 | Live top Hessian eigenvalue | Correct | Page power iteration matches a full Jacobi eigensolve (≤0.8%) |
| 5 | labs.json "λ_max≈2/η (0.989× wall) + 1.61× LR-drop jump" | Caveat | 0.989 is the better of two rates (other 0.972), one seed, not the page's. The jump reaches only 0.86× of the new wall. The script's own assertions fail for 6 of 9 seeds |
| 6 | Chinchilla optimum, 72.3B × 1.33T at 5.76e23, ~20 tok/param, ΔL values | Correct | Own brute-force minimum: 72.25B, 1.329T, 1.9744. Page slider lands at 5.75e23 and shows 72.21B. Fit constants from memory (Besiroglu et al.) |
| 7 | "Llama-3 Overtrain (0.25× N)" | Caveat | A label for a 4×-smaller model; not Llama-3's actual allocation (from memory) |
| 8 | Ridgeless risk σ²/(1−γ), r²(1−1/γ)+…; ridge curve formula | Correct | Own Monte Carlo matches at γ=0.5, 0.98, 2.0 |
| 9 | "Run Fresh SVD Monte Carlo", "Live Empirical SVD Trials" | Caveat | No SVD: normal equations by Gaussian elimination, N=36, 14 trials; points above 5.5 are not drawn |
| 10 | labs.json "21.4× ridge suppression"; script prints it as γ=0.98 | Caveat | Both numbers come from the γ=1.02 row (the max over both). Theory at 0.98 is 18.3× (page shows 18.3×); other seeds give 19-30× |
| 11 | labs.json "Marchenko–Pastur Double Descent (1.50% error)" | Caveat | The average excludes \|γ−1\|<0.12 (γ=0.90, 0.98, 1.02; the last two miss by 18-19%); the exclusion is stated in the script output, not in the claim |

Checks: `node checks/lab62_page.js`, `python3 -B checks/lab62_seeds.py`, `python3 -B checks/independent_numbers.py`.

---

## Limits / not checked

- Browser pass at one small pane size (800×600) in the dark theme. Light theme, phone width and long-running
  Sweep animations not checked. Canvases were clicked at three points each. Screenshots covered only some tabs.
- The sweep's error and coordinate hooks were installed after load; load errors were checked separately from the console.
- Only `labs.json` was checked for app claims; `app.js` card text and `data/centennial_atlas.json` were not.
- Citations and literature values marked "from memory" were not looked up: Deligne's medal year, Chinchilla re-fit
  constants, three-coupling RG values, 2D EA phase diagram, 3-SAT clustering threshold, Sato-Tate attribution,
  Llama-3 training allocation, BPT/Bardeen formulas (the latter two also re-solved numerically).
- Lab 56 tests equatorial orbits only, which is what the lab uses. It does not argue that no Penrose split gives these
  gains, only that the particular orbits shown do not exist as described.
- Lab 62 page results are for the page's one fixed initialisation; other initialisations of the page model were not run.
- Monte Carlo figures for pages that use `Math.random` will vary slightly between runs.
- No packages or models were needed or installed.
- One early check run wrote a temporary JSON file to the system temp folder; it was deleted and the script changed to use a pipe.

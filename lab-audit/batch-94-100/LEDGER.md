# Audit ledger: labs 94, 95, 98, 99, 100 (audit only, no project file modified)

Verdicts: Correct / Caveat (true only with a qualification the page does not give) / Wrong / Unverified.
Overall: Sound / Caveats / Materially wrong.

Audited a scratch copy of `~/Desktop/neonantigrav`. The five pages and five scripts are byte-identical to the
copies in `~/Documents/neonantigrav`.

Check scripts are in `checks/`. Run them from `~/Documents/neonantigrav`; `ROOT` is the project to read
(`.` or a scratch copy). None writes to the project.

## Summary

| Lab | Page | Overall | Headline finding |
|---|---|---|---|
| 94 | penrose_hawking_horizons | **Materially wrong** | "Approx Radius r" readout is not r (white hole always "2.00 M"); three diagram checkboxes throw `drawTab0 is not defined` |
| 95 | schwinger_unruh_casimir | Caveats (borderline) | Headline numbers right; the Dirac-sea picture sends the electron *along* the labelled E field, at a hand-set pair rate |
| 98 | ricci_flow_perelman | **Materially wrong** (borderline) | "Perelman surgery" *raises* peak curvature (136 → 433 on the page, 181 → 543 in the script) |
| 99 | flow_matching_world_model | **Materially wrong** | The "learned world models" are two hand-written pendulum formulas; probe R² is a constant; 1-step "Reflow" does not land on the ring |
| 100 | centennial_circumloop | **Materially wrong** | "Re-Run Live Self-Referential Audit" only increments a counter; "102/102 proofs verified" means the files exist |

**Totals (this batch):** Sound 0, Caveats 1 (95), Materially wrong 4 (94, 98, 99, 100). Borderline: 95, 98.

---

## Lab 94: penrose_hawking_horizons_viz.html / penrose_hawking_horizons_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Conformal map, "every light ray locked at exact 45°" | Caveat | Metric identity is right for **radial** rays only; not said |
| 2 | Kruskal diagram: four regions, constant-r curves, r=0 at T_P=±π/2, region III unreachable from I | Correct | Mapping and corners re-derived by hand |
| 3 | Readout "Approx Radius r" | **Wrong** | Page uses 2(1−uv) inside and 2+2.5 ln(1−uv) outside, not the inversion r=2M[1+W(−uv/e)]. Default point: 3.17 M shown, true 2.37 M. Near i⁰: 14.7 vs 8.0. Near singularity: 0.29 vs 0.92. Everywhere in the white hole: "2.00 M" although r<2M there (1.50 at the point tried) |
| 4 | Checkboxes "r / t Grid", "Infalling Pulses", "Past Cone" | **Wrong** | Inline `onchange="drawTab0()"` but `drawTab0` is private to the script's closure: ReferenceError on every click, canvas unchanged. (Grid also draws no constant-t curves in Schwarzschild) |
| 5 | "Click any event P to fire … future & past light cones" | Caveat | Evaporating and Minkowski diagrams draw the future cone only |
| 6 | Evaporating diagram, "Hawking Rays → ℐ⁺" | **Wrong** (picture) | 3 of 4 rays run past future null infinity (x+t = 1.65, 1.81, 1.97 against the edge at 1.6), outside the spacetime |
| 7 | Evaporating diagram readouts for a clicked point | Caveat | P can be placed outside the diagram (left of the post-evaporation r=0 axis) and reads "Post-Evap Flat, YES (to ℐ⁺)" |
| 8 | r₀=6M: τ_hor=14.83M, τ_sing=16.32M, 1.50M inside | Correct | Cycloid: 14.826921, 16.324194 |
| 9 | Pill "τ_hor = 14.83M · τ_sing = 16.32M" on the infall tab | **Wrong** (off r₀=6) | Static text for slider r₀=3…10; true values 3.99/5.77 at r₀=3, 33.70/35.12 at r₀=10 |
| 10 | Legend "Clock Rate dτ/dt = √(1−2M/r)" beside the falling astronaut | **Wrong** | That is a static observer. The infaller's rate is (1−2M/r)/√(1−2M/r₀): at r=3M 0.408, not 0.577; at 2.1M 0.058, not 0.218 |
| 11 | Distant time t readout and curve; "Jump to r = 2M" | Caveat | Midpoint sum runs 0.08M low; curve stops near r=2.05; "∞" also shown inside the horizon; the button labelled "r = 2M" lands at 1.96–2.06 M (1.98 at default) |
| 12 | "t ~ −2M ln(r/2M−1)", redshift e^(κt), κ=1/4M | Correct | Standard; script's log-divergence integral reruns |
| 13 | M(t), S_BH(t), T_H∝1/M, T_H=ħc³/8πGMk_B, Wien 2.821 | Correct | Textbook (greybody factors ignored) |
| 14 | "Exact Page Time 1−1/(2√2)=64.64%" | Caveat | Exact for S_BH=S₀/2, which is the Page time only if radiation entropy equals the entropy the hole loses. With Page's emission factor β≈1.485 it is 53.8% (β and 2013 figure cited from memory) |
| 15 | Pill "S_BH = 50.0% S₀" | **Wrong** | Shown whenever \|f−0.6464\|<0.02: at 63.0% the KPI beside it reads 51.5%, at 66.5% S_BH is 48.2% |
| 16 | "Post-Page island phase · information returning" | Caveat | No island or entropy calculation; the curve is min(S, 1−S) typed in |
| 17 | labs.json figures | Caveat | Reproduce, but several are identities: the "45° null err 0.00e+00" is x/x (dU is atan(u)−atan(u)); first law is two typed expressions multiplied; "RK4 err 1.07e−14" is the singularity integral (horizon: 2.13e-14) |
| 18 | Script: "verifies non-traversability" | **Wrong** (as a test) | Asserts x0 + (−x0+1e-6) > 0; cannot fail |
| 19 | Script docstring "tau_hor = 14.374646" | **Wrong** | The same script prints 14.826921 |

Tally: Correct 4, Caveat 7, Wrong 8.
Check: `python3 lab-audit/batch-94-100/checks/lab94_horizons.py`; browser console errors from `checks/browser_sweep.js`.

## Lab 95: schwinger_unruh_casimir_viz.html / schwinger_unruh_casimir_lab.py. Caveats (borderline)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | E_c=1.32×10¹⁸ V/m, Γ∝e^(−πE_c/E), WKB action πE_c/E | Correct | Recomputed (E² prefactor omitted in the header) |
| 2 | Readouts e^(−πE_c/E), multi-instanton %, L/λ_C=2E_c/E | Correct | Formulas match |
| 3 | Plot "log₁₀ Γ(E)" | **Wrong** | Plots Σ n⁻²e^(−nπE_c/E) without E². Between E/E_c=0.1 and 2 the missing factor is 400 |
| 4 | Dirac-sea picture, "Position x along Electric Field E →", electron flies right | **Wrong** | Bands are ±mc²−eEx, so the electron (charge −e) accelerates toward +x. In a field pointing +x it must go toward −x |
| 5 | Drawn barrier width | Caveat | Slope is 0.25+0.72x pixels, not ∝E: width shrinks 298→57 px (5×) while the label goes 20→1 λ_C (20×) |
| 6 | Animated pairs | **Wrong** | Spawn rate is typed (0.015 or 0.06+0.22x). At 0.25 E_c pairs appear 41% as often as at E_c; the physical ratio is 5e-6. At the "Sub-Critical 0.10" preset 5% against 5e-15 |
| 7 | "E = E_c (Magnetar)" | **Wrong** | Magnetars are known for super-critical *magnetic* fields, which alone do not make Schwinger pairs; not electric fields ≈E_c (from memory) |
| 8 | "every perturbative Feynman diagram order is identically zero"; "once eE·λ_C ~ 2mc²"; "boils into plasma" | Caveat | True of the pair rate only (the Euler–Heisenberg real part has nonzero orders); there is no threshold field; no back-reaction or plasma is computed |
| 9 | T_U=a/2π, n̄(ω), wedge entropy curve, 1 K ↔ 2.47×10²⁰ m/s² | Correct | Recomputed (entropy is in bits, unlabelled) |
| 10 | Accelerated hyperbola x²−t²=1/a² drawn | **Wrong** (at a<0.443) | Apex 1/a falls outside the clip box: at the slider minimum a=0.40 no hyperbola is drawn |
| 11 | "\|α\|²−\|β\|² = 1.000000 ✓"; "T_U(κ)=T_H, err 0.00" | Caveat | First is static text; both are algebraic identities. Script sets α²=n+1, β²=n and then "checks" α²−β²=1 |
| 12 | Casimir P=−π²ħc/240d⁴, E/A, chart, mirrors/arrows, 13.0 Pa at 100 nm | Correct | 13.001 Pa; 1.2831 atm at 10 nm |
| 13 | "real measurable … −1.28 atm at 10 nm" | Caveat | Ideal mirrors only. Lifshitz with a gold-like plasma frequency (9 eV, from memory) gives 0.079× at 10 nm (0.10 atm) and 0.44× at 100 nm (5.8 Pa) |
| 14 | ζ(−1)=−1/12, ζ(−3)=+1/120 heat-kernel, "(4e−13)" | Correct | Script reruns; KPI strings are typed from it |

Tally: Correct 5, Caveat 4, Wrong 5.
**Borderline:** graded Caveats because E_c, T_U, the Casimir pressure and the on-screen suppression readouts are right.
It would be Materially wrong if the animated Dirac-sea picture (claims 4 and 6, the first thing on the page) counts as a
headline result.
Check: `python3 lab-audit/batch-94-100/checks/lab95_vacuum.py`.

## Lab 98: ricci_flow_perelman_viz.html / ricci_flow_perelman_lab.py. Materially wrong (borderline)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | 2D flow ∂u/∂t=K̄−K rounds the sphere; area conserved | Correct | Own finite-volume solver: script peanut K∈[−4.14,2.48] → [0.99999,1.00002] |
| 2 | "σ_K collapses by 234,000×" under the live panel; labs.json K range | Caveat | Those are the script's initial shape (0.55, −0.16, 0.05). The page uses 0.52, −0.14, 0.04: K∈[−3.39,2.32]; own run 2.2e5× at t=3 |
| 3 | "Gauss–Bonnet ∫K dA/4π" live, 8.88e−16 | Caveat | Holds identically in the discretisation (∫Δu=0); tests nothing about the flow |
| 4 | "UNIFORM ROUND S² (K ≡ 1.000)" | Caveat | Appears when σ<0.01, with K still [0.99,1.02] (peanut), [0.97,1.01] (octupole) |
| 5 | Drawn surface of revolution | Caveat | Many presets are not embeddable; the page clamps dz: 5–36 of 47 meridian segments have the wrong length |
| 6 | Round S³ follows R(t)=√(1−4t) | Correct | Page error 4.6e-14 at t=0.247 |
| 7 | Thin dumbbell neck pinches, R blows up; fat peanut survives and rounds | Correct | Script at 96/128/192 points: t=0.0922/0.0944/0.0947, R at neck 181/185/182. Fat preset ends at roundness 0.988 |
| 8 | "Surgery snips & caps" the singularity; "SURGERY DONE … ✓" | **Wrong** | Page: peak R 136.5 → **432.5** on the surgery step (141 → 433 with auto-surgery off); the plotted R_max jumps vertically up. The spike is at the new cap's tip |
| 9 | "Two disconnected round S³ spheres · 2 smooth S³ caps" | **Wrong** | One lobe is computed and drawn twice (mirrored); at surgery it is spindle-shaped (roundness 0.93) with a sharp tip (R=432 beside R=2.6) |
| 10 | "ε-neck excised"; the ✂ button | **Wrong** | Cut is a fixed grid index (ψ=0.148 there, neck 0.094), whatever the geometry. At t=0, even on the fat peanut with no neck singularity, it reports "SURGERY DONE · 2 × S³ ✓" |
| 11 | "canonical neighborhood theorem guarantees every high-curvature neck … capped into two smooth round S³ spheres" | **Wrong** | The theorem classifies high-curvature neighbourhoods as necks, caps or closed components; surgery does not produce round spheres (from memory) |
| 12 | ℱ and 𝒲 increase; monotonicity formula | Correct | Page curves computed live and monotone (ℱ 1.80→3.85, 𝒲 −0.405→−0.125). The identity itself not tested |
| 13 | "proving Hamilton's No Local Collapsing theorem" | **Wrong** | No local collapsing is Perelman's theorem; Hamilton had conjectured a form of it (from memory) |
| 14 | Discrete flow reaches K̄=2πχ/V on χ=+2, 0, −2 | Correct | Page engine: ≤2.1e-15, ΣK/2π=χ, no degenerate triangles |
| 15 | "uniformizes every surface topology"; "Hyperbolic Genus-2" | Caveat | Three small meshes; on sphere and torus the answer is the undistorted equilateral mesh (u returns to 0). Genus 2 is a flat cone metric, not hyperbolic |
| 16 | labs.json "R_neck=181.3 → surgery cap (R→25.4, roundness 1.027)" | **Wrong** | 25.4 is at the middle of a *different* domain, 0.06 time units later. Immediately after the script's surgery, peak R is 542.9 (was 180.7) |
| 17 | Script docstring "producing two smooth round spheres" | **Wrong** | Only the left lobe is built and evolved |

Tally: Correct 5, Caveat 5, Wrong 7.
**Borderline:** the 2D, entropy and discrete parts hold. If the 3D surgery panel were labelled a schematic that makes no
claim to lower curvature (and the claim 13 attribution fixed), the lab would be Caveats.
Checks: `node lab-audit/batch-94-100/checks/lab98_page.js ROOT`, `node lab-audit/batch-94-100/checks/lab98_surgery.js ROOT`,
`python3 lab-audit/batch-94-100/checks/lab98_script_surgery.py ROOT`, `python3 lab-audit/batch-94-100/checks/lab98_flow2d.py`, `node lab-audit/batch-94-100/checks/lab98_embed.js ROOT`.

## Lab 99: flow_matching_world_model_viz.html / flow_matching_world_model_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Closed-form marginal velocity satisfies continuity | Correct | Matches own Monte-Carlo E[X₁−X₀\|X_t] |
| 2 | 1-Rectify transport cost −69.2% | Correct | Own integration: −70.2% (own sample) |
| 3 | "2-Rectify 47.9× straighter" | Caveat | The "reflow" is a kernel fit that misses the target: at 50 steps mean distance to a mode is 0.566 (a true sample: 0.276; exact flow and VP: 0.280); 63% of points within 3σ |
| 4 | "6.3× sharper at NFE=4 vs VP-DDPM" | **Wrong** | 6.3× is discretisation error against each method's *own* endpoint. Sample quality at 4 steps: 0.620 vs VP 0.734 (1.2×), and 1-Rectified, 0.333, beats both |
| 5 | "even a single Euler jump lands straight on the target ring"; "razor-sharp 1-to-4-step transport rays" | **Wrong** | Page, ring, 1 step: mean distance to nearest mode 1.23 (ring radius 3, mode σ 0.22); screenshot is a diffuse cloud. At 40 steps still 0.91 against 0.27 for the other two methods |
| 6 | Live S(Z), NFE error, cost KPIs | Caveat | Computed as labelled. Card's "85.1×" is the script's; live ratio on the ring is 55× (4.005/0.073). The lower reflow cost (2.06 vs 3.35) comes partly from not reaching the modes |
| 7 | Script "1-step Euler mode error 3.0→0.79 (3.8×)" | Caveat | 3.0 is automatic: one step of the exact flow sends every point to the ring's centre |
| 8 | "Gaussian OT 1-step err 6.28e−16" | Caveat | Identity for a straight-line flow evaluated at t=0 |
| 9 | World model "learns H_θ(q,p)" from noisy data; slider "Training Obs Noise σ" | **Wrong** | Nothing is trained. `rhsHNN` and `rhsStdODE` are two typed formulas; σ only scales their coefficients |
| 10 | "ΔE … (N× BETTER!)", "catastrophic exponential energy spiral" | **Wrong** | The ODE's formula contains an anti-damping term γp(0.65+0.35 cos q)>0, so the leak is written in. The ratio runs from about 8× to over 10⁷ with preset, σ and waiting time |
| 11 | "Linear Probe R² 1.0000 ✓", "W_probe·h = (q,p)" | **Wrong** | Constant string; no probe is fitted, the panel plots (q,p) directly. In the script the target is an exact linear function of the input: random noise also gives R²=1.000000000000 |
| 12 | labs.json/docstring: trained "on observations in an entangled latent basis" | **Wrong** | Both models are ridge-fitted on (q,p) itself; the mixing matrix appears only in the probe |
| 13 | "25.9× lower energy drift" than unconstrained | Caveat | Seed 77 only. Seeds 0–9: 3.6× to 47×, median 14×. "Neural ODE" is a linear fit in 64 radial basis functions |
| 14 | "internalize exact energy conservation"; learned-H corr 0.999914 | Caveat | An HNN conserves its learned H_θ, not the true energy (script drift 0.025); correlation is on training points |
| 15 | div f_H ≡ 0 | Correct | By construction of J∇H |
| 16 | Adjoint gradient (38 params), reconstruction, change of variables | Correct | Own network and solver: 3.8e-9, 4.1e-13, 3.4e-10 |
| 17 | Tab 3 live errors and "Neural ODE" presets | Caveat | Errors are really computed; "Swirl", "Squeeze", "Divergence-Free" are typed analytic fields, not networks (only "New Weights" is); "✓" is appended whatever the value |

Tally: Correct 4, Caveat 7, Wrong 6.
Checks: `python3 lab-audit/batch-94-100/checks/lab99_script.py ROOT` (imports the project script for parts c, d),
`node lab-audit/batch-94-100/checks/lab99_page.js ROOT`, `python3 lab-audit/batch-94-100/checks/lab99_independent.py`.

## Lab 100: centennial_circumloop_viz.html / centennial_circumloop_lab.py. Materially wrong

Checked against `data/`, `labs/`, `proofs/` only.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | 100 labs, 102 Python files, 494 bridges, 558 edges | Correct | 99 of the scripts belong to labs (labs 1 and 2 share one); the other 3 are two atlas utilities and `test_geo_attn.py` |
| 2 | 0 missing files, 0 external URLs | Correct | Own scan of `labs/` |
| 3 | "102/102 proofs verified", "SELF-AUDIT PASSED ✓" | **Wrong** | The script checks that files exist and hashes them; it runs none. 55 of 102 contain no `assert` or `raise` at all |
| 4 | "⚡ Re-Run Live Self-Referential Audit"; "run the live SHA-256 Proof Compiler"; "Lab #100 compiles, diagonalizes, verifies" | **Wrong** | The button runs `auditRuns++` and reprints the stored JSON: 0 fetches, no hashing; only "[PASS #n]" changes. The page computes none of the audit |
| 5 | SHA-256 manifest root, proofs root, seal 14b9b66e9c3d3bc6 | Correct | Recomputed from today's files: all match (the seal covers no HTML file) |
| 6 | λ₂=0.28488, 534 triangles, Forman [−27,+4], mean path 2.275, diameter 4, d_s(1)=1.799, PageRank and heat-kernel errors | Correct | Own recomputation; project script reproduces `centennial_atlas.json` byte for byte |
| 7 | "+90.5% vs 50-lab" and the 50→100 λ₂ chart | Unverified | Seven values are typed constants. Neither obvious rebuild from current files gives them at 50 labs (0.129 or 0.176 vs 0.14955), 60, 70, 88 or 92; the earlier graphs are not in the project snapshot read |
| 8 | "Cheeger: … h=0.2204 ✓" | **Wrong** | 0.2204 is a sweep-cut upper bound, not h(G): a cut with 0.2058 exists. The inequality shown does hold. (One KPI does say "h_sweep") |
| 9 | "⟨r⟩=0.5377 (GOE 0.531!)" | Caveat | 97 ratios, standard error 0.025; random graphs with the same degrees give 0.46–0.57 (mean 0.525) |
| 10 | "across 550+ cross-domain bridges" | **Wrong** | 494 bridges, of which 314 join different constellations; 558 is all edges including 100 ring edges added by the script |
| 11 | "8×8 Constellation Bridge Matrix" | Caveat | Includes those ring edges (diagonal sum 244 + off-diagonal 314 = 558) |
| 12 | "unique Penta-Spine Circumpunct Node" | Caveat | True of the tags in `labs.json`, which are typed by hand; the script then asserts it |
| 13 | Lab 100 bridges all 8 constellations; 5×5 spine matrix | Correct | Degree 13, 8/8; matrix matches |
| 14 | "Heat-Kernel Diffusion Pulse e⁻ᵗᴸ" | Caveat | A lazy random walk (step 0.22), not the exponential of L_sym; close at long times (TV 1e-4 after 85 steps, 0.047 after 5) |
| 15 | "Selected Star & Verified Proof Inspector" | **Wrong** | Shows each lab's `labs.json` string as verified; nothing checks them. E.g. it presents lab 99's R²=1 (true by construction) and lab 98's surgery figures |
| 16 | Script docstring "strict spectral entropy growth" | **Wrong** | The script asserts, and prints, that it decreases |

Tally: Correct 5, Caveat 4, Wrong 6, Unverified 1.
Check: `python3 lab-audit/batch-94-100/checks/lab100_atlas.py ROOT`.

---

## Claim totals

| Lab | Correct | Caveat | Wrong | Unverified |
|---|---:|---:|---:|---:|
| 94 | 4 | 7 | 8 | 0 |
| 95 | 5 | 4 | 5 | 0 |
| 98 | 5 | 5 | 7 | 0 |
| 99 | 4 | 7 | 6 | 0 |
| 100 | 5 | 4 | 6 | 1 |
| All | 23 | 27 | 32 | 1 |

## Browser pass

Served the scratch copy on `127.0.0.1:8881` (server stopped afterwards), dark theme, and ran
`checks/browser_sweep.js`: every button, every slider at both ends, checkboxes twice, a few canvas clicks, scan for
`NaN`/`undefined`/`Infinity`, non-finite canvas coordinates.

| Lab | Script errors | Bad text | Non-finite draws |
|---|---|---|---|
| 94 | 6 × `drawTab0 is not defined` | none | none |
| 95, 98, 99, 100 | none | none | none |

## Limits / not checked

- Light theme not exercised. No audio was played. Dragging and exact click targeting were only spot-tried.
- Screenshots were taken for selected views, not every tab, preset or slider position. Lab 100's mandala, eigenmap
  and 3D layouts were not inspected visually, nor the clickability of each star.
- Literature figures are from memory and unverified here: Page's β and 53.8% (94), magnetars and gold plasma
  frequency (95), canonical neighbourhood and no-local-collapsing attribution (98).
- Lab 98: the ℱ/𝒲 derivative identities and the Gaussian-soliton figure were not independently recomputed (the
  latter is a trivial quadrature). The 3D flow was checked by changing the script's resolution, not with a second
  solver (an attempted finite-difference solver was too slow and was dropped).
- Lab 99: the parts (c), (d) of `lab99_script.py` reuse project functions by design (seed and endpoint study).
- Lab 100: the other 101 Python scripts were not run, so how many pass is unknown. The lab 100 script was run in a
  separate scratch copy only (it writes `data/centennial_atlas.json`). Historical milestone graphs not reconstructed.
- `ERRATA.md`, `errata/`, reviews and other sessions' notes were not read.

# Audit ledger: labs 26, 27, 29-33 (audit only, nothing in the project modified)

Verdicts: Correct / Caveat (true only with a qualification the page does not give) / Wrong / Unverified.
Overall: Sound / Caveats / Materially wrong (at least one headline claim or on-screen number a user would
take away is false; other parts may hold).

Audited on a scratch copy of `~/Desktop/neonantigrav`. Scripts in `checks/` run from the root of a copy of the
project, e.g. `cd <copy> && python3 /Users/m/Documents/neonantigrav/lab-audit/batch-26-33/checks/<name>.py`
(`.js` with `node`). The `.js` checks that say "page's own code" load the page's inline script, with a stub
DOM (`checks/load_page.js`) or by slicing out the stepper, and run it headlessly. On-screen seconds assume 60 frames per second.

## Summary

| Lab | Page | Overall | Headline |
|---|---|---|---|
| 26 | criticality_edge | **Materially wrong** (borderline) | "8.3× at T_c" comes from a 24×24 run whose peak is at T=2.36; λ=+0.04 shown at r∞, where λ=0 |
| 27 | quantum_drum | **Materially wrong** (borderline) | "Circle (Integrable)" billiard loses its conserved angular momentum and ends as a diameter orbit |
| 29 | threebody_lorenz | **Materially wrong** | "+3% Chaos" orbit is regular and bound; the break-up comes from an added softening term |
| 30 | vortex_pendulum | **Materially wrong** | Vortex stepper is broken (dipole collapses, merger is an artifact); "E drift 10⁻⁹" is the non-chaotic run |
| 31 | soliton_fput | Caveats | Headline numbers reproduce; static text, under-resolved cosine preset |
| 32 | game_evolution | **Materially wrong** | Default view falls to 0% cooperation under "Space rescues cooperation (31% …)" |
| 33 | kapitza_paul | **Materially wrong** (borderline) | Ion leaves the trap and vanishes while the status says "Trapped (q < .908)" |

**Totals: Sound 0, Caveats 1 (31), Materially wrong 6 (26, 27, 29, 30, 32, 33).**

"Borderline" means the grade rests on one judgement about what a user takes away; the facts are not in doubt.
Each such case says what would change it.

---

## Lab 26: criticality_edge_viz.html / criticality_lab.py. Materially wrong (borderline)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | T_c = 2/ln(1+√2) = 2.269; "Snap T_c" | Correct | Value and button (`temp=TC`; label rounds to 2.27) |
| 2 | Live 64×64 Wolff Ising, \|M\| readout | Correct | Page's own stepper: ⟨\|M\|⟩ = 0.995 / 0.938 / 0.857 at T = 1.3 / 1.9 / 2.12, equal to Onsager. 0.60 at T_c (finite size) |
| 3 | Kramers–Wannier sinh(2βJ)·sinh(2β*J) = 1 | Correct | Standard relation (from memory); self-dual point gives T_c |
| 4 | Footer "Fisher info peaks 8.3× at T_c" | **Wrong** | Typed. 8.25 = the script's max C_v / C_v(T=1.6): 1.9216/0.2328, on **24×24**, with the max at **T=2.36**, not T_c (at 2.27 the ratio is 7.2). The ratio depends on the unstated baseline: exact finite-size (Kaufman) L=24 gives 6.7× from 1.6, 4.9× from 3.1, 17× from 1.3 |
| 5 | labs.json "64×64 … (8.3× Fisher info)" | **Wrong** | The page computes no Fisher information; the script is 24×24. (Exact L=64 happens to give 8.6× against T=1.6, peak at 2.282) |
| 6 | δ → 4.66920 (constant) | Correct | Own Newton solve of superstable orbits to period 512: 4.70894, …, 4.66919, 4.66920 |
| 7 | The script's demonstration of δ → 4.6692 | **Wrong** | Its list is [4.709, 4.681, 4.663, 4.668, **3.808**]. The period-64 bracket (3.56982, 3.56992) does not contain the root 3.5697953, so bisection returns the endpoint. No assertion catches it |
| 8 | "r₁ = 1+√5 = 2φ" | Caveat | That is the *superstable* period-2 parameter. The first bifurcation, the usual r₁, is r=3. Not said |
| 9 | Default readout "r=3.570 · λ=+0.04 (⊙ Edge of Chaos)", also after "Snap Edge r_∞" | **Wrong** | λ(r∞)=0 (own long run −0.001). The readout takes the nearest of 220 columns, r=3.5726, and 64 iterates: it gets +0.04 (−0.08 or −0.02 from other seeds), while that column's converged value is −0.056 (a narrow window) |
| 10 | Dragged λ(r) readout and Chaos/Periodic tag | Caveat | Same lookup. r=3.63 shows −0.43 (true −0.019); r=3.74 shows −0.02 (true −0.11). Tag disagrees with the true sign at 10 of 576 positions |
| 11 | "Hopfield CFT (c = ½)" | Unverified | c=½ is the textbook value for critical 2D Ising (from memory). Nothing measures it, and there is no Hopfield network on the page |
| 12 | "Frozen Order / ⊙ Critical CFT / Thermal Noise" | Caveat | Set from the slider alone: "Critical" for all T in 2.13-2.41; does not update while paused (reads "Critical CFT" at T=1.30 and 3.50) |

Borderline because: if the 8.3× footer and the +0.04 readout count as wording or sampling error, this is Caveats.
Check: `checks/lab26_ising_feigenbaum.py`, `checks/lab26_page.js`.

## Lab 27: quantum_drum_viz.html / quantum_drum_lab.py. Materially wrong (borderline)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Bessel zeros table and J_m(j r)cos mθ modes | Correct | Table matches scipy to 5e-6; page's 40-step J_m to 4e-4 |
| 2 | "f = … f₀" = j_mn / j_01 | Correct | Ideal membrane |
| 3 | Bright "Chladni nodal lines" | Caveat | Membrane, not a Chladni plate. Every pixel with \|v\|<0.055 is painted as nodal, so high m gets a solid central disk (radius 0.37 at m=7, n=1) where the true node is a point |
| 4 | "Pluck" plays the mode frequency | Unverified | Code reads as a 165 Hz-based sine; audio was stubbed, not heard |
| 5 | Sinai twin rays diverge | Correct | Page stepper: Δr 0.018 at 1 s, 0.50 at 5 s, 1.14 at 10 s |
| 6 | "Circle (Integrable)" billiard | **Wrong** | A circle billiard conserves \|L\|. Page's: 0.243 → 0.193 (30 s) → 0.149 (60 s) → 0.087 (120 s) → 0.009 (300 s) → 0.0001: the orbit collapses onto a diameter and enters the forbidden inner disk. Cause: each bounce rescales the position to r=0.994 from r≥0.995, multiplying \|L\| by <1. Twin separation does stay small (≤0.015) |
| 7 | Footer circle ⟨r⟩=0.395, P(s<.25)=20.1% | Correct | Script reproduces (⟨r⟩ 0.385-0.405 across windows). Typed into the page. Poisson theory 0.386 / 22.1% |
| 8 | Footer "Sinai □−⊙ … ⟨r⟩=0.543 (4.9%)" | Caveat | Typed; computed for scatterer **r=0.42**, page draws **0.38**. Same pipeline at 0.38: 0.555 / 2.5% (84-grid), 0.512 / 4.1% (200-grid). At 0.38 with wider windows it returns to about 0.53 / 4.5%, so the GOE conclusion holds; the digits do not belong to the drawn billiard. GOE theory 0.531 / 4.8% |
| 9 | Live readout "Δr = … · GOE ⟨r⟩=0.543" | Caveat | Δr is live; ⟨r⟩ is a static string unrelated to the rays |
| 10 | labs.json "Poisson → GOE repulsion transition" | Caveat | Two separate endpoint spectra; no transition is computed or shown |
| 11 | Script | Caveat | No assertions. Disk set is all m≥0 levels; Sinai set is a 1/8 wedge |

Borderline because: if a numerically leaking integrable billiard that still shows no twin divergence counts as a
caveat, this is Caveats.
Check: `checks/lab27_billiard.js`, `checks/lab27_drum.py`.

## Lab 29: threebody_lorenz_viz.html / threebody_lorenz_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Figure-8 initial conditions, T=6.3259 | Correct | Own DOP853: closes to 5e-8. (Existence proof Chenciner–Montgomery; digits usually credited to Simó: from memory) |
| 2 | Footer "closure err = 3×10⁻⁶" | Caveat | Reproduces, but it is the script's Verlet truncation error at dt=T/6000 (position only), not the orbit's or the page's |
| 3 | "Symplectic"; E, L readout on the figure-8 | Correct | Velocity-Verlet; E=−1.287 constant to 3 d.p. over t=400 |
| 4 | "Perturb (+3% Chaos)" | **Wrong** | With the true force, the +3% orbit stays bound (max separation 2.09 to t=400) and is regular: Lyapunov estimate 0.060/0.023/0.013 at t=100/300/600, the same decay as the unperturbed figure-8. The page adds softening ε²=0.002 in this mode only ("only in chaotic close encounters", but it acts always), and *that* system breaks up (page t≈186, about 2.3 min on screen; accurate integrator with ε²: t≈175) |
| 5 | E readout in that mode | **Wrong** | After break-up it ranges −8.26 to +0.19 for an isolated system. Two causes: readout uses the unsoftened potential, and dt=0.0045 is too coarse for encounters down to 0.006 |
| 6 | "Lagrange △" circular orbit | Caveat | Initial conditions exact, but equal-mass Lagrange is unstable: it deforms by >5% at t≈49 (~36 s) and flies apart, unannounced; E readout then moves (−1.27 to −0.97) |
| 7 | Σλ = −(σ+1+β) = −13.667 | Correct | Trace of the Jacobian |
| 8 | D_KY ≈ 2.06 | Correct | Own t=1000 run: λ = (0.901, −0.004, −14.564), D=2.0616. The script (t=60) prints λ₁=0.834 and D=2.054 |
| 9 | "zero-volume fractal" | Correct | Contracting flow |
| 10 | Lorenz readout "Locked" / "⚡ SPLIT WINGS" | Caveat | Just Δ>8 or not. After first splitting (17.8 s) it says "Locked" 15% of the time; while it says "SPLIT WINGS" both points are on the same wing 47% of the time |

Check: `checks/lab29_threebody_lorenz.py`, `checks/lab29_chaos_button.py`.

## Lab 30: vortex_pendulum_viz.html / vortex_pendulum_lab.py. Materially wrong

Root cause of claims 1-4: `stepFluid` advances each vortex with a "midpoint" step while all the others are held
at their old positions. That is not RK2 and does not conserve the flow's invariants.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | "2D Euler / Navier–Stokes Vortices" | **Wrong** | Softened point vortices with the stepper above; no vorticity field, no viscosity. Σg·r², conserved by the true dynamics, grows 0.98 → 10.3 (merger) and 2.18 → 13.2 (star) in 60 s |
| 2 | "Vortex Merger (2→1 ⊙)", "Inverse Cascade: 2 → 1 ⊙" | **Wrong** | The same kernel integrated correctly does **not** merge: centroid distance 1.04 and cluster radius 0.15 unchanged for 300 s. The page's clusters smear (rms radius 0.15 → 1.40 at 30 s → 2.67 at 300 s). Readout is static |
| 3 | "Self-Propelling Dipole (+/−)" | **Wrong** | The two cores fall onto each other within 1 s (separation 0.68 → 0.000) and stop at x=−1.60 for good. Correct integration keeps 0.680. Seen in the browser |
| 4 | "4-Vortex Kelvin Dance" | **Wrong** | Spreads from radius 0.72 to 1.83 in 60 s; correct integration stays 0.69-0.78 |
| 5 | Footer "center ω jumps 6×" | Caveat | Script's spectral run (not the page): 0.545 → 3.314 at the midpoint, which starts in the gap between vortices. Peak vorticity *falls* 5.79 → 4.21 |
| 6 | "93% energy kept, 28% enstrophy shed" | Caveat | Reproduces and is grid-converged (128²), for the script's ν=0.0025; at ν/10 it is 99% / 6% and three patches remain. Not the page's simulation |
| 7 | "Inverse cascade" (script) | Caveat | ⟨k⟩ 1.485 → 1.348 in a decaying two-vortex merger |
| 8 | Footer "Double pendulum E drift: 10⁻⁹" | **Wrong** | 1e-9 is the script's **low-energy regular** run. The chaotic run the line is about: 1.5e-4 (script), 3.5e-4 (page's dt=0.006): 150,000-350,000× larger |
| 9 | "Chaos split at t ≈ 8.8 s" / 8.82 s | Correct | 8.82 s (>1 rad) for dt from 0.006 to 0.0002; page's 0.8 rad flag at 8.77-8.78 s |
| 10 | Double-pendulum equations | Correct | Match the mass-matrix form to 7e-15 |
| 11 | "Regular (T²)" twins stay together | Correct | Never reach 0.8 rad in 30 s (the T² structure itself not examined) |
| 12 | Δθ readout | Caveat | Differences of unwrapped angles, so it reads tens of radians after flips |

Check: `checks/lab30_page_vortices.js`, `checks/lab30_vortex_pendulum.py`.

## Lab 31: soliton_fput_viz.html / soliton_fput_lab.py. Caveats

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | u_t+6uu_x+u_xxx=0, integrating-factor RK4 | Correct | Signs and stages checked by hand |
| 2 | Elastic collision, amplitudes recovered | Correct | Page stepper: 1.000 and 0.325 after as before |
| 3 | Dashed free flight shows the Hirota shift | Correct | Measured +1.850 / −3.212 against exact +1.832 / −3.213 (periodic box, so shifts accumulate on later passes) |
| 4 | "I₂ conserved (Δ…%)" | Caveat | Computed live, but the word "conserved" is fixed: Δ reaches 0.38% (2-soliton) and 4.0% (cosine) after 10 min |
| 5 | labs.json "I₁ = 0 drift" | Caveat | True by construction: the nonlinear and linear terms never touch the k=0 mode |
| 6 | "Cos→Train: 1965 Zabusky–Kruskal cosine" | Caveat | Effective δ² = 2.2e-4 and cosine offset 0.42(1+cos), not ZK's 4.84e-4 with cos πx (ZK values from memory). 128 points under-resolve it: against a converged 512-point run, max error 0.19 at t=10, 0.26 at t=22, 0.76 at t=40 (peak ≈1.4), i.e. about 20 s on screen. A train still appears |
| 7 | "Mode 1 bleeds to 6% … back to 99.1%" (α=0.25); labs.json 6.27% → 99.12% | Correct | Page stepper 6.2% (t=664) → 99.1% (t=1112); own DOP853 6.30% → 99.13% |
| 8 | "1955 FPUT-α Chain" | Caveat | 16 masses, amplitude 3; the best-known 1955 figure used 32 (from memory). The script's docstring says "32-Mass" and ">97%" while running N=16 |
| 9 | That subtitle while the α slider moves | Caveat | Static: at α=0 mode 1 stays at 100%; at α=0.10 it bottoms at 14.8% and reaches only 31% between t=450 and 1300 |

Check: `checks/lab31_soliton_fput.js`, `checks/lab31_independent.py`.

## Lab 32: game_evolution_viz.html / game_evolution_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | ε=0 conserves H = xyz; labs.json "to 1.43e-13" | Correct | Identity holds analytically; script reproduces 1.427e-13; page stepper 1.6e-11 over 60 s |
| 2 | "In" converges to Nash, "Out" to the edges | Correct | Page stepper. (Frequencies are floored at 1e-5, so "Out" cannot approach the heteroclinic cycle closer) |
| 3 | H readout | Correct | Live, for the blue orbit only |
| 4 | "Space rescues cooperation (31% at b=1.85 vs 0% well-mixed)" over the **default** view (⊙ Carpet, b=1.85) | **Wrong** (on screen) | The default single-defector start reaches **Coop: 0%** at generation 33 and stays there; panel turns solid red. Seen in the browser. The 31% belongs to the other button (random 90% C) |
| 5 | "⊙ Carpet" Nowak–May pattern | **Wrong** | Lattice too small: on 65×65 cooperation dies at generation 33 with periodic *or* fixed edges; on 99, 129, 199 it persists at 30-33% (own implementation). The script's own single-D row prints 0.0 |
| 6 | 31% with random 90% C; labs.json "31.3% vs 0%" | Correct | 40 runs of the page's code: 31.5% (30-33%) |
| 7 | 0% in the well-mixed case | Correct | Defection dominates for b>1 |
| 8 | Update rule (3×3 neighbourhood with self, best-neighbour imitation) | Correct | Matches Nowak–May as I recall it (from memory) |
| 9 | Subtitle while the b slider moves | Caveat | Static: random start gives 90% at b=1.2, 2% at b=2.0 |
| 10 | Script docstring "Sharp extinction threshold past b = 2.0" | Caveat | b=2.05 leaves 2-3% (not extinct), and a single defector at b=2.05 leaves 87% cooperating |

Check: `checks/lab32_page.js`, `checks/lab32_control.py`.

## Lab 33: kapitza_paul_viz.html / kapitza_paul_lab.py. Materially wrong (borderline)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Upright stable for ω>ω_c = √(2gL)/a | Correct | Own Floquet threshold of the linearised equation: 1.0014 ω_c |
| 2 | V_eff = −cos θ + (ω/ω_c)²/2 · sin²θ | Correct | Averaged potential in units of mgL |
| 3 | "Upright STABLE" status | Caveat | From the slider only (>1.01): says so while the pendulum hangs down. It describes the equilibrium, not the state |
| 4 | "valley at 1.45 ω_c" | Correct | Page stepper returns upright from 4.6°, 16°, 25° (damping 0.22 on page, none in script) |
| 5 | Mathieu wall q = 0.9080463 | Correct | scipy b₁(q)=0 at 0.90804633 |
| 6 | "RF saddle traps ion in ⊙ for 0<q<0.908" for the trap drawn | **Wrong** | Linear stability is not confinement inside finite electrodes. From the page's own start state the ion crosses a drawn electrode for q=0.17-0.22 and 0.82-0.85, and is removed for q=0.12-0.16 and 0.86-0.90 |
| 7 | Status "Trapped (q < .908)" | **Wrong** | Typed from q alone: stays "Trapped" after the ion has vanished (e.g. q=0.88, gone at 0.7 s). Seen in the browser |
| 8 | Preset ".85" shows a trapped ion | Caveat | Ion reaches radius 1.24, outside the drawn electrodes (0.975), at 0.6 s |
| 9 | q=.98 ejects | Correct | Removed at 0.6 s |
| 10 | "Paul … (1989 Nobel)" | Correct | From memory |
| 11 | Mathieu equations and electrode polarity | Correct | x'' + 2q cos2τ·x = 0, y with opposite sign; colours match the force |

Borderline because: if "trapped" is read as the textbook infinite-quadrupole statement, claims 6-7 become a
caveat and the lab is Caveats. As drawn, the page shows an ion disappearing under the word "Trapped".
Check: `checks/lab33_page.js`, `checks/lab33_floquet.py`.

---

## Browser pass

All seven pages, served from the scratch copy on port 8873 (server stopped afterwards): every button, every
slider at min, max and default, pointer events on every canvas, about 1 s after each. No script errors or console
errors seen, and no `NaN` / `undefined` / `Infinity` in page text. Audio was stubbed before "Pluck". Harness:
`checks/browser_sweep.html` (copy it to the root of a copy of the project, serve that, open it, call
`await sweep('quantum_drum')`). Seen live: lab 30 dipole collapse, lab 32 "Coop: 0%", lab 33 ion gone while
"Trapped".

## Limits / not checked

- Not read: ERRATA, errata/, review files, other worktrees or transcripts. The shared notes folder was empty.
- Browser pass used one viewport size, dark theme only; no resize or light-theme check. The sweep attaches its
  error hook while the page loads, so a very early load-time error could be missed by the hook (none of the pages
  failed to initialise).
- Headless page runs use a stub DOM: they test the numerics, not the drawing. Canvas drawings were checked by
  reading code, plus the screenshots above.
- Random-number-dependent results (Ising, PD random start) were not seeded to match any particular browser run.
- Lab 26: Lyapunov plot and bifurcation panel only spot-checked; central charge not measured.
- Lab 27: quantum statistics use the same finite-difference scheme as the script (my own code), not an
  independent boundary-integral method; audio not heard.
- Lab 29: Lyapunov estimates are finite-time (t≤600), so "regular" means indistinguishable from the stable
  figure-8 over that span. KAM stability was not proved. The softened run at a 10× smaller step was only taken
  to t=120.
- Lab 30: the pseudo-spectral run was repeated with my copy of the same method at 128², not a different scheme.
- Lab 31: cosine-preset comparison only to t=40, where the reference is converged.
- Lab 33: trap results are for the page's fixed initial condition; other starts would move the q ranges.
- Citations marked "from memory" were not looked up.
- No fixes proposed or applied.

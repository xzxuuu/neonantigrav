# Audit ledger: labs 18-24 (audit only, nothing modified)

Verdicts: Correct / Caveat (true only with a qualification the page does not give) / Wrong / Unverified.
Overall: Sound / Caveats / Materially wrong. Scripts in `checks/` run from the repository root.

## Summary

| Lab | Page | Overall | Headline |
|---|---|---|---|
| 18 | knot_bz | **Materially wrong** | Trefoil buttons draw each other's knot; cinquefoil drawn mirrored |
| 19 | topo_insulator | Caveats | "Trivial / insulating" shown at the gapless points m=0, ±2; W readout is typed |
| 20 | foucault_geodesic | Caveats | "Hill K>0" has K<0 beyond r=1; "Panthéon" caption at every latitude |
| 21 | black_hole_optics | **Materially wrong** | Δφ readout far from the true deflection (13.5° vs 44.1° at b=8.5); shadow drawn non-circular |
| 22 | maxwell_vortex | **Materially wrong** | "Energy drift 2.7e-16" footer is not this solver; no whispering-gallery mode |
| 23 | hydrogen_lrl | Caveats | Page right; "virial 1e-17" is the best row; docstring calls a first-order formula exact |
| 24 | caustic_arago | **Materially wrong** | "86.9× dark shadow" is a sampling artifact; "1.5 cusps"; "1.01 I₀ (exact!)" |

Totals: Sound 0, Caveats 3, Materially wrong 4.

## Lab 18: knot_bz_viz.html / knot_bz_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | "Right Trefoil 3₁", w=+3, V=t+t³−t⁴ shown with its 3D drawing | **Wrong** (picture) | The drawn curve is the **left** trefoil: own Gauss-code state sum on the page's `curve()` gives w=−3, V=t⁻¹+t⁻³−t⁻⁴; Gauss writhe integral −3.37. Projection has no mirroring (proper rotations, viewer at +z) |
| 2 | "Left Trefoil", w=−3, V=t⁻¹+t⁻³−t⁻⁴ | **Wrong** (picture) | Draws the **right** trefoil (w=+3, integral +3.37). The two buttons are swapped relative to their drawings |
| 3 | "Cinquefoil 5₁", w=+5, V=t²+t⁴−t⁵+t⁶−t⁷ | **Wrong** (picture) | Drawn curve has w=−5, V = mirror polynomial |
| 4 | Figure-eight: w=0, V palindromic, amphichiral | Correct | Drawn curve gives exactly the typed polynomial |
| 5 | Unknot V=1; state counts 1/8/8/16/32; trefoil ≠ mirror | Correct | 2ⁿ states; recomputed |
| 6 | The polynomials themselves, for the chirality *named* | Correct | Match standard tables (from memory) and the script's PD state sum |
| 7 | \|V(ζ₅)\| = 1.00 / 1.54 / 2/φ / φ⁻² | Correct | 1.0000, 1.5434, 1.2361, 0.3820 (mirror-invariant, so unaffected by 1-3) |
| 8 | "Kauffman state sum over circle smoothings" (page subtitle) | Caveat | The page does no state sum: polynomials and \|V(ζ₅)\| are typed strings/term lists, unconnected to the drawn curve. Only the script sums states, from hand-written PD codes |
| 9 | BZ spiral waves (Barkley model per labs.json) | Caveat | Code is the generic Barkley excitable-medium model with u clipped to [0,1]; not a Belousov-Zhabotinsky chemical model (Oregonator). Page never says Barkley |
| 10 | "1 Core" / "± Pair" give Q=+1 and a ±1 pair; cores persist | Correct | Page stepper+detector: 1+/0− and 1+/1− unchanged through 16,000 steps (3,200 frames) |
| 11 | "Collisions annihilate" | Correct | "Collide" preset: u≡0 by step 500, no cores |
| 12 | Core counter / ΣQ readout is live | Correct | Computed from phase winding each frame |
| 13 | Script's head-on "annihilated: true" test | Wrong as a test | A **single** pulse (no collision) also gives sum<1e-4 within the 900 steps (step 668, exits the boundary), so the test cannot fail for the reason claimed. Script has no assertions on any result (only PD edge-count) |

Check: `checks/lab18_knot_bz.js`, `checks/lab18_script_annihilation_control.py`.

## Lab 19: topo_insulator_viz.html / topo_insulator_lab.py. Caveats

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | SSH: origin inside Bloch circle -> W=1, edge states; W=0 none | Correct | Page Jacobi \|E₀\| matches numpy to 2e-15 over all slider values; w=1.8: \|E₀\|=3e-3, 90% weight on outer 3+3 sites |
| 2 | "W=1 & disorder-proof E=0 edge states" (and labs.json "±30% disorder-proof") | Caveat | Holds deep in the phase (w=1.8, noise on: \|E₀\|=7e-3, weight 0.87). On this 10-cell chain, w=1.04-1.2 shows "W=1" with \|E₀\|=0.06-0.19 and weight 0.35-0.58: not zero modes. Finite-size condition not stated. One fixed noise realisation |
| 3 | "W=..." readout | Caveat | Typed from clean w/v thresholds (W=1 if w>1.02), not computed. With Noise on, at w=1.04 and 1.06 it says W=1 although ⟨ln w⟩−⟨ln v⟩<0 for the actual bonds. Shows "∗" at w=0.98/1.02 although the clean gap is open |
| 4 | QWZ C = 0 / −1 / +1 by m | Caveat | Values right for gapped m (own lattice Chern: 0, −1, +1, 0). Readout is a typed phase diagram, not computed |
| 5 | At m = 0 and m = ±2: "C=0 (Trivial)" and "Insulating bulk & edges (C = 0)" | **Wrong** | All three are reachable slider values; bulk gap is exactly 0 there (gapless critical points), neither trivial nor insulating |
| 6 | Ribbon spectrum and edge colouring | Correct | Page's real-symmetric 10-row ribbon matches complex numpy ribbon spectrum to 5e-15 |
| 7 | One-way edge modes; C=−1 top moves right ("clockwise"), C=+1 opposite | Correct | Own dE/dkx of the edge states: m=−1 top +0.97, bottom −0.97; m=+1 reversed. Dot animation itself is drawn from the sign of C, speed arbitrary |
| 8 | Script: W, Chern numbers, ribbon velocities | Correct | Reruns and agrees. No assertions. Script uses 20 SSH cells / 16 ribbon rows and its own disorder draw; page uses 10 / 10 |

Check: `checks/lab19_topo.py` (drives `checks/lab19_topo.js`).

## Lab 20: foucault_geodesic_viz.html / foucault_geodesic_lab.py. Caveats

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Swing plane / transported vector turn −360° sin λ per turn; clockwise in the north | Correct | Own RK4 transport on S²: 271.28° N->E at 48.9°, −200.79° at −33.9°, matches readouts, dial and drawn vector. Page uses the closed form α=φ sin λ (nothing integrated in-page) |
| 2 | "°/day" | Caveat | Per **sidereal** day (23 h 56 m); not said |
| 3 | "Δφ = −360° sin λ = Gauss–Bonnet cap", shown beside Ω_cap | Caveat | Cap solid angle is 2π(1−sin λ), equal to Δφ only mod 360°. Equator shows Δφ=0 next to Ω=6.28 sr |
| 4 | Dial caption "Panthéon ⊙" | **Wrong** (off Paris) | Same caption at every latitude, including Sydney, equator and poles |
| 5 | Geodesics are those of z=f(x,y), RK4 | Correct | Equation and derivatives checked by hand; "initially parallel" means parallel in the xy-plane |
| 6 | "Hill K>0" | Caveat | The Gaussian bump has K ∝ (1−r²): **negative** for r>1 (K=−0.14 at r=1.5, H=1.8, as large as on the saddle). Readout K₀=H² is correct at the summit only |
| 7 | Rays converge on the hill, diverge on the saddle | Correct | Page paths: at H>=0.5 hill pairs close up / cross; saddle pairs separate; H=0 stays parallel |
| 8 | Readouts K₀ = H² and −0.078 H² | Correct | = Hessian determinant at origin; saddle c=0.14H gives −0.0784H² |
| 9 | labs.json: holonomy matches "to 1.78e-15 rad" | Caveat | That is the Paris row only; the script's Sydney row is 7.3e-14, 40x worse. It is the script's integrator, not the page |
| 10 | Script docstring: geodesic speed conserved "to machine precision" | **Wrong** | Its own output: drift 5.1e-10 and 1.2e-10 on the hill. No assertions. Saddle runs c=0.25H at H=0.75; page uses c=0.14H |

Check: `checks/lab20_foucault.js`.

## Lab 21: black_hole_optics_viz.html / black_hole_optics_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | r=2M, photon sphere 3M, b_c=3√3M=5.1962M, u″+u=3u² | Correct | Textbook Schwarzschild; page marks captured exactly for b<b_c at every slider value; script bisects 5.196152 |
| 2 | Readout "Δφ = …°" (deflection of the chosen ray) | **Wrong** | Integration starts at r=15M and stops at r≈16.5M. Own asymptotic quadrature (matches 4M/b+15π M²/4b² at b=1000): b=8.5 shows 13.5° (true 44.1°); b=7: 39.8° (64.6°); b=6: 78.5° (98.5°); b=5.22 default: 268.7° (286.3°) |
| 3 | Button "b_c = 3√3" | Caveat | Sets b=5.20 (> 5.19615); the ray escapes with a finite Δφ |
| 4 | Sub-ring demagnification e^−π = 0.04321, γ=π | Correct | Known Lyapunov exponent (from memory: Johnson et al. 2020; Bozza log divergence); script's impact-parameter ratios give 0.043205. On the page the figure is typed text; nothing on-page measures it |
| 5 | "Raytraced … Photon Ring" | Caveat | Geodesics are traced (a=−3h²r/r⁵ is exact for the path shape), but a Gaussian rim glow is **painted** at h≈b_c (134 pixels change at 72° when removed) and 2nd disk crossings are brightened by a typed ×1.45. At 112² resolution with ≤115 steps |
| 6 | "Relativistic / Doppler disk" | Caveat | Brightening is a tuned (1+0.72 v)^2.2, clipped, Newtonian v=√(M/r); no gravitational redshift. Disk starts at 5.3M, inside the ISCO (6M). The camera basis is mirrored and the Doppler sign reversed; the two cancel, so the bright side on screen is consistent |
| 7 | Shadow shape (Schwarzschild: a circle) | **Wrong** | Vertical field of view is divided by max(1, 0.88·aspect), horizontal is not. Canvas measured in a browser at 582×275, 432×275 and 396×275: shadow drawn 1.136× wider than tall at all three |
| 8 | "Face-on ⊙" | Caveat | Sets 8°, not 0° |
| 9 | labs.json "RK4 geodesics" | Caveat | RK4 in the left panel only; the shadow panel uses a coarse velocity-Verlet march |
| 10 | Script | Caveat | b_c, weak deflection and e^−π reproduce; no assertions; it does not exercise the page's ray tracer, so it misses claim 2 |

Check: `checks/lab21_blackhole.js`.

## Lab 22: maxwell_vortex_viz.html / maxwell_fdtd_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Live 2D TM_z Yee FDTD | Correct | Update equations checked by hand; absorbing layer is a simple damping factor (reflects some) |
| 2 | Footer "FDTD symplectic energy drift 2.7×10⁻¹⁶" | **Wrong** (on screen) | Typed text. It is the script's figure for a different run (96² Float64 closed lossless cavity, no source; reproduces as 2.73e-16). The page's solver has damping and continuous sources: its field energy goes 15.2, 16.2, 17.9, 18.8 over steps 200-800 |
| 3 | "Spiral Vortex", ℓ=0-3 ring drives a field of azimuthal order ℓ | Correct | Dominant azimuthal Fourier mode is m=ℓ at every radius 8-32 (68-92% of the power) |
| 4 | "Glass Lens (n=2) Focusing Light" | Correct | Just behind the lens (x=45) on-axis intensity 0.75 vs 0.39 without glass, off-axis 0.09 vs 0.25 |
| 5 | "Double Slit" diffraction | Unverified | Solver and slit walls are standard; fringe positions not measured |
| 6 | "Whispering-Gallery Resonator", disk "trapping" whispering-gallery modes | **Wrong** | Time-averaged \|E\|² is flat across the disk (rim 16-20 cells 0.014, interior 0.007-0.010); no rim-hugging mode. Drive frequency is a fixed 0.32, not tuned to any resonance. Stored energy falls to 0.48 over 600 steps after source off |
| 7 | Footer "n = √ε = 2.0" | Caveat | Lens only; the whisper disk is ε=4.76, n=2.18 |
| 8 | LG vortex E∝r^\|ℓ\|e^{i(ℓθ−ωt)}, dark core, "L_z = ℓ ħ / photon" | Correct | Standard paraxial result (from memory: Allen et al. 1992); picture is that formula with p=0. The readout is ℓ formatted as "ℓ.00", not a measurement |
| 9 | Footer "Phase singularity • at r=0" | **Wrong** at ℓ=0 | Static text; readout beside it says "core = bright" for ℓ=0 |
| 10 | Right strip "Helix wavefront / Poynting Flux S", "Helical Poynting flux" | Caveat | max(1,ℓ) hand-drawn sinusoids; no Poynting vector computed, pitch does not scale with ℓ |
| 11 | labs.json "(2.7e-16 energy drift)" | Caveat | True of the script's closed cavity only |
| 12 | Script OAM ratio and wave speeds | Caveat | Reproduce (c ratio 1.995). Applying −i∂θ to e^{iℓθ} returns ℓ by construction; no assertions |

Check: `checks/lab22_maxwell.js`, `checks/lab22_winding.js`.

## Lab 23: hydrogen_lrl_viz.html / hydrogen_lrl_lab.py. Caveats (page core is right)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | ψ for 1s, 3p₀, 3d₀, 4d₀, 4f₂ and ± phase colouring | Correct | Page functions satisfy Hψ=Eₙψ by finite differences (error <=2e-5), with the stated m. Brightness is \|ψ\|^0.58, not density |
| 2 | Node counts, E=−13.606/n² eV, ⟨r⟩ | Correct | n−ℓ−1 and ℓ; ⟨r⟩ matches quadrature (1.5, 12.5, 10.5, 21, 18 a₀) |
| 3 | A=p×L−r̂ frozen at ε=0 (\|A\|=e), precesses for ε>0 | Correct | Page integrator: \|A\|=0.5500 constant at ε=0; varies 0.14-0.55 and rotates at ε=0.032 |
| 4 | "Einstein GR rosette" | Caveat | Force −(1/r²+3εL²/r⁴) gives the Schwarzschild orbit shape; page precession matches exact quadrature (80.59°/orbit at ε=0.032). But ε=GM/c² with a=1 is a strong field (a=31 M at default), far from any planetary perihelion; ε is unexplained on the page |
| 5 | "SO(4) exact" / "SO(4) broken" labels | Correct | Switch with ε; slider step 0.001 means the "exact" label only appears at ε=0 |
| 6 | labs.json "Virial 1e-17" | **Wrong** | The script's virial errors are 5.6e-16, 5.6e-17, 2.8e-17, 1.5e-15, 1.4e-17, 1.4e-17: 1e-17 is the best row, the worst is 100x larger (all are round-off) |
| 7 | labs.json "LRL conservation 2.29e-11" | Correct | Script reproduces 2.289e-11 (its dt=0.001; page uses 0.0055) |
| 8 | Script docstring "Exact Einstein precession Δφ = 6πε/(a(1−e²))" | **Wrong** | First-order formula. Script's own output: measured 94.4° vs formula 54.2° at ε=0.035. No assertions |

Check: `checks/lab23_hydrogen.js`.

## Lab 24: caustic_arago_viz.html / caustic_arago_lab.py. Materially wrong (core optics right)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Parallel light -> nephroid, rim source -> cardioid; drawn curves; centre source refocuses | Correct | Intersections of neighbouring reflected rays land on the drawn curves to 1.5e-10 |
| 2 | m·k chords: m=2 cardioid, m=3 nephroid, (m−1) cusps | Correct | Standard epicycloid envelope, for integer m |
| 3 | Mod-mode readout for fractional m | **Wrong** | Slider step 0.05 shows "1.5 cusps" (m=2.5), "2.5 cusps", "3.2 cusps" |
| 4 | Arago spot I(0)=I₀; pinhole 4 I₀ at odd F, 0 at even F | Correct | Analytic; page J0 within 4e-9 of scipy, radial profile within 0.013 of 600-point Gauss quadrature. 1818 Poisson/Arago history from memory |
| 5 | Readout "I(0)=… I₀ (exact!)" | **Wrong** for F>=4.3 | Shows "1.01 (exact!)" at 35 of 111 slider positions (112-point midpoint quadrature), while the canvas label is typed "Center = 1.00 I₀" |
| 6 | labs.json "I(0)=1.00 inside 86.9× dark shadow" | **Wrong** | 86.9 = 1/min over a 40-point radial grid that misses the dark ring. Fine grid: darkest 0.0032 (313×). Shadow as a whole (area average, ξ<0.85) is 0.085, only 11.7× below the spot. Page slider also changes it (F=0.5: 3.4×) |
| 7 | labs.json "tangency 1.6e-16" (script "exact tangency") | Caveat | Curves are right (row 1) but the test only checks that a point lies on a line, not tangent direction. For the modular chords the point (m p+q)/(m+1) is on the chord by construction: the same ~1e-16 comes out for unrelated chords and any m |
| 8 | Script | Caveat | No assertions |

Check: `checks/lab24_caustic.py` (drives `checks/lab24_caustic.js`).

## UI sweep (browser)

All buttons clicked and every slider set to min and max, one page at a time (`checks/browser_sweep.js`):
18: 8 buttons / 0 sliders; 19: 6/2; 20: 6/2; 21: 2/2; 22: 8/0; 23: 8/1; 24: 7/2.
No script errors raised during the clicks and no `NaN` / `undefined` / `Infinity` text. The node runs of each page's script also reported none.
Not exercised: dragging and clicking on canvases, theme change, window resize (except lab 21 canvas shape).

## Cross-references to other labs (not judged)

No page in `labs/` or script in `proofs/` for these seven names another lab (searched for "Lab N", `*_viz.html`, `*_lab.py`).
The app's `cross` list in `data/labs.json` links them as follows:

| Lab | Linked to |
|---|---|
| 18 knot | 9, 15, 28, 29, 68, 70, 72, 73 |
| 19 ssh | 7, 15, 16, 84 |
| 20 foucault | 15, 17, 21, 56, 57, 98 |
| 21 bh | 4, 8, 17, 20, 25, 33, 56, 80, 94, 98 |
| 22 maxwell | 15, 16, 24, 60, 81, 84, 95, 96 |
| 23 hydrogen | 17, 29 |
| 24 caustic | 5, 11, 22, 25, 35, 39, 43, 56, 81, 84 |

## Limits of this audit

- From memory, no source fetched: the standard Jones polynomials and chirality convention (rows cross-checked by own state sum and Gauss integral); Barkley vs Oregonator; Schwarzschild photon-ring exponent (Johnson et al. 2020) and strong-deflection form (Bozza); ISCO at 6M; Fukui-Hatsugai-Suzuki and QWZ phase diagram (recomputed numerically); Allen et al. 1992 for OAM per photon; the 1818 Poisson/Arago history.
- Not checked: double-slit fringe positions (22); visual appearance of most canvases (judged from the drawing code and computed values, not screenshots); colours and legends in detail; theme variants.
- Lab 22 whispering-gallery verdict is for the page's one source position and frequency.
- Scripts were run on copies in a scratch directory; none writes outside it. No project file was modified, nothing committed.
- Sibling sessions' ledgers and the review files in the shared notes folder were not read (only the two short hand-over notes).

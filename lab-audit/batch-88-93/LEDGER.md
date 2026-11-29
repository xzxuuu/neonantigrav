# Accuracy audit, labs 88, 89, 90, 92, 93

## Summary

| Lab | Page | Overall | Headline finding |
|---|---|---|---|
| 88 | epidemic_network_spectra_viz | Materially wrong | Says hub vaccination drops R_eff below 1; page shows 3.45 (from 8.01) at defaults |
| 89 | lattice_pq_crypto_viz | Materially wrong | Calls toy LWE (n=16, q=257) "SAFE PQ ZONE"; LLL recovers the secret in 0.5 s |
| 90 | stark_fri_reed_solomon_viz | Materially wrong | "43 queries < 2⁻¹²⁸" is false: field size alone floors the error at about 2⁻¹⁶ |
| 92 | class_field_heegner_viz | Materially wrong (borderline) | Spotlight for D=−7 and −11 shows false e^(π√D) values (4118.9999 vs 4071.93) |
| 93 | navier_stokes_turbulence_viz | Materially wrong (borderline) | "VERIFIED DNS SPECTRUM" is drawn from typed slopes; "cannot cascade downscale" contradicted by its own sliders |

## Lab 88: Epidemic percolation and network spectra

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 88 | epidemic_network_spectra_viz | Materially wrong | Says hub vaccination drops R_eff below 1; page shows 3.45 (from 8.01) at defaults |
| 89 | lattice_pq_crypto_viz | Materially wrong | Calls toy LWE (n=16, q=257) "SAFE PQ ZONE"; LLL recovers the secret in 0.5 s |
| 90 | stark_fri_reed_solomon_viz | Materially wrong | "43 queries < 2⁻¹²⁸" is false: field size alone floors the error at about 2⁻¹⁶ |
| 92 | class_field_heegner_viz | Materially wrong (borderline) | Spotlight for D=−7 and −11 shows false e^(π√D) values (4118.9999 vs 4071.93) |
| 93 | navier_stokes_turbulence_viz | Materially wrong (borderline) | "VERIFIED DNS SPECTRUM" is drawn from typed slopes; "cannot cascade downscale" contradicted by its own sliders |
| 1 | SIR first integral drift 3.10e-13; R∞=89.28% (err 7.96e-9); herd p_c=60% (labs.json, script) | Correct | Script rerun; own bisection gives 0.892791. (Script docstring says 89.26%.) |
| 2 | Tab 2 "Invariant Drift 3.10e−13 ✓" | Wrong | Literal string. Page integrates with dt=0.15 and slider R₀, never evaluates the invariant. |
| 3 | Tab 2 peak infected and curves | Caveat | Window ends at t=54. At R₀=1.1–1.2 epidemic is still rising there: "Peak" is the end value; simulated attack 11.5% vs "Final Attack 31.4%" at R₀=1.2. |
| 4 | Final-attack readout, R_eff=R₀(1−p_v), herd button | Correct | Formula checked in code; extreme sliders give finite values. |
| 5 | N=120 λ_max WS 6.11 < ER 6.91 << BA 9.49 | Correct | Script rerun; ordering held for 200/200 seeds. |
| 6 | Hub vaccination −61.2% vs random −15.1%, 4.1× | Caveat | One graph, one seed. 200 seeds: median 65.7 / 13.6 / 4.8× (range 3.7–7.9×). Page's live graph is N=60, not the N=120 graph quoted. |
| 7 | Explain box: hub vaccination slashes λ_max by 61%, "dropping R_eff below 1!" | Wrong | At default β=0.085, γ=0.35 the page itself shows R_eff 8.01; after hub vaccination 3.45 (browser). 300 N=60 graphs: after-vaccination R_eff 2.8–4.3, never below 1. |
| 8 | "Recover γ" slider and R_eff | Caveat | Per-step recovery is γ×0.25; R_eff=β/(0.25γ)·λ. Factor not shown. |
| 9 | τ_c=1/λ_max "iff" epidemic survives (Wang–Chakrabarti) | Caveat | From memory: a mean-field result stated for SIS; page runs discrete stochastic SIR on 60 nodes. |
| 10 | "CLICK ANY NODE TO VACCINATE OR INFECT" | Wrong | Click handler only toggles vaccinated/susceptible; no path infects. |
| 11 | Scale-free: λ_max→∞, τ_c→0 | Caveat | Large-N limit (from memory); not shown by an N=60/120 graph. |
| 12 | 5% rewiring: path −58%, clustering retained 77% | Caveat (borderline Wrong) | Reproduces only for seed 188. 60 seeds: L/L0=0.498 (sd .036), C/C0=0.868: typical result is −50% / 87%. Docstring says >80% retained. |
| 13 | "Classic WS curves anchored to our exact verified values" (plotted L(p), C(p)) | Wrong | Hand-typed array; not computed. Own 60-seed means: L/L0 at p=.005 is .875 (drawn .80); C/C0 at p=.15 .642 (drawn .54), at .05 .868 (drawn .772). |
| 14 | Tab 3 spectral bars (8.06, 3.68 etc.) | Caveat | Typed constants matching the script run; labelled "Verified", not computed in page. |

**Overall: Materially wrong.** Grade rests on #7 (computed and seen in browser). Browser pass: 11 buttons, 8 slider ends, no errors, NaN or non-finite coordinates.

## Lab 89: Lattice PQ crypto (LWE, Babai, LLL)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | 2D: LLL restores H 0.015→0.931, \|b₁\|=1, det preserved (script, labs.json) | Correct | Script rerun. (Docstring says H>0.99 and ~1.0 good basis; actual 0.931.) |
| 2 | 8D Hermite factor 92.24→0.8165, det err 0 | Caveat | Reproduces; start lattice is a sheared diagonal diag(2,3,…), so LLL recovers an orthogonal basis. |
| 3 | Babai r=0.35: bad 1.3% vs LLL 100% | Correct | Script rerun and own k=8 check (99.1% failure). |
| 4 | Page default: "razor-thin needle (H≈0.015) where Babai fails >98%" | Wrong | Page default is shear k=5, not the script's k=8: H=0.064 (shown in browser), own failure rate 93–97%. |
| 5 | "★ Fibonacci (det=−1)" | Wrong | At default k=5, U=[[13,8],[8,5]], det=+1 (sign alternates with k). |
| 6 | Regev: 100% decrypt at σ=1.5 vs 0/16 Gaussian elimination; σ=0 breaks | Correct | Script and page readouts. |
| 7 | σ=1.5 "destroys linear algebra completely" | Caveat | Only naive Gaussian elimination on the first 16 rows. |
| 8 | Tab 1 "Security Verdict: SAFE PQ ZONE ✓" (n=16, m=32, q=257), also at σ=0.5 and 6 | Wrong | Verdict only tests decrypt% and naive elimination. checks/c89b.py: plain LLL embedding recovers the whole secret at σ=1.5 in 0.5 s. |
| 9 | Kannan 9×9 LLL cracks n=4, q=97 with 0 error | Correct | Script; own 119/119 random instances. Page retries until success, but failures are rare. |
| 10 | LLL factor 1.0219ⁿ puts ML-KEM beyond classical and quantum reach | Caveat | From memory: empirical LLL root-Hermite factor; security is a conjecture and rests on BKZ/sieving, not LLL. |
| 11 | ML-KEM bars/"~2¹⁸⁶ quantum" ("Verified Python Proof Benchmarks") | Caveat | Typed; script computes none of it. From memory 143/207/272 are NIST AES-search category levels, and Core-SVP quantum for ML-KEM-768 is about 2¹⁶⁵. Not checked against a source. |
| 12 | "LLL-reduced orthogonal basis" | Caveat | The A₂ reduced basis is at 60°, not orthogonal. |

**Overall: Materially wrong.** Grade rests on #8 (computed) with #4/#5. Browser pass: 18 button clicks, 4 slider ends, no errors, NaN or non-finite coordinates.

## Lab 90: STARKs, FRI, Reed–Solomon

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Honest trace: C/Z remainder 0, deg Q=8 | Correct | Script and page. |
| 2 | Tamper a₄+1 (or a₂+7): coset degree 63, 64/64 disagreement | Correct | Script and browser. |
| 3 | Degree-7 agreement bound "forces 64/64 (100%)" to diverge | Wrong | The bound forces only ≥57/64 (script's own figure); 64/64 is this instance's outcome. |
| 4 | 4 folds: honest → constant 64256; tampered → 4 distinct | Correct | Script rerun; page terminal counts 1 and 4. |
| 5 | FRI checks "degree ≤ 8" | Caveat | Four folds to a constant accept any degree ≤15 (checks/c90.py: deg 12, 15 pass). Tested rate is 1/4, not 1/8. |
| 6 | "Collinearity checks 60/60" as verification | Wrong | Algebraic identity of the fold formula; assertion cannot fail. Pure random noise also scores 60/60; page shows 60/60 for the tampered trace. |
| 7 | 43 queries → soundness < 2⁻¹²⁸ post-quantum; "129-BIT ... ACHIEVED ✓" | Wrong | Challenges are single elements of F_65537. checks/c90.py builds a degree-63 word accepted when α₁ hits one value: chance 2⁻¹⁶ per draw, whatever q is. Also ρ should be 1/4 (#5), giving 2⁻⁸⁶ even by ρ^q. From memory: ρ^q is conjectured, proven bounds are weaker. |
| 8 | Merkle: SHA-256 64/64 verified (script) | Correct | Script builds and verifies the tree. |
| 9 | Page "Merkle auth path ... (6 hops ✓)" | Wrong | Page builds no tree; shows a non-cryptographic hash of one leaf string and a literal "6 hops ✓". |
| 10 | "T=2²⁰: 164× faster", O(log² T) verifier curve | Caveat | Drawn from an assumed model 16·(log₂T)²; nothing measured. |
| 11 | Hash-only, no trusted setup, not broken by Shor | Correct | Standard (from memory); the toy itself has no Fiat–Shamir or query phase against commitments. |

**Overall: Materially wrong.** Grade rests on #7 (constructed counterexample). Browser pass: 14 buttons, 4 slider ends, no errors, NaN or non-finite coordinates.

## Lab 92: Class field theory and Heegner −163

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | 153 fundamental discriminants in [−500,−3]; exactly 9 with h=1; 153/153 class-number-formula matches | Correct | Script rerun. (Docstring says 152.) |
| 2 | n²+n+41 gives 40 consecutive primes | Correct | Script. |
| 3 | Cl(−20)=C₂, Cl(−23)=C₃, Cl(−84)=C₂×C₂, Cl(−71)=C₇ | Correct | Script; page slider's 81 discriminants show matching form-count and Dirichlet h. |
| 4 | j((1+i√163)/2)=−640320³ (err 6e-45); e^(π√163) within 7.50e-13; moonshine err 3.12e-28 | Correct | Script; own 50-digit Decimal check of the 7.4993e-13. |
| 5 | Spotlight −7: e^(π√7)="4118.9999…"; −11: "33511.9941…" | Wrong | checks/c92.py: 4071.932095… and 33506.143066…. Shown in browser. |
| 6 | Spotlight −7 diff 4.77e+01; chart bars 0.4d and 1.1d "digits of 9s" | Wrong | Diff is 47.07; −log₁₀ is −1.67 (−7) and −0.77 (−11), not positive. Typed table. |
| 7 | −19 marked "1 nines" | Wrong | 885479.7777…: no leading 9 after the point. (43: 3, 67: 5, 163: 12 are right.) |
| 8 | "RABINOWITSCH: n²+n+A prime for all n<A−1 ⟺ h(1−4A)=1" as applied by the slider | Caveat | Needs 1−4A fundamental. At A=7 (D=−27) page shows h=1 with "STREAK BROKEN AT n=1 (h=1 > 1)". |
| 9 | 9 imaginary quadratic fields with h=1 (Baker–Heegner–Stark); CM points; j integral when h=1; no prime <41 splits | Correct | Standard (from memory), consistent with the census. |
| 10 | "e^(π√163) end in twelve consecutive 9s" | Caveat | Twelve 9s follow the decimal point; it does not end there. |

**Overall: Materially wrong (borderline).** Headline mathematics is sound; the grade rests only on the typed on-screen values for −7, −11 (#5, #6). If those side-panel entries are judged not takeaway numbers, it is Caveats. Browser pass: 18 buttons, both sliders swept fully, no errors, NaN or non-finite coordinates.

## Lab 93: 2D Navier–Stokes turbulence

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Taylor–Green L∞ 1.09e-14, div u 1.8e-34 | Correct | Script rerun. |
| 2 | Inviscid Euler conserves E (1.02e-13) and Z (1.23e-13) | Correct | Script; large-scale flow over a short run (k_E 1.15→1.14). |
| 3 | Decaying k₀=8: E 49.1% vs Z 12.0%, k_E 7.59→3.12 | Correct | Script. |
| 4 | "E CONSERVED UPSCALE" (selective decay) | Caveat | Energy halves in the script run; it only decays much less than enstrophy. |
| 5 | 96×96 forced run "locks" slopes −1.791 and −2.888; Okubo–Weiss 40.2% | Caveat | Reproduces; net energy flux is upscale below k_f in own check, and forcing off destroys the slopes. But 3 other seeds and a 3× run give −1.59 to −1.93 and −2.76 to −2.95; fit range 12–20 gives −3.2 to −3.4; energy still rising in the sample window (2.14→2.66). |
| 6 | Tab 3 "VERIFIED 96×96 DNS SPECTRUM" plotted points | Wrong | dnsPoints is built from two power laws with the slopes typed in, plus an added bump at k=10 and a tail term. No DNS data. Close in shape up to k≈20, off by 0.46 dex at k=28 (checks/c93_spectrum.py). |
| 7 | Fjørtoft algebra "proving why 2D turbulence CANNOT cascade energy downscale"; "FJØRTOFT: >85% UPSCALE!" | Wrong | The page's own split sends 10% downscale at 2:6:18; sliders at (1,12,14) give 26.7% upscale, 73.3% downscale (browser). The static pill is replaced by the live value. |
| 8 | "↺ Reset" button | Wrong | Throws "ReferenceError: curRegime is not defined" (inline handler, variable inside closure). Seen in browser. |
| 9 | Forced live mode energy, enstrophy, spectrum | Wrong (from code, not run) | Forcing adds independent random phases to k and −k, so the stored field is not real; advection and image use the real part but E, Z, E(k) sum all of \|ω̂\|². |
| 10 | Soup regime: k_E drifts downward | Correct | Browser: 6.77→4.70 in about 8 s. "Toward 1..3" not waited for. |
| 11 | Vortex stretching vanishes in 2D, so E and Z both conserved | Caveat | Both conserved only without viscosity and forcing. |
| 12 | Inverse cascade gives "Jupiter's Great Red Spot" | Caveat | From memory: GRS origin is still debated; not simulated here. |

**Overall: Materially wrong (borderline).** The script's physics holds up. The grade rests on #6 and #7; it would be Caveats if the drawn spectrum were labelled a schematic of the fitted slopes and the "cannot" sentence read "mostly goes upscale". Browser pass: 14 buttons, 8 slider ends, one script error (#8), no NaN or non-finite coordinates.

## Commands

Run from a scratch copy of labs/, proofs/, shared/, data/ (`$W`); `$C` is this folder's checks/.

- `python3 $W/proofs/<name>_lab.py` (all five ran and exited cleanly)
- `python3 $C/c88.py $W`, `c89.py $W`, `c89b.py`, `c90.py $W`, `c92.py`, `c93.py $W`
- `python3 $C/c93_spectrum.py $W $W/ek` (writes $W/ek.npy)
- Browser: `python3 -m http.server 8880` in `$W`, then `checks/browser_smoke.js` in the console (per-lab variants used `switchTab(i)` where tabs have no `.tab-btn` class)

## Limits / not checked

- Budget-limited: page code was read from stripped extracts, not line by line; drawing routines were mostly not reviewed, and no screenshots were taken.
- Canvas redraws driven by animation frames may be throttled in the browser pane; canvas clicks were not exercised.
- No audio was played; buttons matching sound words were skipped.
- Literature and standards figures marked "from memory" were not looked up (ML-KEM security levels, proven FRI soundness bounds, Wang–Chakrabarti scope, Great Red Spot).
- Lab 93 #9 rests on reading the code only. Lab 93's live integrator was not compared against the Python solver.
- Lab 88's live stochastic simulation was not statistically tested beyond the threshold readout.

# Quantum constellation audit (batch 1: labs 7–12, 54, 60, 84, 91, 96)

Audit only; no project file changed. Date 2026-11-29.

Claim verdicts: **Correct**, **Caveat** (true only with a qualification the page does not give), **Wrong**, **Unverified**.
Overall: **Sound**, **Caveats** (core holds; some claim or headline needs qualification), **Materially wrong** (a headline claim or number a user would take away is false).
Class: T established theorem, N numerical result, S simplification, A analogy.
Run check scripts from the repository root.

## Summary

| Lab | Title | Overall | Worst finding |
|---|---|---|---|
| 7 | Surface Code QEC | **Materially wrong** | "20× suppression" is really 5.3×; rests on 2 failures in 2,200 shots |
| 8 | Page Curve & Krylov | **Materially wrong** | Chaotic-vs-integrable contrast is not like for like; "island" not simulated |
| 9 | Fibonacci & CHSH | Caveats | "99.29% Hadamard" braid gives a 38/62 split |
| 10 | Shor & Grover | Caveats | Script brute-forces the period for N=21, 35 |
| 11 | Feynman & Slits | Caveats | D²+V²=1 holds by construction |
| 12 | Tunneling & Wigner | Caveats | App's 102× collapse is 21× in the page |
| 54 | Contextuality & Magic | **Materially wrong** | 15→1 protocol drawn on the wrong magic state; "bound magic" region wrong |
| 60 | Josephson & SQUID | **Materially wrong** | Step and "exact" voltage readouts off (0.973 for 1; 0.941 for 0.980); washboard drawn with the wrong slope |
| 84 | Phononic & Topological | **Materially wrong** | Disorder "protection" comes from fixed on-site energies, not topology; typed error readouts |
| 91 | QKD & Bell | Caveats | "Any eavesdropper leaves 25% QBER"; pill says "BB84 OK" where its key rate is 0 |
| 96 | Lattice Gauge | **Materially wrong** | String breaking at 5.3 fm (real ≈1.25 fm); "verified" pill is static text |

**Counts:** Sound 0 · Caveats 5 (9, 10, 11, 12, 91) · Materially wrong 6 (7, 8, 54, 60, 84, 96).

"Materially wrong" means at least one headline claim or on-screen number is false; in each of these six some parts hold up (see the tables).

**Failure patterns not on the pilot list**
- A status or "verified" label that is static text, or that stays on in states where it is false (labs 7, 84, 91, 96).
- Invariants built into the model and then reported as a discovered property (equal on-site energies → "topological pinning", lab 84; V=cos φ, D=sin φ, lab 11; sampler that can only win, lab 54).
- Two neighbouring protocols or states mixed: right formula, wrong object (lab 54).
- The proof script and the page run different parameters or initial states, so the app's number is not what the user sees (labs 12, 60).
- Correct theorem, but the short averaging window in the page's own integrator spoils the quantised value it advertises (lab 60).

**Browser pass** (`checks/browser_exercise.js`): all 11 pages, each visible button, each range slider at min/max/middle, synthetic canvas clicks. No script errors and no `NaN`/`undefined`/`Infinity` text, in the page or drawn on canvas. The nine magic-square cells in lab 54 and the on-screen findings for labs 7, 9, 12, 54, 60, 84, 91 were then reproduced with `checks/browser_repro.js`.

**Not checked**
- Visual layout, colours, and whether drawn geometry matches the numbers (except where noted from code); the pane was hidden and no screenshots were taken.
- Real pointer dragging and keyboard use; slider values between the three tried (except where a check script sweeps them); light theme.
- Sources read this session: Bravyi–Kitaev 2005 and Bali et al. 2005 (ar5iv). Other citations are from memory and should be confirmed before being quoted.
- The project scripts were each run on a scratch copy but not reviewed line by line.

## Lab 7 — Surface Code QEC (`surface_code_lab.html`, `surface_code_sim.py`)

**Overall: Materially wrong** (headline "20×" figure). The interactive decoder itself is correct.

| # | Claim (class) | Verdict | Evidence |
|---|---|---|---|
| 1 | "Heal (MWPM)" is exact minimum-weight matching (N) | Correct | Page `runExactMWPM` on all 4096 syndromes: right syndrome and minimum weight in every case (`checks/lab07_pagedecoder.js`). |
| 2 | Footer/claim: "At p=3%: 1.80% → 0.83% → 0.09% (20×)" suppression (N) | **Wrong** | Independent decoder, 2,000,000 shots per point (`checks/lab07_surface.cpp`): p_L = 1.43% (d=3), 0.627% (d=5), **0.270%** (d=7), ±0.01%. d=3→7 suppression is **5.3×**, about 2.3× per step. The 0.09% is 2 failures in 2,200 shots (script prints Λ₅→₇ = 9.15; true 2.3). |
| 3 | Threshold chart, "computed live in Python" (N) | Caveat | Values are pasted constants. Re-running the script (path rewritten) reproduces them exactly, but with 2,200–3,500 shots they are noisy (e.g. d=7 p=3% is 3× low; d=3 p=3% 1.80% vs 1.43%). Chart does not say it is stored data. |
| 4 | "p_c ≈ 9.8%" (N) | Caveat | Nothing computes it. My curves cross at ≈9.2% (d=3/5) and ≈9.5% (d=5/7); the known large-d MWPM threshold for this noise is ≈10.3% ([Wang, Harrington, Preskill 2003](https://arxiv.org/abs/quant-ph/0207088), cited from memory). The page's own data already has d=7 worse than d=5 at p=9%. |
| 5 | Implicit scope: surface-code QEC / "Willow" (S, A) | Caveat | Only X errors, only Z checks, perfect syndrome measurement (code-capacity noise). Willow's results are circuit-level with Λ≈2.14 (from memory); neither limit is stated. |
| 6 | Badge "Logical State: INTACT" (N) | **Wrong** in one case | Click all five qubits of one row: 0 defects, so badge shows INTACT although a logical X has been applied (badge looks only at defect count until Heal is pressed). |
| 7 | Script docstring "exact MWPM" for the Monte Carlo (N) | Caveat | Greedy fallback above 14 defects at d=7 (0.07% of shots at p=9%, 0.7% at p=14%). No assertions in the script. |

## Lab 8 — Page Curve & Krylov (`page_krylov_viz.html`, `page_krylov_sim.py`)

**Overall: Materially wrong** (the chaotic-vs-integrable contrast). The Page curve itself is sound.

Check: `python3 lab-audit/quantum/checks/lab08_page_krylov.py`. All plotted data are pasted constants; a re-run of the project script reproduces them.

| # | Claim (class) | Verdict | Evidence |
|---|---|---|---|
| 1 | Page curve: 10-qubit peak 4.2791 vs Page's 4.2795 bits (T, N) | Correct | My Page formula gives 4.2795; 200 Haar states per cut give 4.2787. Stored arrays agree within 0.0085 bits (20-trial noise). |
| 2 | "Final S = 0.0000" / "information escaping (unitary)" (T) | Correct (trivially) | A globally pure state has zero entropy when all qubits are on one side; nothing in the model could give another value. |
| 3 | "Chaotic Peak: 22.22" Lanczos Krylov complexity (N) | Correct | Independent Lanczos: 25-realisation peaks 22.0–22.7 over four seeds. |
| 4 | "vs Integrable: 3.35"; chaos gives ~6.6× more complexity (N) | **Wrong** (not like for like) | The "chaotic" run starts in a uniform superposition; the "integrable" run starts on one site of a *disordered* chain (Anderson localisation caps it). With the same uniform start: disordered chain 12.3, Poisson-spectrum Hamiltonian 18.9, vs ≈22 for GUE. A clean (actually integrable) chain with one-site start reaches **29.9**, above the chaotic curve. |
| 5 | Badge "Quantum Island Switches On" at Page time (A) | **Wrong** | No island, gravity, extremal surface or Hawking radiation is computed; this is a random-circuit model of qubits. The island formula's name is attached to a progress-bar threshold (0.45–0.56). |
| 6 | "Black hole" evaporation, Hawking "paradox" line, area line (S, A) | Caveat | Straight lines S=k and 10−k drawn by hand as reference bounds; "black hole" is a random-state toy model. |
| 7 | One time slider drives both panels (S) | Caveat | Page-curve qubit count and Krylov time t∈[0,28] are unrelated models; the shared cursor suggests a link that is not there. The wavepacket strip is one realisation, the curve above it a 25-realisation average. |
| 8 | Script | — | No assertions. Prints `krylov_theoretical_D_over_2 = 23.5` as a target; late-time average of its own model is ≈18. |

## Lab 9 — Fibonacci Anyons & CHSH (`fibonacci_bell_viz.html`, `fibonacci_bell_lab.py`)

**Overall: Caveats.** Algebra and CHSH are right.

Check: `python3 lab-audit/quantum/checks/lab09_fib.py`.

| # | Claim (class) | Verdict | Evidence |
|---|---|---|---|
| 1 | R and F matrices; Yang–Baxter residual 3.8×10⁻¹⁶ (T, N) | Correct | Own matrices: 3.81×10⁻¹⁶. Live braid product is computed in the page. |
| 2 | Vacuum Hilbert dims 1,1,2,3,5,8,13; d_τ=φ (T) | Correct | Fusion-matrix powers (script output, standard result for N≥2 anyons). |
| 3 | "Braid H (5)", 99.29% (N) | Caveat | Value reproduces, but it is the unsquared trace overlap \|Tr(U†H)\|/2 (average gate fidelity ≈99.06%). The braid sends \|0⟩ to **38.2% / 61.8%**, not 50/50, which the page shows without saying it is the approximation error. The same score is reachable with 3 letters; length 12 reaches 99.78% (exhaustive search). |
| 4 | "Braid X (12)" 99.16% (N) | Correct | Reproduces; exhaustive best ≤12 is 99.36%. No optimality claimed. |
| 5 | S(θ)=\|3cosθ−cos3θ\|, S(45°)=2√2, classical bound 2 (T) | Correct | Matches \|Φ⁺⟩ expectation values to 1e-15 at all 91 slider positions; violation for 1°–68°. |
| 6 | Pairing of anyons and Bell test in one lab (A) | Caveat | The Bell pair is not produced by any braid; the panels are independent. |
| 7 | Script | — | No assertions. |

## Lab 10 — Shor QFT & Grover (`shor_grover_viz.html`, `shor_grover_lab.py`)

**Overall: Caveats.** Both plotted quantities are correct.

Check: `python3 lab-audit/quantum/checks/lab10_shor_grover.py`.

| # | Claim (class) | Verdict | Evidence |
|---|---|---|---|
| 1 | P(\|w⟩)=sin²((2k+1)θ₀); k*=6 (N=64), 12 (N=256); 99.995% in 12 steps (T) | Correct | State-vector simulation agrees to <1e-15; P=99.659% and 99.995%. |
| 2 | "err = 3.3×10⁻¹⁶" (N) | Caveat | Typed constant; the page evaluates only the closed formula, so it has no state vector to compare. Script value matches at the time of writing. |
| 3 | QFT spectrum, Q=256, for N=15, 21, 35 (N) | Correct | Page `computeQFTProbs` equals NumPy FFT to 2e-15. |
| 4 | "r = 6 → 21 = 3 × 7" and equivalents (N) | Caveat | Values are right but typed into `SHOR_CFG`; nothing extracts r from the displayed spectrum. |
| 5 | "Exact … Shor period-finding" (T, S) | Caveat | Q=256 is below the textbook requirement Q≥N² for N=21 and 35; a single measurement yields the full r by continued fractions with probability 0.28 (21) and 0.23 (35), 0.50 (15). Not mentioned. The comb is built by computing aˣ mod N classically (expected for a simulation). |
| 6 | Script finds r "via Continued Fractions" (N) | **Wrong** for N=21, 35 | It picks the tallest peak (k=128 → 1/2, k=64 → 1/4), which gives 2 and 4, then **brute-force searches multiples** until aᶜ≡1 mod N. The period does not come from the quantum data. No assertions. |
| 7 | "6 queries vs 32 classical" (T) | Correct | Average-case unstructured search ≈N/2; Grover's success is probabilistic (99.7%). |

## Lab 11 — Feynman Cornu & Slits (`feynman_path_viz.html`, `feynman_path_lab.py`)

**Overall: Caveats.** Standard textbook formulas, drawn correctly.

Check: `node lab-audit/quantum/checks/lab11_feynman.js`.

| # | Claim (class) | Verdict | Evidence |
|---|---|---|---|
| 1 | Σ e^{iS/ħ} gives a Cornu spiral; stationary region ∝√ħ (T, S) | Caveat | Correct for a **one-intermediate-point** Fresnel integral with S=πy²/2, not a full path integral (not stated). The core width 1.5√ħ is a chosen definition. |
| 2 | "Exact Fresnel phase = 45°" (T) | Caveat | True of the infinite integral. The drawn sum stops at \|y\|=2.6; its end-to-end arrow is off by up to 10° in phase and 19% in length across the slider. |
| 3 | "ħ → 0 (Classical)" (S) | Correct | Button sets ħ=0.06, where the stationary region visibly narrows. |
| 4 | "D² + V² = 1.0000" (T) | Caveat | Holds by construction (V=cos φ, D=sin φ typed in); it is not measured from the pattern. Equality needs balanced slits and a pure detector state; in general D²+V²≤1 ([Englert 1996](https://doi.org/10.1103/PhysRevLett.77.2154), cited from memory). |
| 5 | Double-slit intensity I(x) (S) | Caveat | Gaussian envelope e^{−0.28x²} and fringe frequency are hand-chosen; no slit diffraction is computed. |
| 6 | "Observer Det 50%" and button "50/50 (45°)" | Caveat | The percentage is angle/90°. At "50%" the page itself shows V=D=0.71. |
| 7 | Script | — | No assertions. Its complementarity "check" is D²+V²=sin²+cos²; the "partial trace" in its comment is not performed. |

## Lab 12 — Tunneling & Wigner Negativity (`tunneling_wigner_viz.html`, `tunneling_wigner_lab.py`)

**Overall: Caveats.** Live solver and Wigner formulas are correct; the app's headline numbers belong to a different initial state than the page runs.

Checks: `node lab-audit/quantum/checks/lab12_page.js`, `python3 lab-audit/quantum/checks/lab12_exact.py`.

| # | Claim (class) | Verdict | Evidence |
|---|---|---|---|
| 1 | Live unitary split-operator solver (N) | Correct | Page solver: norm 1.0000000000 after t=60; max P_R 98.90% at t≈57 vs my finite-difference diagonalisation 98.79%. |
| 2 | "E < V₀" tunnelling (T) | Correct | Lowest doublet 1.673, 1.729; start state ⟨E⟩=1.86; barrier 4.0. |
| 3 | Label "⟨E⟩≈1.7" (N) | Caveat | Typed. The page's Gaussian start has ⟨E⟩=1.86 (1.48 at ε=0.25); 1.70 is the script's two-level state. |
| 4 | "99.64% tunnelling, 102× detune collapse" (app claim) (N) | Caveat | Script reproduces (99.64% / 0.98%; mine 99.68% / 1.02%) with a (ψ₀+ψ₁)/√2 start. **The page** gives 98.9% / 4.7%, a **21×** collapse. |
| 5 | W₁(0,0)=−1/π; Fock and cat Wigner formulas; Hudson note (T) | Correct | Standard Laguerre/cat forms. |
| 6 | Negativity and purity readouts (N) | Caveat (minor) | Computed live, but the plotted window clips the tails: cat v=1 shows 0.57 (true 0.581, α=1.95), v=0.5 0.27 (0.279), Fock \|3⟩ 0.97 (0.977). |
| 7 | "negative quasiprobability (quantum fuel)" (A) | Caveat | Negativity is a resource only in particular computational settings; none is simulated here. |
| 8 | Tilt slider (S) | Caveat (minor) | Changes the potential under the running state without restarting (the ε buttons restart), so slider readings depend on history. |
| 9 | Script | — | No assertions. |

## Lab 54 — Contextuality & Magic States (`contextuality_magic_viz.html`, `contextuality_magic_lab.py`)

**Overall: Materially wrong** (distillation tab uses the wrong magic state and the wrong "bound magic" region). The Mermin–Peres tab holds up.

Check: `python3 lab-audit/quantum/checks/lab54_magic.py`. Source: [Bravyi & Kitaev 2005](https://arxiv.org/abs/quant-ph/0403025) (read on ar5iv).

| # | Claim (class) | Verdict | Evidence |
|---|---|---|---|
| 1 | Square products +I,+I,+I,+I,+I,−I; 0/4,096 classical strategies win 9/9; max 8/9 (T) | Correct | Own operators and exhaustive search. |
| 2 | Quantum strategy wins 9/9 on \|Φ⁺⟩⊗\|Φ⁺⟩ (T) | Caveat | True only if Bob measures the **transposed/conjugate** observables. If both measure the labelled operator, as the page text suggests, the win rate is 55.6%. The script does apply the transpose; the page never says so. |
| 3 | "Quantum Win Rate 100%" and "WIN!" transcript (N) | Caveat | Not computed from any state: the page picks Bob's triple by filtering to those that match Alice, so it cannot lose. The sampled distribution is the right one. |
| 4 | ⟨χ_PM⟩=6 vs noncontextual 4, state-independent (T) | Correct | Cabello's inequality; static display. |
| 5 | 15→1 map, p≈35p³, p_c=14.15%, 8%→3.6e-9 in 3 rounds (T, N) | Correct (as a formula for H-type input) | Page `bkStep` and my formula give 2.317e-2, 4.681e-4, 3.595e-9; threshold 0.141480. |
| 6 | The 15→1 protocol distils the drawn state \|T⟩ on the (1,1,1)/√3 axis (T) | **Wrong** | In Bravyi–Kitaev the 15-qubit protocol is for **H-type** states (edge axis, F_H≈0.927, p≈14.1%). T-type (face axis, drawn here) uses the **5-qubit** protocol with p≈17.3%. |
| 7 | "BOUND MAGIC · ABOVE 15→1 THRESHOLD" for 14.15%<p<21.13%; "classically simulable" only above 21.13% (T) | **Wrong** | 21.13% is the octahedron face for the T axis. For the H-type states that 15→1 takes, the octahedron boundary is p=(1−1/√2)/2=**14.64%**; the "18% (Fails)" preset is a stabilizer mixture, not bound magic. |
| 8 | "Contextuality outside the Stabilizer Octahedron fuels universal quantum computing" (A) | **Wrong** as stated | The contextuality⇔magic result is for odd-prime-dimensional qudits ([Howard et al. 2014](https://arxiv.org/abs/1401.4174), cited from memory). For qubits the Mermin square shows contextuality even for stabilizer states (the page's own "even on I/4"), so it cannot be the marker. The two tabs are not linked by this lab's mathematics. |
| 9 | "p_c" distillability pill below 14.15% (T) | Caveat | Assumes perfect Clifford gates and a particular (twirled) noise model; not stated. Acceptance probability and input cost (15 per round, 29% accept at first round from 8%) are not shown. |

## Lab 60 — Josephson & SQUID (`josephson_squid_viz.html`, `josephson_squid_lab.py`)

**Overall: Materially wrong** (Shapiro-tab readouts and washboard picture). The SQUID tab is sound.

Check: `node lab-audit/quantum/checks/lab60_squid.js`.

| # | Claim (class) | Verdict | Evidence |
|---|---|---|---|
| 1 | I_max=2I_c\|cos πΦ/Φ₀\|; Φ₀=h/2e (T) | Correct | Symmetric junctions, β_L=0 (the symmetry assumption is unstated). |
| 2 | Finite-β_L screened curve (N) | Correct | Page Newton solver vs brute force: worst difference 4e-4 I_c over β_L 0.05–1.6. |
| 3 | "Fluxoid winding n" (S) | Caveat | It is round(Φ_ext/Φ₀), not computed from the screening solution. |
| 4 | "Modulates identically to a double slit" (A) | Caveat | Double-slit intensity goes as cos²; I_max goes as \|cos\|. |
| 5 | ⟨V⟩ and ⟨V⟩/Ω readouts, "Step n=1!" (N) | **Wrong** | Averages cover 36 time units = 4.58 drive periods (not whole periods). On the true n=1 plateau the page reads **0.955–0.980**, never 1.000; the default view shows 0.973. n=2 is flagged "locked" on 4 of 12 plateau points, n=3 on 0 of 5. |
| 6 | "Razor-flat" quantized steps in the drawn I–V (T, N) | Caveat | The theorem holds (V=nħω/2e); the drawn curve is only flat to a few % for the reason above. Readout also takes the next grid point ≥ i_bias (step 0.047), despite the comment "interpolated". |
| 7 | "Exact √(i²−1)" preset and legend (N) | **Wrong** | At the preset i=1.40 the readout is **0.941**; √(1.4²−1)=0.980 (0.989 at the grid point actually used, 1.406). Worst curve error 0.076 near i=1.08. |
| 8 | Tilted washboard U=−cos φ − i φ (S) | **Wrong** picture | Drawn slope is 0.28·min(i,1.6), so ≤0.45: minima never disappear, even at i_bias=3 where the stated potential is monotonic. The ball is shown "running" through wells. The rf drive is omitted from the drawing. |
| 9 | Hysteresis at β_c=4: switch ≈1.0, retrap ≈0.575 (N) | Correct | Page: 1.031 and 0.563 (within grid spacing). |
| 10 | "Defining the Volt worldwide" (T) | Caveat | Josephson arrays *realise* the volt; since 2019 the SI units are defined by fixed h and e ([BIPM](https://www.bipm.org/en/publications/si-brochure)). (BIPM page not re-read.) |
| 11 | App claim "Shapiro steps n=1,2 to 5.1e-4" (N) | **Wrong** for n=2 | Script prints n=1 error 5.1e-4, n=2 error **1.06e-3**. It also uses Ω=1.0, i_rf=1.4, not the page's Ω=0.8, i_rf=1.6, and selects "locked" points by \|V−n\|<2e-3 before reporting their error. No assertions. |

## Lab 84 — Phononic & Topological Sound (`phononic_topological_sound_viz.html`, `phononic_topological_sound_lab.py`)

**Overall: Materially wrong** (protection claim overstated; typed and mislabelled readouts). The Bragg-gap numerics are correct.

Check: `python3 lab-audit/quantum/checks/lab84_phononic.py`.

| # | Claim (class) | Verdict | Evidence |
|---|---|---|---|
| 1 | Diatomic Bloch bands, gap [√(2/m₂), √(2/m₁)] (T) | Correct | Standard result. |
| 2 | 12-cell transmission, −100.7 dB at ω=1.13 (N) | Correct | Page transfer matrix equals my direct linear solve (8.54e-11). Ideal lossless chain. |
| 3 | Badge above the optical band (N) | **Wrong** | For m₂≳3.3 and high ω (e.g. m₂=4.5, ω=1.58) the badge reads "PASSBAND · Transmission 0.0% (\|Tr T\| = 2.58 ≤ 2)". It is a stop band. |
| 4 | "Bloch Proof Err 8.88e−16 ✓", "Veselago Aberration 4.44e−16 ✓", header chips (N) | **Wrong** | Typed strings, shown unchanged for every slider setting, including positive-index ones where there is no focus at all. |
| 5 | Domain-wall mode at ω²=k₁+k₂, 97.8% within ±3 sites (N) | Correct | Own diagonalisation: 2.2000, 97.8%. |
| 6 | Mode is pinned under ±15% disorder because of topology; "disorder-immune topological *acoustic* mode" (A) | **Wrong** as stated | The page fixes every on-site value at k₁+k₂ regardless of the springs. Then **any** 41-site chain, with random bonds or no wall, has an exact mode there (parity counting). In the page's "trivial" preset that mode is still pinned, 89% on the end sites. In an actual spring–mass chain (on-site = sum of adjacent springs) the wall mode sits at ω²=1.39 and moves by up to 0.15. The model is only a coupled-resonator tight-binding one with ideal equal resonators; the page does not say so. |
| 7 | γ_Zak = π / 0 readout (T) | Caveat | Chosen by `k1 < k2`, not computed by the page; Zak phase depends on the unit-cell convention. |
| 8 | ρ<0, κ<0 window [1.06,1.36]; n=−1 near ω=1.22 (S) | Correct | Lorentz-resonator model with chosen parameters (n=−0.995 at the preset). |
| 9 | Preset "Strong Negative (n ≈ −2.3)" (N) | **Wrong** | At its ω=1.12 the page's own function gives n=**−3.38** (ρ=−2.33; the label appears to quote ρ). |
| 10 | "Matched", "PERFECT DOUBLE FOCUS", flat lens (S, A) | Caveat | Only n=−1 is matched, not impedance: ρ=−0.74, κ=−1.34 gives Z≈0.74 and 2% reflection per face, plus loss. A perfect lens needs ρ=κ=−1. Rays are geometric optics; focus markers are placed by formula. |
| 11 | Live diatomic chain animation (S) | Caveat | Hand-built cosine with decay, using \|trace\| (so passband wavelength is wrong where the trace is negative); no dynamics solved. |
| 12 | Script | — | Has real assertions. Its disorder "min localisation 99.5%" uses a ±4 window against ±3 for the clean 97.8%. |

## Lab 91 — QKD (BB84 / E91) (`qkd_bb84_e91_bell_viz.html`, `qkd_bb84_e91_bell_lab.py`)

**Overall: Caveats.** Simulation, thresholds and curves are correct; two statements are false and the security assumptions are mostly missing.

Check: `node lab-audit/quantum/checks/lab91_qkd.js`.

| # | Claim (class) | Verdict | Evidence |
|---|---|---|---|
| 1 | Intercept–resend QBER=p/4, half the photons sifted (T, N) | Correct | Page simulator, 2e6 photons: 0.0602 / 0.1097 / 0.2502 at p=24/44/100%. |
| 2 | r=1−2h₂(Q), Q_c=11.0028% (T) | Correct | Shor–Preskill; root reproduced. Asymptotic. |
| 3 | E91 angles, S=2√2·V, Bell wall Q=14.64% (T) | Correct | State-vector singlet S=2.828427. |
| 4 | χ_DI(S) bound, Q_DI=7.149% (T) | Caveat | Matches the Acín et al. 2007 formula ([PRL 98, 230501](https://doi.org/10.1103/PhysRevLett.98.230501), formula from memory, paper not re-read); it assumes **collective** attacks and closed loopholes. Page says "even if Eve built the detectors" with neither condition. |
| 5 | "**Any** eavesdropper … leaves an unmistakable 25% QBER scar" (T) | **Wrong** | 25% is for intercept–resend of **every** photon. The page's own "Stealth" preset gives 6%. Smarter attacks trade information for less disturbance, which is why the 11% rate bound is needed. |
| 6 | Status pill "BB84 OK, DI-QKD ZERO" (N) | **Wrong** for 11%<Q<14.64% | At Q=12% or 14% the BB84 rate on the same page is 0. The pill only checks S>2. |
| 7 | "99.999% caught in 40 test bits" (N) | Caveat | 1−0.75⁴⁰=0.999990 is P(at least one error) on a noiseless channel with full Eve. With the page's abort rule (QBER>11%, ≥5 errors) it is 98.4%; a 5%-noise honest line shows ≥1 error 87% of the time. |
| 8 | "Eve Holevo χ=h₂(Q)" (T) | Caveat | Bound for the optimal attack, not what the simulated intercept–resend Eve learns (0.22 bits, not 0.5, at Q_c). |
| 9 | "Guaranteed by the laws of physics", "unconditionally secure" (S) | Caveat | No mention of the authenticated classical channel, ideal single photons or ideal devices, or finite-key effects. |
| 10 | BB84 "SECURE KEY ✓ / ABORT" verdict (S) | Caveat | Applied to the raw observed QBER of a few dozen bits with no confidence interval. |
| 11 | Script | — | Has real assertions. |

## Lab 96 — Lattice Gauge & Wilson Loops (`lattice_gauge_wilson_viz.html`, `lattice_gauge_wilson_lab.py`)

**Overall: Materially wrong** (flux-tube tab's units and numbers; typed "verified" data and status). The 2D Monte Carlo and gauge invariance are correct.

Checks: `node lab-audit/quantum/checks/lab96_page2d.js`, `checks/lab96_z2_3d.cpp`. Source: [Bali et al. 2005](https://arxiv.org/abs/hep-lat/0505012).

| # | Claim (class) | Verdict | Evidence |
|---|---|---|---|
| 1 | Local gauge transforms leave plaquettes and Wilson loops invariant (T, N) | Correct | Page functions: max plaquette change 1.3e-15 (U(1)), 0 (ℤ₂). |
| 2 | "LOCAL GAUGE INVARIANCE VERIFIED · \|ΔS_W\| = 0.00e+00" pill (N) | **Wrong** as a readout | Static text, never updated; S_W is never computed (only ΔW(2,2)). |
| 3 | "links flipped" count, ℤ₂ global scramble (N) | Caveat (minor) | Estimate (2 per flipped site): page reports 140, actually changed 136 in one run. |
| 4 | 2D area law W=P^(RT), P=I₁/I₀ or tanh β (T, N) | Correct | Page Metropolis over 20,000 sweeps is within 0.0005 of exact P for β=0.2–3.5. The live readout is one 12×12 configuration, so it fluctuates. |
| 5 | "Explains quark confinement from first principles" (A) | Caveat | 2D ℤ₂/U(1) (confines trivially) and 3D ℤ₂, not SU(3) QCD with quarks. |
| 6 | Flux tube breaks at V=2m_q=4.8, R in fm, σ in GeV/fm (S) | **Wrong** | Break at R=5.3 fm (preset snaps at 6.8 fm). Lattice QCD finds string breaking at **≈1.25 fm**. Nothing in this tab is simulated: V=σR and −1.2/R are drawn formulas with a typed threshold. |
| 7 | F=σ≈16 tons (N) | Correct (order) | 0.9 GeV/fm = 14.7 metric tonnes-force (16.2 US tons); unit not specified. |
| 8 | β_c=0.7614 from sinh2β sinh2J=1 with 3D Ising J_c (T, N) | Caveat | Duality is exact; **J_c is only known numerically**, so "exact β_c" is not. |
| 9 | "VERIFIED 8×8×8" table (N) | Caveat | Typed constants. The β=0.25 and β=0.68 points are **not produced by the script** (it runs 0.35, 0.55, 0.76, 0.90, 1.15). My 8³/16³ heat bath: all plaquettes within 0.01; W(2,2) at β=0.35 is 0.014 (page 0.021). |
| 10 | "Area law → perimeter law" at β_c (T) | Caveat | The theorem is standard, but a single W(2,2) value (0.11→0.998) cannot distinguish the two laws; nothing here tests it. |
| 11 | App claim "0.03% plaquette err at β=2.5 & χ(2,2) 0.0% err at β=1.5" (N) | Caveat | Cherry-picked across β: the same run gives plaquette error 0.52% at β=1.5 and χ(2,2) error **8.9%** at β=2.5. |
| 12 | Script | — | Has some assertions. |

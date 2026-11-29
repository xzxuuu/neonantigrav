# Audit ledger: labs 79-83, 85-87 (audit only, no project file modified)

Verdicts: Correct / Caveat (true only with a qualification the page does not give) / Wrong / Unverified.
Overall: Sound / Caveats / Materially wrong. Check scripts are in `checks/`; run commands are given per lab, from `~/Documents/neonantigrav`.
All reading and running was on a scratchpad copy of `~/Desktop/neonantigrav`.

## Summary

| Lab | Page | Overall | Headline finding |
|---|---|---|---|
| 79 | retrocity_palindrome | Caveats | Arithmetic holds; base-8 cell says "PALINDROME" and "carry breaks mirror" together |
| 80 | adscft_holography | Caveats (borderline) | Mutual information said to "jump" (it is continuous); LQG area drawn on a 2+1-D BTZ horizon |
| 81 | chladni_cymatics | **Materially wrong** | Nodal-domain readout wrong on 4 of 5 presets; degeneracy readout wrong |
| 82 | musical_tuning_tonnetz | Caveats (borderline) | 19- and 31-TET ticked as continued-fraction "champions" |
| 83 | wavelet_gabor_scattering | **Materially wrong** | "Equal-area Heisenberg cells" are not; text says >55% where the page reads 34.8% |
| 85 | replicator_ess_dynamics | **Materially wrong** | "Retaliators drive Hawks extinct": the page's own orbits end at 50/50 Hawk-Dove |
| 86 | may_ecosystem_rmt | **Materially wrong** | P(stable) curves are typed logistics; "persistent chaos" webs mostly settle |
| 87 | vicsek_active_matter | **Materially wrong** | 180 birds labelled 200; GNF exponent plot is two drawn lines; vortex mill imposed by a ring force |

Totals: Sound 0, Caveats 3 (two borderline), Materially wrong 5.
Claim rows: 40 Correct, 39 Caveat, 30 Wrong, 1 Unverified.


## Lab 79: retrocity_palindrome_viz.html / retrocity_palindrome_lab.py. Caveats

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | 12×21=252 is the only 2-digit mirror product (a<c) that is a palindrome, base 10; 12²=144↔21²=441 | Correct | Own scan. The script asserts uniqueness only for the carry-free set; it never asserts no carry case is a palindrome (true anyway) |
| 2 | Palindrome whenever a²+c²<b; gold-cell counts per base | Correct | Algebra and scan, bases 6-16; matrix and arc computed live |
| 3 | Cell readout "Carry-Free: NO (carry breaks mirror)" | **Wrong** | Base 8 preset, click 36 or 47: reads "PALINDROME ✓" and "carry breaks mirror" together ((a,c)=(3,6),(4,7),(3,3); also bases 7, 11, 14, 15). Carry-free is sufficient, not necessary |
| 4 | Panel "SIX-WAY observatory convergence of 252" | **Wrong** (minor) | Five rows are listed. The five identities themselves are right |
| 5 | 450/450 cases give 1089; ≡0 mod 9 / mod 11; 1089×9=9801; 2178×4=8712 | Correct | 45 (a>c) × 10; script asserts all. Script docstring says "360 cases" |
| 6 | 1/9801 gives 00..97, 99; 98 skipped; period 198 | Correct | Script's Decimal check; order of 10 mod 99² is 198 |
| 7 | 252°+108°=360°, ζ₁₀ conjugates, 2cos=±φ, ±1/φ; 36° dodecahedron defect, 20×36=720 | Correct | Elementary; readouts computed |
| 8 | τ(1..5)=1,−24,252,−1472,4830 | Correct | Own product expansion |
| 9 | τ(2)=−24 "(the 4D 24-cell kissing number!)"; links of τ(3)=252 to the 252° angle | Caveat | Numerical coincidences presented as connections; the 24 in τ(2) is the exponent in Δ |
| 10 | 987 of 1..1000 reach a palindrome, 13 candidates led by 196; peak 24 steps at 89, 98 | Correct | Own sweep, 500 iterations |
| 11 | Button "89 (24 steps! Record)" | Caveat | Record only for small n: 10911 takes 55 steps (own run) |
| 12 | 196 readout "NO PALINDROME IN 45 STEPS (LYCHREL!)", status "Diverges" | Caveat | 196 being Lychrel is open; 45 steps cannot show it. The sidebar and button ("∞?") do say it is open |
| 13 | Base-2 22 is proven never to reach a palindrome | Correct | Known theorem (from memory); own run shows the growing pattern 10 1^k 01 0^k. The proof is not reproduced here |
| 14 | Script: "verifies the EXACT 4-step template 10[1^k]01[0^k]00" / "Base-2 Proof" | **Wrong** (script) | No term matches that template (trailing "00" is extra); the script only asserts non-palindrome, starts "10", ends "00" over 52 steps |
| 15 | Attribution to Egan / Marshall / Dee | Unverified | No sources consulted |

Grade: arithmetic headlines hold; the false items are a per-cell explanation, a count in a panel title and script wording.
Check: `python3 lab-audit/batch-79-87/checks/lab79_retrocity.py`.

## Lab 80: adscft_holography_viz.html / adscft_holography_lab.py. Caveats (borderline)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | S=L/4G with c=12 matches (c/3)ln((2/ε)sin(Δθ/2)); 64-pt quadrature 7.79e−12 | Correct | Formula checked; script rerun prints 7.79e-12; quadrature error is asserted |
| 2 | Two-interval transition at 2α=90°, connected wedge holds ⊙, I=(2c/3)ln tan α | Correct | Own I(2α): 0 up to 90°, 3.762 at 116° |
| 3 | "Mutual Information **jumps** to I(A:B)=…>0"; tip: "**discontinuous** … mutual-information phase transition" | **Wrong** | I is continuous: 0.00014 at 90.001°, 0.14 at 91°. The page's own formula gives ln tan 45°=0 and its own plot is continuous. What jumps is the minimal surface and the slope of I |
| 4 | Bulk probe "RECOVERABLE" inside W(A); r_min; S(A) readouts | Correct | Wedge test and closest-approach formula checked by reading; computed live |
| 5 | "[[5,1,3]] perfect tensor, 20/20 cuts unitary err 0.00; 10/10 two-qubit erasures F=1.000000" | Correct | Script rerun reproduces. The two tiles on the page are typed strings, not computed there |
| 6 | Presets: 12/20 and 9/20 keep ⊙, 8/20 (60%) loses it; ring-only keeps it | Correct | Own exact GF(2) stabilizer calculation of the 6-tensor network: I(⊙:kept)=2, 2, 0 for the first three |
| 7 | labs.json "{5,4} centre survives 55% erasure"; page "survives even 55% boundary erasure" | Caveat | One chosen pattern (button says "strategic"). Erasing 2 legs on 3 pentagons (6/20 = 30%) already loses ⊙ exactly; 87% of random 9-qubit erasures are not fully recoverable. The network is 6 tensors (one ring), not the infinite {5,4} code |
| 8 | Δθ*=307.7° at r₊=0.75; S_BH=πc r₊/3; S(A)−S(Aᶜ)=S_BH beyond it | Correct | Own bisection 307.73°; slider ends give 244.4° and 333.5° |
| 9 | "BTZ wrap … err 3.55e−15" as a check | Caveat | The saturation test is an algebraic identity of the two saddle formulas and cannot fail |
| 10 | BTZ disk picture ("Direct Geodesic", wrapped saddle, horizon) | Caveat | Schematic, not said: the direct curve is a hand-shaped dip, horizon radius is min(0.46, 0.14+0.22r₊), the other curve is a pure-AdS circle |
| 11 | "LQG spin-network punctures piercing the BTZ horizon"; A=8πγℓ²Σ√(j(j+1)) shown for it | **Wrong** | BTZ is 2+1-dimensional: its horizon is a circle with a length, and the 3+1-D LQG area spectrum does not apply to it. The printed LQG area does not change with r₊ (S_BH does) |
| 12 | γ=0.237533, ΔA_min=5.170 ℓ_P² | Caveat | Value of the DLM/Meissner counting (own solve); the SU(2) counting gives 0.274 and is not mentioned on the page |
| 13 | Header: "mathematical theorem of the Circumpunct ⊙: a bulk point emerges holographically from entanglement" | Caveat | Not a theorem; AdS/CFT is a conjectured duality and nothing here derives bulk points |
| 14 | labs.json "60/60 SSA & I₃≤0" | Correct | Script rerun; holds for contiguous arcs |
| 15 | Script docstring: Σ(2j+1)e^{−2πγ√(j(j+1))}=1 → γ=0.237533; L=2 arccosh(1+2r²sin²/(1−r²)); "32-pt" | **Wrong** (docstring) | With 2j+1 the root is 0.2741 (own solve); the code uses multiplicity 2. Length formula and point count also differ from the code |

Grade: borderline. Every number checked is right; the Wrongs are the word "jumps/discontinuous" for mutual information and the LQG-on-BTZ picture. Materially wrong if the discontinuity wording is taken as the headline of the two-interval mode.
Check: `python3 lab-audit/batch-79-87/checks/lab80_adscft.py` (numpy).

## Lab 81: chladni_cymatics_viz.html / chladni_cymatics_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | "Nodal Domains: N regions" readout | **Wrong** | Preset (2,5)− shows 10, true 12; (4,7)+ 16, true 18; (1,4)+ 8, true 10; (3,8)− 18, true 22. Default (3,5)+ (16) is right. The 60×60 flood fill merges regions at crossing nodal lines. Own count at 1500² and 2001² agrees |
| 2 | "Degeneracy 1× (Unique)" / "2× (u+ ⊥ u−)" | **Wrong** | Typed from m==n. (5,5) says unique but shares k²=50 with (1,7),(7,1); (1,8) says 2× but k²=65 is also (4,7),(7,4); (2,9) likewise with (6,7) |
| 3 | m=n with α=−45° | **Wrong** (state) | u ≡ 0 (amplitude factor 1e−16), yet m=n=3 reads "Nodal Domains 82 regions" (sign of rounding noise) with a pitch |
| 4 | "Chladni plate", grains lock onto "exact Helmholtz nodal lines" | Caveat | cos·cos modes solve the Neumann membrane problem, not the free-edge biharmonic plate equation that governs a real Chladni plate; approximation not said |
| 5 | Degenerate mix α keeps the frequency; u+⊥u−; k²=π²(m²+n²) | Correct | Algebra; quadrature in script is genuine |
| 6 | Sand settles on u=0; "mean \|u(sand)\|" live | Correct | Computed from the grains each frame |
| 7 | labs.json "1,200 sand grains drop mean \|u\| −99.8%" | Caveat | Script uses 1200 grains, Gaussian kicks 0.045, 260 steps; the page uses 2400 grains, uniform kicks 0.026\|u\|+0.00025. The −99.8% is the script's |
| 8 | "Helmholtz residual 3.64e−16" (plate) and 3.87e−16 (Faraday, N=3..12) | **Wrong** (as verification) | Both Laplacians are written analytically as −k²×the same terms; the assertions cannot fail. Typed on the page, with "rotational drift 1.37e−14" |
| 9 | "25/25 Courant nodal domains" | Caveat | A theorem; tested on pure product modes only |
| 10 | Bessel zeros, ratios 1.00:1.59:2.14:2.30 and all button ratios | Correct | scipy zeros |
| 11 | "Weyl count (k≤16) 55 vs 56.17" | Correct | 55 eigenvalues counted; k²/4−k/2+1/6=56.17 (three-term form). Typed on page; "k" here is wavenumber, elsewhere radial index |
| 12 | Fourier "k-ring (N wavevectors)" for odd N | Caveat | cos(k·r) carries ±k: the N=5 field has 10 Fourier spots, N=7 has 14 |
| 13 | N=5/7/8/12 "Faraday water-dish quasicrystals mathematically identical to Penrose and Girih diffraction patterns" | **Wrong** | A finite sum of N cosines has only N or 2N Fourier points; a Penrose tiling's diffraction is a dense set of Bragg peaks. No Faraday (parametric) dynamics either |
| 14 | "Wave Phase φ" slider | **Wrong** (display) | For N=4,6,8,12 at φ=90° the field is identically zero (blank dish): φ multiplies the whole even-N field by cos φ; it is a spatial offset, not a time phase |
| 15 | Drum legend "Golden Rings/Lines: Exact Bessel Nodal Curves (J_m = 0)" | Caveat | Gold is wherever \|u\|<~0.065: (5,2) shows a solid gold disc at the centre; nodal diameters are zeros of cos mθ, not of J_m |
| 16 | N=3 "Triangular Lattice" vs N=6 "Hexagonal Honeycomb" | Caveat | At φ=0 the two normalised fields are identical (difference 3e−15) |

Grade: two live telemetry values on the main tab (nodal domains, degeneracy) are false for ordinary preset or slider states.
Check: `python3 lab-audit/batch-79-87/checks/lab81_chladni.py` (numpy, scipy).

## Lab 82: musical_tuning_tonnetz_viz.html / musical_tuning_tonnetz_lab.py. Caveats (borderline)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | 3¹²/2¹⁹=23.460¢, 81/80=21.506¢, schisma 1.954¢; audition intervals (+13.7, +21.5, −23.5¢) | Correct | Elementary recomputation |
| 2 | CF of log₂(3/2) gives 5, 12, 41, 53 | Correct | Own CF: [0;1,1,2,2,3,1,5,2], denominators 1,2,5,12,41,53,306 |
| 3 | "19-TET (CF Champion ✓)", "31-TET (CF Champion ✓)"; chart marks 5,12,19,31,41,53 as champions | **Wrong** | 19 and 31 are neither convergent nor intermediate-fraction denominators; neither improves the best fifth (the record holders are 1,2,3,5,7,12,29,41,53). Typed set CF_CHAMPS |
| 4 | 53-TET −0.068¢ fifth, −1.408¢ third; N-TET error curves | Correct | Computed live |
| 5 | Comma spiral drawing | Caveat | Overshoot angle magnified 6×; said only in a code comment |
| 6 | Tonnetz layout, 24 triads, P/L/R, (PL)³=6, (PR)⁴=8, (LR)¹²=24, group order 24 | Correct | All 24 triads drawn (48 triangles); cycle lengths follow from the page's ops |
| 7 | V−E+F=12−36+24=0; λ₂=3−√5=2/φ² | Correct | Own Laplacian spectrum 0.763932. Typed tiles |
| 8 | Harmonic timbre has roughness minima at 6:5, 5:4, 4:3, 3:2, 5:3, 2:1 | Correct | Own scan of the page's D(r): 1.2000, 1.2500, 1.3334, 1.5000, 1.6666, 2.0000 (also 7:6, 7:5, 7:4) |
| 9 | Legend "Deep Valleys = Physical Consonance (Zero Partial Beating)" | **Wrong** | D at the valleys is 0.45 (6:5), 0.40 (5:4), 0.33 (4:3) on a curve whose maximum is 0.89; only coinciding partials stop beating |
| 10 | "Stretched Bell k^1.18 (Octave shifts to 2.27!)" | Caveat | Valley is at 2.266, but the plot and slider stop at 2.04, so it cannot be seen |
| 11 | "Harmonic Shift max 0.0004" tile; "P5 vs √2" tile | Caveat | The first is typed (script's value) and stays up for bell and drum timbres; the second is computed |
| 12 | "proving William Sethares's theorem that timbre dictates scale" | Caveat | An illustration of Sethares's observation with a fitted roughness model, not a theorem or proof |
| 13 | Interval preset buttons | Caveat | Use rounded ratios: "P4 (4:3)" is 1.333 (497.6¢ instead of 498.0) |

Grade: borderline. Core tuning arithmetic and group theory hold; Materially wrong if the false "CF Champion ✓" ticks on two of six temperament presets are counted as headline readouts.
Check: `python3 lab-audit/batch-79-87/checks/lab82_tuning.py` (numpy).

## Lab 83: wavelet_gabor_scattering_viz.html / wavelet_gabor_scattering_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | σ_t·σ_ω ≥ ½, equality for Gaussian atoms; Hann 0.5131; Laplace 0.7071 | Correct | Own quadrature 0.51312, 0.70709. Tiles are typed |
| 2 | Boxcar "8.876" | **Wrong** | σ_ω of a boxcar diverges; the number is a grid artifact (own grids give 13, 52, 209). The page adds "(→∞!)"; labs.json quotes 8.876 as a value |
| 3 | labs.json "Laplace 0.7083" | **Wrong** (labs.json, script) | True value 1/√2=0.7071, which the page itself shows |
| 4 | Scalogram boxes: "Equal-Area Heisenberg Cells (Δt·Δω = ½)" | **Wrong** (picture) | Fixed screen rectangles on a log-frequency axis: wavelet rows have Δt·Δf = 2.97, 1.80, 1.26, 0.99 (Δt·Δω 6 to 19); "fixed" STFT rows 4.93 to 0.46. Neither equal nor ½; ω₀ slider does not change them |
| 5 | DWT errors, gain "D4 Beats FFT by 2.79×" at 31/256 | Correct | Own run 3.70% vs 10.33%; badge and tiles computed live |
| 6 | "D4 beats FFT" as a general result | Caveat | Tab is fixed to the one "burst" signal (it has a step). With the lab's other presets at K=31, FFT wins: hop 0.60×, beats 0.33× |
| 7 | Badge at K=8..12 | **Wrong** | Reads "D4 Beats FFT by 0.81×!" when FFT has the lower error |
| 8 | ‖WᵀW−I‖=1.2e−14, 2 vanishing moments | Correct | Script asserts; typed on page (ramps are zeroed except at the periodic wrap) |
| 9 | Explain text: 4% warp gives Fourier ">55% error"; initial badge "58.6% vs 3.9% (15×)" | **Wrong** | The page's own signal gives \|FFT\| drift 34.8%, scattering 3.7% (about 9×); the live badge then overwrites the typed one but the ">55%" text and the header chip "Scattering: 15× Stable" stay |
| 10 | labs.json "58.6% → 3.9% (15.0×)" | **Wrong** for the page | Script uses carriers 68 and 92 and 56 paths; page uses 36 and 52 and 37 paths |
| 11 | Scattering is far more warp-stable than Fourier modulus, "why deep CNNs outperform raw FFT" | Caveat (headline) | Compares 128 unpooled \|FFT\| bins with 37 band-pooled norms. Control: \|FFT\| simply pooled in the same 8 bands drifts 3.6%, the same as scattering (3.7%), at every ε tried. The advantage shown comes from pooling, not from the modulus cascade |
| 12 | "Exact invariance" under pure shift; "err 1.67e−16" | Caveat | Holds, but \|FFT\| is equally shift invariant (0.0%) while the legend still says "Warped \|FFT\| (Breaks!)". Error value typed |

Grade: on-screen Heisenberg boxes are not what the legend says, and the scattering-tab text states a figure the page's own readout contradicts.
Check: `python3 lab-audit/batch-79-87/checks/lab83_wavelet.py` (numpy).

## Lab 85: replicator_ess_dynamics_viz.html / replicator_ess_dynamics_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Hawk–Dove–Retaliator: adding Retaliators "drives Hawks extinct and stabilizes the peaceful Dove–Retaliator boundary" | **Wrong** | With the page's matrix the Hawk–Dove 50/50 mix is still stable (Retaliator payoff there 0.05 vs 0.5). Two of the page's own three orbits end at (0.5, 0.5, 0), Retaliators extinct; 119/200 random starts do too. Visible on screen |
| 2 | Tile "Retaliator ESS ✓" | **Wrong** | Pure Retaliator and Dove earn the same against any D/R mix (all 1): neutral, not an ESS |
| 3 | dV/dt=(ε/2)‖x−x*‖², V=−⅓ln(27x₁x₂x₃); ε<0 spiral in, ε>0 spiral out to boundary | Correct | Own algebra |
| 4 | Jacobian ε/6 ± i(2+ε)/2√3 readouts; H=x₁x₂x₃ conserved at ε=0 | Correct | Own numerical Jacobian |
| 5 | Symmetric A=Aᵀ: df̄/dt=2Var≥0 | Correct | Standard identity |
| 6 | "Fisher Proof Err 2.30e−15", panel title "Fisher–Price variance law", shown for Hawk–Dove, Stag Hunt, PD | Caveat | Typed; the law holds only for A=Aᵀ (explain text says so) |
| 7 | "Symmetric A=Aᵀ? NO (Tragedy!)"; PD called an "asymmetric dilemma" | Caveat | PD is a symmetric game in standard usage; Stag Hunt labelled "Tragedy" |
| 8 | ESS markers, p*=V/4, Stag p=2/3, PD f̄ 3→1 | Correct | Algebra |
| 9 | Nowak–May rule, kaleidoscope for 1.8<b<2, cooperators persist at 1.85, die at 2.15 from the 80% soup | Correct | Own implementation: soup f_C 0.32 at 1.85, 0.005 at 2.15 |
| 10 | Slider label "(Defector Takeover)" for b>2 | **Wrong** (single seed) | "Seed Single D" at b=2.05 or 2.15 leaves 83% cooperators at generation 200 |
| 11 | Label "Chaotic Kaleidoscope!" at b=2.00 | Caveat | Boundary value; from the soup f_C≈0.001 |
| 12 | "Well-Mixed Nash 0.0%" | Correct | D dominates for b>1; typed |
| 13 | labs.json "48×48 … 26.0% at b=1.85, D₄ kaleidoscope 61.5%" | Caveat | Page lattice is 51×51; 61.5% is one transient generation (page single-D swings 22–79%, long-run mean about 35%) |

Grade: the Hawk–Dove–Retaliator headline is contradicted by the page's own plotted orbits.
Check: `python3 lab-audit/batch-79-87/checks/lab85_replicator.py` (numpy).

## Lab 86: may_ecosystem_rmt_viz.html / may_ecosystem_rmt_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | "Live Francis QR solver" eigenvalues, max Re, mode count | Correct | Page's solver on 300 random matrices: trace and tr(A²) identities to 3e−13 |
| 2 | Allesina–Tang ellipse a=Γ(1+ρ), b=Γ(1−ρ), Γ_c=1/(1+ρ), 2.86× at ρ=−0.65 | Correct | Construction gives pair correlation ρ and variance σ²; asymptotic (finite-S, S=44: P(stable)=0.58 at 2.86) |
| 3 | Eigenvalue plot at slider extremes | Caveat | Points outside Re∈[−3.8,1.9], \|Im\|≤2.9 are silently dropped (reachable: Γ=1.75 with \|ρ\|=0.85) |
| 4 | "Predator–Prey (ρ<0)", "Mutualism/Comp" | Caveat | Correlated Gaussians: at ρ=−0.65 about 27% of linked pairs have same-sign entries |
| 5 | "Allesina & Tang solved the paradox" | Caveat | They give how interaction type moves the bound; the √S limit remains |
| 6 | Cliff plot "Stability Probability P(Stable) vs Complexity Γ" for three architectures | **Wrong** | Nothing is sampled: curves are the typed logistic 1/(1+e^{14(Γ−Γc)/max(.5,Γc)}). Own 200-draw estimates at S=44 differ: mutualism Γ=0.6: 0.80 vs drawn 0.53; pred–prey Γ=3.2: 0.36 vs 0.16 |
| 7 | σ_g=3.2 "Bunin persistent chaos … endless boom–bust turnover"; badge "BUNIN CHAOTIC TURNOVER" | **Wrong** | With the page's own gLV code only 8/40 webs still fluctuate at t≈600–720; the rest have settled. Badge is chosen by σ_g>2.0, not measured |
| 8 | Badge "UNIQUE FIXED POINT" for σ_g ≤ 2.0 | **Wrong** | Includes σ_g=1.5–2.0, above the page's own √2 threshold; 4–7 of 40 webs keep fluctuating there |
| 9 | Threshold "σ√(Sφ)=√2" | **Wrong** | Bunin: σ_g=σ√S=√2 (where φ=½), equivalently σ√(Sφ)=1 (from memory). The page mixes the two forms |
| 10 | gLV abundances | Caveat | Clamped to [1e−5, 8]; 5/40 webs at σ_g=3.2 and 20/40 at 3.8 hit the cap, hiding unbounded growth; not said |
| 11 | 2D LV H(x,y) and "closed Hamiltonian orbit" | Caveat | Invariant right; orbits are clamped to the plot window (x≤6.4, y≤5.4), so at α=2.0 or γ=1.6/α=0.5 default orbits are flattened and not closed |
| 12 | "LV H drift 3.43e−12", "Γ_c 1.00 (100→0%)" tiles | Caveat | Typed script values |
| 13 | labs.json "Bunin gLV chaos (S=40, σ=0.125, div=0.223)" | Caveat | Script uses 40 species and one seed; page uses 24 |
| 14 | labs.json Girko radius 0.8367 vs 0.8539; max Re −0.560/+0.386/+1.026 | Correct | Script rerun reproduces; single draws |

Grade: two of the three tabs show results that are not what they say (hand-drawn probability curves; "persistent chaos" mostly absent).
Check: `node lab-audit/batch-79-87/checks/lab86_may.js`.

## Lab 87: vicsek_active_matter_viz.html / vicsek_active_matter_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | "200-bird Vicsek flock" / "200-AGENT VICSEK FLOCK" | **Wrong** | The page simulates 180 (`VC_N = 180`) |
| 2 | GNF panel: lines "Active Flock ΔN ~ ⟨N⟩^0.80 (Toner–Tu)" and "α≈0.80" | **Wrong** | Two straight segments drawn at typed screen slopes 0.8 and 0.5. Neither page nor script measures ΔN against ⟨N⟩ or fits any exponent |
| 3 | "Fano = 28.56× Poisson" (tile, badge, labs.json "Giant Number Fluctuations") | Caveat | One script run (N=220, v₀=0.5, 5×5 bins) of clumping at one box size; not a scaling result. The page's own flock at η=0.35 averages Fano ≈4.8 |
| 4 | "Verified Python Vicsek Curve" Φ(η) with live dot from tab 1 | Caveat | Typed points, including η=0 and 5.4 that the script never runs; script uses N=220, v₀=0.5, R=1, page flock N=180, v₀=0.18, R=1.15 |
| 5 | Order at low η, disorder at high η; live Φ, M_rot, Fano | Correct | Page stepper: Φ=0.99 (0.35), 0.73 (2.2), 0.09 (4.8) |
| 6 | "2D Mermin–Wagner BROKEN (v₀>0!)" shown by this flock | Caveat (headline) | Same code with v₀=0 also gives Φ=0.99 at η=0.35: at L=10 the order says nothing about motion or long range. The Vicsek/Toner–Tu result itself is established theory. Tile is static, shown even in the disordered gas |
| 7 | "CRITICAL BANDING" label | Caveat | Chosen from 0.30<Φ≤0.65; no band detection, and L=10 is too small for travelling bands |
| 8 | "Vortex Mill ⊙" as an outcome of the flocking birds (labs.json M_rot=0.934; script "emergent") | **Wrong** | Mill mode adds a harmonic force pulling every bird onto a ring of radius 2.8, plus walls. With that force removed M_rot=0.02–0.25; with it, birds started in random directions still mill (0.88–0.97). The ring is built in; not Vicsek dynamics, not said |
| 9 | ±½ winding, F=−ζπR x̂ for +½ (head-ward when extensile), zero for −½ | Correct | Own contour integral −3.141593, 0; sign and comet-head direction checked analytically |
| 10 | "+½ Force Error 8.44e−15", "−½ \|F\| 1.30e−16" | Correct | Script reproduces; typed on page |
| 11 | "Live Active Nematics torus" defects annihilate "attract" | Caveat | Plain passive angle averaging; ζ and activity play no part |
| 12 | N(+½)=N(−½), Σq=0 | Caveat | True identically for any angle field on a periodic grid (each edge counted twice with opposite sign), so it cannot fail and is not a test |

Grade: the agent count and the GNF exponent plot are false on the page; the mill is imposed by an added force.
Check: `node lab-audit/batch-79-87/checks/lab87_vicsek.js`.

## Browser pass

Scratch copy served on 127.0.0.1:8879 in the built-in browser, audio removed from each frame. `checks/browser_sweep.js`: every tab, every visible button, canvas clicks; slider ends repeated per tab for the sliders a button press had hidden. No script errors, no `NaN`/`undefined`/`Infinity` text, and no non-finite coordinates in the wrapped canvas calls, on all eight pages. On-screen states quoted above are reproduced by `checks/browser_states.js`. Screenshots checked by eye: labs 80 (two-interval, BTZ), 81 (drum), 83 (scattering), 85 (Hawk-Dove-Retaliator), 86 (cliff), 87 (nematic torus, fluctuation panel).

## Limits / not checked

- Audio was never played; pitch and timbre claims were checked from code only.
- Not every slider position was tried, only ends plus the states named above. Light theme and phone width were not checked. From code only: labs 80-83 and 85-87 test for a `light` class that `shared/lab-bridge.js` does not set (it sets `data-theme`), so their canvases are expected to stay dark in light theme. No colour-name mismatch was looked for beyond what the screenshots show.
- No screenshots of labs 79 and 82; HaPPY pentagon drawing (lab 80) and Faraday dish (lab 81) were not inspected by eye.
- From memory, not looked up: Bunin's phase boundary (lab 86 row 9), the base-2 Lychrel theorem for 22 (lab 79), the Domagala-Lewandowski/Meissner naming (lab 80), Penrose diffraction (lab 81). The Bunin row is not what decides lab 86's grade.
- Historical attributions (Dee, Egan, Marshall, Maynard Smith, May, Mallat, Sethares) were not checked against sources.
- Simulation estimates (lab 80 random erasures, lab 85 random starts, lab 86 stability and gLV counts, lab 87 flock averages) use seeded or random samples of the sizes stated; expect small run-to-run differences.
- Lab 86's gLV "still fluctuating" test is mean std > 1e-3 over t≈600-720; a slower or later oscillation would be missed.
- All eight proof scripts ran in the scratch copy without assertion failures.

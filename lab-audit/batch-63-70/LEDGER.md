# Audit ledger: labs 63-70 (audit only, nothing modified)

Verdicts: Correct / Caveat (true only with a qualification the page does not give) / Wrong / Unverified.
Overall: Sound / Caveats / Materially wrong.

Check scripts are in `checks/`. Run them **from the project root** (they read `labs/` and `proofs/` and write nothing),
for example `python3 <path>/checks/lab69_levels.py` or `node <path>/checks/lab68.js`.
`checks/browser_sweep.js` and `checks/browser_repros.js` are pasted into a page's console.

## Summary

| Lab | Page | Overall | Headline finding |
|---|---|---|---|
| 63 | mamba_ssd | **Materially wrong** (borderline) | "Majority Vote (No Verifier)" curve is a typed exponential, not a computation |
| 64 | script_compression | **Materially wrong** | Page shows 119,168 "valid dictionary parses" (claim: 29,286), counting non-words; vowel-drop result is set by the word lists |
| 65 | gematria_greek | Caveats (borderline) | Arithmetic right; Greek "Digital Root" shows 28 (digital root is 1); "24 words exceed 50%" is 48.6% |
| 66 | lang_evolution | **Materially wrong** | "61.9% French compression" uses wrong phoneme counts; Zipf chart names the wrong top word; English *foot* said to come from Latin *pedis* |
| 67 | llm_semantic | **Materially wrong** | ">98%" entropy collapse is 94.4%; "Analogy Cosine = 0.991" is static text; the three "language clouds" are identical |
| 68 | hodgkin_huxley | **Materially wrong** (borderline) | "Depol. Block (1.15)" is a limit cycle; Clear + Collision shows 122.2 m/s |
| 69 | protein_folding | **Materially wrong** | "Exact" energy-level counts typed into the page are false, so P_native and C_v readouts are wrong |
| 70 | turing_morpho | Caveats (borderline) | Turing and Eigen numbers right; the "emergent" 1D wave is a drawn cosine |

Totals: Sound 0, Caveats 2 (65, 70), Materially wrong 6 (63, 64, 66, 67, 68, 69).

Browser pass (all eight pages, every tab, button and slider end): no script errors, no `NaN`/`undefined`/`Infinity`
text, no non-finite canvas coordinates. The one canvas flagged blank (lab 68 kymograph) fills only once its animation runs.

## Lab 63: mamba_ssd_viz.html / mamba_ssd_lab.py. Materially wrong (borderline)

Borderline: it would be Caveats if the majority-vote curve were labelled illustrative.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | HiPPO-LegS keeps 400 steps in 32 floats, R² = 0.9994 | Correct | Own integration: 0.9994, early 0.997. Page (300 steps) 0.9992. Square-step input is 0.961; N=4 is 0.19 |
| 2 | "vs exponential decay" (page text; script docstring "crushing" a decay baseline) | Caveat | No decay reconstruction is ever computed. Text uses 0.97 (0.97²⁴⁶ = 5.6e-4); the shaded "memory window" is drawn with 0.975 |
| 3 | Recurrence = 1-semiseparable masked attention, 6.66e-15 | Correct | Algebraic identity; page computes its residual live (1.8e-15) |
| 4 | Gold columns = "Salient Write Gate" | Wrong | M[i][j] uses a over k=j+1..i, so the salient token's own gate never touches its column. A large Δ there attenuates **older** columns: it erases, it does not write. (Code reading) |
| 5 | "18.5× cleaner selective copy"; page static "18× cleaner" | Caveat | Script value reproduces. The gate is hand-set from the known position of the target. Page default is **3.8×** (recall 2.15), because slider value 0.002 snaps to 0.003; over 20 resamples 3.8 to 4.4 |
| 6 | "Majority Vote (No Verifier)" curve | **Wrong** | `base + (0.56−base)(1−e^(−0.28(k−1)))`: typed. No wrong-answer model exists. With binary answers on the page's own Beta(1,3) difficulty, majority falls from 25% to 13% |
| 7 | "Beats 10× Large at k = 8" | Caveat | Static badge. Pass@8 = 72.7% > 64.6% is right for the two chosen Beta distributions; there is no model, no size and no "10×" (script docstring says 4× and 10×) |
| 8 | Critic-free GRPO lifts accuracy to >90% | Caveat | Script seed 93.9%. Own 20 seeds: 83 to 95%. Page, 12 resets at step 330: 84.1 to 95.2%, 8 of 12 above 90%. It is a 5-arm bandit |
| 9 | "Emergent" CoT elongation / "Spontaneous Aha shift" | **Wrong** | Longer arms have higher solve probability by construction and cost nothing. Reverse the probabilities and length goes to 17-18 tokens |

Checks: `lab63.py`, `lab63_ssd.js`.

## Lab 64: script_compression_viz.html / script_compression_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Hamlet line has 29,286 parses (14.84 bits) | **Wrong** | Page's own DP shows **119,168** (16.86 bits) once the tab opens: different lexicon plus a fallback that counts non-words. Script's 29,286 relies on fragments: 108 without single letters other than a/i, 6 with all non-words removed |
| 2 | "Competing Ambiguous Parses" listed for Hamlet and Sonnet | **Wrong** | "to born otto bet…", "to be orb not…", "rough wind s ha ke…" do not spell the input string |
| 3 | Case toggle shows the same manuscript | **Wrong** | Sonnet preset: "ROUGH WINDS SHAKE THE BUDS" becomes "…winds **do** shake the **darling** buds" |
| 4 | "Exact" case-homograph entropy 1.00 → 0.00 bit | **Wrong** (not computed) | Two literals in both page and script |
| 5 | Abjad: Hebrew keeps 90.4% vs English 55.4% | **Wrong** as a language comparison | Arithmetic reproduces, but each list is hand-built, each word once. English and Latin lists are vowel minimal sets. A control of 208 common English words retains **90.5%**, matching the Hebrew headline |
| 6 | Sample words and collision counts (bt 11, mr 11, rs 6) | Caveat | Counts follow the lists; lists contain non-words ("loast", several Latin forms; from memory). "y" is stripped as a vowel, including Hebrew yod |
| 7 | Greek repurposed Semitic gutturals as vowels | Correct | Standard history (from memory) |
| 8 | Lineage: Phoenician → Hebrew square א → 800 BCE Greek Α | **Wrong** | Greek descends from Phoenician, not from the later Aramaic-derived square script; the morph draws Α out of א (from memory) |
| 9 | "Classical Roman inscriptions had NO spaces" | **Wrong** | They commonly separated words with interpuncts (from memory) |
| 10 | BPE: 2.45× and −32.3% bpc | **Wrong** for the page | Page corpus is shorter than the script's: **2.30×, −31.5%** at the slider's end. No pair repeats after about merge 74, so the top half of the 0-150 slider does nothing |
| 11 | "Net Rate (Bits/Char)", "Rate–Distortion" | Caveat | BPE is lossless; the merge table is not counted. Charging about 2·log₂V bits per rule leaves no net gain on these 400-600 character texts |
| 12 | Hebrew starts with lower fertility than English and Latin | Caveat | 4.86 vs 4.93 vs 6.31: the margin over English is negligible, on different texts |

Checks: `lab64_page.js`, `lab64_abjad.py`, `lab64_script_lex.py`.

## Lab 65: gematria_greek_viz.html / gematria_greek_lab.py. Caveats (borderline)

Borderline: counting row 7 or row 11 as a headline number would make it Materially wrong.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Hebrew and Greek values and identities (13, 26, 86, 358, 64, 373, 888…) | Correct | Script asserts them; all 28 binyan-table gematria recomputed with no mismatch |
| 2 | 27-letter units/tens/hundreds table in both alphabets | Correct | Finals as 500-900 is the Gadol convention |
| 3 | Atbash involution | Caveat | Exact only on base letters; final forms do not round-trip |
| 4 | Archimedes bound 10⁶³ | Correct | 10⁷ × (10⁸)⁷ (from memory for the attribution) |
| 5 | Diophantus turned final sigma ς into the unknown | Caveat | Disputed palaeography (from memory) |
| 6 | N_eff = 417.6, H₂ = 8.706 bits, M₅₀ = 24.1 | Correct (for the model) | Recomputed. Model is independent letters with typed frequencies, not real words. "vs 1,597 bins": only 976 sums are reachable |
| 7 | "just 24 random words already exceed a 50% chance" | **Wrong** (by a little) | Exact non-uniform birthday value at M=24 is **48.6%**; 25 are needed. The page's own readout says 48.4%. labs.json's "49.6% MC" is consistent with sampling noise |
| 8 | K₂₂: 231 gates, 3+7+12 classes, λ = 22/21, 11 Atbash chords | Correct | Elementary |
| 9 | 67,914 Root × Binyan slots | Caveat | 22·21·21 also forbids C2=C3, which Semitic allows (geminate roots); banning only C1=C2 gives 10,164 roots. Combinatorial slots, not verbs |
| 10 | Hitpa'el of ז-כ-ר shown as התזכר *hitazker* | Wrong | Standard form has metathesis: הזדכר (from memory) |
| 11 | Greek mode "Digital Root (Katan)" | **Wrong** | Shows the sum of per-letter reductions: ΑΛΗΘΕΙΑ gives **28**; the digital root of 64 is 1 (shown beside it as "Mod 9 residue") |

Check: `lab65.py`.

## Lab 66: lang_evolution_viz.html / lang_evolution_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Neighbor-Joining recovers DE/EN and Romance clades | Correct | Recomputed for script and page rows (same unrooted tree). Bootstrap: DE+EN 500/500; the four Romance languages without Latin 330/500 |
| 2 | "20 Swadesh cognates" | **Wrong** | Several rows mix non-cognates (hermano/frater, rodilla/genu, ichthys/piscis, hydor/aqua) (from memory). Distances are on spelling |
| 3 | Tree rooted at "PIE ⊙"; Latin as "Classical Latin Ancestor" | Caveat | NJ trees are unrooted; page and script roots differ. Latin is drawn as a sister leaf, not an ancestor |
| 4 | "Latin pedis … undergoes *p→f and *d→t to produce native English foot" | **Wrong** | *foot* does not derive from Latin; both come from PIE (from memory) |
| 5 | "61.9% French compression" (labs.json, script) | **Wrong** | Typed counts: *poisson* /pwasɔ̃/ given as 2 phonemes, *pied* /pje/ as 2. With 5 and 3: **42.9%** |
| 6 | GVS: 460 Hz mean drift; meat/meet 175 → 0 Hz | Caveat | Follows exactly from typed (F1,F2) values; no source, and Middle English formants cannot be measured |
| 7 | Slider at 1400 (Chaucer) | Wrong | Rhyme cards still show 1600 pronunciations, status "reason = raisin!" |
| 8 | Zipf chart footer: "the" (r=1, f=35) | **Wrong** | Page's own text: top word is "and" (27), then "the" (26) |
| 9 | Heaps R² = 0.9975, β = 0.905 | Caveat | Reproduces (page 0.9977). Shuffled words give R² 0.998 too, so the fit does not test much; 572 words |
| 10 | Zipf fit R² | Caveat | Fitted only on f≥2: α 0.690, R² 0.968. All ranks: α 0.598, R² 0.879. Static card says 0.95 until the tab draws |
| 11 | 1.85× Latinate/Germanic length | Caveat | 18 hand-picked pairs; the 8 pairs the page shows give 1.69× |
| 12 | "Menzerath–Altmann Split" | Wrong | That law relates word length to syllable length, not doublets (from memory) |

Check: `lab66.py`.

## Lab 67: llm_semantic_viz.html / llm_semantic_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Procrustes 8/8 on held-out words; ‖WᵀW−I‖ ≤ 4.2e-15 | Caveat | Numbers reproduce. Data are synthetic: one concept cloud, rotated, with noise. No language data; the shared geometry is built in |
| 2 | "Rotate Hebrew, Greek, and Latin concept clouds onto English" | **Wrong** | Page: same hand-placed 2D points and same noise for all three; the buttons change labels only. Same 126.7°, cos 0.9997. 2D rotation only, not O(d) |
| 3 | 6 layers collapse entropy 1.585 → 0.089 bits "(>98%)" | **Wrong** | 0.089 is **94.4%** (page says so itself); the script gives 0.092, 94.2%. Script docstring says ">99%" |
| 4 | Self-attention disambiguates by context | Caveat | No learned weights; context vectors are built pointing at the chosen sense; the context words are never encoded |
| 5 | "Analogy Cosine = 0.991 ✓" | **Wrong** | Static markup. Script computes 0.9762, on vectors with the causative offset added by construction. Canvas arrows are drawn parallel by hand |
| 6 | Zipf tail Σ_{k>N} k^−α ∝ N^−(α−1), β = 0.350, R² > 0.999 | Correct (as series asymptotics) | Fit 0.3479 at α=1.35; 0.149 and 0.746 at the slider ends. "R²=0.9999" is typed (true value 0.99998) |
| 7 | "prove Zipf's Law sets LLM scaling exponents"; "directly generating the exact Chinchilla exponent (~0.35)" | **Wrong** | Assumes loss equals missing tail mass; α=1.35 is chosen to give 0.35 |

Check: `lab67.js`.

## Lab 68: hodgkin_huxley_viz.html / hodgkin_huxley_lab.py. Materially wrong (borderline)

The core simulation is right. Borderline: it would be Caveats if the two wrong items (rows 7 and 9) were
treated as a mislabelled preset and an edge-case bug.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | HH 1952 equations; 6.0 → −59.9 mV, 7.5 → +37.2 mV, 113.3 mV swing | Correct | Independent RK4; threshold between 6.8 and 6.9. "Swing" is peak to undershoot of the 7.5 run |
| 2 | 5 ms refractory block | Correct | Still one spike with a second pulse of 100 μA/cm² |
| 3 | "68.3 Hz Type-II Hopf onset" (labs.json) | **Wrong** | 68.3 Hz is the rate at I=10. Under a current step, repetitive firing starts near I=6.3 at about **52 Hz**. The jump (type II) itself is real |
| 4 | FHN I_Hopf = 0.3313; trace and fixed point readouts | Correct | Recomputed |
| 5 | Cable speed 12.26 m/s at 6.3 °C | Correct | Page 12.31, halved grid spacing 12.37 |
| 6 | Speed ∝ √diameter; head-on spikes annihilate | Correct | D ends give 7.89 and 14.95 m/s, matching √D. Script asserts annihilation |
| 7 | "Depol. Block (1.15)" button | **Wrong** | At I=1.15 the page itself says "HOPF LIMIT CYCLE"; amplitude 3.84. Block starts at I = **1.419**, above the slider maximum 1.25 |
| 8 | "Click anywhere to launch trajectory" | Caveat | Click mapping ignores the plot padding, so the start point is offset from the click (code reading, not measured) |
| 9 | Conduction speed readout | **Wrong** (reachable state) | Clear Axon, then Head-On Collision: **122.2 m/s** (two different spikes timed as one). Reproduced in the browser. Readout otherwise starts as a typed 12.3 |
| 10 | TTX gives "passive" decay | Caveat | K⁺ channels stay voltage-gated |

Checks: `lab68.js`, `browser_repros.js`.

## Lab 69: protein_folding_viz.html / protein_folding_lab.py. Materially wrong

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | 15,037 walks; HPHPHPHPHHPH unique ground state E=−5; decoy E=−4, g=36 | Correct | Independent enumeration |
| 2 | Page's "exact energy level counts" (`EXACT_LEVELS`) | **Wrong** | Page: 9850, 3790, 1098, 263, 35, 1. True: **9824, 3700, 1218, 270, 24, 1** (same total) |
| 3 | P_native(T), C_v(T) readouts and curves | **Wrong** | At T=0.29: page 41.3% and 6.26; true 48.1% and 7.29 |
| 4 | "Exact T_f = 0.287", "C_v peak at T = 0.323" | Correct for the enumeration, wrong for the page | True 0.285 / 0.322; the page's own curves give **0.268 / 0.294**, under these labels |
| 5 | Q table: Ω(Q), ⟨E⟩; r(Q,E) = −0.732 | Caveat | Numbers right. The "glassy" decoy has r between −0.55 and −0.82 depending on reference state, so r does not separate funnel from glass |
| 6 | Spin-glass view | Wrong (picture) | Hand-drawn cosine with 5 dots for "36 traps"; the table, P_native and C_v stay those of the designable protein |
| 7 | Unique-fold sequence "discovered" | Caveat | Selected: 18 of 792 7H5P sequences have a unique ground state |
| 8 | Golf course 1.63e27 yr; ZSB 97.3 μs at ε=2; speedup 5.3e38 | Correct, with a caveat | Recomputed. The speedup divides two different models: ZSB's own ε=0 time is 8.2e24 yr, so at ε=0 the page shows "10^2.3× Faster!" |
| 9 | Live Metropolis folding | Caveat | Real moves. Own 60 runs of the Anneal schedule: L=12 touches E=−5 in 51 and ends there in 27; the L=20 benchmark reaches −9 in 3 |

Checks: `lab69.py`, `lab69_levels.py`, `lab69_mc.js`.

## Lab 70: turing_morpho_viz.html / turing_morpho_lab.py. Caveats (borderline)

Borderline: it would be Materially wrong if the "emergent wave" panel (row 4) is counted as a headline.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Re λ(0) = −0.100, d_c = 8.568, band 0.27-0.82, λ* = 0.263 | Correct | Recomputed (k* 0.4867; page's coarser sampling shows 0.483) |
| 2 | 2D FFT peak 0.494 matches k* | Caveat | FFT bins are 0.175 apart in kx, ky. Seeds 70-73 give 0.494; 74 gives 0.524, 75 gives 0.552. One seed shown |
| 3 | "Activator u / inhibitor v" | Caveat | Schnakenberg is activator-substrate |
| 4 | "Emergent 1D Turing Morphogen Wave u(x), v(x)" | **Wrong** | Nothing is simulated: a cosine with typed amplitude `min(0.85, 0.25+2.2λ)` and v = −0.55u (linear mode gives −0.30u). Wavelength and antiphase are right |
| 5 | Live Gray-Scott presets give the named patterns | Caveat | Own run of the page stepper: spots, stripes, mitosis, coral form patterns (coral looks much like stripes); "Pulsing Waves" is a faint, low-contrast field in one snapshot |
| 6 | Gray-Scott patterns as Turing's diffusion-driven instability | Caveat | The U=1, V=0 background is linearly stable; these patterns need the finite seeded patches |
| 7 | Eigen: q_c = 0.1087, x₀ = 49.4% at q=0.03, 0.0003% at q=0.13 | Correct | Own matrix and eigensolver; page's 140 power iterations are within 0.0024 over all slider settings. Header formula ln σ/L = 0.1151 is the approximation |
| 8 | "RNA Virus Edge (q=0.10)" | Wrong label | Real RNA-virus per-base rates are orders of magnitude lower (from memory); q=0.10 is only near threshold for L=20 |
| 9 | Threshold "exploited by antivirals" and "explains why error correction had to evolve" | Caveat | A single-peak toy model; stated as fact |

Checks: `lab70.py`, `lab70_gs.js`.

## Limits / not checked

- Citations and historical, linguistic and biological facts marked "from memory" were not looked up.
- Hebrew, Greek and Latin word lists, glosses, binyan meanings, rhyme attributions and IPA were spot-checked only, not each entry.
- The 18.8 m/s at 18.5 °C figure (lab 68 script) is printed, not computed; not simulated here.
- Lab 68 FHN click offset, lab 63 gate argument and several static-label findings rest on code reading.
- Live animations were not watched to completion; the preview pane throttles them. Long-run behaviour was checked by running page code in Node.
- Random elements (GRPO, protein MC, page re-seeds) will give slightly different counts on rerun.
- Light theme, narrow layouts, pointer painting (lab 70) and canvas click targets were not tested.
- Not read: `ERRATA.md`, `errata/`, review files, other sessions' notes or worktrees.

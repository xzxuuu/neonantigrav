# Triage of the 50 research discoveries (first pass, 2026-11-30)

Read-only first pass over `ROADMAP.md` Phase IV and the app's Discoveries view, at commit `1c67e0d`. **It is not an audit.** Nothing was retrained, nothing was corrected, and most manuscripts and explorers were not opened.

## Headline findings

Checked by running or by arithmetic (`python3 -B research/triage_checks.py`, writes nothing):

1. **#48:** a one-line estimator with no training (angle of the summed phase links) scores higher than the 5.6 KB network at every noise level checked. The "+68 points" is over a baseline that breaks when pixels are missing.
2. **#49:** the same two observables (|m|, E), refitted at the test noise level, score higher than the network at all seven noisy levels (0.89–0.68 against 0.81–0.53). The "+44.9 points" is over centroids fitted on clean data.
3. **#46:** wrapping each plaquette flux into (−π, π] before summing, which is what a flux defined mod 2π requires, removes the injected ±2π "vortices". The gain falls from +45.6 points to at most about 11, and the one-liner wins at the mildest noise.
4. **#47:** a small noise-aware baseline beats the network at σ ≤ 0.12; the network leads at σ ≥ 0.18, by at most about 15 points, not 49. The CM class is 9 fixed vectors used for both training and testing.
5. **#43:** the same JSON gives a threshold of 3.87% for the matching decoder *without* the network, above the 3.61% of the network decoder that is headlined against 3.10%.
6. **#21:** "exact unique polar optimum UVᵀ" is false. S₂ has the same maximum at every orthogonal matrix.

Found by reading the code (not separately run):

7. **#22:** the "exact isometric" pointer chaser builds the input permutation as a matrix in a hand-made orthonormal frame and raises it to the D-th power. 100% at D=256 follows from the construction; only the readout is learned.
8. **#40:** "Quartimax ≡ magic to 2e-15" is the definition: the code computes M₂ = −log₂(1 − L_Q/d).
9. **#45:** the "Hopfield-⊙ memory" scores every stored pattern and takes the argmax, i.e. exhaustive nearest-neighbour search.

Found in saved results:

10. **#26:** "100% exact @256 and 2.97× higher recall @4K (25.5% vs 8.6%)" mixes metrics. 25.5% and 8.6% are per-token accuracy; exact 4-token recall at 4K is **0.0% for both**.
11. **#09:** the "coincide at 10.30%" result comes from one finite-size run. A second run in the same file gives MWPM 11.02% and winding 8.2%.

Caveat for items 2 and 4: the refitted baseline is told the noise level, while the network was trained on a mix of levels. A fair audit should give both the same training mix.

## How to read the table

- **Traced:** how many decimal or ≥3-digit numbers in the app card's description were found somewhere in the discovery's saved JSON (allowing ×100 and unit scaling). The match is loose, so it shows the number exists, not that it is the right one. Missing ones are mostly differences or ratios derived from stored values; they were not each verified.
- **Recheck:** `math` = seconds, arithmetic only · `CPU` = NumPy/SciPy rerun on this Mac, minutes (run in a copy: scripts overwrite their JSON) · `weights` = needs inference with backed-up exports · `retrain-small` = small MPS/CPU training, not run here · `GPU` = original needs CUDA, not repeatable here.
- **Seen:** **R** = ran a check · **C** = read the relevant code · **S** = skimmed header, card and JSON only.
- **Errata:** existing coverage in `ERRATA.md` / `errata/`. "SO" = covered only by the generic *Still open* items (baselines, local paths, GPU runs and most scripts unexamined).
- **Risk:** **A** = headline claim appears false or misleading · **B** = real doubt about method or framing, audit needed · **C** = overstated wording, numbers probably fine · **D** = low · **W** = already withdrawn or largely corrected.
- **Known / new:** from my own background knowledge. **No literature search was done** except for #01. "Possibly new" means only that I do not recognise it.

## Table

| # | Headline claim (short) | What the code computes | Traced | Recheck | Seen | Errata | Risk | Known / new |
|---|---|---|---|---|---|---|---|---|
| 01 | Gaussian-prime H₁ entropy gap vanishes under D₄ + sieve; cites an "OpenAI Sept 2026 Lean proof" of the moat conjecture | Vietoris–Rips persistence of primes against sieve null models | 2/3 | CPU | R | E416–E419 (audited and corrected 2026-11-30) | **A** | Moat reaches are classical. The OpenAI attribution is **correct** (an earlier version of this row doubted it after one search). The gap came from an unsymmetrised null |
| 02 | Grokking is metric uniformisation; ρ = ±1.0000, signal fires early | NumPy MLP on ℤ₃₁; monotonicity over the memorise-to-grok window of one primary run | 4/4 | CPU | R | E420–E423 (audited and corrected 2026-11-30) | **B** | The wd=0 control has the same ρ. What holds: with weight decay the Gram matrix ends far more circulant (11 seeds). Fourier structure in grokking is known |
| 03 | Same on S₄, D₁₆ with Peter–Weyl equipartition | Paired quadratic MLPs, representation energies | 3/3 | CPU | R | E424–E428 (audited and corrected 2026-11-30) | **B** | Equipartition holds for random embeddings and the wd=0 control has the same ρ. What holds: with weight decay the Gram matrix ends far closer to bi-invariant (11 seeds). Representation-theoretic grokking is published |
| 04 | Adding the embedding spectral-entropy gradient changes grokking time | Eight-arm intervention matrix, 4+3 seeds | 4/4 | CPU | R | E429–E435 (audited and corrected 2026-11-30) | **B** | Identity is textbook. Necessity claim false. What holds: on pinned-norm ℤ₃₁ the term speeds grokking (about 1.4×, 20 seeds), less than doubling lr; weak on S₄. Novelty not searched |
| 05 | Moufang loop groks; octonion/sedenion cohomological barrier | 7 order-32 tables, small MLPs | 6/6 | CPU | R | E4, E436–E442 (audited and corrected 2026-11-30) | **B** | “Barrier” and anatomy claims withdrawn. What holds: M₃₂ groks earliest of the order-32 tables (20 seeds); O₃₂/S₃₂ learn quotient not sign at 55% data, and O₃₂ groks at 80%. Cause open; novelty not searched |
| 06 | A two-matrix bilinear readout does much better than one on the octonion table | Factored bilinear readout sweep | 7/7 | CPU | R | E4, E443–E450 (audited and corrected 2026-11-30) | **B** | Identity and Schatten bias are known. “Wall”, d = 2 peak and rank-8 claims withdrawn. What holds: d = 2 beats d = 1 by about 30 points at equal settings (10/10 seeds), and about 25 after small tuning; tuned Bilinear-ReLU matches it. Cause and novelty open |
| 07 | Entropy term plus two-matrix readout; A₅ groks; small Transformer learns quotient, not sign | Combines #04 and #06; adds A₅, Transformer | 7/7 | CPU | R | E451–E463 (audited and corrected 2026-11-30) | **B** | “Duality”, rank lock, Plancherel law and “exact wall” withdrawn. What holds: the entropy term raises O₃₂/S₃₂ accuracy (10 seeds; random push does not), though a tuned baseline also solves O₃₂; A₅ groks 13/13 with weight decay, 0/13 without. Cause and novelty open |
| 08 | LLL as curvature flow; Cartan energy 100% monotone; Kyber "security cliff" | Instrumented LLL on dim ≤ 28 lattices | 6/7 | CPU | S | E464–E470 (audited and corrected 2026-11-30) | **C** | “Exact decomposition” is a definition (E_shear ≥ 0 is Kostant); monotonicity follows from the swap condition; no curvature computed; toy LWE “cliff” is the shortest-vector threshold, not Kyber. What holds: greedy choice of the violated pair needs 2.7×–3.5× fewer swaps at equal quality (swap count is not cost); JSON reproduces exactly. Priority not searched |
| 09 | MWPM threshold and syndrome winding percolation coincide; correlated noise inverts order | Toric-code MWPM (NetworkX) and Rips complex on defects | 4/5 | CPU | R | none | **A** | MWPM 10.3% is textbook. Coincidence not stable (finding 11); winding radius r=2 is a free choice. **Audited and corrected 2026-11-30** (E471–E479): the tie is one grid point, winding depends on r, the burst threshold drop survives |
| 10 | E₈ VQ paradox, PTQ regimes, mini-cmix survival | E₈ quantisation of small byte Transformers | 6/7 | retrain-small | S | E480–E488 (audited and corrected 2026-11-30) | **C** | E₈ theta series, lattice granular gain and the effect of rotations on sparse sources are textbook (from memory). Compression headlines overstated; train and test were the same bytes. What holds: raw E₈ about 0.09 bpb under scalar at 3.0–3.9 bits/weight, scalar ahead at the best settings and after fine-tuning (3 seeds), PPM mixing gain on unseen bytes. Novelty not searched |
| 11 | Magic, Krylov, RMT saturate at different T-counts | Exact state-vector, N=5–10 | 4/4 | CPU | S | E489–E495 | **audited** | JSON reproduces. Holds: spacing ratio settles by ~4 T gates independent of N (to 10), magic follows the known average formula. Withdrawn: Krylov crossing at W≈2.3 (time window), magic surviving localisation (product state), N=10 Néel figure (truncated) |
| 12 | Ricci-curvature surgery lowers K_c; explosive simplicial sync | Ollivier–Ricci by LP, Kuramoto simulations | 8/9 | CPU | S | E496–E503 | **audited** | JSON reproduces. Holds: reweighting between-community edges raises the upper sync curve (betweenness does as well); triangle-term hysteresis; hub removes ring winding states. Withdrawn: −50.4% (level-dependent), 158× (grid floor), β₁ controls traps, chimera and expander explanations |
| 13 | Higher-order damping rescues May instability; vortex unbinding | gLV, spatial RPS, Vicsek simulations | 6/6 | CPU | S | E504–E511 | **audited** | JSON reproduces. Holds: elliptic law; webs persist past the linear threshold; higher-order damping bounds growth; faster swapping removes species at fixed run and size; flock order falls with noise. Withdrawn: rescue by structure, modularity law, vortex protection, D≥12 cliff, 74× unbinding, η_c=0.55 |
| 14 | QNM pseudospectrum unstable but ringdown invariant; echo SNRs | Chebyshev hyperboloidal discretisation, 1+1D PDE | 8/8 | CPU | S | E512–E519 | **audited** | JSON reproduces. Holds: overtones move far more than n=0 under the ripple; same ripple barely changes the toy waveform; toy echoes ∝ R. Withdrawn: 1.66M× and n=2,3 (roundoff), κ values (grid-dependent), 100.000% invariance as general, SNRs as detector forecasts |
| 15 | Welch S₂ replaces eigh; sub-table grokking; sedenion wall broken | Small bilinear nets with S₂ penalty | 14/14 | CPU/retrain-small | S | E4, E520–E527 (audited and corrected 2026-11-30) | **B** | “Wall broken”, compression and unification withdrawn. What holds: a 2.5k bilinear model learns O₃₂ (with either penalty); degree-4 gains a few points on S₃₂; the S₂ penalty is cheap but hurts the small ℤ₃₁ models |
| 16 | Pure-⊙ GPT beats GeLU/SwiGLU on enwik8; S₂ rescues rank | 4-layer byte GPT, 2 seeds × 600 steps | 9/11 | retrain-small | SO | E528–E535 (audited and corrected 2026-12-01) | **audited** | Shared initialisation starts near 80 nats; every arm trails an order-2 count model. Withdrawn: 2^D horizon, A₅ complexity wall, λ optimum, S₂ as general remedy (it collapses std-0.02 models at λ=0.05). What holds: gated MLPs ahead of GeLU at 600 steps; small S₂ gain in the saved setup (5 seeds); bilinear ahead on S₄ at depth 2. Novelty not searched |
| 17 | SO(k) SSM solves A₅ to L=1,000; "discovers" icosahedron from noise | exp-map SSM trained at L=6; vertices built by orbiting a rotation axis | 8/8 | retrain-small | S | E6 area | **C** | **Audited (E536–E546).** The 100% curves are chosen seeds (A₅ at L=1,000: SO(3) 3/5, SO(4) 1/5, SO(5) 0/5); the solid is forced by success and picked by the axis; GRU undertrained; diagonal model is not Mamba; no NC¹ barrier (order-60 dihedral and cyclic groups are harder). Survives: solved SO(3) seeds stay at 100% far past training; the other models tried do not extrapolate |
| 18 | SO(4) state mixer beats attention/diag SSM on enwik8 and S₄ | 4-layer, 2 seeds, byte-level | 9/11 | retrain-small | S | E547–E556 (audited and corrected 2026-12-01) | **audited** | enwik8 lead over diagonal is an initialisation artifact; an unconstrained transition beats SO(4) on S₄ (100%, 8/8) and at 450 steps on enwik8; “Pareto knee” and “KV dichotomy” withdrawn. Survives: SO(4) tracks S₄ far past the positive-decay diagonal and 2-layer attention; scan is causal. Novelty not searched |
| 19 | Beats "Llama-3"; 8× context extrapolation; sandwich law | Tiny RoPE model against SO(4) variants | 14/16 | retrain-small | C | E557–E565 (audited and corrected 2026-12-01) | **audited** | Lead over attention is an initialisation artifact; the 8× “explosion” goes with a 128-key window; “improves with T” is expected on identical bytes; sandwich “law” needs no SO(4) and is known induction composition. Survives: recurrences run at 8× length; attention must not come first. Novelty not searched |
| 20 | Holds on BPE-1024; anatomy of learned rotations | Same on small BPE | 12/15 | retrain-small | S | SO | **C** | Descriptive anatomy; possibly new, low stakes |
| 21 | "Proves" Muon's polar step is S₂ maximisation; faster grokking | Muon vs AdamW on grokking and small LMs | 17/17 | math (claim 1) | R | SO | **A** | Uniqueness false (finding 6). Muon speed-ups are published. Training numbers not checked |
| 22 | Exact isometry gives 100% at 64× depth; 2D space–depth law | Pointer chasing with constructed permutation operator; A₅; looped LM | 15/15 | math (module 1) | C | E6 | **A** | Module 1 true by construction. Other modules not examined |
| 23 | Triton SO(4) beats FlashAttention-2; 2× lower PPL than Llama-3-50M | CUDA kernel timings; 46–50M WikiText runs | 17/22 | GPU | S | SO, E8 note | **B** | Kernel compares a scan against attention (different op). Baseline untuned here (fixed in #26: 137 vs 214 PPL) |
| 24 | Larger SO(k) blocks buy state at no parameters; beats DeltaNet by 81 points | MQAR and enwik8 | 7/8 | retrain-small | S | *Still open*: DeltaNet suspected under-performing | **B** | d·k state scaling is arithmetic. The 81-point DeltaNet gap is the suspect part |
| 25 | 46M SO(16) reaches 95 PPL, 2.4× below Llama-3 | CUDA runs | 7/15 | GPU | S | SO | **B** | Compared with an undertuned baseline (see #26). Many numbers derived |
| 26 | Beats *tuned* Llama-3; 2.97× passkey recall | Optimiser sweep, 33M tokens, passkey | 23/27 | GPU; JSON for passkey | R | SO | **A** (passkey) / C (LM) | The tuned-baseline sweep is a real improvement; keep. Passkey wording wrong (finding 10) |
| 27 | Hutter feasibility: lossless, SO(16) beats classical, 181.7 MB projection | Arithmetic coding of 50 KB with small nets | 18/19 | weights | S | SO, E13 pattern | **B** | 50 KB test, weights and training data not on equal terms with xz; MB totals are projections |
| 28 | 3:1 SO(16)+NoPE: 100% passkey to 32× | Synthetic passkey, enwik8 | 12/14 | retrain-small | S | SO | **C** | NoPE length generalisation is published (Kazemnejad et al. 2023); the hybrid result possibly new |
| 29 | Looped 31M models stable on space×depth grid | CUDA runs | 10/13 | GPU | S | E6 (geodesic gate) | **B** | Headline PPLs are 390–530, i.e. all variants are very poor at those corners |
| 30 | 47M flagship to 64× context; 100% passkey at 16K; NEON INT8 speed | CUDA runs plus CPU INT8 engine | 18/22 | GPU; CPU part with weights | S | SO | **C** | Check exact-vs-token metric here too |
| 31 | End-to-end lossless codec, 2.20 bpc, 6/6 SHA-256 | PPM + mixer + INT8 net in C++, 50–100 KB | 9/10 | weights | S | E13 pattern, SO | **C** | Round-trip is checkable and likely true; "3.17 h on enwik9" is extrapolation |
| 32 | Online adaptation reaches 2.17 bpc; beats Llama-3 3/3 | Same with online last-layer updates | 8/10 | weights | S | E13 pattern | **C** | Known technique (online adaptation in neural compressors) |
| 33 | 1.8215 bpc on "100 MB enwik8" | Trained on 30 MB of the 90 MB split; scored on 200 KB | 8/12 | weights (+enwik8 backup) | C | SO; card noted | **B** | Title and card say full 90 MB training; the code encodes a 30 MB subset. Not a 100 MB compression result |
| 34 | 284 KB ternary model beats 6.4 MB Llama-3; S₄ "root-system resonance" | Ternary-weight LMs and S₄ tracking | 13/15 | retrain-small / weights | R (JSON) | SO | **A** (S₄) / C | On S₄ every model fails by 8× length (≤9.4%, chance 4.2%). FP32 SO(16) beats the ternary one on enwik8 (2.31 vs 2.51 at T=256) |
| 35 | Zero-multiplier codec, "230.7 MB record" on enwik9 | Ternary codec on 200 KB | 17/19 | weights | S | E13 pattern, **no card note** | **B** | "Record" is internal and projected; xz gives 197.3 MB (per E13) |
| 36 | Under 1.75 bpc, 219.3 MB, 14/14 SHA-256 | Ablations, 200 KB and 1 MB tests | 17/20 | weights | C | E12, E13 (card noted) | **W** | Residual: 219.3 MB is from 200 KB; the 1 MB test projects to 225.8 MB |
| 37 | Lagrange "1.58-bit dimension theorem"; exact S₅ to 10⁷ steps | Trains SO(k) tables, rounds to ternary, replays | 12/13 | weights / math | S | E6, E8, E15 pattern; card noted | **B** | Textbook: permutation matrices already put S₅ and A₅ in B₅. Best-of-restarts not disclosed on the card |
| 38 | Burnside gives k=5; 19-byte universal computer; 100% on 100,000 sentences | Barrington programs on learned ternary matrices; template bag-of-words router | 11/12 | weights | C | E8, E15; no note on the sentence claim | **B** | Barrington 1989 and Burnside: textbook. "Unseen English sentences" are synthetic templates (8 train, 4 test per command) |
| 39 | Crystal LM beats 2.64× larger Llama-3; 100% to 100K tokens | Pseudo-code corpus; sparse rotation heads; baseline is a plain 2-layer `TransformerEncoder` | 8/10 | retrain-small / weights | C | E8; card noted | **B** | Baseline is not Llama-3. Exact long-run state after rounding is expected. Dual-phase idea possibly new |
| 40 | Quartimax ≡ magic; ternary crystals; 114× faster | PTM computations, tomography denoising, C++ gates | 9/9 | math / CPU | C | E8 (speed) | **A** (title claim) / D | Duality is definitional (finding 8); stabiliser Rényi entropy of gates is published. Exact Clifford replay is expected |
| 41 | Ternary surface-code decoder beats MWPM, sub-µs | Small nets for d=3, d=5 against MWPM | 12/13 | weights | S | E7, E8, E10, E11 (card noted) | **W** | Survives: beats uncorrelated MWPM under correlated noise, as expected |
| 42 | Bimodal Quartimax theorem for F₄; trace obstruction; D₄ VQ | Enumeration, Sinkhorn, quantiser timing | 8/9 | math | R (count) | E8 (0.34×: FP32 faster) | **D** | Theorem is true and elementary (384 + 768 = 1,152). D₄ quantiser gain is textbook. Keep |
| 43 | 3D decoder beats exact blossom 12/12; threshold 3.10→3.61% | 2-pass matching in C++ plus ternary streaming net | 15/17 | CPU/weights | R (JSON) | E8, E11 (card noted) | **A** | Finding 5. Also the non-neural 2-pass is worse than plain MWPM at low p yet has the highest threshold: suspect a bug or a poor two-distance crossing estimate. "Y-wormhole" resembles correlated matching (published) |
| 44 | ZK-STARK, 129-bit, 26,214× | FRI low-degree check only | 14/14 | math | S | E9, `checks_second_review.py` | **W** | FRI folding as Haar-like halving is a known view |
| 45 | Full exponential capacity at 64× load; grid cells; flow matching | Exhaustive argmax over stored patterns; CRT counter; small flow model | 10/12 | math / CPU | C | E8; card noted | **A** | Finding 9. Modern-Hopfield capacity is textbook; CRT counting is exact by construction |
| 46 | Beats Berry integration by 45.6 points; arctic circle, GFF | Synthetic noisy flux maps; Aztec sampling | 11/13 | math / CPU | R | E8 only | **A** (classifier) / D | Finding 3. Arctic circle and GFF fluctuation: textbook theorems, reproduced |
| 47 | 99% vs 50% on CM vs Sato–Tate; Heegner census; hyperbolic trees | Synthetic noisy a_p vectors; class-number scan | 11/13 | math / CPU | R | E8 only | **A** (classifier) / D | Finding 4. Class-number-1 fields, Sato–Tate: textbook |
| 48 | OAM classifier +68 points; Yee, Yoshida, FPUT, Arago, Casimir | Synthetic noisy vortex phases; textbook simulations | 14/16 | math / CPU | R | E8 only | **A** (classifier) / D | Finding 1. The physics items are textbook reproductions |
| 49 | Ising detector beats (|m|,E) by 44.9 points; criticality tour | Synthetic corrupted 16×16 lattices; textbook simulations | 9/12 | math / CPU | R | E8 only | **A** (classifier) / D | Finding 2. Rest textbook |
| 50 | Why 1.58 bits; ternary error-correction paradox | See `ERRATA.md` | 5/7 | `errata/checks.py` | S | E1–E3, E8, E14, E15; card noted | **W** | Card *description* still states the withdrawn "ONLY finite integer radix" claim under the note |

Counts: **A** 13 (01, 09, 21, 22, 26, 34, 40, 43, 45, 46, 47, 48, 49) · **B** 16 · **C** 15 · **D** 2 · **W** 4. Letters combined with "/" count once, under the first.

## Across many entries

- **Correction notes do not reach the claim.** Cards keep the original description; #46–#49 carry only a speed correction while the accuracy gain is the larger problem.
- **The `research/` JSON, explorers, manuscripts and roadmap repeat the claims.** Any fix has to follow each claim to all of these. Manuscript coverage: Preprint 1 (#04–07), 2 (#16–30), 3 (#20–26), 4 (#30–34), 5 (#35–36), 6 (#37–39), 7 (#40–41), 8 (#50). #01–03, #08–15 and #42–49 have no manuscript, which makes them cheaper to fix.
- **Projections shown as results:** enwik9 sizes and hours in #27, #31–36.
- **"Proves"** is used for observations from a few seeds in many entries.
- 14 scripts read hardcoded `/Users/m/.gemini/...` paths; every script writes its JSON back into `research/`.

## Recommended audit order

Costs are rough estimates of Pro 5-hour-window use, working inline with no subagents and no long training. This triage itself moved the account's 5-hour meter by roughly 5 points (other sessions may share it).

| Batch | Discoveries | Why first | Work | Rough cost |
|---|---|---|---|---|
| **1** | #46, #47, #48, #49 | Confirmed by a first check, one shared template, no manuscript | Make baselines fair on both sides, compare on identical samples, correct cards, roadmap, explorers; add to `errata/` | 8–12% |
| **2** | #21, #22, #40, #45, #42 | Settled by mathematics or reading; no training. #42 is a true result to keep | Verify each, reword claims; follow into Preprints 2, 3, 7 | 6–10% |
| **3** | #43, #09, #26, #34 | Contradicted by their own saved results | Diagnose the #43 two-pass decoder, paired test; rerun #09 on CPU with more trials; fix passkey and S₄ wording | 10–15% |
| **4** | #33, #35, #36, #27, #31, #32 | Compression claims drive Preprints 4–5 | Decode the backed-up outputs, count weights and training data consistently, separate measured from projected | 12–18% |
| **5** | #37, #38, #39 | Textbook facts presented as discoveries | State what is classical, disclose seed selection, fix baseline names | 6–10% |
| **6** | #19, #23, #24, #25, #29 | Mostly GPU; only wording and baseline caveats are possible (DeltaNet can be tested small) | Read-through, caveats | 8–12% |
| later | #02–#08, #10–#15, #16–#18, #20, #28, #30 | Mostly overstated wording; many cheap CPU reruns | One wording pass; #01 is done | 15–20% |

Start with batch 1, then batch 2.

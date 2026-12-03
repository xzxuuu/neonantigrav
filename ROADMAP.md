# ⊙ NeonAntigrav · Master Observatory Roadmap (Phases I–V)

> **Rewritten for the discovery audit.** The summary lines, Phase IV and Phase V were rewritten after all fifty discoveries were audited (errata E416–E820 in [ERRATA.md](ERRATA.md); scores in [errata/DISCOVERY_AUDIT_SUMMARY.md](errata/DISCOVERY_AUDIT_SUMMARY.md)). The earlier text is in the git history. The Phase I–III lab list is a record of what was built, not of what was verified; lab corrections are in ERRATA.md. Speedups over FP32 quoted before the audit were usually measured against scalar loops (E8).

**Observatory state:**
- **100-Lab Centennial Observatory *(built; seal `14b9b66e9c3d3bc6` is of the original snapshot and no longer matches the audited proofs)*:** 100 live simulations (`71,415` HTML/JS LOC) · 102 Python proof and synthesis scripts (`22,956` Python LOC) · 8 constellations · 5 spines · 494 cross-domain bridges (`558` total edges · Fiedler λ₂ = 0.28488 · diameter 4 · mean path 2.2752 hops · modularity 0.3091).
- **Research archive:** 50 studies, all audited. Of 150 headline claims (three per card), 21 held as worded, 78 were narrowed and 51 withdrawn (one reader's judgment, not independently checked). `77/100` labs cited across `318` links · `21` C++17 engines · `52` JSON data files.
- **Preprints:** 8 LaTeX manuscripts in `paper/`, none submitted. Their old check counts compared text with saved data, not whether the claims were right, and are not quoted here.

---

## Phases I–III · The 100-Lab Centennial Observatory (Labs #01–#100 — Complete ✓)

- **Phase I · Core 57-Lab Foundation *(Labs #01–#57 — Complete ✓)*:** All 8 Constellations (`Number Theory`, `Quantum`, `Topology`, `Relativity`, `Chaos`, `Randomness`, `Optima`, `AI & Mind`) and 5 emergent mathematical spines established.
- **Phase II · Milestone #80 *(Labs #58–#80 — Complete ✓)*:**
  - **Wave 1 · Disordered Systems, High-D Geometry & Macroscopic Quantum:** `#58 Spin Glasses & 3-SAT`, `#59 High-D Spheres & JL`, `#60 Josephson & SQUID ⊙`.
  - **Wave 2 · Cutting-Edge LLM Mechanisms:** `#61 RoPE, Induction & SAEs`, `#62 Scaling, Double Descent & EoS`, `#63 Mamba SSD, HiPPO & GRPO`.
  - **Wave 3 · Language, Writing Systems & LLM Semantics:** `#64 Scripts, Aleph (א) & BPE`, `#65 Gematria, Greek Math & K₂₂`, `#66 PIE Tree, Vowel Shift & Bard`, `#67 LLM Semantic Manifolds ⊙`.
  - **Wave 4 · Three-Scale Biophysics:** `#68 Hodgkin–Huxley Spikes`, `#69 Protein Folding Funnel (HP)`, `#70 Turing Morphogenesis & Eigen`.
  - **Wave 5 · Logic, Computability, Category Theory & Proof Theory:** `#71 Busy Beaver & Chaitin Ω`, `#72 Category Theory & Yoneda ⊙`, `#73 λ-Calculus, Curry–Howard & HoTT`, `#74 Ordinals ε₀, Hydra & Ramsey`.
  - **Wave 6 · Sacred, Historical & Combinatorial Geometries:** `#75 Dee Monas ⊙ & Enochian`, `#76 I Ching Q₆ & Tree of Life ⊙`, `#77 Metatron 24-Cell & Sri Yantra ⊙`, `#78 Llull, Girih & Kepler Harmonies`, `#79 Retrocity, Palindromes & Dee 252`.
  - **Milestone #80 · Phase III Gateway:** `#80 AdS/CFT Holography, Ryu–Takayanagi, {5, 4} HaPPY QEC & LQG Spin Networks ⊙`.
- **Phase III · Centennial Completion *(Labs #81–#100 — Complete ✓)*:**
  - **Wave 7 · Acoustics & Cymatics:** `#81 Chladni Plates`, `#82 Musical Tuning & Tonnetz`, `#83 Wavelets & Gabor`, `#84 Phononic Topological Sound`.
  - **Wave 8 · Evolutionary Ecology & Active Matter:** `#85 Replicator Dynamics`, `#86 May Paradox`, `#87 Vicsek Active Matter`, `#88 Epidemic Percolation`.
  - **Wave 9 · Post-Quantum Crypto & Class Fields:** `#89 LWE/LLL Lattices`, `#90 STARKs & FRI`, `#91 QKD (BB84/E91)`, `#92 Heegner Class Fields`.
  - **Wave 10 · Turbulence, Horizons & Gauge Theory:** `#93 2D Navier–Stokes`, `#94 Penrose–Hawking Horizons`, `#95 Schwinger/Unruh/Casimir`, `#96 Lattice Gauge & Wilson Loops`.
  - **Wave 11 · TDA, Ricci Flow & Capstone:** `#97 Persistent Homology (TDA)`, `#98 Ricci Flow & Perelman Entropy`, `#99 Flow-Matching World Models`, `#100 ⊙ The Centennial Circumloop` (Merkle SHA-256 Seal `14b9b66e9c3d3bc6`).

---

## Phase IV · Computational Research & Manuscripts (Discoveries #01–#50, audited)

Each line states what the audit left standing. Cards in `app.js` and ERRATA.md give the full limits.

- **Arc A · Foundations (`#01–#15`):** Gaussian-prime persistent homology: the entropy gap against a symmetry-matched null is only about −2σ (`#01`). Embedding geometry during grokking: grokked runs differ from wd = 0 runs by the size of the drift, not its direction (`#02–#03`). An entropy-gradient term moves grokking earlier on ℤ₃₁, less than doubling the learning rate does (`#04`). Moufang and octonion tables, factored readouts and the entropy term (`#05–#07`, manuscript #1). LLL swap orders (`#08`), the known toric-code threshold and a graph-dependent percolation point (`#09`), E₈ quantisation that does not beat lzma (`#10`), small exact studies of doped Clifford circuits, curvature-weighted Kuramoto coupling, community webs, ringdown sensitivity and Rényi-2 penalties (`#11–#15`).
- **Arc B · SO(k) recurrences and test-time depth (`#16–#30`):** Word-problem extrapolation happens on some seeds only (`#17`). Longer-window results are against small attention baselines that mostly recover under a sliding window or tuning (`#19–#22`). SO(4/8/16) Triton kernels beat attention forward+backward only at long lengths and against a wider operator (`#23`, `#25`). WikiText-103 runs use one seed and unevenly tuned baselines (`#23`, `#25`, `#26`, `#30`; manuscripts #2 and #3). Passkey tests are an easy synthetic task (`#28`, `#30`). Looped 31M cores did not improve beyond their trained depth (`#29`).
- **Arc C · Compression and ternary weights (`#31–#36`):** Lossless coding of 50 KB to 1 MB slices of enwik8, with weights not counted in bpc and 1 GB figures projected rather than run: 1.8215 bpc on a 200 KB slice with INT8 SO(16) (`#33`), 1.7472 with a ternary model (`#36`; five-slice mean 1.7856). The TL1 kernel is 1.36× an SDOT2B arm and the network still has float parts (`#35`). Manuscripts #4 and #5.
- **Arc D · Ternary orthogonal matrices (`#37–#39`):** Lagrange and Burnside facts and the signed-permutation Barrington cell are textbook. Training finds exact representations in a minority of seeds, after which long-length accuracy holds by construction (manuscript #6).
- **Arc E · Quantum gates and surface codes (`#40–#41`):** “Quartimax ≡ magic” is a definition; exact crystals appear in 6/12 (1Q) and 1/12 (2Q) seeds. Ternary surface-code decoders run under 1 µs; the d=5 net beats Y-blind MWPM by only 1.0–1.1× (manuscript #7).
- **Arc F · `#42–#50`:**
  - `#42`: the potential (4 − s)(s − 1) vanishes exactly on F₄ (elementary); Sinkhorn and D₄ quantiser results are textbook.
  - `#43`: 3D surface-code decoder under 1,000 ns per round (plain MWPM is too); beats Y-blind MWPM 12/12; 7.3–8.0× over vectorized FP32.
  - `#44`: a FRI low-degree check, **not** a ZK-STARK and not 129-bit; the verifier accepts a 0-query proof.
  - `#45`: argmax over a stored table of 4,096 patterns, a 12-byte CRT stepper exact by construction, and a flow net that does worse than snapping its own clue.
  - `#46`: a Chern-map classifier whose large margin was over an unwrapped sum; Aztec tilings reproduce the Arctic Circle; Schramm agrees at κ = 2, 6 only.
  - `#47`: the 9 Heegner fields up to |D| ≤ 100,000 (textbook); the classifier loses to likelihood-ratio or template rules at one end of its comparison.
  - `#48`: textbook physics reproduced; the OAM net loses to a one-line angle rule with no training.
  - `#49`: textbook criticality simulations; the Ising net loses to the same two features refitted at the test noise.
  - `#50`: the claim that ternary is the only radix that works is **withdrawn** (E815–E820). Manuscript #8 was built on it.

---

## Phase V · Pause & Reassessment

1. **Manuscripts:** none should be submitted without rewriting around the audited results.
2. **External benchmarks:** untested; any application of the TL1 kernels or decoders to outside benchmarks remains to be done, with tuned and vectorized baselines, several seeds and weights counted.
3. **Uncited labs:** `23` of `100` are cited by no discovery.

# Discovery audit: accuracy before and after (#01–#25)

**Scope.** Discoveries #01–#25 only. **#26–#50 are not audited and are excluded from every number here.** `research/TRIAGE.md` has only a first-pass reading of them, and some looked badly wrong there. Written 2026-12-01 at commit `c77442e`, from the audit records (`ERRATA.md` “Discovery audit”, E416–E610), `research/TRIAGE.md`, and the cards in `app.js` before (`origin/main`, `1c67e0d`) and after. No audit was redone and no GPU work was run.

## How accuracy is scored

The unit is a **headline claim**: the three metric tiles each card showed before the audit, 75 in all. They are a fixed set that was not chosen after seeing the results. Each is marked:

- **H (held)** — stands essentially as worded. Counts 1.
- **N (narrowed)** — a number or a direction survives, but the factor, scope, comparison or reading changed materially. Counts ½.
- **W (withdrawn)** — what the tile was there to assert does not stand, even if the number in it was computed correctly. Counts 0.

Where a tile’s main point was a margin over a baseline and the margin was withdrawn, it is W; where it led with the model’s own figure and added the ratio, it is N. One held tile (#01’s third) is a citation, not a research result.

**These marks are a judgment, not a measurement.** They were assigned by one reader of the audit records, after the audits, and not independently checked. The ½ for N is arbitrary; read H/N/W counts first. Tiles do not carry every claim: card text, titles, scripts and manuscripts held more, which is why the errata counts are higher. A true result can appear only in the text (#03’s does), so 0/3 does not mean nothing survives.

## Totals

| | Before (old tiles, judged against the audit) |
|---|---|
| Held | **10 of 75** |
| Narrowed | **29 of 75** |
| Withdrawn | **36 of 75** |
| Score (H + ½N) | 24.5 of 75 |

- By discovery: 4 scored 0 of 3, 14 scored ½–1, 4 scored 1½, and 3 scored 2 or more.
- 195 errata entries (E416–E610) over the 25, 4 to 13 each. An entry is a corrected or qualified claim; the count is not a count of false claims.
- 23 of 25 card titles were changed (all but #01 and #12).
- All 25 cards now carry a correction note.

**After.** The cards now state the narrowed or surviving versions, and the audits record no headline claim they left standing that they know to be false. That is all “after” means. It is **not** a score of 100%: nobody has independently reviewed the corrected text, this summary did not re-verify card numbers one by one, and the underlying research is no better than before. The last column of the second table lists what is still untested.

## Score per discovery

| # | Topic | Tiles 1–3 | Score before | H/N/W | Errata entries |
|---|---|---|---|---|---|
| 01 | Gaussian primes, persistent homology | N W H | 1.5/3 | 1/1/1 | 4 |
| 02 | Grokking geometry, ℤ₃₁ | W H W | 1/3 | 1/0/2 | 4 |
| 03 | Grokking geometry, S₄ and D₁₆ | W W W | 0/3 | 0/0/3 | 5 |
| 04 | Entropy-gradient intervention | N N H | 2/3 | 1/2/0 | 7 |
| 05 | Moufang loop, octonion tables | N W H | 1.5/3 | 1/1/1 | 7 |
| 06 | Two-matrix bilinear readout | H N H | 2.5/3 | 2/1/0 | 8 |
| 07 | Entropy term + readout, A₅, Transformer | N N N | 1.5/3 | 0/3/0 | 13 |
| 08 | LLL swap orders | N N W | 1/3 | 0/2/1 | 7 |
| 09 | Toric-code threshold, winding | W W W | 0/3 | 0/0/3 | 9 |
| 10 | E₈ quantisation, enwik8 | W W W | 0/3 | 0/0/3 | 9 |
| 11 | Magic, Krylov, spectra | N W W | 0.5/3 | 0/1/2 | 7 |
| 12 | Ricci curvature, Kuramoto | W W W | 0/3 | 0/0/3 | 8 |
| 13 | Community webs, lattice game, flocks | N N W | 1/3 | 0/2/1 | 8 |
| 14 | Black-hole quasinormal modes | H W W | 1/3 | 1/0/2 | 8 |
| 15 | Rényi-2 penalty, small bilinear models | N N N | 1.5/3 | 0/3/0 | 8 |
| 16 | Bilinear byte models, rank penalty | W N N | 1/3 | 0/2/1 | 8 |
| 17 | SO(k) models on group words | N W W | 0.5/3 | 0/1/2 | 11 |
| 18 | SO(4) mixer: enwik8, recall, S₄ | W N N | 1/3 | 0/2/1 | 10 |
| 19 | Longer windows, layer order | W W N | 0.5/3 | 0/1/2 | 9 |
| 20 | BPE-1024 models, Layer-0 anatomy | N W N | 1/3 | 0/2/1 | 8 |
| 21 | Muon, Fisher–Rao lengths | W N W | 0.5/3 | 0/1/2 | 9 |
| 22 | Looped models at depth and length | W H W | 1/3 | 1/0/2 | 8 |
| 23 | Triton SO(4) kernel, 50M models | N W W | 0.5/3 | 0/1/2 | 6 |
| 24 | Block size and recall | H H N | 2.5/3 | 2/1/0 | 6 |
| 25 | SO(k) kernels, 46M models, <BOS> | N N W | 1/3 | 0/2/1 | 8 |

## Before and after, per discovery

“Claimed” lists the three old tiles in order. “Card now” and “Survives” are shortened from the cards and ERRATA; go there for conditions and seed counts.

| # | Claimed before | Accurate before | Card states now | Survives | Still untested |
|---|---|---|---|---|---|
| **01** | sieve null explains the gap (|z|≤1.7); all 6 H₁ metrics explained; OpenAI/Lean 2026 citation | 1.5/3 | about −2σ against a symmetric parity null; √10 reach 1,024.4 | H₁ statistics reproduce; small-step reaches are finite computations; the citation is right | the cited OpenAI proof; priority |
| **02** | three ρ=±1.0000 grokking laws; Π_DFT 0.787→0.966; 29.7% early signal | 1/3 | with weight decay the Gram matrix ends far more circulant; ρ is not a grokking law | test 100% vs 0.6%; Π_DFT gap on 11 seeds | the ρ=±1 readings on A₅ that build on it (left to #07); priority |
| **03** | ρ≈±1 and Π_PW 99–99.9%; Plancherel equipartition | 0/3 | with weight decay the Gram matrix ends far closer to bi-invariant | bi-invariance gap on 11 seeds of each group (not one of the old tiles) | other architectures; left/right chirality; priority |
| **04** | 2.16× (ℤ₃₁) and 1.48× (S₄) faster grokking; an orthogonality identity | 2/3 | ℤ₃₁ median 575→400; doubling the learning rate does more; S₄ weak | identity; about 1.4× on pinned-norm ℤ₃₁ (20 seeds) | tuned rate, radius and λ per arm; why; novelty |
| **05** | M₃₂ in 142 epochs; ρ=±1 and 99.85% purity; degree staircase 2→3→4 | 1.5/3 | M₃₂ earliest (150 vs 275); O₃₂ fails at 55%, groks at 80% | M₃₂ earliest of four; quotient before sign; exact algebra | why M₃₂ is early or O₃₂ stalls; other loops; tuning per table; novelty |
| **06** | d=2 reaches 93.1%; +50.6 points over quadratic; Latin control at chance | 2.5/3 | 62%→94% at equal settings; best quad 61, d=1 71, d=2 96 | about 30 points at equal settings (10 seeds), about 25 tuned | why it helps; nuclear-norm control; full tuning |
| **07** | octonions 4/4 at 98.9%; A₅ 99.93% with ρ=±1; an exact quotient wall | 1.5/3 | 1/10→9/10 seeds at defaults; S₃₂ 66→83%; A₅ groks 13/13 | the term helps at default settings; A₅ groks; Transformer learns quotient only | why; wider tuning; other Transformers; priority; figures still carry old text |
| **08** | 100% monotone “curvature flow”; 3.53× fewer swaps on “Kyber”; LWE cliff | 1/3 | greedy order 2.7–3.5× fewer swaps; monotonicity follows from the swap rule | swap savings at similar quality | larger dimensions, BKZ, real Kyber, priority; Lab 89 |
| **09** | matching threshold = winding threshold; sign flips at p_c; burst noise inverts order | 0/3 | p_c 10.30±0.08% (known); bursts about 8.7% per qubit; winding depends on r | known threshold reproduced; lower threshold under burst noise | larger sizes for matching, weighted matching, anisotropic model, priority |
| **10** | −1.26 bpb win; +3.12/−1.62 dB paradox; 1.911 bpb mix | 0/3 | best totals: scalar 2.92, E₈ 2.95, lzma 2.29 bpb | raw E₈ ~0.09 bpb under scalar at 3–3.9 bits/weight; scalar ahead at best settings | other seeds and sizes; the audit’s extra runs are not saved in the repo |
| **11** | 0≪2T≪2N hierarchy; Krylov crossing; magic survives localisation | 0.5/3 | spacing ratio settles ~4 T gates; ~2.05 T per qubit for 85% magic | chaos statistics arrive long before magic (N=5–10) | N>10; higher-order chaos probes; transition location |
| **12** | −50.4% critical coupling; 158× wider hysteresis; β₁ governs traps | 0/3 | coupling for R=0.5 up 67%, for 0.65 down 15%; hysteresis width ~2–3 | curvature finds bridges; triangle-term hysteresis; hub removes winding states | finite-size scaling; other graphs and frequencies; published rewiring methods |
| **13** | 3-body damping gives 0% blow-up; extinction cliff at D≥12; 74× vortex unbinding | 1/3 | cubic or self-damping both stop blow-up; windings at random-heading level | damping bounds growth; mobility removes species; flock order falls with noise | longer runs, size studies, order of the transition |
| **14** | 6×10⁻⁹ match to Leaver; 1.66M× overtone shift; 100.000% invariance and detector SNRs | 1/3 | n=2 moves ≈8,400× farther than n=0; SNRs are idealised | overtones far more sensitive than n=0; echoes ∝ reflectivity | other ℓ and spin; converged pseudospectrum; real noise |
| **15** | 23.1× smaller at 99.84%; sub-table grokking; sedenion wall broken | 1.5/3 | 2,560 params learn O₃₂ (10/10); degree-4 95.4 vs 92.9% | small bilinear models learn O₃₂; degree-4 a few points better | λ per penalty; coded model size; priority |
| **16** | 3.245 bpb on real Wikipedia; 6.2× rank rescue; +75.4 points at S₄ step 4 | 1/3 | 3.45 vs 3.50 vs 3.59 bpb; below order-3 counts (2.74) | S₄ step-4 advantage (8 seeds); bilinear MLP trains well | MLP tuning; longer training; novelty |
| **17** | A₅ 100% at L=1,000; emergent golden ratio; Platonic solids | 0.5/3 | 3/5 seeds for SO(3); 1,140 parameters | SO(k) can learn the group and stay exact far beyond training length | why seeds fail; tuning; real Mamba/S4 |
| **18** | 2.602 bpb headline; S₄ +87.4 over diagonal; hybrid Pareto knee | 1/3 | S₄: SO(4) 87.5%, unconstrained 100%; enwik8 ties diagonal | SO(4) beats positive-decay diagonal and 2-layer attention on S₄ | tuning; matched parameters; long-T speed |
| **19** | 8× extrapolation beating “Llama-3”; 3:1 hybrid; induction-sandwich law | 0.5/3 | windowed attention 2.03 ≈ SO(4) 2.04, diagonal 2.00 | recurrences run at 8× length; attention first fails in the 3-layer stack | tuning, longer training, matched parameters, real baselines |
| **20** | beats attention by 0.322 bpb; 7.4× rank; rotation syntax anatomy | 1/3 | attention 2.66, SO(4) 2.46, diagonal 2.45 | recurrent mixers ~0.2 bpb ahead; low gate on space | longer training; ablations; novelty |
| **21** | Muon 2.41× faster grokking; 4.04× rank rescue; 2.72× lower perplexity at 8× | 0.5/3 | tuned AdamW 42 epochs beats tuned Muon 300; windowed attention ≈ SO(4) | at saved rates Muon is sooner; Muon helps short byte runs and rank | wider optimiser grids, other tasks, longer runs |
| **22** | 100% pointer chasing at 64× depth; A₅ 91.2% at D=256; 4.36× corner | 1/3 | pointer chaser needs no training; windowed attention beats SO(4) | A₅ depth lead; gate keeps depth stable | other rates and seeds; renormalisation without gate |
| **23** | kernel beats FlashAttention-2 (1.57×); 115 vs 197 PPL; 2.02× margin | 0.5/3 | kernel faster only at 16K; attention arm untuned (137.4 in #26) | kernel is correct; SO(4) loss stays flat to 4K | all GPU timings and training reruns (no GPU) |
| **24** | 99.9/99.3% recall; 98.5% overwrite; enwik8 2.418 record | 2.5/3 | no k≥M law; DeltaNet 98.6% when trained longer | recall rises with block size at 480 steps; SO(16) most reliable | only 2 seeds; SO(8)/SO(16) longer; enwik8 not rerun |
| **25** | 95.15 PPL (2.44×); 3:1 93.65 (2.48×); SO(8) sweet spot 97.5% | 1/3 | kernel faster only at long T; 8 seeds: SO(4) 7, SO(8) 4, SO(16) 1 reach 90% | PPL falls with k (1 seed); correct gradients; <BOS> effect | all GPU parts (not rerun); tuned or matched-width comparisons |

## What “after” does not cover

- **#26–#50**: unaudited. Later cards were not changed by this audit.
- **GPU results** (#23, #25, and GPU-trained figures elsewhere): checked against saved JSON and code, or by small CPU reruns; timings and large training runs were not repeated.
- **Figures** with old wording drawn inside them (noted in the records for Preprint 1’s fig1–fig4), and **LaTeX**, which was not compiled.
- **Lab pages**, the links between labs, `proofs/` and `data/` are outside the discovery audit.
- **Literature**: most priority and “this is known” statements are from memory.
- **Short training budgets and untuned baselines** remain possible in comparisons not examined (ERRATA “Still open”).

## Record inconsistencies

Three were found while writing this and fixed on 2026-12-01: a stale “Not corrected in place” item in `ERRATA.md` “Still open”; `research/TRIAGE.md` text from before the audit with no note saying so; and its table, where #01–#10, #15 and #17 still showed first-pass risk letters (and #09 and #17 lacked their errata numbers).

Also fixed afterwards: the app header in `index.html`, which read “50 Verified Studies”, now says which discoveries were audited. Noticed and not changed: the text of card #50 in `app.js` still says “50 Verified Studies”; #50 is unaudited.

## Added later: #26

This file scores #01–#25 only, and its totals above are unchanged. #26 was audited afterwards (2026-12-02, E611–E618; `ERRATA.md`), with the same rules. Its three pre-audit tiles, from `app.js` at `1c67e0d`: “Pure SO(16) @ 8K: 50.84 PPL (1.90×)” **N** (the number is as saved, the margin is two sequences and 1.42× at the trained length against an attention model tuned more than the SO(16) arms); “3:1 SO(16) @ 8K: 52.44 PPL (1.84×)” **N** (same); “4K Passkey: 3:1 25.5% vs L3 8.6%” **W** (per-token accuracy, not recall: exact recall is 0.0% for both, the ratio is 1.5–1.6× on two more seeds, and Llama-3 is ahead up to 1K). **H/N/W = 0/2/1, score 1 of 3**, 8 errata entries. Its card, explorer, scripts and paper sentences were corrected like the others. This is one reader's judgment, as above.

## Added later: #27

#27 was audited afterwards (2026-12-02, E619–E626; `ERRATA.md`), with the same rules; the totals above and #26's are unchanged. Its three pre-audit tiles, from `app.js` at `1c67e0d`: “Lossless enwik8: 2.584 bpc (SHA✓)” **N** (the number is as saved; the SHA check covers 500 tokens of the INT8 stream, not the online stream behind 2.584, weights are not counted, and lzma primed with the same 1.9 MB codes the slice at 2.36); “1-Core CPU: 1,195 tok/s (3.63×)” **N** (one random-weight timing; 1.2× at T=128, 3.63× only at 8K, Llama-3 times not monotone); “L1 State: 12–24 KB (8,192× less)” **N** (the arithmetic is right but it is state against KV cache, with 16–20 MB of weights left out). **H/N/W = 0/3/0, score 1.5 of 3**, 8 errata entries. Two claims in the card text, not in a tile, were withdrawn: “beats bzip2/lzma/gzip” and the 181.7 MB projection. This is one reader's judgment, as above.

## Added later: #28

#28 was audited afterwards (2026-12-02, E627–E634; `ERRATA.md`), with the same rules; the totals above and #26's and #27's are unchanged. Its three pre-audit tiles, from `app.js` at `1c67e0d`: “32× (8K) Passkey: 100.0% Exact!” **H** (the number is as saved, repeats on a second CPU seed, and the RoPE arms are at 0.0%; the comparison with Llama-3 NoPE is narrower than the card's 75.0%, which is one seed, 89.6–91.7% on two more, and the task is an easy unique-marker one with 48 sequences at 8K); “4K Needle Attn Mass: 100.0%!” **N** (true and repeated, but it is the best of four heads in one layer on 32 sequences, and plain NoPE and NoPE-SSMax score the same); “enwik8 vs NoPE: −0.947 bpb (2.43×)” **N** (−0.947 is a T=128 gap and 2.43× a T=1,024 ratio on equal text, as computed; “2.152→2.363” is the hybrid's own range scored on different bytes, and a pure SO(16) beats every hybrid). **H/N/W = 1/2/0, score 2.0 of 3**, 8 errata entries. One claim in the card text, not in a tile, was withdrawn: “eliminating hybrid OOD drift” (the drift is mostly different text). This is one reader's judgment, as above.

## Added later: #29

#29 was audited afterwards (2026-12-02, E635–E641; `ERRATA.md`), with the same rules; the totals above and #26's, #27's and #28's are unchanged. Its three pre-audit tiles, from `app.js` at `1c67e0d`: “16× (4K,D8): Pure SO(16) 390.1 (1.70×)” **N** (the number is as saved; 1.30× of the ratio is the gap at 512 and it is 1.45× against the geodesic Llama-3; one seed, 14.75M tokens, 4 sequences at 4K); “32× (4K,D16): 1:1 NoPE 529.5 (1.47×)” **N** (true in the D16 column, 1.06× against the geodesic Llama-3, and the arm's own D4 is 12% lower); “Banach δ₁₆: 0.0023 vs 0.0455 (19.8×)” **N** (the ratio is as saved and reproduces on a CPU model, but it is a step size of two different recurrences and does not track quality: Pure SO(16) has 0.00285 and loses 47% from D8 to D16). **H/N/W = 0/3/0, score 1.5 of 3**, 7 errata entries. One claim in the card text, not in a tile, was withdrawn: “stable in both axes / more loops help” (every arm is best at the trained D=4). This is one reader's judgment, as above.

## Added later: #30

#30 was audited afterwards (2026-12-02, E642–E649; `ERRATA.md`), with the same rules; the totals above and #26’s to #29’s are unchanged. Its three pre-audit tiles, from `app.js` at `1c67e0d`: “47M @ 32K (64×): 53.38 PPL (1.36 GB)” **N** (the number is as saved but it scores a 65,536-token window of two sequences, while the lengths on the first 32,768 tokens are flat at 56.1–56.8; 1.36 GiB is a batch-1 forward without logits); “16K (64×) Passkey: 100.0% vs 0.0%” **N** (192/192 holds as saved for a 0.76M-parameter model on the easy one-marker task, one seed, not the 47M; a Llama-3 with no position code scores 74% on a CPU rerun, so the 0.0% is RoPE); “1-Core NEON INT8: 21.8k–60.3k tok/s (1.01h enwik9)” **N** (the speeds reproduce within 10%, but they are an untrained 4.1M model and a different trained 1.13M model, and the hours use 220M tokens where 458M are measured: 5.84 h and 2.11 h). **H/N/W = 0/3/0, score 1.5 of 3**, 8 errata entries. Claims in the card text, not in a tile, that did not survive: “improves with context out to 64×” (the 8K and 32K scores are other text; on one text it is flat) and “unifies every winning discovery” (the flagship is not better than #26’s Pure SO(16)). This is one reader’s judgment, as above.

## Checking

```bash
python3 -B errata/discovery_checks.py
```

It printed “All discovery checks hold” (exit 0) on 2026-12-01 at `c77442e`. It tests the audit’s findings, not the scoring above.

## Added later: #31

#31 was audited afterwards (2026-12-02, E650–E657; `ERRATA.md`), with the same rules; the totals above and #26’s to #30’s are unchanged. Its three pre-audit tiles, from `app.js` at `1c67e0d`: “50KB Cold: 2.216 bpc (vs 2.928 bzip2)” **N** (the number and the cold baselines are as saved, but the nets were trained on the 1.9 MB before the slice and lzma primed with it scores 2.358, so the gain is 6%, not 24–26%; the 13,848 B excludes 940 KB of weights); “1-Core Blind Decode: 3.17h enwik9 (85.6 KiB/s)” **N** (the speed reproduces, 84 KiB/s, and holds 3% lower on a 1 MB stream, but the hours scale a 50–100 KB timing and no enwik9 byte was processed; the projected archive is 278 MB against the 100.42 MB record); “6/6 Blind SHA-256 PASS (Δ=+0.0017 bpc INT8)” **H** (every decoded byte is compared; the INT8 cost is +0.0017 to +0.0038 bpc depending on slice and seed, and “6” is FP32 and INT8 on three slices of one model). **H/N/W = 1/2/0, score 2.0 of 3**, 8 errata entries. Claims in the card text, not in a tile, that did not survive: “crushing” the baselines (primed lzma is 6% behind) and “77.0% shrink” (the output is 77.0% of the raw size, a 23.0% shrink). This is one reader’s judgment, as above.

## Added later: #32

#32 was audited afterwards (2026-12-02, E658–E665; `ERRATA.md`), with the same rules; the totals above and #26’s to #31’s are unchanged. Its three pre-audit tiles, from `app.js` at `1c67e0d`: “100KB Warm: 2.1721 bpc (3/3 vs Llama-3)” **H** (reproduces at two seeds, 2.1689 and 2.1674, and SO(16) beats Llama-3 on all three slices both times; the slices are two byte sets and lzma primed with the training text is 7.5% behind); “Free Online ΔW_fw: −0.061 bpc (0 B)” **N** (the 0 B and the 0.0607 are real but are the net alone; the coded output gains 0.004–0.016 bpc and decodes 19–30% longer); “1-Core enwik9: 5.92h (6/6 SHA-256 PASS)” **N** (every decoded byte is compared, but the hours scale a 100 KB cold timing, the warm arm is 6.67 h saved and 5.9 h on a rerun, and no enwik9 byte was processed; the projected archive is 273 MB against the 100.42 MB record). **H/N/W = 1/2/0, score 2.0 of 3**, 8 errata entries. Claims in the card text, not in a tile, that did not survive: “63.4% shrink” (a 36.6% shrink) and the baselines, which are cold while the nets saw the 1.9 MB before the slice.

## Added later: #33

#33 was audited afterwards (2026-12-02, E666–E673; `ERRATA.md`), with the same rules; the totals above and #26’s to #32’s are unchanged. Its three pre-audit tiles, from `app.js` at `1c67e0d`: “100MB enwik8 Test: 1.8215 bpc (−0.710 vs lzma)” **N** (reproduces, 1.8149 on a retrain, but the slice is 200 KB of the file, only 30 MB of the 90 MB split was encoded, and lzma primed with the 10 MB warm prefix is 2.0194, so the lead is −0.198); “Standalone SO(16): 1.8953 vs Llama-3 2.0330” **N** (SO(16) stays ahead at two seeds, but the 1.8953 is the online-adapted net against a Llama-3 with no online arm: static against static −0.094, coded output 2.7%); “1-Core enwik9: 10.00h (5× under 50h limit)” **N** (reproduces at 9.9 h, but it is a 7.2 s timing of 200 KB scaled 5,000×, the timer leaves out the 10 MB replay, and the 231 MB projected archive is 2.3× the record). **H/N/W = 0/3/0, score 1.5 of 3**, 8 errata entries. Claims in the card text, not in a tile, that did not survive: “90 MB training” (30 MB, ~9% sampled), the “−0.351 data-scaling leap” (other text and a net twice the size) and “61.8% shrink” (a 38.2% shrink).

## Added later: #34

#34 was audited afterwards (2026-12-02, E674–E682; `ERRATA.md`), with the same rules; the totals above and #26’s to #33’s are unchanged. Its three pre-audit tiles, from `app.js` at `1c67e0d`: “8× enwik8: 2.509 bpc in 285 KB (22.4× < L3)” **N** (the number is as saved and repeats at two seeds, but it beats the FP32 Llama-3 only at 8× the trained length, the Llama-3 is 0.16 ahead at T = 128, and the 22.4× compares FP32 with ternary-packed bytes: 1.22× against a ternary Llama-3 of the same script); “S₄ Coxeter Resonance: 24.0% vs FP32 13.6%” **W** (does not reproduce: on six seeds every arm is at chance, 3.4–4.8% against 4.17%, and the saved Llama-3 3.82% is chance; “resonance” names a number, and the reflection vectors are continuous); “2-Bit NEON: 938 KB RAM (16×), 36.7k tok/s” **N** (speed and parity repeat, but the models are untrained, 16.0× is 4 B per 0.25 B by construction, 938 KB is the packed matrices without the embedding, and the hours use 220M tokens where 437M are measured). **H/N/W = 0/2/1, score 1.0 of 3**, 9 errata entries. Claims in the card text, not in a tile, that did not survive: “0 multiplies, 0 activations” (the engine uses INT8 multiply-accumulate, float norms and gates, an elementwise u·v product and a sigmoid), “extrapolates monotonically” as evidence (a 0.4% gain below the seed spread, which FP32 SO(16) also shows) and “33.3% exact zeros” as a result (the quantiser’s rate, 30.9% on Gaussian weights).

## Added later: #35

#35 was audited afterwards (2026-12-02, E683–E692; `ERRATA.md`), with the same rules; the totals above and #26’s to #34’s are unchanged. Its three pre-audit tiles, from `app.js` at `1c67e0d`: “230.7 MB 1 GB Proj (1.8382 bpc, 862 KB ov)” **N** (1.8382 reproduces, 1.8366 at a second seed, and the weight bytes are real, but it is a projection from one 200 KB slice, the ternary model is 0.9% worse in bpc than the INT8 one and the 0.3% margin over D#33 is the weight bytes, a tie at seed 1; the 861.7 KB was never assembled into an archive); “Zero-Mul TL1: 22.5k–45.8k tok/s (Beats SDOT!)” **N** (the speed repeats and TL1 is 1.36× the SDOT2B arm of the same script, and the block products are multiplication-free, but the engine keeps an INT8 vdot head and float norms, gates and recurrence, and the 21,788 it beats is #30’s other model, re-timed at 21.7k against TL1’s 25.4k); “2.89× ΔW_fw Recovery (−0.1256 bpc, 9/9 SHA)” **N** (the net-alone number and its 2.9× ratio repeat, but the coded gain is −0.052 at +15% decode time, the “tax” is measured against an INT8 net of another recipe, and the nine decodes are one 200,000-byte slice). **H/N/W = 0/3/0, score 1.5 of 3**, 10 errata entries. Claims in the card text, not in a tile, that did not survive: “true zero-multiplier engine”, “strictly Pareto-dominating D#33” (a tie at a second seed), “beating the FP32 Llama-3” for the 1.85M model (true only with an online readout the Llama-3 lacks; its static 1.923 is 0.05 behind) and the hours (one 200 KB decode × 5,000).

## Added later: #36

#36 was audited afterwards (2026-12-02, E693–E701; `ERRATA.md`), with the same rules; the totals above and #26’s to #35’s are unchanged. Its three pre-audit tiles, from `app.js` at `1c67e0d`: “1.7472 bpc / 219.3 MB (857 KB total!)” **N** (reproduces at seed 1, 1.7488, and the weight bytes are real, but the slice is 2.1% below the mean of five 200 KB slices (1.7856), so the projection is 224–226 MB, and the archive was never assembled); “Full 1.0 MB Blind SHA: 1.7994 bpc (35 s decode)” **H** (reproduces, 1.8029 at seed 1, byte-exact, the representative figure; only its 9.78 h is a scaled timing); “477 KB Looped 3L×2: 1.7696 bpc (221.7M)” **N** (the saved number, but 0.0017 better than the zero-retrain net and worse than the unlooped model on 1 MB, 1.8264, one seed and not retrained here). **H/N/W = 1/2/0, score 2.0 of 3**, 9 errata entries. Claims in the card text, not in a tile, that did not survive: “erasing 96.0% of the 1.58-bit tax” (nets alone of different recipes, not in the script), the “zero-retrain −0.0669 free” (half is the rewritten codec; the dual readout is −0.007 at +3.4% decode time), the “causal ablation”, “1.8515 beating INT8 1.8954” (another recipe) and “14/14 blind SHA” (two slices).

## Added later: #37

#37 was audited afterwards (2026-12-02, E702–E710; `ERRATA.md`), with the same rules; the totals above and #26’s to #36’s are unchanged. Its three pre-audit tiles, from `app.js` at `1c67e0d`: “100.0% @ T=100K & 10M Steps (S₄/A₅/S₅!)” **N** (true, and exact by construction once the snap lands on a representation: the crystals are the textbook ones, the snap lands in 2–3 of 12 seeds, the S₅ net is already 100% at 100K before it, and the C++ run matches for untrained permutation matrices too); “Lagrange A₅ Gap: FP32 k=3 vs 1.58b k=5” **H** (true: ternary orthogonal = signed permutations, 5 divides 2^k k! only for k ≥ 5; textbook rather than new, and divisibility is necessary, not sufficient); “hom_max=0.000000 · 552 B Full S₅ (12.4M/s)” **N** (all three numbers reproduce, but the 552 B is the LZMA of a table of all 120 matrices and leaves out the 12,000 B FP32 readout, and a Cayley-table loop is 37× faster than the 12.4M/s). **H/N/W = 1/2/0, score 2.0 of 3**, 9 errata entries. Claims in the card text, not in a tile, that did not survive as stated: “exact divisibility boundary” (S₄ at k=4, 6 and S₅ at k=6 divide and fail), “erasing 100% of FP32 drift” (the same net before its snap) and “zero-float” (the readout is FP32).

## Added later: #38

#38 was audited afterwards (2026-12-02, E711–E719; `ERRATA.md`), with the same rules; the totals above and #26’s to #37’s are unchanged. Its three pre-audit tiles, from `app.js` at `1c67e0d`: “19 B Universal NC¹: 512/512 Adder + D=11 (133.6M/s)” **H** (the adder is 512/512 against native addition, the depth-2…11 runs are exact and the speed reproduces at 135–138M ops/s; the cell is the textbook signed-permutation Barrington cell rather than a discovery, the adder takes 0.49–0.55 ms rather than 1.21 ms, and a signed-permutation loop does 260M steps/s); “FP32 Blows Up to 1.50e9 @ D=11 vs 0.0 Crystal!” **N** (the number reproduces exactly, but it is the 4×10⁻⁷ non-orthogonality of the learned float32 cell: the same cell orthogonalised ends at 0.65 and an exact golden-ratio cell at 0.08, every decision correct); “629 B ⊙-Hybrid: 100.0% @ 100K English (4.77M/s)” **N** (true for the chosen seed, which is one of 5 in 13, chosen on the test streams; the 100K stream has 2,720 distinct sentences from 20 test phrases of training words, a keyword rule gets 20/20, and the 629 B leaves out a 6,000 B FP32 readout). **H/N/W = 1/2/0, score 2.0 of 3**, 9 errata entries. Claims in the card text, not in a tile, that did not survive as stated: “neurally-discovered … (0 group labels!)” (the loss is the Barrington commutator identity; 1 of 16 restarts, 0 of 12 independent seeds) and “14.3× faster” (already 1.7×/0.7× on the card, still in the explorer).

## Added later: #39

#39 was audited afterwards (2026-12-02, E720–E727; `ERRATA.md`), with the same rules; the totals above and #26’s to #38’s are unchanged. Its three pre-audit tiles, from `app.js` at `1c67e0d`: “100.0% @ 100K Tokens (1,440 States, 2,273× OOD!)” **N** (true for the saved seed and exact by construction once the snap lands on a faithful signed-permutation representation; it lands in 1 of 12 seeds, the script keeps the first of four that scores 100.0% on its own stream, and the other 11 end at 0–12.5%); “2.714 bpt Prose (−0.592 vs Llama-3, 2.64× smaller)” **W** (the numbers reproduce, but the baseline is a 2-layer `nn.TransformerEncoder` whose 131,072-parameter position table is untrained beyond L=44 and which is scored at L=64: 2.75–2.84 bpt at L=44, 3-gram 2.76, the hybrid 2.72 ± 0.03 over 12 seeds, so “2.64× smaller” is the table and the gain over the pure liquid net is about 0.05 bpt); “58 B Zero-Float Bank: 415.9M tok/s (3/3 EXACT)” **N** (58 B = 44 B of ternary weights + 14 B of token map and leaves out a 25,600 B FP32 readout and the network; 415.9M is one 0.24 ms run inside a 252–437M rerun range, a sparse signed-permutation loop does 790–833M, and the 3 flags are one stream compared three ways). **H/N/W = 0/2/1, score 1.0 of 3**, 8 errata entries. Claims in the card text, not in a tile, that did not survive as stated: “0 group labels” (the loss supervises the group-element id after each query and the 7 tokens are model-free identifiable) and “all collapse to 0.0% at 100K” (the Llama and liquid baselines are never run beyond L=1,024; the λ=0 and pre-snap nets are float64 evaluations of inexact rotations).

## Added later: #40

#40 was audited afterwards (2026-12-02, E728–E737; `ERRATA.md`), with the same rules; the totals above and #26’s to #39’s are unchanged. Its three pre-audit tiles, from `app.js` at `1c67e0d`: “Quartimax L_Q ≡ Magic M₂ (2e-15) & |T⟩ 0.585 b” **N** (the numbers reproduce, but the “equivalence” is the definition the script uses, M₂ = −log₂((1/d)ΣR⁴); the published Choi-state stabilizer entropy has d+1 for d, so this M₂ is 1.1–1.5× it, the R_Z law is a trigonometric identity and the |T⟩ state is the closed-form maximiser, reached from 2,000 of 2,000 random starts); “2Q Entangling B₁₅⁺: 100.0% @ 100K (vs 0.0% FP32!)” **N** (true for the script’s seed 40 and exact by construction once the snap is a faithful signed-permutation representation; it lands in 1 of 12 seeds for 2Q and 6 of 12 for 1Q, the 0.0% FP32 is the same net before its snap evaluated in float64 and holds for 2Q only, since the 1Q λ = 0 FP32 net keeps 65.6–100%); “10M Zero-Float Gates: 243.7M/s (114.0× Faster!)” **W** (243.7M reproduces at 250–260M, but the 114× was already 15.7× against vectorized FP32 on the card note and the tile kept it; a plain signed-permutation loop does 311–322M and the check is one final matrix of one stream). **H/N/W = 0/2/1, score 1.0 of 3**, 10 errata entries. Claims in the card text, not in a tile, that did not survive as stated: “Fibonacci Anyon Magic Barrier … peaks at 0.901 bits at p=1.0 while abelian T³² = I collapses” (at p = 1.0 every circuit is the single gate T³² = T⁸ = I or σ₂³² = σ₂², one rotation) and “12 B / 282 B … all 11,520 Clifford states” (five generator matrices; the 11,520 are the group they generate).

## Added later: #41

#41 was audited afterwards (2026-12-02, E738–E746; `ERRATA.md`), with the same rules; the totals above and #26’s to #40’s are unchanged. Its three pre-audit tiles, from `app.js` at `1c67e0d`: “d=5 ⊙-Hybrid: 894.9 ns < 1 µs Wall (22.4× vs FP32!)” **W** (894.9 reproduces at 898–923 ns and is under 1 µs, but the 22.4× is the scalar loop of the larger 192×3 net against the 128×3 hybrid; against vectorized FP32 the hybrid is 1.5× the same shape and 3.7–3.9× the standalone net, and the card note had already cut it to 3.6×); “d=3 1.58b TL1: 192.7 ns & Matches Exact Spin-Glass ML” **N** (192–194 ns reproduces, and the net is 0.9–2.2% above the exact ML for the script’s seed (0.5–7.1% over 12 seeds), not on it; a 64 B table is exact ML in 0.2–0.7 ns and the vectorized FP32 net is faster, 0.88×); “10/10 Beat MWPM (d=3 & d=5) · 9.45 KB · 0 Weight Muls” **N** (d=3 is exact and true; at d=5 the hybrid is below the Y-blind independent MWPM at 120 of 120 points on 100,000 shots but by 1.0–1.1× (not 1.22×), the FP32 standalone net beats it everywhere and its threshold is below MWPM’s in 12 of 12 seeds; 9.45 KB leaves out 1,552 B of int32 biases and scales, and there is one scale multiply per neuron, 388 per cycle). **H/N/W = 0/2/1, score 1.0 of 3**, 9 errata entries. Claims in the card text, not in a tile, that did not survive as stated: “2,000/2,000 bit-exactness” (the C++ against a numpy integer copy of the same weights, on 2,000 syndromes the 1M-cycle loop repeats 500 times), “32.7× smaller” (a different, larger FP32 net; 15.2× for the same shape) and “12 B B₃⁺ frame” (a constant added to the footprint; a Klein four-group of signs).

## Added later: #42

#42 was audited afterwards (2026-12-02, E747–E756; `ERRATA.md`), with the same rules; the totals above and #26’s to #41’s are unchanged. Its three pre-audit tiles, from `app.js` at `1c67e0d`: “F₄ (1,152): L₂₄=0.00 · 16 B 2T 100.0% @ 10M Steps” **N** (the theorem is true and equals the brute-force 24-cell symmetry group, and the 100.0% is exact once the snap lands, but the snap lands in 12 of 12 seeds with no regulariser, so the Bimodal term is not the cause; “16 B” is a formula, 4 × 4 B, and the engine is 0.41–0.43× a vectorized FP32 loop); “Schrödinger Bridge → S₂₄ (4,784× S¹→S³¹ Sharp!)” **W** (cooling to a permutation is textbook and smooth, the plan’s argmax is already optimal at every ε, and the 4,784× is one random draw: median 27,000 over 200 draws, 10–90% range 4,900–260,000); “Zero-Float D₄ VQ: 4.81 ns/vec (2.00×, −8.06% MSE)” **H** (the Conway–Sloane quantiser is exactly nearest, 8.08% by theory, 5.2–6.1 ns on reruns; textbook, and plain ℤ⁴ rounding is 0.65 ns). **H/N/W = 1/1/1, score 1.5 of 3**, 10 errata entries. Claims in the card text, not in a tile, that did not survive as stated: “Anti-Quartimax discovers the 16-cell ↔ tesseract duality with 0.00e+00 error” (the maximiser is closed form and any ±1/2 matrix does it), “Trace Obstruction forbids 2T from B₄⁺” (true for the quaternion representation only; SL(2,3) embeds in B₄⁺) and “0.0% FP32 drift” (the unsnapped net).

## Added later: #43

#43 was audited afterwards (2026-12-03, E757–E765; `ERRATA.md`), with the same rules; the totals above and #26’s to #42’s are unchanged. Its three pre-audit tiles, from `app.js` at `1c67e0d`: “d=5,T=5 ⊙-Stream: 877.19 ns < 1 µs Wall (51.5× vs FP32!)” **W** (877 reproduces as 900–912 ns and is under 1 µs, but it is the block time over 5 rounds with the matching run once per block, the plain independent MWPM does 232–237 ns, and the 51.5× is the scalar loop of a larger FP32 net: 7.3–8.0× vectorized, 2.62× against Accelerate, and the card note had already cut it to 2.6×); “3D ℤ₂ RPGM Threshold: 3.10% → 3.61% · 12/12 Beat Blossom” **N** (the thresholds repeat in 12 of 12 seeds as 3.04–3.14% and 3.53–3.68% and the networks beat the matching at 12 of 12 levels in 12 of 12 seeds, but the matching is the Y-blind independent MWPM, the “threshold” is the crossing of two different decoders at two distances, and the Y-Wormhole matching without a network crosses higher, 3.86–4.06%); “d=3,T=3 Pure 1.58b Stream: 146.45 ns (0 MWPM) · 2K/2K Exact” **H** (146 reproduces as 155–180 ns with no matching and the engine is exact in all seven runs; the 2,000/2,000 is a parity test against a numpy integer copy of the same weights, which the claim is for). **H/N/W = 1/1/1, score 1.5 of 3**, 9 errata entries. Claims in the card text, not in a tile, that did not survive as stated: “the Bayes Y-Wormhole lifts 3D matching strictly above independent MWPM across the full sweep” (it has more errors than plain MWPM at 6–7 of 12 points at d = 3, and its identity is one line of Bayes, published as correlated matching), “100% exact Blossom (1,000/1,000)” (exact weights for a Y-blind baseline) and “+44.17 s Terhal backlog” (scalar loop; about 5.6 s against vectorized FP32).

## Added later: #44

#44 was audited afterwards (2026-12-03, E766–E774; `ERRATA.md`), with the same rules; the totals above and #26’s to #43’s are unchanged. Its three pre-audit tiles, from `app.js` at `1c67e0d`: “26,214× AIR Compression vs FP32 (640 vs 16.8M)” **W** (16,777,216/640 from assumed constants of 1,024 and 32 constraints per multiply-add and 5 per neuron, none measured; with public weights an INT8 layer is also one constraint per output, and the proof is a 16×16 cell, not a 128×128 layer); “2.142 ms 129-Bit PQ Prover · 541.1M NTT bfly/s” **N** (2.26–2.35 ms and 433–514M butterflies/s repeat and the roots, constant and 241,120 B are exact, but the prover is quotient plus FRI of the script's own vector and the “129-bit” is 43 × log₂ 8 over a 16-bit field, with a verifier that accepts 0 queries and a word of degree 2047 passing all 43 queries after about 2¹⁶ tries); “FRI ≡ Haar Wavelet: 255→0 vs 100/100 Forged Reject” **N** (the degree halving is true and is the same for any random polynomial; the forged proofs are rejected by the final-constant check only, all 43 queries pass). **H/N/W = 0/2/1, score 1.0 of 3**, 9 errata entries. Claims in the card text, not in a tile, that did not survive as stated: “129-bit post-quantum soundness / ZK-STARK” (E9, E766–E768), “~99.5% per-query catch rate” (never computed), “verification in ~150–300 µs” (1.7–4.4 ms), and “2.9× faster than Python” (Python FRI alone against C++ quotient plus FRI; about 13×).

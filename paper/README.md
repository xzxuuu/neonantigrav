# ⊙ The Circumpunct Preprint Octet (`paper/`)

> **Corrections (2026-11-29).** None of these drafts is ready for submission. See [../ERRATA.md](../ERRATA.md).

Eight LaTeX manuscript drafts synthesizing **NeonAntigrav Discoveries `#04–#50`** citing the original snapshot's **100-Lab Centennial Seal (`14b9b66e9c3d3bc6`)**. Titles, abstracts and many captions were corrected on 2026-12-03 to match the audits; figures whose drawn text predated the audits were redrawn from the saved JSON and audit rerun results (several still plot the original runs, including superseded scalar-loop baselines, and say so in their titles or captions). All eight compile with Tectonic 0.17.0 (2026-12-03) with no errors or undefined references; PDFs are not committed. A script per manuscript checks that selected numbers from `research/*_data.json` appear in `main.tex`; it does not test correctness.

## Master Preprint Index (`35` PDF+PNG Vector Figures)

| # | Directory | Title & Core Scope | Discoveries | Checks | Figures |
|---|---|---|---:|---:|---:|
| **1** | `ricci_schatten_grokking/` | *Entropy and Readout Interventions, a Non-Associative Moufang Loop, and an Octonion Stall in Neural Grokking* | `#04–#07` | `44/44` | `4` PDF+PNG |
| **2** | `cartan_so4_circumpunct/` | *Cartan–Dieudonné SO(k) State-Space Models: Group Word Problems, Small Language Models, Fused Triton Kernels, and One-Seed 50M-Parameter Runs* | `#16–#26`, `#28` | `135/135` | `7` PDF+PNG |
| **3** | `testtime_depth_circumpunct/` | *Weight-Tied Loops at Greater Depth and Longer Context* | `#22`, `#29` | `58/58` | `4` PDF+PNG |
| **4** | `hutter_neon_so16_circumpunct/` | *Small Cartan-SO(16) Models in a Single-Core C++17 NEON Lossless Coder: Measurements on Short Slices of enwik8* | `#27`, `#30–#33` | `103/103` | `4` PDF+PNG |
| **5** | `bitnet_odot_tl1_circumpunct/` | *Ternary Cartan-SO(16) Language Models in a Small Lossless Coder: TL1 NEON Kernels and Short-Slice Measurements* | `#34–#36` | `121/121` | `4` PDF+PNG |
| **6** | `crystallographic_bitnet_nc1/` | *Ternary Orthogonal Matrices in Small Models: Textbook Group Facts, a 19-Byte Barrington Cell, and Exact Execution When a Snap Succeeds* | `#37–#39` | `125/125` | `4` PDF+PNG |
| **7** | `quantum_crystallographic_qec/` | *Ternary Snapping of Clifford Gate Matrices and Small Surface-Code Decoders* | `#40–#41` | `116/116` | `4` PDF+PNG |
| **8** | `ternary_completeness_circumpunct/` | *Why 1.58 Bits?: Notes on Balanced Ternary Weights* (central claim withdrawn) | `#50` (Golden Jubilee `⊙`) | `115/115` | `4` PDF+PNG |

The check counts are the selected-number checks only. In rows 1–3 the verifier also recomputes the Centennial Seal, and that step **fails** on the current tree: the lab audit edited `proofs/*.py`, so the proofs root changed, while the expected value is that of the original snapshot (tag `sealed-original`, see [../ERRATA.md](../ERRATA.md)). The other five verifiers only check that the seal string appears.

## Re-Running the Full 8-Paper Verbatim Audit

```bash
# from the repository root
for f in paper/*/verify_paper_numbers.py; do echo "=== $f ==="; python3 "$f"; done
```

## Compiling

```bash
for d in paper/*/; do (cd "$d" && tectonic main.tex); done
```

## Regenerating All 35 Vector Figures

```bash
for f in paper/*/generate_figures.py; do python3 "$f" || exit 1; done
```

# ⊙ The Circumpunct Preprint Octet (`paper/`)

> **Corrections (2026-11-29).** None of these drafts is ready for submission. See [../ERRATA.md](../ERRATA.md).

Eight LaTeX manuscript drafts synthesizing **NeonAntigrav Discoveries `#04–#50`** under the immutable **100-Lab Centennial Seal (`14b9b66e9c3d3bc6`)**. Titles, abstracts and many captions were corrected on 2026-12-03 to match the audits; figures were not regenerated, so wording drawn inside them can predate the corrections, and LaTeX was not compiled. A script per manuscript checks that selected numbers from `research/*_data.json` appear in `main.tex`; it does not test correctness.

## Master Preprint Index (`820 / 820` Verbatim Checks PASS · `35` PDF+PNG Vector Figures)

| # | Directory | Title & Core Scope | Discoveries | Checks | Figures |
|---|---|---|---:|---:|---:|
| **1** | `ricci_schatten_grokking/` | *Entropy and Readout Interventions, a Non-Associative Moufang Loop, and an Octonion Stall in Neural Grokking* | `#04–#07` | `44/44` | `4` PDF+PNG |
| **2** | `cartan_so4_circumpunct/` | *Cartan–Dieudonné SO(k) State-Space Models: Group Word Problems, Small Language Models, Fused Triton Kernels, and One-Seed 50M-Parameter Runs* | `#16–#26`, `#28` | `135/135` | `7` PDF+PNG |
| **3** | `testtime_depth_circumpunct/` | *Weight-Tied Loops at Greater Depth and Longer Context* | `#22`, `#29` | `58/58` | `4` PDF+PNG |
| **4** | `hutter_neon_so16_circumpunct/` | *Small Cartan-SO(16) Models in a Single-Core C++17 NEON Lossless Coder: Measurements on Short Slices of enwik8* | `#30–#34` | `103/103` | `4` PDF+PNG |
| **5** | `bitnet_odot_tl1_circumpunct/` | *Ternary Cartan-SO(16) Language Models in a Small Lossless Coder: TL1 NEON Kernels and Short-Slice Measurements* | `#35–#36` | `122/122` | `4` PDF+PNG |
| **6** | `crystallographic_bitnet_nc1/` | *Ternary Orthogonal Matrices in Small Models: Textbook Group Facts, a 19-Byte Barrington Cell, and Exact Execution When a Snap Succeeds* | `#37–#39` | `126/126` | `4` PDF+PNG |
| **7** | `quantum_crystallographic_qec/` | *Ternary Snapping of Clifford Gate Matrices and Small Surface-Code Decoders* | `#40–#41` | `118/118` | `4` PDF+PNG |
| **8** | `ternary_completeness_circumpunct/` | *Why 1.58 Bits?: Notes on Balanced Ternary Weights* (central claim withdrawn) | `#50` (Golden Jubilee `⊙`) | `114/114` | `4` PDF+PNG |

## Re-Running the Full 8-Paper Verbatim Audit

```bash
cd /Users/m/Desktop/neonantigrav
for f in paper/*/verify_paper_numbers.py; do echo "=== $f ==="; python3 "$f" || exit 1; done
```

## Regenerating All 35 Vector Figures

```bash
for f in paper/*/generate_figures.py; do python3 "$f" || exit 1; done
```

# ⊙ The Circumpunct Preprint Octet (`paper/`)

> **Corrections (2026-11-29).** None of these drafts is ready for submission. See [../ERRATA.md](../ERRATA.md).

Eight LaTeX manuscript drafts synthesizing **NeonAntigrav Discoveries `#04–#50`** under the immutable **100-Lab Centennial Seal (`14b9b66e9c3d3bc6`)**. A script per manuscript checks that selected numbers from `research/*_data.json` appear in `main.tex`; it does not test correctness.

## Master Preprint Index (`820 / 820` Verbatim Checks PASS · `35` PDF+PNG Vector Figures)

| # | Directory | Title & Core Scope | Discoveries | Checks | Figures |
|---|---|---|---:|---:|---:|
| **1** | `ricci_schatten_grokking/` | *Ricci–Schatten Duality, Non-Associative Moufang Loops, and an Octonion Stall in Neural Grokking* | `#04–#07` | `44/44` | `4` PDF+PNG |
| **2** | `cartan_so4_circumpunct/` | *Cartan–Dieudonné $\mathrm{SO}(k)$ State-Space Models: Shattering the Illusion of State, Holographic Capacity, Fused Triton Kernels, and $16\times$ Zero-Shot Extrapolation* | `#16–#30` | `135/135` | `7` PDF+PNG |
| **3** | `testtime_depth_circumpunct/` | *Test-Time Depth Extrapolation, Looped $\mathrm{SO}(k)$ Transformers, and the Circumpunct Principle* | `#20–#26` | `58/58` | `4` PDF+PNG |
| **4** | `hutter_neon_so16_circumpunct/` | *Hutter-Prize Neural Compression with $\mathrm{SO}(16)$ State-Space Models and Bare-Metal ARM64 NEON Codecs* | `#30–#34` | `103/103` | `4` PDF+PNG |
| **5** | `bitnet_odot_tl1_circumpunct/` | *Zero-Multiplier Sub-1 MB Neural Compression: `BitNet-⊙` `TL1`, Dual-Timescale Fast-Weights, and 1.0 MB Blind SHA-256 Verification* | `#35–#36` | `122/122` | `4` PDF+PNG |
| **6** | `crystallographic_bitnet_nc1/` | *The Crystallographic Singularity: Lagrange–Burnside `1.58`-Bit Dimension Theorems, `19`-Byte Universal Barrington Computing, and Dual-Phase Zero-Float LMs to `10,000,000` Steps* | `#37–#39` | `126/126` | `4` PDF+PNG |
| **7** | `quantum_crystallographic_qec/` | *The Quantum Crystallographic Singularity & Cryogenic `1.58`-Bit Surface-Code Decoding: From Quartimax–Magic Duality to Sub-Microsecond Zero-Float QEC* | `#40–#41` | `118/118` | `4` PDF+PNG |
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

# ⊙ NeonAntigrav · The Grand Circumpunct Observatory

> **Corrections (2026-11-29).** An independent review withdrew or corrected several headline claims, and the speedups over FP32 quoted below and in the roadmap are overstated (re-measured figures: ERRATA.md, E8). Read [ERRATA.md](ERRATA.md) before citing anything here.

A standalone, offline-ready scientific observatory and computational research archive uniting:
- **100 live interactive mathematical & physics simulations** (`labs/`, `71,415` HTML/JS LOC) and **102 Python demonstration & synthesis scripts** (`proofs/`, `22,956` Python LOC) across **8 constellations**, **494 cross-domain bridges** (`558` total edges, `Fiedler λ₂ = 0.28488` [`+90.5%`], `Diameter = 4`, `Mean Path = 2.2752 hops`, immutable **Centennial SHA-256 Seal `14b9b66e9c3d3bc6`**).
- **50 research studies (`research/`, `176` files — Golden Jubilee ⊙):** `50` interactive HTML explorers, `52` verification/experiment Python scripts, `52` ground-truth JSON telemetry files, **`21` bare-metal zero-float / SIMD C++17 engines**, and `1` shared C++17 header (spanning **77/100** cited Observatory labs across **318** cross-domain synthesis links and all 8 Constellations).
- **8 LaTeX manuscript drafts (`paper/`, The Circumpunct `⊙` Octet), not ready for submission:** **`35` vector PDF + high-DPI PNG figures**, and **`820` substring checks** that confirm selected numbers from `research/*.json` appear in the text. They do not test whether any claim is correct.

See [ROADMAP.md](ROADMAP.md) for the complete history of Phases I–IV (Labs `#01–#100`, Discoveries `#01–#50`, Preprints `#1–#8`) and [paper/README.md](paper/README.md) for the master preprint index.

---

## Quick Start

```bash
cd /Users/m/Desktop/neonantigrav
python3 serve.py
```

Open **http://127.0.0.1:8765/** (pass `--open` to launch automatically, or `--port 9000` to pick another port). Zero npm installs, zero build step, and 100% offline-capable (Tailwind runtime is bundled locally in `shared/tailwindcss.min.js`).

---

## Consistency Checks

These commands check file presence, hashes, text consistency and C++ syntax. They do **not** run the experiments, execute the other proof scripts, or establish that any claim is true (see [ERRATA.md](ERRATA.md)). `python3 errata/checks.py` reproduces the corrections.

```bash
# 1. Check that lab and proof files exist and print the seal (hashes proofs/*.py and part of labs.json; not lab contents)
python3 proofs/centennial_circumloop_lab.py

# 2. Run all 8 manuscript substring, BibTeX, LaTeX ref, and figure-presence checks
for f in paper/*/verify_paper_numbers.py; do python3 "$f" || exit 1; done

# 3. Syntax-check all 21 bare-metal C++17 engines
for cpp in research/*.cpp; do clang++ -fsyntax-only -std=c++17 -mcpu=native "$cpp" || exit 1; done
```

---

## Observatory Features

- **100-Lab Orbital & Spectral Constellation Map (`M`)** — All 100 labs orbiting the central circumpunct `⊙` across 8 color-coded sectors (`Number Theory`, `Quantum`, `Topology`, `Relativity`, `Chaos`, `Randomness`, `Optima`, `AI & Mind`), with smooth toggle to the Normalized-Laplacian Fiedler Eigenmap `(\psi_2, \psi_3)`.
- **5 Hidden Cross-Domain Spines** — Filter the entire observatory along emergent spines: **GUE Spectral**, **Golden Ratio `φ`**, **Heegner `−163`**, **Free Energy & Attention**, and **Topology `∮`**.
- **Live Simulation Stage (`S`)** — Full interactive cockpit with Dark/Light theme synchronization across every embedded simulation, bridge-jump navigation, and standalone pop-out tabs.
- **Meta-Synthesis & Dual-Lab Collider (`Y`)** — Normalized-Laplacian spectral embedding, interdisciplinary hub rankings, hidden bridge discovery, and side-by-side Dual-Lab Synthesis Collider.
- **◈ Research Discoveries & Meta-Atlas (`E`)** — Interactive **50-Discovery × 100-Lab Research Meta-Atlas (Golden Jubilee ⊙)** linking all 50 Original Computational Research Discoveries (`research/`, filterable by `AI & LLMs`, `Crypto & MDL`, `Quantum & Gravity`, and `Primes, Sync & Chaos`) with an embedded Explorer reader, Python script drawer, and 5 curated 6-lab guided expeditions.
- **Verified Python Proof Drawer (`P`)** — Syntax-highlighted source viewer for every lab's verification script (`proofs/*.py`) and discovery script (`research/*.py`).
- **"Let the token decide `⊙`" (`R`)** — Jumps into a fresh lab across the observatory.

---

## The 8-Paper Circumpunct (`⊙`) Preprint Octet

| # | Preprint Package | Discoveries | Checks | Figures |
|---|---|---|---:|---:|
| 1 | [paper/ricci_schatten_grokking/](paper/ricci_schatten_grokking/main.tex) — *Entropy and Readout Interventions, a Moufang Loop and an Octonion Stall in Grokking* | `#04–#07` | `44/44` | `4` |
| 2 | [paper/cartan_so4_circumpunct/](paper/cartan_so4_circumpunct/main.tex) — *Cartan–Dieudonné $\mathrm{SO}(k)$ SSMs, Fused Triton Kernels & $16\times$ Extrapolation* | `#16–#30` | `135/135` | `7` |
| 3 | [paper/testtime_depth_circumpunct/](paper/testtime_depth_circumpunct/main.tex) — *Test-Time Depth Extrapolation, Looped $\mathrm{SO}(k)$ & Circumpunct Principle* | `#20–#26` | `58/58` | `4` |
| 4 | [paper/hutter_neon_so16_circumpunct/](paper/hutter_neon_so16_circumpunct/main.tex) — *Hutter-Prize Neural Compression with $\mathrm{SO}(16)$ & ARM64 NEON Codecs* | `#30–#34` | `103/103` | `4` |
| 5 | [paper/bitnet_odot_tl1_circumpunct/](paper/bitnet_odot_tl1_circumpunct/main.tex) — *Sub-1 MB `BitNet-⊙` `TL1` Compression & 1.0 MB Blind SHA* (“zero-multiplier” is withdrawn, see [ERRATA.md](ERRATA.md)) | `#35–#36` | `122/122` | `4` |
| 6 | [paper/crystallographic_bitnet_nc1/](paper/crystallographic_bitnet_nc1/main.tex) — *The Crystallographic Singularity: Lagrange–Burnside `1.58b` $\mathsf{NC}^1$ & Crystal LMs* | `#37–#39` | `126/126` | `4` |
| 7 | [paper/quantum_crystallographic_qec/](paper/quantum_crystallographic_qec/main.tex) — *Quantum Magic as a Definition, Ternary Clifford Matrices & Sub-Microsecond Cryogenic QEC* (the `114×` speed and the “duality” are withdrawn, see [ERRATA.md](ERRATA.md)) | `#40–#41` | `118/118` | `4` |
| 8 | [paper/ternary_completeness_circumpunct/](paper/ternary_completeness_circumpunct/main.tex) — *Why 1.58 Bits?* (central claim withdrawn, see [ERRATA.md](ERRATA.md)) | `#50` (`⊙`) | `114/114` | `4` |

---

## Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `M` | Constellation & Spectral Map |
| `S` | Live Simulation Stage |
| `G` | 100-Lab Index Grid |
| `Y` | Meta-Synthesis & Dual-Lab Collider |
| `E` | ◈ 50 Research Discoveries & Guided Expeditions |
| `←` / `→` | Step previous / next lab |
| `R` | Let the token decide `⊙` (Random lab) |
| `P` | Toggle Python proof drawer |
| `/` | Focus search bar |
| `T` | Switch Dark / Light theme |
| `Esc` | Close drawer or modal |

---

## Directory Layout

```text
neonantigrav/
├── index.html                  # Observatory single-page application (100 Labs + 50 Studies)
├── styles.css                  # Dark/Light observatory design system
├── app.js                      # Constellation graph, 50-Discovery Meta-Atlas, stage cockpit
├── serve.py                    # Zero-dependency local HTTP server with dynamic inventory
├── README.md                   # Repository overview & accountability verification commands
├── ROADMAP.md                  # Master roadmap (Phases I–IV complete + Phase V frontiers)
├── data/
│   ├── labs.json               # Immutable 100-lab manifest & 494 cross-domain bridges
│   ├── synthesis.json          # Spectral eigenmap, centrality & hidden bridge telemetry
│   └── centennial_atlas.json   # Self-referential Lab #100 spectral atlas & SHA-256 seal
├── shared/                     # Offline Tailwind bundle + iframe theme bridge
├── labs/                       # 100 self-contained interactive HTML simulations (immutable)
├── proofs/                     # 102 Python scripts + numerical data JSONs (immutable)
├── research/                   # 50 interactive explorers, 52 Python scripts, 52 JSONs, 21 C++17 engines + 1 header
└── paper/                      # 8 LaTeX manuscript drafts, 35 PDF+PNG figures, 8 substring checkers
```

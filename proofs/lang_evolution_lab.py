#!/usr/bin/env python3
"""
Lab #66 — Indo-European word forms, the Great Vowel Shift, and Shakespeare word counts
======================================================================================
Three separate things:
1. Neighbor joining on normalised spelling distances of 20 basic words (not all cognate) in nine
   languages. The tree is unrooted. Bootstrap over the words says how stable the groups are.
2. Typed (F1, F2) positions for seven long vowels: the distances follow from the typed values.
3. Word counts on chosen passages: Zipf and Heaps fits, with a shuffled-order control.
The page's own data and code are run in node and compared.
"""

import collections
import json
import math
import re
import shutil
import subprocess
from pathlib import Path
import numpy as np

PAGE = Path(__file__).resolve().parent.parent / "labs" / "lang_evolution_viz.html"


# =============================================================================
# 1. SWADESH 20-COGNATE MATRIX, GRIMM'S LAW & EXACT NEIGHBOR-JOINING PHYLOGENY
# =============================================================================
LANGS = ["Sanskrit", "Greek", "Latin", "Italian", "Spanish", "Portuguese", "French", "German", "English"]

# 20 classic Indo-European cognates (transliterated phonetically/orthographically)
SWADESH = {
    "father":  ["pitar", "pater", "pater", "padre", "padre", "pai", "pere", "vater", "father"],
    "mother":  ["matar", "meter", "mater", "madre", "madre", "mae", "mere", "mutter", "mother"],
    "brother": ["bhratar", "phrater", "frater", "fratello", "hermano", "irmao", "frere", "bruder", "brother"],
    "three":   ["tri", "treis", "tres", "tre", "tres", "tres", "trois", "drei", "three"],
    "two":     ["dva", "duo", "duo", "due", "dos", "dois", "deux", "zwei", "two"],
    "night":   ["nakt", "nykt", "noctem", "notte", "noche", "noite", "nuit", "nacht", "night"],
    "foot":    ["pad", "podos", "pedis", "piede", "pie", "pe", "pied", "fuss", "foot"],
    "name":    ["naman", "onoma", "nomen", "nome", "nombre", "nome", "nom", "name", "name"],
    "star":    ["tar", "aster", "stella", "stella", "estrella", "estrela", "etoile", "stern", "star"],
    "water":   ["ap", "hydor", "aqua", "acqua", "agua", "agua", "eau", "wasser", "water"],
    "heart":   ["hrd", "kardia", "cordis", "cuore", "corazon", "coracao", "coeur", "herz", "heart"],
    "tooth":   ["danta", "odont", "dentis", "dente", "diente", "dente", "dent", "zahn", "tooth"],
    "fish":    ["matsya", "ichthys", "piscis", "pesce", "pez", "peixe", "poisson", "fisch", "fish"],
    "horn":    ["srnga", "keras", "cornu", "corno", "cuerno", "corno", "corne", "horn", "horn"],
    "hundred": ["satam", "hekaton", "centum", "cento", "ciento", "cento", "cent", "hundert", "hundred"],
    "knee":    ["janu", "gonu", "genu", "ginocchio", "rodilla", "joelho", "genou", "knie", "knee"],
    "new":     ["nava", "neos", "novus", "nuovo", "nuevo", "novo", "nouveau", "neu", "new"],
    "wind":    ["vata", "anemos", "ventus", "vento", "viento", "vento", "vent", "wind", "wind"],
    "sun":     ["surya", "helios", "sol", "sole", "sol", "sol", "soleil", "sonne", "sun"],
    "know":    ["jna", "gignosko", "gnoscere", "conoscere", "conocer", "conhecer", "connaitre", "kennen", "know"],
}


def levenshtein(a, b):
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def norm_edit_dist(a, b):
    return levenshtein(a, b) / max(len(a), len(b), 1)


def neighbor_joining(dist_mat, names):
    """Exact Saitou-Nei Neighbor-Joining algorithm returning Newick-style clade merges."""
    D = dist_mat.astype(float).copy()
    labels = list(names)
    merges = []

    while len(labels) > 2:
        n = len(labels)
        r = D.sum(axis=1)
        Q = np.full((n, n), np.inf)
        for i in range(n):
            for j in range(i + 1, n):
                Q[i, j] = (n - 2) * D[i, j] - r[i] - r[j]
        i, j = divmod(int(np.argmin(Q)), n)
        if i > j:
            i, j = j, i

        dij = D[i, j]
        li = 0.5 * dij + (r[i] - r[j]) / (2.0 * (n - 2))
        lj = dij - li
        new_lbl = f"({labels[i]}:{max(0.0, li):.3f},{labels[j]}:{max(0.0, lj):.3f})"
        merges.append((labels[i], labels[j], max(0.0, li), max(0.0, lj)))

        # Compute distances from new node u to remaining k
        rem = [k for k in range(n) if k != i and k != j]
        new_D = np.zeros((n - 1, n - 1), dtype=float)
        for a_idx, a in enumerate(rem):
            for b_idx, b in enumerate(rem):
                new_D[a_idx, b_idx] = D[a, b]
        for a_idx, a in enumerate(rem):
            du = 0.5 * (D[i, a] + D[j, a] - dij)
            new_D[a_idx, n - 2] = new_D[n - 2, a_idx] = max(0.0, du)

        labels = [labels[k] for k in rem] + [new_lbl]
        D = new_D

    merges.append((labels[0], labels[1], D[0, 1] / 2.0, D[0, 1] / 2.0))
    newick = f"({labels[0]},{labels[1]});"
    return merges, newick


def verify_phylogeny_and_grimm():
    print("=" * 78)
    print("[1] NEIGHBOR JOINING ON THE SPELLINGS OF 20 BASIC WORDS")
    print("=" * 78)
    n = len(LANGS)
    D = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            dists = [norm_edit_dist(row[i], row[j]) for row in SWADESH.values()]
            D[i, j] = D[j, i] = float(np.mean(dists))

    merges, newick = neighbor_joining(D, LANGS)
    print("  Mean normalised edit distances (selected pairs):")
    idx = {l: i for i, l in enumerate(LANGS)}
    pairs_show = [
        ("Spanish", "Portuguese"), ("Italian", "Spanish"), ("Latin", "Italian"),
        ("Latin", "French"), ("German", "English"), ("Latin", "English"), ("Sanskrit", "English"),
    ]
    for a, b in pairs_show:
        print(f"    d({a:10s}, {b:10s}) = {D[idx[a], idx[b]]:.3f}")

    print("\n  Neighbor-joining merge order (unrooted tree):")
    for step, (a, b, la, lb) in enumerate(merges, 1):
        print(f"    Step {step}: {a}  <--({la:.3f}, {lb:.3f})-->  {b}")

    # Verify Romance internal tightness & Germanic sister pair!
    assert D[idx["Spanish"], idx["Portuguese"]] < D[idx["Spanish"], idx["English"]]
    assert D[idx["German"], idx["English"]] < D[idx["Latin"], idx["English"]]
    # Verify NJ joins (German, English) cleanly as a sister pair and (Spanish, Portuguese) or Romance cleanly!
    sister_sets = [frozenset([a, b]) for a, b, _, _ in merges if "(" not in a and "(" not in b]
    assert frozenset(["German", "English"]) in sister_sets, f"Expected (German, English) sister clade, got {sister_sets}"
    assert frozenset(["Spanish", "Portuguese"]) in sister_sets, f"Expected (Spanish, Portuguese) sister clade, got {sister_sets}"

    # Latin -> French in four chosen words, sounds counted by hand:
    # aqua/akwa/ (a, kw, a, with kw as two = 4) -> o (1); noctem (6) -> nɥi (3); pedis (5) -> pje (3); piscis (6) -> pwasɔ̃ (5)
    lat_fr_comp = 100.0 * (1.0 - (1 + 3 + 3 + 5) / (4 + 6 + 5 + 6))
    print(f"\n  Groups found from spelling alone: German + English, Spanish + Portuguese")
    print(f"  Four chosen words, Latin -> French, hand sound counts: {lat_fr_comp:.1f}% fewer sounds")
    return {"D": D, "newick": newick}


# =============================================================================
# 2. THE GREAT VOWEL SHIFT (1400 -> 1700) IN (F1, F2) FORMANT SPACE
# =============================================================================
def verify_great_vowel_shift():
    print("\n" + "=" * 78)
    print("[2] GREAT VOWEL SHIFT: DISTANCES BETWEEN TYPED (F1, F2) POSITIONS")
    print("=" * 78)
    # Standard acoustic formant coordinates (F1 Hz, F2 Hz) for the 7 ME long vowels
    # Tuple: (word, ME_1400_ipa, (F1_1400, F2_1400), OP_1600_ipa, (F1_1600, F2_1600), ModE_1700_ipa, (F1_1700, F2_1700))
    vowels = [
        ("bite",  "iː", (280, 2250), "əɪ", (500, 1750), "aɪ", (700, 1300)),
        ("meet",  "eː", (390, 2100), "iː", (295, 2220), "iː", (280, 2250)),
        ("meat",  "ɛː", (540, 1900), "eː", (400, 2080), "iː", (280, 2250)),
        ("mate",  "aː", (750, 1480), "ɛː", (550, 1880), "eɪ", (420, 2040)),
        ("house", "uː", (310,  860), "əʊ", (520, 1180), "aʊ", (720, 1250)),
        ("boot",  "oː", (430,  900), "uː", (320,  870), "uː", (310,  860)),
        ("boat",  "ɔː", (580,  960), "oː", (440,  905), "oʊ", (460,  930)),
    ]
    shifts = []
    print(f"  {'Word':7s} | {'1400 (Chaucer)':16s} | {'1600 (Shakespeare)':18s} | {'1700+ (Modern)':16s} | Total Shift (Hz)")
    print("  " + "-" * 84)
    for word, i1, c1, i2, c2, i3, c3 in vowels:
        d12 = math.hypot(c2[0] - c1[0], c2[1] - c1[1])
        d23 = math.hypot(c3[0] - c2[0], c3[1] - c2[1])
        tot = d12 + d23
        shifts.append(tot)
        print(
            f"  {word:7s} | {i1:3s} ({c1[0]:3d},{c1[1]:4d}) | "
            f"{i2:3s} ({c2[0]:3d},{c2[1]:4d})   | "
            f"{i3:3s} ({c3[0]:3d},{c3[1]:4d}) | {tot:6.1f} Hz"
        )
    mean_shift = float(np.mean(shifts))
    # Verify meat & meet were STILL DISTINCT in Shakespeare's 1600 OP (enabling tea/obey & reason/raisin pun!)
    # and merged ONLY after 1600!
    meat_1600 = vowels[2][4]
    meet_1600 = vowels[1][4]
    meat_1700 = vowels[2][6]
    meet_1700 = vowels[1][6]
    dist_1600 = math.hypot(meat_1600[0] - meet_1600[0], meat_1600[1] - meet_1600[1])
    dist_1700 = math.hypot(meat_1700[0] - meet_1700[0], meat_1700[1] - meet_1700[1])
    print(f"\n  Mean cumulative (F1, F2) acoustic displacement across 7 long vowels = {mean_shift:.1f} Hz")
    print(f"  Meat/Meet distance: 1600 Shakespeare OP = {dist_1600:.1f} Hz (distinct) -> Modern = {dist_1700:.1f} Hz (merged; follows from the typed values)")
    assert mean_shift > 300.0 and dist_1600 > 150.0 and dist_1700 == 0.0
    return {"mean_shift": mean_shift, "dist_1600": dist_1600}


# =============================================================================
# 3. SHAKESPEARE CORPUS PHYSICS: ZIPF, HEAPS' LAW & GERMANIC/LATINATE STRATA
# =============================================================================
def verify_shakespeare_corpus():
    print("\n" + "=" * 78)
    print("[3] WORD COUNTS ON CHOSEN SHAKESPEARE PASSAGES")
    print("=" * 78)

    html = PAGE.read_text()
    block = html[html.index("const SHAK_TEXT = ("):html.index(").split(/\\s+/);")]
    corpus = "".join(re.findall(r'"([^"]*)"', block))

    words = re.findall(r"[a-z]+", corpus)
    N = len(words)
    counts = collections.Counter(words)
    freqs = np.array(sorted(counts.values(), reverse=True), dtype=float)
    ranks = np.arange(1, len(freqs) + 1, dtype=float)

    # Zipf OLS fit on non-hapax domain (f >= 2, above discrete quantization floor f = 1)
    mask = freqs >= 2
    lx, ly = np.log(ranks[mask]), np.log(freqs[mask])
    slope, intercept = np.polyfit(lx, ly, 1)
    zipf_alpha = -float(slope)
    pred_ly = slope * lx + intercept
    zipf_r2 = 1.0 - float(np.sum((ly - pred_ly) ** 2) / np.sum((ly - np.mean(ly)) ** 2))

    # Heaps' Law OLS fit: log(V(t)) = log(K) + beta * log(t)
    seen = set()
    ts, vs = [], []
    for i, w in enumerate(words, 1):
        seen.add(w)
        if i >= 20 and i % 5 == 0:
            ts.append(i)
            vs.append(len(seen))
    ht, hv = np.log(np.array(ts, dtype=float)), np.log(np.array(vs, dtype=float))
    heaps_beta, heaps_logK = np.polyfit(ht, hv, 1)
    pred_hv = heaps_beta * ht + heaps_logK
    heaps_r2 = 1.0 - float(np.sum((hv - pred_hv) ** 2) / np.sum((hv - np.mean(hv)) ** 2))

    # English Dual-Strata Analysis: Authentic Germanic vs Latinate/French Doublets
    dblock = html[html.index("const DOUBLETS = ["):html.index("function renderDoublets")]
    doublets = re.findall(r"\['(\w+)', '(\w+)'\]", dblock)
    assert len(doublets) == 8
    g_lens = [len(g) for g, _ in doublets]
    l_lens = [len(l) for _, l in doublets]
    ratio_len = float(np.mean(l_lens) / np.mean(g_lens))

    # Control: the same words in random order
    shuffled = list(words)
    np.random.default_rng(66).shuffle(shuffled)
    seen, sv = set(), []
    for i, w in enumerate(shuffled, 1):
        seen.add(w)
        if i >= 20 and i % 5 == 0:
            sv.append(len(seen))
    lv = np.log(np.array(sv, dtype=float))
    fit = np.polyval(np.polyfit(ht, lv, 1), ht)
    shuffle_r2 = 1.0 - float(np.sum((lv - fit) ** 2) / np.sum((lv - np.mean(lv)) ** 2))
    la_x, la_y = np.log(ranks), np.log(freqs)
    all_fit = np.polyval(np.polyfit(la_x, la_y, 1), la_x)
    zipf_all_r2 = 1.0 - float(np.sum((la_y - all_fit) ** 2) / np.sum((la_y - la_y.mean()) ** 2))
    top = counts.most_common(2)

    print(f"  Chosen passages: N = {N} running words, V = {len(counts)} different words; most frequent {top}")
    print(f"  Zipf f(r) ~ r^(-{zipf_alpha:.3f}), R^2 = {zipf_r2:.4f} (words seen >= 2); R^2 = {zipf_all_r2:.3f} with all words")
    print(f"  Heaps V(N) = {math.exp(heaps_logK):.2f} N^{heaps_beta:.3f}, R^2 = {heaps_r2:.5f}; shuffled words R^2 = {shuffle_r2:.5f}")
    print(f"  {len(doublets)} chosen pairs: {np.mean(g_lens):.2f} vs {np.mean(l_lens):.2f} letters ({ratio_len:.2f}x)")
    assert zipf_r2 > 0.90 and zipf_all_r2 < zipf_r2 and heaps_r2 > 0.99 and shuffle_r2 > 0.99
    assert top[0][0] == "and"
    return {"N": N, "V": len(counts), "zipf_r2": zipf_r2, "zipf_all_r2": zipf_all_r2, "heaps_beta": heaps_beta,
            "heaps_r2": heaps_r2, "shuffle_r2": shuffle_r2, "ratio_len": ratio_len, "top": top}


PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : p === 'createImageData' ? (w, h) => ({ data: new Uint8ClampedArray(4 * w * h) })
  : () => ({ addColorStop() {} }), set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, dataset: {}, textContent: '', innerHTML: '', value: '', width: 600, height: 400,
  classList: { toggle() {}, add() {}, remove() {} }, getContext: () => ctx, getBoundingClientRect: () => ({ left: 0, top: 0, width: 600, height: 400 }),
  addEventListener() {}, appendChild() {}, setPointerCapture() {} });
for (const m of html.matchAll(/<input[^>]*>/g)) { const i = m[0].match(/id="([^"]+)"/), v = m[0].match(/value="([^"]*)"/); if (i && v) el(i[1]).value = v[1]; }
let seed = 4242;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root') } };
const end = src.lastIndexOf('})();');
const names = ['LANGS', 'DIST_MAT', 'ALL_ROWS', 'GVS_DRIFT', 'heapsFit', 'zipfFit', 'zipfAll', 'shuffleFit', 'zipfTop', 'SHAK_TEXT', 'seenSet', 'drawGVS', 'renderDoublets'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
el('slGvsYear').value = '1400'; x.drawGVS();
const out = { rows: x.ALL_ROWS, dist: x.DIST_MAT.map(r => Array.from(r)), drift: x.GVS_DRIFT,
  beta: x.heapsFit.slope, r2: x.heapsFit.r2, zipf: x.zipfFit.r2, zipfAll: x.zipfAll.r2, shuffle: x.shuffleFit.r2,
  top: x.zipfTop, N: x.SHAK_TEXT.length, V: x.seenSet.size, at1400: el('valMeatStatus').textContent };
x.renderDoublets(); out.ratio = el('valDoubletRatio').textContent;
console.log(JSON.stringify(out));
"""


def run_page(name):
    node = shutil.which("node")
    path = Path(__file__).resolve().parent.parent / "labs" / name
    if not node:
        print("node not found: page code not run")
        return path.read_text(), None
    done = subprocess.run([node, "-e", PAGE_DRIVER, str(path)], capture_output=True, text=True, check=True)
    return path.read_text(), json.loads(done.stdout)


def splits(rows):
    """Groups (and their complements) made by neighbor joining on these rows."""
    n = len(LANGS)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = float(np.mean([norm_edit_dist(r[i], r[j]) for r in rows]))
    merges, _ = neighbor_joining(D, LANGS)
    found = set()
    for a, b, _, _ in merges:
        group = frozenset(re.findall(r"[A-Z][a-z]+", a + b))
        found.add(group)
        found.add(frozenset(LANGS) - group)
    return D, found


def verify_page(tree, vowels, text):
    print("\n" + "=" * 78)
    print("[4] THE PAGE'S OWN DATA AND CODE")
    print("=" * 78)
    html, page = run_page("lang_evolution_viz.html")
    for gone in ["to produce native English foot", "Menzerath", "460.0 Hz", "R² = 0.9975", "PIE ⊙", "f=35"]:
        assert gone not in html, gone
    assert 'id="labAbout"' in html
    if page is None:
        return
    D, found = splits(page["rows"])
    assert np.max(np.abs(D - np.array(page["dist"]))) < 1e-9
    pair, romance = frozenset(["German", "English"]), frozenset(["Italian", "Spanish", "Portuguese", "French"])
    assert pair in found and splits(list(SWADESH.values()))[1] >= {pair}
    rng = np.random.default_rng(1)
    n_pair = n_rom = 0
    for _ in range(500):
        sample = [page["rows"][i] for i in rng.integers(0, 20, 20)]
        f = splits(sample)[1]
        n_pair += pair in f
        n_rom += romance in f
    print(f"  Bootstrap over the page's 20 words: German+English {n_pair}/500, four modern Romance {n_rom}/500")
    assert n_pair >= 495 and 270 < n_rom < 400
    assert abs(page["drift"] - vowels["mean_shift"]) < 1e-9 and page["at1400"] == "still distinct"
    assert page["N"] == text["N"] and page["V"] == text["V"] and page["top"][0] == list(text["top"][0])
    assert abs(page["zipf"] - text["zipf_r2"]) < 0.01 and abs(page["zipfAll"] - text["zipf_all_r2"]) < 0.01
    assert abs(page["r2"] - text["heaps_r2"]) < 0.002 and page["shuffle"] > 0.99
    assert page["ratio"] == f"{text['ratio_len']:.2f}×"
    print(f"  page agrees: drift {page['drift']:.1f} Hz, Heaps R^2 {page['r2']:.4f} (shuffled {page['shuffle']:.4f}), "
          f"pair ratio {page['ratio']}")


def main():
    tree = verify_phylogeny_and_grimm()
    vowels = verify_great_vowel_shift()
    text = verify_shakespeare_corpus()
    verify_page(tree, vowels, text)
    print("\n" + "=" * 78)
    print("ALL LAB #66 PIE PHYLOGENY, GREAT VOWEL SHIFT & SHAKESPEARE CHECKS PASSED")
    print("=" * 78)


if __name__ == "__main__":
    main()

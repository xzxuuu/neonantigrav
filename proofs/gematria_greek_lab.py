#!/usr/bin/env python3
"""
Lab #65 — Gematria, Greek isopsephy, and how often sums coincide
================================================================
1. Letter-value sums for Hebrew and Greek, classical equalities, Atbash (exact on the 22 base letters;
   final forms do not come back), Archimedes' 10^63.
2. Random L-letter strings with typed letter frequencies (not real words): exact distribution of the
   sum, exact chance that M strings contain two with the same sum, checked by Monte Carlo.
3. Separate: 231 letter pairs (K_22), the Sefer Yetzirah grouping, and a count of root x pattern slots.
The page's own code is run in node and compared.
"""

import collections
import json
import math
import shutil
import subprocess
from pathlib import Path
import numpy as np


# =============================================================================
# 1. HEBREW GEMATRIA & MILESIAN GREEK ISOPSEPHY ENCODERS
# =============================================================================
HEB_LETTERS = "אבגדהוזחטיכלמנסעפצקרשת"
HEB_STD = {
    "א": 1, "ב": 2, "ג": 3, "ד": 4, "ה": 5, "ו": 6, "ז": 7, "ח": 8, "ט": 9,
    "י": 10, "כ": 20, "ל": 30, "מ": 40, "נ": 50, "ס": 60, "ע": 70, "פ": 80, "צ": 90,
    "ק": 100, "ר": 200, "ש": 300, "ת": 400,
    "ך": 20, "ם": 40, "ן": 50, "ף": 80, "ץ": 90,
}
HEB_GADOL = {**HEB_STD, "ך": 500, "ם": 600, "ן": 700, "ף": 800, "ץ": 900}
HEB_SOFIT_TO_BASE = {"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"}

GREEK_ISO = {
    "Α": 1, "Β": 2, "Γ": 3, "Δ": 4, "Ε": 5, "Ϛ": 6, "Ζ": 7, "Η": 8, "Θ": 9,
    "Ι": 10, "Κ": 20, "Λ": 30, "Μ": 40, "Ν": 50, "Ξ": 60, "Ο": 70, "Π": 80, "Ϟ": 90,
    "Ρ": 100, "Σ": 200, "Τ": 300, "Υ": 400, "Φ": 500, "Χ": 600, "Ψ": 700, "Ω": 800, "Ϡ": 900,
    "ς": 200,
}


def gematria(word, mode="std"):
    table = HEB_GADOL if mode == "gadol" else HEB_STD
    if mode == "katan":
        return sum(((table[ch] - 1) % 9 + 1) for ch in word if ch in table)
    return sum(table[ch] for ch in word if ch in table)


def atbash(word):
    rev = {HEB_LETTERS[i]: HEB_LETTERS[21 - i] for i in range(22)}
    out = []
    for ch in word:
        b = HEB_SOFIT_TO_BASE.get(ch, ch)
        out.append(rev.get(b, ch))
    return "".join(out)


def isopsephy(word):
    # Normalize lowercase/final sigma to uppercase Greek
    s = word.replace("ς", "Σ").upper()
    return sum(GREEK_ISO[ch] for ch in s if ch in GREEK_ISO)


def verify_gematria_and_greek_math():
    print("=" * 78)
    print("[1] EXACT 27-SYMBOL DECIMAL-DECADE HOMOMORPHISM: GEMATRIA & GREEK MATH")
    print("=" * 78)

    # Verify exact Hebrew identities
    checks_heb = [
        ("אהבה (Love)", "אהבה", 13),
        ("אחד (One)", "אחד", 13),
        ("יהוה (Tetragrammaton)", "יהוה", 26),
        ("יוי (Aleph strokes י+ו+י)", "יוי", 26),
        ("אלהים (Elohim)", "אלהים", 86),
        ("הטבע (HaTeva / Nature)", "הטבע", 86),
        ("נחש (Serpent)", "נחש", 358),
        ("משיח (Messiah)", "משיח", 358),
        ("שלום (Shalom / Peace)", "שלום", 376),
        ("אמת (Emet / Truth)", "אמת", 441),
    ]
    for label, w, expected in checks_heb:
        val = gematria(w)
        assert val == expected, f"Mismatch for {label}: {val} != {expected}"
        print(f"  Hebrew  {label:28s} = {val:4d}  |  Gadol={gematria(w,'gadol'):4d}  |  Katan={gematria(w,'katan'):2d}  |  Atbash={atbash(w)}")

    # Verify exact additive homomorphism & Atbash involution
    assert gematria("אהבה" + "אחד") == gematria("אהבה") + gematria("אחד") == gematria("יהוה")
    for _, w, _ in checks_heb:
        w_base = "".join(HEB_SOFIT_TO_BASE.get(c, c) for c in w)
        assert atbash(atbash(w_base)) == w_base, f"Atbash involution failed for {w}"
    # Classic biblical Atbash cipher: בבל (Babel) <-> ששך (Sheshakh, Jeremiah 25:26)!
    assert atbash("בבל") == "ששכ" and atbash("ששך") == "בבל"
    print("  Atbash applied twice returns the word on the 22 base letters (final forms come back as ordinary ones)")

    # Verify Greek Milesian Isopsephy identities
    checks_grk = [
        ("ΑΛΗΘΕΙΑ (Truth = 2^6!)", "ΑΛΗΘΕΙΑ", 64),
        ("ΛΟΓΟΣ (Logos / Ratio)", "ΛΟΓΟΣ", 373),
        ("ΚΟΣΜΟΣ (Cosmos)", "ΚΟΣΜΟΣ", 600),
        ("ΣΟΦΙΑ (Sophia / Wisdom)", "ΣΟΦΙΑ", 781),
        ("ΑΛΦΑ + ΩΜΕΓΑ", "ΑΩ", 801),
        ("ΙΗΣΟΥΣ (Iesous)", "ΙΗΣΟΥΣ", 888),
    ]
    print()
    for label, w, expected in checks_grk:
        val = isopsephy(w)
        assert val == expected, f"Greek mismatch {label}: {val} != {expected}"
        print(f"  Greek   {label:28s} = {val:4d}")

    # Verify Archimedes' Sand Reckoner (myriad base M = 10^4, octad P = M^2 = 10^8)
    M = 10 ** 4
    octad = M ** 2  # 10^8 (1st order upper limit)
    # Archimedes proved the Aristarchan universe holds < 10^7 units of the 8th order:
    sand_bound = (10 ** 7) * (octad ** 7)
    assert sand_bound == 10 ** 63
    print(f"\n  Archimedes' Sand Reckoner: 10^7 * (10^8)^7 = 10^{int(round(math.log10(sand_bound)))} grains (positional extension of Greek numerals!)")
    return {"sand_exp": 63}


# =============================================================================
# 2. STATISTICAL PHYSICS OF GEMATRIA COLLISIONS (RENYI-2 & BIRTHDAY PARADOX)
# =============================================================================
def verify_gematria_collision_physics():
    print("\n" + "=" * 78)
    print("[2] HOW OFTEN RANDOM LETTER STRINGS SHARE A SUM (a model, not real words)")
    print("=" * 78)

    # Approximate empirical letter frequencies in Biblical/Modern Hebrew prose (sum = 1.0)
    raw_freq = {
        "י": 11.1, "ו": 10.6, "ה": 9.8, "א": 7.6, "ל": 7.1, "מ": 6.9, "ר": 6.1,
        "ב": 5.3, "נ": 5.2, "ת": 5.1, "ש": 4.8, "ע": 3.5, "כ": 3.3, "ד": 3.0,
        "ח": 2.4, "ק": 2.1, "פ": 1.9, "ס": 1.4, "צ": 1.3, "ג": 1.2, "ז": 0.9, "ט": 0.7,
    }
    letters = list(HEB_LETTERS)
    probs = np.array([raw_freq[ch] for ch in letters], dtype=float)
    probs /= probs.sum()
    vals = np.array([HEB_STD[ch] for ch in letters], dtype=int)

    # Exact convolution distribution for a 4-letter Hebrew word sum S = X1 + X2 + X3 + X4
    max_single = int(vals.max())  # 400
    p1 = np.zeros(max_single + 1, dtype=float)
    for v, p in zip(vals, probs):
        p1[v] += p

    # 4-fold exact discrete convolution via numpy.convolve
    p4 = p1.copy()
    for _ in range(3):
        p4 = np.convolve(p4, p1)

    support = np.arange(len(p4))
    mean_s = float(np.sum(support * p4))
    std_s = math.sqrt(float(np.sum(((support - mean_s) ** 2) * p4)))
    # Exact collision probability of 2 independent random 4-letter words: p_coll = sum p4(s)^2
    p_coll_pair = float(np.sum(p4 ** 2))
    H2 = -math.log2(p_coll_pair)
    N_eff = 1.0 / p_coll_pair  # Effective uniform bin count!
    # Exact birthday chances for unequal probabilities: distinct[k] = P(k draws all different)
    distinct = np.zeros(81)
    distinct[0] = 1.0
    reachable = 0
    for p in p4:
        if p == 0.0:
            continue
        reachable += 1
        for k in range(min(80, reachable), 0, -1):
            distinct[k] += k * p * distinct[k - 1]
    collide = 1.0 - distinct
    M50 = int(np.argmax(collide >= 0.5))

    rng = np.random.default_rng(65)
    trials = 20000
    draws = rng.choice(vals, size=(trials, M50, 4), p=probs).sum(axis=2)
    draws.sort(axis=1)
    emp_prob = float(np.mean(np.any(np.diff(draws, axis=1) == 0, axis=1)))

    print(f"  Random 4-letter strings with typed letter frequencies (exact 4-fold convolution):")
    print(f"    Mean sum = {mean_s:.1f}, sd = {std_s:.1f}; {reachable} sums can occur (between 4 and 1600)")
    print(f"    P(two strings share a sum) = {p_coll_pair:.6f}  ->  N_eff = {N_eff:.1f}, H_2 = {H2:.3f} bits")
    print(f"    Exact P(some pair shares a sum): M={M50 - 1}: {100 * collide[M50 - 1]:.1f}%, M={M50}: {100 * collide[M50]:.1f}%"
          f"  (Monte Carlo at M={M50}: {100 * emp_prob:.1f}%)")
    assert collide[24] < 0.5 <= collide[25] and M50 == 25
    assert abs(emp_prob - collide[M50]) < 0.012
    assert reachable < 1000 and N_eff < 0.5 * reachable
    return {"N_eff": N_eff, "M50": M50, "collide24": float(collide[24]), "reachable": reachable, "H2": H2}


# =============================================================================
# 3. SEFER YETZIRAH 231 GATES (K_22) & SEMITIC 3-ROOT x 7-BINYAN TENSOR
# =============================================================================
def verify_231_gates_and_binyan():
    print("\n" + "=" * 78)
    print("[3] SEFER YETZIRAH 231 GATES (K_22 SPECTRUM) & 3-ROOT x 7-BINYAN TENSOR")
    print("=" * 78)
    n = 22
    gates = n * (n - 1) // 2
    assert gates == 231

    # 3 Mothers (א מ ש) + 7 Doubles (ב ג ד כ פ ר ת) + 12 Elementals = 22
    mothers, doubles, elementals = 3, 7, 12
    assert mothers + doubles + elementals == 22
    intra = (mothers * (mothers - 1) + doubles * (doubles - 1) + elementals * (elementals - 1)) // 2
    inter = gates - intra
    assert intra == 90 and inter == 141

    # Exact normalized Laplacian spectrum of K_22
    A = np.ones((n, n), dtype=float) - np.eye(n)
    L_sym = np.eye(n) - A / (n - 1)
    evals = np.linalg.eigvalsh(L_sym)
    expected_nonzero = n / (n - 1)  # 22 / 21
    spec_err = float(np.max(np.abs(evals[1:] - expected_nonzero)))
    assert abs(evals[0]) < 1e-14 and spec_err < 1e-14

    # Factorized Semitic Root x Binyan tensor capacity
    # Triples whose first two letters differ; a repeated last pair is allowed. A count, not a list of roots.
    ocp_roots = 22 * 21 * 22
    binyanim = 7
    tensor_forms = ocp_roots * binyanim

    print(f"  Complete graph K_22 ('231 Gates'): C(22, 2) = {gates} edges")
    print(f"  Tripartite partition (3 Mothers + 7 Doubles + 12 Elementals): {intra} intra-class + {inter} cross-class = {gates}")
    print(f"  Normalized Laplacian spectrum: lambda_1 = {evals[0]:.2e}, lambda_{{2..22}} = {expected_nonzero:.6f} (max err = {spec_err:.2e})")
    print(f"  Root x pattern slots: {ocp_roots:,d} letter triples x {binyanim} patterns = {tensor_forms:,d} (most are not words)")
    return {"gates": gates, "spec_err": spec_err, "tensor_forms": tensor_forms}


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
const names = ['getExactConv', 'atbashStr', 'BINYAN_DATA', 'updateEncoder', 'encMode', 'GRK_ISO', 'HEB_STD', 'drawCollisionTab', 'collOut'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const c = x.getExactConv(4);
const out = { M50: c.M50, collide24: c.collide[24], N: c.Neff, reach: c.reachable, binyan: x.BINYAN_DATA };
out.atbash = [x.atbashStr(x.atbashStr('בבל')), x.atbashStr(x.atbashStr('שלום'))];
x.encMode = 'greek'; el('inpWord').value = 'ΑΛΗΘΕΙΑ'; x.updateEncoder();
out.greek = [el('valEncStd').textContent, el('valEncGadol').textContent, el('valEncKatan').textContent];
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


def verify_page(coll, gates):
    print("\n" + "=" * 78)
    print("[4] THE PAGE'S OWN CODE")
    print("=" * 78)
    html, page = run_page("gematria_greek_viz.html")
    for gone in ["24 random words", "67,914", "התזכר", "first algebraic unknown", "417.6"]:
        assert gone not in html, gone
    assert 'id="labAbout"' in html and f"{gates['tensor_forms']:,d}" in html
    if page is None:
        return
    assert page["M50"] == coll["M50"] and page["reach"] == coll["reachable"]
    assert abs(page["collide24"] - coll["collide24"]) < 1e-9 and abs(page["N"] - coll["N_eff"]) < 1e-6
    count = 0
    for root, rows in page["binyan"].items():
        for row in rows:
            assert gematria(row["heb"]) == row["g"], (root, row["heb"], row["g"], gematria(row["heb"]))
            count += 1
    assert page["atbash"][0] == "בבל" and page["atbash"][1] != "שלום"
    assert [str(v) for v in page["greek"][:2]] == ["64", "1"] and page["greek"][2].endswith(": 28")
    print(f"  collision figures agree; {count} verb-form values recomputed; digital root of 64 is shown as 1")


def main():
    verify_gematria_and_greek_math()
    coll = verify_gematria_collision_physics()
    gates = verify_231_gates_and_binyan()
    verify_page(coll, gates)
    print("\n" + "=" * 78)
    print("ALL LAB #65 GEMATRIA, GREEK ISOPSEPHY & 231 GATES VERIFICATION CHECKS PASSED")
    print("=" * 78)


if __name__ == "__main__":
    main()

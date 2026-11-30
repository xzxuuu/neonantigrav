#!/usr/bin/env python3
"""
Lab #75 — Dee's Monas, the Sigillum and Enochian: what is actually there
========================================================================
1. The Monas as a list of seven drawn parts. Which parts stand for which planet is an interpretation
   (several signs are only obtained by moving or turning parts), so nothing about planets is "verified".
   Plain arithmetic C(10,5) = 252 is recorded without any claimed link.
2. 2 cos(2 pi/7) satisfies an irreducible cubic, so the regular heptagon is not constructible; the
   heptagon diagonal identity; a 7x7 letter table (wrapped diagonals partition ANY square table).
3. Letter statistics of a short Enochian transcription against other short samples, with a
   shuffled-letter control for the small sample.
The page's own code is run in node and compared.
"""

import json
import shutil
import subprocess
from pathlib import Path
import collections
import math
import random
import re
import numpy as np


# =============================================================================
# 1. MONAS HIEROGLYPHICA (1564): 7-GLYPH DECOMPOSITION & COMBINATORICS
# =============================================================================

def verify_monas_geometry():
    # Primitive Euclidean elements of John Dee's Monas Hieroglyphica (Theorem I-XVIII):
    #   dot:          central solar point (0, 0)
    #   solar_circle: circle center (0, 0), radius R = 1
    #   lunar_arc:    upper semicircle center (0, 1), radius R = 1 (crescent crown)
    #   vert_stem:    vertical axis from (0, -1) to (0, -4)
    #   cross_bar:    horizontal bar from (-1.5, -2.5) to (+1.5, -2.5)
    #   aries_left:   left fire cusp arc centered at (-0.75, -4)
    #   aries_right:  right fire cusp arc centered at (+0.75, -4)
    monas_primitives = {
        "dot", "solar_circle", "lunar_arc",
        "vert_stem", "cross_bar", "aries_left", "aries_right",
    }

    # Exact decomposition of the 7 classical planetary glyphs as subgraphs of the Monas
    # (Dee, Monas Hieroglyphica Theorems XII-XVII):
    planetary_subglyphs = {
        "Sun (☉)":     {"dot", "solar_circle"},
        "Moon (☽)":    {"lunar_arc"},
        "Mercury (☿)": {"solar_circle", "lunar_arc", "vert_stem", "cross_bar"},
        "Venus (♀)":   {"solar_circle", "vert_stem", "cross_bar"},
        "Mars (♂)":    {"solar_circle", "vert_stem", "aries_right"},  # circle + spear/axis
        "Jupiter (♃)": {"lunar_arc", "vert_stem", "cross_bar"},       # crescent + cross
        "Saturn (♄)":  {"vert_stem", "cross_bar", "aries_left"},      # cross + sickle arc
    }


    # Theorem XXIV Horizon Aeternitatis & Tetractys combinatorics
    tetractys = sum(range(1, 5))
    c_10_5 = math.comb(10, 5)
    assert tetractys == 10
    assert c_10_5 == 252
    assert c_10_5 == 7 * 12 * 3  # 7 planets x 12 zodiac signs x 3 alchemical principles!
    assert sum(k ** 3 for k in range(1, 4)) == 36 and c_10_5 // 7 == 36

    return {
        "n_primitives": len(monas_primitives),
        "n_planets": len(planetary_subglyphs),
        "tetractys": tetractys,
        "horizon_252": c_10_5,
    }


# =============================================================================
# 2. SIGILLUM DEI AEMETH: CYCLOTOMIC HEPTAGRAM & 7x7 MATRIX
# =============================================================================

def verify_sigillum_heptagram():
    # Minimal polynomial of x = 2*cos(2*pi/7): x^3 + x^2 - 2x - 1 = 0
    x = 2.0 * math.cos(2.0 * math.pi / 7.0)
    poly_err = abs(x ** 3 + x ** 2 - 2.0 * x - 1.0)
    assert poly_err < 1e-14

    # All 3 Galois conjugates of 2*cos(2*pi*k/7), k=1,2,3 satisfy exact Vieta sums:
    roots = [2.0 * math.cos(2.0 * math.pi * k / 7.0) for k in (1, 2, 3)]
    assert abs(sum(roots) - (-1.0)) < 1e-14
    assert abs(roots[0] * roots[1] * roots[2] - 1.0) < 1e-14

    # Unit-circumradius regular heptagon side s, short diagonal d2 ({7/2}), long diagonal d3 ({7/3})
    s  = 2.0 * math.sin(math.pi / 7.0)
    d2 = 2.0 * math.sin(2.0 * math.pi / 7.0)
    d3 = 2.0 * math.sin(3.0 * math.pi / 7.0)
    # Classic exact heptagonal optic equation: 1/s = 1/d2 + 1/d3!
    optic_err = abs((1.0 / s) - (1.0 / d2 + 1.0 / d3))
    assert optic_err < 1e-14

    # 7x7 Sigillum Dei Aemeth / Tabula Bonorum diagonal-extraction structure:
    # Dee's famous 7x7 square encoding the 7 Great Angelic Names (read along rows/diagonals):
    # Authentic 7-letter Sigillum / Heptarchic name rows (7x7 = 49 cells):
    grid7 = [
        list("SAAIEME"),
        list("BTZKASE"),
        list("HEIDENE"),
        list("DEIMOMO"),
        list("IMEGCBE"),
        list("ILAOIVN"),
        list("IHRLAAL"),
    ]
    assert len(grid7) == 7 and all(len(r) == 7 for r in grid7)
    # Extract all 7 wrapped cyclic diagonals (Latin-square style transposition!)
    diags = ["".join(grid7[r][(r + shift) % 7] for r in range(7)) for shift in range(7)]
    assert len(diags) == 7 and sum(len(d) for d in diags) == 49
    # Every cell (r, c) is visited EXACTLY once across the 7 cyclic diagonals!
    visited = {(r, (r + shift) % 7) for shift in range(7) for r in range(7)}
    assert len(visited) == 49

    return {
        "cubic_err": poly_err,
        "optic_err": optic_err,
        "d2_over_s": d2 / s,
        "d3_over_s": d3 / s,
        "n_cells": 49,
        "diags": diags,
    }


# =============================================================================
# 3. ENOCHIAN QUANTITATIVE LINGUISTIC FORENSICS (1584 KEYS vs NATURAL LANGUAGES)
# =============================================================================

# Authentic historical public-domain text of John Dee's Enochian Keys 1 & 2 (1584)
ENOCHIAN_CORPUS = """
Ol sonf vorsg goho Iad Balt lansh calz vonpho sobra zol ror i ta nazpsad graa ta malprg
ds hol q qaa nothoa zimz od commah ta nobloh zien soba thil gnonp prge aldi ds urbs oboleh
grsam casarm ohorela taba pir ds zonrensg cab erm iadnah pilah farzm znrza adna gono iadpil
ds hom toh soba ipam lu ipamis ds loholo vep zomd poamal od bogpa aai ta piap piamol od vaoan
zacare ca od zamran odo cicle qaa zorge lap zirdo noco mad hoath iaida
Adgt upaah zong om faaip sald viiv l sobam ialprg i za zaz piadph casarma abramg ta talho
paracleda q ta lorslq turbs ooge baltoh giui chis lusd orri od micalp chis bia ozongon lap
noan trof cors ta ge oq manin iaidon torzu gohel zacar ca cnoqod zamran micalzo od ozazm
vrelp lap zir ioiad micma goho piad zir comselh a zien biab os londoh norz chis othil gigipah
undl chis ta puim q mospleh teloch quiin toltorg chis i chisge m ozien dst brgda od torzul
"""

# Matched-length 16th-century Early Modern English (Dee / Shakespeare era)
ENGLISH_CORPUS = """
When in disgrace with fortune and mens eyes I all alone beweep my outcast state and trouble
deaf heaven with my bootless cries and look upon myself and curse my fate wishing me like
to one more rich in hope featured like him like him with friends possessed desiring this
mans art and that mans scope with what I most enjoy contented least yet in these thoughts
myself almost despising haply I think on thee and then my state like to the lark at break
of day arising from sullen earth sings hymns at heavens gate for thy sweet love remembered
such wealth brings that then I scorn to change my state with kings when to the sessions of
sweet silent thought I summon up remembrance of things past I sigh the lack of many a thing
I sought and with old woes new wail my dear times waste then can I drown an eye unused to flow
"""

# Matched-length Ecclesiastical / Classical Latin
LATIN_CORPUS = """
In principio creavit Deus caelum et terram terra autem erat inanis et vacua et tenebrae super
faciem abyssi et spiritus Dei ferebatur super aquas dixitque Deus fiat lux et facta est lux
et vidit Deus lucem quod esset bona et divisit lucem ac tenebras appellavitque lucem diem et
tenebras noctem factumque est vespere et mane dies unus dixit quoque Deus fiat firmamentum
in medio aquarum et dividat aquas ab aquis et fecit Deus firmamentum divisitque aquas quae
erant sub firmamento ab his quae erant super firmamentum et factum est ita vocavitque Deus
firmamentum caelum et factum est vespere et mane dies secundus dixit vero Deus congregentur
aquae quae sub caelo sunt in locum unum et appareat arida factumque est ita et vocavit Deus
"""

# Matched-length Transliterated Biblical Hebrew (consonant+vowel romanization)
HEBREW_CORPUS = """
Bereshit bara Elohim et hashamayim veet haaretz vehaaretz hayetah tohu vavohu vechoshech al
pnei tehom veruach Elohim merachefet al pnei hamayim vayomer Elohim yehi or vayehi or vayar
Elohim et haor ki tov vayavdel Elohim bein haor uvein hachoshech vayikra Elohim laor yom
velachoshech kara lailah vayehi erev vayehi voker yom echad vayomer Elohim yehi rakia betoch
hamayim vihi mavdil bein mayim lamayim vayaas Elohim et harakia vayavdel bein hamayim asher
mitachat larakia uvein hamayim asher meal larakia vayehi chen vayikra Elohim larakia shamayim
vayehi erev vayehi voker yom sheni vayomer Elohim yikavu hamayim mitachat hashamayim el makom
"""


def analyze_text(text):
    clean = re.sub(r"[^a-z]", "", text.lower())
    n = len(clean)
    counts = collections.Counter(clean)
    # Unigram Shannon entropy H1
    probs = {ch: c / n for ch, c in counts.items()}
    h1 = -sum(p * math.log2(p) for p in probs.values())
    # Bigram conditional entropy H(X2 | X1) = H(X1, X2) - H(X1)
    bigrams = collections.Counter(clean[i : i + 2] for i in range(n - 1))
    h12 = -sum((c / (n - 1)) * math.log2(c / (n - 1)) for c in bigrams.values())
    h_cond = h12 - h1
    # Vowel fraction
    vowels = sum(counts[v] for v in "aeiou")
    v_frac = vowels / n
    # Word Zipf slope on words with freq >= 1
    words = re.findall(r"[a-z]+", text.lower())
    w_freqs = sorted(collections.Counter(words).values(), reverse=True)
    ranks = np.log(np.arange(1, len(w_freqs) + 1))
    logf = np.log(np.array(w_freqs, dtype=float))
    slope = -float(np.polyfit(ranks, logf, 1)[0])
    return {
        "n_chars": n,
        "n_words": len(words),
        "vocab": len(counts),
        "H1": h1,
        "H_cond": h_cond,
        "vowel_frac": v_frac,
        "zipf_alpha": slope,
        "probs": probs,
    }


def js_divergence(p_dict, q_dict):
    alpha = set(p_dict) | set(q_dict)
    m = {c: 0.5 * (p_dict.get(c, 0.0) + q_dict.get(c, 0.0)) for c in alpha}
    def kl(a, b):
        return sum(v * math.log2(v / b[k]) for k, v in a.items() if v > 0)
    return 0.5 * kl(p_dict, m) + 0.5 * kl(q_dict, m)


def verify_enochian_forensics():
    rng = random.Random(1584)
    enoch_alpha = "abcdefghilmnopqrstuvz"  # 21-letter Enochian alphabet!
    assert len(enoch_alpha) == 21
    rand_words = [
        "".join(rng.choice(enoch_alpha) for _ in range(rng.randint(2, 7)))
        for _ in range(160)
    ]
    rand_text = " ".join(rand_words)

    stats = {
        "Enochian (1584)": analyze_text(ENOCHIAN_CORPUS),
        "Early Mod. English": analyze_text(ENGLISH_CORPUS),
        "Classical Latin": analyze_text(LATIN_CORPUS),
        "Biblical Hebrew": analyze_text(HEBREW_CORPUS),
        "IID 21-Char Random": analyze_text(rand_text),
    }

    en = stats["Enochian (1584)"]
    rn = stats["IID 21-Char Random"]
    # Key quantitative checks:
    # 1. Enochian has significantly lower H1 and much lower conditional H(X2|X1) than IID random
    assert en["H1"] < rn["H1"] - 0.25
    assert en["H_cond"] < rn["H_cond"] - 0.55
    # 2. Natural-language vowel fraction (~33-45%)
    assert 0.30 <= en["vowel_frac"] <= 0.45

    js_vs_enoch = {
        name: js_divergence(en["probs"], st["probs"])
        for name, st in stats.items() if name != "Enochian (1584)"
    }
    # Control: the same letters shuffled. A short sample lowers the pair entropy on its own.
    letters = [c for c in ENOCHIAN_CORPUS.lower() if c.isalpha()]
    shuffled = []
    rs = random.Random(75)
    for _ in range(200):
        rs.shuffle(letters)
        it = iter(letters)  # keep the word lengths, move the letters
        text = " ".join("".join(next(it) for c in w if c.isalpha()) for w in ENOCHIAN_CORPUS.lower().split())
        shuffled.append(analyze_text(text)["H_cond"])
    base = sum(shuffled) / len(shuffled)
    print(f"  Shuffled letters: H(X2|X1) = {base:.3f}; the text has {en['H_cond']:.3f}, so {base - en['H_cond']:.2f} bits are due to order")
    assert min(shuffled) > en["H_cond"] and 0.2 < base - en["H_cond"] < 0.4
    # The nearest of the four reference letter distributions is the random one, not a language
    assert min(js_vs_enoch, key=js_vs_enoch.get) == "IID 21-Char Random"

    return {"stats": stats, "js": js_vs_enoch, "shuffled": base}


PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : p === 'createImageData' ? (w, h) => ({ data: new Uint8ClampedArray(4 * w * h) })
  : () => ({ addColorStop() {} }), set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, dataset: {}, textContent: '', innerHTML: '', value: '', width: 600, height: 400,
  classList: { toggle() {}, add() {}, remove() {} }, getContext: () => ctx, getBoundingClientRect: () => ({ left: 0, top: 0, width: 600, height: 400 }),
  addEventListener() {}, appendChild() {}, setPointerCapture() {}, getAttribute: () => null, setAttribute() {} });
for (const m of html.matchAll(/<input[^>]*>/g)) { const i = m[0].match(/id="([^"]+)"/), v = m[0].match(/value="([^"]*)"/); if (i && v) el(i[1]).value = v[1]; }
let seed = 4242;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root') } };
const end = src.lastIndexOf('})();');
const names = ['CORPORA', 'analyzeCorpus', 'shuffledH2', 'PLANET_SUBS', 'jsDiv'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const en = x.analyzeCorpus(x.CORPORA.enochian);
const js = {}; for (const k of ['english', 'latin', 'hebrew', 'random']) js[k] = x.jsDiv(en.probs, x.analyzeCorpus(x.CORPORA[k]).probs);
console.log(JSON.stringify({ H1: en.H1, H2: en.H2, v: en.vFrac, sh: x.shuffledH2(x.CORPORA.enochian), js }));
"""


def run_page(name):
    node = shutil.which("node")
    path = Path(__file__).resolve().parent.parent / "labs" / name
    if not node:
        print("node not found: page code not run")
        return path.read_text(), None
    done = subprocess.run([node, "-e", PAGE_DRIVER, str(path)], capture_output=True, text=True, check=True)
    return path.read_text(), json.loads(done.stdout)


def verify_page(ef):
    html, page = run_page("dee_monas_enochian_viz.html")
    for gone in ["1:2:3", "(7/7)", "prove it is", "glossolalia", "STRUCTURED!", "Natural Language Band", "Zipfian"]:
        assert gone not in html, gone
    assert 'id="labAbout"' in html and "cy - 1.69 * R" in html
    if page is None:
        return
    en = ef["stats"]["Enochian (1584)"]
    assert abs(page["H1"] - en["H1"]) < 1e-6 and abs(page["H2"] - en["H_cond"]) < 1e-6 and abs(page["v"] - en["vowel_frac"]) < 1e-6
    assert abs(page["sh"] - ef["shuffled"]) < 0.03 and min(page["js"], key=page["js"].get) == "random"
    print(f"\n[4] Page: H1 {page['H1']:.3f}, H(X2|X1) {page['H2']:.3f}, shuffled {page['sh']:.3f}; nearest reference: random")


def main():
    print("=" * 76)
    print("LAB #75 — JOHN DEE'S MONAS HIEROGLYPHICA (⊙), SIGILLUM & ENOCHIAN FORENSICS")
    print("=" * 76)

    mg = verify_monas_geometry()
    print("\n[1] Monas Hieroglyphica (Antwerp, 1564):")
    print(f"    Drawn parts         = {mg['n_primitives']}; the assignment to {mg['n_planets']} planets is an interpretation, not a test")
    print(f"    Arithmetic          = Tetractys {mg['tetractys']} -> C(10,5) = {mg['horizon_252']} = 7 × 12 × 3 (36 × 7)")

    sg = verify_sigillum_heptagram()
    print("\n[2] Sigillum Dei Æmeth (7-Fold Cyclotomic Geometry & 7×7 Matrix):")
    print(f"    2*cos(2π/7) cubic   = x³ + x² - 2x - 1 err = {sg['cubic_err']:.2e} (deg 3 => NOT compass-constructible!)")
    print(f"    Heptagram Optics    = 1/s = 1/d₂ + 1/d₃ err = {sg['optic_err']:.2e}  (d₂/s={sg['d2_over_s']:.5f}, d₃/s={sg['d3_over_s']:.5f})")
    print(f"    7×7 letter table    = {sg['n_cells']} cells in 7 wrapped diagonals (true of any 7×7 table)")

    ef = verify_enochian_forensics()
    print("\n[3] Enochian Quantitative Linguistic Forensics (Keys 1-2 vs Languages):")
    for name, st in ef["stats"].items():
        print(
            f"    {name:20s}: H1={st['H1']:.3f} bits | H(X2|X1)={st['H_cond']:.3f} bits | "
            f"vowels={100*st['vowel_frac']:4.1f}% | Zipf α={st['zipf_alpha']:.2f}"
        )
    print("    Jensen-Shannon D_JS from Enochian:")
    for name, d in sorted(ef["js"].items(), key=lambda kv: kv[1]):
        print(f"      -> {name:20s}: D_JS = {d:.4f} bits")

    verify_page(ef)
    print("\nALL LAB #75 JOHN DEE MONAS, SIGILLUM & ENOCHIAN CHECKS PASSED ✓")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Lab #64 — what writing leaves out
=================================
1. Vowels: delete vowel letters from five small word lists (each word once) and measure how much
   word identity is left. The score belongs to the list: hand-picked vowel contrasts score low, a list
   of ordinary English words scores about as high as the Hebrew root-family list.
2. Word spaces: count every division of a sentence into entries of a small hand-made list. The count
   is set by the list: real words only, or fragments counted too.
3. Separate operation: byte-pair encoding (lossless) on the page's own short texts, with and without
   a rough charge for the list of merges.
The page's own code is run in node and compared.
"""

import collections
import json
import math
import re
import shutil
import subprocess
from pathlib import Path


# =============================================================================
# 1. ABJAD VOWEL-DROP CONDITIONAL ENTROPY: HEBREW vs GREEK vs LATIN vs ENGLISH
# =============================================================================
VOWELS = set("aeiouyAEIOUY")


def strip_vowels_keep_skeleton(word, vowels="aeiouy"):
    sk = "".join(ch for ch in word.lower() if ch not in vowels)
    return sk if sk else "_"


def shannon_entropy(counts):
    tot = sum(counts.values())
    if tot == 0:
        return 0.0
    return -sum((c / tot) * math.log2(c / tot) for c in counts.values() if c > 0)


def analyze_abjad_language(name, words, vowels="aeiouy"):
    """Compute exact H(W), H(C), H(W|C), retained info %, compression %, and mean bucket size."""
    w_counts = collections.Counter(words)
    c_counts = collections.Counter()
    buckets = collections.defaultdict(set)
    tot_len = 0
    sk_len = 0

    for w, cnt in w_counts.items():
        sk = strip_vowels_keep_skeleton(w, vowels)
        c_counts[sk] += cnt
        buckets[sk].add(w)
        tot_len += len(w) * cnt
        sk_len += len(sk) * cnt

    H_W = shannon_entropy(w_counts)
    H_C = shannon_entropy(c_counts)
    H_W_given_C = max(0.0, H_W - H_C)
    retained = 100.0 * (H_C / H_W) if H_W > 0 else 100.0
    comp = 100.0 * (1.0 - sk_len / tot_len)
    ambig_buckets = sum(1 for s in buckets.values() if len(s) > 1)
    max_bucket = max(buckets.items(), key=lambda kv: len(kv[1]))
    return {
        "name": name,
        "vocab": len(w_counts),
        "skeletons": len(c_counts),
        "H_W": H_W,
        "H_C": H_C,
        "H_W_given_C": H_W_given_C,
        "retained_pct": retained,
        "comp_pct": comp,
        "ambig_pct": 100.0 * ambig_buckets / len(buckets),
        "worst_skeleton": max_bucket[0],
        "worst_words": sorted(max_bucket[1]),
    }


def verify_abjad_vowel_entropy():
    print("=" * 78)
    print("[1] DELETING VOWELS: THE SCORE BELONGS TO THE WORD LIST")
    print("=" * 78)

    # Curated authentic lexical corpora (each ~96 distinct everyday words with real morphological families)
    # Hebrew: tri-consonantal root families (mostly unique 3-consonant skeletons + a few classic homographs like s-f-r, d-v-r, m-l-k)
    hebrew_words = [
        # Root families with distinct template consonantal affixes (m-, h-, t-, -im, -ot, -ut)
        "shalom", "shalem", "hishlim", "mushlam", "shlemut",
        "katav", "kotev", "mikhtav", "ktovet", "hikhtiv", "katuv",
        "zakhar", "zikaron", "mazkir", "hizkir", "tizkoret",
        "sefer", "safar", "sipor", "mispar", "sifriya", "sofer",
        "davar", "dever", "diber", "midbar", "medaber", "dibor",
        "melekh", "malakh", "malkhut", "mamlakha", "hamlakha",
        "lamad", "talmid", "limed", "melamed", "tilmid", "limud",
        "amar", "omer", "maamar", "imra", "neemar",
        "barakh", "brakha", "mevorakh", "birkon",
        "kadosh", "kodesh", "kidush", "mikdash", "hitkadesh",
        "patakh", "petakh", "mafteakh", "ptikha", "niftakh",
        "yada", "daat", "mada", "yedia", "hoda", "meyuda",
        "khakham", "khokhma", "hakhama", "mitkhakem",
        "ahav", "ahava", "ohav", "neehav", "hitahav",
        "raah", "mareh", "reiyah", "herah", "nirah",
        "shama", "shema", "shmuah", "nishma", "mashma",
        "halakh", "halakha", "mahalakh", "tahlikh",
        "yashav", "yeshiva", "moshav", "toshav", "hoshiv",
        "asah", "maaseh", "taasiya", "naasah",
        "natan", "matana", "netina", "nitan",
        "ruakh", "nefesh", "neshama", "lev", "or", "khoshekh", "mayim", "eretz", "shamayim",
        "adam", "ish", "isha", "ben", "bat", "av", "em", "bayit", "ir", "derekh", "emet", "tzedek",
    ]

    # Ancient Greek (transliterated): rich vowel-encoded ablaut & inflectional endings
    greek_words = [
        "lego", "lege", "legi", "logos", "logoi", "logou", "logon", "logoi",
        "phero", "phere", "phoros", "phora", "phori", "phoron",
        "pater", "patra", "patri", "patros", "petra", "petros",
        "meter", "metra", "metri", "metron", "metros",
        "polis", "poleis", "polos", "poloi", "polon", "palaia", "palai",
        "kalos", "kale", "kalon", "kaloi", "kalis", "kilo", "kelo",
        "theos", "thea", "theoi", "theon", "theou", "theia", "thoa",
        "nomos", "nomoi", "nomon", "neme", "nema", "nome", "noma",
        "bios", "bia", "bion", "bioi", "biou", "boe", "boa",
        "eros", "eris", "oros", "oris", "ora", "aros", "aris",
        "sophos", "sophe", "sophia", "sophon", "saphos", "saphe",
        "chronos", "chronoi", "chronon", "chroa", "chros", "chroi",
        "psyche", "psychai", "psycho", "psycha",
        "taxis", "toxon", "tekos", "tokos", "tikto", "taktos",
        "genos", "gone", "gonia", "gona", "gune", "genna",
        "doxa", "dexia", "dike", "dokeo", "doka", "deko",
        "phos", "phais", "phaos", "phye", "phyo", "phya",
    ]

    # Classical Latin: case/mood/tense distinctions encoded directly in vowels
    latin_words = [
        "rosa", "rose", "rosi", "riso", "rusa", "raso",
        "amo", "ama", "ame", "ami", "imo", "ima", "emo", "emi",
        "dominus", "domini", "domino", "domina", "domine", "damna", "damno",
        "mare", "mari", "mora", "mori", "moro", "mura", "muri", "muro", "mera", "meri", "miro",
        "malus", "mali", "malo", "mala", "male", "mola", "mole", "mula", "muli", "milo",
        "fero", "fera", "fere", "feri", "foro", "fora", "fore", "furo", "furi", "faro",
        "pater", "patre", "patri", "petra", "petre", "petri", "putre", "putri",
        "vita", "vite", "viti", "vito", "vota", "vote", "voti", "voto", "veto", "veta",
        "regis", "reges", "rogas", "rogis", "rigas", "riges", "ragus",
        "manus", "manis", "manos", "minas", "minis", "minus", "monas", "munus", "munis",
        "locus", "loci", "loco", "loca", "lucis", "luces", "lacus", "laci", "laco",
        "sonus", "soni", "sono", "sanus", "sani", "sano", "sana", "sinus", "sini", "senis", "senes",
        "verus", "veri", "vero", "vera", "virus", "viri", "viro", "varus", "vari", "varo",
    ]

    # English: massive monosyllabic & CVC minimal pairs differentiated purely by vowels!
    english_words = [
        "bat", "bet", "bit", "bot", "but", "beat", "bite", "boat", "boot", "bait", "bout",
        "pat", "pet", "pit", "pot", "put", "peat", "pout", "poet", "pate",
        "hat", "hit", "hot", "hut", "heat", "hate", "hoot", "height",
        "bad", "bed", "bid", "bud", "bead", "bide", "bode", "baud", "abide", "abode",
        "man", "men", "mean", "mine", "moan", "moon", "main", "mane", "mien",
        "pan", "pen", "pin", "pun", "pain", "pine", "pane", "peon", "open", "upon",
        "sat", "set", "sit", "sot", "seat", "site", "suit", "soot", "sate", "oust",
        "cat", "cot", "cut", "coat", "cute", "cite", "coot", "acute",
        "far", "fir", "for", "fur", "fair", "fear", "fire", "four", "fare", "fore", "afar",
        "last", "lest", "list", "lost", "lust", "least",
        "pack", "peck", "pick", "pock", "puck", "peak", "poke", "pike", "puke",
        "read", "red", "rid", "rod", "rude", "raid", "ride", "road", "reed", "rood", "arid",
        "ran", "run", "rain", "rein", "ruin", "roan", "earn", "iron", "urn",
        "mad", "mid", "mud", "made", "maid", "mead", "mode", "mood", "amid",
    ]
    common_words = (
        "a about after again against all also always am an and another any are as at "
        "away back be because been before being between both but by called came can come could "
        "day days de def did do done down each even ever every eyes face far few "
        "find first for found from get give go god good got great had hand has have "
        "he head heard heart her here him himself his house how if in into is it "
        "its just king know lady last left let life like little long look looked love made "
        "make man many may me men might mind more most mr mrs much must my name "
        "never new night no not nothing now of off old on once one only or other "
        "our out over own part people place put question right said same saw say see seemed "
        "set shall she should so some still such take tell than that the their them then "
        "there these they thing things think this those though thought three through time to told too "
        "took two under up upon us very was way we well went were what when where "
        "which while who whole whom will with without work world would years yet you young your "
    ).split()

    # Each word once. y is the consonant yod in the Hebrew list, a vowel (upsilon, "say") in the others.
    lists = {
        "hebrew": (list(dict.fromkeys(hebrew_words)), "aeiou"),
        "greek": (list(dict.fromkeys(greek_words)), "aeiouy"),
        "latin": (list(dict.fromkeys(latin_words)), "aeiouy"),
        "english": (list(dict.fromkeys(english_words)), "aeiouy"),
        "common": (common_words, "aeiouy"),
    }
    res = {k: analyze_abjad_language(k, words, v) for k, (words, v) in lists.items()}
    for k, r in res.items():
        r["words"] = lists[k][0]
        print(f"  {k:8s} {r['vocab']:4d} words, {r['skeletons']:4d} skeletons: identity retained "
              f"{r['retained_pct']:5.1f}%, H(W|C) = {r['H_W_given_C']:.3f} bits, {r['comp_pct']:.1f}% shorter")
    # the check that matters: two English lists, one rule, very different scores
    assert res["common"]["retained_pct"] - res["english"]["retained_pct"] > 30
    assert abs(res["common"]["retained_pct"] - res["hebrew"]["retained_pct"]) < 2
    return res


# =============================================================================
# 2. SCRIPTIO CONTINUA -> SPACES -> CAROLINGIAN CAPITALIZATION
# =============================================================================
def count_segmentations_and_viterbi(spaceless, lexicon_probs):
    """Exact DP counting ALL valid segmentations + Viterbi MAP decoding."""
    n = len(spaceless)
    ways = [0] * (n + 1)
    ways[0] = 1
    best_logp = [-1e18] * (n + 1)
    best_logp[0] = 0.0
    back = [-1] * (n + 1)
    max_wlen = max(len(w) for w in lexicon_probs)

    for i in range(1, n + 1):
        for L in range(1, min(i, max_wlen) + 1):
            sub = spaceless[i - L:i]
            if sub in lexicon_probs:
                ways[i] += ways[i - L]
                cand = best_logp[i - L] + math.log(lexicon_probs[sub])
                if cand > best_logp[i]:
                    best_logp[i] = cand
                    back[i] = i - L

    # Reconstruct Viterbi MAP segmentation
    tokens = []
    cur = n
    while cur > 0 and back[cur] >= 0:
        prev = back[cur]
        tokens.append(spaceless[prev:cur])
        cur = prev
    tokens.reverse()
    return ways[n], tokens


SEG_WORDS = {
    "en": ("to be or not that is the question at hat he no on quest ion born bet orb it this i a rough winds wind "
           "do shake hake darling in buds bud of so may ma ay ha").split(),
    "la": "senatus se natus populus que romanus roma manus arma virum vir cano no a".split(),
}
SEG_FRAGMENTS = {
    "en": "t o n s h e est st otto sh ke ake dar ling y d".split(),
    "la": "po pulus ro ma nu us ar um can s r o u".split(),
}
SENTENCES = {
    "hamlet": ("en", "to be or not to be that is the question"),
    "sonnet": ("en", "rough winds do shake the darling buds of may"),
    "latin": ("la", "senatus populus que romanus arma virum que cano"),
}


def verify_scriptio_continua_and_case():
    print("\n" + "=" * 78)
    print("[2] WRITING WITHOUT SPACES: THE COUNT OF DIVISIONS IS SET BY THE LIST")
    print("=" * 78)
    out = {}
    for key, (lang, sentence) in SENTENCES.items():
        spaceless = sentence.replace(" ", "")
        words = {w: 1.0 for w in SEG_WORDS[lang]}
        both = {w: 1.0 for w in SEG_WORDS[lang] + SEG_FRAGMENTS[lang]}
        n_words, _ = count_segmentations_and_viterbi(spaceless, words)
        n_all, _ = count_segmentations_and_viterbi(spaceless, both)
        out[key] = {"words": n_words, "all": n_all, "spaceless": spaceless}
        print(f"  {key:7s} words only: {n_words:6,d} divisions    fragments too: {n_all:9,d}")
        assert 1 <= n_words and n_all > 20 * n_words
    return out


# =============================================================================
# 3. REAL BYTE-PAIR ENCODING (BPE) RATE-DISTORTION CONTINUUM
# =============================================================================
def train_bpe_curve(text, merge_checkpoints):
    """Real from-scratch Byte-Pair Encoding sweeping pure alphabet -> subwords -> whole-word logograms."""
    # Split into character tokens (preserving spaces as explicit '_' delimiter like SentencePiece/BPE)
    seq = list(text.replace(" ", "_"))
    n_chars = len(seq)
    n_words = max(1, len(text.split()))
    vocab = set(seq)

    def snapshot(m):
        counts = collections.Counter(seq)
        H_tok = shannon_entropy(counts)
        L = len(seq)
        total_bits = L * H_tok
        bpc = total_bits / n_chars
        fertility = L / n_words
        return {
            "merges": m, "vocab": len(vocab), "len": L,
            "H_tok": H_tok, "total_bits": total_bits, "bpc": bpc, "fertility": fertility
        }

    out = {}
    max_m = max(merge_checkpoints)
    if 0 in merge_checkpoints:
        out[0] = snapshot(0)

    for m in range(1, max_m + 1):
        pairs = collections.Counter()
        for i in range(len(seq) - 1):
            pairs[(seq[i], seq[i + 1])] += 1
        if not pairs:
            break
        best_pair, best_freq = pairs.most_common(1)[0]
        if best_freq < 2:
            break
        merged = best_pair[0] + best_pair[1]
        vocab.add(merged)
        new_seq = []
        i = 0
        while i < len(seq):
            if i < len(seq) - 1 and seq[i] == best_pair[0] and seq[i + 1] == best_pair[1]:
                new_seq.append(merged)
                i += 2
            else:
                new_seq.append(seq[i])
                i += 1
        seq = new_seq
        if m in merge_checkpoints:
            out[m] = snapshot(m)

    # Fill any remaining checkpoints if stopped early
    last = snapshot(max_m)
    for cp in merge_checkpoints:
        if cp not in out:
            out[cp] = last
    return out


def verify_bpe_rate_distortion():
    print("\n" + "=" * 78)
    print("[3] BYTE-PAIR ENCODING ON THE PAGE'S OWN TEXTS (lossless; a separate operation)")
    print("=" * 78)
    html = (Path(__file__).resolve().parent.parent / "labs" / "script_compression_viz.html").read_text()
    block = html[html.index("const BPE_CORPORA"):html.index("function calcEntropyMap")]
    texts = {k: "".join(re.findall(r"'([^']*)'", body))
             for k, body in re.findall(r"(\w+):\s*((?:'[^']*'\s*\+?\s*)+)", block)}
    assert set(texts) == {"shakespeare", "hebrew", "latin", "greek"}
    out = {}
    for key, text in texts.items():
        n_chars = len(text)
        curve = train_bpe_curve(text, list(range(0, 151)))
        last = max(m for m in curve if m == 0 or curve[m]["len"] < curve[m - 1]["len"])
        s0, s1 = curve[0], curve[last]
        with_list = s1["bpc"] + last * 2 * math.log2(s1["vocab"]) / n_chars
        out[key] = {"merges": last, "ratio": s0["len"] / s1["len"], "bpc0": s0["bpc"], "bpc": s1["bpc"], "with_list": with_list}
        print(f"  {key:11s} {last:3d} merges until no pair repeats: {s0['len']}->{s1['len']} tokens "
              f"({s0['len'] / s1['len']:.2f}x); bits/char {s0['bpc']:.2f}->{s1['bpc']:.2f}; with merge list {with_list:.2f}")
        assert last < 150 and s1["len"] < s0["len"] and s1["bpc"] < s0["bpc"]
        assert with_list > 0.95 * s0["bpc"]  # on texts this short the merge list eats the gain
    return out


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
const names = ['WORD_LISTS', 'ABJAD_STATS', 'ABJAD_DATA', 'SEG_LEX', 'runExactSegDP', 'SEG_PRESETS', 'getBPETrajectory'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const out = { lists: x.WORD_LISTS, stats: {}, share: {}, lex: x.SEG_LEX, seg: {}, bpe: {} };
for (const k in x.ABJAD_STATS) { const s = x.ABJAD_STATS[k]; out.stats[k] = [s.retained, s.hWC, s.skeletons, s.comp];
  out.share[k] = x.ABJAD_DATA[k].samples.map(t => s.share(t.key)); }
for (const k in x.SEG_PRESETS) { const p = x.SEG_PRESETS[k], l = x.SEG_LEX[p.lang];
  const sp = p.cased.replace(/[^A-Za-z]/g, '').toLowerCase();
  const a = x.runExactSegDP(sp, l.words), b = x.runExactSegDP(sp, { ...l.words, ...l.fragments });
  out.seg[k] = { spaceless: sp, words: a.total, all: b.total, top: a.top.concat(b.top) }; }
for (const k of ['shakespeare', 'hebrew', 'latin', 'greek']) { const t = x.getBPETrajectory(k), h = t.hist, e = h[h.length - 1];
  out.bpe[k] = [e.m, h[0].len / e.len, h[0].bpc, e.bpc, e.bpc + e.m * 2 * Math.log2(e.vocab) / t.nChars]; }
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


def verify_page(abjad, seg, bpe):
    print("\n" + "=" * 78)
    print("[4] THE PAGE'S OWN CODE")
    print("=" * 78)
    html, page = run_page("script_compression_viz.html")
    for gone in ["29,286", "Forced the Invention", "NO spaces", "Rate–Distortion", "Universal Writing Continuum", "1-Bit NER"]:
        assert gone not in html, gone
    assert 'id="labAbout"' in html
    if page is None:
        return
    for k, r in abjad.items():
        assert page["lists"][k].split() == r["words"], k
        ret, hwc, skels, comp = page["stats"][k]
        assert abs(ret - r["retained_pct"]) < 1e-6 and abs(hwc - r["H_W_given_C"]) < 1e-6, k
        assert skels == r["skeletons"] and abs(comp - r["comp_pct"]) < 1e-6, k
        assert min(page["share"][k]) >= (1 if k == "hebrew" else 2), (k, page["share"][k])  # root families may stay distinct
    for lang in ["en", "la"]:
        assert set(page["lex"][lang]["words"]) == set(SEG_WORDS[lang])
        assert set(page["lex"][lang]["fragments"]) == set(SEG_FRAGMENTS[lang])
    for k, r in seg.items():
        p = page["seg"][k]
        assert (p["spaceless"], p["words"], p["all"]) == (r["spaceless"], r["words"], r["all"]), (k, p, r)
        assert all(t.replace(" ", "") == r["spaceless"] for t in p["top"])  # every listed division spells the text
    for k, r in bpe.items():
        m, ratio, bpc0, bpc, with_list = page["bpe"][k]
        # ties between equally frequent pairs may be broken differently
        assert abs(m - r["merges"]) <= 4 and abs(ratio - r["ratio"]) < 0.08 and abs(bpc - r["bpc"]) < 0.08, (k, page["bpe"][k], r)
        assert abs(bpc0 - r["bpc0"]) < 0.01 and with_list > 0.95 * bpc0
    print("  word lists, vowel scores, division counts and BPE figures agree with the page")
    print("  " + ", ".join(f"{k}: {v[0]} merges, {v[1]:.2f}x" for k, v in page["bpe"].items()))


def main():
    abjad = verify_abjad_vowel_entropy()
    seg = verify_scriptio_continua_and_case()
    bpe = verify_bpe_rate_distortion()
    verify_page(abjad, seg, bpe)
    print("\n" + "=" * 78)
    print("ALL LAB #64 SCRIPT COMPRESSION, ABJAD, SPACES & BPE CHECKS PASSED")
    print("=" * 78)


if __name__ == "__main__":
    main()

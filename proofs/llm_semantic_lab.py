#!/usr/bin/env python3
"""
Lab #67 — toy geometry of meaning (synthetic data throughout; no language data, no trained model)
==================================================================================================
1. Orthogonal Procrustes in R^8: the "languages" are rotated noisy copies of one synthetic cloud, so
   the shared shape is built in. 8 pairs fit the rotation; 8 held-out points are matched. With wrong
   pairs it fails.
2. A hand-built attention-like mixing step: context vectors are placed near the chosen sense, no
   weights are learned. With an empty context the senses stay equal.
3. An offset added to vectors by construction is recovered; and the tail of a Zipf series falls as
   N^-(alpha-1). Linking that tail to model scaling is an assumption, with alpha chosen.
The page's own code (a 2-dimensional version) is run in node and compared.
"""

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np


# =============================================================================
# 1. CROSS-LINGUAL ORTHOGONAL PROCRUSTES ALIGNMENT (HEBREW / GREEK / LATIN -> EN)
# =============================================================================
CONCEPTS = [
    # (English, Hebrew, Greek, Latin, Cluster)
    ("sun",    "שמש",  "ἥλιος",   "sol",       0),
    ("star",   "כוכב", "ἀστήρ",   "stella",    0),
    ("water",  "מים",  "ὕδωρ",    "aqua",      0),
    ("night",  "לילה", "νύξ",     "nox",       0),
    ("father", "אב",   "πατήρ",   "pater",     1),
    ("mother", "אם",   "μήτηρ",   "mater",     1),
    ("heart",  "לב",   "καρδία",  "cor",       1),
    ("name",   "שם",   "ὄνομα",   "nomen",     1),
    ("word",   "דבר",  "λόγος",   "verbum",    2),
    ("truth",  "אמת",  "ἀλήθεια", "veritas",   2),
    ("wisdom", "חכמה", "σοφία",   "sapientia", 2),
    ("book",   "ספר",  "βιβλίον", "liber",     2),
    ("king",   "מלך",  "βασιλεύς","rex",       3),
    ("write",  "כתב",  "γράφω",   "scribo",    3),
    ("peace",  "שלום", "εἰρήνη",  "pax",       3),
    ("light",  "אור",  "φῶς",     "lux",       3),
]


def random_orthogonal(rng, d):
    Q, R = np.linalg.qr(rng.standard_normal((d, d)))
    Q = Q @ np.diag(np.sign(np.diag(R)))
    return Q


def normalize_rows(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def solve_procrustes(X_anc, Y_anc):
    U, _, Vt = np.linalg.svd(X_anc.T @ Y_anc, full_matrices=False)
    return U @ Vt


def verify_procrustes_alignment():
    print("=" * 78)
    print("[1] PROCRUSTES ON SYNTHETIC ROTATED COPIES (labels HE / GR / LA / EN)")
    print("=" * 78)
    rng = np.random.default_rng(67)
    n_c = len(CONCEPTS)
    d = 8

    # Platonic universal concept manifold (4 well-separated clusters + unique concept directions)
    centers = normalize_rows(rng.standard_normal((4, d)))
    Z_platonic = np.zeros((n_c, d))
    for i, (_, _, _, _, cl) in enumerate(CONCEPTS):
        Z_platonic[i] = 0.72 * centers[cl] + 0.68 * normalize_rows(rng.standard_normal((1, d)))[0]
    Z_platonic = normalize_rows(Z_platonic)

    # English reference space (with small language-specific noise)
    Y_en = normalize_rows(Z_platonic + 0.08 * rng.standard_normal((n_c, d)))

    # 8 anchors (even indices: 2 per cluster), 8 held-out zero-shot test concepts (odd indices)
    anc_idx = np.arange(0, n_c, 2)
    test_idx = np.arange(1, n_c, 2)

    results = {}
    for lang_name, col in [("Hebrew", 1), ("Ancient Greek", 2), ("Classical Latin", 3)]:
        Q_true = random_orthogonal(rng, d)
        # Independent monolingual space rotated by unknown Q_true + cultural co-occurrence drift
        X_lang = normalize_rows((Z_platonic @ Q_true) + 0.11 * rng.standard_normal((n_c, d)))

        # Before alignment
        cos_before = float(np.mean(np.sum(X_lang[test_idx] * Y_en[test_idx], axis=1)))

        # Solve exact Orthogonal Procrustes W* from ONLY the 8 anchor pairs!
        W_star = solve_procrustes(X_lang[anc_idx], Y_en[anc_idx])
        orth_err = float(np.linalg.norm(W_star.T @ W_star - np.eye(d), ord="fro"))
        assert orth_err < 1e-13, f"W* not orthogonal: {orth_err}"

        # Project held-out unseen concepts into English space & test nearest-neighbor translation!
        X_aligned = X_lang @ W_star
        cos_after = float(np.mean(np.sum(X_aligned[test_idx] * Y_en[test_idx], axis=1)))
        sim_mat = X_aligned[test_idx] @ Y_en.T
        preds = np.argmax(sim_mat, axis=1)
        hits = int(np.sum(preds == test_idx))
        acc = 100.0 * hits / len(test_idx)

        results[lang_name] = (cos_before, cos_after, hits, len(test_idx), orth_err)
        print(
            f"  {lang_name:15s} -> English | cos: {cos_before:+.3f} -> {cos_after:+.4f} | "
            f"Zero-Shot Held-Out Top-1 = {hits}/{len(test_idx)} ({acc:5.1f}%) | ||W^T W - I|| = {orth_err:.1e}"
        )
        assert hits == len(test_idx) and cos_after > 0.84

        # Control: the same fit from wrongly paired points must fail
        wrong = solve_procrustes(X_lang[anc_idx], Y_en[np.roll(anc_idx, 3)])
        wrong_hits = int(np.sum(np.argmax((X_lang @ wrong)[test_idx] @ Y_en.T, axis=1) == test_idx))
        print(f"  {'':15s}    with wrong pairs in the fit: {wrong_hits}/{len(test_idx)}")
        assert wrong_hits <= 4

    return results


# =============================================================================
# 2. CONTEXTUAL SELF-ATTENTION AS MODERN NIQQUD & EGYPTIAN DETERMINATIVES
# =============================================================================
def verify_attention_disambiguation():
    print("\n" + "=" * 78)
    print("[2] A HAND-BUILT MIXING STEP SHAPED LIKE ATTENTION (no learned weights)")
    print("=" * 78)
    # 3 orthogonal ground-truth senses in R^6:
    #   Hebrew ספר: Sense 0 = sefer (book), Sense 1 = sapar (barber), Sense 2 = safar (counted)
    senses = np.zeros((3, 6))
    senses[0, 0:2] = [1.0, 0.0]
    senses[1, 2:4] = [1.0, 0.0]
    senses[2, 4:6] = [1.0, 0.0]

    # Layer 0 unvoweled token embedding = exact 3-way semantic superposition!
    h = np.mean(senses, axis=0)
    h = h / np.linalg.norm(h)

    # Context tokens for "I read a book in the library" (3 keys pointing strongly toward Sense 0 + 1 neutral token)
    ctx_vecs = np.array([
        [0.95, 0.25, 0.05, 0.00, 0.05, 0.00],  # "read" (קראתי)
        [0.92, -0.20, 0.00, 0.10, 0.10, 0.00], # "pages" (דפים)
        [0.96, 0.10, 0.05, 0.05, 0.00, 0.00],  # "library" (ספריה)
        [0.10, 0.60, 0.10, 0.60, 0.10, 0.50],  # neutral function word "in the" (ב)
    ])
    ctx_vecs = normalize_rows(ctx_vecs)

    def sense_posterior(vec, temp=0.16):
        logits = (senses @ vec) / temp
        logits -= np.max(logits)
        p = np.exp(logits)
        p /= np.sum(p)
        H = -float(np.sum(p * np.log2(np.maximum(1e-12, p))))
        return p, H

    p0, H0 = sense_posterior(h)
    print(f"  Layer 0 (Unvoweled ספר superposition): P(book)={100*p0[0]:5.1f}%, P(barber)={100*p0[1]:5.1f}%, P(counted)={100*p0[2]:5.1f}%  |  H = {H0:.3f} bits")

    # 6-layer residual self-attention refinement
    for layer in range(1, 7):
        # Query = h, Keys = Values = [h, ctx_0, ctx_1, ctx_2, ctx_3]
        KV = np.vstack([h[None, :], ctx_vecs])
        scores = (KV @ h) * 3.2
        scores -= np.max(scores)
        attn = np.exp(scores)
        attn /= np.sum(attn)
        delta = attn @ KV
        h = h + 0.85 * delta
        h = h / np.linalg.norm(h)
        pL, HL = sense_posterior(h)
        print(f"  Layer {layer} (Post Self-Attention)       : P(book)={100*pL[0]:5.1f}%, P(barber)={100*pL[1]:5.1f}%, P(counted)={100*pL[2]:5.1f}%  |  H = {HL:.3f} bits")

    assert H0 > 1.58 and HL < 0.16 and pL[0] > 0.97

    # Control: three copies of a context that favours no sense
    h = normalize_rows(np.mean(senses, axis=0)[None, :])[0]
    blank = normalize_rows(np.tile([0.1, 0.6, 0.1, 0.6, 0.1, 0.6], (3, 1)))
    for _ in range(6):
        KV = np.vstack([h[None, :], blank])
        w = np.exp((KV @ h) * 3.2)
        h = normalize_rows((h + 0.85 * (w / w.sum()) @ KV)[None, :])[0]
    H_blank = sense_posterior(h)[1]
    print(f"  With an empty context after 6 steps: H = {H_blank:.3f} bits (no sense chosen)")
    assert H_blank > 1.58
    print(f"  Entropy collapsed: {H0:.3f} bits -> {HL:.3f} bits ({100*(1 - HL/H0):.1f}% below the starting entropy; the context vectors were placed at that sense)")
    return {"H0": H0, "HL": HL, "p_final": float(pL[0])}


# =============================================================================
# 3. MORPHOLOGICAL VECTOR ARITHMETIC & EXACT ZIPF -> NEURAL SCALING LAW
# =============================================================================
def verify_morphology_and_zipf_scaling():
    print("\n" + "=" * 78)
    print("[3] AN OFFSET PUT IN BY HAND, AND THE TAIL OF A ZIPF SERIES")
    print("=" * 78)
    rng = np.random.default_rng(108)
    d = 16

    # Semitic 3-root base vectors + shared Hif'il causative displacement vector
    v_caus = normalize_rows(rng.standard_normal((1, d)))[0] * 0.65
    roots = normalize_rows(rng.standard_normal((4, d)))  # k-t-v, z-k-r, sh-l-m, q-d-sh
    paal = normalize_rows(roots + 0.04 * rng.standard_normal((4, d)))
    hifil = normalize_rows(roots + v_caus[None, :] + 0.04 * rng.standard_normal((4, d)))

    # Analogy test: hifil[0] - paal[0] + paal[k] ~= hifil[k]  ("dictate - write + remember = remind"!)
    pred_vec = normalize_rows((hifil[0] - paal[0] + paal[1:]) )
    cos_analogies = [float(np.dot(pred_vec[i], hifil[i + 1])) for i in range(3)]
    mean_ana_cos = float(np.mean(cos_analogies))
    print(f"  Synthetic vectors with one shared offset added: mean analogy cosine = {mean_ana_cos:.4f} (built in)")
    assert mean_ana_cos > 0.95

    # Tail of a Zipf series. Reading it as a model's excess loss is an assumption.
    # p_k ~ k^(-alpha), excess loss L(N) - L_inf = sum_{k=N+1}^K p_k ~ N^(-(alpha - 1))
    K_tot = 120_000
    ks = np.arange(1, K_tot + 1, dtype=float)
    print("\n  Tail sum_{k>N} k^-alpha ~ N^-beta with beta = alpha - 1 (alpha chosen, not measured):")
    for alpha in [1.28, 1.35, 1.50]:
        weights = ks ** (-alpha)
        weights /= np.sum(weights)
        # Tail cumulative loss sum_{k > N} p_k
        tail_cum = np.cumsum(weights[::-1])[::-1]
        Ns = np.array([20, 50, 100, 250, 500, 1000, 2500, 5000], dtype=int)
        # Exact tail past N (subtracting finite-K floor tail_cum[K-1] isn't needed; use exact infinite tail via Hurwitz remainder!)
        # Add exact continuous tail beyond K_tot: int_{K_tot+0.5}^inf k^(-alpha) dk / Z
        Z_inf = float(np.sum(ks ** (-alpha)) + ((K_tot + 0.5) ** (1.0 - alpha)) / (alpha - 1.0))
        rem_tail = ((K_tot + 0.5) ** (1.0 - alpha)) / (alpha - 1.0)
        Ls = np.array([(np.sum(ks[N:] ** (-alpha)) + rem_tail) / Z_inf for N in Ns])

        slope, inter = np.polyfit(np.log(Ns), np.log(Ls), 1)
        emp_beta = -float(slope)
        th_beta = alpha - 1.0
        pred = slope * np.log(Ns) + inter
        r2 = 1.0 - float(np.sum((np.log(Ls) - pred) ** 2) / np.sum((np.log(Ls) - np.mean(np.log(Ls))) ** 2))
        rel_err = abs(emp_beta - th_beta) / th_beta
        print(f"    Zipf alpha = {alpha:.2f}  -->  Theory beta = {th_beta:.3f}  |  Fitted beta = {emp_beta:.4f} (err = {100*rel_err:.2f}%, R^2 = {r2:.6f})")
        assert rel_err < 0.02 and r2 > 0.999

    return {"mean_ana_cos": mean_ana_cos}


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
const names = ['procLang', 'procAngleDeg', 'procAngles', 'genNoise', 'mispair', 'drawProcrustes', 'procOut', 'runAttentionLayers', 'drawZipfScale', 'zipfOut'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const out = { proc: {}, attn: [], blank: x.runAttentionLayers(-1)[6].H };
el('slProcT').value = '100';
for (const lang of ['hebrew', 'greek', 'latin']) {
  x.procLang = lang; x.procAngleDeg = x.procAngles[lang]; x.genNoise();
  x.mispair = false; x.drawProcrustes(); const good = x.procOut;
  x.mispair = true; x.drawProcrustes(); const bad = x.procOut;
  out.proc[lang] = [good.hits, good.phi, good.meanCos, bad.hits];
}
for (let t = 0; t < 3; t++) out.attn.push(x.runAttentionLayers(t)[6].H);
out.zipf = [];
for (const a of ['1.15', '1.35', '1.75']) { el('slZsAlpha').value = a; x.drawZipfScale(); out.zipf.push([x.zipfOut.betaFit, x.zipfOut.r2]); }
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


def verify_page(attn):
    print("\n" + "=" * 78)
    print("[4] THE PAGE'S OWN CODE")
    print("=" * 78)
    html, page = run_page("llm_semantic_viz.html")
    for gone in ["0.991", "Platonic", "R²=0.9999", "Closing the Circle", "Chinchilla scaling exponent", "Modern Niqqud"]:
        assert gone not in html, gone
    assert 'id="labAbout"' in html
    if page is None:
        return
    angles = []
    for lang, (hits, phi, cos, bad) in page["proc"].items():
        assert hits == 8 and bad <= 4 and cos > 0.99, (lang, hits, bad)
        angles.append(round(math.degrees(phi)))
        print(f"  {lang:7s}: fitted angle {math.degrees(phi):7.1f} deg, {hits}/8 held out; with wrong pairs {bad}/8")
    assert len(set(angles)) == 3  # the three label sets are three different clouds
    drop = [100 * (1 - h / math.log2(3)) for h in page["attn"]]
    assert all(93 < d < 96 for d in drop) and page["blank"] > 1.58
    assert abs(page["attn"][0] - attn["HL"]) < 0.02
    print(f"  mixing: entropy falls by {min(drop):.1f}-{max(drop):.1f}%; empty context stays at {page['blank']:.3f} bits")
    assert abs(page["zipf"][1][0] - 0.35) < 0.005 and min(r for _, r in page["zipf"]) > 0.999
    print("  tail slopes at alpha = 1.15, 1.35, 1.75: " + ", ".join(f"{b:.3f}" for b, _ in page["zipf"]))


def main():
    verify_procrustes_alignment()
    attn = verify_attention_disambiguation()
    verify_morphology_and_zipf_scaling()
    verify_page(attn)
    print("\n" + "=" * 78)
    print("ALL LAB #67 LLM SEMANTIC MANIFOLD, PROCRUSTES & ZIPF-SCALING CHECKS PASSED")
    print("=" * 78)


if __name__ == "__main__":
    main()

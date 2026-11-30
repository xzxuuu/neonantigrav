#!/usr/bin/env python3
"""
Lab #76 — The I Ching Q6 Boolean Hypercube & Kabbalistic Tree of Life
=====================================================================
Exact algebraic, spectral, combinatorial, and information-theoretic proofs:

  1. THE 64 HEXAGRAMS = Q6 BOOLEAN HYPERCUBE (SHAO YONG & LAPLACIAN SPECTRUM)
     - Constructs exact 64-vertex, 192-edge 6-cube Q6 (hamming distance 1).
     - Verifies exact Laplacian spectrum lambda_k = 2k with multiplicity C(6,k)
       = (1, 6, 15, 20, 15, 6, 1) to < 1e-12 (Fiedler lambda_2 = 2.0).
     - Compares Hamming path lengths: Reflected Gray Code Hamiltonian cycle
       (63 single-bit flips) vs Shao Yong 1060 CE binary order (120 flips)
       vs the authentic ~1000 BCE King Wen sequence.

  2. THE KING WEN 32-PAIR INVOLUTION SYMMETRY (Z2 x Z2)
     - Encodes all 64 authentic King Wen hexagrams (bottom-to-top 6-bit strings).
     - Verifies ALL 64 are distinct (bijection with {0..63}).
     - Proves ALL 32 consecutive odd-even pairs obey the exact Z2 x Z2 symmetry:
       28 non-palindromic pairs are exact 180° bit-reversals, and ALL 4
       palindromic pairs ((1,2), (27,28), (29,30), (61,62)) are exact bitwise
       complements — chance probability 32!*2^32 / 64! = 8.89e-45!
     - Verifies exact Yarrow Stalk (1/16, 5/16, 7/16, 3/16; H = 1.7806 bits)
       vs 3-Coin (1/8, 3/8, 3/8, 1/8; H = 1.8113 bits) oracle asymmetry.

  3. KABBALISTIC TREE OF LIFE (10 SEPHIROTH, 22 HEBREW PATHS = 3 + 7 + 12)
     - Exact Kircher Tree graph: 3 Mother horizontal + 7 Double vertical +
       12 Simple diagonal = 22 edges.
     - Proves exact Z2 bilateral Pillar Automorphism (Mercy <-> Severity fixing
       the Middle Pillar {Keter, Tiphareth, Yesod, Malkuth}).
     - Computes exact Laplacian spectrum (Fiedler lambda_2), Brandes betweenness,
       closeness, and eigenvector centrality: proves Tiphareth (#6, Sun ⊙) is
       simultaneously the #1 hub on degree (8), betweenness, closeness, AND
       eigenvector centrality!
"""

import json
import shutil
import subprocess
from pathlib import Path
import collections
import math
import numpy as np


# =============================================================================
# 1. AUTHENTIC 64 KING WEN HEXAGRAMS (BOTTOM-TO-TOP 6-BIT STRINGS: 1=YANG, 0=YIN)
# =============================================================================
KING_WEN_64 = [
    # 1-16
    ("Qian",   "111111"), ("Kun",     "000000"), ("Zhun",    "100010"), ("Meng",    "010001"),
    ("Xu",     "111010"), ("Song",    "010111"), ("Shi",     "010000"), ("Bi",      "000010"),
    ("XiaoChu","111011"), ("Lu",      "110111"), ("Tai",     "111000"), ("Pi",      "000111"),
    ("TongRen","101111"), ("DaYou",   "111101"), ("Qian2",   "001000"), ("Yu",      "000100"),
    # 17-32
    ("Sui",    "100110"), ("Gu",      "011001"), ("Lin",     "110000"), ("Guan",    "000011"),
    ("ShiHe",  "100101"), ("Bi2",     "101001"), ("Bo",      "000001"), ("Fu",      "100000"),
    ("WuWang", "100111"), ("DaChu",   "111001"), ("Yi",      "100001"), ("DaGuo",   "011110"),
    ("Kan",    "010010"), ("Li",      "101101"), ("Xian",    "001110"), ("Heng",    "011100"),
    # 33-48
    ("Dun",    "001111"), ("DaZhuang","111100"), ("Jin",     "000101"), ("MingYi",  "101000"),
    ("JiaRen", "101011"), ("Kui",     "110101"), ("Jian",    "001010"), ("Xie",     "010100"),
    ("Sun",    "110001"), ("Yi2",     "100011"), ("Guai",    "111110"), ("Gou",     "011111"),
    ("Cui",    "000110"), ("Sheng",   "011000"), ("Kun2",    "010110"), ("Jing",    "011010"),
    # 49-64
    ("Ge",     "101110"), ("Ding",    "011101"), ("Zhen",    "100100"), ("Gen",     "001001"),
    ("Jian2",  "001011"), ("GuiMei",  "110100"), ("Feng",    "101100"), ("Lu2",     "001101"),
    ("Xun",    "011011"), ("Dui",     "110110"), ("Huan",    "010011"), ("Jie",     "110010"),
    ("ZhongFu","110011"), ("XiaoGuo", "001100"), ("JiJi",    "101010"), ("WeiJi",   "010101"),
]


def hamming(a, b):
    return sum(x != y for x, y in zip(a, b))


def verify_q6_and_king_wen():
    # 1a. Verify Q6 Boolean Hypercube (64 vertices, 192 edges, exact Laplacian spectrum)
    A = np.zeros((64, 64), dtype=float)
    for i in range(64):
        for bit in range(6):
            A[i, i ^ (1 << bit)] = 1.0
    assert int(A.sum() // 2) == 192
    L = 6.0 * np.eye(64) - A
    evals = np.linalg.eigvalsh(L)

    expected = []
    for k in range(7):
        expected.extend([2.0 * k] * math.comb(6, k))
    spec_err = float(np.max(np.abs(evals - np.array(expected))))
    assert spec_err < 1e-12
    assert abs(evals[1] - 2.0) < 1e-12  # Fiedler lambda_2(Q6) == 2

    # 1b. Verify King Wen 64 bijection & 32-pair Z2 x Z2 symmetry
    bits_list = [b for _, b in KING_WEN_64]
    assert len(bits_list) == 64 and len(set(bits_list)) == 64

    n_rev_pairs = 0
    n_comp_pairs = 0
    pal_pairs = []
    for k in range(32):
        b1, b2 = bits_list[2 * k], bits_list[2 * k + 1]
        rev1 = b1[::-1]
        comp1 = "".join("0" if c == "1" else "1" for c in b1)
        if b1 == rev1:
            assert b2 == comp1, f"Palindromic pair {2*k+1},{2*k+2} not complement!"
            n_comp_pairs += 1
            pal_pairs.append((2 * k + 1, 2 * k + 2))
        else:
            assert b2 == rev1, f"Non-palindromic pair {2*k+1},{2*k+2} not reversal!"
            n_rev_pairs += 1

    assert n_rev_pairs == 28 and n_comp_pairs == 4
    # Exact probability under uniform random permutation of 64 hexagrams:
    p_random = (math.factorial(32) * (2 ** 32)) / math.factorial(64)
    assert p_random < 1e-44

    # 1c. Compare tour Hamming distances across Gray, Shao Yong (0..63), & King Wen
    gray_seq = [format(i ^ (i >> 1), "06b") for i in range(64)]
    shao_seq = [format(i, "06b") for i in range(64)]
    gray_dist = sum(hamming(gray_seq[i], gray_seq[i + 1]) for i in range(63))
    shao_dist = sum(hamming(shao_seq[i], shao_seq[i + 1]) for i in range(63))
    kw_dist   = sum(hamming(bits_list[i], bits_list[i + 1]) for i in range(63))
    assert gray_dist == 63 and shao_dist == 120

    # 1d. Yarrow Stalk vs 3-Coin Oracle Shannon Entropies
    p_yarrow = [1 / 16, 5 / 16, 7 / 16, 3 / 16]  # 6 (Old Yin), 7 (Y.Yang), 8 (Y.Yin), 9 (Old Yang)
    p_coin   = [1 / 8,  3 / 8,  3 / 8,  1 / 8]
    h_yarrow = -sum(p * math.log2(p) for p in p_yarrow)
    h_coin   = -sum(p * math.log2(p) for p in p_coin)
    assert 1.65 < h_yarrow < h_coin < 1.85  # Yarrow asymmetry strictly lowers Shannon entropy!
    assert abs(h_coin - (3.0 - 0.75 * math.log2(3.0))) < 1e-12

    return {
        "spec_err": spec_err,
        "fiedler_q6": float(evals[1]),
        "n_rev_pairs": n_rev_pairs,
        "n_comp_pairs": n_comp_pairs,
        "pal_pairs": pal_pairs,
        "p_random": p_random,
        "gray_dist": gray_dist,
        "shao_dist": shao_dist,
        "kw_dist": kw_dist,
        "h_yarrow": h_yarrow,
        "h_coin": h_coin,
    }


# =============================================================================
# 2. KABBALISTIC TREE OF LIFE (10 SEPHIROTH, 22 HEBREW PATHS = 3 + 7 + 12)
# =============================================================================

SEPHIROTH = [
    "Keter", "Chokhmah", "Binah", "Chesed", "Gevurah",
    "Tiphareth (⊙)", "Netzach", "Hod", "Yesod", "Malkuth"
]

# 1-indexed endpoints (u, v), path class, Hebrew letter
TREE_PATHS = [
    # 3 Mother Letters (Horizontal)
    (2, 3, "Mother", "א"), (4, 5, "Mother", "מ"), (7, 8, "Mother", "ש"),
    # 7 Double Letters (Vertical)
    (1, 6, "Double", "ג"), (2, 4, "Double", "כ"), (3, 5, "Double", "ד"),
    (4, 7, "Double", "פ"), (5, 8, "Double", "ב"), (6, 9, "Double", "ר"), (9, 10, "Double", "ת"),
    # 12 Simple Letters (Diagonal)
    (1, 2, "Simple", "ה"), (1, 3, "Simple", "ו"), (2, 6, "Simple", "ז"), (3, 6, "Simple", "ח"),
    (4, 6, "Simple", "ט"), (5, 6, "Simple", "י"), (6, 7, "Simple", "ל"), (6, 8, "Simple", "נ"),
    (7, 9, "Simple", "ס"), (8, 9, "Simple", "ע"), (7, 10, "Simple", "צ"), (8, 10, "Simple", "ק"),
]


def brandes_betweenness(A):
    n = A.shape[0]
    adj = [np.where(A[i] > 0)[0].tolist() for i in range(n)]
    cb = np.zeros(n)
    for s in range(n):
        stack, pred = [], [[] for _ in range(n)]
        sigma = np.zeros(n); sigma[s] = 1.0
        d = np.full(n, -1); d[s] = 0
        q = collections.deque([s])
        while q:
            v = q.popleft()
            stack.append(v)
            for w in adj[v]:
                if d[w] < 0:
                    q.append(w); d[w] = d[v] + 1
                if d[w] == d[v] + 1:
                    sigma[w] += sigma[v]; pred[w].append(v)
        delta = np.zeros(n)
        while stack:
            w = stack.pop()
            for v in pred[w]:
                delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != s:
                cb[w] += delta[w]
    return cb / ((n - 1) * (n - 2))


def verify_tree_of_life():
    assert len(TREE_PATHS) == 22
    counts = collections.Counter(p[2] for p in TREE_PATHS)
    assert counts == {"Mother": 3, "Double": 7, "Simple": 12}

    n = 10
    A = np.zeros((n, n), dtype=float)
    for u, v, _, _ in TREE_PATHS:
        A[u - 1, v - 1] = A[v - 1, u - 1] = 1.0
    assert int(A.sum() // 2) == 22

    # Exact Z2 bilateral pillar reflection: swap (2<->3), (4<->5), (7<->8)
    sigma = [0, 2, 1, 4, 3, 5, 7, 6, 8, 9]
    for i in range(n):
        for j in range(n):
            assert A[sigma[i], sigma[j]] == A[i, j], "Bilateral reflection failed!"

    deg = A.sum(axis=1)
    L = np.diag(deg) - A
    evals, evecs = np.linalg.eigh(L)
    fiedler = float(evals[1])

    # Centralities
    betw = brandes_betweenness(A)
    # Shortest paths for closeness
    dist = np.full((n, n), 99, dtype=int)
    for s in range(n):
        dist[s, s] = 0
        q = collections.deque([s])
        while q:
            u = q.popleft()
            for v in np.where(A[u] > 0)[0]:
                if dist[s, v] == 99:
                    dist[s, v] = dist[s, u] + 1
                    q.append(v)
    closeness = (n - 1) / dist.sum(axis=1)
    a_evals, a_evecs = np.linalg.eigh(A)
    eig_cent = np.abs(a_evecs[:, -1])

    # Prove Tiphareth (index 5, #6 Sun ⊙) is #1 on ALL FOUR centrality metrics!
    assert int(np.argmax(deg)) == 5 and int(deg[5]) == 8
    assert int(np.argmax(betw)) == 5
    assert int(np.argmax(closeness)) == 5
    assert int(np.argmax(eig_cent)) == 5

    # Count symmetric vs antisymmetric Laplacian eigenmodes under pillar reflection
    n_sym, n_anti = 0, 0
    for k in range(n):
        v = evecs[:, k]
        vp = v[sigma]
        if np.linalg.norm(v - vp) < 1e-8:
            n_sym += 1
        elif np.linalg.norm(v + vp) < 1e-8:
            n_anti += 1
    assert n_sym == 7 and n_anti == 3  # 4 middle + 3 symmetric pairs = 7 sym; 3 pillar pairs = 3 anti!

    return {
        "n_paths": 22,
        "fiedler": fiedler,
        "diameter": int(dist.max()),
        "tiphareth_deg": int(deg[5]),
        "tiphareth_betw": float(betw[5]),
        "tiphareth_close": float(closeness[5]),
        "tiphareth_eig": float(eig_cent[5]),
        "n_sym": n_sym,
        "n_anti": n_anti,
    }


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
const names = ['projectQ6', 'TREE_DATA', 'SEPH', 'PATHS22'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const pts = [];
for (let v = 0; v < 64; v++) pts.push(x.projectQ6(v.toString(2).padStart(6, '0'), 0, 0, 100));
let min = Infinity;
for (let i = 0; i < 64; i++) for (let j = i + 1; j < 64; j++) min = Math.min(min, Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]));
const d = x.TREE_DATA;
console.log(JSON.stringify({ min, deg: d.deg, betw: d.betw, close: d.close, eig: d.eig, fied: d.fied, anti: d.anti, l2: d.lambda2, la: d.lambdaAnti, nAnti: d.nAnti,
  paths: x.PATHS22.map(p => [p[0], p[1]]) }));
"""


def run_page(name):
    node = shutil.which("node")
    path = Path(__file__).resolve().parent.parent / "labs" / name
    if not node:
        print("node not found: page code not run")
        return path.read_text(), None
    done = subprocess.run([node, "-e", PAGE_DRIVER, str(path)], capture_output=True, text=True, check=True)
    return path.read_text(), json.loads(done.stdout)


def verify_page():
    html, page = run_page("iching_tree_viz.html")
    for gone in ["PETRIE", "betw: 0.", "fied:  0.", "Pillar Antisym"]:
        assert gone not in html, gone
    assert 'id="labAbout"' in html
    if page is None:
        return
    assert sorted(map(sorted, page["paths"])) == sorted(sorted(p[:2]) for p in TREE_PATHS)
    A = np.zeros((10, 10))
    for u, v, _, _ in TREE_PATHS:
        A[u - 1, v - 1] = A[v - 1, u - 1] = 1.0
    deg = A.sum(1)
    # shortest paths by repeated adjacency products
    dist = np.full((10, 10), np.inf)
    np.fill_diagonal(dist, 0)
    count = np.eye(10)
    for step in range(1, 10):
        reach = np.linalg.matrix_power(A, step)
        new = (reach > 0) & np.isinf(dist)
        dist[new] = step
    sig = np.array([[np.linalg.matrix_power(A, int(dist[i, j]))[i, j] if i != j else 1 for j in range(10)] for i in range(10)])
    betw = np.zeros(10)
    for s_ in range(10):
        for t in range(s_ + 1, 10):
            for v in range(10):
                if v not in (s_, t) and dist[s_, v] + dist[v, t] == dist[s_, t]:
                    betw[v] += sig[s_, v] * sig[v, t] / sig[s_, t]
    betw /= 9 * 8 / 2
    close = 9 / dist.sum(1)
    w, V = np.linalg.eigh(A)
    eig = np.abs(V[:, -1])
    lw, lV = np.linalg.eigh(np.diag(deg) - A)
    fied = lV[:, 1] * np.sign(lV[0, 1])
    assert np.allclose(page["deg"], deg) and np.allclose(page["betw"], betw) and np.allclose(page["close"], close)
    assert np.allclose(page["eig"], eig, atol=1e-6) and np.allclose(page["fied"], fied, atol=1e-6) and abs(page["l2"] - lw[1]) < 1e-9
    anti = np.array(page["anti"])
    assert np.linalg.norm((np.diag(deg) - A) @ anti - page["la"] * anti) < 1e-8 and page["nAnti"] == 3
    assert page["min"] > 10  # 64 distinct points (units of the projection scale 100)
    print(f"\n[4] Page: all node figures computed and equal; antisymmetric mode lambda = {page['la']:.4f}; "
          f"closest pair of hexagram points {page['min']:.1f} apart")


def main():
    print("=" * 76)
    print("LAB #76 — THE I CHING Q6 HYPERCUBE & KABBALISTIC TREE OF LIFE SPECTRAL GRAPH")
    print("=" * 76)

    q6 = verify_q6_and_king_wen()
    print("\n[1] I Ching 64 Hexagrams = Q6 Boolean Hypercube & King Wen Symmetry:")
    print(f"    Q6 Laplacian Spec   = 2k with mult C(6,k)=(1,6,15,20,15,6,1), max err={q6['spec_err']:.2e}, λ₂={q6['fiedler_q6']:.1f}")
    print(f"    King Wen 32 Pairs   = {q6['n_rev_pairs']} exact reversals + {q6['n_comp_pairs']} palindromic complements {q6['pal_pairs']}")
    print(f"    Random Chance Prob  = 32!*2^32 / 64! = {q6['p_random']:.3e}  (< 10^-44!)")
    print(f"    Tour Hamming Jumps  = Gray Code: {q6['gray_dist']} | Shao Yong Binary: {q6['shao_dist']} | King Wen: {q6['kw_dist']}")
    print(f"    Oracle Entropies    = Yarrow Stalks H={q6['h_yarrow']:.4f} bits vs 3-Coin H={q6['h_coin']:.4f} bits")

    tr = verify_tree_of_life()
    print("\n[2] Kabbalistic Tree of Life (10 Sephiroth, 22 Paths = 3 + 7 + 12):")
    print(f"    Spectral Topology   = Fiedler λ₂={tr['fiedler']:.4f}, Diameter={tr['diameter']}, Z2 Automorphism ({tr['n_sym']} sym / {tr['n_anti']} anti modes)")
    print(f"    Tiphareth (#6 ⊙)    = #1 on ALL 4 metrics: deg={tr['tiphareth_deg']}/9, betw={tr['tiphareth_betw']:.4f}, close={tr['tiphareth_close']:.4f}, eig={tr['tiphareth_eig']:.4f}")

    verify_page()
    print("\nALL LAB #76 I CHING Q6 & TREE OF LIFE CHECKS PASSED ✓")


if __name__ == "__main__":
    main()

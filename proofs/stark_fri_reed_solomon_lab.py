#!/usr/bin/env python3
"""
Lab #90 — STARKs, FRI Low-Degree Testing & Reed-Solomon Polynomials
===================================================================
Exact finite-field verification over the Fermat prime field F_p (p = 65537 = 2^16 + 1,
primitive root g = 3):
  1. AIR Arithmetization (8-step Fibonacci-Square trace a_{t+2} = a_{t+1}^2 + a_t^2 mod p):
     - Exact NTT interpolation on multiplicative subgroup H (|H| = 8) gives trace polynomial
       P(x) of degree <= 7.
     - Honest trace constraint C(x) = P(w^2 x) - P(w x)^2 - P(x)^2 divides cleanly by
       vanishing polynomial Z(x) = prod_{k=0}^5 (x - w^k) with EXACT remainder R(x) == 0,
       yielding low-degree quotient Q(x) of degree <= 8!
     - Tampering a SINGLE trace cell (a_4 -> a_4 + 1) makes C(x) mod Z(x) != 0, exploding
       the coset quotient degree from 8 to 63 (full domain degree)!
  2. Reed-Solomon Blowup (8x, |D| = 64) & Merkle Commitment:
     - Verifies exact Reed-Solomon minimum Hamming distance d_H >= N - deg(P) = 57/64 (89.1%)
       and single-fault amplification (>= 56/64 domain evaluations altered = 87.5%!).
     - Verifies SHA-256 Merkle tree commitment & log2(64) = 6-sibling authentication paths.
  3. FRI (Fast Reed-Solomon IOP of Proximity) Split-and-Fold Cascade:
     - Folds 64 -> 32 -> 16 -> 8 -> 4 domain evaluations (degree 8 -> 4 -> 2 -> 1 -> 0) via
       f_{r+1}(x^2) = (f_r(x)+f_r(-x))/2 + alpha_r*(f_r(x)-f_r(-x))/(2x).
     - Honest Q(x) collapses to a SINGLE CONSTANT across all 4 terminal points (0 variance)
       (the fold/line identity holds for ANY word, so it
       is not a test); tampered Q_fake(x) stays non-constant (REJECTED!).
  4. Where the guarantees stop: four folds to a constant accept every degree up to 15,
     not only 8; and a degree-63 word built for one known first challenge passes.  With
     challenges drawn from F_65537 that is a chance of about 1 in 65536 per draw,
     whatever the number of queries, so (1/rho)^q is not the soundness of this toy.
  5. The page's code agrees with this script on the folds and on both test words.

This is not a proof system: no commitment is checked against queries, nothing is
zero-knowledge, and no published FRI soundness theorem is tested.
"""

import hashlib
import math
import random
import json
import shutil
import subprocess
from pathlib import Path

P = 65537  # Fermat prime F_4 = 2^16 + 1
G = 3      # Primitive root of F_65537^* (order = 65536 = 2^16)


def mod_inv(a: int) -> int:
    return pow(a % P, P - 2, P)


def poly_trim(c):
    c = [x % P for x in c]
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    return c


def poly_deg(c) -> int:
    c = poly_trim(c)
    if len(c) == 1 and c[0] == 0:
        return -1
    return len(c) - 1


def poly_eval(c, x: int) -> int:
    acc = 0
    for coeff in reversed(c):
        acc = (acc * x + coeff) % P
    return acc


def poly_mul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        for j, bj in enumerate(b):
            out[i + j] = (out[i + j] + ai * bj) % P
    return poly_trim(out)


def poly_add(a, b):
    n = max(len(a), len(b))
    out = [0] * n
    for i in range(n):
        va = a[i] if i < len(a) else 0
        vb = b[i] if i < len(b) else 0
        out[i] = (va + vb) % P
    return poly_trim(out)


def poly_sub(a, b):
    n = max(len(a), len(b))
    out = [0] * n
    for i in range(n):
        va = a[i] if i < len(a) else 0
        vb = b[i] if i < len(b) else 0
        out[i] = (va - vb) % P
    return poly_trim(out)


def poly_divmod(num, den):
    num = poly_trim(num)
    den = poly_trim(den)
    d_den = poly_deg(den)
    assert d_den >= 0, "Division by zero polynomial"
    rem = list(num)
    d_num = poly_deg(rem)
    if d_num < d_den:
        return [0], rem
    q = [0] * (d_num - d_den + 1)
    inv_lead = mod_inv(den[-1])
    for shift in range(d_num - d_den, -1, -1):
        coeff = (rem[shift + d_den] * inv_lead) % P
        q[shift] = coeff
        if coeff != 0:
            for j in range(d_den + 1):
                rem[shift + j] = (rem[shift + j] - coeff * den[j]) % P
    return poly_trim(q), poly_trim(rem)


def poly_scale_x(c, factor: int):
    """Return polynomial P(factor * x)."""
    out = []
    f_pow = 1
    for coeff in c:
        out.append((coeff * f_pow) % P)
        f_pow = (f_pow * factor) % P
    return poly_trim(out)


def ntt(vals, omega: int, invert: bool = False):
    """Exact Radix-2 Cooley-Tukey Number Theoretic Transform over F_65537."""
    n = len(vals)
    assert (n & (n - 1)) == 0, "NTT length must be power of 2"
    a = [v % P for v in vals]
    # Bit-reversal permutation
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    w_root = mod_inv(omega) if invert else omega
    length = 2
    while length <= n:
        wlen = pow(w_root, n // length, P)
        half = length // 2
        for i in range(0, n, length):
            w = 1
            for k in range(half):
                u = a[i + k]
                v = (a[i + k + half] * w) % P
                a[i + k] = (u + v) % P
                a[i + k + half] = (u - v) % P
                w = (w * wlen) % P
        length <<= 1
    if invert:
        inv_n = mod_inv(n)
        a = [(x * inv_n) % P for x in a]
    return a


def coset_eval(coeffs, coset_shift: int, omega_d: int, n_dom: int):
    """Evaluate polynomial on shifted coset D = {coset_shift * omega_d^i} via NTT."""
    shifted = poly_scale_x(coeffs, coset_shift)
    padded = shifted + [0] * (n_dom - len(shifted))
    return ntt(padded, omega_d, invert=False)


def coset_interpolate(evals, coset_shift: int, omega_d: int):
    """Exact inverse coset NTT: recover polynomial coefficients from evaluations on coset D."""
    shifted_coeffs = ntt(evals, omega_d, invert=True)
    return poly_scale_x(shifted_coeffs, mod_inv(coset_shift))


def merkle_build(leaves_ints):
    """Build SHA-256 binary Merkle tree over integer evaluations."""
    level = [hashlib.sha256(f"leaf:{i}:{v}".encode()).digest() for i, v in enumerate(leaves_ints)]
    levels = [level]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            nxt.append(hashlib.sha256(b"node:" + level[i] + level[i + 1]).digest())
        level = nxt
        levels.append(level)
    return levels


def merkle_proof(levels, idx: int):
    path = []
    cur = idx
    for lvl in levels[:-1]:
        sib = cur ^ 1
        path.append((sib & 1, lvl[sib]))  # (is_right_sibling, hash)
        cur >>= 1
    return path


def merkle_verify(root: bytes, idx: int, val: int, path) -> bool:
    h = hashlib.sha256(f"leaf:{idx}:{val}".encode()).digest()
    for is_right_sib, sib_hash in path:
        if is_right_sib:
            h = hashlib.sha256(b"node:" + h + sib_hash).digest()
        else:
            h = hashlib.sha256(b"node:" + sib_hash + h).digest()
    return h == root


def fri_fold_round(domain, evals, alpha: int):
    """
    One exact FRI split-and-fold halving round on symmetric domain D where
    D[i + half] == -D[i] (mod P).
    Returns (next_domain, next_evals, consistency_checks_passed).
    """
    n = len(domain)
    half = n // 2
    inv2 = mod_inv(2)
    next_dom = []
    next_evals = []
    checks_ok = 0
    for i in range(half):
        x = domain[i]
        neg_x = domain[i + half]
        assert (x + neg_x) % P == 0, "FRI domain must pair x with -x"
        fx = evals[i]
        fnx = evals[i + half]
        f_even = ((fx + fnx) * inv2) % P
        f_odd = ((fx - fnx) * inv2 * mod_inv(x)) % P
        folded = (f_even + alpha * f_odd) % P
        # Collinearity verification: line through (x, fx) and (-x, fnx) evaluated at alpha equals folded!
        # L(alpha) = fx*(alpha - (-x))/(2x) + fnx*(alpha - x)/(-2x) == f_even + alpha * f_odd
        line_val = (
            fx * ((alpha + x) % P) * mod_inv((2 * x) % P)
            + fnx * ((alpha - x) % P) * mod_inv((-2 * x) % P)
        ) % P
        if line_val == folded:
            checks_ok += 1
        next_dom.append((x * x) % P)
        next_evals.append(folded)
    return next_dom, next_evals, checks_ok


def run_all_verifications():
    print("=" * 74)
    print(f"LAB #90 — STARKs, FRI & REED-SOLOMON OVER FERMAT PRIME F_{P} (g = {G})")
    print("=" * 74)

    T = 8          # Trace length
    BLOWUP = 8     # Reed-Solomon blowup factor (rate rho = 1/8)
    N_DOM = T * BLOWUP  # 64-point evaluation coset D

    omega_h = pow(G, (P - 1) // T, P)      # Primitive 8th root of unity
    omega_d = pow(G, (P - 1) // N_DOM, P)  # Primitive 64th root of unity
    assert pow(omega_h, T, P) == 1 and pow(omega_h, T // 2, P) == P - 1
    assert pow(omega_d, N_DOM, P) == 1 and pow(omega_d, N_DOM // 2, P) == P - 1

    H = [pow(omega_h, i, P) for i in range(T)]
    D = [(G * pow(omega_d, i, P)) % P for i in range(N_DOM)]
    assert set(H).isdisjoint(set(D)), "Evaluation coset D must be disjoint from trace domain H"

    # ------------------------------------------------------------------
    # 1. AIR ARITHMETIZATION: FIBONACCI-SQUARE TRACE & EXACT QUOTIENT
    # ------------------------------------------------------------------
    print("\n[1] AIR ARITHMETIZATION (a_{t+2} = a_{t+1}^2 + a_t^2 mod 65537)")
    trace = [1, 1]
    for _ in range(T - 2):
        trace.append((trace[-1] ** 2 + trace[-2] ** 2) % P)
    print(f"  Honest trace (T={T}): {trace}")

    # Exact NTT interpolation on H
    P_honest = poly_trim(ntt(trace, omega_h, invert=True))
    assert all(poly_eval(P_honest, H[i]) == trace[i] for i in range(T))

    # Build constraint polynomial C(x) = P(w^2 x) - P(w x)^2 - P(x)^2
    def build_constraint(P_poly):
        p_w1 = poly_scale_x(P_poly, omega_h)
        p_w2 = poly_scale_x(P_poly, (omega_h * omega_h) % P)
        return poly_sub(poly_sub(p_w2, poly_mul(p_w1, p_w1)), poly_mul(P_poly, P_poly))

    # Transition vanishing polynomial Z(x) = prod_{k=0}^{5} (x - w^k)
    Z_poly = [1]
    for k in range(T - 2):
        Z_poly = poly_mul(Z_poly, [(-H[k]) % P, 1])
    assert poly_deg(Z_poly) == T - 2

    C_honest = build_constraint(P_honest)
    Q_honest, R_honest = poly_divmod(C_honest, Z_poly)
    assert R_honest == [0], f"Honest AIR remainder must vanish, got {R_honest}"
    deg_Q_honest = poly_deg(Q_honest)
    print(f"  Honest trace: deg(P) = {poly_deg(P_honest)}, deg(C) = {poly_deg(C_honest)}, deg(Z) = {poly_deg(Z_poly)}")
    print(f"  Exact division C(x)/Z(x): remainder = {R_honest} (EXACT ZERO!), deg(Q) = {deg_Q_honest} <= 8")

    # Tampered trace: flip a SINGLE entry a_4 -> a_4 + 1
    trace_fake = list(trace)
    trace_fake[4] = (trace_fake[4] + 1) % P
    P_fake = poly_trim(ntt(trace_fake, omega_h, invert=True))
    C_fake = build_constraint(P_fake)
    _, R_fake = poly_divmod(C_fake, Z_poly)
    assert R_fake != [0], "Tampered trace must leave nonzero remainder mod Z(x)"

    # Evaluate rational quotient Q(x) = C(x) / Z(x) on coset D (64 points)
    eval_Q_honest = [(poly_eval(C_honest, x) * mod_inv(poly_eval(Z_poly, x))) % P for x in D]
    eval_Q_fake = [(poly_eval(C_fake, x) * mod_inv(poly_eval(Z_poly, x))) % P for x in D]

    # Interpolate back over D to inspect effective Reed-Solomon degree
    interp_honest = coset_interpolate(eval_Q_honest, G, omega_d)
    interp_fake = coset_interpolate(eval_Q_fake, G, omega_d)
    deg_eval_honest = poly_deg(interp_honest)
    deg_eval_fake = poly_deg(interp_fake)
    assert interp_honest == Q_honest and deg_eval_honest == deg_Q_honest
    assert deg_eval_fake >= N_DOM - 4, f"Expected full-domain degree explosion, got {deg_eval_fake}"
    print(f"  Tampered trace (a_4 -> a_4+1): remainder != 0 -> coset quotient degree EXPLODES: {deg_eval_honest} -> {deg_eval_fake} / {N_DOM - 1}!")

    # ------------------------------------------------------------------
    # 2. REED-SOLOMON BLOWUP, HAMMING DISTANCE & MERKLE TREE COMMITMENT
    # ------------------------------------------------------------------
    print("\n[2] REED-SOLOMON BLOWUP (8x, |D|=64) & SHA-256 MERKLE COMMITMENT")
    rs_honest = coset_eval(P_honest, G, omega_d, N_DOM)
    rs_fake = coset_eval(P_fake, G, omega_d, N_DOM)
    hamming_trace = sum(1 for a, b in zip(rs_honest, rs_fake) if a != b)
    hamming_q = sum(1 for a, b in zip(eval_Q_honest, eval_Q_fake) if a != b)
    min_rs_dist = N_DOM - (T - 1)  # 64 - 7 = 57
    assert hamming_trace >= min_rs_dist, f"RS distance violation: {hamming_trace} < {min_rs_dist}"
    assert hamming_q >= N_DOM - deg_Q_honest, f"Quotient disagreement too low: {hamming_q}"

    tree = merkle_build(eval_Q_honest)
    root = tree[-1][0]
    path_len = len(merkle_proof(tree, 0))
    assert path_len == int(math.log2(N_DOM))
    verified_leaves = sum(
        1 for i in range(N_DOM) if merkle_verify(root, i, eval_Q_honest[i], merkle_proof(tree, i))
    )
    tamper_rejected = not merkle_verify(root, 17, (eval_Q_honest[17] + 1) % P, merkle_proof(tree, 17))
    assert verified_leaves == N_DOM and tamper_rejected
    print(f"  RS Trace Hamming Distance (1 mutated cell): {hamming_trace}/{N_DOM} ({100*hamming_trace/N_DOM:.1f}% >= min bound {min_rs_dist}/{N_DOM})")
    print(f"  RS Quotient Disagreement (Honest vs Fake) : {hamming_q}/{N_DOM} ({100*hamming_q/N_DOM:.1f}%)")
    print(f"  SHA-256 Merkle Tree: root = {root.hex()[:16]}..., path = {path_len} hashes, {verified_leaves}/{N_DOM} valid, tamper rejected = {tamper_rejected}")

    # ------------------------------------------------------------------
    # 3. FRI SPLIT-AND-FOLD HALVING CASCADE (64 -> 32 -> 16 -> 8 -> 4)
    # ------------------------------------------------------------------
    print("\n[3] FRI SPLIT-AND-FOLD CASCADE (4 HALVING ROUNDS: deg 8 -> 4 -> 2 -> 1 -> 0)")
    rng = random.Random(9001)
    alphas = [rng.randrange(1, P) for _ in range(4)]

    dom_h, ev_h = list(D), list(eval_Q_honest)
    dom_f, ev_f = list(D), list(eval_Q_fake)
    total_checks = 0
    total_passed = 0
    for r, alpha in enumerate(alphas):
        dom_h, ev_h, ok_h = fri_fold_round(dom_h, ev_h, alpha)
        dom_f, ev_f, _ = fri_fold_round(dom_f, ev_f, alpha)
        total_checks += len(ev_h)
        total_passed += ok_h
        # Check degree of honest folded polynomial on current coset
        w_cur = pow(omega_d, 1 << (r + 1), P)
        shift_cur = pow(G, 1 << (r + 1), P)
        deg_h_r = poly_deg(coset_interpolate(ev_h, shift_cur, w_cur))
        deg_f_r = poly_deg(coset_interpolate(ev_f, shift_cur, w_cur))
        print(f"  Round {r+1} (alpha={alpha:5d}, |D|={len(ev_h):2d}): Honest deg = {deg_h_r:2d} | Cheating deg = {deg_f_r:2d} | collinearity = {ok_h}/{len(ev_h)}")

    honest_unique = len(set(ev_h))
    fake_unique = len(set(ev_f))
    assert honest_unique == 1, f"Honest FRI terminal layer must be constant, got {ev_h}"
    assert fake_unique > 1, f"Cheating FRI terminal layer should NOT collapse to constant, got {ev_f}"
    assert total_passed == total_checks
    print(f"  Terminal |D_4|=4 layer -> Honest: {ev_h} (EXACT CONSTANT ✓) | Fake: {ev_f} ({fake_unique} distinct values -> REJECTED!)")

    # ------------------------------------------------------------------
    # 4. WHERE THE GUARANTEES STOP
    # ------------------------------------------------------------------
    print("\n[4] LIMITS OF THIS FOLD TEST")

    def fold_all(word, chal):
        dom, ev = list(D), list(word)
        for a in chal:
            dom, ev, _ = fri_fold_round(dom, ev, a)
        return ev

    accepted = {}
    for d in (9, 12, 15, 16, 20):
        coeffs = [rng.randrange(1, P) for _ in range(d + 1)]
        accepted[d] = len(set(fold_all([poly_eval(coeffs, x) for x in D], alphas))) == 1
    print(f"  random polynomials accepted by degree: {accepted}")
    assert accepted[9] and accepted[12] and accepted[15] and not accepted[16] and not accepted[20]

    # f(x) = gE(x^2) + x gO(x^2) with gE = L - a*gO folds with challenge a to L (degree <= 7)
    a1 = alphas[0]
    g_odd = [rng.randrange(1, P) for _ in range(32)]
    low = [rng.randrange(P) for _ in range(8)]
    g_even = [((low[k] if k < 8 else 0) - a1 * g_odd[k]) % P for k in range(32)]
    lucky = [(poly_eval(g_even, x * x % P) + x * poly_eval(g_odd, x * x % P)) % P for x in D]
    lucky_deg = poly_deg(coset_interpolate(lucky, G, omega_d))
    passes = len(set(fold_all(lucky, alphas))) == 1
    fails = len(set(fold_all(lucky, [a1 + 1] + alphas[1:]))) > 1
    print(f"  word of degree {lucky_deg} built for alpha1 = {a1}: accepted = {passes}; with alpha1+1 rejected = {fails}")
    assert lucky_deg == 63 and passes and fails
    print(f"  so the error is at least 1/{P - 1} (about {math.log2(P - 1):.0f} bits), however many queries are made")

    verify_page(D, eval_Q_honest, ev_h, alphas, omega_d)

    print("\n" + "=" * 74)
    print("ALL LAB #90 CHECKS PASSED")
    print("=" * 74)


PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : p === 'createImageData' ? (w, h) => ({ data: new Uint8ClampedArray(4 * w * h) })
  : () => ({ addColorStop() {} }), set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, dataset: {}, textContent: '', innerHTML: '', value: '', width: 600, height: 400,
  classList: { toggle() {}, add() {}, remove() {}, contains: () => false }, getContext: () => ctx, getBoundingClientRect: () => ({ left: 0, top: 0, width: 600, height: 400 }),
  addEventListener() {}, appendChild() {}, setPointerCapture() {}, getAttribute: () => null, setAttribute() {} });
for (const m of html.matchAll(/<input[^>]*>/g)) { const i = m[0].match(/id="([^"]+)"/), v = m[0].match(/value="([^"]*)"/); if (i && v) el(i[1]).value = v[1]; }
let seed = 4242;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root'), body: el('_body') } };
const end = src.lastIndexOf('})();');
const names = ['alphas', 'runFriCascade', 'HONEST_AIR', 'HONEST_TRACE', 'buildAirPipeline', 'makeWord'];
Object.assign(box, box.window); box.window = box;
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const out = { alphas: [...x.alphas], words: {} };
const term = ev => x.runFriCascade(ev, x.alphas).layers[4].evals;
out.honest = term(x.HONEST_AIR.evalQ);
out.honestQ = x.HONEST_AIR.evalQ;
for (const m of ['cheat4', 'cheat2']) { const tr = [...x.HONEST_TRACE]; if (m === 'cheat4') tr[4]++; else tr[2] += 7; out.words[m] = x.buildAirPipeline(tr).evalQ; }
out.words.deg12 = x.makeWord('deg12');
out.words.lucky = x.makeWord('lucky');
out.terms = {};
for (const k in out.words) out.terms[k] = term(out.words[k]);
out.luckyOther = x.runFriCascade(out.words.lucky, [4864, ...x.alphas.slice(1)]).layers[4].evals;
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
def verify_page(D, eval_Q_honest, terminal, alphas, omega_d):
    html, got = run_page("stark_fri_reed_solomon_viz.html")
    for old in ("POST-QUANTUM SOUNDNESS ACHIEVED", "PQ Safe", "164×", "Collinearity Checks", "6 hops", "Merkle Auth Path"):
        assert old not in html, f"withdrawn text still on page: {old}"
    assert 'id="labAbout"' in html
    if got is None:
        return
    assert got["alphas"] == alphas and got["honestQ"] == eval_Q_honest and got["honest"] == terminal
    deg = {k: poly_deg(coset_interpolate(w, G, omega_d)) for k, w in got["words"].items()}
    distinct = {k: len(set(v)) for k, v in got["terms"].items()}
    print(f"[5] page words: degrees {deg}; distinct values in the last layer {distinct}")
    assert deg["cheat4"] > 15 and distinct["cheat4"] > 1 and distinct["cheat2"] > 1
    assert deg["deg12"] == 12 and distinct["deg12"] == 1
    assert deg["lucky"] == 63 and distinct["lucky"] == 1 and len(set(got["luckyOther"])) > 1


if __name__ == "__main__":
    run_all_verifications()

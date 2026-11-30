#!/usr/bin/env python3
"""
Lab #89 — Lattice Post-Quantum Security: LWE, Babai Nearest-Plane & LLL Reduction
================================================================================
Toy checks of lattice reduction and LWE.  Every key here is far too small to be
secure; nothing here measures the security of ML-KEM or any real parameter set.
  1. Exact n-dimensional LLL basis reduction (Lenstra–Lenstra–Lovasz, delta = 3/4):
     - Fibonacci unimodular shear U in GL_2(Z) (|det U| = 1) destroys Hadamard ratio
       from about 0.93 to < 0.02 while preserving the exact lattice L(B).
     - LLL restores near-orthogonality (Hadamard ratio > 0.93), preserves |det B| to
       machine precision, and satisfies every size-reduction & Lovasz condition.
     - 8D skewed integer lattice LLL achieves Hermite factor ||b1|| / det^(1/8) < 1.25.
  2. Babai Nearest-Plane CVP, good vs bad basis (GGH idea):
     - Bad (sheared public) basis Babai collapses (< 15% recovery at noise r = 0.35),
       while Good/LLL basis Babai tracks the Voronoi inradius with 100.0% recovery.
  3. Regev Learning With Errors (LWE) Cryptosystem (n=16, m=32, q=257):
     - Noise-free (sigma = 0): exact modular Gaussian elimination breaks secret s 100%.
     - Goldilocks noise (sigma = 1.5): naive elimination on 16 samples fails,
       while legitimate LWE decryption succeeds 100% (500/500 trials).
     - Excess noise (sigma = 22.0): error wraps past +/- q/4, collapsing accuracy toward 50%.
  4. Kannan Embedding LLL Attack on Tiny LWE (n=4, m=8, q=97, sigma=1.0):
     - Builds the (m+1)-dimensional q-ary Kannan lattice and runs LLL to recover the
       exact secret error vector e and secret key s with 0 error — illustrating both how
       lattice reduction breaks tiny parameters.
  5. The page code: its n=16 key is recovered by its own LLL attack (checked here in
     exact integers), its success-by-size table, and its Babai failure rates.
"""

import math
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np


def gram_schmidt(B: np.ndarray):
    """Compute Gram-Schmidt orthogonalization of column vectors of B (shape d x n)."""
    d, n = B.shape
    B_star = np.zeros((d, n), dtype=np.float64)
    mu = np.eye(n, dtype=np.float64)
    norms_sq = np.zeros(n, dtype=np.float64)
    for i in range(n):
        v = B[:, i].astype(np.float64).copy()
        for j in range(i):
            if norms_sq[j] > 1e-18:
                mu[i, j] = float(np.dot(B[:, i], B_star[:, j]) / norms_sq[j])
                v -= mu[i, j] * B_star[:, j]
        B_star[:, i] = v
        norms_sq[i] = float(np.dot(v, v))
    return B_star, mu, norms_sq


def lll_reduce(B_in: np.ndarray, delta: float = 0.75, max_iter: int = 50000):
    """
    Lenstra-Lenstra-Lovasz (LLL) lattice basis reduction on column vectors of B_in.
    Returns (B_red, U, swaps) where B_red = B_in @ U and U in GL_n(Z).
    """
    B = B_in.astype(np.float64).copy()
    d, n = B.shape
    U = np.eye(n, dtype=np.int64)
    B_star, mu, norms_sq = gram_schmidt(B)
    k = 1
    swaps = 0
    iters = 0
    while k < n and iters < max_iter:
        iters += 1
        # Size reduction for j = k-1 down to 0
        for j in range(k - 1, -1, -1):
            if abs(mu[k, j]) > 0.5:
                q_int = int(round(mu[k, j]))
                B[:, k] -= q_int * B[:, j]
                U[:, k] -= q_int * U[:, j]
                B_star, mu, norms_sq = gram_schmidt(B)
        # Lovasz condition
        if norms_sq[k] >= (delta - mu[k, k - 1] ** 2) * norms_sq[k - 1]:
            k += 1
        else:
            B[:, [k, k - 1]] = B[:, [k - 1, k]]
            U[:, [k, k - 1]] = U[:, [k - 1, k]]
            swaps += 1
            B_star, mu, norms_sq = gram_schmidt(B)
            k = max(k - 1, 1)
    return B, U, swaps


def verify_lll_conditions(B: np.ndarray, delta: float = 0.75):
    """Return (max_abs_mu, min_lovasz_slack) for column basis B."""
    _, mu, norms_sq = gram_schmidt(B)
    n = B.shape[1]
    max_mu = 0.0
    min_slack = float("inf")
    for k in range(1, n):
        for j in range(k):
            max_mu = max(max_mu, abs(mu[k, j]))
        slack = norms_sq[k] - (delta - mu[k, k - 1] ** 2) * norms_sq[k - 1]
        min_slack = min(min_slack, slack)
    return max_mu, min_slack


def hadamard_ratio(B: np.ndarray) -> float:
    """Hadamard orthogonality ratio H(B) = (|det(B)| / prod ||b_i||)^(1/n) in (0, 1]."""
    n = B.shape[1]
    vol = abs(np.linalg.det(B))
    prod_norms = float(np.prod(np.linalg.norm(B, axis=0)))
    return float((vol / prod_norms) ** (1.0 / n))


def babai_nearest_plane(B: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Babai's Nearest-Plane CVP approximation for column basis B."""
    B_star, _, norms_sq = gram_schmidt(B)
    n = B.shape[1]
    w = target.astype(np.float64).copy()
    z = np.zeros(n, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        c_i = int(round(float(np.dot(w, B_star[:, i]) / norms_sq[i])))
        z[i] = c_i
        w -= c_i * B[:, i]
    return B @ z


def mod_inv(a: int, q: int) -> int:
    return pow(int(a) % q, -1, q)


def gauss_elim_mod_q(A_in: np.ndarray, b_in: np.ndarray, q: int):
    """Exact Gaussian elimination over GF(q) for prime q. Returns solution x or None."""
    m, n = A_in.shape
    M = np.hstack([A_in % q, (b_in % q).reshape(-1, 1)]).astype(np.int64)
    row = 0
    pivots = []
    for col in range(n):
        piv = None
        for r in range(row, m):
            if M[r, col] % q != 0:
                piv = r
                break
        if piv is None:
            continue
        if piv != row:
            M[[row, piv]] = M[[piv, row]]
        inv = mod_inv(int(M[row, col]), q)
        M[row] = (M[row] * inv) % q
        for r in range(m):
            if r != row and M[r, col] != 0:
                M[r] = (M[r] - M[r, col] * M[row]) % q
        pivots.append((row, col))
        row += 1
        if row == n:
            break
    if len(pivots) < n:
        return None
    x = np.zeros(n, dtype=np.int64)
    for r, c in pivots:
        x[c] = M[r, n] % q
    return x


def test_1_lll_2d_and_8d():
    print("=" * 72)
    print("1. EXACT LLL BASIS REDUCTION (2D FIBONACCI SHEAR + 8D SKEWED LATTICE)")
    print("=" * 72)

    # 2D near-hexagonal good basis, sheared by Fibonacci unimodular matrix U_F (|det|=1)
    B_good = np.array([[1.0, 0.5], [0.0, math.sqrt(3.0) / 2.0]], dtype=np.float64)
    # Fibonacci numbers F_8=21, F_9=34, F_10=55 -> det = 55*21 - 34^2 = 1155 - 1156 = -1!
    U_fib = np.array([[55, 34], [34, 21]], dtype=np.int64)
    det_U = int(round(np.linalg.det(U_fib)))
    assert abs(det_U) == 1, f"Fibonacci matrix must be unimodular, got det={det_U}"

    B_bad = B_good @ U_fib
    H_good = hadamard_ratio(B_good)
    H_bad = hadamard_ratio(B_bad)
    B_lll, U_lll, swaps = lll_reduce(B_bad, delta=0.75)
    H_lll = hadamard_ratio(B_lll)
    det_err_2d = abs(abs(np.linalg.det(B_lll)) - abs(np.linalg.det(B_bad)))
    max_mu_2d, min_slack_2d = verify_lll_conditions(B_lll, delta=0.75)
    b1_len = float(np.linalg.norm(B_lll[:, 0]))

    print(f"  2D A2 Hexagonal Lattice sheared by Fibonacci U = [[55,34],[34,21]] (det U = {det_U}):")
    print(f"    Hadamard ratio: Good = {H_good:.4f} -> Bad = {H_bad:.5f} -> LLL = {H_lll:.4f} ({swaps} swaps)")
    print(f"    |det(B_LLL)| - |det(B_bad)| = {det_err_2d:.2e}, shortest ||b1|| = {b1_len:.12f}")
    print(f"    LLL verify: max|mu| = {max_mu_2d:.4f} <= 0.5000, min Lovasz slack = {min_slack_2d:+.4e} >= 0")

    assert H_bad < 0.02, "Bad basis should be severely skewed"
    assert H_lll > 0.93, "LLL should recover near-orthogonal A2 basis"
    assert det_err_2d < 1e-11, "Determinant must be preserved"
    assert abs(b1_len - 1.0) < 1e-12, "LLL must find exact A2 shortest vector length 1.0"
    assert max_mu_2d <= 0.5 + 1e-12 and min_slack_2d >= -1e-12

    # 8D skewed integer lattice (unimodular upper/lower triangular shear applied to 8D integer basis)
    rng = np.random.default_rng(89)
    n8 = 8
    B8_orig = np.diag([2, 3, 2, 3, 2, 3, 2, 3]).astype(np.float64)
    # Build unimodular mixing matrix via elementary shear operations (exact det = 1)
    U8 = np.eye(n8, dtype=np.int64)
    for _ in range(32):
        i, j = rng.choice(n8, size=2, replace=False)
        k_val = int(rng.choice([-2, -1, 1, 2]))
        U8[:, i] += k_val * U8[:, j]
    assert abs(round(np.linalg.det(U8))) == 1
    B8_bad = B8_orig @ U8
    vol8 = abs(np.linalg.det(B8_orig))
    det_root8 = vol8 ** (1.0 / n8)

    hermite_bad = float(np.linalg.norm(B8_bad[:, 0])) / det_root8
    H8_bad = hadamard_ratio(B8_bad)
    B8_lll, U8_lll, swaps8 = lll_reduce(B8_bad, delta=0.75)
    hermite_lll = float(np.linalg.norm(B8_lll[:, 0])) / det_root8
    H8_lll = hadamard_ratio(B8_lll)
    det_err_8d = abs(abs(np.linalg.det(B8_lll)) - vol8)
    max_mu_8d, min_slack_8d = verify_lll_conditions(B8_lll, delta=0.75)
    det_U8_lll = int(round(np.linalg.det(U8_lll)))

    print(f"  8D Sheared Integer Lattice (det = {vol8:.0f}, det^(1/8) = {det_root8:.4f}):")
    print(f"    Hadamard ratio: Bad = {H8_bad:.5f} -> LLL = {H8_lll:.4f} ({swaps8} swaps, |det U_LLL| = {abs(det_U8_lll)})")
    print(f"    Hermite factor ||b1||/det^(1/8): Bad = {hermite_bad:.2f} -> LLL = {hermite_lll:.4f} (shortest ||b1|| = {np.linalg.norm(B8_lll[:,0]):.3f})")
    print(f"    |det err| = {det_err_8d:.2e}, max|mu| = {max_mu_8d:.4f}, min Lovasz slack = {min_slack_8d:+.4e}")

    assert abs(det_U8_lll) == 1
    assert det_err_8d < 1e-6
    assert hermite_lll < 1.25 and hermite_bad > 10.0
    assert max_mu_8d <= 0.5 + 1e-12 and min_slack_8d >= -1e-9
    return B_good, B_bad, B_lll


def test_2_babai_cvp_trapdoor(B_good: np.ndarray, B_bad: np.ndarray, B_lll: np.ndarray):
    print("\n" + "=" * 72)
    print("2. BABAI NEAREST-PLANE CVP TRAPDOOR: GOOD vs BAD BASIS")
    print("=" * 72)

    rng = np.random.default_rng(8902)
    n_trials = 600
    # True lattice points v = B_good @ z, perturbed by noise e of radius r inside A2 Voronoi inradius (0.5)
    radii = [0.05, 0.20, 0.35, 0.45]
    summary = {}
    for r in radii:
        ok_bad = 0
        ok_good = 0
        ok_lll = 0
        for _ in range(n_trials):
            z = rng.integers(-5, 6, size=2)
            v_true = B_good @ z
            theta = rng.uniform(0.0, 2.0 * math.pi)
            e = r * np.array([math.cos(theta), math.sin(theta)])
            target = v_true + e
            if np.linalg.norm(babai_nearest_plane(B_bad, target) - v_true) < 1e-6:
                ok_bad += 1
            if np.linalg.norm(babai_nearest_plane(B_good, target) - v_true) < 1e-6:
                ok_good += 1
            if np.linalg.norm(babai_nearest_plane(B_lll, target) - v_true) < 1e-6:
                ok_lll += 1
        p_bad = 100.0 * ok_bad / n_trials
        p_good = 100.0 * ok_good / n_trials
        p_lll = 100.0 * ok_lll / n_trials
        summary[r] = (p_bad, p_good, p_lll)
        print(f"  Noise radius r = {r:.2f} (inradius = 0.50): Bad Basis = {p_bad:5.1f}% | Good Basis = {p_good:5.1f}% | LLL Basis = {p_lll:5.1f}%")

    # At r = 0.35 (well inside Voronoi cell), Good & LLL must recover 100% while Bad collapses
    assert summary[0.35][1] == 100.0, "Good basis Babai should achieve 100% at r=0.35"
    assert summary[0.35][2] == 100.0, "LLL basis Babai should achieve 100% at r=0.35"
    assert summary[0.35][0] < 10.0, "Bad basis Babai should collapse below 10% at r=0.35"


def test_3_regev_lwe():
    print("\n" + "=" * 72)
    print("3. REGEV LEARNING WITH ERRORS (LWE) CRYPTOSYSTEM & NOISE PHASE CLIFF")
    print("=" * 72)

    rng = np.random.default_rng(8903)
    n, m, q = 16, 32, 257  # prime modulus q = 257 (Fermat prime F_3!)
    half_q = q // 2
    quarter_q = q / 4.0

    A = rng.integers(0, q, size=(m, n), dtype=np.int64)
    s_secret = rng.integers(0, q, size=n, dtype=np.int64)

    # (a) Zero noise (sigma = 0): exact Gaussian elimination over GF(q) cracks s 100%!
    b_clean = (A @ s_secret) % q
    s_cracked = gauss_elim_mod_q(A, b_clean, q)
    assert s_cracked is not None and np.array_equal(s_cracked, s_secret), "sigma=0 LWE must break cleanly via Gaussian elimination"
    print(f"  Zero-noise (sigma = 0.0): GF({q}) Gaussian elimination recovers secret s EXACTLY (16/16 coords match!)")

    # (b) Sweep noise sigma: check decryption accuracy (500 trials) & Gaussian elimination survival
    sigmas = [0.0, 1.5, 4.0, 10.0, 22.0]
    accs = {}
    ge_matches = {}
    n_trials = 500
    for sigma in sigmas:
        if sigma == 0.0:
            e = np.zeros(m, dtype=np.int64)
        else:
            e = np.round(rng.normal(0.0, sigma, size=m)).astype(np.int64)
        b = (A @ s_secret + e) % q

        # Attempt naive modular Gaussian elimination on first n rows
        s_guess = gauss_elim_mod_q(A, b, q)
        ge_ok = int(np.sum(s_guess == s_secret)) if s_guess is not None else 0
        ge_matches[sigma] = ge_ok

        # Run n_trials encryptions/decryptions
        correct = 0
        max_abs_err = 0
        for _ in range(n_trials):
            bit = int(rng.integers(0, 2))
            r = rng.integers(0, 2, size=m, dtype=np.int64)
            u = (A.T @ r) % q
            v = (int(b @ r) + bit * half_q) % q
            diff = int((v - int(u @ s_secret)) % q)
            # Centered distance to 0 vs half_q
            dist_zero = min(diff, q - diff)
            bit_dec = 0 if dist_zero < quarter_q else 1
            if bit_dec == bit:
                correct += 1
            err_term = int(e @ r)
            max_abs_err = max(max_abs_err, abs(err_term))
        acc = 100.0 * correct / n_trials
        accs[sigma] = acc
        print(f"  sigma = {sigma:4.1f}: LWE Decrypt Acc = {acc:5.1f}% (max |e.r| = {max_abs_err:3d} vs q/4 = {quarter_q:.1f}) | GaussElim coords = {ge_ok:2d}/{n}")

    assert accs[1.5] == 100.0, "Goldilocks LWE sigma=1.5 must decrypt 100%"
    assert ge_matches[1.5] <= 2, "Gaussian elimination must fail on noisy LWE"
    assert accs[22.0] < 72.0, "Excessive noise must collapse decryption toward random guessing"


def test_4_kannan_lll_attack_tiny_lwe():
    print("\n" + "=" * 72)
    print("4. KANNAN EMBEDDING LLL ATTACK ON TINY LWE (n=4, m=8, q=97, sigma=1.0)")
    print("=" * 72)

    rng = np.random.default_rng(8904)
    n, m, q = 4, 8, 97
    A = rng.integers(0, q, size=(m, n), dtype=np.int64)
    s_true = rng.integers(0, q, size=n, dtype=np.int64)
    # Small bounded discrete Gaussian error
    e_true = np.clip(np.round(rng.normal(0.0, 1.0, size=m)).astype(np.int64), -2, 2)
    b = (A @ s_true + e_true) % q

    # Construct the (m + 1)-dimensional q-ary Kannan embedding column basis:
    # Lattice L_q(A) = { y in Z^m : y = A s (mod q) }.
    # Put A in systematic form over GF(q) (using first n independent rows) so we get an exact basis of L_q(A):
    # Columns: [q*I_m | A_basis | b], wait - simpler exact basis of L_q(A) with dimension m:
    # A = [A1; A2] with A1 invertible mod q -> A' = A @ A1^{-1} mod q = [I_n; A2 @ A1^{-1}].
    # Then L_q(A) has exact column basis:
    #   [ I_n      0     ]
    #   [ A_bot  q*I_{m-n} ]  (exact m columns, det = q^{m-n}!)
    A1 = A[:n, :]
    # Invert A1 mod q column-by-column via gauss_elim_mod_q
    A1_inv = np.zeros((n, n), dtype=np.int64)
    for col in range(n):
        e_vec = np.zeros(n, dtype=np.int64)
        e_vec[col] = 1
        sol = gauss_elim_mod_q(A1, e_vec, q)
        assert sol is not None, "Top n x n block must be invertible mod q"
        A1_inv[:, col] = sol
    assert np.array_equal((A1 @ A1_inv) % q, np.eye(n, dtype=np.int64))

    A_bot = (A[n:, :] @ A1_inv) % q
    # Build (m+1) x (m+1) Kannan embedding basis (columns):
    #   [ I_n        0         b_top ]
    #   [ A_bot   q*I_{m-n}    b_bot ]
    #   [  0         0           1   ]
    # Note: the target short vector is v_short = [e_true; 1] because
    #   b - A s_true = e_true + q * k  =>  (1)*[b; 1] - sum z_j col_j = [e_true; 1]!
    B_kannan = np.zeros((m + 1, m + 1), dtype=np.float64)
    B_kannan[:n, :n] = np.eye(n)
    B_kannan[n:m, :n] = A_bot
    B_kannan[n:m, n:m] = q * np.eye(m - n)
    B_kannan[:m, m] = b
    B_kannan[m, m] = 1.0

    B_red, _, swaps = lll_reduce(B_kannan, delta=0.99)
    # Locate the short vector whose last coordinate is +/- 1
    recovered_e = None
    for col in range(m + 1):
        v = np.round(B_red[:, col]).astype(np.int64)
        if abs(v[m]) == 1:
            cand_e = v[:m] * v[m]  # ensure last coordinate is +1 -> [e_true; 1]
            if np.linalg.norm(cand_e) < 8.0:
                recovered_e = cand_e
                break

    assert recovered_e is not None, "Kannan LLL must recover the short error vector e"
    e_err = int(np.max(np.abs(recovered_e - e_true)))
    # Recover s_true from (b - e_recovered) = A s (mod q)
    s_recovered = gauss_elim_mod_q(A, (b - recovered_e) % q, q)
    assert s_recovered is not None
    s_err = int(np.max(np.abs((s_recovered - s_true) % q)))

    print(f"  Kannan basis dim = {m+1} x {m+1}, LLL swaps = {swaps}")
    print(f"  True secret error e : {e_true.tolist()} (||e|| = {np.linalg.norm(e_true):.3f})")
    print(f"  LLL recovered e     : {recovered_e.tolist()} (max coord err = {e_err})")
    print(f"  True secret key s   : {s_true.tolist()}")
    print(f"  Recovered key s     : {s_recovered.tolist()} (max coord err = {s_err})")
    print(f"  -> TINY LWE CRACKED 100% BY LLL! (n=4 is a toy size)")

    assert e_err == 0 and s_err == 0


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
const names = ['attackShare', 'ATTACK_TABLE', 'babaiFailShare', 'B_bad0', 'B_good0', 'lweKey', 'lweAttack', 't0Shear'];
// this page calls its window.* handlers by bare name, as in a browser
box.performance = { now: () => 0 };
Object.assign(box, box.window); box.window = box;
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const table = [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48].map(n => [n, x.attackShare(n, 20)]);
const bad = x.babaiFailShare(x.B_bad0), good = x.babaiFailShare(x.B_good0);
const key = x.lweKey, res = x.lweAttack(key.A, key.b, 257);
console.log(JSON.stringify({ table, shown: x.ATTACK_TABLE, bad, good, A: key.A, b: key.b, s: key.s, rec: res.s, e: res.e, k: x.t0Shear }));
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
    html, got = run_page("lattice_pq_crypto_viz.html")
    for old in ("SAFE PQ ZONE", "186 ops", "2¹⁸⁶", "0.015", "det=−1", "near-orthogonality", "PQ SAFE", "GOLDILOCKS", "1.0219"):
        assert old not in html, f"withdrawn text still on page: {old}"
    assert 'id="labAbout"' in html
    if got is None:
        return None
    assert got["shown"] == got["table"], (got["shown"], got["table"])
    share = dict(got["table"])
    assert share[16] == 1.0 and share[28] >= 0.9 and share[48] <= 0.1, share
    q = 257
    A, b, s, rec, e = got["A"], got["b"], got["s"], got["rec"], got["e"]
    assert len(A) == 32 and len(A[0]) == 16
    assert rec == s, "page attack did not recover the page key"
    assert all((sum(a * x for a, x in zip(row, rec)) + ei - bi) % q == 0 for row, ei, bi in zip(A, e, b))
    assert max(abs(v) for v in e) <= 8
    assert 0.9 < got["bad"] < 0.98 and got["good"] == 0, (got["bad"], got["good"])
    return got


def main():
    B_good, B_bad, B_lll = test_1_lll_2d_and_8d()
    test_2_babai_cvp_trapdoor(B_good, B_bad, B_lll)
    test_3_regev_lwe()
    test_4_kannan_lll_attack_tiny_lwe()
    print("\n" + "=" * 72)
    pg = verify_page()
    if pg:
        print("5. Page code:")
        print(f"   LLL recovers the page's n=16 key: {pg['rec'] == pg['s']}")
        print(f"   attack success by n: {pg['table']}")
        print(f"   Babai failures (k={pg['k']}): bad {100*pg['bad']:.1f}%  good {100*pg['good']:.1f}%")
    print("ALL LAB #89 CHECKS PASSED")
    print("=" * 72)


if __name__ == "__main__":
    main()

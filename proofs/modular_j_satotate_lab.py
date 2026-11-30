#!/usr/bin/env python3
"""
Lab #53: The Modular j-Invariant, Dedekind eta(tau), & The Sato-Tate Semicircle Law
===================================================================================
The unifying modular heart of the Observatory:
  1. Klein j(tau) = E4^3 / Delta, evaluated from its series at tau itself (no reduction):
     - Modular invariance j(gamma * tau) = j(tau), and the weight factors of E4 and Delta, checked numerically.
     - Exact Heegner Complex Multiplication (CM) integers:
         j(i)               = 1728        = 12^3
         j(e^(2pi i / 3))   = 0
         j((1+i*sqrt(7))/2) = -3375       = -15^3
         j((1+i*sqrt(19))/2)= -884736     = -96^3
         j((1+i*sqrt(43))/2)= -884736000  = -960^3
         j((1+i*sqrt(67))/2)= -147197952000 = -5280^3
         j((1+i*sqrt(163))/2)= -262537412640768000 = -640320^3  (Ramanujan e^(pi sqrt 163)!)
     - E8 Theta Series identity: Theta_{E8}(tau) = E4(tau) = 1 + 240 q + 2160 q^2 + 6720 q^3 + ...
  2. Exact arbitrary-precision integer Ramanujan tau(n) for n = 1..10000 via Jacobi's
     identity eta(tau)^3 = q^(1/8) sum_{k>=0} (-1)^k (2k+1) q^(k(k+1)/2), raised to 8th power:
       Delta(tau) = eta(tau)^24 = q prod_{n>=1} (1 - q^n)^24 = sum_{n>=1} tau(n) q^n
     - Exact multiplicativity tau(mn) = tau(m) tau(n) for coprime m, n (0 errors).
     - Deligne bound (proved 1974; Fields Medal 1978), checked here: |tau(p)| <= 2 p^(11/2) for all 1,229 primes p <= 10,000.
     - Sato-Tate Theorem (2011): as p grows x_p = tau(p) / (2 p^(11/2)) is distributed as
       (2/pi) sqrt(1 - x^2) on [-1, +1]; the 1,229 primes here illustrate it (KS distance, moments).
"""

import cmath
import json
import math
import os
import shutil
import subprocess
import numpy as np


def reduce_fundamental(tau):
    """Map tau in upper half-plane H into PSL(2,Z) fundamental domain |Re|<=1/2, |tau|>=1."""
    z = complex(tau)
    steps = 0
    while steps < 200:
        shift = round(z.real)
        if shift != 0:
            z -= shift
            steps += 1
        if abs(z) < 1.0 - 1e-13:
            z = -1.0 / z
            steps += 1
        else:
            break
    return z, steps


def eisenstein_E4_E6(tau, terms=2000):
    """Compute E4(tau), E6(tau), Delta(tau) = q prod(1-q^n)^24, and Klein j(tau) = E4^3 / Delta,
    from the q-series at tau itself, so that the transformation laws can be tested.
    Using the product formula for Delta avoids catastrophic cancellation in E4^3 - E6^2 at large Im(tau) (e.g. d=-163).
    """
    q = cmath.exp(2j * math.pi * complex(tau))
    s3 = 0j
    s5 = 0j
    prod = 1.0 + 0j
    qn = q
    for n in range(1, terms + 1):
        denom = 1.0 - qn
        prod *= denom
        n3 = n * n * n
        s3 += n3 * qn / denom
        s5 += (n3 * n * n) * qn / denom
        qn *= q
        if abs(qn) < 1e-22:
            break
    E4 = 1.0 + 240.0 * s3
    E6 = 1.0 - 504.0 * s5
    Delta = q * (prod ** 24)
    j = (E4 * E4 * E4) / Delta
    return E4, E6, Delta, j


def poly_mul_exact(a, b, limit):
    """Exact arbitrary-precision integer polynomial multiplication truncated to < limit via Karatsuba/split."""
    # Since max term in eta^3 is sparse, for dense steps use exact CRT or Python int convolution via FFT-free chunking.
    # Actually, computing via NTT / multi-modulus CRT in numpy is blazingly fast AND 100% exact for arbitrary ints!
    # Even simpler: 4 prime moduli > 2^28? No: tau(10000) <= 2 * 10000^5.5 ~ 2e22 (75 bits!).
    # Four 30-bit NTT-friendly primes? No, numpy float64 FFT isn't exact to 75 bits, so let's split each coefficient
    # into base B = 2^15 digits? Even simpler: Python's built-in big-int multiplication (Karatsuba/Toom-Cook in C!)
    # via Kronecker substitution packs the ENTIRE polynomial into ONE Python int and multiplies in C in milliseconds!
    # Wait: let's check max abs coeff of (eta^3)^8 up to N=10000: < 10^24 < 2^80.
    # Packing with signed offset into 128-bit slots gives 100% EXACT big-int multiplication in ~0.04 seconds!
    n = min(limit, len(a))
    m = min(limit, len(b))
    max_a = max((abs(x) for x in a[:n]), default=0)
    max_b = max((abs(x) for x in b[:m]), default=0)
    if max_a == 0 or max_b == 0:
        return [0] * limit
    max_prod = max_a * max_b * min(n, m)
    bits = max_prod.bit_length() + 3  # +1 sign, +2 safety
    base = 1 << bits
    half = 1 << (bits - 1)

    def pack(arr, length):
        # Pack signed ints into base using balanced digits via two non-negative polynomials (pos - neg)
        pos = 0
        neg = 0
        for v in reversed(arr[:length]):
            pos <<= bits
            neg <<= bits
            if v >= 0:
                pos |= v
            else:
                neg |= -v
        return pos, neg

    ap, an = pack(a, n)
    bp, bn = pack(b, m)
    # (ap - an)(bp - bn) = (ap*bp + an*bn) - (ap*bn + an*bp)
    p_pos = ap * bp + an * bn
    p_neg = ap * bn + an * bp
    mask = base - 1
    out = [0] * limit
    for i in range(limit):
        out[i] = (p_pos & mask) - (p_neg & mask)
        p_pos >>= bits
        p_neg >>= bits
    return out


def compute_ramanujan_tau(N_max):
    """Exact integer Ramanujan tau(1..N_max) via Jacobi's eta^3 identity + 3 Kronecker squarings."""
    # Delta(q) = q * (eta^3 / q^(1/8))^8, where eta^3/q^(1/8) = sum_{k>=0} (-1)^k (2k+1) q^(k(k+1)/2)
    f = [0] * N_max
    k = 0
    while True:
        idx = k * (k + 1) // 2
        if idx >= N_max:
            break
        f[idx] = (2 * k + 1) if (k % 2 == 0) else -(2 * k + 1)
        k += 1
    f2 = poly_mul_exact(f, f, N_max)
    f4 = poly_mul_exact(f2, f2, N_max)
    f8 = poly_mul_exact(f4, f4, N_max)
    # tau(n) = f8[n - 1] for n = 1..N_max
    return [0] + f8


def sieve_primes(N):
    is_p = bytearray([1]) * (N + 1)
    is_p[0] = is_p[1] = 0
    for i in range(2, int(N ** 0.5) + 1):
        if is_p[i]:
            is_p[i * i : N + 1 : i] = bytearray(len(is_p[i * i : N + 1 : i]))
    return [i for i in range(2, N + 1) if is_p[i]]


def main():
    results = {}
    print("=" * 76)
    print("LAB #53: MODULAR j-INVARIANT, DEDEKIND eta(tau), & SATO-TATE SEMICIRCLE")
    print("=" * 76)

    # ------------------------------------------------------------------
    # [1] PSL(2,Z) Modular Invariance & Heegner CM Exact Integers
    # ------------------------------------------------------------------
    print("\n[1] PSL(2,Z) Modular Invariance j((a*tau+b)/(c*tau+d)) = j(tau)")
    tau0 = 0.27 + 0.63j
    E4_0, _, D_0, j0 = eisenstein_E4_E6(tau0)
    sl2_mats = [(0, -1, 1, 0), (1, 3, 0, 1), (2, 1, 1, 1), (3, 2, 1, 1), (5, 3, 3, 2)]
    max_inv_err = 0.0
    max_weight_err = 0.0
    for a, b, c, d in sl2_mats:
        assert a * d - b * c == 1
        tg = (a * tau0 + b) / (c * tau0 + d)
        E4_g, _, D_g, jg = eisenstein_E4_E6(tg)
        j_weight = c * tau0 + d
        max_weight_err = max(max_weight_err, abs(E4_g / (j_weight ** 4 * E4_0) - 1), abs(D_g / (j_weight ** 12 * D_0) - 1))
        rel_err = abs(jg - j0) / max(1.0, abs(j0))
        max_inv_err = max(max_inv_err, rel_err)
        print(f"  gamma = [{a:2d},{b:2d}; {c:2d},{d:2d}] -> rel |j(g*tau) - j(tau)|/|j| = {rel_err:.2e}")

    results["inv_err"], results["weight_err"] = max_inv_err, max_weight_err
    print(f"  E4(g tau) = (c tau + d)^4 E4(tau) and Delta with ^12: largest relative error {max_weight_err:.2e}")

    print("\n[2] Exact Heegner Complex Multiplication (CM) Values of j(tau)")
    cm_points = [
        ("i (d=-4, Z[i])",                1j,                                 1728),
        ("e^(2pi i/3) (d=-3, Z[w])",      -0.5 + 0.5j * math.sqrt(3),         0),
        ("(1+i*sqrt(7))/2 (d=-7)",        0.5 + 0.5j * math.sqrt(7),          -3375),
        ("(1+i*sqrt(11))/2 (d=-11)",      0.5 + 0.5j * math.sqrt(11),         -32768),
        ("(1+i*sqrt(19))/2 (d=-19)",      0.5 + 0.5j * math.sqrt(19),         -884736),
        ("(1+i*sqrt(43))/2 (d=-43)",      0.5 + 0.5j * math.sqrt(43),         -884736000),
        ("(1+i*sqrt(67))/2 (d=-67)",      0.5 + 0.5j * math.sqrt(67),         -147197952000),
        ("(1+i*sqrt(163))/2 (d=-163)",    0.5 + 0.5j * math.sqrt(163),        -262537412640768000),
    ]
    for label, tau_cm, exact_int in cm_points:
        _, _, _, jv = eisenstein_E4_E6(tau_cm)
        rel = abs(jv - exact_int) / max(1.0, abs(exact_int))
        results["cm_err"] = max(results.get("cm_err", 0.0), rel)
        print(f"  {label:28s}: j = {jv.real:22.2f} (exact {exact_int:20d}, rel err = {rel:.2e})")

    # ------------------------------------------------------------------
    # [3] Exact Ramanujan tau(n) (n = 1..10000), Multiplicativity & Deligne
    # ------------------------------------------------------------------
    N_max = 10000
    tau = compute_ramanujan_tau(N_max)
    known = [1, -24, 252, -1472, 4830, -6048, -16744, 84480, -113643, -115920]
    assert tau[1:11] == known, f"tau mismatch: {tau[1:11]}"

    # Check multiplicativity tau(m*n) = tau(m)*tau(n) for all coprime pairs m*n <= 2000
    mult_checks = 0
    mult_errs = 0
    for m in range(2, 60):
        for n in range(m + 1, 2000 // m + 1):
            if math.gcd(m, n) == 1:
                mult_checks += 1
                if tau[m * n] != tau[m] * tau[n]:
                    mult_errs += 1

    # Check Ramanujan-Deligne bound |tau(p)| <= 2 p^(11/2) & Sato-Tate Semicircle Law
    primes = sieve_primes(N_max)
    xp = np.array([tau[p] / (2.0 * (p ** 5.5)) for p in primes], dtype=float)
    max_abs_x = float(np.max(np.abs(xp)))
    assert max_abs_x < 1.0, f"Deligne bound violated: {max_abs_x}"

    # Exact Sato-Tate Semicircle CDF on [-1, 1]: F(x) = 1/2 + (x*sqrt(1-x^2) + arcsin(x))/pi
    xs = np.sort(xp)
    n_x = len(xs)
    st_cdf = 0.5 + (xs * np.sqrt(np.maximum(0.0, 1.0 - xs * xs)) + np.arcsin(np.clip(xs, -1.0, 1.0))) / np.pi
    # Kolmogorov-Smirnov distance: the largest gap on either side of each step
    ks_st = float(max(np.max(np.arange(1, n_x + 1) / n_x - st_cdf), np.max(st_cdf - np.arange(n_x) / n_x)))

    # Even moments of Sato-Tate (2/pi) sqrt(1-x^2) on [-1,1]: m2 = 1/4 = 0.25, m4 = 1/8 = 0.125, m6 = 5/64 = 0.078125
    m2 = float(np.mean(xp ** 2))
    m4 = float(np.mean(xp ** 4))
    m6 = float(np.mean(xp ** 6))

    print(f"\n[3] Exact Ramanujan tau(n) for n = 1..{N_max} ({len(primes)} primes)")
    print(f"  First 10 values: {tau[1:11]}")
    print(f"  Exact multiplicativity tau(mn) = tau(m)tau(n): {mult_errs}/{mult_checks} errors")
    print(f"  Deligne bound max |tau(p)| / (2 p^(11/2)) = {max_abs_x:.6f} < 1.000000 (all primes shown)")
    print(f"\n[4] Sato-Tate Semicircle Law across {len(primes)} primes (p <= {N_max})")
    print(f"  KS distance to exact Sato-Tate CDF = {ks_st:.5f}")
    print(f"  Moments (m2, m4, m6): empirical = ({m2:.5f}, {m4:.5f}, {m6:.5f})")
    print(f"                        exact ST  = (0.25000, 0.12500, 0.07812)")
    print(f"  Scaled Catalan ratio (4*m2, 16*m4, 64*m6) = ({4*m2:.4f}, {16*m4:.4f}, {64*m6:.4f}) vs (C1=1, C2=2, C3=5)")

    # Export exact Sato-Tate prime table (rounded to 5 decimals) for the offline interactive widget
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sato_tate_primes.json")
    payload = {
        "nPrimes": len(primes),
        "pMax": N_max,
        "ks": round(ks_st, 5),
        "primes": primes,
        "xp": [round(float(v), 5) for v in xp],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"\n  Exported {len(primes)} verified Sato-Tate prime angles to {out_path}")
    results.update(mult=(mult_errs, mult_checks), deligne=max_abs_x, ks=ks_st, primes=primes, xp=xp)
    return results


# ======================================================================
# Checks that can fail
# ======================================================================
def check(r):
    assert r["inv_err"] < 1e-8 and r["weight_err"] < 1e-8, (r["inv_err"], r["weight_err"])
    assert r["cm_err"] < 1e-10
    assert r["mult"][0] == 0 and r["mult"][1] > 3000
    assert r["deligne"] < 1 and r["ks"] < 0.02

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    page_path = os.path.join(root, "labs", "modular_j_satotate_viz.html")
    page = open(page_path, encoding="utf-8").read()
    for gone in ("exact same semicircle", "Exact PSL", "j(τ) = j(τ₀)</div>\n            <div id=\"valJ\" class=\"font-bold truncate"):
        assert gone not in page, gone
    node = shutil.which("node")
    if not node:
        print("node not found: page code not run")
        return
    core = page[page.index("  function cAdd"):page.index("  function hslToRgb")]
    table = os.path.join(root, "proofs", "sato_tate_primes.json")
    points = [(0.32, 0.42), (-1.7, 0.31), (0.05, 0.12), (2.4, 0.9)]
    js = core + f"""
    const out = [];
    for (const [x, y] of {json.dumps(points)}) {{
      const o = reduceFundamentalWithOrbit(x, y), row = {{}};
      for (const m of ['j', 'delta', 'e4']) {{
        const f = atTau(evalModularInF(o.x, o.y, m), m, o.c, o.d, x, y);
        row[m] = [f.logAbs, f.arg];
      }}
      out.push(row);
    }}
    console.log(JSON.stringify(out));
    """
    got = json.loads(subprocess.run([node, "-e", js], capture_output=True, text=True, check=True).stdout)
    worst = 0.0
    for (x, y), row in zip(points, got):
        E4, _, Delta, j = eisenstein_E4_E6(complex(x, y))
        for name, want in (("j", j), ("delta", Delta), ("e4", E4)):
            have = 10 ** row[name][0] * cmath.exp(1j * row[name][1])
            worst = max(worst, abs(have - want) / abs(want))
    assert worst < 1e-7, worst                      # the page's value at tau = the series at tau
    data = json.load(open(table))
    assert data["primes"] == r["primes"] and np.max(np.abs(np.array(data["xp"]) - r["xp"])) < 1e-5
    assert abs(data["ks"] - r["ks"]) < 1e-5
    print({"page_vs_series_worst_rel_err": float(f"{worst:.1e}"), "table_rows": len(data["xp"]), "KS": round(r["ks"], 4)})


if __name__ == "__main__":
    check(main())
    print("Lab #53 checks passed")

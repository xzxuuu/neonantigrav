#!/usr/bin/env python3
"""
Lab #92 — Class Field Theory, Binary Quadratic Forms & Heegner Primes (h163)
============================================================================
Exact algebraic, analytic, and 60-digit modular verification of:
  1. Complete Census of Gauss-Reduced Binary Quadratic Forms (D in [-500, -3]):
     - Verifies the EXACT 9 fundamental discriminants with class number h(D) = 1:
       {-3, -4, -7, -8, -11, -19, -43, -67, -163} (Baker-Heegner-Stark theorem).
     - Verifies Rabinowitsch's theorem: Euler's polynomial n^2 + n + 41 produces
       40/40 consecutive primes (n = 0..39) iff h(-163) = 1!
  2. Exact Gauss Class Group Cl(D) Composition & Reduction:
     - Cl(-20) ~= C_2 (unique factorization breakdown 6 = 2*3 = (1+sqrt(-5))(1-sqrt(-5))).
     - Cl(-23) ~= C_3 (cyclic order 3), Cl(-71) ~= C_7 (cyclic order 7).
     - Cl(-84) ~= C_2 x C_2 (non-cyclic Klein 4-group: every element has order <= 2!).
  3. Dirichlet's Analytic Class Number Formula (Exact Character Sum):
     - Verifies h(D) == -(w_D / 2|D|) * sum_{k=1}^{|D|-1} k * (D/k) with 0 error
       across all 153 fundamental discriminants in [-500, -3]!
  4. Complex Multiplication, Klein's j-Invariant & Ramanujan's e^{pi*sqrt(163)}:
     - 60-digit Decimal evaluation of j((1 + i*sqrt(|D|))/2) confirms EXACT cube integers
       for all 7 odd Heegner fields, culminating in j((1+i*sqrt(163))/2) = -640320^3
       (err < 1e-30) and e^{pi*sqrt(163)} = 640320^3 + 744 - 7.499274e-13 (12 nines!),
       matching the q-expansion term 196884 * e^{-pi*sqrt(163)} to < 1e-24.
  5. The page: its class numbers and Rabinowitsch test, and its table of decimals,
     gaps and runs of 9s for |D| = 7 ... 163 against 60-digit arithmetic here.

The class number one theorem, Rabinowitsch's criterion and the integrality of j are
quoted classical results, checked on examples, not proved.
"""

from decimal import Decimal, getcontext
import math
import json
import shutil
import subprocess
from pathlib import Path


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n < 4:
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def is_squarefree(n: int) -> bool:
    if n <= 0:
        return False
    d = 2
    while d * d <= n:
        if n % (d * d) == 0:
            return False
        d += 1
    return True


def is_fundamental_disc(D: int) -> bool:
    """Return True iff D < 0 is a fundamental discriminant of an imaginary quadratic field."""
    if D >= 0:
        return False
    m = -D
    if D % 4 == 1:
        return is_squarefree(m)
    if D % 4 == 0:
        k = m // 4
        return is_squarefree(k) and (k % 4 in (1, 2))
    return False


def reduced_forms(D: int):
    """Enumerate all primitive positive-definite Gauss-reduced forms (a, b, c) with b^2 - 4ac = D."""
    assert D < 0 and (D % 4 in (0, 1))
    forms = []
    a_max = int(math.isqrt((-D) // 3))
    for a in range(1, a_max + 1):
        for b in range(-a, a + 1):
            if (b * b - D) % (4 * a) != 0:
                continue
            c = (b * b - D) // (4 * a)
            if c < a:
                continue
            if (abs(b) == a or a == c) and b < 0:
                continue
            if math.gcd(math.gcd(a, abs(b)), c) != 1:
                continue
            forms.append((a, b, c))
    return sorted(forms)


def reduce_form(a: int, b: int, c: int):
    """Exact Gauss reduction of positive-definite binary quadratic form (a, b, c) into F."""
    while True:
        if a > c or (a == c and b < 0):
            a, b, c = c, -b, a
        if -a < b <= a:
            break
        # Find integer q so that -a < b - 2*a*q <= a
        q = (b + a) // (2 * a)
        if b - 2 * a * q <= -a:
            q -= 1
        elif b - 2 * a * q > a:
            q += 1
        c = c - b * q + a * q * q
        b = b - 2 * a * q
    if (abs(b) == a or a == c) and b < 0:
        b = -b
    return (a, b, c)


def egcd(a: int, b: int):
    if b == 0:
        return (abs(a), 1 if a >= 0 else -1, 0)
    g, x1, y1 = egcd(b, a % b)
    return (g, y1, x1 - (a // b) * y1)


def compose_forms(f1, f2, D: int):
    """Exact Gauss-Dirichlet composition of two primitive forms of discriminant D, reduced."""
    a1, b1, c1 = f1
    a2, b2, c2 = f2
    s = (b1 + b2) // 2
    n = (b1 - b2) // 2
    # g1 = gcd(a1, a2) = u1*a1 + v1*a2
    g1, u1, _ = egcd(a1, a2)
    # d = gcd(g1, s) = u2*g1 + v2*s
    d, u2, v2 = egcd(g1, s)
    # Solve B == b1 (mod 2*a1/d), B == b2 (mod 2*a2/d), B^2 == D (mod 4*a1*a2/d^2)
    a3 = (a1 * a2) // (d * d)
    # Standard Shanks-Dirichlet formula for B:
    # k = (u2*u1*(b2 - b1)/2 - v2*c1) mod (a2 // d)
    m2 = a2 // d
    k = (u2 * u1 * (-n) - v2 * c1) % m2
    b3 = b1 + 2 * (a1 // d) * k
    # Verify (b3^2 - D) divisible by 4*a3
    assert (b3 * b3 - D) % (4 * a3) == 0, f"Composition congruence failed for {f1}*{f2}"
    c3 = (b3 * b3 - D) // (4 * a3)
    return reduce_form(a3, b3, c3)


def kronecker_symbol(a: int, n: int) -> int:
    """Exact Kronecker symbol (a / n) for n >= 1."""
    if n == 0:
        return 1 if abs(a) == 1 else 0
    if n == 1:
        return 1
    # Factor out powers of 2 from n
    res = 1
    if n % 2 == 0:
        if a % 2 == 0:
            return 0
        v2 = 0
        while n % 2 == 0:
            n //= 2
            v2 += 1
        if v2 % 2 == 1:
            r8 = a % 8
            if r8 in (3, 5):
                res = -res
    # Now n is odd positive -> Jacobi symbol (a / n)
    a %= n
    while a != 0:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                res = -res
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            res = -res
        a %= n
    return res if n == 1 else 0


def dirichlet_class_number(D: int) -> int:
    """Exact analytic class number via finite Dirichlet character sum."""
    w = 6 if D == -3 else (4 if D == -4 else 2)
    m = -D
    total = sum(k * kronecker_symbol(D, k) for k in range(1, m))
    assert (-w * total) % (2 * m) == 0
    return (-w * total) // (2 * m)


def pi_decimal(prec: int) -> Decimal:
    """Compute pi to prec digits using Chudnovsky algorithm (which itself uses 163!)."""
    getcontext().prec = prec + 10
    C = 426880 * Decimal(10005).sqrt()
    M = Decimal(1)
    L = Decimal(13591409)
    X = Decimal(1)
    K = Decimal(6)
    S = L
    n_terms = prec // 14 + 3
    for i in range(1, n_terms):
        M = (M * (K ** 3 - 16 * K)) / Decimal(i ** 3)
        L += 545140134
        X *= -262537412640768000
        S += (M * L) / X
        K += 12
    pi_val = C / S
    getcontext().prec = prec
    return +pi_val


def j_invariant_odd_heegner(abs_D: int, pi_val: Decimal) -> Decimal:
    """
    Compute Klein's j((1 + i*sqrt(abs_D))/2) to 55+ digits via Dedekind's q-product:
      q = -exp(-pi * sqrt(abs_D))
      E_4(q) = 1 + 240 * sum_{n>=1} sigma_3(n) * q^n
      Delta(q) = q * prod_{n>=1} (1 - q^n)^24
      j = E_4(q)^3 / Delta(q)
    """
    q = -((-pi_val * Decimal(abs_D).sqrt()).exp())
    # Number of terms needed: |q|^N < 1e-60
    q_abs = abs(q)
    n_max = 1
    while q_abs ** n_max > Decimal("1e-60") and n_max < 120:
        n_max += 1

    # E_4(q) = 1 + 240 * sum_{k>=1} k^3 * q^k / (1 - q^k)
    e4 = Decimal(1)
    prod = Decimal(1)
    qk = q
    for k in range(1, n_max + 2):
        e4 += Decimal(240) * Decimal(k ** 3) * qk / (Decimal(1) - qk)
        prod *= (Decimal(1) - qk)
        qk *= q
    delta = q * (prod ** 24)
    return (e4 ** 3) / delta


def test_1_heegner_and_rabinowitsch():
    print("=" * 74)
    print("1. COMPLETE CENSUS OF HEEGNER FIELDS (D in [-500, -3]) & RABINOWITSCH")
    print("=" * 74)

    fund_discs = [D for D in range(-3, -501, -1) if is_fundamental_disc(D)]
    h1_discs = []
    dirichlet_mismatches = 0
    for D in fund_discs:
        h_forms = len(reduced_forms(D))
        h_dir = dirichlet_class_number(D)
        if h_forms != h_dir:
            dirichlet_mismatches += 1
        if h_forms == 1:
            h1_discs.append(D)

    expected_heegner = [-3, -4, -7, -8, -11, -19, -43, -67, -163]
    assert h1_discs == expected_heegner, f"Expected {expected_heegner}, got {h1_discs}"
    assert dirichlet_mismatches == 0, f"Dirichlet mismatch count = {dirichlet_mismatches}"

    print(f"  Fundamental discriminants scanned in [-500, -3]: {len(fund_discs)}")
    print(f"  Exact h(D) = 1 Heegner discriminants ({len(h1_discs)}): {h1_discs}")
    print(f"  Dirichlet Analytic Class Number Formula match: {len(fund_discs)}/{len(fund_discs)} (0 mismatches!)")

    # Rabinowitsch Euler prime-generating polynomials n^2 + n + A for A = (1 - D)/4
    for D in [-7, -11, -19, -43, -67, -163]:
        A = (1 - D) // 4
        primes = [n * n + n + A for n in range(A - 1)]
        n_prime = sum(1 for v in primes if is_prime(v))
        assert n_prime == A - 1
        print(f"  D = {D:4d} (A = {A:2d}): n^2 + n + {A:2d} gives {n_prime:2d}/{A-1:2d} (100.0%) consecutive primes (n=0..{A-2})!")


def test_2_class_group_composition():
    print("\n" + "=" * 74)
    print("2. EXACT GAUSS CLASS GROUP Cl(D) COMPOSITION (C_2, C_3, C_2 x C_2, C_7)")
    print("=" * 74)

    # Cl(-20) ~= C_2: unique factorization breakdown in Z[sqrt(-5)]
    f20 = reduced_forms(-20)
    assert f20 == [(1, 0, 5), (2, 2, 3)]
    sq20 = compose_forms((2, 2, 3), (2, 2, 3), -20)
    assert sq20 == (1, 0, 5)
    print(f"  Cl(-20) [Z[sqrt(-5)]]: {f20} -> (2,2,3)^2 = {sq20} (C_2 ✓)")

    # Cl(-23) ~= C_3
    f23 = reduced_forms(-23)
    assert len(f23) == 3
    g23 = (2, 1, 3)
    p2 = compose_forms(g23, g23, -23)
    p3 = compose_forms(p2, g23, -23)
    assert p2 == (2, -1, 3) and p3 == (1, 1, 6)
    print(f"  Cl(-23) [h=3]: g=(2,1,3), g^2={p2}, g^3={p3} (C_3 ✓)")

    # Cl(-84) ~= C_2 x C_2 (non-cyclic Klein 4-group!)
    f84 = reduced_forms(-84)
    assert len(f84) == 4
    id84 = f84[0]
    orders84 = []
    for f in f84:
        sq = compose_forms(f, f, -84)
        assert sq == id84, f"Expected order <= 2 in Cl(-84), got {f}^2 = {sq}"
        orders84.append(1 if f == id84 else 2)
    print(f"  Cl(-84) [h=4]: forms = {f84}, orders = {orders84} (Klein C_2 x C_2 ✓)")

    # Cl(-71) ~= C_7 (cyclic order 7)
    f71 = reduced_forms(-71)
    assert len(f71) == 7
    gen = f71[1]  # (2, -1, 9) or (2, 1, 9)
    cur = gen
    orbit = [cur]
    for _ in range(6):
        cur = compose_forms(cur, gen, -71)
        orbit.append(cur)
    assert len(set(orbit)) == 7 and orbit[-1] == f71[0]
    print(f"  Cl(-71) [h=7]: generator {gen} sweeps all 7 reduced forms -> g^7 = {orbit[-1]} (C_7 ✓)")


def test_3_j_invariant_and_ramanujan_163():
    print("\n" + "=" * 74)
    print("3. COMPLEX MULTIPLICATION j((1+i*sqrt(|D|))/2) & RAMANUJAN e^{pi*sqrt(163)}")
    print("=" * 74)

    getcontext().prec = 64
    pi_val = pi_decimal(64)

    expected_roots = [
        (3, 0),
        (7, -15),
        (11, -32),
        (19, -96),
        (43, -960),
        (67, -5280),
        (163, -640320),
    ]
    for abs_D, cube_root in expected_roots:
        j_val = j_invariant_odd_heegner(abs_D, pi_val)
        j_exact = Decimal(cube_root ** 3)
        err = abs(j_val - j_exact)
        assert err < Decimal("1e-30"), f"j(-{abs_D}) err too large: {err}"
        print(f"  D = -{abs_D:3d}: j = ({cube_root:7d})^3 = {int(j_exact):22d} (60-digit err = {err:.2e})")

    # Ramanujan's Almost-Integer e^{pi * sqrt(163)}
    e_pi_163 = (pi_val * Decimal(163).sqrt()).exp()
    target_int = Decimal(640320 ** 3 + 744)
    diff = target_int - e_pi_163
    # Monster Moonshine first-order q-expansion prediction: 196884 * exp(-pi * sqrt(163))
    moonshine_pred = Decimal(196884) * (-pi_val * Decimal(163).sqrt()).exp()
    pred_err = abs(diff - moonshine_pred)

    print(f"\n  Ramanujan's Constant e^(pi*sqrt(163)):")
    print(f"    Value          = {str(e_pi_163)[:38]}")
    print(f"    640320^3 + 744 = {int(target_int)}")
    print(f"    Distance to Z  = {diff:.12e}  (12 consecutive 9s!)")
    print(f"    196884*e^(-pi*sqrt(163)) = {moonshine_pred:.12e} (Moonshine err = {pred_err:.2e})")
    assert diff > 0 and diff < Decimal("7.5e-13")
    assert pred_err < Decimal("1e-24")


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
const names = ['isFundamentalDisc', 'reducedForms', 'isPrime', 'HEEGNER_DATA'];
Object.assign(box, box.window); box.window = box;
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const forms = {}, rab = [];
for (let D = -3; D >= -500; D--) if (x.isFundamentalDisc(D)) forms[D] = x.reducedForms(D).length;
for (let A = 2; A <= 45; A++) {
  let streak = 0;
  while (streak < A - 1) { const v = streak * streak + streak + A; if (!x.isPrime(v)) break; streak++; }
  rab.push([A, streak === A - 1, x.isFundamentalDisc(1 - 4 * A), x.reducedForms(1 - 4 * A).length]);
}
console.log(JSON.stringify({ forms, rab, data: x.HEEGNER_DATA }));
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
    html, got = run_page("class_field_heegner_viz.html")
    for old in ("4118.9999", "33511.99", "4.77e+01", "end in twelve consecutive"):
        assert old not in html, f"withdrawn text still on page: {old}"
    assert 'id="labAbout"' in html
    assert "6.00e−45" in html and "3.12e−28" in html
    if got is None:
        return None
    for D, h in got["forms"].items():
        assert h == dirichlet_class_number(int(D)), (D, h)
    # Rabinowitsch: full prime run exactly when 1-4A is fundamental with h = 1
    for A, full, fund, h in got["rab"]:
        assert full == (fund and h == 1), (A, full, fund, h)
    assert [row for row in got["rab"] if row[0] == 7][0][1:] == [False, False, 1]

    getcontext().prec = 60
    pi_val = pi_decimal(60)
    getcontext().prec = 60
    for key, row in got["data"].items():
        d = int(key)
        value = (pi_val * Decimal(d).sqrt()).exp()
        target = -Decimal(row["c"]) ** 3 + 744
        assert int(row["intStr"].replace(",", "")) == int(target), (d, target)
        shown = row["expStr"].rstrip("…")
        assert str(value).startswith(shown), (d, shown, str(value)[:30])
        gap = abs(value - target)
        assert abs(float(row["diff"].replace("−", "-")) / float(gap) - 1) < 0.01, (d, row["diff"], gap)
        frac = str(value).split(".")[1]
        assert row["nines"] == len(frac) - len(frac.lstrip("9")), (d, row["nines"], frac[:15])
        assert abs(row["logErr"] + float(gap.log10())) < 0.01, (d, row["logErr"], -gap.log10())
    return got


def main():
    test_1_heegner_and_rabinowitsch()
    test_2_class_group_composition()
    test_3_j_invariant_and_ramanujan_163()
    print("\n" + "=" * 74)
    print("Computed checks of sections 1-3 passed.")
    print("=" * 74)
    if verify_page():
        print("Page class numbers, Rabinowitsch test and decimal table agree with this script.")
    print("ALL LAB #92 CHECKS PASSED")


if __name__ == "__main__":
    main()

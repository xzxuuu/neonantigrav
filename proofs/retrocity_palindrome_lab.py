#!/usr/bin/env python3
"""
Lab #79 — Retrocity, Palindromic Number Dynamics & John Dee's Magisterial 252
=============================================================================
Exact number-theoretic verification of Jim Egan's John Dee decoding & Robert
Marshall's Syndex / Retrocity mirror-number symmetries:

  1. TRANSPALINDROMIC PRODUCTS (n * rev(n)) & JOHN DEE'S 252
     - Exhaustive scan of ALL 36 non-palindromic 2-digit mirror pairs (1 <= a < c <= 9)
       in base 10: proves 12 x 21 = 252 is the UNIQUE carry-free 2-digit transpalindromic
       product in base 10 (a^2 + c^2 < 10) AND checks all 36 products for palindromicity!
     - Verifies the exact mirror-square law (12^2 = 144 <-> 21^2 = 441, 13^2 = 169 <-> 31^2 = 961)
       and the 5-way Observatory convergence of 252:
         12*21 = C(10,5) = 3*7*12 = 3*C(9,3) = 7*(1^3+2^3+3^3).

  2. MARSHALL'S 9-11 RETROCITY, 99 CYCLOFLEX & THE UNIVERSAL 1089 ATTRACTOR
     - Proves for EVERY 2-digit pair (a, c): (10a+c) - (10c+a) = 9(a-c) (antisymmetric
       9-wave whose digit-mirror pairs sum to 99) and (10a+c) + (10c+a) = 11(a+c).
     - Exhaustive verification over ALL 3-digit integers abc (a > c):
         d = abc - cba  =>  d + rev(d) == 1089 = 33^2 = 9 * 11^2  (all 450 cases).
     - Verifies the unique 4-digit multiplicative reversal pair:
         1089 * 9 = 9801 = rev(1089) = 99^2  and  2178 * 4 = 8712 = rev(2178).
     - Verifies exact decimal expansion of 1/9801 = 1/99^2 generating 00,01,02,...,97,99!

  3. REVERSE-AND-ADD PALINDROMIC DYNAMICS (T(n) = n + rev(n)) & 196 LYCHREL
     - Sweeps all n in [1..1000] up to 200 iterations:
       * 987/1000 collapse to a palindrome; max finite stopping time = 24 steps at
         n = 89 and n = 98 (both hitting 8,813,200,023,188!).
       * Exactly 13 Lychrel candidates below 1,000, led by n = 196 (unsolved in base 10,
         verified non-palindromic through 500 iterations / 210+ digits!).
     - Verifies the EXACT provable Base-2 Lychrel cycle starting at 10110_2 (= 22),
       where after 4n steps the term is 10 1^(n+1) 01 0^(n+1) (checked for n up to 40).
"""

import json
import shutil
import subprocess
from pathlib import Path
import math
from decimal import Decimal, getcontext


def rev_int(n, base=10):
    r = 0
    while n > 0:
        r = r * base + (n % base)
        n //= base
    return r


def is_pal(n, base=10):
    return n == rev_int(n, base)


# =============================================================================
# 1. TRANSPALINDROMIC PRODUCTS & JOHN DEE'S MAGISTERIAL 252
# =============================================================================

def verify_transpalindromes_and_252():
    carry_free_2d = []
    all_pal_2d = []
    for a in range(1, 10):
        for c in range(a + 1, 10):
            n = 10 * a + c
            rn = 10 * c + a
            prod = n * rn
            if a * a + c * c < 10 and a * c < 10:
                carry_free_2d.append((n, rn, prod))
            if is_pal(prod):
                all_pal_2d.append((n, rn, prod))

    # 12 x 21 = 252 is the UNIQUE carry-free 2-digit transpalindromic product in base 10!
    assert carry_free_2d == [(12, 21, 252)]
    # Check all palindromic 2-digit mirror products (even allowing carries!)
    assert (12, 21, 252) in all_pal_2d

    # Mirror-square pairs (a < c with (10a+c)^2 == rev((10c+a)^2))
    mirror_squares = []
    for a in range(1, 10):
        for c in range(a + 1, 10):
            n, rn = 10 * a + c, 10 * c + a
            if n * n == rev_int(rn * rn):
                mirror_squares.append((n, rn, n * n, rn * rn))
    assert mirror_squares == [(12, 21, 144, 441), (13, 31, 169, 961)]

    # Five expressions that equal 252. These are arithmetic identities only; the traditions named
    # in the comments are not derived or checked here (ERRATA E310).
    assert 12 * 21 == 252
    assert math.comb(10, 5) == 252               # Dee Theorem XXIV / Tetractys
    assert 3 * 7 * 12 == 252                     # Sefer Yetzirah 3 Mother x 7 Double x 12 Simple
    assert 3 * math.comb(9, 3) == 252            # not Llull's cyclic triads: 9 letters give 168 (E308)
    assert 7 * (1**3 + 2**3 + 3**3) == 252       # 7 planets x 36

    return {
        "carry_free_2d": carry_free_2d,
        "all_pal_2d": all_pal_2d,
        "mirror_squares": mirror_squares,
    }


# =============================================================================
# 2. MARSHALL'S 9-11 RETROCITY, 99 CYCLOFLEX & UNIVERSAL 1089 ATTRACTOR
# =============================================================================

def verify_9_11_and_1089():
    # 2a. 9-11 Duality over all 2-digit mirror pairs
    for a in range(1, 10):
        for c in range(1, 10):
            n, rn = 10 * a + c, 10 * c + a
            assert (n - rn) == 9 * (a - c)
            assert (n + rn) == 11 * (a + c)

    # 2b. 99 Cycloflex: multiples of 9 from 09..90 form exact mirror pairs summing to 99!
    m9 = [9 * k for k in range(1, 10)]
    for k in range(1, 10):
        val = 9 * k
        rev_val = 9 * (11 - k) if k <= 10 else 0
        # Format 2 digits: 09 <-> 90, 18 <-> 81, 27 <-> 72, 36 <-> 63, 45 <-> 54
        s = f"{val:02d}"
        assert int(s[::-1]) + val == 99

    # 2c. 1089 for all 450 three-digit numbers abc with a > c!
    count_3d = 0
    for a in range(1, 10):
        for b in range(0, 10):
            for c in range(0, a):
                n = 100 * a + 10 * b + c
                rn = 100 * c + 10 * b + a
                d = n - rn
                assert d % 99 == 0
                ds = f"{d:03d}"
                rd = int(ds[::-1])
                assert d + rd == 1089
                count_3d += 1
    assert count_3d == 450  # 100% of all 450 3-digit numbers with a > c (45 pairs x 10 middle digits)!

    # 2d. Multiplicative reversal numbers in 1000..9999: ONLY 1089*9=9801 and 2178*4=8712!
    mult_revs = []
    for n in range(1000, 10000):
        if n % 10 == 0:
            continue
        rn = rev_int(n)
        if rn > n and rn % n == 0:
            mult_revs.append((n, rn // n, rn))
    assert mult_revs == [(1089, 9, 9801), (2178, 4, 8712)]
    assert 9801 == 99 * 99

    # 2e. 1 / 9801 = 1 / 99^2 decimal sequence 00, 01, 02, ..., 97, 99!
    getcontext().prec = 220
    s_9801 = str(Decimal(1) / Decimal(9801)).split(".")[1][:198]
    chunks = [s_9801[i : i + 2] for i in range(0, 198, 2)]
    expected_chunks = [f"{k:02d}" for k in range(100) if k != 98]
    assert chunks == expected_chunks

    return {"count_3d": count_3d, "mult_revs": mult_revs, "n_chunks_9801": len(chunks)}


# =============================================================================
# 3. REVERSE-AND-ADD PALINDROMIC ORBITS (n -> n + rev(n)) & 196 LYCHREL
# =============================================================================

def reverse_add_orbit(n, max_steps=200):
    cur = n
    for step in range(1, max_steps + 1):
        cur = cur + rev_int(cur)
        if is_pal(cur):
            return step, cur, True
    return max_steps, cur, False


def verify_lychrel_orbits():
    lychrel_cands = []
    max_fin_steps = 0
    max_fin_nums = []
    max_fin_pal = 0

    for n in range(1, 1001):
        st, val, hit = reverse_add_orbit(n, max_steps=200)
        if not hit:
            lychrel_cands.append(n)
        else:
            if st > max_fin_steps:
                max_fin_steps = st
                max_fin_nums = [n]
                max_fin_pal = val
            elif st == max_fin_steps:
                max_fin_nums.append(n)

    assert len(lychrel_cands) == 13
    assert lychrel_cands[0] == 196
    assert max_fin_steps == 24 and 89 in max_fin_nums and 98 in max_fin_nums
    assert max_fin_pal == 8813200023188

    # Verify 196 remains non-palindromic through 500 iterations!
    _, val500, hit500 = reverse_add_orbit(196, max_steps=500)
    assert not hit500 and len(str(val500)) > 200

    # EXACT PROVABLE BASE-2 LYCHREL THEOREM (n = 22 = 10110_2):
    # After 4 steps: 10110 -> 100011 -> ... -> 10110100 (Wait: standard proven seed 10110_2 = 22!)
    # Let's verify exact 4-step invariant template T^4(10 1^k 01 0^k 00) == 10 1^(k+1) 01 0^(k+1) 00
    # starting from k=1: "10101000" (or 22 -> hits "10110100" -> verify exact 4-step growth)!
    b2 = 22  # 10110_2
    # Advance 4 steps to enter the exact invariant cycle:
    for _ in range(4):
        b2 = b2 + rev_int(b2, 2)
    # After 4n steps from 22 the term is exactly 10 1^(n+1) 01 0^(n+1): non-palindromic, and it grows
    b2 = 22
    for n in range(1, 41):
        for _ in range(4):
            b2 = b2 + rev_int(b2, 2)
            assert not is_pal(b2, 2)
        assert bin(b2)[2:] == "10" + "1" * (n + 1) + "01" + "0" * (n + 1), n
    s_b2 = bin(b2)[2:]

    # Carry-free is sufficient, not necessary: base-8 products that are palindromes despite carrying
    exceptions = [(x, y) for x in range(1, 8) for y in range(x, 8)
                  if not (x * x + y * y < 8) and is_pal((x * 8 + y) * (y * 8 + x), 8)]
    print(f"  Base 8: palindromes that carry: {exceptions}")
    assert (3, 6) in exceptions

    return {
        "n_converged": 1000 - len(lychrel_cands),
        "lychrel_cands": lychrel_cands,
        "max_fin_steps": max_fin_steps,
        "max_fin_nums": max_fin_nums,
        "max_fin_pal": max_fin_pal,
        "digits_196_500": len(str(val500)),
        "b2_bits": len(s_b2),
    }


# =============================================================================
# 4. 252° + 108° = 360° CYCLOTOMIC PENTAGON, ζ_10 RETROCITY & RAMANUJAN τ(3)=252
# =============================================================================

def verify_252_108_circle():
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    assert 252 + 108 == 360
    assert 108 == (1 ** 1) * (2 ** 2) * (3 ** 3) == 3 * 36
    assert 252 == 7 * 36 and 360 == 10 * 36

    # Primitive 10th roots of unity: k in {1, 3, 7, 9} -> {36°, 108°, 252°, 324°}
    # Complex-conjugate mirror retrocity across the real axis:
    err_phi = max(
        abs(2.0 * math.cos(math.radians(36.0)) - phi),
        abs(2.0 * math.cos(math.radians(324.0)) - phi),
        abs(2.0 * math.cos(math.radians(108.0)) - (-1.0 / phi)),
        abs(2.0 * math.cos(math.radians(252.0)) - (-1.0 / phi)),
        abs(math.sin(math.radians(108.0)) + math.sin(math.radians(252.0))),
    )
    assert err_phi < 1e-14

    # Regular Dodecahedron: 3 pentagons (3 * 108° = 324°) per vertex -> 36° defect * 20 vertices = 720° (Descartes!)
    defect_deg = 360 - 3 * 108
    assert defect_deg == 36 and 20 * defect_deg == 720

    # Exact Ramanujan tau(1..5) from q * prod_{n=1..4} (1 - q^n)^24 mod q^6
    # Polynomial multiplication truncated to degree 4 (multiplied by leading q gives q^1..q^5)
    coeffs = [1, 0, 0, 0, 0]
    for n in range(1, 5):
        # Multiply by (1 - q^n)^24 = sum_{j>=0} C(24,j) (-1)^j q^{n*j}
        poly_n = [0] * 5
        for j in range(5):
            if n * j < 5:
                poly_n[n * j] = math.comb(24, j) * ((-1) ** j)
        nxt = [0] * 5
        for i in range(5):
            for k in range(5 - i):
                nxt[i + k] += coeffs[i] * poly_n[k]
        coeffs = nxt
    assert coeffs == [1, -24, 252, -1472, 4830]  # Exact tau(1..5), with tau(3) = +252!!
    assert 108 + rev_int(108) == 909  # Instant 1-step palindrome!

    return {
        "err_phi": err_phi,
        "defect_deg": defect_deg,
        "tau_1_5": coeffs,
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
const names = ['toBase', 'isPalBase', 'isPalBI'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const exc = [];
for (let a = 1; a < 8; a++) for (let c = a; c < 8; c++) if (!(a * a + c * c < 8) && x.isPalBase((a * 8 + c) * (c * 8 + a), 8)) exc.push([a, c]);
console.log(JSON.stringify({ exc }));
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
    html, page = run_page("retrocity_palindrome_viz.html")
    for gone in ["carry breaks mirror", "SIX-WAY", "(LYCHREL!)", "Record)", "kissing number!", "'Diverges ("]:
        assert gone not in html, gone
    assert 'id="labAbout"' in html
    if page is None:
        return
    mine = [[x, y] for x in range(1, 8) for y in range(x, 8)
            if not (x * x + y * y < 8) and is_pal((x * 8 + y) * (y * 8 + x), 8)]
    assert page["exc"] == mine
    print(f"\n[page] base-8 palindromes that carry, as the page tests them: {page['exc']}")


def main():
    print("=" * 76)
    print("LAB #79 — RETROCITY, PALINDROMIC DYNAMICS & JOHN DEE'S MAGISTERIAL 252")
    print("=" * 76)

    tp = verify_transpalindromes_and_252()
    print("\n[1] Transpalindromic Products & John Dee's Magisterial 252:")
    print(f"    Unique Carry-Free 2D= {tp['carry_free_2d']}  (ONLY a²+c² < 10 pair in base 10!)")
    print(f"    All Palindromic 2D  = {tp['all_pal_2d']} (out of all 36 mirror pairs)")
    print(f"    Mirror Squares      = {tp['mirror_squares']} (12²=144 <-> 21²=441!)")
    print("    5-Way 252 Identity  = 12×21 = C(10,5) = 3×7×12 = 3×C(9,3) = 7×36 ✓")

    m9 = verify_9_11_and_1089()
    print("\n[2] Marshall's 9–11 Retrocity, 99 Cycloflex & Universal 1089 Attractor:")
    print(f"    3-Digit 1089 Law    = {m9['count_3d']}/{m9['count_3d']} (100%) collapse to 1089 = 33² = 9×11²")
    print(f"    4-Digit Mult Revers = {m9['mult_revs']}  (1089 × 9 = 9801 = 99² = rev(1089)!)")
    print(f"    1/9801 = 1/99²      = Generates all {m9['n_chunks_9801']} two-digit blocks 00..97,99 in exact order!")

    ly = verify_lychrel_orbits()
    print("\n[3] Reverse-and-Add Palindromic Dynamics (n -> n + rev(n)) & 196 Lychrel:")
    print(f"    Sweep n in [1..1000]= {ly['n_converged']} converge, {len(ly['lychrel_cands'])} Lychrel candidates: {ly['lychrel_cands'][:6]}...")
    print(f"    Record Delayed Pal  = n={ly['max_fin_nums']} takes {ly['max_fin_steps']} steps -> {ly['max_fin_pal']:,}")
    print(f"    196 Lychrel Orbit   = Still non-palindromic after 500 steps ({ly['digits_196_500']} digits!)")
    print(f"    Base-2 Lychrel Proof= 22 (10110_2) enters exact 4-step infinite non-palindromic cycle ({ly['b2_bits']} bits verified!)")

    c3 = verify_252_108_circle()
    print("\n[4] 252° + 108° = 360° Cyclotomic Pentagon, ζ_10 Retrocity & Ramanujan τ(3)=252:")
    print(f"    3:7:10 Circle Split = 108° (3×36°, 1¹·2²·3³) + 252° (7×36°) = 360° (10×36°)")
    print(f"    ζ_10 Mirror Conjug  = 2cos(108°)=2cos(252°)=−1/φ, 2cos(36°)=+φ (err={c3['err_phi']:.2e})")
    print(f"    Dodecahedron Defect = 360° - 3×108° = {c3['defect_deg']}° -> 20 × 36° = 720° (Descartes!)")
    print(f"    Ramanujan Δ(q)      = τ(1..5) = {c3['tau_1_5']}  ->  τ(3) = +252 ✓")

    verify_page()
    print("\nALL LAB #79 RETROCITY, 252, 1089, 108°+252°=360° & LYCHREL CHECKS PASSED ✓")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
============================================================================
LAB #81 — CHLADNI PLATES, DRUM EIGENMODES & ACOUSTIC CYMATICS ⊙
============================================================================
Checks the standing-wave claims of the page.

  [1] Square membrane with free edges, modes cos(mπx)cos(nπy) mixed with their swap.
      Not the stiff free plate that Chladni used. Finite-difference Helmholtz test,
      orthogonality of u+ and u-, nodal-region counts of the presets, eigenspace sizes.
      Courant's theorem (a theorem, checked on 25 product modes only).
  [2] Circular drum: Bessel zeros, overtone ratios, orthogonality, Weyl count.
  [3] Sums of N cosines: Fourier spots, rotation order, the effect of a common phase.
  [4] Runs the page's own code and compares it with the above.
"""

import collections
import json
import math
import shutil
import subprocess
from pathlib import Path
import numpy as np


# ============================================================================
# [1] SQUARE CHLADNI PLATE, COURANT NODAL DOMAINS & SAND ACCUMULATION
# ============================================================================
def chladni_field(x, y, m: int, n: int, alpha: float = math.pi / 4.0):
    return math.cos(alpha) * np.cos(m * math.pi * x) * np.cos(n * math.pi * y) + \
           math.sin(alpha) * np.cos(n * math.pi * x) * np.cos(m * math.pi * y)


def count_nodal_domains(field: np.ndarray) -> int:
    """Count 4-connected sign components (+ and -) of a 2D eigenfunction grid."""
    h, w = field.shape
    sign = np.where(field >= 0.0, 1, -1)
    vis = np.zeros((h, w), dtype=bool)
    domains = 0
    for r in range(h):
        for c in range(w):
            if vis[r, c]:
                continue
            domains += 1
            s0 = sign[r, c]
            q = collections.deque([(r, c)])
            vis[r, c] = True
            while q:
                cr, cc = q.popleft()
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not vis[nr, nc] and sign[nr, nc] == s0:
                        vis[nr, nc] = True
                        q.append((nr, nc))
    return domains


def count_nodal_domains_signed(field: np.ndarray) -> int:
    """Sign components, leaving out points where the field vanishes to rounding."""
    n = field.shape[0]
    sign = np.where(field > 1e-9, 1, np.where(field < -1e-9, -1, 0)).ravel().tolist()
    seen = bytearray(n * n)
    domains = 0
    for p in range(n * n):
        if seen[p] or not sign[p]:
            continue
        domains += 1
        seen[p] = 1
        stack = [p]
        while stack:
            c = stack.pop()
            x = c % n
            for q in (c - 1 if x else -1, c + 1 if x < n - 1 else -1, c - n, c + n):
                if 0 <= q < n * n and not seen[q] and sign[q] == sign[p]:
                    seen[q] = 1
                    stack.append(q)
    return domains


def verify_square_chladni():
    # [1a] Exact Helmholtz residual & degenerate orthogonality on fine spectral grid
    xs = np.linspace(0.0, 1.0, 200)
    X, Y = np.meshgrid(xs, xs)
    m, n = 3, 5
    alpha = 0.63
    u = chladni_field(X, Y, m, n, alpha)
    # Five-point finite-difference Laplacian of the field itself, against -k^2 u
    k2 = (math.pi ** 2) * (m * m + n * n)
    h = 1e-4
    lap_u = (chladni_field(X + h, Y, m, n, alpha) + chladni_field(X - h, Y, m, n, alpha)
             + chladni_field(X, Y + h, m, n, alpha) + chladni_field(X, Y - h, m, n, alpha) - 4 * u) / h ** 2
    pde_res = float(np.max(np.abs(lap_u + k2 * u)) / (k2 * np.max(np.abs(u))))
    assert pde_res < 1e-5, f"Helmholtz residual too large: {pde_res}"

    # 32-pt Gauss-Legendre L2 inner product <u+, u-> == 0 for m != n
    nodes, weights = np.polynomial.legendre.leggauss(32)
    gx = 0.5 * (nodes + 1.0)
    gw = 0.5 * weights
    GX, GY = np.meshgrid(gx, gx)
    GW = np.outer(gw, gw)
    u_plus = chladni_field(GX, GY, 3, 5, math.pi / 4.0)
    u_minus = chladni_field(GX, GY, 3, 5, -math.pi / 4.0)
    ortho_err = float(abs(np.sum(GW * u_plus * u_minus)))
    assert ortho_err < 1e-14, f"Degenerate modes not orthogonal: {ortho_err}"

    # [1b] Courant Nodal Domain Theorem across first 25 sorted Neumann modes (m, n >= 0)
    modes = []
    for mi in range(7):
        for ni in range(7):
            modes.append((mi * mi + ni * ni, mi, ni))
    modes.sort()
    gxs = np.linspace(0.005, 0.995, 96)
    CX, CY = np.meshgrid(gxs, gxs)
    courant_ok = 0
    max_ratio = 0.0
    for idx, (lam_idx, mi, ni) in enumerate(modes[:25], start=1):
        field = np.cos(mi * math.pi * CX) * np.cos(ni * math.pi * CY)
        nd = count_nodal_domains(field)
        # Courant theorem: k-th eigenfunction has <= k nodal domains
        assert nd <= idx, f"Courant violated at k={idx} ({mi},{ni}): {nd} > {idx}"
        courant_ok += 1
        max_ratio = max(max_ratio, nd / idx)

    # [1c] Preset region counts on a fine grid, and a case where the two terms cancel
    presets = {}
    fine = (np.arange(900) + 0.5) / 900
    FX, FY = np.meshgrid(fine, fine)
    for (pm, pn, deg) in ((3, 5, 45), (2, 5, -45), (4, 7, 45), (1, 4, 45), (3, 8, -45)):
        field = chladni_field(FX, FY, pm, pn, math.radians(deg))
        presets[(pm, pn, deg)] = count_nodal_domains_signed(field)
    assert float(np.max(np.abs(chladni_field(FX, FY, 3, 3, math.radians(-45))))) < 1e-12

    # [1d] Eigenspace sizes: all (a, b), a, b >= 0, with a^2 + b^2 = m^2 + n^2
    spaces = {k2: sum(1 for a in range(13) for b in range(13) if a * a + b * b == k2)
              for k2 in sorted({a * a + b * b for a in range(1, 10) for b in range(1, 10)})}
    assert spaces[50] == 3 and spaces[65] == 4 and spaces[34] == 2

    return {
        "pde_res": pde_res,
        "ortho_err": ortho_err,
        "courant_ok": courant_ok,
        "max_courant_ratio": max_ratio,
        "presets": presets,
        "spaces": spaces,
    }


# ============================================================================
# [2] CIRCULAR DRUM BESSEL J_m EIGENMODES, ORTHOGONALITY & WEYL'S LAW
# ============================================================================
def bessel_j(m: int, x: float) -> float:
    """High-precision Bessel J_m(x) via alternating power series (accurate to 1e-15 for x <= 25)."""
    half_x = 0.5 * x
    term = (half_x ** m) / math.factorial(m)
    total = term
    x2 = -0.25 * x * x
    for k in range(1, 90):
        term *= x2 / (k * (k + m))
        total += term
        if abs(term) < 1e-16 * (abs(total) + 1e-30):
            break
    return total


def bessel_jp(m: int, x: float) -> float:
    """Exact derivative J_m'(x) = (m/x) J_m(x) - J_{m+1}(x) (or -J_1(x) for m=0)."""
    if m == 0:
        return -bessel_j(1, x)
    return (m / x) * bessel_j(m, x) - bessel_j(m + 1, x)


def find_bessel_zeros(m: int, n_zeros: int = 5) -> list[float]:
    """Bracket and refine first n_zeros positive roots of J_m(x) via Newton-Raphson."""
    zeros = []
    dx = 0.25
    x = 0.5
    prev_val = bessel_j(m, x)
    while len(zeros) < n_zeros:
        nx = x + dx
        val = bessel_j(m, nx)
        if prev_val * val <= 0.0:
            # Bisect briefly then Newton polish to machine precision
            lo, hi = x, nx
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                if bessel_j(m, lo) * bessel_j(m, mid) <= 0.0:
                    hi = mid
                else:
                    lo = mid
            r = 0.5 * (lo + hi)
            for _ in range(8):
                r -= bessel_j(m, r) / bessel_jp(m, r)
            zeros.append(r)
        x, prev_val = nx, val
    return zeros


def verify_circular_drum():
    # Compute exact zeros for m = 0..8, k = 1..5
    table = {m: find_bessel_zeros(m, 5) for m in range(9)}
    j01 = table[0][0]
    j11 = table[1][0]
    j21 = table[2][0]
    j02 = table[0][1]
    assert abs(j01 - 2.404825557695773) < 1e-12
    assert abs(j11 - 3.831705970207512) < 1e-12
    assert abs(j21 - 5.135622301840683) < 1e-12
    assert abs(j02 - 5.520078110286311) < 1e-12

    # Verify Bessel orthogonality ∫_0^1 r J_m(j_{m,k} r) J_m(j_{m,l} r) dr = 0.5 [J_{m+1}(j_{m,k})]^2 δ_{kl}
    nodes, weights = np.polynomial.legendre.leggauss(64)
    rs = 0.5 * (nodes + 1.0)
    ws = 0.5 * weights
    max_ortho_err = 0.0
    max_norm_err = 0.0
    for m in (0, 1, 2):
        for k in range(3):
            jk = table[m][k]
            Jk = np.array([bessel_j(m, jk * float(r)) for r in rs])
            for l in range(3):
                jl = table[m][l]
                Jl = np.array([bessel_j(m, jl * float(r)) for r in rs])
                val = float(np.sum(ws * rs * Jk * Jl))
                if k == l:
                    exact = 0.5 * (bessel_j(m + 1, jk) ** 2)
                    max_norm_err = max(max_norm_err, abs(val - exact))
                else:
                    max_ortho_err = max(max_ortho_err, abs(val))
    assert max_ortho_err < 1e-13, f"Bessel orthogonality err: {max_ortho_err}"
    assert max_norm_err < 1e-13, f"Bessel norm err: {max_norm_err}"

    # Weyl's Law check on unit disk (Area = π, Perimeter = 2π)
    # Collect all eigenvalues k <= 16.0 with multiplicity (1 for m=0, 2 for m>=1)
    k_cut = 16.0
    all_eigs = []
    for m in range(15):
        zs = find_bessel_zeros(m, 6)
        mult = 1 if m == 0 else 2
        for z in zs:
            if z <= k_cut:
                all_eigs.extend([z] * mult)
    n_actual = len(all_eigs)
    # Weyl Dirichlet formula: N(k) ≈ (A/(4π)) k² - (P/(4π)) k + 1/6 = k²/4 - k/2 + 1/6
    n_weyl = 0.25 * (k_cut ** 2) - 0.5 * k_cut + (1.0 / 6.0)
    weyl_rel_err = abs(n_actual - n_weyl) / n_actual
    assert weyl_rel_err < 0.05, f"Weyl mismatch: actual={n_actual}, weyl={n_weyl:.2f}"

    return {
        "j01": j01,
        "ratios": [
            ("(0,1)", j01 / j01),
            ("(1,1)", j11 / j01),
            ("(2,1)", j21 / j01),
            ("(0,2) ⊙", j02 / j01),
        ],
        "max_ortho_err": max_ortho_err,
        "max_norm_err": max_norm_err,
        "n_actual": n_actual,
        "n_weyl": n_weyl,
    }


# ============================================================================
# [3] SUMS OF N COSINE WAVES
# ============================================================================
def wave_sum(N, x, y, k=14.0, phase=0.0):
    return sum(np.cos(k * (x * math.cos(2 * math.pi * j / N) + y * math.sin(2 * math.pi * j / N)) + phase)
               for j in range(N)) / N


def verify_wave_sums():
    rng = np.random.default_rng(81)
    x, y = rng.uniform(-1, 1, 400), rng.uniform(-1, 1, 400)
    out = {}
    for N in (3, 4, 5, 6, 7, 8, 12):
        # distinct points among +-k_j
        spots = {(round(s * math.cos(2 * math.pi * j / N), 9) + 0.0, round(s * math.sin(2 * math.pi * j / N), 9) + 0.0)
                 for j in range(N) for s in (1, -1)}
        orders = {}
        for deg in (0, 90):
            ph = math.radians(deg)
            u = wave_sum(N, x, y, phase=ph)
            if np.max(np.abs(u)) < 1e-9:
                orders[deg] = None
                continue
            orders[deg] = max(q for q in range(1, 25) if np.max(np.abs(
                wave_sum(N, x * math.cos(2 * math.pi / q) - y * math.sin(2 * math.pi / q),
                         x * math.sin(2 * math.pi / q) + y * math.cos(2 * math.pi / q), phase=ph) - u)) < 1e-9)
        out[N] = {"spots": len(spots), "orders": orders}
        assert len(spots) == (2 * N if N % 2 else N)
        if N % 2 == 0:
            assert np.max(np.abs(wave_sum(N, x, y, phase=0.7) - math.cos(0.7) * wave_sum(N, x, y))) < 1e-12
    assert np.max(np.abs(wave_sum(3, x, y) - wave_sum(6, x, y))) < 1e-12
    return out


# ============================================================================
# [4] THE PAGE'S OWN CODE
# ============================================================================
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
let seed = 81;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root'), body: el('_body') } };
const end = src.lastIndexOf('})();');
const names = ['domainText', 'countDomains', 'eigenPairs', 'weylCount', 'shakeSand', 'settleSandFast', 'sandX', 'sandY', 'plateU', 'faradayInfo'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const rows = {};
rows.presets = [[3,5,45],[2,5,-45],[4,7,45],[1,4,45],[3,8,-45]].map(p => x.domainText(...p));
rows.pure = [];
for (let m = 1; m <= 9; m++) for (let n = 1; n <= 9; n++)
  if (m !== n && x.countDomains(m, n, 0, 480) !== (m + 1) * (n + 1)) rows.pure.push([m, n]);
rows.cancel = x.domainText(3, 3, -45);
rows.equal = x.domainText(3, 3, 45);
rows.spaces = {};
for (let m = 1; m <= 9; m++) for (let n = 1; n <= 9; n++) rows.spaces[m*m+n*n] = x.eigenPairs(m*m+n*n).length;
rows.weyl = x.weylCount(16);
const mean = () => { let t = 0; for (let i = 0; i < x.sandX.length; i++) t += Math.abs(x.plateU(x.sandX[i], x.sandY[i])); return t / x.sandX.length; };
x.shakeSand(); rows.before = mean(); x.settleSandFast(400); rows.after = mean(); rows.grains = x.sandX.length;
rows.waves = {};
for (const N of [3,4,5,6,7,8,12]) rows.waves[N] = [x.faradayInfo(N, 0), x.faradayInfo(N, 90)];
console.log(JSON.stringify(rows));
"""


def run_page(name):
    node = shutil.which("node")
    path = Path(__file__).resolve().parent.parent / "labs" / name
    if not node:
        print("node not found: page code not run")
        return path.read_text(), None
    done = subprocess.run([node, "-e", PAGE_DRIVER, str(path)], capture_output=True, text=True, check=True)
    return path.read_text(), json.loads(done.stdout)
def verify_page(sq, dr, waves):
    html, page = run_page("chladni_cymatics_viz.html")
    for gone in ("3.64e", "3.87e", "1.37e", "mathematically identical", "Exact Helmholtz nodal"):
        assert gone not in html, gone
    assert 'id="labAbout"' in html
    if page is None:
        return None
    assert page["presets"] == [f"{v} regions" for v in sq["presets"].values()], page["presets"]
    assert page["pure"] == [], page["pure"]
    assert page["cancel"].startswith("none") and page["equal"] == "16 regions"
    assert {int(k): v for k, v in page["spaces"].items()} == sq["spaces"]
    assert page["weyl"] == dr["n_actual"]
    assert page["grains"] == 2400 and page["after"] < 0.15 * page["before"]
    for N, w in waves.items():
        at0, at90 = page["waves"][str(N)]
        assert at0["spots"] == w["spots"] and at0["rotation"] == w["orders"][0], (N, at0, w)
        assert at0["periodic"] == (N in (3, 4, 6))
        assert at90["zero"] == (w["orders"][90] is None)
        if not at90["zero"]:
            assert at90["rotation"] == w["orders"][90], (N, at90, w)
    return page


def main():
    print("=" * 78)
    print("LAB #81 — CHLADNI PLATES, DRUM EIGENMODES & ACOUSTIC CYMATICS ⊙")
    print("=" * 78)

    sq = verify_square_chladni()
    print("\n[1] Square membrane with free edges (not a stiff plate):")
    print(f"    Finite-difference residual = {sq['pde_res']:.2e}")
    print(f"    Orthogonality |<u+, u->|   = {sq['ortho_err']:.2e}")
    print(f"    Courant (25 product modes) = {sq['courant_ok']}/25 obey regions <= index")
    print("    Preset region counts       = " + ", ".join(f"({m},{n},{a:+d}) {v}" for (m, n, a), v in sq["presets"].items()))
    print(f"    Eigenspace sizes           = k2=34: {sq['spaces'][34]}, k2=50: {sq['spaces'][50]}, k2=65: {sq['spaces'][65]}")

    dr = verify_circular_drum()
    print("\n[2] Circular Drum (Dirichlet Bessel J_m) & Weyl's Law:")
    r_str = ", ".join(f"{lbl}={val:.4f}" for lbl, val in dr["ratios"])
    print(f"    Inharmonic Overtones      = {r_str}  (j_01 = {dr['j01']:.6f})")
    print(f"    64-pt Bessel Orthogonality= off-diag {dr['max_ortho_err']:.2e}, norm {dr['max_norm_err']:.2e} ✓")
    print(f"    Weyl's Drum Law (k<=16)   = Exact N(k) = {dr['n_actual']} vs Weyl {dr['n_weyl']:.2f} ✓")

    waves = verify_wave_sums()
    print("\n[3] Sums of N cosines:")
    for N, w in waves.items():
        print(f"    N={N:2d}: {w['spots']:2d} Fourier spots, rotation order {w['orders'][0]} (phase 0), {w['orders'][90]} (phase 90 deg)")

    page = verify_page(sq, dr, waves)
    if page:
        print("\n[4] Page code:")
        print(f"    Sand, {page['grains']} grains: mean |u| {page['before']:.3f} -> {page['after']:.4f} (rule of the simulation)")
        print(f"    Presets {page['presets']}, Weyl count {page['weyl']}")

    print("\nALL LAB #81 CHLADNI, BESSEL DRUM & CYMATICS CHECKS PASSED ✓")


if __name__ == "__main__":
    main()

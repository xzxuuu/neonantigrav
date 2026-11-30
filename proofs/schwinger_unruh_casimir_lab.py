#!/usr/bin/env python3
"""
Lab #95 — Schwinger Pair Production, Unruh Thermal Bath & Casimir Vacuum Energy
===============================================================================
Numbers behind the page, and checks of the page against them:
  1. Schwinger: E_c, the WKB action pi E_c / E, and the rate (E/E_c)^2 sum n^-2 exp(-n pi E_c/E).
  2. Unruh: hyperbola, thermal occupation and entropy of the wedge (the relation
     |alpha|^2 - |beta|^2 = 1 and T_U(kappa) = T_H are algebraic identities, not tests).
  3. Casimir: zeta(-1), zeta(-3) by heat kernel; ideal-mirror E/A = -(pi^2 hbar c / 6 d^3) zeta(-3);
     a plasma-model metal (hbar w_p = 9 eV assumed, T = 0) by the Lifshitz formula.
  4. The page: its rate, pair appearances, barrier width, hyperbola placement and metal curve.
"""

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np

# Exact SI constants (CODATA 2018)
HBAR = 1.054571817e-34
C = 2.99792458e8
E_CHG = 1.602176634e-19
M_E = 9.1093837015e-31
KB = 1.380649e-23
G_NEWTON = 6.67430e-11


def test_1_schwinger_pair_production():
    print("=" * 74)
    print("1. SCHWINGER PAIR PRODUCTION & DIRAC-SEA WKB TUNNELING")
    print("=" * 74)

    E_c = (M_E ** 2 * C ** 3) / (E_CHG * HBAR)
    B_c = (M_E ** 2 * C ** 2) / (E_CHG * HBAR)
    print(f"  Schwinger Critical QED Field: E_c = {E_c:.6e} V/m  |  B_c = {B_c:.6e} T")

    # Verify exact WKB Dirac-sea tunneling action S_WKB = 2 * int_{-1}^{+1} sqrt(1 - u^2) du * (E_c / E) = pi * E_c / E
    # Use smooth trig substitution u = sin(theta) -> 2 * int_{-pi/2}^{pi/2} cos^2(theta) dtheta = pi!
    thetas = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 4001)
    dth = thetas[1] - thetas[0]
    cos2 = np.cos(thetas) ** 2
    # Simpson / trapezoid on periodic smooth integrand cos^2 over [-pi/2, pi/2]
    wkb_coeff = float(2.0 * np.sum(cos2[:-1]) * dth)
    wkb_err = abs(wkb_coeff - math.pi)
    print(f"  Exact WKB Dirac-Sea Action S_WKB/(E_c/E) = {wkb_coeff:.15f} vs pi (err = {wkb_err:.2e})")
    assert wkb_err < 1e-12

    # Multi-instanton Euler-Heisenberg Schwinger rate factor sum_{n=1}^inf n^-2 exp(-n*pi*E_c/E)
    def schwinger_sum(ratio: float) -> float:
        return sum((1.0 / (n * n)) * math.exp(-n * math.pi / ratio) for n in range(1, 30))

    for ratio in [0.05, 0.10, 0.25, 0.50, 1.00, 2.00]:
        s_full = schwinger_sum(ratio)
        s_lead = math.exp(-math.pi / ratio)
        rel_inst = (s_full - s_lead) / max(1e-300, s_lead)
        print(f"  E/E_c = {ratio:4.2f}: exp(-pi*E_c/E) = {s_lead:.3e} | full sum = {s_full:.3e} (multi-instanton +{100*rel_inst:.2f}%)")

    assert schwinger_sum(0.05) < 1e-26
    assert abs(schwinger_sum(1.0) - 0.043684) < 1e-4


def test_2_unruh_rindler_and_entanglement():
    print("\n" + "=" * 74)
    print("2. UNRUH THERMAL BATH, RINDLER HORIZON & BOGOLIUBOV ENTANGLEMENT")
    print("=" * 74)

    # (a) Rindler hyperbola invariant x^2 - (ct)^2 = (c^2/a)^2 (dimensionless c=1)
    a = 1.5
    taus = np.linspace(-3.0, 3.0, 50)
    xs = (1.0 / a) * np.cosh(a * taus)
    ts = (1.0 / a) * np.sinh(a * taus)
    inv_err = float(np.max(np.abs((xs ** 2 - ts ** 2) - (1.0 / a) ** 2) / (xs ** 2 + ts ** 2)))
    print(f"  Rindler Hyperbola x^2 - t^2 = 1/a^2 (a={a}): max rel err = {inv_err:.2e}")
    assert inv_err < 1e-15

    # (b) Exact Bogoliubov coefficients & two-mode squeezed vacuum entanglement entropy
    max_ent_err = 0.0
    for w in [0.2, 0.5, 1.0, 2.5, 5.0]:
        boltz = math.exp(-2.0 * math.pi * w / a)  # exp(-w / T_U)
        n_bar = boltz / (1.0 - boltz)             # Bose-Einstein thermal occupation!

        # Exact reduced density matrix eigenvalues for Right Rindler wedge: p_n = (1 - r) * r^n
        ns = np.arange(0, 400)
        p_n = (1.0 - boltz) * (boltz ** ns)
        p_n = p_n[p_n > 1e-300]
        S_direct = float(-np.sum(p_n * np.log2(p_n)))
        S_analytic = (1.0 + n_bar) * math.log2(1.0 + n_bar) - n_bar * math.log2(n_bar)
        max_ent_err = max(max_ent_err, abs(S_direct - S_analytic))

    assert max_ent_err < 1e-14
    print(f"  Rindler Wedge Entanglement Entropy S_vN(w) exact match: max err = {max_ent_err:.2e}")

    # (c) Exact Equivalence Principle: T_U(a = kappa_BH) == T_H(M)
    M_sun = 1.98847e30
    kappa_sun = (C ** 4) / (4.0 * G_NEWTON * M_sun)
    T_unruh_at_kappa = (HBAR * kappa_sun) / (2.0 * math.pi * C * KB)
    T_hawking_sun = (HBAR * C ** 3) / (8.0 * math.pi * G_NEWTON * M_sun * KB)
    eq_err = abs(T_unruh_at_kappa - T_hawking_sun) / T_hawking_sun
    a_1K = (2.0 * math.pi * C * KB * 1.0) / HBAR
    print(f"  T_U(kappa) and T_H(M) are the same expression (difference {eq_err:.0e})")
    print(f"  Acceleration for 1.0 K Unruh glow: a = {a_1K:.3e} m/s^2 ({a_1K/9.80665:.2e} g!)")


def test_3_casimir_zeta_regularization():
    print("\n" + "=" * 74)
    print("3. CASIMIR VACUUM ENERGY & HEAT-KERNEL ZETA REGULARIZATION")
    print("=" * 74)

    # (a) 1D Cavity: sum_{n>=1} n * e^{-eps*n} = e^{-eps} / (1 - e^{-eps})^2 = 1/eps^2 - 1/12 + O(eps^2)
    # Using exact closed-form geometric series derivative (no truncation!) and Richardson extrapolation
    def f1(eps: float) -> float:
        e = math.exp(-eps)
        return e / ((1.0 - e) ** 2) - 1.0 / (eps * eps)

    # Exact high-precision Richardson heat-kernel extraction (eliminating float64 1/eps^4 cancellation)
    from decimal import Decimal, getcontext
    getcontext().prec = 40

    def f1_dec(eps_str: str) -> Decimal:
        eps = Decimal(eps_str)
        e = (-eps).exp()
        return e / ((Decimal(1) - e) ** 2) - Decimal(1) / (eps ** 2)

    eps1 = 0.01
    ns = np.arange(1, 5001, dtype=np.float64)
    sum1_num = float(np.sum(ns * np.exp(-eps1 * ns))) - 1.0 / (eps1 * eps1)
    zeta_m1_rich = float((Decimal(4) * f1_dec("0.005") - f1_dec("0.01")) / Decimal(3))
    err_zm1 = abs(zeta_m1_rich - (-1.0 / 12.0))
    print(f"  1D Heat-Kernel zeta(-1): direct(eps=0.01) = {sum1_num:.10f} | Richardson = {zeta_m1_rich:.14f} vs -1/12 = {-1/12:.14f} (err {err_zm1:.2e})")
    assert err_zm1 < 1e-11

    # (b) 3D Parallel Plates: sum_{n>=1} n^3 * e^{-eps*n} = 6/eps^4 + 1/120 + O(eps^2)
    def f3_dec(eps_str: str) -> Decimal:
        eps = Decimal(eps_str)
        e = (-eps).exp()
        return e * (Decimal(1) + Decimal(4) * e + e * e) / ((Decimal(1) - e) ** 4) - Decimal(6) / (eps ** 4)

    eps3 = 0.04
    ns3 = np.arange(1, 2001, dtype=np.float64)
    sum3_num = float(np.sum((ns3 ** 3) * np.exp(-eps3 * ns3))) - 6.0 / (eps3 ** 4)
    zeta_m3_rich = float((Decimal(4) * f3_dec("0.005") - f3_dec("0.01")) / Decimal(3))
    err_zm3 = abs(zeta_m3_rich - (1.0 / 120.0))
    print(f"  3D Heat-Kernel zeta(-3): direct(eps=0.04) = {sum3_num:.10f} | Richardson = {zeta_m3_rich:.14f} vs +1/120 = {1/120:.14f} (err {err_zm3:.2e})")
    assert err_zm3 < 1e-11

    # (c) Exact SI Casimir Pressure P(d) = -pi^2 hbar c / (240 d^4)
    for d_nm in [1000.0, 100.0, 10.0]:
        d = d_nm * 1e-9
        E_area = -(math.pi ** 2 * HBAR * C) / (720.0 * d ** 3)
        P_cas = -(math.pi ** 2 * HBAR * C) / (240.0 * d ** 4)
        print(f"  Plate gap d = {d_nm:6.1f} nm: E/A = {E_area:+.3e} J/m^2 | Attractive Pressure P = {P_cas:+.3e} Pa ({P_cas/101325.0:+.4f} atm)")

    P_100nm = -(math.pi ** 2 * HBAR * C) / (240.0 * (100e-9) ** 4)
    assert abs(P_100nm - (-13.0005)) < 0.01


def metal_ratio(d_nm: float, nx: int = 400, nt: int = 200, wp_ev: float = 9.0) -> float:
    """Lifshitz T=0 pressure for a plasma-model metal divided by the ideal-mirror value."""
    kp = wp_ev * E_CHG / (HBAR * C)
    d = d_nm * 1e-9
    gx, wx = np.polynomial.legendre.leggauss(nx)
    gt, wt = np.polynomial.legendre.leggauss(nt)
    x = 25.0 * (gx + 1.0)
    u = 0.5 * (gt + 1.0)
    X, U = np.meshgrid(x, u, indexing="ij")
    T = U * U
    kap = X / (2 * d)
    kap1 = np.sqrt(kap ** 2 + kp ** 2)
    eps = 1 + (kp / (kap * T)) ** 2
    r_te = (kap - kap1) / (kap + kap1)
    r_tm = (eps * kap - kap1) / (eps * kap + kap1)
    ex = np.exp(-X)
    f = sum(r * r * ex / (1 - r * r * ex) for r in (r_te, r_tm)) * X ** 3 * 2 * U
    return float((25.0 * wx) @ f @ (0.5 * wt)) / (2 * math.pi ** 4 / 15)


def test_4_metal_and_page():
    print("\n" + "=" * 74)
    print("4. PLASMA-MODEL METAL, AND THE PAGE AGAINST THIS SCRIPT")
    print("=" * 74)
    gaps = [10, 100, 400]
    ratios = {d: metal_ratio(d) for d in gaps}
    for d in gaps:
        p_ideal = math.pi ** 2 * HBAR * C / (240 * (d * 1e-9) ** 4)
        print(f"  d = {d:3d} nm: metal / ideal = {ratios[d]:.3f}  ({ratios[d]*p_ideal:.3g} Pa against {p_ideal:.3g} Pa)")
    assert ratios[10] < 0.12 and 0.35 < ratios[100] < 0.55 and ratios[10] < ratios[100] < ratios[400] < 1
    assert abs(metal_ratio(100000) - 1) < 0.01, "the metal formula must reach the ideal value at large gaps"

    node = shutil.which("node")
    if not node:
        print("  node not found: page code not run")
        return
    page = Path(__file__).resolve().parent.parent / "labs" / "schwinger_unruh_casimir_viz.html"
    res = subprocess.run([node, "-e", PAGE_DRIVER, str(page)], capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr[-2000:]
    p = json.loads(res.stdout)
    rate = lambda r: r * r * sum(math.exp(-n * math.pi / r) / n ** 2 for n in range(1, 60))
    for r, v in p["rate"]:
        assert abs(v / rate(r) - 1) < 1e-6, (r, v, rate(r))
    print("  page rate includes the E^2 prefactor and matches the series")
    for r, n in p["spawned"]:
        want = 20000 * 0.2 * rate(r) / rate(1)
        assert abs(n - want) <= 1.5, (r, n, want)
    print(f"  pairs spawned in 20000 frames follow the rate: {p['spawned']}")
    for r, text in p["width"]:
        assert text == f"{2/r:.2f} λ_C"
    for r, px in p["barrier"]:
        assert abs(px - 30 / r) < 1e-6, (r, px)
    print("  drawn barrier width is proportional to 1/E")
    assert p["apex_px"] <= 185, p["apex_px"]
    for d, v in p["metal"]:
        assert abs(v / ratios[d] - 1) < 0.02, (d, v, ratios[d])
    print("  page's metal curve agrees with this script to 2%; hyperbola apex is inside the diagram")


PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
let rects = [];
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : p === 'fillRect' ? (x, y, w, h) => { if (h === 28) rects.push(w); }
  : () => ({ addColorStop() {} }), set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, textContent: '', value: '', width: 840, height: 490,
  classList: { toggle() {}, add() {}, remove() {}, contains: () => false }, getContext: () => ctx, addEventListener() {} });
const box = { addEventListener() {}, requestAnimationFrame: () => 0,
  document: { getElementById: el, documentElement: el('_root'), body: el('_body') } };
box.window = box;
const end = src.lastIndexOf('})();');
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={pairRate,metalRatio,tick,get p(){return pairs},clear(){pairs=[];spawnDue=0}};' + src.slice(end), box);
const x = box.x, out = { rate: [0.1, 0.25, 0.7, 1, 2].map(r => [r, x.pairRate(r)]), spawned: [], width: [], barrier: [] };
for (const r of [0.1, 0.25, 0.7, 1.0]) {
  box.setFieldPreset(r); x.clear(); let total = 0;
  for (let i = 0; i < 20000; i++) { x.tick(); total += x.p.filter(q => q.phase < 0.02).length; }
  out.spawned.push([r, total]);
}
for (const r of [0.1, 0.7, 1.8]) { rects = []; box.setFieldPreset(r); out.width.push([r, el('kpiWidth').textContent]); out.barrier.push([r, rects[0]]); }
out.apex_px = Number(src.match(/sc = (\d+);/)[1]) / Number(html.match(/id="slAcc" type="range" min="([\d.]+)"/)[1]);
out.metal = [10, 100, 400].map(d => [d, x.metalRatio(d)]);
console.log(JSON.stringify(out));
"""


def main():
    test_1_schwinger_pair_production()
    test_2_unruh_rindler_and_entanglement()
    test_3_casimir_zeta_regularization()
    test_4_metal_and_page()
    print("\n" + "=" * 74)
    print("ALL LAB #95 CHECKS PASSED")
    print("=" * 74)


if __name__ == "__main__":
    main()

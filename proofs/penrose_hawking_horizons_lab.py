#!/usr/bin/env python3
"""
Lab #94 — Penrose Conformal Diagrams, Causal Horizons & Hawking Radiation
=========================================================================
Checks of the page's relativity and of the numbers quoted beside it:
  1. Conformal map: the radial 2D metric identity for the atan compactification; the
     Kruskal form -(32 M^3/r) e^(-r/2M) du dv equals Schwarzschild (finite differences);
     r = 0 sits at U_P + V_P = pi/2. (Region III is unreachable from I because causal
     curves cannot decrease v; that is a one-line argument, not a numerical test.)
  2. Radial fall from r0 = 6M: tau_hor = 14.826921 M, tau_sing = pi*sqrt(27) = 16.324194 M;
     closed-form Schwarzschild time against direct integration; the falling clock's rate.
  3. Semiclassical formulas (Hawking temperature, Planck integrals, M(t) for dM/dt ~ -1/M^2)
     and bookkeeping for the turnover of an ASSUMED Page curve: 1 - 2^(-3/2) = 64.64% if the
     radiation carries exactly the entropy the hole loses; about 53.8% with Page's quoted
     factor 1.4847 for real emission. No radiation entropy is computed from a quantum state.
  4. The page: its radius, free-fall times, Hawking-ray endpoints and readouts.
"""

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np


def test_1_conformal_penrose_and_kruskal():
    print("=" * 74)
    print("1. PENROSE CONFORMAL COMPACTIFICATION & KRUSKAL-SZEKERES HORIZONS")
    print("=" * 74)

    # (a) Minkowski conformal Jacobian & light-cone invariance
    pts = [(0.0, 0.5), (1.3, 2.7), (-2.1, 4.0), (5.5, 1.2)]
    max_metric_err = 0.0
    max_null_err = 0.0
    for t, r in pts:
        u = t - r
        v = t + r
        du_factor = 1.0 / (1.0 + u * u)
        dv_factor = 1.0 / (1.0 + v * v)
        # dT = 0.5*(dv/(1+v^2) + du/(1+u^2)), dR = 0.5*(dv/(1+v^2) - du/(1+u^2))
        # -dT^2 + dR^2 = -dU * dV = -du*dv / ((1+u^2)(1+v^2)) = Omega^2 * (-dt^2 + dr^2)
        # Exact analytical Jacobian J = d(T,R)/d(t,r): verify J^T eta J == Omega^2 eta to 1e-15
        J = np.array([
            [0.5 * (dv_factor + du_factor), 0.5 * (dv_factor - du_factor)],
            [0.5 * (dv_factor - du_factor), 0.5 * (dv_factor + du_factor)],
        ])
        eta = np.diag([-1.0, 1.0])
        Omega2 = du_factor * dv_factor
        rel_err = float(np.max(np.abs(J.T @ eta @ J - Omega2 * eta))) / Omega2
        max_metric_err = max(max_metric_err, rel_err)

        # the same Jacobian from finite differences of the map itself
        def TR(t_, r_):
            U, V = math.atan(t_ - r_), math.atan(t_ + r_)
            return np.array([0.5 * (V + U), 0.5 * (V - U)])
        h = 1e-5
        Jn = np.column_stack([(TR(t + h, r) - TR(t - h, r)) / (2 * h), (TR(t, r + h) - TR(t, r - h)) / (2 * h)])
        max_null_err = max(max_null_err, float(np.max(np.abs(Jn - J))) / Omega2 ** 0.5)

    print(f"  Radial Minkowski metric -dT^2+dR^2 = Omega^2(-dt^2+dr^2): rel err = {max_metric_err:.2e}")
    print(f"  Jacobian used vs finite differences of the atan map: {max_null_err:.2e}")
    assert max_metric_err < 1e-10 and max_null_err < 1e-6

    # (b) Kruskal-Szekeres Schwarzschild Penrose Diagram: singularity r = 0 -> T_P = pi/2
    # Interior singularity satisfies u_K * v_K = 1 (with u_K > 0, v_K > 0)
    # In Penrose coordinates U_P = atan(u_K), V_P = atan(v_K), T_P = U_P + V_P, X_P = V_P - U_P
    # Since v_K = 1/u_K => atan(u_K) + atan(1/u_K) = pi/2 IDENTICALLY!
    u_vals = np.geomspace(1e-3, 1e3, 25)
    t_sing = np.arctan(u_vals) + np.arctan(1.0 / u_vals)
    sing_err = float(np.max(np.abs(t_sing - 0.5 * math.pi)))
    print(f"  Schwarzschild Singularity r=0 (u_K*v_K=1) -> horizontal T_P = pi/2: max err = {sing_err:.2e}")
    assert sing_err < 1e-15

    # (c) Kruskal coordinates (M = 1): ds^2 = -(32/r) e^(-r/2) du dv reproduces Schwarzschild
    def uv_of(t, r):
        a = math.sqrt(r / 2 - 1)
        return np.array([-a * math.exp((r - t) / 4), a * math.exp((r + t) / 4)])
    worst = 0.0
    for t, r in [(0.3, 2.5), (-1.7, 3.0), (2.0, 6.0)]:
        h = 1e-5
        dt_ = (uv_of(t + h, r) - uv_of(t - h, r)) / (2 * h)
        dr_ = (uv_of(t, r + h) - uv_of(t, r - h)) / (2 * h)
        C = -(32 / r) * math.exp(-r / 2)
        f = 1 - 2 / r
        g_tt, g_rr, g_tr = C * dt_[0] * dt_[1], C * dr_[0] * dr_[1], C * 0.5 * (dt_[0] * dr_[1] + dt_[1] * dr_[0])
        worst = max(worst, abs(g_tt / -f - 1), abs(g_rr * f - 1), abs(g_tr))
    print(f"  Kruskal metric pulled back to (t, r) vs Schwarzschild: worst error {worst:.2e}")
    assert worst < 1e-6


def test_2_radial_infall_proper_vs_coord():
    print("\n" + "=" * 74)
    print("2. RADIAL BLACK HOLE INFALL: PROPER TIME tau vs DISTANT TIME t (r0 = 6M)")
    print("=" * 74)

    M = 1.0
    r0 = 6.0 * M
    # Exact cycloid parameterization: r(eta) = (r0/2)*(1 + cos(eta))
    # tau(eta) = sqrt(r0^3 / (8M)) * (eta + sin(eta))
    eta_hor = math.acos(2.0 * (2.0 * M) / r0 - 1.0)
    tau_hor_exact = math.sqrt((r0 ** 3) / (8.0 * M)) * (eta_hor + math.sin(eta_hor))
    tau_sing_exact = math.pi * math.sqrt((r0 ** 3) / (8.0 * M))

    # Verify via RK4 integration of dtau/dtheta using smooth trig substitution r = r0 * cos^2(theta):
    # dr = -2*r0*cos(theta)*sin(theta) dtheta, sqrt(2M(1/r - 1/r0)) = sqrt(2M/r0)*tan(theta)
    # => dtau / dtheta = 2 * sqrt(r0^3 / (2M)) * cos^2(theta) (C^infinity everywhere, even at r=0!)
    def integrate_tau(theta_end: float, steps: int = 1000) -> float:
        dth = theta_end / steps
        tau = 0.0
        pref = 2.0 * math.sqrt((r0 ** 3) / (2.0 * M))
        def f(th):
            c = math.cos(th)
            return pref * c * c
        for i in range(steps):
            th = i * dth
            tau += (dth / 6.0) * (f(th) + 4.0 * f(th + 0.5 * dth) + f(th + dth))
        return tau

    theta_hor = math.acos(math.sqrt(2.0 * M / r0))
    tau_hor_rk4 = integrate_tau(theta_hor)
    tau_sing_rk4 = integrate_tau(0.5 * math.pi)
    err_hor = abs(tau_hor_rk4 - tau_hor_exact)
    err_sing = abs(tau_sing_rk4 - tau_sing_exact)

    # Verify asymptotic logarithmic divergence of distant Schwarzschild time t(r) as r -> 2M+
    # Integrate directly over [2M + 1e-3, 2M + 1e-6] in s = ln(r - 2M) (smooth, no r0 singularity!)
    def integrate_coord_dt(eps_hi: float, eps_lo: float, steps: int = 2000) -> float:
        s_a = math.log(eps_hi)
        s_b = math.log(eps_lo)
        ds = (s_b - s_a) / steps
        t_val = 0.0
        E_fac = math.sqrt(1.0 - 2.0 * M / r0)
        def g(s):
            eps = math.exp(s)
            r = 2.0 * M + eps
            return -r * E_fac / math.sqrt(2.0 * M * (1.0 / r - 1.0 / r0))
        for i in range(steps):
            s = s_a + i * ds
            t_val += (ds / 6.0) * (g(s) + 4.0 * g(s + 0.5 * ds) + g(s + ds))
        return t_val

    dt_log = integrate_coord_dt(1e-3, 1e-6)
    dt_asymp = 2.0 * M * math.log(1e3)
    asymp_rel_err = abs(dt_log - dt_asymp) / dt_asymp

    print(f"  Proper time to horizon (r=2M):     tau_hor  = {tau_hor_exact:.8f} M (RK4 err = {err_hor:.2e})")
    print(f"  Proper time to singularity (r=0):  tau_sing = {tau_sing_exact:.8f} M (RK4 err = {err_sing:.2e})")
    print(f"  Horizon-to-singularity interior:   d_tau    = {tau_sing_exact - tau_hor_exact:.8f} M (finite!)")
    print(f"  Distant coord time Δt(2M+1e-3 -> 2M+1e-6) = {dt_log:.6f}M vs 2M ln 10^3 = {dt_asymp:.6f}M (err {100*asymp_rel_err:.4f}%)")
    assert err_hor < 1e-13 and err_sing < 1e-13 and asymp_rel_err < 1e-3

    # closed-form Schwarzschild time against dt/dtau = E / (1 - 2M/r) integrated in eta
    E = math.sqrt(1 - 2 * M / r0)
    a = math.sqrt(r0 / (2 * M) - 1)
    for frac in (0.3, 0.7, 0.95):
        eta_end = frac * eta_hor
        n = 20000
        es = (np.arange(n) + 0.5) * eta_end / n
        rs = 0.5 * r0 * (1 + np.cos(es))
        dtau = math.sqrt(r0 ** 3 / (8 * M)) * (1 + np.cos(es))
        t_num = float(np.sum(E / (1 - 2 * M / rs) * dtau) * eta_end / n)
        h_ = math.tan(eta_end / 2)
        t_closed = 2 * M * math.log((a + h_) / (a - h_)) + 2 * M * a * (eta_end + r0 / (4 * M) * (eta_end + math.sin(eta_end)))
        assert abs(t_num / t_closed - 1) < 1e-6, (t_num, t_closed)
    print("  Closed-form t(eta) matches direct integration; falling clock at r = 3M: "
          f"dtau/dt = {(1 - 2/3) / E:.3f} (a static clock there: {math.sqrt(1/3):.3f})")


def test_3_hawking_radiation_and_page_time():
    print("\n" + "=" * 74)
    print("3. HAWKING RADIATION, FIRST LAW, PLANCK SPECTRUM & TURNOVER BOOKKEEPING")
    print("=" * 74)

    # (a) T_H = kappa/2pi from f(r) = 1 - 2M/r, and S = area/4: then T dS = dM
    for M in [0.5, 1.0, 10.0, 100.0]:
        h = 1e-6 * M
        kappa = 0.5 * ((1 - 2 * M / (2 * M + h)) - (1 - 2 * M / (2 * M - h))) / (2 * h)
        S = lambda m: 4 * math.pi * (2 * m) ** 2 / 4
        first_law_err = abs(kappa / (2 * math.pi) * (S(M + h) - S(M - h)) / (2 * h) - 1.0)
        assert first_law_err < 1e-5
    print("  kappa from f'(2M)/2 and S = A/4 satisfy dM = (kappa/2pi) dS (numerical derivatives)")

    # (b) Bogoliubov-Hawking Planck Spectrum: Wien peak & Stefan-Boltzmann pi^4/15
    # Spectral radiance I(x) ~ x^3 / (e^x - 1) maximized where 3*(1 - e^{-x}) = x
    x = 2.8
    for _ in range(30):
        f = x - 3.0 * (1.0 - math.exp(-x))
        df = 1.0 - 3.0 * math.exp(-x)
        x -= f / df
    wien_x = x
    wien_res = abs(wien_x - 3.0 * (1.0 - math.exp(-wien_x)))
    assert wien_res < 1e-15

    # Numerical Stefan-Boltzmann integral int_0^inf x^3/(e^x - 1) dx = pi^4 / 15
    xs = np.linspace(1e-6, 40.0, 40000)
    ys = (xs ** 3) / np.expm1(xs)
    sb_num = float(np.trapezoid(ys, xs)) if hasattr(np, "trapezoid") else float(np.trapz(ys, xs))
    sb_exact = (math.pi ** 4) / 15.0
    sb_err = abs(sb_num - sb_exact)
    print(f"  Hawking-Planck Wien Peak: hw_max/(k_B T_H) = {wien_x:.12f} (res = {wien_res:.2e})")
    print(f"  Stefan-Boltzmann Integral: {sb_num:.12f} vs pi^4/15 = {sb_exact:.12f} (err = {sb_err:.2e})")
    assert sb_err < 1e-10

    # (c) Hawking Evaporation ODE dM/dt = -alpha / M^2 & Exact Page Time
    M0 = 1.0
    alpha = 1.0 / 3.0  # normalizes t_evap = M0^3 / (3*alpha) = 1.0 exactly!
    t_evap = (M0 ** 3) / (3.0 * alpha)
    t_page_exact = t_evap * (1.0 - 1.0 / (2.0 * math.sqrt(2.0)))

    # RK4 integration from t = 0 to t = 0.95 * t_evap
    steps = 2000
    t_end = 0.95 * t_evap
    dt = t_end / steps
    M_cur = M0
    for _ in range(steps):
        k1 = -alpha / (M_cur * M_cur)
        k2 = -alpha / ((M_cur + 0.5 * dt * k1) ** 2)
        k3 = -alpha / ((M_cur + 0.5 * dt * k2) ** 2)
        k4 = -alpha / ((M_cur + dt * k3) ** 2)
        M_cur += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    M_exact_end = M0 * ((1.0 - t_end / t_evap) ** (1.0 / 3.0))
    evap_err = abs(M_cur - M_exact_end)

    # Verify entropy at Page time: S_BH(t_Page) / S_BH(0) == 0.5 exactly
    M_page = M0 * ((1.0 - t_page_exact / t_evap) ** (1.0 / 3.0))
    S_ratio_page = (M_page / M0) ** 2
    page_err = abs(S_ratio_page - 0.5)

    # SI physical benchmark for 1 Solar Mass black hole
    hbar = 1.054571817e-34
    c = 2.99792458e8
    G = 6.67430e-11
    kB = 1.380649e-23
    M_sun = 1.98847e30
    T_sun = (hbar * c ** 3) / (8.0 * math.pi * G * M_sun * kB)
    t_evap_sun_yr = (5120.0 * math.pi * (G ** 2) * (M_sun ** 3)) / (hbar * (c ** 4)) / (365.25 * 86400.0)

    print(f"  Evaporation ODE M(0.95 t_evap): RK4 = {M_cur:.10f} vs exact = {M_exact_end:.10f} (err = {evap_err:.2e})")
    beta = 1.4847  # Page (2013), quoted: radiation entropy produced per unit of entropy lost
    t_page_real = 1.0 - (beta / (1.0 + beta)) ** 1.5
    print(f"  With the quoted factor beta = {beta}: turnover at {100*t_page_real:.2f}% of the lifetime")
    assert abs(t_page_real - 0.5381) < 2e-4
    print(f"  Half the horizon entropy gone: t / t_evap = 1 - 1/(2*sqrt(2)) = {100*t_page_exact/t_evap:.6f}% (S_BH ratio = {S_ratio_page:.12f}, err {page_err:.2e})")
    print(f"  1 M_sun Black Hole: T_H = {T_sun:.3e} K (<< 2.725 K CMB!), t_evap = {t_evap_sun_yr:.2e} years!")
    assert evap_err < 1e-10 and page_err < 1e-15


PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
let rays = [], start = null;
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p]
  : p === 'moveTo' ? (x, y) => { start = [x, y]; }
  : p === 'lineTo' ? (x, y) => { if (t.strokeStyle === '#f59e0b' && t.lineWidth === 1.4) rays.push([start, [x, y]]); }
  : () => ({ addColorStop() {} }), set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, textContent: '', value: '', checked: true, width: 840, height: 490,
  classList: { toggle() {}, add() {}, remove() {}, contains: () => false }, getContext: () => ctx, addEventListener() {},
  getBoundingClientRect: () => ({ left: 0, top: 0, width: 840, height: 490 }) });
const box = { addEventListener() {}, setInterval: () => 1, clearInterval() {},
  document: { getElementById: el, documentElement: el('_root'), body: el('_body') } };
box.window = box;
const end = src.lastIndexOf('})();');
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={radiusFromUV,infallAt,horizonEta};' + src.slice(end), box);
const x = box.x, out = {};
out.radius = [-300, -5, -0.4, 0, 0.3, 0.9, 0.999].map(uv => [uv, x.radiusFromUV(uv)]);
out.fall = [3, 6, 10].map(r0 => { const e = x.horizonEta(r0), p = x.infallAt(r0, 0.7 * e);
  box.onR0Slider(String(r0)); return { r0, hor: x.infallAt(r0, e).tau, pill: el('t1StatusPill').textContent, p }; });
box.setSpacetime('evap'); rays = []; box.drawTab0();
out.rays = rays.map(([a, b]) => [a, b].map(([sx, sy]) => [(sx - 840 * 0.30) / 170, (490 * 0.56 - sy) / 170]));
out.mass = []; for (const pct of [50, 64.64]) { box.setEvapPreset(pct); out.mass.push([pct, el('kpiEvapSbh').textContent, el('t2StatusPill').textContent]); }
console.log(JSON.stringify(out));
"""


def test_4_page():
    print("\n" + "=" * 74)
    print("4. THE PAGE AGAINST THIS SCRIPT")
    print("=" * 74)
    node = shutil.which("node")
    if not node:
        print("  node not found: page code not run")
        return
    page = Path(__file__).resolve().parent.parent / "labs" / "penrose_hawking_horizons_viz.html"
    res = subprocess.run([node, "-e", PAGE_DRIVER, str(page)], capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr[-2000:]
    p = json.loads(res.stdout)
    for uv, rr in p["radius"]:
        back = -(rr / 2 - 1) * math.exp(rr / 2)
        assert abs(back - uv) < 1e-9 * max(1, abs(uv)), (uv, rr, back)
    print(f"  radius readout inverts u v = -(r/2M - 1) e^(r/2M) at {len(p['radius'])} points")
    for f in p["fall"]:
        r0 = f["r0"]
        pref = math.sqrt(r0 ** 3 / 8)
        eh = math.acos(4 / r0 - 1)
        want = f"τ_hor = {pref*(eh+math.sin(eh)):.2f}M · τ_sing = {pref*math.pi:.2f}M"
        assert f["pill"] == want, (f["pill"], want)
        q = f["p"]
        assert abs(q["rate"] - (1 - 2 / q["r"]) / math.sqrt(1 - 2 / r0)) < 1e-12
    print("  free-fall pill and falling-clock rate agree at r0 = 3, 6, 10")
    assert len(p["rays"]) == 4
    for a, b in p["rays"]:
        assert abs((b[1] - a[1]) - (b[0] - a[0])) < 1e-9 and sum(b) <= 1.6 + 1e-9
    print("  four Hawking rays are at 45 degrees and stop on future null infinity")
    for pct, s_bh, pill in p["mass"]:
        want = 100 * (1 - pct / 100) ** (2 / 3)
        assert s_bh.startswith(f"{want:.1f}%") and f"{want:.1f}%" in pill, (s_bh, pill)
    print("  evaporation readouts agree with (1 - t/t_evap)^(2/3)")


def main():
    test_1_conformal_penrose_and_kruskal()
    test_2_radial_infall_proper_vs_coord()
    test_3_hawking_radiation_and_page_time()
    test_4_page()
    print("\n" + "=" * 74)
    print("ALL LAB #94 CHECKS PASSED")
    print("=" * 74)


if __name__ == "__main__":
    main()

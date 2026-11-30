#!/usr/bin/env python3
"""
Lab #60: Superconductivity, Josephson Junctions & SQUID Flux Quantization (O-dot)
=================================================================================
Macroscopic quantum coherence where billions of Cooper pairs share one wavefunction
Psi = sqrt(n_s) exp(i phi), enforcing flux quantization Phi = n Phi_0 around a loop!

Numerical solutions of standard circuit models (symmetric junctions, no noise):
  1. DC SQUID: I_max = 2 I_c |cos(pi Phi_ext / Phi_0)| for beta_L = 0, and the self-consistent
     screened curve for beta_L = 0.5 and 1.5.
  2. Overdamped junction: <V> = sqrt(i^2 - 1) above the critical current.
  3. Underdamped junction (beta_c = 4): switching near 1 on the way up, retrapping lower down
     (4 / (pi sqrt(beta_c)) = 0.637 is a large-beta_c estimate).
  4. Shapiro steps with the page's drive (Omega = 0.8, i_rf = 1.6, beta_c = 0), averaging over
     whole drive periods: <V> = n Omega on each plateau, n = 0..3.
"""

import math
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np


def squid_ic_max(phi_ext, beta_L=0.0, n_grid=720):
    """Exact max supercurrent I_max / I_c of a symmetric DC SQUID with inductance parameter beta_L."""
    if beta_L < 1e-12:
        return 2.0 * abs(math.cos(math.pi * phi_ext))
    # Parametric sweep over total internal flux phi_tot = (phi_1 - phi_2) / (2 pi) and mean phase psi = (phi_1 + phi_2)/2:
    # Let delta = (phi_1 - phi_2)/2, psi = (phi_1 + phi_2)/2.
    # Total current: i_tot = 2 cos(delta) sin(psi)
    # Circulating current: i_circ = (sin(phi_1) - sin(phi_2))/2 = sin(delta) cos(psi)
    # Fluxoid quantization: delta / pi = phi_ext - (beta_L / 2) * sin(delta) * cos(psi)
    # For fixed phi_ext and candidate psi in [0, pi], solve 1D fixed point for delta!
    psis = np.linspace(0.0, math.pi, n_grid)
    best = 0.0
    for psi in psis:
        cpsi = math.cos(psi)
        spsi = math.sin(psi)
        # Solve f(delta) = delta + 0.5*pi*beta_L*cpsi*sin(delta) - pi*phi_ext = 0
        # For moderate beta_L, Newton-Raphson from multiple initial guesses finds all branches!
        for d0 in (math.pi * phi_ext, math.pi * phi_ext - 0.6, math.pi * phi_ext + 0.6):
            d = d0
            for _ in range(18):
                f = d + 0.5 * math.pi * beta_L * cpsi * math.sin(d) - math.pi * phi_ext
                df = 1.0 + 0.5 * math.pi * beta_L * cpsi * math.cos(d)
                if abs(df) < 1e-8:
                    break
                step = f / df
                d -= step
                if abs(step) < 1e-12:
                    break
            if abs(d + 0.5 * math.pi * beta_L * cpsi * math.sin(d) - math.pi * phi_ext) < 1e-9:
                cur = abs(2.0 * math.cos(d) * spsi)
                if cur > best:
                    best = cur
    return best


def rcsj_avg_voltage(i_dc, beta_c=0.0, i_rf=0.0, omega=1.0, phi0=0.0, v0=0.0, t_warm=80.0, t_meas=120.0, dt=0.04):
    """Exact RK4 integrator for RCSJ Josephson junction; returns (avg_V, phi_end, v_end)."""
    phi = float(phi0)
    v = float(v0)

    if beta_c < 1e-9:
        # 1st-order overdamped: dphi/dt = i_dc + i_rf*sin(omega*t) - sin(phi)
        def rhs1(t, p):
            return i_dc + i_rf * math.sin(omega * t) - math.sin(p)

        t = 0.0
        n_warm = int(t_warm / dt)
        for _ in range(n_warm):
            k1 = rhs1(t, phi)
            k2 = rhs1(t + 0.5 * dt, phi + 0.5 * dt * k1)
            k3 = rhs1(t + 0.5 * dt, phi + 0.5 * dt * k2)
            k4 = rhs1(t + dt, phi + dt * k3)
            phi += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            t += dt
        phi_start = phi
        t_start = t
        n_meas = int(t_meas / dt)
        for _ in range(n_meas):
            k1 = rhs1(t, phi)
            k2 = rhs1(t + 0.5 * dt, phi + 0.5 * dt * k1)
            k3 = rhs1(t + 0.5 * dt, phi + 0.5 * dt * k2)
            k4 = rhs1(t + dt, phi + dt * k3)
            phi += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            t += dt
        return (phi - phi_start) / (t - t_start), phi, rhs1(t, phi)

    inv_bc = 1.0 / beta_c

    def rhs2(t, p, vel):
        return vel, inv_bc * (i_dc + i_rf * math.sin(omega * t) - vel - math.sin(p))

    t = 0.0
    for phase_len, record in ((t_warm, False), (t_meas, True)):
        if record:
            phi_start = phi
            t_start = t
        n_st = int(phase_len / dt)
        for _ in range(n_st):
            k1p, k1v = rhs2(t, phi, v)
            k2p, k2v = rhs2(t + 0.5 * dt, phi + 0.5 * dt * k1p, v + 0.5 * dt * k1v)
            k3p, k3v = rhs2(t + 0.5 * dt, phi + 0.5 * dt * k2p, v + 0.5 * dt * k2v)
            k4p, k4v = rhs2(t + dt, phi + dt * k3p, v + dt * k3v)
            phi += (dt / 6.0) * (k1p + 2 * k2p + 2 * k3p + k4p)
            v += (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
            t += dt
    return (phi - phi_start) / (t - t_start), phi, v


def locked_voltage(i_dc, i_rf=1.6, omega=0.8, warm=30, meas=20, per_period=160):
    """Average voltage of the overdamped driven junction over whole drive periods."""
    dt = 2.0 * math.pi / omega / per_period
    p, t = 0.0, 0.0
    start = None
    for k in range((warm + meas) * per_period):
        if k == warm * per_period:
            start = (p, t)
        k1 = i_dc + i_rf * math.sin(omega * t) - math.sin(p)
        mid = i_dc + i_rf * math.sin(omega * (t + 0.5 * dt))
        k2 = mid - math.sin(p + 0.5 * dt * k1)
        k3 = mid - math.sin(p + 0.5 * dt * k2)
        k4 = i_dc + i_rf * math.sin(omega * (t + dt)) - math.sin(p + dt * k3)
        p += dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
    return (p - start[0]) / (t - start[1])


def main():
    print("=" * 78)
    print("LAB #60: SUPERCONDUCTIVITY, JOSEPHSON JUNCTIONS & SQUID FLUX QUANTIZATION")
    print("=" * 78)

    # [1] DC SQUID Interference & Screening Inductance
    results = {}
    print("\n[1] DC SQUID Macroscopic Quantum Interference I_max(Phi_ext) / I_c:")
    print(f"  {'Phi/Phi_0':>9} | {'beta_L=0.0 (exact)':>18} | {'beta_L=0.5':>11} | {'beta_L=1.5':>11}")
    for pe in [0.00, 0.25, 0.50, 0.75, 1.00]:
        i0 = squid_ic_max(pe, 0.0)
        i5 = squid_ic_max(pe, 0.5)
        i15 = squid_ic_max(pe, 1.5)
        results[f"squid_{pe}"] = (i0, i5, i15)
        print(f"  {pe:9.2f} | {i0:18.6f} | {i5:11.6f} | {i15:11.6f}")

    # [2] Overdamped RCSJ exact analytic check <V> = sqrt(i^2 - 1)
    print("\n[2] Overdamped Josephson Junction (beta_c = 0): RK4 vs Exact <V> = sqrt(i^2 - 1):")
    max_ov_err = 0.0
    for i_dc in [0.5, 0.95, 1.05, 1.25, 1.60, 2.20]:
        v_emp, _, _ = rcsj_avg_voltage(i_dc, beta_c=0.0, t_warm=100.0, t_meas=200.0, dt=0.025)
        v_th = 0.0 if i_dc <= 1.0 else math.sqrt(i_dc * i_dc - 1.0)
        err = abs(v_emp - v_th)
        max_ov_err = max(max_ov_err, err)
        print(f"  i_dc = {i_dc:4.2f} -> RK4 <V> = {v_emp:8.5f}, exact = {v_th:8.5f}, err = {err:.2e}")

    results["overdamped_err"] = max_ov_err
    # [3] Underdamped Hysteresis (beta_c = 4.0)
    print("\n[3] Underdamped Hysteretic Josephson Junction (beta_c = 4.0; theory i_r ~ 4/(pi*sqrt(4)) = 0.637):")
    phi, vel = 0.0, 0.0
    i_switch = None
    for i_dc in np.linspace(0.0, 1.30, 53):
        v_avg, phi, vel = rcsj_avg_voltage(float(i_dc), beta_c=4.0, phi0=phi, v0=vel, t_warm=40.0, t_meas=40.0, dt=0.04)
        if i_switch is None and v_avg > 0.05:
            i_switch = float(i_dc)
    i_retrap = None
    for i_dc in np.linspace(1.30, 0.0, 53):
        v_avg, phi, vel = rcsj_avg_voltage(float(i_dc), beta_c=4.0, phi0=phi, v0=vel, t_warm=50.0, t_meas=40.0, dt=0.04)
        if i_retrap is None and v_avg < 0.02:
            i_retrap = float(i_dc)
    print(f"  Ramp-UP switching current i_c   = {i_switch:.3f} (exact critical current 1.000)")
    print(f"  Ramp-DOWN retrapping current i_r = {i_retrap:.3f} (hysteresis gap = {i_switch - i_retrap:.3f})")

    results.update(switch=i_switch, retrap=i_retrap)

    # [4] Shapiro steps, the page's drive, averages over whole drive periods
    print("\n[4] Shapiro plateaus (Omega = 0.8, i_rf = 1.6, beta_c = 0.0):")
    omega = 0.8
    i_grid = np.linspace(0.0, 3.0, 121)
    vs = np.array([locked_voltage(float(i)) for i in i_grid]) / omega
    results["steps"] = {}
    for n_step in [0, 1, 2, 3]:
        locked = np.where(np.abs(vs - n_step) < 1e-3)[0]
        worst = float(np.max(np.abs(vs[locked] - n_step)))
        results["steps"][n_step] = (len(locked), worst)
        print(f"  n = {n_step}: {len(locked):3d} grid points locked, i_dc {i_grid[locked[0]]:.3f} to {i_grid[locked[-1]]:.3f}, "
              f"largest |<V>/Omega - n| there {worst:.1e}")
    return results


# ======================================================================
# Checks that can fail
# ======================================================================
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
let seed = 4242;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root') } };
const end = src.lastIndexOf('})();');
const names = ['rcsjAvgV', 'switchTab', 'ivUp', 'ivDown', 'squidIcMax', 'iRf', 'betaC', 'iBias', 'rebuildIVCurve'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const out = { squid: [0, 0.25, 0.5].map(p => [p, x.squidIcMax(p, 0), x.squidIcMax(p, 0.5), x.squidIcMax(p, 1.5)]) };
x.switchTab('shapiro');
out.driven = x.ivUp.map(p => [p.i, p.v]);
out.readout = el('valVavg').textContent;
x.iRf = 0; x.iBias = 1.4; x.rebuildIVCurve();
out.overdamped = x.ivUp.map(p => [p.i, p.v]); out.sqrtReadout = el('valVavg').textContent;
x.betaC = 4; x.iBias = 0.85; x.rebuildIVCurve();
out.up = x.ivUp.find(p => p.v > 0.05).i; out.down = x.ivDown.find(p => p.v < 0.02).i;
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


def check(r):
    assert abs(r["squid_0.0"][0] - 2) < 1e-9 and r["squid_0.5"][0] < 1e-9
    assert r["squid_0.5"][2] > r["squid_0.5"][1] > 0.3                    # inductance fills in the zero
    assert r["overdamped_err"] < 2e-2 and 0.95 < r["switch"] < 1.08 and 0.5 < r["retrap"] < 0.68
    assert all(count >= 5 and worst < 1e-4 for count, worst in r["steps"].values()), r["steps"]

    page, got = run_page("josephson_squid_viz.html")
    for gone in ("identically to a double-slit", "defining the Volt", "razor-flat", "Math.min(1.6, iBias)"):
        assert gone not in page, gone
    if got is None:
        return
    for p, i0, i5, i15 in got["squid"]:
        for have, bl in ((i0, 0.0), (i5, 0.5), (i15, 1.5)):
            assert abs(have - squid_ic_max(p, bl)) < 2e-3, (p, bl)
    v = {round(i, 4): val for i, val in got["driven"]}
    for i, val in got["driven"][::6]:
        assert abs(val - locked_voltage(i)) < 0.05, i                     # page = script (unlocked: window error)
    for n in (1, 2, 3):
        on = [val for val in v.values() if abs(val / 0.8 - n) < 1e-3]
        assert len(on) >= 8 and max(abs(val / 0.8 - n) for val in on) < 3e-4, (n, len(on))
    assert got["readout"] == "0.800" and got["sqrtReadout"] == f"{math.sqrt(1.4 ** 2 - 1):.3f}"
    assert max(abs(val - (math.sqrt(i * i - 1) if i > 1 else 0)) for i, val in got["overdamped"]) < 1e-3
    assert 0.97 < got["up"] < 1.08 and 0.52 < got["down"] < 0.63
    print({"page_switch": got["up"], "page_retrap": got["down"], "page_sqrt_readout": got["sqrtReadout"]})


if __name__ == "__main__":
    check(main())
    print("Lab #60 checks passed")

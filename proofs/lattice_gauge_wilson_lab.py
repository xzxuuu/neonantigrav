#!/usr/bin/env python3
"""
Lab #96 — Lattice Gauge Theory (Z2 & U(1) Wilson Loops & Confinement)
=====================================================================
Checks of the page's lattice gauge theory:
  1. Local gauge invariance (Z2 and U(1), 2D): loops unchanged while links change.
  2. 12x12 2D U(1) Metropolis against the exact plaquette I1/I0 and string tension; both
     are printed at both couplings, including the less accurate ones.
  3. 8x8x8 3D Z2 Metropolis at the page's seven couplings: plaquette, W(2,2) and the Creutz
     ratio chi(2,2) with jackknife error. beta_c follows from Wegner duality and the
     numerical 3D Ising J_c = 0.2216546. Confinement in SU(3) QCD is not addressed.
  4. The page: its 3D table equals this run, its gauge readouts, its breaking distance.
"""

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np


def bessel_i(n: int, x: float) -> float:
    """Modified Bessel function I_n(x) via rapidly convergent power series (exact to 1e-15)."""
    half_x = 0.5 * x
    term = (half_x ** n) / math.factorial(n)
    total = term
    k = 1
    while abs(term) > 1e-16 * max(1.0, abs(total)) and k < 100:
        term *= (half_x * half_x) / (k * (k + n))
        total += term
        k += 1
    return total


def wilson_loop_u1_2d(theta: np.ndarray, R: int, T: int) -> float:
    """Average Re W(R, T) = <cos(sum of oriented link angles around R x T loop)> on 2D lattice."""
    L = theta.shape[1]
    # theta[0, x, y] is x-link from (x,y) to (x+1,y); theta[1, x, y] is y-link from (x,y) to (x,y+1)
    # By Stokes' theorem on the lattice, loop angle == sum of enclosed R*T plaquette angles!
    plaq = (
        theta[0]
        + np.roll(theta[1], -1, axis=0)
        - np.roll(theta[0], -1, axis=1)
        - theta[1]
    )
    # Sum plaq over R x T blocks using cumulative rolls
    loop_ang = np.zeros((L, L), dtype=np.float64)
    for dx in range(R):
        for dy in range(T):
            loop_ang += np.roll(np.roll(plaq, -dx, axis=0), -dy, axis=1)
    return float(np.mean(np.cos(loop_ang)))


def wilson_loop_z2_2d(links: np.ndarray, R: int, T: int) -> float:
    """Average Z2 Wilson loop <W(R, T)> on 2D lattice (links in {+1, -1})."""
    L = links.shape[1]
    plaq = (
        links[0]
        * np.roll(links[1], -1, axis=0)
        * np.roll(links[0], -1, axis=1)
        * links[1]
    )
    loop_val = np.ones((L, L), dtype=np.int64)
    for dx in range(R):
        for dy in range(T):
            loop_val *= np.roll(np.roll(plaq, -dx, axis=0), -dy, axis=1)
    return float(np.mean(loop_val))


def test_1_exact_local_gauge_invariance():
    print("=" * 74)
    print("1. EXACT LOCAL GAUGE INVARIANCE (Z2 & U(1) ON 10x10 SPACETIME LATTICE)")
    print("=" * 74)
    rng = np.random.default_rng(9601)
    L = 10

    # (a) Z2 local gauge transform
    links_z2 = rng.choice([-1, 1], size=(2, L, L))
    g_z2 = rng.choice([-1, 1], size=(L, L))
    links_z2_p = np.empty_like(links_z2)
    links_z2_p[0] = g_z2 * links_z2[0] * np.roll(g_z2, -1, axis=0)
    links_z2_p[1] = g_z2 * links_z2[1] * np.roll(g_z2, -1, axis=1)
    frac_flipped = float(np.mean(links_z2_p != links_z2))
    w22_before = wilson_loop_z2_2d(links_z2, 2, 2)
    w22_after = wilson_loop_z2_2d(links_z2_p, 2, 2)
    w32_diff = abs(wilson_loop_z2_2d(links_z2, 3, 2) - wilson_loop_z2_2d(links_z2_p, 3, 2))
    assert w22_before == w22_after and w32_diff == 0.0
    print(f"  Z2 Gauge Transform: {100*frac_flipped:.1f}% links flipped | |ΔW(2,2)| = {abs(w22_after-w22_before):.2e}, |ΔW(3,2)| = {w32_diff:.2e}")

    # (b) U(1) local gauge transform: theta_mu(x) -> theta_mu(x) + phi(x) - phi(x+mu)
    theta = rng.uniform(-math.pi, math.pi, size=(2, L, L))
    phi = rng.uniform(-math.pi, math.pi, size=(L, L))
    theta_p = np.empty_like(theta)
    theta_p[0] = theta[0] + phi - np.roll(phi, -1, axis=0)
    theta_p[1] = theta[1] + phi - np.roll(phi, -1, axis=1)
    plaq_diff = float(np.max(np.abs(
        np.cos(theta[0] + np.roll(theta[1], -1, axis=0) - np.roll(theta[0], -1, axis=1) - theta[1])
        - np.cos(theta_p[0] + np.roll(theta_p[1], -1, axis=0) - np.roll(theta_p[0], -1, axis=1) - theta_p[1])
    )))
    w_u1_diff = abs(wilson_loop_u1_2d(theta, 3, 2) - wilson_loop_u1_2d(theta_p, 3, 2))
    assert plaq_diff < 1e-14 and w_u1_diff < 1e-14
    print(f"  U(1) Gauge Transform: 100% angles shifted | max|Δcos(U_p)| = {plaq_diff:.2e}, |ΔW(3,2)| = {w_u1_diff:.2e}")


def run_2d_u1_mc(L: int, beta: float, n_therm: int, n_meas: int, seed: int):
    """Vectorized checkerboard Metropolis Monte Carlo for 2D U(1) Lattice Gauge Theory."""
    rng = np.random.default_rng(seed)
    theta = np.zeros((2, L, L), dtype=np.float64)
    cb0 = (np.arange(L)[:, None] + np.arange(L)[None, :]) % 2 == 0
    cb1 = ~cb0
    step_size = min(math.pi, 1.8 / math.sqrt(max(0.2, beta)))

    def sweep():
        for mu in (0, 1):
            for mask in (cb0, cb1):
                if mu == 0:
                    # Staple for x-link (x,y): upper plaq & lower plaq
                    # upper: theta[0](x,y) + theta[1](x+1,y) - theta[0](x,y+1) - theta[1](x,y)
                    s_up = np.roll(theta[1], -1, axis=0) - np.roll(theta[0], -1, axis=1) - theta[1]
                    # lower: theta[0](x,y-1) + theta[1](x+1,y-1) - theta[0](x,y) - theta[1](x,y-1)
                    s_dn = np.roll(theta[0], 1, axis=1) + np.roll(np.roll(theta[1], -1, axis=0), 1, axis=1) - np.roll(theta[1], 1, axis=1)
                else:
                    # Staple for y-link (x,y): left plaq & right plaq
                    s_up = np.roll(theta[0], 1, axis=0) - np.roll(np.roll(theta[0], 1, axis=0), -1, axis=1) - np.roll(theta[1], 1, axis=0)
                    s_dn = theta[0] + np.roll(theta[1], -1, axis=0) - np.roll(theta[0], -1, axis=1)
                    # Wait: check sign cleanly:
                    # left plaq (x-1, y): theta[0](x-1,y) + theta[1](x,y) - theta[0](x-1,y+1) - theta[1](x-1,y) => +theta[1](x,y) + s_up
                    # right plaq (x, y):  theta[0](x,y) + theta[1](x+1,y) - theta[0](x,y+1) - theta[1](x,y)   => -theta[1](x,y) + s_dn
                old = theta[mu]
                prop = old + rng.uniform(-step_size, step_size, size=(L, L))
                # Action S = -beta * sum cos(plaq) -> dS = -beta * (cos_new - cos_old)
                dE = -beta * (
                    (np.cos(prop + s_up) + np.cos(s_dn - prop))
                    - (np.cos(old + s_up) + np.cos(s_dn - old))
                )
                accept = mask & ((dE <= 0.0) | (rng.uniform(size=(L, L)) < np.exp(-np.minimum(50.0, np.maximum(0.0, dE)))))
                theta[mu] = np.where(accept, prop, old)

    for _ in range(n_therm):
        sweep()

    w11, w12, w21, w22 = [], [], [], []
    for _ in range(n_meas):
        sweep()
        sweep()
        w11.append(wilson_loop_u1_2d(theta, 1, 1))
        w12.append(wilson_loop_u1_2d(theta, 1, 2))
        w21.append(wilson_loop_u1_2d(theta, 2, 1))
        w22.append(wilson_loop_u1_2d(theta, 2, 2))
    return float(np.mean(w11)), float(np.mean(w12)), float(np.mean(w21)), float(np.mean(w22))


def test_2_2d_u1_confinement_and_creutz():
    print("\n" + "=" * 74)
    print("2. 2D U(1) CONFINEMENT: EXACT AREA LAW, STRING TENSION & CREUTZ RATIO")
    print("=" * 74)
    for beta, seed in [(1.5, 9602), (2.5, 9603)]:
        w11, w12, w21, w22 = run_2d_u1_mc(12, beta, n_therm=120, n_meas=240, seed=seed)
        exact_p = bessel_i(1, beta) / bessel_i(0, beta)
        exact_sigma = -math.log(exact_p)
        creutz_22 = -math.log(max(1e-12, (w22 * 1.0) / max(1e-12, w12 * w21)) * w11)
        # Wait: Creutz chi(2,2) = -ln( W(2,2)*W(1,1) / (W(2,1)*W(1,2)) )
        creutz_22 = -math.log((w22 * w11) / (w21 * w12))
        err_p = abs(w11 - exact_p) / exact_p
        err_sig = abs(creutz_22 - exact_sigma) / exact_sigma
        print(f"  beta = {beta:.1f} (12x12 MC): <U_p> = {w11:.4f} vs I1/I0 = {exact_p:.4f} (err {100*err_p:.2f}%)")
        print(f"    W(1,1)={w11:.4f}, W(1,2)={w12:.4f}, W(2,2)={w22:.4f} (exact p^4={exact_p**4:.4f})")
        print(f"    Creutz string tension chi(2,2) = {creutz_22:.4f} vs exact -ln(I1/I0) = {exact_sigma:.4f} (err {100*err_sig:.1f}%)")
        assert err_p < 0.015 and err_sig < 0.12


def run_3d_z2_mc(L: int, beta: float, n_therm: int, n_meas: int, seed: int):
    """Vectorized checkerboard Metropolis Monte Carlo for 3D Z2 Lattice Gauge Theory (L^3)."""
    rng = np.random.default_rng(seed)
    # Cold start for high beta, hot start for low beta -> fast equilibration
    if beta > 0.76:
        U = np.ones((3, L, L, L), dtype=np.int8)
    else:
        U = rng.choice(np.array([-1, 1], dtype=np.int8), size=(3, L, L, L))

    coords = np.arange(L)
    cb0 = (coords[:, None, None] + coords[None, :, None] + coords[None, None, :]) % 2 == 0
    cb1 = ~cb0

    def sweep():
        for mu in (0, 1, 2):
            other_dirs = [nu for nu in (0, 1, 2) if nu != mu]
            for mask in (cb0, cb1):
                staple_sum = np.zeros((L, L, L), dtype=np.int16)
                for nu in other_dirs:
                    # Forward staple in (mu, nu) plane
                    s_fwd = (
                        np.roll(U[nu], -1, axis=mu)
                        * np.roll(U[mu], -1, axis=nu)
                        * U[nu]
                    )
                    # Backward staple in (mu, nu) plane
                    s_bwd = (
                        np.roll(np.roll(U[nu], -1, axis=mu), 1, axis=nu)
                        * np.roll(U[mu], 1, axis=nu)
                        * np.roll(U[nu], 1, axis=nu)
                    )
                    staple_sum += s_fwd + s_bwd
                # Flipping U[mu] changes action by dS = 2 * beta * U[mu] * staple_sum
                dS = 2.0 * beta * U[mu] * staple_sum
                flip = mask & ((dS <= 0.0) | (rng.uniform(size=(L, L, L)) < np.exp(-np.minimum(50.0, np.maximum(0.0, dS)))))
                U[mu] = np.where(flip, -U[mu], U[mu])

    def measure():
        # plaquette, 1x2 and 2x2 Wilson loops averaged over the three planes
        total = np.zeros(3)
        for (a, b) in ((0, 1), (1, 2), (2, 0)):
            pl = U[a] * np.roll(U[b], -1, axis=a) * np.roll(U[a], -1, axis=b) * U[b]
            w12 = pl * np.roll(pl, -1, axis=a)
            w21 = pl * np.roll(pl, -1, axis=b)
            w22 = w12 * np.roll(w12, -1, axis=b)
            total += [pl.mean(), 0.5 * (w12.mean() + w21.mean()), w22.mean()]
        return total / 3.0

    for _ in range(n_therm):
        sweep()
    vals = []
    for _ in range(n_meas):
        sweep()
        sweep()
        vals.append(measure())
    v = np.array(vals)
    blocks = v.reshape(10, -1, 3).mean(axis=1)

    def chi(m):  # Creutz ratio -ln( W22 W11 / W12^2 )
        return -math.log(m[2] * m[0] / m[1] ** 2)

    jk = [chi((blocks.sum(axis=0) - blocks[i]) / 9) for i in range(10)]
    p, _, w22 = v.mean(axis=0)
    return float(p), float(w22), chi(v.mean(axis=0)), float(math.sqrt(9 * np.var(jk)))


def test_3_3d_z2_deconfinement_and_duality():
    print("\n" + "=" * 74)
    print("3. 3D Z2 LATTICE GAUGE THEORY: CONFINEMENT <-> DECONFINEMENT & DUALITY")
    print("=" * 74)
    # Exact Wegner / Kramers-Wannier duality to 3D Ising critical point J_c = 0.2216546
    J_c_3d_ising = 0.2216546
    beta_c = -0.5 * math.log(math.tanh(J_c_3d_ising))
    duality_prod = math.sinh(2.0 * beta_c) * math.sinh(2.0 * J_c_3d_ising)
    duality_err = abs(duality_prod - 1.0)
    assert duality_err < 1e-14
    print(f"  Wegner 3D Ising Duality: J_c = {J_c_3d_ising:.7f} -> beta_c = {beta_c:.6f} (sinh*sinh = {duality_prod:.15f}, err {duality_err:.2e})")

    betas = [0.25, 0.35, 0.55, 0.68, 0.76, 0.90, 1.15]
    results = {}
    for idx, b in enumerate(betas):
        p_avg, w22_avg, chi, err = run_3d_z2_mc(8, b, n_therm=300, n_meas=2000, seed=9610 + idx)
        results[b] = (p_avg, w22_avg, chi)
        print(f"  beta = {b:.2f} (8^3 MC): <U_p> = {p_avg:.4f}  <W(2,2)> = {w22_avg:.4f}  chi(2,2) = {chi:.4f} +- {err:.4f}"
              f"  (strong-coupling guess -ln tanh = {-math.log(math.tanh(b)):.3f})")

    assert results[0.55][0] < 0.62 and results[0.55][1] < 0.15
    assert results[1.15][0] > 0.95 and results[1.15][1] > 0.85
    assert results[0.35][2] > 0.9 and results[0.55][2] > 0.4, "string tension must be large below beta_c"
    assert results[0.90][2] < 0.01 and results[1.15][2] < 0.01, "and nearly vanish above it"
    assert abs(results[0.35][2] + math.log(math.tanh(0.35))) < 0.15
    return results


PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : () => ({ addColorStop() {} }), set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, textContent: '', value: '', width: 840, height: 490,
  classList: { toggle() {}, add() {}, remove() {}, contains: () => false }, getContext: () => ctx, addEventListener() {} });
const box = { addEventListener() {}, requestAnimationFrame: () => 0,
  document: { getElementById: el, documentElement: el('_root'), body: el('_body') } };
box.window = box;
const end = src.lastIndexOf('})();');
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={MC_3D,get drift(){return [lastActionDrift,lastGaugeDrift,lastLinksFlipped]}};' + src.slice(end), box);
const x = box.x, out = { table: x.MC_3D, gauge: [], tube: [] };
for (const g of ['u1', 'z2']) { box.setGaugeGroup(g); box.scrambleGlobalGauge(); out.gauge.push([g, ...x.drift]); }
for (const r of [1.2, 1.3]) { box.setTubePreset(r, 0.9); out.tube.push([r, el('kpiTubeSt').textContent]); }
console.log(JSON.stringify(out));
"""


def test_4_page(results):
    print("\n" + "=" * 74)
    print("4. THE PAGE AGAINST THIS SCRIPT")
    print("=" * 74)
    node = shutil.which("node")
    if not node:
        print("  node not found: page code not run")
        return
    page = Path(__file__).resolve().parent.parent / "labs" / "lattice_gauge_wilson_viz.html"
    res = subprocess.run([node, "-e", PAGE_DRIVER, str(page)], capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr[-2000:]
    p = json.loads(res.stdout)
    assert [row["b"] for row in p["table"]] == list(results)
    for row in p["table"]:
        for key, val in zip(("p", "w", "chi"), results[row["b"]]):
            assert abs(row[key] - val) < 6e-4, (row, key, val)
    print("  page's seven-point 3D table equals this run")
    for g, ds, dw, n in p["gauge"]:
        assert ds < 1e-9 and dw < 1e-12 and n > 50, (g, ds, dw, n)
        print(f"  page {g}: scramble changed {n} links, |dS| = {ds:.1e}, |dW(2,2)| = {dw:.1e}")
    assert p["tube"] == [[1.2, "STRING"], [1.3, "2 MESONS"]], p["tube"]
    print("  schematic string breaks between 1.2 and 1.3 fm at 0.9 GeV/fm")


def main():
    test_1_exact_local_gauge_invariance()
    test_2_2d_u1_confinement_and_creutz()
    results = test_3_3d_z2_deconfinement_and_duality()
    test_4_page(results)
    print("\n" + "=" * 74)
    print("ALL LAB #96 CHECKS PASSED")
    print("=" * 74)


if __name__ == "__main__":
    main()

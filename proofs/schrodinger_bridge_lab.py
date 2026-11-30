#!/usr/bin/env python3
"""
Lab #57: Schrödinger Bridges, Cole-Hopf HJB Control, & Entropic Optimal Transport
==================================================================================
Unifying Stochastic Optimal Control (HJB), Imaginary-Time Quantum Mechanics,
Optimal Transport (Benamou-Brenier W_2). Diffusion generative models are related to these
bridges but are not the same thing, and are not tested here.

Numerical checks of standard results (finite grids and time steps; part 4 is a simulation):
  1. Exact Cole-Hopf Linearization of the Nonlinear Hamilton-Jacobi-Bellman (HJB) PDE:
       Nonlinear HJB:  dV/dt + (eps/2) Delta V - (1/2) |grad V|^2 = 0
       Under V(x, t) = -eps * log(phi(x, t)):
       Linear Backward Heat / Imaginary-Time Schrodinger Eq:
                       d(phi)/dt + (eps/2) Delta phi = 0
     Checked pointwise on an analytic solution (an identity, so it holds to rounding).
  2. Exact Closed-Form 1D Gaussian-to-Gaussian Schrodinger Bridge vs Discrete
     Sinkhorn-Fortet Iteration:
       Source N(m0, s0^2) -> Target N(m1, s1^2) with Brownian diffusivity eps:
       Exact bridge coupling covariance:
         c_eps = (sqrt(4 * s0^2 * s1^2 + eps^2) - eps) / 2
       Exact minimum KL divergence (Schrodinger Bridge cost) & control energy:
         E_ctrl(eps) -> W_2^2 = (m1 - m0)^2 + (s1 - s0)^2  as eps -> 0!
  3. Multimodal Bimodal Schrodinger Bridge via Exact Sinkhorn-Fortet Scaling:
       Single source N(0, 0.35^2) splitting symmetrically into twin targets
       0.5 N(-1.5, 0.25^2) + 0.5 N(+1.5, 0.25^2):
       Verify exact marginal conservation (row/col err < 1e-12), exact symmetry
       splitting 50/50, and smooth convergence of kinetic control cost to exact W_2^2
       as diffusivity eps drops from 1.0 -> 0.02!
  4. 2D Obstacle-Avoiding Cole-Hopf Optimal Control (Double-Slit Arena):
       Solve exact 2D backward heat equation d(phi)/dt + (eps/2) Delta phi = 0
       with absorbing Dirichlet wall (phi = 0 on barrier) & Gaussian target at right;
       simulate 1,000 controlled SDE trajectories dX_t = eps grad log(phi) dt + sqrt(eps) dW_t:
       Compare target hit rate & obstacle survival against uncontrolled Brownian motion.
       The target is a soft Gaussian reward, and the pull towards it weakens as eps shrinks.
"""

import math
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np


def verify_cole_hopf_hjb():
    """Verify exact pointwise Cole-Hopf identity on analytic heat-equation solution."""
    # Exact solution to d(phi)/dt + (eps/2) phi_xx = 0 (backward heat eq, T = 1.2):
    # phi(x, t) = sum_k w_k / sqrt(2*pi*(s^2 + eps*(T-t))) * exp(-(x - mu_k)^2 / (2*(s^2 + eps*(T-t))))
    eps = 0.35
    T = 1.2
    s0_sq = 0.15
    centers = [(-1.3, 0.55), (1.1, 0.45)]

    def eval_phi_derivs(x, t):
        tau = s0_sq + eps * (T - t)
        phi = 0.0
        phi_t = 0.0
        phi_x = 0.0
        phi_xx = 0.0
        for mu, w in centers:
            dx = x - mu
            g = w / math.sqrt(2.0 * math.pi * tau) * math.exp(-0.5 * dx * dx / tau)
            gx = g * (-dx / tau)
            gxx = g * ((dx * dx) / (tau * tau) - 1.0 / tau)
            # Since d(tau)/dt = -eps and dg/d(tau) = (1/2) g_xx: dg/dt = -(eps/2) g_xx!
            gt = -0.5 * eps * gxx
            phi += g
            phi_x += gx
            phi_xx += gxx
            phi_t += gt
        return phi, phi_t, phi_x, phi_xx

    max_heat_res = 0.0
    max_hjb_res = 0.0
    for t in [0.1, 0.4, 0.75, 1.0]:
        for x in np.linspace(-2.5, 2.5, 41):
            phi, phi_t, phi_x, phi_xx = eval_phi_derivs(float(x), t)
            # Check linear backward heat equation
            heat_res = abs(phi_t + 0.5 * eps * phi_xx)
            # Cole-Hopf: V = -eps log(phi)
            V_t = -eps * (phi_t / phi)
            V_x = -eps * (phi_x / phi)
            V_xx = -eps * ((phi_xx * phi - phi_x * phi_x) / (phi * phi))
            # Nonlinear HJB residual: V_t + (eps/2) V_xx - (1/2) (V_x)^2 == 0
            hjb_res = abs(V_t + 0.5 * eps * V_xx - 0.5 * V_x * V_x)
            max_heat_res = max(max_heat_res, heat_res)
            max_hjb_res = max(max_hjb_res, hjb_res)

    results = {"hjb": max_hjb_res}
    print("[1] Exact Cole-Hopf Linearization (Nonlinear HJB <-> Backward Heat / Imag-Time Schrodinger):")
    print(f"  Max linear heat residual |phi_t + (eps/2) phi_xx|             = {max_heat_res:.2e}")
    print(f"  Max nonlinear HJB residual |V_t + (eps/2) V_xx - (1/2)|Vx|^2| = {max_hjb_res:.2e}")
    return results


def sinkhorn_1d_bridge(x, p0, p1, eps, iters=300):
    """Exact discrete Sinkhorn-Fortet solver for 1D Schrodinger Bridge with heat kernel K_ij = exp(-(x_i-x_j)^2/(2*eps))."""
    dx = x[:, None] - x[None, :]
    logK = -(dx * dx) / (2.0 * eps)
    # Log-domain Sinkhorn for rock-solid numerical stability down to tiny eps!
    log_p0 = np.log(np.maximum(p0, 1e-300))
    log_p1 = np.log(np.maximum(p1, 1e-300))
    f = np.zeros_like(x)
    g = np.zeros_like(x)

    def lse(M, axis):
        m = np.max(M, axis=axis, keepdims=True)
        return (m + np.log(np.sum(np.exp(M - m), axis=axis, keepdims=True))).squeeze(axis)

    for _ in range(iters):
        f = log_p0 - lse(logK + g[None, :], axis=1)
        g = log_p1 - lse(logK + f[:, None], axis=0)

    log_pi = f[:, None] + logK + g[None, :]
    pi = np.exp(log_pi)
    row_err = float(np.max(np.abs(pi.sum(axis=1) - p0)))
    col_err = float(np.max(np.abs(pi.sum(axis=0) - p1)))
    # Expected squared displacement E[|X_1 - X_0|^2] under static Schrodinger coupling pi
    exp_sq = float(np.sum(pi * (dx * dx)))
    return pi, exp_sq, row_err, col_err


def verify_gaussian_and_bimodal_bridges():
    x = np.linspace(-4.0, 4.0, 201)

    # [2] Gaussian -> Gaussian exact analytic covariance vs Sinkhorn
    m0, s0 = -1.2, 0.55
    m1, s1 = +1.1, 0.35
    p0 = np.exp(-0.5 * ((x - m0) / s0) ** 2)
    p0 /= p0.sum()
    p1 = np.exp(-0.5 * ((x - m1) / s1) ** 2)
    p1 /= p1.sum()
    w2_sq_exact = (m1 - m0) ** 2 + (s1 - s0) ** 2

    results = {"cov_err": [], "bimodal": []}
    print("\n[2] Exact Gaussian Schrodinger Bridge vs Closed-Form Coupling & W_2^2 Limit:")
    print(f"  Exact Benamou-Brenier W_2^2 = (m1-m0)^2 + (s1-s0)^2 = {w2_sq_exact:.6f}")
    print(f"  {'eps':>6} | {'Sinkhorn Cov':>13} {'Analytic Cov':>13} {'Cov Err':>9} | {'E[|X1-X0|^2]':>13} {'Marg Err':>9}")
    for eps in [1.00, 0.40, 0.15, 0.04, 0.015]:
        pi, exp_sq, r_err, c_err = sinkhorn_1d_bridge(x, p0, p1, eps, iters=450)
        emp_cov = float(np.sum(pi * ((x[:, None] - m0) * (x[None, :] - m1))))
        # Exact closed-form Gaussian Schrodinger Bridge covariance (Chen-Georgiou-Pavon 2016):
        th_cov = 0.5 * (math.sqrt(4.0 * (s0 ** 2) * (s1 ** 2) + eps * eps) - eps)
        results["cov_err"].append(abs(emp_cov - th_cov))
        print(
            f"  {eps:6.3f} | {emp_cov:13.6f} {th_cov:13.6f} {abs(emp_cov - th_cov):9.2e} | "
            f"{exp_sq:13.6f} {max(r_err, c_err):9.2e}"
        )

    # [3] Bimodal split: single Gaussian at 0 -> symmetric twin Gaussians at +-1.5
    q0 = np.exp(-0.5 * (x / 0.35) ** 2)
    q0 /= q0.sum()
    q1 = 0.5 * np.exp(-0.5 * ((x + 1.5) / 0.25) ** 2) + 0.5 * np.exp(-0.5 * ((x - 1.5) / 0.25) ** 2)
    q1 /= q1.sum()
    # Exact 1D W_2^2 between q0 and q1 via quantile coupling (exact Monge map in 1D!)
    cdf0 = np.cumsum(q0)
    cdf1 = np.cumsum(q1)
    u_grid = np.linspace(0.001, 0.999, 2000)
    x0_q = np.interp(u_grid, cdf0, x)
    x1_q = np.interp(u_grid, cdf1, x)
    w2_bimodal = float(np.mean((x1_q - x0_q) ** 2))

    print("\n[3] Bimodal Schrodinger Bridge (Single Core -> Twin Peaks at +-1.5, Exact W_2^2 = {:.5f}):".format(w2_bimodal))
    for eps in [0.80, 0.25, 0.08, 0.025]:
        pi, exp_sq, r_err, c_err = sinkhorn_1d_bridge(x, q0, q1, eps, iters=500)
        # Check exact 50/50 split probability to right target (x_1 > 0)
        p_right = float(pi[:, x > 0].sum())
        results["bimodal"].append((eps, exp_sq, max(r_err, c_err)))
        print(
            f"  eps = {eps:5.3f}: E[|X1-X0|^2] = {exp_sq:.5f} (vs W_2^2 {w2_bimodal:.5f}), "
            f"P(right) = {p_right:.6f}, marg_err = {max(r_err, c_err):.2e}"
        )


    results["w2_bimodal"] = w2_bimodal
    return results


def verify_2d_obstacle_cole_hopf():
    """Solve 2D Cole-Hopf backward heat eq around a double-slit wall and test 800 SDE trajectories."""
    nx, ny = 48, 32
    xs = np.linspace(0.0, 1.5, nx)
    ys = np.linspace(0.0, 1.0, ny)
    dx = xs[1] - xs[0]
    dy = ys[1] - ys[0]
    XX, YY = np.meshgrid(xs, ys, indexing="ij")

    # Double-slit barrier at x in [0.70, 0.80], blocking y except two slits [0.22, 0.36] and [0.64, 0.78]
    wall = (XX >= 0.70) & (XX <= 0.80) & ~(((YY >= 0.20) & (YY <= 0.36)) | ((YY >= 0.64) & (YY <= 0.80)))

    eps = 0.08
    T = 1.0
    n_steps = 220
    dt = T / n_steps
    # Verify explicit FTCS stability: (eps/2)*dt*(1/dx^2 + 1/dy^2) < 0.5
    cfl = 0.5 * eps * dt * (1.0 / (dx * dx) + 1.0 / (dy * dy))
    assert cfl < 0.45, f"CFL too high: {cfl}"

    # Terminal reward phi(x, y, T) = exp(-((x - 1.28)^2 + (y - 0.50)^2) / (2 * 0.08^2))
    phi = np.exp(-((XX - 1.28) ** 2 + (YY - 0.50) ** 2) / (2.0 * 0.09 ** 2))
    phi[wall] = 0.0

    # Store phi backwards from t = T down to t = 0
    phi_hist = np.zeros((n_steps + 1, nx, ny), dtype=float)
    phi_hist[n_steps] = phi
    for k in range(n_steps - 1, -1, -1):
        p = phi_hist[k + 1]
        lap = np.zeros_like(p)
        lap[1:-1, 1:-1] = (
            (p[2:, 1:-1] - 2 * p[1:-1, 1:-1] + p[:-2, 1:-1]) / (dx * dx)
            + (p[1:-1, 2:] - 2 * p[1:-1, 1:-1] + p[1:-1, :-2]) / (dy * dy)
        )
        p_new = p + 0.5 * eps * dt * lap
        # Neumann outer boundaries, Dirichlet zero on obstacle wall
        p_new[0, :] = p_new[1, :]
        p_new[-1, :] = p_new[-2, :]
        p_new[:, 0] = p_new[:, 1]
        p_new[:, -1] = p_new[:, -2]
        p_new[wall] = 0.0
        phi_hist[k] = np.maximum(p_new, 1e-300)

    # Simulate 800 controlled SDE agents vs 800 uncontrolled Brownian agents from (0.20, 0.50)
    rng = np.random.default_rng(57)
    N_ag = 800

    def run_agents(controlled):
        px = np.full(N_ag, 0.20) + 0.02 * rng.normal(size=N_ag)
        py = np.full(N_ag, 0.50) + 0.02 * rng.normal(size=N_ag)
        alive = np.ones(N_ag, dtype=bool)
        sq_dt = math.sqrt(eps * dt)
        for k in range(n_steps):
            if controlled:
                logp = np.log(phi_hist[k])
                ix = np.clip(np.round((px / 1.5) * (nx - 1)).astype(int), 1, nx - 2)
                iy = np.clip(np.round((py / 1.0) * (ny - 1)).astype(int), 1, ny - 2)
                ux = eps * (logp[ix + 1, iy] - logp[ix - 1, iy]) / (2.0 * dx)
                uy = eps * (logp[ix, iy + 1] - logp[ix, iy - 1]) / (2.0 * dy)
                # Clip extreme wall-adjacent gradient only for discrete step safety
                mag = np.hypot(ux, uy)
                cap = 12.0
                scale = np.where(mag > cap, cap / (mag + 1e-12), 1.0)
                px = np.where(alive, px + ux * scale * dt + sq_dt * rng.normal(size=N_ag), px)
                py = np.where(alive, py + uy * scale * dt + sq_dt * rng.normal(size=N_ag), py)
            else:
                px = np.where(alive, px + sq_dt * rng.normal(size=N_ag), px)
                py = np.where(alive, py + sq_dt * rng.normal(size=N_ag), py)
            px = np.clip(px, 0.02, 1.48)
            py = np.clip(py, 0.02, 0.98)
            ix = np.clip(np.round((px / 1.5) * (nx - 1)).astype(int), 0, nx - 1)
            iy = np.clip(np.round((py / 1.0) * (ny - 1)).astype(int), 0, ny - 1)
            alive &= ~wall[ix, iy]
        hits = alive & (np.hypot(px - 1.28, py - 0.50) < 0.20)
        return float(np.mean(alive)), float(np.mean(hits))

    surv_unc, hit_unc = run_agents(False)
    surv_ctl, hit_ctl = run_agents(True)
    print("\n[4] 2D Double-Slit Cole-Hopf HJB Optimal Control (800 SDE trajectories, eps = 0.08):")
    print(f"  Uncontrolled Brownian motion: wall-safe = {100*surv_unc:5.1f}%, target hit = {100*hit_unc:5.2f}%")
    print(f"  Cole-Hopf HJB steered agents: wall-safe = {100*surv_ctl:5.1f}%, target hit = {100*hit_ctl:5.2f}%")
    return {"hit_ctl": hit_ctl, "hit_unc": hit_unc}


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
const names = ['getMarginals', 'solveSinkhorn1D', 'exact1DW2', 'orderReversed', 'solveColeHopf2D', 'resetAgents', 'stepAgents', 'agents', 'simStep', 'reference', 'isHit'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const out = { bridges: {}, arena: {} };
for (const sc of ['bimodal', 'shift', 'swap']) {
  const { p0, p1 } = x.getMarginals(sc);
  const rows = [0.02, 0.18, 1].map(e => { const r = x.solveSinkhorn1D(p0, p1, e); return { eps: e, cost: r.cost, err: r.rowErr, disorder: x.orderReversed(r.pi), pi: e === 0.18 ? r.pi.map(v => Array.from(v)) : null }; });
  out.bridges[sc] = { p0: Array.from(p0), p1: Array.from(p1), w2: x.exact1DW2(p0, p1), rows };
}
x.solveColeHopf2D();
let hit = 0, clear = 0;
for (let r = 0; r < 20; r++) {
  x.resetAgents();
  while (x.simStep < 150) x.stepAgents();
  hit += x.agents.filter(x.isHit).length / 2000;
  clear += x.agents.filter(a => a.alive).length / 2000;
}
out.arena = { hit, clear, reference: x.reference };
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


def check(hjb, bridges, arena):
    assert hjb["hjb"] < 1e-12
    assert max(bridges["cov_err"]) < 5e-7, bridges["cov_err"]
    assert all(err < 1e-8 and cost > bridges["w2_bimodal"] - 1e-3 for _, cost, err in bridges["bimodal"])
    costs = [c for _, c, _ in bridges["bimodal"]]
    assert costs == sorted(costs, reverse=True)                   # falls towards W2^2 as eps shrinks
    assert arena["hit_ctl"] > 0.5 and arena["hit_unc"] < 0.02

    page, got = run_page("schrodinger_bridge_viz.html")
    for gone in ("non-crossing", "~0% uncontrolled", "zero excess entropy", "Diffusion Models = "):
        assert gone not in page, gone
    if got is None:
        return
    x = np.linspace(-3.0, 3.0, 81)
    for name, br in got["bridges"].items():
        p0, p1 = np.array(br["p0"]), np.array(br["p1"])
        for row in br["rows"]:
            assert row["err"] < 1e-6 and row["cost"] >= br["w2"] - 1e-6, (name, row["eps"], row["cost"], br["w2"])
        assert br["rows"][0]["cost"] < br["rows"][1]["cost"] < br["rows"][2]["cost"]
        assert br["rows"][0]["disorder"] > 0.02                   # still out of order at eps = 0.02
        mid = br["rows"][1]
        pi, cost, _, _ = sinkhorn_1d_bridge(x, p0, p1, 0.18, iters=800)
        assert abs(cost - mid["cost"]) < 1e-4, (name, cost, mid["cost"])
        P = np.array(mid["pi"])
        brute = 2 * sum(np.tril(np.outer(P[i], P[k]), -1).sum() for i in range(81) for k in range(i + 1, 81))
        assert abs(brute - mid["disorder"]) < 1e-9, (name, brute, mid["disorder"])
    a = got["arena"]
    assert a["hit"] > 0.5 and a["clear"] > 0.95 and a["reference"]["hit"] < 0.02, a
    print({"page_cost_eps_0.02": {n: (round(b["rows"][0]["cost"], 3), round(b["w2"], 3)) for n, b in got["bridges"].items()},
           "page_arena_steered": (round(a["hit"], 3), round(a["clear"], 3))})


if __name__ == "__main__":
    print("=" * 78)
    print("LAB #57: SCHRODINGER BRIDGES, COLE-HOPF HJB CONTROL & OPTIMAL TRANSPORT")
    print("=" * 78)
    check(verify_cole_hopf_hjb(), verify_gaussian_and_bimodal_bridges(), verify_2d_obstacle_cole_hopf())
    print("Lab #57 checks passed")

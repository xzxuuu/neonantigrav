#!/usr/bin/env python3
"""
Lab #62 — Neural Scaling Laws, Double Descent & Edge of Stability
==================================================================
Three separate things of different standing: a fitted law (1), a theorem about linear
regression illustrated numerically (2), and an observation about gradient descent (3).

1. Chinchilla Compute-Optimal Scaling (Hoffmann et al. 2022):
   Minimize L(N, D) = E + A / N^alpha + B / D^beta  subject to  C = 6 N D.
   - Exact Lagrange optimality: dL/d(log N) = dL/d(log D) to machine precision (<1e-12)
   - Optimal frontier N*(C) ~ C^a, D*(C) ~ C^b with a = beta/(alpha+beta), b = alpha/(alpha+beta)
   - The optimum is exact for the fitted formula; the formula itself is an empirical fit
   - Comparison at Gopher/Chinchilla compute C = 5.76e23 FLOPs (70B x 1.4T vs 280B x 300B)
   - Inference-optimal overtraining trade-off (Llama-3 / Gemma regime)

2. Double Descent & Exact Marchenko-Pastur Ridgeless Peak (Hastie et al. 2022):
   Minimum-norm interpolator w_hat = X^+ y with aspect ratio gamma = P / N:
   - Smallest nonzero singular value sigma_min(X)/sqrt(N) -> |1 - sqrt(gamma)| -> 0 at gamma = 1
   - Empirical test MSE across gamma in [0.15, 4.0] matches exact closed-form theory:
       gamma < 1: R = sigma^2 / (1 - gamma)
       gamma > 1: R = r^2 * (1 - 1/gamma) + sigma^2 * (1 + 1/(gamma - 1))
   - Ridge regularization lambda > 0 completely eliminates the gamma = 1 explosion

3. Edge of Stability (Cohen et al. 2021):
   Full-batch Gradient Descent on a real 2-layer tanh MLP with EXACT Hessian eigvalsh:
   - On the default seed, at eta = 0.1 and 0.2, lambda_max(H) climbs to about 2 / eta and
     stays near it while the loss drops. Some other seeds do not (reported below).
   - After halving eta, lambda_max rises again but need not reach the new value 4 / eta.
"""

import math
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np


# =============================================================================
# 1. CHINCHILLA COMPUTE-OPTIMAL SCALING LAWS
# =============================================================================
def verify_chinchilla_scaling():
    print("=" * 74)
    print("[1] CHINCHILLA COMPUTE-OPTIMAL SCALING: L(N, D) = E + A/N^a + B/D^b")
    print("=" * 74)
    # Chinchilla scaling law (Hoffmann et al. 2022; Epoch AI / Besiroglu et al. 2024 exact re-fit)
    E = 1.8172
    A = 482.01
    B = 2085.43
    alpha = 0.3478
    beta = 0.3658

    a = beta / (alpha + beta)
    b = alpha / (alpha + beta)
    G = ((alpha * A) / (beta * B)) ** (1.0 / (alpha + beta))

    def loss(N, D):
        return E + A * (N ** (-alpha)) + B * (D ** (-beta))

    def opt_ND(C):
        N = G * ((C / 6.0) ** a)
        D = (1.0 / G) * ((C / 6.0) ** b)
        return N, D

    print(f"  Exponents: a = beta/(alpha+beta) = {a:.5f}, b = alpha/(alpha+beta) = {b:.5f}, a+b = {a+b:.1f}")
    print(f"  Scaling constant G = {G:.5f}")

    # Verify exact KKT / Lagrange optimality across 8 orders of magnitude of FLOPs
    max_kkt_err = 0.0
    print("\n  Compute C (FLOPs)   |  N*(C) params  |  D*(C) tokens  |  D*/N*  |  L*(C)")
    print("  " + "-" * 70)
    for exp in [19, 20, 21, 22, 23, 24, 25]:
        C = 10.0 ** exp
        N_opt, D_opt = opt_ND(C)
        # Along C = 6ND, log-derivative dL/d(log N) = -alpha*A/N^alpha + beta*B/D^beta = 0
        kkt = abs(-alpha * A * (N_opt ** (-alpha)) + beta * B * (D_opt ** (-beta)))
        max_kkt_err = max(max_kkt_err, kkt)
        L_opt = loss(N_opt, D_opt)
        print(
            f"  1e{exp:<2d}                |  {N_opt/1e9:10.3f} B  |  {D_opt/1e9:10.1f} B  |"
            f"  {D_opt/N_opt:5.1f}x |  {L_opt:.4f}"
        )

    assert max_kkt_err < 1e-12, f"KKT optimality failed: {max_kkt_err}"
    print(f"\n  Exact Lagrange KKT optimality error across 1e19..1e25 FLOPs: {max_kkt_err:.2e}")

    # Famous Chinchilla vs Gopher fixed-compute test (C = 5.76e23 FLOPs)
    C_gopher = 5.76e23
    N_opt, D_opt = opt_ND(C_gopher)
    L_chinchilla = loss(N_opt, D_opt)
    # Gopher-like over-parameterized allocation (280B params, ~343B tokens at exact same C)
    N_gopher = 280e9
    D_gopher = C_gopher / (6.0 * N_gopher)
    L_gopher = loss(N_gopher, D_gopher)
    # Modern inference-optimal (Llama-3-style 4x smaller model trained 4x longer at same C)
    N_inf = N_opt / 4.0
    D_inf = D_opt * 4.0
    L_inf = loss(N_inf, D_inf)

    print(f"\n  Fixed Compute Iso-FLOP C = 5.76e23 FLOPs:")
    print(f"    Chinchilla-optimal : N = {N_opt/1e9:6.2f} B, D = {D_opt/1e12:5.2f} T ({D_opt/N_opt:5.1f} tok/param) -> L = {L_chinchilla:.4f}")
    print(f"    Gopher-style (4x N): N = {N_gopher/1e9:6.2f} B, D = {D_gopher/1e12:5.2f} T ({D_gopher/N_gopher:5.1f} tok/param) -> L = {L_gopher:.4f} (+{L_gopher-L_chinchilla:.4f} nats)")
    print(f"    Inference-opt(1/4N): N = {N_inf/1e9:6.2f} B, D = {D_inf/1e12:5.2f} T ({D_inf/N_inf:5.1f} tok/param) -> L = {L_inf:.4f} (+{L_inf-L_chinchilla:.4f} nats, 4x cheaper inference!)")
    assert L_chinchilla < L_gopher and L_chinchilla < L_inf
    return {
        "a": a, "b": b, "max_kkt_err": max_kkt_err,
        "L_chinchilla": L_chinchilla, "L_gopher": L_gopher, "ratio_gopher_C": D_opt / N_opt
    }


# =============================================================================
# 2. DOUBLE DESCENT & EXACT MARCHENKO-PASTUR RIDGELESS INTERPOLATION PEAK
# =============================================================================
def verify_double_descent():
    print("\n" + "=" * 74)
    print("[2] DOUBLE DESCENT & MARCHENKO-PASTUR RIDGELESS BLOWUP (gamma = P / N)")
    print("=" * 74)
    rng = np.random.default_rng(42)
    N = 200
    sigma = 0.5
    sigma2 = sigma ** 2
    r2 = 1.0  # ||w*||^2 = 1

    gammas = [0.20, 0.50, 0.75, 0.90, 0.98, 1.02, 1.15, 1.50, 2.00, 3.00, 4.00]
    trials = 40

    def mp_theory_ridgeless(g):
        if g < 1.0:
            return sigma2 / (1.0 - g)
        else:
            return r2 * (1.0 - 1.0 / g) + sigma2 * (1.0 + 1.0 / (g - 1.0))

    print("  gamma = P/N |  s_min/sqrt(N) (MP) |  Empirical MSE |  Exact MP Theory |  Ridge (lam=0.1)")
    print("  " + "-" * 84)

    emp_peak = 0.0
    emp_over = 0.0
    ridge_peak = 0.0
    rel_errors = []

    for g in gammas:
        P = max(2, int(round(g * N)))
        g_eff = P / N
        mses = []
        mses_ridge = []
        smins = []

        for _ in range(trials):
            X = rng.standard_normal((N, P))
            w_star = rng.standard_normal(P)
            w_star = w_star / np.linalg.norm(w_star) * math.sqrt(r2)
            eps = rng.normal(0.0, sigma, size=N)
            y = X @ w_star + eps

            # SVD for exact minimum-norm ridgeless & ridge solutions
            U, s, Vt = np.linalg.svd(X, full_matrices=False)
            smins.append(s[-1] / math.sqrt(N))

            # Ridgeless w_hat = V S^+ U^T y
            uty = U.T @ y
            w_hat = Vt.T @ (uty / s)
            # Exact out-of-sample expected squared prediction error: ||w_hat - w*||^2 + sigma^2
            mses.append(float(np.sum((w_hat - w_star) ** 2) + sigma2))

            # Ridge solution with lambda = 0.1 * N
            lam = 0.1 * N
            w_ridge = Vt.T @ ((s / (s ** 2 + lam)) * uty)
            mses_ridge.append(float(np.sum((w_ridge - w_star) ** 2) + sigma2))

        emp = float(np.mean(mses))
        emp_r = float(np.mean(mses_ridge))
        th = mp_theory_ridgeless(g_eff)
        smin_emp = float(np.mean(smins))
        smin_mp = abs(1.0 - math.sqrt(g_eff))

        if abs(g - 0.98) < 0.05:
            emp_peak = max(emp_peak, emp)
            ridge_peak = max(ridge_peak, emp_r)
        if abs(g - 4.0) < 0.05:
            emp_over = emp
        if abs(g_eff - 1.0) >= 0.12:
            rel_errors.append(abs(emp - th) / th)

        print(
            f"    {g_eff:5.2f}     |  {smin_emp:5.3f} ({smin_mp:5.3f})      |"
            f"    {emp:8.3f}    |     {th:8.3f}     |     {emp_r:7.3f}"
        )

    mean_rel_err = float(np.mean(rel_errors))
    print(f"\n  Interpolation peak (near gamma=1): ridgeless MSE = {emp_peak:.2f} -> ridge(0.1) = {ridge_peak:.3f} ({emp_peak/ridge_peak:.1f}x; larger of the runs at gamma = 0.98 and 1.02)")
    theory_ratio = mp_theory_ridgeless(0.98)
    print(f"  Ridgeless theory at gamma = 0.98: {theory_ratio:.2f}")
    print(f"  Second descent (gamma=4.00)    : ridgeless MSE drops back to {emp_over:.3f} (theory = {mp_theory_ridgeless(4.0):.3f})")
    print(f"  Mean relative error vs exact Hastie-Montanari MP formula (|gamma-1|>=0.12): {100*mean_rel_err:.2f}%")
    assert emp_peak > 4.0 * emp_over, "Double descent peak did not dominate overparameterized basin!"
    assert mean_rel_err < 0.10, f"MP theory mismatch too large: {mean_rel_err}"
    return {"emp_peak": emp_peak, "emp_over": emp_over, "ridge_peak": ridge_peak, "mean_rel_err": mean_rel_err}


# =============================================================================
# 3. EDGE OF STABILITY (COHEN ET AL. 2021) — EXACT HESSIAN EIGENVALUE TRACKING
# =============================================================================
def verify_edge_of_stability(seed=11, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    say("\n" + "=" * 74)
    say("[3] EDGE OF STABILITY: lambda_max against 2/eta")
    say("=" * 74)
    # 2-hidden-layer tanh MLP: 1 -> H -> H -> 1 (P = H + H + H*H + H + H + 1 = 55 params for H=6)
    # Small exact parameter count lets us compute the EXACT Hessian eigvalsh every few steps!
    rng = np.random.default_rng(seed)
    H = 6
    n_pts = 40
    xs = np.linspace(-2.0, 2.0, n_pts)[:, None]  # (n, 1)
    ys = (2.0 * np.sin(2.4 * xs[:, 0]) + 1.1 * np.cos(4.2 * xs[:, 0]))  # (n,)

    def unpack(theta):
        idx = 0
        W1 = theta[idx:idx + H].reshape(1, H); idx += H
        b1 = theta[idx:idx + H]; idx += H
        W2 = theta[idx:idx + H * H].reshape(H, H); idx += H * H
        b2 = theta[idx:idx + H]; idx += H
        W3 = theta[idx:idx + H]; idx += H
        b3 = theta[idx]
        return W1, b1, W2, b2, W3, b3

    def loss_and_grad(theta):
        W1, b1, W2, b2, W3, b3 = unpack(theta)
        z1 = xs @ W1 + b1           # (n, H)
        a1 = np.tanh(z1)
        z2 = a1 @ W2 + b2           # (n, H)
        a2 = np.tanh(z2)
        pred = a2 @ W3 + b3         # (n,)
        err = pred - ys
        loss = 0.5 * float(np.mean(err ** 2))

        dpred = err / n_pts         # (n,)
        gW3 = a2.T @ dpred
        gb3 = float(np.sum(dpred))
        da2 = dpred[:, None] * W3[None, :]
        dz2 = da2 * (1.0 - a2 ** 2)
        gW2 = a1.T @ dz2
        gb2 = np.sum(dz2, axis=0)
        da1 = dz2 @ W2.T
        dz1 = da1 * (1.0 - a1 ** 2)
        gW1 = xs.T @ dz1
        gb1 = np.sum(dz1, axis=0)
        grad = np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2, gW3, [gb3]])
        return loss, grad

    def exact_top_hessian_eig(theta, eps=1e-5):
        p = len(theta)
        H_mat = np.zeros((p, p), dtype=float)
        for i in range(p):
            dp = np.zeros(p)
            dp[i] = eps
            _, gp = loss_and_grad(theta + dp)
            _, gm = loss_and_grad(theta - dp)
            H_mat[:, i] = (gp - gm) / (2.0 * eps)
        H_mat = 0.5 * (H_mat + H_mat.T)
        return float(np.linalg.eigvalsh(H_mat)[-1])

    P_dim = H + H + H * H + H + H + 1
    theta0 = rng.normal(0.0, 0.55, size=P_dim)
    lam0 = exact_top_hessian_eig(theta0)
    say(f"  2-hidden-layer tanh MLP (1->{H}->{H}->1, P={P_dim}) | Initial sharpness lambda_max(H_0) = {lam0:.3f}")

    results = {}
    for eta in [0.10, 0.20]:
        theta = theta0.copy()
        wall = 2.0 / eta
        losses = []
        lams = []
        steps = 600
        for t in range(steps):
            L, g = loss_and_grad(theta)
            losses.append(L)
            if t % 10 == 0 or t == steps - 1:
                lams.append((t, exact_top_hessian_eig(theta)))
            theta = theta - eta * g

        tail_lams = [val for t, val in lams if t >= 300]
        mean_tail = float(np.mean(tail_lams))
        ratio = mean_tail / wall
        results[eta] = (losses[0], losses[-1], wall, mean_tail, ratio)
        say(
            f"  eta = {eta:.2f} | Stability wall 2/eta = {wall:6.2f} | "
            f"Tail mean lambda_max = {mean_tail:6.2f} ({ratio:.3f} x 2/eta) | "
            f"Loss: {losses[0]:.4f} -> {losses[-1]:.5f}"
        )

    # Learning-rate drop experiment: hit wall at eta=0.20 (wall=10.0), then halve eta->0.10 (wall=20.0)
    theta = theta0.copy()
    for t in range(70):
        _, g = loss_and_grad(theta)
        theta = theta - 0.20 * g
    lam_before_drop = exact_top_hessian_eig(theta)
    for t in range(750):
        _, g = loss_and_grad(theta)
        theta = theta - 0.10 * g
    lam_after_drop = exact_top_hessian_eig(theta)
    say(
        f"\n  LR-Drop Test (eta: 0.20 -> 0.10 at step 70, wall: 10.00 -> 20.00):"
        f"\n    lambda_max before drop = {lam_before_drop:.2f}  -->  after drop = {lam_after_drop:.2f} ({lam_after_drop/lam_before_drop:.2f}x, {lam_after_drop/20:.2f} of the new 2/eta)"
    )
    return {"lam0": lam0, "results": results, "lam_before_drop": lam_before_drop, "lam_after_drop": lam_after_drop,
            "loss_and_grad": loss_and_grad, "top": exact_top_hessian_eig}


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
const names = ['eosState', 'resetEoS', 'eosTrainOneStep', 'estimateTopHessian', 'exactRidgeRisk', 'chinOpt'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const st = x.eosState, mean = a => a.reduce((p, q) => p + q, 0) / a.length, out = { runs: {} };
for (const eta of [0.2, 0.125, 0.1]) {
  x.resetEoS(eta);
  while (st.step < 720) x.eosTrainOneStep();
  const tail = st.histLam.filter((v, i) => st.histStep[i] >= 360);
  out.runs[eta] = { ratio: mean(tail) * eta / 2, lossFirst: st.histLoss[0], lossLast: st.histLoss[st.histLoss.length - 1] };
}
out.theta = Array.from(st.theta);
const v = Float64Array.from(st.vVec);
out.lam = x.estimateTopHessian(st.theta, v, 60);
x.resetEoS(0.2); while (st.step < 70) x.eosTrainOneStep();
out.before = st.histLam[st.histLam.length - 1];
st.eta = 0.1; for (let i = 0; i < 750; i++) x.eosTrainOneStep();
out.after = st.histLam[st.histLam.length - 1];
out.ridge = [0.45, 0.98, 3.2].map(g => [g, x.exactRidgeRisk(g, 0.5, 0), x.exactRidgeRisk(g, 0.5, 0.1)]);
out.chin = x.chinOpt(5.76e23);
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


def page_hessian(theta, top):
    """Top Hessian eigenvalue of the page's network at its weights (same layout, same data)."""
    return top(np.array(theta))


def check(chin, dd, eos, others):
    assert chin["max_kkt_err"] < 1e-12 and chin["L_chinchilla"] < chin["L_gopher"]
    assert dd["emp_peak"] > 4 * dd["emp_over"] and dd["mean_rel_err"] < 0.10
    for eta, (first, last, wall, tail, ratio) in eos["results"].items():
        assert 0.85 <= ratio <= 1.15 and last < 0.05 * first, (eta, ratio)       # the default seed
    near = sum(all(0.85 <= r[4] <= 1.15 for r in o["results"].values()) for o in others)
    assert near < len(others)                                                    # not true of every seed
    assert eos["lam_before_drop"] < eos["lam_after_drop"] < 0.95 * 20            # rises, stops short of 4/eta

    page, got = run_page("scaling_eos_viz.html")
    for gone in ("immediately climb", "rides right along", "SVD", "Llama-3", "Exact KKT"):
        assert gone not in page, gone
    if got is None:
        return
    runs = got["runs"]
    assert 0.95 < runs["0.2"]["ratio"] < 1.1 and runs["0.125"]["ratio"] < 0.92 and runs["0.1"]["ratio"] < 0.88, runs
    assert all(r["lossLast"] < 0.2 * r["lossFirst"] for r in runs.values()), runs
    assert got["before"] < got["after"] < 0.85 * 20
    exact = page_hessian(got["theta"], eos["top"])
    assert abs(got["lam"] - exact) / exact < 0.02, (got["lam"], exact)           # page eigenvalue = full Hessian
    for g, ridgeless, ridge in got["ridge"]:
        want = 0.25 / (1 - g) if g < 1 else 1 - 1 / g + 0.25 * (1 + 1 / (g - 1))
        assert abs(ridgeless - want) < 1e-9 and ridge < ridgeless + 1e-9, g
    assert abs(got["chin"]["N"] / 1e9 - 72.3) < 0.3
    print({"page_tail_ratio": {k: round(v["ratio"], 2) for k, v in runs.items()},
           "page_after_halving": (round(got["before"], 2), round(got["after"], 2)), "seeds_near_at_both_rates": f"{near}/{len(others)}"})


def main():
    chin = verify_chinchilla_scaling()
    dd = verify_double_descent()
    eos = verify_edge_of_stability()
    others = [verify_edge_of_stability(k, verbose=False) for k in range(1, 9)]
    print("\n  Tail lambda_max / (2/eta) at eta = 0.1, 0.2 for seeds 1..8:")
    print("   ", [tuple(round(r[4], 2) for r in o["results"].values()) for o in others])
    check(chin, dd, eos, others)
    print("Lab #62 checks passed")


if __name__ == "__main__":
    main()

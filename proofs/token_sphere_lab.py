#!/usr/bin/env python3
"""
Lab #51: Tokens on the Sphere — a toy model of attention as interacting particles
=================================================================================
Following the idea studied by Geshkovski, Letrouit, Polyanskiy and Rigollet, one
attention layer is read as one small step of motion:

  dx_i/dt = P_{x_i^perp} ( sum_j A_ij(X) V x_j )

x_i is on the unit sphere S^2, A_ij = softmax_j(beta <x_i, x_j>) (or the Sinkhorn
doubly-stochastic version of the same kernel) and V is the value matrix. One head,
3 dimensions, no learned queries or keys, no feed-forward layers: a toy model.

Everything below is numerical observation, not proof:
  1. V = I: the mean log-sum-exp energy has not been seen to fall. The rows of A are
     normalised one by one, so the motion is not a gradient flow of that energy.
  2. Large beta: the cluster count falls in steps and then stays put for a long time.
  3. V = -I at beta = 3: 4, 6, 12 tokens settle on the tetrahedron, octahedron and
     icosahedron. At some other beta they do not.
  4. Sinkhorn against softmax, from 30 starts: higher rank early, no reliable gain later.
  5. V = cos(a) I + sin(a) Omega: for a = 60 and 88 degrees the tokens keep moving.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np


def normalize_rows(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def softmax_attention(X, beta):
    G = X @ X.T
    S = beta * G
    S -= S.max(axis=1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(axis=1, keepdims=True)


def sinkhorn_attention(X, beta, iters=20):
    """Doubly-stochastic attention: symmetric Sinkhorn scaling of exp(beta (<x_i,x_j> - 1))."""
    K = np.exp(beta * (X @ X.T - 1.0)) + 1e-12
    u = np.ones(K.shape[0])
    for _ in range(iters):
        u = np.sqrt(u / (K @ u))
    return u[:, None] * K * u[None, :]


def tangent_proj(X, U):
    """Project vectors U onto tangent spaces T_{x_i} S^(d-1)."""
    dots = np.sum(X * U, axis=1, keepdims=True)
    return U - dots * X


def effective_rank(X):
    """Roy-Vetterli effective rank exp(H(sigma_k^2)) of token covariance on S^(d-1)."""
    s = np.linalg.svd(X, compute_uv=False)
    p = (s ** 2)
    p = p / (p.sum() + 1e-15)
    p = p[p > 1e-15]
    return float(np.exp(-np.sum(p * np.log(p))))


def mean_pairwise_cos(X):
    G = X @ X.T
    N = X.shape[0]
    return float((G.sum() - N) / (N * (N - 1)))


def count_clusters(X, cos_thresh=0.985):
    """Connected-component cluster count on S^(d-1) for tokens with <x_i, x_j> >= cos_thresh."""
    G = X @ X.T
    N = X.shape[0]
    visited = np.zeros(N, dtype=bool)
    clusters = 0
    for i in range(N):
        if visited[i]:
            continue
        clusters += 1
        stack = [i]
        visited[i] = True
        while stack:
            u = stack.pop()
            nbrs = np.where((G[u] >= cos_thresh) & (~visited))[0]
            for v in nbrs:
                visited[v] = True
                stack.append(v)
    return clusters


def free_energy_mean(X, beta):
    """Interaction energy E_beta(X) = (1/(2*beta*N)) sum_i log((1/N) sum_j exp(beta <x_i, x_j>))."""
    G = X @ X.T
    S = beta * G
    m = S.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.mean(np.exp(S - m), axis=1))
    return float(np.mean(lse) / (2.0 * beta))


def rk4_step(X, dt, beta, V, mode="softmax"):
    def rhs(Y):
        A = sinkhorn_attention(Y, beta) if mode == "sinkhorn" else softmax_attention(Y, beta)
        drift = (A @ Y) @ V.T
        return tangent_proj(Y, drift)

    k1 = rhs(X)
    k2 = rhs(normalize_rows(X + 0.5 * dt * k1))
    k3 = rhs(normalize_rows(X + 0.5 * dt * k2))
    k4 = rhs(normalize_rows(X + dt * k3))
    return normalize_rows(X + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4))


def sample_sphere(N, d=3, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N, d))
    return normalize_rows(X)


def main():
    results = {}
    print("=" * 74)
    print("LAB #51: TOKENS ON THE SPHERE — TRANSFORMER PARTICLE DYNAMICS VERIFICATION")
    print("=" * 74)

    # ------------------------------------------------------------------
    # EXPERIMENT 1 & 2: Metastable Concept Staircase (beta=1 vs beta=8)
    # ------------------------------------------------------------------
    N = 48
    X0 = sample_sphere(N, d=3, seed=7)
    I3 = np.eye(3)

    print("\n[1 & 2] Attractive Self-Attention (V = I) on S^2, N = 48 tokens")
    for beta, T_max, dt in [(1.0, 20.0, 0.05), (8.0, 60.0, 0.04)]:
        X = X0.copy()
        steps = int(T_max / dt)
        E_prev = free_energy_mean(X, beta)
        energy_drops = 0
        milestones = {}
        sample_ts = [0, 2, 5, 10, 15, 20, 30, 45, 60]
        for s in range(steps + 1):
            t = s * dt
            for mt in sample_ts:
                if mt <= T_max and mt not in milestones and abs(t - mt) < dt * 0.6:
                    milestones[mt] = (
                        count_clusters(X),
                        effective_rank(X),
                        mean_pairwise_cos(X),
                        free_energy_mean(X, beta),
                    )
            if s < steps:
                X = rk4_step(X, dt, beta, I3, mode="softmax")
                E_now = free_energy_mean(X, beta)
                if E_now < E_prev - 1e-10:
                    energy_drops += 1
                E_prev = E_now

        results[f"drops_beta{beta:g}"] = energy_drops
        results[f"K_beta{beta:g}"] = [milestones[m][0] for m in sorted(milestones)]
        print(f"\n  beta = {beta:.1f} (energy falls observed: {energy_drops}/{steps})")
        print(f"  {'t (depth)':>9} | {'Clusters K':>10} | {'Eff Rank':>8} | {'Mean Cos':>9} | {'Energy E_b':>10}")
        for mt in sorted(milestones):
            K, r, mc, E = milestones[mt]
            print(f"  {mt:9.1f} | {K:10d} | {r:8.4f} | {mc:9.5f} | {E:10.5f}")

    # ------------------------------------------------------------------
    # EXPERIMENT 3: Repulsive Attention (V = -I) -> Platonic Solids
    # ------------------------------------------------------------------
    print("\n[3] Repulsive Attention (V = -I, beta = 3.0) -> Platonic solids on S^2")
    expected_platonic = {
        4: ("Regular Tetrahedron", sorted([-1.0 / 3.0] * 6)),
        6: ("Regular Octahedron", sorted([-1.0] * 3 + [0.0] * 12)),
        12: ("Regular Icosahedron", sorted([-1.0] * 6 + [-1.0 / np.sqrt(5.0)] * 30 + [1.0 / np.sqrt(5.0)] * 30)),
    }
    for n_pts, (name, exp_dots) in expected_platonic.items():
        X = sample_sphere(n_pts, d=3, seed=100 + n_pts)
        n_iters = 4500 if n_pts == 12 else 1800
        for _ in range(n_iters):
            X = rk4_step(X, 0.08, beta=3.0, V=-I3, mode="softmax")
        G = X @ X.T
        tri = np.sort(G[np.triu_indices(n_pts, k=1)])
        max_err = float(np.max(np.abs(tri - np.array(exp_dots))))
        r_eff = effective_rank(X)
        results[f"platonic_{n_pts}"] = max_err
        print(f"  N = {n_pts:2d} ({name:20s}): max dot-product err = {max_err:.3e}, eff_rank = {r_eff:.6f} (ideal 3.0)")

    # the same at beta = 8: the tetrahedron and octahedron do not form
    for n_pts in (4, 6):
        X = sample_sphere(n_pts, d=3, seed=100 + n_pts)
        for _ in range(1800):
            X = rk4_step(X, 0.08, beta=8.0, V=-I3, mode="softmax")
        tri = np.sort((X @ X.T)[np.triu_indices(n_pts, k=1)])
        err = float(np.max(np.abs(tri - np.array(expected_platonic[n_pts][1]))))
        results[f"platonic_beta8_{n_pts}"] = err
        print(f"  beta = 8, N = {n_pts:2d}: max dot-product err = {err:.3e} (not the solid)")

    # ------------------------------------------------------------------
    # EXPERIMENT 4: Sinkhorn Doubly-Stochastic vs Standard Softmax, many starts
    # ------------------------------------------------------------------
    print("\n[4] Effective rank, Sinkhorn / softmax - 1, from 30 starts (beta = 6.0, N = 48)")

    def skewed(seed):
        rng = np.random.default_rng(seed)
        dense = normalize_rows(np.array([1.0, 0.0, 0.0]) + 0.35 * rng.normal(size=(26, 3)))
        return np.vstack([dense, sample_sphere(22, d=3, seed=seed + 1000)])

    dt, times = 0.05, (2, 7, 20, 40)
    gains = {t: [] for t in times}
    worst_sum = 0.0
    for seed in range(30):
        X0s = skewed(seed)
        X_sm, X_sk = X0s.copy(), X0s.copy()
        for step in range(1, int(times[-1] / dt) + 1):
            X_sm = rk4_step(X_sm, dt, 6.0, I3, mode="softmax")
            X_sk = rk4_step(X_sk, dt, 6.0, I3, mode="sinkhorn")
            for t in times:
                if step == int(round(t / dt)):
                    gains[t].append(effective_rank(X_sk) / effective_rank(X_sm) - 1.0)
                    A = sinkhorn_attention(X_sk, 6.0)
                    worst_sum = max(worst_sum, float(np.abs(A.sum(axis=1) - 1).max()), float(np.abs(A.sum(axis=0) - 1).max()))
    for t in times:
        g = np.array(gains[t])
        results[f"sinkhorn_t{t}"] = (float(np.median(g)), int((g > 1e-3).sum()), int((g < -1e-3).sum()))
        print(f"  t = {t:2d}: median {100 * np.median(g):+5.1f}%, range {100 * g.min():+.0f}..{100 * g.max():+.0f}%, "
              f"Sinkhorn higher in {(g > 1e-3).sum()}/30, lower in {(g < -1e-3).sum()}/30")
    results["sinkhorn_sum_err"] = worst_sum
    print(f"  Largest |row or column sum - 1| at the sampled times: {worst_sum:.2e}")

    # ------------------------------------------------------------------
    # EXPERIMENT 5: Rotational Value Matrix V = cos(a) I + sin(a) Omega
    # ------------------------------------------------------------------
    print("\n[5] Rotational Value Matrix V = cos(a) I + sin(a) Omega (do the tokens keep moving?)")
    # Skew-symmetric generator around axis (0.3, 0.5, 0.81)
    ax = np.array([0.3, 0.5, 0.81240384])
    ax /= np.linalg.norm(ax)
    Omega = np.array([
        [0.0, -ax[2], ax[1]],
        [ax[2], 0.0, -ax[0]],
        [-ax[1], ax[0], 0.0],
    ])
    for alpha_deg in [0.0, 60.0, 88.0]:
        a = np.deg2rad(alpha_deg)
        V = np.cos(a) * I3 + np.sin(a) * Omega
        X = sample_sphere(36, d=3, seed=51)
        for _ in range(500):
            X = rk4_step(X, 0.05, beta=5.0, V=V, mode="softmax")
        A = softmax_attention(X, 5.0)
        vel = tangent_proj(X, (A @ X) @ V.T)
        mean_speed = float(np.mean(np.linalg.norm(vel, axis=1)))
        results[f"speed_{alpha_deg:g}"] = mean_speed
        print(
            f"  alpha = {alpha_deg:4.1f} deg: t = 25.0 -> eff_rank = {effective_rank(X):.4f}, "
            f"clusters = {count_clusters(X):2d}, mean |dx/dt| = {mean_speed:.5f}"
        )
    return results


# ======================================================================
# Checks that can fail
# ======================================================================
PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : () => ({ addColorStop() {} }), set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, dataset: {}, textContent: '', value: '', width: 600, height: 400,
  classList: { toggle() {} }, getContext: () => ctx, getBoundingClientRect: () => ({ width: 600, height: 400 }),
  addEventListener() {}, setPointerCapture() {} });
const box = { window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0,
  document: { getElementById: el, querySelectorAll: () => [], documentElement: el('_root') } };
const end = src.lastIndexOf('})();');
const names = ['mode', 'beta', 'platonicN', 'seedCounter', 'tokens', 'softTokens', 'energyDrops', 'initTokens', 'stepODE',
  'computeAttention', 'countClusters', 'effectiveRank', 'solidError'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x, out = {};
const start = (mode, beta, seed, N) => { x.mode = mode; x.beta = beta; x.seedCounter = seed; if (N) x.platonicN = N; x.initTokens(); };
const run = n => { for (let i = 0; i < n; i++) x.stepODE(0.055); };
start('attractive', 8, 7); run(Math.round(600 / 0.055)); out.defaultK600 = x.countClusters(); out.drops = x.energyDrops;
run(Math.round(9400 / 0.055)); out.defaultK10000 = x.countClusters();
out.solids = {};
for (const beta of [3, 8]) for (const N of [4, 6, 12]) {
  let ok = 0; for (let s = 7; s < 27; s++) { start('repulsive', beta, s, N); run(4000); if (x.solidError() < 0.01) ok++; }
  out.solids[beta + '_' + N] = ok;
}
start('sinkhorn', 6.5, 7); run(100);
out.points = x.tokens.map(t => [t.x, t.y, t.z]);
out.table = x.computeAttention(x.tokens).map(r => Array.from(r));
out.rank = x.effectiveRank(); out.softRank = x.effectiveRank(x.softTokens);
console.log(JSON.stringify(out));
"""


def check(r):
    assert r["drops_beta1"] == 0 and r["drops_beta8"] == 0
    assert r["K_beta1"][-1] == 1 and r["K_beta8"][-1] > 1                  # large beta: still clumped
    assert all(r[f"platonic_{n}"] < 1e-6 for n in (4, 6, 12))
    assert all(r[f"platonic_beta8_{n}"] > 0.1 for n in (4, 6))
    assert r["sinkhorn_sum_err"] < 1e-6
    assert r["sinkhorn_t2"][1] >= 25                                       # early: Sinkhorn higher
    assert r["sinkhorn_t40"][0] < 0.08 and r["sinkhorn_t40"][2] >= 5       # later: no reliable gain
    assert r["speed_0"] < 1e-3 and r["speed_60"] > 0.3

    page_path = Path(__file__).resolve().parent.parent / "labs" / "token_sphere_viz.html"
    page = page_path.read_text()
    for gone in ("exact 1.000", "Zero free-energy violations", "1/√d_k", "immortal"):
        assert gone not in page, gone
    node = shutil.which("node")
    if not node:
        print("node not found: page code not run")
        return
    got = json.loads(subprocess.run([node, "-e", PAGE_DRIVER, str(page_path)], capture_output=True, text=True, check=True).stdout)
    assert got["defaultK600"] == 3 and got["defaultK10000"] == 2 and got["drops"] == 0, got["defaultK10000"]
    assert all(got["solids"][f"3_{n}"] == 20 for n in (4, 6, 12)), got["solids"]
    assert got["solids"]["8_4"] == 0 and got["solids"]["8_6"] == 0, got["solids"]
    X = np.array(got["points"])
    assert np.abs(np.array(got["table"]) - sinkhorn_attention(X, 6.5)).max() < 1e-9   # page table = script table
    assert abs(got["rank"] - effective_rank(X)) < 1e-8 and got["rank"] != got["softRank"]
    print({k: got[k] for k in ("defaultK600", "defaultK10000", "drops", "solids")})


if __name__ == "__main__":
    check(main())
    print("Lab #51 checks passed")

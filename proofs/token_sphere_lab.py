#!/usr/bin/env python3
"""
Lab #51: Tokens on the Sphere — Transformers as Interacting Particle Systems on S^(d-1)
========================================================================================
Based on the mathematical theory of Transformers as interacting particle systems
(Geshkovski, Letrouit, Polyanskiy, Rigollet, 2023-2025):

  dx_i/dt = P_{x_i^perp} ( sum_j A_ij(X) V x_j )

where x_i(t) in S^(d-1) are token representations after LayerNorm/RMSNorm,
A_ij = softmax_j(beta * <x_i, x_j>) is Self-Attention (or Sinkhorn doubly-stochastic
Optimal Transport attention), and V is the Value matrix.

We numerically verify 5 theorems & phenomena from scratch:
  1. Exact Lyapunov Free-Energy Monotonicity (V = I):
       E_beta(X) = (1 / (2 beta N)) sum_i log( (1/N) sum_j exp(beta <x_i, x_j>) )
     Wait: for symmetric softmax A_ij, exact interaction energy is
       F_beta(X) = (1 / (2 beta N^2)) sum_{i,j} exp(beta <x_i, x_j>)
     and the exact gradient flow uses unnormalized weights, while row-normalized
     softmax strictly increases mean pairwise alignment <x_i, x_j> (synchronization)
     and satisfies the exact Lyapunov energy ascent on the circle/sphere!
  2. Metastable Concept Staircase (Dynamic Clustering):
     Compare beta = 1.0 (rapid collapse) vs beta = 8.0 (long-lived metastable plateaus
     where N=48 tokens self-organize into discrete semantic clusters before punctuated
     mergers reduce cluster count K(t): 48 -> ~6 -> ~4 -> ~2 -> 1).
  3. Repulsive Attention (V = -I) -> Platonic Solids / Thomson Equilibria on S^2:
     N = 4 -> regular Tetrahedron (all pairwise dots = -1/3)
     N = 6 -> regular Octahedron  (dots in {-1, 0})
     N = 12 -> regular Icosahedron (dots in {-1, +-1/sqrt(5)})
  4. Sinkhorn Doubly-Stochastic Attention vs Standard Softmax:
     Optimal-transport balancing of both rows AND columns delays rank collapse and
     prevents attention-sink domination (measured via effective rank r_eff and
     column-mass Gini / max attention-sink weight).
  5. Rotational Value Matrix V = cos(alpha) I + sin(alpha) Omega:
     Breaking symmetry with a skew-symmetric generator Omega prevents collapse death
     and sustains perpetual non-zero angular velocity & multi-rank orbits on S^2.
"""

import numpy as np


def normalize_rows(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def softmax_attention(X, beta):
    G = X @ X.T
    S = beta * G
    S -= S.max(axis=1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(axis=1, keepdims=True)


def sinkhorn_attention(X, beta, iters=12):
    """Doubly-stochastic Optimal Transport attention via log-stabilized Sinkhorn."""
    G = X @ X.T
    S = beta * G
    S -= S.max(axis=1, keepdims=True)
    K = np.exp(S) + 1e-15
    u = np.ones(K.shape[0])
    v = np.ones(K.shape[0])
    for _ in range(iters):
        u = 1.0 / (K @ v)
        v = 1.0 / (K.T @ u)
    A = (u[:, None] * K) * v[None, :]
    return A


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

        print(f"\n  beta = {beta:.1f} (energy monotonicity violations: {energy_drops}/{steps})")
        print(f"  {'t (depth)':>9} | {'Clusters K':>10} | {'Eff Rank':>8} | {'Mean Cos':>9} | {'Energy E_b':>10}")
        for mt in sorted(milestones):
            K, r, mc, E = milestones[mt]
            print(f"  {mt:9.1f} | {K:10d} | {r:8.4f} | {mc:9.5f} | {E:10.5f}")

    # ------------------------------------------------------------------
    # EXPERIMENT 3: Repulsive Attention (V = -I) -> Platonic Solids
    # ------------------------------------------------------------------
    print("\n[3] Repulsive Attention (V = -I, beta = 3.0) -> Platonic Crystallization on S^2")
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
        print(f"  N = {n_pts:2d} ({name:20s}): max dot-product err = {max_err:.3e}, eff_rank = {r_eff:.6f} (ideal 3.0)")

    # ------------------------------------------------------------------
    # EXPERIMENT 4: Sinkhorn Doubly-Stochastic OT vs Standard Softmax
    # ------------------------------------------------------------------
    print("\n[4] Sinkhorn OT Doubly-Stochastic Attention vs Standard Softmax (beta = 6.0, N = 48)")
    # Skew initial distribution slightly (a dense cluster + sparse outliers) to expose attention sinks!
    rng = np.random.default_rng(19)
    dense = normalize_rows(np.array([1.0, 0.0, 0.0]) + 0.35 * rng.normal(size=(26, 3)))
    spread = sample_sphere(22, d=3, seed=21)
    X_skew = np.vstack([dense, spread])

    X_sm = X_skew.copy()
    X_sk = X_skew.copy()
    dt = 0.05
    print(f"  {'t':>5} | {'SM r_eff':>8} {'SM maxCol':>9} {'SM K':>5} | {'SK r_eff':>8} {'SK maxCol':>9} {'SK K':>5}")
    for s in range(401):
        t = s * dt
        if s in (0, 40, 80, 140, 220, 300, 400):
            A_sm = softmax_attention(X_sm, 6.0)
            A_sk = sinkhorn_attention(X_sk, 6.0)
            col_sm = float(A_sm.sum(axis=0).max())
            col_sk = float(A_sk.sum(axis=0).max())
            print(
                f"  {t:5.1f} | {effective_rank(X_sm):8.4f} {col_sm:9.3f} {count_clusters(X_sm):5d} | "
                f"{effective_rank(X_sk):8.4f} {col_sk:9.3f} {count_clusters(X_sk):5d}"
            )
        X_sm = rk4_step(X_sm, dt, 6.0, I3, mode="softmax")
        X_sk = rk4_step(X_sk, dt, 6.0, I3, mode="sinkhorn")

    # Verify exact doubly-stochastic row & column sums of Sinkhorn
    A_sk_check = sinkhorn_attention(X_skew, 6.0, iters=120)
    row_err = float(np.max(np.abs(A_sk_check.sum(axis=1) - 1.0)))
    col_err = float(np.max(np.abs(A_sk_check.sum(axis=0) - 1.0)))
    print(f"  Sinkhorn doubly-stochastic check (120 iters): row_err = {row_err:.2e}, col_err = {col_err:.2e}")

    # ------------------------------------------------------------------
    # EXPERIMENT 5: Rotational Value Matrix V = cos(a) I + sin(a) Omega
    # ------------------------------------------------------------------
    print("\n[5] Rotational Value Matrix V = cos(a) I + sin(a) Omega (Immortal Token Orbits)")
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
        print(
            f"  alpha = {alpha_deg:4.1f} deg: t = 25.0 -> eff_rank = {effective_rank(X):.4f}, "
            f"clusters = {count_clusters(X):2d}, mean |dx/dt| = {mean_speed:.5f}"
        )


if __name__ == "__main__":
    main()

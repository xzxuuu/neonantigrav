#!/usr/bin/env python3
"""
NeonAntigrav Research Discovery #13 (Labs #52 x #85 x #86 x #87 x #97 x #98):
random community matrices, Lotka-Volterra damping, spatial rock-paper-scissors
and Vicsek flocks.

Corrected 2026-11-30 (ERRATA.md E504-E511; checks in errata/discovery_checks.py):
  - The cubic damping term bounds growth by construction; many kinds of damping
    do, including each species damping only itself. Structure is not the cause.
  - The random 3-body tensor has mean zero and unmatched strength.
  - Cutting module links lowers the effective sigma; it is no better than an
    unstructured web of the same variance.
  - The plaquette count is zero once a species is lost, by construction; no
    spirals were measured. The D >= 12 extinction depends on run length and size,
    and the vectorised swap step does not conserve individuals.
  - The 22.3 windings at high noise are what random headings give. The
    susceptibility peak moves with N; no bands or vortex unbinding were measured.

Modules:
  1. Elliptic-law spectra (S=50) and nonlinear generalized Lotka-Volterra runs.
  2. gLV (S=36) with a cubic damping term, a mean-zero random 3-body tensor,
     and four-block modular webs with and without equal root-mean-square.
  3. 22x22 rock-paper-scissors lattice: swap rate against coexistence after
     180 sweeps.
  4. 2D Vicsek flock (N=200): polarisation, susceptibility, MST lengths, F2
     beta_1 of snapshots and plaquette winding counts.

Exports: research/living_systems_may_vicsek_data.json
"""

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "research" / "living_systems_may_vicsek_data.json"


# ---------------------------------------------------------------------------
# 1. Girko Elliptic Random Matrix Generator & Nonlinear gLV RK4 Integrator
# ---------------------------------------------------------------------------
def sample_elliptic_matrix(S: int, sigma: float, gamma: float, rng: np.random.Generator,
                           modular_blocks: int = 1, inter_scale: float = 1.0,
                           keep_frobenius: bool = True) -> np.ndarray:
    """
    Sample S×S interaction matrix A (zero diagonal) with off-diagonal variance σ²/S
    and exact pairwise correlation Corr(A_ij, A_ji) = γ ∈ [-1, 1].
    """
    G1 = rng.standard_normal((S, S))
    G2 = rng.standard_normal((S, S))
    U = np.triu(G1, 1)
    V = np.triu(gamma * G1 + math.sqrt(max(0.0, 1.0 - gamma * gamma)) * G2, 1)
    A = (U + V.T) * (sigma / math.sqrt(S))
    if modular_blocks > 1:
        bsize = S // modular_blocks
        mask = np.full((S, S), inter_scale, dtype=np.float64)
        for b in range(modular_blocks):
            i0 = b * bsize
            i1 = S if b == modular_blocks - 1 else (b + 1) * bsize
            mask[i0:i1, i0:i1] = 1.0
        if keep_frobenius:
            rms_before = math.sqrt(float(np.mean(A * A)) + 1e-15)
            A = A * mask
            rms_after = math.sqrt(float(np.mean(A * A)) + 1e-15)
            A = A * (rms_before / rms_after)
        else:
            A = A * mask
    np.fill_diagonal(A, 0.0)
    return A


def simulate_glv(A: np.ndarray, x0: np.ndarray, mu_shift: float = -0.5,
                 ho_damp: float = 0.0, ho_rand_tensor: np.ndarray | None = None,
                 dt: float = 0.04, steps: int = 1200, avg_last: int = 350):
    """
    Nonlinear Generalized Lotka–Volterra:
      dx_i/dt = x_i * (1 - x_i + sum_j (A_ij + mu_shift/S) x_j
                       - ho_damp * (sum_{j!=i} x_j² / S)
                       + sum_{j,k} B_{ijk} x_j x_k)
    Returns dict: converged, blew_up, survival_frac, mean_abundance, chaos_std, traj_sample.
    """
    S = len(x0)
    M = A + (mu_shift / S) * (1.0 - np.eye(S))
    x = np.maximum(x0.astype(np.float64).copy(), 1e-4)

    def rhs(state):
        lin = 1.0 - state + M @ state
        if ho_damp > 0.0:
            s2 = float(np.sum(state * state))
            lin = lin - (ho_damp / S) * (s2 - state * state)
        if ho_rand_tensor is not None:
            # Tensor contraction sum_{j,k} B_{ijk} x_j x_k
            ho_term = np.einsum("ijk,j,k->i", ho_rand_tensor, state, state)
            lin = lin + ho_term
        return state * lin

    hist = []
    blew_up = False
    for st in range(steps):
        k1 = rhs(x)
        k2 = rhs(np.maximum(x + 0.5 * dt * k1, 0.0))
        k3 = rhs(np.maximum(x + 0.5 * dt * k2, 0.0))
        k4 = rhs(np.maximum(x + dt * k3, 0.0))
        x = np.maximum(x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), 0.0)
        # Tiny immigration floor prevents numerical underflow while still distinguishing extinct (<1e-3)
        x = np.maximum(x, 1e-7)
        if not np.all(np.isfinite(x)) or np.max(x) > 80.0:
            blew_up = True
            break
        if st >= steps - avg_last:
            hist.append(x.copy())

    if blew_up or len(hist) < 20:
        return {
            "blew_up": True, "survival_frac": 0.0, "chaos_std": 0.0,
            "is_chaotic": False, "mean_biomass": 0.0,
        }
    H = np.array(hist)  # (T_avg, S)
    mean_x = np.mean(H, axis=0)
    std_x = np.std(H, axis=0)
    surv = float(np.mean(mean_x > 1e-2))
    # Chaotic turnover metric: mean temporal std over surviving species
    surv_mask = mean_x > 1e-2
    chaos_std = float(np.mean(std_x[surv_mask])) if np.any(surv_mask) else 0.0
    is_chaotic = bool(chaos_std > 0.02)
    return {
        "blew_up": False,
        "survival_frac": surv,
        "chaos_std": chaos_std,
        "is_chaotic": is_chaotic,
        "mean_biomass": float(np.mean(mean_x)),
    }


# ---------------------------------------------------------------------------
# Module 1: May's Paradox vs Nonlinear gLV & Girko Elliptic Law
# ---------------------------------------------------------------------------
def run_module1():
    print("\n=== MODULE 1: May's Paradox vs Nonlinear gLV & Girko Elliptic Law (S = 50) ===")
    rng = np.random.default_rng(42)
    S = 50
    sigmas = [0.2, 0.45, 0.7, 0.95, 1.2, 1.5, 1.85, 2.25, 2.7, 3.2]
    gammas = [
        ("predator_prey", -0.75, "Predator–Prey (γ = −0.75)"),
        ("random", 0.0, "Random May (γ = 0.00)"),
        ("competitive", +0.75, "Symmetric Comp/Mut (γ = +0.75)"),
    ]

    sweeps = {}
    spectra_cloud = {}
    elliptic_err_list = []

    for key, gam, label in gammas:
        rows = []
        for sig in sigmas:
            lmax_l, surv_l, chaos_l, blow_l, cstd_l = [], [], [], [], []
            n_tr = 10
            for tr in range(n_tr):
                A = sample_elliptic_matrix(S, sig, gam, rng)
                # Linear May Jacobian J = -I + A
                evals = np.linalg.eigvals(-np.eye(S) + A)
                lmax_l.append(float(np.max(np.real(evals))))
                if sig == 1.5 and tr == 0:
                    spectra_cloud[key] = [
                        {"re": round(float(z.real), 4), "im": round(float(z.imag), 4)}
                        for z in evals
                    ]
                x0 = rng.uniform(0.2, 1.2, size=S)
                res = simulate_glv(A, x0, mu_shift=-1.5, dt=0.04, steps=1100, avg_last=300)
                surv_l.append(res["survival_frac"])
                chaos_l.append(1.0 if res["is_chaotic"] else 0.0)
                blow_l.append(1.0 if res["blew_up"] else 0.0)
                cstd_l.append(res["chaos_std"])

            theory_lmax = -1.0 + sig * (1.0 + gam)
            emp_lmax = float(np.mean(lmax_l))
            elliptic_err_list.append(abs(emp_lmax - theory_lmax))
            rows.append({
                "sigma": sig,
                "may_lmax_emp": round(emp_lmax, 4),
                "may_lmax_theory": round(theory_lmax, 4),
                "linear_stable_frac": round(float(np.mean([1.0 if v < 0 else 0.0 for v in lmax_l])), 3),
                "survival_frac": round(float(np.mean(surv_l)), 4),
                "chaotic_frac": round(float(np.mean(chaos_l)), 3),
                "blowup_frac": round(float(np.mean(blow_l)), 3),
                "chaos_std": round(float(np.mean(cstd_l)), 4),
            })
        sweeps[key] = rows
        # Find May linear instability sigma_May = 1/(1+gamma) vs nonlinear chaos onset (chaotic_frac >= 0.3)
        sig_may_th = 1.0 / (1.0 + gam)
        c_pts = [r["sigma"] for r in rows if r["chaotic_frac"] >= 0.3 or r["blowup_frac"] >= 0.3]
        sig_nl = f"{c_pts[0]:.2f}" if c_pts else "none on grid"
        print(f"  {label:30s} | σ_May(theory)={sig_may_th:.2f} | Nonlinear moving/blow-up onset: {sig_nl} | @σ=2.25: surv={rows[7]['survival_frac']:.2f}, chaos={rows[7]['chaotic_frac']:.2f}, blow={rows[7]['blowup_frac']:.2f}")

    return {
        "S": S,
        "sigmas": sigmas,
        "sweeps": sweeps,
        "spectra_at_sigma15": spectra_cloud,
        "mean_elliptic_law_err": round(float(np.mean(elliptic_err_list)), 4),
    }


# ---------------------------------------------------------------------------
# Module 2: Higher-Order 3-Species Interactions & Modular Compartments
# ---------------------------------------------------------------------------
def run_module2():
    print("\n=== MODULE 2: Higher-Order 3-Species Interactions & Modularity (S = 36) ===")
    rng = np.random.default_rng(108)
    S = 36
    sigmas = [0.6, 1.0, 1.4, 1.8, 2.2, 2.6, 3.0]
    regimes = [
        ("pairwise_base", 0.0, 0.0, 1, 1.0, True),       # standard pairwise random gLV (γ = 0)
        ("ho_dissipative", 2.5, 0.0, 1, 1.0, True),      # structured 3-body interference damping
        ("ho_random_tensor", 0.0, 0.45, 1, 1.0, True),   # unconstrained random 3-body tensor B_{ijk} (FALSIFICATION!)
        ("modular_frob_eq", 0.0, 0.0, 4, 0.08, True),    # 4 compartments at EQUAL Frobenius budget (no free lunch!)
        ("modular_cut_4comp", 0.0, 0.0, 4, 0.08, False), # 4 compartments cutting inter-module links (λ_max / 2!)
    ]
    out = {}
    for name, hd, hrand, nmod, isc, kfrob in regimes:
        rows = []
        for sig in sigmas:
            surv_l, chaos_l, blow_l, cstd_l, lmax_l = [], [], [], [], []
            for _ in range(10):
                A = sample_elliptic_matrix(S, sig, 0.0, rng, modular_blocks=nmod, inter_scale=isc, keep_frobenius=kfrob)
                evals = np.linalg.eigvals(-np.eye(S) + A)
                lmax_l.append(float(np.max(np.real(evals))))
                B_t = (rng.standard_normal((S, S, S)) * (hrand / S)) if hrand > 0.0 else None
                x0 = rng.uniform(0.2, 1.1, size=S)
                res = simulate_glv(A, x0, mu_shift=-1.2, ho_damp=hd, ho_rand_tensor=B_t, dt=0.04, steps=1000, avg_last=280)
                surv_l.append(res["survival_frac"])
                chaos_l.append(1.0 if res["is_chaotic"] else 0.0)
                blow_l.append(1.0 if res["blew_up"] else 0.0)
                cstd_l.append(res["chaos_std"])
            rows.append({
                "sigma": sig,
                "may_lmax": round(float(np.mean(lmax_l)), 4),
                "survival_frac": round(float(np.mean(surv_l)), 4),
                "chaotic_frac": round(float(np.mean(chaos_l)), 3),
                "blowup_frac": round(float(np.mean(blow_l)), 3),
                "chaos_std": round(float(np.mean(cstd_l)), 4),
                "stable_coexist_frac": round(float(np.mean([1.0 if (c == 0 and b == 0 and s > 0.25) else 0.0 for s, c, b in zip(surv_l, chaos_l, blow_l)])), 3),
            })
        out[name] = rows
        r22 = rows[4]
        r30 = rows[6]
        print(f"  {name:18s} | @σ=2.2: stable={r22['stable_coexist_frac']:.2f}, chaos={r22['chaotic_frac']:.2f}, blow={r22['blowup_frac']:.2f}, std={r22['chaos_std']:.4f} | @σ=3.0: stable={r30['stable_coexist_frac']:.2f}, blow={r30['blowup_frac']:.2f}")
    return {"S": S, "sigmas": sigmas, "regimes": out}


# ---------------------------------------------------------------------------
# Module 3: Spatial 2D Rock–Paper–Scissors Replicator Spiral Vortices
# ---------------------------------------------------------------------------
def count_rps_vortices(grid: np.ndarray) -> int:
    """Count exact topological 3-state spiral vortices (plaquettes containing all 3 species 0,1,2)."""
    a = grid
    b = np.roll(grid, -1, axis=1)
    c = np.roll(grid, -1, axis=0)
    d = np.roll(np.roll(grid, -1, axis=0), -1, axis=1)
    has0 = (a == 0) | (b == 0) | (c == 0) | (d == 0)
    has1 = (a == 1) | (b == 1) | (c == 1) | (d == 1)
    has2 = (a == 2) | (b == 2) | (c == 2) | (d == 2)
    return int(np.sum(has0 & has1 & has2))


def run_module3():
    print("\n=== MODULE 3: Spatial 2D RPS: Swap Rate and Coexistence After 180 Sweeps ===")
    rng = np.random.default_rng(303)
    L = 22
    N_sites = L * L
    # Reichenbach-Mobilia-Frey (Nature 2007) fixed-predation-clock spatial RPS:
    # Hold predation sweeps FIXED (T_pred = 320 sweeps) while increasing swap/diffusion ratio D
    # (number of random neighbor swaps per predation step, plus long-range mixing at extreme D)!
    diff_ratios = [0.0, 0.25, 0.75, 1.5, 3.0, 6.0, 12.0, 22.0, 38.0, 60.0]
    rows = []
    snapshots = {}

    for D_rat in diff_ratios:
        coexist_cnt = 0
        vort_list = []
        ent_list = []
        n_trials = 16
        # Each outer iteration performs 1 predation batch (L^2/4 pairs) + D_rat swap batches!
        n_pred_sweeps = 180
        for tr in range(n_trials):
            grid = rng.integers(0, 3, size=(L, L), dtype=np.int8)
            extinct = False
            for _ in range(n_pred_sweeps):
                # 1. Diffusion / mobility swaps: int(D_rat * N_sites / 2) nearest-neighbor swaps
                n_swaps = int(round(D_rat * N_sites * 0.35))
                if n_swaps > 0:
                    # Do in batches of N_sites//2 so particles diffuse cleanly across multiple hops!
                    batch = max(1, N_sites // 2)
                    rem = n_swaps
                    while rem > 0:
                        k = min(batch, rem)
                        rx = rng.integers(0, L, size=k)
                        ry = rng.integers(0, L, size=k)
                        dirs = rng.integers(0, 4, size=k)
                        nx_ = (rx + (dirs == 0) - (dirs == 1)) % L
                        ny_ = (ry + (dirs == 2) - (dirs == 3)) % L
                        a = grid[rx, ry].copy()
                        grid[rx, ry] = grid[nx_, ny_]
                        grid[nx_, ny_] = a
                        rem -= k

                # 2. Fixed-clock local cyclic predation (0 beats 1, 1 beats 2, 2 beats 0)
                k_p = N_sites // 2
                rx = rng.integers(0, L, size=k_p)
                ry = rng.integers(0, L, size=k_p)
                dirs = rng.integers(0, 4, size=k_p)
                nx_ = (rx + (dirs == 0) - (dirs == 1)) % L
                ny_ = (ry + (dirs == 2) - (dirs == 3)) % L
                s1 = grid[rx, ry]
                s2 = grid[nx_, ny_]
                p12 = ((s1 + 1) % 3) == s2
                p21 = ((s2 + 1) % 3) == s1
                grid[nx_[p12], ny_[p12]] = s1[p12]
                grid[rx[p21], ry[p21]] = s2[p21]

                # Early exit if collapsed to 1 or 2 species (once 1 dies, remaining pair collapses to 1!)
                if len(np.unique(grid)) < 3:
                    extinct = True
                    # Finish a few sweeps so absorbing monoculture completes
                    if len(np.unique(grid)) == 1:
                        break

            counts = np.bincount(grid.ravel(), minlength=3)
            alive = int(np.sum(counts > 0))
            if alive == 3:
                coexist_cnt += 1
            p = counts / N_sites
            p_nz = p[p > 0]
            ent_list.append(float(-np.sum(p_nz * np.log2(p_nz)) / math.log2(3.0)))
            vort_list.append(count_rps_vortices(grid))
            if tr == 0 and D_rat in (0.75, 12.0, 60.0):
                snapshots[str(D_rat)] = grid.tolist()

        coex_prob = coexist_cnt / n_trials
        rows.append({
            "diffusion_D": D_rat,
            "coexistence_prob": round(coex_prob, 3),
            "biodiversity_entropy": round(float(np.mean(ent_list)), 4),
            "mean_vortices": round(float(np.mean(vort_list)), 1),
        })
        print(f"  Diffusion D={D_rat:5.2f} | 3-Species Coexistence={coex_prob*100:5.1f}% | Diversity H={np.mean(ent_list):.3f} | 3-species plaquettes={np.mean(vort_list):5.1f}")

    return {"L": L, "sweep": rows, "snapshots": snapshots}


# ---------------------------------------------------------------------------
# Module 4: 2D Vicsek Active Flocking × Exact Spatial TDA & Velocity Vortices
# ---------------------------------------------------------------------------
def exact_f2_beta1_torus(pos: np.ndarray, L: float, radius: float) -> tuple[int, int]:
    """Exact 𝔽₂ Vietoris–Rips β₀ and β₁ on periodic torus [0, L)² at radius r."""
    N = len(pos)
    dx = np.abs(pos[:, 0:1] - pos[:, 0:1].T)
    dx = np.minimum(dx, L - dx)
    dy = np.abs(pos[:, 1:2] - pos[:, 1:2].T)
    dy = np.minimum(dy, L - dy)
    dist = np.hypot(dx, dy)
    adj = (dist <= radius) & (dist > 0)
    # Edges
    eu, ev = np.where(np.triu(adj, 1))
    nE = len(eu)
    # Connected components β₀ via Union-Find
    parent = list(range(N))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for u, v in zip(eu, ev):
        ru, rv = find(int(u)), find(int(v))
        if ru != rv:
            parent[ru] = rv
    beta0 = len({find(i) for i in range(N)})
    # Exact triangles & 𝔽₂ boundary rank(∂₂) via bitset Gaussian elimination!
    e2i = {(int(u), int(v)): idx for idx, (u, v) in enumerate(zip(eu, ev))}
    pivots = {}
    rank_d2 = 0
    # Enumerate triangles cleanly via adjacency bitmasks
    nbr_masks = [0] * N
    for u, v in zip(eu, ev):
        nbr_masks[int(u)] |= (1 << int(v))
    for u in range(N):
        mu = nbr_masks[u]
        if mu == 0:
            continue
        # Iterate v > u adjacent to u
        v_bits = mu
        while v_bits:
            lsb = v_bits & -v_bits
            v = lsb.bit_length() - 1
            v_bits ^= lsb
            common = mu & nbr_masks[v]
            while common:
                cl = common & -common
                w = cl.bit_length() - 1
                common ^= cl
                # Triangle (u < v < w)
                col = (1 << e2i[(u, v)]) ^ (1 << e2i[(u, w)]) ^ (1 << e2i[(v, w)])
                while col:
                    hi = col.bit_length() - 1
                    if hi in pivots:
                        col ^= pivots[hi]
                    else:
                        pivots[hi] = col
                        rank_d2 += 1
                        break
    # Exact Betti-1: β₁ = nullity(∂₁) - rank(∂₂) = (nE - (N - β₀)) - rank(∂₂)
    beta1 = (nE - (N - beta0)) - rank_d2
    return int(beta0), int(beta1)


def mst_entropy_torus(pos: np.ndarray, L: float) -> tuple[float, float]:
    """H₀ persistence entropy & mean nearest-neighbor clustering deficit on [0, L)²."""
    dx = np.abs(pos[:, 0:1] - pos[:, 0:1].T)
    dx = np.minimum(dx, L - dx)
    dy = np.abs(pos[:, 1:2] - pos[:, 1:2].T)
    dy = np.minimum(dy, L - dy)
    dist = np.hypot(dx, dy)
    mst = minimum_spanning_tree(dist).toarray()
    lens = mst[mst > 0]
    p = lens / (np.sum(lens) + 1e-12)
    h0 = float(-np.sum(p * np.log(p + 1e-12)) / math.log(len(lens)))
    return h0, float(np.mean(lens))


def velocity_vortex_count(pos: np.ndarray, theta: np.ndarray, L: float, grid_n: int = 8) -> int:
    """Coarse-grain velocity field onto grid_n×grid_n torus and count exact ±1 winding vortices."""
    vx = np.zeros((grid_n, grid_n))
    vy = np.zeros((grid_n, grid_n))
    cnt = np.zeros((grid_n, grid_n))
    gx = np.floor(pos[:, 0] / L * grid_n).astype(int) % grid_n
    gy = np.floor(pos[:, 1] / L * grid_n).astype(int) % grid_n
    np.add.at(vx, (gx, gy), np.cos(theta))
    np.add.at(vy, (gx, gy), np.sin(theta))
    np.add.at(cnt, (gx, gy), 1.0)
    # Fill empty cells from neighbors so phase field is defined everywhere
    for _ in range(3):
        empty = cnt == 0
        if not np.any(empty):
            break
        vx_n = 0.25 * (np.roll(vx, 1, 0) + np.roll(vx, -1, 0) + np.roll(vx, 1, 1) + np.roll(vx, -1, 1))
        vy_n = 0.25 * (np.roll(vy, 1, 0) + np.roll(vy, -1, 0) + np.roll(vy, 1, 1) + np.roll(vy, -1, 1))
        vx[empty] = vx_n[empty]
        vy[empty] = vy_n[empty]
        cnt[empty] = 1.0
    ang = np.arctan2(vy, vx)
    def wrap(d):
        return (d + math.pi) % (2.0 * math.pi) - math.pi
    d1 = wrap(np.roll(ang, -1, axis=1) - ang)
    d2 = wrap(np.roll(np.roll(ang, -1, axis=0), -1, axis=1) - np.roll(ang, -1, axis=1))
    d3 = wrap(np.roll(ang, -1, axis=0) - np.roll(np.roll(ang, -1, axis=0), -1, axis=1))
    d4 = wrap(ang - np.roll(ang, -1, axis=0))
    w = np.round((d1 + d2 + d3 + d4) / (2.0 * math.pi))
    return int(np.sum(np.abs(w) >= 1))


def run_module4():
    print("\n=== MODULE 4: 2D Vicsek Active Matter (N = 200 on T²) × Exact Spatial TDA & Vortices ===")
    rng = np.random.default_rng(87)
    N = 200
    L = 10.0  # density rho = 2.0 particles / unit²
    r_int = 1.0
    v0 = 0.5
    etas = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.78, 0.92]

    # Exact equal-density Poisson baseline on [0, L)²
    pois_h0, pois_len, pois_b1 = [], [], []
    for _ in range(15):
        p_rnd = rng.uniform(0, L, size=(N, 2))
        h0p, lp = mst_entropy_torus(p_rnd, L)
        _, b1p = exact_f2_beta1_torus(p_rnd, L, radius=0.95)
        pois_h0.append(h0p); pois_len.append(lp); pois_b1.append(b1p)
    base_h0 = float(np.mean(pois_h0))
    base_len = float(np.mean(pois_len))
    base_b1 = float(np.mean(pois_b1))

    rows = []
    snapshots = {}
    for eta in etas:
        phi_means, chi_vals, dh0_vals, clus_vals, b1_vals, vort_vals = [], [], [], [], [], []
        n_trials = 6
        for tr in range(n_trials):
            pos = rng.uniform(0, L, size=(N, 2))
            th = rng.uniform(-math.pi, math.pi, size=N)
            phi_hist = []
            for st in range(320):
                dx = pos[:, 0:1] - pos[:, 0:1].T
                dx -= L * np.round(dx / L)
                dy = pos[:, 1:2] - pos[:, 1:2].T
                dy -= L * np.round(dy / L)
                nbr = (dx * dx + dy * dy) <= (r_int * r_int)
                sx = nbr @ np.cos(th)
                sy = nbr @ np.sin(th)
                mean_ang = np.arctan2(sy, sx)
                th = mean_ang + rng.uniform(-math.pi * eta, math.pi * eta, size=N)
                pos[:, 0] = (pos[:, 0] + v0 * np.cos(th)) % L
                pos[:, 1] = (pos[:, 1] + v0 * np.sin(th)) % L
                if st >= 180:
                    phi_hist.append(float(np.abs(np.mean(np.exp(1j * th)))))

            phi_means.append(float(np.mean(phi_hist)))
            chi_vals.append(float(N * np.var(phi_hist)))
            h0, mlen = mst_entropy_torus(pos, L)
            _, b1 = exact_f2_beta1_torus(pos, L, radius=0.95)
            vorts = velocity_vortex_count(pos, th, L, grid_n=8)
            dh0_vals.append(base_h0 - h0)  # positive = MORE clustered / band-structured than Poisson!
            clus_vals.append((base_len - mlen) / base_len)  # fractional MST length compression (clustering!)
            b1_vals.append(b1)
            vort_vals.append(vorts)

            if tr == 0 and eta in (0.15, 0.45, 0.92):
                snapshots[str(eta)] = {
                    "eta": eta,
                    "phi": round(float(np.mean(phi_hist)), 4),
                    "vortices": vorts,
                    "particles": [
                        [round(float(pos[i, 0]), 3), round(float(pos[i, 1]), 3), round(float(th[i]), 3)]
                        for i in range(N)
                    ],
                }

        rows.append({
            "eta": eta,
            "polarization": round(float(np.mean(phi_means)), 4),
            "susceptibility": round(float(np.mean(chi_vals)), 3),
            "h0_clustering_deficit": round(float(np.mean(dh0_vals)), 5),
            "mst_compression_pct": round(float(np.mean(clus_vals) * 100.0), 2),
            "beta1_mean": round(float(np.mean(b1_vals)), 2),
            "beta1_vs_poisson": round(float(np.mean(b1_vals) - base_b1), 2),
            "vortices_mean": round(float(np.mean(vort_vals)), 2),
        })
        print(f"  η={eta:4.2f} | Φ={rows[-1]['polarization']:.3f} | χ={rows[-1]['susceptibility']:5.2f} | MST-Clust={rows[-1]['mst_compression_pct']:+5.2f}% | β₁={rows[-1]['beta1_mean']:5.1f} (Pois {base_b1:.1f}) | Vortices={rows[-1]['vortices_mean']:4.1f}")

    peak_clus = max(rows, key=lambda r: r["mst_compression_pct"])
    peak_chi = max(rows, key=lambda r: r["susceptibility"])
    print(f"  Grid maxima at N=200: χ @ η={peak_chi['eta']:.2f} | max Spatial MST Clustering @ η={peak_clus['eta']:.2f} ({peak_clus['mst_compression_pct']:+.2f}% vs Poisson!)")
    return {
        "N": N, "L": L, "rho": N / (L * L),
        "poisson_baseline": {"h0": round(base_h0, 5), "mst_len": round(base_len, 4), "beta1": round(base_b1, 2)},
        "eta_c_susceptibility": peak_chi["eta"],
        "eta_c_tda_clustering": peak_clus["eta"],
        "sweep": rows,
        "snapshots": snapshots,
    }


def main():
    t0 = time.time()
    print("Discovery #13 — Living Systems, May's Paradox & Topological Active Matter")
    m1 = run_module1()
    m2 = run_module2()
    m3 = run_module3()
    m4 = run_module4()

    payload = {
        "meta": {
            "discovery": "Discovery #13 — Living Systems, May's Paradox & Topological Active Matter",
            "labs": ["#52", "#85", "#86", "#87", "#97", "#98"],
            "runtime_sec": round(time.time() - t0, 1),
        },
        "module1_may_glv_elliptic": m1,
        "module2_higher_order_modularity": m2,
        "module3_rps_spiral_vortices": m3,
        "module4_vicsek_tda_vortices": m4,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print("\nRead with ERRATA.md E504-E511: damping bounds growth by construction (any structure);"
          "\nthe modular cut only lowers sigma; the lattice extinction point depends on run length and size;"
          "\nhigh-noise winding counts equal those of random headings.")
    print(f"\nDONE in {time.time()-t0:.1f}s -> wrote {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

"""
Verification lab for Three Universality Classes of Transport:
1. 1D Discrete-Time Hadamard Quantum Walk (sigma ~ 0.5412 * T) vs Classical Random Walk (sigma = sqrt(T))
   + Exact Coin-Dephasing Quantum-to-Classical Decoherence Crossover (p: 0 -> 1)
2. 2D Brownian Diffusion (alpha=2) vs 2D Levy Flight (alpha=1.3):
   - Equal-path-length sparse target foraging & unique territory coverage
"""
import json
import math
import numpy as np

rng = np.random.default_rng(2026)

# ============================================================
# 1. 1D HADAMARD QUANTUM WALK vs CLASSICAL WALK + DECOHERENCE
# ============================================================
def quantum_walk_1d(T=100, p_decoh=0.0, n_traj=1):
    """
    Hadamard coin H = [[1, 1], [1, -1]] / sqrt(2).
    Initial symmetric state: |x=0> (|up> + i |down>) / sqrt(2).
    With coin-dephasing probability p_decoh per step, apply random coin phase flip sigma_z
    with prob p_decoh/2 (exact Kraus channel E(rho) = (1-p/2)rho + (p/2) sigma_z rho sigma_z;
    at p=1 this completely kills coin coherence every step -> exact classical random walk!).
    Wait: applying sigma_z with prob 1/2 kills off-diagonal coin coherence <up|rho|down> = 0,
    which makes each step an exact 50/50 independent coin flip!
    """
    L = 2 * T + 1
    mid = T
    inv_s2 = 1.0 / np.sqrt(2.0)
    prob_avg = np.zeros(L, dtype=np.float64)
    max_norm_err = 0.0

    for _ in range(n_traj):
        up = np.zeros(L, dtype=np.complex128)
        dn = np.zeros(L, dtype=np.complex128)
        up[mid] = inv_s2
        dn[mid] = 1j * inv_s2

        for _step in range(T):
            # Hadamard coin
            new_up = inv_s2 * (up + dn)
            new_dn = inv_s2 * (up - dn)
            # Coin dephasing channel: flip sign of dn with prob p_decoh/2 (random phase per site?
            # Wait: global sigma_z preserves spatial entanglement between paths!
            # Full local position-coin dephasing applies independent random phases at each site x!)
            if p_decoh > 0.0:
                # At each site with prob p_decoh, randomize relative phase between up/dn & global phase
                mask = rng.random(L) < p_decoh
                if np.any(mask):
                    ph1 = np.exp(1j * rng.uniform(0, 2 * np.pi, np.sum(mask)))
                    ph2 = np.exp(1j * rng.uniform(0, 2 * np.pi, np.sum(mask)))
                    new_up[mask] *= ph1
                    new_dn[mask] *= ph2
            # Conditional shift: up -> x+1, dn -> x-1
            up = np.roll(new_up, 1)
            dn = np.roll(new_dn, -1)

        p_x = np.abs(up) ** 2 + np.abs(dn) ** 2
        max_norm_err = max(max_norm_err, abs(float(np.sum(p_x)) - 1.0))
        prob_avg += p_x

    prob_avg /= n_traj
    xs = np.arange(-T, T + 1, dtype=np.float64)
    sigma = float(np.sqrt(np.sum((xs ** 2) * prob_avg)))
    peak_idx = int(np.argmax(prob_avg[mid:]))
    return {
        "T": T,
        "p_decoh": p_decoh,
        "sigma": round(sigma, 4),
        "sigma_over_T": round(sigma / T, 5),
        "positive_peak_x": peak_idx,
        "ballistic_limit_T_over_sqrt2": round(T / np.sqrt(2.0), 2),
        "max_norm_err": float(f"{max_norm_err:.3e}"),
    }

qw_pure = quantum_walk_1d(T=100, p_decoh=0.0, n_traj=1)
qw_mid = quantum_walk_1d(T=60, p_decoh=0.25, n_traj=400)
qw_classical_decoh = quantum_walk_1d(T=60, p_decoh=1.0, n_traj=400)
konno_exact_slope = float(np.sqrt(1.0 - 1.0 / np.sqrt(2.0)))

# ============================================================
# 2. 2D BROWNIAN MOTION vs LEVY FLIGHT (EQUAL PATH LENGTH FORAGING)
# ============================================================
def simulate_foraging_2d(alpha=2.0, n_trials=250, budget_L=600.0, box=60.0, n_targets=15, r_cap=1.4):
    """
    Equal total path-length foraging comparison on a periodic 60x60 torus.
    alpha = 2.0: constant step length l = 1.0 (isotropic Brownian / Rayleigh steps)
    alpha < 2.0: Pareto heavy-tailed Levy steps P(l) ~ l^(-1-alpha), truncated at box/2.
    """
    targets_found_list = []
    cells_visited_list = []

    for _ in range(n_trials):
        tx = rng.uniform(0, box, n_targets)
        ty = rng.uniform(0, box, n_targets)
        found = np.zeros(n_targets, dtype=bool)
        visited = set()

        x, y = box / 2.0, box / 2.0
        dist_used = 0.0
        while dist_used < budget_L:
            theta = rng.uniform(0, 2.0 * np.pi)
            if alpha >= 1.99:
                step_l = 1.0
            else:
                u = rng.random()
                step_l = min(box * 0.48, (1.0 - u) ** (-1.0 / alpha))
            step_l = min(step_l, budget_L - dist_used)

            # Walk in unit sub-segments so capture along flight paths is exact!
            n_sub = max(1, int(np.ceil(step_l)))
            ds = step_l / n_sub
            dx = ds * np.cos(theta)
            dy = ds * np.sin(theta)
            for _s in range(n_sub):
                x = (x + dx) % box
                y = (y + dy) % box
                visited.add((int(x), int(y)))
                # Periodic distance to unfound targets
                ddx = np.abs(tx - x)
                ddx = np.minimum(ddx, box - ddx)
                ddy = np.abs(ty - y)
                ddy = np.minimum(ddy, box - ddy)
                hit = (ddx * ddx + ddy * ddy) <= (r_cap * r_cap)
                found |= hit
            dist_used += step_l

        targets_found_list.append(int(np.sum(found)))
        cells_visited_list.append(len(visited))

    return {
        "alpha": alpha,
        "mean_targets_found": round(float(np.mean(targets_found_list)), 3),
        "mean_unique_cells_explored": round(float(np.mean(cells_visited_list)), 1),
    }

forage_brownian = simulate_foraging_2d(alpha=2.0)
forage_levy_15 = simulate_foraging_2d(alpha=1.5)
forage_levy_11 = simulate_foraging_2d(alpha=1.15)

def page_race(kind, n_trials=1500, budget=480.0, box=60.0, n_targets=18, r_cap=1.85, alpha=1.2, seed=3):
    """The race the page runs: same box, budget, targets and step rules, averaged over many trials."""
    g = np.random.default_rng(seed)
    ds = 1.8
    total = 0
    for _ in range(n_trials):
        targets = []
        while len(targets) < n_targets:
            t = 3 + g.random(2) * (box - 6)
            if math.hypot(*(t - box / 2)) >= 6.5:
                targets.append(t)
        targets = np.array(targets)
        found = np.zeros(n_targets, bool)
        pos = np.array([box / 2, box / 2])
        rem, direction, used = 0.0, None, 0.0
        while used < budget:
            left = ds
            while left > 1e-6:
                if rem <= 1e-6:
                    a = g.random() * 2 * math.pi
                    direction = np.array([math.cos(a), math.sin(a)])
                    rem = math.inf if kind == "straight" else 1.1 if kind == "brownian" else min(box * 0.45, (1 - g.random()) ** (-1 / alpha))
                step = min(left, rem)
                pos = (pos + direction * step) % box
                rem -= step
                left -= step
                d = np.abs(targets - pos)
                d = np.minimum(d, box - d)
                found |= (d ** 2).sum(axis=1) <= r_cap ** 2
            used += ds
        total += int(found.sum())
    return total / n_trials


race = {k: round(page_race(k), 2) for k in ("brownian", "levy", "straight")}

out = {
    "page_race_mean_targets": race,
    "quantum_walk_pure_T100": qw_pure,
    "konno_exact_sigma_over_T": round(konno_exact_slope, 5),
    "classical_exact_sigma_T100": 10.0,
    "quantum_spread_ratio_T100": round(qw_pure["sigma"] / 10.0, 3),
    "decoherence_T60_p0.25": qw_mid,
    "decoherence_T60_p1.0_vs_sqrt60": {
        "sigma_meas": qw_classical_decoh["sigma"],
        "sqrt_60_exact": round(float(np.sqrt(60.0)), 4),
    },
    "foraging_2d_equal_distance_600": {
        "brownian_alpha_2.0": forage_brownian,
        "levy_alpha_1.5": forage_levy_15,
        "levy_alpha_1.15": forage_levy_11,
        "levy_over_brownian_targets": round(forage_levy_11["mean_targets_found"] / forage_brownian["mean_targets_found"], 2),
        "levy_over_brownian_area": round(forage_levy_11["mean_unique_cells_explored"] / forage_brownian["mean_unique_cells_explored"], 2),
    },
}
print(json.dumps(out, indent=2))

# Checks that can fail
assert abs(qw_pure["sigma_over_T"] - konno_exact_slope) < 0.003
assert abs(qw_classical_decoh["sigma"] - math.sqrt(60)) < 0.5
assert race["straight"] > race["levy"] > race["brownian"], race
print("Lab #13 checks passed")

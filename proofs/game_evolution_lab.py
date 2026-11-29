"""
Verification lab for Island 2 (Game Theory & Evolutionary Dynamics):
1. Rock-Paper-Scissors Replicator Dynamics on Simplex Delta^2:
   - Exact zero-sum conservation of H = x*y*z (closed neutral orbits around Nash (1/3,1/3,1/3))
   - Monotonic inward convergence to Nash (eps < 0) vs outward heteroclinic collapse (eps > 0)
2. Nowak & May (1992) 2D Spatial Prisoner's Dilemma:
   - Spatial clustering rescues cooperation (~32% at b=1.85 vs 0% in well-mixed populations)
   - Sharp extinction threshold past b = 2.0
"""
import json
import numpy as np

rng = np.random.default_rng(1992)

# ============================================================
# 1. ROCK-PAPER-SCISSORS REPLICATOR DYNAMICS
# ============================================================
def run_rps(eps=0.0, x0=(0.65, 0.25, 0.10), T=40.0, dt=0.01):
    A = np.array([
        [0.0, -(1.0 + eps), 1.0],
        [1.0, 0.0, -(1.0 + eps)],
        [-(1.0 + eps), 1.0, 0.0],
    ], dtype=np.float64)

    def deriv(x):
        f = A @ x
        avg = float(np.dot(x, f))
        return x * (f - avg)

    x = np.array(x0, dtype=np.float64)
    H0 = float(x[0] * x[1] * x[2])
    max_dH = 0.0
    max_sum_err = 0.0
    steps = int(round(T / dt))

    for _ in range(steps):
        k1 = deriv(x)
        k2 = deriv(x + 0.5 * dt * k1)
        k3 = deriv(x + 0.5 * dt * k2)
        k4 = deriv(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        H = float(x[0] * x[1] * x[2])
        max_dH = max(max_dH, abs(H - H0))
        max_sum_err = max(max_sum_err, abs(float(np.sum(x)) - 1.0))

    Hf = float(x[0] * x[1] * x[2])
    dist_nash = float(np.linalg.norm(x - np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])))
    return {
        "eps": eps,
        "H0_xyz": round(H0, 6),
        "H_final_xyz": round(Hf, 6),
        "nash_max_H_1_over_27": round(1.0 / 27.0, 6),
        "max_dH_drift": float(f"{max_dH:.3e}"),
        "max_simplex_sum_err": float(f"{max_sum_err:.3e}"),
        "final_dist_to_nash": round(dist_nash, 5),
    }

rps_results = {
    "zero_sum_closed_orbits": run_rps(eps=0.0),
    "inward_stable_nash": run_rps(eps=-0.3),
    "outward_heteroclinic": run_rps(eps=+0.3),
}

# ============================================================
# 2. NOWAK & MAY (1992) 2D SPATIAL PRISONER'S DILEMMA
# ============================================================
def run_spatial_pd(b=1.85, L=64, gens=120, init_coop=0.90):
    # State: 1 = Cooperator, 0 = Defector (Nowak & May 1992 Nature protocol: 90% C or single D seed)
    if init_coop == "single_D":
        grid = np.ones((L, L), dtype=np.int8)
        grid[L // 2, L // 2] = 0
    else:
        grid = (rng.random((L, L)) < init_coop).astype(np.int8)

    def step(g):
        # Count cooperators in 3x3 Moore neighborhood (including self) on periodic torus
        c_nbrs = np.zeros_like(g, dtype=np.int16)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                c_nbrs += np.roll(np.roll(g, dr, axis=0), dc, axis=1)
        # Payoff: Cooperator gets 1 * c_nbrs; Defector gets b * c_nbrs
        payoff = np.where(g == 1, c_nbrs.astype(np.float64), b * c_nbrs.astype(np.float64))

        # Synchronous imitation: each cell adopts the strategy of the highest-payoff neighbor in 3x3!
        best_pay = payoff.copy()
        best_strat = g.copy()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                npay = np.roll(np.roll(payoff, dr, axis=0), dc, axis=1)
                nstr = np.roll(np.roll(g, dr, axis=0), dc, axis=1)
                better = npay > best_pay + 1e-12
                best_pay = np.where(better, npay, best_pay)
                best_strat = np.where(better, nstr, best_strat)
        return best_strat

    hist = []
    for t in range(gens):
        grid = step(grid)
        if t >= gens - 30:
            hist.append(float(np.mean(grid)))
    return {
        "temptation_b": b,
        "init": init_coop,
        "mean_coop_frac_late": round(float(np.mean(hist)), 4),
        "std_coop_frac_late": round(float(np.std(hist)), 4),
        "well_mixed_nash_coop": 0.0,
    }

pd_results = [
    run_spatial_pd(b=1.45, init_coop=0.90),
    run_spatial_pd(b=1.85, init_coop=0.90),
    run_spatial_pd(b=1.85, init_coop="single_D"),
    run_spatial_pd(b=2.05, init_coop=0.90),
]

out = {
    "rps_replicator": rps_results,
    "spatial_prisoners_dilemma": pd_results,
}
print(json.dumps(out, indent=2))

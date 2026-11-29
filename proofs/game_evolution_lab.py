"""
Verification lab for Island 2 (Game Theory & Evolutionary Dynamics):
1. Rock-Paper-Scissors Replicator Dynamics on Simplex Delta^2:
   - Exact zero-sum conservation of H = x*y*z (closed neutral orbits around Nash (1/3,1/3,1/3))
   - Monotonic inward convergence to Nash (eps < 0) vs outward heteroclinic collapse (eps > 0)
2. Nowak & May (1992) 2D Spatial Prisoner's Dilemma:
   - Spatial clustering keeps cooperation (about 30% at b=1.85 on a 99x99 torus vs 0% well mixed)
   - Past b = 2 only a few percent of cooperators remain from a random start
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
def run_spatial_pd(b=1.85, L=99, gens=300, init_coop=0.90):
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

# ============================================================
# Checks that can fail
# ============================================================
import shutil
import subprocess
from pathlib import Path

z, inward, outward = (rps_results[k] for k in ("zero_sum_closed_orbits", "inward_stable_nash", "outward_heteroclinic"))
assert z["max_dH_drift"] < 1e-9 and z["max_simplex_sum_err"] < 1e-9
assert inward["final_dist_to_nash"] < 0.1 and inward["H_final_xyz"] > inward["H0_xyz"]
assert outward["H_final_xyz"] < 0.2 * outward["H0_xyz"]

by = {(r["temptation_b"], str(r["init"])): r["mean_coop_frac_late"] for r in pd_results}
assert 0.25 < by[(1.85, "0.9")] < 0.40 and 0.25 < by[(1.85, "single_D")] < 0.45
assert by[(2.05, "0.9")] < 0.10 < by[(1.45, "0.9")]
assert run_spatial_pd(b=1.85, L=65, gens=120, init_coop="single_D")["mean_coop_frac_late"] == 0.0   # why not 65

page = (Path(__file__).resolve().parent.parent / "labs" / "game_evolution_viz.html").read_text()
if shutil.which("node"):
    cut = lambda a, b: page[page.index(a):page.index(b)]
    js = "\n".join([
        "const updatePDUI = () => {}, styleBtn = () => {};",
        "const document = { createElement: () => ({ getContext: () => ({ createImageData: () => ({}) }) }) };",
        "let seed = 5; Math.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;",
        cut("  let rpsEps = 0.0;", "  const rpsCanvas"),
        cut("  const L_PD = ", "  const pdCanvas"),
        r"""
        const coop = () => curG.reduce((a, b) => a + b, 0) / curG.length;
        const xyz = o => o.x[0] * o.x[1] * o.x[2];
        const out = { rps: {}, pd: {}, deriv: rpsDeriv([0.5, 0.3, 0.2], 0.3) };
        for (const e of [0, -0.3, 0.3]) {
          rpsEps = e; resetRPS();
          const H0 = orbits.map(xyz); stepRPS(4000);
          out.rps[e] = orbits.map((o, i) => xyz(o) / H0[i]);
        }
        bTemp = 1.85; seedPD('persian');
        const seen = [];
        for (let g = 1; g <= 2000; g++) { stepPD(); if (g >= 200) seen.push(coop()); }
        out.pd.single = { min: Math.min(...seen), mean: seen.reduce((a, b) => a + b) / seen.length };
        seedPD('rand');
        for (let g = 0; g < 300; g++) stepPD();
        out.pd.random = coop();
        console.log(JSON.stringify(out));
        """])
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    x = np.array([0.5, 0.3, 0.2])
    A = np.array([[0, -1.3, 1], [1, 0, -1.3], [-1.3, 1, 0]])
    assert np.allclose(got["deriv"], x * (A @ x - x @ (A @ x)))
    assert all(abs(r - 1) < 1e-6 for r in got["rps"]["0"])
    assert all(r > 1 for r in got["rps"]["-0.3"]) and all(r < 0.5 for r in got["rps"]["0.3"])
    assert got["pd"]["single"]["min"] > 0.15 and 0.27 < got["pd"]["single"]["mean"] < 0.40
    assert 0.25 < got["pd"]["random"] < 0.40
    print(json.dumps({"page_lattice": got["pd"], "page_xyz_ratio_after": got["rps"]}))
else:
    print("node not found: page code not run")

print("Lab #32 checks passed")

"""
Verification lab for Nature's Variational Optima around the Circle:
1. Golden-Angle Phyllotaxis (Hurwitz Diophantine optimality & Fibonacci parastichies)
2. Brachistochrone Race (Snell's Law, Cycloid vs Circle/Parabola/Line) & Huygens Tautochrone ODE
"""
import json
from collections import Counter
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad

# ============================================================
# 1. PHYLLOTAXIS PACKING & FIBONACCI PARASTICHIES
# ============================================================
PHI = (1.0 + np.sqrt(5.0)) / 2.0
GOLDEN_DEG = 360.0 / (PHI ** 2)  # 137.50776405003785 deg

def eval_phyllotaxis(angle_deg, N=400):
    n = np.arange(1, N + 1, dtype=np.float64)
    r = np.sqrt(n)
    th = n * np.deg2rad(angle_deg)
    x = r * np.cos(th)
    y = r * np.sin(th)
    pts = np.column_stack([x, y])

    # Pairwise distance matrix
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
    np.fill_diagonal(dist, np.inf)

    # Nearest-neighbor stats on interior seeds (n = 40..340, away from center & outer boundary)
    inner = slice(40, 340)
    nn_d = dist[inner].min(axis=1)
    d_min = float(nn_d.min())
    d_mean = float(nn_d.mean())
    cv = float(nn_d.std() / d_mean)

    # Extract index differences |i - j| of the 4 nearest neighbors for interior seeds
    idx_diffs = Counter()
    for i in range(100, 320):
        nearest4 = np.argsort(dist[i])[:4]
        for j in nearest4:
            idx_diffs[abs(i - int(j))] += 1
    top_parastichies = [k for k, _ in idx_diffs.most_common(4)]
    return {
        "angle_deg": round(float(angle_deg), 6),
        "min_nn_dist": round(d_min, 5),
        "mean_nn_dist": round(d_mean, 5),
        "nn_cv_lower_is_better": round(cv, 5),
        "top_index_diffs": sorted(top_parastichies),
    }

phyllo_comparison = {
    "golden_phi": eval_phyllotaxis(GOLDEN_DEG),
    "detuned_minus_0.2deg": eval_phyllotaxis(GOLDEN_DEG - 0.2),
    "sqrt2_angle": eval_phyllotaxis(360.0 * (2.0 - np.sqrt(2.0))),
    "pi_angle": eval_phyllotaxis(360.0 / np.pi),
    "rational_5_13": eval_phyllotaxis(360.0 * 5.0 / 13.0),
}

# ============================================================
# 2. BRACHISTOCHRONE RACE & HUYGENS TAUTOCHRONE
# ============================================================
g = 9.81
# Endpoint where the optimal cycloid dips BELOW y1 before climbing back up!
x1, y1 = 2.6, 1.0

# Solve (theta1 - sin(theta1)) / (1 - cos(theta1)) = x1 / y1
theta1 = brentq(lambda th: (th - np.sin(th)) / (1.0 - np.cos(th)) - x1 / y1, 0.1, 2.0 * np.pi - 0.05)
R_cyc = y1 / (1.0 - np.cos(theta1))
y_max_dip = 2.0 * R_cyc  # bottom of cycloid at theta = pi (since theta1 > pi!)

# Verify Snell's Law along the cycloid: sin(alpha)/sqrt(y) = const = 1/sqrt(2*R)
# Tangent angle from vertical: dx/dth = R(1 - cos th), dy/dth = R sin th
# sin(alpha) = dx / ds = (1 - cos th) / sqrt((1-cos th)^2 + sin^2 th) = sin(th/2)
# sqrt(y) = sqrt(R(1 - cos th)) = sqrt(2R) * sin(th/2) => ratio = 1/sqrt(2R)!
ths_check = np.linspace(0.05, theta1, 200)
dx_dth = R_cyc * (1.0 - np.cos(ths_check))
dy_dth = R_cyc * np.sin(ths_check)
sin_alpha = dx_dth / np.hypot(dx_dth, dy_dth)
y_pts = R_cyc * (1.0 - np.cos(ths_check))
snell_vals = sin_alpha / np.sqrt(y_pts)
snell_err = float(np.max(np.abs(snell_vals - 1.0 / np.sqrt(2.0 * R_cyc))))

# 1) Exact Cycloid time: T = integral_0^{theta1} sqrt((dx^2+dy^2)/(2gy)) dth = theta1 * sqrt(R/g)
T_cyc_analytic = float(theta1 * np.sqrt(R_cyc / g))
T_cyc_quad, _ = quad(
    lambda th: np.hypot(R_cyc * (1 - np.cos(th)), R_cyc * np.sin(th)) / np.sqrt(2 * g * R_cyc * (1 - np.cos(th))),
    0.0, theta1
)

# 2) Straight Line y = (y1/x1) * x
T_line = float(np.sqrt(2.0 * (x1 ** 2 + y1 ** 2) / (g * y1)))

# 3) Concave-up Parabola through (0,0) and (x1,y1) with vertex at bottom-right: y(x) = y1 * (2u - u^2), u=x/x1
T_parab, _ = quad(
    lambda x: np.hypot(1.0, (y1 / x1) * (2.0 - 2.0 * x / x1)) / np.sqrt(2.0 * g * y1 * (2.0 * x / x1 - (x / x1) ** 2)),
    0.0, x1
)

# 4) Circular Arc tangent to y-axis at (0,0)? Better: circle centered at (x1, y_c) passing through (0,0) and (x1, y1)
# Center (x1, y1 - Rc): x1^2 + (y1 - Rc)^2 = Rc^2 => Rc = (x1^2 + y1^2) / (2*y1)
# Wait: that circle has horizontal tangent at (x1, y1)! Let's compute its descent time!
Rc = (x1 ** 2 + y1 ** 2) / (2.0 * y1)
yc = y1 - Rc  # negative, above origin
# Parameter phi from start angle to bottom (phi = pi/2): x = x1 - Rc*cos(phi), y = yc + Rc*sin(phi)
phi0 = np.arcsin(-yc / Rc)
T_circ, _ = quad(
    lambda phi: Rc / np.sqrt(2.0 * g * (yc + Rc * np.sin(phi))),
    phi0, 0.5 * np.pi
)

# 5) Huygens Tautochrone verification via RK4 on s'' = -g * sin(psi(s))
# On cycloid R = 1.0, bottom at theta = pi, s = 4*R*cos(theta/2), sin(psi) = s / (4*R)
R_taut = 1.0
T_taut_exact = float(np.pi * np.sqrt(R_taut / g))
taut_times = {}
dt = 1e-4
for frac in [0.15, 0.35, 0.60, 0.85]:
    th0 = frac * np.pi
    s = 4.0 * R_taut * np.cos(0.5 * th0)
    vel = 0.0
    t = 0.0
    # RK4 integration of exact nonlinear cycloid equation of motion (s'' = -g * dy/ds)
    def accel(sv):
        # Recover exact theta from s = 4*R*cos(th/2), then compute exact dy/ds = cos(th/2)
        cos_half = np.clip(sv / (4.0 * R_taut), -1.0, 1.0)
        return -g * cos_half
    while s > 0.0:
        s_prev, t_prev = s, t
        k1s, k1v = vel, accel(s)
        k2s, k2v = vel + 0.5 * dt * k1v, accel(s + 0.5 * dt * k1s)
        k3s, k3v = vel + 0.5 * dt * k2v, accel(s + 0.5 * dt * k2s)
        k4s, k4v = vel + dt * k3v, accel(s + dt * k3s)
        s += (dt / 6.0) * (k1s + 2 * k2s + 2 * k3s + k4s)
        vel += (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
        t += dt
    # Linear interpolation of exact zero crossing
    t_hit = t_prev + (s_prev / (s_prev - s)) * dt
    taut_times[f"theta0_{frac:.2f}pi"] = round(float(t_hit), 7)

taut_spread = max(taut_times.values()) - min(taut_times.values())

out = {
    "phyllotaxis": phyllo_comparison,
    "brachistochrone_endpoint": {"x1": x1, "y1": y1, "theta1_rad": round(float(theta1), 5), "R": round(float(R_cyc), 5), "dips_below_target_to_y": round(float(y_max_dip), 5)},
    "snell_law_max_err": float(f"{snell_err:.3e}"),
    "race_times_sec": {
        "cycloid_analytic": round(T_cyc_analytic, 6),
        "cycloid_quad": round(T_cyc_quad, 6),
        "circular_arc": round(T_circ, 6),
        "parabola": round(T_parab, 6),
        "straight_line": round(T_line, 6),
    },
    "tautochrone_exact_T": round(T_taut_exact, 7),
    "tautochrone_rk4_arrivals": taut_times,
    "tautochrone_spread_sec": float(f"{taut_spread:.2e}"),
}
print(json.dumps(out, indent=2))

# ============================================================
# Checks that can fail
# ============================================================
import shutil
import subprocess
from pathlib import Path

pc = phyllo_comparison
assert all(k in pc["golden_phi"]["top_index_diffs"] for k in (21, 34, 55))
assert all(pc["golden_phi"]["min_nn_dist"] > pc[k]["min_nn_dist"] for k in pc if k != "golden_phi")
assert abs(T_cyc_analytic - T_cyc_quad) < 1e-6 and T_cyc_analytic < min(T_circ, T_parab, T_line)
assert snell_err < 1e-12 and taut_spread < 1e-5

page = (Path(__file__).resolve().parent.parent / "labs" / "optima_phyllo_cycloid_viz.html").read_text()
if shutil.which("node"):
    cut = lambda a, b: page[page.index(a):page.index(b)]
    js = "\n".join([
        "const curAngle0 = 0;",
        cut("  const GOLDEN_DEG", "  const phylloCanvas"),
        cut("  function neighbourSteps", "  function updatePhylloUI"),
        cut("  const gAcc", "  const cycCanvas"),
        r"""
        const out = { steps: {}, theta1, arc: circTable[circTable.length - 1].t, par: parabTable[parabTable.length - 1].t,
                      line: T_line, cyc: T_cyc };
        for (const a of [137.507764, 114.591559, 138.461538]) out.steps[a] = neighbourSteps(seedPoints(a));
        tautAdvance(1.2);
        out.hits = tautBeads.map(b => b.hit);
        console.log(JSON.stringify(out));
        """])
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert abs(got["theta1"] - theta1) < 1e-5
    assert abs(got["cyc"] - T_cyc_analytic) < 1e-4 and abs(got["line"] - T_line) < 1e-9
    assert abs(got["arc"] - T_circ) < 1e-3 and abs(got["par"] - T_parab) < 1e-3
    assert got["steps"]["137.507764"] == [21, 34, 55]
    assert all(step % 13 == 0 for step in got["steps"]["138.461538"])
    assert all(abs(h - T_taut_exact) < 1e-5 for h in got["hits"])
    print(json.dumps({"page_times": [round(got[k], 4) for k in ("cyc", "arc", "par", "line")],
                      "page_neighbour_steps": got["steps"], "page_tautochrone_arrivals": [round(h, 6) for h in got["hits"]]}))
else:
    print("node not found: page code not run")

print("Lab #40 checks passed")

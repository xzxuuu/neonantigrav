import json
import math
import numpy as np

# ============================================================
# 1. CHENCINER-MONTGOMERY EXACT 3-BODY FIGURE-EIGHT CHOREOGRAPHY
#    G = m1 = m2 = m3 = 1, exact period T = 6.32591398
#    r1 = (-0.97000436,  0.24308753), v1 = ( 0.466203685,  0.432365730)
#    r2 = ( 0.97000436, -0.24308753), v2 = ( 0.466203685,  0.432365730)
#    r3 = ( 0.0,          0.0      ), v3 = (-0.932407370, -0.864731460)
# ============================================================
r0 = np.array([
    [-0.97000436,  0.24308753],
    [ 0.97000436, -0.24308753],
    [ 0.0,         0.0       ]
], dtype=np.float64)

v0 = np.array([
    [ 0.4662036850,  0.4323657300],
    [ 0.4662036850,  0.4323657300],
    [-0.9324073700, -0.8647314600]
], dtype=np.float64)

def grav_acc(r):
    a = np.zeros_like(r)
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            diff = r[j] - r[i]
            d2 = float(np.dot(diff, diff))
            a[i] += diff / (d2 * math.sqrt(d2))
    return a

def grav_energy(r, v):
    ke = 0.5 * float(np.sum(v * v))
    pe = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            pe -= 1.0 / float(np.linalg.norm(r[j] - r[i]))
    return ke + pe

T_fig8 = 6.32591398
steps = 6000
dt = T_fig8 / steps
r, v = r0.copy(), v0.copy()
E0 = grav_energy(r, v)
a = grav_acc(r)
max_dE = 0.0
for _ in range(steps):
    r += v * dt + 0.5 * a * dt * dt
    na = grav_acc(r)
    v += 0.5 * (a + na) * dt
    a = na
    max_dE = max(max_dE, abs(grav_energy(r, v) - E0))

closure_err = float(np.linalg.norm(r - r0))
L0 = float(np.sum(r0[:, 0] * v0[:, 1] - r0[:, 1] * v0[:, 0]))

# ============================================================
# 2. EXACT LORENZ STRANGE ATTRACTOR LYAPUNOV SPECTRUM & KAPLAN-YORKE DIM
#    dx/dt = sigma(y - x), dy/dt = x(rho - z) - y, dz/dt = xy - beta*z
#    Benettin QR tangent-space orthonormalization -> all 3 Lyapunov exponents!
# ============================================================
sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0

def lorenz_f(s):
    x, y, z = s
    return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])

def lorenz_J(s):
    x, y, z = s
    return np.array([
        [-sigma, sigma, 0.0],
        [rho - z, -1.0, -x],
        [y, x, -beta]
    ])

s = np.array([1.0, 1.0, 20.0], dtype=np.float64)
h = 0.005
# Burn-in onto the strange attractor
for _ in range(4000):
    k1 = lorenz_f(s)
    k2 = lorenz_f(s + 0.5 * h * k1)
    k3 = lorenz_f(s + 0.5 * h * k2)
    k4 = lorenz_f(s + h * k3)
    s += (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

Q = np.eye(3)
lyap_sum = np.zeros(3)
n_lyap = 100000
for step in range(1, n_lyap + 1):
    # RK4 on state + tangent matrix Q
    k1 = lorenz_f(s); J1 = lorenz_J(s) @ Q
    s2 = s + 0.5 * h * k1; Q2 = Q + 0.5 * h * J1
    k2 = lorenz_f(s2); J2 = lorenz_J(s2) @ Q2
    s3 = s + 0.5 * h * k2; Q3 = Q + 0.5 * h * J2
    k3 = lorenz_f(s3); J3 = lorenz_J(s3) @ Q3
    s4 = s + h * k3; Q4 = Q + h * J3
    k4 = lorenz_f(s4); J4 = lorenz_J(s4) @ Q4
    s += (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    Q += (h / 6.0) * (J1 + 2 * J2 + 2 * J3 + J4)
    if step % 10 == 0:
        Q, R = np.linalg.qr(Q)
        lyap_sum += np.log(np.abs(np.diag(R)))

lyaps = lyap_sum / (n_lyap * h)
d_ky = 2.0 + (lyaps[0] + lyaps[1]) / abs(lyaps[2])

print(json.dumps({
    "figure8_period_T": T_fig8,
    "figure8_energy_E0": round(E0, 6),
    "figure8_angular_momentum_L": round(L0, 8),
    "figure8_energy_max_drift": max_dE,
    "figure8_closure_error_after_1_period": round(closure_err, 6),
    "lorenz_lyapunov_exponents": [round(float(x), 4) for x in lyaps],
    "lorenz_sum_of_exponents": round(float(np.sum(lyaps)), 4),
    "exact_divergence_minus_sigma_1_beta": round(-(sigma + 1.0 + beta), 4),
    "lorenz_kaplan_yorke_fractal_dim": round(float(d_ky), 4)
}, indent=2))

# ============================================================
# Checks that can fail
# ============================================================
import shutil
import subprocess
from pathlib import Path

assert closure_err < 1e-5 and abs(max_dE) < 1e-6
assert abs(np.sum(lyaps) + (sigma + 1 + beta)) < 0.01
assert abs(lyaps[0] - 0.906) < 0.03 and abs(lyaps[1]) < 0.01 and abs(d_ky - 2.06) < 0.01

page = (Path(__file__).resolve().parent.parent / "labs" / "threebody_lorenz_viz.html").read_text()
assert "eps2" not in page and "λ₁ ≈ 0.906" in page and "D_KY ≈ 2.06" in page and "e^(−13.667 t)" in page
if shutil.which("node"):
    cut = lambda a, b: page[page.index(a):page.index(b)]
    js = "\n".join([
        "const document = { querySelectorAll: () => [] };",
        cut("let bodies = [];", "const tbCanvas"),
        r"""
        const out = { closure: closureError(), runs: {} };
        for (const mode of ['fig8', 'nudge', 'lag']) {
          const st = initialState(mode), E0 = energy3(st), span = mode === 'lag' ? 60 : 400;
          let maxSep = 0, drift = 0, broke = null;
          for (let t = 0; t < span - 1e-9; t += 0.0225) {
            advance3(st, 0.0225);
            const d = pairDistances(st);
            maxSep = Math.max(maxSep, ...d);
            drift = Math.max(drift, Math.abs(energy3(st) - E0));
            if (mode === 'lag' && broke === null && Math.max(...d) / Math.min(...d) > 1.1) broke = t;
          }
          out.runs[mode] = { maxSep, drift, broke };
        }
        initLorenz();
        for (let i = 0; i < 5000; i++) stepTwins();
        out.gap = gapHistory;
        console.log(JSON.stringify(out));
        """])
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    r = got["runs"]
    assert got["closure"] < 1e-6
    assert r["fig8"]["maxSep"] < 2.3 and r["nudge"]["maxSep"] < 2.6          # both stay bound to t = 400
    assert r["fig8"]["drift"] < 1e-6 and r["nudge"]["drift"] < 1e-5
    assert r["lag"]["broke"] is not None and r["lag"]["broke"] < 40          # the triangle comes apart
    assert r["lag"]["drift"] < 1e-3
    gap = np.array(got["gap"])
    first = lambda level: gap[np.argmax(gap[:, 1] > level), 0]
    assert gap[:, 1].max() > 10
    slope = math.log(10 / 0.01) / (first(10) - first(0.01))
    assert 0.5 < slope < 1.5                                                  # one run, so only roughly 0.9
    print(json.dumps({"page_closure": got["closure"], "page_runs": r,
                      "twin_gap_growth_rate_this_run": round(float(slope), 3)}))
else:
    print("node not found: page code not run")

print("Lab #29 checks passed")

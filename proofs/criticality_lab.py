import json
import math
import numpy as np

# ============================================================
# 1. EXACT FEIGENBAUM UNIVERSALITY VIA SUPERSTABLE ORBITS
#    Solve f^{(2^k)}(0.5; r) = 0.5 for k = 1..6 (bisection)
# ============================================================
def logistic_iter(r, n_iter):
    x = 0.5
    for _ in range(n_iter):
        x = r * x * (1.0 - x)
    return x

def find_superstable(period, r_lo, r_hi):
    # Find root of g(r) = f^{(period)}(0.5; r) - 0.5 in [r_lo, r_hi]
    glo = logistic_iter(r_lo, period) - 0.5
    assert glo * (logistic_iter(r_hi, period) - 0.5) < 0, f"bracket for period {period} holds no sign change"
    for _ in range(60):
        mid = 0.5 * (r_lo + r_hi)
        gmid = logistic_iter(mid, period) - 0.5
        if glo * gmid <= 0.0:
            r_hi = mid
        else:
            r_lo = mid
            glo = gmid
    return 0.5 * (r_lo + r_hi)

# Known clean brackets for superstable 2^k orbits (k = 0..6):
# period 1: r = 2.0
# period 2: r = 1 + sqrt(5) = 3.2360679775 (the Golden Ratio appears here too!!)
# period 4, 8, 16, 32, 64:
r_super = [2.0]
brackets = [
    (2, 3.1, 3.3),
    (4, 3.48, 3.51),
    (8, 3.55, 3.56),
    (16, 3.566, 3.568),
    (32, 3.5692, 3.5696),
    (64, 3.56977, 3.56982),
]
for per, lo, hi in brackets:
    r_super.append(find_superstable(per, lo, hi))

deltas = []
for k in range(1, len(r_super) - 1):
    d = (r_super[k] - r_super[k - 1]) / (r_super[k + 1] - r_super[k])
    deltas.append(round(d, 5))

# Compute Lyapunov exponent across r in [2.6, 4.0]
rs_lyap = np.linspace(2.6, 3.995, 140)
lyaps = []
for r in rs_lyap:
    x = 0.37123
    for _ in range(300):
        x = r * x * (1.0 - x)
    s = 0.0
    for _ in range(500):
        x = r * x * (1.0 - x)
        s += math.log(max(1e-12, abs(r * (1.0 - 2.0 * x))))
    lyaps.append(round(s / 500.0, 4))

# ============================================================
# 2. EXACT 2D ISING MODEL WOLFF CLUSTER MONTE CARLO
#    Kramers-Wannier Self-Dual Point: T_c = 2 / ln(1 + sqrt(2)) = 2.269185
#    Measure Magnetization <|M|> and Specific Heat / Fisher Info C_v
# ============================================================
T_c = 2.0 / math.log(1.0 + math.sqrt(2.0))
L = 24
N_spins = L * L
rng = np.random.default_rng(2026)

Ts = [1.6, 1.85, 2.05, 2.18, 2.27, 2.36, 2.50, 2.75, 3.10]
mags = []
cvs = []

for T in Ts:
    spins = np.ones((L, L), dtype=np.int8)
    beta = 1.0 / T
    p_add = 1.0 - math.exp(-2.0 * beta)

    def wolff_step():
        r0 = int(rng.integers(0, L))
        c0 = int(rng.integers(0, L))
        s0 = spins[r0, c0]
        spins[r0, c0] = -s0
        stack = [(r0, c0)]
        while stack:
            r, c = stack.pop()
            for nr, nc in (((r + 1) % L, c), ((r - 1) % L, c), (r, (c + 1) % L), (r, (c - 1) % L)):
                if spins[nr, nc] == s0 and rng.random() < p_add:
                    spins[nr, nc] = -s0
                    stack.append((nr, nc))

    # Thermalize
    for _ in range(180):
        wolff_step()

    e_samples = []
    m_samples = []
    for _ in range(320):
        wolff_step()
        wolff_step()
        # Energy E = -sum_{<i,j>} s_i s_j
        E = -float(np.sum(spins * np.roll(spins, 1, axis=0)) + np.sum(spins * np.roll(spins, 1, axis=1)))
        M = abs(float(np.sum(spins))) / N_spins
        e_samples.append(E)
        m_samples.append(M)

    e_arr = np.array(e_samples)
    cv = float(np.var(e_arr)) * (beta * beta) / N_spins
    mags.append(round(float(np.mean(m_samples)), 4))
    cvs.append(round(cv, 4))

summary = {
    "superstable_r_periods_1_to_64": [round(x, 7) for x in r_super],
    "period_2_equals_1_plus_sqrt5": round(1.0 + math.sqrt(5.0), 7),
    "feigenbaum_delta_convergence": deltas,
    "feigenbaum_delta_exact": 4.66920,
    "ising_Tc_exact_Kramers_Wannier": round(T_c, 6),
    "ising_T": Ts,
    "ising_mag": mags,
    "ising_Cv_Fisher_info": cvs,
    "peak_Cv_at_T": Ts[int(np.argmax(cvs))]
}
print(json.dumps(summary, indent=2))

# Checks that can fail
import shutil, subprocess
from pathlib import Path

DELTA = 4.669201609
assert abs(deltas[-1] - DELTA) < 0.01, deltas
assert abs(r_super[-1] - 3.5697953) < 1e-6
assert mags[0] > 0.97 and abs(mags[0] - (1 - math.sinh(2 / 1.6) ** -4) ** 0.125) < 0.01
assert abs(mags[1] - (1 - math.sinh(2 / 1.85) ** -4) ** 0.125) < 0.02
assert mags[-1] < 0.25
assert 2.18 <= Ts[int(np.argmax(cvs))] <= 2.50, "heat capacity peaks near T_c (finite lattice)"

def lyap(r, transient=2000, n=100000):
    x, s = 0.371, 0.0
    for _ in range(transient):
        x = r * x * (1 - x)
    for _ in range(n):
        x = r * x * (1 - x)
        s += math.log(max(1e-12, abs(r * (1 - 2 * x))))
    return s / n

R_INF = 3.5699456718
assert abs(lyap(R_INF)) < 0.002
assert -0.025 < lyap(3.63) < -0.015 and lyap(3.74) < -0.05 and abs(lyap(4.0) - math.log(2)) < 0.01

page = (Path(__file__).resolve().parent.parent / "labs" / "criticality_edge_viz.html").read_text()
assert "8.3×" not in page and "Hopfield" not in page
if shutil.which("node"):
    js = page[page.index("function lyapunov"):page.index("document.getElementById('deltaReadout')")]
    js += f"console.log(JSON.stringify({{l:[{R_INF},3.63,3.74].map(r=>lyapunov(r,2000,100000)),a:deltaLogistic,b:deltaSine}}));"
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    for r, val in zip([R_INF, 3.63, 3.74], got["l"]):
        assert abs(val - lyap(r)) < 0.002, (r, val)
    print("page delta, logistic:", [round(d, 4) for d in got["a"]])
    print("page delta, sine map:", [round(d, 4) for d in got["b"]])
    assert abs(got["a"][-1] - DELTA) < 0.001 and abs(got["b"][-1] - DELTA) < 0.002
    for ours, theirs in zip(deltas, got["a"]):
        assert abs(ours - theirs) < 0.01, (ours, theirs)
else:
    print("node not found: page code not checked")
print("Lab #26 checks passed")

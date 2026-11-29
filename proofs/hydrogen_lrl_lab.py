"""
Verification lab for SO(4) Hidden Symmetry & Its Relativistic Breaking:
1. Exact Quantum Hydrogen Atom Wavefunctions psi_{n,l,m}(r, theta, phi):
   - 3D normalization, exact <r> = (3n^2 - l(l+1))/2, exact Virial theorem <V> = -1/n^2
2. Classical Kepler-Runge-Lenz Vector A = p x L - r_hat & Einstein GR Perihelion Precession:
   - Exact SO(4) conservation of A (|A| = e, 0 deg/orbit) in Newton 1/r
   - Perihelion advance under the force term -3*eps*L^2/r^4, against the exact integral.
     6*pi*eps / (a*(1 - e^2)) is Einstein's FIRST-ORDER formula, good only for eps << a.
"""
import json
from math import factorial
import numpy as np
from scipy.special import eval_genlaguerre, lpmv
from scipy.integrate import quad

# ============================================================
# 1. EXACT HYDROGEN ATOM ORBITALS (atomic units a0 = hbar = m = e = 1)
# ============================================================
def R_nl(n, l, r):
    rho = 2.0 * r / n
    norm = np.sqrt(((2.0 / n) ** 3) * factorial(n - l - 1) / (2.0 * n * factorial(n + l)))
    return norm * np.exp(-0.5 * rho) * (rho ** l) * eval_genlaguerre(n - l - 1, 2 * l + 1, rho)

def Y_lm_abs2_theta(l, m, th):
    # |Y_l^m(theta, phi)|^2 * 2*pi (integrated over phi)
    am = abs(m)
    norm2 = ((2 * l + 1) / (4.0 * np.pi)) * factorial(l - am) / factorial(l + am)
    return 2.0 * np.pi * norm2 * (lpmv(am, l, np.cos(th)) ** 2)

hydrogen_table = []
for (n, l, m) in [(1, 0, 0), (2, 1, 0), (3, 1, 0), (3, 2, 0), (4, 3, 0), (4, 3, 2)]:
    rad_norm, _ = quad(lambda r: (R_nl(n, l, r) ** 2) * (r ** 2), 0.0, np.inf)
    ang_norm, _ = quad(lambda th: Y_lm_abs2_theta(l, m, th) * np.sin(th), 0.0, np.pi)
    r_mean_num, _ = quad(lambda r: r * (R_nl(n, l, r) ** 2) * (r ** 2), 0.0, np.inf)
    r_mean_exact = 0.5 * (3 * n * n - l * (l + 1))
    V_mean_num, _ = quad(lambda r: (-1.0 / r) * (R_nl(n, l, r) ** 2) * (r ** 2), 0.0, np.inf)
    V_mean_exact = -1.0 / (n * n)  # Virial theorem: <V> = 2*E_n = -1/n^2
    hydrogen_table.append({
        "orbital": f"{n}{'spdf'[l]}_{m}",
        "E_eV": round(-13.605693 / (n * n), 4),
        "norm_3D": round(rad_norm * ang_norm, 10),
        "r_mean_num_vs_exact": [round(r_mean_num, 6), r_mean_exact],
        "V_virial_err": float(f"{abs(V_mean_num - V_mean_exact):.3e}"),
        "radial_nodes": n - l - 1,
        "angular_nodes": l,
    })

# Orthogonality check <2p0 | 3p0>
ortho_2p_3p, _ = quad(lambda r: R_nl(2, 1, r) * R_nl(3, 1, r) * (r ** 2), 0.0, np.inf)

# ============================================================
# 2. KEPLER-RUNGE-LENZ SO(4) CONSERVATION & EINSTEIN GR PRECESSION
# ============================================================
def run_orbit(e=0.55, eps_gr=0.0, n_orbits=4, dt=0.001):
    a = 1.0
    r_p = a * (1.0 - e)
    v_p = np.sqrt((1.0 + e) / (a * (1.0 - e)))
    L = r_p * v_p  # exact conserved angular momentum

    # State: [x, y, vx, vy]
    s = np.array([r_p, 0.0, 0.0, v_p], dtype=np.float64)

    def deriv(st):
        x, y, vx, vy = st
        r2 = x * x + y * y
        r = np.sqrt(r2)
        fac = -(1.0 / (r2 * r) + 3.0 * eps_gr * (L * L) / (r2 * r2 * r))
        return np.array([vx, vy, fac * x, fac * y])

    def lrl_vec(st):
        x, y, vx, vy = st
        r = np.hypot(x, y)
        Lz = x * vy - y * vx
        # p x L = (vy*Lz, -vx*Lz)
        return np.array([vy * Lz - x / r, -vx * Lz - y / r])

    def energy(st):
        x, y, vx, vy = st
        r = np.hypot(x, y)
        return 0.5 * (vx * vx + vy * vy) - 1.0 / r - eps_gr * (L * L) / (r ** 3)

    A0 = lrl_vec(s)
    E0 = energy(s)
    max_dE = 0.0
    max_dL = 0.0
    max_dA = 0.0

    T_kepler = 2.0 * np.pi * (a ** 1.5)
    total_steps = int(round((n_orbits + 0.35) * T_kepler / dt))

    perihelion_angles = [0.0]
    r_prev2 = np.hypot(s[0], s[1])
    r_prev1 = r_prev2
    ang_prev1 = 0.0
    cum_ang = 0.0
    last_theta = 0.0

    for step in range(1, total_steps + 1):
        k1 = deriv(s)
        k2 = deriv(s + 0.5 * dt * k1)
        k3 = deriv(s + 0.5 * dt * k2)
        k4 = deriv(s + dt * k3)
        s = s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        r_now = np.hypot(s[0], s[1])
        theta = np.arctan2(s[1], s[0])
        dth = (theta - last_theta + np.pi) % (2.0 * np.pi) - np.pi
        cum_ang += dth
        last_theta = theta

        if step > 10 and r_prev1 < r_prev2 and r_prev1 <= r_now:
            # Parabolic refinement of perihelion angle
            perihelion_angles.append(ang_prev1)

        r_prev2 = r_prev1
        r_prev1 = r_now
        ang_prev1 = cum_ang

        if step % 25 == 0:
            max_dE = max(max_dE, abs(energy(s) - E0))
            max_dL = max(max_dL, abs((s[0] * s[3] - s[1] * s[2]) - L))
            max_dA = max(max_dA, float(np.linalg.norm(lrl_vec(s) - A0)))

    dphi_meas_deg = float(np.rad2deg(np.mean(np.diff(perihelion_angles)) - 2.0 * np.pi)) if len(perihelion_angles) > 1 else 0.0
    dphi_einstein_deg = float(np.rad2deg(6.0 * np.pi * eps_gr / (a * (1.0 - e * e))))
    return {
        "e": e,
        "eps_gr": eps_gr,
        "initial_A_norm": round(float(np.linalg.norm(A0)), 10),
        "max_dE": float(f"{max_dE:.3e}"),
        "max_dL": float(f"{max_dL:.3e}"),
        "max_dA_vector": float(f"{max_dA:.3e}"),
        "precession_deg_per_orbit_meas": round(dphi_meas_deg, 4),
        "precession_deg_einstein_1PN": round(dphi_einstein_deg, 4),
    }

newton_res = run_orbit(e=0.55, eps_gr=0.0, n_orbits=4)
gr_weak_res = run_orbit(e=0.55, eps_gr=0.005, n_orbits=4)
gr_rosette_res = run_orbit(e=0.55, eps_gr=0.035, n_orbits=4)

out = {
    "hydrogen_orbitals": hydrogen_table,
    "ortho_2p0_3p0": float(f"{abs(ortho_2p_3p):.3e}"),
    "orbit_newton_SO4": newton_res,
    "orbit_GR_weak_field": gr_weak_res,
    "orbit_GR_rosette": gr_rosette_res,
}
print(json.dumps(out, indent=2))

# Checks that can fail
import shutil, subprocess
from pathlib import Path

def exact_advance_deg(eps, e=0.55):
    """Advance per radial period: (du/dphi)^2 = (u-ua)(up-u)(1 - 2 eps (u+ua+up)), a = 1."""
    up, L2 = 1.0 / (1.0 - e), 1.0 - e * e
    A, B, C = 2 * eps, 2 * eps * up - 1, 2 * eps * up * up - up + 2 / L2
    ua = 2 * C / (-B + np.sqrt(B * B - 4 * A * C))
    val, _ = quad(lambda th: 1 / np.sqrt(1 - 2 * eps * (0.5 * (ua + up) + 0.5 * (up - ua) * np.cos(th) + ua + up)), 0, np.pi)
    return float(np.rad2deg(2 * val - 2 * np.pi))

for row in hydrogen_table:
    assert abs(row["norm_3D"] - 1) < 1e-8
    assert abs(row["r_mean_num_vs_exact"][0] - row["r_mean_num_vs_exact"][1]) < 1e-5
worst_virial = max(row["V_virial_err"] for row in hydrogen_table)
print("largest virial error:", worst_virial)
assert worst_virial < 5e-15
assert abs(ortho_2p_3p) < 1e-10
assert newton_res["max_dA_vector"] < 1e-10
for res in (gr_weak_res, gr_rosette_res):
    ex = exact_advance_deg(res["eps_gr"])
    print(f"eps={res['eps_gr']}: measured {res['precession_deg_per_orbit_meas']}, exact {ex:.3f}, first order {res['precession_deg_einstein_1PN']}")
    assert abs(res["precession_deg_per_orbit_meas"] - ex) < 0.5
assert exact_advance_deg(0.035) - gr_rosette_res["precession_deg_einstein_1PN"] > 30, "first-order formula fails here"
assert abs(exact_advance_deg(1e-5) / np.rad2deg(6 * np.pi * 1e-5 / (1 - 0.55 ** 2)) - 1) < 1e-3, "and holds in weak fields"
mercury = 6 * np.pi * (1.4766 / 5.791e7) / (1 - 0.2056 ** 2) * (36525 / 87.969) * 180 / np.pi * 3600
assert abs(mercury - 43.0) < 0.2, mercury

page = (Path(__file__).resolve().parent.parent / "labs" / "hydrogen_lrl_viz.html").read_text()
if shutil.which("node"):
    # the page's own wavefunctions and exact-advance code, compared with scipy
    js = page[page.index("const ORBITALS = {"):page.index("let curOrbKey")]
    adv = page[page.index("function exactAdvance"):page.index("const firstOrderAdvance")]
    js += "const ecc=0.55;" + adv + """
    const pts=[[0.7,0.3],[2.5,1.1],[5.3,2.0],[11,0.8],[19,2.6]];
    console.log(JSON.stringify({adv:[0.005,0.032,0.042].map(e=>exactAdvance(e)*180/Math.PI),
      psi:Object.values(ORBITALS).map(o=>pts.map(([r,t])=>[r,t,o.evalPsi(r,Math.cos(t),Math.sin(t)),o.n,o.l,o.m]))}));"""
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    for eps, val in zip([0.005, 0.032, 0.042], got["adv"]):
        assert abs(val - exact_advance_deg(eps)) < 1e-3, (eps, val)
    for rows in got["psi"]:
        ref = [R_nl(n, l, r) * lpmv(m, l, np.cos(t)) for r, t, _, n, l, m in rows]
        ratio = [row[2] / v for row, v in zip(rows, ref)]
        assert all(np.isfinite(ratio)) and ratio[0] != 0, ratio
        assert max(ratio) - min(ratio) < 1e-9 * abs(ratio[0]), ("page wavefunction differs", rows[0][3:])
    print("page wavefunctions and advance formula agree with scipy")
else:
    print("node not found: page code not checked")
print("Lab #23 checks passed")

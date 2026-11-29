"""
Verification lab (Lab #48 — Dynamic Stabilization & Parametric Traps):
1. Kapitza's Inverted Pendulum (1951):
   - Exact RK4 integration of theta'' + ((g - a*w^2*cos(w*t))/L) * sin(theta) = 0
   - Upright stability for a*w > sqrt(2*g*L) vs immediate toppling below threshold
2. Wolfgang Paul's Quadrupole Ion Trap (1989 Nobel Prize — Mathieu Equation):
   - Exact Floquet monodromy matrix trace |Tr(Phi(pi))| < 2 -> exact boundary q_max = 0.908046
   - Exact secular frequency beta vs ponderomotive approximation q / sqrt(2)
"""
import json
import numpy as np
from scipy.optimize import brentq

# ============================================================
# 1. KAPITZA'S INVERTED PENDULUM (g = 9.81, L = 1.0, a = 0.08)
# ============================================================
g = 9.81
L = 1.0
a_amp = 0.08
w_crit = np.sqrt(2.0 * g * L) / a_amp  # 55.368 rad/s

def sim_kapitza(w_ratio, phi0_deg=20.0, T=6.0, dt=5e-4):
    w = w_ratio * w_crit
    # State: [phi, phidot] where phi = 0 is STRAIGHT UP (theta = pi + phi)
    # phi'' = ((g - a*w^2*cos(w*t)) / L) * sin(phi)
    s = np.array([np.deg2rad(phi0_deg), 0.0], dtype=np.float64)
    steps = int(round(T / dt))
    max_phi = abs(s[0])
    toppled = False
    t_topple = None

    def deriv(t, st):
        return np.array([st[1], ((g - a_amp * (w ** 2) * np.cos(w * t)) / L) * np.sin(st[0])])

    for k in range(steps):
        t = k * dt
        k1 = deriv(t, s)
        k2 = deriv(t + 0.5 * dt, s + 0.5 * dt * k1)
        k3 = deriv(t + 0.5 * dt, s + 0.5 * dt * k2)
        k4 = deriv(t + dt, s + dt * k3)
        s = s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        ap = abs(s[0])
        if ap > max_phi:
            max_phi = ap
        if not toppled and ap > 0.5 * np.pi:
            toppled = True
            t_topple = t

    return {
        "w_over_w_crit": w_ratio,
        "w_rad_s": round(float(w), 2),
        "max_deviation_deg": round(float(np.rad2deg(max_phi)), 2),
        "stably_inverted": bool(not toppled),
        "t_topple_sec": round(float(t_topple), 3) if t_topple is not None else None,
    }

kap_stable = sim_kapitza(1.45)
kap_unstable = sim_kapitza(0.75)

# ============================================================
# 2. PAUL QUADRUPOLE ION TRAP — EXACT FLOQUET MONODROMY MATRIX
# ============================================================
def mathieu_monodromy_trace(q, a_dc=0.0, steps=400):
    """
    Integrate x'' + (a_dc - 2*q*cos(2*tau)) * x = 0 over one period T = pi
    for basis initial states [1, 0] and [0, 1]. Stability iff |Tr(Phi(pi))| < 2!
    """
    dt = np.pi / steps

    def deriv(tau, st):
        return np.array([st[1], -(a_dc - 2.0 * q * np.cos(2.0 * tau)) * st[0]])

    def propagate(s0):
        s = np.array(s0, dtype=np.float64)
        for k in range(steps):
            tau = k * dt
            k1 = deriv(tau, s)
            k2 = deriv(tau + 0.5 * dt, s + 0.5 * dt * k1)
            k3 = deriv(tau + 0.5 * dt, s + 0.5 * dt * k2)
            k4 = deriv(tau + dt, s + dt * k3)
            s = s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return s

    col1 = propagate([1.0, 0.0])
    col2 = propagate([0.0, 1.0])
    return float(col1[0] + col2[1])

# Exact Mathieu first stability boundary where Tr(Phi(pi)) crosses -2!
q_max_exact = float(brentq(lambda q: mathieu_monodromy_trace(q) + 2.0, 0.7, 1.1))

paul_checks = []
for q_val in [0.25, 0.55, 0.85, 0.95]:
    tr = mathieu_monodromy_trace(q_val)
    stable = abs(tr) < 2.0
    beta_exact = float(np.arccos(0.5 * tr) / np.pi) if stable else None
    paul_checks.append({
        "q": q_val,
        "floquet_trace": round(tr, 6),
        "trapped_stable": stable,
        "beta_secular_exact": round(beta_exact, 5) if beta_exact is not None else None,
        "beta_ponderomotive_q_over_sqrt2": round(q_val / np.sqrt(2.0), 5),
    })

out = {
    "kapitza_inverted_pendulum": {
        "w_crit_rad_s": round(float(w_crit), 3),
        "above_threshold_1.45x": kap_stable,
        "below_threshold_0.75x": kap_unstable,
    },
    "paul_ion_trap_mathieu": {
        "exact_stability_boundary_q_max": round(q_max_exact, 7),
        "floquet_checks": paul_checks,
    },
}
print(json.dumps(out, indent=2))

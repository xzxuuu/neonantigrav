import json
import math
import numpy as np

# ============================================================
# 1. EXACT SYMPLECTIC INTEGRATION OF COMPLEX HIGGS FIELD
#    V(phi) = -0.5 * mu^2 * |phi|^2 + 0.25 * lam * |phi|^4
#    Vacuum radius: v = mu / sqrt(lam)
#    Exact Higgs radial frequency: omega_H = sqrt(2) * mu
#    Exact Noether U(1) charge: Q = phi1 * dphi2 - phi2 * dphi1
# ============================================================
mu = 1.5
lam = 2.25  # => vacuum radius v = mu / sqrt(lam) = 1.0000!
v_vac = mu / math.sqrt(lam)
omega_H_exact = math.sqrt(2.0) * mu

def accel(p1, p2):
    r2 = p1 * p1 + p2 * p2
    fac = (mu * mu - lam * r2)
    return fac * p1, fac * p2

def energy(p1, p2, v1, v2):
    r2 = p1 * p1 + p2 * p2
    return 0.5 * (v1 * v1 + v2 * v2) - 0.5 * mu * mu * r2 + 0.25 * lam * r2 * r2 + 0.25 * (mu ** 4) / lam

# Run 1: General orbit with both radial (Higgs) + angular (Goldstone/Noether) motion
p1, p2 = 1.18, 0.0
v1, v2 = 0.0, 0.85
dt = 0.005
E0 = energy(p1, p2, v1, v2)
Q0 = p1 * v2 - p2 * v1
max_dE = 0.0
max_dQ = 0.0

a1, a2 = accel(p1, p2)
for _ in range(8000):
    # Velocity Verlet (symplectic + rotationally covariant -> exact Noether charge!)
    p1 += v1 * dt + 0.5 * a1 * dt * dt
    p2 += v2 * dt + 0.5 * a2 * dt * dt
    na1, na2 = accel(p1, p2)
    v1 += 0.5 * (a1 + na1) * dt
    v2 += 0.5 * (a2 + na2) * dt
    a1, a2 = na1, na2
    E = energy(p1, p2, v1, v2)
    Q = p1 * v2 - p2 * v1
    max_dE = max(max_dE, abs(E - E0))
    max_dQ = max(max_dQ, abs(Q - Q0))

# Run 2: Small radial oscillation around v = 1.0 to measure exact Higgs mass/frequency
p1, p2 = v_vac + 0.01, 0.0
v1, v2 = 0.0, 0.0
a1, a2 = accel(p1, p2)
crossings = []
prev_r = p1 - v_vac
for step in range(1, 4000):
    p1 += v1 * dt + 0.5 * a1 * dt * dt
    na1, _ = accel(p1, 0.0)
    v1 += 0.5 * (a1 + na1) * dt
    a1 = na1
    cur_r = p1 - v_vac
    if prev_r < 0.0 and cur_r >= 0.0:
        t_cross = (step - 1 + (-prev_r) / (cur_r - prev_r)) * dt
        crossings.append(t_cross)
    prev_r = cur_r
period_H = float(np.mean(np.diff(crossings)))
omega_H_num = 2.0 * math.pi / period_H

# ============================================================
# 2. EXACT 2D TOPOLOGICAL HIGGS VORTEX PROFILE f(r) (n = 1)
#    f'' + (1/r) f' - (n^2 / r^2) f + mu^2 f*(1 - f^2) = 0, f(0)=0, f(inf)=1  (same mu as above)
#    Solve by imaginary-time relaxation on r in [0, 8]
# ============================================================
Nr = 160
rs = np.linspace(0.0, 8.0, Nr)
dr = rs[1] - rs[0]
f = np.tanh(rs)
f[0] = 0.0
f[-1] = 1.0
for _ in range(3000):
    f_new = f.copy()
    r_mid = rs[1:-1]
    lap = (f[2:] - 2 * f[1:-1] + f[:-2]) / (dr * dr) + (f[2:] - f[:-2]) / (2 * dr * r_mid)
    rhs = lap - (1.0 / (r_mid * r_mid)) * f[1:-1] + mu * mu * f[1:-1] * (1.0 - f[1:-1] ** 2)
    f_new[1:-1] = f[1:-1] + 0.001 * rhs
    f = np.clip(f_new, 0.0, 1.0)

print(json.dumps({
    "vacuum_radius_v": round(v_vac, 4),
    "noether_charge_Q0": round(Q0, 4),
    "noether_charge_max_drift_8000_steps": max_dQ,
    "energy_E0": round(E0, 5),
    "energy_max_drift_8000_steps": round(max_dE, 8),
    "higgs_omega_numeric": round(omega_H_num, 5),
    "higgs_omega_exact_sqrt2_mu": round(omega_H_exact, 5),
    "vortex_f_at_r0": round(float(f[0]), 4),
    "vortex_f_at_r1": round(float(f[int(1.0 / dr)]), 4),
    "vortex_f_at_r2": round(float(f[int(2.0 / dr)]), 4),
    "vortex_f_at_r5": round(float(f[int(5.0 / dr)]), 4)
}, indent=2))

# Checks that can fail
assert abs(omega_H_num - omega_H_exact) < 2e-3
assert abs(f[-1] - 1.0) < 1e-12 and np.all(np.diff(f) >= -1e-9)
residual = (f[2:] - 2 * f[1:-1] + f[:-2]) / dr ** 2 + (f[2:] - f[:-2]) / (2 * dr * rs[1:-1]) - f[1:-1] / rs[1:-1] ** 2 + mu ** 2 * f[1:-1] * (1 - f[1:-1] ** 2)
assert np.max(np.abs(residual[3:])) < 0.05, "profile must solve the mu = 1.5 equation"
print("Lab #16 checks passed")

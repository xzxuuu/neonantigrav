import json
import math
import numpy as np

# ============================================================
# 1. EXACT HOPF FIBRATION: S^1 -> S^3 -> S^2
#    Lift two distinct points p1, p2 on S^2 to Hopf circles in S^3,
#    stereographically project S^3 -> R^3, and compute the exact
#    Gauss Linking Integral Lk(gamma_1, gamma_2) == +/- 1!
# ============================================================
def hopf_fiber_R3(theta, phi, N=220):
    """
    Point on S^2: (sin(theta)cos(phi), sin(theta)sin(phi), cos(theta))
    Fiber in C^2 = S^3:
      z1 = cos(theta/2) * exp(i * (psi + phi/2))
      z2 = sin(theta/2) * exp(i * (psi - phi/2))
    Stereographic projection from North Pole (0,0,0,1) in R^4 to R^3:
      (x, y, z) = (Re z1, Im z1, Re z2) / (1 - Im z2)
    """
    psis = np.linspace(0.0, 2.0 * math.pi, N, endpoint=False)
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    x1 = c * np.cos(psis + 0.5 * phi)
    x2 = c * np.sin(psis + 0.5 * phi)
    x3 = s * np.cos(psis - 0.5 * phi)
    x4 = s * np.sin(psis - 0.5 * phi)
    denom = 1.0 - x4
    return np.stack([x1 / denom, x2 / denom, x3 / denom], axis=1)

def gauss_linking_number(curve1, curve2):
    # Exact discrete Gauss double integral over closed polygons
    r1 = curve1
    r2 = curve2
    dr1 = np.roll(r1, -1, axis=0) - r1
    dr2 = np.roll(r2, -1, axis=0) - r2
    m1 = 0.5 * (r1 + np.roll(r1, -1, axis=0))
    m2 = 0.5 * (r2 + np.roll(r2, -1, axis=0))

    # Vectorized difference (N1, N2, 3)
    diff = m1[:, None, :] - m2[None, :, :]
    dist3 = np.linalg.norm(diff, axis=-1) ** 3
    cross = np.cross(dr1[:, None, :], dr2[None, :, :])
    num = np.sum(diff * cross, axis=-1)
    return float(np.sum(num / dist3) / (4.0 * math.pi))

f1 = hopf_fiber_R3(theta=math.pi / 3.0, phi=0.2, N=200)
f2 = hopf_fiber_R3(theta=2.0 * math.pi / 3.0, phi=1.7, N=200)
lk = gauss_linking_number(f1, f2)

# ============================================================
# 2. EXACT QUANTUM BERRY PHASE HOLONOMY ON BLOCH SPHERE S^2
#    Compute Pancharatnam discrete Berry phase around latitude theta:
#      gamma_B = -arg( prod_{k=0}^{M-1} <psi_k | psi_{k+1}> )
#    Compare against exact geometric solid angle: -0.5 * Omega(theta) = -pi*(1 - cos(theta))
# ============================================================
def bloch_state(theta, phi):
    return np.array([math.cos(theta / 2.0), math.sin(theta / 2.0) * np.exp(1j * phi)], dtype=np.complex128)

berry_checks = []
M = 400
phis = np.linspace(0.0, 2.0 * math.pi, M + 1)
for deg in [30, 60, 90, 120, 150]:
    th = math.radians(deg)
    prod = 1.0 + 0.0j
    for k in range(M):
        s_k = bloch_state(th, phis[k])
        s_next = bloch_state(th, phis[k + 1])
        prod *= np.vdot(s_k, s_next)
    # Discrete Pancharatnam phase (note: unwrap sign carefully via cumulative phase)
    cum_arg = 0.0
    for k in range(M):
        s_k = bloch_state(th, phis[k])
        s_next = bloch_state(th, phis[k + 1])
        cum_arg += math.atan2(np.vdot(s_k, s_next).imag, np.vdot(s_k, s_next).real)
    gamma_num = -cum_arg
    solid_angle = 2.0 * math.pi * (1.0 - math.cos(th))
    gamma_exact = -0.5 * solid_angle
    berry_checks.append({
        "theta_deg": deg,
        "solid_angle_sr": round(solid_angle, 6),
        "berry_phase_numeric_rad": round(gamma_num, 6),
        "berry_phase_exact_rad": round(gamma_exact, 6),
        "abs_err": round(abs(gamma_num - gamma_exact), 8),
        "phase_factor_real": round(math.cos(gamma_num), 6)
    })

print(json.dumps({
    "hopf_gauss_linking_number": round(lk, 6),
    "exact_abs_linking_number": 1,
    "berry_phase_verification": berry_checks
}, indent=2))

# Checks that can fail
assert abs(lk - 1.0) < 1e-3
# the page draws the same curves after the rotation (x, y, z) -> (x, z, -y), which keeps the linking number
rotate = lambda c: np.stack([c[:, 0], c[:, 2], -c[:, 1]], axis=1)
assert abs(gauss_linking_number(rotate(f1), rotate(f2)) - 1.0) < 1e-3
assert all(b["abs_err"] < 1e-3 for b in berry_checks)
print("Lab #15 checks passed")

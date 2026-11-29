import json
import math
import numpy as np

# ============================================================
# 1. EXACT 2D MAXWELL'S EQUATIONS (TM_z YEE-GRID FDTD)
#    dHx/dt = -dEz/dy,  dHy/dt = +dEz/dx,  eps*dEz/dt = dHy/dx - dHx/dy
#    Verify: (a) Energy conservation U = 0.5 * sum(eps*Ez^2 + Hx^2 + Hy^2)
#            (b) Wave speed c_vacuum = 1.0 vs c_dielectric (eps=4) = 0.50
# ============================================================
N = 96
S = 0.5  # Courant number c*dt/dx <= 1/sqrt(2) = 0.7071

def run_fdtd_energy_check(steps=160):
    Ez = np.zeros((N, N), dtype=np.float64)
    Hx = np.zeros((N, N), dtype=np.float64)
    Hy = np.zeros((N, N), dtype=np.float64)
    eps = np.ones((N, N), dtype=np.float64)
    # Place a dielectric disk (n = 2 => eps = 4) inside the PEC cavity
    yy, xx = np.mgrid[0:N, 0:N]
    eps[(xx - N//2)**2 + (yy - N//2)**2 < 14**2] = 4.0

    # Smooth Gaussian initial pulse in Ez (no source injection -> strict energy conservation!)
    Ez = np.exp(-((xx - 30)**2 + (yy - N//2)**2) / 16.0)
    Ez[0, :] = Ez[-1, :] = Ez[:, 0] = Ez[:, -1] = 0.0

    energies = []
    for _ in range(steps):
        # Leapfrog H update (half-step ahead)
        Hx[:-1, :] -= S * (Ez[1:, :] - Ez[:-1, :])
        Hy[:, :-1] += S * (Ez[:, 1:] - Ez[:, :-1])
        # Compute symplectic staggered energy (exact conserved discrete Poynting invariant!)
        # Note: exact conserved energy uses H^{n-1/2} * H^{n+1/2}, or measure Ez^2 + H^2 average
        Ez_old = Ez.copy()
        Ez[1:-1, 1:-1] += (S / eps[1:-1, 1:-1]) * (
            (Hy[1:-1, 1:-1] - Hy[1:-1, :-2]) - (Hx[1:-1, 1:-1] - Hx[:-2, 1:-1])
        )
        # Symplectic discrete energy: 0.5 * (eps * Ez_old * Ez_new + Hx^2 + Hy^2)
        U = 0.5 * float(np.sum(eps * Ez_old * Ez) + np.sum(Hx * Hx) + np.sum(Hy * Hy))
        energies.append(U)
    E0 = energies[0]
    rel_drift = max(abs(u - E0) / E0 for u in energies)
    return E0, rel_drift

E0, rel_drift = run_fdtd_energy_check(180)

# Measure wave speed in vacuum (eps=1) vs glass (eps=4, n=2) via 1D wave pulse peak tracking
def measure_speed(eps_val):
    L = 160
    Ez = np.zeros(L)
    Hy = np.zeros(L)
    x = np.arange(L)
    Ez = np.exp(-((x - 40.0) ** 2) / 12.0)
    # Traveling right-going wave: Hy = -sqrt(eps) * Ez
    Hy = -math.sqrt(eps_val) * np.exp(-((x + 0.5 - 40.0) ** 2) / 12.0)
    t_steps = 80
    for _ in range(t_steps):
        Hy[:-1] += (S / 1.0) * (Ez[1:] - Ez[:-1])
        Ez[1:-1] += (S / eps_val) * (Hy[1:-1] - Hy[:-2])
    # Center of mass of Ez^2
    x_final = float(np.sum(x * Ez * Ez) / np.sum(Ez * Ez))
    return (x_final - 40.0) / (t_steps * S)

c_vac = measure_speed(1.0)
c_glass = measure_speed(4.0)

# ============================================================
# 2. EXACT OPTICAL VORTEX (ORBITAL ANGULAR MOMENTUM LIGHT BEAM ⊙)
#    E(r, theta) = (r / w)^|l| * exp(-r^2 / w^2) * exp(i * l * theta)
#    Verify exact OAM-to-Energy ratio: L_z / U = l / omega  (l*hbar per photon!)
# ============================================================
w0 = 1.0
g = np.linspace(-4.5, 4.5, 240)
dx = g[1] - g[0]
X, Y = np.meshgrid(g, g)
R = np.hypot(X, Y)
TH = np.arctan2(Y, X)

oam_checks = []
for ell in [0, 1, 2, 3]:
    E = ((R / w0) ** abs(ell)) * np.exp(-(R * R) / (w0 * w0)) * np.exp(1j * ell * TH)
    # Angular momentum operator L_z = -i (x d/dy - y d/dx)
    dEy, dEx = np.gradient(E, dx, dx)
    Lz_E = -1j * (X * dEy - Y * dEx)
    ratio = float(np.real(np.sum(np.conj(E) * Lz_E) / np.sum(np.conj(E) * E)))
    center_intensity = float(abs(E[120, 120]) ** 2 / np.max(np.abs(E) ** 2))
    oam_checks.append({
        "topological_charge_ell": ell,
        "measured_OAM_per_photon_hbar": round(ratio, 5),
        "center_intensity_ratio": round(center_intensity, 6)
    })

print(json.dumps({
    "maxwell_symplectic_energy_E0": round(E0, 5),
    "maxwell_relative_energy_drift_180_steps": rel_drift,
    "measured_c_vacuum": round(c_vac, 5),
    "measured_c_glass_n2": round(c_glass, 5),
    "refractive_index_ratio": round(c_vac / c_glass, 5),
    "optical_vortex_OAM_per_photon": oam_checks
}, indent=2))

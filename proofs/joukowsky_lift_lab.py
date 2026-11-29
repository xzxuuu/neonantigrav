"""
Verification lab (Lab #49 — Conformal Aerodynamics & Potential Flow):
1. Joukowsky Conformal Map zeta = z + c^2 / z mapping a shifted circle to a cambered airfoil
2. Exact Kutta Condition canceling the trailing-edge velocity singularity (w_z(c) = 0 to 1e-15)
3. Direct surface-pressure integration F = -oint p n ds verifying:
   - Exact Kutta-Joukowski Lift Theorem: L_pressure == rho * U * Gamma_Kutta (to < 1e-10)
   - D'Alembert's Paradox: zero inviscid drag (|D| < 1e-10)
   - Lift = 0 when Gamma = 0 (unbounded velocity at trailing edge!)
"""
import json
import numpy as np

c = 1.0
delta = 0.12   # thickness offset
h_cam = 0.10   # camber offset
z0 = complex(-delta, h_cam)
R = abs(c - z0)
beta = np.arctan2(h_cam, c + delta)
U = 1.0
rho = 1.0

def test_airfoil(alpha_deg=8.0, use_kutta=True, n_pts=4096):
    alpha = np.deg2rad(alpha_deg)
    Gamma = (4.0 * np.pi * U * R * np.sin(alpha + beta)) if use_kutta else 0.0

    # Complex potential derivative dW/dz on circle z = z0 + R * exp(i*th)
    def dW_dz(z):
        dz = z - z0
        return U * (np.exp(-1j * alpha) - (R ** 2) * np.exp(1j * alpha) / (dz ** 2)) + 1j * Gamma / (2.0 * np.pi * dz)

    # Check Kutta condition right at trailing edge z = +c
    wz_te = abs(dW_dz(complex(c, 0.0)))

    # Integrate exact Bernoulli pressure force F = -oint p * n ds around airfoil surface
    # Parametrize circle avoiding exact z=+c node by midpoint offsets
    th = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False) + (np.pi / n_pts)
    z = z0 + R * np.exp(1j * th)
    dz_dth = 1j * R * np.exp(1j * th)
    dzeta_dz = 1.0 - (c ** 2) / (z ** 2)
    dzeta_dth = dzeta_dz * dz_dth

    # Complex velocity conjugate: u - i v = dW/dzeta = (dW/dz) / (dzeta/dz)
    w_zeta = dW_dz(z) / dzeta_dz
    speed2 = np.abs(w_zeta) ** 2
    Cp = 1.0 - speed2 / (U ** 2)  # pressure coefficient (p - p_inf) / (0.5 * rho * U^2)

    # Outward normal * ds in complex form for CCW contour: -i * dzeta = -i * dzeta_dth * dth
    # Force F_x + i F_y = -oint p * (-i dzeta) = i * oint p dzeta
    dth = 2.0 * np.pi / n_pts
    p_dyn = 0.5 * rho * (U ** 2) * Cp
    F_complex = 1j * np.sum(p_dyn * dzeta_dth) * dth

    # Rotate into wind axes (drag along e^{i*alpha}, lift along i*e^{i*alpha})
    F_wind = F_complex * np.exp(-1j * alpha)
    drag = float(F_wind.real)
    lift_surf = float(F_wind.imag)
    lift_kj = float(rho * U * Gamma)

    # Chord length (leading edge to trailing edge)
    zeta_pts = z + (c ** 2) / z
    chord = float(np.max(zeta_pts.real) - np.min(zeta_pts.real))
    C_L = lift_surf / (0.5 * rho * (U ** 2) * chord)
    C_L_thin = float(2.0 * np.pi * np.sin(alpha + beta))

    return {
        "alpha_deg": alpha_deg,
        "kutta_enforced": use_kutta,
        "Gamma": round(float(Gamma), 6),
        "trailing_edge_wz_abs": float(f"{wz_te:.3e}"),
        "max_surface_speed_over_U": round(float(np.max(np.sqrt(speed2)) / U), 3),
        "lift_surface_pressure": round(lift_surf, 6),
        "lift_kutta_joukowski": round(lift_kj, 6),
        "lift_theorem_err": float(f"{abs(lift_surf - lift_kj):.3e}"),
        "drag_dalembert_err": float(f"{abs(drag):.3e}"),
        "C_L_exact_vs_2pi_sin": [round(C_L, 4), round(C_L_thin, 4)],
    }

out = {
    "geometry": {
        "z0": [-delta, h_cam],
        "R": round(float(R), 5),
        "camber_angle_deg": round(float(np.rad2deg(beta)), 3),
    },
    "alpha_8deg_with_kutta": test_airfoil(8.0, use_kutta=True),
    "alpha_8deg_zero_circulation": test_airfoil(8.0, use_kutta=False),
    "alpha_0deg_cambered_lift": test_airfoil(0.0, use_kutta=True),
}
print(json.dumps(out, indent=2))

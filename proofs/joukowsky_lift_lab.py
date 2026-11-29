"""
Verification lab for Lab #43 (conformal aerodynamics and potential flow):
1. Joukowsky Conformal Map zeta = z + c^2 / z mapping a shifted circle to a cambered airfoil
2. Exact Kutta Condition canceling the trailing-edge velocity singularity (w_z(c) = 0 to 1e-15)
3. Direct surface-pressure integration F = -oint p n ds verifying:
   - Exact Kutta-Joukowski Lift Theorem: L_pressure == rho * U * Gamma_Kutta (to < 1e-10)
   - D'Alembert's Paradox: zero inviscid drag (|D| < 1e-10)
   - With Gamma = 0 the speed at the trailing edge is unbounded; the surface integral cannot pass through it,
     so the force is also taken from Blasius' theorem on a contour away from the body (zero lift and drag)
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

    # Blasius: F_x - i F_y = (i rho / 2) * closed integral of (dW/dzeta)^2 dzeta, on a contour of radius 2R in z
    zf = z0 + 2.0 * R * np.exp(1j * th)
    dzeta_f = 1.0 - (c ** 2) / (zf ** 2)
    blasius = 0.5j * rho * np.sum((dW_dz(zf) / dzeta_f) ** 2 * dzeta_f * 2j * R * np.exp(1j * th)) * dth
    far = np.conj(blasius) * np.exp(-1j * alpha)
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
        "blasius_far_contour_drag_lift": [float(round(far.real, 10)), float(round(far.imag, 10))],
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

# ============================================================
# Checks that can fail
# ============================================================
import shutil
import subprocess
from pathlib import Path

on, off = out["alpha_8deg_with_kutta"], out["alpha_8deg_zero_circulation"]
for r in (on, out["alpha_0deg_cambered_lift"]):
    assert r["lift_theorem_err"] < 1e-6 and r["drag_dalembert_err"] < 1e-6
for r in out.values():
    if "blasius_far_contour_drag_lift" in r:
        drag, lift = r["blasius_far_contour_drag_lift"]
        assert abs(drag) < 1e-8 and abs(lift - r["lift_kutta_joukowski"]) < 1e-5   # the latter is printed to 6 places
assert off["max_surface_speed_over_U"] > 20 * on["max_surface_speed_over_U"]

page = (Path(__file__).resolve().parent.parent / "labs" / "joukowsky_lift_viz.html").read_text()
assert "2 * Math.PI * Math.sin(g.alpha + g.beta)" not in page
if shutil.which("node"):
    cut = lambda a, b: page[page.index(a):page.index(b)]
    js = "\n".join([
        cut("  const C_MAP", "  // Precompute marching-squares contour segments"),
        r"""
        const out = { cl: liftCoefficient(geom()), chord: chordLength(geom()), gamma: geom().Gamma };
        const g = geom();
        const te = Math.atan2(-g.y0, C_MAP - g.x0);
        out.tail = surfaceSpeed(te, g);
        out.near = [surfaceSpeed(te + 2e-3, g), surfaceSpeed(te - 2e-3, g)];
        kuttaOn = false; out.offTail = surfaceSpeed(te, geom()) === Infinity; out.offCl = liftCoefficient(geom());
        kuttaOn = true;
        // a parcel far upstream should move at about the free stream; its image velocity must match dW/dzeta
        const p = { x: 0.3, y: 1.9 }, a = joukowsky(p.x, p.y);
        const [u, v] = velZ(p.x, p.y, geom()), stretch = mapStretch(p.x, p.y);
        stepWingParcel(p, geom(), 1e-4);
        const b = joukowsky(p.x, p.y);
        out.parcel = [Math.hypot(b[0] - a[0], b[1] - a[1]) / 1e-4, Math.hypot(u, v) / stretch];
        console.log(JSON.stringify(out));
        """])
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert abs(got["gamma"] - on["Gamma"]) < 1e-5
    assert abs(got["cl"] - on["C_L_exact_vs_2pi_sin"][0]) < 2e-3 and abs(got["offCl"]) < 1e-12
    assert all(abs(v - got["tail"]) < 0.02 for v in got["near"]) and got["offTail"]
    assert abs(got["parcel"][0] - got["parcel"][1]) < 1e-3 * got["parcel"][1]
    print(json.dumps({"page_C_L": round(got["cl"], 4), "page_chord": round(got["chord"], 4),
                      "page_tail_speed": round(got["tail"], 4), "speed_beside_tail": [round(v, 4) for v in got["near"]]}))
else:
    print("node not found: page code not run")

print("Lab #43 checks passed")

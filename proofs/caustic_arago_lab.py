"""
Verification lab for the Optics of the Circumpunct:
1. Geometric Ray Caustics inside a Circle & Modular Multiplication Equivalence:
   - Parallel light -> Nephroid caustic (touches the curve, tangent to it) == 3x modular chords
   - Rim point source -> Cardioid caustic (touches the curve, tangent to it) == 2x modular chords
2. Wave Optics Fresnel Diffraction & Babinet's Principle:
   - Circular Pinhole on-axis intensity: I_pin(0, F) = 4 sin^2(pi*F/2) -> 4.0 at odd F, 0.0 at even F
   - Opaque Disk Arago-Poisson Spot: I_disk(0, F) = 1.000000 inside dark shadow (shadow around it far darker on average)
"""
import json
import numpy as np
from scipy.special import j0
from scipy.integrate import quad

# ============================================================
# 1. CAUSTICS & MODULAR MULTIPLICATION EQUIVALENCE
# ============================================================
def ray_dist_to_point(p0, d_unit, q):
    """Perpendicular distance from point q to line p0 + t * d_unit."""
    v = q - p0
    cross = abs(v[0] * d_unit[1] - v[1] * d_unit[0])
    return float(cross)

# A) Nephroid: parallel rays coming from left (+x) hitting unit circle at (cos t, sin t), t in (-pi/2, pi/2)
# Incoming dir = (1, 0), inward normal = (-cos t, -sin t) -> reflected dir = (-cos 2t, -sin 2t)
ts = np.linspace(-1.3, 1.3, 100)
neph_ray_err = 0.0
neph_mod3_err = 0.0
for t in ts:
    p = np.array([np.cos(t), np.sin(t)])
    d_in = np.array([1.0, 0.0])
    n = np.array([-np.cos(t), -np.sin(t)])
    d_ref = d_in - 2.0 * np.dot(d_in, n) * n
    d_ref /= np.linalg.norm(d_ref)
    # Exact Nephroid caustic point
    q_neph = np.array([0.25 * (3 * np.cos(t) - np.cos(3 * t)), 0.25 * (3 * np.sin(t) - np.sin(3 * t))])
    neph_ray_err = max(neph_ray_err, ray_dist_to_point(p, d_ref, q_neph))

    # Modular 3x chord: connect angle t to angle 3t (or pi + 3t? Check!
    # Reflected ray from t leaves at angle (pi + 2t)? Wait: p = e^{it}, reflected ray hits circle again at e^{i(3t - pi)} = -e^{i 3t}!
    # For standard 3x times table on circle: connect e^{it} to e^{i 3t}, envelope is rotated by pi/2 (cusps at +/- i/2)!)
    # Check tangent to rotated nephroid: q_mod3 = 0.25 * (3*e^{it} + e^{i 3t}) -> wait:
    # Chord from e^{it} to e^{i 3t}: midpoint normal / envelope is (3 e^{it} + e^{i 3t})/4? Let's check exact derivative:
    # Line through e^{it} and e^{i m t}: envelope is z(t) = (m e^{it} + e^{i m t}) / (m + 1)!!
    # Check m=3: z(t) = (3 e^{it} + e^{i 3t}) / 4 (Nephroid with cusps on imaginary axis +/- i/2? Wait: at t=pi/2: (3i - i)/4 = i/2; at t=0: (3+1)/4=1? No, derivative z'(t) = (3i e^{it} + 3i e^{i3t})/4 = 0 when e^{i2t} = -1 => t = +/- pi/2 -> cusps at +/- i/2!)
    p2 = np.array([np.cos(3 * t), np.sin(3 * t)])
    chord_dir = p2 - p
    if np.linalg.norm(chord_dir) > 1e-6:
        chord_dir /= np.linalg.norm(chord_dir)
        q_m3 = np.array([0.25 * (3 * np.cos(t) + np.cos(3 * t)), 0.25 * (3 * np.sin(t) + np.sin(3 * t))])
        neph_mod3_err = max(neph_mod3_err, ray_dist_to_point(p, chord_dir, q_m3))

# B) Cardioid: point source on rim at S = (-1, 0), rays hit P = (cos t, sin t)
card_ray_err = 0.0
card_mod2_err = 0.0
ts_c = np.linspace(-2.5, 2.5, 100)
for t in ts_c:
    if abs(t) < 0.05:
        continue
    S = np.array([-1.0, 0.0])
    P = np.array([np.cos(t), np.sin(t)])
    d_in = P - S
    d_in /= np.linalg.norm(d_in)
    n = -P  # inward unit normal
    d_ref = d_in - 2.0 * np.dot(d_in, n) * n
    d_ref /= np.linalg.norm(d_ref)
    # Exact Cardioid caustic: (-1/3) + (2/3)*e^{it} - (1/3)*e^{2it}? Check!
    # Wait: chord from e^{it} to e^{i 2t} (angle measured from +1): envelope is (2 e^{it} + e^{i 2t}) / 3?
    # Check reflected ray from S=(-1,0): incoming angle is t/2, normal angle is t+pi, so reflected ray leaves P at angle (3t/2 + pi)...
    # Hits circle again at e^{i(2t + pi)} = -e^{i 2t}!
    # Envelope of chord from e^{it} to -e^{i 2t} is: z(t) = (2 e^{it} - e^{i 2t}) / 3!!
    q_card = np.array([(2 * np.cos(t) - np.cos(2 * t)) / 3.0, (2 * np.sin(t) - np.sin(2 * t)) / 3.0])
    card_ray_err = max(card_ray_err, ray_dist_to_point(P, d_ref, q_card))

    # Modular 2x chord from e^{it} to e^{i 2t}: envelope is (2 e^{it} + e^{i 2t}) / 3 (same cardioid reflected x -> -x!)
    P2 = np.array([np.cos(2 * t), np.sin(2 * t)])
    cd = P2 - P
    if np.linalg.norm(cd) > 1e-6:
        cd /= np.linalg.norm(cd)
        q_m2 = np.array([(2 * np.cos(t) + np.cos(2 * t)) / 3.0, (2 * np.sin(t) + np.sin(2 * t)) / 3.0])
        card_mod2_err = max(card_mod2_err, ray_dist_to_point(P, cd, q_m2))

# ============================================================
# 2. EXACT FRESNEL DIFFRACTION & ARAGO-POISSON SPOT (BABINET)
# ============================================================
def U_pinhole(xi, F):
    # U_pin(xi, F) = -2*pi*i*F * exp(i*pi*F*xi^2) * integral_0^1 u * J0(2*pi*F*xi*u) * exp(i*pi*F*u^2) du
    pref = -2.0j * np.pi * F * np.exp(1j * np.pi * F * (xi ** 2))
    re_int, _ = quad(lambda u: u * j0(2.0 * np.pi * F * xi * u) * np.cos(np.pi * F * u * u), 0.0, 1.0, limit=200)
    im_int, _ = quad(lambda u: u * j0(2.0 * np.pi * F * xi * u) * np.sin(np.pi * F * u * u), 0.0, 1.0, limit=200)
    return pref * (re_int + 1j * im_int)

def I_pinhole(xi, F):
    u = U_pinhole(xi, F)
    return float(abs(u) ** 2)

def I_arago_disk(xi, F):
    # Exact Babinet's principle for plane-wave illumination: U_disk = 1 - U_pinhole
    u = 1.0 - U_pinhole(xi, F)
    return float(abs(u) ** 2)

# Check Pinhole on-axis intensity across F = 1, 2, 3, 4
pinhole_axis = {f"F={F}": round(I_pinhole(0.0, float(F)), 8) for F in [1, 2, 3, 4]}

# Check Arago-Poisson spot at F = 3.5: blazing 1.000 at xi=0 inside a dark shadow!
F_arago = 3.5
arago_center = I_arago_disk(0.0, F_arago)
# Find minimum dark shadow intensity inside geometric shadow (0.05 < xi < 0.85)
xis_shadow = np.linspace(0.08, 0.85, 40)
shadow_Is = [I_arago_disk(float(x), F_arago) for x in xis_shadow]
arago_min_shadow = min(shadow_Is)
arago_mean_shadow = float(np.mean(shadow_Is))

out = {
    "caustics_max_tangency_err": {
        "nephroid_parallel_rays": float(f"{neph_ray_err:.3e}"),
        "nephroid_modular_3x": float(f"{neph_mod3_err:.3e}"),
        "cardioid_rim_source": float(f"{card_ray_err:.3e}"),
        "cardioid_modular_2x": float(f"{card_mod2_err:.3e}"),
    },
    "fresnel_pinhole_center_I": pinhole_axis,
    "arago_poisson_spot_F3.5": {
        "center_spot_I_over_I0": round(arago_center, 8),
        "min_dark_shadow_I_over_I0": round(arago_min_shadow, 5),
        "mean_shadow_I_over_I0": round(arago_mean_shadow, 4),
        "spot_to_dark_contrast": round(arago_center / max(1e-9, arago_min_shadow), 1),
    },
}
print(json.dumps(out, indent=2))

# Checks that can fail
import shutil, subprocess
from pathlib import Path

# A line is tangent to a curve at a point only if it passes through it AND runs along the curve there.
def tangent_error(curve, line, ts):
    worst = 0.0
    for t in ts:
        h = 1e-6
        q, dq = curve(t), (curve(t + h) - curve(t - h)) / (2 * h)
        p0, d = line(t)
        d = d / np.linalg.norm(d)
        if np.linalg.norm(dq) < 1e-2:      # cusp: direction undefined
            continue
        worst = max(worst, ray_dist_to_point(p0, d, q), abs(dq[0] * d[1] - dq[1] * d[0]) / np.linalg.norm(dq))
    return worst

e = lambda a: np.array([np.cos(a), np.sin(a)])
grid = np.linspace(-1.2, 1.2, 97) + 0.003
cases = {
    "nephroid, reflected rays": (lambda t: (3 * e(t) - e(3 * t)) / 4, lambda t: (e(t), np.array([-np.cos(2 * t), -np.sin(2 * t)]))),
    "cardioid, reflected rays": (lambda t: (2 * e(t) - e(2 * t)) / 3, lambda t: (e(t), -e(2 * t) - e(t))),
}
for m in (2, 3, 5):
    cases[f"{m}k chords"] = (lambda t, m=m: (m * e(t) + e(m * t)) / (m + 1), lambda t, m=m: (e(t), e(m * t) - e(t)))
for name, (curve, line) in cases.items():
    err = tangent_error(curve, line, grid)
    print(f"tangency {name}: {err:.1e}")
    assert err < 1e-6, name
# the test can fail: the curve for m = 3 is not touched by the chords of m = 2
assert tangent_error(cases["3k chords"][0], cases["2k chords"][1], grid) > 0.1

def shadow_stats(F):
    xi = np.linspace(0.0, 0.85, 1701)
    I = np.array([I_arago_disk(float(x), F) for x in xi])
    return float(np.sum(I * xi) / np.sum(xi)), float(I[xi > 0.08].min())
mean35, dark35 = shadow_stats(3.5)
print(f"F=3.5 shadow: area mean {mean35:.4f}, darkest {dark35:.4f}")
assert abs(mean35 - 0.085) < 0.002 and 11 < 1 / mean35 < 13
assert dark35 < 0.004, "a 40-point grid misses the dark ring: do not quote a contrast from it"
for F in np.arange(0.5, 6.01, 0.25):
    assert abs(I_arago_disk(0.0, float(F)) - 1) < 1e-7
    assert abs(I_pinhole(0.0, float(F)) - 4 * np.sin(np.pi * F / 2) ** 2) < 1e-7

page = (Path(__file__).resolve().parent.parent / "labs" / "caustic_arago_viz.html").read_text()
assert "(exact!)" not in page and "Center = 1.00 I₀" not in page
if shutil.which("node"):
    js = page[page.index("function besselJ0"):page.index("let fresMode")] + page[page.index("const NU = 400"):page.index("let shadowMean")]
    pts = [(x, F, m) for x in (0.0, 0.3, 0.8, 1.2) for F in (0.5, 3.5, 4.3, 6.0) for m in ("disk", "pin")]
    js += f"console.log(JSON.stringify({json.dumps(pts)}.map(p => radialIntensity(...p))));"
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    for (x, F, m), val in zip(pts, got):
        ref = I_arago_disk(x, F) if m == "disk" else I_pinhole(x, F)
        assert abs(val - ref) < 2e-4, (x, F, m, val, ref)
    print("page diffraction integral agrees with scipy")
else:
    print("node not found: page code not checked")
print("Lab #24 checks passed")

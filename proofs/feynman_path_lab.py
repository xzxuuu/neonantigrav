import json
import math
import numpy as np

# ============================================================
# 1. FEYNMAN PATH INTEGRAL: STATIONARY ACTION & CORNU SPIRAL
#    Sum paths through midpoint y in [-6, 6] with action S(y) = (pi/2)*y^2 / hbar
#    Exact integral over R: sqrt(hbar) * (1 + i) = sqrt(2*hbar) * exp(i*pi/4)
# ============================================================
hbar_tests = []
for hbar in [1.0, 0.25, 0.0625]:
    ys = np.linspace(-8.0, 8.0, 40000)
    dy = ys[1] - ys[0]
    phases = np.exp(1j * (0.5 * math.pi * ys * ys) / hbar)
    amp = np.sum(phases) * dy
    exact = math.sqrt(hbar) * (1.0 + 1.0j)
    # Fraction of total path amplitude contributed by tiny window |y| <= sqrt(hbar) around classical path y=0
    core_mask = np.abs(ys) <= 1.2 * math.sqrt(hbar)
    core_amp = np.sum(phases[core_mask]) * dy
    hbar_tests.append({
        "hbar": hbar,
        "fresnel_amp_abs": round(float(abs(amp)), 5),
        "exact_sqrt_2hbar": round(float(abs(exact)), 5),
        "phase_deg": round(math.degrees(math.atan2(amp.imag, amp.real)), 3),
        "exact_phase_deg": 45.0,
        "classical_window_width": round(2.4 * math.sqrt(hbar), 4),
        "core_amplitude_ratio": round(float(abs(core_amp) / abs(exact)), 4)
    })

# ============================================================
# 2. QUANTUM DOUBLE-SLIT COMPLEMENTARITY: D^2 + V^2 = 1
#    Slit 1 -> |psi_1> |d_1>, Slit 2 -> |psi_2> |d_2>
#    Detector overlap <d_1|d_2> = cos(phi) in [0, 1]
#    Intensity I(x) = I0 * env(x) * [1 + |<d_1|d_2>| * cos(k * d * x)]
#    Distinguishability D = sqrt(1 - |<d_1|d_2>|^2) = sin(phi)
#    Fringe Visibility  V = |<d_1|d_2>| = cos(phi)
# ============================================================
comp_checks = []
xs = np.linspace(-3.0, 3.0, 2000)
for deg in [0, 30, 45, 60, 90]:
    phi = math.radians(deg)
    overlap = math.cos(phi)
    # Build the two detector states, entangle them with the slits and trace the detector out
    d1 = np.array([1.0, 0.0])
    d2 = np.array([math.cos(phi), math.sin(phi)])
    joint = np.stack([d1, d2]) / math.sqrt(2.0)  # rows: slit, columns: detector
    rho_slit = joint @ joint.conj().T
    I_central = 1.0 + 2.0 * np.real(rho_slit[0, 1] * np.exp(1j * 8.0 * xs))  # central envelope ~ 1
    I_max = float(np.max(I_central))
    I_min = float(np.min(I_central))
    V = (I_max - I_min) / (I_max + I_min)
    # Distinguishability: trace distance between the two detector states
    diff = np.outer(d1, d1) - np.outer(d2, d2)
    D = float(0.5 * np.sum(np.abs(np.linalg.eigvalsh(diff))))
    assert abs(D * D + V * V - 1.0) < 1e-4 and abs(V - abs(overlap)) < 1e-4
    comp_checks.append({
        "detector_angle_deg": deg,
        "visibility_V": round(V, 6),
        "distinguishability_D": round(D, 6),
        "D2_plus_V2": round(D * D + V * V, 8)
    })

print(json.dumps({
    "feynman_stationary_phase": hbar_tests,
    "complementarity_circle": comp_checks
}, indent=2))

print("Lab #11 checks passed")

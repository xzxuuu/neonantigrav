"""
Verification lab for Island 5 (Cosmology & General Relativity Waves):
1. GW150914 Binary Black-Hole Inspiral (m1=36 Msun, m2=29 Msun):
   - Chirp mass and leading-order time to merger from 35 Hz (0.19 s source frame), ISCO frequency
   - Transverse-traceless strain: displacement h/2, so the ring area is 1 - h^2/4
2. Cosmic Microwave Background (CMB) Sound Horizon & Acoustic Peaks (Planck LCDM):
   - Exact integral for sound horizon r_s and comoving angular distance D_M(z*=1090) -> theta_* ~ 0.0104 rad, l_A ~ 302
   - Baryon loading in the idealised oscillator only (not a spectrum)
"""
import json
import numpy as np
from scipy.integrate import quad

# ============================================================
# 1. GW150914 EXACT SI QUADRUPOLE INSPIRAL
# ============================================================
G = 6.67430e-11
c = 2.99792458e8
M_SUN = 1.98847e30

m1 = 36.0 * M_SUN
m2 = 29.0 * M_SUN
M_tot = m1 + m2
M_chirp = ((m1 * m2) ** 0.6) / (M_tot ** 0.2)
M_chirp_sun = M_chirp / M_SUN

# Characteristic gravitational time G*Mc/c^3
t_Mc = G * M_chirp / (c ** 3)
f0 = 35.0  # LIGO band entry frequency (Hz)
# Exact Peters-Mathews quadrupole time to coalescence from f0:
tau_35Hz = (5.0 / 256.0) * (t_Mc ** (-5.0 / 3.0)) * ((np.pi * f0) ** (-8.0 / 3.0))
# Schwarzschild ISCO GW frequency f_GW = 2 * f_orb = c^3 / (6^(3/2) * pi * G * M_tot)
f_isco = (c ** 3) / ((6.0 ** 1.5) * np.pi * G * M_tot)

# Verify exact transverse-traceless quadrupole ring strain (trace=0, area ratio = 1 - h^2)
h_amp = 0.25
H_plus = 0.5 * np.array([[h_amp, 0.0], [0.0, -h_amp]])      # displacement = (h/2) x
H_cross = 0.5 * np.array([[0.0, h_amp], [h_amp, 0.0]])
trace_plus = float(np.trace(H_plus))
det_plus = float(np.linalg.det(np.eye(2) + H_plus))
det_cross = float(np.linalg.det(np.eye(2) + H_cross))

# ============================================================
# 2. CMB SOUND HORIZON & ACOUSTIC SCALE (PLANCK 2018 LCDM)
# ============================================================
H0 = 67.4  # km/s/Mpc
h = H0 / 100.0
Omega_b = 0.0224 / (h ** 2)
Omega_m = 0.315
Omega_L = 1.0 - Omega_m
# Radiation density: photons (T_CMB = 2.7255 K) + 3.046 massless neutrinos
Omega_gamma = 2.4728e-5 / (h ** 2)
Omega_r = Omega_gamma * (1.0 + 0.2271 * 3.046)
z_star = 1089.9

c_km_s = c / 1000.0

def H_of_z(z):
    return H0 * np.sqrt(Omega_r * ((1.0 + z) ** 4) + Omega_m * ((1.0 + z) ** 3) + Omega_L)

def R_baryon(z, ob_h2=0.0224):
    # R_b(z) = 3 * rho_b / (4 * rho_gamma) = 31500 * (Omega_b h^2) * (T/2.7)^-4 / (1 + z)
    return 3.0 * (ob_h2 / (h ** 2)) / (4.0 * Omega_gamma * (1.0 + z))

def c_s_over_c(z, ob_h2=0.0224):
    return 1.0 / np.sqrt(3.0 * (1.0 + R_baryon(z, ob_h2)))

# Comoving sound horizon r_s = integral_{z_*}^inf (c_s(z) / H(z)) dz  [Mpc]
r_s, _ = quad(lambda z: (c_km_s * c_s_over_c(z)) / H_of_z(z), z_star, 1e7, limit=200)
# Comoving angular diameter distance D_M(z_*) = integral_0^{z_*} (c / H(z)) dz  [Mpc]
D_M, _ = quad(lambda z: c_km_s / H_of_z(z), 0.0, z_star, limit=200)

theta_star_rad = r_s / D_M
l_A = np.pi / theta_star_rad
# Effective 1st peak position (Hu et al. 2001 phase shift phi_1 ~ 0.267 -> l_1 = l_A * (1 - phi_1))
l_1_est = l_A * (1.0 - 0.267)

# Idealised tight-coupling oscillator (constant potential, no damping or projection):
# compression (odd) over rarefaction (even) power = (1 + 6 R_b)^2. Real spectra show far less contrast.
baryon_ratios = {}
for ob_h2 in [0.010, 0.0224, 0.040]:
    Rb = R_baryon(z_star, ob_h2)
    baryon_ratios[f"Ob_h2_{ob_h2}"] = {
        "R_b_at_recomb": round(Rb, 4),
        "cs_over_c": round(c_s_over_c(z_star, ob_h2), 4),
        "idealised_odd_over_even_power": round((1.0 + 6.0 * Rb) ** 2, 2),
    }

out = {
    "gw150914": {
        "m1_m2_Msun": [36.0, 29.0],
        "chirp_mass_Msun": round(M_chirp_sun, 4),
        "time_from_35Hz_to_merger_sec": round(tau_35Hz, 4),
        "f_ISCO_Hz": round(f_isco, 2),
        "tt_strain_trace": trace_plus,
        "ring_area_ratio_plus_vs_exact": [round(det_plus, 6), round(1.0 - h_amp ** 2 / 4.0, 6)],
        "ring_area_ratio_cross_vs_exact": [round(det_cross, 6), round(1.0 - h_amp ** 2 / 4.0, 6)],
    },
    "cmb_planck_lcdm": {
        "z_recombination": z_star,
        "sound_horizon_r_s_Mpc": round(r_s, 2),
        "comoving_distance_D_M_Mpc": round(D_M, 1),
        "angular_scale_100_theta_star": round(100.0 * theta_star_rad, 4),
        "planck_2018_100_theta_star": 1.0411,
        "acoustic_spacing_l_A": round(l_A, 2),
        "first_peak_l1_est": round(l_1_est, 1),
        "baryon_loading_asymmetry": baryon_ratios,
    },
}
print(json.dumps(out, indent=2))

# Checks that can fail
import shutil, subprocess
from pathlib import Path

assert abs(M_chirp_sun - 28.1) < 0.05 and abs(tau_35Hz - 0.19) < 0.002
tau_det = tau_35Hz * 1.09 ** (-5.0 / 3.0)
assert abs(tau_det - 0.165) < 0.002, tau_det
assert abs(det_plus - (1 - h_amp ** 2 / 4)) < 1e-12 and abs(det_cross - (1 - h_amp ** 2 / 4)) < 1e-12
assert abs(100 * theta_star_rad - 1.0411) < 0.002, "ruler agrees with Planck to 0.2%"

PEAKS = [(220.6, 5733), (538.1, 2586), (809.8, 2518)]     # Planck 2018 results I, TT peaks
page = (Path(__file__).resolve().parent.parent / "labs" / "gw_cmb_viz.html").read_text()
assert "const PLANCK_PEAKS = [[220.6, 5733], [538.1, 2586], [809.8, 2518]]" in page
for n, (l, _) in enumerate(PEAKS, 1):
    miss = (n - 0.267) * l_A / l - 1
    print(f"peak {n}: ruler line {(n - 0.267) * l_A:.0f}, measured {l}, off {100 * miss:+.1f}%")
    assert abs(miss) < 0.035
assert "evalCMB" not in page, "the hand-tuned spectrum must stay out"
if shutil.which("node"):
    js = page[page.index("const HUB = 0.674"):page.index("const cmbCanvas")]
    js += "console.log(JSON.stringify([[0.0224,0],[0.0224,-0.1],[0.04,0.1]].map(a=>ruler(...a))));"
    flat, closed, opened = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert abs(flat["lA"] - l_A) < 0.1, (flat["lA"], l_A)
    assert abs(flat["R"] - R_baryon(z_star)) < 1e-6
    assert closed["lA"] < 0.9 * flat["lA"] and opened["lA"] > 1.1 * flat["lA"], "curvature moves the ruler"
    left = page[page.index("const M1 = 36"):page.index("const NW = 900")]
    left += "console.log(JSON.stringify([MC_SOURCE,MC_DET,TAU0,T_MERGE,freqAt(0),freqAt(T_MERGE-1e-9),freqAt(T_MERGE+1e-9),freqAt(T_END)]));"
    mcs, mcd, tau0, tm, f0_, fa, fb, fend = json.loads(subprocess.run(["node", "-e", left], capture_output=True, text=True, check=True).stdout)
    assert abs(mcs - M_chirp_sun) < 0.01 and abs(tau0 - tau_det) < 0.001
    assert abs(f0_ - 35) < 1e-6 and abs(fa - fb) < 0.01 and 230 < fend <= 251, "no jump in the drawn frequency"
    print("page ruler and waveform agree with the script")
else:
    print("node not found: page code not checked")
print("Lab #25 checks passed")

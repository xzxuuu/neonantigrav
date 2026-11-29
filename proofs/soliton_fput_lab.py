"""
Verification lab for Nonlinear Integrability:
1. KdV 2-soliton collision (integrating-factor pseudo-spectral RK4, numerical):
   - drift of the invariants I1, I2, I3 (I1 is kept by construction: no term touches the k = 0 mode)
   - post-collision amplitudes and the analytic two-soliton phase shifts
2. Fermi-Pasta-Ulam-Tsingou (FPUT-alpha) chain of 16 masses:
   - Symplectic Velocity-Verlet energy conservation
   - Mode-1 depletion and its return (over 97% for alpha = 0.25, amplitude 3)
"""
import json
import numpy as np

# ============================================================
# 1. KdV 2-SOLITON COLLISION (u_t + 6 u u_x + u_xxx = 0)
# ============================================================
N_K = 256
L_K = 44.0
dx_K = L_K / N_K
x_K = np.linspace(0.0, L_K, N_K, endpoint=False)
k_K = 2.0 * np.pi * np.fft.fftfreq(N_K, d=dx_K)
ik_K = 1j * k_K
# 2/3-rule dealiasing mask for quadratic nonlinearity
dealias = np.abs(k_K) < (2.0 / 3.0) * np.max(np.abs(k_K))

def sech(z):
    return 1.0 / np.cosh(np.clip(z, -40.0, 40.0))

def soliton(x, x0, c):
    # Periodic wrap distance
    d = ((x - x0 + 0.5 * L_K) % L_K) - 0.5 * L_K
    return 0.5 * c * (sech(0.5 * np.sqrt(c) * d) ** 2)

c1, x1_0 = 2.0, 10.0
c2, x2_0 = 0.65, 20.0
u = soliton(x_K, x1_0, c1) + soliton(x_K, x2_0, c2)

def kdv_invariants(u_arr):
    u_hat = np.fft.fft(u_arr)
    ux = np.real(np.fft.ifft(ik_K * u_hat))
    I1 = float(np.sum(u_arr) * dx_K)
    I2 = float(np.sum(u_arr ** 2) * dx_K)
    I3 = float(np.sum(2.0 * (u_arr ** 3) - ux ** 2) * dx_K)
    return I1, I2, I3

I1_0, I2_0, I3_0 = kdv_invariants(u)

# Integrating-factor RK4: v_hat = exp(-i k^3 t) u_hat -> exact linear dispersion!
dt_K = 0.008
T_K = 15.0
steps_K = int(round(T_K / dt_K))
E_half = np.exp(1j * (k_K ** 3) * (0.5 * dt_K))
E_full = np.exp(1j * (k_K ** 3) * dt_K)

def nl_hat(u_hat):
    u_phys = np.real(np.fft.ifft(u_hat))
    return -3.0 * ik_K * np.fft.fft(u_phys * u_phys) * dealias

u_hat = np.fft.fft(u)
for _ in range(steps_K):
    k1 = nl_hat(u_hat)
    k2 = nl_hat(E_half * (u_hat + 0.5 * dt_K * k1))
    k3 = nl_hat(E_half * u_hat + 0.5 * dt_K * k2)
    k4 = nl_hat(E_full * u_hat + dt_K * E_half * k3)
    u_hat = E_full * u_hat + (dt_K / 6.0) * (E_full * k1 + 2.0 * E_half * (k2 + k3) + k4)

u_final = np.real(np.fft.ifft(u_hat))
I1_f, I2_f, I3_f = kdv_invariants(u_final)

# Locate the two post-collision peaks with parabolic sub-grid refinement
def find_peak_near(arr, x_guess, half_win=4.0):
    d = ((x_K - x_guess + 0.5 * L_K) % L_K) - 0.5 * L_K
    mask = np.abs(d) < half_win
    idxs = np.where(mask)[0]
    im = idxs[np.argmax(arr[idxs])]
    y_m1, y_0, y_p1 = arr[(im - 1) % N_K], arr[im], arr[(im + 1) % N_K]
    delta = 0.5 * (y_m1 - y_p1) / (y_m1 - 2.0 * y_0 + y_p1)
    x_peak = (x_K[im] + delta * dx_K) % L_K
    amp = float(y_0 - 0.25 * (y_m1 - y_p1) * delta)
    return float(x_peak), amp

x1_free = (x1_0 + c1 * T_K) % L_K
x2_free = (x2_0 + c2 * T_K) % L_K
# Exact Hirota phase shifts
log_fac = np.log((np.sqrt(c1) + np.sqrt(c2)) / (np.sqrt(c1) - np.sqrt(c2)))
dx1_exact = +2.0 / np.sqrt(c1) * log_fac
dx2_exact = -2.0 / np.sqrt(c2) * log_fac

x1_act, amp1_act = find_peak_near(u_final, (x1_free + dx1_exact) % L_K)
x2_act, amp2_act = find_peak_near(u_final, (x2_free + dx2_exact) % L_K)
dx1_meas = ((x1_act - x1_free + 0.5 * L_K) % L_K) - 0.5 * L_K
dx2_meas = ((x2_act - x2_free + 0.5 * L_K) % L_K) - 0.5 * L_K

# ============================================================
# 2. 1955 FPUT-ALPHA NONLINEAR CHAIN (N=16, alpha=0.25, A=3.0)
# ============================================================
N_F = 16
alpha = 0.25
amp_F = 3.0
j_idx = np.arange(1, N_F + 1, dtype=np.float64)
q = amp_F * np.sin(np.pi * j_idx / (N_F + 1))
p = np.zeros(N_F, dtype=np.float64)

# Normal mode projection matrix (DST-I orthogonal basis)
m_idx = np.arange(1, N_F + 1, dtype=np.float64)[:, None]
S = np.sqrt(2.0 / (N_F + 1)) * np.sin(np.pi * m_idx * j_idx[None, :] / (N_F + 1))
omega_m = 2.0 * np.sin(0.5 * np.pi * np.arange(1, N_F + 1) / (N_F + 1))

def fput_accel_and_E(q_arr, p_arr):
    q_pad = np.zeros(N_F + 2)
    q_pad[1:-1] = q_arr
    d_right = q_pad[2:] - q_pad[1:-1]
    d_left = q_pad[1:-1] - q_pad[:-2]
    acc = (d_right - d_left) + alpha * (d_right ** 2 - d_left ** 2)
    d_all = np.diff(q_pad)
    E_tot = float(0.5 * np.sum(p_arr ** 2) + 0.5 * np.sum(d_all ** 2) + (alpha / 3.0) * np.sum(d_all ** 3))
    return acc, E_tot

def mode_energies(q_arr, p_arr):
    Q = S @ q_arr
    P = S @ p_arr
    return 0.5 * (P ** 2 + (omega_m * Q) ** 2)

acc, E0_fput = fput_accel_and_E(q, p)
dt_F = 0.05
steps_F = 26000  # t up to 1300
max_E_rel_err = 0.0
min_mode1_frac = 1.0
t_at_min1 = 0.0
peak_rec_frac = 0.0
t_at_rec = 0.0
mode2_max = 0.0

for step in range(1, steps_F + 1):
    p += 0.5 * dt_F * acc
    q += dt_F * p
    acc, _ = fput_accel_and_E(q, p)
    p += 0.5 * dt_F * acc
    t_now = step * dt_F
    if step % 40 == 0:
        _, E_now = fput_accel_and_E(q, p)
        rel_err = abs(E_now - E0_fput) / E0_fput
        if rel_err > max_E_rel_err:
            max_E_rel_err = rel_err
        Em = mode_energies(q, p)
        tot = float(np.sum(Em))
        f1 = float(Em[0] / tot)
        f2 = float(Em[1] / tot)
        if f2 > mode2_max:
            mode2_max = f2
        if f1 < min_mode1_frac:
            min_mode1_frac = f1
            t_at_min1 = t_now
        if t_now > 450.0 and f1 > peak_rec_frac:
            peak_rec_frac = f1
            t_at_rec = t_now

out = {
    "kdv_2soliton": {
        "c1_amp_before_after": [round(0.5 * c1, 5), round(amp1_act, 5)],
        "c2_amp_before_after": [round(0.5 * c2, 5), round(amp2_act, 5)],
        "phase_shift_1_exact_vs_meas": [round(float(dx1_exact), 4), round(float(dx1_meas), 4)],
        "phase_shift_2_exact_vs_meas": [round(float(dx2_exact), 4), round(float(dx2_meas), 4)],
        "I1_rel_drift": float(f"{abs(I1_f - I1_0) / abs(I1_0):.3e}"),
        "I2_rel_drift": float(f"{abs(I2_f - I2_0) / abs(I2_0):.3e}"),
        "I3_rel_drift": float(f"{abs(I3_f - I3_0) / abs(I3_0):.3e}"),
    },
    "fput_alpha_chain": {
        "N": N_F,
        "alpha": alpha,
        "max_energy_rel_drift": float(f"{max_E_rel_err:.3e}"),
        "mode1_min_frac": round(min_mode1_frac, 4),
        "mode2_max_frac": round(mode2_max, 4),
        "t_at_mode1_min": round(t_at_min1, 2),
        "mode1_recurrence_peak_frac": round(peak_rec_frac, 4),
        "t_at_recurrence": round(t_at_rec, 2),
    },
}
print(json.dumps(out, indent=2))

# ============================================================
# Checks that can fail
# ============================================================
import shutil
import subprocess
from pathlib import Path

k = out["kdv_2soliton"]
for before, after in (k["c1_amp_before_after"], k["c2_amp_before_after"]):
    assert abs(after / before - 1) < 0.01
for exact, measured in (k["phase_shift_1_exact_vs_meas"], k["phase_shift_2_exact_vs_meas"]):
    assert abs(exact - measured) < 0.05
assert k["I2_rel_drift"] < 1e-3
f = out["fput_alpha_chain"]
assert f["max_energy_rel_drift"] < 1e-2 and f["mode1_min_frac"] < 0.1 and f["mode1_recurrence_peak_frac"] > 0.97

page = (Path(__file__).resolve().parent.parent / "labs" / "soliton_fput_viz.html").read_text()
if shutil.which("node"):
    cut = lambda a, b: page[page.index(a):page.index(b)]
    js = "\n".join([
        "const updateKdVUI0 = 0;",
        cut("  const NK = ", "  const kdvCanvas"),
        cut("  // Exact two-soliton phase shift", "  function updateKdVUI"),
        cut("  const NF = 16;", "  const fputCanvas"),
        cut("  // Run the chain with the current alpha", "  function updateFputUI"),
        r"""
        const out = { shift: SHIFT_TALL };
        initKdV('2sol'); stepKdV(Math.round(15 / dtK));
        out.lead = tallShift(); out.peak = Math.max(...uPhys);
        // the cosine preset against the same run with a step three times smaller
        initKdV('cos'); stepKdV(Math.round(40 / dtK)); const coarse = uPhys.slice();
        initKdV('cos'); dtK /= 3; buildExpFactors(); stepKdV(Math.round(40 / dtK));
        out.cosError = Math.max(...coarse.map((v, i) => Math.abs(v - uPhys[i])));
        out.fput = {};
        for (const a of [0, 0.1, 0.25, 0.34]) { alphaF = a; out.fput[a] = recurrenceSummary(); }
        console.log(JSON.stringify(out));
        """]).replace("updateKdVUI();", "")
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert abs(got["shift"] - k["phase_shift_1_exact_vs_meas"][0]) < 1e-3
    assert abs(got["lead"] - got["shift"]) < 0.05 and abs(got["peak"] - 1.0) < 0.01
    assert got["cosError"] < 0.05
    r = got["fput"]
    assert r["0"]["low"] > 0.995
    assert abs(r["0.25"]["low"] - f["mode1_min_frac"]) < 0.01
    assert abs(r["0.25"]["back"] - f["mode1_recurrence_peak_frac"]) < 0.01
    assert r["0.1"]["back"] < 0.7                       # much weaker return inside the window at this alpha
    assert all(0 <= x["low"] <= 1.05 and 0 <= x["back"] <= 1.05 for x in r.values())
    print(json.dumps({"page_tall_lead_t15": round(got["lead"], 3), "formula": round(got["shift"], 3),
                      "page_cosine_error_t40": round(got["cosError"], 4),
                      "page_fput": {a: {q: round(v, 3) for q, v in x.items()} for a, x in r.items()}}))
else:
    print("node not found: page code not run")

print("Lab #31 checks passed")

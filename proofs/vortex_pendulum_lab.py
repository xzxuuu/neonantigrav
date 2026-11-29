import json
import math
import numpy as np

# ============================================================
# 1. EXACT 2D PSEUDO-SPECTRAL NAVIER-STOKES VORTEX MERGER (64x64 FFT)
#    dw/dt + u . grad(w) = nu * lap(w),  lap(psi) = -w,  u = (dpsi/dy, -dpsi/dx)
#    Verify: Two same-sign Gaussian vortices merge into ONE giant ⊙
#            (Inverse Energy Cascade: mean wavenumber <k> drops!)
# ============================================================
N = 64
L = 2.0 * math.pi
xs = np.linspace(0, L, N, endpoint=False)
X, Y = np.meshgrid(xs, xs)
kx = np.fft.fftfreq(N, d=L / N) * 2.0 * math.pi
ky = np.fft.fftfreq(N, d=L / N) * 2.0 * math.pi
KX, KY = np.meshgrid(kx, ky)
K2 = KX * KX + KY * KY
K2_safe = np.where(K2 == 0, 1.0, K2)
K_mag = np.sqrt(K2)
# 2/3 dealiasing mask
kmax = (N // 3) * (2.0 * math.pi / L)
dealias = (np.abs(KX) < kmax) & (np.abs(KY) < kmax)

# Two same-sign Gaussian vortices separated by d = 1.55 (below critical merger ratio!)
cx, cy = math.pi, math.pi
r1_sq = (X - (cx - 0.78)) ** 2 + (Y - cy) ** 2
r2_sq = (X - (cx + 0.78)) ** 2 + (Y - cy) ** 2
w = 6.0 * np.exp(-r1_sq / 0.22) + 6.0 * np.exp(-r2_sq / 0.22)
w -= np.mean(w)  # zero net circulation in periodic box

nu = 0.0025
dt = 0.02

def ns_rhs(w_hat):
    psi_hat = w_hat / K2_safe
    psi_hat[0, 0] = 0.0
    u = np.fft.ifft2(1j * KY * psi_hat).real
    v = np.fft.ifft2(-1j * KX * psi_hat).real
    wx = np.fft.ifft2(1j * KX * w_hat).real
    wy = np.fft.ifft2(1j * KY * w_hat).real
    adv = u * wx + v * wy
    adv_hat = np.fft.fft2(adv) * dealias
    return -adv_hat - nu * K2 * w_hat

def fluid_diagnostics(w_hat):
    psi_hat = w_hat / K2_safe
    psi_hat[0, 0] = 0.0
    u_hat = 1j * KY * psi_hat
    v_hat = -1j * KX * psi_hat
    E_spec = 0.5 * (np.abs(u_hat) ** 2 + np.abs(v_hat) ** 2) / (N ** 4)
    E = float(np.sum(E_spec))
    Z = 0.5 * float(np.sum(np.abs(w_hat) ** 2) / (N ** 4))  # enstrophy
    k_mean = float(np.sum(K_mag * E_spec) / max(E, 1e-12))
    return E, Z, k_mean

w_hat = np.fft.fft2(w)
E_init, Z_init, k_init = fluid_diagnostics(w_hat)
for _ in range(280):
    k1 = ns_rhs(w_hat)
    k2 = ns_rhs(w_hat + 0.5 * dt * k1)
    k3 = ns_rhs(w_hat + 0.5 * dt * k2)
    k4 = ns_rhs(w_hat + dt * k3)
    w_hat += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

E_fin, Z_fin, k_fin = fluid_diagnostics(w_hat)
w_fin = np.fft.ifft2(w_hat).real
# Check center vorticity: starts near 0 between the two vortices, spikes high when merged into 1 ⊙!
w_center_init = float(w[N // 2, N // 2])
w_center_fin = float(w_fin[N // 2, N // 2])

# ============================================================
# 2. EXACT LAGRANGIAN DOUBLE PENDULUM (T^2 = S^1 x S^1 PHASE SPACE)
#    m1 = m2 = l1 = l2 = 1, g = 9.81
# ============================================================
g_acc = 9.81

def dp_deriv(s):
    t1, t2, w1, w2 = s
    d = t1 - t2
    cd, sd = math.cos(d), math.sin(d)
    den = 2.0 - cd * cd
    a1 = (-g_acc * (2.0 * math.sin(t1) - math.sin(t2) * cd)
          - sd * (w2 * w2 + w1 * w1 * cd)) / den
    a2 = (sd * (2.0 * w1 * w1 + 2.0 * g_acc * math.cos(t1) + w2 * w2 * cd)) / den
    return np.array([w1, w2, a1, a2])

def dp_energy(s):
    t1, t2, w1, w2 = s
    T = w1 * w1 + 0.5 * w2 * w2 + w1 * w2 * math.cos(t1 - t2)
    V = -g_acc * (2.0 * math.cos(t1) + math.cos(t2))
    return T + V

def run_dp_twins(th1_0, th2_0, T_tot=14.0, dt=0.005):
    sA = np.array([th1_0, th2_0, 0.0, 0.0], dtype=np.float64)
    sB = np.array([th1_0 + 0.001, th2_0, 0.0, 0.0], dtype=np.float64)
    E0 = dp_energy(sA)
    max_dE = 0.0
    div_time = None
    max_sep = 0.0
    steps = int(T_tot / dt)
    for k in range(1, steps + 1):
        for s in (sA, sB):
            k1 = dp_deriv(s)
            k2 = dp_deriv(s + 0.5 * dt * k1)
            k3 = dp_deriv(s + 0.5 * dt * k2)
            k4 = dp_deriv(s + dt * k3)
            s += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        max_dE = max(max_dE, abs(dp_energy(sA) - E0))
        sep = math.hypot(sA[0] - sB[0], sA[1] - sB[1])
        if sep > max_sep:
            max_sep = sep
        if div_time is None and sep > 1.0:
            div_time = round(k * dt, 3)
    return round(max_dE, 9), round(max_sep, 4), div_time

e_reg, sep_reg, t_reg = run_dp_twins(0.25, 0.25)
e_cha, sep_cha, t_cha = run_dp_twins(2.25, 2.40)

print(json.dumps({
    "navier_stokes_vortex_merger": {
        "center_vorticity_before_merge": round(w_center_init, 3),
        "center_vorticity_after_merge": round(w_center_fin, 3),
        "mean_k_before": round(k_init, 4),
        "mean_k_after_inverse_cascade": round(k_fin, 4),
        "energy_retained_pct": round(100.0 * E_fin / E_init, 2),
        "enstrophy_dissipated_pct": round(100.0 * (1.0 - Z_fin / Z_init), 2)
    },
    "double_pendulum_low_energy_regular": {"max_dE": e_reg, "max_twin_sep_rad": sep_reg, "div_time_s": t_reg},
    "double_pendulum_high_energy_chaos": {"max_dE": e_cha, "max_twin_sep_rad": sep_cha, "div_time_s": t_cha}
}, indent=2))

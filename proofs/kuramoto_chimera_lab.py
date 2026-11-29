import json
import math
import numpy as np

# ============================================================
# 1. EXACT KURAMOTO PHASE TRANSITION (N = 300, Lorentzian gamma = 1)
#    Exact Ott-Antonsen analytical threshold: K_c = 2 * gamma = 2.0
#    Exact order parameter: R(K) = sqrt(1 - 2/K) for K > 2, else 0
# ============================================================
rng = np.random.default_rng(2026)
N = 300
gamma = 1.0
# Deterministic quantile sampling of Cauchy/Lorentzian g(w) = (gamma/pi)/(w^2 + gamma^2)
# avoids heavy-tail finite-sample jitter and nails the exact continuum limit!
u = (np.arange(N) + 0.5) / N
omegas = gamma * np.tan(math.pi * (u - 0.5))
omegas = np.clip(omegas, -25.0, 25.0)

Ks = [0.4, 0.8, 1.2, 1.6, 1.9, 2.1, 2.3, 2.6, 3.0, 3.5, 4.0, 4.8]
R_sim = []
R_exact = []

for K in Ks:
    th = rng.uniform(0.0, 2.0 * math.pi, size=N)
    dt = 0.04
    # Integrate via RK2 (midpoint) using O(N) mean-field form:
    # dtheta_j/dt = omega_j + K * R * sin(Psi - theta_j)
    def rhs(theta):
        Z = np.mean(np.exp(1j * theta))
        return omegas + K * (Z.imag * np.cos(theta) - Z.real * np.sin(theta))

    # Burn-in
    for _ in range(450):
        k1 = rhs(th)
        k2 = rhs(th + 0.5 * dt * k1)
        th = (th + dt * k2) % (2.0 * math.pi)
    # Sample steady-state order parameter R
    rs = []
    for _ in range(150):
        k1 = rhs(th)
        k2 = rhs(th + 0.5 * dt * k1)
        th = (th + dt * k2) % (2.0 * math.pi)
        rs.append(abs(np.mean(np.exp(1j * th))))
    R_sim.append(round(float(np.mean(rs)), 4))
    R_exact.append(round(math.sqrt(1.0 - 2.0 / K) if K > 2.0 else 0.0, 4))

# ============================================================
# 2. CHIMERA STATE ON IDENTICAL OSCILLATORS (Abrams & Strogatz 2004)
#    N = 128 identical oscillators, cosine kernel G(x) = (1 + A cos x)/(2pi),
#    phase lag alpha = 1.457 (just below pi/2 = 1.571!)
# ============================================================
M = 128
A = 0.995
alpha = 1.457
xs = np.linspace(-math.pi, math.pi, M, endpoint=False)
# Kernel matrix G_jk = (1 + A cos(x_j - x_k)) / M
G_mat = (1.0 + A * np.cos(xs[:, None] - xs[None, :])) / M

# Classic asymmetric initial condition seeding a Chimera (half smooth, half random)
th_c = 6.0 * np.exp(-0.76 * (xs ** 2)) * (rng.random(M) - 0.5)
dt_c = 0.05

def rhs_chimera(theta):
    # -sum_k G_jk sin(theta_j - theta_k + alpha)
    # Expand via complex field W_j = sum_k G_jk exp(i * theta_k)
    W = G_mat @ np.exp(1j * theta)
    # Im( exp(-i*(theta + alpha)) * W ) = -Im( exp(i*(theta - theta_k + alpha)) )
    return np.imag(W * np.exp(-1j * (theta + alpha)))

for _ in range(1600):
    k1 = rhs_chimera(th_c)
    k2 = rhs_chimera(th_c + 0.5 * dt_c * k1)
    th_c = (th_c + dt_c * k2) % (2.0 * math.pi)

# Compute local order parameter R_local(j) over a small neighborhood of width 7
R_loc = []
for j in range(M):
    idxs = [(j + d) % M for d in range(-3, 4)]
    R_loc.append(float(abs(np.mean(np.exp(1j * th_c[idxs])))))
R_loc = np.array(R_loc)

print(json.dumps({
    "kuramoto_Kc_exact": 2.0,
    "Ks": Ks,
    "R_simulated": R_sim,
    "R_exact_Ott_Antonsen": R_exact,
    "rms_fit_error": round(float(np.sqrt(np.mean((np.array(R_sim) - np.array(R_exact)) ** 2))), 4),
    "chimera_R_local_max_coherent": round(float(np.max(R_loc)), 4),
    "chimera_R_local_min_chaotic": round(float(np.min(R_loc)), 4),
    "chimera_coexistence_gap": round(float(np.max(R_loc) - np.min(R_loc)), 4)
}, indent=2))

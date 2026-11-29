"""
Verification lab for:
1. Quantum Double-Well Tunneling (exact spectral diagonalization + split-operator FFT propagation)
2. Wigner Phase-Space Quasiprobability W(x, p) & Negativity Volume (Fock |n> and Decohering Cat states)
"""
import json
import math
import numpy as np
from scipy.special import eval_laguerre, eval_hermite, factorial

# ============================================================
# 1. DOUBLE-WELL QUANTUM TUNNELING (hbar = m = 1)
# ============================================================
def solve_double_well(V0=4.0, a=1.55, eps=0.0, N=256, L=12.0):
    dx = L / N
    x = np.linspace(-L / 2, L / 2, N, endpoint=False)
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)

    V = V0 * ((x / a) ** 2 - 1.0) ** 2 + eps * x

    # Exact spectral Hamiltonian matrix in position basis using FFT kinetic operator
    # T_ij = (1/N) sum_k (k^2/2) exp(i k (x_i - x_j))
    F = np.fft.fft(np.eye(N), axis=0)
    T = np.real(np.fft.ifft((0.5 * k[:, None] ** 2) * F, axis=0))
    H = T + np.diag(V)
    evals, evecs = np.linalg.eigh(H)
    # Normalize continuous wavefunctions: sum |psi|^2 dx = 1
    evecs = evecs / np.sqrt(dx)
    return x, dx, k, V, evals, evecs

# Check exponential WKB suppression across barrier heights V0
splitting_table = []
for V0_test in [2.5, 4.0, 5.5, 7.0]:
    x, dx, k, V, evals, evecs = solve_double_well(V0=V0_test, a=1.55, eps=0.0)
    dE = float(evals[1] - evals[0])
    splitting_table.append({
        "V0": V0_test,
        "E0": round(float(evals[0]), 6),
        "E1": round(float(evals[1]), 6),
        "dE": float(f"{dE:.6e}"),
        "T_half": round(float(np.pi / dE), 4),
        "below_barrier": bool(evals[1] < V0_test),
    })

# Detailed split-operator FFT propagation at V0 = 4.0, symmetric vs detuned
def propagate_tunneling(V0=4.0, a=1.55, eps=0.0, n_steps=1600):
    x, dx, k, V, evals, evecs = solve_double_well(V0=V0, a=a, eps=eps)
    # Construct left-localized state from symmetric V0=4.0 lowest doublet so both runs start identical!
    _, _, _, _, evals_sym, evecs_sym = solve_double_well(V0=V0, a=a, eps=0.0)
    p0 = evecs_sym[:, 0].copy()
    p1 = evecs_sym[:, 1].copy()
    # Fix sign so p0 + p1 is localized on the left (x < 0)
    if p0[len(x) // 4] < 0:
        p0 = -p0
    if p1[len(x) // 4] < 0:
        p1 = -p1
    psi = (p0 + p1) / np.sqrt(2.0)
    psi = psi.astype(np.complex128)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2) * dx)

    dE_sym = evals_sym[1] - evals_sym[0]
    T_half = np.pi / dE_sym
    dt = (1.25 * T_half) / n_steps

    expV_half = np.exp(-0.5j * V * dt)
    expT = np.exp(-0.5j * (k ** 2) * dt)

    max_norm_err = 0.0
    max_P_right = 0.0
    t_at_max_R = 0.0
    P_right_init = float(np.sum(np.abs(psi[x > 0]) ** 2) * dx)

    for step in range(1, n_steps + 1):
        psi = expV_half * psi
        psi = np.fft.ifft(expT * np.fft.fft(psi))
        psi = expV_half * psi
        norm_err = abs(float(np.sum(np.abs(psi) ** 2) * dx) - 1.0)
        if norm_err > max_norm_err:
            max_norm_err = norm_err
        pr = float(np.sum(np.abs(psi[x > 0]) ** 2) * dx)
        if pr > max_P_right:
            max_P_right = pr
            t_at_max_R = step * dt

    E_expect = float(np.real(
        np.sum(np.conj(psi) * (V * psi)) * dx
        + np.sum(np.abs(np.fft.fft(psi)) ** 2 * (0.5 * k ** 2)) * (dx / len(x))
    ))
    return {
        "eps": eps,
        "E_expect": round(E_expect, 6),
        "V_barrier": V0,
        "T_half_exact": round(float(T_half), 4),
        "t_at_max_R": round(float(t_at_max_R), 4),
        "P_right_init": round(P_right_init, 6),
        "max_P_right": round(max_P_right, 6),
        "max_norm_err": float(f"{max_norm_err:.3e}"),
    }

def page_run(eps, V0=4.0, a=1.55, N=128, L=10.4, dt=0.045, t_end=60.0):
    """The run the page actually shows: a Gaussian packet in the left well, same grid and step."""
    dx = L / N
    x = -L / 2 + dx * np.arange(N)
    k = 2 * np.pi * np.fft.fftfreq(N, d=dx)
    V = V0 * ((x / a) ** 2 - 1) ** 2 + eps * x
    psi = np.exp(-0.5 * (math.sqrt(8 * V0) / a) * (x + a) ** 2).astype(np.complex128)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2) * dx)
    spec = np.abs(np.fft.fft(psi)) ** 2
    mean_e = float(np.sum(V * np.abs(psi) ** 2) * dx + np.sum(0.5 * k ** 2 * spec) / np.sum(spec))
    half, kin = np.exp(-0.5j * V * dt), np.exp(-0.5j * k ** 2 * dt)
    best = 0.0
    for _ in range(int(t_end / dt)):
        psi = half * np.fft.ifft(kin * np.fft.fft(half * psi))
        best = max(best, float(np.sum(np.abs(psi[x >= 0]) ** 2) * dx))
    return {"mean_energy": round(mean_e, 3), "max_P_right": round(best, 4)}


page_sym, page_tilted = page_run(0.0), page_run(0.25)
sym_run = propagate_tunneling(V0=4.0, a=1.55, eps=0.0)
detuned_run = propagate_tunneling(V0=4.0, a=1.55, eps=0.25)

# ============================================================
# 2. WIGNER PHASE-SPACE FUNCTION W(x, p) & NEGATIVITY VOLUME
# ============================================================
# Grid for 2D quadrature
M = 401
lim = 7.0
g = np.linspace(-lim, lim, M)
dg = g[1] - g[0]
X, P = np.meshgrid(g, g)
R2 = X ** 2 + P ** 2

fock_results = []
for n in range(4):
    W = ((-1) ** n / np.pi) * np.exp(-R2) * eval_laguerre(n, 2.0 * R2)
    norm = float(np.sum(W) * dg * dg)
    neg_vol = float(np.sum(np.abs(W)) * dg * dg - 1.0)
    W0 = float(W[M // 2, M // 2])
    # Cross-check W_n(x,p) against direct numerical Wigner integral of Hermite-Gaussian psi_n(x)
    y = np.linspace(-6.0, 6.0, 401)
    dy = y[1] - y[0]
    def psi_fock(q):
        c = 1.0 / np.sqrt((2 ** n) * factorial(n) * np.sqrt(np.pi))
        return c * np.exp(-0.5 * q ** 2) * eval_hermite(n, q)
    # Check at (x=0.35, p=0.45)
    xt, pt = 0.35, 0.45
    W_direct = float(np.real((1.0 / np.pi) * np.sum(np.conj(psi_fock(xt + y)) * psi_fock(xt - y) * np.exp(2j * pt * y)) * dy))
    W_analytic = float(((-1) ** n / np.pi) * np.exp(-(xt ** 2 + pt ** 2)) * eval_laguerre(n, 2.0 * (xt ** 2 + pt ** 2)))
    fock_results.append({
        "n": n,
        "norm": round(norm, 8),
        "W_origin": round(W0, 6),
        "negativity": round(neg_vol, 6),
        "direct_vs_analytic_err": float(f"{abs(W_direct - W_analytic):.3e}"),
    })

# Analytic check for Fock |1>: integral |W_1| - 1 = 4*exp(-1/2) - 2
fock1_exact_neg = float(4.0 * np.exp(-0.5) - 2.0)

# Decohering Schrödinger Cat State |alpha> + | -alpha> (hbar = 1, x0 = sqrt(2)*alpha)
def cat_wigner_stats(alpha=2.0, visibility=1.0):
    x0 = np.sqrt(2.0) * alpha
    # Normalized density matrix: rho = (|a><a| + |-a><-a| + v(|a><-a| + |-a><a|)) / (2*(1 + v*exp(-2*alpha^2)))
    denom = 2.0 * np.pi * (1.0 + visibility * np.exp(-2.0 * alpha ** 2))
    W = (
        np.exp(-((X - x0) ** 2 + P ** 2))
        + np.exp(-((X + x0) ** 2 + P ** 2))
        + 2.0 * visibility * np.exp(-(X ** 2 + P ** 2)) * np.cos(2.0 * x0 * P)
    ) / denom
    norm = float(np.sum(W) * dg * dg)
    neg_vol = float(np.sum(np.abs(W)) * dg * dg - 1.0)
    min_W = float(np.min(W))
    # Verify exact purity Tr(rho^2) = 2*pi * integral W^2 dx dp
    purity = float(2.0 * np.pi * np.sum(W ** 2) * dg * dg)
    return {
        "alpha": alpha,
        "visibility": visibility,
        "norm": round(norm, 8),
        "negativity": round(neg_vol, 6),
        "min_W": round(min_W, 6),
        "purity": round(purity, 6),
    }

cat_results = [
    cat_wigner_stats(alpha=2.0, visibility=1.0),
    cat_wigner_stats(alpha=2.0, visibility=0.5),
    cat_wigner_stats(alpha=2.0, visibility=0.0),
]

out = {
    "double_well_splittings": splitting_table,
    "tunneling_symmetric": sym_run,
    "tunneling_detuned": detuned_run,
    "fock_wigner": fock_results,
    "fock1_exact_4e_half_minus_2": round(fock1_exact_neg, 6),
    "cat_decoherence": cat_results,
}
print(json.dumps(out, indent=2))

print("Page's own start state:", page_sym, "tilted:", page_tilted)
# Checks that can fail
assert 0.98 < page_sym["max_P_right"] < 0.995 and page_tilted["max_P_right"] < 0.07
assert page_sym["mean_energy"] < 4.0 and abs(page_sym["mean_energy"] - 1.86) < 0.03
assert sym_run["max_P_right"] > 0.99 and detuned_run["max_P_right"] < 0.03
assert sym_run["max_norm_err"] < 1e-9
print("Lab #12 checks passed")

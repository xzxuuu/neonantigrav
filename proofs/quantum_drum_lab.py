import json
import math
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import eigsh
from scipy.special import jn_zeros

# ============================================================
# 1. EXACT 2D SCHRÖDINGER / HELMHOLTZ EIGENMODES ON:
#    (A) Unit Disk Drum (⊙, Integrable -> Bessel zeros + Poisson!)
#    (B) Sinai Quarter-Billiard (Square minus Disk ⊙, Chaotic -> GOE!)
# ============================================================
def solve_2d_drum(mask, h, k_eigs=110):
    ny, nx = mask.shape
    idx_map = -np.ones((ny, nx), dtype=np.int32)
    pts = np.argwhere(mask)
    n_pts = len(pts)
    for k, (y, x) in enumerate(pts):
        idx_map[y, x] = k

    A = lil_matrix((n_pts, n_pts), dtype=np.float64)
    inv_h2 = 1.0 / (h * h)
    for k, (y, x) in enumerate(pts):
        A[k, k] = 4.0 * inv_h2
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny_, nx_ = y + dy, x + dx
            if 0 <= ny_ < ny and 0 <= nx_ < nx:
                nb = idx_map[ny_, nx_]
                if nb >= 0:
                    A[k, nb] = -inv_h2

    evals, _ = eigsh(A.tocsr(), k=k_eigs, sigma=0.0, which="LM")
    return np.sort(evals)

# (A) Circular Drum (radius R = 1.0, quarter symmetry to desymmetrize!)
# Desymmetrizing into 1/8 wedge or 1/4 quadrant removes trivial rotational degeneracies
# while testing pure integrable vs chaotic spacing!
# Better: exact analytical Bessel zeros j_{m,n}^2 for m = 0..40, n = 1..20 (desymmetrized m >= 0)!
bessel_eigs = []
for m in range(0, 45):
    zs = jn_zeros(m, 25)
    for z in zs:
        bessel_eigs.append(float(z * z))
bessel_eigs = np.sort(np.array(bessel_eigs))[:350]
# Weyl smooth law for disk: N(E) ~ (Area / 4pi) E - (Perim / 4pi) sqrt(E)
# Desymmetrized (m>=0, single cosine parity): half the m>0 states => Area_eff = pi/2
E_b = bessel_eigs[20:]
sp_bessel = np.diff(E_b)
# Local unfolding via smooth moving average of spacing
win = 15
smooth_b = np.convolve(sp_bessel, np.ones(win) / win, mode="same")
u_sp_bessel = sp_bessel[10:-10] / smooth_b[10:-10]
u_sp_bessel /= np.mean(u_sp_bessel)

# (B) Desymmetrized Sinai Billiard (1/8 wedge: 0 < y < x < 1, outside radius r0 = 0.42!)
# Using 1/8 fundamental domain removes ALL geometric mirror symmetries so pure GOE emerges!
N_grid = 84
h = 1.0 / (N_grid + 1)
xs = (np.arange(1, N_grid + 1)) * h
ys = (np.arange(1, N_grid + 1)) * h
XX, YY = np.meshgrid(xs, ys)
r0 = 0.42
sinai_mask = (YY < XX) & ((XX * XX + YY * YY) > r0 * r0)
sinai_evals = solve_2d_drum(sinai_mask, h, k_eigs=150)

# Unfold Sinai eigenvalues (skip lowest 15 to avoid boundary transient)
E_s = sinai_evals[15:]
sp_sinai = np.diff(E_s)
smooth_s = np.convolve(sp_sinai, np.ones(11) / 11.0, mode="same")
u_sp_sinai = sp_sinai[6:-6] / smooth_s[6:-6]
u_sp_sinai /= np.mean(u_sp_sinai)

# Compare repulsion fraction P(s < 0.25) and mean spacing ratio <r>
# Exact analytical <r> = mean(min(s_n, s_{n+1}) / max(s_n, s_{n+1})):
#   Poisson: 2 ln(2) - 1 = 0.3863
#   GOE:     4 - 2*sqrt(3) ≈ 0.5359 (actually ~0.5307 exact)
def mean_r_ratio(evals):
    s = np.diff(evals)
    r = np.minimum(s[:-1], s[1:]) / np.maximum(s[:-1], s[1:])
    return float(np.mean(r))

# Also verify exact Bessel zeros table for our interactive Chladni drum (m = 0..7, n = 1..5)
bessel_table = {}
for m in range(8):
    bessel_table[str(m)] = [round(float(z), 5) for z in jn_zeros(m, 5)]

summary = {
    "disk_lowest_5_bessel_E": [round(float(x), 4) for x in bessel_eigs[:5]],
    "disk_integrable_P_s_lt_0_25": round(float(np.mean(u_sp_bessel < 0.25)), 4),
    "sinai_chaotic_P_s_lt_0_25": round(float(np.mean(u_sp_sinai < 0.25)), 4),
    "disk_mean_r_ratio_Poisson_0_386": round(mean_r_ratio(E_b), 4),
    "sinai_mean_r_ratio_GOE_0_531": round(mean_r_ratio(E_s), 4),
    "sinai_n_grid_pts": int(np.sum(sinai_mask)),
    "bessel_zeros_m0_to_7": bessel_table
}
print(json.dumps(summary, indent=2))

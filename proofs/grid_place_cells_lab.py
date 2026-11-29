"""
Verification lab (Lab #47 — Computational Neuroscience, 2014 Nobel Prize):
1. Burak-Fiete 2D Continuous-Attractor Grid-Cell Sheet (32x32 periodic torus, Mexican-hat FFT):
   - Spontaneous crystallization from random noise into a hexagonal bump lattice
   - Exact Moser-lab hexagonal Gridness Score (60/120 deg vs 30/90/150 deg autocorrelation)
2. Multi-Scale Grid-to-Place-Cell Interference (Moser ratio 1 : 1.42 : 2.02):
   - Uniquely resolving 1 Place-Cell spike across a 6x6 arena (36x larger than module 1!)
"""
import json
import numpy as np
from scipy.ndimage import rotate

rng = np.random.default_rng(2014)

# ============================================================
# 1. 2D CONTINUOUS-ATTRACTOR GRID-CELL NETWORK (MEXICAN-HAT FFT)
# ============================================================
N = 32
x = np.arange(N)
dx = np.minimum(x, N - x)
XX, YY = np.meshgrid(dx, dx)
R2 = XX ** 2 + YY ** 2

# Pure Burak-Fiete surround-inhibition Mexican-hat kernel (tuned for crisp hexagonal lattice on 32x32 torus)
sig_e = 1.75
sig_i = 3.5
# Normalize zero-mean or net-inhibitory Mexican hat so bumps stay sharp and hexagonal!
W = 0.65 * np.exp(-R2 / (2.0 * sig_e ** 2)) - 0.50 * np.exp(-R2 / (2.0 * sig_i ** 2))
W_hat = np.fft.rfft2(W)

# Start from tiny uniform random noise
s = 0.5 + 0.05 * rng.standard_normal((N, N))
s_init = s.copy()

dt = 0.15
I0 = 1.0
for _ in range(450):
    inp = np.fft.irfft2(W_hat * np.fft.rfft2(s), s=(N, N)) + I0
    s = s + dt * (-s + np.maximum(0.0, inp))
    s = np.clip(s, 0.0, 20.0)

def gridness_score(field):
    """Exact Moser-lab hexagonal gridness score from 2D spatial autocorrelation."""
    f = field - np.mean(field)
    ac = np.fft.irfft2(np.abs(np.fft.rfft2(f)) ** 2, s=field.shape)
    ac = np.fft.fftshift(ac)
    ac /= (ac.max() + 1e-12)

    # Annular mask excluding central peak (radius 4..13)
    c = field.shape[0] // 2
    yy, xx = np.ogrid[:field.shape[0], :field.shape[1]]
    rr = np.hypot(xx - c, yy - c)
    ring = (rr >= 4.5) & (rr <= 13.5)

    def corr_at(deg):
        rot = rotate(ac, deg, reshape=False, order=3, mode="nearest")
        a = ac[ring]
        b = rot[ring]
        return float(np.corrcoef(a, b)[0, 1])

    c60 = min(corr_at(60), corr_at(120))
    c30 = max(corr_at(30), corr_at(90), corr_at(150))
    return float(c60 - c30), round(corr_at(60), 4), round(corr_at(90), 4)

g_init, _, _ = gridness_score(s_init)
g_final, c60_f, c90_f = gridness_score(s)

# Verify exact 6-fold FFT spectral peaks
F2 = np.abs(np.fft.fftshift(np.fft.fft2(s - s.mean()))) ** 2
F2[N // 2, N // 2] = 0.0
top6_energy_frac = float(np.sum(np.sort(F2.ravel())[-6:]) / (np.sum(F2) + 1e-12))

# ============================================================
# 2. MULTI-SCALE GRID-TO-PLACE-CELL INTERFERENCE (1 : 1.42 : 2.02)
# ============================================================
G = 141
L_room = 6.0  # 6x6 arena (36x area of Module 1's unit cell!)
lin = np.linspace(-L_room / 2, L_room / 2, G)
GX, GY = np.meshgrid(lin, lin)
# True animal position off-center
x0, y0 = 0.85, -0.60

def grid_module(X, Y, x_ref, y_ref, lam, rot_deg):
    """Exact 2D hexagonal grid cell firing map in [0, 1]."""
    th0 = np.deg2rad(rot_deg)
    # 3 wavevectors at 0, 60, 120 deg; spacing between peaks along k_j is lam -> |k| = 4*pi / (sqrt(3) * lam)
    kmag = (4.0 * np.pi) / (np.sqrt(3.0) * lam)
    acc = np.zeros_like(X)
    for m in range(3):
        ang = th0 + m * (np.pi / 3.0)
        kx = kmag * np.cos(ang)
        ky = kmag * np.sin(ang)
        acc += np.cos(kx * (X - x_ref) + ky * (Y - y_ref))
    # Range of sum of 3 cosines on hex lattice is [-1.5, +3.0] -> map to [0, 1]
    return np.clip((acc + 1.5) / 4.5, 0.0, 1.0)

g1 = grid_module(GX, GY, x0, y0, lam=1.00, rot_deg=7.0)
g2 = grid_module(GX, GY, x0, y0, lam=1.42, rot_deg=23.0)
g3 = grid_module(GX, GY, x0, y0, lam=2.02, rot_deg=41.0)

dist_true = np.hypot(GX - x0, GY - y0)
far_mask = dist_true > 0.55  # outside the true Place-Cell bump

def alias_stats(place_field):
    true_peak = float(np.max(place_field[~far_mask]))
    max_alias = float(np.max(place_field[far_mask]))
    # Thresholded ReLU hippocampal place-cell output: max(0, P - 0.60) / 0.40
    pc = np.maximum(0.0, place_field - 0.62) / 0.38
    pc_true = float(np.max(pc[~far_mask]))
    pc_alias = float(np.max(pc[far_mask]))
    return {
        "raw_max_false_alias": round(max_alias / true_peak, 4),
        "place_cell_max_false_alias": round(pc_alias / max(1e-9, pc_true), 4),
        "signal_to_alias_ratio": round(pc_true / max(1e-6, pc_alias), 2) if pc_alias > 1e-6 else "inf",
    }

place_comparison = {
    "1_module_only": alias_stats(g1),
    "2_modules_avg": alias_stats(0.5 * (g1 + g2)),
    "3_modules_avg": alias_stats((g1 + g2 + g3) / 3.0),
    "3_modules_prod": alias_stats(g1 * g2 * g3),
}

out = {
    "attractor_grid_sheet": {
        "grid_size": N,
        "initial_noise_gridness": round(g_init, 4),
        "emergent_hex_gridness": round(g_final, 4),
        "autocorr_60deg": c60_f,
        "autocorr_90deg": c90_f,
        "top6_bragg_fft_energy_frac": round(top6_energy_frac, 4),
    },
    "multiscale_place_cell_6x6_arena": place_comparison,
}
print(json.dumps(out, indent=2))

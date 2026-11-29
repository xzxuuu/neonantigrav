import json
import math
import sys
import numpy as np

# ------------------------------------------------------------
# 1. Compute 900 Riemann zeta zeros above t = 100 from the Riemann-Siegel
#    formula with one correction term. Against mpmath the error is below 1e-3
#    (worst at the low end, about 5e-5 typically); checked at the end of this file
# ------------------------------------------------------------
def riemann_siegel_Z(t):
    theta = (
        0.5 * t * math.log(t / (2.0 * math.pi))
        - 0.5 * t
        - math.pi / 8.0
        + 1.0 / (48.0 * t)
        + 7.0 / (5760.0 * t**3)
    )
    a = math.sqrt(t / (2.0 * math.pi))
    N = int(math.floor(a))
    p = a - N
    s = 0.0
    for n in range(1, N + 1):
        s += math.cos(theta - t * math.log(n)) / math.sqrt(n)
    denom = math.cos(2.0 * math.pi * p)
    if abs(denom) < 1e-9:
        c0 = 0.3826834323650898 if p < 0.5 else -0.3826834323650898
    else:
        c0 = math.cos(2.0 * math.pi * (p * p - p - 1.0 / 16.0)) / denom
    rem = ((-1) ** (N - 1)) * (a ** -0.5) * c0
    return 2.0 * s + rem

def find_zeta_zeros(t_start=100.0, count=900):
    zeros = []
    t = t_start
    dt = 0.08
    prev_z = riemann_siegel_Z(t)
    while len(zeros) < count:
        t_next = t + dt
        curr_z = riemann_siegel_Z(t_next)
        if prev_z * curr_z < 0.0:
            lo, hi = t, t_next
            zlo = prev_z
            for _ in range(36):
                mid = 0.5 * (lo + hi)
                zmid = riemann_siegel_Z(mid)
                if zlo * zmid <= 0.0:
                    hi = mid
                else:
                    lo = mid
                    zlo = zmid
            zeros.append(0.5 * (lo + hi))
        t = t_next
        prev_z = curr_z
    return np.array(zeros)

zeros = find_zeta_zeros(t_start=100.0, count=900)

# Unfold via Riemann-von Mangoldt smooth counting function
unfolded_zeta = (zeros / (2.0 * math.pi)) * np.log(zeros / (2.0 * math.pi * math.e)) + 7.0 / 8.0
zeta_spacings = np.diff(unfolded_zeta)
zeta_spacings = zeta_spacings / np.mean(zeta_spacings)

# ------------------------------------------------------------
# 2. Generate GUE Random Matrices (Black-Hole Quantum Chaos)
# ------------------------------------------------------------
rng = np.random.default_rng(7)
n_mat = 120
n_trials = 80
gue_spacings_all = []
gue_unfolded_spectra = []

for _ in range(n_trials):
    A = rng.normal(size=(n_mat, n_mat)) + 1j * rng.normal(size=(n_mat, n_mat))
    H = (A + A.conj().T) / (2.0 * math.sqrt(2.0 * n_mat))
    evals = np.linalg.eigvalsh(H)
    R = math.sqrt(2.0)
    bulk = evals[(evals > -0.75 * R) & (evals < 0.75 * R)]
    u = n_mat * (0.5 + (bulk * np.sqrt(R * R - bulk * bulk) + R * R * np.arcsin(bulk / R)) / (math.pi * R * R))
    gue_unfolded_spectra.append(u)
    sp = np.diff(u)
    gue_spacings_all.append(sp / np.mean(sp))

gue_spacings = np.concatenate(gue_spacings_all)
poisson_spacings = rng.exponential(scale=1.0, size=len(gue_spacings))

# ------------------------------------------------------------
# 3. Connected Spectral Form Factor K(tau): Black-Hole Wormhole Ramp!
# ------------------------------------------------------------
taus = np.linspace(0.05, 1.85, 72)

def compute_sff_blocks(unfolded_seq, block_size=60, step=10):
    sff_acc = np.zeros_like(taus)
    count = 0
    sigma = 0.25 * block_size
    Z_disc = math.sqrt(2.0 * math.pi) * sigma * np.exp(-2.0 * (math.pi * sigma * taus) ** 2)
    for start in range(0, len(unfolded_seq) - block_size, step):
        seg = unfolded_seq[start : start + block_size]
        seg = seg - np.mean(seg)
        w = np.exp(-0.5 * (seg / sigma) ** 2)
        w_norm = np.sum(w ** 2)
        phases = np.exp(-1j * 2.0 * math.pi * np.outer(taus, seg))
        Z = phases @ w
        sff_acc += (np.abs(Z - Z_disc) ** 2) / w_norm
        count += 1
    return sff_acc / max(1, count)

sff_zeta = compute_sff_blocks(unfolded_zeta, block_size=64, step=6)

sff_gue_acc = np.zeros_like(taus)
for u in gue_unfolded_spectra:
    sff_gue_acc += compute_sff_blocks(u, block_size=64, step=16)
sff_gue = sff_gue_acc / len(gue_unfolded_spectra)

# Poisson connected SFF (flat = 1, no ramp!)
sff_poiss_acc = np.zeros_like(taus)
for _ in range(60):
    p_seq = np.cumsum(rng.exponential(1.0, size=100))
    sff_poiss_acc += compute_sff_blocks(p_seq, block_size=64, step=20)
sff_poiss = sff_poiss_acc / 60.0

sff_exact = np.minimum(taus, 1.0)

# Histograms
bins = np.linspace(0.0, 2.8, 22)
bin_centers = 0.5 * (bins[:-1] + bins[1:])
hist_zeta, _ = np.histogram(zeta_spacings, bins=bins, density=True)
hist_gue, _ = np.histogram(gue_spacings, bins=bins, density=True)
wigner_gue = (32.0 / (math.pi ** 2)) * (bin_centers ** 2) * np.exp(-4.0 * (bin_centers ** 2) / math.pi)
poisson_pdf = np.exp(-bin_centers)

# ------------------------------------------------------------
# 4. Exact Poincare <-> Inverse Poincare Isometry + Sarkar H^2 Tree
# ------------------------------------------------------------
z = 0.37 + 0.52j
dz = 0.13 - 0.09j
w = 1.0 / z
dw = -dz / (z * z)
ds2_int = 4.0 * (abs(dz) ** 2) / ((1.0 - abs(z) ** 2) ** 2)
ds2_ext = 4.0 * (abs(dw) ** 2) / ((abs(w) ** 2 - 1.0) ** 2)
isometry_rel_err = abs(ds2_int - ds2_ext) / ds2_int

# Depth-6 binary tree (127 nodes): Euclidean 2D MDS vs Sarkar Hyperbolic H^2
depth = 6
n_nodes = (1 << (depth + 1)) - 1
adj = [[] for _ in range(n_nodes)]
for i in range(n_nodes):
    l, r = 2 * i + 1, 2 * i + 2
    if l < n_nodes:
        adj[i].append(l); adj[l].append(i)
    if r < n_nodes:
        adj[i].append(r); adj[r].append(i)

D_tree = np.zeros((n_nodes, n_nodes))
for src in range(n_nodes):
    dist = [-1] * n_nodes
    dist[src] = 0
    q = [src]
    for u in q:
        for v in adj[u]:
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                q.append(v)
    D_tree[src] = dist

# Optimal Classical MDS in Euclidean R^2
D2 = D_tree ** 2
J = np.eye(n_nodes) - np.ones((n_nodes, n_nodes)) / n_nodes
B = -0.5 * J @ D2 @ J
eigvals, eigvecs = np.linalg.eigh(B)
idx = np.argsort(eigvals)[::-1][:2]
euc_pts = eigvecs[:, idx] * np.sqrt(np.maximum(eigvals[idx], 0.0))
D_euc = np.linalg.norm(euc_pts[:, None, :] - euc_pts[None, :, :], axis=-1)

# Sarkar's Hyperbolic Embedding on Poincare Disk -> Lorentz Hyperboloid H^2
def mobius_add(u, v):
    # Reflection/translation in Poincare disk mapping 0 -> u
    return (u + v) / (1.0 + np.conj(u) * v)

edge_len = 2.8  # hyperbolic step tau (larger tau -> arbitrarily low distortion!)
r_step = math.tanh(edge_len / 2.0)

poincare_pts = np.zeros(n_nodes, dtype=np.complex128)
# Root at 0; place children via exact hyperbolic isometries
def place_sarkar(u, parent):
    children = [v for v in adj[u] if v != parent]
    if not children:
        return
    if parent == -1:
        # Root children spaced evenly by 2pi/deg
        for k, ch in enumerate(children):
            ang = 2.0 * math.pi * k / len(children)
            poincare_pts[ch] = r_step * np.exp(1j * ang)
            place_sarkar(ch, u)
    else:
        # Move u to origin via Mobius map T(z) = (z - u) / (1 - conj(u)*z)
        z_u = poincare_pts[u]
        z_p = poincare_pts[parent]
        p_at_0 = (z_p - z_u) / (1.0 - np.conj(z_u) * z_p)
        ang_p = np.angle(p_at_0)
        deg = len(children) + 1
        for k, ch in enumerate(children):
            ang = ang_p + 2.0 * math.pi * (k + 1) / deg
            ch_at_0 = r_step * np.exp(1j * ang)
            # Map back from origin to u
            poincare_pts[ch] = (ch_at_0 + z_u) / (1.0 + np.conj(z_u) * ch_at_0)
            place_sarkar(ch, u)

place_sarkar(0, -1)

# Lift Poincare disk points to Lorentz hyperboloid H^2 in R^{2,1}
# x0 = (1 + |z|^2)/(1 - |z|^2), x1 = 2 Re(z)/(1 - |z|^2), x2 = 2 Im(z)/(1 - |z|^2)
abs2 = np.abs(poincare_pts) ** 2
denom = 1.0 - abs2
lor_pts = np.stack([(1.0 + abs2) / denom, 2.0 * poincare_pts.real / denom, 2.0 * poincare_pts.imag / denom], axis=1)
M = np.diag([-1.0, 1.0, 1.0])
inner_L = lor_pts @ M @ lor_pts.T
D_hyp = np.arccosh(np.clip(-inner_L, 1.0, None))

mask = np.triu(np.ones((n_nodes, n_nodes), dtype=bool), k=1)
t_vec = D_tree[mask]
e_vec = D_euc[mask]
h_vec = D_hyp[mask]
e_scale = np.dot(t_vec, e_vec) / np.dot(e_vec, e_vec)
h_scale = np.dot(t_vec, h_vec) / np.dot(h_vec, h_vec)
euc_rel_err = float(np.mean(np.abs(e_scale * e_vec - t_vec) / t_vec))
hyp_rel_err = float(np.mean(np.abs(h_scale * h_vec - t_vec) / t_vec))

summary = {
    "n_zeta_zeros": int(len(zeros)),
    "zeta_range": [round(float(zeros[0]), 3), round(float(zeros[-1]), 3)],
    "repulsion_fraction_s_lt_0_25": {
        "zeta_zeros": round(float(np.mean(zeta_spacings < 0.25)), 4),
        "gue_black_hole": round(float(np.mean(gue_spacings < 0.25)), 4),
        "poisson_random": round(float(np.mean(poisson_spacings < 0.25)), 4),
    },
    "sff_ramp_correlation_zeta_vs_gue": round(float(np.corrcoef(sff_zeta, sff_exact)[0, 1]), 4),
    "poincare_inversion_isometry_error": isometry_rel_err,
    "tree_127_nodes_mean_distortion": {
        "euclidean_R2_optimal_MDS": round(euc_rel_err, 4),
        "lorentz_hyperboloid_H2": round(hyp_rel_err, 4),
    },
    "data": {
        "taus": [round(float(x), 3) for x in taus],
        "sff_zeta": [round(float(x), 4) for x in sff_zeta],
        "sff_gue": [round(float(x), 4) for x in sff_gue],
        "sff_poiss": [round(float(x), 4) for x in sff_poiss],
        "sff_exact": [round(float(x), 4) for x in sff_exact],
        "bin_centers": [round(float(x), 3) for x in bin_centers],
        "hist_zeta": [round(float(x), 4) for x in hist_zeta],
        "hist_gue": [round(float(x), 4) for x in hist_gue],
        "wigner_gue": [round(float(x), 4) for x in wigner_gue],
        "poisson_pdf": [round(float(x), 4) for x in poisson_pdf],
    }
}

if len(sys.argv) > 1:  # optional: python3 circumpunct_lab.py results.json
    with open(sys.argv[1], "w") as f:
        json.dump(summary, f)

print(json.dumps({k: v for k, v in summary.items() if k != "data"}, indent=2))

# ------------------------------------------------------------
# 5. Checks for lab #01 (labs/circumpunct_mirror.html): these can fail
# ------------------------------------------------------------
assert len(zeros) == 900

# (a) w = 1/z carries the disk metric to the exterior-disk metric, at many points.
#     True by construction (the exterior metric is the pull-back); this guards the formulas.
pts = np.sqrt(rng.uniform(0.01, 0.9, 1000)) * np.exp(2j * math.pi * rng.uniform(size=1000))
tangent = np.exp(2j * math.pi * rng.uniform(size=1000))
inner = 2.0 * np.abs(tangent) / (1.0 - np.abs(pts) ** 2)
outer = 2.0 * np.abs(-tangent / pts ** 2) / (np.abs(1.0 / pts) ** 2 - 1.0)
assert float(np.max(np.abs(inner - outer) / inner)) < 1e-12

# (b) The page's unweighted wave -sum cos(gamma_n ln x) over the first 30 zeros:
#     its tallest peaks on [1.4, 24.5] sit at prime powers. One zero is not enough.
FIRST_30 = [
    14.134725, 21.022040, 25.010858, 30.424876, 32.935062, 37.586178,
    40.918719, 43.327073, 48.005151, 49.773832, 52.970321, 56.446248,
    59.347044, 60.831779, 65.112544, 67.079811, 69.546402, 72.067158,
    75.704691, 77.144840, 79.337375, 82.910381, 84.735493, 87.425275,
    88.809111, 92.491899, 94.651344, 95.870634, 98.831194, 101.317851,
]
PRIME_POWERS = [2, 3, 4, 5, 7, 8, 9, 11, 13, 16, 17, 19, 23]


def peak_hits(n_zeros, tol=0.25):
    x = np.linspace(1.4, 24.5, 2001)
    wave = -np.cos(np.outer(FIRST_30[:n_zeros], np.log(x))).sum(axis=0)
    i = np.where((wave[1:-1] > wave[:-2]) & (wave[1:-1] >= wave[2:]))[0] + 1
    tallest = i[np.argsort(-wave[i])][: len(PRIME_POWERS)]
    hits = sum(min(abs(x[j] - q) for q in PRIME_POWERS) <= tol for j in tallest)
    return int(hits), int(len(tallest))


assert peak_hits(30) == (13, 13)
assert peak_hits(1) == (2, 6)
print(f"Lab #01: tallest peaks at prime powers, N=30: {peak_hits(30)}, N=1: {peak_hits(1)}")

# ------------------------------------------------------------
# 6. Checks for lab #02 (labs/circumpunct_lab_viz.html)
# ------------------------------------------------------------
import os
import re

# (a) every array typed into the page equals what this script computes
page = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "labs", "circumpunct_lab_viz.html"), encoding="utf-8").read()
for name, values in summary["data"].items():
    typed = [float(x) for x in re.search(r"\b%s: \[([^\]]*)\]" % name, page).group(1).split(",")]
    assert len(typed) == len(values) and np.allclose(typed, values, atol=5e-4), f"page array {name} differs"

# (b) zeta zeros repel; Poisson levels do not
assert np.mean(zeta_spacings < 0.25) < 0.02 < 0.18 < np.mean(poisson_spacings < 0.25)

# (c) ramp then plateau for zeta zeros and GUE; no ramp for Poisson
for curve in (sff_zeta, sff_gue):
    assert curve[taus < 0.25].mean() < 0.25 and abs(curve[taus > 1.2].mean() - 1.0) < 0.15
assert abs(sff_poiss[taus < 0.25].mean() - 1.0) < 0.2


# (d) the tree: compare with the best flat embedding found for the same error measure,
#     not only with classical MDS, which minimises something else
def flat_fit(start, steps=4000):
    i, j = np.where(mask)
    X, m, v = start.copy(), 0.0, 0.0
    for it in range(1, steps + 1):
        diff = X[i] - X[j]
        e = np.linalg.norm(diff, axis=1) + 1e-12
        g = (np.sign(e - t_vec) / t_vec / len(t_vec))[:, None] * diff / e[:, None]
        grad = np.zeros_like(X)
        np.add.at(grad, i, g)
        np.add.at(grad, j, -g)
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad * grad
        lr = 0.05 * (1 - it / steps) + 0.002
        X = X - lr * (m / (1 - 0.9 ** it)) / (np.sqrt(v / (1 - 0.999 ** it)) + 1e-8)
    e = np.linalg.norm(X[i] - X[j], axis=1)
    scale = np.dot(t_vec, e) / np.dot(e, e)
    return float(np.mean(np.abs(scale * e - t_vec) / t_vec))


flat_err = flat_fit(euc_pts)
assert flat_err < euc_rel_err and hyp_rel_err * 20 < flat_err
print(f"Lab #02: R^2 MDS {euc_rel_err:.4f}, direct fit {flat_err:.4f}, H^2 (edge {edge_len}) {hyp_rel_err:.4f}")

# Lab #01 (c): zero accuracy against an independent source, if mpmath is installed
try:
    import mpmath
except ImportError:
    print("mpmath not installed: zero accuracy NOT checked")
else:
    # zeros[k] is zero number 30 + k (zero #30 is the first above t = 100)
    assert max(abs(FIRST_30[n - 1] - float(mpmath.zetazero(n).imag)) for n in range(1, 31)) < 1e-6
    worst = max(abs(zeros[k] - float(mpmath.zetazero(30 + k).imag)) for k in range(0, 900, 60))
    assert worst < 1e-3
    print(f"Zeros match mpmath: first 30 to 1e-6, sampled Riemann-Siegel to {worst:.1e}")

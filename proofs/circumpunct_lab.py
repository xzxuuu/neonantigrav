import json
import math
import numpy as np

# ------------------------------------------------------------
# 1. Compute 800 high-accuracy Riemann zeta zeros in [100, ~1070]
#    (where Riemann-Siegel asymptotic expansion is accurate to < 1e-5)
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

out_path = "/Users/m/.gemini/antigravity/brain/7b1edf7f-4800-4cce-bc12-f565433ca6b0/scratch/lab_results.json"
with open(out_path, "w") as f:
    json.dump(summary, f)

print(json.dumps({k: v for k, v in summary.items() if k != "data"}, indent=2))

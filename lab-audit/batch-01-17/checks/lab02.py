"""Lab 2 (circumpunct_lab_viz.html). Run from repo root: python3 lab-audit/batch-01-17/checks/lab02.py
Independent of proofs/circumpunct_lab.py: zeros from mpmath, own GUE SFF baselines, own tree embeddings."""
import re, numpy as np, mpmath as mp
from scipy.optimize import least_squares, minimize

page = open('labs/circumpunct_lab_viz.html').read()
def arr(k): return np.array([float(x) for x in re.search(k + r': \[(.*?)\]', page, re.S).group(1).split(',')])
taus, sz, sg, sp_, se = (arr(k) for k in ('taus', 'sff_zeta', 'sff_gue', 'sff_poiss', 'sff_exact'))
r = lambda a, b: np.corrcoef(a, b)[0, 1]
print('page data: r(zeta, min(tau,1))=%.3f  r(zeta, GUE curve)=%.3f  r(GUE, min(tau,1))=%.3f  r(Poisson, min(tau,1))=%.3f' % (r(sz, se), r(sg, sz), r(sg, se), r(sp_, se)))
print('rms |zeta-exact| %.3f, |gue-exact| %.3f' % (np.sqrt(np.mean((sz - se) ** 2)), np.sqrt(np.mean((sg - se) ** 2))))
step = (taus >= 1).astype(float)
print('r of a bare step function with min(tau,1): %.3f ; of sqrt(tau): %.3f' % (r(step, se), r(np.sqrt(taus), se)))

# --- zeta zeros: 900 zeros after t=100, from mpmath
mp.mp.dps = 15
n0 = int(mp.nzeros(100))
gam = np.array([float(mp.zetazero(n0 + 1 + i).imag) for i in range(900)])
print('zeros above 100: first index', n0 + 1, 'range', round(gam[0], 3), round(gam[-1], 3))
u = gam / (2 * np.pi) * np.log(gam / (2 * np.pi * np.e)) + 7 / 8
s = np.diff(u); s /= s.mean()
bins = np.linspace(0, 2.8, 22)
h = np.histogram(s, bins=bins, density=True)[0]
print('max |hist(mpmath zeros) - page hist_zeta| = %.4f' % np.max(np.abs(h - arr('hist_zeta'))))
print('fraction s<0.25: zeta %.4f ; Wigner-surmise value %.4f' % (np.mean(s < 0.25),
      float(mp.quad(lambda x: 32 / mp.pi ** 2 * x * x * mp.exp(-4 * x * x / mp.pi), [0, 0.25]))))
cdf = lambda x: np.array([float(mp.erf(2 * v / mp.sqrt(mp.pi)) - 4 * v / mp.pi * mp.exp(-4 * v * v / mp.pi)) for v in x])
ss = np.sort(s); F = cdf(ss); n = len(ss)
D = max(np.max(np.arange(1, n + 1) / n - F), np.max(F - np.arange(n) / n))
print('KS distance zeta vs Wigner surmise %.4f (5%% critical ~%.4f); var(s)=%.4f vs surmise %.4f' % (D, 1.36 / np.sqrt(n), s.var(), 3 * np.pi / 8 - 1))

# --- depth-6 binary tree, 127 nodes
N = 127
A = np.full((N, N), 1e9); np.fill_diagonal(A, 0)
for i in range(1, N): A[i, (i - 1) // 2] = A[(i - 1) // 2, i] = 1
for k in range(N): A = np.minimum(A, A[:, [k]] + A[[k], :])
iu = np.triu_indices(N, 1); T = A[iu]
J = np.eye(N) - 1 / N
w, V = np.linalg.eigh(-0.5 * J @ (A ** 2) @ J)
X0 = V[:, -2:] * np.sqrt(w[-2:])
def stats(X):
    d = np.linalg.norm(X[iu[0]] - X[iu[1]], axis=1)
    c = d @ T / (d @ d)
    mre = np.mean(np.abs(c * d - T) / T)
    rr = d / T
    return mre, rr.max() / max(rr.min(), 1e-12)
print('classical MDS R^2: mean rel err %.4f, worst-case distortion %.3g' % stats(X0))
# directly minimise relative error in R^2 (what the page's metric actually measures)
best = X0
def res(x, sm):
    X = x.reshape(N, 2); diff = X[iu[0]] - X[iu[1]]
    d = np.sqrt((diff ** 2).sum(1) + 1e-12)
    rel = (d - T) / T
    val = np.sum(np.sqrt(rel ** 2 + sm ** 2))
    gr = (rel / np.sqrt(rel ** 2 + sm ** 2)) / T / d
    G = np.zeros((N, 2)); np.add.at(G, iu[0], gr[:, None] * diff); np.add.at(G, iu[1], -gr[:, None] * diff)
    return val, G.ravel()
rng = np.random.default_rng(0)
bm = stats(X0)[0]
for trial in range(4):
    x = (X0 if trial == 0 else rng.normal(scale=3, size=(N, 2))).ravel()
    for sm in (0.3, 0.1, 0.02):
        x = minimize(res, x, args=(sm,), jac=True, method='L-BFGS-B', options={'maxiter': 1500}).x
    m = stats(x.reshape(N, 2))[0]
    bm = min(bm, m)
print('best R^2 mean rel err found by direct optimisation: %.4f' % bm)

# --- Sarkar embedding: distortion as a function of the hand-chosen edge length
def sarkar(tau):
    z = np.zeros(N, complex); rs = np.tanh(tau / 2)
    for k, c in enumerate((1, 2)): z[c] = rs * np.exp(2j * np.pi * k / 2)
    for p in range(1, 63):
        zu, zp = z[p], z[(p - 1) // 2]
        ap = np.angle((zp - zu) / (1 - np.conj(zu) * zp))
        for k, c in enumerate((2 * p + 1, 2 * p + 2)):
            q = rs * np.exp(1j * (ap + 2 * np.pi * (k + 1) / 3))
            z[c] = (q + zu) / (1 + np.conj(zu) * q)
    a, b = z[iu[0]], z[iu[1]]
    d = 2 * np.arctanh(np.minimum(np.abs((a - b) / (1 - np.conj(a) * b)), 1 - 1e-16))
    c = d @ T / (d @ d)
    rr = d / T
    return np.mean(np.abs(c * d - T) / T), rr.max() / rr.min()
for tau in (0.7, 1.0, 1.5, 2.0, 2.8, 3.5):
    m, wc = sarkar(tau)
    print('Sarkar edge length %.1f: mean rel err %.4f, worst-case distortion %.3f' % (tau, m, wc))

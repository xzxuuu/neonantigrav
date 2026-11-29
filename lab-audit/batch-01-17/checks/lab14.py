"""Lab 14, independent side. Run from repo root:
  node lab-audit/batch-01-17/checks/lab14.js /path/to/dump.json && python3 lab-audit/batch-01-17/checks/lab14.py /path/to/dump.json"""
import json, sys, numpy as np
d = json.load(open(sys.argv[1]))

# page Jacobi eigenvalues vs numpy, at k=0, and how much of each band the single k point misses
from math import gcd
page = {}
for a, e in d['BUTTERFLY']:
    page.setdefault(round(a, 8), []).append(e)
worst = 0; cover = []
for q in range(2, 24):
    for p in range(1, q):
        if gcd(p, q) != 1: continue
        def H(k):
            M = np.zeros((q, q), complex)
            for n in range(q):
                M[n, n] += 2 * np.cos(2 * np.pi * p * n / q)
                M[n, (n + 1) % q] += np.exp(1j * k / q); M[(n + 1) % q, n] += np.exp(-1j * k / q)
            return np.linalg.eigvalsh(M)
        worst = max(worst, np.max(np.abs(np.sort(page[round(p / q, 8)]) - H(0))))
print('page Jacobi vs numpy, max eigenvalue error: %.2e' % worst)

def ipr(lam, p=233, q=377):
    M = np.diag(2 * lam * np.cos(2 * np.pi * p / q * np.arange(q)))
    for n in range(q): M[n, (n + 1) % q] = M[(n + 1) % q, n] = 1
    return np.mean(np.sum(np.linalg.eigh(M)[1] ** 4, axis=0))
mine = [ipr(l) for l in d['AA_LAM']]
print('typed IPR vs recomputed max diff: %.1e' % max(abs(a - b) for a, b in zip(mine, d['AA_IPR'])))
r = dict(zip(d['AA_LAM'], mine))
print('IPR ratios: lambda 2.2/0.2 = %.0f ; 1.25/0.8 = %.1f ; 1.08/0.92 = %.1f' % (r[2.2] / r[0.2], r[1.25] / r[0.8], r[1.08] / r[0.92]))

# critical spectrum (lambda=1, golden mean): bands of rational approximants, all Bloch phases
def bands(p, q):
    edges = []
    for kx, ky in ((0, 0), (np.pi, np.pi)):   # Chambers relation: band edges
        M = np.zeros((q, q))
        for n in range(q): M[n, n] = 2 * np.cos(2 * np.pi * p / q * n + ky / q)
        for n in range(q - 1): M[n, n + 1] = M[n + 1, n] = 1
        M[0, q - 1] = M[q - 1, 0] = np.cos(kx)
        edges.append(np.linalg.eigvalsh(M))
    return np.sort(np.concatenate(edges)).reshape(q, 2)
fib = [(89, 144), (144, 233), (233, 377), (377, 610), (610, 987), (987, 1597)]
print('golden approximants: q, total band width, q*width')
W = {}
for p, q in fib:
    w = np.diff(bands(p, q), axis=1).ravel(); W[q] = w
    print('  %5d  %.5f  %.2f' % (q, w.sum(), q * w.sum()))
# dimension from sum_i w_i(n)^s = const between successive approximants
from scipy.optimize import brentq
for a, b in zip([233, 377, 610], [987, 987, 1597]):
    s = brentq(lambda s: np.sum(W[a] ** s) - np.sum(W[b] ** s), 0.1, 0.9)
    print('  dimension estimate from q=%d vs %d: %.4f' % (a, b, s))
# the script's method, with other box sizes
M = np.diag(2 * np.cos(2 * np.pi * 233 / 377 * np.arange(377)))
for n in range(377): M[n, (n + 1) % 377] = M[(n + 1) % 377, n] = 1
ev = np.linalg.eigvalsh(M)
for eps in ([0.4, 0.2, 0.1, 0.05, 0.025], [0.2, 0.1, 0.05, 0.025, 0.0125], [0.8, 0.4, 0.2, 0.1]):
    N = [len(set(np.floor((ev + 4) / e).astype(int))) for e in eps]
    print("  script-style box count on 377 eigenvalues, eps=%s -> %.3f" % (eps, np.polyfit(np.log(1 / np.array(eps)), np.log(N), 1)[0]))

# diffraction of the gen-5 vertex set: where are the strong peaks really?
V = np.array(d['verts'])
ks = np.arange(-90, 90.01, 0.4)
Ex = np.exp(1j * np.outer(ks, V[:, 0])); Ey = np.exp(1j * np.outer(ks, V[:, 1]))
I = np.abs(Ex @ Ey.T) ** 2 / len(V) ** 2
from scipy.ndimage import maximum_filter
pk = np.argwhere((I == maximum_filter(I, 9)) & (I > 0.08))
rad = {}
for i, j in pk:
    kr = np.hypot(ks[i], ks[j])
    if kr > 3: rad.setdefault(int(round(kr)), []).append(I[i, j])
print('gen-5 diffraction peaks with I>0.08 (|k|: count, mean I):', ', '.join('%d: %d, %.2f' % (k, len(v), np.mean(v)) for k, v in sorted(rad.items())))
for k in (53.24,):
    th = np.arange(10) * np.pi / 5
    print('I at |k|=%.2f, ten angles:' % k, np.round([abs(np.exp(1j * k * (V[:, 0] * np.cos(t) + V[:, 1] * np.sin(t))).sum()) ** 2 / len(V) ** 2 for t in th], 3))

# every local maximum above 0.004 for 3<|k|<60, to place the typed |k|=53.24
pk = np.argwhere((I == maximum_filter(I, 5)) & (I > 0.004))
low = sorted({(round(float(np.hypot(ks[i], ks[j]))), round(float(I[i, j]), 3)) for i, j in pk if 3 < np.hypot(ks[i], ks[j]) < 60}, key=lambda t: -t[1])
print('strongest maxima with 3<|k|<60 (|k|, I):', low[:6])

# IPR on a ring: n -> -n symmetry makes localised states come in near-degenerate pairs
for lam in d['AA_LAM']:
    def run(shift):
        M = np.diag(2 * lam * np.cos(2 * np.pi * 233 / 377 * np.arange(377) + shift))
        for n in range(377): M[n, (n + 1) % 377] = M[(n + 1) % 377, n] = 1
        return np.mean(np.sum(np.linalg.eigh(M)[1] ** 4, axis=0))
    print('lambda %.2f typed %.5f recomputed %.5f generic phase %.5f' % (lam, d['AA_IPR'][d['AA_LAM'].index(lam)], ipr(lam), run(0.4 * 2 * np.pi / 377)))

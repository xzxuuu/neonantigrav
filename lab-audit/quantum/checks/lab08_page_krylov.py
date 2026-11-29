# Independent Page curve and Krylov complexity, plus like-for-like integrable comparisons.
import numpy as np, re, json
rng = np.random.default_rng(7)
html = open('labs/page_krylov_viz.html').read()
def arr(name):
    return np.array(json.loads(re.search(r'\b%s: (\[[^\]]*\])' % name, html).group(1)))
# Page: exact mean (Page 1993) and Monte Carlo over Haar-random pure states
def page(k, N=10):
    m, n = sorted((2**k, 2**(N-k)))
    return 0.0 if m == 1 else (sum(1/j for j in range(n+1, m*n+1)) - (m-1)/(2*n))/np.log(2)
mc = []
for k in range(11):
    S = []
    for _ in range(200):
        v = rng.normal(size=1024) + 1j*rng.normal(size=1024); v /= np.linalg.norm(v)
        p = np.linalg.svd(v.reshape(2**k, -1), compute_uv=False)**2; p = p[p > 1e-15]
        S.append(-(p*np.log2(p)).sum())
    mc.append(np.mean(S))
print('exact  ', [round(page(k), 4) for k in range(11)])
print('haar MC', [round(float(x), 4) for x in mc])
print('max |page exact array - mine|', max(abs(arr('exact')[k]-page(k)) for k in range(11)))
print('max |page sim array - mine|  ', max(abs(arr('sim')[k]-page(k)) for k in range(11)))
# Krylov complexity: Lanczos with full reorthogonalisation
D = 48; T = np.linspace(0, 28, 71); rng = np.random.default_rng(1)  # seeds 1,2,3,7 give flat-start GUE peaks 22.0-22.7
def ck(H, psi0, times=T):
    V = [psi0/np.linalg.norm(psi0)]
    for n in range(D-1):
        w = H @ V[n]
        for _ in range(2):
            for u in V: w = w - np.vdot(u, w)*u
        V.append(w/np.linalg.norm(w))
    B = np.array(V).conj(); E, U = np.linalg.eigh(H); c = U.conj().T @ psi0
    amps = B @ U @ (np.exp(-1j*np.outer(E, times))*c[:, None])
    return np.arange(D) @ np.abs(amps)**2
def gue():
    A = rng.normal(size=(D, D)) + 1j*rng.normal(size=(D, D))
    return (A + A.conj().T)/(2*np.sqrt(2*D))*3
def anderson(W=1.2):
    return np.diag(rng.uniform(-W, W, D)) + 0.65*(np.eye(D, k=1) + np.eye(D, k=-1))
def poisson():  # integrable-type (uncorrelated) spectrum, random eigenvectors, same spectral radius as the GUE
    R = np.linalg.qr(rng.normal(size=(D, D)) + 1j*rng.normal(size=(D, D)))[0]
    return R @ np.diag(rng.uniform(-4.24, 4.24, D)) @ R.conj().T
e0 = np.eye(D)[0].astype(complex); flat = np.ones(D, complex)/np.sqrt(D)
late = np.linspace(200, 2000, 600)
for name, mk, psi in [('GUE, flat start (page "chaotic")', gue, flat), ('GUE, one-site start', gue, e0),
        ('disordered chain, one-site start (page "integrable")', anderson, e0), ('disordered chain, flat start', anderson, flat),
        ('clean chain, one-site start', lambda: anderson(0), e0), ('Poisson spectrum, flat start', poisson, flat)]:
    c = np.mean([ck(mk(), psi) for _ in range(25)], axis=0)
    l = np.mean([ck(mk(), psi, late).mean() for _ in range(10)])
    print(f'{name:55s} peak(t<=28) {c.max():6.2f}  at end {c[-1]:6.2f}  late-time avg {l:6.2f}')
print('page arrays: bh peak', arr('bh').max(), 'integ peak', arr('integ').max())

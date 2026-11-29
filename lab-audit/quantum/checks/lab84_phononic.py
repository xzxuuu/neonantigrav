# Page's SSH solver, transfer matrix and metamaterial functions vs independent NumPy.
import numpy as np, json, subprocess
js = r'''const s=require('fs').readFileSync('labs/phononic_topological_sound_viz.html','utf8');
const fn=(name,end)=>s.slice(s.indexOf('function '+name),s.indexOf(end));
const T=new Function(fn('braggTransmission','function drawBragg')+';return braggTransmission')();
const M=new Function(fn('cDiv','function drawMeta')+';return metaParams')();
console.log(JSON.stringify({T:[[0.48,2.8],[1.13,2.8],[1.50,2.8],[0.30,2.8],[1.58,4.5],[1.62,3.5]].map(([w,m])=>[w,m,T(w,m,12)]),
 M:[0.82,1.12,1.22,1.39].map(w=>[w,M(w)])}));'''
page = json.loads(subprocess.run(['node', '-e', js], capture_output=True, text=True).stdout)
def transmission(w, m2, cells=12):   # direct linear solve: finite diatomic chain between uniform m=1 leads
    masses = np.array([1.0, m2]*cells); n = len(masses); q = np.arccos(1 - w*w/2)
    A = np.diag(2 - masses*w*w).astype(complex) - np.eye(n, k=1) - np.eye(n, k=-1)
    A[0, 0] -= np.exp(1j*q); A[-1, -1] -= np.exp(1j*q)
    b = np.zeros(n, complex); b[0] = -2j*np.sin(q)
    return abs(np.linalg.solve(A, b)[-1])**2
for w, m, r in page['T']:
    t = transmission(w, m); top = (2*(1+1/m))**.5
    print(f'w={w} m2={m}: page T={r["T"]:.3e} ({10*np.log10(max(r["T"],1e-12)):.1f} dB) own {t:.3e}; |trace|={r["tr"]:.2f}; top of optical band {top:.3f}')
for w, r in page['M']:
    Z = np.sqrt(abs(r['rhoR']/r['kapR']))
    print(f'meta w={w}: rho={r["rhoR"]:.3f} kappa={r["kapR"]:.3f} n={r["nR"]:.4f}' + (f'  |impedance|={Z:.3f} reflectance/interface={((Z-1)/(Z+1))**2:.3f}' if r['isDNG'] else ''))
# SSH: coupled resonators (page) vs physical spring-mass chain (on-site = sum of adjacent springs)
rng = np.random.default_rng(5); N = 41
def bonds(k1, k2, wall=True):
    return np.array([(k1 if ((19-i) % 2 == 0) else k2) if (i < 20 and wall) else ((k1 if (i-20) % 2 == 0 else k2) if wall else (k1 if i % 2 == 0 else k2)) for i in range(N-1)], float)
def solve(t, spring):
    d = np.full(N, 2.2)
    if spring: d = np.r_[t, 0] + np.r_[0, t]; d[0] += 0.55; d[-1] += 0.55
    e, v = np.linalg.eigh(np.diag(d) - np.diag(t, 1) - np.diag(t, -1)); return e, v
for name, k1, k2, wall in [('topological wall', .55, 1.65, True), ('page "trivial" (no wall)', 1.65, .55, False)]:
    for spring in [False, True]:
        drift = []
        for _ in range(200):
            t = bonds(k1, k2, wall)*(1 + .15*rng.uniform(-1, 1, N-1)); e, v = solve(t, spring); e0 = solve(bonds(k1, k2, wall), spring)[0]
            drift.append(abs(e[20]-e0[20]))
        e, v = solve(bonds(k1, k2, wall), spring)
        print(f'{name:26s} {"spring-mass" if spring else "equal on-site"}: mode20 w2={e[20]:.4f}, within +-3 of centre {100*(v[17:24,20]**2).sum():.1f}%, weight on end sites {100*(v[0,20]**2+v[-1,20]**2):.1f}%, max drift under 15% disorder {max(drift):.2e}')
# any odd-length chain with equal on-site energy has an exact mode at w2=k1+k2, topology or not
t = rng.uniform(.2, 2, N-1); print('random bonds, equal on-site: |E20 - 2.2| =', abs(solve(t, False)[0][20]-2.2))

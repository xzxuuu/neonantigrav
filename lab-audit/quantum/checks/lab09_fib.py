# Independent Fibonacci braid algebra, exhaustive best-word search, CHSH, and the page's own functions.
import numpy as np, subprocess
phi = (1+5**.5)/2
s1 = np.diag([np.exp(-4j*np.pi/5), np.exp(3j*np.pi/5)]); F = np.array([[1/phi, phi**-.5], [phi**-.5, -1/phi]])
s2 = F@s1@F
G = np.array([s1, s1.conj().T, s2, s2.conj().T]); names = ['s1', 'S1', 's2', 'S2']
X = np.array([[0, 1], [1, 0]]); H = np.array([[1, 1], [1, -1]])/2**.5
fid = lambda U, T: abs(np.trace(U.conj().T@T))/2
print('Yang-Baxter residual', np.linalg.norm(s1@s2@s1 - s2@s1@s2))
had = 's1 s1 s2 s1 S2'.split(); nt = 'S2 s1 s1 S2 S1 s2 s1 s1 s2 S1 s2 s1'.split()
for lbl, w, T in [('H(5)', had, H), ('X(12)', nt, X)]:
    U = np.eye(2)
    for g in w: U = G[names.index(g)]@U
    print(lbl, 'trace fidelity %.4f%%' % (100*fid(U, T)), 'P(|0>) %.4f P(|1>) %.4f' % tuple(abs(U[:, 0])**2))
# exhaustive search over all words up to length 12
best = {'H': [0, 0], 'X': [0, 0]}; layer = np.eye(2)[None]
for L in range(1, 13):
    layer = np.einsum('gij,wjk->gwik', G, layer).reshape(-1, 2, 2)
    for k, T in [('H', H), ('X', X)]:
        m = (np.abs(np.einsum('wij,ij->w', layer.conj(), T))/2).max()
        if m > best[k][0] + 1e-12: best[k] = [m, L]
    if L in (5, 12): print('exhaustive best up to length', L, {k: (round(float(100*v[0]), 3), 'first at', v[1]) for k, v in best.items()})
sx = np.array([[0, 1], [1, 0]]); sz = np.diag([1, -1]); bell = np.array([1, 0, 0, 1])/2**.5
E = lambda a, b: bell@np.kron(np.cos(a)*sz+np.sin(a)*sx, np.cos(b)*sz+np.sin(b)*sx)@bell
err = 0
for d in range(91):
    t = np.radians(d); S = abs(E(0, t)+E(2*t, t)+E(2*t, 3*t)-E(0, 3*t))
    err = max(err, abs(S - abs(3*np.cos(t)-np.cos(3*t))))
t = np.radians(np.arange(91)); S = abs(3*np.cos(t)-np.cos(3*t))
print('CHSH formula max err', err, '| S>2 for theta', np.arange(91)[S > 2.0001].min(), '..', np.arange(91)[S > 2.0001].max(), '| S(45)', S[45])
js = r'''const s=require('fs').readFileSync('labs/fibonacci_bell_viz.html','utf8');
const src=s.slice(s.indexOf('const PHI ='),s.indexOf('let braid = '));
console.log(new Function(src+`;const r=(w,T)=>{let U=mEye();for(const o of w)U=mMul(GENS[o],U);return (100*fidelity(U,T)).toFixed(4)};return 'page JS: H '+r(HAD_WORD,H_GATE)+'  X '+r(NOT_WORD,X_GATE);`)());'''
print(subprocess.run(['node', '-e', js], capture_output=True, text=True).stdout.strip())

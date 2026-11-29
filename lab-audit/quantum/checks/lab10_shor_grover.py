# Independent Grover state vector and QFT spectrum, compared with the page's own functions.
import numpy as np, math, json, subprocess
from fractions import Fraction
for N, kmax in [(64, 16), (256, 28)]:
    psi = np.ones(N)/N**.5; th = math.asin(N**-.5); P = []; err = 0
    for k in range(kmax+1):
        P.append(psi[19]**2); err = max(err, abs(P[-1]-math.sin((2*k+1)*th)**2))
        psi[19] *= -1; psi = 2*psi.mean()-psi
    k = int(math.pi/4*N**.5)
    print(f'N={N}: page k*={k}, best k up to there={int(np.argmax(P[:k+3]))}, P={100*P[k]:.3f}%, max |statevector - formula|={err:.1e}')
src = r'''const s=require('fs').readFileSync('labs/shor_grover_viz.html','utf8');
const f=s.slice(s.indexOf('function computeQFTProbs'),s.indexOf('const QFT_CACHE'));
const q=new Function(f+';return computeQFTProbs')(); console.log(JSON.stringify({15:[...q(15,7)],21:[...q(21,2)],35:[...q(35,2)]}));'''
page = json.loads(subprocess.run(['node', '-e', src], capture_output=True, text=True).stdout)
for N, a, r in [(15, 7, 4), (21, 2, 6), (35, 2, 12)]:
    comb = np.array([pow(a, x, N) == 1 for x in range(256)], float); comb /= np.linalg.norm(comb)
    p = np.abs(np.fft.fft(comb))**2/256
    true_r = next(i for i in range(1, N) if pow(a, i, N) == 1)
    ok = sum(p[k] for k in range(256) if Fraction(k, 256).limit_denominator(N-1).denominator == r)
    print(f'N={N}: r={true_r}, factors {sorted([math.gcd(a**(r//2)-1, N), math.gcd(a**(r//2)+1, N)])}, page-vs-own max diff {np.abs(p-page[str(N)]).max():.1e}, '
          f'one-shot P(continued fraction returns r)={ok:.3f}, N^2={N*N} vs Q=256')

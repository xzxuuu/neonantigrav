import json, numpy as np, mpmath as mp, math, itertools
rng=np.random.default_rng(0)

print("=== #48 control: same N=100, 30% noise, RANDOM patterns instead of the three pictures")
for P in (3,5,8,11,13):
    ok=0
    for t in range(300):
        X=rng.choice([-1,1],(P,100)); W=X.T@X/100; np.fill_diagonal(W,0)
        s=X[0].copy(); s[rng.random(100)<0.30]*=-1
        for k in range(518): i=rng.integers(100); s[i]=1 if W[i]@s>=0 else -1
        ok+= (s@X[0])/100>0.95
    print(f"  P={P:2d} alpha={P/100:.2f}: recall {ok/3:.0f}%")

print("=== #97 page homology vs independent GF(2) ranks")
def rank2(cols):
    basis={}; r=0
    for c in cols:
        while c:
            h=c.bit_length()-1
            if h in basis: c^=basis[h]
            else: basis[h]=c; r+=1; break
    return r
bad=tot=0
for d in json.load(open('out/h97.json')):
    P=np.array(d['pts']); n=len(P); D=np.linalg.norm(P[:,None]-P[None],axis=2)
    for eps in (0.2,0.45,0.7,1.0,1.4,1.9):
        E=[e for e in itertools.combinations(range(n),2) if D[e]<=eps]; ei={e:i for i,e in enumerate(E)}
        T=[t for t in itertools.combinations(range(n),3) if all(D[a,b]<=eps for a,b in itertools.combinations(t,2))]
        r1=rank2([(1<<a)|(1<<b) for a,b in E]); r2=rank2([(1<<ei[(a,b)])|(1<<ei[(a,c)])|(1<<ei[(b,c)]) for a,b,c in T])
        b0,b1=n-r1,len(E)-r1-r2
        cnt=lambda bars: sum(1 for b,dd in bars if b<=eps+1e-9 and dd>eps+1e-9)
        tot+=1; bad+= (cnt(d['h0']),cnt(d['h1']))!=(b0,b1)
print(f"  {tot} (cloud, epsilon) cases, mismatches: {bad}")

print("=== #1 zeta zeros hardcoded in the page vs mpmath")
true=[float(mp.zetazero(k).imag) for k in range(1,31)]
import re
src=open('../../labs/circumpunct_mirror.html').read()
page=[float(x) for x in re.findall(r'\d+\.\d{6}', src[src.index('const ZETA_ZEROS'):src.index('const PRIMES')])]
print(f"  {len(page)} values, max error {max(abs(a-b) for a,b in zip(page,true)):.2e}")
print("=== #1 'peaks lock onto primes': nearest local maximum of the plotted curve to each prime/power in range")
def curve(N,x): return -sum(np.cos(g*np.log(x)) for g in page[:N])
x=np.linspace(1.4,24.5,40000)
for N in (1,5,24,30):
    y=curve(N,x); pk=x[1:-1][(y[1:-1]>y[:-2])&(y[1:-1]>=y[2:])]
    big=pk[curve(N,pk)>0.25*curve(N,pk).max()]
    off={p:abs(pk[np.argmin(abs(pk-p))]-p) for p in (2,3,5,7,11,13,17,19,23)}
    pp=[2,3,4,5,7,8,9,11,13,16,17,19,23]
    spurious=sum(1 for q in big if min(abs(math.log(q/p)) for p in pp)>0.04)
    print(f"  N={N:2d}: offset from primes max {max(off.values()):.2f}, median {np.median(list(off.values())):.2f}; tall peaks not near any prime power: {spurious} of {len(big)}")

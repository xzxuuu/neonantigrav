# Lab 58: N=16 SK enumeration redone independently (all 2^16 states), over many disorder draws. Run: python3 <this file>
import numpy as np, itertools
N=16;S=1-2*((np.arange(1<<N)[:,None]>>np.arange(N))&1)
def run(J,rng,samples=1):
    h=S@J;E=-.5*(S*h).sum(1);val=np.where(((S*h)>=-1e-12).all(1))[0];half=val[S[val,0]==1]
    low=half[np.argsort(E[half])[:24]]
    def gap(X):
        D=1-np.abs(X@X.T)/N;t=np.array(list(itertools.combinations(range(len(X)),3)))
        d=np.sort(np.stack([D[t[:,0],t[:,1]],D[t[:,1],t[:,2]],D[t[:,0],t[:,2]]],1),1);return (d[:,2]-d[:,1]).mean()
    r=np.mean([gap(S[rng.choice(1<<N,len(low),replace=False)]) for _ in range(samples)])
    return len(val),len(half),E.min()/N,gap(S[low]),r
rng=np.random.default_rng(2021);J=rng.normal(size=(N,N))/4;J=np.triu(J,1);J=J+J.T
n,nh,e,g,r=run(J,np.random.default_rng(1),200)
print(f"script's J: local minima {n} (={nh} up to global flip), E_min/N {e:.5f}, ultrametric gap valleys {g:.4f}, random states (200 draws) {r:.4f}")
res=[]
for seed in range(60):
    q=np.random.default_rng(seed);J=q.normal(size=(N,N))/4;J=np.triu(J,1);J=J+J.T
    n,nh,e,g,r=run(J,q,20)
    if nh>=3: res.append((nh,g,r))
res=np.array(res)
print(f"60 disorder draws: valleys(mod flip) median {np.median(res[:,0]):.0f} range {res[:,0].min():.0f}-{res[:,0].max():.0f}; mean gap valleys {res[:,1].mean():.4f} vs random {res[:,2].mean():.4f}; valleys more ultrametric than random in {(res[:,1]<res[:,2]).sum()}/{len(res)}")

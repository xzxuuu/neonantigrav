# Lab 36 percolation checks. Run: python3 lab36_perc.py   (needs numpy, scipy)
import numpy as np
from scipy.ndimage import label
rng=np.random.default_rng(7); pc=0.592746
Ls=[16,32,64,128]
def trial(L,p):
    lab,_=label(rng.random((L,L))<p)
    top=set(lab[0])-{0}; bot=set(lab[-1])-{0}; sp=top&bot
    return (None,None) if not sp else (np.isin(lab,list(sp)).sum(), np.isin(lab,list(top)).sum())
def fit(n):
    A=[];B=[]
    for L in Ls:
        a=[];b=[]
        while len(a)<n:
            x,y=trial(L,pc)
            if x is not None: a.append(x); b.append(y)
        A.append(np.mean(a));B.append(np.mean(b))
    s=lambda m:np.polyfit(np.log(Ls),np.log(m),1)[0]
    return s(A),s(B),A,B
a,b,A,B=fit(2000)
print("n=2000: Df spanning cluster %.4f ; script's quantity (all top-connected) %.4f"%(a,b))
print("masses spanning",np.round(A),"top-connected",np.round(B))
r=np.array([fit(25)[:2] for _ in range(200)])
for i,nm in enumerate(("spanning","script quantity")):
    print(f"25-sample fits x200, {nm}: mean {r[:,i].mean():.3f} sd {r[:,i].std():.3f} 5-95% {np.percentile(r[:,i],[5,95]).round(3)}")
for p in (0.56,0.593,0.595,0.62,0.66):
    print("L=60 spanning prob p=%.3f"%p, np.mean([trial(60,p)[0] is not None for _ in range(2000)]))

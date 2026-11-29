#!/usr/bin/env python3
# Independent Nowak-May implementation: is the 0% single-defector result a periodic-boundary effect?
import numpy as np
def step(g,b,wrap):
    def sh(a,dr,dc,fill):
        if wrap: return np.roll(a,(dr,dc),(0,1))
        P=np.pad(a,1,constant_values=fill); n=a.shape[0]; return P[1-dr:1-dr+n,1-dc:1-dc+n]
    D=[(i,j) for i in (-1,0,1) for j in (-1,0,1)]
    C=sum(sh(g,i,j,0) for i,j in D); pay=np.where(g==1,C,b*C)
    best=pay.copy(); s=g.copy()
    for i,j in D:
        if (i,j)==(0,0): continue
        p=sh(pay,i,j,-1.0); q=sh(g,i,j,0); m=p>best+1e-9; best=np.where(m,p,best); s=np.where(m,q,s)
    return s
for L in (65,99,129,199):
    for wrap in (True,False):
        g=np.ones((L,L),int); g[L//2,L//2]=0; h=[]
        for t in range(600):
            g=step(g,1.85,wrap); h.append(g.mean())
        z=next((i+1 for i,v in enumerate(h) if v==0),None)
        print(f"L={L:3d} {'periodic' if wrap else 'fixed   '} boundary: mean coop gen 300-600 {100*np.mean(h[300:]):5.1f}%  extinct at gen {z}")

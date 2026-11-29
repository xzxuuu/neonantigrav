# Lab 52 independent checks. Run from the project root: python3 <this file>
import numpy as np, subprocess, json, os
here=os.path.dirname(os.path.abspath(__file__))
o=json.loads(subprocess.run(['node',os.path.join(here,'lab52_page.js')],check=True,capture_output=True,text=True).stdout)
s=o.pop('solver'); A=np.array(s['A']).reshape(s['n'],s['n'])
print('page dense eigensolver max err vs numpy:',np.abs(np.linalg.eigvalsh(A)-s['ev']).max())
for k,v in o.items(): print(k,v)
# own BBP run, several seeds: how good is the quoted 0.0008?
for seed in (1,2,3):
    r=np.random.default_rng(seed);N=500;acc={th:[] for th in (1.25,1.6,2.0,2.5)}
    for _ in range(16):
        G=r.normal(size=(N,N));W=(G+G.T)/np.sqrt(2*N);u=r.normal(size=N);u/=np.linalg.norm(u)
        for th in acc: acc[th].append(np.linalg.eigvalsh(W+th*np.outer(u,u))[-1])
    print('seed',seed,'|mean lam1 - (th+1/th)|',{th:round(abs(np.mean(v)-th-1/th),4) for th,v in acc.items()})
# own free convolution KS
def haar(n,r):
    q,R=np.linalg.qr(r.normal(size=(n,n)));return q*np.sign(np.diag(R))
for seed in (1,2,3):
    r=np.random.default_rng(seed);n=1000;d=np.r_[np.ones(500),-np.ones(500)];U=haar(n,r)
    e=np.linalg.eigvalsh(np.diag(d)+(U*d)@U.T);F=.5+np.arcsin(np.clip(e/2,-1,1))/np.pi
    print('KS arcsine seed',seed,round(max(np.max(np.arange(1,n+1)/n-F),np.max(F-np.arange(n)/n)),5))
# K=3 exact free law is Kesten-McKay (3-regular tree), not the semicircle drawn
x=np.array([0,1.0,1.5,1.7]);y=x*np.sqrt(3)
km=np.sqrt(3)*np.where(np.abs(y)<np.sqrt(8),3*np.sqrt(np.maximum(8-y*y,0))/(2*np.pi*(9-y*y)),0)
print('x',x,'\nKesten-McKay K=3',km.round(3),'\nsemicircle drawn ',(np.sqrt(4-x*x)/(2*np.pi)).round(3),'KM support edge',round(np.sqrt(8/3),3))

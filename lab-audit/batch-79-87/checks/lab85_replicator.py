# run: python3 lab-audit/batch-79-87/checks/lab85_replicator.py   (needs numpy)
import numpy as np
A=np.array([[-1,2,-.9],[0,1,1],[-.9,1,1]])
f=lambda x:x*(A@x-x@A@x)
def run(x,T=4000,dt=.05):
    x=np.array(x,float)
    for i in range(int(T/dt)):
        k1=f(x);k2=f(x+dt/2*k1);k3=f(x+dt/2*k2);k4=f(x+dt*k3);x=x+dt/6*(k1+2*k2+2*k3+k4);x=np.clip(x,0,None);x/=x.sum()
    return x
for s in ([.62,.23,.15],[.22,.56,.22],[.16,.24,.60]):
    print('HDR page start',s,'-> t=30:',run(s,30).round(3),' long run:',run(s,600).round(3))
x=np.array([.5,.5,0]);print('fitness at Hawk-Dove 50/50 (H,D,R):',(A@x).round(3))
rng=np.random.default_rng(0);S=rng.dirichlet([1,1,1],200);hk=sum(run(s,300,.1)[0]>.3 for s in S);print('random starts ending with Hawks ~50%:',hk,'/ 200')
for e in (-.35,0,.35):
    M=np.array([[0,-(1+e),1],[1,0,-(1+e)],[-(1+e),1,0]])
    g=lambda u:(lambda x:(x*(M@x-x@M@x))[:2])(np.array([u[0],u[1],1-u[0]-u[1]]))
    c=np.array([1/3,1/3]);J=np.array([(g(c+h)-g(c-h))/2e-6 for h in np.eye(2)*1e-6]).T
    print('eps',e,'eig',np.linalg.eigvals(J).round(6),'formula',round(e/6,6),round((2+e)/12**.5,6))
def step(G,b):
    S=sum(np.roll(G,(i,j),(0,1)) for i in (-1,0,1) for j in (-1,0,1)).astype(float); sc=np.where(G==1,S,b*S)
    best=sc.copy();new=G.copy()
    for i in (-1,0,1):
        for j in (-1,0,1):
            s=np.roll(sc,(-i,-j),(0,1));g=np.roll(G,(-i,-j),(0,1));m=s>best+1e-9;best=np.where(m,s,best);new=np.where(m,g,new)
    return new
def single(b,L=51):
    G=np.ones((L,L),int);G[L//2,L//2]=0;h=[G.mean()]
    for t in range(600): G=step(G,b);h.append(G.mean())
    return h
h=single(1.85);print('page single-D b=1.85 f_C gen14,18,50,100',[round(float(h[i]),3) for i in (14,18,50,100)],'mean gen 200-600',round(float(np.mean(h[200:])),3))
for b in (1.15,1.65,1.75,1.8,1.85,2.0,2.05,2.15,2.25):
    v=[]
    for seed in range(8):
        G=(np.random.default_rng(seed).random((51,51))<.8).astype(int)
        for t in range(200): G=step(G,b)
        v.append(G.mean())
    print('soup b',b,'f_C mean',round(float(np.mean(v)),3),'min',round(float(min(v)),3),'max',round(float(max(v)),3),'| single-D gen200',round(float(single(b)[200]),3))

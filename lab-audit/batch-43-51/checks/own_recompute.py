# Independent re-implementations for labs 45, 49, 51 (numpy only, nothing imported from the project).
# Run: python3 own_recompute.py <repo root>
import sys, json, re, math, numpy as np
root=sys.argv[1]
def adam(P,G,st,t,lr,b2,wd=0.0):
    for p,g,s in zip(P,G,st):
        s[0]*=0.9; s[0]+=0.1*g; s[1]*=b2; s[1]+=(1-b2)*g*g
        p*=1-lr*wd; p-=lr*(s[0]/(1-0.9**t))/(np.sqrt(s[1]/(1-b2**t))+1e-8)
# ---- lab 49: modular addition, quadratic MLP, AdamW
g=np.random.default_rng(137); p,H=41,96
a,b=[v.ravel() for v in np.meshgrid(np.arange(p),np.arange(p),indexing="ij")]; y=(a+b)%p
perm=g.permutation(p*p); tr,te=perm[:756],perm[756:]
E,E2=[g.normal(0,1.4/np.sqrt(H),(p,H))*2.2 for _ in range(2)]; W=g.normal(0,1.4/np.sqrt(H),(H,p))*2.2
st=[[0*x,0*x] for x in (E,E2,W)]; Ma=np.eye(p)[a[tr]].T; Mb=np.eye(p)[b[tr]].T
for t in range(1,2801):
    z=E[a[tr]]+E2[b[tr]]; h=z*z; L=h@W; L-=L.max(1)[:,None]; P=np.exp(L); P/=P.sum(1)[:,None]
    P[np.arange(756),y[tr]]-=1; P/=756; dz=(P@W.T)*2*z
    adam((E,E2,W),(Ma@dz,Mb@dz,h.T@P),st,t,5e-3,0.98,wd=1.2)
    if t in (105,200,665,700,2800):
        acc=lambda i: float(((((E[a[i]]+E2[b[i]])**2)@W).argmax(1)==y[i]).mean())
        print(f"lab49 own trainer ep {t:4d}: train {100*acc(tr):.2f}%  test {100*acc(te):.2f}%")
# ---- lab 45: toy model of superposition, gradient checked against finite differences
def lossgrad(W,bb,X):
    H_=W@X; pre=W.T@H_+bb; out=np.maximum(pre,0); d=2*(out-X)*(pre>0)/X.shape[1]
    return ((out-X)**2).sum()/X.shape[1], H_@d.T+(W@d)@X.T, d.sum(1,keepdims=True)
g=np.random.default_rng(0); Wt=g.normal(0,.3,(3,12)); bt=g.normal(0,.1,(12,1)); X=(g.random((12,64))<.3)*g.random((12,64))
_,gw,_=lossgrad(Wt,bt,X); e=1e-6; i=(1,5); Wp=Wt.copy(); Wp[i]+=e; Wm=Wt.copy(); Wm[i]-=e
print(f"lab45 gradient: analytic {gw[i]:.8f} finite-difference {(lossgrad(Wp,bt,X)[0]-lossgrad(Wm,bt,X)[0])/(2*e):.8f}")
# ---- lab 51: own flow dx = P_x(A x), Heun steps
def unit(X): return X/np.linalg.norm(X,axis=1)[:,None]
def att(X,beta,sink=False,it=200):
    K=np.exp(beta*(X@X.T-1))
    if not sink: return K/K.sum(1)[:,None]
    u=np.ones(len(X))
    for _ in range(it): v=1/(K.T@u); u=1/(K@v)
    return u[:,None]*K*v[None,:]
def flow(X,beta,T,dt,V=1.0,sink=False):
    f=lambda Y:(lambda m: m-(m*Y).sum(1)[:,None]*Y)(V*(att(Y,beta,sink)@Y))
    for _ in range(int(round(T/dt))):
        k=f(X); X=unit(X+0.5*dt*(k+f(unit(X+dt*k))))
    return X
def rank(X): q=np.linalg.eigvalsh(X.T@X); q=q[q>1e-15]/q.sum(); return float(np.exp(-(q*np.log(q)).sum()))
r=np.random.default_rng(19); X0=np.vstack([unit(np.array([1.,0,0])+0.35*r.normal(size=(26,3))), unit(np.random.default_rng(21).normal(size=(22,3)))])
for T in (2,20):
    s,k=rank(flow(X0,6,T,0.05)),rank(flow(X0,6,T,0.05,sink=True))
    print(f"lab51 own flow, script's start, t={T:2d}: eff rank softmax {s:.4f}, Sinkhorn(converged) {k:.4f}, gain {100*(k/s-1):+.0f}%")
X=unit(np.random.default_rng(112).normal(size=(12,3))); X=flow(X,3,360,0.08,V=-1.0); G=np.sort((X@X.T)[np.triu_indices(12,1)])
ideal=np.sort([-1]*6+[-5**-.5]*30+[5**-.5]*30); print(f"lab51 own flow, V=-I N=12: max dot-product error from icosahedron {np.abs(G-ideal).max():.1e}")

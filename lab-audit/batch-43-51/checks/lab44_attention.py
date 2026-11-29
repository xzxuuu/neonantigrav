# Own check of lab 44 attention part (numpy). Run: python3 lab44_attention.py <repo root>
import sys, re, json, numpy as np
root=sys.argv[1]; html=open(root+"/labs/prolate_lorentz_viz.html").read(); py=open(root+"/proofs/prolate_lorentz_lab.py").read()
print("script mentions geodesic/arccosh model:", bool(re.search("arccosh|geo_h2|POINCARE_GEO",py)))
N=63; par=[-1]+[(i-1)//2 for i in range(1,N)]
T=np.zeros((N,N)); T[0,0]=1
for i in range(1,N):
    anc=[];j=i
    while j: j=par[j]; anc.append(j)
    w=0.55**np.arange(len(anc)); T[i,anc]=w/w.sum()
def train(kind,seed,steps=900,lr=0.06):
    r=np.random.default_rng(seed); A=r.normal(0,.3,(N,2)); B=r.normal(0,.3,(N,2))
    m=[0*A,0*B]; v=[0*A,0*B]
    for t in range(1,steps+1):
        q0=np.sqrt(1+(A**2).sum(1))[:,None]; k0=np.sqrt(1+(B**2).sum(1))[:,None]
        if kind=="dot": S=A@B.T
        elif kind=="dist": S=-((A[:,None]-B[None])**2).sum(2)
        else:
            z=np.maximum(q0@k0.T-A@B.T,1+1e-9); d=np.arccosh(z)
            if kind=="lorentz": S=-z
            if kind=="geo -d": S=-d; dS=-1/np.sqrt(z*z-1)
            if kind=="geo -d^2": S=-d*d; dS=-2*d/np.sqrt(z*z-1)
        P=np.exp(S-S.max(1,keepdims=True)); P/=P.sum(1,keepdims=True); G=(P-T)/N
        if kind=="dot": g=[G@B, G.T@A]
        elif kind=="dist": D=A[:,None]-B[None]; g=[(-2*G[...,None]*D).sum(1),(2*G[...,None]*D).sum(0)]
        else:
            H=G*(-1 if kind=="lorentz" else dS)
            g=[(H@k0)*(A/q0)-H@B, (H.T@q0)*(B/k0)-H.T@A]
        for i,(p,gg) in enumerate(zip((A,B),g)):
            m[i]=.9*m[i]+.1*gg; v[i]=.999*v[i]+.001*gg*gg
            p-=lr*(m[i]/(1-.9**t))/(np.sqrt(v[i]/(1-.999**t))+1e-8)
    loss=-(T*np.log(P+1e-12)).sum(1).mean(); top=np.mean([P[i].argmax()==par[i] for i in range(1,N)])
    return loss,top
for k in ("dot","dist","lorentz","geo -d","geo -d^2"):
    R=np.array([train(k,s) for s in range(5)])
    print(f"{k:9s} 5 seeds: loss {R[:,0].mean():.3f} [{R[:,0].min():.3f},{R[:,0].max():.3f}]  parent top-1 {100*R[:,1].mean():.0f}% [{100*R[:,1].min():.0f},{100*R[:,1].max():.0f}]")
P=np.array(json.loads(re.sub(r",\s*\]","]",re.search(r"POINCARE_GEO = (\[.*?\]);",html,re.S).group(1))))
rad=2*np.arctanh(np.linalg.norm(P,axis=1))
print("drawn nodes:",len(P),"of",N,"; mean hyperbolic radius by depth of drawn points:",[round(float(rad[2**d-1:2**(d+1)-1].mean()),2) for d in range(5)])
Z=np.array(json.loads(re.search(r"ZETA_20 = (\[.*?\]);",html).group(1)))
for n in ("PROLATE_SQRT2","PROLATE_1"):
    a=np.array(json.loads(re.search(n+r" = (\[.*?\]);",html).group(1)))
    print(n,"r=%.5f  value-zeta at n=1: %+.2f, at n=20: %+.2f"%(np.corrcoef(a,Z)[0,1],a[0]-Z[0],a[-1]-Z[-1]))

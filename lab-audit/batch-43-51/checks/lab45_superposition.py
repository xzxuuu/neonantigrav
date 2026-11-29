# Own check of lab 45 (numpy). Run: python3 lab45_superposition.py <repo root>
import sys, re, json, math, io, contextlib, numpy as np
root=sys.argv[1]; html=open(root+"/labs/platonic_diffusion_viz.html").read()
src=open(root+"/proofs/superposition_platonic_lab.py").read()
ns={"np":np,"math":math}; exec(src[src.index("def train_superposition"):src.index("pentagon = train")],ns)
ideal={"pent":[72,72,72,72,72]+[144]*5,"oct":[90]*12+[180]*3,"ico":[63.435]*30+[116.565]*30+[180]*6}
cfg={"pent":(5,2,.94,2200,7),"oct":(6,3,.92,2200,11),"ico":(12,3,.96,3200,19)}
def angles(V):
    U=V/np.linalg.norm(V,axis=1)[:,None]; G=U@U.T; i=np.triu_indices(len(V),1)
    return np.sort(np.degrees(np.arccos(np.clip(G[i],-1,1))))
print("page vectors: all pairwise angles against the ideal polytope, and edges drawn")
for k,(M,d,s,st,seed) in cfg.items():
    block=html[html.index(k+": {",html.index("const SOLIDS")):]
    V=np.array(json.loads(re.search(r"vecs: (\[\[.*?\]\])",block).group(1))); th=float(re.search(r"edgeThresh: ([\d.]+)",block).group(1))
    a=angles(V); e=a-np.sort(ideal[k])
    D=np.linalg.norm(V[:,None]-V[None],axis=2); ne=int((D[np.triu_indices(M,1)]<th).sum())
    W=np.array(ns["train_superposition"](M,d,s,st,512,seed)["vectors"])
    print(f"  {k}: max |angle error| {np.abs(e).max():.2f} deg, rms {np.sqrt((e**2).mean()):.2f}; edges drawn {ne}; equals script output: {np.allclose(V[:,:d],W,atol=2e-3)}")
print("same configs, seeds 0..11: how often is the result within 5 deg (every pair) of the named polytope?")
for k,(M,d,s,st,seed) in cfg.items():
    err=[np.abs(angles(np.array(ns["train_superposition"](M,d,s,st,512,q)["vectors"]))-np.sort(ideal[k])).max() for q in range(12)]
    print(f"  {k}: {sum(x<5 for x in err)}/12   max errors {[round(float(x),1) for x in err]}")
print("diffusion: phase label vs actual spread; noise std at t")
for t in (2.2,0.7,0.1,0.02):
    v=1-math.exp(-t)+.0018*math.exp(-t); print(f"  t={t}: kernel std {math.sqrt(v):.3f}, signal radius {math.exp(-t/2):.3f}")
A=np.array([[0,0]]+[[math.cos(2*math.pi*k/32),math.sin(2*math.pi*k/32)] for k in range(32)]); W=np.array([.24]+[.76/32]*32)
def run(h,seed=0,N=20000,snap=0.7):
    x=np.random.default_rng(seed).standard_normal((N,2)); t=3.2; at=None
    while t>0.02+1e-12:
        dt=min(h,t-0.02); al=math.exp(-t/2); v=max(.0018,1-math.exp(-t)+.0018*math.exp(-t))
        D=x[:,None,:]-al*A[None]; L=np.log(W)-(D**2).sum(2)/(2*v); L-=L.max(1)[:,None]; P=np.exp(L); P/=P.sum(1)[:,None]
        sc=-(P[...,None]*D).sum(1)/v; x=x+dt*(0.5*x+0.5*sc); t-=dt
        if at is None and t<=snap: r=np.linalg.norm(x,axis=1); at=(float(np.mean(r<0.45)),float(np.mean(np.abs(r-math.exp(-snap/2))<0.15)))
    r=np.linalg.norm(x,axis=1); return at,float(np.mean(r<0.45)),float(np.mean(np.abs(r-1)<0.3))
at,c,ring=run(0.022); print(f"  page step 0.022: at t=0.7 core(r<.45) {at[0]:.2f}; at end core {c:.3f} (target 0.24), ring |r-1|<.3 {ring:.3f} (target 0.76)")

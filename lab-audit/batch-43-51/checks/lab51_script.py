# Lab 51: the script's "+25% effective rank" over other starting points. Run: python3 lab51_script.py <repo root>
import sys, numpy as np
sys.path.insert(0, sys.argv[1]+"/proofs"); sys.dont_write_bytecode=True
import token_sphere_lab as T
def start(a,b):
    r=np.random.default_rng(a)
    return np.vstack([T.normalize_rows(np.array([1.,0,0])+0.35*r.normal(size=(26,3))), T.sample_sphere(22,3,seed=b)])
times=(2,7,15,20)
def run(X):
    out={}; Y=X.copy(); Z=X.copy()
    for s in range(1,401):
        Y=T.rk4_step(Y,0.05,6.0,np.eye(3),"softmax"); Z=T.rk4_step(Z,0.05,6.0,np.eye(3),"sinkhorn")
        if s*0.05 in times: out[int(s*0.05)]=(T.effective_rank(Y),T.effective_rank(Z))
    return out
base=run(start(19,21))
print("script's own start:",{t:f"{100*(z/y-1):+.0f}%" for t,(y,z) in base.items()})
res=[run(start(100+k,200+k)) for k in range(30)]
for t in times:
    g=np.array([z/y-1 for y,z in (r[t] for r in res)])
    print(f"30 other starts, t={t:2d}: median {100*np.median(g):+.0f}%, range {100*g.min():+.0f}..{100*g.max():+.0f}%, >=25% in {int((g>=.25).sum())}/30, Sinkhorn lower in {int((g<-1e-3).sum())}/30")
X=start(19,21)
for it in (10,12,120):
    A=T.sinkhorn_attention(X,6.0,it); print(f"Sinkhorn {it:3d} iterations: max|row-1| {abs(A.sum(1)-1).max():.1e}, max|col-1| {abs(A.sum(0)-1).max():.1e}")

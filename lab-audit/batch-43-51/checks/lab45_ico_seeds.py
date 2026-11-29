# Lab 45: is the icosahedron the typical (or lowest-loss) outcome? Run: python3 lab45_ico_seeds.py <repo root>
import sys, math, numpy as np
src=open(sys.argv[1]+"/proofs/superposition_platonic_lab.py").read()
ns={"np":np,"math":math}; exec(src[src.index("def train_superposition"):src.index("pentagon = train")],ns)
ideal=np.sort([63.435]*30+[116.565]*30+[180]*6)
test=np.random.default_rng(999); X=(test.random((12,200000))<.04)*test.random((12,200000))
rows=[]
for seed in list(range(24))+[19]:
    r=ns["train_superposition"](12,3,.96,3200,512,seed); W=np.array(r["vectors"]).T
    U=W/np.linalg.norm(W,axis=0); a=np.sort(np.degrees(np.arccos(np.clip(U.T@U,-1,1)))[np.triu_indices(12,1)])
    # bias is not returned by the script: refit it by gradient descent on the fixed W
    b=np.zeros((12,1)); sub=X[:,:20000]; H=W.T@(W@sub)
    m=v=0
    for t in range(1,600):
        pre=H+b; g=(2*(np.maximum(pre,0)-sub)*(pre>0)).mean(1,keepdims=True)
        m=.9*m+.1*g; v=.999*v+.001*g*g; b=b-.01*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
    mse=float((((np.maximum(W.T@(W@X)+b,0)-X)**2).sum(0)).mean())
    rows.append((seed,float(np.abs(a-ideal).max()),mse))
ico=[m for s,e,m in rows[:-1] if e<5]; oth=[m for s,e,m in rows[:-1] if e>=5]
print(f"seeds 0..23: {len(ico)}/24 within 5 deg of an icosahedron")
print(f"  test MSE: icosahedral {np.mean(ico):.5f} (min {min(ico):.5f}); other geometries {np.mean(oth):.5f} (min {min(oth):.5f})")
print(f"  page's seed 19: max angle error {rows[-1][1]:.1f} deg, MSE {rows[-1][2]:.5f}")

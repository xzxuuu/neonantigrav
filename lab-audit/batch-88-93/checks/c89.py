# usage: python3 c89.py <dir with proofs/>   (lab 89: page fib preset, Babai failure, LLL success rate)
import sys,numpy as np; sys.path.insert(0,sys.argv[1]+'/proofs')
import lattice_pq_crypto_lab as m
G=np.array([[1,.5],[0,3**.5/2]]);rng=np.random.default_rng(1)
for name,U in [('page default k=5',[[13,8],[8,5]]),('script k=8',[[55,34],[34,21]]),('page k=1',[[2,1],[1,1]]),('page k=9',[[89,55],[55,34]])]:
    B=G@np.array(U);fail={}
    for r in (.2,.35,.45):
        bad=0
        for _ in range(1500):
            v=G@rng.integers(-5,6,2);t=rng.uniform(0,2*np.pi);bad+=np.linalg.norm(m.babai_nearest_plane(B,v+r*np.array([np.cos(t),np.sin(t)]))-v)>1e-6
        fail[r]=round(100*bad/1500,1)
    print(name,'det U',round(np.linalg.det(U)),'H',round(m.hadamard_ratio(B),4),'fail% by radius',fail)
# Kannan: how often does one random instance succeed (page retries until success)
ok=tot=0
for s in range(120):
    g=np.random.default_rng(s);q=97;A=g.integers(0,q,(8,4));S=g.integers(0,q,4);e=np.clip(np.round(g.normal(0,.95,8)),-2,2).astype(int);b=(A@S+e)%q
    cols=[m.gauss_elim_mod_q(A[:4],np.eye(4,dtype=int)[c],q) for c in range(4)]
    if any(c is None for c in cols): continue
    Ab=(A[4:]@np.array(cols).T)%q;K=np.zeros((9,9));K[:4,:4]=np.eye(4);K[4:8,:4]=Ab;K[4:8,4:8]=q*np.eye(4);K[:8,8]=b;K[8,8]=1
    R=m.lll_reduce(K,.99)[0];tot+=1
    ok+=any(np.array_equal(np.round(R[:8,c])*np.sign(R[8,c]),e) for c in range(9) if abs(round(R[8,c]))==1)
print('Kannan single-instance success',ok,'/',tot)

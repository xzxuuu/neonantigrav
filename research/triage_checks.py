#!/usr/bin/env python3
"""
Spot checks behind research/TRIAGE.md (discoveries #09, #21, #42, #43, #46-#49).

    python3 -B research/triage_checks.py      # NumPy + PyTorch (import only), CPU, a few minutes

Reads the repository, writes nothing. Classifier data come from each script's own
generator. These are triage checks, not a full audit: no assertions.
"""
import itertools, json, math, sys
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import topo_chern_arctic_discovery as C, symplectic_maxwell_arago_discovery as O, ising_turbulence_chaos_discovery as I, modular_heegner_discovery as M
rng=np.random.default_rng(1)
print('#46 sigma vortex | published-naive | wrap-then-sum | TL1 saved')
for s,v,saved in [(0.04,.005,.9962),(0.08,.01,.983),(0.14,.02,.9105),(0.22,.03,.8125),(0.32,.045,.6793),(0.6,.08,.503)]:
    # same generator, with the raw float measurement recomputed from the same stream
    r1=np.random.default_rng(7); r2=np.random.default_rng(7)
    X,y,na=C.make_disordered_chern_batch(4000,s,v,r1)
    ms=np.concatenate([np.linspace(-1.88,-.12,30),np.linspace(-3.4,-2.12,15),np.linspace(2.12,3.4,15),np.linspace(.12,1.88,30)])
    lib=np.stack([C.qwz_berry_plaquettes(float(m),nk=16)[0].reshape(-1) for m in ms])
    p=r2.integers(0,90,size=4000); F=lib[p]+r2.normal(0,s,(4000,256)).astype(np.float32)
    m=r2.random((4000,256))<v; sg=r2.choice(np.array([-1.,1.],dtype=np.float32),size=(4000,256)); F=np.where(m,F+sg*2*math.pi,F)
    dr=r2.random((4000,256))<.2; F=np.where(dr,0,F)
    W=np.angle(np.exp(1j*F))
    pred=np.clip(np.round(W.sum(1)/(2*math.pi)/0.8),-1,1)+1
    pred2=np.clip(np.round(W.sum(1)/(2*math.pi)),-1,1)+1
    print(s,v,'| %.4f | %.4f (rescaled for 20%% dropout %.4f) | %.4f'%(na,(pred2==y).mean(),(pred==y).mean(),saved))
print('#48 sigma | published naive | pooled-link angle | TL1 saved')
for s,saved in [(0.15,.9975),(0.25,.9822),(0.35,.9247),(0.5,.7775),(0.65,.6065),(0.85,.42)]:
    X,y,na=O.make_turbulent_oam_batch(4000,s,0.25,np.random.default_rng(7))
    Z=X[:,:128].astype(float)+1j*X[:,128:].astype(float)
    ell=np.clip(np.round(np.angle(Z.sum(1))*32/(2*math.pi)),-2,2)+2
    print(s,'| %.4f | %.4f | %.4f'%(na,(ell==y).mean(),saved))
import ising_turbulence_chaos_discovery as I, modular_heegner_discovery as M
primes=M.first_k_odd_primes(64,start=5)
cm,ntr,nte=M.build_elliptic_banks(primes)
print('#47 banks cm',cm.shape,'noncm train',ntr.shape,'test',nte.shape,'unique cm rows',len(np.unique(cm,axis=0)))
rng=np.random.default_rng(3)
print('sigma | published zero-spike | threshold tuned on train | tuned 2-feature logistic | TL1 saved')
for sg,saved in [(0.08,.9885),(0.12,.9878),(0.18,.9885),(0.24,.9895),(0.32,.9407),(0.4,.7963)]:
    def raw(nc,n):
        y=rng.integers(0,2,n)
        X=np.where(y[:,None]==1,cm[rng.integers(0,len(cm),n)],nc[rng.integers(0,len(nc),n)])
        X=np.abs(X+rng.normal(0,sg,X.shape)); m=rng.random(X.shape)>=0.25
        return X,m,y
    Xa,ma,ya=raw(ntr,8000); Xb,mb,yb=raw(nte,4000)
    best=max(((t,c,(( ((Xa<t)&ma).sum(1)/ma.sum(1)>c)==ya).mean()) for t in np.linspace(.02,.5,25) for c in np.linspace(.05,.8,76)),key=lambda r:r[2])
    t,c,_=best; a=((((Xb<t)&mb).sum(1)/mb.sum(1)>c)==yb).mean()
    def feats(X,m): 
        return np.stack([((X<k*sg+0.02)&m).sum(1)/m.sum(1) for k in (0.7,1.5,2.5)]+[(np.minimum(X,1)**p*m).sum(1)/m.sum(1) for p in (1,2,4)]+[np.ones(len(X))],1)
    A=feats(Xa,ma); w=np.zeros(A.shape[1])
    for _ in range(25):
        p=1/(1+np.exp(-np.clip(A@w,-30,30))); H=(A*(p*(1-p))[:,None]).T@A+1e-3*np.eye(len(w)); w+=np.linalg.solve(H,A.T@(ya-p)-1e-3*w)
    b=(((feats(Xb,mb)@w)>0)==yb).mean()
    za=M.make_noisy_modular_batch(cm,nte,4000,sg,0.25,np.random.default_rng(5))[2]
    print(sg,'| %.4f | %.4f | %.4f | %.4f'%(za,a,b,saved))
# 49
S_tr,y_tr=I.generate_ising_16x16_bank(2400,np.random.default_rng(4926))
S_te,y_te=I.generate_ising_16x16_bank(1000,np.random.default_rng(4999))
rng=np.random.default_rng(11)
print('#49 p_flip | published clean-centroid | same (|m|,E) refit at test noise | TL1 saved')
for pf,saved in [(0.05,.8143),(0.1,.802),(0.15,.773),(0.2,.7777),(0.25,.7457),(0.3,.6627),(0.35,.5337)]:
    def obs(S):
        _,m,e=I.corrupt_and_extract_structure_factor(S,pf,0.25,rng); return np.stack([m,e],1)
    A=obs(S_tr); B=obs(S_te)
    mu=A.mean(0); sd=A.std(0)
    def F(X):
        Z=(X-mu)/sd; m,e=Z[:,0],Z[:,1]; return np.stack([np.ones(len(X)),m,e,m*m,e*e,m*e],1)
    FA=F(A); W=np.zeros((6,3)); Y=np.eye(3)[y_tr]
    for _ in range(4000):
        Z=FA@W; Z-=Z.max(1,keepdims=True); P=np.exp(Z); P/=P.sum(1,keepdims=True); W+=0.3*FA.T@(Y-P)/len(A)
    acc=(np.argmax(F(B)@W,1)==y_te).mean()
    cl=I.corrupt_and_extract_structure_factor(S_tr,0,0,rng); C=np.stack([[cl[1][y_tr==c].mean(),cl[2][y_tr==c].mean()] for c in range(3)])
    pub=(np.argmin(((B[:,None]-C[None])**2).sum(2),1)==y_te).mean()
    print(pf,'| %.4f | %.4f | %.4f'%(pub,acc,saved))

print('--- stored values')
q = json.load(open(HERE / 'qec_tda_threshold_data.json'))
print('#09 same file, two runs:', q['isotropy_critical_points'], {k: q['noise_models']['iso'][k] for k in ('p_c_mwpm', 'p_wind_r2')})
t = json.load(open(HERE / 'cryo_spacetime_qec_data.json'))
print('#43 thresholds:', t['thresholds'])
print('--- mathematics')
S2 = lambda X: -np.log(np.linalg.norm(X @ X.T) ** 2 / np.linalg.norm(X) ** 4)
U, _, Vt = np.linalg.svd(np.random.default_rng(0).standard_normal((6, 6)))
Q, _ = np.linalg.qr(np.random.default_rng(1).standard_normal((6, 6)))
print('#21 S2 of polar factor / unrelated rotation / identity:', S2(U @ Vt), S2(Q), S2(np.eye(6)))
H = sum(np.array_equal(M @ M.T, 4 * np.eye(4)) for M in (np.array(s).reshape(4, 4) for s in itertools.product([-1, 1], repeat=16)))
print('#42 signed permutations + half-Hadamard matrices:', 384, '+', H, '=', 384 + H)

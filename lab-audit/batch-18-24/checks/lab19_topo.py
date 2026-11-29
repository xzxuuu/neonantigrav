# python3 lab-audit/batch-18-24/checks/lab19_topo.py   (from repo root)
import json,subprocess,numpy as np
d=json.loads(subprocess.check_output(["node","lab-audit/batch-18-24/checks/lab19_topo.js"]))
sx=np.array([[0,1],[1,0]]);sy=np.array([[0,-1j],[1j,0]]);sz=np.diag([1,-1])
def H(kx,ky,m): return np.sin(kx)*sx+np.sin(ky)*sy+(m+np.cos(kx)+np.cos(ky))*sz
def chern(m,n=60):   # (1/4pi) integral dhat.(dx dhat x dy dhat), lower-band sign fixed by FHS below
    k=np.linspace(-np.pi,np.pi,n,endpoint=False)
    U=np.array([[np.linalg.eigh(H(a,b,m))[1][:,0] for b in k] for a in k])
    l1=(U.conj()*np.roll(U,-1,0)).sum(-1); l2=(U.conj()*np.roll(U,-1,1)).sum(-1)
    return np.angle(l1*np.roll(l2,-1,0)/np.roll(l1,-1,1)/l2).sum()/2/np.pi
print("own Chern (Berry curvature = +arg of loop):",{m:round(chern(m),3) for m in (-2.5,-1,1,2.5)})
def ribbon(kx,m,ny=10):
    T=0.5*sz-0.5j*sy; M=np.zeros((2*ny,2*ny),complex)
    for y in range(ny):
        M[2*y:2*y+2,2*y:2*y+2]=np.sin(kx)*sx+(m+np.cos(kx))*sz
        if y<ny-1: M[2*y:2*y+2,2*y+2:2*y+4]=T; M[2*y+2:2*y+4,2*y:2*y+2]=T.conj().T
    return M
for m,k in ((-1,0.25),(1,np.pi-0.25)):
    e,v=np.linalg.eigh(ribbon(k,m)); dH=(ribbon(k+1e-5,m)-ribbon(k-1e-5,m))/2e-5; y=np.repeat(np.arange(10),2)
    for i in np.argsort(abs(e))[:2]:
        p=v[:,i]; print(f"m={m}: edge <y>={np.dot(abs(p)**2,y):.2f} of 0..9, dE/dkx={np.vdot(p,dH@p).real:+.3f}")
err=max(np.abs(np.sort(q["E_k0"])-np.linalg.eigvalsh(ribbon(0.0,float(m)))).max() for m,q in d["qwz"].items())
print("page Jacobi vs numpy ribbon spectrum, max diff:",err)
for m,q in d["qwz"].items():
    bulk=min(abs(np.linalg.eigvalsh(H(a,b,float(m)))).min() for a in np.linspace(-np.pi,np.pi,41) for b in np.linspace(-np.pi,np.pi,41))
    print(f"m={m}: shows '{q['stat']}' / '{q['caption']}'  bulk gap={2*bulk:.3f}")
nz=np.array(d["noise"]); e=0; flips=[]
for r in d["ssh"]:
    a=.3 if r["noise"] else 0; v=1+a*nz[0::2]; w=r["w"]*(1+a*nz[1::2][:9])
    M=np.zeros((20,20))
    for c in range(10):
        M[2*c,2*c+1]=M[2*c+1,2*c]=v[c]
        if c<9: M[2*c+1,2*c+2]=M[2*c+2,2*c+1]=w[c]
    e=max(e,abs(np.abs(np.linalg.eigvalsh(M)).min()-r["E0"]))
    r["lnratio"]=np.log(w).mean()-np.log(v).mean()
    if r["noise"] and r["stat"].startswith(("W=1","W=0")) and (r["lnratio"]>0)!=r["stat"].startswith("W=1"): flips.append((r["w"],r["stat"],round(float(r["lnratio"]),3)))
print("SSH page |E0| vs numpy, max diff:",e)
print("noise on: W label disagrees with sign(<ln w>-<ln v>) of the actual bonds at",flips)
for noise in (False,True):
    for w in (0.5,1.0,1.04,1.1,1.2,1.4,1.8,2.2):
        r=next(r for r in d["ssh"] if r["noise"]==noise and r["w"]==w)
        print(f"noise={noise} w={w}: '{r['stat']}' weight on outer 3+3 sites={r['edge']:.2f}")
print("errors",d["errors"],"bad",d["bad"])

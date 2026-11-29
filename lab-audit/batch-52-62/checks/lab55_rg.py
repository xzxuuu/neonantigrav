# Lab 55: independent 2nd-order cumulant on the sqrt(3) block lattice + flow tests. Run: python3 <this file>
import numpy as np, math, itertools
w=complex(.5,math.sqrt(3)/2)
pos=lambda u,v:u+v*w
dist=lambda a,b:abs(a-b)
A1=pos(2,-1);A2=pos(1,1)
tri=[0,1,w]
B={(i,j):[i*A1+j*A2+t for t in tri] for i in range(-3,4) for j in range(-3,4)}
cen=lambda k:sum(B[k])/3
nbrs=[k for k in B if abs(dist(cen(k),cen((0,0)))-math.sqrt(3))<1e-9]
def bonds(a,b,d): return [(i,j) for i in range(3) for j in range(3) if abs(dist(B[a][i],B[b][j])-d)<1e-9]
print('inter-block NN/NNN bonds for each of 6 neighbours:',[(len(bonds((0,0),k,1)),len(bonds((0,0),k,math.sqrt(3)))) for k in nbrs])
def geom(t):
    mids=[k for k in nbrs if abs(dist(cen(k),cen(t))-math.sqrt(3))<1e-9]
    same=diff=0
    for x in mids:
        for _,i in bonds((0,0),x,1):
            for j,_ in bonds(x,t,1):
                same+=i==j;diff+=i!=j
    return len(mids),same,diff
G1=geom((1,0));G2=geom((1,1))
print('NN target: mids,same,diff',G1,' NNN target:',G2)
def step(K1,K2):
    e,f=math.exp(3*K1),math.exp(-K1);m=(e+f)/(e+3*f);q=(e-f)/(e+3*f);m2=m*m
    c=lambda g:K1*K1*m2*(g[1]*(1-m2)+g[2]*(q-m2))
    return np.array([(2*K1+3*K2)*m2+c(G1), c(G2)])
def jac(p,h=1e-6): return np.array([(step(*(p+h*e))-step(*(p-h*e)))/(2*h) for e in np.eye(2)]).T
p=np.array([.28,0.])
for _ in range(60): p=p-np.linalg.solve(jac(p)-np.eye(2),step(*p)-p)
J=jac(p);ev,V=np.linalg.eig(J);o=np.argsort(-abs(ev));ev=ev[o];V=V[:,o]
print('fixed point',p.round(6),'eigenvalues',ev.round(6),'nu',math.log(math.sqrt(3))/math.log(ev[0]))
print('Jacobian (dK2\'/dK2 = J[1,1]):\n',J.round(6))
# critical K1 at K2=0 versus Onsager ln3/4
lo,hi=0.1,0.5
for _ in range(50):
    mid=(lo+hi)/2;x=np.array([mid,0.])
    for s in range(40):
        x=step(*x)
        if x[0]>1 or x[0]<.05: break
    lo,hi=(lo,mid) if x[0]>p[0] else (mid,hi)
print('K1c at K2=0 from this map',round(mid,5),'exact',round(math.log(3)/4,5))
# unstable manifold, then distance to it after n steps for off-manifold starts (the page's initial orbits)
M=[]
for s in (+1,-1):
    x=p+s*1e-5*V[:,0].real*np.sign(V[0,0].real)
    for it in range(40):
        seg=[x+(step(*x)-x)*t for t in np.linspace(0,1,2)]
        M.append(x);x=step(*x)
        if not(0.02<x[0]<0.7):break
    # densify
dense=[]
for s in (+1,-1):
    for t in np.linspace(0,1,400):
        x=p+s*1e-4*(ev[0].real**t)*V[:,0].real*np.sign(V[0,0].real)
        for it in range(30):
            if 0.0<x[0]<0.8: dense.append(x.copy())
            else:break
            x=step(*x)
dense=np.array(dense)
for start in [(0.24,0.16),(0.28,-0.14),(0.16,0.12),(0.34,0.08),(0.22,-0.10),(0.30,0.16)]:
    x=np.array(start);d=[];tr=[]
    for n in range(4):
        d.append(float(np.min(np.linalg.norm(dense-x,axis=1))));tr.append(x.round(3).tolist());x=step(*x)
        if not(0<x[0]<0.8):break
    print('start',start,'distance to unstable curve after 0,1,2,3 steps',[round(v,4) for v in d],'K2 along orbit',[t[1] for t in tr])

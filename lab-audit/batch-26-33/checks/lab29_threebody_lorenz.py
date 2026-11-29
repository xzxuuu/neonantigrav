#!/usr/bin/env python3
# Own checks for lab 29. Run from the project root: python3 <path>/lab29_threebody_lorenz.py
import numpy as np, math
from scipy.integrate import solve_ivp
P=np.array([[-0.97000436,0.24308753],[0.97000436,-0.24308753],[0,0]])
V=np.array([[0.466203685,0.432365730],[0.466203685,0.432365730],[-0.932407370,-0.864731460]])
T=6.32591398
def acc(r,eps2=0.0):
    a=np.zeros((3,2))
    for i in range(3):
        for j in range(i+1,3):
            d=r[j]-r[i]; r2=d@d+eps2; f=d/(r2*math.sqrt(r2)); a[i]+=f; a[j]-=f
    return a
def rhs(t,y): return np.concatenate([y[6:], acc(y[:6].reshape(3,2)).ravel()])
y0=np.concatenate([P.ravel(),V.ravel()])
s=solve_ivp(rhs,(0,T),y0,method='DOP853',rtol=1e-13,atol=1e-13)
print("closure of the 8-digit initial conditions (accurate integrator): positions",np.linalg.norm(s.y[:6,-1]-y0[:6]))

def page_run(mode,tmax,v=None,p=None):
    r=P.copy(); u=V.copy(); eps2=0.002 if mode=='chaos' else 0.0
    if mode=='chaos': u[2,0]*=1.03
    if mode=='lag':
        R=0.85; vc=math.sqrt(1/(math.sqrt(3)*R))
        a=np.array([2*math.pi*k/3 for k in range(3)])
        r=R*np.c_[np.cos(a),np.sin(a)]; u=vc*np.c_[-np.sin(a),np.cos(a)]
    dt=0.0045; a0=acc(r,eps2); out=[]; n=int(tmax/dt)
    for k in range(n+1):
        if k%200==0:
            ke=0.5*(u**2).sum(); pe=0; ds=[]
            for i in range(3):
                for j in range(i+1,3):
                    d=np.linalg.norm(r[j]-r[i]); ds.append(d); pe-=1/max(0.05,d)
            com=r.mean(0); L=sum((r[i,0]-com[0])*u[i,1]-(r[i,1]-com[1])*u[i,0] for i in range(3))
            out.append((k*dt,ke+pe,L,min(ds),max(ds),r.copy()))
        r=r+u*dt+0.5*a0*dt*dt; a1=acc(r,eps2); u=u+0.5*(a0+a1)*dt; a0=a1
    return out
# wall-clock seconds at 60 fps = sim time / (5*0.0045*60)
rate=5*0.0045*60
for mode in ('fig8','chaos','lag'):
    o=page_run(mode,400)
    E=np.array([x[1] for x in o]); L=np.array([x[2] for x in o]); mx=np.array([x[4] for x in o]); t=np.array([x[0] for x in o])
    print(f"\n{mode}: E readout start {E[0]:+.3f}, range [{E.min():+.3f},{E.max():+.3f}], values to 3 d.p. {len(set(np.round(E,3)))}; L [{L.min():+.3f},{L.max():+.3f}]; largest pair distance {mx.max():.2f}")
    if mode=='lag':
        side=0.85*math.sqrt(3); br=t[np.argmax(np.abs(mx-side)>0.05*side)]
        print(f"   Lagrange triangle distorts by >5% at sim t={br:.1f} (~{br/rate:.0f} s on screen)")
# is +3% chaotic? shadow-trajectory Lyapunov estimate with renormalisation
def lyap(scale,eps2,tmax=600,dtn=2.0):
    y=y0.copy(); y[10]*=scale
    def f(t,z): return np.concatenate([z[6:],acc(z[:6].reshape(3,2),eps2).ravel()])
    d0=1e-8; z=y.copy(); z[0]+=d0; S=0; hist=[]; t=0
    while t<tmax:
        a=solve_ivp(f,(0,dtn),y,method='DOP853',rtol=1e-11,atol=1e-12).y[:,-1]
        b=solve_ivp(f,(0,dtn),z,method='DOP853',rtol=1e-11,atol=1e-12).y[:,-1]
        # remove centre-of-mass drift from the separation
        d=np.linalg.norm(b-a); S+=math.log(d/d0); z=a+(b-a)*d0/d; y=a; t+=dtn
        if t in (100,300,600): hist.append((t,S/t))
    return hist
for sc,e in ((1.0,0.0),(1.03,0.002),(1.03,0.0)):
    print(f"Lyapunov estimate (vx3 x{sc}, softening {e}):",[(t,round(l,4)) for t,l in lyap(sc,e)],"(regular motion tends to 0 like ln t / t)")

# Lorenz: long-run exponents and the page's readout words
def lor(s):
    x,y,z=s; return np.array([10*(y-x),x*(28-z)-y,x*y-8/3*z])
def rk(s,h):
    a=lor(s);b=lor(s+h/2*a);c=lor(s+h/2*b);d=lor(s+h*c); return s+h/6*(a+2*b+2*c+d)
def spectrum(tmax):
    sol=np.array([1.0,1,20]); h=0.005
    for _ in range(4000): sol=rk(sol,h)
    def F(y):
        x,Y,z=y[:3]; J=np.array([[-10,10,0],[28-z,-1,-x],[Y,x,-8/3]]); return np.concatenate([lor(y[:3]),(J@y[3:].reshape(3,3)).ravel()])
    Q=np.eye(3); S=0; n=int(tmax/h)
    y=np.concatenate([sol,Q.ravel()])
    for k in range(1,n+1):
        y=rk_g(F,y,h)
        if k%10==0:
            Q,R=np.linalg.qr(y[3:].reshape(3,3)); S=S+np.log(abs(np.diag(R))); y[3:]=Q.ravel()
    l=S/(n*h); return l, 2+(l[0]+l[1])/abs(l[2])
def rk_g(F,y,h):
    a=F(y);b=F(y+h/2*a);c=F(y+h/2*b);d=F(y+h*c); return y+h/6*(a+2*b+2*c+d)
for tm in (60,1000):
    l,D=spectrum(tm); print(f"Lorenz exponents over t={tm}: {np.round(l,3)}  D_KY={D:.4f}")
a=np.array([1.0,1,20]); b=np.array([1.001,1,20]); n=0; diff=0; split=0; first=None; locked_after=0; split_same=0
for f in range(1,36001):
    a=rk(a,0.008); b=rk(b,0.008); sep=np.linalg.norm(a-b)
    if sep>8 and first is None: first=f
    if first:
        n+=1
        if sep<=8: locked_after+=1
        else:
            split+=1; split_same+= (np.sign(a[0])==np.sign(b[0]))
print(f"first 'SPLIT WINGS' at {first/60:.1f} s; afterwards the word is 'Locked' {locked_after/n:.0%} of the time; "
      f"while it says SPLIT WINGS both points are on the same wing {split_same/split:.0%} of the time")

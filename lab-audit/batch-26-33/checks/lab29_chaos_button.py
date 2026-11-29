#!/usr/bin/env python3
# Is the "+3% Chaos" outcome physics, softening, or step size? Run from the project root.
import numpy as np, math, os
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'lab29_threebody_lorenz.py')).read()
exec(src[:src.index("# wall-clock")])
from scipy.integrate import solve_ivp
def stats(r,u,eps2):
    ke=0.5*(u**2).sum(); pe=pes=0; ds=[]
    for i,j in ((0,1),(0,2),(1,2)):
        d=np.linalg.norm(r[j]-r[i]); ds.append(d); pe-=1/max(0.05,d); pes-=1/math.sqrt(d*d+eps2)
    return ke+pe, ke+pes, min(ds), max(ds)
def verlet(eps2,dt,tmax=400):
    r=P.copy();u=V.copy();u[2,0]*=1.03;a=acc(r,eps2);rows=[]
    for k in range(int(tmax/dt)+1):
        rows.append((k*dt,)+stats(r,u,eps2))
        r=r+u*dt+0.5*a*dt*dt;b=acc(r,eps2);u=u+0.5*(a+b)*dt;a=b
    return np.array(rows)
def show(name,m):
    far=m[m[:,4]>5]
    print(f"{name}: shown E [{m[:,1].min():+.3f},{m[:,1].max():+.3f}] matching-potential E [{m[:,2].min():+.4f},{m[:,2].max():+.4f}] "
          f"min separation {m[:,3].min():.3f}; max separation {m[:,4].max():.1f}; breaks up at t={far[0,0]:.1f}" if len(far) else
          f"{name}: shown E [{m[:,1].min():+.3f},{m[:,1].max():+.3f}] matching-potential E [{m[:,2].min():+.4f},{m[:,2].max():+.4f}] "
          f"min separation {m[:,3].min():.3f}; max separation {m[:,4].max():.2f}; stays bound")
show("page (eps2=.002, dt=.0045)",verlet(0.002,0.0045))
show("eps2=.002, dt=.00045      ",verlet(0.002,0.00045,120))
show("no softening, dt=.0045    ",verlet(0.0,0.0045))
for eps2 in (0.0,0.002):
    y=np.concatenate([P.ravel(),V.ravel()]); y[10]*=1.03
    s=solve_ivp(lambda t,z:np.concatenate([z[6:],acc(z[:6].reshape(3,2),eps2).ravel()]),(0,400),y,method='DOP853',rtol=1e-11,atol=1e-12,t_eval=np.arange(0,400,0.05))
    show(f"accurate integrator eps2={eps2}", np.array([(t,)+stats(z[:6].reshape(3,2),z[6:].reshape(3,2),eps2) for t,z in zip(s.t,s.y.T)]))

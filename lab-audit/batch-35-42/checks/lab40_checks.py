# Lab 40 checks. Run: python3 lab40_checks.py   (needs numpy, scipy)
import numpy as np
from scipy.integrate import quad
G=137.50776405003785
def pts(a,N=360):
    n=np.arange(1,N+1);t=n*np.radians(a);return np.c_[np.sqrt(n)*np.cos(t),np.sqrt(n)*np.sin(t)]
def stats(a,window):
    P=pts(a);D=np.hypot(*(P[:,None]-P[None]).transpose(2,0,1));np.fill_diagonal(D,np.inf)
    if window:
        i=np.arange(360);D=np.where(abs(i[:,None]-i[None])<=60,D,np.inf)
    d=D[40:300].min(1);return d.min(),d.std()/d.mean()
print("angle        dmin   CV   (page window) | brute-force dmin CV   HUD label")
for name,a in (("golden",G),("-0.2",G-.2),("+0.2",G+.2),("sqrt2",210.883118),("pi",114.591559),("5/13",138.461538),("slider min",136.5),("slider max",138.5)):
    w=stats(a,True);b=stats(a,False);lab="Fibonacci (21,34,55)" if abs(a-G)<.03 else "Rational spoke capture"
    print(f"{name:10s} {w[0]:.3f} {w[1]:.3f} | {b[0]:.3f} {b[1]:.3f}   {lab}")
for name,x in (("sqrt2",2-2**.5),("pi",1/np.pi)): print(name,"turn fraction",x,"is irrational")
sc=[(stats(a,False)[0],a) for a in np.arange(136.5,138.5001,.002)]
print("largest dmin on slider range:",max(sc))
x1,y1,g=2.6,1.0,9.81
def table(f,u0,u1,n=420):
    u=np.linspace(u0,u1,n+1);x,y=f(u);ds=np.hypot(np.diff(x),np.diff(y));return np.sum(ds/np.sqrt(np.maximum(1e-9,2*g*(y[1:]+y[:-1])/2)))
Rc=(x1*x1+y1*y1)/(2*y1);yc=y1-Rc;p0=np.arcsin(-yc/Rc)
circ=quad(lambda p:Rc/np.sqrt(2*g*(yc+Rc*np.sin(p))),p0,np.pi/2,limit=400)[0]
par=quad(lambda u:np.hypot(x1,y1*(2-2*u))/np.sqrt(2*g*y1*(2*u-u*u)),0,1,limit=400)[0]
print("arc exact %.4f page table %.4f"%(circ,table(lambda p:(x1-Rc*np.cos(p),yc+Rc*np.sin(p)),p0,np.pi/2)))
print("parabola exact %.4f page table %.4f"%(par,table(lambda u:(x1*u,y1*(2*u-u*u)),0,1)))
from scipy.optimize import brentq
th=brentq(lambda t:(t-np.sin(t))/(1-np.cos(t))-x1/y1,.1,6.2);R=y1/(1-np.cos(th));Tc=th*np.sqrt(R/g);Tl=np.sqrt(2*(x1*x1+y1*y1)/(g*y1))
print("theta1 %.7f cycloid %.4f line %.4f saving %.2f%% tautochrone %.5f"%(th,Tc,Tl,100*(1-Tc/Tl),np.pi*np.sqrt(1/g)))

# python3 lab-audit/batch-18-24/checks/lab24_caustic.py   (from repo root)
import json,subprocess,numpy as np
from scipy.special import j0
d=json.loads(subprocess.check_output(["node","lab-audit/batch-18-24/checks/lab24_caustic.js"]))
t,v=np.array(d["j0"]).T; print("page J0 vs scipy, max err",np.abs(v-j0(t)).max())
x,w=np.polynomial.legendre.leggauss(600); u=(x+1)/2; w=w/2
xi=np.arange(135)/134*1.68*1.42
def prof(mode,F):
    U=-2j*np.pi*F*np.exp(1j*np.pi*F*xi**2)*((w*u*np.exp(1j*np.pi*F*u*u))[None,:]*j0(2*np.pi*F*np.outer(xi,u))).sum(1)
    return np.abs(U if mode=="pin" else 1-U)**2
err=max(np.abs(np.array(r["prof"])-prof(r["mode"],r["F"])).max() for r in d["f"]); print("page radial profile vs 600-pt Gauss, max abs diff over all F and both modes:",round(err,5))
bad=[(r["F"],r["stat"]) for r in d["f"] if r["mode"]=="disk" and "I(0)=1.00" not in r["stat"]]; print("disk readouts not 1.00:",bad[:5])
for r in d["f"]:
    if r["F"] in (1.0,2.0,3.0,3.5): print(r["mode"],r["F"],"|",r["stat"],"|",r["hud"])
print("mod-mode readouts",d["mod"])
for F in (0.5,1.0,3.5,6.0):
    p=prof("disk",F); s=(xi>=0.08)&(xi<=0.85)
    fine=np.linspace(0,0.85,4000); U=-2j*np.pi*F*np.exp(1j*np.pi*F*fine**2)*((w*u*np.exp(1j*np.pi*F*u*u))[None,:]*j0(2*np.pi*F*np.outer(fine,u))).sum(1); I=np.abs(1-U)**2
    area=np.sum(I*fine)/np.sum(fine); m=fine>=0.08
    print(f"F={F}: disk shadow darkest {I[m].min():.4f} (1/min={1/I[m].min():.1f}), area-averaged over xi<0.85 {area:.3f} (1/avg={1/area:.2f})")
# envelope = intersection of neighbouring lines (true tangency), against the curves the page draws
def isect(p1,d1,p2,d2): a=np.linalg.solve(np.column_stack([d1,-d2]),p2-p1)[0]; return p1+a*d1
def refl(t,src):
    P=np.array([np.cos(t),np.sin(t)]); di=np.array([1.,0]) if src is None else (P-src)/np.linalg.norm(P-src); return P,di-2*np.dot(di,-P)*(-P)
for name,src,curve in (("nephroid",None,lambda t:np.array([3*np.cos(t)-np.cos(3*t),3*np.sin(t)-np.sin(3*t)])/4),
                       ("cardioid",np.array([-1.,0]),lambda t:np.array([2*np.cos(t)-np.cos(2*t),2*np.sin(t)-np.sin(2*t)])/3)):
    e=max(np.linalg.norm(isect(*refl(t-1e-5,src),*refl(t+1e-5,src))-curve(t)) for t in np.linspace(-1.4,1.4,57) if abs(t)>0.05)
    print(name,"envelope of reflected rays vs drawn curve, max distance",f"{e:.1e}")
# is the script's modular 'tangency' test able to fail?  (any multiplier, same formula (m p + q)/(m+1))
for mm in (3.0,2.2,5.7):
    r=0
    for t in np.linspace(.1,1.2,20):
        p=np.exp(1j*t); q=np.exp(7.31j*t); pt=(mm*p+q)/(mm+1); dv=(q-p)/abs(q-p); r=max(r,abs(((pt-p)*np.conj(dv)).imag))
    print(f"unrelated chords e^it -> e^7.31it, point (m p+q)/(m+1), m={mm}: 'tangency error' {r:.1e}")
print("errors",d["errors"],"bad",d["bad"])

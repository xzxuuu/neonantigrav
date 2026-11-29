# Own check of lab 44 prolate part (numpy, scipy). Run: python3 lab44_prolate.py <repo root>
import sys, numpy as np
from scipy.integrate import solve_ivp
src=open(sys.argv[1]+"/proofs/prolate_lorentz_lab.py").read()
ns={"np":np,"math":__import__("math")}
exec(src[src.index("def prolate_negative_eigs"):src.index("# In Connes-Moscovici (PNAS")],ns)
Z=np.array([14.134725,21.022040,25.010858,30.424876,32.935062,37.586178,40.918719,43.327073,48.005151,49.773832,52.970321,56.446248,59.347044,60.831779,65.112544,67.079811,69.546402,72.067158,75.704691,77.144840])
print("1) script's matrix, same code, different basis size M (2*sqrt(-E_n), even sector, n=1,5,20)")
for lam in (1.0,2**0.5):
    for M in (260,520,1040,2080,4160):
        e,_=ns["prolate_negative_eigs"](lam,M); g=2*np.sqrt(e[:20])
        print(f"  lam={lam:.3f} M={M:5d}: n1={g[0]:.2f} n5={g[4]:.2f} n20={g[19]:.2f}  r={np.corrcoef(g,Z)[0,1]:.5f} mean|g-zeta|={np.mean(abs(g-Z)):.2f}")
print("2) r against zeta of sequences that know nothing about zeta")
n=np.arange(1,21)
for name,s in [("n",n),("n^0.8",n**0.8),("n/log(n+3)",n/np.log(n+3))]:
    print(f"  r({name}) = {np.corrcoef(s,Z)[0,1]:.5f}")
def wkb(lam,N):                      # count per parity: (g/2pi)(ln(2g/c)-1), c=2*pi*lam^2
    c=2*np.pi*lam**2; lo,hi=c,500.
    for _ in range(60):
        m=(lo+hi)/2
        lo,hi=(m,hi) if m/(2*np.pi)*(np.log(2*m/c)-1)<N else (lo,m)
    return m
print("3) leading semiclassical value of the n=20 level (+-1 level): lam=1 -> %.1f, lam=sqrt2 -> %.1f; zeta_20=%.2f"%(wkb(1,20),wkb(2**.5,20),Z[19]))
print("4) shooting, no basis: the regular solution at x=lam+ behaves as sin(c t + phi)/t (t=x/lam, c=2 pi lam^2); a self-adjoint domain fixes phi mod pi")
def phi(lam,g,T=60.0):
    c=2*np.pi*lam**2; E=(g/2)**2; t0=1+1e-7
    du=-(c*c+E)/2
    sol=solve_ivp(lambda t,y:[y[1]/(t*t-1), -(c*c*t*t+E)*y[0]],(t0,T),[1+du*(t0-1),(t0*t0-1)*du],rtol=1e-10,atol=1e-12,method="DOP853")
    u,p=sol.y[0,-1],sol.y[1,-1]/(T*T-1)
    return (np.arctan2(c*T*u, u+T*p)-c*T)%np.pi
def levels(lam,target,gmax):
    gs=np.arange(1.0,gmax,0.8); f=[np.angle(np.exp(2j*(phi(lam,g)-target))) for g in gs]; out=[]
    for i in range(len(gs)-1):
        if f[i]*f[i+1]<0 and abs(f[i]-f[i+1])<3:
            a,b,fa=gs[i],gs[i+1],f[i]
            for _ in range(25):
                m=(a+b)/2; fm=np.angle(np.exp(2j*(phi(lam,m)-target)))
                if fa*fm<=0: b=m
                else: a,fa=m,fm
            out.append(m)
    return np.array(out)
for lam,gmax in ((1.0,70),(2**.5,86)):
    for name,tg in (("phi=0",0.0),("phi=pi/2",np.pi/2)):
        L=levels(lam,tg,gmax)
        print(f"  lam={lam:.3f} {name}: {len(L)} levels below g={gmax}; last five {np.round(L[-5:],2)}")
        k=min(len(L),20)
        if lam>1.2: print("     first 20:",np.round(L[:20],2),"\n     mean |level-zeta_n| (n<=%d) = %.2f"%(k,np.mean(abs(L[:k]-Z[:k]))))
    ns_e,_=ns["prolate_negative_eigs"](lam,520); g=2*np.sqrt(ns_e[:20])
    print("  script's M=520 values, phi mod pi (constant would mean true eigenvalues):",np.round([phi(lam,x) for x in g[[4,9,14,19]]],2))
    print("  script M=520 first 20:",np.round(g,2))

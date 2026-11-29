# Own recomputation of figures that held up (labs 52,56,57,61,62). Run from the project root: python3 -B <this file>
import numpy as np, math, io, contextlib, re
r=np.random.default_rng(7)
# 52: m4 of K free +-1 matrices, and the K=2 / K=4 values
n=800;d=np.r_[np.ones(400),-np.ones(400)]
for K in (2,4):
    S=0
    for k in range(K):
        q,R=np.linalg.qr(r.normal(size=(n,n)));q*=np.sign(np.diag(R));S=S+(q*d)@q.T
    e=np.linalg.eigvalsh(S/math.sqrt(K));print(f'52  K={K}: m4 {np.mean(e**4):.3f} (2-1/K = {2-1/K}), m6 {np.mean(e**6):.3f} (free-cumulant 5-6/K+2/K^2 = {5-6/K+2/K**2:.3f})')
# 56: shadow edges from double roots of the radial potential (no BPT closed form), and 29.29%
for a in (0.998,):
    for sgn in (+1,-1):
        # solve R(r)=R'(r)=0 for photons with E=1, L=b
        x=np.array([1.08,2.1] if sgn>0 else [4.0,-7.0])
        F=lambda v:np.array([(v[0]**2+a*a-a*v[1])**2-(v[0]**2-2*v[0]+a*a)*(v[1]-a)**2, 4*v[0]*(v[0]**2+a*a-a*v[1])-(2*v[0]-2)*(v[1]-a)**2])
        for _ in range(60):
            J=np.array([(F(x+h)-F(x-h))/2e-7 for h in np.eye(2)*1e-7]).T;x=x-np.linalg.solve(J,F(x))
        print(f'56  a={a}: circular photon orbit r={x[0]:.4f}, impact b={x[1]:.3f}')
print('56  max extractable fraction 1-1/sqrt2 =',round(100*(1-2**-.5),2),'%; /0.7% fusion =',round((1-2**-.5)/.007,1))
# 56: which row owns the quoted 4-momentum error
ns={'__name__':'x'};exec(open('proofs/kerr_ergosphere_lab.py').read(),ns)
for r0 in (1.70,1.07): print(f"56  r0={r0}: gain {100*ns['exact_penrose_split'](r0,.998)['eff']:.2f}%, 4-mom err {ns['exact_penrose_split'](r0,.998)['max_err']:.1e}")
# 57: Gaussian bridge covariance, own Sinkhorn; W2^2; script's double-slit result across seeds
x=np.linspace(-4,4,201);g=lambda m,s:(lambda p:p/p.sum())(np.exp(-.5*((x-m)/s)**2));p0,p1=g(-1.2,.55),g(1.1,.35)
for eps in (1.0,.015):
    K=np.exp(-(x[:,None]-x[None])**2/(2*eps));u=np.ones_like(x)
    for _ in range(3000): v=p1/np.maximum(K.T@u,1e-300);u=p0/np.maximum(K@v,1e-300)
    P=u[:,None]*K*v[None];c=(P*np.outer(x+1.2,x-1.1)).sum();th=(math.sqrt(4*.55**2*.35**2+eps**2)-eps)/2
    print(f'57  eps={eps}: cov {c:.6f} closed form {th:.6f} diff {abs(c-th):.1e}')
print('57  W2^2 =',round(2.3**2+.2**2,2))
src=open('proofs/schrodinger_bridge_lab.py').read()
for seed in (57,1,2,3):
    ns={'__name__':'x'};exec(src.replace('default_rng(57)',f'default_rng({seed})'),ns);f=io.StringIO()
    with contextlib.redirect_stdout(f): ns['verify_2d_obstacle_cole_hopf']()
    print('57  seed',seed,'|',' | '.join(l.strip() for l in f.getvalue().splitlines() if 'wall-safe' in l and 'Brownian agents' not in l))
# 62: Chinchilla optimum by brute-force search; ridge formula vs own Monte Carlo
E,A,B,al,be=1.8172,482.01,2085.43,.3478,.3658;Cc=5.76e23
N=np.logspace(9,12.5,2_000_001);L=E+A*N**-al+B*(Cc/(6*N))**-be;i=L.argmin()
print(f'62  brute-force N*={N[i]/1e9:.2f}B D*={Cc/6/N[i]/1e12:.3f}T L={L[i]:.4f}')
def ridge(g,s,l):
    a=l*g;b=l+1-g;m=(-b+math.sqrt(b*b+4*a))/(2*a);mp=(g*m*m+m)/math.sqrt(b*b+4*a);return l*l*mp+s*s*(1+g*(m-l*mp))
for gam in (.5,.98,2.0):
    n=400;P=int(gam*n);acc=[]
    for t in range(40):
        X=r.normal(size=(n,P));w=r.normal(size=P);w/=np.linalg.norm(w);y=X@w+.5*r.normal(size=n)
        wh=np.linalg.solve(X.T@X/n+.1*np.eye(P),X.T@y/n);acc.append(((wh-w)**2).sum()+.25)
    print(f'62  ridge gamma={gam}: Monte Carlo {np.mean(acc):.3f}, page formula {ridge(gam,.5,.1):.3f}')

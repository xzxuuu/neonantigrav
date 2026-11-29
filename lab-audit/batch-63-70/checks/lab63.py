# Lab 63 independent checks (run from project root: python3 .../checks/lab63.py)
import numpy as np, math
from numpy.polynomial import legendre as Lg
def sig(t,k):
    if k=='script': return .9*np.sin(2*np.pi*2.3*t)+.55*np.cos(2*np.pi*5.7*t+.4)+.85*np.exp(-((t-.18)/.055)**2)-.65*np.exp(-((t-.72)/.065)**2)
    if k=='chirp': return .85*np.sin(2*np.pi*2.3*t)+.5*np.cos(2*np.pi*5.4*t+.4)+.9*np.exp(-((t-.18)/.055)**2)-.65*np.exp(-((t-.72)/.065)**2)
    if k=='step': return np.where((t>.12)&(t<.34),1.15,0)-np.where((t>.52)&(t<.74),.95,0)+.35*np.sin(6*np.pi*t)
    return 1.25*np.exp(-((t-.16)/.045)**2)*np.cos(22*(t-.16))-1.1*np.exp(-((t-.62)/.055)**2)*np.cos(18*(t-.62))
def hippo(u,N):
    L=len(u); n=np.arange(N); q=np.sqrt(2*n+1)
    A=np.tril(np.outer(q,q),-1)+np.diag(n+1.0); I=np.eye(N); c=np.zeros(N)
    for k in range(1,L+1):
        h=.5/k; c=np.linalg.solve(I+h*A,(I-h*A)@c+q*u[k-1]/k)
    s=(np.arange(L)+.5)/L
    return np.array([Lg.legval(2*s-1,np.eye(N)[m])*q[m] for m in range(N)]).T@c
def r2(y,yh): return max(0,1-((y-yh)**2).sum()/((y-y.mean())**2).sum())
for L,k in [(400,'script'),(300,'chirp'),(300,'step'),(300,'burst')]:
    u=sig(np.linspace(0,1,L),k)
    for N in (4,8,32,44):
        h=hippo(u,N); print(f'HiPPO L={L} {k:6s} N={N:2d} R2={r2(u,h):.4f} early={r2(u[:L//4],h[:L//4]):.3f}')
print('0.97^246 =',.97**246,' 0.975^246 =',.975**246,' script 0.97^328 =',.97**328)
print('exact Pass@k Beta(1,3):',{k:round(1-3/(k+3),4) for k in (1,2,4,8,16,32,64)})
# Majority vote the page's curve claims: P(correct answer is plurality), binary-answer best case
rng=np.random.default_rng(0); p=rng.beta(1,3,200000)
from math import comb
page=[.25+(.56-.25)*(1-math.exp(-.28*(k-1))) for k in (1,2,4,8,16,32,64)]
print('page MAJ curve (formula):',np.round(page,3))
for k in (1,8,32,64):
    X=rng.binomial(k,p); win=np.mean((X>k/2)+0.5*(X==k/2)); print(' binary-answer majority k=',k,round(float(win),3))
# GRPO bandit: with equal solve probability for all lengths, does length still 'emerge'?
def grpo(seed,probs,G=16,beta=.015,steps=320):
    r=np.random.default_rng(seed); ref=np.array([1.2,.7,-.3,-1.1,-1.6]); th=ref.copy(); T=np.array([16,48,128,256,512.])
    sm=lambda z:np.exp(z)/np.exp(z).sum(); pr=sm(ref)
    for _ in range(steps):
        p=sm(th); a=r.choice(5,G,p=p); R=(r.random(G)<probs[a]).astype(float); s=R.std()
        adv=(R-R.mean())/(s+1e-6) if s>1e-8 else 0*R
        g=sum(A*(np.eye(5)[i]-p) for i,A in zip(a,adv))/G
        lr_=np.log(p/pr); th+=.22*(g-beta*p*(lr_-p@lr_))
    p=sm(th); return p@probs, p@T
P=np.array([.12,.30,.58,.84,.96])
for lab,pp in [('script probs',P),('reversed probs',P[::-1])]:
    out=[grpo(s,pp) for s in range(20)]; a,l=zip(*out)
    print(f'GRPO {lab}: acc {min(a):.3f}-{max(a):.3f} len {min(l):.0f}-{max(l):.0f}')
for G,b in [(4,.015),(32,.015),(16,0),(16,.12)]:
    a,l=zip(*[grpo(s,P,G,b) for s in range(20)]); print(f'GRPO G={G} beta={b}: median acc {np.median(a):.3f}')

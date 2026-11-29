# run: python3 lab-audit/batch-79-87/checks/lab82_tuning.py   (needs numpy)
import numpy as np, math
from fractions import Fraction
x=math.log2(1.5); a=[];t=x
for _ in range(9): a.append(int(t)); t=1/(t-int(t))
h,k=[0,1],[1,0]; conv=[];semi=[]
for i,q in enumerate(a):
    for m in range(1,q): semi.append(m*k[-1]+k[-2])
    h.append(q*h[-1]+h[-2]); k.append(q*k[-1]+k[-2]); conv.append(k[-1])
print('CF',a,'convergent denominators',conv,'semiconvergent (intermediate) denominators',sorted(set(s for s in semi if s<60)))
best=1;rec=[]
for N in range(1,54):
    e=abs(round(N*x)/N-x)
    if e<best: best=e;rec.append(N)
print('N giving a new smallest fifth error',rec)
# lattice patch coverage
cnt={}
for j in range(4):
    for i in range(-(j//2),6-(j//2)):
        for t in (((7*i+4*j)%12,'M'),((7*i+4*j+4)%12,'m')): cnt[t]=cnt.get(t,0)+1
print('triads drawn',len(cnt),'of 24, triangles',sum(cnt.values()))
# PLR graph spectrum
def op(r,m,o):
    if o=='P': return (r,not m)
    if o=='L': return ((r+4)%12,False) if m else ((r+8)%12,True)
    return ((r+9)%12,False) if m else ((r+3)%12,True)
V=[(r,m) for r in range(12) for m in (True,False)]; A=np.zeros((24,24))
for i,v in enumerate(V):
    for o in 'PLR': A[i,V.index(op(*v,o))]=1
print('lambda2',sorted(np.linalg.eigvalsh(3*np.eye(24)-A))[1],3-5**.5)
def D(r,P):
    tot=0
    for i,p in enumerate(P):
        for j,q in enumerate(P):
            f1,f2=261.6256*p,261.6256*r*q; s=.24/(.021*min(f1,f2)+19); d=abs(f2-f1)
            tot+=min(.88**i,.88**j)*(math.exp(-3.5*s*d)-math.exp(-5.75*s*d))
    return tot
parts={'harm':[1,2,3,4,5,6,7],'stretch':[k**1.18 for k in range(1,8)],'drum':[1,1.5933,2.1355,2.2954,2.6531,2.9173,3.1555]}
for n,P in parts.items():
    rs=np.arange(1.0,2.5,0.0002); v=np.array([D(r,P) for r in rs])
    m=[(round(float(rs[i]),4),round(float(v[i]),3)) for i in range(1,len(v)-1) if v[i]<v[i-1] and v[i]<v[i+1]]
    print(n,'minima (ratio,D):',m,' max D',round(float(v.max()),2))

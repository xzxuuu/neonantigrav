# run: python3 lab-audit/batch-79-87/checks/lab80_adscft.py   (needs numpy)
import math, itertools, random, numpy as np
c,eps=12.0,1e-4
S=lambda t:(c/6)*2*math.asinh(2*(1-eps)*math.sin(t/2)/(1-(1-eps)**2))
for w in (89,89.999,90,90.001,91,116):
    t=math.radians(w); print('2alpha',w,'I=',max(0,2*S(t)-2*S(math.pi-t)))
for rp in (0.25,0.75,1.5):
    f=lambda d:4*math.log(math.sinh(rp*d/2))-4*math.log(math.sinh(rp*(2*math.pi-d)/2))-4*math.pi*rp
    lo,hi=math.pi,2*math.pi-1e-9
    for _ in range(80):
        m=(lo+hi)/2; lo,hi=(m,hi) if f(m)<0 else (lo,m)
    print('r+',rp,'theta*',math.degrees(lo),'S_BH',4*math.pi*rp)
for name,mult in (('2',lambda j:2),('2j+1',lambda j:2*j+1)):
    lo,hi=.1,.5
    for _ in range(60):
        g=(lo+hi)/2; s=sum(mult(k/2)*math.exp(-2*math.pi*g*math.sqrt(k/2*(k/2+1))) for k in range(1,400))
        lo,hi=(g,hi) if s>1 else (lo,g)
    print('gamma mult',name,g,'gap',4*math.sqrt(3)*math.pi*g)
# exact stabilizer check of the 6-tensor network
def pv(s,legs,n):
    v=0
    for ch,q in zip(s,legs):
        if ch in 'XY': v|=1<<q
        if ch in 'ZY': v|=1<<(n+q)
    return v
N=36; gens=[]
for t in range(6):
    L=[6*t+i for i in range(6)]   # leg0 = bulk, 1..5 planar
    for g in ['IXZZXI','IIXZZX','IXIXZZ','IZXIXZ','XXXXXX','ZZZZZZ']: gens.append(pv(g,L,N))
bonds=[(0*6+k, k*6+1) for k in range(1,6)]
cons=[]
for a,b in bonds:
    for off in (0,N): cons.append((a+off,b+off))
basis=list(gens)
for i,j in cons:   # keep products with equal Pauli bit on both ends of the bond
    bad=[v for v in basis if ((v>>i)^(v>>j))&1]; good=[v for v in basis if not ((v>>i)^(v>>j))&1]
    basis=good+[v^bad[0] for v in bad[1:]]
bulk=[6*t for t in range(6)]
boundary=[6*k+i for k in range(1,6) for i in range(2,6)]
openq=bulk+boundary
def rank(vs):
    piv={};r=0
    for v in vs:
        while v:
            h=v.bit_length()-1
            if h in piv: v^=piv[h]
            else: piv[h]=v;r+=1;break
    return r
mask=lambda qs:sum((1<<q)|(1<<(N+q)) for q in qs)
G=[v&mask(openq) for v in basis]; K=rank(G); print('open qubits',len(openq),'stabilizer rank',K)
def Sent(A):
    comp=mask([q for q in openq if q not in A])
    return len(A)-(K-rank([g&comp for g in G]))
def rec(kept):   # kept = boundary indices 0..19
    R=[boundary[i] for i in kept]; b=bulk[0]
    return Sent([b])+Sent(R)-Sent([b]+R)   # 2 = central qubit fully recoverable
def greedy(k):
    n=sum(1 for p in range(5) if sum(4*p+i in k for i in range(4))>=3); return n>=3
for nm,k in [('e40',range(8,20)),('e55',[8,9,10,12,13,14,16,17,18]),('e60',range(12,20))]:
    print(nm,'I(center:kept)=',rec(set(k)))
kill=set(range(20))-{0,1,4,5,8,9}
print('erase 2 legs on 3 pentagons (6/20=30%): greedy',greedy(kill),'exact I=',rec(kill))
for ne in range(1,12):
    tot=lost=0
    for E in itertools.combinations(range(20),ne):
        if ne>6 and tot>=3000: break
        if ne>6: E=random.sample(range(20),ne)
        tot+=1; lost+= rec(set(range(20))-set(E))<2
    if ne in (4,5,6,9,11): print(ne,'erased: fraction not fully recoverable',round(lost/tot,3))

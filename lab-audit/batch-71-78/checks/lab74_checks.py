"""Lab 74: hydra counts (page cap min(n,18) vs true rule), G(4) length, Ramsey/VdW. Run: python3 lab74_checks.py"""
import itertools, random, copy, math
def leaves(t,p=()):
    if not t: return [p] if p else []
    return [q for i,c in enumerate(t) for q in leaves(c,p+(i,))]
size=lambda t:1+sum(map(size,t))
def chop(t,p,n):
    if len(p)==1: t.pop(p[0]); return
    g=t
    for i in p[:-2]: g=g[i]
    par=g[p[-2]]; par.pop(p[-1])
    for _ in range(n): g.append(copy.deepcopy(par))
def battle(t,cap,pick,only_needs_great=False,lim=3000):
    t=copy.deepcopy(t); n=0; peak=size(t)
    while t and n<lim and size(t)<6000:
        n+=1; chop(t,pick(leaves(t)),min(n,cap)); peak=max(peak,size(t))
    return (n if not t else None),peak
P={'w':[[[]]],'w2':[[[],[]]],'ww':[[[[]]]],'ww1':[[[[]]],[[]]]}
for k,t in P.items():
    print(f"{k:4s} leftmost (steps,peak): true rule {battle(t,10**9,lambda l:l[0])}  page cap {battle(t,18,lambda l:l[0])}")
r=random.Random(1); res=[battle(P['ww'],18,r.choice)[0] for _ in range(200)]
print("ww, 200 random plays (page cap): chops range",min(x for x in res if x),max(x for x in res if x),"unfinished",res.count(None))
# G(4): accelerate the base-b digit machine; b+1 doubles per decrement of the linear digit
b=2; b=3; e,d,c=2,2,2        # after step 1: 26 = 2*3^2+2*3+2
b+=c; c=0; b=2**d*(b+1)-1; d=0      # -> 23
b+=1; e-=1; d=c=b-1; b+=c; c=0
b=2**d*(b+1)-1; d=0                  # b+1 = 3*2^27 - ...
b+=1; e-=1; d=c=b-1; b0=b; b+=c; c=0
assert e==0 and b0==3*2**27
exp = d + (b+1).bit_length()-1 - 1   # final b+1 = 2^d (b+1) = 3*2^exp
print("G(4): final base+1 = 3*2^",exp," steps = base-2 = 3*2^%d - 3"%exp, "; digits of peak ~", int((exp-1)*math.log10(2)+math.log10(3))+1)
def mono(n,col,k):
    return sum(len({col[e] for e in itertools.combinations(S,2)})==1 for S in itertools.combinations(range(n),k))
for n in (5,6):
    E=list(itertools.combinations(range(n),2)); cnt=[mono(n,{e:m>>i&1 for i,e in enumerate(E)},3) for m in range(1<<len(E))]
    print(f"K{n}: triangle-free {cnt.count(0)}/{len(cnt)}, min {min(cnt)}")
QR={x*x%17 for x in range(1,17)}
print("P17 mono K4:",mono(17,{(i,j):(j-i)%17 in QR for i,j in itertools.combinations(range(17),2)},4))
for n in (8,9):
    free=sum(not any((m>>a&1)==(m>>(a+d)&1)==(m>>(a+2*d)&1) for a in range(n) for d in range(1,n) if a+2*d<n) for m in range(1<<n))
    print("VdW",n,free,"/",1<<n)

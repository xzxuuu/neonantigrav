"""Lab 71: the page's VM has a decidable halting problem, so its Omega is computable (not ML-random).
Run: python3 lab71_omega.py"""
import itertools, math, numpy as np
def decide(ops):
    """Complete decider for ANY program (ops in {1,2,3}, then HALT=0). True=halts."""
    n=len(ops); r=pc=0; seen=set()
    first=next((i for i,o in enumerate(ops) if o==3),None)
    d=sum(1 if o==1 else -1 for o in ops[:first] ) if first is not None else 0
    while True:
        if pc==0:
            if r>n and first is not None and d>=0: return False   # r can never fall again
            if r in seen: return False                            # exact state repeat
            seen.add(r)
        o=ops[pc]
        if o==0: return True
        if o==1: r+=1; pc+=1
        elif o==2:
            r-=1
            if r<0: return True
            pc+=1
        else: pc=0 if r else pc+1
def sim(ops,T):
    r=pc=s=0
    while s<T:
        o=ops[pc]; s+=1
        if o==0: return True,s
        if o==1: r+=1; pc+=1
        elif o==2:
            r-=1
            if r<0: return True,s
            pc+=1
        else: pc=0 if r else pc+1
    return False,s
for kmax in (7,11):
    om=0.0; bad=0; last=0; hist={}
    for k in range(1,kmax+1):
        for p in itertools.product((1,2,3),repeat=k-1):
            ops=p+(0,); h=decide(ops); sh,s=sim(ops,4000); bad+=h!=sh
            if h: om+=4.0**-k; last=max(last,s); hist[s]=hist.get(s,0)+4.0**-k
    print(f"<= {2*kmax} bits: Omega={om:.6f}, decider/4000-step disagreements={bad}, slowest halter={last} steps")
    if kmax==7:
        loops=1-0.75**7-om
        for T in (1,4,8,16):
            ot=sum(w for s,w in hist.items() if s<=T)
            print(f"   T={T:2d}: canvas 'Loops' = {1-0.75**7-ot:.4f}   true non-halting mass = {loops:.4f}")
print("counting bound: fraction compressible by >=10 bits <", 2**-9, "(page says 99.90% cannot)")

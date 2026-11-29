"""Lab 72: Yoneda counts by own enumeration (functor tables read from the page), loop values, typed readouts.
Run from repo root: python3 lab-audit/batch-71-78/checks/lab72_checks.py [repo_root]"""
import re,sys,itertools,math,random
root=sys.argv[1] if len(sys.argv)>1 else '.'
s=open(root+'/labs/category_yoneda_viz.html').read()
F={'idA':[0,1,2],'idB':[0,1,2,3],'idC':[0,1,2],'idD':[0,1,2],'f':[1,2,0],'g':[2,0,1],'h':[0,1,2,1],'k':[2,0,1],'p':[2,0,1,2],'d1':[1,2,0],'d2':[0,1,2]}
n=0
for a,b,c,d1,d2 in itertools.product(range(3),range(4),range(3),range(3),range(3)):
    ok = F['f'][a]==b and F['g'][a]==c and F['h'][b]==d1 and F['k'][c]==d1 and F['p'][b]==d2 and F['d1'][a]==d1 and F['d2'][a]==d2
    n+=ok
print("C4: natural families",n,"of",3*4*3*9)
bz=sum(all((g+v[u])%3==v[(g+u)%3] for g in range(3) for u in range(3)) for v in itertools.product(range(3),repeat=3))
print("BZ3: natural",bz,"of 27 -> failing",27-bz,"(button caption stays '321 of 324')")
A=math.pi/5; print("TL loop value -A^2-A^-2 =",-2*math.cos(2*A),"; Fibonacci anyon loop value (quantum dimension) =",(1+5**.5)/2)
print("Galois pairs k=2..7, m,n in [-50,50]:",6*101*101)
for pat in ["TRIANGLE IDENTITIES = 0.00e+00","‖err‖_F = 0.00e+00","f‖_F = 0.00e+00","I₆ (0.00e+00)","See why 321 of 324","id_T ✓"]:
    print(f"literal in page source: {pat!r} x{s.count(pat)}")

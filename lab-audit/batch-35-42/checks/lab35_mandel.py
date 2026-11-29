# Lab 35 checks. Run: python3 lab35_mandel.py
import cmath, math
for e in (2,4,6,8,10):
    c=.25+10.0**-e; z=0.; n=0
    while z<=2: z=z*z+c; n+=1
    print(f"eps=1e-{e} N={n} sqrt(eps)N={math.sqrt(10.0**-e)*n:.6f}")
lam=cmath.exp(2j*math.pi*2/(1+5**.5)); zs=lam/2; c=zs-zs*zs
print("siegel c",c,"fixed",zs)
c=complex(-0.390541,-0.586788)  # page preset
for off in (0.08,0.14):
    z=zs+off; rs=[]
    for k in range(20000):
        rs.append(abs(z-zs)); z=z*z+c
        if abs(z)>10: print("escaped at",k); break
    print("page overlay offset",off,"|z-z*| range",min(rs),max(rs),"first220 max",max(rs[:220]))
def esc(c,N):
    z=0j
    for k in range(N):
        z=z*z+c
        if abs(z)>2: return k+1
    return None
print("cantor preset escape",esc(0.34+0.42j,10**5),"cusp preset escape",esc(0.254+0j,10**5))
print("page isInsideM uses 160 its: c=0.2501 true escape",esc(0.2501+0j,10**5),"-> page says Inside")
# how often is a 160-iteration test wrong, over the page's own parameter window
import random; random.seed(1); bad=tot=0
for _ in range(40000):
    c=complex(random.uniform(-2.15,.95),random.uniform(-1.24,1.24)); k=esc(c,3000)
    tot+=1; bad+= k is not None and k>160
print(f"random window points called Inside though escaping: {bad}/{tot}")

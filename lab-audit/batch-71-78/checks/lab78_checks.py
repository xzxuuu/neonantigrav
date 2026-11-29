"""Lab 78: rosette fit, strapwork angle, 'Robinson' mesh angles, Kepler shells, Llull counts. Run: python3 lab78_checks.py"""
import math, itertools
d=math.radians
def build(angs,L):
    x=y=a=0; P=[]
    for ai in angs: P.append((x,y)); x+=L*math.cos(d(a)); y+=L*math.sin(d(a)); a+=180-ai
    mx=sum(p[0] for p in P)/len(P); my=sum(p[1] for p in P)/len(P); return [(p[0]-mx,p[1]-my) for p in P]
edges=lambda P:[(P[i],P[(i+1)%len(P)]) for i in range(len(P))]
e=1.0; R=e/(2*math.sin(math.pi/10)); dec=[(R*math.cos(k*math.pi/5+math.pi/10),R*math.sin(k*math.pi/5+math.pi/10)) for k in range(10)]
def inside(p,P):
    s=[(b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0]) for a,b in edges(P)]; return all(v>1e-9 for v in s) or all(v<-1e-9 for v in s)
tiles=[]
for k in range(10):
    a,b=dec[k],dec[(k+1)%10]; mx,my=(a[0]+b[0])/2,(a[1]+b[1])/2; oa=math.atan2(my,mx); rc=math.hypot(mx,my)+e*(0.688 if k%2==0 else 0.475)
    raw=build([108]*5 if k%2==0 else [72,108,72,108],e*0.94); c,s=math.cos(oa),math.sin(oa)
    T=[(rc*math.cos(oa)+x*c-y*s, rc*math.sin(oa)+x*s+y*c) for x,y in raw]; tiles.append(T)
    eang=math.degrees(math.atan2(b[1]-a[1],b[0]-a[0]))
    rel=min(abs((math.degrees(math.atan2(q[1]-p[1],q[0]-p[0]))-eang+90)%180-90) for p,q in edges(T))
    inner=sum(inside(v,dec) for v in T)
    if k<2: print(f"tile {k} ({'pentagon' if k%2==0 else 'rhombus'}): edge 0.94 vs decagon 1; closest edge direction to shared decagon edge differs by {rel:.1f} deg; vertices inside decagon: {inner}")
print("tiles whose vertices intrude into the decagon:",sum(any(inside(v,dec) for v in T) for T in tiles),"/ 10")
for name,ang in [('decagon',[144]*10),('pentagon',[108]*5),('hexagon',[72,144,144,72,144,144]),('bowtie',[72,72,216,72,72,216]),('rhombus',[72,108,72,108])]:
    P=build(ang,1); E=edges(P); M=[((a[0]+b[0])/2,(a[1]+b[1])/2) for a,b in E]; out=set()
    for i in range(len(M)):
        j=(i+1)%len(M); ix=((M[i][0]+M[j][0])*.36,(M[i][1]+M[j][1])*.36)
        for k in (i,j):
            a,b=E[k]; v=(ix[0]-M[k][0],ix[1]-M[k][1]); u=(b[0]-a[0],b[1]-a[1])
            t=math.degrees(math.acos(abs(u[0]*v[0]+u[1]*v[1])/math.hypot(*u)/math.hypot(*v))); out.add(round(t,1))
    print(f"{name:8s} strap angle to edge (girih rule: 54 everywhere): {sorted(out)}")
print("page 'Robinson' mesh = spokes from centre; pentagon pieces have angles 72/54/54 (Robinson: 36/72/72 or 108/36/36)")
a=dict(Me=(.3871,.2056),V=(.7233,.0068),E=(1.0,.0167),Ma=(1.5237,.0934),J=(5.2034,.0489),S=(9.5371,.0565))
phi=(1+5**.5)/2; dod=3**.5*(10+2*5**.5)**.5/(3+5**.5)
for o,i,pr,nm in [('S','J',3**.5,'cube'),('J','Ma',3,'tetra'),('Ma','E',dod,'dodeca'),('E','V',dod,'icosa'),('V','Me',3**.5,'octa')]:
    mean=a[o][0]/a[i][0]; shell=a[o][0]*(1-a[o][1])/(a[i][0]*(1+a[i][1]))
    print(f"{nm:6s} R/r={pr:.4f} mean-axis err {abs(pr-mean)/mean:.1%} | thick-shell (peri outer / aph inner) {shell:.4f} err {abs(pr-shell)/shell:.1%}")
print("octahedron midsphere ratio sqrt2 vs shell:",abs(2**.5-a['V'][0]*(1-.0068)/(a['Me'][0]*1.2056))/(a['V'][0]*(1-.0068)/(a['Me'][0]*1.2056)))
L='BCDEFGHIK'
print("subsets",len(list(itertools.combinations(L,3))),"cyclic orders of 3 of 9:",len(list(itertools.permutations(L,3)))//3,"wheel settings",9**3,"distinct-letter ordered",len(list(itertools.permutations(L,3))))
for n,ec in [('Mercury',.2056),('Venus',.0068),('Earth',.0167),('Mars',.0934),('Jupiter',.0489),('Saturn',.0565)]:
    j={'Mercury':2.4,'Venus':25/24,'Earth':16/15,'Mars':1.5,'Jupiter':1.2,'Saturn':1.25}[n]; w=((1+ec)/(1-ec))**2
    print(f"{n:8s} {w:.4f} err {abs(w-j)/j:.2%} {1200*abs(math.log2(w/j)):.1f}c")

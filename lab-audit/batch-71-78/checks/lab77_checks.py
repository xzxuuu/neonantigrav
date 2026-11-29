"""Lab 77: icosahedron 3-fold projection vs the page's edge list; F4 projection radii vs Metatron; Sri Yantra arrangement.
Run: python3 lab77_checks.py"""
import numpy as np, itertools, math, collections
f=(1+5**.5)/2
V=[np.array(v) for s in (-1,1) for t in (-1,1) for v in ((0,s,t*f),(s,t*f,0),(t*f,0,s))]
E=[(i,j) for i,j in itertools.combinations(range(12),2) if abs(np.linalg.norm(V[i]-V[j])-2)<1e-9]
n=np.ones(3)/3**.5; a=np.array([1,-1,0])/2**.5; b=np.cross(n,a)
P=[np.array([v@a,v@b]) for v in V]; r=[np.linalg.norm(p) for p in P]
rs=sorted(set(np.round(r,4))); hexa=[i for i in range(12) if abs(r[i]-rs[-1])<1e-3]; tri=[i for i in range(12) if i not in hexa]
ang=lambda i:math.degrees(math.atan2(P[i][1],P[i][0]))
base=min(ang(i) for i in tri)
print("true projection: radii",rs,"ratio",rs[1]/rs[0])
print(" outer vertex angles rel. to a face vertex:",sorted(round((ang(i)-base)%360,2) for i in hexa))
print(" face-triangle vertex angles             :",sorted(round((ang(i)-base)%360,2) for i in tri))
print(" edges:",len(E)," page draws: 24")
# page template
pg=[(0,0)]+[(R*math.cos(-math.pi/2+k*math.pi/3),R*math.sin(-math.pi/2+k*math.pi/3)) for R in (1,f) for k in range(6)]
print(" page template: outer angles equal inner angles (0 deg offset)")
# 24-cell / F4 projection
D4=[[ (si if k==i else sj if k==j else 0) for k in range(4)] for i,j in itertools.combinations(range(4),2) for si in (-1,1) for sj in (-1,1)]
du=[[s if k==i else 0 for k in range(4)] for i in range(4) for s in (-1,1)]+[list(p) for p in itertools.product((-.5,.5),repeat=4)]
e1=np.array([1,-.5,-.5,0])/1.5**.5; e2=np.array([0,3**.5/2,-3**.5/2,0])/1.5**.5
pts={(round(float(np.dot(v,e1)),6),round(float(np.dot(v,e2)),6)) for v in D4+du}
rad=sorted({round(math.hypot(*p),4) for p in pts}); print("F4 projection:",len(pts),"points, radii",rad,"outer/inner",round(rad[2]/rad[1],4),"(Metatron: 2)")
for rr in rad[1:]: print("  ring",rr,"angles",sorted(round(math.degrees(math.atan2(y,x))%360,1) for x,y in pts if abs(math.hypot(x,y)-rr)<1e-3))
# Sri Yantra
def sri(y2=.31):
    y0,y1=.62,.42; h=lambda y:(1-y*y)**.5
    ex=lambda t,y:t[2]*(t[0]-y)/(t[0]-t[1])
    def inter(s,t):
        m1=s[2]/(s[0]-s[1]); m2=t[2]/(t[0]-t[1]); y=(m1*s[0]-m2*t[0])/(m1-m2); return m1*(s[0]-y),y
    U0=(1,-y0,h(y0)); D0=(-1,y0,h(y0)); D1=(-y0,y1,h(y1)); U1=(y0,-y1,h(y1))
    D2=(-y1,y2,ex(U0,y2)); U2=(y1,-y2,ex(D0,-y2))
    x3,yd3=inter(U1,D2); xu,yu=inter(D1,U2); D3=(-y2,yd3,x3); U3=(y2,yu,xu)
    x4,yd4=inter(U2,D3); D4t=(yu,yd4,x4)
    return [U0,U1,U2,U3],[D0,D1,D2,D3,D4t]
def lines(U,Dn):
    S=[]
    for a_,b_,w in U+Dn: S+=[((-w,b_),(w,b_)),((-w,b_),(0,a_)),((w,b_),(0,a_))]
    return S
def mult(S):
    pts=[]
    def on(p,s):
        p=np.array(p);q=np.array(s[0]);d=np.array(s[1])-q; t=(p-q)@d/(d@d)
        return -1e-9<=t<=1+1e-9 and np.linalg.norm(q+t*d-p)<1e-9
    for s,t in itertools.combinations(S,2):
        d1=np.subtract(s[1],s[0]);d2=np.subtract(t[1],t[0]);den=d1[0]*d2[1]-d1[1]*d2[0]
        if abs(den)<1e-12: continue
        w=np.subtract(t[0],s[0]);p=np.array(s[0])+d1*(w[0]*d2[1]-w[1]*d2[0])/den
        if on(p,s) and on(p,t) and not any(np.linalg.norm(p-q)<1e-8 for q in pts): pts.append(p)
    return [(p,sum(on(p,s) for s in S)) for p in pts]
U,Dn=sri(); S=lines(U,Dn); M=mult(S)
print("Sri: points by number of segments through them:",dict(sorted(collections.Counter(m for _,m in M).items())))
d4=Dn[4]; print("Sri innermost D4 (apex y, base y, half-width):",np.round(d4,4),"centroid y",round((d4[0]+2*d4[1])/3,4),"bindu-to-base",round(d4[1],4),"vs bindu-to-apex",round(-d4[0],4))
for y2 in (.27,.31,.34):
    U,Dn=sri(y2); print(f"y2={y2}: D bases",np.round([t[1] for t in Dn],3),"U bases",np.round([t[1] for t in U],3),"widths",np.round([t[2] for t in Dn[3:]+U[3:]],3))
print("each equilateral triangle in a unit vesica has height",3**.5/2)
# which icosahedron edges the page omits, by class in the 3-fold projection
cls=collections.Counter(('hex-hex' if i in hexa and j in hexa else 'face-face' if i in tri and j in tri else 'hex-face') for i,j in E if True) if False else None
V3=[np.array(v) for s in (-1,1) for t in (-1,1) for v in ((0,s,t*f),(s,t*f,0),(t*f,0,s))]
E3=[(i,j) for i,j in itertools.combinations(range(12),2) if abs(np.linalg.norm(V3[i]-V3[j])-2)<1e-9]
print("true edge classes:",dict(collections.Counter('outline' if i in hexa and j in hexa else 'face triangles' if i in tri and j in tri else 'spokes' for i,j in E3)),"| page: outline 6, triangles 6, spokes 12")

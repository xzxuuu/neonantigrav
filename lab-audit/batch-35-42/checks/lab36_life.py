# Lab 36 Life checks. Run: python3 lab36_life.py
from collections import Counter
def step(S,W=None,H=None):
    C=Counter()
    for x,y in S:
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                if dx or dy:
                    k=(x+dx,y+dy)
                    if W: k=(k[0]%W,k[1]%H)
                    C[k]+=1
    return {k for k,n in C.items() if n==3 or (n==2 and k in S)}
R={(0,-1),(1,-1),(-1,0),(0,0),(0,1)}
def run(S,N,W=None,H=None):
    pops=[len(S)]; hist=[S]
    for g in range(N):
        S=step(S,W,H); pops.append(len(S))
    return pops,S
p,_=run(R,1500)
print("infinite plane: peak",max(p),"gen",p.index(max(p)),"pop@1103",p[1103],"pop@1500",p[1500],"pop@636",p[636])
p,_=run({(x+90,y+90) for x,y in R},1150,180,180)
print("180x180 torus (script): peak",max(p),"gen",p.index(max(p)),"pop@1150",p[1150])
p,_=run({(x+32,y+26) for x,y in R},3000,64,52)
print("64x52 torus (page): peak",max(p),"gen",p.index(max(p)),"pop@636",p[636],"pop@1103",p[1103],"pop@3000",p[3000])
G=[(1,5),(1,6),(2,5),(2,6),(11,5),(11,6),(11,7),(12,4),(12,8),(13,3),(13,9),(14,3),(14,9),(15,6),(16,4),(16,8),(17,5),(17,6),(17,7),(18,6),(21,3),(21,4),(21,5),(22,3),(22,4),(22,5),(23,2),(23,6),(25,1),(25,2),(25,6),(25,7),(35,3),(35,4),(36,3),(36,4)]
S0={(x+2,y+4) for x,y in G}
inf=S0; tor=S0; first=None; pinf=[]; ptor=[]
for g in range(1,1201):
    inf=step(inf); tor=step(tor,64,52); pinf.append(len(inf)); ptor.append(len(tor))
    if first is None and inf!=tor: first=g
print("gun infinite pop gen30..150",[pinf[g-1] for g in (30,60,90,120,150)])
print("gun page torus: first deviation from infinite gen",first,"; pop",{g:ptor[g-1] for g in (120,150,300,600,900,1200)})
print("gun cells in gun box period-30 on torus until gen:",end=" ")
box=lambda S:{c for c in S if 2<=c[0]<=38 and 4<=c[1]<=14}
S=S0; prev=box(S0); g=0
while True:
    for _ in range(30): S=step(S,64,52)
    g+=30
    if len(box(S))<30 or g>3000: break
    if g>=60 and box(S)!=prev: break
    prev=box(S)
print(g)
q=[(2,1),(3,1),(4,1),(1,2),(1,3),(1,4),(6,2),(6,3),(6,4),(2,6),(3,6),(4,6)]
P={(32+sx*x,26+sy*y) for x,y in q for sx in(-1,1) for sy in(-1,1)}
a=step(P,64,52);b=step(a,64,52);c=step(b,64,52)
print("pulsar cells",len(P),"period3",c==P and a!=P)

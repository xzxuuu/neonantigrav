# run: python3 lab-audit/batch-79-87/checks/lab81_chladni.py   (needs numpy, scipy)
import numpy as np, math
from scipy import ndimage
from scipy.special import jn_zeros
def u(x,y,m,n,a): return math.cos(a)*np.cos(m*np.pi*x)*np.cos(n*np.pi*y)+math.sin(a)*np.cos(n*np.pi*x)*np.cos(m*np.pi*y)
def count(N,m,n,a,page):
    g=(np.arange(N)+.5)/N; X,Y=np.meshgrid(g,g); v=u(X,Y,m,n,a)
    if page: return ndimage.label(v>=0)[1]+ndimage.label(v<0)[1]   # page's 60x60, 4-connected, zero counted +
    return ndimage.label(v>1e-9)[1]+ndimage.label(v<-1e-9)[1]
for p in [(3,5,45),(2,5,-45),(4,7,45),(1,4,45),(3,8,-45)]:
    m,n,a=p; r=math.radians(a)
    print('preset',p,'page',count(60,m,n,r,True),'fine grid',count(1500,m,n,r,False),count(2001,m,n,r,False))
bad=tot=0; ex=[]
for m in range(1,10):
  for n in range(1,10):
    for a in (0,30,60,-30):
        if m==n: continue
        r=math.radians(a); p=count(60,m,n,r,True); f=count(1200,m,n,r,False); tot+=1
        if p!=f: bad+=1; ex.append((abs(p-f),m,n,a,p,f))
print('non-crossing angles: page count differs in',bad,'of',tot,sorted(ex,reverse=True)[:4])
print('pure (m,n) alpha=0, (9,8): page',count(60,9,8,0,True),'exact',10*9)
deg={}
for m in range(10**1*3):
  for n in range(30): deg.setdefault(m*m+n*n,[]).append((m,n))
for k2 in (50,65,85,25): print('k2',k2,'Neumann modes with m,n>=0:',deg[k2])
tot=0
for m in range(0,30):
    z=jn_zeros(m,8); tot+=sum(z<=16)*(1 if m==0 else 2)
print('disk Dirichlet count k<=16:',tot,' Weyl k^2/4-k/2 =',16**2/4-8)
z=[jn_zeros(m,k)[-1] for m,k in [(0,1),(1,1),(2,1),(0,2),(3,1),(1,2),(4,1),(2,2),(0,3),(5,2)]]
print([round(float(x/z[0]),4) for x in z], [round(float(x),10) for x in z])
for N in (4,6,8,12):
    X,Y=np.meshgrid(np.linspace(-1,1,50),np.linspace(-1,1,50))
    f=sum(np.cos(18*(np.cos(2*np.pi*j/N)*X+np.sin(2*np.pi*j/N)*Y)+np.pi/2) for j in range(N))
    print('Faraday N',N,'phi=90: max|field|',float(abs(f).max()))
X,Y=np.meshgrid(np.linspace(-1,1,80),np.linspace(-1,1,80))
F=lambda N:sum(np.cos(18*(np.cos(2*np.pi*j/N)*X+np.sin(2*np.pi*j/N)*Y)) for j in range(N))/N
print('N=3 vs N=6 field difference (phi=0):',float(abs(F(3)-F(6)).max()))
print('m=n, alpha=-45 amplitude factor',math.cos(-math.pi/4)+math.sin(-math.pi/4))

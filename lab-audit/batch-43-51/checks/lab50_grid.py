# Own check of lab 50 (numpy, scipy). Run: python3 lab50_grid.py <repo root>
import sys, math, numpy as np
from scipy.ndimage import rotate, maximum_filter
N=32; ii=np.arange(N)
def kmat(sig,shift):
    rad=min(11,math.ceil(sig*3.1)); M=np.zeros((N,N))
    for x in range(N):
        for d in range(-rad,rad+1): M[x,(x-d+N)%N]+=math.exp(-(d-shift)**2/(2*sig*sig))
    return M
def step(s,n,sx=0.,sy=0.):
    Ex,Ey,Ix,Iy=kmat(1.75,sx),kmat(1.75,sy),kmat(3.5,sx),kmat(3.5,sy)
    for _ in range(n):
        inp=0.65*(Ey@s@Ex.T)-0.50*(Iy@s@Ix.T)+1.0
        s=np.clip(s+0.15*(-s+np.maximum(inp,0)),0,20)
    return s
def gridness(f):                      # Sargolini-type score, annulus 4.5..13.5
    f=f-f.mean(); ac=np.fft.fftshift(np.fft.irfft2(np.abs(np.fft.rfft2(f))**2,s=f.shape)); ac/=ac.max()
    yy,xx=np.ogrid[:N,:N]; ring=(np.hypot(xx-16,yy-16)>=4.5)&(np.hypot(xx-16,yy-16)<=13.5)
    c=lambda d: np.corrcoef(ac[ring],rotate(ac,d,reshape=False,order=3,mode="nearest")[ring])[0,1]
    return min(c(60),c(120))-max(c(30),c(90),c(150))
def bumps(f):
    P=(f==maximum_filter(f,size=5,mode="wrap"))&(f>0.4*f.max()); return int(P.sum())
G={65:[],500:[],4000:[]}; B=[]
for seed in range(40):
    s=0.5+(np.random.default_rng(seed).random((N,N))-0.5)*0.14; done=0
    for t in (65,500,4000):
        s=step(s,t-done); done=t; G[t].append(gridness(s))
    B.append(bumps(s))
for t,v in G.items():
    v=np.array(v); print(f"page sheet, 40 random starts, step {t:4d}: gridness median {np.median(v):+.2f}, min {v.min():+.2f}, max {v.max():+.2f}; negative (not hexagonal) {int((v<0).sum())}/40; below 0.3 {int((v<0.3).sum())}/40")
print("bump counts at step 4000:",{b:B.count(b) for b in sorted(set(B))})
# path integration: drift speed of the settled pattern vs imposed kernel shift
base=step(0.5+(np.random.default_rng(0).random((N,N))-0.5)*0.14,2000)
for sh in (0.05,0.22,0.55):
    s=base.copy(); pos=0.0; prev=s.copy()
    for k in range(60):
        s=step(s,2,sh,0.0)
        cc=np.fft.ifft2(np.fft.fft2(s)*np.conj(np.fft.fft2(prev))).real; iy,ix=np.unravel_index(cc.argmax(),cc.shape)
        row=cc[iy]; l,c0,r=row[(ix-1)%N],row[ix],row[(ix+1)%N]; sub=0.5*(l-r)/(l-2*c0+r)
        pos+=((ix+sub+16)%N)-16; prev=s.copy()
    print(f"kernel shift {sh:.2f} cell/iter -> pattern moves {pos/120:.4f} cell/iter (ratio {pos/120/sh:.3f}); gridness after {gridness(s):+.2f}")
# place-cell panel
L=6.0; PG=140
mods=[(1.00,7),(1.42,23),(2.02,41)]
def field(X,Y,n):
    p=1.0
    for lam,rot in mods[:n]:
        k=4*np.pi/(np.sqrt(3)*lam)
        a=sum(np.cos(k*np.cos(np.radians(rot+60*j))*X+k*np.sin(np.radians(rot+60*j))*Y) for j in range(3))
        p=p*np.clip((a+1.5)/4.5,0,1)
    return np.maximum(0,(p-0.16)/0.84) if n==3 else p
def room(ax,ay,n,G=601):
    xs=np.linspace(-3,3,G); X,Y=np.meshgrid(xs-ax,xs-ay); return field(X,Y,n),X,Y
def peaks1(ax,ay):
    f,_,_=room(ax,ay,1); return int(((f==maximum_filter(f,size=25))&(f>0.99)).sum())
c=[peaks1(a,b) for a in np.linspace(-2.7,2.7,7) for b in np.linspace(-2.7,2.7,7)]
print(f"1-module firing peaks in the 6x6 room: default position {peaks1(0.85,-0.60)}; over 49 positions {min(c)}..{max(c)}; area / hex cell = {36/(math.sqrt(3)/2):.1f}   (page says 36)")
for n in (1,2,3):
    out=[]
    for ax in np.linspace(-2.7,2.7,19):
        for ay in np.linspace(-2.7,2.7,19):
            f,X,Y=room(ax,ay,n,201); out.append((f[np.hypot(X,Y)>0.55].max(),f[np.hypot(X,Y)<=0.55].max(),ax,ay))
    g=np.array([o[0]/o[1] for o in out]); f,X,Y=room(0.85,-0.60,n)
    print(f"{n} module(s): strongest ghost / true peak: default position {f[np.hypot(X,Y)>0.55].max()/f[np.hypot(X,Y)<=0.55].max():.2f}; over 361 positions {g.min():.2f}..{g.max():.2f}")
f,X,Y=room(0.85,-0.60,3); pk=(f==maximum_filter(f,size=25))&(np.hypot(X,Y)>0.55)
print("3 modules, default position: separate ghost spots left in the room: >5%% of full: %d, >15%%: %d"%(int((pk&(f>0.05)).sum()),int((pk&(f>0.15)).sum())))

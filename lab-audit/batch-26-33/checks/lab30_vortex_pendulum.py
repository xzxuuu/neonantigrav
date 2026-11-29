#!/usr/bin/env python3
# Own checks for lab 30. Run from the project root: python3 <path>/lab30_vortex_pendulum.py
import numpy as np, math
def ns(N, nu=0.0025, d=0.78, amp=6.0, T=5.6, dt=0.02, report=()):
    xs=np.linspace(0,2*math.pi,N,endpoint=False); X,Y=np.meshgrid(xs,xs)
    k=np.fft.fftfreq(N,1/N); KX,KY=np.meshgrid(k,k); K2=KX**2+KY**2; K2s=np.where(K2==0,1,K2); mask=(abs(KX)<N//3)&(abs(KY)<N//3)
    w=sum(amp*np.exp(-((X-math.pi-s*d)**2+(Y-math.pi)**2)/0.22) for s in (-1,1)); w-=w.mean(); W=np.fft.fft2(w)
    def rhs(W):
        p=W/K2s; p[0,0]=0
        u=np.fft.ifft2(1j*KY*p).real; v=np.fft.ifft2(-1j*KX*p).real
        return -np.fft.fft2(u*np.fft.ifft2(1j*KX*W).real+v*np.fft.ifft2(1j*KY*W).real)*mask-nu*K2*W
    def diag(W):
        a=abs(W)**2/N**4; E=0.5*np.sum(a/K2s*(K2>0)); Z=0.5*a.sum()
        km=np.sum(np.sqrt(K2)*a/K2s*(K2>0))/(2*E); w=np.fft.ifft2(W).real
        pk=(w>0.5*w.max()); 
        return E,Z,km,w[N//2,N//2],w.max(),w
    out=[diag(W)]; t=0
    for n in range(int(round(T/dt))):
        a=rhs(W);b=rhs(W+dt/2*a);c=rhs(W+dt/2*b);e=rhs(W+dt*c);W=W+dt/6*(a+2*b+2*c+e); t=(n+1)*dt
        if any(abs(t-r)<dt/2 for r in report): out.append((t,diag(W)))
    out.append(diag(W)); return out
def cores(w):
    from scipy.ndimage import label
    return label(w>0.5*w.max())[1]
for N,nu in ((64,.0025),(128,.0025),(128,.00025)):
    o=ns(N,nu); a,b=o[0],o[-1]
    print(f"N={N} nu={nu}: centre vorticity {a[3]:.3f} -> {b[3]:.3f} (x{b[3]/a[3]:.1f}); peak vorticity {a[4]:.2f}->{b[4]:.2f}; "
          f"energy kept {100*b[0]/a[0]:.1f}%, enstrophy lost {100*(1-b[1]/a[1]):.1f}%; <k> {a[2]:.3f}->{b[2]:.3f}; cores at end {cores(b[5])}")
print("centre vorticity against time (N=64):")
for t,d in ns(64,T=22.4,report=(2.8,5.6,8.4,11.2,16.8,22.4))[1:-1]:
    print(f"   t={t:5.2f}  centre {d[3]:.3f}  peak {d[4]:.3f}  separate cores {cores(d[5])}")

G=9.81
def f(s):
    t1,t2,w1,w2=s; d=t1-t2; c=math.cos(d); sn=math.sin(d); den=2-c*c
    return np.array([w1,w2,(-G*(2*math.sin(t1)-math.sin(t2)*c)-sn*(w2*w2+w1*w1*c))/den, sn*(2*w1*w1+2*G*math.cos(t1)+w2*w2*c)/den])
# equations of motion against the mass-matrix form
rng=np.random.default_rng(1); err=0
for _ in range(200):
    s=rng.uniform(-3,3,4); t1,t2,w1,w2=s; c=math.cos(t1-t2); sn=math.sin(t1-t2)
    a=np.linalg.solve([[2,c],[c,1]],[-sn*w2*w2-2*G*math.sin(t1), sn*w1*w1-G*math.sin(t2)]); err=max(err,np.abs(a-f(s)[2:]).max())
print("\ndouble pendulum: acceleration formula vs mass-matrix solution, max diff", err)
def E(s): t1,t2,w1,w2=s; return w1*w1+0.5*w2*w2+w1*w2*math.cos(t1-t2)-G*(2*math.cos(t1)+math.cos(t2))
def twins(t1,t2,dt,thr,T=30):
    a=np.array([t1,t2,0,0.]); b=a+[0.001,0,0,0]; E0=E(a); worst=0; hit=None; below=0; after=0; d14=None
    for k in range(1,int(round(T/dt))+1):
        out=[]
        for s in (a,b):
            p=f(s);q=f(s+dt/2*p);r=f(s+dt/2*q);u=f(s+dt*r); out.append(s+dt/6*(p+2*q+2*r+u))
        a,b=out; t=k*dt; sep=math.hypot(a[0]-b[0],a[1]-b[1])
        if t<=14+1e-9: worst=max(worst,abs(E(a)-E0))
        if hit is None and sep>thr: hit=t
        if hit: after+=1; below+= sep<=0.8
    return hit,worst,below/max(after,1)
for dt in (0.006,0.005,0.001,0.0002):
    for thr in (0.8,1.0):
        h,w,bl=twins(2.25,2.40,dt,thr)
        print(f"  chaos dt={dt}: separation first >{thr} rad at t={h:.2f}s; energy drift to 14 s {w:.1e}; share of later time back below 0.8: {bl:.0%}")
h,w,_=twins(0.35,0.35,0.006,0.8); print("  'Regular' preset of the page (0.35,0.35): crosses 0.8 rad at",h,"; drift",f"{w:.1e}")
h,w,_=twins(0.25,0.25,0.005,0.8); print("  'regular' run of the script (0.25,0.25): crosses at",h)

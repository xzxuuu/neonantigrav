# Lab 70 checks. run: python3 lab70.py
import numpy as np, math
def lam(d,k): J=np.array([[.8-k*k,1],[-1.8,-1-d*k*k]]); return max(np.linalg.eigvals(J).real)
ks=np.linspace(0,1.5,15001); L=[lam(20,k) for k in ks]; i=int(np.argmax(L)); band=ks[np.array(L)>0]
print('k*=%.4f lam*=%.4f band [%.3f,%.3f] lam0=%.3f d_c=%.4f'%(ks[i],L[i],band[0],band[-1],L[0],(5.6+math.sqrt(31.36-2.56))/1.28))
w,v=np.linalg.eig(np.array([[.8-ks[i]**2,1],[-1.8,-1-20*ks[i]**2]])); e=v[:,np.argmax(w.real)]; print('linear mode v/u = %.3f (page draws -0.55)'%(e[1]/e[0]).real)
# FFT peak over seeds
def fftk(seed,N=48,Lb=36.,T=26.,dt=.004):
    r=np.random.default_rng(seed); dx=Lb/N; u=1+.02*r.standard_normal((N,N)); v=.9+.02*r.standard_normal((N,N))
    lap=lambda Z:(np.roll(Z,1,0)+np.roll(Z,-1,0)+np.roll(Z,1,1)+np.roll(Z,-1,1)-4*Z)/dx**2
    for _ in range(int(T/dt)): a=u*u*v; u,v=u+dt*(lap(u)+.1-u+a), v+dt*(20*lap(v)+.9-a)
    P=abs(np.fft.fft2(u-u.mean()))**2; f=np.fft.fftfreq(N,dx)*2*math.pi; K=np.hypot(*np.meshgrid(f,f)); return K.ravel()[P.argmax()]
print('FFT peak k over seeds 70-75:',[round(float(fftk(s)),3) for s in range(70,76)],' grid spacing 2pi/36=%.3f'%(2*math.pi/36))
def W(Lg,q,s):
    M=np.zeros((Lg+1,Lg+1))
    for j in range(Lg+1):
        a=np.array([math.comb(Lg-j,a)*q**a*(1-q)**(Lg-j-a) for a in range(Lg-j+1)]); b=np.array([math.comb(j,b)*q**b*(1-q)**(j-b) for b in range(j+1)])
        c=np.convolve(a,b[::-1]); M[:,j]=c*(s if j==0 else 1)   # k = a + (j-b)
    return M
def exact(Lg,q,s):
    w,v=np.linalg.eig(W(Lg,max(q,1e-7),s)); x=abs(v[:,w.real.argmax()].real); return x/x.sum()
def power(Lg,q,s,it=140):
    M=W(Lg,max(q,1e-7),s); x=np.ones(Lg+1)/(Lg+1)
    for _ in range(it): x=M@x; x/=x.sum()
    return x
for q in (.03,.10,.105,.11,.115,.13,.15):
    a,b=exact(20,q,10),power(20,q,10); print('q=%.3f x0 exact %.5f%%  page(140 power its) %.5f%% | <d> exact %.2f page %.2f'%(q,100*a[0],100*b[0],a@np.arange(21),b@np.arange(21)))
worst=max((abs(exact(Lg,q,s)[0]-power(Lg,q,s)[0]),Lg,q,s) for Lg in range(10,25,2) for s in (3,10,25) for q in np.arange(0,.2201,.005))
print('worst |x0 error| over sliders: %.4f at L=%d q=%.3f sigma=%d'%worst)
print('q_c=%.4f  L_max at q=.03: floor(ln10/.03)=%d'%(1-10**-.05,int(math.log(10)/.03)))

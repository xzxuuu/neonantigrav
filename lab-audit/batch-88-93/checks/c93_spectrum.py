# usage: python3 c93.py <dir with proofs/>  (lab 93: are the forced-run slopes robust? forcing off / seeds / longer / energy flux sign)
import sys,math,numpy as np; sys.path.insert(0,sys.argv[1]+'/proofs')
from navier_stokes_turbulence_lab import PseudoSpectralNS2D as S
def run(seed=9304,F=8.5,warm=1600,samp=800,init=True):
    N=96;s=S(N,nu=6e-4,hyper_nu=8e-8);hy=np.where((s.k2>0)&(s.k2<=4.5),.14/np.where(s.k2>0,s.k2,1),0);s.lin_op=s.lin_op-hy;s.lin_op[0,0]=0
    r=np.random.default_rng(seed);m=(s.k_mag>=9.3)&(s.k_mag<=10.7)&s.dealias
    w=np.fft.fft2(r.normal(size=(N,N)))*np.exp(-.5*((s.k_mag-8)/3)**2)*s.dealias;w[0,0]=0;w*=math.sqrt(35/s.diagnostics(w)[1])*(1 if init else 1e-6)
    dt=.004;Ek=0;Pi=0;En=[]
    kb=np.rint(s.k_mag)
    for i in range(warm+samp):
        p=r.uniform(0,2*math.pi,(N,N));f=np.fft.fft2(np.fft.ifft2(np.where(m,np.exp(1j*p),0)).real)*m
        f*=(F/math.sqrt(dt))/math.sqrt(np.mean(np.fft.ifft2(f).real**2))
        w=s.step_rk4(w,dt,f_hat=f)
        if i in (warm,warm+samp//2,warm+samp-1): En.append(round(s.diagnostics(w)[0],3))
        if i>=warm:
            Ek=Ek+s.diagnostics(w)[4]/samp
            if i%20==0:
                T=np.real(np.conj(w*s.inv_k2)*s.nonlinear_hat(w))/N**4
                Pi=Pi+np.array([-T[kb<=K].sum() for K in (4,6,8,15,20)])*20/samp
    fit=lambda a,b:round(float(np.polyfit(np.log(np.arange(a,b+1)),np.log(Ek[a:b+1]),1)[0]),3)
    np.save('/dev/stdout' if 0 else sys.argv[2],Ek);return fit(2,8),fit(3,8),fit(12,26),fit(12,20),En,np.round(Pi,3).tolist()
run()
E=np.load(sys.argv[2]+'.npy');l=np.log10(E)
base=l[10]
for k in (2,5,8,9,10,11,12,20,28):
    d=-1.6-1.791*np.log10(k/10)+(.12 if k==10 else 0) if k<=10 else -1.6-2.888*np.log10(k/10)-(.15*(k-25) if k>25 else 0)
    print('k',k,'real log10 E rel k=2',round(float(l[k]-l[2]),2),'drawn rel k=2',round(float(d-(-1.6-1.791*np.log10(.2))),2))

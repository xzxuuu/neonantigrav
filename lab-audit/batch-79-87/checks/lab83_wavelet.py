# run: python3 lab-audit/batch-79-87/checks/lab83_wavelet.py   (needs numpy)
import numpy as np
# 1. uncertainty products
def prod(w,L,n=2**20):
    t=np.linspace(-L/2,L/2,n,endpoint=False); x=w(t); x=x/np.linalg.norm(x); st=np.sqrt((t**2*x**2).sum())
    d=np.gradient(x,t[1]-t[0]); return st*np.sqrt((d**2).sum())   # sigma_w^2 = |x'|^2/|x|^2
print('Hann',prod(lambda t:np.where(abs(t)<.5,np.cos(np.pi*t)**2,0),2),'Laplace',prod(lambda t:np.exp(-abs(t)),60))
for n in (2**12,2**16,2**20): print('boxcar on grid',n,prod(lambda t:(abs(t)<.5)*1.0,2,n))
# 2. area of drawn boxes (time in s x frequency in Hz; axis is log 72->3 Hz)
f=lambda y:72*(3/72)**y
for y0,y1,c in [(0,.34,16),(.34,.62,8),(.62,.84,4),(.84,1,2)]:
    print('wavelet box row',(y0,y1),'dt*df',round(1/c*(f(y0)-f(y1)),2),' dt*domega',round(2*np.pi/c*(f(y0)-f(y1)),1))
print('STFT rows dt*df',[round(1/8*(f(r/4)-f((r+1)/4)),2) for r in range(4)])
# 3. DWT vs FFT (page code)
N=256;t=np.arange(N)/N;G=lambda t,m,s:np.exp(-.5*((t-m)/s)**2)
sig={'burst':1.15*np.sin(2*np.pi*t)+.45*np.cos(4*np.pi*t)+.65*((t>.36)&(t<.48))+.9*G(t,.74,.018)*np.cos(60*np.pi*(t-.74)),
'chirp':.85*np.minimum(1,t/.1)*np.where(t<.86,1,np.exp(-((t-.86)/.04)**2))*np.sin(2*np.pi*(6*t+32*t**3))+1.65*G(t,.22,.008),
'hop':.85*np.where(t<.48,np.sin(20*np.pi*t),np.sin(60*np.pi*t))+1.7*G(t,.72,.007)*np.cos(128*np.pi*t),
'beats':.65*.75*(np.cos(28*np.pi*t)+np.cos(36*np.pi*t))+1.3*G(t,.3,.01)-1.3*G(t,.75,.01)}
s3=3**.5;h=np.array([1+s3,3+s3,3-s3,1-s3])/(4*2**.5);g=np.array([h[3],-h[2],h[1],-h[0]])
W=np.eye(N);n=N
for lv in range(5):
    M=np.zeros((n,n))
    for r in range(n//2):
        for k in range(4): M[r,(2*r+k)%n]+=h[k];M[n//2+r,(2*r+k)%n]+=g[k]
    B=np.eye(N);B[:n,:n]=M;W=B@W;n//=2
def errs(x,K):
    c=W@x;idx=np.argsort(-abs(c))[:K];k=np.zeros(N);k[idx]=c[idx];ed=np.linalg.norm(x-W.T@k)/np.linalg.norm(x)
    F=np.fft.rfft(x);ix=np.argsort(-abs(F),kind='stable')[:K//2+1];Z=0*F;Z[ix]=F[ix];ef=np.linalg.norm(x-np.fft.irfft(Z,N))/np.linalg.norm(x)
    return ed,ef
for nm,x in sig.items():
    ed,ef=errs(x,31);print(nm,'K=31 D4 %.4f FFT %.4f FFT/D4 %.2f'%(ed,ef,ef/ed))
print('burst K values where FFT beats D4:',[K for K in range(8,111) if errs(sig['burst'],K)[1]<errs(sig['burst'],K)[0]])
print('burst gain at K=8,16,52,80,110',[round(errs(sig['burst'],K)[1]/errs(sig['burst'],K)[0],2) for K in (8,16,52,80,110)])
# 4. scattering (page code)
k=np.arange(N);f2=np.where(k<=N//2,k,k-N)*2*np.pi/N;phi=np.exp(-.5*f2**2*144);P=[]
for j in range(8):
    xi=.72*np.pi/2**(j/2);sw=xi/3.4;p=np.zeros(N);w=k*2*np.pi/N
    p[1:N//2]=(np.exp(-.5*((w-xi)/sw)**2)-np.exp(-.5*(xi/sw)**2)*np.exp(-.5*(w/sw)**2))[1:N//2];P.append(p)
l2=np.linalg.norm;F=np.fft.fft;I=np.fft.ifft
def scat(x):
    X=F(x);v=[l2(I(X*phi).real)];U=[]
    for p in P:
        u=abs(I(X*p));U.append(F(u));v.append(l2(I(F(u)*phi).real))
    for a in range(8):
        for b in range(a+1,8): v.append(l2(I(F(abs(I(U[a]*P[b])))*phi).real))
    return np.array(v)
def ws(u): return G(u,.35,.11)*np.cos(72*np.pi*u)+.8*G(u,.68,.09)*np.cos(104*np.pi*u)
rel=lambda a,b:l2(a-b)/l2(a)
x=ws(t)
for e in (0,.005,.02,.04,.08):
    y=ws((t-e/(2*np.pi)*np.sin(2*np.pi*t))%1)
    a=rel(abs(F(x))[:128],abs(F(y))[:128]);b=rel(scat(x),scat(y))
    pooled=lambda z:np.array([l2(F(z)*p) for p in P])
    print('eps',e,'|FFT| %.3f scat %.3f'%(a,b),'| control: |FFT| pooled in the same 8 bands %.3f'%rel(pooled(x),pooled(y)),'paths',len(scat(x)))

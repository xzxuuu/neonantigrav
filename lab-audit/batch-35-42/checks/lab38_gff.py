# Lab 38 GFF checks. Run: python3 lab38_gff.py
import numpy as np
M=128;rng=np.random.default_rng(3);k=2*np.pi*np.fft.fftfreq(M);KX,KY=np.meshgrid(k,k)
lam=4*(np.sin(KX/2)**2+np.sin(KY/2)**2);A=np.zeros_like(lam);A[lam>0]=lam[lam>0]**-.5
C=np.real(np.fft.ifft2(A**2));r=np.arange(2,17);y=C[0,r];p=np.polyfit(np.log(r),y,1)
res=y-np.polyval(p,np.log(r));print("ensemble-exact lattice slope r=2..16: %.5f  (-1/2pi=%.5f) R2=%.5f"%(p[0],-1/(2*np.pi),1-(res**2).sum()/((y-y.mean())**2).sum()))
for r0,r1 in ((2,32),(8,48),(16,64)):
    r=np.arange(r0,r1+1);print(f" window {r0}-{r1}: slope {np.polyfit(np.log(r),C[0,r],1)[0]:.4f}")
fr=[]
for t in range(200):
    h=np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((M,M)))*A))
    fr.append(((h*np.roll(h,-1,1)<0)|(h*np.roll(h,-1,0)<0)).mean())
print("share of pixels painted gold as 'h=0 (SLE4)': %.1f%%"%(100*np.mean(fr)))
print("page gamma 1.6 equals LQG gamma (covariance -ln r convention):",round(1.6/np.sqrt(2*np.pi),3),"; page max 2.6 ->",round(2.6/np.sqrt(2*np.pi),3))

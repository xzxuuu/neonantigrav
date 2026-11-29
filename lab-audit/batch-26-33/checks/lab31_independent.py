#!/usr/bin/env python3
# Independent FPUT integration and resolution check of the "Cos->Train" preset. Run from the project root.
import numpy as np, math
from scipy.integrate import solve_ivp
N=16; j=np.arange(1,N+1)
def rhs(t,y):
    q=np.concatenate([[0],y[:N],[0]]); d=np.diff(q)
    return np.concatenate([y[N:], np.diff(d)+0.25*np.diff(d**2)])
y0=np.concatenate([3*np.sin(math.pi*j/17), np.zeros(N)])
te=np.arange(0,1300.1,2.0)
s=solve_ivp(rhs,(0,1300),y0,method='DOP853',rtol=1e-11,atol=1e-12,t_eval=te)
S=math.sqrt(2/17)*np.sin(math.pi*np.outer(j,j)/17); w=2*np.sin(math.pi*j/34)
E=0.5*((S@s.y[N:])**2+(w[:,None]*(S@s.y[:N]))**2); f=E[0]/E.sum(0)
i=np.argmin(f); late=te>450; k=np.where(late)[0][np.argmax(f[late])]
print(f"FPUT: E1 share min {100*f[i]:.2f}% at t={te[i]:.0f}; recurrence {100*f[k]:.2f}% at t={te[k]:.0f}")
# ILRK4 KdV for the cosine preset at two resolutions
def kdv(n,dt,T,disp=0.22,L=40):
    x=np.arange(n)*L/n; k=2*math.pi*np.fft.fftfreq(n,L/n); m=np.abs(np.fft.fftfreq(n,1/n))<n/3
    U=np.fft.fft(0.42*(1+np.cos(2*math.pi*x/L))); Eh=np.exp(1j*disp*k**3*dt/2); Ef=Eh**2
    NL=lambda V:-3j*k*np.fft.fft(np.fft.ifft(V).real**2)*m
    for _ in range(int(round(T/dt))):
        a=NL(U);b=NL(Eh*(U+dt/2*a));c=NL(Eh*U+dt/2*b);d=NL(Ef*U+dt*Eh*c); U=Ef*U+dt/6*(Ef*a+2*Eh*(b+c)+d)
    return np.fft.ifft(U).real
print("Cos->Train preset: page grid (128) against 512 points")
for T in (10,22,40):
    a=kdv(128,0.012,T); b=kdv(512,0.002,T)[::4]
    print(f"  t={T:3d}: rms difference {np.sqrt(np.mean((a-b)**2)):.3f}, max {np.abs(a-b).max():.3f}; max u page {a.max():.3f} fine {b.max():.3f}")
print(f"effective Zabusky-Kruskal delta^2 on x in [0,2]: {0.22/(8000*0.126):.2e}  (1965 paper: 0.022^2 = 4.84e-04; paper cited from memory)")
print("convergence of the reference itself (512 against 1024 points):")
for T in (10,22,40):
    a=kdv(512,0.002,T); b=kdv(1024,0.001,T)[::2]; print(f"  t={T:3d}: max difference {np.abs(a-b).max():.4f}")

# Own check of lab 43 (needs numpy). Run: python3 lab43_joukowsky.py
import numpy as np
d,U=0.12,1.0
def run(al,h,kutta=True,n=20000):
    z0=-d+1j*h; R=abs(1-z0); b=np.arctan2(h,1+d); a=np.radians(al)
    G=4*np.pi*R*np.sin(a+b) if kutta else 0.0
    th=-b+(np.arange(n)+0.5)*2*np.pi/n          # nodes straddle the trailing edge
    z=z0+R*np.exp(1j*th); zeta=z+1/z
    chord=np.max(np.abs(zeta-2))                  # TE to farthest point
    xchord=zeta.real.max()-zeta.real.min()
    page=2*np.pi*np.sin(a+b); exact=2*G/(U*chord)
    return R,np.degrees(b),G,chord,xchord,page,exact
for al,h in [(8,.10),(0,.10),(8,0),(18,.2),(-10,0)]:
    R,b,G,c,xc,page,ex=run(al,h)
    print(f"alpha={al:+d} h={h:.2f}: Gamma={G:.3f} chord={c:.4f} (x-extent {xc:.4f})  page C_L={page:.3f}  L/(q*chord)={ex:.3f}  ratio={ex/page:.4f}")
# Kutta OFF: far-field pressure force (contour of radius 5 in z-plane, away from the singular TE)
def far(G,a,z0,R,n=4096,r=5.0):
    th=np.arange(n)*2*np.pi/n; z=z0+r*np.exp(1j*th); dz=1j*r*np.exp(1j*th)
    w=np.exp(-1j*a)-R**2*np.exp(1j*a)/(z-z0)**2+1j*G/(2*np.pi*(z-z0))
    f=w**2/(1-1/z**2)                             # Blasius: Fx - iFy = i/2 \oint (dW/dzeta)^2 dzeta
    F=0.5j*np.sum(f*dz)*2*np.pi/n
    return np.conj(F)*np.exp(-1j*a)
z0=-d+0.1j; R=abs(1-z0); a=np.radians(8); b=np.arctan2(.1,1.12)
for G in (4*np.pi*R*np.sin(a+b),0.0):
    F=far(G,a,z0,R); print(f"Blasius far contour Gamma={G:.4f}: drag={F.real:.2e} lift={F.imag:.5f} rho*U*Gamma={G:.5f}")
# Tracer speed in the zeta panel: page advects in z and maps, so drawn speed = |zeta'|^2 x true speed
for th in (-b+0.02, np.pi/2, np.pi):
    z=z0+R*np.exp(1j*th); print(f"theta={th:+.2f} rad: drawn/true tracer speed in zeta plane = {abs(1-1/z**2)**2:.4f}")

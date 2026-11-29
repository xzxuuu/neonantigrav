# Lab 35 rendering checks. Run: python3 lab35_render.py   (needs numpy)
import numpy as np
RW,RH=190,152
c=0.34+0.42j; x=np.linspace(-1.85,1.85,RW); y=np.linspace(1.48,-1.48,RH); z=x[None,:]+1j*y[:,None]; alive=np.ones(z.shape,bool)
for k in range(72):
    z[alive]=z[alive]**2+c; alive&=abs(z)<=4
print("'Cantor Dust' preset: raster pixels painted as inside (not escaped in 72 its):",int(alive.sum()))
for w in (343.75,494):
    print(f"canvas {w}x275: horizontal/vertical scale = {(w/3.7)/(275/2.96):.3f}")
for name,c in (("rabbit",-0.122561+0.744862j),("dendrite",1j)):
    z=0; orb=[]
    for k in range(6): z=z*z+c; orb.append(complex(np.round(z,4)))
    print(name,orb)

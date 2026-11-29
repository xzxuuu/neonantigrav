import numpy as np, math, itertools
from scipy.stats import beta
print("=== #34 can the three Gray-Scott presets have a Turing instability? (page uses Du=0.16, Dv=0.08)")
Du,Dv=0.16,0.08
for name,F,k in (("coral",0.0545,0.062),("mitosis",0.0367,0.0649),("spots",0.030,0.062),("proof script",0.035,0.057)):
    states=[(1.0,0.0)]
    disc=F*F-4*F*(F+k)**2
    if disc>=0:
        for s in (+1,-1):
            v=(F+s*math.sqrt(disc))/(2*(F+k)); states.append(((F+k)/v,v))
    out=[]
    for u,v in states:
        J=np.array([[-v*v-F,-2*u*v],[v*v,2*u*v-(F+k)]])
        stable0=max(np.linalg.eigvals(J).real)<0
        q2=np.linspace(0,60,60001)
        g=[max(np.linalg.eigvals(J-np.diag([Du*q,Dv*q])).real) for q in q2[::20]]
        turing=stable0 and max(g)>1e-9
        out.append(f"(u={u:.3f},v={v:.3f}) {'stable' if stable0 else 'unstable'} without diffusion{', TURING-unstable' if turing else ''}")
    print(f"  {name:13s} F={F} k={k}: " + " | ".join(out))

print("=== #25 chirp numbers")
G,c,Ms=6.67430e-11,2.99792458e8,1.98847e30
def tau(mc,f=35): return 5/256*(G*mc*Ms/c**3)**(-5/3)*(math.pi*f)**(-8/3)
mc=(36*29)**0.6/65**0.2
print(f"  chirp mass {mc:.2f}; time from 35 Hz: {tau(mc):.4f} s (source masses), {tau(mc*1.09):.4f} s (detector frame, z=0.09, which is what LIGO's clock sees)")
um,tf=0.78,0.045
fm=35*((um+tf)/tf)**0.375
print(f"  page readout just before merger: {fm:.0f} Hz, then jumps to the label 'Ringdown (~250 Hz)'")
r=54*0.625*tf**-0.375
print(f"  drawn waveform phase rate: before merger {r:.1f}, during ringdown {r:.1f} (unchanged, so the curve never speeds up to match 250 Hz)")
print(f"  strain: page and script use x'=(1+h)x; GR gives x'=(1+h/2)x, so the script's 'exact' area 1-h^2 should be 1-h^2/4")
print("=== #25 the CMB curve is a hand-tuned formula: where are its peaks at its own 'Planck' setting?")
def D(l,ob=0.0224,ok=0.0):
    Rb=27.8*ob; cs=math.sqrt(1.623/(1+Rb)); lA=302/cs*math.exp(2.15*ok)
    sw=1050*(max(2,l)/20)**-0.04*math.exp(-(l/130)**2); x=math.pi*(l+0.265*lA)/lA
    drive=1+1.45*(l/180)**1.35/(1+(l/240)**1.55); silk=math.exp(-(l/(1080*(ob/0.0224)**0.18))**1.68)
    return sw+1750*drive*silk*((math.cos(x)-0.58*Rb)**2+(0.42*math.sin(x))**2)*(1-math.exp(-(l/95)**2.2))
L=np.arange(50,1400)
def peaks(**kw):
    y=np.array([D(l,**kw) for l in L]); i=np.where((y[1:-1]>y[:-2])&(y[1:-1]>y[2:]))[0]+1; return [(int(L[j]),int(y[j])) for j in i]
for ob in (0.006,0.0224,0.044):
    p=peaks(ob=ob); print(f"  Ob h2={ob}: (l, height) {p[:3]}; 1st/2nd height ratio {p[0][1]/p[1][1]:.2f}")
print("  observed (Planck 2018, approximate): l = 220, 538, 811; heights about 5700, 2500, 2500 uK^2")

print("=== #59 '95% within 90 +- x deg' formula vs exact distribution")
for d in (2,3,10,100,1000):
    page=min(90,math.degrees(math.asin(min(1,1.96/math.sqrt(d)))))
    q=beta.ppf(0.975,(d-1)/2,(d-1)/2); exact=math.degrees(math.asin(2*q-1))
    print(f"  d={d:4d}: page {page:5.1f}  exact {exact:5.1f}")
print("=== #59 card quotes JL std 0.06248 vs 0.06250 at k=128: spread over 40 fresh draws (D=2000, 120 points)")
rng=np.random.default_rng(1); X=rng.normal(size=(120,2000))/math.sqrt(2000)
iu=np.triu_indices(120,1)
def dist(A):
    s=(A**2).sum(1); return np.sqrt(np.maximum(s[:,None]+s[None]-2*A@A.T,0))[iu]
d0=dist(X); st=[]
for t in range(40): st.append(np.std(dist(X@(rng.normal(size=(2000,128))/math.sqrt(128)))/d0))
print(f"  std ratio: mean {np.mean(st):.5f}, range {min(st):.5f} to {max(st):.5f} (theory {1/math.sqrt(256):.5f})")
V=[math.pi**(d/2)/math.gamma(d/2+1) for d in range(1,15)]; print(f"  unit-ball volume maximal at integer d={1+int(np.argmax(V))}; r_c(5)={(5**.5-1)/2:.4f}=1/phi")

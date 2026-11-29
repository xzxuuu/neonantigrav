# Lab 56: the labs.json headline split (a=0.998, r0=1.07) tested with the equatorial radial potential,
# plus Bardeen shadow extremes. Run from the project root: python3 -B <this file>
import importlib.util,math,numpy as np
sp=importlib.util.spec_from_file_location('k','proofs/kerr_ergosphere_lab.py');k=importlib.util.module_from_spec(sp);sp.loader.exec_module(k)
a,r0=0.998,1.07
s=k.exact_penrose_split(r0,a)
R=lambda r,E,L,mu:(E*(r*r+a*a)-a*L)**2-(r*r-2*r+a*a)*(mu*mu*r*r+(L-a*E)**2)
print('E_A',round(s['E_A'],5),'E_B',round(s['E_B'],5),'L0',round(s['L0'],5))
rph=2*(1+math.cos(2/3*math.acos(-a)));print('r_ph+ =',round(rph,5),'> r0 =',r0,'; marginally bound radius =',round(2-a+2*math.sqrt(1-a),5))
for name,E,L,mu in [('photon A',s['E_A'],s['L_A'],0),('incoming particle',1,s['L0'],1)]:
    print(f'{name}: R(r0)={R(r0,E,L,mu):.1e}, R(r0+0.001)={R(r0+0.001,E,L,mu):.2e}, R(r0-0.001)={R(r0-.001,E,L,mu):.2e}  (negative = forbidden)')
for aa in (0.5,0.7,0.7072): print('a',aa,'prograde photon orbit',round(2*(1+math.cos(2/3*math.acos(-aa))),4),'(ergosphere edge 2)')

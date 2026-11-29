#!/usr/bin/env python3
# Independent boundary values using scipy's Mathieu characteristic values and an adaptive integrator.
import numpy as np
from scipy.special import mathieu_b
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
print("a=0 first stability edge: b_1(q)=0 at q =", brentq(lambda q: mathieu_b(1,q), 0.5, 1.2))
def trace(w,g=9.81,a=0.08,L=1.0):
    P=2*np.pi/w
    f=lambda t,y:[y[1],(g-a*w*w*np.cos(w*t))/L*y[0]]
    return sum(solve_ivp(f,(0,P),s,rtol=1e-12,atol=1e-12).y[i,-1] for i,s in enumerate(([1,0],[0,1])))
wc=np.sqrt(2*9.81)/0.08
print("exact linear threshold for upright stability (undamped), w/wc =", brentq(lambda w: trace(w)-2, 0.97*wc, 1.05*wc)/wc)
for r in (1.05,1.1,1.45): print(f"averaged-potential basin half-width at w/wc={r}: {np.degrees(np.arccos(1/r**2)):.1f} deg")

"""Lab 94 independent checks. Run: python3 lab-audit/batch-94-100/checks/lab94_horizons.py
Re-implements the page's formulas next to independent exact ones (no project code is run)."""
import numpy as np
from scipy.special import lambertw
from scipy.integrate import quad

print("== (a) 'Approx Radius r' readout (Schwarzschild preset) vs exact Kruskal inversion, M=1 ==")
def page_r(x, t):
    U, V = 0.5*(t-x)*np.pi/2, 0.5*(t+x)*np.pi/2
    uv = np.tan(U)*np.tan(V)
    inBH = t > abs(x)
    return 2*(1-min(0.98, max(0, uv))) if inBH else 2+2.5*np.log(1+max(0, -uv))
def true_r(x, t):
    U, V = 0.5*(t-x)*np.pi/2, 0.5*(t+x)*np.pi/2
    uv = np.tan(U)*np.tan(V)             # uv = (1 - r/2M) e^{r/2M}
    return 2*(1+np.real(lambertw(-uv/np.e)))
for name, (x, t) in {"default P (I)": (0.84, -0.12), "'Place in Region I'": (0.88, -0.10),
                     "'Drop Inside BH'": (0.16, 0.48), "near singularity": (0.0, 0.95),
                     "far, near i0": (1.90, 0.0), "white hole (IV)": (0.0, -0.80),
                     "region III": (-1.0, 0.0)}.items():
    print(f"  {name:22s} (x,t)=({x},{t}): page {page_r(x,t):6.2f} M   true {true_r(x,t):6.2f} M")

print("\n== (b) radial infall from r0: proper time, distant time ==")
def tau_of(eta, r0): return np.sqrt(r0**3/8)*(eta+np.sin(eta))
def t_exact(eta, r0):                    # MTW eq. 31.10, M=1
    q = np.sqrt(r0/2-1); th = np.tan(eta/2)
    return 2*np.log(abs((q+th)/(q-th))) + 2*q*(eta + (r0/4)*(eta+np.sin(eta)))
def page_curve(r0):                      # page infallCurve()
    E = np.sqrt(1-2/r0); tc = 0; pts = []
    for i in range(201):
        eta = i/200*np.pi; r = 0.5*r0*(1+np.cos(eta))
        if i > 0 and r > 2.005:
            prev = pts[-1][1]; rm = 0.5*(r+prev); dr = prev-r
            v = np.sqrt(max(1e-9, 2*(1/rm-1/r0))); f = max(1e-4, 1-2/rm)
            tc += E/(f*v)*dr
        pts.append((eta, r, tau_of(eta, r0), tc if r > 2.005 else np.inf))
    return pts
eta_h = np.arccos(4/6-1)
print(f"  r0=6: tau_hor={tau_of(eta_h,6):.6f}  tau_sing={tau_of(np.pi,6):.6f}  (script docstring says tau_hor=14.374646)")
p = page_curve(6)
for pct in (10, 30, 50, 58):
    i = round(pct/100*200); eta, r, tau, t = p[i]
    print(f"  eta={pct}%: r={r:.3f}  page t={t:.3f}  exact t={t_exact(eta,6):.3f}")
print("\n== (c) static pill 'tau_hor=14.83M tau_sing=16.32M' vs true values at other r0 ==")
for r0 in (3, 6, 10):
    eh = np.arccos(4/r0-1)
    print(f"  r0={r0}: tau_hor={tau_of(eh,r0):.2f}  tau_sing={tau_of(np.pi,r0):.2f}")
print("\n== (d) 'Jump to r = 2M': radius actually shown ==")
for r0 in np.arange(3, 10.5, 0.5):
    pct = int(np.floor(np.arccos(4/r0-1)/np.pi*100+0.5))
    i = int(np.floor(pct/100*200+0.5)); r = page_curve(r0)[i][1]
    print(f"  r0={r0:4.1f}: slider {pct}% -> r={r:.2f} M")
print("\n== (e) legend 'Clock Rate dtau/dt = sqrt(1-2M/r)' vs the infalling clock (r0=6) ==")
for r in (6, 4, 3, 2.5, 2.1):
    print(f"  r={r}: legend {np.sqrt(1-2/r):.3f}   infaller dtau/dt=(1-2M/r)/E = {(1-2/r)/np.sqrt(1-2/6):.3f}")

print("\n== (f) Page time ==")
tp = 1-1/(2*np.sqrt(2))
print(f"  S_BH=S0/2 at t/t_evap = {tp:.6f}")
beta = 1.48472   # Page 1976/2013: radiation entropy emitted / BH entropy lost (cited from memory)
S = beta/(1+beta)
print(f"  with beta={beta}: S_rad=S_BH at t/t_evap = {1-S**1.5:.4f}")
for f in (0.63, 0.645, 0.665):
    print(f"  slider {100*f:.1f}%: pill shows 'S_BH = 50.0%' (|f-t_Page|={abs(f-tp):.3f}<0.02); actual S_BH={(1-f)**(2/3)*100:.1f}%")

print("\n== (g) Evaporating diagram: 'Hawking rays' vs future null infinity x+t=1.6 ==")
for k in range(1, 5):
    h = 0.08*k; end = (h+0.68, h+0.65)
    print(f"  ray {k}: ends at x+t={sum(end):.2f}  {'OUTSIDE the spacetime' if sum(end) > 1.6 else 'inside'}")

print("\n== (h) script tautologies ==")
import math
u = 0.7
print("  dU_null = atan(u)-atan(u) =", math.atan(u)-math.atan(u), "-> 'null slope' is x/x = 1 by construction")

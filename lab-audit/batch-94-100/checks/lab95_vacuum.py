"""Lab 95 independent checks. Run: python3 lab-audit/batch-94-100/checks/lab95_vacuum.py"""
import numpy as np
from scipy.integrate import quad, dblquad
hbar, c, e, me, kB, G = 1.054571817e-34, 2.99792458e8, 1.602176634e-19, 9.1093837015e-31, 1.380649e-23, 6.6743e-11
print(f"E_c = {me**2*c**3/(e*hbar):.5e} V/m ;  a for 1 K = {2*np.pi*c*kB/hbar:.4e} m/s^2")
P = lambda d: np.pi**2*hbar*c/(240*d**4)
print(f"ideal-mirror P: 100 nm {P(1e-7):.3f} Pa ; 10 nm {P(1e-8)/101325:.4f} atm")

def eta(d_nm, wp_eV=9.0):          # Lifshitz T=0, plasma model: ratio real/ideal pressure
    d = d_nm*1e-9; xp = wp_eV*e/hbar*d/c
    def f(y, x):
        eps = 1+(xp/x)**2; k1 = np.sqrt(y*y+(eps-1)*x*x)
        s = 0
        for r in ((y-k1)/(y+k1), (eps*y-k1)/(eps*y+k1)):
            q = r*r*np.exp(-2*y); s += q/(1-q)
        return y*y*s
    v = quad(lambda x: quad(f, x, x+30, args=(x,), limit=200)[0], 1e-9, 30, limit=200)[0]
    return v/(np.pi**4/120)
print("real metal (gold-like plasma frequency 9 eV, from memory) / ideal:")
for d in (10, 100, 400):
    r = eta(d); print(f"  d={d:3d} nm: factor {r:.3f} -> {P(d*1e-9)*r:.3e} Pa" + (f" = {P(d*1e-9)*r/101325:.3f} atm" if d == 10 else ""))

print("plot titled 'log10 Gamma(E)' draws sum n^-2 exp(-n pi Ec/E) without the (E)^2 prefactor:")
S = lambda x: sum(np.exp(-n*np.pi/x)/n**2 for n in range(1, 17))
for x in (0.1, 1.0, 2.0): print(f"  E/Ec={x}: plotted {np.log10(S(x)):.2f}   with E^2 {np.log10(S(x)*x*x):.2f} (relative to E=Ec units)")

print("animation spawn probability per frame (page) vs physical rate E^2*sum, both relative to E=Ec:")
spawn = lambda x: 0.015 if x < 0.25 else min(0.45, 0.06+0.22*x)
for x in (0.1, 0.25, 0.5, 1.0, 2.0):
    print(f"  E/Ec={x:4}: page {spawn(x)/spawn(1):.3f}   physics {x*x*S(x)/S(1):.2e}")

print("drawn barrier width (px) 96/(0.25+0.72 x) vs label L=2/x:")
for x in (0.1, 2.0): print(f"  x={x}: drawn {96/(0.25+0.72*x):.0f} px, label {2/x:.1f} lambda_C")

print("direction: page draws E(x) = +-mc^2 - eEx, i.e. electron potential energy falls toward +x, so the electron")
print("  accelerates toward +x. The axis says the field points toward +x, where force on charge -e is -eE (toward -x).")

print("Rindler panel: scale 82 px/unit, clip half-width 185 px -> visible x <= %.3f ; apex x=1/a:" % (185/82))
for a in (0.4, 0.5, 0.6): print(f"  a={a}: apex {1/a:.3f} {'OFF PANEL (no hyperbola drawn)' if 1/a > 185/82 else 'visible'}")

print("script Bogoliubov 'proof': alpha2 := n+1, beta2 := n, then alpha2-beta2-1 = 0 by construction")
print("script T_U(kappa) vs T_H: both are hbar c^3/(8 pi G M kB) after substituting kappa = c^4/(4GM) (algebraic identity)")

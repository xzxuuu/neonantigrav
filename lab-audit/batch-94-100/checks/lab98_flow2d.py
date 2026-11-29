"""Lab 98: 2D normalised Ricci flow by finite volumes (own code).  Run: python3 lab-audit/batch-94-100/checks/lab98_flow2d.py"""
import numpy as np
from scipy.integrate import solve_ivp
from numpy.polynomial import legendre as L
N = 400; dx = 2/N; x = -1 + dx*(np.arange(N)+.5); face = -1 + dx*np.arange(1, N)
def lap(u):
    fl = (1-face**2)*np.diff(u)/dx
    return np.diff(np.concatenate(([0], fl, [0])))/dx
def K(u): return (1-lap(u))*np.exp(-2*u)
def area(u): return 2*np.pi*dx*np.exp(2*u).sum()
for name, c in (("script peanut", (0, 0, .55, .05, -.16)), ("page peanut", (0, 0, .52, .04, -.14))):
    u0 = L.legval(x, c); u0 -= 0.5*np.log(area(u0)/(4*np.pi))
    rhs = lambda t, u: 4*np.pi/area(u) - K(u)
    s = solve_ivp(rhs, (0, 3), u0, method="BDF", rtol=1e-10, atol=1e-12, t_eval=[0, 3])
    sig = lambda u: np.sqrt((np.exp(2*u)*(K(u)-4*np.pi/area(u))**2).sum()*dx*2*np.pi/area(u))
    k0, k3 = K(u0), K(s.y[:, -1])
    print(f"{name:14s} K0 in [{k0.min():.2f},{k0.max():.2f}]  K(3) in [{k3.min():.5f},{k3.max():.5f}]  sigma {sig(u0):.4f} -> {sig(s.y[:,-1]):.2e} ({sig(u0)/sig(s.y[:,-1]):.2e}x)")

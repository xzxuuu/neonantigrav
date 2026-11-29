"""Lab 99: own-code verification of the claims that hold.  Run: python3 lab-audit/batch-94-100/checks/lab99_independent.py"""
import numpy as np
from scipy.integrate import solve_ivp
mus = 3*np.c_[np.cos(np.arange(8)*np.pi/4), np.sin(np.arange(8)*np.pi/4)]; s1 = 0.22

def v_closed(x, t):               # E[X1 - X0 | X_t = x], derived independently
    var = (1-t)**2 + (t*s1)**2
    d = x[:, None, :] - t*mus
    lw = -0.5*(d**2).sum(2)/var; lw -= lw.max(1, keepdims=True); w = np.exp(lw); w /= w.sum(1, keepdims=True)
    return ((mus + (t*s1**2-(1-t))/var*d)*w[:, :, None]).sum(1)

print("== marginal velocity vs Monte Carlo conditional expectation ==")
rng = np.random.default_rng(5); n = 4_000_000
x0 = rng.normal(size=(n, 2)); x1 = mus[rng.integers(0, 8, n)] + s1*rng.normal(size=(n, 2))
for t, p in ((0.3, (0.5, 0.2)), (0.6, (1.2, 1.0))):
    xt = (1-t)*x0 + t*x1; m = np.linalg.norm(xt-p, axis=1) < 0.05
    print(f"  t={t} x={p}: closed {np.round(v_closed(np.array([p]), t)[0], 3)}  MC {np.round((x1-x0)[m].mean(0), 3)} (n={m.sum()})")
print("== transport cost: independent pairs vs flow pairs ==")
a = rng.normal(size=(1200, 2)); b = mus[rng.integers(0, 8, 1200)] + s1*rng.normal(size=(1200, 2))
sol = solve_ivp(lambda t, y: v_closed(y.reshape(-1, 2), t).ravel(), (0, 1), a.ravel(), rtol=1e-7, atol=1e-9)
z = sol.y[:, -1].reshape(-1, 2)
c0, c1 = ((b-a)**2).sum(1).mean(), ((z-a)**2).sum(1).mean()
print(f"  {c0:.3f} -> {c1:.3f}  ({100*(1-c1/c0):.1f}% lower)")

print("== neural ODE adjoint and change of variables, own network and own solver ==")
H = 6; g = np.random.default_rng(1)
W1, b1, wt, W2, b2 = g.normal(0, .45, (H, 2)), g.normal(0, .45, H), g.normal(0, .45, H), g.normal(0, .45, (2, H)), g.normal(0, .45, 2)
th = np.concatenate([W1.ravel(), b1, wt, W2.ravel(), b2])
def parts(th): return th[:12].reshape(6, 2), th[12:18], th[18:24], th[24:36].reshape(2, 6), th[36:]
def f(t, z, th):
    W1, b1, wt, W2, b2 = parts(th); return W2 @ np.tanh(W1 @ z + b1 + wt*t) + b2
def fwd(th, z0): return solve_ivp(f, (0, 1), z0, args=(th,), rtol=1e-12, atol=1e-13).y[:, -1]
z0, tgt = np.array([.85, -.55]), np.array([-.4, 1.15]); z1 = fwd(th, z0)
def back(t, y):
    z, a = y[:2], y[2:4]; W1, b1, wt, W2, b2 = parts(th); h = np.tanh(W1 @ z + b1 + wt*t); s = 1-h*h
    J = (W2*s) @ W1; dp = (W2.T @ a)*s
    gr = np.concatenate([np.outer(dp, z).ravel(), dp, dp*t, np.outer(a, h).ravel(), a])
    return np.concatenate([f(t, z, th), -J.T @ a, -gr, [np.trace(J)]])
y = solve_ivp(back, (1, 0), np.concatenate([z1, z1-tgt, np.zeros(len(th)), [0]]), rtol=1e-12, atol=1e-13).y[:, -1]
fd = np.array([(0.5*((fwd(th+e, z0)-tgt)**2).sum() - 0.5*((fwd(th-e, z0)-tgt)**2).sum())/2e-6 for e in np.eye(len(th))*1e-6])
Jf = np.column_stack([(fwd(th, z0+e)-fwd(th, z0-e))/2e-6 for e in np.eye(2)*1e-6])
print(f"  params {len(th)}; max |adjoint - FD| = {np.abs(y[4:-1]-fd).max():.1e}; recon {np.linalg.norm(y[:2]-z0):.1e}; |int tr J - ln|det|| = {abs(-y[-1]-np.log(abs(np.linalg.det(Jf)))):.1e}")

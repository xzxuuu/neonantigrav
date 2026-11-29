#!/usr/bin/env python3
# Own checks for lab 26. Run from the project root: python3 <path>/lab26_ising_feigenbaum.py
import numpy as np, math

# 1. Superstable parameters by Newton iteration (own, independent of the script's brackets)
def f_and_df(r, n):
    x, d = 0.5, 0.0
    for _ in range(n):
        x, d = r*x*(1-x), x*(1-x) + r*(1-2*x)*d
    return x-0.5, d
R = [2.0, 1+math.sqrt(5)]
delta = 4.7
for k in range(2, 10):
    r = R[-1] + (R[-1]-R[-2])/delta
    for _ in range(60):
        g, d = f_and_df(r, 2**k); step = g/d; r -= step
        if abs(step) < 1e-15: break
    R.append(r); delta = (R[-2]-R[-3])/(R[-1]-R[-2])
    print(f"period {2**k:4d}: R={r:.10f}  delta={delta:.5f}")
g,_ = f_and_df(3.56992, 64)
print("script's period-64 'root' 3.56992: f^64(0.5)-0.5 =", g, "; sign at its bracket ends:",
      np.sign(f_and_df(3.56982,64)[0]), np.sign(g))

# 2. Page's Lyapunov readout (220 columns, x0=.371, 180 transient, 64 samples, nearest column)
def lam(r, trans, n, x=0.371):
    for _ in range(trans): x = r*x*(1-x)
    s = 0.0
    for _ in range(n):
        x = r*x*(1-x); s += math.log(max(1e-9, abs(r*(1-2*x))))
    return s/n
def page_readout(cur):
    i = int(math.floor((cur-2.8)/1.2*219 + 0.5)); rc = 2.8 + i/219*1.2
    return rc, lam(rc,180,64)
for cur in [3.5699456, 3.83, 3.0, 3.449, 3.55, 3.56, 3.74, 3.63]:
    rc, l = page_readout(cur)
    print(f"cursor r={cur}: page uses column r={rc:.4f}, shows lambda={l:+.2f}; true lambda(r)={lam(cur,200000,400000):+.4f}")
# how often does the Chaos/Periodic tag disagree with the sign of the true exponent, across drag positions
bad = n = 0
for cur in np.linspace(2.8, 4.0, 601):
    if abs(cur-3.5699456) < 0.025: continue
    rc,l = page_readout(cur); t = lam(cur,20000,40000); n += 1
    bad += (l > 0.02) != (t > 0.002)
print(f"Chaos/Periodic tag wrong at {bad}/{n} cursor positions")

# 3. Exact finite-size heat capacity (Kaufman solution), so no Monte Carlo noise
def lnZ(L, b):
    K = b
    def gamma(k):
        c = math.cosh(2*K)/math.tanh(2*K) - math.cos(math.pi*k/L)
        if k == 0: return 2*K + math.log(math.tanh(K))
        return math.acosh(c)
    odd  = [gamma(2*r+1) for r in range(L)]
    even = [gamma(2*r) for r in range(L)]
    lp = lambda g, fn: (sum(g_/2*L + math.log1p(math.exp(-L*g_)) for g_ in g), 1) if fn=='c' else \
        (sum(L*abs(g_)/2 + math.log(-math.expm1(-L*abs(g_))) if g_!=0 else -math.inf for g_ in g),
         int(np.prod([np.sign(g_) for g_ in g])))
    terms = [lp(odd,'c'), lp(odd,'s'), lp(even,'c'), lp(even,'s')]
    m = max(t[0] for t in terms)
    s = sum(sg*math.exp(v-m) for v, sg in terms if v > -math.inf)
    return math.log(0.5) + (L*L/2)*math.log(2*math.sinh(2*K)) + m + math.log(s)
def Cv(L, T, h=1e-4):
    b = 1/T
    return b*b*(lnZ(L,b+h)-2*lnZ(L,b)+lnZ(L,b-h))/h**2/(L*L)
Tc = 2/math.log(1+math.sqrt(2))
for L in (24, 64):
    Ts = np.linspace(2.0, 2.6, 601); c = [Cv(L,T) for T in Ts]
    i = int(np.argmax(c))
    print(f"L={L}: Cv peak {c[i]:.3f} at T={Ts[i]:.3f} (Tc={Tc:.4f}); Cv(Tc)={Cv(L,Tc):.3f}; Cv(1.6)={Cv(L,1.6):.4f}; "
          f"peak/Cv(1.6)={c[i]/Cv(L,1.6):.1f}, peak/Cv(3.1)={c[i]/Cv(L,3.1):.1f}, peak/Cv(1.3)={c[i]/Cv(L,1.3):.0f}")
    F = [Cv(L,T)/T**2 for T in Ts]; j=int(np.argmax(F))
    print(f"      Fisher information about T (Var E/T^4 = N Cv/T^2) peaks at T={Ts[j]:.3f}")
print("script's own ratio: max Cv / Cv(T=1.6) =", 1.9216/0.2328, "with the max at T=2.36")

# 4. Controls: finite-size formula against brute force (L=4), and the column the page reads at r_infinity
import itertools
S = np.array(list(itertools.product([-1,1], repeat=16))).reshape(-1,4,4)
En = -(S*np.roll(S,1,1) + S*np.roll(S,1,2)).sum((1,2))
print("\nlnZ(L=4, beta=0.5): formula", lnZ(4,0.5), " brute force", math.log(np.exp(-0.5*En).sum()))
rc = 2.8 + 141/219*1.2
for x0 in (0.371, 0.1, 0.8):
    x = x0
    for _ in range(180): x = rc*x*(1-x)
    s = 0
    for _ in range(64):
        x = rc*x*(1-x); s += math.log(max(1e-9, abs(rc*(1-2*x))))
    print(f"page column r={rc:.4f}, 64-sample lambda from x0={x0}: {s/64:+.3f}")
print(f"same column, long run: {lam(rc,200000,400000):+.3f}")

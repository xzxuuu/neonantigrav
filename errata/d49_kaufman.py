"""Exact finite-torus 2D Ising (Kaufman / Ferdinand-Fisher) energy and specific heat per site, for checking #49's Wolff table (ERRATA E808-).
   python3 -I errata/d49_kaufman.py OUT.json"""
import sys, json, itertools
import mpmath as mp
mp.mp.dps = 40

def lnZ(beta, m, n):
    K = mp.mpf(beta)
    Ks = mp.atanh(mp.e ** (-2 * K))            # dual coupling
    c = mp.cosh(2 * Ks) * mp.cosh(2 * K); s = mp.sinh(2 * Ks) * mp.sinh(2 * K)
    def gam(r):
        v = mp.acosh(c - s * mp.cos(mp.pi * r / n))
        return v
    g = [gam(r) for r in range(2 * n)]
    g0 = 2 * K + mp.log(mp.tanh(K))            # signed gamma_0 (negative above Tc)
    g[0] = g0
    P1 = mp.mpf(1); P2 = mp.mpf(1); P3 = mp.mpf(1); P4 = mp.mpf(1)
    for r in range(n):
        a = g[2 * r + 1]; b = g[2 * r]
        P1 *= 2 * mp.cosh(m * a / 2); P2 *= 2 * mp.sinh(m * a / 2)
        P3 *= 2 * mp.cosh(m * b / 2); P4 *= 2 * mp.sinh(m * b / 2)
    Z = 0.5 * (2 * mp.sinh(2 * K)) ** (mp.mpf(m * n) / 2) * (P1 + P2 + P3 + P4)
    return mp.log(Z)

def brute(beta, L):
    N = L * L; Zs = 0; E1 = 0; E2 = 0
    for bits in range(1 << N):
        s = [1 if (bits >> i) & 1 else -1 for i in range(N)]
        E = 0
        for r in range(L):
            for c in range(L):
                E -= s[r * L + c] * (s[((r + 1) % L) * L + c] + s[r * L + (c + 1) % L])
        w = mp.e ** (-beta * E); Zs += w; E1 += E * w; E2 += E * E * w
    return E1 / Zs / N, (E2 / Zs - (E1 / Zs) ** 2) * beta ** 2 / N

def cv_e(T, L):
    b = 1 / mp.mpf(T)
    e = -mp.diff(lambda x: lnZ(x, L, L), b) / (L * L)
    cv = mp.diff(lambda x: lnZ(x, L, L), b, 2) * b ** 2 / (L * L)
    return float(e), float(cv)

if __name__ == '__main__':
    out = {'check_4x4_T2.5': {'kaufman': cv_e(2.5, 4), 'brute': tuple(float(v) for v in brute(mp.mpf(1) / mp.mpf('2.5'), 4))}}
    print(out)
    L = 64
    out['L64'] = {str(T): cv_e(T, L) for T in (1.5, 1.8, 2.0, 2.15, 2.22, 2.27, 2.32, 2.40, 2.55, 2.75, 3.0, 3.3)}
    best = (0, 0)
    out['L64_fine'] = {}
    for i in range(0, 21):
        T = 2.20 + 0.01 * i; e, cv = cv_e(T, L); out['L64_fine'][f'{T:.2f}'] = [e, cv]
        if cv > best[0]: best = (cv, T)
    out['L64_cv_peak'] = best
    for LL in (16, 32):
        bb = (0, 0)
        for i in range(0, 21):
            T = 2.20 + 0.01 * i; e, cv = cv_e(T, LL)
            if cv > bb[0]: bb = (cv, T)
        out[f'L{LL}_cv_peak'] = bb
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'L64_fine'}, indent=1))

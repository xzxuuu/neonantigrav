"""Re-check #49's claims on this Mac (ERRATA E808-).
   python3 -I errata/d49_rerun.py clf SEED OUT.json [EXPORT.txt] [float]   # script's 1.58b Ising net trained at SEED (seed 49 reproduces the saved sweep) + baselines on fresh draws
   python3 -I errata/d49_rerun.py phys OUT.json                            # Feigenbaum / Rule 90 / ECA entropies / NS / Chladni / Turing re-done with controls
"""
import sys, json, math, io, contextlib
from pathlib import Path
import numpy as np
mode = sys.argv[1]
SRC = Path('research/ising_turbulence_chaos_discovery.py').read_text()


def load(seed, floatmode=False, patch=None):
    d = seed - 49
    s = SRC.replace('torch.manual_seed(49)', f'torch.manual_seed({seed})').replace('np.random.seed(49)', f'np.random.seed({seed})')
    s = s.replace('torch.set_num_threads(4)', 'torch.set_num_threads(2)')
    for a in (4926, 4999, 4988):
        s = s.replace(f'np.random.default_rng({a})', f'np.random.default_rng({a + d})')
    if floatmode:
        assert s.count('quant = (ep >= 7)') == 1
        s = s.replace('quant = (ep >= 7)', 'quant = False')
    if patch:
        for a, b in patch:
            assert s.count(a) == 1
            s = s.replace(a, b)
    ns = {'__name__': 'm'}
    exec(compile(s, 'd49_script', 'exec'), ns)
    return ns


def corrupt(S, pf, dp, rng):
    """same operations and order as the script (flip, then occlude); returns the observed spins"""
    B, L, _ = S.shape
    So = S.astype(np.float32).copy()
    if pf > 0:
        So = np.where(rng.random((B, L, L)) < pf, -So, So)
    if dp > 0:
        So = np.where(rng.random((B, L, L)) < dp, 0.0, So)
    return So


def m_e(So):
    m = np.abs(np.mean(So, axis=(1, 2)))
    e = -0.5 * np.mean(So * (np.roll(So, 1, axis=1) + np.roll(So, 1, axis=2)), axis=(1, 2))
    return m, e


def feats5(So):
    m, e = m_e(So)
    c2 = np.mean(So * (np.roll(So, 2, axis=1) + np.roll(So, 2, axis=2)), axis=(1, 2)) * 0.5
    cd = np.mean(So * (np.roll(np.roll(So, 1, axis=1), 1, axis=2) + np.roll(np.roll(So, 1, axis=1), -1, axis=2)), axis=(1, 2)) * 0.5
    c4 = np.mean(So * (np.roll(So, 4, axis=1) + np.roll(So, 4, axis=2)), axis=(1, 2)) * 0.5
    return np.stack([m, e, c2, cd, c4], axis=1)


def centroid_fit(F, y):
    return np.stack([F[y == c].mean(axis=0) for c in range(3)])


def centroid_pred(F, cents):
    return np.argmin(((F[:, None, :] - cents[None]) ** 2).sum(axis=2), axis=1)


def qda_fit(F, y):
    P = []
    for c in range(3):
        X = F[y == c]
        mu = X.mean(axis=0)
        C = np.cov(X.T) + 1e-9 * np.eye(F.shape[1])
        P.append((mu, np.linalg.inv(C), np.linalg.slogdet(C)[1]))
    return P


def qda_pred(F, P):
    sc = []
    for mu, Ci, ld in P:
        D = F - mu
        sc.append(-0.5 * np.einsum('ij,jk,ik->i', D, Ci, D) - 0.5 * ld)
    return np.argmax(np.stack(sc, axis=1), axis=1)


def onsager_e(T):
    """exact infinite-lattice energy per site, J=1: e(T)=-coth(2b)[1+(2/pi)(2tanh^2(2b)-1)K(k)], k=2sinh(2b)/cosh^2(2b)"""
    from scipy.special import ellipk
    b = 1.0 / T
    k = 2 * np.sinh(2 * b) / np.cosh(2 * b) ** 2
    return -(1 / np.tanh(2 * b)) * (1 + (2 / np.pi) * (2 * np.tanh(2 * b) ** 2 - 1) * ellipk(k * k))


if mode == 'clf':
    seed = int(sys.argv[2]); out_path = sys.argv[3]
    export = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != 'float' else None
    floatmode = 'float' in sys.argv[4:]
    ns = load(seed, floatmode)
    with contextlib.redirect_stdout(io.StringIO()):
        model, sweep, sp, ex, ep = ns['train_and_eval_ising_tl1']()
    gen_bank = ns['generate_ising_16x16_bank']
    ext = ns['corrupt_and_extract_structure_factor']
    import torch
    def net_pred(xi):
        if floatmode:
            with torch.no_grad():
                return model(torch.from_numpy(xi.astype(np.float32) / 16.0), quant=False).argmax(1).numpy()
        return model.predict_int_exact(xi)
    rF = np.random.default_rng(80000 + seed); rE = np.random.default_rng(70000 + seed); rN = np.random.default_rng(60000 + seed)
    S_fit, y_fit = gen_bank(2400, rF)
    S_ev, y_ev = gen_bank(3000, rE)
    # clean-fit (|m|,E) centroids exactly as the script does
    So0 = corrupt(S_fit, 0.0, 0.0, rN)
    m0, e0 = m_e(So0)
    cents_clean = np.stack([[m0[y_fit == c].mean(), e0[y_fit == c].mean()] for c in range(3)])
    # Onsager thresholds in T between the class windows (gaps 1.95-2.18 and 2.38-2.75): midpoints
    T01, T12 = 0.5 * (1.95 + 2.18), 0.5 * (2.38 + 2.75)
    e01, e12 = onsager_e(T01), onsager_e(T12)
    res = dict(seed=seed, floatmode=floatmode, script_sweep=sweep, sparsity=sp, onsager_e=dict(T01=T01, T12=T12, e01=float(e01), e12=float(e12)), levels=[])
    levels = [(0.0, 0.0), (0.05, 0.25), (0.10, 0.25), (0.15, 0.25), (0.20, 0.25), (0.25, 0.25), (0.30, 0.25), (0.35, 0.25),
              (0.05, 0.0), (0.10, 0.0), (0.20, 0.0), (0.0, 0.25), (0.0, 0.50), (0.10, 0.50)]
    for pf, dp in levels:
        # evaluation frames: fresh corruption of the fresh clean bank, the net sees the script's feature function
        So = corrupt(S_ev, pf, dp, rN)
        # features for the net: the script's own formula (|FFT2|^2/L^2, log1p, x11.3, clip) on the observed spins
        B, L, _ = So.shape
        Fk = np.abs(np.fft.fft2(So, axes=(1, 2))) ** 2 / (L * L)
        xi = np.clip(np.round(np.log1p(Fk).reshape(B, 256) * 11.3), 0, 63).astype(np.int8)
        r = dict(pf=pf, dp=dp)
        r['net'] = float(np.mean(net_pred(xi) == y_ev))
        m, e = m_e(So)
        r['naive_clean_centroids'] = float(np.mean(centroid_pred(np.stack([m, e], 1), cents_clean) == y_ev))
        # baselines refit at the test noise level on a fresh clean bank corrupted the same way
        Sf = corrupt(S_fit, pf, dp, rN)
        Ff = feats5(Sf); Fe = feats5(So)
        r['centroid_refit_me'] = float(np.mean(centroid_pred(Fe[:, :2], centroid_fit(Ff[:, :2], y_fit)) == y_ev))
        r['qda_refit_me'] = float(np.mean(qda_pred(Fe[:, :2], qda_fit(Ff[:, :2], y_fit)) == y_ev))
        r['qda_refit_5'] = float(np.mean(qda_pred(Fe, qda_fit(Ff, y_fit)) == y_ev))
        # theory only, told the noise (no fitting): rescale E by (1-dp)^2(1-2pf)^2 then Onsager thresholds
        s = (1 - dp) ** 2 * (1 - 2 * pf) ** 2
        eres = 2 * e / max(s, 1e-9)       # script e is half the per-site energy
        pred = np.where(eres < e01, 0, np.where(eres < e12, 1, 2))
        r['onsager_energy_told_noise'] = float(np.mean(pred == y_ev))
        res['levels'].append(r)
    res['class_counts_eval'] = [int((y_ev == c).sum()) for c in range(3)]
    Path(out_path).write_text(json.dumps(res))
    if export:
        # the script's export set = first 2000 of the 3000-lattice test bank at p=0.20 (classes are stacked 0,0..,1,1..,2,2..)
        with open(export, 'w') as f:
            def wl(Lr):
                f.write(f"{Lr['in_dim']} {Lr['out_dim']} {Lr['mul_q16']} {Lr['clip_max']} {Lr['alpha_f']:.9f}\n")
                for i in range(Lr['out_dim']): f.write(' '.join(str(int(v)) for v in Lr['w_int'][i]) + '\n')
                f.write(' '.join(str(int(v)) for v in Lr['bias_q16']) + '\n')
            for Lr in (model.l1, model.l2, model.hd): wl(Lr.export_int())
            f.write(f"{len(ex)}\n")
            for i in range(len(ex)): f.write(' '.join(str(int(v)) for v in ex[i]) + f" {int(ep[i])}\n")
        res2 = dict(export_pred_counts=[int((ep == c).sum()) for c in range(3)], n=len(ep))
        print(json.dumps(res2))

if mode == 'phys':
    out = {}
    # ---- Feigenbaum: convergence of the saved estimator and the error the card quotes
    import math
    def superstable_r(n, r):
        period = 1 << n
        for _ in range(60):
            x = 0.5; dx = 0.0
            for _ in range(period):
                dx = x * (1 - x) + r * (1 - 2 * x) * dx; x = r * x * (1 - x)
            step = (x - 0.5) / dx; r -= step
            if abs(step) < 1e-15: break
        return r
    R = [2.0, 3.23606797749979]; g = 3.49856
    for n in range(2, 9):
        rn = superstable_r(n, g); R.append(rn); g = rn + (rn - R[-2]) / 4.6692016
    ds = [(R[k] - R[k - 1]) / (R[k + 1] - R[k]) for k in range(1, len(R) - 1)]
    out['feigenbaum_deltas'] = ds; out['feigenbaum_err_by_n'] = [abs(d - 4.66920160910299) for d in ds]
    out['feigenbaum_R'] = R
    # ---- Rule 90 count identity: cumulative cells in rows 1..2^k is 3^k for ANY k; and the same for window sizes
    W = 1025; cur = np.zeros(W, dtype=np.uint8); cur[W // 2] = 1; tot = 0; cnt = {}
    for t in range(1, 513):
        tot += int(cur.sum())
        if t & (t - 1) == 0: cnt[t] = tot
        cur = np.roll(cur, 1) ^ np.roll(cur, -1)
    out['rule90_cumulative_at_powers_of_2'] = cnt
    out['rule90_equals_3_pow_k'] = {str(k): (cnt[2 ** k] == 3 ** k) for k in range(0, 10)}
    # ---- ECA block-4 entropy of all 256 rules (script's measure: W=256, 256 transient rows, 256 measured rows, 4-cell blocks, random init)
    def eca_h(rule, seed=3434343434, W=256, steps=512, reps=1):
        rng = np.random.default_rng(seed)
        hs = []
        for _ in range(reps):
            cur = rng.integers(0, 2, W).astype(np.uint8); cnt = np.zeros(16)
            for t in range(steps):
                if t >= 256:
                    b = (cur << 3) | (np.roll(cur, -1) << 2) | (np.roll(cur, -2) << 1) | np.roll(cur, -3)
                    cnt += np.bincount(b, minlength=16)
                pat = (np.roll(cur, 1) << 2) | (cur << 1) | np.roll(cur, -1)
                cur = ((rule >> pat) & 1).astype(np.uint8)
            p = cnt[cnt > 0] / cnt.sum(); hs.append(float(-(p * np.log2(p)).sum() / 4))
        return float(np.mean(hs)), float(np.std(hs))
    allh = {r: eca_h(r, reps=20) for r in range(256)}
    out['eca_all_rules_h_mean20'] = {str(r): v[0] for r, v in allh.items()}
    out['eca_h_named'] = {str(r): allh[r] for r in (4, 30, 90, 110, 54, 22, 45, 150, 18, 126, 60)}
    srt = sorted(allh, key=lambda r: allh[r][0])
    out['eca_rank_of_110_from_top'] = 1 + sum(1 for r in allh if allh[r][0] > allh[110][0])
    out['eca_n_rules_above_0_95'] = sum(1 for r in allh if allh[r][0] > 0.95)
    out['eca_n_rules_in_0.93_0.97'] = sum(1 for r in allh if 0.93 < allh[r][0] < 0.97)
    # ---- 2D Navier-Stokes controls: Taylor-Green with and without the advection term, and the ring with advection switched off
    N = 64; Lx = 2 * math.pi; dx = Lx / N; xs = np.linspace(0, Lx, N, endpoint=False); X, Y = np.meshgrid(xs, xs, indexing='ij')
    k1d = np.fft.fftfreq(N, d=dx) * 2 * math.pi; KX, KY = np.meshgrid(k1d, k1d, indexing='ij'); K2 = KX * KX + KY * KY
    inv = np.where(K2 > 0, 1.0 / np.where(K2 > 0, K2, 1.0), 0.0); dealias = (np.abs(KX) < N / 3) & (np.abs(KY) < N / 3)
    def rhs(wh, nu, adv_on=True):
        ps = wh * inv; u = np.fft.ifft2(1j * KY * ps).real; v = np.fft.ifft2(-1j * KX * ps).real
        wx = np.fft.ifft2(1j * KX * wh).real; wy = np.fft.ifft2(1j * KY * wh).real
        a = np.fft.fft2(u * wx + v * wy) * dealias if adv_on else 0.0
        return -a - nu * K2 * wh
    def rk4(wh, nu, dt, n, adv_on=True):
        for _ in range(n):
            k1 = rhs(wh, nu, adv_on); k2 = rhs(wh + .5 * dt * k1, nu, adv_on); k3 = rhs(wh + .5 * dt * k2, nu, adv_on); k4 = rhs(wh + dt * k3, nu, adv_on)
            wh = wh + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return wh
    tg = {}
    for lab, adv_on, dt, n in (('script', True, 0.005, 100), ('advection_off', False, 0.005, 100), ('dt_x4', True, 0.02, 25), ('advection_only_nu0', True, 0.005, 100)):
        nu = 0.0 if lab == 'advection_only_nu0' else 0.02
        wh = rk4(np.fft.fft2(2 * np.sin(X) * np.sin(Y)), nu, dt, n, adv_on)
        ex = 2 * np.sin(X) * np.sin(Y) * math.exp(-2 * nu * 0.5)
        tg[lab] = float(np.max(np.abs(np.fft.ifft2(wh).real - ex)))
    out['taylor_green_linf'] = tg
    # a non-trivial vorticity field (two modes) for which advection does not vanish: linear-vs-nonlinear difference after the same time
    w2 = np.sin(X) * np.sin(Y) + 0.5 * np.cos(2 * X + Y)
    a = rk4(np.fft.fft2(w2), 0.02, 0.005, 100, True); b = rk4(np.fft.fft2(w2), 0.02, 0.005, 100, False)
    out['advection_matters_for_two_mode_field_linf'] = float(np.max(np.abs(np.fft.ifft2(a - b).real)))
    # inverse-cascade ring: advection on (script) vs off (pure viscous decay), several phase seeds
    Km = np.sqrt(K2); ring = (Km >= 7.5) & (Km <= 12.5)
    def kE(wh):
        E = 0.5 * np.abs(wh) ** 2 * inv; return float((Km * E).sum() / (E.sum() + 1e-15)), float(E.sum()), float(0.5 * (np.abs(wh) ** 2).sum())
    casc = []
    for sd in (4993, 1, 2, 3, 4, 5):
        rng = np.random.default_rng(sd)
        w0 = np.where(ring, np.exp(1j * rng.uniform(0, 2 * math.pi, size=(N, N))) * 140.0, 0.0); w0 = np.fft.fft2(np.fft.ifft2(w0).real)
        k0, E0, Z0 = kE(w0)
        row = dict(seed=sd, k_init=k0)
        for lab, adv_on, nu in (('nonlinear', True, 1e-3), ('linear_viscous_only', False, 1e-3), ('inviscid_nonlinear', True, 0.0)):
            wh = rk4(w0, nu, 0.008, 300, adv_on); k1, E1, Z1 = kE(wh)
            row[lab] = dict(k_end=k1, dk_pct=100 * (k1 / k0 - 1), E_ret=E1 / E0, Z_ret=Z1 / Z0)
        casc.append(row)
    out['inverse_cascade_controls'] = casc
    # ---- Chladni orthogonality for ANY (m,n) pair of the same symmetric construction and Turing numbers
    gx = np.linspace(0, 1, 65); CX, CY = np.meshgrid(gx, gx, indexing='ij'); w1 = np.ones(65); w1[0] = w1[-1] = .5; W2 = np.outer(w1, w1) / 64 ** 2
    orth = {}
    for m, n in ((3, 5), (1, 2), (2, 7), (4, 9), (3, 4)):
        up = np.cos(m * math.pi * CX) * np.cos(n * math.pi * CY) + np.cos(n * math.pi * CX) * np.cos(m * math.pi * CY)
        um = np.cos(m * math.pi * CX) * np.cos(n * math.pi * CY) - np.cos(n * math.pi * CX) * np.cos(m * math.pi * CY)
        orth[f'{m},{n}'] = float(abs((W2 * up * um).sum()))
    out['chladni_orthogonality_other_pairs'] = orth
    # u+ with itself is not 0, so the 6.9e-18 is the exchange symmetry of the grid, not a property of mode (3,5)
    # ---- Turing: Schnakenberg a=0.1,b=0.9, dispersion
    a_, b_ = 0.1, 0.9; u = a_ + b_; v = b_ / u ** 2
    fu, fv, gu, gv = -1 + 2 * u * v, u * u, -2 * u * v, -u * u
    J0 = np.array([[fu, fv], [gu, gv]]); out['turing_J0_eigs'] = [complex(z).real for z in np.linalg.eigvals(J0)], [complex(z).imag for z in np.linalg.eigvals(J0)]
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating,)) else str(o)))
    print(json.dumps({k: out[k] for k in ('feigenbaum_err_by_n', 'rule90_equals_3_pow_k', 'eca_h_named', 'eca_rank_of_110_from_top', 'eca_n_rules_above_0_95', 'taylor_green_linf', 'advection_matters_for_two_mode_field_linf', 'chladni_orthogonality_other_pairs')}, indent=1))

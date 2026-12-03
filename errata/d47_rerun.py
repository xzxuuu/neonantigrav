"""Re-check #47's claims on this Mac (ERRATA E792-).
   python3 -I errata/d47_rerun.py clf SEED OUT.json [EXPORT.txt]   # script's CM-vs-Sato-Tate net at SEED (seed 47 reproduces the saved sweep) + no-learning baselines on the same draws
   python3 -I errata/d47_rerun.py hyp OUT.json                      # hyperbolic-tree pillar: script's FP32 walk vs float64 walk, trivial trie test, Apollonian fit
   python3 -I errata/d47_rerun.py misc OUT.json                     # Connes-prolate / explicit-formula correlations vs trivial sequences, Heegner census + Sato-Tate in Python
"""
import sys, json, math
from pathlib import Path
import numpy as np
mode = sys.argv[1]
SRC = Path('research/modular_heegner_discovery.py').read_text()


def load(seed):
    d = seed - 47
    s = SRC.replace('torch.manual_seed(47)', f'torch.manual_seed({seed})').replace('np.random.seed(47)', f'np.random.seed({seed})')
    s = s.replace('torch.set_num_threads(4)', 'torch.set_num_threads(1)')
    for a in (4701, 4753, 4799):
        s = s.replace(f'np.random.default_rng({a})', f'np.random.default_rng({a + d})')
    s = s.replace("    return X_int, y, acc_zero, acc_m4\n", "    REC.append((X_noisy.copy(), mask.copy(), y.copy(), sigma, drop_p))\n    return X_int, y, acc_zero, acc_m4\n")
    ns = {'__name__': 'm', 'REC': []}
    exec(compile(s, 'd47_script', 'exec'), ns)
    return ns


def masked_nn(Xn, mask, lib, ylib):
    # 1-NN with squared distance over observed primes only (no learning; the generator's own template library)
    out = np.empty(len(Xn), dtype=np.int64)
    for i0 in range(0, len(Xn), 500):
        xb = Xn[i0:i0 + 500]; mb = mask[i0:i0 + 500]
        d = ((xb[:, None, :] - lib[None, :, :]) ** 2 * mb[:, None, :]).sum(-1)
        out[i0:i0 + 500] = ylib[np.argmin(d, axis=1)]
    return out


if mode == 'clf':
    seed = int(sys.argv[2]); ns = load(seed)
    model, sweep, sp, ex, ep = ns['train_and_eval_modular_tl1']()
    primes = ns['first_k_odd_primes'](64, start=5)
    cm, nctr, ncte = ns['build_elliptic_banks'](primes)
    lib = np.concatenate([cm, nctr]); ylib = np.concatenate([np.ones(len(cm), dtype=np.int64), np.zeros(len(nctr), dtype=np.int64)])
    recs = ns['REC'][-8:]
    for r, (Xn, mask, y, sg, dp) in zip(sweep, recs):
        obs = np.maximum(mask.sum(1), 1)
        y2 = Xn ** 2
        # noise-corrected fourth moment (unbiased for E[x^4] given the known sigma), midpoint threshold between ST 1/8 and CM 3/16
        x4 = (Xn ** 4 - 6 * sg ** 2 * y2 + 3 * sg ** 4)
        m4c = (x4 * mask).sum(1) / obs
        r['m4_corrected_acc'] = round(float(np.mean((m4c > 0.15625) == y)), 4)
        # same but threshold fitted on this batch's own labels (upper bound for any single-moment rule)
        o = np.sort(m4c); best = max(np.mean((m4c > t) == y) for t in np.quantile(m4c, np.linspace(0.02, 0.98, 97)))
        r['m4_corrected_best_thr'] = round(float(best), 4)
        # theory-only per-prime log-likelihood ratio (known sigma, i.i.d. primes; ST semicircle vs CM = 1/2 point mass at 0 + 1/2 uniform angle)
        g = np.random.default_rng(1)
        n = 400000; rr = np.sqrt(g.random(n)); xs_st = rr * np.cos(2 * np.pi * g.random(n))
        xs_cm = np.where(g.random(n) < 0.5, 0.0, np.cos(np.pi * g.random(n)))
        edges = np.linspace(0, 1 + 5 * max(sg, 0.02), 41); edges[-1] = 1e9
        hs = np.histogram(np.abs(xs_st + sg * g.standard_normal(n)), edges)[0] + 1.0; hc = np.histogram(np.abs(xs_cm + sg * g.standard_normal(n)), edges)[0] + 1.0
        llr_bin = np.log((hc / hc.sum()) / (hs / hs.sum()))
        bi = np.clip(np.searchsorted(edges, Xn, side='right') - 1, 0, 39)
        llr = (llr_bin[bi] * mask).sum(1)
        r['iid_llr_acc'] = round(float(np.mean((llr > 0) == y)), 4)
        r['nn_template_acc'] = round(float(np.mean(masked_nn(Xn, mask, lib, ylib) == y)), 4)
    # held-out CM orders (non-maximal, not in the 9 training spectra): j = 54000 (D=-12), 287496 (-16), -12288000 (-27), 16581375 (-28)
    ho = []
    for j in (54000, 287496, -12288000, 16581375):
        A = -3 * j * (j - 1728); B = -2 * j * (j - 1728) ** 2
        ho.append(ns['compute_curve_trace_vec'](A, B, primes))
    ho = np.stack(ho)
    rng = np.random.default_rng(9000 + seed)
    held = []
    for sg in (0.0, 0.08, 0.18, 0.24):
        dp = 0.0 if sg == 0 else 0.25
        xi, yi, _, _ = ns['make_noisy_modular_batch'](ho, ncte, 4000, sg, dp, rng)
        Xn, mask, y, _, _ = ns['REC'][-1]
        pr = model.predict_int_exact(xi); nn = masked_nn(Xn, mask, lib, ylib)
        held.append(dict(sigma=sg, net_acc=round(float(np.mean(pr == y)), 4), net_cm_recall=round(float(np.mean(pr[y == 1] == 1)), 4),
                         nn_acc=round(float(np.mean(nn == y)), 4), nn_cm_recall=round(float(np.mean(nn[y == 1] == 1)), 4)))
    json.dump(dict(seed=seed, sweep=sweep, sparsity=sp, heldout_cm=held), open(sys.argv[3], 'w'))
    if len(sys.argv) > 4:
        L = [model.l1.export_int(), model.l2.export_int(), model.hd.export_int()]
        with open(sys.argv[4], 'w') as f:
            for l in L:
                f.write(f"{l['in_dim']} {l['out_dim']} {l['mul_q16']} {l['clip_max']} {l['alpha_f']:.9f}\n")
                for i in range(l['out_dim']): f.write(' '.join(str(int(v)) for v in l['w_int'][i]) + '\n')
                f.write(' '.join(str(int(v)) for v in l['bias_q16']) + '\n')
            f.write(f"{len(ex)}\n")
            for i in range(len(ex)): f.write(' '.join(str(int(v)) for v in ex[i]) + f" {int(ep[i])}\n")
    sys.exit()

if mode == 'hyp':
    # the script's FP32 Poincare walk (same construction, same RNG draws) at float32 / float64 / 200-bit mpmath, and the trivial trie test
    out = {}
    depths = [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 60]
    def walk(D, bits, T):
        step = T(math.tanh(1.10 / 2.0))
        def add(x, y):
            x2 = np.sum(x * x); y2 = np.sum(y * y); xy = np.sum(x * y)
            return ((T(1) + T(2) * xy + y2) * x + (T(1) - x2) * y) / np.maximum(T(1) + T(2) * xy + x2 * y2, T(1e-30))
        def dist(u, v):
            d2 = np.sum((u - v) ** 2); den = (T(1) - np.sum(u * u)) * (T(1) - np.sum(v * v))
            return np.arccosh(np.maximum(T(1) + T(2) * d2 / np.maximum(den, T(1e-30)), T(1)))
        z_par = np.zeros(2, dtype=T); z_gpar = np.zeros(2, dtype=T); ang = 0.0
        for t in range(D - 1):
            ang += (0.28 if bits[t] == 0 else -0.28) * (0.85 ** t)
            z_par = add(z_par, np.array([step * math.cos(ang), step * math.sin(ang)], dtype=T))
            if t == D - 3: z_gpar = z_par.copy()
        ang_l = ang + (0.28 if bits[D - 1] == 0 else -0.28) * (0.85 ** (D - 1)); ang_s = ang + (0.28 if bits[D - 1] == 1 else -0.28) * (0.85 ** (D - 1))
        z_leaf = add(z_par, np.array([step * math.cos(ang_l), step * math.sin(ang_l)], dtype=T)); z_sib = add(z_par, np.array([step * math.cos(ang_s), step * math.sin(ang_s)], dtype=T))
        ang_c1 = ang - (0.28 if bits[D - 2] == 0 else -0.28) * (0.85 ** (D - 2)) + (0.28 if bits[D - 2] == 1 else -0.28) * (0.85 ** (D - 2))
        z_cpar = add(z_gpar, np.array([step * math.cos(ang_c1), step * math.sin(ang_c1)], dtype=T)); z_cous = add(z_cpar, np.array([step * math.cos(ang_c1 + 0.05), step * math.sin(ang_c1 + 0.05)], dtype=T))
        ds, dc = float(dist(z_leaf, z_sib)), float(dist(z_leaf, z_cous)); nl = float(np.sqrt(np.sum(z_leaf * z_leaf)))
        return (not math.isfinite(ds)) or (not math.isfinite(dc)) or nl >= 1.0 - 1e-7, ds + 1e-6 < dc
    rows = []
    for D in depths:
        row = dict(depth=D)
        for name, T in (('fp32', np.float32), ('fp64', np.float64)):
            rng = np.random.default_rng(4701); ok = 0; n = 300
            for _ in range(n):
                bits = rng.integers(0, 2, size=D)
                sat, good = walk(D, bits, T)
                ok += (not sat) and good
            row[name] = round(ok / n, 4)
        rows.append(row); print(row, flush=True)
    out['walk'] = rows
    # the 'exact' test: tree distance of a word to itself with one bit flipped is 2 for sibling, 4 for cousin at EVERY depth, by construction (it is handed the bits); also 1000-trial random-depth check with python ints
    rng = np.random.default_rng(1); okall = True
    for D in range(2, 61):
        for _ in range(200):
            w = int(rng.integers(0, 2 ** 60)) & ((1 << D) - 1)
            def dd(a, b): x = a ^ b; return 2 * (D - ((x & -x).bit_length() - 1 if x else D))
            okall &= dd(w, w ^ (1 << (D - 1))) < dd(w, w ^ (1 << (D - 2)))
    out['trie_all_depths_2_60_ok'] = bool(okall)
    # Stern-Brocot matrices at D=60: entries bounded by Fibonacci, det 1
    Fm = [1, 1]
    for _ in range(80): Fm.append(Fm[-1] + Fm[-2])
    mx = 0
    for _ in range(2000):
        M = np.array([[1, 0], [0, 1]], dtype=object)
        for b in rng.integers(0, 2, size=60): M = M.dot(np.array([[1, 1], [0, 1]], dtype=object) if b else np.array([[1, 0], [1, 1]], dtype=object))
        assert M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0] == 1; mx = max(mx, int(M.max()))
    out['sb_max_entry_D60'] = mx; out['sb_fits_int64'] = mx < 2 ** 63; out['F62'] = Fm[61]
    # Apollonian circle count / dimension fit at k<=600 (script) and k<=20000
    def gasket(max_k):
        init = [(-1, 0, 0), (2, -1, 0), (2, 1, 0), (3, 0, 2)]; seen = set(init); q_ = [init]
        while q_:
            q = q_.pop()
            for idx in range(4):
                o = [q[j] for j in range(4) if j != idx]
                k = 2 * sum(a[0] for a in o) - q[idx][0]; rx = 2 * sum(a[1] for a in o) - q[idx][1]; ry = 2 * sum(a[2] for a in o) - q[idx][2]
                if k > q[idx][0] and k <= max_k:
                    c = (k, rx, ry)
                    if c not in seen: seen.add(c); q_.append(o + [c])
        return seen
    for mk, grid in ((600, [40, 80, 120, 180, 260, 380, 550]), (20000, [100, 300, 1000, 3000, 6000, 12000, 20000])):
        sn = gasket(mk); ks = np.array([c[0] for c in sn if c[0] > 0], float)
        N = np.array([np.sum(ks <= K) for K in grid], float); out[f'apollonian_k{mk}'] = dict(n=len(sn), slope=float(np.polyfit(np.log(grid), np.log(N), 1)[0]))
    # exact slope check of the same fit window on the larger set
    json.dump(out, open(sys.argv[2], 'w'), indent=1); print(out['trie_all_depths_2_60_ok'], out['sb_max_entry_D60'], out['apollonian_k600'], out['apollonian_k20000'])
    sys.exit()

if mode == 'misc':
    s = SRC.replace("    return dict(\n        n_zeros=30,", "    GAM.append((gammas, uv, xs, psi_true, psi_30, eigs))\n    return dict(\n        n_zeros=30,")
    ns = {'__name__': 'm', 'GAM': []}; exec(compile(s, 'd47_script', 'exec'), ns)
    res = ns['verify_riemann_and_connes_prolate'](); gam, uv, xs, pt, p30, eigs = ns['GAM'][0]
    out = dict(saved=res)
    k = np.arange(30.0)
    out['r_uv_gamma'] = float(np.corrcoef(uv, gam)[0, 1]); out['r_uv_index'] = float(np.corrcoef(uv, k)[0, 1]); out['r_gamma_index'] = float(np.corrcoef(gam, k)[0, 1])
    out['r_uv_sqrt_index'] = float(np.corrcoef(uv, np.sqrt(k + 1))[0, 1]); out['r_uv_randsorted'] = [float(np.corrcoef(uv, np.sort(np.random.default_rng(i).uniform(14, 102, 30)))[0, 1]) for i in range(5)]
    out['uv_first_last'] = [float(uv[0]), float(uv[-1])]; out['gamma_first_last'] = [float(gam[0]), float(gam[-1])]
    out['mean_abs_err_uv_vs_gamma'] = float(np.mean(np.abs(uv - gam))); out['max_abs_err_uv_vs_gamma'] = float(np.max(np.abs(uv - gam)))
    # rank-order-free: do the gaps match? correlation of consecutive spacings
    out['r_spacings'] = float(np.corrcoef(np.diff(uv), np.diff(gam))[0, 1])
    # c scan (the script fixes c=28)
    cs = {}
    for c in (10, 20, 28, 40, 60):
        N_b = 120; H = np.zeros((N_b, N_b))
        for n in range(N_b):
            H[n, n] = n * (n + 1) + c * c * (2 * n * n + 2 * n - 1) / ((2 * n - 1) * (2 * n + 3))
            if n + 2 < N_b: H[n, n + 2] = H[n + 2, n] = c * c * (n + 1) * (n + 2) / ((2 * n + 3) * math.sqrt((2 * n + 1) * (2 * n + 5)))
        e = np.linalg.eigvalsh(H); u = np.sqrt(e[e > c * c * 0.25])[:30]
        cs[c] = dict(r=float(np.corrcoef(u, gam[:len(u)])[0, 1]) if len(u) == 30 else None, n_uv=int(len(u)), first=float(u[0]), last=float(u[-1]))
    out['c_scan'] = cs
    out['psi_r_vs_x'] = float(np.corrcoef(pt, xs)[0, 1]); out['psi_mae_vs_x'] = float(np.mean(np.abs(pt - xs))); out['psi_mae_30zeros'] = float(np.mean(np.abs(pt - p30)))
    out['psi_mae_x_minus_log2pi'] = float(np.mean(np.abs(pt - (xs - math.log(2 * math.pi)))))
    # Sato-Tate histogram of the C++ output vs exact semicircle bins
    import json as J
    cpp = J.load(open('research/modular_heegner_data.json'))['cpp_suite']
    h = np.array(cpp['st_noncm_hist'], float); edges = np.linspace(-1, 1, 11)
    F = lambda u: (u * np.sqrt(1 - u * u) + np.arcsin(u)) / math.pi + 0.5
    pr = np.diff(F(edges)); exp = pr * h.sum(); chi = float(np.sum((h - exp) ** 2 / exp))
    out['st_chi2_10bins'] = chi; out['st_exp'] = exp.round(1).tolist(); out['st_obs'] = h.tolist()
    # symmetrised (twist-invariant) version
    hs = h + h[::-1]; es = exp + exp[::-1]; out['st_chi2_sym5'] = float(np.sum((hs[:5] - es[:5]) ** 2 / es[:5]))
    # fundamental discriminants <= 100000: independent count, plus class number by Dirichlet formula for a few D
    n = 100000; fund = []
    for ab in range(3, n + 1):
        D = -ab
        if D % 4 not in (0, 1): continue
        ok = True; f = 2
        while f * f <= ab:
            if ab % (f * f) == 0 and (D // (f * f)) % 4 in (0, 1): ok = False; break
            f += 1
        if ok: fund.append(D)
    out['fund_count'] = len(fund)
    def kron(D, m):
        # Kronecker (D/m) for m>0 via prime factorisation
        res = 1
        for p in range(2, m + 1):
            if p * p > m: break
            while m % p == 0:
                if p == 2: v = 0 if D % 2 == 0 else (1 if D % 8 in (1, 7) else -1)
                else: v = pow(D % p, (p - 1) // 2, p); v = -1 if v == p - 1 else v
                res *= v; m //= p
        if m > 1:
            p = m
            if p == 2: v = 0 if D % 2 == 0 else (1 if D % 8 in (1, 7) else -1)
            else: v = pow(D % p, (p - 1) // 2, p); v = -1 if v == p - 1 else v
            res *= v
        return res
    def h_dirichlet(D):
        a = -D; ks = np.arange(1, a + 1); chi = np.array([kron(D, int(x)) for x in ks]); return int(round(-np.sum(ks * chi) / a))
    out['h_95471'] = h_dirichlet(-95471); out['h_163'] = h_dirichlet(-163)
    h1 = [D for D in fund if D > -200 and h_dirichlet(D) == 1]; out['h1_below_200'] = h1
    json.dump(out, open(sys.argv[2], 'w'), indent=1)
    print({k: v for k, v in out.items() if k not in ('saved', 'st_exp')})
    sys.exit()

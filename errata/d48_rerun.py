"""Re-check #48's claims on this Mac (ERRATA E800-).
   python3 -I errata/d48_rerun.py oam SEED OUT.json [EXPORT.txt]   # script's 1.58b OAM net trained at SEED (seed 48 reproduces the saved sweep) + no-network baselines on fresh draws
   python3 -I errata/d48_rerun.py phys OUT.json                    # Arago / Casimir / Schwinger / Unruh recomputed, typed-vs-computed
"""
import sys, json, math
from pathlib import Path
import numpy as np
mode = sys.argv[1]
SRC = Path('research/symplectic_maxwell_arago_discovery.py').read_text()


def load(seed):
    d = seed - 48
    s = SRC.replace('torch.manual_seed(48)', f'torch.manual_seed({seed})').replace('np.random.seed(48)', f'np.random.seed({seed})')
    s = s.replace('torch.set_num_threads(4)', 'torch.set_num_threads(2)')
    for a in (4822, 4899):
        s = s.replace(f'np.random.default_rng({a})', f'np.random.default_rng({a + d})')
    s = s.replace("    return X_int, y, naive_acc\n", "    return X_int, y, naive_acc\n")
    ns = {'__name__': 'm'}
    exec(compile(s, 'd48_script', 'exec'), ns)
    return ns


def baselines(U, y):
    valid = np.abs(U) > 1e-6
    ph = np.where(valid, np.angle(U), 0.0)
    nv = np.maximum(valid.sum(axis=(1, 2)), 1)
    mean_link = np.clip(np.round(ph.sum(axis=(1, 2)) / nv * 32 / (2 * np.pi)), -2, 2).astype(int) + 2
    ang = np.angle(U.sum(axis=(1, 2)))
    sum_link = np.clip(np.round(ang * 32 / (2 * np.pi)), -2, 2).astype(int) + 2
    naive = np.clip(np.round(np.mean(ph.sum(axis=2), axis=1) / (2 * np.pi)), -2, 2).astype(int) + 2
    f = lambda p: float(np.mean(p == y))
    return dict(naive_winding=f(naive), mean_valid_link=f(mean_link), angle_of_summed_links=f(sum_link))


if mode == 'oam':
    seed = int(sys.argv[2]); ns = load(seed)
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        model, sweep, sp, ex, ep = ns['train_and_eval_oam_tl1']()
    gen = ns['make_turbulent_oam_batch']
    # the script's own saved sweep re-done (4,000 frames/pt) is in `sweep`; now bigger fresh draws with the extra baselines
    g = np.random.default_rng(90000 + seed)
    out = dict(seed=seed, script_sweep=sweep, sparsity=sp, levels=[], drops=[])
    def run(st, dp, n=10000):
        xi, yi, nv = gen(n, st, dp, g)
        # regenerate U from the same draw is not exposed; rebuild by re-running with same rng state is impractical, so draw U-bearing batch via the patched generator below
        return xi, yi, nv
    # patch: generator variant that also returns U_th (same code, exec with a one-line change)
    s2 = SRC.replace("    return X_int, y, naive_acc\n", "    return X_int, y, naive_acc, U_th\n")
    ns2 = {'__name__': 'm'}; exec(compile(s2.replace('torch.manual_seed(48)', f'torch.manual_seed({seed})'), 'd48_script2', 'exec'), ns2)
    gen2 = ns2['make_turbulent_oam_batch']
    def point(st, dp, n=10000):
        xi, yi, nv, U = gen2(n, st, dp, g)
        r = baselines(U, yi); r['net'] = float(np.mean(model.predict_int_exact(xi) == yi)); r['naive_script'] = nv
        r['sigma'] = st; r['drop'] = dp
        return r
    for st in [0.0, 0.05, 0.15, 0.25, 0.35, 0.5, 0.65, 0.85, 1.05, 1.3]:
        out['levels'].append(point(st, 0.0 if st == 0 else 0.25))
    for dp in [0.0, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40]:
        out['drops'].append(point(0.15, dp))
    Path(sys.argv[3]).write_text(json.dumps(out))
    if len(sys.argv) > 4:
        # export the script's sigma=0.50 frames for the C++ bench (same format the script writes)
        ns['export_x'] = ex
        with open(sys.argv[4], 'w') as f:
            def wl(L):
                f.write(f"{L['in_dim']} {L['out_dim']} {L['mul_q16']} {L['clip_max']} {L['alpha_f']:.9f}\n")
                for i in range(L['out_dim']): f.write(' '.join(str(int(v)) for v in L['w_int'][i]) + '\n')
                f.write(' '.join(str(int(v)) for v in L['bias_q16']) + '\n')
            for L in (model.l1, model.l2, model.hd): wl(L.export_int())
            f.write(f"{len(ex)}\n")
            for i in range(len(ex)): f.write(' '.join(str(int(v)) for v in ex[i]) + f" {int(ep[i])}\n")

if mode == 'phys':
    from scipy.special import j0
    from scipy.integrate import quad
    out = {}
    def arago(NF, n=256, rmax=1.35, rs=None):
        alpha = math.pi * NF
        u, w = np.polynomial.legendre.leggauss(n); rho = 0.5 * (u + 1); wr = 0.5 * w * rho; ph = np.exp(1j * alpha * rho ** 2)
        rs = np.linspace(0, rmax, 136) if rs is None else rs
        I = np.array([abs(1 + 2j * alpha * np.exp(1j * alpha * r * r) * np.sum(wr * ph * j0(2 * alpha * r * rho))) ** 2 for r in rs])
        return rs, I
    rs, I = arago(8.0)
    m = (rs >= .15) & (rs <= .85)
    out['script_reproduced'] = dict(I0=float(I[0]), shadow_mean=float(I[m].mean()), contrast=float(I[0] / I[m].mean()))
    # I(0)=1 for ANY Fresnel number (Babinet identity: U(0)=exp(i alpha)); non-integer, tiny, large N_F
    out['I0_vs_NF'] = {str(nf): float(arago(nf, 512, 0.0, np.array([0.0]))[1][0]) for nf in (0.1, 0.5, 1.0, 2.5, 8.0, 30.0)}
    # independent check of the samples: adaptive quad (real+imag) at a few radii, and convergence of 256-pt Gauss vs 1024
    chk = []
    for r in (0.0, 0.05, 0.3, 0.6, 0.9):
        a = math.pi * 8.0
        f_re = quad(lambda t: math.cos(a * t * t) * j0(2 * a * r * t) * t, 0, 1, limit=400, epsabs=1e-13)[0]
        f_im = quad(lambda t: math.sin(a * t * t) * j0(2 * a * r * t) * t, 0, 1, limit=400, epsabs=1e-13)[0]
        U = 1 + 2j * a * np.exp(1j * a * r * r) * (f_re + 1j * f_im)
        chk.append((r, float(abs(U) ** 2), float(arago(8.0, 1024, 0.0, np.array([r]))[1][0]), float(arago(8.0, 256, 0.0, np.array([r]))[1][0])))
    out['quad_check_r_adaptive_gl1024_gl256'] = chk
    # contrast depends on the Fresnel number and on the averaging window
    cont = {}
    for nf in (2.0, 4.0, 8.0, 16.0, 32.0):
        r2, I2 = arago(nf, 512, 1.0)
        for lo, hi in ((0.15, 0.85), (0.0 + 1e-9, 0.5), (0.3, 0.7)):
            mm = (r2 >= lo) & (r2 <= hi); cont[f'NF{nf}_win{lo:.2f}-{hi:.2f}'] = float(I2[0] / I2[mm].mean())
    out['contrast_vs_NF_window'] = cont
    # Casimir zeta(-3): Abel cutoff, error is O(eps^2) i.e. the quoted 2.38e-13 is the chosen eps=1e-6
    from decimal import Decimal, getcontext
    getcontext().prec = 80
    cas = {}
    for e in ('1e-2', '1e-3', '1e-4', '1e-6', '1e-8'):
        ed = Decimal(e); ex = (-ed).exp(); S = ex * (1 + 4 * ex + ex * ex) / ((1 - ex) ** 4); v = S - Decimal(6) / ed ** 4
        cas[e] = float(abs(v - Decimal(1) / 120) / (Decimal(1) / 120))
    out['casimir_rel_err_vs_eps'] = cas
    # Unruh-Hawking: both formulas reduce to the same expression
    hbar = 1.054571817e-34; c = 2.99792458e8; kB = 1.380649e-23; G = 6.67430e-11; M = 1.98847e30
    kap = c ** 4 / (4 * G * M); TU = hbar * kap / (2 * math.pi * c * kB); TH = hbar * c ** 3 / (8 * math.pi * G * M * kB)
    out['unruh_hawking'] = dict(TU=TU, TH=TH, rel=abs(TU - TH) / TH, same_float_expression_difference=abs(TU - TH))
    out['schwinger_Ec'] = 9.1093837015e-31 ** 2 * c ** 3 / (1.602176634e-19 * hbar)
    out['casimir_100nm_Pa'] = -(math.pi ** 2) * hbar * c / (240 * (100e-9) ** 4)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

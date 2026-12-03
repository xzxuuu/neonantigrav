"""Re-check #46's claims on this Mac (ERRATA E784-).
   python3 -I errata/d46_rerun.py chern SEED OUT.json [EXPORT.txt]  # script's Chern-TL1 training/eval at SEED + wrapped-flux baselines (seed 46 reproduces the saved sweep)
   python3 -I errata/d46_rerun.py clean OUT.json                     # script's SSH sweep, SLE rows, Ginibre at several seeds
"""
import sys, json, math
from pathlib import Path
import numpy as np
mode = sys.argv[1]
SRC = Path('research/topo_chern_arctic_discovery.py').read_text()


def load(seed):
    d = seed - 46
    s = SRC.replace('torch.manual_seed(46)', f'torch.manual_seed({seed})').replace('np.random.seed(46)', f'np.random.seed({seed})')
    s = s.replace('torch.set_num_threads(4)', 'torch.set_num_threads(1)')
    for a in (4600, 4699, 4619, 4637):
        s = s.replace(f'np.random.default_rng({a})', f'np.random.default_rng({a + d})')
    # no-network baselines on the same draws (no RNG use): flux wrapped into (-pi, pi], then the same rounded sum; and with the 20% dropout divided out
    s = s.replace("    naive_acc = float(np.mean(naive_c == y))\n",
                  "    naive_acc = float(np.mean(naive_c == y))\n"
                  "    _w = np.angle(np.exp(1j * F_meas))\n"
                  "    _wc = np.clip(np.round(np.sum(_w, axis=1) / (2.0 * math.pi)), -1, 1).astype(np.int64) + 1\n"
                  "    _wd = np.clip(np.round(np.sum(_w, axis=1) / (2.0 * math.pi * (0.8 if sigma_flux > 0 else 1.0))), -1, 1).astype(np.int64) + 1\n"
                  "    BASE.append((float(np.mean(_wc == y)), float(np.mean(_wd == y))))\n"
                  "    SUMS.append((np.sum(_w, axis=1) / (2.0 * math.pi * (0.8 if sigma_flux > 0 else 1.0)), y))\n"
                  "    WRAP.append((_w, y))\n")
    ns = {'__name__': 'm', 'BASE': [], 'SUMS': [], 'WRAP': []}
    exec(compile(s, 'd46_script', 'exec'), ns)
    return ns


if mode == 'chern':
    seed = int(sys.argv[2]); ns = load(seed)
    model, sweep, sp, ex, ep = ns['train_and_eval_chern_tl1']()
    base = ns['BASE'][-8:]
    for r, (w, wd) in zip(sweep, base): r['wrapped_acc'] = round(w, 4); r['wrapped_div_acc'] = round(wd, 4)
    json.dump(dict(seed=seed, sweep=sweep, sparsity=sp), open(sys.argv[3], 'w'))
    if len(sys.argv) > 4:
        L = [model.l1.export_int(), model.l2.export_int(), model.hd.export_int()]
        rng = np.random.default_rng(777)
        xs, ys, _ = ns['make_disordered_chern_batch'](20000, 0.32, 0.045, rng)
        pr = model.predict_int_exact(xs)
        with open(sys.argv[4], 'w') as f:
            for l in L:
                f.write(f"{l['in_dim']} {l['out_dim']} {l['mul_q16']} {l['clip_max']} {l['alpha_f']:.9f}\n")
                for i in range(l['out_dim']): f.write(' '.join(str(int(v)) for v in l['w_int'][i]) + '\n')
                f.write(' '.join(str(int(v)) for v in l['bias_q16']) + '\n')
            f.write(f"{len(xs)}\n")
            for i in range(len(xs)): f.write(' '.join(str(int(v)) for v in xs[i]) + f" {int(pr[i])}\n")
    sys.exit()

if mode == 'thr':
    # wrapped sum (dropout divided out) with two thresholds tuned on the training mixture: how much of the net's lead is just a better decision rule on one statistic
    res = []
    for seed in range(46, 58):
        ns = load(seed); gen = ns['make_disordered_chern_batch']; d = seed - 46
        rng = np.random.default_rng(4600 + d); tr = []
        for sf, vp in [(0.02, 0.0), (0.08, 0.01), (0.18, 0.025), (0.32, 0.045), (0.50, 0.07)]:
            gen(14000, sf, vp, rng); tr.append(ns['SUMS'][-1])
        S = np.concatenate([a for a, b in tr]); Y = np.concatenate([b for a, b in tr])
        best = (0, 0, 0)
        grid = np.linspace(0.05, 0.95, 91)
        for t in grid:                                   # symmetric thresholds +-t on S (class 0 = C -1, 1 = C 0, 2 = C +1)
            acc = np.mean(np.where(S < -t, 0, np.where(S > t, 2, 1)) == Y)
            if acc > best[0]: best = (acc, t, t)
        ev = np.random.default_rng(4699 + d); row = []
        for sf, vp in [(0.00, 0.00), (0.04, 0.005), (0.08, 0.01), (0.14, 0.02), (0.22, 0.03), (0.32, 0.045), (0.45, 0.06), (0.60, 0.08)]:
            gen(4000, sf, vp, ev); S2, Y2 = ns['SUMS'][-1]
            row.append(round(float(np.mean(np.where(S2 < -best[1], 0, np.where(S2 > best[1], 2, 1)) == Y2)), 4))
        res.append(dict(seed=seed, thr=round(float(best[1]), 3), train_acc=round(float(best[0]), 4), eval=row))
    json.dump(res, open(sys.argv[2], 'w'))
    sys.exit()

if mode == 'nn':
    # nearest clean-library map (the 90 masses the generator draws from): no learning, uses the same library knowledge the net is trained on
    res = []
    for seed in range(46, 58):
        ns = load(seed); gen = ns['make_disordered_chern_batch']; d = seed - 46
        ms = np.concatenate([np.linspace(-1.88, -0.12, 30), np.concatenate([np.linspace(-3.4, -2.12, 15), np.linspace(2.12, 3.4, 15)]), np.linspace(0.12, 1.88, 30)])
        lib = np.stack([ns['qwz_berry_plaquettes'](float(m), nk=16)[0].reshape(-1) for m in ms]).astype(np.float64)
        ly = np.array([0] * 30 + [1] * 30 + [2] * 30)
        ev = np.random.default_rng(4699 + d); row_all, row_mask = [], []
        for sf, vp in [(0.00, 0.00), (0.04, 0.005), (0.08, 0.01), (0.14, 0.02), (0.22, 0.03), (0.32, 0.045), (0.45, 0.06), (0.60, 0.08)]:
            gen(4000, sf, vp, ev); W, Y = ns['WRAP'][-1]; W = W.astype(np.float64)
            d_all = ((W[:, None, :] - lib[None]) ** 2).sum(-1)
            mask = (W != 0).astype(np.float64)
            d_m = (mask[:, None, :] * (W[:, None, :] - lib[None]) ** 2).sum(-1)
            row_all.append(round(float(np.mean(ly[np.argmin(d_all, 1)] == Y)), 4)); row_mask.append(round(float(np.mean(ly[np.argmin(d_m, 1)] == Y)), 4))
        res.append(dict(seed=seed, nn_all=row_all, nn_masked=row_mask))
    json.dump(res, open(sys.argv[2], 'w'))
    sys.exit()

if mode == 'clean':
    out = []
    for seed in (46, 47, 48, 49, 50, 51):
        ns = load(seed)
        ns['print'] = lambda *a, **k: None
        diag, ssh = ns['verify_clean_qwz_and_ssh_disorder']()
        gs = ns['verify_ginibre_and_sle']()
        out.append(dict(seed=seed, ssh=ssh, ginibre=gs['ginibre'], sle=gs['sle_scaling']))
    json.dump(out, open(sys.argv[2], 'w'))

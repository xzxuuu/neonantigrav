"""Re-check #42's headline numbers on this Mac (ERRATA E747-).
   python3 -I errata/d42_rerun.py algebra OUT.json     # F4 = symmetry group of the 24-cell, the "theorem", anti-Quartimax starts, trace obstruction and an SL(2,3) inside B4+, D4 quantiser gain, C++ quantiser vs brute force (needs clang++)
   python3 -I errata/d42_rerun.py train OUT.json       # script recipe at 12 seeds x 3 modes (lam=0 / B4 / F4): snap and accuracy; seed 42 vs saved JSON
   python3 -I errata/d42_rerun.py sink OUT.json        # Sinkhorn sweep (saved numbers), crossover law, the 4,784x over seeds and with matched noise
   python3 -I errata/d42_rerun.py cpp OUT.json SPECDIR # C++ engine x7 (spec from seed 42), Cayley table / scalar loops, D4 vs Z4 rounding
"""
import sys, json, subprocess, itertools, math, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, 'research')
import optima_24cell_ot_discovery as D

mode, OUT = sys.argv[1], sys.argv[2]
torch.set_num_threads(1)
res = {}


def quat_orbit(gens):
    """closure of a set of 4x4 matrices (group order)."""
    key = lambda M: tuple(np.round(M * 2).astype(int).ravel())
    els = {key(np.eye(4)): np.eye(4)}
    frontier = [np.eye(4)]
    while frontier:
        new = []
        for A in frontier:
            for g in gens:
                B = g @ A
                k = key(B)
                if k not in els:
                    els[k] = B; new.append(B)
        frontier = new
    return list(els.values())


if mode == 'algebra':
    b4, had = D.enumerate_f4_group()
    f4 = np.stack(b4 + had)
    # 1. F4 = full symmetry group of the 24-cell (brute force) and is a group
    v16 = [np.eye(4)[i] * s for i in range(4) for s in (-1, 1)]
    vt = [np.array(v) * .5 for v in itertools.product((-1, 1), repeat=4)]
    V = np.stack(v16 + vt)  # 24 x 4
    Vset = {tuple(np.round(v * 2).astype(int)) for v in V}
    sym = set()
    # a symmetry is fixed by the images of 4 independent vertices; vertices e1..e4 map to 4 mutually orthogonal vertices
    ortho = [[j for j in range(24) if abs(V[i] @ V[j]) < 1e-12] for i in range(24)]
    cnt = 0
    for i0 in range(24):
        for i1 in ortho[i0]:
            for i2 in ortho[i0]:
                if i2 not in ortho[i1]: continue
                for i3 in ortho[i0]:
                    if i3 in ortho[i1] and i3 in ortho[i2]:
                        # M e_k = V[i_k]  (columns)
                        M = np.stack([V[i0], V[i1], V[i2], V[i3]], axis=1)
                        img = {tuple(np.round((M @ v) * 2).astype(int)) for v in V}
                        if img == Vset:
                            sym.add(tuple(np.round(M * 2).astype(int).ravel()))
    F = {tuple(np.round(M * 2).astype(int).ravel()) for M in f4}
    res['sym_group_order'] = len(sym)
    res['sym_equals_B4_union_Hadamard'] = (sym == F)
    S = np.stack([np.array(k).reshape(4, 4) / 2 for k in F])
    prod_ok = all(tuple(np.round(S[a] @ S[b] * 2).astype(int).ravel()) in F for a in range(0, 1152, 7) for b in range(0, 1152, 5))
    res['closed_under_product_sample'] = bool(prod_ok)
    # 2. the "theorem": s4 in [1,4]; L24 = 0 iff F4 (random O(4), plus perturbations)
    rng = np.random.default_rng(0)
    Q = np.stack([np.linalg.qr(rng.normal(size=(4, 4)))[0] for _ in range(200000)])
    s4 = (Q ** 4).sum(axis=(1, 2))
    l24 = (4 - s4) * (s4 - 1)
    res['random_O4_s4_range'] = [float(s4.min()), float(s4.max())]
    res['random_O4_min_L24'] = float(l24.min())
    res['random_O4_exact_zero'] = int((l24 < 1e-12).sum())
    # entries |.|=1/2 for every row iff s4 == 1 : equality in Cauchy-Schwarz (row sums of squares = 1)
    # 3. anti-Quartimax and L24 descent from random starts (SO(4))
    def descend(loss_fn, A0, steps=300, lr=0.06):
        A = torch.nn.Parameter(A0.clone()); opt = torch.optim.Adam([A], lr=lr)
        for _ in range(steps):
            opt.zero_grad(); M = D.skew_to_so(A); l = loss_fn((M ** 4).sum()); l.backward(); opt.step()
        return D.skew_to_so(A).detach().numpy()
    gen = torch.Generator().manual_seed(1)
    out = {'aq_lq': [], 'l24_final': [], 'l24_in_F4': 0, 'aq_in_hadamard': 0}
    f4set = F
    for k in range(300):
        A0 = 0.4 * torch.randn(4, 4, generator=gen)
        M = descend(lambda s: s, A0)  # minimise s4 = maximise L_Q (anti-Quartimax)
        s = float((M ** 4).sum()); out['aq_lq'].append(4 - s)
        out['aq_in_hadamard'] += int(abs(s - 1) < 1e-5)
        M2 = descend(lambda s: (4 - s) * (s - 1), A0)
        s2 = float((M2 ** 4).sum()); out['l24_final'].append((4 - s2) * (s2 - 1))
        out['l24_in_F4'] += int((4 - s2) * (s2 - 1) < 1e-6)
    out['aq_lq_min'] = min(out['aq_lq']); out['l24_final_max'] = max(out['l24_final']); del out['aq_lq']; del out['l24_final']
    res['starts_300'] = out
    # 4. trace obstruction; and an SL(2,3) subgroup of B4+ (abstract group embeds; only this 4D representation cannot)
    bp = [M for M in b4 if np.linalg.det(M) > 0]
    res['b4plus_order'] = len(bp)
    tr3 = sorted({int(round(np.trace(M))) for M in bp if np.allclose(np.linalg.matrix_power(M, 3), np.eye(4)) and not np.allclose(M, np.eye(4))})
    res['b4plus_order3_traces'] = tr3
    res['b4_order3_traces_all_B4'] = sorted({int(round(np.trace(M))) for M in b4 if np.allclose(np.linalg.matrix_power(M, 3), np.eye(4)) and not np.allclose(M, np.eye(4))})
    L = lambda q: D.quat_left_matrix(q)
    gi, gj = L((0, 1, 0, 0)), L((0, 0, 1, 0))
    cyc = np.zeros((4, 4)); cyc[0, 0] = 1; cyc[1, 3] = 1; cyc[2, 1] = 1; cyc[3, 2] = 1  # (w,x,y,z) -> (w,z,x,y): x->y->z->x, a signed perm
    H = quat_orbit([gi, gj, cyc])
    def orders(G):
        h = {}
        for M in G:
            k = 1; P = M.copy()
            while not np.allclose(P, np.eye(4)): P = P @ M; k += 1
            h[k] = h.get(k, 0) + 1
        return dict(sorted(h.items()))
    Gl = quat_orbit([gi, gj, L((-.5, .5, .5, .5))])
    res['SL23_in_B4plus'] = {'order': len(H), 'in_B4plus': all(any(np.allclose(M, B) for B in bp) for M in H), 'element_orders': orders(H),
                             'trace_of_order3': sorted({int(round(np.trace(M))) for M in H if np.allclose(np.linalg.matrix_power(M, 3), np.eye(4)) and not np.allclose(M, np.eye(4))})}
    res['left_mult_2T'] = {'order': len(Gl), 'element_orders': orders(Gl), 'in_B4plus': sum(any(np.allclose(M, B) for B in bp) for M in Gl)}
    # 5. D4 quantiser gain: exact G values, Monte Carlo over 5 seeds x 2M
    mcs = []
    for sd in range(5):
        r = np.random.default_rng(100 + sd); y = r.uniform(0, 2, size=(2000000, 4))
        z = float(np.mean(np.sum((y - np.round(y)) ** 2, axis=1)) / 4)
        rr = np.round(y); err = np.abs(y - rr); odd = (rr.sum(1).astype(np.int64) & 1) == 1
        ro = np.flatnonzero(odd); w = np.argmax(err[odd], axis=1); sa = np.where(y[ro, w] - rr[ro, w] >= 0, 1.0, -1.0); rr[ro, w] += sa
        d = float(np.mean(np.sum((y - rr) ** 2, axis=1)) / (4 * math.sqrt(2)))
        mcs.append((z, d, 100 * (1 - d / z)))
    res['d4_mc_5x2M'] = {'gain_pct': [round(m[2], 3) for m in mcs], 'g_z4': [round(m[0], 6) for m in mcs], 'g_d4': [round(m[1], 6) for m in mcs]}
    res['d4_exact_G'] = {'z4': 1 / 12, 'd4': 13 / (120 * math.sqrt(2)), 'gain_pct': 100 * (1 - 12 * 13 / (120 * math.sqrt(2)))}
    # brute-force check that the nearest D4 point equals the quantiser (float one) on 200k points
    r = np.random.default_rng(5); y = r.uniform(-3, 3, size=(200000, 4))
    rr = np.round(y); err = np.abs(y - rr); odd = (rr.sum(1).astype(np.int64) & 1) == 1
    ro = np.flatnonzero(odd); w = np.argmax(err[odd], axis=1); sa = np.where(y[ro, w] - rr[ro, w] >= 0, 1.0, -1.0); rr[ro, w] += sa
    base = np.round(y)
    best = np.full(len(y), 1e9)
    for off in itertools.product((-1, 0, 1), repeat=4):
        c = base + np.array(off)
        ok = (c.sum(1).astype(np.int64) & 1) == 0
        dd = np.where(ok, np.sum((y - c) ** 2, axis=1), 1e9); best = np.minimum(best, dd)
    res['d4_quantiser_matches_bruteforce'] = bool(np.allclose(np.sum((y - rr) ** 2, axis=1), best))
    # 6. anti-Quartimax 16-cell -> tesseract "duality" is the definition of a +-1/2 matrix
    img = np.stack(v16) @ had[0].T
    res['hadamard_maps_16cell_to_tesseract_err'] = float(np.max(np.abs(np.abs(img) - .5)))
    json.dump(res, open(OUT, 'w'), indent=1)
    print(json.dumps(res, indent=1))

if mode == 'train':
    b4, had = D.enumerate_f4_group(); f4_all = np.stack(b4 + had)
    gt = np.stack([D.quat_left_matrix(q) for q in [(0, 1, 0, 0), (0, 0, 1, 0), (-.5, .5, .5, .5), (-.5, -.5, -.5, -.5)]])
    rows = []
    for seed in [42, 7, 19, 1, 2, 3, 4, 5, 6, 8, 9, 10]:
        r = {'seed': seed}
        for nm, md, lam, st in [('fp32', 'fp32', 0.0, 1600), ('b4', 'b4_quartimax', 0.08, 1800), ('f4', 'f4_bimodal', 0.08, 2000)]:
            o = D.train_24cell_2t(nm, gt, f4_all, md, lam=lam, steps=st, seed=seed)
            o.pop('export_q1'); r[nm] = o
        rows.append(r)
    res['rows'] = rows
    sv = json.load(open('research/optima_24cell_ot_data.json'))['module2_neural_2t_f4_synthesis']
    r42 = rows[0]
    F = ['aligned_l24', 'hom_b4', 'hom_f4', 'fp32_acc', 'b4_acc', 'f4_acc', 'fp32_max_err']
    res['seed42_matches_saved'] = {k: all(r42[k2][f] == sv[v][f] for f in F) for k, k2, v in [('fp32', 'fp32', 'fp32_lam0'), ('b4', 'b4', 'pure_b4_blocked'), ('f4', 'f4', 'dyadic_f4_bimodal')]}
    json.dump(res, open(OUT, 'w'), indent=1)
    for k in ('fp32', 'b4', 'f4'):
        print(k, 'snap lands (hom_f4==0):', sum(r[k]['hom_f4'] == 0.0 for r in rows), '/12; f4_acc@100K==100:', sum(r[k]['f4_acc']['100000'] == 100.0 for r in rows),
              '; fp32_acc@100K:', [r[k]['fp32_acc']['100000'] for r in rows], '; hom_b4:', sorted({r[k]['hom_b4'] for r in rows}))
    print(res['seed42_matches_saved'])

if mode == 'sink':
    b4, had = D.enumerate_f4_group()
    sv = json.load(open('research/optima_24cell_ot_data.json'))['module3_schrodinger_bridge_ot']
    # reproduce saved sweep + high-d rows by running the script's module 3 (same rng chain)
    verts = np.stack([np.eye(4)[i] * s for i in range(4) for s in (-1., 1.)] + [np.array(v) * .5 for v in itertools.product((-1., 1.), repeat=4)])
    m3 = D.run_module3(verts)
    res['reproduces_saved'] = (m3['schrodinger_bridge_24cell_sweep'] == sv['schrodinger_bridge_24cell_sweep'] and m3['high_d_sphere_concentration'] == sv['high_d_sphere_concentration'])
    sw = m3['schrodinger_bridge_24cell_sweep']
    # smooth crossover: ln(L_Birk) vs 1/eps for eps <= 0.1 is a line (exp(-Delta/eps)), no jump
    e = np.array([r['eps'] for r in sw[4:6]]); l = np.array([r['birkhoff_energy'] for r in sw[4:6]])
    res['lbirk_eps_0.2_0.1_0.05'] = [r['birkhoff_energy'] for r in sw[3:6]]
    res['argmax_acc_at_every_eps'] = sorted({r['monge_exact_acc'] for r in sw})
    # 4,784x = L_Birk(d=2)/L_Birk(d=32), one draw each. Repeat over seeds, with the script's noise (0.15/coord) and matched total noise (0.15*sqrt(2)... per-coord 0.15*sqrt(2/d))
    def one(d, rng, noise, eps=0.05):
        X = rng.normal(size=(24, d)); X /= np.linalg.norm(X, axis=-1, keepdims=True)
        Y = X + noise * rng.normal(size=(24, d)); Y /= np.linalg.norm(Y, axis=-1, keepdims=True)
        C = np.sum((X[:, None] - Y[None]) ** 2, axis=-1)
        P = D.sinkhorn_birkhoff(C, eps, 500)
        return float((24 - np.sum(P ** 2)) / 23)
    out = {}
    for name, nf in [('script_noise_0.15_per_coord', lambda d: 0.15), ('matched_total_noise_0.15*sqrt(2/d)', lambda d: 0.15 * math.sqrt(2.0 / d))]:
        ratios, ls = [], {d: [] for d in (2, 4, 8, 16, 32)}
        for sd in range(200):
            rng = np.random.default_rng(1000 + sd)
            v = {d: one(d, rng, nf(d)) for d in (2, 4, 8, 16, 32)}
            for d in v: ls[d].append(v[d])
            ratios.append(v[2] / max(v[32], 1e-12))
        out[name] = {'median_ratio_d2_over_d32': float(np.median(ratios)), 'p10_p90': [float(np.percentile(ratios, 10)), float(np.percentile(ratios, 90))],
                     'median_L_by_d': {d: float(np.median(ls[d])) for d in ls}}
    res['highd_200_seeds'] = out
    res['saved_ratio'] = sv['high_d_sphere_concentration'][0]['birkhoff_norm_eps005'] / sv['high_d_sphere_concentration'][-1]['birkhoff_norm_eps005']
    json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(res, indent=1))

if mode == 'cpp':
    specdir = Path(sys.argv[3]); specdir.mkdir(parents=True, exist_ok=True)
    mod2, exp = D.run_module2(*D.enumerate_f4_group())
    res['seed42_snap'] = mod2['dyadic_f4_bimodal']['f4_acc']
    spec = specdir / 'f4.spec'
    with open(spec, 'w') as f:
        f.write(f"{exp['learned_q1'].shape[0]} 10000000 202642\n")
        for key in ('learned_q1', 'truth_q1'):
            for Mx in exp[key]:
                for row in Mx: f.write(' '.join(str(int(x)) for x in row) + '\n')
        for row in exp['P_q1']: f.write(' '.join(str(int(x)) for x in row) + '\n')
    res['learned_q1_kinds'] = ['B4' if (np.abs(Mx) % 2 == 0).all() else 'Hadamard' for Mx in exp['learned_q1']]
    subprocess.run(['clang++', '-O3', '-std=c++17', '-mcpu=native', '-Iresearch', 'research/optima_24cell_ot_cpu.cpp', '-o', str(specdir / 'eng')], check=True)
    subprocess.run(['clang++', '-O3', '-std=c++17', '-mcpu=native', 'errata/d42_bench.cpp', '-o', str(specdir / 'bench')], check=True)
    eng, ben = [], []
    for i in range(7):
        o = subprocess.run([str(specdir / 'eng'), str(spec)], capture_output=True, text=True)
        d = {}
        for line in o.stdout.splitlines():
            if '=' in line and not line.startswith(' '):
                k, v = line.split('=', 1)
                try: d[k] = float(v)
                except ValueError: d[k] = v
        d['rc'] = o.returncode; eng.append(d)
        o = subprocess.run([str(specdir / 'bench'), str(spec)], capture_output=True, text=True)
        d = {}
        for line in o.stdout.splitlines():
            k, v = line.split('=', 1); d[k] = float(v)
        ben.append(d)
    res['engine'] = eng; res['bench'] = ben
    json.dump(res, open(OUT, 'w'), indent=1)
    for e_, b_ in zip(eng, ben): print({k: e_.get(k) for k in ('F4_24CELL_MOPS_S', 'F4_24CELL_FP32_MOPS_S', 'F4_24CELL_SPEEDUP', 'F4_24CELL_EXACT_MATCH', 'D4_VQ_NS_PER_VEC', 'rc')}, b_)

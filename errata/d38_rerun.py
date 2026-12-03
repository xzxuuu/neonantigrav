"""Re-check #38's headline numbers on this Mac (ERRATA E711-).
   python3 -I errata/d38_rerun.py cell OUT.json   # textbook enumeration of Barrington cells in B5; per-seed single-restart training (k=3..6), snap rate, group generated
   python3 -I errata/d38_rerun.py fp OUT.json     # FP32 blow-up: learned k=3 cell vs polar-orthogonalised vs exact golden-ratio matrices, C++ float32 to D=11; singular values
   python3 -I errata/d38_rerun.py golden OUT.json # exact golden-ratio A5 cell (SO(3)) through the C++ float32 engine
   python3 -I errata/d38_rerun.py cpp OUT.json    # C++ int8 Barrington engine x5 (adder, D=11) vs a signed-permutation-vector loop
   python3 -I errata/d38_rerun.py hybrid OUT.json # hybrid: sentence structure of the test set, keyword baseline, seeds of the trained router/crystal
"""
import sys, json, math, itertools, subprocess, time, re
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, 'research')
import barrington_circumpunct_discovery as D
mode = sys.argv[1]; OUT = sys.argv[2]
res = {}

def sp_mats(k):
    out = []
    for p in itertools.permutations(range(k)):
        for s in itertools.product((1, -1), repeat=k):
            M = np.zeros((k, k), dtype=np.int8)
            for i, j in enumerate(p): M[i, j] = s[i]
            out.append(M)
    return out

if mode == 'cell':
    k = 5; B = sp_mats(k); idx = {m.tobytes(): i for i, m in enumerate(B)}
    Bi = np.array(B, dtype=np.int64)
    # textbook: fix sigma = signed 5-cycle (order 5, trace 0); all (alpha, beta) conjugates of sigma with [alpha,beta]=sigma; each gives U,V
    sigma = np.zeros((5, 5), dtype=np.int64)
    for i in range(5): sigma[i, (i + 1) % 5] = 1
    conj = {}
    for U in Bi:
        a = U @ sigma @ U.T
        conj.setdefault(a.tobytes(), []).append(U)
    C = [np.frombuffer(b, dtype=np.int64).reshape(5, 5) for b in conj]
    n_pairs = 0; first = None
    for a in C:
        for b in C:
            if np.array_equal(a @ b @ a.T @ b.T, sigma):
                n_pairs += 1
                if first is None: first = (a, b)
    res['enum'] = {'B5': len(B), 'conjugates_of_sigma': len(C), 'pairs_alpha_beta_commutator_is_sigma': n_pairs}
    t0 = time.time()
    # time to find one by brute force
    res['enum']['sec_for_enumeration'] = round(time.time() - t0, 2)
    # saved crystal: subgroup generated
    sv = json.load(open('research/barrington_circumpunct_data.json'))['discovered_b5_barrington_crystal']
    gens = [np.array(sv[n], dtype=np.int64) for n in ('sigma', 'U', 'V')]
    G = {np.eye(5, dtype=np.int64).tobytes()}; frontier = list(G)
    while frontier:
        nf = []
        for b in frontier:
            m = np.frombuffer(b, dtype=np.int64).reshape(5, 5)
            for g in gens:
                p = (m @ g).tobytes()
                if p not in G: G.add(p); nf.append(p)
        frontier = nf
    res['saved_crystal_group_order'] = len(G)
    perm_only = all(np.abs(m).max() == 1 for m in gens)
    # is it conjugate (in B5) to a pure permutation-matrix cell? sign gauge: check whether generated group's matrices map to A5 permutation parts
    perms = {tuple(np.abs(np.frombuffer(b, dtype=np.int64).reshape(5, 5)).argmax(1)) for b in G}
    res['saved_crystal_perm_images'] = len(perms)
    # per-seed training, one restart each, mirroring train_neural_barrington_cell
    rows = []
    for k in (3, 4, 5, 6):
        for lam in (0.0, 0.12):
            for seed in range(12):
                # single restart copy of the script loop with an explicit seed
                import torch.nn as nn, torch.nn.functional as F
                steps = 1500 if lam == 0 else 2000
                torch.manual_seed(5000 + 100 * k + seed)
                I_k = torch.eye(k)
                A_s = nn.Parameter(0.8 * torch.randn(k, k)); A_u = nn.Parameter(0.8 * torch.randn(k, k)); A_v = nn.Parameter(0.8 * torch.randn(k, k))
                opt = torch.optim.Adam([A_s, A_u, A_v], lr=0.06)
                for step in range(steps):
                    opt.zero_grad()
                    sig = D.skew_to_so(A_s); U = D.skew_to_so(A_u); V = D.skew_to_so(A_v)
                    al = U @ sig @ U.T; be = V @ sig @ V.T
                    c1 = al @ be @ al.T @ be.T; a2 = U @ c1 @ U.T; c2 = a2 @ be @ a2.T @ be.T
                    loss_comm = F.mse_loss(c1, sig) + 0.5 * F.mse_loss(c2, sig)
                    tr = torch.trace(sig); tr_cap = (k - 4.6) if k >= 6 else (k - 3.2); sep = 8.0 if k >= 6 else 5.0
                    loss_sep = F.relu(tr - tr_cap) ** 2 + F.relu(sep - ((sig - I_k) ** 2).sum()) ** 2
                    if lam > 0:
                        ramp = min(1.0, max(0.0, (step - 250) / 700.0))
                        lq = (D.quartimax_loss(sig) + D.quartimax_loss(U) + D.quartimax_loss(V)) / 3.0
                        loss = loss_comm + 0.35 * loss_sep + lam * ramp * lq
                    else:
                        loss = loss_comm + 0.35 * loss_sep
                    loss.backward(); opt.step()
                    if step == 900:
                        for pg in opt.param_groups: pg['lr'] = 0.02
                    elif step == 1300:
                        for pg in opt.param_groups: pg['lr'] = 0.005
                with torch.no_grad():
                    sig = D.skew_to_so(A_s); U = D.skew_to_so(A_u); V = D.skew_to_so(A_v)
                    al = U @ sig @ U.T; be = V @ sig @ V.T
                    fp_err = float((al @ be @ al.T @ be.T - sig).abs().max()); sepn = float(torch.linalg.norm(sig - I_k))
                    s_, u_, v_ = D.align_gauge_barrington(sig.numpy(), U.numpy(), V.numpy(), steps=350)
                    sb, ub, vb = D.snap_to_bk(s_), D.snap_to_bk(u_), D.snap_to_bk(v_)
                    chk = D.check_barrington_crystal(sb, ub, vb)
                rows.append({'k': k, 'lam': lam, 'seed': seed, 'fp_comm_err': fp_err, 'fp_sep': sepn, 'exact': bool(chk['exact']), 'order': int(chk['sigma_order']), 'trace': int(chk['sigma_trace'])})
                print(rows[-1], flush=True)
    res['train'] = rows
elif mode in ('fp', 'golden'):
    import torch.nn.functional as F
    BIN = '/tmp/d38_audit_cpp'
    subprocess.run(['clang++', '-O3', '-std=c++17', '-mcpu=native', 'research/barrington_circumpunct_cpu.cpp', '-o', BIN], check=True)
    def run_fp(k, mats, tag):
        p = Path(f'/tmp/d38_audit_{tag}.spec')
        with open(p, 'w') as f:
            f.write(f'{k}\n')
            for M in mats:
                for row in M: f.write(' '.join(f'{float(x):.9g}' for x in row) + '\n')
        o = subprocess.run([BIN, 'barrington_fp32', str(p)], capture_output=True, text=True).stdout
        rows = []
        for line in o.strip().splitlines():
            m = re.match(r'FP32_DEPTH_(\d+)_EXACT=(\d+)/(\d+) MAX_ERR=(\S+)', line)
            if m: rows.append({'depth': int(m.group(1)), 'exact': f'{m.group(2)}/{m.group(3)}', 'max_err': float(m.group(4))})
        return rows
    def sv(mats): return [float(np.linalg.svd(np.array(M, dtype=np.float64), compute_uv=False)[[0, -1]].tolist()[0]) for M in mats], [float(np.linalg.svd(np.array(M, dtype=np.float64), compute_uv=False)[-1]) for M in mats]
    def polar(M):
        u, s, vt = np.linalg.svd(np.array(M, dtype=np.float64)); return u @ vt
    out = {}
    # the script's own k=3 FP32 cell (restarts=6, lam 0), and k=5 pre-snap
    for k, lam, tag in (((3, 0.0, 'k3'), (5, 0.0, 'k5')) if mode == 'fp' else ()):
        cell = D.train_neural_barrington_cell(k, lam_q=lam, restarts=6, steps=1500)
        mats = [cell['sig_fp'], cell['U_fp'], cell['V_fp']]
        smax = [float(np.linalg.svd(M.astype(np.float64), compute_uv=False)[0]) for M in mats]
        smin = [float(np.linalg.svd(M.astype(np.float64), compute_uv=False)[-1]) for M in mats]
        ent = {'comm_err': cell['fp_comm_err'], 'solved': cell['fp_solved'], 'sv_max': smax, 'sv_min': smin}
        ent['as_saved_float32_spec'] = run_fp(k, mats, tag + '_raw')
        ent['polar_orthogonalised'] = run_fp(k, [polar(M) for M in mats], tag + '_polar')
        out[tag] = ent; print(tag, json.dumps(ent)[:600], flush=True)
    # exact golden-ratio icosahedral Barrington cell in SO(3): find by search over A5 rotations: sigma = 5-fold rotation, alpha,beta conjugates with [alpha,beta]=sigma
    phi = (1 + 5 ** 0.5) / 2
    def rot(axis, ang):
        a = np.array(axis, dtype=np.float64); a /= np.linalg.norm(a); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
    # A5 as rotation group generated by 5-fold about (0,1,phi) and a 2-fold about z, 3-fold about (1,1,1)
    gens = [rot((0, 1, phi), 2 * math.pi / 5), rot((1, 1, 1), 2 * math.pi / 3)]
    els = [np.eye(3)]
    changed = True
    while changed:
        changed = False
        for e in list(els):
            for g in gens:
                n = e @ g
                if not any(np.abs(n - x).max() < 1e-9 for x in els): els.append(n); changed = True
    assert len(els) == 60, len(els)
    sigma = gens[0]; cj = [e @ sigma @ e.T for e in els]
    found = None
    for ui, U in enumerate(els):
        for vi, V in enumerate(els):
            a = U @ sigma @ U.T; b = V @ sigma @ V.T
            if np.abs(a @ b @ a.T @ b.T - sigma).max() < 1e-9:
                found = (sigma, U, V); break
        if found: break
    out['golden_exact'] = {'found': found is not None}
    if found:
        mats = list(found)
        out['golden_exact']['as_float32_spec'] = run_fp(3, mats, 'golden')
        print('golden', out['golden_exact'], flush=True)
    res = out
elif mode == 'cpp':
    BIN = '/tmp/d38_audit_cpp'
    subprocess.run(['clang++', '-O3', '-std=c++17', '-mcpu=native', 'research/barrington_circumpunct_cpu.cpp', '-o', BIN], check=True)
    sv = json.load(open('research/barrington_circumpunct_data.json'))['discovered_b5_barrington_crystal']
    spec = Path('/tmp/d38_audit_bar.spec')
    with open(spec, 'w') as f:
        for n in ('sigma', 'U', 'V'):
            for row in sv[n]: f.write(' '.join(str(int(x)) for x in row) + '\n')
    runs = []
    for _ in range(5):
        o = subprocess.run([BIN, 'barrington', str(spec)], capture_output=True, text=True).stdout
        r = {'adder_ms': float(re.search(r'ADDER_4BIT_MS=(\S+)', o).group(1)), 'adder': re.search(r'ADDER_4BIT_CORRECT=(\S+)', o).group(1)}
        for m in re.finditer(r'DEPTH_(\d+)_EXACT=(\S+) STEPS=(\d+) STEPS_PER_FORMULA=(\d+) SEC=(\S+) MOPS=(\S+)', o):
            r[f'D{m.group(1)}'] = {'exact': m.group(2), 'sec': float(m.group(5)), 'mops': float(m.group(6))}
        runs.append(r); print(r, flush=True)
    res['runs'] = runs
    res['raw_last'] = o
    # baseline: the same random-walk of 10M steps over the 3 generators as signed-permutation vectors (5 bytes + sign), one multiply per step
    base = Path('/tmp/d38_audit_base.cpp')
    base.write_text(r'''
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
struct SP{ int8_t c[5]; int8_t s[5]; };
static inline SP mul(const SP&a,const SP&b){ SP r; for(int i=0;i<5;i++){ r.c[i]=b.c[a.c[i]]; r.s[i]=a.s[i]*b.s[a.c[i]]; } return r; }
int main(int argc,char**argv){ SP g[3]; for(int m=0;m<3;m++){ for(int i=0;i<5;i++){ int v; for(int j=0;j<5;j++){ scanf("%d",&v); if(v){ g[m].c[i]=j; g[m].s[i]=v; } } } }
 int64_t n=atoll(argv[1]); SP h; for(int i=0;i<5;i++){h.c[i]=i;h.s[i]=1;} uint64_t rng=0x9e3779b97f4a7c15ULL;
 auto t0=std::chrono::steady_clock::now();
 for(int64_t s=0;s<n;++s){ rng^=rng>>12; rng^=rng<<25; rng^=rng>>27; int m=(int)(((rng*0x2545F4914F6CDD1DULL)>>33)%3); h=mul(h,g[m]); }
 double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count(); printf("SPVEC chk=%d SEC=%.4f M_STEPS_PER_SEC=%.2f\n",h.c[0]+h.s[0],sec,n/sec/1e6); }
''')
    subprocess.run(['clang++', '-O3', '-std=c++17', '-mcpu=native', str(base), '-o', '/tmp/d38_audit_base'], check=True)
    bl = []
    for _ in range(5):
        o = subprocess.run(['/tmp/d38_audit_base', '28000000'], stdin=open(spec), capture_output=True, text=True).stdout
        bl.append(float(re.search(r'M_STEPS_PER_SEC=(\S+)', o).group(1)))
    res['spvec_baseline_mops'] = bl
elif mode == 'hybrid':
    env = D.build_a5_world_environment()
    res['V'] = env['V']; res['n_train_phrases'] = sum(len(v) for v in env['train_bank'].values()); res['n_test_phrases'] = sum(len(v) for v in env['test_bank'].values())
    vocab = env['vocab']
    tr_words = {w for c in env['train_bank'].values() for ph in c for w in ph}; te_words = {w for c in env['test_bank'].values() for ph in c for w in ph}
    res['test_words_not_in_train'] = [vocab[w] for w in te_words - tr_words]
    tr_ph = {tuple(ph) for c in env['train_bank'].values() for ph in c}; te_ph = {tuple(ph) for c in env['test_bank'].values() for ph in c}
    res['phrase_overlap_train_test'] = len(tr_ph & te_ph)
    # distinct bag-of-words sentences in the 100K test stream: phrase x distractor sets (1 or 2 draws)
    rng = np.random.default_rng(20261128); seen = set(); bank = env['test_bank']; dist = env['dist_ids']
    for _ in range(100000):
        c = int(rng.integers(0, 5)); ph = list(bank[c][int(rng.integers(0, len(bank[c])))])
        for _ in range(int(rng.integers(1, 3))):
            d = int(dist[int(rng.integers(0, len(dist)))])
            if d not in ph: ph.append(d)
        seen.add(frozenset(ph))
    res['distinct_test_sentences_in_100K'] = len(seen)
    # keyword baseline: the command is identified by the TARGET words (3rd/4th word of the phrase), no learning
    tw = {}
    for c, ph_list in env['train_bank'].items():
        for ph in ph_list:
            tw.setdefault(c, set()).update(ph[1:])
    ok = 0; n = 0
    for c, ph_list in env['test_bank'].items():
        for ph in ph_list:
            hits = [cc for cc in tw if set(ph[1:]) <= tw[cc] or len(set(ph[1:]) & tw[cc]) == len(ph[1:])]
            # unique command whose train target words cover the test target words
            ok += (hits == [c]); n += 1
    res['keyword_rule_test_phrases_correct'] = f'{ok}/{n}'
    # chance of the final-state metric: 60 states
    res['chance_pct'] = round(100 / 60, 2)
    # seeds of the hybrid training at the script's lam_q=0.12 and 0.25, seeds 1..5 (single run each, not best-of-2)
    rows = []
    for lam in (0.12, 0.25):
        for seed in range(1, 6):
            m, info = D.train_odot_hybrid(env, lam_q=lam, steps=1800, seed=seed)
            rng2 = np.random.default_rng(100 + seed)
            ev_c = D.evaluate_hybrid_ood(m, env, crystallized=True, lengths=[8, 128, 1000], rng=rng2)
            ev_f = D.evaluate_hybrid_ood(m, env, crystallized=False, lengths=[8, 128, 1000], rng=rng2)
            rows.append({'lam': lam, 'seed': seed, 'router_purity': ev_c['router_unseen_purity_pct'], 'q': ev_c['quartimax_energy'], 'crystal': ev_c['ood_acc'], 'fp32': ev_f['ood_acc'], 'ce': info['final_ce']})
            print(rows[-1], flush=True)
    res['hybrid_seeds'] = rows
elif mode == 'restarts':
    # the script's own 16 restart seeds for k=5, lam_q=0.12 (torch seed 1000+37k+13*j+int(lam*1000)), run one at a time, plus 16 more of the same family
    orig = torch.manual_seed; rows = []
    for j in range(32):
        seedv = 1000 + 37 * 5 + 13 * j + int(0.12 * 1000)
        torch.manual_seed = lambda s, _v=seedv: orig(_v)
        r = D.train_neural_barrington_cell(5, lam_q=0.12, restarts=1, steps=2000)
        rows.append({'j': j, 'script_restart': j < 16, 'seed': seedv, 'exact': bool(r['crystal_check']['exact']), 'fp_comm_err': r['fp_comm_err'], 'order': r['crystal_check']['sigma_order'], 'qual': r['aligned_quartimax']})
        print(rows[-1], flush=True)
    torch.manual_seed = orig
    res['restarts'] = rows
elif mode == 'hy2':
    env = D.build_a5_world_environment(); rows = []
    for lam in (0.25,):
        for seed in (7, 19, 6, 8, 9, 10, 11, 12):
            m, info = D.train_odot_hybrid(env, lam_q=lam, steps=1800, seed=seed)
            rng2 = np.random.default_rng(100 + seed)
            ev_c = D.evaluate_hybrid_ood(m, env, crystallized=True, lengths=[8, 128, 1000], rng=rng2)
            rows.append({'lam': lam, 'seed': seed, 'crystal': ev_c['ood_acc'], 'q': ev_c['quartimax_energy']}); print(rows[-1], flush=True)
    res['hy2'] = rows
Path(OUT).write_text(json.dumps(res, indent=1)); print('saved', OUT)

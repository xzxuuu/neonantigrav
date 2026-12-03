"""Re-check #45's claims on this Mac (ERRATA E775-).
   python3 -I errata/d45_rerun.py full SEED OUT.json   # script pipeline (grid RNN, Hopfield sweep, flow) at SEED, in main()'s order, + baselines
   python3 -I errata/d45_rerun.py hopx OUT.json        # extra Hopfield analyses (12 seeds): lookup, L2 nearest neighbour, noise, N past 4,096, cosine over all patterns
   python3 -I errata/d45_rerun.py export OUT.txt       # 20,000-query export for errata/d45_bench.cpp
SEED 45 reproduces research/crystal_hippocampus_data.json (checked by errata/discovery_checks.py)."""
import sys, json, math
from pathlib import Path
import numpy as np
mode = sys.argv[1]
SRC = Path('research/crystal_hippocampus_discovery.py').read_text()


def load(seed):
    s = SRC.replace('torch.manual_seed(45)', f'torch.manual_seed({seed})').replace('np.random.seed(45)', f'np.random.seed({seed})')
    s = s.replace('torch.set_num_threads(4)', 'torch.set_num_threads(1)')
    s = s.replace('np.random.default_rng(45)', f'np.random.default_rng({seed})')
    s = s.replace('np.random.default_rng(4500)', f'np.random.default_rng({4500 + seed - 45})')
    s = s.replace('np.random.default_rng(4545)', f'np.random.default_rng({4545 + seed - 45})')
    s = s.replace("x0_test = 0.70 * torch.randn_like(x1_test)\n        flow_rows = []",
                  "x0_test = 0.70 * torch.randn_like(x1_test)\n        _p = torch.argmin(torch.cdist(y_obs_test, lm_t), 1)\n"
                  "        BASE.update(acc=float((_p == test_idx).float().mean()), mse=float(F.mse_loss(lm_t[_p], x1_test)),"
                  " mse_raw=float(F.mse_loss(y_obs_test, x1_test)))\n        flow_rows = []")
    ns = {'__name__': 'm', 'BASE': {}}
    exec(compile(s, 'd45_script', 'exec'), ns)
    return ns


if mode == 'full':
    seed = int(sys.argv[2]); ns = load(seed)
    p1 = ns['verify_entorhinal_packing_and_neural_crt']()
    sweep, pats, q, ei, eo = ns['verify_hopfield_superposition_sweep']()
    flow = ns['verify_flow_matching_world_model']()
    json.dump(dict(seed=seed, neural=p1['neural_dead_reckoning'], sweep=sweep, flow=flow, base=ns['BASE']), open(sys.argv[3], 'w'))
    sys.exit()

ns = load(45)
hop = ns['hopfield_tl1_query_exact_np']
D = 64


def trial(rng, N, nq, nc=13, noise='ternary'):
    P = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(N, D))
    tid = rng.integers(0, N, size=nq)
    Q = P[tid].copy()
    for i in range(nq):
        c = rng.choice(D, size=nc, replace=False)
        Q[i, c] = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=nc)
    return P, tid, Q


def chunked(P, Q, f, step=250):
    return np.concatenate([f(P, Q[i:i + step]) for i in range(0, len(Q), step)])


def dot_arg(P, Q): return np.argmax(Q.astype(np.int32) @ P.T.astype(np.int32), 1)


def l2_arg(P, Q):
    n2 = (P.astype(np.int32) ** 2).sum(1)
    return np.argmin(n2[None, :] - 2 * (Q.astype(np.int32) @ P.T.astype(np.int32)), 1)


if mode == 'export':
    rng = np.random.default_rng(4545 + 0)
    P, tid, Q = trial(rng, 4096, 20000)
    idx, out = hop(P, Q)
    with open(sys.argv[2], 'w') as f:
        f.write(f"4096 64 {len(Q)}\n")
        for r in P: f.write(' '.join(str(int(v)) for v in r) + '\n')
        for i in range(len(Q)):
            f.write(' '.join(str(int(v)) for v in Q[i]) + f" {int(idx[i])} " + ' '.join(str(int(v)) for v in out[i]) + '\n')
    sys.exit()

if mode == 'hopx':
    res = []
    for seed in range(12):
        rng = np.random.default_rng(1000 + seed); r = {'seed': seed}
        for N, nq in [(4096, 4000), (65536, 1000), (262144, 400)]:
            P, tid, Q = trial(rng, N, nq)
            ai = chunked(P, Q, dot_arg, 100 if N > 10000 else 250)
            al = chunked(P, Q, l2_arg, 100 if N > 10000 else 250)
            r[f'N{N}'] = dict(dot_idx=float((ai == tid).mean()), l2_idx=float((al == tid).mean()),
                              lookup_exact=float(np.all(P[ai] == P[tid], 1).mean()),
                              changed=float((Q != P[tid]).sum(1).mean()))
            if N == 4096:
                _, op = hop(P, Q[:2000]); r['readout_exact'] = float(np.all(op == P[tid[:2000]], 1).mean())
                r['readout_vs_lookup_equal'] = float(np.all(op == P[ai[:2000]], 1).mean())
                # does the ternary readout ever recover the pattern when the argmax is wrong?
                wr = ai[:2000] != tid[:2000]
                r['readout_fixes_wrong_argmax'] = int((np.all(op == P[tid[:2000]], 1) & wr).sum()); r['wrong_argmax'] = int(wr.sum())
                # true max |cos| of the ternary patterns over all 4,096 (script: first 256 only, on separate Gaussian patterns)
                Pf = P.astype(np.float32); Pf /= np.maximum(np.linalg.norm(Pf, axis=1, keepdims=True), 1e-9)
                G = np.abs(Pf @ Pf.T); np.fill_diagonal(G, 0); r['max_cos_ternary_all'] = float(G.max())
        # corruption sweep at N=4096
        for nc in (13, 20, 26, 32):
            P, tid, Q = trial(rng, 4096, 2000, nc)
            r[f'nc{nc}'] = float((chunked(P, Q, dot_arg) == tid).mean())
        # classical Hopfield on the same binary patterns, with weight 1 recall per pattern for comparison at N=64
        res.append(r)
    json.dump(res, open(sys.argv[2], 'w'))

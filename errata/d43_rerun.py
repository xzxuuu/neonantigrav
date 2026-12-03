"""Re-check #43's headline numbers on this Mac (ERRATA E757-).
   python3 -I errata/d43_rerun.py prep SCRATCHDIR            # compile the MWPM library once
   python3 -I errata/d43_rerun.py exact OUT.json SCRATCHDIR  # NetworkX blossom vs the C++ MWPM weight, both sectors, 3 noise levels
   python3 -I errata/d43_rerun.py mwpm OUT.json SCRATCHDIR   # no network: MWPM / Y-wormhole thresholds from 300k shots per point
   python3 -I errata/d43_rerun.py train SEED OUT.json SCRATCHDIR  # script recipe at one seed; saved-style 30k sweep (seed 43) + 100k paired sweep
   python3 -I errata/d43_rerun.py cpp OUT.json SCRATCHDIR    # seed-43 model through the C++ benchmark x7
"""
import sys, json, time, ctypes, subprocess, re
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, 'research')
import cryo_spacetime_qec_discovery as D
ROOTW = Path('.').resolve()
mode = sys.argv[1]
SCR = Path(sys.argv[-1])
torch.set_num_threads(1)
D.MWPM_HDR = ROOTW / 'research' / 'cryo_spacetime_qec_mwpm.hpp'
D.CPP_SRC = ROOTW / 'research' / 'cryo_spacetime_qec_cpu.cpp'
D.MWPM_LIB_PATH = SCR / 'libmwpm3d_d43.dylib'
D.CPP_BIN = SCR / 'cryo_spacetime_qec_cpu'
D.EXPORT_TXT = SCR / 'cryo_spacetime_qec_export.txt'

if mode == 'prep':
    D.compile_mwpm3d_lib(); print('ok'); sys.exit()
lib = ctypes.CDLL(str(D.MWPM_LIB_PATH))
code3 = D.build_3d_surface_code(3, 3)
code5 = D.build_3d_surface_code(5, 5)
PS = [0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050, 0.055, 0.060]
cls = lambda a, b: (a.astype(np.int64) << 1) | b.astype(np.int64)


def pairs(wa, wb):
    """wa, wb boolean 'wrong' arrays: returns n, errors a, errors b, a-only wrong, b-only wrong"""
    return [int(len(wa)), int(wa.sum()), int(wb.sum()), int((wa & ~wb).sum()), int((~wa & wb).sum())]


def evaluate(m3, m5, n, rng, ps=PS):
    out = []
    for p in ps:
        row = dict(p=p, n=n)
        s3 = D.sample_3d_spacetime(code3, p, n, rng)
        r3 = D.run_mwpm3d_2pass(lib, code3, s3['detZ'], s3['detX'])
        t3 = cls(s3['cX'], s3['cZ'])
        mw3, yw3 = cls(r3['pZ1'], r3['pX1']), cls(r3['pZ2'], r3['pX2'])
        st3 = m3.predict_int_exact(D.build_d3_stream_features_int(code3, s3)) if m3 else None
        s5 = D.sample_3d_spacetime(code5, p, n, rng)
        r5 = D.run_mwpm3d_2pass(lib, code5, s5['detZ'], s5['detX'])
        t5 = cls(s5['cX'], s5['cZ'])
        mw5, yw5 = cls(r5['pZ1'], r5['pX1']), cls(r5['pZ2'], r5['pX2'])
        W = lambda a, t: a != t
        row['d3_mw'] = int(W(mw3, t3).sum()); row['d3_yw'] = int(W(yw3, t3).sum())
        row['d5_mw'] = int(W(mw5, t5).sum()); row['d5_yw'] = int(W(yw5, t5).sum())
        if m3:
            st5 = yw5 ^ m5.predict_delta_int_exact(D.build_d5_stream_features_int(code5, s5), D.pack_wormhole_features_int(r5))
            row['d3_st'] = int(W(st3, t3).sum()); row['d5_st'] = int(W(st5, t5).sum())
            row['d3_st_vs_mw'] = pairs(W(st3, t3), W(mw3, t3))   # [n, st err, mw err, st-only wrong, mw-only wrong]
            row['d5_st_vs_mw'] = pairs(W(st5, t5), W(mw5, t5))
            row['d5_st_vs_yw'] = pairs(W(st5, t5), W(yw5, t5))
        row['d3_yw_vs_mw'] = pairs(W(yw3, t3), W(mw3, t3))
        row['d5_yw_vs_mw'] = pairs(W(yw5, t5), W(mw5, t5))
        out.append(row)
    return out


if mode == 'exact':
    import networkx as nx
    OUT = sys.argv[2]
    res = {}
    for dd, code in ((3, code3), (5, code5)):
        for p in (0.005, 0.025, 0.05):
            n = 1000 if (dd == 5 and p == 0.025) else 300
            rng = np.random.default_rng(int(p * 1e5) + dd)
            samp = D.sample_3d_spacetime(code, p, n, rng)
            r = D.run_mwpm3d_2pass(lib, code, samp['detZ'], samp['detX'])
            B = code['N_d']
            for sec, det, w1 in (('Z', samp['detZ'], r['wZ1']), ('X', samp['detX'], r['wX1'])):
                flat = det.reshape(n, B)
                ok = 0; maxk = 0
                for s in range(n):
                    ids = np.where(flat[s] == 1)[0]; k = len(ids); maxk = max(maxk, k)
                    if k == 0:
                        ok += int(w1[s] == 0); continue
                    G = nx.Graph()
                    for i in range(k):
                        G.add_edge(i, k + i, weight=min(int(code['d0'][ids[i], B]), int(code['d1'][ids[i], B])))
                        for j in range(i + 1, k):
                            w = min(int(code['d0'][ids[i], ids[j]]), int(code['d1'][ids[i], ids[j]]))
                            G.add_edge(i, j, weight=w); G.add_edge(k + i, k + j, weight=0)
                    M = nx.algorithms.matching.min_weight_matching(G)
                    ok += int(sum(G[u][v]['weight'] for u, v in M) == int(w1[s]))
                res[f'd{dd}_p{p}_{sec}'] = [ok, n, maxk]
                print(dd, p, sec, ok, n, maxk, flush=True)
    json.dump(res, open(OUT, 'w'), indent=1)

elif mode == 'mwpm':
    OUT = sys.argv[2]
    ps = [round(0.020 + 0.0025 * i, 4) for i in range(13)]
    rng = np.random.default_rng(777)
    rows = evaluate(None, None, 300000, rng, ps)
    json.dump(rows, open(OUT, 'w'))
    print('done')

elif mode == 'train':
    seed = int(sys.argv[2]); OUT = sys.argv[3]
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    m3 = D.train_d3_streaming(code3, rng)
    m5 = D.train_d5_circumpunct_stream(code5, lib, rng)
    res = dict(seed=seed, train_s=time.time() - t0)
    if seed == 43:
        res['script30k'] = evaluate(m3, m5, 30000, np.random.default_rng(9943))
    res['big100k'] = evaluate(m3, m5, 100000, np.random.default_rng(seed + 10000))
    res['sparsity'] = [float(np.mean([L.export_int()['sparsity'] for L in (m3.l1, m3.l2, m3.hd)])),
                       float(np.mean([L.export_int()['sparsity'] for L in (m5.l1, m5.l2, m5.r1, m5.hd)]))]
    json.dump(res, open(OUT, 'w'))
    print('done', res['train_s'])

elif mode == 'cpp':
    OUT = sys.argv[2]
    torch.manual_seed(43); np.random.seed(43)
    rng = np.random.default_rng(43)
    m3 = D.train_d3_streaming(code3, rng)
    m5 = D.train_d5_circumpunct_stream(code5, lib, rng)
    first = D.export_and_benchmark_cpp(code3, code5, m3, m5, lib, np.random.default_rng(9943))
    runs = [first]
    for i in range(6):
        o = subprocess.run([str(D.CPP_BIN), str(D.EXPORT_TXT)], capture_output=True, text=True).stdout
        runs.append(o)
    json.dump(dict(first=first, raw=[r if isinstance(r, str) else None for r in runs]), open(OUT, 'w'), indent=1)
    for r in runs[1:]:
        print(' '.join(l for l in r.splitlines() if l.split()[0] in ('D3_MS', 'MWPM5_MS', 'D5_MS', 'FP32_NS_ROUND', 'EXACT_D3', 'EXACT_D5')))

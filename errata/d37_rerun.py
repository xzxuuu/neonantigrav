"""Re-check #37's headline numbers on this Mac (ERRATA E702-).
   python3 -I errata/d37_rerun.py arith OUT.json       # Lagrange divisibility, ternary-orthogonal = signed permutations (k<=4 brute force), sizes
   python3 -I errata/d37_rerun.py train OUT.json       # seeds 100-105 x {q_ramp, q_const} x {S4 k3, A5 k5, S5 k5} + FP32 twins, snap rate, 100K eval (n=256), fp64 eval
   python3 -I errata/d37_rerun.py cpp OUT.json         # the C++ 10M-step verifier x5 per group, vs a plain Cayley-table loop and a signed-perm loop
"""
import sys, json, math, itertools, subprocess, time, struct, re
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, 'research')
import crystallographic_bitnet_nc1_discovery as D
mode = sys.argv[1]; OUT = sys.argv[2]
res = {}
mul_s4, _ = D.build_perm_group(4); mul_a5, _ = D.build_perm_group(5, True); mul_s5, _ = D.build_perm_group(5)
GROUPS = [('S4', mul_s4, 24, 3), ('A5', mul_a5, 60, 5), ('S5', mul_s5, 120, 5)]

if mode == 'arith':
    res['bk'] = {k: 2**k * math.factorial(k) for k in range(2, 9)}
    res['divides'] = {g: {k: (2**k * math.factorial(k)) % G == 0 for k in range(2, 9)} for g, _, G, _ in GROUPS}
    # ternary orthogonal k x k: every row is a unit vector, so enumerate rows of squared norm 1 and check the count
    for k in (3, 4):
        vecs = [v for v in itertools.product((-1, 0, 1), repeat=k)]
        norm1 = [v for v in vecs if sum(x*x for x in v) == 1]
        rows = np.array(vecs)
        # brute force all ternary k x k with M M^T = I over the rows with norm 1 (necessary: diag of M M^T = row norm = 1) and ALSO over all rows
        cnt_all = 0; 
        R = rows
        gram = R @ R.T
        # rows must have norm 1 -> index set
        idx1 = [i for i in range(len(vecs)) if (R[i]**2).sum() == 1]
        cnt = 0
        for comb in itertools.product(idx1, repeat=k):
            if all(gram[comb[a], comb[b]] == (1 if a == b else 0) for a in range(k) for b in range(a+1, k)):
                cnt += 1
        # sanity without the norm-1 prefilter for k=3: full 3^9 enumeration
        full = None
        if k == 3:
            full = 0
            for m in itertools.product((-1, 0, 1), repeat=9):
                M = np.array(m).reshape(3, 3)
                if np.array_equal(M @ M.T, np.eye(3, dtype=int)): full += 1
        res[f'ternary_orthogonal_k{k}'] = {'count': cnt, 'full_enum_count': full, 'signed_perms': 2**k * math.factorial(k)}
    # sizes: lzma vs raw 2-bit, generators only, readout head
    for g, mul, G, k in GROUPS:
        res[f'head_fp32_bytes_{g}'] = G * k * k * 4
        res[f'cayley_table_int8_bytes_{g}'] = G * G
        res[f'two_generators_ternary_values_{g}'] = 2 * k * k
elif mode == 'train':
    import torch.nn as nn
    def ev(M, W, mul, L, n, seed, dtype=torch.float32):
        G, k, _ = M.shape; M = M.to(dtype); W = W.to(dtype)
        rng = np.random.default_rng(seed)
        S = torch.eye(k, dtype=dtype).unsqueeze(0).expand(n, k, k).clone(); cur = np.zeros(n, dtype=np.int64)
        for t in range(L):
            xt = rng.integers(0, G, size=n); cur = xt if t == 0 else mul[cur, xt]
            S = torch.bmm(S, M[torch.from_numpy(xt)])
        return round(100.0 * float(((S.reshape(n, -1) @ W.T).argmax(-1).numpy() == cur).mean()), 2)
    def exact_rep(Mt, mul):
        G = Mt.shape[0]; Mi = Mt.numpy().astype(np.int64)
        ok = all(np.array_equal(Mi[a] @ Mi[b], Mi[mul[a, b]]) for a in range(G) for b in range(G))
        faithful = len({Mi[g].tobytes() for g in range(G)}) == G
        return bool(ok), bool(faithful)
    out = {}
    for g, mul, G, k in GROUPS:
        steps_q = 1600 if G == 24 else (2000 if G == 60 else 2400)
        steps_fp = 1400 if G == 24 else (1800 if G == 60 else 2400)
        rows = []
        for qm, istd in (('q_ramp', 0.9), ('q_const', 0.4)):
            for sd in range(100, 106):
                t0 = time.time()
                M_fp, M_t, W, q_err, ortho = D.train_lie_quartimax(mul, k=k, mode=qm, steps=steps_q, init_std=istd, seed=sd)
                er, faith = exact_rep(M_t, mul) if ortho < 1e-6 else (False, False)
                r = {'mode': qm, 'seed': sd, 'ortho': round(ortho, 4), 'exact_rep': er, 'faithful': faith, 'q_err': round(q_err, 5),
                     'fp32_before_1k': ev(M_fp, W, mul, 1000, 256, 5001), 'snap_1k': ev(M_t, W, mul, 1000, 256, 5001)}
                if r['snap_1k'] >= 99.0:
                    r['snap_100k'] = ev(M_t, W, mul, 100000, 256, 5002)
                    r['fp32_before_100k'] = ev(M_fp, W, mul, 100000, 256, 5002)
                    r['fp32_before_100k_fp64'] = ev(M_fp.double(), W.double(), mul, 100000, 256, 5002, torch.float64)
                else:
                    r['fp32_before_10k'] = ev(M_fp, W, mul, 10000, 256, 5003)
                r['sec'] = round(time.time() - t0, 1); rows.append(r); print(g, r, flush=True)
        # FP32 twin (lam=0) at the crystal k and at k=3 (the 'FP32 minimum' dimension) with the same seeds
        fp = []
        for kk in sorted({k, 3}):
            for sd in range(100, 106):
                M_fp, _, W, _, _ = D.train_lie_quartimax(mul, k=kk, mode='fp32', steps=steps_fp, init_std=0.85, seed=sd)
                r = {'k': kk, 'seed': sd, 'acc_1k': ev(M_fp, W, mul, 1000, 256, 5001), 'acc_10k': ev(M_fp, W, mul, 10000, 256, 5003)}
                if r['acc_10k'] >= 99.0:
                    r['acc_100k'] = ev(M_fp, W, mul, 100000, 256, 5002); r['acc_100k_fp64'] = ev(M_fp.double(), W.double(), mul, 100000, 256, 5002, torch.float64)
                fp.append(r); print(g, 'fp32', r, flush=True)
        out[g] = {'snap': rows, 'fp32': fp}
    res = out
elif mode == 'cpp':
    BIN = '/tmp/d37_audit_cpp'
    subprocess.run(['clang++', '-O3', '-std=c++17', '-mcpu=native', 'research/crystallographic_s5_cpu.cpp', '-o', BIN], check=True)
    base = Path('/tmp/d37_audit_base.cpp')
    base.write_text(r'''
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int c, char** v){ int G=atoi(v[1]); int64_t n=atoll(v[2]); std::vector<int32_t> mul(G*G); FILE*f=fopen(v[3],"rb"); fread(mul.data(),4,mul.size(),f); fclose(f);
 uint64_t rng=0x9e3779b97f4a7c15ULL; int cur=-1; auto t0=std::chrono::steady_clock::now();
 for(int64_t s=0;s<n;++s){ rng^=rng>>12; rng^=rng<<25; rng^=rng>>27; int g=(int)((rng*0x2545F4914F6CDD1DULL)%(uint64_t)G); cur=(s==0)?g:mul[(size_t)cur*G+g]; }
 double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count(); printf("TABLE cur=%d SEC=%.4f M_STEPS_PER_SEC=%.2f\n",cur,sec,n/sec/1e6); }
''')
    subprocess.run(['clang++', '-O3', '-std=c++17', '-mcpu=native', str(base), '-o', '/tmp/d37_audit_base'], check=True)
    out = {}
    for g, mul, G, k in GROUPS:
        # crystal = the textbook signed-permutation representation (S4: cube rotations -> use perm rep k=4 would differ; use the permutation matrices of the group on n points, k=n)
        pass
    # use the script's own saved-model route: retrain is not needed, the C++ only needs an exact ternary representation. Build the permutation rep (k=4/5/5) and, for S4 k=3, the cube rotation group.
    def perm_rep(n, even):
        _, perms = D.build_perm_group(n, even)
        return np.array([[[1 if p[j] == i else 0 for j in range(n)] for i in range(n)] for p in perms], dtype=np.int8)
    def cube_rep():
        _, perms = D.build_perm_group(4)
        # S4 acts on the 4 body diagonals of the cube; matrix of the rotation = signed permutation on axes; build by brute force: find the 24 rotation matrices and match the group by homomorphism
        mats = [np.array(m).reshape(3, 3) for m in itertools.product((-1, 0, 1), repeat=9)]
        rots = [M for M in mats if np.array_equal(M @ M.T, np.eye(3, dtype=int)) and round(np.linalg.det(M)) == 1]
        assert len(rots) == 24
        diag = [np.array(v) for v in ((1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1))]
        def act(M):
            img = []
            for d in diag:
                w = M @ d
                for i, e in enumerate(diag):
                    if np.array_equal(w, e) or np.array_equal(w, -e): img.append(i)
            return tuple(img)
        by = {act(M): M for M in rots}
        assert len(by) == 24
        arr = np.array([by[p] for p in D.build_perm_group(4)[1]], dtype=np.int8)
        m4, _ = D.build_perm_group(4)
        if not all(np.array_equal(arr[a].astype(int) @ arr[b].astype(int), arr[m4[a, b]].astype(int)) for a in range(24) for b in range(24)):
            arr = np.transpose(arr, (0, 2, 1)).copy()  # the first guess was an anti-homomorphism
        return arr
    for tag, mul, gname, mats in [('S4_k3_cube', mul_s4, 'S4', cube_rep()), ('A5_k5_perm', mul_a5, 'A5', perm_rep(5, True)), ('S5_k5_perm', mul_s5, 'S5', perm_rep(5, False))]:
        G, k = mats.shape[0], mats.shape[1]
        mb = Path(f'/tmp/d37_audit_{tag}.bin'); cb = Path(f'/tmp/d37_audit_{tag}_cayley.bin')
        mb.write_bytes(struct.pack('<2i', G, k) + mats.astype(np.int8).tobytes()); cb.write_bytes(mul.astype(np.int32).tobytes())
        crystal, table = [], []
        for _ in range(5):
            o = subprocess.run([BIN, str(mb), str(cb), '10000000'], capture_output=True, text=True).stdout.strip()
            crystal.append({'exact': int(re.search(r'EXACT_MATCH=(\d+)', o).group(1)), 'sec': float(re.search(r'SEC=([0-9.]+)', o).group(1)), 'mops': float(re.search(r'M_STEPS_PER_SEC=([0-9.]+)', o).group(1))})
            o = subprocess.check_output(['/tmp/d37_audit_base', str(G), '10000000', str(cb)]).decode()
            table.append(float(re.search(r'M_STEPS_PER_SEC=([0-9.]+)', o).group(1)))
        out[tag] = {'G': G, 'k': k, 'crystal': crystal, 'table_lookup_mops': table}; print(tag, out[tag], flush=True)
    res = out
Path(OUT).write_text(json.dumps(res, indent=1)); print('saved', OUT)

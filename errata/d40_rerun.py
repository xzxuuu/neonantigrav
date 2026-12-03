"""Re-check #40's headline numbers on this Mac (ERRATA E728-).
   python3 -I errata/d40_rerun.py algebra OUT.json              # identities, published-magic comparison, Anti-Quartimax starts, Clifford group sizes, Fibonacci/T powers
   python3 -I errata/d40_rerun.py train OUT.json SEED...        # script recipe (1Q lam .10/1400 steps, 2Q lam .05/2000 steps, sigma .15) + lam=0 twins per seed
   python3 -I errata/d40_rerun.py cpp OUT.json                  # C++ engine x7 vs group-state table loop and plain signed-permutation loop (textbook matrices)
"""
import sys, json, math, itertools, subprocess, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, 'research')
import quantum_crystallographic_discovery as D
mode = sys.argv[1]; OUT = sys.argv[2]
res = {}
I2, PX, PY, PZ = D.I2, D.PX, D.PY, D.PZ
H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
S = np.diag([1, 1j]); T = np.diag([1, np.exp(1j * math.pi / 4)])
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
CZ = np.diag([1, 1, 1, -1]).astype(complex)
GEN1 = [H, S, PX, PY, PZ]
GEN2 = [np.kron(H, I2), np.kron(S, I2), np.kron(I2, H), CNOT, CZ]


def haar(n, rng):
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / abs(np.diag(r)))


def pauli_strings(N):
    base = [I2, PX, PY, PZ]
    out = []
    for idx in itertools.product(range(4), repeat=N):
        P = np.array([[1]], dtype=complex)
        for i in idx: P = np.kron(P, base[i])
        out.append(P)
    return out


def choi_sre(U):
    """Published stabilizer Renyi-2 entropy of the Choi state of U (operator stabilizer entropy):
    M2 = -log2( 2^-N sum_P <P>^4 ), N = 2n qubits, |U> = (U x 1)|Phi>."""
    n = int(round(math.log2(U.shape[0]))); dim = U.shape[0]
    phi = np.eye(dim).reshape(dim * dim) / math.sqrt(dim)
    psi = np.kron(U, np.eye(dim)) @ phi
    s = 0.0
    for P in pauli_strings(2 * n):
        s += np.real(psi.conj() @ P @ psi) ** 4
    return float(-math.log2(s / 2 ** (2 * n)))


def bfs_group(gens):
    I = np.eye(gens[0].shape[0], dtype=np.int64)
    seen = {I.tobytes(): I}; q = [I]
    while q:
        M = q.pop()
        for g in gens:
            N = np.rint(M @ g).astype(np.int64)
            k = N.tobytes()
            if k not in seen: seen[k] = N; q.append(N)
    return list(seen.values())


if mode == 'algebra':
    rng = np.random.default_rng(0)
    # 1. the "equivalence": script's M2 vs L_Q, and the published Choi-state SRE of the same gate
    rows = []
    for nq, trials in ((1, 40), (2, 25)):
        for _ in range(trials):
            U = haar(2 ** nq, rng); R = D.unitary_to_ptm(U); d = R.shape[0]
            lq = D.quartimax_np(R); m_script = D.gate_stabilizer_renyi2_magic(R)
            m_def = -math.log2(1 - lq / d)
            m_choi = choi_sre(U)
            rows.append({'nq': nq, 'lq': lq, 'm_script': m_script, 'def_gap': abs(m_script - m_def),
                         'choi': m_choi, 'choi_gap_vs_d+1': abs(m_choi - (-math.log2(1 - lq / (d + 1)))),
                         'script_minus_choi': m_script - m_choi})
    res['equivalence'] = {
        'max_def_gap': max(r['def_gap'] for r in rows),
        'max_choi_gap_with_d_plus_1': max(r['choi_gap_vs_d+1'] for r in rows),
        'mean_script_minus_choi': float(np.mean([r['script_minus_choi'] for r in rows])),
        'max_script_over_choi': max(r['m_script'] / r['choi'] for r in rows),
        'min_script_over_choi': min(r['m_script'] / r['choi'] for r in rows),
        'n': len(rows)}
    gates = {'T': T, 'CT': np.diag([1, 1, 1, np.exp(1j * math.pi / 4)]), 'sqrtSWAP': None}
    sw = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    ev, vc = np.linalg.eig(sw); gates['sqrtSWAP'] = vc @ np.diag(np.sqrt(ev)) @ np.linalg.inv(vc)
    res['named'] = {}
    for k, U in gates.items():
        R = D.unitary_to_ptm(U); d = R.shape[0]
        res['named'][k] = {'lq': D.quartimax_np(R), 'm2_script': D.gate_stabilizer_renyi2_magic(R), 'm2_choi_published': choi_sre(U)}
    for k, U in (('H', H), ('CNOT', CNOT)):
        res['named'][k] = {'m2_script': D.gate_stabilizer_renyi2_magic(D.unitary_to_ptm(U)) + 0.0, 'm2_choi_published': choi_sre(U) + 0.0}
    # 2. R_Z identity (closed form: 1 + 2cos^4 + 2sin^4 = 3 - sin^2 2t)
    ths = np.linspace(0, 2 * math.pi, 2001)
    gap = max(abs(D.quartimax_np(D.unitary_to_ptm(np.diag([np.exp(-.5j * t), np.exp(.5j * t)]))) - math.sin(2 * t) ** 2) for t in ths)
    res['rz'] = {'max_gap_2001_angles': gap}
    # 3. Anti-Quartimax: 2000 random starts, the script's Adam recipe; closed form min sum r^4 = 1/3 (power mean)
    g = torch.Generator().manual_seed(1)
    v0 = torch.randn(2000, 3, generator=g)
    v = torch.nn.Parameter(v0.clone()); opt = torch.optim.Adam([v], lr=0.05)
    for st in range(301):
        opt.zero_grad(); r = v / v.norm(dim=1, keepdim=True)
        (-(1 - (r ** 4).sum(1))).sum().backward(); opt.step()
    r = (v / v.norm(dim=1, keepdim=True)).detach().abs()
    res['anti_quartimax'] = {'starts': 2000, 'converged_within_1e-3_of_1/sqrt3': int((torch.abs(r - 1 / math.sqrt(3)).max(1).values < 1e-3).sum()),
                             'worst_err': float(torch.abs(r - 1 / math.sqrt(3)).max())}
    # 4. group sizes
    G1 = bfs_group([np.rint(D.unitary_to_ptm(U)).astype(np.int64) for U in GEN1])
    G2 = bfs_group([np.rint(D.unitary_to_ptm(U)).astype(np.int64) for U in GEN2])
    res['groups'] = {'C1_ptm_elements': len(G1), 'C2_ptm_elements': len(G2),
                     'C2_dets': sorted({int(round(np.linalg.det(M))) for M in G2[:500]}),
                     'B15_plus_order': math.factorial(15) * 2 ** 15 // 2, 'fraction_of_B15plus': len(G2) / (math.factorial(15) * 2 ** 15 // 2),
                     'C2_mod_paulis_expected': 720, 'C2_mod_phase_expected': 11520}
    # 5. T and Fibonacci powers at p = 1.0 (what the "barrier" row is)
    RT = D.unitary_to_ptm(T); phi = (1 + math.sqrt(5)) / 2
    F = np.array([[1 / phi, 1 / math.sqrt(phi)], [1 / math.sqrt(phi), -1 / phi]], dtype=complex)
    Rf = np.diag([np.exp(-4j * math.pi / 5), np.exp(3j * math.pi / 5)]); s2 = F @ Rf @ F.conj().T
    Rs2 = D.unitary_to_ptm(s2)
    res['powers'] = {'T_order_in_ptm': next(k for k in range(1, 40) if np.allclose(np.linalg.matrix_power(RT, k), np.eye(3))),
                     'T_pow32_is_identity': bool(np.allclose(np.linalg.matrix_power(RT, 32), np.eye(3))),
                     'sigma2_pow32_m2': D.gate_stabilizer_renyi2_magic(np.linalg.matrix_power(Rs2, 32)),
                     'sigma2_rotation_angle_over_pi': float(np.arccos((np.trace(Rs2) - 1) / 2) / math.pi),
                     'sigma2_m2_by_power': {str(k): round(D.gate_stabilizer_renyi2_magic(np.linalg.matrix_power(Rs2, k)), 4) for k in (1, 2, 3, 4, 8, 16, 31, 32, 33, 64)}}
    # 6. does snap error track M2 monotonically? Haar 1Q gates
    xs, ys = [], []
    for _ in range(400):
        R = D.unitary_to_ptm(haar(2, rng))
        xs.append(D.gate_stabilizer_renyi2_magic(R)); ys.append(float(np.linalg.norm(R - D.snap_to_bk(R)) / math.sqrt(3)))
    xs, ys = np.array(xs), np.array(ys)
    rk = lambda a: np.argsort(np.argsort(a))
    res['snap_vs_m2_haar'] = {'spearman': float(np.corrcoef(rk(xs), rk(ys))[0, 1]), 'n': 400,
                              'snap_err_range_at_m2_0.9_1.1': [float(ys[(xs > .9) & (xs < 1.1)].min()), float(ys[(xs > .9) & (xs < 1.1)].max())] if ((xs > .9) & (xs < 1.1)).any() else None}
    print(json.dumps(res, indent=1, default=float))

elif mode == 'train':
    seeds = [int(s) for s in sys.argv[3:]]
    cap = {}
    orig_align = D.align_gauge_so
    def spy(mats, **kw):
        out = orig_align(mats, **kw); cap['fp'] = mats; cap['al'] = out[0]; return out
    D.align_gauge_so = spy
    gt1 = np.stack([D.unitary_to_ptm(U) for U in GEN1]); gt2 = np.stack([D.unitary_to_ptm(U) for U in GEN2])
    res['seeds'] = {}
    for seed in seeds:
        r = {}
        for tag, gt, lam, steps in (('q1', gt1, 0.10, 1400), ('q1_lam0', gt1, 0.0, 1200), ('q2', gt2, 0.05, 2000), ('q2_lam0', gt2, 0.0, 1600)):
            t0 = time.time()
            o = D.train_neural_clifford_ptm(tag, gt, lam, steps=steps, seed=seed, shot_noise=0.15)
            fp, al = cap['fp'].astype(np.float64), cap['al']
            d = fp.shape[-1]
            r[tag] = {'hom_max': o['crystal_hom_max_err'], 'acc100k': o['bit158_acc']['100000'], 'acc1k': o['bit158_acc']['1000'],
                      'fp_acc100k': o['fp32_acc']['100000'], 'fp_acc10k': o['fp32_acc']['10000'], 'fp_err100k': o['fp32_max_err']['100000'],
                      'q_al': o['aligned_quartimax'],
                      'fp_nonorth': float(max(np.abs(M @ M.T - np.eye(d)).max() for M in fp)),
                      'snap_gap': float(max(np.abs(M - D.snap_to_bk(M)).max() for M in al)),
                      'sec': round(time.time() - t0, 1)}
        res['seeds'][str(seed)] = r
        print(seed, {k: (v['hom_max'], v['acc100k'], v['fp_acc100k']) for k, v in r.items()}, flush=True)
        Path(OUT).write_text(json.dumps(res, indent=1, default=float))

elif mode == 'cpp':
    BIN = '/tmp/d40_audit_cpp'
    subprocess.run(['clang++', '-O3', '-std=c++17', '-mcpu=native', '-I', 'research', 'research/quantum_crystallographic_cpu.cpp', '-o', BIN], check=True)
    def spec(path, gens, N, seed):
        mats = [np.rint(D.unitary_to_ptm(U)).astype(int) for U in gens]; K = mats[0].shape[0]
        with open(path, 'w') as f:
            f.write(f"{len(mats)} {N} {seed}\n")
            for _ in range(2):
                for M in mats:
                    for row in M: f.write(' '.join(map(str, row)) + '\n')
            for row in np.eye(K, dtype=int): f.write(' '.join(map(str, row)) + '\n')
    spec('/tmp/d40/q1.spec', GEN1, 10000000, 202601); spec('/tmp/d40/q2.spec', GEN2, 10000000, 202602)
    base = Path('/tmp/d40/table.cpp')
    base.write_text(r'''
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <map>
#include <array>
using namespace std;
template<int K> struct SP { uint8_t c[K]; int8_t s[K]; bool operator<(const SP&o)const{ for(int i=0;i<K;i++){ if(c[i]!=o.c[i])return c[i]<o.c[i]; if(s[i]!=o.s[i])return s[i]<o.s[i];} return false;} };
template<int K> static SP<K> mul(const SP<K>&a,const SP<K>&b){ SP<K> r; for(int i=0;i<K;i++){ int mid=a.c[i]; r.c[i]=b.c[mid]; r.s[i]=(a.s[i]==b.s[mid])?1:-1;} return r; }
template<int K> static SP<K> rd(istream&in){ SP<K> p; for(int i=0;i<K;i++){ for(int j=0;j<K;j++){ int v; in>>v; if(v){p.c[i]=j;p.s[i]=v;} } } return p; }
static inline uint32_t xs(uint32_t&s){ uint32_t x=s; x^=x<<13; x^=x>>17; x^=x<<5; s=x; return x; }
template<int K> int run(const char*f){
  ifstream in(f); int G; long N; uint32_t seed; in>>G>>N>>seed; vector<SP<K>> g(G); for(auto&p:g)p=rd<K>(in);
  vector<uint8_t> seq(N); uint32_t r=seed; for(long i=0;i<N;i++) seq[i]=xs(r)%G;
  map<SP<K>,int> id; vector<SP<K>> el; SP<K> I; for(int i=0;i<K;i++){I.c[i]=i;I.s[i]=1;} id[I]=0; el.push_back(I);
  for(size_t q=0;q<el.size();q++) for(auto&x:g){ SP<K> n=mul(el[q],x); if(!id.count(n)){id[n]=el.size(); el.push_back(n);} }
  int n=el.size(); vector<int> T((size_t)n*G); for(int s=0;s<n;s++)for(int a=0;a<G;a++)T[(size_t)s*G+a]=id[mul(el[s],g[a])];
  printf("K=%d GROUP_STATES=%d\n",K,n);
  const int REPS=20; volatile long sink=0; auto now=[]{return chrono::steady_clock::now();};
  // one pass, same as the engine's timed loop
  auto t0=now(); SP<K> h=I; for(long i=0;i<N;i++) h=mul(h,g[seq[i]]); auto t1=now(); sink=h.c[0];
  printf("SPLOOP_1PASS_MGATES_S=%f\n",N/chrono::duration<double>(t1-t0).count()/1e6);
  t0=now(); int s=0; for(long i=0;i<N;i++) s=T[(size_t)s*G+seq[i]]; t1=now(); sink=s; int fin=s;
  printf("TABLE_1PASS_MGATES_S=%f\n",N/chrono::duration<double>(t1-t0).count()/1e6);
  t0=now(); for(int q=0;q<REPS;q++){ s=0; for(long i=0;i<N;i++) s=T[(size_t)s*G+seq[i]]; sink=s; } t1=now();
  printf("TABLE_%dPASS_MGATES_S=%f ok=%d\n",REPS,(double)N*REPS/chrono::duration<double>(t1-t0).count()/1e6, (int)(id[h]==fin));
  t0=now(); for(int q=0;q<REPS;q++){ h=I; for(long i=0;i<N;i++) h=mul(h,g[seq[i]]); sink=h.c[0]; } t1=now();
  printf("SPLOOP_%dPASS_MGATES_S=%f\n",REPS,(double)N*REPS/chrono::duration<double>(t1-t0).count()/1e6);
  return 0; }
int main(int argc,char**argv){ int K=atoi(argv[1]); return K==3?run<3>(argv[2]):run<15>(argv[2]); }
''')
    subprocess.run(['clang++', '-O3', '-std=c++17', '-mcpu=native', str(base), '-o', '/tmp/d40/table'], check=True)
    res['engine'] = {}
    for mode_, K in (('q1', 3), ('q2', 15)):
        runs = []
        for _ in range(7):
            p = subprocess.run([BIN, mode_, f'/tmp/d40/{mode_}.spec'], capture_output=True, text=True)
            d = {}
            for l in p.stdout.splitlines():
                if '=' in l and ' ' not in l: k, v = l.split('='); d[k] = v
            runs.append(d)
        res['engine'][mode_] = runs
        res.setdefault('table', {})[mode_] = []
        for _ in range(3):
            p = subprocess.run(['/tmp/d40/table', str(K), f'/tmp/d40/{mode_}.spec'], capture_output=True, text=True)
            res['table'][mode_].append(p.stdout.strip().splitlines())
    res['accounting'] = {'q1_weights': 5 * 9, 'q1_bytes': math.ceil(45 / 4), 'q2_weights': 5 * 225, 'q2_bytes': math.ceil(1125 / 4),
                         'q1_fp32_bytes': 5 * 9 * 4, 'q2_fp32_bytes': 5 * 225 * 4, 'q2_perm_bytes_signed_perm_15': math.ceil(15 * (math.log2(15) + 1) / 8) * 5}
    print(json.dumps(res, indent=1))
Path(OUT).write_text(json.dumps(res, indent=1, default=float))
print('wrote', OUT)

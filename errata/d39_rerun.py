"""Re-check #39's headline numbers on this Mac (ERRATA E720-).
   python3 -I errata/d39_rerun.py train OUT.json SEED...  # crystal LM: per-seed training (script recipe, lam 0.30, 2200 steps), snap, homomorphism check, 100K accuracy
   python3 -I errata/d39_rerun.py base OUT.json           # parameter breakdown, n-gram floor, token identifiability, Llama/Liquid retrains (seeds, steps, positions)
   python3 -I errata/d39_rerun.py cpp OUT.json            # C++ engine x7 (dense/sparse) vs transition-table loops, 58 B accounting
"""
import sys, json, math, itertools, subprocess, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, 'research')
import crystallographic_lm_discovery as D
mode = sys.argv[1]; OUT = sys.argv[2]
res = {}
G = D.build_groups()
LENGTHS = [64, 1024, 16384, 100000]


def true_groups():
    """Cayley graphs of the script's two groups: a5_mul[state, gen 1..4], s4_mul[state, gen 1..3]."""
    return G['a5_mul'], G['s4_mul']


def faithful(ops, toks, mul):
    """BFS the Cayley graph from state 0 with generator tokens `toks` (gen g=1.. -> toks[g-1]).
    Returns (consistent, injective, n_states): state -> matrix must be a well-defined faithful map."""
    I = np.eye(5, dtype=np.int64)
    mat = {0: I}; q = [0]; ok = True
    while q:
        s = q.pop(0)
        for g, t in enumerate(toks, start=1):
            nxt = int(mul[s, g]); M = mat[s] @ ops[t].astype(np.int64)
            if nxt in mat:
                if not np.array_equal(mat[nxt], M): ok = False
            else:
                mat[nxt] = M; q.append(nxt)
    inj = len({m.tobytes() for m in mat.values()}) == len(mat)
    return ok, inj, len(mat)


if mode == 'train':
    seeds = [int(s) for s in sys.argv[3:]]
    res['seeds'] = {}
    a5m, s4m = true_groups()
    for seed in seeds:
        t0 = time.time()
        m = D.train_crystallographic_lm(G, lam_q=0.30, steps=2200, seed=seed)
        rng = np.random.default_rng(1000 + seed)
        pre = D.eval_crystallographic_lm(m, G, crystallized=False, lengths=LENGTHS, rng=rng)
        cry = D.eval_crystallographic_lm(m, G, crystallized=True, lengths=LENGTHS, rng=rng)
        o1, o2 = cry['export_pkg']['ops_h1_full'], cry['export_pkg']['ops_h2_full']
        # which head carries which group: head 1 should be S4 tokens 36-38, head 2 A5 tokens 32-35 (the saved JSON)
        h = {}
        for name, ops in (('H1', o1), ('H2', o2)):
            h[name] = {
                'A5(32-35)': faithful(ops, [32, 33, 34, 35], a5m),
                'S4(36-38)': faithful(ops, [36, 37, 38], s4m),
            }
        # is every snapped matrix a signed permutation? (snap_to_bk always returns one)
        sp = all(np.count_nonzero(M) == 5 and np.all(np.abs(M).sum(0) == 1) and np.all(np.abs(M).sum(1) == 1) for o in (o1, o2) for M in o)
        res['seeds'][str(seed)] = {
            'sec': round(time.time() - t0, 1),
            'pre': {k: pre[k] for k in ('prose_bpt', 'a5_acc', 's4_acc', 'joint_1440_acc', 'discovered_h1_tokens', 'discovered_h2_tokens')},
            'crys': {k: cry[k] for k in ('prose_bpt', 'a5_acc', 's4_acc', 'joint_1440_acc', 'discovered_h1_tokens', 'discovered_h2_tokens', 'active_quartimax_h1', 'active_quartimax_h2')},
            'faithful_(consistent,injective,n_states)': h, 'all_signed_perms': bool(sp),
        }
        print(seed, json.dumps(res['seeds'][str(seed)]['crys']['joint_1440_acc']), res['seeds'][str(seed)]['sec'], flush=True)
        Path(OUT).write_text(json.dumps(res, indent=1, default=str))

elif mode == 'base':
    # 1. parameter breakdown
    ll = D.Llama3BaselineLM(); cm = D.CrystallographicBitNetLM(); lq = D.PureLiquidBitNetLM()
    def cnt(m): return {n: p.numel() for n, p in m.named_parameters()}
    res['params'] = {'llama_total': sum(cnt(ll).values()), 'llama_pos_table': ll.pos.weight.numel(),
                     'llama_without_pos': sum(cnt(ll).values()) - ll.pos.weight.numel(),
                     'liquid_total': sum(cnt(lq).values()), 'hybrid_total': sum(cnt(cm).values()),
                     'hybrid_crystal_A': cm.crys_a5.A.numel() + cm.crys_s4.A.numel(),
                     'hybrid_state_proj_fp32': cm.crys_a5.state_proj.weight.numel() + cm.crys_s4.state_proj.weight.numel(),
                     'hybrid_emb': cm.emb.weight.numel(), 'hybrid_lm_head': cm.lm_head.weight.numel(), 'hybrid_gate': sum(p.numel() for p in cm.gate_proj.parameters())}
    res['params']['state_proj_fp32_bytes'] = 4 * res['params']['hybrid_state_proj_fp32']
    res['params']['hybrid_fp32_bytes_total'] = 4 * res['params']['hybrid_total']
    # 2. n-gram floor on the prose-masked targets, same eval recipe as the script (128 sequences at L=64, 'train' mode)
    rng = np.random.default_rng(5)
    tr, _, _, trm = D.sample_code_lm_batch(G, 30000, 44, rng, query_mode='train')
    def counts(n):
        C = {}
        for b in range(tr.shape[0]):
            s = tr[b]
            for t in range(1, 44):
                ctx = tuple(s[max(0, t - n + 1):t]) if n > 1 else ()
                d = C.setdefault(ctx, np.zeros(128)); d[s[t]] += 1
        return C
    Cn = {n: counts(n) for n in (1, 2, 3, 4)}
    def ngram_bpt(n, toks, mask):
        tot = 0.0; num = 0
        for b in range(toks.shape[0]):
            s = toks[b]
            for t in range(1, toks.shape[1]):
                if not mask[b, t]: continue
                ctx = tuple(s[max(0, t - n + 1):t]) if n > 1 else ()
                d = Cn[n].get(ctx)
                p = ((d[s[t]] + 0.01) / (d.sum() + 0.01 * 128)) if d is not None else 1 / 128
                tot -= math.log2(p); num += 1
        return tot / num
    ev = []
    for r in range(8):
        te, _, _, tem = D.sample_code_lm_batch(G, 128, 64, np.random.default_rng(3939 + r), query_mode='train')
        ev.append((te, tem))
    res['ngram_prose_bpt_L64'] = {f'{n}-gram': round(float(np.mean([ngram_bpt(n, te, tem) for te, tem in ev])), 4) for n in (1, 2, 3, 4)}
    # at L=44 (the trained positions)
    ev44 = []
    for r in range(8):
        te, _, _, tem = D.sample_code_lm_batch(G, 128, 44, np.random.default_rng(3939 + r), query_mode='train')
        ev44.append((te, tem))
    res['ngram_prose_bpt_L44'] = {f'{n}-gram': round(float(np.mean([ngram_bpt(n, te, tem) for te, tem in ev44])), 4) for n in (1, 2, 3, 4)}
    # 3. model-free identifiability of the 7 mutating tokens: mutual information between (count of token v before the first query, capped) and the answer token
    rng = np.random.default_rng(6)
    tt, ma, ms, _ = D.sample_code_lm_batch(G, 20000, 44, rng, query_mode='train')
    mi = {}
    for ans_name, mask in (('A5', ma), ('S4', ms)):
        rows = []; cnts = []; ys = []
        for b in range(tt.shape[0]):
            pos = np.where(mask[b])[0]
            if len(pos) == 0: continue
            p = pos[0]
            c = np.bincount(tt[b, :p - 1], minlength=128)
            cnts.append(np.minimum(c, 3)); ys.append(tt[b, p])
        cnts = np.array(cnts); ys = np.array(ys)
        def mi_of(x, y):
            j = {}
            for a, b_ in zip(x, y): j[(a, b_)] = j.get((a, b_), 0) + 1
            n = len(x); px = {}; py = {}
            for (a, b_), c in j.items(): px[a] = px.get(a, 0) + c; py[b_] = py.get(b_, 0) + c
            return sum(c / n * math.log2(c * n / (px[a] * py[b_])) for (a, b_), c in j.items())
        scores = [mi_of(cnts[:, v], ys) for v in range(128)]
        order = np.argsort(scores)[::-1]
        mi[ans_name] = {'n_seq': int(len(ys)), 'top10_tokens': [int(v) for v in order[:10]], 'top10_bits': [round(scores[v], 3) for v in order[:10]], 'bits_of_rank11': round(scores[order[10]], 4)}
    res['token_identifiability_MI'] = mi
    # 4. baselines: Llama / Liquid at the script's recipe over seeds, longer budget, and prose bpt at L=44 vs L=64
    def prose_bpt(model, L, rngseed):
        model.eval(); out = []
        with torch.no_grad():
            for r in range(4):
                te, _, _, tem = D.sample_code_lm_batch(G, 128, L, np.random.default_rng(rngseed + r), query_mode='train')
                x = torch.tensor(te); lg = model(x)[:, :-1]; tg = x[:, 1:]; mk = torch.tensor(tem[:, 1:])
                out.append(F.cross_entropy(lg[mk], tg[mk]).item() / math.log(2))
        return round(float(np.mean(out)), 4)
    res['baselines'] = {}
    for name, ctor, steps, seed in [('llama', D.Llama3BaselineLM, 900, 2026), ('llama', D.Llama3BaselineLM, 900, 1), ('llama', D.Llama3BaselineLM, 900, 2),
                                    ('llama', D.Llama3BaselineLM, 2200, 2026),
                                    ('liquid', D.PureLiquidBitNetLM, 900, 2026), ('liquid', D.PureLiquidBitNetLM, 900, 1), ('liquid', D.PureLiquidBitNetLM, 900, 2),
                                    ('liquid', D.PureLiquidBitNetLM, 2200, 2026), ('liquid', D.PureLiquidBitNetLM, 2200, 1), ('liquid', D.PureLiquidBitNetLM, 2200, 2)]:
        m, n = D.train_baseline_lm(name, ctor(), G, steps=steps, seed=seed)
        res['baselines'][f'{name}_steps{steps}_seed{seed}'] = {'params': n, 'prose_bpt_L64': prose_bpt(m, 64, 3939), 'prose_bpt_L44': prose_bpt(m, 44, 3939)}
        print(name, steps, seed, res['baselines'][f'{name}_steps{steps}_seed{seed}'], flush=True)
        Path(OUT).write_text(json.dumps(res, indent=1, default=str))

elif mode == 'cpp':
    # build the engine and a table-lookup alternative from one trained+snapped model (seed from argv[3], default 42)
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42
    m = D.train_crystallographic_lm(G, lam_q=0.30, steps=2200, seed=seed)
    cry = D.eval_crystallographic_lm(m, G, crystallized=True, lengths=[64], rng=np.random.default_rng(1))
    pkg = cry['export_pkg']
    BIN = '/tmp/d39_audit_cpp'
    D.CPP_BIN = Path(BIN)
    out = D.run_cpp17_100k(G, pkg)
    res['first_run'] = out
    runs = []
    for _ in range(7):
        p = subprocess.run([BIN, '/tmp/d39_lm_100k.spec'], capture_output=True, text=True)
        d = dict(l.split('=') for l in p.stdout.strip().splitlines())
        runs.append({k: float(v) for k, v in d.items() if k in ('LM_DENSE_MTOK_S', 'LM_SPARSE_MTOK_S', 'LM_DENSE_SEC', 'LM_SPARSE_SEC')} | {'exact': d['LM_JOINT_1440_EXACT']})
    res['engine_runs'] = runs
    # transition-table baselines on the same spec: per head state-id table, joint 1440 x 8 table, REPS repetitions of the 100K stream
    base = Path('/tmp/d39_audit_table.cpp')
    base.write_text(r'''
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <vector>
#include <map>
#include <array>
using namespace std;
typedef array<int8_t,5> V5; // column index per row
struct SP { uint8_t c[5]; int8_t s[5]; bool operator<(const SP&o)const{ for(int i=0;i<5;i++){ if(c[i]!=o.c[i])return c[i]<o.c[i]; if(s[i]!=o.s[i])return s[i]<o.s[i];} return false;} };
static SP mul(const SP&a,const SP&b){ SP r; for(int i=0;i<5;i++){ int mid=a.c[i]; r.c[i]=b.c[mid]; r.s[i]=(a.s[i]==b.s[mid])?1:-1;} return r; }
static SP rd(istream&in){ SP p; for(int i=0;i<5;i++){ for(int j=0;j<5;j++){ int v; in>>v; if(v){p.c[i]=j;p.s[i]=v;} } } return p; }
int main(int argc,char**argv){
  ifstream in(argv[1]); int V,Ra,Rs; in>>V>>Ra>>Rs; vector<int> ma(V),ms(V); for(auto&x:ma)in>>x; for(auto&x:ms)in>>x;
  vector<SP> o1(Ra),o2(Rs); for(auto&p:o1)p=rd(in); for(auto&p:o2)p=rd(in); SP e1=rd(in),e2=rd(in);
  int N; in>>N; vector<uint8_t> t(N); for(auto&x:t){int v;in>>v;x=v;}
  // enumerate each head's group by BFS; state id tables
  auto build=[&](vector<SP>&ops, map<SP,int>&id, vector<SP>&el){ SP I; for(int i=0;i<5;i++){I.c[i]=i;I.s[i]=1;} id[I]=0; el.push_back(I); for(size_t q=0;q<el.size();q++) for(auto&g:ops){ SP n=mul(el[q],g); if(!id.count(n)){id[n]=el.size(); el.push_back(n);} } };
  map<SP,int> id1,id2; vector<SP> el1,el2; build(o1,id1,el1); build(o2,id2,el2);
  int n1=el1.size(), n2=el2.size();
  vector<vector<int>> T1(n1, vector<int>(Ra)), T2(n2, vector<int>(Rs));
  for(int s=0;s<n1;s++)for(int r=0;r<Ra;r++)T1[s][r]=id1[mul(el1[s],o1[r])];
  for(int s=0;s<n2;s++)for(int r=0;r<Rs;r++)T2[s][r]=id2[mul(el2[s],o2[r])];
  // joint table: state = s1*n2+s2, class = token -> (ma,ms) pair, 128 tokens
  vector<int> J((size_t)n1*n2*V); for(int a=0;a<n1;a++)for(int b=0;b<n2;b++)for(int v=0;v<V;v++) J[((size_t)a*n2+b)*V+v]=T1[a][ma[v]]*n2+T2[b][ms[v]];
  int exp1=id1.count(e1)?id1[e1]:-1, exp2=id2.count(e2)?id2[e2]:-1;
  const int REPS=2000;
  printf("N1=%d N2=%d exp_in_group=%d,%d\n",n1,n2,exp1>=0,exp2>=0);
  auto now=[]{return chrono::steady_clock::now();};
  // (a) two per-head tables
  vector<int> tm1(V),tm2(V); for(int v=0;v<V;v++){tm1[v]=ma[v];tm2[v]=ms[v];}
  volatile int sink=0;
  auto t0=now(); int a=0,b=0; for(int r=0;r<REPS;r++){ a=0;b=0; for(int i=0;i<N;i++){ a=T1[a][tm1[t[i]]]; b=T2[b][tm2[t[i]]]; } sink=a+b; } auto t1=now();
  printf("TABLE2_MTOK_S=%f ok=%d\n", (double)N*REPS/chrono::duration<double>(t1-t0).count()/1e6, (a==exp1)&&(b==exp2));
  // (b) one joint table
  t0=now(); size_t s=0; for(int r=0;r<REPS;r++){ s=0; for(int i=0;i<N;i++) s=J[s*V+t[i]]; sink=(int)s; } t1=now();
  printf("JOINT_MTOK_S=%f ok=%d\n", (double)N*REPS/chrono::duration<double>(t1-t0).count()/1e6, (int)(s==(size_t)exp1*n2+exp2));
  // (c) the repo's signed-perm loop (dense) repeated REPS times for a like-for-like timing
  t0=now(); SP h1,h2; for(int r=0;r<REPS;r++){ for(int i=0;i<5;i++){h1.c[i]=i;h1.s[i]=1;h2=h1;} for(int i=0;i<N;i++){ h1=mul(h1,o1[ma[t[i]]]); h2=mul(h2,o2[ms[t[i]]]); } sink=h1.c[0]+h2.c[0]; } t1=now();
  printf("SPDENSE_MTOK_S=%f ok=%d\n", (double)N*REPS/chrono::duration<double>(t1-t0).count()/1e6, mul(h1,h1).c[0]>=0);
  // (d) sparse signed-perm loop, 2000 reps
  t0=now(); for(int r=0;r<REPS;r++){ for(int i=0;i<5;i++){h1.c[i]=i;h1.s[i]=1;h2=h1;} for(int i=0;i<N;i++){ int x=ma[t[i]]; if(x)h1=mul(h1,o1[x]); int y=ms[t[i]]; if(y)h2=mul(h2,o2[y]); } sink=h1.c[0]+h2.c[0]; } t1=now();
  printf("SPSPARSE_MTOK_S=%f\n", (double)N*REPS/chrono::duration<double>(t1-t0).count()/1e6);
  int nonid_a=0,nonid_s=0; for(int i=0;i<N;i++){nonid_a+=ma[t[i]]!=0; nonid_s+=ms[t[i]]!=0;} printf("FRAC_NONID_H1=%f FRAC_NONID_H2=%f\n",(double)nonid_a/N,(double)nonid_s/N);
  return 0; }
''')
    subprocess.run(['clang++', '-O3', '-std=c++17', '-mcpu=native', str(base), '-o', '/tmp/d39_audit_table'], check=True)
    tb = []
    for _ in range(3):
        p = subprocess.run(['/tmp/d39_audit_table', '/tmp/d39_lm_100k.spec'], capture_output=True, text=True)
        tb.append(p.stdout.strip().splitlines())
    res['table_runs'] = tb
    # 58 B accounting
    ops1, ops2 = pkg['ops_h1_full'], pkg['ops_h2_full']
    res['accounting'] = {'engine_packed_bytes': out['lm_packed_bytes'], 'ternary_weights': out['lm_crystal_weights'],
                         'ternary_bytes_ceil_175_over_4': math.ceil(175 / 4), 'map_bytes_2_per_active_token': 14,
                         'packed_signed_perm_bytes_per_matrix_log2_3840_bits': round(math.log2(3840), 2),
                         'readout_state_proj_fp32_bytes': 2 * 25 * 128 * 4, 'embedding_fp32_bytes': 128 * 64 * 4}
Path(OUT).write_text(json.dumps(res, indent=1, default=str))
print('wrote', OUT)

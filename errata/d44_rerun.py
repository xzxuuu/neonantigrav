"""Re-check #44's claims on this Mac (ERRATA E766-).
   python3 -I errata/d44_rerun.py static OUT.json            # verifier tests, bounds, accounting, bytes, per-query catch rate
   python3 -I errata/d44_rerun.py grind SEED OUT.json         # grind a far-from-code word through fri_verify (one success)
   python3 -I errata/d44_rerun.py cpp OUT.json SCRATCHDIR     # compile + run the C++ benchmark x7, parity with python
"""
import sys, json, time, math, subprocess, hashlib, random
from pathlib import Path
sys.path.insert(0, 'research')
import zk_bitnet_stark_discovery as Z
P, G = Z.P, Z.G
mode = sys.argv[1]


def f4_quotient(tamper=False, seed=0, T=256):
    POS, NEG = Z.INV2, P - Z.INV2
    M0 = [[NEG]*4, [POS, NEG, NEG, POS], [POS, POS, NEG, NEG], [POS, NEG, POS, NEG]]
    M1 = [[0, P-1, 0, 0], [1, 0, 0, 0], [0, 0, 0, P-1], [0, 0, 1, 0]]
    return Z.build_tape_trace_quotient(M0, M1, [101, 203, 307, 409], T=T, blowup=8, tamper=tamper, seed=seed)[0]


if mode == 'static':
    out = {}
    q_h = f4_quotient(); q_t = f4_quotient(True)
    ph = Z.fri_prove_with_wavelet_telemetry(q_h, 8, 43)
    pt = Z.fri_prove_with_wavelet_telemetry(q_t, 8, 43)
    out['honest_accept'] = Z.fri_verify(ph); out['tamper_accept'] = Z.fri_verify(pt)
    # (1) which check rejects the forged proof? zero queries, no fold check at all
    import copy
    p0 = copy.deepcopy(pt); p0['queries'] = []
    out['forged_accepted_with_final_const_only_check'] = Z.fri_verify(p0)  # final layer not constant -> still rejected
    pt_final_const = len(set(pt['final_layer'])) == 1
    out['forged_final_layer_constant'] = pt_final_const
    # per-query catch rate of the forged (honestly folded) proof: verify each query alone
    pf1 = copy.deepcopy(pt); pf1['final_layer'] = [0]*8; pf1['roots'][-1] = Z.MerkleTree([0]*8).root
    # simulate: verify query paths of the forged proof one at a time (final-layer check bypassed by checking queries only)
    def one_query_ok(pf, q):
        pp = copy.deepcopy(pf); pp['queries'] = [pf['queries'][q]]
        # replay transcript to the query index of query number q: transcript must absorb earlier indices, so call verifier on prefix
        pp['queries'] = pf['queries'][:q+1]
        return pp
    # only the final-layer check fails: replace final layer by a constant and root: queries (checked vs earlier roots) stay valid except the last round's y_next
    ok_q = 0
    tr_proof = copy.deepcopy(pt)
    # query round checks: Merkle paths and fold equation only (reimplement the loop, no final check)
    tr = Z.Transcript(); tr.absorb(tr_proof['roots'][0]); betas = []
    for r in range(tr_proof['n_rounds']):
        betas.append(tr.squeeze_field()); tr.absorb(tr_proof['roots'][r+1])
    for q_steps in tr_proof['queries']:
        idx = tr.squeeze_index(tr_proof['n0'] >> 1); cur_m = tr_proof['n0']; g = G; good = True
        for r in range(tr_proof['n_rounds']):
            half = cur_m >> 1; i0 = idx % half; i1 = i0 + half; st = q_steps[r]
            a = ((st['y_pos'] + st['y_neg']) * Z.INV2) % P; d = ((st['y_pos'] - st['y_neg']) * Z.INV2) % P
            x = (g * pow(pow(G, (P-1)//cur_m, P), i0, P)) % P
            if (a + betas[r] * ((Z.f_inv(x) * d) % P)) % P != st['y_next']: good = False
            if not Z.MerkleTree.verify(tr_proof['roots'][r], cur_m, i0, st['y_pos'], st['p_pos']): good = False
            g = (g*g) % P; cur_m = half; idx = i0
        ok_q += good
    out['forged_proof_queries_passing'] = [ok_q, len(tr_proof['queries'])]
    out['forged_final_layer_distinct'] = len(set(pt['final_layer']))
    # (2) verifier takes everything from the proof: 0 queries, prover-chosen blowup
    rnd = random.Random(1)
    n0 = 2048
    far = [rnd.randrange(P) for _ in range(n0)]
    deg_far = Z.poly_degree_from_coset(far)
    roots = [Z.MerkleTree(far).root] + [hashlib.sha256(bytes([i])).digest() for i in range(7)]
    fin = [12345]*8; roots.append(Z.MerkleTree(fin).root)
    fake = dict(n0=n0, blowup=8, n_rounds=8, roots=roots, final_layer=fin, queries=[], wavelet_scales=[])
    out['zero_query_fake_proof'] = dict(layer0_degree=deg_far, accepted=Z.fri_verify(fake), queries=0,
                                       intermediate_layers_committed='random hashes, no data behind them')
    # n0 = 8: nothing to check
    fin2 = [7]*8
    out['n0_8_proof'] = Z.fri_verify(dict(n0=8, blowup=8, n_rounds=0, roots=[Z.MerkleTree(fin2).root], final_layer=fin2, queries=[], wavelet_scales=[]))
    # with 43 queries the honest-folding cheat needs the grinding below; verify the all-zero vector too
    out['all_zero_accept'] = Z.fri_verify(Z.fri_prove_with_wavelet_telemetry([0]*2048, 8, 43))
    # (3) soundness formulas
    rho = 1/8; q = 43
    out['bits'] = dict(conjectured_delta_1_minus_rho=q*math.log2(1/rho),
                       johnson_delta_1_minus_sqrt_rho=q*-math.log2(math.sqrt(rho)),
                       unique_decoding_delta=q*-math.log2(1-(1-rho)/2) ,
                       field_log2=math.log2(P), challenge_space_bits_per_fold=math.log2(P-1),
                       n_over_field_bits=-math.log2(2048/P))
    out['bits']['johnson_delta_1_minus_sqrt_rho'] = q*-math.log2(1-(1-math.sqrt(rho)))
    # (4) constraint accounting
    M = K = 128
    out['constraints'] = dict(fp32=M*K*1024, int8=M*K*32, ternary=M*5, ratio_fp32=M*K*1024/(M*5), ratio_int8=M*K*32/(M*5),
                              proof_actual_transition_constraints_per_row=17+1, proof_actual_rows=128, proof_state_width=17,
                              layer_proved='16x16 recurrent cell, 17x17 matrices, T=128; no 128x128 layer, no ReLU, no activation')
    # (5) proof bytes formula T=256
    def proof_bytes(n0, nq=43, blowup=8):
        rounds = int(math.log2(n0 // blowup)); b = (rounds+1)*32 + blowup*4
        m = n0; per = 0
        for r in range(rounds):
            half = m >> 1; per += 12 + (2*int(math.log2(m)) + int(math.log2(half))) * 32; m = half
        return b + nq*per
    out['proof_bytes_formula_T256'] = proof_bytes(2048)
    out['proof_bytes_python_len'] = None
    # (6) timing in python: quotient build vs FRI
    t = time.perf_counter(); qq = f4_quotient(); tq = (time.perf_counter()-t)*1000
    t = time.perf_counter(); Z.fri_prove_with_wavelet_telemetry(qq, 8, 43); tf = (time.perf_counter()-t)*1000
    out['python_ms'] = dict(quotient_build=tq, fri_with_telemetry=tf)
    # (7) honest quotient degree for different seeds
    out['degrees_100_seeds'] = sorted(set(Z.poly_degree_from_coset(f4_quotient(seed=s)) for s in range(10)))
    # (8) wavelet scales depend only on the degree of layer 0: random deg-255 poly
    rng = random.Random(5); coef = [rng.randrange(P) for _ in range(256)]
    f = Z.coset_eval(coef, 2048); pr = Z.fri_prove_with_wavelet_telemetry(f, 8, 43)
    out['random_deg255'] = dict(accepted=Z.fri_verify(pr), degs=[s['poly_deg'] for s in pr['wavelet_scales']],
                                detail_nonzero=[s['haar_detail_nonzero_frac'] for s in pr['wavelet_scales']],
                                saved_degs_honest=[255,127,63,31,15,7,3,1,0])
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)[:3000])

elif mode == 'grind':
    seed = int(sys.argv[2]); rnd = random.Random(seed)
    n0 = 2048; half = n0 >> 1
    omega = pow(G, (P-1)//n0, P)
    xs = []; x = G
    for k in range(half):
        xs.append(x); x = (x*omega) % P
    r_k = [rnd.randrange(1, P) for _ in range(half)]
    t0 = time.time(); tries = 0
    while True:
        tries += 1
        b0 = rnd.randrange(1, P)           # guess for the first folding challenge
        e = [0]*n0
        for k in range(half):
            e[k] = (xs[k] - b0) * r_k[k] % P
            e[k+half] = (-(xs[k] + b0)) * r_k[k] % P
        root = Z.MerkleTree(e).root
        tr = Z.Transcript(); tr.absorb(root)
        if tr.squeeze_field() == b0:
            break
    pf = Z.fri_prove_with_wavelet_telemetry(e, 8, 43)
    res = dict(seed=seed, tries=tries, seconds=time.time()-t0, accepted=Z.fri_verify(pf), queries=len(pf['queries']),
               layer0_degree=Z.poly_degree_from_coset(e), layer1_all_zero=all(v == 0 for v in pf['wavelet_scales'] and [0]) )
    # layer 1 is the fold of layer 0: the second root is the root of an all-zero vector?
    res['layer1_is_zero'] = pf['roots'][1] == Z.MerkleTree([0]*half).root
    Path(sys.argv[3]).write_text(json.dumps(res)); print(res)

elif mode == 'cpp':
    scr = Path(sys.argv[3]); scr.mkdir(exist_ok=True, parents=True)
    exe = scr / 'zk44'
    subprocess.run(['clang++', '-O3', '-std=c++17', '-mcpu=native', 'research/zk_bitnet_stark_cpu.cpp', '-o', str(exe)], check=True)
    q = f4_quotient(); par = scr / 'par.txt'
    par.write_text(f"{len(q)} 8 43\n" + ' '.join(map(str, q)) + '\n')
    pf = Z.fri_prove_with_wavelet_telemetry(q, 8, 43)
    runs = []
    for i in range(7):
        o = subprocess.run([str(exe), str(par)], capture_output=True, text=True).stdout
        d = {'raw': o}
        sc = {}
        for line in o.splitlines():
            t = line.split()
            if t[0] == 'SCALE': sc[int(t[2])] = dict(prove_ms=float(t[6]), verify_us=float(t[8]), bytes=int(t[10]))
            if t[0] == 'NTT_4096': d['ntt'] = (float(t[2]), float(t[4]))
            if t[0] == 'PARITY_ROOT0': d['root0_match'] = t[1] == pf['roots'][0].hex()
            if t[0] == 'PARITY_ROOTF': d['rootf_match'] = t[1] == pf['roots'][-1].hex()
            if t[0] == 'SOUNDNESS_100': d['sound'] = (int(t[2]), int(t[4]))
            if t[0] == 'PARITY_FINAL': d['bytes256'] = int(t[5])
        d['scale'] = sc; d.pop('raw'); runs.append(d)
    Path(sys.argv[2]).write_text(json.dumps(runs, indent=1)); print(json.dumps(runs)[:1500])

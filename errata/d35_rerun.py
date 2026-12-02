"""Re-check #35's headline numbers on this Mac (ERRATA E683-).
   python3 -I errata/d35_rerun.py timing OUT.json        # no training: kernel timing + multiply count + archive-vs-engine weights
   python3 -I errata/d35_rerun.py full OUT.json [seed]   # retrain the 3.90M / 1.85M ternary nets and an FP32 twin at the seed, coded runs

timing: builds research/fx2_cmix_bitnet_odot_codec.cpp and #30's research/cartan_so_int8_cpu.cpp, exports RANDOM-weight models of the shapes
  the card times (3.90M d=256/6L, 1.85M d=192/5L; timing does not depend on the weight values), runs TL1, SDOT2B and #30's INT8 SDOT engine
  7 times each interleaved, and counts multiplies per token by kind (ternary BitLinear accumulate vs INT8 head vdot vs fp32 mul/fma).
full: trains the nets with research/fx2_cmix_bitnet_odot_discovery.py's own train_bitnet_enwik8 (1000 steps, B=32, T=128, 30 MB of fx chunks)
  at the given seed (the script fixes 42), plus an FP32 (ternary=False) twin of the 3.90M net with the same recipe, then: bench_kernels
  tok/s, cold/warm10m static + online_fw coded sizes with every decoded byte compared, archive-reconstructed weights (INT8 embedding,
  fp16 norms/biases, as the 861.7 KB archive stores them) vs the FP32 weights the engine really loads, FP32 twin static standalone/coded.
"""
import sys, json, subprocess, re, math, time, lzma, hashlib
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, 'research')
torch.set_num_threads(1)
mode = sys.argv[1]; OUT = sys.argv[2]
import fx2_cmix_bitnet_odot_discovery as M
from bitnet_odot_discovery import BitLM, export_bitnet_bin
B35 = Path('/tmp/d35_audit_codec')
subprocess.run(['clang++', '-O3', '-std=c++17', '-mcpu=native', '-fno-math-errno', str(M.CPP_SRC), '-o', str(B35)], check=True)
def run(a): return subprocess.check_output([str(B35)] + [str(x) for x in a]).decode().strip()
out = {}

def bench(w, toks, kern, nb):
    return float(re.search(r'TOK_S=([0-9.]+)', run(['bench_kernels', w, toks, 32, nb, kern])).group(1))

if mode == 'timing':
    from hutter_prize_feasibility_discovery import HutterLM
    from tricennial_neon_int8_bench import export_model_bin, parse_cpp_out
    B30 = Path('/tmp/d30_audit_cartan')
    subprocess.run(['clang++', '-O3', '-std=c++17', '-mcpu=native', '-fno-math-errno', 'research/cartan_so_int8_cpu.cpp', '-o', str(B30)], check=True)
    tp = Path('/tmp/d35_audit_toks.bin'); tp.write_bytes(np.random.default_rng(42).integers(0, 256, size=20000, dtype=np.uint8).tobytes())
    t30 = Path('/tmp/d35_audit_toks30.bin'); t30.write_bytes(np.random.default_rng(42).integers(0, 1024, size=64, dtype=np.int32).tobytes())
    for label, d, L, ds, nb in [('3.90M', 256, 6, 64, 8192), ('1.85M', 192, 5, 48, 12000)]:
        torch.manual_seed(42)
        m = BitLM(['so16'] * L, 'pure_odot', True, vocab=256, d=d, k=16, ds=ds, tie=True).cpu().eval()
        w = f'/tmp/d35_audit_rand_{label}.bin'; export_bitnet_bin(m, Path(w))
        r = {'tl1': [], 'sdot2b': [], 'd30_int8_sdot': []}
        if label == '3.90M':
            torch.manual_seed(42); m30 = HutterLM('so16', vocab=1024, d=256, n_layers=6).cpu().eval()
            w30 = Path('/tmp/d35_audit_d30.bin'); export_model_bin(m30, w30)
        for _ in range(7):
            r['tl1'].append(bench(w, str(tp), 'tl1', nb)); r['sdot2b'].append(bench(w, str(tp), 'sdot2b', nb))
            if label == '3.90M':
                r['d30_int8_sdot'].append(parse_cpp_out(subprocess.check_output([str(B30), str(w30), str(t30), '400', '4000', 'int8']).decode())['tok_per_sec'])
        out[f'timing_{label}'] = r
        print(label, {k: (min(v), float(np.median(v)), max(v)) for k, v in r.items() if v}, flush=True)
    # multiplies per token by kind, d=256/6L/ds=64 (hd = wu.out_f)
    def macs(d, L, ds, hd, vocab=256):
        per_layer = {'ternary_attn': (3 * ds + 3 * ds) * d + ds * d, 'ternary_mlp': 3 * hd * d}
        tern = L * sum(per_layer.values())
        return {'ternary_block_macs': tern, 'int8_head_vdot_macs': vocab * d}
    for label, d, L, ds, hd in [('3.90M', 256, 6, 64, 683), ('1.85M', 192, 5, 48, 512)]:
        torch.manual_seed(42)
        m = BitLM(['so16'] * L, 'pure_odot', True, vocab=256, d=d, k=16, ds=ds, tie=True)
        n_t = sum(mm.out_f * mm.in_f for mm in m.modules() if mm.__class__.__name__ == 'BitLinear')
        out[f'macs_{label}'] = {'ternary_block_macs_actual': n_t, 'int8_head_vdot_macs': 256 * d,
                                'head_share_of_macs_pct': round(100 * 256 * d / (n_t + 256 * d), 2)}
        print(label, out[f'macs_{label}'])
    json.dump(out, open(OUT, 'w'), indent=1); sys.exit(0)

# ---------------- full ----------------
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
raw = M.ENWIK8_100M.read_bytes()
fit = raw[0:4_000_000] + raw[30_000_000:34_000_000] + raw[60_000_000:64_000_000]
fx = M.FxV2Codec.fit(fit)
tr_fx = b''.join(fx.encode(raw[s:s + 5_000_000]) for s in (0, 15_000_000, 30_000_000, 45_000_000, 60_000_000, 75_000_000))
warm_fx = fx.encode(raw[85_000_000:95_000_000]); te = raw[95_000_000:95_200_000]; te_fx = fx.encode(te)
tr = np.frombuffer(tr_fx, dtype=np.uint8).astype(np.int64)
P = lambda n: Path(f'/tmp/d35_audit_{n}'); P('te.fx').write_bytes(te_fx); P('warm.fx').write_bytes(warm_fx)
bpc = lambda nb: round(8.0 * nb / len(te), 4)
out['seed'] = seed

import torch.nn.functional as F
from hutter_prize_feasibility_discovery import HybridMuon, DEV
from fx_cmix_so16_discovery import eval_neural_logprobs
def train(d, L, ds, ternary, steps=1000):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = BitLM(['so16'] * L, 'pure_odot', ternary, vocab=256, d=d, k=16, ds=ds, tie=True).to(DEV)
    opt = HybridMuon(m, muon_lr=0.022, adam_lr=3.0e-3, wd=0.02); Bn, T = 32, 128; t0 = time.perf_counter()
    for st in range(1, steps + 1):
        mult = (st / 40.0) if st <= 40 else (0.08 + 0.46 * (1.0 + math.cos(math.pi * (st - 40) / (steps - 40))))
        opt.set_mult(mult); ix = rng.integers(0, len(tr) - T - 1, size=Bn)
        x = torch.tensor(np.stack([tr[i:i + T] for i in ix]), dtype=torch.long, device=DEV)
        y = torch.tensor(np.stack([tr[i + 1:i + T + 1] for i in ix]), dtype=torch.long, device=DEV)
        opt.zero_grad(); F.cross_entropy(m(x).view(-1, 256), y.view(-1)).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return m, round(time.perf_counter() - t0, 1)

def coded(w, mname):
    r = {}
    for sl, warm in (('cold', []), ('warm10m', [P('warm.fx')])):
        q = {}
        for md in ('static', 'online_fw'):
            o = run(['encode_bitnet', w, P('te.fx'), P('n.cso'), md, 'tl1'] + warm)
            nn = float(re.search(r'NN_BITS=([0-9.]+)', o).group(1)); decs = []
            for _ in range(3 if sl == 'warm10m' else 1):
                t0 = time.perf_counter()
                od = run(['decode_bitnet', w, P('n.cso'), P('n.dec'), md, 'tl1'] + warm); wall = time.perf_counter() - t0
                decs.append((float(re.search(r'SEC=([0-9.]+)', od).group(1)), round(wall, 2)))
            ok = fx.decode(P('n.dec').read_bytes()) == te
            q[md] = {'cso': P('n.cso').stat().st_size, 'bpc': bpc(P('n.cso').stat().st_size), 'standalone_bpc': round(nn / len(te), 4),
                     'sha_ok_all_bytes': ok, 'dec_sec_and_wall': decs}
        r[sl] = q
    return r

t_all = time.perf_counter()
for label, d, L, ds in (('b39', 256, 6, 64), ('b18', 192, 5, 48)):
    m, ts = train(d, L, ds, True); w = P(f'{label}_s{seed}.bin'); export_bitnet_bin(m, w)
    r = {'train_sec': ts, 'archive': M.measure_real_archive_bytes(m)}
    tp = P('te.fx')
    r['bench_tok_s'] = {k: [bench(str(w), str(tp), k, 8192 if d == 256 else 12000) for _ in range(5)] for k in ('tl1', 'sdot2b')}
    r['coded'] = coded(str(w), label)
    if label == 'b39':
        m.kind = 'llama3'; fxn = np.frombuffer(te_fx, dtype=np.uint8).astype(np.int64)
        lp = eval_neural_logprobs(m, fxn); P('tern.lp').write_bytes(lp.astype(np.float32).tobytes())
        r['windowed128_standalone_bpc'] = round(float(-np.sum(lp[np.arange(len(fxn)), fxn]) / math.log(2.0)) / len(te), 4)
        for sl, warm in (('cold', []), ('warm10m', [P('warm.fx')])):
            run(['encode_ext', P('te.fx'), P('tern.lp'), P('x.cso')] + warm); r[f'windowed128_{sl}_static_mixed_bpc'] = bpc(P('x.cso').stat().st_size)
    # archive-reconstructed weights: INT8 per-row embedding, fp16 norms and biases (what the 861.7 KB archive stores)
    mm = m.cpu().eval()
    with torch.no_grad():
        tok = mm.tok.weight.float().numpy(); amax = np.abs(tok).max(1, keepdims=True); sc = np.where(amax > 1e-12, amax / 127.0, 1.0)
        mm.tok.weight.copy_(torch.from_numpy((np.clip(np.rint(tok / sc), -127, 127) * sc.astype(np.float16).astype(np.float32)).astype(np.float32)))
        for n_, p in mm.named_parameters():
            if 'n1' in n_ or 'n2' in n_ or 'nf' in n_ or n_.endswith('bias'):
                p.copy_(p.half().float())
    wr = P(f'{label}_s{seed}_recon.bin'); export_bitnet_bin(mm, wr)
    rr = {}
    for md in ('online_fw',):
        o = run(['encode_bitnet', str(wr), P('te.fx'), P('r.cso'), md, 'tl1', P('warm.fx')])
        rr = {'cso': P('r.cso').stat().st_size, 'bpc': bpc(P('r.cso').stat().st_size)}
        run(['decode_bitnet', str(wr), P('r.cso'), P('r.dec'), md, 'tl1', P('warm.fx')]); rr['sha_ok_all_bytes'] = fx.decode(P('r.dec').read_bytes()) == te
    r['archive_reconstructed_warm_online'] = rr
    out[label] = r; print(label, json.dumps(r), flush=True); json.dump(out, open(OUT, 'w'), indent=1)
    del m, mm
# FP32 twin of the 3.90M net, same recipe, static, windowed-128 evaluation of BOTH twins (eval_neural_logprobs treats a non-Hutter model as stateless)
mf, tf = train(256, 6, 64, False)
res = {'fp32_train_sec': tf}
fxn = np.frombuffer(te_fx, dtype=np.uint8).astype(np.int64)
for tag, mdl in (('fp32', mf),):
    mdl.kind = 'llama3'
    lp = eval_neural_logprobs(mdl, fxn); P(f'{tag}.lp').write_bytes(lp.astype(np.float32).tobytes())
    res[f'{tag}_windowed128_standalone_bpc'] = round(float(-np.sum(lp[np.arange(len(fxn)), fxn]) / math.log(2.0)) / len(te), 4)
    for sl, warm in (('cold', []), ('warm10m', [P('warm.fx')])):
        run(['encode_ext', P('te.fx'), P(f'{tag}.lp'), P('x.cso')] + warm); res[f'{tag}_{sl}_static_mixed_bpc'] = bpc(P('x.cso').stat().st_size)
out['fp32_twin'] = res; out['total_sec'] = round(time.perf_counter() - t_all, 1)
print(json.dumps(res), flush=True); json.dump(out, open(OUT, 'w'), indent=1)

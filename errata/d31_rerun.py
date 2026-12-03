"""Re-check #31's headline numbers on this Mac (ERRATA E650-E657).  python3 -I errata/d31_rerun.py OUT.json [seed ...]

(1) classical baselines cold vs primed with the same text the method sees (zlib/bz2/lzma on the 50,000- and 100,000-byte slices
    raw[1.9M:1.95M] / raw[1.9M:2.0M] of enwik2m.bin, primed with the preceding 100 KB / 400 KB / 1.9 MB raw);
(2) the codec: compiled as the script does, cold 50 KB decode SHA-256 over all bytes, decode timing 5 x, and timing on a larger
    (training-prefix) fx stream, and the fx-lite Python decode time that the 87.7 KB/s leaves out;
(3) for each seed: retrain both d=160/4L nets as the script does (420 steps) with that seed, static-score the 50 KB slice,
    encode with the C++ mixer (encode_ext for Llama-3, NEON INT8 encode+decode for SO(16)).
"""
import sys, json, subprocess, re, hashlib, math, time, bz2, lzma, zlib, importlib.util
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, 'research')
import fx_cmix_so16_discovery as D
from fx_cmix_so16_discovery import FxLiteCodec
from hutter_prize_feasibility_discovery import ENWIK_PATH
from tricennial_neon_int8_bench import export_model_bin
from hutter_prize_feasibility_discovery import HutterLM, HybridMuon
import torch.nn.functional as F

out = {}
raw = ENWIK_PATH.read_bytes()
te50, te100 = raw[1_900_000:1_950_000], raw[1_900_000:2_000_000]

def bpc(n_bytes, n): return round(8.0 * n_bytes / n, 4)
def cold(b): return {'gzip': bpc(len(zlib.compress(b, 9)), len(b)), 'bzip2': bpc(len(bz2.compress(b, 9)), len(b)), 'lzma': bpc(len(lzma.compress(b, preset=9)), len(b))}
def primed(prefix, b):
    c = zlib.compressobj(9, zlib.DEFLATED, 15, 9, zlib.Z_DEFAULT_STRATEGY, zdict=prefix[-32768:])
    gz = len(c.compress(b) + c.flush())
    return {'gzip(32K dict)': bpc(gz, len(b)),
            'bzip2': bpc(len(bz2.compress(prefix + b, 9)) - len(bz2.compress(prefix, 9)), len(b)),
            'lzma': bpc(len(lzma.compress(prefix + b, preset=9)) - len(lzma.compress(prefix, preset=9)), len(b))}
out['classical'] = {}
for name, sl, tag in (('50KB', te50, 50), ('100KB', te100, 100)):
    out['classical'][name] = {'cold': cold(sl)}
    for pl in (100_000, 400_000, 1_900_000):
        out['classical'][name][f'primed_{pl//1000}KB'] = primed(raw[1_900_000 - pl:1_900_000], sl)
print(json.dumps(out['classical'], indent=1), flush=True)

BIN = D.BIN_PATH = Path('/tmp/d31_audit_codec')
subprocess.run(['clang++', '-O3', '-std=c++17', '-mcpu=native', '-fno-math-errno', str(D.CPP_SRC), '-o', str(BIN)], check=True)
tr_raw = raw[:1_900_000]
fx = FxLiteCodec.fit(tr_raw); tr_fx = fx.encode(tr_raw)
te50_fx = fx.encode(te50); te100_fx = fx.encode(te100)
t0 = time.perf_counter(); fx.decode(tr_fx); dt = time.perf_counter() - t0
out['fxlite_python_decode'] = {'fx_bytes': len(tr_fx), 'raw_bytes': len(tr_raw), 'sec': round(dt, 3), 'raw_kb_s': round(len(tr_raw) / dt / 1024, 1),
                               'dict_lzma_bytes': fx.dict_lzma_bytes(), 'te50_fx_bytes': len(te50_fx)}
print(out['fxlite_python_decode'], flush=True)
P = lambda n: Path(f'/tmp/d31_audit_{n}')
P('te50.fx').write_bytes(te50_fx); P('te100.fx').write_bytes(te100_fx); P('warm.fx').write_bytes(tr_fx[-300_000:]); P('big.fx').write_bytes(tr_fx[:1_000_000])
def run(args): return subprocess.check_output([str(BIN)] + [str(a) for a in args]).decode().strip()

# stat-only codec: size and timing, cold 50KB, warm 100KB
res = {}
for nm, fxp, rawb, warm in (('cold50', P('te50.fx'), te50, []), ('warm100', P('te100.fx'), te100, [P('warm.fx')])):
    run(['encode_stat', fxp, P(nm + '.cso')] + warm)
    o = run(['decode_stat', P(nm + '.cso'), P(nm + '.dec')] + warm)
    ok = fx.decode(P(nm + '.dec').read_bytes()) == rawb
    res['stat_' + nm] = {'cso': P(nm + '.cso').stat().st_size, 'bpc': bpc(P(nm + '.cso').stat().st_size, len(rawb)), 'sha_ok': ok, 'out': o}
out['stat'] = res; print(res, flush=True)

def train(kind, seed, steps=420, d=160, L=4):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = HutterLM(kind, vocab=256, d=d, n_layers=L, looped=False).to(D.DEV)
    mlr = 0.01 if kind == 'llama3' else 0.018; alr = 1.8e-3 if kind == 'llama3' else 2.5e-3
    opt = HybridMuon(m, muon_lr=mlr, adam_lr=alr, wd=0.03); B, T = 32, 128
    tr = np.frombuffer(tr_fx, dtype=np.uint8).astype(np.int64)
    for st in range(1, steps + 1):
        mult = (st / 25.0) if st <= 25 else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (st - 25) / (steps - 25))))
        opt.set_mult(mult)
        ix = rng.integers(0, len(tr) - T - 1, size=B)
        x = torch.tensor(np.stack([tr[i:i + T] for i in ix]), dtype=torch.long, device=D.DEV)
        y = torch.tensor(np.stack([tr[i + 1:i + T + 1] for i in ix]), dtype=torch.long, device=D.DEV)
        opt.zero_grad(); F.cross_entropy(m(x).view(-1, 256), y.view(-1)).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return m

out['seeds'] = {}
for seed in [int(s) for s in sys.argv[2:]] or [42, 1]:
    r = {}
    fxn = np.frombuffer(te50_fx, dtype=np.uint8).astype(np.int64)
    ms = {k: train(k, seed) for k in ('llama3', 'so16')}
    for k, m in ms.items():
        lp = D.eval_neural_logprobs(m, fxn)
        nll = float(-np.sum(lp[np.arange(len(fxn)), fxn]) / math.log(2.0))
        P(f'{k}.lp').write_bytes(lp.astype(np.float32).tobytes())
        run(['encode_ext', P('te50.fx'), P(f'{k}.lp'), P(f'{k}.cso')])
        r[k + '_static'] = {'cso': P(f'{k}.cso').stat().st_size, 'bpc': bpc(P(f'{k}.cso').stat().st_size, len(te50)), 'standalone_bpc': round(nll / len(te50), 4)}
    w = P(f'w{seed}.bin'); export_model_bin(ms['so16'], w)
    for mode in ('int8',):
        run(['encode_neon', w, P('te50.fx'), P('n.cso'), mode])
        decs = [float(re.search(r'SEC=([0-9.]+)', run(['decode_neon', w, P('n.cso'), P('n.dec'), mode])).group(1)) for _ in range(5)]
        ok = fx.decode(P('n.dec').read_bytes()) == te50
        r['neon_' + mode] = {'cso': P('n.cso').stat().st_size, 'bpc': bpc(P('n.cso').stat().st_size, len(te50)), 'sha_ok_all_50000_bytes': ok, 'dec_sec': decs,
                             'raw_kb_s_median': round(len(te50) / float(np.median(decs)) / 1024, 1)}
        if seed == 42 or seed == [int(s) for s in sys.argv[2:]][0] if len(sys.argv) > 2 else seed == 42:
            run(['encode_neon', w, P('big.fx'), P('big.cso'), mode])
            o = run(['decode_neon', w, P('big.cso'), P('big.dec'), mode])
            sec = float(re.search(r'SEC=([0-9.]+)', o).group(1)); okb = P('big.dec').read_bytes() == P('big.fx').read_bytes()
            r['neon_int8_1MB_fx_stream'] = {'fx_bytes': 1_000_000, 'dec_sec': sec, 'fx_kb_s': round(1_000_000 / sec / 1024, 1), 'roundtrip_ok': okb,
                                            'cso': P('big.cso').stat().st_size}
    out['seeds'][seed] = r
    print(seed, json.dumps(r, indent=1), flush=True)
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
json.dump(out, open(sys.argv[1], 'w'), indent=1)

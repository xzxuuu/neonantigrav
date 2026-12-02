"""Re-check #33's headline numbers on this Mac (ERRATA E666-).  python3 -I errata/d33_rerun.py OUT.json [seed ...]

(1) classical baselines cold vs primed with the text the method sees (200,000-byte slice raw[95.0M:95.2M] of the official enwik8,
    primed with the preceding 100 KB / 1 MB / 10 MB raw), (2) retrain the d=256, 6L Llama-3 and Pure SO(16) nets exactly as
    research/enwik8_100mb_so16_discovery.py does (1,200 steps, B=32, T=128, 30 MB of fx-encoded chunks) with the given seed
    (the script fixes 42), then for the cold and the warm-10MB slice: Llama-3 mixed (encode_ext), SO(16) static and online_fw
    (NN_BITS = the net alone, decode 3x for time, every decoded byte compared with the raw slice); (3) the Python fx-v2 decode time the
    hours leave out, and how many fx bytes the 1,200 steps sample from the 30 MB subset.
"""
import sys, json, subprocess, re, math, time, bz2, lzma, zlib, hashlib
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, 'research')
import enwik8_100mb_so16_discovery as D
from hutter_prize_feasibility_discovery import HutterLM, HybridMuon
from tricennial_neon_int8_bench import export_model_bin
from fx_cmix_so16_discovery import eval_neural_logprobs
from fx2_cmix_so16_v2_discovery import FxV2Codec

BIN = Path('/tmp/d33_audit_codec')
subprocess.run(['clang++', '-O3', '-std=c++17', '-mcpu=native', '-fno-math-errno', str(D.CPP_SRC), '-o', str(BIN)], check=True)
raw = D.ENWIK8_100M.read_bytes()
te = raw[95_000_000:95_200_000]
def bpc(nb, n): return round(8.0 * nb / n, 4)
out = {'enwik8_sha256': hashlib.sha256(raw).hexdigest(), 'enwik8_sha1': hashlib.sha1(raw).hexdigest()}
def cold(b): return {'gzip': bpc(len(zlib.compress(b, 9)), len(b)), 'bzip2': bpc(len(bz2.compress(b, 9)), len(b)), 'lzma': bpc(len(lzma.compress(b, preset=9)), len(b))}
def primed(prefix, b):
    c = zlib.compressobj(9, zlib.DEFLATED, 15, 9, zlib.Z_DEFAULT_STRATEGY, zdict=prefix[-32768:])
    gz = len(c.compress(b) + c.flush())
    return {'gzip(32K dict)': bpc(gz, len(b)),
            'bzip2': bpc(len(bz2.compress(prefix + b, 9)) - len(bz2.compress(prefix, 9)), len(b)),
            'lzma': bpc(len(lzma.compress(prefix + b, preset=9)) - len(lzma.compress(prefix, preset=9)), len(b))}
out['classical'] = {'cold': cold(te)}
for pl in (100_000, 1_000_000, 10_000_000):
    out['classical'][f'primed_{pl//1000}KB'] = primed(raw[95_000_000 - pl:95_000_000], te)
# same-size slice from the first 2 MB (the text #32 was scored on), cold: how much harder/easier is the text itself
out['classical_slice_1.9M_200KB_cold'] = cold(raw[1_900_000:2_100_000])
print(json.dumps(out['classical'], indent=1), flush=True)

sample = raw[0:4_000_000] + raw[30_000_000:34_000_000] + raw[60_000_000:64_000_000]
fx = FxV2Codec.fit(sample); out['dict_lzma'] = fx.dict_lzma_bytes()
tr_chunks = [raw[s: s + 5_000_000] for s in (0, 15_000_000, 30_000_000, 45_000_000, 60_000_000, 75_000_000)]
tr_fx = b''.join(fx.encode(c) for c in tr_chunks)
warm_raw = raw[85_000_000:95_000_000]; warm_fx = fx.encode(warm_raw); te_fx = fx.encode(te)
out['train_fx_bytes'] = len(tr_fx); out['warm_fx_bytes'] = len(warm_fx); out['te_fx_bytes'] = len(te_fx)
out['train_tokens_sampled_1200x32x128'] = 1200 * 32 * 128
out['fraction_of_subset_sampled'] = round(1200 * 32 * 128 / len(tr_fx), 3)
t0 = time.perf_counter(); fx.decode(warm_fx); dt = time.perf_counter() - t0
out['fx_python_decode_warm10MB'] = {'sec': round(dt, 2), 'raw_bytes': len(warm_raw), 'raw_kib_s': round(len(warm_raw) / dt / 1024, 1)}
P = lambda n: Path(f'/tmp/d33_audit_{n}')
P('te.fx').write_bytes(te_fx); P('warm.fx').write_bytes(warm_fx)
def run(args): return subprocess.check_output([str(BIN)] + [str(a) for a in args]).decode().strip()

def train(kind, seed, steps=1200, d=256, L=6):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = HutterLM(kind, vocab=256, d=d, n_layers=L, looped=False).to(D.DEV)
    mlr = 0.01 if kind == 'llama3' else 0.018; alr = 1.8e-3 if kind == 'llama3' else 2.5e-3
    opt = HybridMuon(m, muon_lr=mlr, adam_lr=alr, wd=0.03); B, T = 32, 128
    tr = np.frombuffer(tr_fx, dtype=np.uint8).astype(np.int64)
    for st in range(1, steps + 1):
        mult = (st / 40.0) if st <= 40 else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (st - 40) / (steps - 40))))
        opt.set_mult(mult)
        ix = rng.integers(0, len(tr) - T - 1, size=B)
        x = torch.tensor(np.stack([tr[i:i + T] for i in ix]), dtype=torch.long, device=D.DEV)
        y = torch.tensor(np.stack([tr[i + 1:i + T + 1] for i in ix]), dtype=torch.long, device=D.DEV)
        opt.zero_grad(); F.cross_entropy(m(x).view(-1, 256), y.view(-1)).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return m

out['seeds'] = {}
for seed in [int(s) for s in sys.argv[2:]] or [1]:
    r = {}; t0 = time.perf_counter()
    ms = {k: train(k, seed) for k in ('llama3', 'so16')}; r['train_sec'] = round(time.perf_counter() - t0, 1)
    w = P(f'w{seed}.bin'); export_model_bin(ms['so16'], w)
    fxn = np.frombuffer(te_fx, dtype=np.uint8).astype(np.int64)
    lp = eval_neural_logprobs(ms['llama3'], fxn); P('l3.lp').write_bytes(lp.astype(np.float32).tobytes())
    l3_alone = round(float(-np.sum(lp[np.arange(len(fxn)), fxn]) / math.log(2.0)) / len(te), 4)
    for sl, warm in (('cold', []), ('warm10m', [P('warm.fx')])):
        q = {'llama3_standalone_bpc': l3_alone}
        run(['encode_ext', P('te.fx'), P('l3.lp'), P('l3.cso')] + warm); q['llama3_mixed_bpc'] = bpc(P('l3.cso').stat().st_size, len(te))
        run(['encode_stat', P('te.fx'), P('s.cso')] + warm); q['cmix0_bpc'] = bpc(P('s.cso').stat().st_size, len(te))
        for mode in ('static', 'online_fw'):
            o = run(['encode_neon', w, P('te.fx'), P('n.cso'), mode] + warm)
            nn = float(re.search(r'NN_BITS=([0-9.]+)', o).group(1)); decs = []
            for _ in range(3 if sl == 'warm10m' else 1):
                od = run(['decode_neon', w, P('n.cso'), P('n.dec'), mode] + warm); decs.append(float(re.search(r'SEC=([0-9.]+)', od).group(1)))
            ok = fx.decode(P('n.dec').read_bytes()) == te
            q[mode] = {'cso': P('n.cso').stat().st_size, 'bpc': bpc(P('n.cso').stat().st_size, len(te)), 'standalone_bpc': round(nn / len(te), 4),
                       'sha_ok_all_bytes': ok, 'dec_sec': decs, 'raw_kib_s_median': round(len(te) / float(np.median(decs)) / 1024, 1)}
        r[sl] = q
    out['seeds'][seed] = r; print(seed, json.dumps(r, indent=1), flush=True)
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
json.dump(out, open(sys.argv[1], 'w'), indent=1)

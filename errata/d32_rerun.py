"""Re-check #32's headline numbers on this Mac (ERRATA E658-E665).  python3 -I errata/d32_rerun.py OUT.json [seed ...]

Retrains the d=192, 5L Llama-3 and Pure SO(16) nets exactly as research/fx2_cmix_so16_v2_discovery.py does (600 steps, fx-v2 stream of
raw[:1.9M]) but with the given seed (the script fixes 42), then for the 50 KB cold slice and the 100 KB warm slice (warm = last 450,000
fx bytes of the training stream replayed through the PPM/match tables) records: the C++ mixer with the Llama-3 log-probs (encode_ext),
SO(16) static and SO(16) online_fw (encode, NN_BITS = the net alone, decode 3x for time, every decoded byte compared with the raw slice).
Also a 1 MB fx-stream decode timing (static / online_fw) and the Python fx-v2 decode time the hours leave out.
Classical primed baselines are those of errata/d31_rerun.json (same slices).
"""
import sys, json, subprocess, re, math, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, 'research')
import fx2_cmix_so16_v2_discovery as D
from fx2_cmix_so16_v2_discovery import FxV2Codec
from hutter_prize_feasibility_discovery import ENWIK_PATH, HutterLM, HybridMuon
from tricennial_neon_int8_bench import export_model_bin
from fx_cmix_so16_discovery import eval_neural_logprobs

BIN = Path('/tmp/d32_audit_codec')
subprocess.run(['clang++', '-O3', '-std=c++17', '-mcpu=native', '-fno-math-errno', str(D.CPP_SRC), '-o', str(BIN)], check=True)
raw = ENWIK_PATH.read_bytes()
tr_raw, te50, te100 = raw[:1_900_000], raw[1_900_000:1_950_000], raw[1_900_000:2_000_000]
fx = FxV2Codec.fit(tr_raw); tr_fx = fx.encode(tr_raw); te50_fx = fx.encode(te50); te100_fx = fx.encode(te100)
out = {'fx_ratio_50': round(len(te50_fx) / len(te50), 4), 'fx_ratio_100': round(len(te100_fx) / len(te100), 4), 'fx_ratio_train': round(len(tr_fx) / len(tr_raw), 4),
       'warm_fx_bytes': 450_000, 'dict_lzma': fx.dict_lzma_bytes()}
t0 = time.perf_counter(); fx.decode(tr_fx); out['fx_python_decode'] = {'sec': round(time.perf_counter() - t0, 2), 'raw_bytes': len(tr_raw)}
warm_raw = fx.decode(tr_fx[-450_000:]); out['warm_raw_bytes_approx'] = len(warm_raw)
P = lambda n: Path(f'/tmp/d32_audit_{n}')
P('te50.fx').write_bytes(te50_fx); P('te100.fx').write_bytes(te100_fx); P('warm.fx').write_bytes(tr_fx[-450_000:]); P('big.fx').write_bytes(tr_fx[:1_000_000])
def run(args): return subprocess.check_output([str(BIN)] + [str(a) for a in args]).decode().strip()
def bpc(nb, n): return round(8.0 * nb / n, 4)

def train(kind, seed, steps=600, d=192, L=5):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = HutterLM(kind, vocab=256, d=d, n_layers=L, looped=False).to(D.DEV)
    mlr = 0.01 if kind == 'llama3' else 0.018; alr = 1.8e-3 if kind == 'llama3' else 2.5e-3
    opt = HybridMuon(m, muon_lr=mlr, adam_lr=alr, wd=0.03); B, T = 32, 128
    tr = np.frombuffer(tr_fx, dtype=np.uint8).astype(np.int64)
    for st in range(1, steps + 1):
        mult = (st / 30.0) if st <= 30 else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (st - 30) / (steps - 30))))
        opt.set_mult(mult)
        ix = rng.integers(0, len(tr) - T - 1, size=B)
        x = torch.tensor(np.stack([tr[i:i + T] for i in ix]), dtype=torch.long, device=D.DEV)
        y = torch.tensor(np.stack([tr[i + 1:i + T + 1] for i in ix]), dtype=torch.long, device=D.DEV)
        opt.zero_grad(); F.cross_entropy(m(x).view(-1, 256), y.view(-1)).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return m

out['seeds'] = {}
for seed in [int(s) for s in sys.argv[2:]] or [42, 1]:
    r = {}; t0 = time.perf_counter()
    ms = {k: train(k, seed) for k in ('llama3', 'so16')}; r['train_sec'] = round(time.perf_counter() - t0, 1)
    w = P(f'w{seed}.bin'); export_model_bin(ms['so16'], w)
    for sl, rawb, fxb, fxp, warm in (('cold50', te50, te50_fx, P('te50.fx'), []), ('warm100', te100, te100_fx, P('te100.fx'), [P('warm.fx')]),
                                     ('cold100', te100, te100_fx, P('te100.fx'), [])):
        q = {}
        fxn = np.frombuffer(fxb, dtype=np.uint8).astype(np.int64)
        lp = eval_neural_logprobs(ms['llama3'], fxn)
        q['llama3_standalone_bpc'] = round(float(-np.sum(lp[np.arange(len(fxn)), fxn]) / math.log(2.0)) / len(rawb), 4)
        P('l3.lp').write_bytes(lp.astype(np.float32).tobytes())
        run(['encode_ext', fxp, P('l3.lp'), P('l3.cso')] + warm)
        q['llama3_mixed_bpc'] = bpc(P('l3.cso').stat().st_size, len(rawb))
        for mode in ('static', 'online_fw'):
            o = run(['encode_neon', w, fxp, P('n.cso'), mode] + warm)
            nn = float(re.search(r'NN_BITS=([0-9.]+)', o).group(1))
            decs = []
            for _ in range(3 if sl != 'cold100' else 1):
                od = run(['decode_neon', w, P('n.cso'), P('n.dec'), mode] + warm); decs.append(float(re.search(r'SEC=([0-9.]+)', od).group(1)))
            ok = fx.decode(P('n.dec').read_bytes()) == rawb
            q[mode] = {'cso': P('n.cso').stat().st_size, 'bpc': bpc(P('n.cso').stat().st_size, len(rawb)), 'standalone_bpc': round(nn / len(rawb), 4),
                       'sha_ok_all_bytes': ok, 'dec_sec': decs, 'raw_kib_s_median': round(len(rawb) / float(np.median(decs)) / 1024, 1)}
        r[sl] = q
    if seed == [int(s) for s in sys.argv[2:]][0] if len(sys.argv) > 2 else seed == 42:
        for mode in ('static', 'online_fw'):
            run(['encode_neon', w, P('big.fx'), P('big.cso'), mode]); o = run(['decode_neon', w, P('big.cso'), P('big.dec'), mode])
            sec = float(re.search(r'SEC=([0-9.]+)', o).group(1))
            r['big_' + mode] = {'fx_bytes': 1_000_000, 'dec_sec': sec, 'fx_kib_s': round(1_000_000 / sec / 1024, 1), 'roundtrip_ok': P('big.dec').read_bytes() == P('big.fx').read_bytes(), 'cso': P('big.cso').stat().st_size}
    out['seeds'][seed] = r; print(seed, json.dumps(r, indent=1), flush=True)
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
json.dump(out, open(sys.argv[1], 'w'), indent=1)

"""Re-check #36's headline numbers on this Mac (ERRATA E693-).
   python3 -I errata/d36_rerun.py train OUT.json [seed]     # retrain #36's own v2 3.90M (T=256, 1,400 Muon steps) at the seed (script fixes 42)
   python3 -I errata/d36_rerun.py arms OUT.json W.bin [W2.bin ...]  # readout/mixer arms of #36's v2 codec on 5 slices of enwik8 (the tuned 95.0M slice + 4 later ones)
   python3 -I errata/d36_rerun.py stress OUT.json W.bin     # 1 MB slice chunked (as the card) vs unchunked encode, and the 200 KB slice alone

arms: for each 200,000-byte slice (bytes 95.0M, 96.0M, 97.0M, 98.0M, 99.0M of enwik8; warm = fx of bytes 85M..95M, as the card)
  runs static / single_fw / dual_fw x v2 / v3 mixer, plus 'dual_fast_only' = dual_fw with the slow timescale switched off (a scratch copy of the
  codec reads D36_NOSLOW), encode sizes + standalone NN bits; the dual_fw v3 arm is also decoded and every byte compared (SHA of the raw slice).
  Also the #35 codec (online_fw) on the same weights, to see whether the card's 1.8382 -> 1.7713 baseline moved by itself.
"""
import sys, json, subprocess, re, math, time, hashlib, os
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, 'research')
mode = sys.argv[1]; OUT = sys.argv[2]
import fx2_cmix_bitnet_v2_discovery as V
import fx2_cmix_bitnet_odot_discovery as M
SRC = Path('research/fx2_cmix_bitnet_v2_codec.cpp').read_text()
Path('/tmp/d36_audit_codec.cpp').write_text(SRC.replace('float lr_ws = 0.085f / (norm2 + 16.0f), lr_bs = 0.012f, dec_s = 0.99985f;',
    'float lr_ws = 0.085f / (norm2 + 16.0f), lr_bs = 0.012f, dec_s = 0.99985f; if (getenv("D36_NOSLOW")) { lr_ws = 0.0f; lr_bs = 0.0f; }'))
assert 'D36_NOSLOW' in Path('/tmp/d36_audit_codec.cpp').read_text()
C36 = '/tmp/d36_audit_codec'; C35 = '/tmp/d35_audit_codec'
subprocess.run(['clang++', '-O3', '-std=c++17', '-mcpu=native', '-fno-math-errno', '/tmp/d36_audit_codec.cpp', '-o', C36], check=True)
subprocess.run(['clang++', '-O3', '-std=c++17', '-mcpu=native', '-fno-math-errno', str(M.CPP_SRC), '-o', C35], check=True)
def run(a, env=None, c=C36):
    e = dict(os.environ); e.update(env or {})
    return subprocess.check_output([c] + [str(x) for x in a], env=e).decode().strip()
raw = V.ENWIK8_100M.read_bytes()
fit = raw[0:4_000_000] + raw[30_000_000:34_000_000] + raw[60_000_000:64_000_000]
fx = V.FxV2Codec.fit(fit)
out = {}
if mode == 'train':
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    tr_fx = b''.join(fx.encode(raw[s:s + 5_000_000]) for s in (0, 15_000_000, 30_000_000, 45_000_000, 60_000_000, 75_000_000))
    tr = np.frombuffer(tr_fx, dtype=np.uint8).astype(np.int64)
    import torch.nn.functional as F, math
    from hutter_prize_feasibility_discovery import HybridMuon, DEV
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = V.LoopedBitLM(6, 1, 256, 256, 16, 64).to(DEV); opt = HybridMuon(m, muon_lr=0.022, adam_lr=3.0e-3, wd=0.02); T, Bn, steps = 256, 16, 1400
    t0 = time.perf_counter()
    for st in range(1, steps + 1):
        mult = (st / 50.0) if st <= 50 else (0.06 + 0.47 * (1.0 + math.cos(math.pi * (st - 50) / (steps - 50))))
        opt.set_mult(mult); ix = rng.integers(0, len(tr) - T - 1, size=Bn)
        x = torch.tensor(np.stack([tr[i:i + T] for i in ix]), dtype=torch.long, device=DEV); y = torch.tensor(np.stack([tr[i + 1:i + T + 1] for i in ix]), dtype=torch.long, device=DEV)
        opt.zero_grad(); F.cross_entropy(m(x).view(-1, 256), y.view(-1)).backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    w = Path(f'/tmp/d36_audit_v2_s{seed}.bin'); V.export_bitnet_bin(m, w)
    out = {'seed': seed, 'train_sec': round(time.perf_counter() - t0, 1), 'weights': str(w), 'archive': M.measure_real_archive_bytes(m)}
    json.dump(out, open(OUT, 'w'), indent=1); print(out); sys.exit(0)

warm_fx = fx.encode(raw[85_000_000:95_000_000]); Path('/tmp/d36_audit_warm.fx').write_bytes(warm_fx)
def sl(start, n=200_000):
    r = raw[start:start + n]; p = Path(f'/tmp/d36_audit_te_{start}_{n}.fx'); p.write_bytes(fx.encode(r)); return r, p
bpc = lambda nb, n: round(8.0 * nb / n, 4)
if mode == 'arms':
    ARMS = [('static_v2', 'static', 'v2', {}), ('single_v2', 'single_fw', 'v2', {}), ('dual_v2', 'dual_fw', 'v2', {}), ('single_v3', 'single_fw', 'v3', {}),
            ('dual_v3', 'dual_fw', 'v3', {}), ('dualfastonly_v2', 'dual_fw', 'v2', {'D36_NOSLOW': '1'}), ('dualfastonly_v3', 'dual_fw', 'v3', {'D36_NOSLOW': '1'}), ('static_v3', 'static', 'v3', {})]
    for w in sys.argv[3:]:
        for start in (95_000_000, 96_000_000, 97_000_000, 98_000_000, 99_000_000):
            r, p = sl(start); key = f'{Path(w).name}@{start // 1_000_000}M'; q = {}
            for nm, fw, mx, env in ARMS:
                o = run(['encode', w, p, '/tmp/d36_audit_x.cso', fw, mx, 1, '/tmp/d36_audit_warm.fx'], env)
                nb = int(re.search(r'CSO_BYTES=(\d+)', o).group(1)); nnb = float(re.search(r'NN_BITS=([0-9.]+)', o).group(1))
                q[nm] = {'cso': nb, 'bpc': bpc(nb, len(r)), 'nn_bpc': round(nnb / len(r), 4)}
                if nm == 'dual_v3':
                    od = run(['decode', w, '/tmp/d36_audit_x.cso', '/tmp/d36_audit_x.dec', fw, mx, 1, '/tmp/d36_audit_warm.fx'])
                    q[nm]['sha_ok'] = fx.decode(Path('/tmp/d36_audit_x.dec').read_bytes()) == r; q[nm]['dec_sec'] = float(re.search(r'SEC=([0-9.]+)', od).group(1))
                if nm == 'single_v3':
                    od = run(['decode', w, '/tmp/d36_audit_x.cso', '/tmp/d36_audit_x.dec', fw, mx, 1, '/tmp/d36_audit_warm.fx']); q[nm]['dec_sec'] = float(re.search(r'SEC=([0-9.]+)', od).group(1))
            o = run(['encode_bitnet', w, p, '/tmp/d36_audit_y.cso', 'online_fw', 'tl1', '/tmp/d36_audit_warm.fx'], c=C35)
            q['d35_codec_online_fw'] = {'bpc': bpc(Path('/tmp/d36_audit_y.cso').stat().st_size, len(r))}
            out[key] = q; print(key, json.dumps({k: v['bpc'] for k, v in q.items()}), flush=True); json.dump(out, open(OUT, 'w'), indent=1)
    sys.exit(0)
if mode == 'stress':
    w = sys.argv[3]; r1, p1 = sl(95_000_000, 1_000_000); r2, p2 = sl(95_000_000)
    for tag, args in (('chunked10', ['10']), ('unchunked', [])):
        o = run(['encode', w, p1, '/tmp/d36_audit_s.cso', 'dual_fw', 'v3', 1, '/tmp/d36_audit_warm.fx'] + args)
        nb = int(re.search(r'CSO_BYTES=(\d+)', o).group(1)); out[f'1MB_{tag}'] = {'cso': nb, 'bpc': bpc(nb, len(r1)), 'fx_bytes': int(re.search(r'FX_BYTES=(\d+)', o).group(1))}
        if tag == 'chunked10': out[f'1MB_{tag}']['chunks'] = [(int(m.group(1)), int(m.group(2))) for m in re.finditer(r'CHUNK=(\d+) FX_POS=\d+ CHUNK_BYTES=(\d+)', o)]
    o = run(['encode', w, p2, '/tmp/d36_audit_s2.cso', 'dual_fw', 'v3', 1, '/tmp/d36_audit_warm.fx']); nb = int(re.search(r'CSO_BYTES=(\d+)', o).group(1))
    out['200KB_alone'] = {'cso': nb, 'bpc': bpc(nb, len(r2)), 'fx_bytes': int(re.search(r'FX_BYTES=(\d+)', o).group(1))}
    # per-100KB-of-raw bpc of the 1 MB slice from fx positions of the encoder's own chunk boundaries is nominal; also encode the 1 MB slice's first 200,000 raw bytes' fx alone (= 200KB_alone)
    json.dump(out, open(OUT, 'w'), indent=1); print(json.dumps(out)); sys.exit(0)

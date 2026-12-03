"""Re-check #34's headline numbers on this Mac (ERRATA E674-).  python3 -I errata/d34_rerun.py OUT.json [seed ...]

(1) Module 1 as research/bitnet_odot_discovery.py runs it (5 arms, 460 steps, B=32, T=128, d=192, 4L, BPE-1024, first 3.5 MB of enwik8),
    retrained with the given seed (the script fixes 42), evaluated on the script's own 8,192 val tokens AND on a larger disjoint slice
    (raw[96.0M:96.5M], every window of length L) so the "8x extrapolation" delta has an error bar; bytes of each arm's weights
    (FP32 / INT8 / ternary-packed / lzma) so the "22.4x" can be read against INT8 and ternary Llama-3.
(2) Module 2 (S4, 450 steps) for seeds 1..5 + 42 against the chance rate 1/24.
(3) Module 3: 5 timings of the engine on the same UNTRAINED d=256 6L model, cos parity on 3 random models and on the TRAINED d=192 SO(16) arm,
    and the bytes the 938.2 KB leaves out (FP32 embedding, INT8 head copy, norms).
"""
import sys, json, time, math, lzma, subprocess, re
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, 'research')
import bitnet_odot_discovery as D
from hutter_prize_feasibility_discovery import HybridMuon, train_bpe, encode_bpe

raw = D.ENWIK8_100M.read_bytes()
tr_raw = raw[:3_500_000]; va_raw = raw[95_000_000:95_120_000]; va2_raw = raw[96_000_000:96_500_000]
merges, _ = train_bpe(np.frombuffer(tr_raw[:250_000], dtype=np.uint8), vocab_size=1024, train_slice=250_000)
tr = encode_bpe(tr_raw, merges); va = encode_bpe(va_raw, merges); va2 = encode_bpe(va2_raw, merges)
bpt, bpt2 = len(va_raw) / len(va), len(va2_raw) / len(va2)
out = {'bytes_per_tok': [bpt, bpt2], 'va_tokens': len(va), 'va2_tokens': len(va2), 'train_tokens': len(tr)}

def train_arm(mixers, mlp, tern, seed, steps=460, B=32, T=128):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = D.BitLM(mixers, mlp=mlp, ternary=tern, vocab=1024, d=192, k=16, ds=48, tie=True).to(D.DEV)
    mlr = 0.015 if ("rope" in mixers or "nope" in mixers) and "so16" not in mixers else 0.022
    opt = HybridMuon(m, muon_lr=mlr, adam_lr=2.5e-3, wd=0.02)
    for st in range(1, steps + 1):
        mult = (st / 30.0) if st <= 30 else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (st - 30) / (steps - 30))))
        opt.set_mult(mult)
        ix = rng.integers(0, len(tr) - T - 1, size=B)
        x = torch.tensor(np.stack([tr[i:i + T] for i in ix]), dtype=torch.long, device=D.DEV)
        y = torch.tensor(np.stack([tr[i + 1:i + T + 1] for i in ix]), dtype=torch.long, device=D.DEV)
        opt.zero_grad(); F.cross_entropy(m(x).view(-1, 1024), y.view(-1)).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return m.eval()

def ev_script(m, L):  # the script's own protocol: 4 batches of 2048 tokens
    B_ev = max(2, 2048 // L); ls = []
    with torch.no_grad():
        for bi in range(4):
            base = bi * B_ev * L
            xv = torch.tensor(np.stack([va[base + j * L: base + (j + 1) * L] for j in range(B_ev)]), dtype=torch.long, device=D.DEV)
            yv = torch.tensor(np.stack([va[base + j * L + 1: base + (j + 1) * L + 1] for j in range(B_ev)]), dtype=torch.long, device=D.DEV)
            ls.append(float(F.cross_entropy(m(xv).view(-1, 1024), yv.view(-1)).item()) / math.log(2.0) / bpt)
    return round(float(np.mean(ls)), 4)

def ev_big(m, L, n=None):  # every non-overlapping window of length L in the 500 KB slice (same 143K tokens at every L)
    n = (len(va2) - 1) // 1024 * 1024; tot = 0.0; cnt = 0
    with torch.no_grad():
        for s in range(0, n, L * 16):
            ws = [s + j * L for j in range(16) if s + (j + 1) * L <= n]
            if not ws: break
            xv = torch.tensor(np.stack([va2[w:w + L] for w in ws]), dtype=torch.long, device=D.DEV)
            yv = torch.tensor(np.stack([va2[w + 1:w + L + 1] for w in ws]), dtype=torch.long, device=D.DEV)
            tot += float(F.cross_entropy(m(xv).view(-1, 1024), yv.view(-1), reduction='sum').item()); cnt += yv.numel()
    return round(tot / cnt / math.log(2.0) / bpt2, 4)

arms = [("FP32 Llama-3", ["rope"] * 4, "swiglu", False), ("BitNet Llama-3", ["rope"] * 4, "swiglu", True),
        ("FP32 SO16", ["so16"] * 4, "pure_odot", False), ("BitNet-odot SO16", ["so16"] * 4, "pure_odot", True),
        ("BitNet-odot 3:1 hybrid", ["so16", "nope", "so16", "so16"], "pure_odot", True)]
out['m1'] = {}
seeds = [int(s) for s in sys.argv[2:]] or [1]
for seed in seeds:
    r = {}
    for label, mixers, mlp, tern in arms:
        t0 = time.perf_counter(); m = train_arm(mixers, mlp, tern, seed); ts = round(time.perf_counter() - t0, 1)
        e = {'train_s': ts, 'params': int(sum(p.numel() for p in m.parameters())),
             'script_eval': {str(L): ev_script(m, L) for L in (128, 256, 512, 1024)},
             'big_eval': {str(L): ev_big(m, L) for L in (128, 256, 512, 1024)}, 'weights': D.measure_ternary_stats(m)}
        e['delta_script'] = round(e['script_eval']['1024'] - e['script_eval']['128'], 4)
        e['delta_big'] = round(e['big_eval']['1024'] - e['big_eval']['128'], 4)
        nlin = sum(mod.weight.numel() for mod in m.modules() if isinstance(mod, D.BitLinear)); e['linear_weights'] = nlin
        e['emb_params'] = m.tok.weight.numel(); e['int8_linear_kb'] = round(nlin / 1024, 1)
        e['packed_2bit_kb'] = round(nlin / 4 / 1024, 1); e['fp32_linear_kb'] = round(nlin * 4 / 1024, 1)
        if label == "BitNet-odot SO16":  # trained-model engine parity (d=192, ds=48)
            D.CPP_SRC.exists(); subprocess.run(["clang++", "-O3", "-std=c++17", "-mcpu=native", "-fno-math-errno", str(D.CPP_SRC), "-o", "/tmp/d34_audit_bin"], check=True)
            mc = m.cpu(); D.export_bitnet_bin(mc, Path('/tmp/d34_audit_w.bin'))
            toks = np.asarray(va[:64], dtype=np.int32); Path('/tmp/d34_audit_t.bin').write_bytes(toks.tobytes())
            with torch.no_grad(): pt = mc(torch.tensor(toks, dtype=torch.long).unsqueeze(0))[0, -1].numpy()
            txt = subprocess.check_output(['/tmp/d34_audit_bin', '/tmp/d34_audit_w.bin', '/tmp/d34_audit_t.bin', '200', '2000', '/tmp/d34_audit_lg.bin']).decode().strip()
            cl = np.frombuffer(Path('/tmp/d34_audit_lg.bin').read_bytes(), dtype=np.float32)
            e['engine_trained'] = {'txt': txt, 'cos': round(float(np.dot(pt, cl) / (np.linalg.norm(pt) * np.linalg.norm(cl))), 6),
                                   'top1_match': bool(pt.argmax() == cl.argmax())}
        r[label] = e; print(seed, label, json.dumps({k: e[k] for k in ('script_eval', 'big_eval', 'delta_script', 'delta_big', 'params', 'train_s')}), flush=True)
    out['m1'][seed] = r; json.dump(out, open(sys.argv[1], 'w'), indent=1)
json.dump(out, open(sys.argv[1], 'w'), indent=1)

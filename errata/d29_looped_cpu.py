"""CPU check of #29's looped depth recipe, for ERRATA E635-E641.

    python3 -I errata/d29_looped_cpu.py OUT.json     # run from the repository root

Takes Looped2DLM (naive vs geodesic depth, RoPE attention blocks, SwiGLU) from research/looped_30m_2d_gpu.py unchanged and trains
it small on the CPU: d=128, vocab 256 (bytes of enwik2m), T_train=128, stochastic loop depth {2,3,4} with p=[.15,.25,.60], 400 steps,
AdamW, seeds 1 and 2. Scored on the SAME first 16,384 validation bytes at T in {128, 512} and D in {2,4,8,16}; also the step delta at
D=16 and the mean gate alpha. Tests: does the delta cut come with better depth scaling, and how much does delta depend on alpha.
The Triton SO(16) arms cannot run here and are not rerun.
"""
import os, sys, json, re
from pathlib import Path
src = open('research/looped_30m_2d_gpu.py').read()
body = src[src.index('class RMSNorm'):src.index('def newton_schulz_5')].rsplit('@torch.no_grad()', 1)[0]
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, math
torch.set_num_threads(3)
g = {'torch': torch, 'nn': nn, 'F': F, 'np': np, 'math': math, 'TritonCartanSOkScan': None}
exec(body, g)
Looped2DLM = g['Looped2DLM']
raw = np.frombuffer((Path(os.environ.get("NEONANTIGRAV_CORPUS", "corpus")) / "scratch" / "enwik2m.bin").read_bytes(), dtype=np.uint8).astype(np.int64)
tr, va = raw[:1_800_000], raw[1_800_000:1_950_000]
D_MODEL, T_TR, STEPS, B = 128, 128, 400, 16

def evalcell(m, T, D):
    m.eval(); n = 16384 // T; ls = []
    with torch.no_grad():
        for s in range(0, n, 16):
            xs = np.stack([va[j*T:(j+1)*T] for j in range(s, min(n, s+16))]); ys = np.stack([va[j*T+1:(j+1)*T+1] for j in range(s, min(n, s+16))])
            ls.append((float(F.cross_entropy(m(torch.tensor(xs), n_loops=D).view(-1, 256), torch.tensor(ys).view(-1), reduction='sum')), ys.size))
    return sum(a for a, _ in ls) / sum(b for _, b in ls) / math.log(2)  # bits per byte

out = {}
for mode in ('naive', 'geodesic'):
    for seed in (1, 2):
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        m = Looped2DLM(['rope', 'rope'], vocab=256, d=D_MODEL, mlp='swiglu', depth_mode=mode)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, betas=(0.9, 0.95), weight_decay=0.05)
        for st in range(1, STEPS + 1):
            for pg in opt.param_groups: pg['lr'] = 2e-3 * min(1, st / 30) * (0.1 + 0.45 * (1 + math.cos(math.pi * st / STEPS)))
            D = int(rng.choice([2, 3, 4], p=[.15, .25, .60]))
            ix = rng.integers(0, len(tr) - T_TR - 1, size=B)
            x = torch.tensor(np.stack([tr[i:i+T_TR] for i in ix])); y = torch.tensor(np.stack([tr[i+1:i+T_TR+1] for i in ix]))
            opt.zero_grad(); F.cross_entropy(m(x, n_loops=D).view(-1, 256), y.view(-1)).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval()
        grid = {f'T{T}': {f'D{D}': round(evalcell(m, T, D), 4) for D in (1, 2, 4, 8, 16)} for T in (128, 512)}
        xv = torch.tensor(np.stack([va[j*128:(j+1)*128] for j in range(16)]))
        with torch.no_grad():
            _, deltas = m(xv, n_loops=16, return_deltas=True)
            alpha = None
            if mode == 'geodesic':
                h0 = m.in_norm(m.tok(xv)); alpha = round(float(torch.sigmoid(m.geo_gate(torch.cat([h0, h0], -1))).mean()), 4)
        out[f'{mode}_s{seed}'] = {'bpb': grid, 'delta1_16': deltas, 'alpha_mean_at_h0': alpha}
        print(mode, seed, 'D4 T128', grid['T128']['D4'], 'D16', grid['T128']['D16'], 'delta16', deltas[-1], 'alpha', alpha, flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)

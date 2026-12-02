"""#34 modules 2 and 3 re-check (ERRATA E674-).  python3 -I errata/d34_rerun_s4_neon.py OUT.json
Module 2: S4 for seeds 1-5 and 42 (3 arms), plus the chance rate 1/24.  Module 3: engine timings and parity."""
import sys, json, math, time, subprocess, re
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, 'research')
import bitnet_odot_discovery as D
from hutter_prize_feasibility_discovery import HybridMuon
mul = D.build_s4_table(); out = {'chance_pct': round(100 / 24, 2), 's4': {}}
cfgs = [("BitNet Llama-3 (RoPE)", ["rope"] * 2, "swiglu", True), ("FP32 SO(8)", ["so8"] * 2, "pure_odot", False), ("BitNet-odot SO(8)", ["so8"] * 2, "pure_odot", True)]
for seed in (42, 1, 2, 3, 4, 5):
    for label, mixers, mlp, tern in cfgs:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        m = D.BitLM(mixers, mlp=mlp, ternary=tern, vocab=24, d=128, k=8, ds=64, tie=False).to(D.DEV)
        opt = HybridMuon(m, muon_lr=0.02, adam_lr=3e-3, wd=0.01); steps = 450
        for st in range(1, steps + 1):
            mult = (st / 30.0) if st <= 30 else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (st - 30) / (steps - 30))))
            opt.set_mult(mult); xb, yb = D.gen_s4_batch(mul, 64, 32, rng); xb, yb = xb.to(D.DEV), yb.to(D.DEV)
            opt.zero_grad(); F.cross_entropy(m(xb).view(-1, 24), yb.view(-1)).backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval(); accs = {}
        with torch.no_grad():
            for L in (32, 64, 128, 256):
                xv, yv = D.gen_s4_batch(mul, 128, L, np.random.default_rng(7000 + L)); xv, yv = xv.to(D.DEV), yv.to(D.DEV)
                accs[str(L)] = round(float((m(xv).argmax(-1)[:, L // 2:] == yv[:, L // 2:]).float().mean().item()) * 100, 2)
        out['s4'].setdefault(label, {})[seed] = accs; print(seed, label, accs, flush=True)
        json.dump(out, open(sys.argv[1], 'w'), indent=1)
# zeros of the quantiser on untrained gaussian weights
torch.manual_seed(0); w = torch.randn(256, 256) * 0.02; g = w.abs().mean(); q = torch.clamp(torch.round(w / g), -1, 1)
out['zero_pct_gaussian_init'] = round(100 * float((q == 0).float().mean()), 2)
out['ties_at_half'] = int(((w / g).abs() - 0.5).abs().lt(1e-7).sum())
# module 3
subprocess.run(["clang++", "-O3", "-std=c++17", "-mcpu=native", "-fno-math-errno", str(D.CPP_SRC), "-o", "/tmp/d34_audit_bin2"], check=True)
toks = np.random.default_rng(42).integers(0, 1024, size=64, dtype=np.int32); Path('/tmp/d34_audit_t2.bin').write_bytes(toks.tobytes())
out['neon'] = {}
for d, L, ds, nw, nb in ((256, 6, 64, 400, 4000), (160, 4, 32, 500, 8000)):
    r = {'timings_tok_s': [], 'cos': []}
    for seed in (42, 1, 2):
        torch.manual_seed(seed); m = D.BitLM(["so16"] * L, mlp="pure_odot", ternary=True, vocab=1024, d=d, k=16, ds=ds, tie=True).cpu().eval()
        D.export_bitnet_bin(m, Path('/tmp/d34_audit_w2.bin'))
        with torch.no_grad(): pt = m(torch.tensor(toks, dtype=torch.long).unsqueeze(0))[0, -1].numpy()
        for rep in range(5 if seed == 42 else 1):
            txt = subprocess.check_output(['/tmp/d34_audit_bin2', '/tmp/d34_audit_w2.bin', '/tmp/d34_audit_t2.bin', str(nw), str(nb), '/tmp/d34_audit_lg2.bin']).decode()
            r['timings_tok_s'].append(float(re.search(r'TOK_S=([0-9.]+)', txt).group(1)))
        cl = np.frombuffer(Path('/tmp/d34_audit_lg2.bin').read_bytes(), dtype=np.float32)
        r['cos'].append(round(float(np.dot(pt, cl) / (np.linalg.norm(pt) * np.linalg.norm(cl))), 6))
    n_lin = sum(mod.weight.numel() for mod in m.modules() if isinstance(mod, D.BitLinear))
    r.update({'linear_weights': n_lin, 'packed_kb': round(n_lin / 4 / 1024, 1), 'fp32_emb_kb': round(1024 * d * 4 / 1024, 1), 'int8_head_kb': round(1024 * d / 1024, 1),
              'params': int(sum(p.numel() for p in m.parameters()))})
    out['neon'][f'd{d}L{L}'] = r; print(d, L, r, flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)

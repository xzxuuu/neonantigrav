"""CPU check of #28's per-length enwik8 evaluation windows, for ERRATA E632-E633.

    python3 -I errata/d28_enwik_windows.py OUT.json     # run from the repository root

Module 2 of research/nope_so16_passkey_discovery.py scores each length L on B_ev = max(4, 2048//L) windows of L bytes,
8 batches: 16,384 validation bytes for L = 128, 256, 512 but 32,768 (different, longer text) for L = 1024.
This script trains the two Llama-3 arms of Module 2 on the CPU (400 steps, seed 42, same recipe) and scores
the same trained model at L = 128 and 1024 on the SAME text (first 16,384 and first 32,768 validation bytes), to
separate text from length. Only the Llama-3 arms are rerun (the SO(16) arms take about 13 minutes each on the CPU).
"""
import sys, json
src = open('research/nope_so16_passkey_discovery.py').read().split('def run_module2_enwik8')[0]
src = src.replace('torch.device("mps" if torch.backends.mps.is_available() else "cpu")', 'torch.device("cpu")')
src = src.replace('torch.set_float32_matmul_precision("high")', 'torch.set_float32_matmul_precision("high"); torch.set_num_threads(3)')
g = {'__name__': 'x', '__file__': 'research/nope_so16_passkey_discovery.py'}
exec(src, g)
np, torch, F, math = g['np'], g['torch'], g['F'], g['math']
HybridLM, HybridMuon, ENWIK_PATH, DEV = g['HybridLM'], g['HybridMuon'], g['ENWIK_PATH'], g['DEV']
raw = np.frombuffer(ENWIK_PATH.read_bytes(), dtype=np.uint8).astype(np.int64)
tr, va = raw[:1_800_000], raw[1_800_000:1_950_000]

def score(m, L, nbytes):
    """bpb over the first `nbytes` validation bytes in consecutive windows of L (nbytes divisible by L)."""
    n = nbytes // L
    xs = np.stack([va[j*L:(j+1)*L] for j in range(n)]); ys = np.stack([va[j*L+1:(j+1)*L+1] for j in range(n)])
    tot = 0.0
    with torch.no_grad():
        for s in range(0, n, 4):
            x = torch.tensor(xs[s:s+4]); y = torch.tensor(ys[s:s+4])
            tot += float(F.cross_entropy(m(x).view(-1, 256), y.view(-1), reduction='sum'))
    return tot / (n * L) / math.log(2.0)

out = {}
for label, mixers in [("Llama-3 (RoPE)", ["rope"]*4), ("Llama-3 (NoPE)", ["nope"]*4)]:
    sd = 42
    torch.manual_seed(sd); rng = np.random.default_rng(sd)
    m = HybridLM(mixers, vocab=256, d=128, mlp="swiglu").to(DEV)
    opt = HybridMuon(m, muon_lr=0.012, adam_lr=2.5e-3, wd=0.04)
    steps, B, T = 400, 32, 128
    for st in range(1, steps+1):
        opt.set_mult((st/25.0) if st <= 25 else (0.1 + 0.45*(1.0 + math.cos(math.pi*(st-25)/(steps-25)))))
        ix = rng.integers(0, len(tr)-T-1, size=B)
        x = torch.tensor(np.stack([tr[i:i+T] for i in ix])); y = torch.tensor(np.stack([tr[i+1:i+T+1] for i in ix]))
        opt.zero_grad(); F.cross_entropy(m(x).view(-1, 256), y.view(-1)).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    r = {f"L{L}_first{nb}": round(score(m, L, nb), 4) for L in (128, 1024) for nb in (16384, 32768)}
    out[label] = r; print(label, r, flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)

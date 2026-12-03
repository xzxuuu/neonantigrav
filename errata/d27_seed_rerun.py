"""Discovery #27 audit (E619+): module 1 (d=128, 4L, 420 steps) re-trained on CPU with other seeds, scored offline in FP32
(no INT8, no online adaptation).  Llama-3 is scored two ways: the script's non-overlapping 128-token chunks (context 0..127,
mean ~64) and a 256-window / stride-128 scheme where every scored token has >=128 tokens of context.
Run: python3 errata/d27_seed_rerun.py SEED   (writes errata/d27_seed_rerun_SEED.json)"""
import os, sys, json, math, time, importlib.util, hashlib
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("h27", HERE.parent / "research" / "hutter_prize_feasibility_discovery.py")
h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
h.DEV = torch.device("cpu"); torch.set_num_threads(4)
seed = int(sys.argv[1])
raw = (Path(os.environ.get("NEONANTIGRAV_CORPUS", Path(__file__).resolve().parents[1] / "corpus")) / "scratch" / "enwik8").read_bytes()[:2_000_000]
tr, te = raw[:1_900_000], raw[1_900_000:1_950_000]
ids = np.frombuffer(raw, dtype=np.uint8)
merges, vocab = h.train_bpe(ids)
tr_t, te_t = h.encode_bpe(tr, merges), h.encode_bpe(te, merges)

def train(kind, seed, steps=420, d=128, L=4):  # same as train_hutter_model but with a seed argument
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = h.HutterLM(kind, vocab=1024, d=d, n_layers=L)
    mlr = 0.01 if kind == "llama3" else 0.018; alr = 1.8e-3 if kind == "llama3" else 2.5e-3
    opt = h.HybridMuon(m, muon_lr=mlr, adam_lr=alr, wd=0.03); B, T = 32, 128
    for st in range(1, steps + 1):
        opt.set_mult((st / 25.0) if st <= 25 else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (st - 25) / (steps - 25)))))
        ix = rng.integers(0, len(tr_t) - T - 1, size=B)
        x = torch.tensor(np.stack([tr_t[i:i+T] for i in ix]), dtype=torch.long)
        y = torch.tensor(np.stack([tr_t[i+1:i+T+1] for i in ix]), dtype=torch.long)
        opt.zero_grad(); F.cross_entropy(m(x).view(-1, 1024), y.view(-1)).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return m

def bpc(p, toks): return float(-np.log2(np.clip(p[np.arange(len(toks)), toks], 1e-12, 1)).sum() / len(te))

def llama_window(m, toks, W=256, S=128):
    m.eval(); N = len(toks); nll = 0.0
    with torch.no_grad():
        for end in range(S, N, S):          # score tokens end-S+1..end from window of W ending at end
            lo = max(0, end - W)
            inp = torch.tensor(toks[lo:end], dtype=torch.long).unsqueeze(0)
            lp = F.log_softmax(m(inp)[0].float(), -1).numpy()    # position j predicts toks[lo+j+1]
            for j in range(end - S - lo - 1 if lo > 0 else 0, end - lo - 1):
                nll -= lp[j, toks[lo + j + 1]] / math.log(2)
    return nll / len(te)

res = {"seed": seed}
for kind in ["llama3", "so16"]:
    t0 = time.time(); m = train(kind, seed)
    p = h.compute_causal_probs(m, te_t, torch.device("cpu"), chunk=128)
    res[kind + "_fp32_bpc"] = round(bpc(p, te_t), 4)
    if kind == "llama3":
        res["llama3_window256_stride128_bpc_approx"] = round(float(llama_window(m, te_t)), 4)
    res[kind + "_train_s"] = round(time.time() - t0, 1); print(res, flush=True)
(HERE / f"d27_seed_rerun_{seed}.json").write_text(json.dumps(res, indent=1))

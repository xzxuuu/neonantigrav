"""Discovery #27 audit (E619+): checks that need no training.
Run:  python3 errata/d27_audit_basics.py  [path to enwik8 or its first 2 MB]
Default: $NEONANTIGRAV_CORPUS/scratch/enwik8.
"""
import bz2, lzma, zlib, os, sys, json, importlib.util
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
P = Path(sys.argv[1] if len(sys.argv) > 1 else Path(os.environ.get("NEONANTIGRAV_CORPUS", Path(__file__).resolve().parents[1] / "corpus")) / "scratch" / "enwik8")
raw = P.read_bytes()[:2_000_000]
tr, te = raw[:1_900_000], raw[1_900_000:1_950_000]
out = {}
# 1. classical compressors primed with the same 1.9 MB the nets trained on: cost of te given tr = C(tr+te) - C(tr)
f = {"zlib9": lambda b: len(zlib.compress(b, 9)), "bz2_9": lambda b: len(bz2.compress(b, 9)),
     "lzma9": lambda b: len(lzma.compress(b, preset=9))}
for k, c in f.items():
    cold = c(te); primed = c(tr + te) - c(tr)
    out[k] = {"cold_bpc": round(8 * cold / len(te), 4), "primed_bpc": round(8 * primed / len(te), 4)}
# 2. enwik9 token count at the measured 2.1813 B/token (script assumed 220 M tokens)
bpt = 2.1813
toks = 1e9 / bpt
ms = {"so16": 0.837, "so8": 0.856, "llama3_8k": 3.036}
out["enwik9_tokens_at_2.1813_B_per_tok"] = round(toks / 1e6, 1)
out["hours_at_that_token_count"] = {k: round(toks * v / 1000 / 3600, 1) for k, v in ms.items()}
out["hours_as_saved_220M"] = {k: round(220e6 * v / 1000 / 3600, 1) for k, v in ms.items()}
# 3. weights vs data: archive for the 50 KB test if the weights are counted
w8 = {"Pure SO(16)": 726.6, "Llama-3": 864.8}
stream = {"Pure SO(16)": 16149, "Llama-3": 17449}
out["archive_50KB_with_INT8_weights_KB"] = {k: round(w8[k] + stream[k] / 1024, 1) for k in w8}
out["raw_test_KB"] = round(len(te) / 1024, 1)
# 4. weights of the d=256, 6-layer models used for the timing (FP32 = 4 bytes each)
spec = importlib.util.spec_from_file_location("h27", HERE.parent / "research" / "hutter_prize_feasibility_discovery.py")
h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
out["params_d256_L6"] = {k: int(sum(p.numel() for p in h.HutterLM(k, vocab=1024, d=256, n_layers=6).parameters())) for k in ("llama3", "so16")}
print(json.dumps(out, indent=1))
(HERE / "d27_audit_basics.json").write_text(json.dumps(out, indent=1))

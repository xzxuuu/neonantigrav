"""Re-time #30's C++ NEON engine on this Mac (ERRATA E642-E653).  python3 -I errata/d30_neon_timing.py OUT.json

Builds research/cartan_so_int8_cpu.cpp as in research/tricennial_neon_int8_bench.py, exports RANDOM weights of the two
Pure SO(16) shapes the card uses (d=256/6L and d=160/4L, seed 42, as the bench does) and times the engine 7 times each
(4000 / 8000 tokens as in the bench) in int8 and fp32.  Takes no trained model: the bench's own numbers are on random
weights too (HutterLM(...) at seed 42, never trained) except its 50 KB enwik8 parity run.
"""
import sys, json, subprocess, re, numpy as np, torch
from pathlib import Path
sys.path.insert(0, 'research')
from hutter_prize_feasibility_discovery import HutterLM
from tricennial_neon_int8_bench import export_model_bin, parse_cpp_out
torch.set_num_threads(1)
BIN = Path('/tmp/d30_audit_cartan'); 
subprocess.run(['clang++','-O3','-std=c++17','-mcpu=native','-fno-math-errno','research/cartan_so_int8_cpu.cpp','-o',str(BIN)], check=True)
toks = np.random.default_rng(42).integers(0, 1024, size=64, dtype=np.int32); tp = Path('/tmp/d30_audit_toks.bin'); tp.write_bytes(toks.tobytes())
out = {}
for label, d, L, nb in [('so16_d256_6L', 256, 6, 4000), ('so16_d160_4L', 160, 4, 8000)]:
    torch.manual_seed(42); m = HutterLM('so16', vocab=1024, d=d, n_layers=L).cpu().eval()
    w = Path(f'/tmp/d30_audit_{label}.bin'); export_model_bin(m, w)
    r = {}
    for mode in ('int8', 'fp32'):
        xs = [parse_cpp_out(subprocess.check_output([str(BIN), str(w), str(tp), '400', str(nb), mode]).decode())['tok_per_sec'] for _ in range(7)]
        r[mode] = xs
    out[label] = r
    print(label, {k: (min(v), float(np.median(v)), max(v)) for k, v in r.items()}, flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)

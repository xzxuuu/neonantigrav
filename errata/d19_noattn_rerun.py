"""#19 [SO4, SO4, SO4] recall with a longer budget (ERRATA E825). CPU; prints, writes nothing.

    python3 -B errata/d19_noattn_rerun.py STEPS SEED [SEED ...]

Runs research/llama3_vs_cartan_so4_discovery.py's own run_mqar with only the step count changed.
"""
import sys
from pathlib import Path

import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import llama3_vs_cartan_so4_discovery as d  # noqa: E402

torch.set_num_threads(4)
d.DEV = torch.device("cpu")
steps = int(sys.argv[1])
for seed in map(int, sys.argv[2:]):
    r = d.run_mqar(["so4", "so4", "so4"], steps=steps, seed=seed)
    print(f"[SO4,SO4,SO4] steps={steps} seed={seed} acc={r['acc']} wall={r['wall_s']}", flush=True)

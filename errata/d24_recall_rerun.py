#!/usr/bin/env python3
"""Audit rerun for Discovery #24 (ERRATA E598-E599): recall arms the saved run did not train.

Same model class, data generators, optimiser (AdamW, wd 0.02, batch 128) and cosine
schedule as research/holographic_sok_capacity_discovery.py; only the arm, step count
or learning rate change. CPU, 4 threads. Prints test accuracy; writes nothing.

    python3 -B errata/d24_recall_rerun.py deltanet:4:8:2400:42:mqar8:4e-3 [...]

Spec: mode:n_heads:k:steps:seed:task:lr, task in mqar8 | mqar12 | overwrite.
The results used by the audit are in errata/d24_recall_rerun.json.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import holographic_sok_capacity_discovery as h  # noqa: E402


def run(mode, nh, k, steps, seed, task, lr):
    if task == "overwrite":
        n, gen = 6, lambda c, s: h.gen_overwrite_mqar(c, 6, 3, seed=s)
    else:
        n = int(task[4:])
        gen = lambda c, s: h.lvc.gen_mqar(c, n, seed=s)  # noqa: E731
    Xtr, Ytr = gen(10000, seed)
    Xte, Yte = gen(1500, seed + 500)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = h.SOkLM(64, 2, 128, nh, k, mode=mode, use_parallel=mode in ("so", "diag"))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.02)
    for st in range(1, steps + 1):
        for pg in opt.param_groups:
            pg["lr"] = lr * (0.1 + 0.45 * (1 + math.cos(math.pi * st / steps)))
        ix = rng.integers(0, len(Xtr), size=128)
        opt.zero_grad()
        loss = F.cross_entropy(m(Xtr[ix])[:, -n:, :].reshape(-1, 64), Ytr[ix].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if st % 240 == 0 or st == steps:
            with torch.no_grad():
                acc = 100 * float((m(Xte)[:, -n:, :].argmax(-1) == Yte).float().mean())
            print(f"{task} {mode} {nh}x{k} lr={lr} seed={seed} step {st}/{steps} acc {acc:.2f}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    for spec in sys.argv[1:]:
        mode, nh, k, steps, seed, task, lr = spec.split(":")
        run(mode, int(nh), int(k), int(steps), int(seed), task, float(lr))

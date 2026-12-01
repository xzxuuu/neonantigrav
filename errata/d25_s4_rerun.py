"""CPU rerun of Discovery #25's module 3 (<BOS> S4 tracking), with more seeds and a no-<BOS> control.

Same data, initialisation order, optimiser and step count as research/triton_so16_jubilee_gpu.py;
the Triton scan is replaced by the same recurrence written as a loop in PyTorch (T is 6 or 7).
Seeds 42 and 43 are the saved run's seeds. Writes errata/d25_s4_rerun.json.

Usage: python3 -B errata/d25_s4_rerun.py   (CPU, several minutes)
"""

import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEEDS = list(range(42, 50))


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.w, 1e-6)


class Mixer(nn.Module):
    def __init__(self, d, nh, k):
        super().__init__()
        self.nh, self.k = nh, k
        self.in_kv = nn.Linear(d, 2 * nh * k, bias=False)
        self.in_q = nn.Linear(d, nh * k, bias=False)
        self.in_g = nn.Linear(d, nh * k)
        self.in_u = nn.Linear(d, 2 * nh * k, bias=False)
        self.out_proj = nn.Linear(nh * k, d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        nh, k = self.nh, self.k
        kv = self.in_kv(x).view(B, T, nh, 2, k)
        kt = F.normalize(kv[..., 0, :], dim=-1, eps=1e-5)
        vt = kv[..., 1, :]
        q = self.in_q(x).view(B, T, nh, k)
        g = torch.sigmoid(self.in_g(x) + 1.5).view(B, T, nh, k)
        u = self.in_u(x).view(B, T, nh, 2, k)
        u1 = F.normalize(u[..., 0, :], dim=-1, eps=1e-5)
        u2 = F.normalize(u[..., 1, :], dim=-1, eps=1e-5)
        S = x.new_zeros(B, nh, k, k)
        ys = []
        for t in range(T):
            R = S * g[:, t, :, None, :]
            R = R - 2.0 * (R * u1[:, t, :, None, :]).sum(-1, keepdim=True) * u1[:, t, :, None, :]
            R = R - 2.0 * (R * u2[:, t, :, None, :]).sum(-1, keepdim=True) * u2[:, t, :, None, :]
            S = R + kt[:, t, :, :, None] * vt[:, t, :, None, :]
            ys.append((q[:, t, :, :, None] * S).sum(-2))
        return self.out_proj(torch.stack(ys, 1).reshape(B, T, nh * k))


PERMS = list(itertools.permutations(range(4)))
IDX = {p: i for i, p in enumerate(PERMS)}
S4 = np.array([[IDX[tuple(p[q[k]] for k in range(4))] for q in PERMS] for p in PERMS], dtype=np.int64)


def gen(n, rng, bos):
    G = rng.integers(0, 24, size=(n, 6))
    X = np.concatenate([np.full((n, 1), 24, dtype=np.int64), G], axis=1) if bos else G.copy()
    Y = np.zeros((n, 6), dtype=np.int64)
    c = G[:, 0].copy()
    Y[:, 0] = c
    for t in range(1, 6):
        c = S4[c, G[:, t]]
        Y[:, t] = c
    return torch.tensor(X), torch.tensor(Y)


def run(nh, k, seed, bos):
    rng = np.random.default_rng(seed)
    Xtr, Ytr = gen(8000, rng, bos)
    Xte, Yte = gen(1500, np.random.default_rng(seed + 777), bos)
    torch.manual_seed(seed)
    m = nn.Module()
    m.tok = nn.Embedding(25, 128)
    m.blocks = nn.ModuleList([
        nn.ModuleDict(dict(
            n1=RMSNorm(128), ssm=Mixer(128, nh, k), n2=RMSNorm(128),
            u=nn.Linear(128, 341, bias=False), v=nn.Linear(128, 341, bias=False),
            o=nn.Linear(341, 128, bias=False),
        )) for _ in range(2)
    ])
    m.nf = RMSNorm(128)
    m.head = nn.Linear(128, 24, bias=False)

    def fwd(x):
        h = m.tok(x)
        for b in m.blocks:
            h = h + b["ssm"](b["n1"](h))
            h2 = b["n2"](h)
            h = h + b["o"](b["u"](h2) * b["v"](h2))
        out = m.head(m.nf(h))
        return out[:, 1:, :] if bos else out

    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, betas=(0.9, 0.98), weight_decay=0.05)
    for _ in range(700):
        ix = rng.integers(0, len(Xtr), size=128)
        opt.zero_grad()
        F.cross_entropy(fwd(Xtr[ix]).reshape(-1, 24), Ytr[ix].reshape(-1)).backward()
        opt.step()
    with torch.no_grad():
        pred = fwd(Xte).argmax(-1)
    return [round(100.0 * float((pred[:, t] == Yte[:, t]).float().mean()), 2) for t in range(6)]


def main():
    torch.set_num_threads(4)
    out_p = Path(__file__).with_suffix(".json")
    res = {"seeds": SEEDS, "steps": 700, "device": "cpu", "torch": torch.__version__, "chance": 4.17, "runs": []}
    t0 = time.time()
    for seed in SEEDS:
        for bos in (True, False):
            for nh, k in [(8, 4), (4, 8), (2, 16)]:
                pa = run(nh, k, seed, bos)
                res["runs"].append({"k": k, "bos": bos, "seed": seed, "acc_by_pos": pa})
                res["wall_s"] = round(time.time() - t0, 1)
                out_p.write_text(json.dumps(res))
                print(f"seed {seed} bos {int(bos)} SO({k:2d}) t6 {pa[5]:6.2f}  ({res['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
NeonAntigrav Discovery #07 — Entropy term plus two-matrix readout, A_5, and a small Transformer
==============================================================================================
Corrected 2026-11-30 (ERRATA.md E451-E463). Three separate experiments; no shared theory.

Module 1: the spectral-entropy term of #04 added to the two-matrix bilinear readout of #06,
  O_16 x Z_2 and S_32, 55% of pairs, 4 seeds, lambda = 0, +0.5, -0.3; plus a Latin square
  (lambda = +0.5 only). "Ricci" and "duality" are names: no curvature is computed and the
  combination is two regularisers used together.
  Over 10 seeds at these settings: O32 test 88% -> 98% (1/10 -> 9/10 seeds reach 95%), S32
  66% -> 83% (never 95%); a random tangential push of the same size lowers accuracy. A tuned
  baseline (learning rate 0.016) also solves O32 (10/10). lambda = -0.3 collapses the
  embeddings, so it does not show that the positive sign is necessary. The readout rank does
  not lock onto 8.

Module 2: quadratic MLP on A_5 (order 60), 60% of pairs, 3 seeds. It groks with weight decay
  (13/13 seeds) and not without (0/13). The Plancherel shares d^2/59 hold for UNTRAINED
  embeddings and grokked ones are farther from them; the rank correlations with epoch of
  +-1.0 also occur with weight decay 0. The "PW purity" computed here is a block purity of
  the Gram matrix (untrained 0.87, wd = 0 0.91, grokked 0.98).

Module 3: one-layer 4-head Transformer on five order-32 tables, 55% of pairs, 2 seeds.
  O32 and S32 learn the quotient and not the sign at the settings tried, but the groups D_16
  and Q_8 x Z_4 (not run here) also fail, so there is no wall specific to the octonion signs.
  Transformer runs do not repeat bit for bit, even with the same seed.

Exports to research/grand_unification_grokking_data.json.
"""

import itertools
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, "research", "grand_unification_grokking_data.json")


# =============================================================================
# 1. EXACT ALGEBRAIC CONSTRUCTORS (Z_32, M_32, O_32, S_32, L_32, SIMPLE A_5)
# =============================================================================
def cd_mul_signed(dim, i, j):
    if dim == 1:
        return (1, 0)
    half = dim // 2
    def cs(r): return 1 if r == 0 else -1
    if i < half and j < half:
        return cd_mul_signed(half, i, j)
    elif i < half and j >= half:
        s, k = cd_mul_signed(half, j - half, i)
        return (s, k + half)
    elif i >= half and j < half:
        s, k = cd_mul_signed(half, i - half, j)
        return (s * cs(j), k + half)
    else:
        s, k = cd_mul_signed(half, j - half, i - half)
        return (-s * cs(j - half), k)


def build_cd_loop(dim):
    n = 2 * dim
    mul = np.zeros((n, n), dtype=int)
    for a in range(n):
        sa, ia = (1, a) if a < dim else (-1, a - dim)
        for b in range(n):
            sb, ib = (1, b) if b < dim else (-1, b - dim)
            s, k = cd_mul_signed(dim, ia, ib)
            mul[a, b] = k if (sa * sb * s == 1) else (k + dim)
    return mul


def direct_prod(M1, M2):
    n1, n2 = M1.shape[0], M2.shape[0]
    out = np.zeros((n1 * n2, n1 * n2), dtype=int)
    for a1 in range(n1):
        for a2 in range(n2):
            for b1 in range(n1):
                for b2 in range(n2):
                    out[a1 * n2 + a2, b1 * n2 + b2] = M1[a1, b1] * n2 + M2[a2, b2]
    return out


def build_Z(n):
    return np.array([[(a + b) % n for b in range(n)] for a in range(n)], dtype=int)


def build_D(m):
    n = 2 * m
    elems = [(r, s) for s in (0, 1) for r in range(m)]
    idx = {e: i for i, e in enumerate(elems)}
    mul = np.zeros((n, n), dtype=int)
    for i, (r1, s1) in enumerate(elems):
        for j, (r2, s2) in enumerate(elems):
            mul[i, j] = idx[((r1 + r2) % m, s2) if s1 == 0 else ((r1 - r2) % m, 1 - s2)]
    return mul


def build_chein_M32():
    G = build_D(8)
    m = 16
    inv = np.array([int(np.where(G[i] == 0)[0][0]) for i in range(m)])
    mul = np.zeros((32, 32), dtype=int)
    for g in range(m):
        for h in range(m):
            mul[g, h] = G[g, h]
            mul[g, h + m] = G[h, g] + m
            mul[g + m, h] = G[g, inv[h]] + m
            mul[g + m, h + m] = G[inv[h], g]
    return mul


def build_random_latin(n, seed=1234):
    rng = np.random.default_rng(seed)
    while True:
        M = np.full((n, n), -1, dtype=int)
        ok = True
        for r in range(n):
            avail = [list(set(range(n)) - set(M[:r, c])) for c in range(n)]
            for a in avail:
                rng.shuffle(a)
            ms = [-1] * n
            def dfs(c, vis):
                for s in avail[c]:
                    if vis[s]:
                        continue
                    vis[s] = True
                    if ms[s] == -1 or dfs(ms[s], vis):
                        ms[s] = c
                        return True
                return False
            for c in range(n):
                if not dfs(c, [False] * n):
                    ok = False
                    break
            if not ok:
                break
            for s, c in enumerate(ms):
                M[r, c] = s
        if ok:
            return M


def build_A5_with_projectors():
    """
    Construct the simple non-solvable alternating group A_5 (|G| = 60) and its 5 exact
    orthogonal Peter-Weyl isotypic projectors: 1D, 3D (phi), 3D' (1-phi), 4D, 5D!
    """
    def parity(p):
        return sum(1 for i in range(5) for j in range(i + 1, 5) if p[i] > p[j]) % 2

    elems = [p for p in itertools.permutations(range(5)) if parity(p) == 0]
    n = len(elems)
    assert n == 60
    idx = {p: i for i, p in enumerate(elems)}
    mul = np.zeros((n, n), dtype=int)
    for i, p in enumerate(elems):
        for j, q in enumerate(elems):
            mul[i, j] = idx[tuple(p[q[k]] for k in range(5))]
    inv = np.array([int(np.where(mul[i] == 0)[0][0]) for i in range(n)])

    # Exact 5 conjugacy classes of A_5:
    #   e (1), (2,2) (15), (3) (20), 5-cycle A (12), 5-cycle B (12)!
    # Split the 24 5-cycles into two conjugacy classes of size 12 by conjugating a reference 5-cycle
    # c0 = (1, 2, 3, 4, 0) by all g in A_5!
    c0 = idx[(1, 2, 3, 4, 0)]
    class_5A = set(int(mul[mul[g, c0], inv[g]]) for g in range(n))
    assert len(class_5A) == 12

    def conj_class(i):
        p = elems[i]
        seen = [False] * 5
        lens = []
        for k in range(5):
            if not seen[k]:
                c = 0; cur = k
                while not seen[cur]:
                    seen[cur] = True; cur = p[cur]; c += 1
                lens.append(c)
        ct = tuple(sorted(lens))
        if ct == (1, 1, 1, 1, 1):
            return "id"
        if ct == (1, 2, 2):
            return "22"
        if ct == (1, 1, 3):
            return "3"
        return "5A" if i in class_5A else "5B"

    cclasses = [conj_class(i) for i in range(n)]
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    phib = (1.0 - math.sqrt(5.0)) / 2.0

    # Exact Character Table of A_5 (all characters real!)
    chars = {
        "triv_1D": (1, {"id": 1.0, "22":  1.0, "3":  1.0, "5A":  1.0,  "5B":  1.0}),
        "ico_3D":  (3, {"id": 3.0, "22": -1.0, "3":  0.0, "5A":  phi,  "5B":  phib}),
        "ico_3Dp": (3, {"id": 3.0, "22": -1.0, "3":  0.0, "5A":  phib, "5B":  phi}),
        "std_4D":  (4, {"id": 4.0, "22":  0.0, "3":  1.0, "5A": -1.0,  "5B": -1.0}),
        "sym_5D":  (5, {"id": 5.0, "22":  1.0, "3": -1.0, "5A":  0.0,  "5B":  0.0}),
    }
    projs = {}
    for name, (d_rho, ctab) in chars.items():
        P = np.zeros((n, n), dtype=float)
        for x in range(n):
            for y in range(n):
                g = mul[x, inv[y]]
                P[x, y] = (d_rho / float(n)) * ctab[cclasses[g]]
        assert np.max(np.abs(P @ P - P)) < 1e-11, f"Projector {name} failed P^2=P"
        assert abs(np.trace(P) - d_rho * d_rho) < 1e-11, f"Projector {name} trace err"
        projs[name] = (d_rho, P)
    # Verify exact partition of unity sum P_rho == I_60!
    P_sum = sum(P for _, P in projs.values())
    assert np.max(np.abs(P_sum - np.eye(n))) < 1e-11
    return mul, projs


# =============================================================================
# 2. GEOMETRY & ENTROPY HELPERS
# =============================================================================
def torch_S_eff(M):
    Mc = M - M.mean(dim=0, keepdim=True)
    G = Mc @ Mc.T
    Gn = G / (torch.trace(G) + 1e-12)
    ev = torch.linalg.eigvalsh(Gn).clamp(min=1e-10)
    ev = ev / ev.sum()
    return -(ev * torch.log(ev)).sum()


def np_S_eff(E):
    Ec = E - E.mean(axis=0, keepdims=True)
    G = Ec @ Ec.T
    Gn = G / (float(np.trace(G)) + 1e-12)
    ev = np.maximum(0.0, np.linalg.eigvalsh(Gn))
    ev = ev[ev > 1e-12]
    ev /= ev.sum()
    return float(-np.sum(ev * np.log(ev))), Gn


def spearman_rho(xs, ys):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    rx = np.argsort(np.argsort(xs)).astype(float)
    ry = np.argsort(np.argsort(ys)).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    d = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / d) if d > 1e-12 else 0.0


def a5_observables(E, mul, projs):
    n = 60
    Ec = E - E.mean(axis=0, keepdims=True)
    S_eff, Gn = np_S_eff(E)
    normG = float(np.linalg.norm(Gn)) + 1e-12

    P_L = np.zeros_like(Gn)
    for g in range(n):
        lg = mul[g, :]
        P_L += Gn[np.ix_(lg, lg)]
    P_L /= n
    P_bi = np.zeros_like(Gn)
    for g in range(n):
        rg = mul[:, g]
        P_bi += P_L[np.ix_(rg, rg)]
    P_bi /= n
    delta_bi = float(np.linalg.norm(Gn - P_bi) / normG)

    tot_e2 = float(np.sum(Ec * Ec)) + 1e-12
    irrep_fracs = {}
    blk_pow = 0.0
    for name, (_, P) in projs.items():
        pe = P @ Ec
        irrep_fracs[name] = round(float(np.sum(pe * pe) / tot_e2), 4)
        blk_pow += float(np.sum((P @ Gn @ P) ** 2))
    pw_purity = blk_pow / (normG * normG)

    return {
        "S_eff": round(S_eff, 4),
        "d_eff": round(math.exp(S_eff), 2),
        "delta_bi": round(delta_bi, 4),
        "pw_purity": round(pw_purity, 4),
        "irreps": irrep_fracs,
    }


# =============================================================================
# 3. MODULE 1: #04 ENTROPY TERM + #06 TWO-MATRIX READOUT (OCTONIONS & SEDENIONS)
# =============================================================================
def run_ricci_schatten(mul, qfn, lam=0.0, seed=42, wd=2.0, n_epochs=2800, record_traj=False):
    n = mul.shape[0]
    H = 200
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pairs = [(a, b, mul[a, b]) for a in range(n) for b in range(n)]
    rng.shuffle(pairs)
    n_tr = int(len(pairs) * 0.55)
    tr, te = pairs[:n_tr], pairs[n_tr:]
    A_tr, B_tr, Y_tr = [torch.tensor([x[i] for x in tr]) for i in range(3)]
    A_te, B_te, Y_te = [torch.tensor([x[i] for x in te]) for i in range(3)]

    E = nn.Parameter(torch.randn(n, H) / math.sqrt(H))
    E2 = nn.Parameter(torch.randn(n, H) / math.sqrt(H))
    W1 = nn.Parameter(torch.randn(H, H) / math.sqrt(H))
    W2 = nn.Parameter(torch.randn(H, n) / math.sqrt(H))
    opt = torch.optim.AdamW([E, E2, W1, W2], lr=4e-3, betas=(0.9, 0.98), weight_decay=wd)

    traj = []
    t95 = None
    best_te = 0.0

    def eval_now():
        with torch.no_grad():
            preds = ((E[A_te] * E2[B_te]) @ W1 @ W2).argmax(dim=1).numpy()
            yt = Y_te.numpy()
            te_a = float(np.mean(preds == yt))
            q_a = float(np.mean(qfn(preds) == qfn(yt))) if qfn is not None else te_a
            We = (W1 @ W2).numpy()
            sv = np.linalg.svd(We, compute_uv=False)
            p = (sv ** 2) / (np.sum(sv ** 2) + 1e-12)
            er = float(math.exp(-np.sum(p * np.log(p + 1e-15))))
            Se = float(torch_S_eff(E))
            return te_a, q_a, er, Se

    if record_traj:
        te0, q0, er0, s0 = eval_now()
        traj.append({"ep": 0, "te": round(te0, 4), "quot": round(q0, 4), "eff_rank_W": round(er0, 2), "S_eff": round(s0, 4)})

    for ep in range(1, n_epochs + 1):
        opt.zero_grad()
        loss = F.cross_entropy((E[A_tr] * E2[B_tr]) @ W1 @ W2, Y_tr)
        if lam != 0.0:
            loss = loss - lam * (torch_S_eff(E) + torch_S_eff(E2))
        loss.backward()
        opt.step()

        if ep % 40 == 0 or ep == n_epochs:
            te_a, q_a, er, Se = eval_now()
            if te_a > best_te:
                best_te = te_a
            if t95 is None and te_a >= 0.95:
                t95 = ep
            if record_traj and (ep % 80 == 0 or ep == n_epochs):
                traj.append({"ep": ep, "te": round(te_a, 4), "quot": round(q_a, 4), "eff_rank_W": round(er, 2), "S_eff": round(Se, 4)})

    te_f, q_f, er_f, s_f = eval_now()
    return {
        "seed": seed,
        "t_95": t95,
        "te_final": round(te_f, 4),
        "best_te": round(best_te, 4),
        "quot_final": round(q_f, 4),
        "eff_rank_W": round(er_f, 2),
        "S_eff": round(s_f, 4),
        "traj": traj if record_traj else None,
    }


# =============================================================================
# 4. MODULE 2: SIMPLE NON-SOLVABLE GROUP A_5 (|G| = 60)
# =============================================================================
def run_A5_experiment(mul, projs, seed=42, train_frac=0.60, H=256, wd=1.4, n_epochs=1600, record_traj=False):
    n = 60
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pairs = [(a, b, mul[a, b]) for a in range(n) for b in range(n)]
    rng.shuffle(pairs)
    n_tr = int(len(pairs) * train_frac)
    tr, te = pairs[:n_tr], pairs[n_tr:]
    A_tr, B_tr, Y_tr = [torch.tensor([x[i] for x in tr]) for i in range(3)]
    A_te, B_te, Y_te = [torch.tensor([x[i] for x in te]) for i in range(3)]

    E = nn.Parameter(torch.randn(n, H) / math.sqrt(H))
    E2 = nn.Parameter(torch.randn(n, H) / math.sqrt(H))
    W = nn.Parameter(torch.randn(H, n) / math.sqrt(H))
    opt = torch.optim.AdamW([E, E2, W], lr=5e-3, betas=(0.9, 0.98), weight_decay=wd)

    traj = []
    t95 = None
    best_te = 0.0

    def snap(ep):
        with torch.no_grad():
            tr_a = float((((E[A_tr] + E2[B_tr]) ** 2 @ W).argmax(dim=1) == Y_tr).float().mean())
            te_a = float((((E[A_te] + E2[B_te]) ** 2 @ W).argmax(dim=1) == Y_te).float().mean())
            obs = a5_observables(E.detach().numpy(), mul, projs)
        traj.append({"ep": ep, "tr": round(tr_a, 4), "te": round(te_a, 4), **obs})

    if record_traj:
        snap(0)

    for ep in range(1, n_epochs + 1):
        opt.zero_grad()
        z = E[A_tr] + E2[B_tr]
        loss = F.cross_entropy((z * z) @ W, Y_tr)
        loss.backward()
        opt.step()
        if ep % 40 == 0 or ep == n_epochs:
            with torch.no_grad():
                te_a = float((((E[A_te] + E2[B_te]) ** 2 @ W).argmax(dim=1) == Y_te).float().mean())
            if te_a > best_te:
                best_te = te_a
            if t95 is None and te_a >= 0.95:
                t95 = ep
            if record_traj and (ep % 80 == 0 or ep == n_epochs):
                snap(ep)

    with torch.no_grad():
        te_f = float((((E[A_te] + E2[B_te]) ** 2 @ W).argmax(dim=1) == Y_te).float().mean())
        obs_f = a5_observables(E.detach().numpy(), mul, projs)
    return {
        "seed": seed,
        "t_95": t95,
        "te_final": round(te_f, 4),
        "best_te": round(best_te, 4),
        "obs_final": obs_f,
        "traj": traj if record_traj else None,
    }


# =============================================================================
# 5. MODULE 3: REAL 1-LAYER 4-HEAD SELF-ATTENTION TRANSFORMER
# =============================================================================
class OneLayerTransformer(nn.Module):
    def __init__(self, vocab_n, d_model=128, n_heads=4, d_mlp=256):
        super().__init__()
        self.vocab_n = vocab_n
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.tok_emb = nn.Parameter(torch.randn(vocab_n + 1, d_model) / math.sqrt(d_model))
        self.pos_emb = nn.Parameter(torch.randn(3, d_model) / math.sqrt(d_model))
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_mlp)
        self.fc2 = nn.Linear(d_mlp, d_model)
        self.unembed = nn.Linear(d_model, vocab_n, bias=False)

    def forward(self, A, B):
        eq = torch.full_like(A, self.vocab_n)
        x = self.tok_emb[torch.stack([A, B, eq], dim=1)] + self.pos_emb.unsqueeze(0)
        h = self.ln1(x)
        N, T, D = h.shape
        Q = self.W_Q(h).view(N, T, self.n_heads, self.d_head).transpose(1, 2)
        K = self.W_K(h).view(N, T, self.n_heads, self.d_head).transpose(1, 2)
        V = self.W_V(h).view(N, T, self.n_heads, self.d_head).transpose(1, 2)
        att = F.softmax((Q @ K.transpose(-2, -1)) / math.sqrt(self.d_head), dim=-1)
        x = x + self.W_O((att @ V).transpose(1, 2).contiguous().view(N, T, D))
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return self.unembed(x[:, 2, :])


def run_transformer(mul, qfn=None, seed=42, wd=0.8, lr=3e-3, n_epochs=1800, record_traj=False):
    n = mul.shape[0]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pairs = [(a, b, mul[a, b]) for a in range(n) for b in range(n)]
    rng.shuffle(pairs)
    n_tr = int(len(pairs) * 0.55)
    tr, te = pairs[:n_tr], pairs[n_tr:]
    A_tr, B_tr, Y_tr = [torch.tensor([x[i] for x in tr]) for i in range(3)]
    A_te, B_te, Y_te = [torch.tensor([x[i] for x in te]) for i in range(3)]

    model = OneLayerTransformer(n)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=wd)
    traj = []
    t95 = None
    best_te = 0.0
    best_q = 0.0

    def eval_tf():
        with torch.no_grad():
            preds = model(A_te, B_te).argmax(dim=1).numpy()
            yt = Y_te.numpy()
            te_a = float(np.mean(preds == yt))
            q_a = float(np.mean(qfn(preds) == qfn(yt))) if qfn is not None else te_a
            Se = float(torch_S_eff(model.tok_emb[:n]))
            return te_a, q_a, Se

    if record_traj:
        te0, q0, s0 = eval_tf()
        traj.append({"ep": 0, "te": round(te0, 4), "quot": round(q0, 4), "S_eff": round(s0, 4)})

    for ep in range(1, n_epochs + 1):
        opt.zero_grad()
        loss = F.cross_entropy(model(A_tr, B_tr), Y_tr)
        loss.backward()
        opt.step()
        if ep % 60 == 0 or ep == n_epochs:
            te_a, q_a, Se = eval_tf()
            if te_a > best_te:
                best_te = te_a
            if q_a > best_q:
                best_q = q_a
            if t95 is None and te_a >= 0.95:
                t95 = ep
            if record_traj:
                traj.append({"ep": ep, "te": round(te_a, 4), "quot": round(q_a, 4), "S_eff": round(Se, 4)})

    te_f, q_f, s_f = eval_tf()
    return {
        "seed": seed,
        "t_95": t95,
        "te_final": round(te_f, 4),
        "best_te": round(best_te, 4),
        "best_quot": round(best_q, 4),
        "S_eff": round(s_f, 4),
        "traj": traj if record_traj else None,
    }


def main():
    t0 = time.time()
    print("NeonAntigrav Discovery #07 — entropy term + two-matrix readout, A_5, small Transformer (corrected: E451-E463)")
    print("=" * 82)

    Z32 = build_Z(32)
    M32 = build_chein_M32()
    O32 = direct_prod(build_cd_loop(8), build_Z(2))
    q_O32 = lambda y: ((y // 2) % 8) * 2 + (y % 2)
    S32 = build_cd_loop(16)
    q_S32 = lambda y: y % 16
    L32 = build_random_latin(32, 1234)
    A5, A5_projs = build_A5_with_projectors()

    # -------------------------------------------------------------------------
    # MODULE 1: #04 x #06 RICCI-SCHATTEN DUALITY (4 SEEDS ON OCTONIONS & SEDENIONS)
    # -------------------------------------------------------------------------
    seeds4 = [42, 7, 137, 256]
    print(f"\n[MODULE 1] #04 entropy term + #06 two-matrix readout (55% Train, 4 Seeds {seeds4}):")
    duality = {}
    for gkey, gname, mul, qfn in [
        ("O32", "Octonion O₁₆×ℤ₂ (deg 3)", O32, q_O32),
        ("S32", "Sedenion S₃₂ (deg 4)",    S32, q_S32),
    ]:
        duality[gkey] = {"name": gname, "arms": {}}
        for aid, lbl, lam in [
            ("base", "Schatten-1 Baseline (λ=0)",     0.0),
            ("pro",  "Ricci-Schatten Duality (λ=+0.5)", +0.5),
            ("anti", "Anti-Ricci Ablation (λ=-0.3)",  -0.3),
        ]:
            runs = []
            rep_traj = None
            for s in seeds4:
                rec = (s == seeds4[0])
                res = run_ricci_schatten(mul, qfn, lam=lam, seed=s, wd=2.0, n_epochs=2800, record_traj=rec)
                if rec:
                    rep_traj = res["traj"]
                runs.append({k: v for k, v in res.items() if k != "traj"})
            groks = [r["t_95"] for r in runs if r["t_95"] is not None]
            summ = {
                "n_seeds": len(runs),
                "n_grokked": len(groks),
                "mean_t95": round(float(np.mean(groks)), 1) if groks else None,
                "std_t95": round(float(np.std(groks)), 1) if len(groks) > 1 else 0.0,
                "mean_te": round(float(np.mean([r["te_final"] for r in runs])), 4),
                "std_te": round(float(np.std([r["te_final"] for r in runs])), 4),
                "mean_best_te": round(float(np.mean([r["best_te"] for r in runs])), 4),
                "mean_S_eff": round(float(np.mean([r["S_eff"] for r in runs])), 4),
                "mean_eff_rank": round(float(np.mean([r["eff_rank_W"] for r in runs])), 2),
            }
            tstr = f"{summ['mean_t95']:6.1f}±{summ['std_t95']:4.1f}" if summ["mean_t95"] is not None else "    None   "
            print(
                f"  {gkey} {lbl:32s} | grok {summ['n_grokked']}/4 | T95={tstr} | "
                f"te={summ['mean_te']:.3f}±{summ['std_te']:.3f} | S={summ['mean_S_eff']:.3f} | rank(W)={summ['mean_eff_rank']:4.1f}"
            )
            duality[gkey]["arms"][aid] = {"label": lbl, "lam": lam, "summary": summ, "runs": runs, "rep_traj": rep_traj}

    # Latin square control with Ricci-Schatten Duality
    l_runs = [run_ricci_schatten(L32, None, lam=+0.5, seed=s, wd=2.0, n_epochs=2000) for s in seeds4[:3]]
    latin_dual = {
        "mean_te": round(float(np.mean([r["te_final"] for r in l_runs])), 4),
        "std_te": round(float(np.std([r["te_final"] for r in l_runs])), 4),
        "runs": [{k: v for k, v in r.items() if k != "traj"} for r in l_runs],
    }
    print(f"  [CTRL] Latin L₃₂ Ricci-Schatten (λ=+0.5) | grok {sum(r['t_95'] is not None for r in l_runs)}/3 | te={latin_dual['mean_te']:.3f}±{latin_dual['std_te']:.3f} (chance 1/32 = 0.031)")

    # -------------------------------------------------------------------------
    # MODULE 2: SIMPLE NON-SOLVABLE GROUP A_5 (|G|=60, 3 SEEDS)
    # -------------------------------------------------------------------------
    seeds3 = [42, 7, 137]
    print(f"\n[MODULE 2] Simple Non-Solvable Group A_5 (|G|=60, 60% Train, 3 Seeds {seeds3}):")
    a5_runs = []
    a5_rep_traj = None
    for s in seeds3:
        rec = (s == seeds3[0])
        res = run_A5_experiment(A5, A5_projs, seed=s, train_frac=0.60, H=256, wd=1.4, n_epochs=1600, record_traj=rec)
        if rec:
            a5_rep_traj = res["traj"]
        a5_runs.append({k: v for k, v in res.items() if k != "traj"})

    post = [p for p in a5_rep_traj if p["ep"] >= 80]
    a5_rho_S = round(spearman_rho([p["ep"] for p in post], [p["S_eff"] for p in post]), 4)
    a5_rho_dbi = round(spearman_rho([p["ep"] for p in post], [p["delta_bi"] for p in post]), 4)
    a5_rho_pw = round(spearman_rho([p["ep"] for p in post], [p["pw_purity"] for p in post]), 4)

    # Exact Plancherel predictions: d_rho^2 / 59 (for non-trivial irreps!)
    plancherel_pred = {
        "triv_1D": 0.0,
        "ico_3D":  round(9.0 / 59.0, 4),
        "ico_3Dp": round(9.0 / 59.0, 4),
        "std_4D":  round(16.0 / 59.0, 4),
        "sym_5D":  round(25.0 / 59.0, 4),
    }
    mean_irreps = {
        k: round(float(np.mean([r["obs_final"]["irreps"][k] for r in a5_runs])), 4)
        for k in plancherel_pred
    }
    max_planch_err = round(max(abs(mean_irreps[k] - plancherel_pred[k]) for k in plancherel_pred), 4)
    a5_t95s = [r["t_95"] for r in a5_runs if r["t_95"] is not None]
    a5_out = {
        "order": 60,
        "S_max": round(math.log(59), 4),
        "n_grokked": len(a5_t95s),
        "mean_t95": round(float(np.mean(a5_t95s)), 1) if a5_t95s else None,
        "std_t95": round(float(np.std(a5_t95s)), 1) if len(a5_t95s) > 1 else 0.0,
        "mean_te": round(float(np.mean([r["te_final"] for r in a5_runs])), 4),
        "mean_S_eff": round(float(np.mean([r["obs_final"]["S_eff"] for r in a5_runs])), 4),
        "mean_delta_bi": round(float(np.mean([r["obs_final"]["delta_bi"] for r in a5_runs])), 4),
        "mean_pw_purity": round(float(np.mean([r["obs_final"]["pw_purity"] for r in a5_runs])), 4),
        "spearman_S_eff": a5_rho_S,
        "spearman_delta_bi": a5_rho_dbi,
        "spearman_pw_purity": a5_rho_pw,
        "plancherel_pred": plancherel_pred,
        "plancherel_obs": mean_irreps,
        "max_plancherel_err": max_planch_err,
        "runs": a5_runs,
        "rep_traj": a5_rep_traj,
    }
    print(
        f"  A_5 Simple | grok {a5_out['n_grokked']}/3 | T95={a5_out['mean_t95']}±{a5_out['std_t95']} | "
        f"te={a5_out['mean_te']:.4f} | S={a5_out['mean_S_eff']:.3f}/{a5_out['S_max']} (rho={a5_rho_S:+.4f}) | "
        f"d_bi={a5_out['mean_delta_bi']:.3f} (rho={a5_rho_dbi:+.4f}) | PW={a5_out['mean_pw_purity']:.4f}"
    )
    print(f"  A_5 Plancherel Pred: {plancherel_pred}")
    print(f"  A_5 Plancherel Obs : {mean_irreps} (max |err| = {max_planch_err:.4f}!)")

    # -------------------------------------------------------------------------
    # MODULE 3: REAL 1-LAYER 4-HEAD SELF-ATTENTION TRANSFORMER (2 SEEDS, 55% TRAIN)
    # -------------------------------------------------------------------------
    seeds2 = [42, 7]
    print(f"\n[MODULE 3] Real 1-Layer 4-Head Self-Attention Transformer ([a, b, =], 55% Train, Seeds {seeds2}):")
    tf_out = {}
    for aid, name, mul, qfn, wd in [
        ("Z32", "ℤ₃₂ (Abelian Group)",       Z32, None,  1.0),
        ("O32", "O₁₆×ℤ₂ (Octonion, deg 3)",  O32, q_O32, 0.8),
        ("S32", "S₃₂ (Sedenion, deg 4)",     S32, q_S32, 0.8),
        ("M32", "M₃₂ (Chein Moufang, NA)",   M32, None,  0.6),
        ("L32", "L₃₂ (Random Latin Square)", L32, None,  0.8),
    ]:
        runs = []
        rep_traj = None
        for s in seeds2:
            rec = (s == seeds2[0])
            res = run_transformer(mul, qfn=qfn, seed=s, wd=wd, lr=3e-3, n_epochs=1800, record_traj=rec)
            if rec:
                rep_traj = res["traj"]
            runs.append({k: v for k, v in res.items() if k != "traj"})
        groks = [r["t_95"] for r in runs if r["t_95"] is not None]
        summ = {
            "n_seeds": len(runs),
            "n_grokked": len(groks),
            "mean_t95": round(float(np.mean(groks)), 1) if groks else None,
            "mean_te": round(float(np.mean([r["te_final"] for r in runs])), 4),
            "mean_best_te": round(float(np.mean([r["best_te"] for r in runs])), 4),
            "mean_quot": round(float(np.mean([r["best_quot"] for r in runs])), 4),
            "mean_S_eff": round(float(np.mean([r["S_eff"] for r in runs])), 4),
        }
        print(
            f"  TF {name:26s} | grok {summ['n_grokked']}/2 | T95={str(summ['mean_t95']):>6s} | "
            f"te={summ['mean_te']:.3f} (best={summ['mean_best_te']:.3f}) | Q={summ['mean_quot']:.3f} | S={summ['mean_S_eff']:.3f}"
        )
        tf_out[aid] = {"name": name, "summary": summ, "runs": runs, "rep_traj": rep_traj}

    out = {
        "title": "NeonAntigrav Discovery #07 — Grand Unification Stress Test",
        "ricci_schatten_duality": duality,
        "latin_duality_control": latin_dual,
        "simple_A5": a5_out,
        "transformer_order32": tf_out,
        "tf_order": ["Z32", "O32", "S32", "M32", "L32"],
    }
    print("\nRead with ERRATA.md E451-E463: untrained embeddings already match the Plancherel shares, wd = 0 runs have the same rho,")
    print("and groups without a sign cocycle also fail in this Transformer. A few seeds and one setting per arm are not a tuned comparison.")
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nEXPORTED -> {OUT_JSON} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()

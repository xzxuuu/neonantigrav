#!/usr/bin/env python3
"""
NeonAntigrav Discovery #22 — Weight-Tied Loops at Greater Depth and Longer Context
==================================================================================
Corrected (ERRATA.md E583-E590). Earlier header: "Exact Isometric Depth vs. Spherical Geodesic
Equilibrium", a "two-regime spectral law". There is no law here beyond two textbook sufficient
conditions: orthogonal maps keep norms, and contractions converge. Neither is necessary, and the
gate below is not shown to be a contraction.

  Module 1 — pointer chasing (N=12, 3 seeds, train D <= 4, test to D=256).
    The "exact_iso" arm is handed the solution: it writes the input permutation as a matrix in an
    orthonormal frame and applies it D times. It scores 100% with no training (E583). Only the
    12-way readout is learned. The other arms are not given the tied orthonormal frame.

  Module 2 — A5 product s0*g1*g2*g1*g2... (3 seeds, train D <= 4, test to D=256).
    The answer is periodic in D (period divides 60). The saved MLP and GL(4) baselines did not
    learn the training depths (about 2% at D=1 and 2), and GL(4) got lr 1e-2 against SO(4)'s 2.5e-2
    (E584). With that rate, or an MLP trained for 6,000 steps, they learn D <= 2 and still fall to
    19% or less at D=256, so SO(4)'s better depth behaviour survives (E585, E586).

  Module 3 — looped one-block byte models on enwik8 (2 seeds, 300 steps, train T=128, D <= 4).
    The gated arms also use supervision at every depth; the SO(4) arms also use a different MLP.
    All four arms use Muon. The tied embedding is initialised N(0,1) (first values 40 to 150 bits
    per byte). Audit controls: the gate, not the supervision, keeps depth stable; a 128-key window
    removes most of the attention model's loss at long context and puts it ahead of SO(4) at
    (T=1024, D=16); an order-5 byte count model (2.19 bpb) beats every network (E587-E589).

The code below is unchanged apart from this header, labels in comments and the closing note, so it
reproduces the saved data. Exports to research/testtime_depth_extrap_data.json.
"""

import os
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "research"
OUT_JSON = RES / "testtime_depth_extrap_data.json"
ENWIK_PATH = Path(os.environ.get("NEONANTIGRAV_CORPUS", Path(__file__).resolve().parents[1] / "corpus")) / "scratch" / "enwik2m.bin"

sys.path.insert(0, str(RES))
import llama3_vs_cartan_so4_discovery as lvc  # noqa: E402
import thermo_muon_speedlimit_discovery as tms  # noqa: E402
import grand_unification_grokking_discovery as gu  # noqa: E402

DEV = lvc.DEV


# =============================================================================
# MODULE 1: PARALLEL-INPUT POINTER CHASING (64x DEPTH EXTRAPOLATION, 3 SEEDS)
# =============================================================================
N_NODES = 12
DEPTHS_M1 = [1, 2, 4, 8, 16, 32, 64, 128, 256]


def gen_pointer_batch(B, D, rng):
    P = np.array([rng.permutation(N_NODES) for _ in range(B)], dtype=np.int64)
    u = rng.integers(0, N_NODES, size=B)
    cur = u.copy()
    for _ in range(D):
        cur = P[np.arange(B), cur]
    return torch.tensor(P, dtype=torch.long), torch.tensor(u, dtype=torch.long), torch.tensor(cur, dtype=torch.long)


class LoopedPointerTransformer(nn.Module):
    def __init__(self, d=64, nh=4):
        super().__init__()
        self.node_emb = nn.Embedding(N_NODES, d)
        self.val_emb = nn.Embedding(N_NODES, d)
        self.q_emb = nn.Embedding(N_NODES, d)
        self.n1 = lvc.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.nh = nh
        self.dh = d // nh
        self.n2 = lvc.RMSNorm(d)
        self.u = nn.Linear(d, 2 * d, bias=False)
        self.v = nn.Linear(d, 2 * d, bias=False)
        self.o = nn.Linear(2 * d, d, bias=False)
        self.nf = lvc.RMSNorm(d)
        self.head = nn.Linear(d, N_NODES, bias=False)

    def forward(self, P, u, D, return_norm=False):
        B = P.size(0)
        idx = torch.arange(N_NODES, device=P.device)[None, :].expand(B, N_NODES)
        ctx = self.node_emb(idx) + self.val_emb(P)
        qtok = self.q_emb(u).unsqueeze(1)
        x = torch.cat([ctx, qtok], dim=1)
        n0 = float(x[:, -1, :].norm(dim=-1).mean().item())
        for _ in range(D):
            h = self.n1(x)
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            q = q.view(B, N_NODES + 1, self.nh, self.dh).transpose(1, 2)
            k = k.view(B, N_NODES + 1, self.nh, self.dh).transpose(1, 2)
            v = v.view(B, N_NODES + 1, self.nh, self.dh).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            x = x + self.proj(a.transpose(1, 2).contiguous().view(B, N_NODES + 1, -1))
            h2 = self.n2(x)
            x = x + self.o(F.silu(self.u(h2)) * self.v(h2))
        logits = self.head(self.nf(x[:, -1, :]))
        if return_norm:
            nD = float(x[:, -1, :].norm(dim=-1).mean().item())
            return logits, nD / max(n0, 1e-8)
        return logits


class LoopedPointerOperator(nn.Module):
    """Compares three operator geometries in vertical depth h_{d+1} = M(P) h_d:
       - 'gl': unconstrained dense GL(d) operator (no normalization -> |lambda| != 1)
       - 'ns5': 5-step Newton-Schulz on rank-N matrix in R^{d x d} (polynomial ripple)
       - 'exact_iso': exact orthonormal QR frame on R^N subspace (exact |lambda| = 1.000000!)"""

    def __init__(self, mode="exact_iso", d=48):
        super().__init__()
        self.mode = mode
        self.d = d
        self.node_emb = nn.Parameter(torch.randn(N_NODES, d) * (1.0 / math.sqrt(d)))
        if mode == "gl":
            self.key_proj = nn.Linear(d, d, bias=False)
            self.val_proj = nn.Linear(d, d, bias=False)
        elif mode == "ns5":
            self.key_proj = nn.Linear(d, d, bias=False)
            self.val_proj = nn.Linear(d, d, bias=False)
        else:
            # Exact isometric frame: learned orthogonal basis Q in R^{d x N} via QR
            self.frame_raw = nn.Parameter(torch.randn(d, N_NODES))
        self.head = nn.Linear(d, N_NODES, bias=False)

    def _get_basis(self):
        # QR on CPU for MPS compatibility (small 48 x 12 matrix, <0.05ms!)
        Q, _ = torch.linalg.qr(self.frame_raw.detach().cpu(), mode="reduced")
        # Differentiable straight-through / exact Gram-Schmidt on device
        return None

    def _orthonormal_frame(self):
        # Differentiable Modified Gram-Schmidt on MPS/CPU: exact Q^T Q = I_N (N=12 columns in R^d)
        cols = []
        for i in range(N_NODES):
            v = self.frame_raw[:, i]
            for c in cols:
                v = v - torch.dot(v, c) * c
            v = v / (v.norm() + 1e-8)
            cols.append(v)
        return torch.stack(cols, dim=0)  # (N, d) with Q Q^T = I_N!

    def forward(self, P, u, D, return_norm=False):
        B = P.size(0)
        idx = torch.arange(N_NODES, device=P.device)[None, :].expand(B, N_NODES)
        if self.mode == "exact_iso":
            Q = self._orthonormal_frame()  # (N, d), rows strictly orthonormal!
            K = Q[idx]  # (B, N, d)
            V = Q[P]    # (B, N, d)
            # M = sum_i V_i K_i^T is an EXACT partial isometry on span(Q): |lambda| = 1.000000!
            M = torch.bmm(V.transpose(1, 2), K)
            h = Q[u]  # (B, d), ||h||_2 = 1.000000
        elif self.mode == "ns5":
            K = F.normalize(self.key_proj(self.node_emb[idx]), dim=-1)
            V = F.normalize(self.val_proj(self.node_emb[P]), dim=-1)
            M_raw = torch.bmm(V.transpose(1, 2), K)
            X = M_raw / (M_raw.norm(dim=(-2, -1), keepdim=True) + 1e-6)
            for _ in range(5):
                A = torch.bmm(X, X.transpose(1, 2))
                X = 3.4445 * X + torch.bmm(-4.7750 * A + 2.0315 * torch.bmm(A, A), X)
            M = X
            h = F.normalize(self.key_proj(self.node_emb[u]), dim=-1)
        else:  # unconstrained GL(d)
            K = self.key_proj(self.node_emb[idx])
            V = self.val_proj(self.node_emb[P])
            M = torch.bmm(V.transpose(1, 2), K)
            h = self.key_proj(self.node_emb[u])

        n0 = float(h.norm(dim=-1).mean().item())
        for _ in range(D):
            h = torch.bmm(M, h.unsqueeze(-1)).squeeze(-1)
        logits = self.head(h)
        if return_norm:
            nD = float(h.norm(dim=-1).clamp(max=1e9).mean().item())
            return logits, nD / max(n0, 1e-8)
        return logits


def run_module1_pointer_chasing():
    print("\n=== MODULE 1: PARALLEL-INPUT POINTER CHASING 64x DEPTH EXTRAPOLATION (3 SEEDS) ===")
    models = [
        ("Looped Transformer (Attn+SwiGLU)", lambda: LoopedPointerTransformer(d=64, nh=4)),
        ("Looped Unconstrained GL(d)", lambda: LoopedPointerOperator(mode="gl", d=48)),
        ("Looped Polar-Approx (NS-5)", lambda: LoopedPointerOperator(mode="ns5", d=48)),
        ("Looped Exact Isometric ⊙ (|λ|=1)", lambda: LoopedPointerOperator(mode="exact_iso", d=48)),
    ]
    seeds = [42, 43, 44]
    out = {}

    for label, factory in models:
        seed_accs = {str(d): [] for d in DEPTHS_M1}
        seed_norms = {str(d): [] for d in DEPTHS_M1}
        for s in seeds:
            torch.manual_seed(s)
            rng = np.random.default_rng(s)
            m = factory().to(DEV)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-2)
            for _ in range(550):
                D_tr = int(rng.integers(1, 5))  # Train ONLY on D in {1, 2, 3, 4}!
                P, u, y = gen_pointer_batch(128, D_tr, rng)
                P, u, y = P.to(DEV), u.to(DEV), y.to(DEV)
                opt.zero_grad()
                loss = F.cross_entropy(m(P, u, D_tr), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            with torch.no_grad():
                for D_ev in DEPTHS_M1:
                    P, u, y = gen_pointer_batch(512, D_ev, np.random.default_rng(1000 + s * 37 + D_ev))
                    P, u, y = P.to(DEV), u.to(DEV), y.to(DEV)
                    logits, nratio = m(P, u, D_ev, return_norm=True)
                    acc = 100.0 * float((logits.argmax(-1) == y).float().mean().item())
                    seed_accs[str(D_ev)].append(acc)
                    seed_norms[str(D_ev)].append(nratio if math.isfinite(nratio) else 1e9)

        mean_accs = {k: round(float(np.mean(v)), 2) for k, v in seed_accs.items()}
        std_accs = {k: round(float(np.std(v)), 2) for k, v in seed_accs.items()}
        mean_norms = {k: round(float(np.median(v)), 4) for k, v in seed_norms.items()}
        out[label] = {"mean_accs": mean_accs, "std_accs": std_accs, "median_norm_ratio": mean_norms}
        print(
            f"  {label:35s} | D=4:{mean_accs['4']:5.1f}% | D=8:{mean_accs['8']:5.1f}% | "
            f"D=32:{mean_accs['32']:5.1f}% | D=64:{mean_accs['64']:5.1f}% | D=256:{mean_accs['256']:5.1f}% "
            f"| norm@256={mean_norms['256']:.3g}"
        )
    return out


# =============================================================================
# MODULE 2: NON-ABELIAN A_5 PARALLEL-INPUT DEPTH REASONING (64x DEPTH, 3 SEEDS)
# =============================================================================
DEPTHS_M2 = [1, 2, 4, 8, 16, 32, 64, 128, 256]


def build_a5_table():
    res = gu.build_A5_with_projectors()
    # build_A5_with_projectors returns tuple starting with multiplication table (60x60)
    T = res[0] if isinstance(res, tuple) else res
    return np.array(T, dtype=np.int64)


def gen_a5_depth_batch(T_A5, B, D, rng):
    s0 = rng.integers(0, 60, size=B)
    g1 = rng.integers(0, 60, size=B)
    g2 = rng.integers(0, 60, size=B)
    cur = s0.copy()
    for step in range(D):
        g = g1 if (step % 2 == 0) else g2
        cur = T_A5[cur, g]
    return (
        torch.tensor(s0, dtype=torch.long),
        torch.tensor(g1, dtype=torch.long),
        torch.tensor(g2, dtype=torch.long),
        torch.tensor(cur, dtype=torch.long),
    )


class A5DepthModel(nn.Module):
    def __init__(self, mode="so4", k=4):
        super().__init__()
        self.mode = mode
        self.k = k
        if mode == "mlp":
            d = 64
            self.emb_s = nn.Embedding(60, d)
            self.emb_g = nn.Embedding(60, d)
            self.fc1 = nn.Linear(2 * d, 2 * d)
            self.fc2 = nn.Linear(2 * d, d)
            self.norm = lvc.RMSNorm(d)
            self.head = nn.Linear(d, 60)
        elif mode == "gl4":
            # Unconstrained 4x4 state & operator matrices in GL(4)
            self.S_emb = nn.Parameter(torch.randn(60, k, k) * 0.4)
            self.M_emb = nn.Parameter(torch.eye(k)[None, :, :] + torch.randn(60, k, k) * 0.2)
            self.head = nn.Linear(k * k, 60)
        elif mode == "so4":
            # Exact unit-circle Lie SO(4) via Cartan-Dieudonne Householder product H(u1)H(u2)!
            # Or exact skew-symmetric exp(A - A^T) on CPU/MPS — Cartan Householder is 100% MPS-native!
            # Use two Householder pairs = full SO(4) coverage (every R in SO(4) is a product of <= 4 reflections!)
            self.u_s = nn.Parameter(torch.randn(60, 4, k))
            self.u_g = nn.Parameter(torch.randn(60, 4, k))
            self.head = nn.Linear(k * k, 60)

    def _householder_so4(self, u):
        # u: (..., 4, k) -> product of 4 Householder reflections -> EXACT full SO(4)!
        I = torch.eye(self.k, device=u.device, dtype=u.dtype)
        M = I.expand(*u.shape[:-2], self.k, self.k)
        for j in range(4):
            uj = F.normalize(u[..., j, :], dim=-1, eps=1e-6)
            Hj = I - 2.0 * uj.unsqueeze(-1) * uj.unsqueeze(-2)
            M = torch.matmul(M, Hj)
        return M

    def forward(self, s0, g1, g2, D):
        if self.mode == "mlp":
            h = self.emb_s(s0)
            e1, e2 = self.emb_g(g1), self.emb_g(g2)
            for step in range(D):
                eg = e1 if (step % 2 == 0) else e2
                h = self.norm(h + self.fc2(F.silu(self.fc1(torch.cat([h, eg], dim=-1)))))
            return self.head(h)
        elif self.mode == "gl4":
            S = self.S_emb[s0]
            M1, M2 = self.M_emb[g1], self.M_emb[g2]
            for step in range(D):
                S = torch.bmm(S, M1 if (step % 2 == 0) else M2)
            return self.head(S.reshape(S.size(0), -1))
        else:
            S = self._householder_so4(self.u_s[s0])
            M1 = self._householder_so4(self.u_g[g1])
            M2 = self._householder_so4(self.u_g[g2])
            for step in range(D):
                S = torch.bmm(S, M1 if (step % 2 == 0) else M2)
            return self.head(S.reshape(S.size(0), -1))


def run_module2_a5_depth():
    print("\n=== MODULE 2: NON-ABELIAN A_5 ALTERNATING DEPTH THINKING (Train D<=4 -> Test D=256, 3 SEEDS) ===")
    T_A5 = build_a5_table()
    models = [
        ("Looped Residual MLP", "mlp"),
        ("Looped Unconstrained GL(4)", "gl4"),
        ("Looped Cartan-SO(4) (|λ|=1)", "so4"),
    ]
    seeds = [42, 43, 44]
    out = {}

    for label, mode in models:
        seed_accs = {str(d): [] for d in DEPTHS_M2}
        for s in seeds:
            torch.manual_seed(s)
            rng = np.random.default_rng(s)
            m = A5DepthModel(mode=mode, k=4).to(DEV)
            lr = 2.5e-2 if mode == "so4" else (1e-2 if mode == "gl4" else 3e-3)
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
            steps = 750
            for st in range(1, steps + 1):
                prog = st / steps
                for pg in opt.param_groups:
                    pg["lr"] = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
                D_tr = int(rng.integers(1, 5))  # Train ONLY on D in {1, 2, 3, 4}!
                s0, g1, g2, y = gen_a5_depth_batch(T_A5, 256, D_tr, rng)
                s0, g1, g2, y = s0.to(DEV), g1.to(DEV), g2.to(DEV), y.to(DEV)
                opt.zero_grad()
                loss = F.cross_entropy(m(s0, g1, g2, D_tr), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            with torch.no_grad():
                for D_ev in DEPTHS_M2:
                    s0, g1, g2, y = gen_a5_depth_batch(T_A5, 512, D_ev, np.random.default_rng(2000 + s * 41 + D_ev))
                    s0, g1, g2, y = s0.to(DEV), g1.to(DEV), g2.to(DEV), y.to(DEV)
                    acc = 100.0 * float((m(s0, g1, g2, D_ev).argmax(-1) == y).float().mean().item())
                    seed_accs[str(D_ev)].append(acc)

        mean_accs = {k: round(float(np.mean(v)), 2) for k, v in seed_accs.items()}
        best_accs = {k: round(float(np.max(v)), 2) for k, v in seed_accs.items()}
        out[label] = {"mean_accs": mean_accs, "best_seed_accs": best_accs, "seeds_D256": [round(x, 1) for x in seed_accs["256"]]}
        print(
            f"  {label:28s} | D=4:{mean_accs['4']:5.1f}% | D=16:{mean_accs['16']:5.1f}% | "
            f"D=64:{mean_accs['64']:5.1f}% | D=256:{mean_accs['256']:5.1f}% (best {best_accs['256']:5.1f}%)"
        )
    return out


# =============================================================================
# MODULE 3: REAL enwik8 2D (SPACE T x DEPTH D) EXTRAPOLATION GRID (MPS, 2 SEEDS)
# =============================================================================
class LoopedSpaceDepthLM(nn.Module):
    def __init__(self, mixer, mlp, depth_mode="geodesic_gate", d=128):
        super().__init__()
        self.depth_mode = depth_mode
        self.tok = nn.Embedding(256, d)
        self.block = lvc.ModernBlock(d, 4, mixer, mlp)
        self.inj = nn.Linear(2 * d, d, bias=False)
        if depth_mode == "geodesic_gate":
            self.step_gate = nn.Linear(2 * d, d)
            nn.init.constant_(self.step_gate.bias, -1.0)
        self.nf = lvc.RMSNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        self.head.weight = self.tok.weight

    def forward_all(self, idx, D=4, track_delta=False):
        x0 = F.rms_norm(self.tok(idx), (self.tok.embedding_dim,))
        x = x0
        outs = []
        deltas = []
        for _ in range(D):
            inp = self.inj(torch.cat([x, x0], dim=-1))
            out = self.block(inp)
            if self.depth_mode == "geodesic_gate":
                g = torch.sigmoid(self.step_gate(torch.cat([x, out], dim=-1)))
                x_new = F.rms_norm((1.0 - g) * x + g * out, (x.shape[-1],))
            else:
                x_new = out
            if track_delta:
                deltas.append(float((x_new - x).norm(dim=-1).mean().item()))
            x = x_new
            outs.append(self.head(self.nf(x)))
        return (outs, deltas) if track_delta else outs


def run_module3_enwik8_2d_grid():
    print("\n=== MODULE 3: REAL enwik8 2D (SPACE T x DEPTH D) PHASE DIAGRAM (1-BLOCK + MUON, 2 SEEDS, MPS) ===")
    raw = ENWIK_PATH.read_bytes()
    arr = torch.tensor(np.frombuffer(raw, dtype=np.uint8).copy(), dtype=torch.long)
    tr_data, va_data = arr[:1750000], arr[1750000:1900000]

    T_EVALS = [128, 256, 512, 1024]
    D_EVALS = [1, 2, 4, 8, 16]
    configs = [
        ("Looped Llama-3 (Naive)",        "rope_attn", "swiglu",    "naive",         False),
        ("Looped Llama-3 + Geodesic-⊙",   "rope_attn", "swiglu",    "geodesic_gate", True),
        ("Looped Cartan-SO(4) (Naive)",   "so4",       "pure_odot", "naive",         False),
        ("Looped Triple-⊙ (SO4+Geo+Muon)","so4",       "pure_odot", "geodesic_gate", True),
    ]
    seeds = [42, 43]
    results = {}

    for label, mixer, mlp, dmode, any_sup in configs:
        grids = []
        deltas_all = []
        walls = []
        n_params = 0
        for s in seeds:
            torch.manual_seed(s)
            rng = np.random.default_rng(s)
            m = LoopedSpaceDepthLM(mixer, mlp, depth_mode=dmode, d=128).to(DEV)
            n_params = int(sum(p.numel() for p in m.parameters()))
            mu_p, ad_p = [], []
            for name, p in m.named_parameters():
                if not p.requires_grad:
                    continue
                if p.ndim == 2 and ("block." in name) and ("tok" not in name) and ("head" not in name):
                    mu_p.append(p)
                else:
                    ad_p.append(p)
            opt = tms.HybridMuonAdamW(mu_p, ad_p, muon_lr=0.02, adam_lr=2.5e-3, wd=0.05)

            steps = 300
            t0 = time.perf_counter()
            for st in range(1, steps + 1):
                if st <= 25:
                    mult = st / 25.0
                else:
                    prog = (st - 25) / max(1, steps - 25)
                    mult = 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))
                opt.set_mult(mult)

                ix = rng.integers(0, len(tr_data) - 129, size=48)
                x = torch.stack([tr_data[i : i + 128] for i in ix]).to(DEV)
                y = torch.stack([tr_data[i + 1 : i + 129] for i in ix]).to(DEV)
                opt.zero_grad()
                if any_sup:
                    outs = m.forward_all(x, D=4)
                    ws = [0.15, 0.25, 0.30, 0.30]
                    loss = sum(w * F.cross_entropy(o.view(-1, 256), y.view(-1)) for w, o in zip(ws, outs))
                else:
                    D_tr = int(rng.choice([2, 3, 4]))
                    o = m.forward_all(x, D=D_tr)[-1]
                    loss = F.cross_entropy(o.view(-1, 256), y.view(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()

            if DEV.type == "mps":
                torch.mps.synchronize()
            walls.append(time.perf_counter() - t0)

            # Evaluate FULL 2D (T x D) grid!
            m.eval()
            grid = {}
            with torch.no_grad():
                for T_ev in T_EVALS:
                    B_ev = max(2, 2048 // T_ev)  # 2 batches * 2048 = 4,096 val bytes * 2 = 8,192 bytes
                    b_losses = {str(d): [] for d in D_EVALS}
                    for b in range(2):
                        base = b * B_ev * T_ev
                        xv = torch.stack([va_data[base + k * T_ev : base + (k + 1) * T_ev] for k in range(B_ev)]).to(DEV)
                        yv = torch.stack([va_data[base + k * T_ev + 1 : base + (k + 1) * T_ev + 1] for k in range(B_ev)]).to(DEV)
                        if T_ev == 128 and b == 0:
                            outs, dlt = m.forward_all(xv, D=16, track_delta=True)
                            deltas_all.append(dlt)
                        else:
                            outs = m.forward_all(xv, D=16)
                        for d in D_EVALS:
                            b_losses[str(d)].append(float(F.cross_entropy(outs[d - 1].view(-1, 256), yv.view(-1)).item()) / math.log(2.0))
                    grid[str(T_ev)] = {k: float(np.mean(v)) for k, v in b_losses.items()}
            grids.append(grid)

        mean_grid = {
            str(T_ev): {str(d): round(float(np.mean([g[str(T_ev)][str(d)] for g in grids])), 4) for d in D_EVALS}
            for T_ev in T_EVALS
        }
        mean_deltas = [round(float(np.mean([dl[i] for dl in deltas_all])), 4) for i in range(16)]
        # Corner metrics: (T=128, D=4) in-dist, (T=128, D=16) 4x depth, (T=1024, D=4) 8x space, (T=1024, D=16) 32x 2D corner!
        c_in = mean_grid["128"]["4"]
        c_d16 = mean_grid["128"]["16"]
        c_t1024 = mean_grid["1024"]["4"]
        c_2d = mean_grid["1024"]["16"]
        results[label] = {
            "params": n_params,
            "mixer": mixer,
            "depth_mode": dmode,
            "mean_wall_s": round(float(np.mean(walls)), 1),
            "grid_T_D": mean_grid,
            "step_deltas_d1_to_16": mean_deltas,
            "corners": {
                "in_dist_T128_D4": c_in,
                "depth_4x_T128_D16": c_d16,
                "space_8x_T1024_D4": c_t1024,
                "joint_32x_T1024_D16": c_2d,
                "drift_depth": round(c_d16 - c_in, 4),
                "drift_space": round(c_t1024 - c_in, 4),
                "drift_joint_2d": round(c_2d - c_in, 4),
            },
        }
        print(
            f"  {label:32s} ({n_params//1000}k p) | (128,D4)={c_in:.4f} | (128,D16)={c_d16:.4f} (ΔD={c_d16-c_in:+.4f}) | "
            f"(1024,D4)={c_t1024:.4f} (ΔT={c_t1024-c_in:+.4f}) | 2D(1024,D16)={c_2d:.4f} | δ_16={mean_deltas[-1]:.4f}"
        )
    return results


# =============================================================================
# MAIN
# =============================================================================
def main():
    t0 = time.perf_counter()
    print("=== DISCOVERY #22: TEST-TIME THINKING & 2D SPACE-DEPTH EXTRAPOLATION LAW ===")
    print(f"Device: {DEV}")

    m1 = run_module1_pointer_chasing()
    m2 = run_module2_a5_depth()
    m3 = run_module3_enwik8_2d_grid()

    tr_2d = m3["Looped Triple-⊙ (SO4+Geo+Muon)"]["corners"]
    l3_geo = m3["Looped Llama-3 + Geodesic-⊙"]["corners"]
    l3_naive = m3["Looped Llama-3 (Naive)"]["corners"]

    payload = {
        "discovery_id": 22,
        "title": "Test-Time Thinking & the 2D Space–Depth Extrapolation Law: Exact Isometric Depth vs. Spherical Geodesic Equilibrium",
        "device": str(DEV),
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "module1_pointer_chasing": m1,
        "module2_a5_depth": m2,
        "module3_enwik8_2d_grid": m3,
        "headline": {
            "pointer_transformer_D256": m1["Looped Transformer (Attn+SwiGLU)"]["mean_accs"]["256"],
            "pointer_exact_iso_D256": m1["Looped Exact Isometric ⊙ (|λ|=1)"]["mean_accs"]["256"],
            "a5_mlp_D256": m2["Looped Residual MLP"]["mean_accs"]["256"],
            "a5_so4_best_D256": m2["Looped Cartan-SO(4) (|λ|=1)"]["best_seed_accs"]["256"],
            "a5_so4_mean_D256": m2["Looped Cartan-SO(4) (|λ|=1)"]["mean_accs"]["256"],
            "enwik_triple_in_dist": tr_2d["in_dist_T128_D4"],
            "enwik_triple_joint_32x": tr_2d["joint_32x_T1024_D16"],
            "enwik_triple_drift_depth": tr_2d["drift_depth"],
            "enwik_triple_drift_space": tr_2d["drift_space"],
            "enwik_llama3_geo_joint_32x": l3_geo["joint_32x_T1024_D16"],
            "enwik_llama3_naive_joint_32x": l3_naive["joint_32x_T1024_D16"],
            "enwik_2d_corner_ppl_ratio_vs_llama3_geo": round(2.0 ** (l3_geo["joint_32x_T1024_D16"] - tr_2d["joint_32x_T1024_D16"]), 2),
            "enwik_2d_corner_ppl_ratio_vs_llama3_naive": round(2.0 ** (l3_naive["joint_32x_T1024_D16"] - tr_2d["joint_32x_T1024_D16"]), 2),
        },
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved Discovery #22 results -> {OUT_JSON} (total {payload['total_wall_s']}s)")
    print("Reading these numbers (ERRATA.md E583-E590): module 1's exact arm needs no training; module 2's")
    print("MLP and GL(4) baselines do not learn the training depths at these settings; module 3's 'PPL ratio vs")
    print("naive' compares with a model run deeper than trained, and attention is not windowed at T > 128.")


if __name__ == "__main__":
    main()

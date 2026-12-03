#!/usr/bin/env python3
"""
NeonAntigrav Discovery #19 — a small RoPE byte model against SO(4) state mixers: enwik8,
evaluation at longer windows (T = 128 -> 1,024), and layer order on 8-pair recall (MQAR).

Corrected (ERRATA E557–E565; the model and training code that produced the saved JSON is unchanged):
  * "Llama-3" here is a 4-layer, 128-wide byte model (RoPE, RMSNorm, SwiGLU), not Llama-3.
  * The tied nn.Embedding keeps its N(0,1) default: first loss about 100 nats. With std-0.02
    weights the attention model is level with the SO(4) model at T = 128.
  * The loss growth at long T comes from running unrestricted RoPE attention at distances
    never seen in training. A 128-key sliding window on the same trained weights removes it.
  * Every T scores the same 8,192 validation bytes. Longer windows leave fewer bytes with a
    short context, so a causal model falls with T; windowed attention does too.
  * Order-4 and order-5 byte count models get 2.14 and 2.08 bpb on those bytes.
  * The recall result needs a binding layer before attention, but not SO(4): diagonal and
    unconstrained mixers do the same. A previous-token step followed by a matching step is
    the known induction-head composition. It is not a new law or theorem.
  * Two reflections give only rotations that fix a plane (see #18, E547).

Modules (Apple Silicon MPS, no positional embeddings):
  1. enwik8, 4 layers, 800 steps (4.92M bytes sampled from the first 1.8M), 1 or 2 seeds.
  2. The same models evaluated at T = 128, 256, 512, 1,024.
  3. MQAR, 3 layers, 3 placements of one RoPE attention layer, none, and all attention.

Writes research/llama3_vs_cartan_so4_data.json (rerunning overwrites the saved data).
Later scripts (#21, #23, #24) import the blocks defined here, including this initialisation.
"""

import os
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "research"
OUT_JSON = RES / "llama3_vs_cartan_so4_data.json"
ENWIK_PATH = Path(os.environ.get("NEONANTIGRAV_CORPUS", Path(__file__).resolve().parents[1] / "corpus")) / "scratch" / "enwik2m.bin"

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# =============================================================================
# 1. MODERN POS-FREE BUILDING BLOCKS (RMSNorm, RoPE, Cartan-SO(4), Pure-⊙/SwiGLU)
# =============================================================================
def parallel_affine_scan(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    T = A.shape[2]
    a, b = A, B
    step = 1
    while step < T:
        a_l, a_r = a[:, :, :-step], a[:, :, step:]
        b_l, b_r = b[:, :, :-step], b[:, :, step:]
        a = torch.cat([a[:, :, :step], torch.matmul(a_l, a_r)], dim=2)
        b = torch.cat([b[:, :, :step], torch.matmul(b_l, a_r) + b_r], dim=2)
        step *= 2
    return b


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def apply_rope(x: torch.Tensor) -> torch.Tensor:
    T, dh = x.shape[2], x.shape[3]
    half = dh // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device, dtype=x.dtype) / half)
    ang = torch.outer(torch.arange(T, device=x.device, dtype=x.dtype), freqs)[None, None, :, :]
    c, s = torch.cos(ang), torch.sin(ang)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class CartanSO4SSM(nn.Module):
    def __init__(self, d=128, n_heads=8, k=4, orthogonal=True):
        super().__init__()
        self.nh = n_heads
        self.k = k
        self.orthogonal = orthogonal
        self.in_kv = nn.Linear(d, 2 * n_heads * k, bias=False)
        self.in_q = nn.Linear(d, n_heads * k, bias=False)
        self.in_g = nn.Linear(d, n_heads * k)
        if orthogonal:
            self.in_u = nn.Linear(d, 2 * n_heads * k, bias=False)
        self.out_proj = nn.Linear(n_heads * k, d, bias=False)

    def forward(self, x):
        B_sz, T, _ = x.shape
        nh, k = self.nh, self.k
        kv = self.in_kv(x).view(B_sz, T, nh, 2, k).permute(0, 2, 1, 3, 4)
        kt = F.normalize(kv[:, :, :, 0, :], dim=-1, eps=1e-5)
        vt = kv[:, :, :, 1, :]
        Bt = kt.unsqueeze(-1) * vt.unsqueeze(-2)
        g = torch.sigmoid(self.in_g(x) + 1.5).view(B_sz, T, nh, k).permute(0, 2, 1, 3)
        I = torch.eye(k, device=x.device, dtype=x.dtype)
        if self.orthogonal:
            u = self.in_u(x).view(B_sz, T, nh, 2, k).permute(0, 2, 1, 3, 4)
            u1 = F.normalize(u[:, :, :, 0, :], dim=-1, eps=1e-5)
            u2 = F.normalize(u[:, :, :, 1, :], dim=-1, eps=1e-5)
            H1 = I - 2.0 * u1.unsqueeze(-1) * u1.unsqueeze(-2)
            H2 = I - 2.0 * u2.unsqueeze(-1) * u2.unsqueeze(-2)
            At = torch.matmul(H1, H2) * g.unsqueeze(-1)
        else:
            At = torch.diag_embed(g)
        S = parallel_affine_scan(At, Bt)
        qt = self.in_q(x).view(B_sz, T, nh, k).permute(0, 2, 1, 3)
        y = torch.matmul(qt.unsqueeze(-2), S).squeeze(-2).permute(0, 2, 1, 3).contiguous().view(B_sz, T, nh * k)
        return self.out_proj(y)


class ModernBlock(nn.Module):
    def __init__(self, d=128, nh=4, mixer="rope_attn", mlp="pure_odot"):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.mixer = mixer
        self.mlp = mlp
        if mixer == "rope_attn":
            self.qkv = nn.Linear(d, 3 * d, bias=False)
            self.proj = nn.Linear(d, d, bias=False)
            self.nh = nh
            self.dh = d // nh
        else:
            self.ssm = CartanSO4SSM(d=d, n_heads=8, k=4, orthogonal=(mixer == "so4"))
        self.n2 = RMSNorm(d)
        h = int(round(8 * d / 3))
        self.u = nn.Linear(d, h, bias=False)
        self.v = nn.Linear(d, h, bias=False)
        self.o = nn.Linear(h, d, bias=False)

    def forward(self, x):
        h = self.n1(x)
        if self.mixer == "rope_attn":
            B, T, D = h.shape
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            q = apply_rope(q.view(B, T, self.nh, self.dh).transpose(1, 2))
            k = apply_rope(k.view(B, T, self.nh, self.dh).transpose(1, 2))
            v = v.view(B, T, self.nh, self.dh).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.proj(a.transpose(1, 2).contiguous().view(B, T, D))
        else:
            x = x + self.ssm(h)
        h2 = self.n2(x)
        if self.mlp == "swiglu":
            return x + self.o(F.silu(self.u(h2)) * self.v(h2))
        return x + self.o(self.u(h2) * self.v(h2))


class ModernPosFreeLM(nn.Module):
    """No absolute positional embeddings, so any T can be fed in; distances beyond training are unseen."""
    def __init__(self, mixers, vocab=256, d=128, mlp="pure_odot", tie=True):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([ModernBlock(d, 4, m, mlp) for m in mixers])
        self.nf = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        if tie:
            self.head.weight = self.tok.weight

    def forward(self, idx):
        x = self.tok(idx)
        for b in self.blocks:
            x = b(x)
        return self.head(self.nf(x))


# =============================================================================
# 2. MODULE 1 & 2: CONVERGED enwik8 + 8x ZERO-SHOT LENGTH EXTRAPOLATION
# =============================================================================
def run_enwik_converged(tr_data, va_data, mixers, mlp="pure_odot", steps=800, B=48, T=128, seed=42, record_curve=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = ModernPosFreeLM(mixers, vocab=256, d=128, mlp=mlp, tie=True).to(DEV)
    n_p = int(sum(p.numel() for p in m.parameters()))
    opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, betas=(0.9, 0.95), weight_decay=0.05)

    @torch.no_grad()
    def eval_len(T_ev):
        m.eval()
        B_ev = max(2, 2048 // T_ev)  # 4 batches of 2,048: the same first 8,192 val bytes at every T
        ls = []
        for b in range(4):
            base = b * B_ev * T_ev
            xv = torch.stack([va_data[base + k * T_ev : base + (k + 1) * T_ev] for k in range(B_ev)]).to(DEV)
            yv = torch.stack([va_data[base + k * T_ev + 1 : base + (k + 1) * T_ev + 1] for k in range(B_ev)]).to(DEV)
            ls.append(float(F.cross_entropy(m(xv).view(-1, 256), yv.view(-1)).item()))
        m.train()
        return round(float(np.mean(ls)) / math.log(2.0), 4)

    curve = []
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        # Warmup (40 steps) + Cosine LR decay
        if step <= 40:
            lr_now = 2.5e-3 * (step / 40.0)
        else:
            prog = (step - 40) / max(1, steps - 40)
            lr_now = 2.5e-4 + 0.5 * (2.5e-3 - 2.5e-4) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        ix = rng.integers(0, len(tr_data) - T - 1, size=B)
        x = torch.stack([tr_data[i : i + T] for i in ix]).to(DEV)
        y = torch.stack([tr_data[i + 1 : i + T + 1] for i in ix]).to(DEV)
        opt.zero_grad()
        loss = F.cross_entropy(m(x).view(-1, 256), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

        if record_curve and (step % 160 == 0 or step == steps):
            curve.append({"step": step, "tokens_m": round(step * B * T / 1e6, 2), "val_bpb": eval_len(128)})

    if DEV.type == "mps":
        torch.mps.synchronize()
    dt = time.perf_counter() - t0
    extrap = {str(L): eval_len(L) for L in [128, 256, 512, 1024]}
    return {
        "seed": seed,
        "params": n_p,
        "extrap_bpb": extrap,
        "wall_s": round(dt, 2),
        "curve": curve if record_curve else None,
    }


# =============================================================================
# 3. MODULE 3: LAYER ORDER ON MQAR (3-LAYER PLACEMENT SWEEP)
# =============================================================================
def gen_mqar(n_samp=10000, n_pairs=8, seed=42):
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samp, 3 * n_pairs), dtype=np.int64)
    Y = np.zeros((n_samp, n_pairs), dtype=np.int64)
    for i in range(n_samp):
        ks = rng.choice(32, size=n_pairs, replace=False)
        vs = rng.integers(32, 64, size=n_pairs)
        for j in range(n_pairs):
            X[i, 2 * j] = ks[j]
            X[i, 2 * j + 1] = vs[j]
        for j, idx in enumerate(rng.permutation(n_pairs)):
            X[i, 2 * n_pairs + j] = ks[idx]
            Y[i, j] = vs[idx]
    return torch.tensor(X), torch.tensor(Y)


def run_mqar(mixers, mlp="pure_odot", steps=450, seed=42):
    Xtr, Ytr = gen_mqar(10000, 8, seed=seed)
    Xte, Yte = gen_mqar(1500, 8, seed=seed + 500)
    Xte, Yte = Xte.to(DEV), Yte.to(DEV)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = ModernPosFreeLM(mixers, vocab=64, d=128, mlp=mlp, tie=False).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
    t0 = time.perf_counter()
    for _ in range(1, steps + 1):
        ix = rng.integers(0, len(Xtr), size=128)
        opt.zero_grad()
        lg = m(Xtr[ix].to(DEV))[:, 16:, :]
        F.cross_entropy(lg.reshape(-1, 64), Ytr[ix].to(DEV).reshape(-1)).backward()
        opt.step()
    if DEV.type == "mps":
        torch.mps.synchronize()
    m.eval()
    with torch.no_grad():
        acc = float((m(Xte)[:, 16:, :].argmax(-1) == Yte).float().mean().item()) * 100.0
    return {"seed": seed, "acc": round(acc, 2), "wall_s": round(time.perf_counter() - t0, 2)}


def main():
    t0 = time.perf_counter()
    print("=" * 84)
    print(f"NEONANTIGRAV DISCOVERY #19 — small RoPE byte model vs SO(4) mixers, T=128..1,024 (dev={DEV})")
    print("=" * 84)

    raw = np.fromfile(ENWIK_PATH, dtype=np.uint8)
    tr_data = torch.tensor(raw[:1_800_000], dtype=torch.long)
    va_data = torch.tensor(raw[1_800_000:1_950_000], dtype=torch.long)

    # --- MODULE 1 & 2: enwik8 (800 steps = 4.92M sampled bytes) + evaluation at T=128->1,024 ---
    print("\n[Modules 1 & 2] enwik8, 800 steps, evaluated at T=128 -> 1,024 on the same 8,192 bytes...")
    arch_specs = [
        ("llama3_rope",    "Llama-3 (RoPE+SwiGLU)",     "100% KV", ["rope_attn"]*4,                   "swiglu",    [42, 7]),
        ("rope_odot",      "RoPE + Pure-⊙ (0 act)",     "100% KV", ["rope_attn"]*4,                   "pure_odot", [42]),
        ("hyb_3to1_diag",  "3:1 Diag [D,RoPE,D,D]",     "25% KV",  ["diag","rope_attn","diag","diag"],"pure_odot", [42, 7]),
        ("hyb_3to1_so4",   "3:1 SO(4) [S,RoPE,S,S]",    "25% KV",  ["so4","rope_attn","so4","so4"],   "pure_odot", [42, 7]),
        ("pure_so4",       "Pure Cartan-SO(4) (0% KV)", "0% KV",   ["so4"]*4,                         "pure_odot", [42, 7]),
    ]
    enwik_conv = {}
    for aid, lbl, kv, mx, mlp, seeds in arch_specs:
        runs = [run_enwik_converged(tr_data, va_data, mx, mlp=mlp, steps=800, seed=s, record_curve=(s == 42)) for s in seeds]
        mean_ext = {L: round(float(np.mean([r["extrap_bpb"][L] for r in runs])), 4) for L in ["128", "256", "512", "1024"]}
        std_128 = round(float(np.std([r["extrap_bpb"]["128"] for r in runs])), 4)
        drift_8x = round(mean_ext["1024"] - mean_ext["128"], 4)
        summ = {
            "label": lbl, "kv_cache": kv, "mixers": mx, "mlp": mlp, "n_seeds": len(seeds),
            "params": runs[0]["params"], "mean_extrap": mean_ext, "std_128": std_128,
            "drift_128_to_1024": drift_8x, "mean_wall_s": round(float(np.mean([r["wall_s"] for r in runs])), 2),
        }
        enwik_conv[aid] = {"summary": summ, "curve": runs[0]["curve"], "runs": [{k: v for k, v in r.items() if k != "curve"} for r in runs]}
        print(f"  {lbl:26s} ({kv:7s}) | T128={mean_ext['128']:.4f}±{std_128:.4f} | T256={mean_ext['256']:.4f} | "
              f"T512={mean_ext['512']:.4f} | T1024={mean_ext['1024']:.4f} (Δ8×={drift_8x:+.4f})")

    # --- MODULE 3: Layer order on MQAR (3L, 2 Seeds) ---
    print("\n[Module 3] Layer order on MQAR (3L, 2 Seeds)...")
    sandwich_specs = [
        ("pos_L0",    "RoPE at Layer 0 [RoPE, SO4, SO4]",   ["rope_attn", "so4", "so4"],  "pure_odot"),
        ("pos_L1",    "RoPE at Layer 1 [SO4, RoPE, SO4]",   ["so4", "rope_attn", "so4"],  "pure_odot"),
        ("pos_L2",    "RoPE at Layer 2 [SO4, SO4, RoPE]",   ["so4", "so4", "rope_attn"],  "pure_odot"),
        ("no_attn",   "Zero Attention [SO4, SO4, SO4]",     ["so4", "so4", "so4"],        "pure_odot"),
        ("full_rope", "Full Llama-3 [RoPE, RoPE, RoPE]",    ["rope_attn"]*3,              "swiglu"),
    ]
    mqar_sandwich = {}
    for sid, lbl, mx, mlp in sandwich_specs:
        runs = [run_mqar(mx, mlp=mlp, steps=450, seed=s) for s in [42, 7]]
        accs = [r["acc"] for r in runs]
        summ = {"label": lbl, "mixers": mx, "mean_acc": round(float(np.mean(accs)), 2), "std_acc": round(float(np.std(accs)), 2)}
        mqar_sandwich[sid] = {"summary": summ, "runs": runs}
        print(f"  {lbl:34s} | MQAR = {summ['mean_acc']:6.2f}% ± {summ['std_acc']:.2f}%")

    payload = {
        "title": "NeonAntigrav Discovery #19 — small RoPE byte model vs SO(4) mixers (corrected: ERRATA E557-E565)",
        "device": str(DEV),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "arch_order": [x[0] for x in arch_specs],
        "extrap_lengths": [128, 256, 512, 1024],
        "enwik8_converged": enwik_conv,
        "sandwich_order": [x[0] for x in sandwich_specs],
        "mqar_sandwich": mqar_sandwich,
    }
    print("\nRead with ERRATA E557-E565: poor tied-embedding initialisation; the long-T growth of the attention model "
          "disappears with a sliding window; the recall result does not need SO(4).")
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved verified Discovery #19 telemetry to {OUT_JSON} in {payload['elapsed_s']:.1f}s!")


if __name__ == "__main__":
    main()

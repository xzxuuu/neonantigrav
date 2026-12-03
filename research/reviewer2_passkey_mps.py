#!/usr/bin/env python3
"""
Discovery #26 — Module 3B: Curriculum Long-Context Needle-in-a-Haystack Passkey Retrieval
(Train T <= 256 -> Zero-Shot 16x Extrapolation to T = 4,096) on Apple Silicon MPS.

Compares four architectures under identical 4-stage curriculum (T = 32 -> 64 -> 128 -> 256):
  1. Llama-3 (RoPE + SwiGLU, 100% KV)
  2. Pure Cartan-SO(16) Standard (0% KV, g_bias=1.5)
  3. Pure Cartan-SO(16) Convex (1-gamma) Write Gate (0% KV, zero extra params)
  4. 3:1 Cartan-SO(16) [S, RoPE, S, S] (25% KV)

Appends verified results under `module3_passkey_curriculum` in
`research/reviewer2_stress_data.json` without altering the NVIDIA A40 GPU modules.

Corrected 2026-12-02 (ERRATA E614-E617). One seed (42), 192 passkeys per length (96 at 4K for the RoPE arms); keys come from 32
symbols (chance 3.1% per token). The "2.97x at 4K" is a per-token accuracy ratio (98 vs 33 of 384 tokens); exact 4-token
recall at 4K is 0.0% for both, Llama-3 is ahead at 512 and 1K, and CPU seeds 1 and 2 (errata/d26_passkey_rerun.py) give
ratios of 1.64 and 1.47. The Pure SO(16) arms are at chance at every length, including 256: they did not train.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
torch.set_float32_matmul_precision("high")


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def apply_rope(q, k):
    B, H, T, dh = q.shape
    half = dh // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
    pos = torch.arange(T, device=q.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos()[None, None, :, :].to(q.dtype)
    sin = freqs.sin()[None, None, :, :].to(q.dtype)
    q1, q2 = q[..., :half], q[..., half:]
    k1, k2 = k[..., :half], k[..., half:]
    return torch.cat([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1), torch.cat([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1)


class RoPEAttn(nn.Module):
    def __init__(self, d: int, nh: int = 4):
        super().__init__()
        self.nh = nh
        self.dh = d // nh
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.nh, self.dh).transpose(1, 2)
        k = k.view(B, T, self.nh, self.dh).transpose(1, 2)
        v = v.view(B, T, self.nh, self.dh).transpose(1, 2)
        q, k = apply_rope(q, k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


def parallel_affine_scan_so(A, B_in):
    """Exact O(log T) Hillis-Steele parallel affine scan for (A, B) with shape (BH, T, K, K)."""
    T = A.shape[1]
    cur_A, cur_B = A, B_in
    step = 1
    while step < T:
        prev_A = cur_A[:, :-step]
        prev_B = cur_B[:, :-step]
        next_A = cur_A[:, step:]
        next_B = cur_B[:, step:]
        new_A = torch.matmul(prev_A, next_A)
        new_B = torch.matmul(prev_B, next_A) + next_B
        cur_A = torch.cat([cur_A[:, :step], new_A], dim=1)
        cur_B = torch.cat([cur_B[:, :step], new_B], dim=1)
        step <<= 1
    return cur_B


class CartanSOkMixer(nn.Module):
    def __init__(self, d: int, nh: int = 2, k: int = 16, g_bias: float = 1.5, convex_write: bool = False):
        super().__init__()
        self.nh = nh
        self.k = k
        self.convex_write = convex_write
        self.d_in = nh * k
        self.qkv = nn.Linear(d, 3 * self.d_in, bias=False)
        self.u1_p = nn.Linear(d, self.d_in, bias=False)
        self.u2_p = nn.Linear(d, self.d_in, bias=False)
        self.g_p = nn.Linear(d, self.d_in, bias=True)
        nn.init.constant_(self.g_p.bias, g_bias)
        self.out_p = nn.Linear(self.d_in, d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        H, K = self.nh, self.k
        q, k_v, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, H, K).transpose(1, 2).reshape(B * H, T, K)
        k_v = F.normalize(k_v.view(B, T, H, K).transpose(1, 2).reshape(B * H, T, K), dim=-1, eps=1e-6)
        v = v.view(B, T, H, K).transpose(1, 2).reshape(B * H, T, K)
        u1 = F.normalize(self.u1_p(x).view(B, T, H, K).transpose(1, 2).reshape(B * H, T, K), dim=-1, eps=1e-6)
        u2 = F.normalize(self.u2_p(x).view(B, T, H, K).transpose(1, 2).reshape(B * H, T, K), dim=-1, eps=1e-6)
        g = torch.sigmoid(self.g_p(x).view(B, T, H, K).transpose(1, 2).reshape(B * H, T, K))

        if not self.training and T > 256:
            # Exact chunked parallel scan in chunks of 256 -> fast O(T) on MPS even at T=4,096!
            chunk = 256
            I = torch.eye(K, device=x.device, dtype=x.dtype).view(1, 1, K, K)
            S_carry = torch.zeros(B * H, K, K, device=x.device, dtype=x.dtype)
            ys = []
            for s0 in range(0, T, chunk):
                s1 = min(T, s0 + chunk)
                u1c, u2c = u1[:, s0:s1], u2[:, s0:s1]
                gc, kc, vc, qc = g[:, s0:s1], k_v[:, s0:s1], v[:, s0:s1], q[:, s0:s1]
                H1 = I - 2.0 * u1c.unsqueeze(-1) * u1c.unsqueeze(-2)
                H2 = I - 2.0 * u2c.unsqueeze(-1) * u2c.unsqueeze(-2)
                Ac = gc.unsqueeze(-1) * torch.matmul(H1, H2)
                Bc = kc.unsqueeze(-1) * vc.unsqueeze(-2)
                if self.convex_write:
                    Bc = (1.0 - gc).unsqueeze(-1) * Bc
                # Inject carry S_carry into t=0 of chunk: B_0 <- S_carry @ A_0 + B_0
                Bc = Bc.clone()
                Bc[:, 0] = torch.matmul(S_carry, Ac[:, 0]) + Bc[:, 0]
                Sc = parallel_affine_scan_so(Ac, Bc)
                S_carry = Sc[:, -1]
                ys.append(torch.einsum("btk,btkj->btj", qc, Sc))
            y = torch.cat(ys, dim=1)
        else:
            I = torch.eye(K, device=x.device, dtype=x.dtype).view(1, 1, K, K)
            H1 = I - 2.0 * u1.unsqueeze(-1) * u1.unsqueeze(-2)
            H2 = I - 2.0 * u2.unsqueeze(-1) * u2.unsqueeze(-2)
            A = g.unsqueeze(-1) * torch.matmul(H1, H2)
            B_in = k_v.unsqueeze(-1) * v.unsqueeze(-2)
            if self.convex_write:
                B_in = (1.0 - g).unsqueeze(-1) * B_in
            S = parallel_affine_scan_so(A, B_in)
            y = torch.einsum("btk,btkj->btj", q, S)

        y = y.view(B, H, T, K).transpose(1, 2).contiguous().view(B, T, H * K)
        return self.out_p(y)


class PureOdotMLP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        hd = int(round(8 * d / 3))
        self.wu = nn.Linear(d, hd, bias=False)
        self.wv = nn.Linear(d, hd, bias=False)
        self.wo = nn.Linear(hd, d, bias=False)

    def forward(self, x):
        return self.wo(self.wu(x) * self.wv(x))


class SwiGLUMLP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        hd = int(round(8 * d / 3))
        self.wg = nn.Linear(d, hd, bias=False)
        self.wu = nn.Linear(d, hd, bias=False)
        self.wo = nn.Linear(hd, d, bias=False)

    def forward(self, x):
        return self.wo(F.silu(self.wg(x)) * self.wu(x))


class Block(nn.Module):
    def __init__(self, d: int, kind: str, mlp: str):
        super().__init__()
        self.n1 = RMSNorm(d)
        if kind == "rope":
            self.mix = RoPEAttn(d, nh=4)
        elif kind == "so16":
            self.mix = CartanSOkMixer(d, nh=2, k=16, g_bias=1.5, convex_write=False)
        elif kind == "so16_convex":
            self.mix = CartanSOkMixer(d, nh=2, k=16, g_bias=2.2, convex_write=True)
        else:
            raise ValueError(kind)
        self.n2 = RMSNorm(d)
        self.mlp = PureOdotMLP(d) if mlp == "pure_odot" else SwiGLUMLP(d)

    def forward(self, x):
        x = x + self.mix(self.n1(x))
        x = x + self.mlp(self.n2(x))
        return x


class PasskeyLM(nn.Module):
    def __init__(self, mixers, vocab=100, d=128, mlp="pure_odot"):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([Block(d, m, mlp) for m in mixers])
        self.nf = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, x):
        h = self.tok(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.nf(h))


def gen_passkey_batch(B, T, rng, key_len=4):
    X = rng.integers(0, 64, size=(B, T), dtype=np.int64)
    Y = np.full((B, T), -100, dtype=np.int64)
    lo = max(2, int(0.10 * (T - key_len - 8)))
    hi = max(lo + 1, int(0.85 * (T - key_len - 8)))
    for i in range(B):
        pos = int(rng.integers(lo, hi))
        key = rng.integers(64, 96, size=key_len)
        X[i, pos] = 96
        X[i, pos + 1 : pos + 1 + key_len] = key
        q_pos = T - key_len - 1
        X[i, q_pos] = 97
        X[i, q_pos + 1 : T] = key
        Y[i, q_pos : T - 1] = key
    return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)


def run_passkey_curriculum():
    print(f"=== MODULE 3B: CURRICULUM LONG-CONTEXT PASSKEY RETRIEVAL (TRAIN T<=256 -> ZERO-SHOT 16x T=4,096, {DEV}) ===", flush=True)
    configs = [
        ("Llama-3 (RoPE+SwiGLU, 100% KV)",     ["rope", "rope", "rope", "rope"],                   "swiglu"),
        ("Pure Cartan-SO(16) (0% KV)",         ["so16", "so16", "so16", "so16"],                   "pure_odot"),
        ("Pure Cartan-SO(16) Convex (0% KV)",  ["so16_convex", "so16_convex", "so16_convex", "so16_convex"], "pure_odot"),
        ("3:1 Cartan-SO(16) (25% KV)",         ["so16_convex", "rope", "so16_convex", "so16_convex"], "pure_odot"),
    ]
    eval_Ts = [256, 512, 1024, 2048, 4096]
    stages = [(220, [32]), (220, [32, 64]), (260, [64, 128]), (350, [128, 192, 256])]
    total_steps = sum(s for s, _ in stages)
    out = {}

    for label, mixers, mlp in configs:
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        m = PasskeyLM(mixers, vocab=100, d=128, mlp=mlp).to(DEV)
        n_p = int(sum(p.numel() for p in m.parameters()))
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.01)
        has_rope = "rope" in mixers

        t0 = time.perf_counter()
        st = 0
        for st_idx, (n_st, t_choices) in enumerate(stages):
            for _ in range(n_st):
                st += 1
                lr_mult = (st / 40.0) if st <= 40 else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (st - 40) / (total_steps - 40))))
                for pg in opt.param_groups:
                    pg["lr"] = 3e-3 * lr_mult
                T_tr = int(rng.choice(t_choices))
                xb, yb = gen_passkey_batch(48, T_tr, rng)
                xb, yb = xb.to(DEV), yb.to(DEV)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(m(xb).view(-1, 100), yb.view(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            print(f"    [{label}] stage {st_idx + 1}/4 (max T={max(t_choices):3d}) | loss={loss.item():.4f}", flush=True)

        m.eval()
        tok_accs, exact_accs = {}, {}
        with torch.no_grad():
            for T_ev in eval_Ts:
                if not has_rope:
                    # O(T) memory: run large batches cleanly!
                    B_ev, n_batches = 64, 3  # 192 passkeys
                elif T_ev <= 512:
                    B_ev, n_batches = 64, 3  # 192 passkeys
                elif T_ev == 1024:
                    B_ev, n_batches = 16, 12
                elif T_ev == 2048:
                    B_ev, n_batches = 8, 16
                else:
                    B_ev, n_batches = 2, 48  # 96 passkeys (RoPE 4K O(T^2) cap)
                t_ok, e_ok, tot = 0, 0, 0
                ev_rng = np.random.default_rng(7000 + T_ev)
                for _ in range(n_batches):
                    xv, yv = gen_passkey_batch(B_ev, T_ev, ev_rng)
                    xv, yv = xv.to(DEV), yv.to(DEV)
                    preds = m(xv)[:, T_ev - 5 : T_ev - 1, :].argmax(-1)
                    targ = yv[:, T_ev - 5 : T_ev - 1]
                    match = (preds == targ)
                    t_ok += int(match.sum().item())
                    e_ok += int(match.all(dim=-1).sum().item())
                    tot += B_ev
                tok_accs[str(T_ev)] = round(100.0 * t_ok / (tot * 4), 2)
                exact_accs[str(T_ev)] = round(100.0 * e_ok / tot, 2)
                if DEV.type == "mps":
                    torch.mps.empty_cache()
        dt = time.perf_counter() - t0
        out[label] = {
            "params": n_p,
            "kv_pct": int(round(100.0 * sum(1 for x in mixers if x == "rope") / len(mixers))),
            "wall_s": round(dt, 1),
            "tok_acc": tok_accs,
            "exact_acc": exact_accs,
        }
        print(
            f"  PASSKEY {label:34s} | Tok: 256={tok_accs['256']:5.1f}% 512={tok_accs['512']:5.1f}% "
            f"1K={tok_accs['1024']:5.1f}% 2K={tok_accs['2048']:5.1f}% 4K(16x)={tok_accs['4096']:5.1f}% | "
            f"Exact4: 256={exact_accs['256']:5.1f}% 1K={exact_accs['1024']:5.1f}% 4K={exact_accs['4096']:5.1f}% ({dt:.1f}s)",
            flush=True,
        )
        del m, opt
        if DEV.type == "mps":
            torch.mps.empty_cache()
    return out


def main():
    res = run_passkey_curriculum()
    p = Path(__file__).resolve().parent / "reviewer2_stress_data.json"
    data = json.loads(p.read_text())
    data["module3_passkey_curriculum"] = {
        "device": str(DEV),
        "train_curriculum": "T in [32 -> 64 -> 128 -> 256] (strictly <= 256, 1,050 steps)",
        "eval_lengths": [256, 512, 1024, 2048, 4096],
        "models": res,
    }
    data["headline"]["passkey_curr_llama3_256_tok"] = res["Llama-3 (RoPE+SwiGLU, 100% KV)"]["tok_acc"]["256"]
    data["headline"]["passkey_curr_llama3_4k_tok"] = res["Llama-3 (RoPE+SwiGLU, 100% KV)"]["tok_acc"]["4096"]
    data["headline"]["passkey_curr_pure_std_256_tok"] = res["Pure Cartan-SO(16) (0% KV)"]["tok_acc"]["256"]
    data["headline"]["passkey_curr_pure_std_4k_tok"] = res["Pure Cartan-SO(16) (0% KV)"]["tok_acc"]["4096"]
    data["headline"]["passkey_curr_pure_cvx_256_tok"] = res["Pure Cartan-SO(16) Convex (0% KV)"]["tok_acc"]["256"]
    data["headline"]["passkey_curr_pure_cvx_4k_tok"] = res["Pure Cartan-SO(16) Convex (0% KV)"]["tok_acc"]["4096"]
    data["headline"]["passkey_curr_hyb_256_tok"] = res["3:1 Cartan-SO(16) (25% KV)"]["tok_acc"]["256"]
    data["headline"]["passkey_curr_hyb_4k_tok"] = res["3:1 Cartan-SO(16) (25% KV)"]["tok_acc"]["4096"]
    p.write_text(json.dumps(data, indent=2))
    print(f"Updated -> {p}", flush=True)


if __name__ == "__main__":
    main()

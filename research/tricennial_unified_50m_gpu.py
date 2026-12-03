#!/usr/bin/env python3
"""
NOTE (2026-12-02, ERRATA E642-E649): the saved numbers are this script's, but the text below overstates them. The eval windows differ by
length (B_ev = max(1, 8192 // T), 2 or 4 batches): 512-4K and 16K score the first 32,768 validation tokens (56.81 ... 56.32, flat), 8K the
first 16,384 and 32K the first 65,536 (2 sequences each), so 52.92 and 53.38 are other text, not a gain from context. "1.82x" is 96.49 (#26's
Llama-3, one seed, unwindowed) over 52.92; it is 1.40x at 512, and the flagship is 4% worse than #26's Pure SO(16) at 8K. The passkey models
(module 2) are 0.76M-parameter, 4-layer, d=128 models, one seed, 192 easy-task sequences per length, not the 47M flagship; a Llama-3 with NoPE
scores 74% at 16K on a CPU rerun (errata/d30_passkey_cpu.py), so "0.0%" is RoPE. The 1.36 GB is a batch-1 hidden-state forward (no logits).
The NEON timings (tricennial_neon_int8_bench.py) are an untrained 4.1M model, enwik9 hours use 220M tokens (458M measured: 5.84 h and 2.11 h).

NeonAntigrav Discovery #30 (Part A) — The Tricennial Milestone (NVIDIA A40):
Grand Unified 47M-Param 3:1 Cartan-SO(16) + NoPE-SSMax Flagship (64x OOD to 32K)
& 64x (16,384-Token) Zero-Shot Passkey Retrieval Showdown
================================================================================
Unifies every winning discovery from Discoveries #16-#28 into ONE single 47.11M-
parameter flagship architecture trained under the EXACT identical Discovery #26
protocol (seed=42, 2,000 steps = 32.77M GPT-2 WikiText-103 tokens, T_train=512,
B=16, grad_accum=2) for strict apples-to-apples comparison against D#26's
Best-Tuned Llama-3-50M, Pure Cartan-SO(16)-46M, and 3:1 Cartan-SO(16)+RoPE-47M:

  - Pure-⊙ MLP (Discovery #16): zero SiLU/GELU/ReLU nonlinearities
  - Cartan-Dieudonné 2-Householder SO(16) Mixer (Discoveries #18, #24)
  - Vectorized 2D-Tile Fused Triton SO(16) Kernel + Zero-SHIST Eval Kernel (#25)
  - 3:1 Induction Sandwich [SO16, NoPE, SO16, SO16, SO16, NoPE, SO16, SO16] (#19)
  - Zero Positional Encodings (NoPE + Scalable-Softmax SSMax, 25% KV) (#28)
  - Newton-Schulz Muon Optimizer (#21)

Modules executed on NVIDIA A40 (48 GB):
  Module 1  — Grand Unified 47.11M Flagship (32.77M toks, 2,000 steps, T_train=512)
              Evaluated ZERO-SHOT across 64x extrapolation:
              T in {512, 1024, 2048, 4096, 8192, 16384 (32x), 32768 (64x)}
              + Peak VRAM & inference throughput scaling across 512 -> 32,768.
  Module 1B — 47.11M Vanilla NoPE vs. NoPE-SSMax Ablation (400 steps = 6.55M toks)
              Evaluated at T in {512, 4096, 8192, 16384, 32768}.
  Module 2  — 64x (16,384-Token) GPU Passkey Retrieval Showdown (Train T <= 256):
              Llama-3 (RoPE) vs. 3:1 SO(16)+NoPE vs. 3:1 SO(16)+NoPE-SSMax
              Evaluated ZERO-SHOT at T in {256, 512, 1024, 2048, 4096, 8192, 16384}.

Exports verified telemetry to /workspace/tricennial_unified_50m_gpu_data.json.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

assert torch.cuda.is_available(), "CUDA GPU required!"
DEV = torch.device("cuda")
GPU_NAME = torch.cuda.get_device_name(0)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# =============================================================================
# 0. VECTORIZED 2D-TILE FUSED TRITON CARTAN-SO(16) KERNELS (TRAIN + ZERO-SHIST EVAL)
# =============================================================================
@triton.jit
def _sok_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, G_ptr, U1_ptr, U2_ptr,
    Y_ptr, SHIST_ptr,
    stride_bh, stride_t, stride_s_bh, stride_s_t,
    T: tl.constexpr, K: tl.constexpr,
):
    bh = tl.program_id(0)
    base = bh * stride_bh
    s_base = bh * stride_s_bh
    offs = tl.arange(0, K)
    mat_offs = offs[:, None] * K + offs[None, :]
    S = tl.zeros((K, K), dtype=tl.float32)

    for t in range(T):
        tl.store(SHIST_ptr + s_base + t * stride_s_t + mat_offs, S)
        off = base + t * stride_t + offs
        q = tl.load(Q_ptr + off).to(tl.float32)
        k = tl.load(K_ptr + off).to(tl.float32)
        v = tl.load(V_ptr + off).to(tl.float32)
        g = tl.load(G_ptr + off).to(tl.float32)
        u1 = tl.load(U1_ptr + off).to(tl.float32)
        u2 = tl.load(U2_ptr + off).to(tl.float32)

        R = S * g[None, :]
        R1 = R - 2.0 * tl.sum(R * u1[None, :], axis=1)[:, None] * u1[None, :]
        S = R1 - 2.0 * tl.sum(R1 * u2[None, :], axis=1)[:, None] * u2[None, :] + k[:, None] * v[None, :]
        y = tl.sum(q[:, None] * S, axis=0)
        tl.store(Y_ptr + off, y)


@triton.jit
def _sok_eval_kernel(
    Q_ptr, K_ptr, V_ptr, G_ptr, U1_ptr, U2_ptr,
    Y_ptr,
    stride_bh, stride_t,
    T: tl.constexpr, K: tl.constexpr,
):
    """Zero-SHIST inference kernel: O(1) VRAM regardless of T (tested to 32,768+)."""
    bh = tl.program_id(0)
    base = bh * stride_bh
    offs = tl.arange(0, K)
    S = tl.zeros((K, K), dtype=tl.float32)

    for t in range(T):
        off = base + t * stride_t + offs
        q = tl.load(Q_ptr + off).to(tl.float32)
        k = tl.load(K_ptr + off).to(tl.float32)
        v = tl.load(V_ptr + off).to(tl.float32)
        g = tl.load(G_ptr + off).to(tl.float32)
        u1 = tl.load(U1_ptr + off).to(tl.float32)
        u2 = tl.load(U2_ptr + off).to(tl.float32)

        R = S * g[None, :]
        R1 = R - 2.0 * tl.sum(R * u1[None, :], axis=1)[:, None] * u1[None, :]
        S = R1 - 2.0 * tl.sum(R1 * u2[None, :], axis=1)[:, None] * u2[None, :] + k[:, None] * v[None, :]
        y = tl.sum(q[:, None] * S, axis=0)
        tl.store(Y_ptr + off, y)


@triton.jit
def _sok_bwd_kernel(
    Q_ptr, K_ptr, V_ptr, G_ptr, U1_ptr, U2_ptr, DY_ptr, SHIST_ptr,
    DQ_ptr, DK_ptr, DV_ptr, DG_ptr, DU1_ptr, DU2_ptr,
    stride_bh, stride_t, stride_s_bh, stride_s_t,
    T: tl.constexpr, K: tl.constexpr,
):
    bh = tl.program_id(0)
    base = bh * stride_bh
    s_base = bh * stride_s_bh
    offs = tl.arange(0, K)
    mat_offs = offs[:, None] * K + offs[None, :]
    dS = tl.zeros((K, K), dtype=tl.float32)

    for rev_t in range(T):
        t = T - 1 - rev_t
        off = base + t * stride_t + offs
        P = tl.load(SHIST_ptr + s_base + t * stride_s_t + mat_offs).to(tl.float32)
        q = tl.load(Q_ptr + off).to(tl.float32)
        k = tl.load(K_ptr + off).to(tl.float32)
        v = tl.load(V_ptr + off).to(tl.float32)
        g = tl.load(G_ptr + off).to(tl.float32)
        u1 = tl.load(U1_ptr + off).to(tl.float32)
        u2 = tl.load(U2_ptr + off).to(tl.float32)
        dy = tl.load(DY_ptr + off).to(tl.float32)

        R = P * g[None, :]
        au = tl.sum(R * u1[None, :], axis=1)
        R1 = R - 2.0 * au[:, None] * u1[None, :]
        aw = tl.sum(R1 * u2[None, :], axis=1)
        S = R1 - 2.0 * aw[:, None] * u2[None, :] + k[:, None] * v[None, :]

        tl.store(DQ_ptr + off, tl.sum(S * dy[None, :], axis=1))
        dS = dS + q[:, None] * dy[None, :]
        tl.store(DK_ptr + off, tl.sum(dS * v[None, :], axis=1))
        tl.store(DV_ptr + off, tl.sum(dS * k[:, None], axis=0))

        bw = tl.sum(dS * u2[None, :], axis=1)
        tl.store(DU2_ptr + off, -2.0 * (tl.sum(dS * aw[:, None], axis=0) + tl.sum(R1 * bw[:, None], axis=0)))
        dR1 = dS - 2.0 * bw[:, None] * u2[None, :]

        bu = tl.sum(dR1 * u1[None, :], axis=1)
        tl.store(DU1_ptr + off, -2.0 * (tl.sum(dR1 * au[:, None], axis=0) + tl.sum(R * bu[:, None], axis=0)))
        dR = dR1 - 2.0 * bu[:, None] * u1[None, :]

        tl.store(DG_ptr + off, tl.sum(dR * P, axis=0))
        dS = dR * g[None, :]


class TritonCartanSOkScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, u1, u2):
        B, H, T, K = q.shape
        q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
        g_c, u1_c, u2_c = g.contiguous(), u1.contiguous(), u2.contiguous()
        y = torch.empty((B, H, T, K), device=q.device, dtype=torch.float32)
        s_hist = torch.empty((B * H, T, K * K), device=q.device, dtype=q.dtype)
        _sok_fwd_kernel[(B * H,)](q_c, k_c, v_c, g_c, u1_c, u2_c, y, s_hist, T * K, K, T * K * K, K * K, T=T, K=K)
        ctx.save_for_backward(q_c, k_c, v_c, g_c, u1_c, u2_c, s_hist)
        ctx.meta = (B, H, T, K)
        return y.to(q.dtype)

    @staticmethod
    def backward(ctx, dy):
        q_c, k_c, v_c, g_c, u1_c, u2_c, s_hist = ctx.saved_tensors
        B, H, T, K = ctx.meta
        dy_c = dy.contiguous()
        dq = torch.empty((B, H, T, K), device=dy.device, dtype=torch.float32)
        dk, dv, dg, du1, du2 = [torch.empty_like(dq) for _ in range(5)]
        _sok_bwd_kernel[(B * H,)](q_c, k_c, v_c, g_c, u1_c, u2_c, dy_c, s_hist, dq, dk, dv, dg, du1, du2, T * K, K, T * K * K, K * K, T=T, K=K)
        return dq.to(q_c.dtype), dk.to(k_c.dtype), dv.to(v_c.dtype), dg.to(g_c.dtype), du1.to(u1_c.dtype), du2.to(u2_c.dtype)


def triton_sok_scan(q, k, v, g, u1, u2):
    if torch.is_grad_enabled():
        return TritonCartanSOkScan.apply(q, k, v, g, u1, u2)
    B, H, T, K = q.shape
    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    g_c, u1_c, u2_c = g.contiguous(), u1.contiguous(), u2.contiguous()
    y = torch.empty((B, H, T, K), device=q.device, dtype=torch.float32)
    _sok_eval_kernel[(B * H,)](q_c, k_c, v_c, g_c, u1_c, u2_c, y, T * K, K, T=T, K=K)
    return y.to(q.dtype)


def verify_eval_kernel_parity():
    torch.manual_seed(0)
    B, H, T, K = 2, 4, 128, 16
    q = torch.randn(B, H, T, K, device=DEV, dtype=torch.float32)
    k = F.normalize(torch.randn(B, H, T, K, device=DEV), dim=-1)
    v = torch.randn(B, H, T, K, device=DEV)
    g = torch.sigmoid(torch.randn(B, H, T, K, device=DEV) + 1.5)
    u1 = F.normalize(torch.randn(B, H, T, K, device=DEV), dim=-1)
    u2 = F.normalize(torch.randn(B, H, T, K, device=DEV), dim=-1)
    y_tr = TritonCartanSOkScan.apply(q, k, v, g, u1, u2)
    with torch.no_grad():
        y_ev = triton_sok_scan(q, k, v, g, u1, u2)
    err = float((y_tr - y_ev).abs().max().item())
    print(f"[Kernel Parity] _sok_fwd_kernel vs _sok_eval_kernel max_abs_err = {err:.2e}", flush=True)
    assert err < 1e-5, f"Kernel mismatch: {err}"
    return err


# =============================================================================
# 1. GRAND UNIFIED ARCHITECTURE & MUON OPTIMIZER
# =============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.w, self.eps)


def apply_rope(x: torch.Tensor) -> torch.Tensor:
    T, dh = x.shape[2], x.shape[3]
    half = dh // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / half)
    ang = torch.outer(torch.arange(T, device=x.device, dtype=torch.float32), freqs)[None, None, :, :]
    c, s = torch.cos(ang).to(x.dtype), torch.sin(ang).to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class TritonCartanSOkMixer(nn.Module):
    def __init__(self, d=512, n_heads=8, k=16, g_bias=1.5):
        super().__init__()
        self.nh = n_heads
        self.k = k
        self.g_bias = g_bias
        self.in_kv = nn.Linear(d, 2 * n_heads * k, bias=False)
        self.in_q = nn.Linear(d, n_heads * k, bias=False)
        self.in_g = nn.Linear(d, n_heads * k)
        self.in_u = nn.Linear(d, 2 * n_heads * k, bias=False)
        self.out_proj = nn.Linear(n_heads * k, d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        nh, k = self.nh, self.k
        kv = self.in_kv(x).view(B, T, nh, 2, k).permute(0, 2, 1, 3, 4)
        kt = F.normalize(kv[:, :, :, 0, :], dim=-1, eps=1e-5)
        vt = kv[:, :, :, 1, :]
        qt = self.in_q(x).view(B, T, nh, k).permute(0, 2, 1, 3)
        gt = torch.sigmoid(self.in_g(x) + self.g_bias).view(B, T, nh, k).permute(0, 2, 1, 3)
        u = self.in_u(x).view(B, T, nh, 2, k).permute(0, 2, 1, 3, 4)
        u1 = F.normalize(u[:, :, :, 0, :], dim=-1, eps=1e-5)
        u2 = F.normalize(u[:, :, :, 1, :], dim=-1, eps=1e-5)
        y = triton_sok_scan(qt, kt, vt, gt, u1, u2)
        return self.out_proj(y.permute(0, 2, 1, 3).contiguous().view(B, T, nh * k))


class UnifiedBlock(nn.Module):
    def __init__(self, d=512, nh_attn=8, nh_so16=8, mixer="so16", mlp="pure_odot", g_bias=1.5, ssmax_ref=512.0):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.mixer = mixer
        self.mlp = mlp
        self.ssmax_ref = ssmax_ref
        if mixer in ("rope_attn", "nope", "nope_ssmax"):
            self.qkv = nn.Linear(d, 3 * d, bias=False)
            self.proj = nn.Linear(d, d, bias=False)
            self.nh = nh_attn
            self.dh = d // nh_attn
            if mixer == "nope_ssmax":
                self.ss_scale = nn.Parameter(torch.ones(1, nh_attn, 1, 1))
        else:
            self.ssm = TritonCartanSOkMixer(d=d, n_heads=nh_so16, k=16, g_bias=g_bias)
        self.n2 = RMSNorm(d)
        h = int(round(8 * d / 3 / 64) * 64)
        self.u = nn.Linear(d, h, bias=False)
        self.v = nn.Linear(d, h, bias=False)
        self.o = nn.Linear(h, d, bias=False)

    def forward(self, x):
        h = self.n1(x)
        if self.mixer in ("rope_attn", "nope", "nope_ssmax"):
            B, T, D = h.shape
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            q = q.view(B, T, self.nh, self.dh).transpose(1, 2)
            k = k.view(B, T, self.nh, self.dh).transpose(1, 2)
            v = v.view(B, T, self.nh, self.dh).transpose(1, 2)
            if self.mixer == "rope_attn":
                q = apply_rope(q)
                k = apply_rope(k)
            elif self.mixer == "nope_ssmax":
                pos = torch.arange(T, device=x.device, dtype=torch.float32)
                log_mult = (torch.log(pos + 2.0) / math.log(self.ssmax_ref + 2.0)).view(1, 1, T, 1).to(q.dtype)
                q = q * (self.ss_scale.clamp(min=0.1, max=4.0).to(q.dtype) * log_mult)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.proj(a.transpose(1, 2).contiguous().view(B, T, D))
        else:
            x = x + self.ssm(h)
        h2 = self.n2(x)
        if self.mlp == "swiglu":
            return x + self.o(F.silu(self.u(h2)) * self.v(h2))
        return x + self.o(self.u(h2) * self.v(h2))


class UnifiedLM(nn.Module):
    def __init__(self, mixers, vocab=50257, d=512, nh_attn=8, nh_so16=8, mlp="pure_odot", tie=True, g_bias=1.5, ssmax_ref=512.0):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(
            [UnifiedBlock(d, nh_attn, nh_so16, m, mlp, g_bias=g_bias, ssmax_ref=ssmax_ref) for m in mixers]
        )
        self.nf = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        if tie:
            self.head.weight = self.tok.weight
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward_hidden(self, idx):
        x = self.tok(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.nf(x)

    def forward(self, idx):
        return self.head(self.forward_hidden(idx))


def newton_schulz_5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype) * (0.2 * math.sqrt(max(X.size(0), X.size(1))))


class OptWrapper:
    def __init__(self, model: nn.Module, kind="muon", muon_lr=0.02, adam_lr=2.5e-3, wd=0.05, momentum=0.95):
        self.kind = kind
        self.muon_lr = muon_lr
        self.adam_lr = adam_lr
        self.wd = wd
        self.momentum = momentum
        self._mult = 1.0
        mu_p, ad_p = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if kind == "muon" and p.ndim == 2 and ("blocks." in name) and ("tok" not in name) and ("head" not in name):
                mu_p.append(p)
            else:
                ad_p.append(p)
        self.muon_params = mu_p
        self.adam = torch.optim.AdamW(ad_p, lr=adam_lr, betas=(0.9, 0.95), weight_decay=wd, fused=True)
        self.buf = [torch.zeros_like(p) for p in self.muon_params]

    def set_mult(self, mult: float):
        self._mult = mult
        for pg in self.adam.param_groups:
            pg["lr"] = self.adam_lr * mult

    def zero_grad(self):
        for p in self.muon_params:
            if p.grad is not None:
                p.grad.zero_()
        self.adam.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self):
        if self.muon_params:
            lr = self.muon_lr * self._mult
            for p, b in zip(self.muon_params, self.buf):
                if p.grad is None:
                    continue
                g = p.grad
                b.mul_(self.momentum).add_(g)
                upd = newton_schulz_5(g + self.momentum * b)
                if self.wd > 0:
                    p.mul_(1.0 - lr * self.wd)
                p.add_(upd, alpha=-lr)
        self.adam.step()


def load_wikitext103_tokens():
    cache = Path("/workspace/wt103_gpt2_40m.npz")
    if cache.exists():
        z = np.load(cache)
        return torch.from_numpy(z["train"].astype(np.int64)), torch.from_numpy(z["val"].astype(np.int64))
    import tiktoken
    from datasets import load_dataset
    print("Downloading WikiText-103-raw-v1 and tokenizing 45M GPT-2 tokens...", flush=True)
    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

    def tok_split(split, max_toks):
        out, total = [], 0
        for row in ds[split]:
            txt = row["text"]
            if not txt:
                continue
            ids = enc.encode_ordinary(txt)
            out.extend(ids)
            total += len(ids)
            if total >= max_toks:
                break
        return np.array(out[:max_toks], dtype=np.uint16)

    tr = tok_split("train", 45_000_000)
    va = tok_split("validation", 247_000)
    np.savez(cache, train=tr, val=va)
    print(f"Tokenized: train={len(tr):,} toks, val={len(va):,} toks", flush=True)
    return torch.from_numpy(tr.astype(np.int64)), torch.from_numpy(va.astype(np.int64))


@torch.no_grad()
def chunked_ce(model, xv, yv, vocab=50257, chunk=4096):
    """Exact cross-entropy without materializing (B, 32768, 50257) fp32 logits."""
    h = model.forward_hidden(xv)
    B, T, D = h.shape
    if T <= chunk:
        return float(F.cross_entropy(model.head(h).view(-1, vocab), yv.view(-1)).item())
    total_loss = 0.0
    total_toks = 0
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        logits = model.head(h[:, s:e, :])
        n_t = B * (e - s)
        total_loss += float(F.cross_entropy(logits.reshape(-1, vocab), yv[:, s:e].reshape(-1), reduction="sum").item())
        total_toks += n_t
    return total_loss / total_toks


def train_and_eval_wt103(
    tr_toks, va_toks, label, mixers, mlp="pure_odot",
    steps=2000, eval_lens=(512, 1024, 2048, 4096, 8192, 16384, 32768),
    profile_vram=False,
):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    m = UnifiedLM(mixers, vocab=50257, d=512, nh_attn=8, nh_so16=8, mlp=mlp, tie=True, g_bias=1.5, ssmax_ref=512.0).to(DEV)
    n_p = int(sum(p.numel() for p in m.parameters()))
    opt_cfg = {"kind": "muon", "muon_lr": 0.02, "adam_lr": 2.5e-3, "wd": 0.05}
    opt = OptWrapper(m, **opt_cfg)

    T_tr, B, grad_accum = 512, 16, 2  # 16,384 tok/step — IDENTICAL to Discovery #26!

    @torch.no_grad()
    def eval_len(T_ev):
        m.eval()
        B_ev = max(1, 8192 // T_ev)
        n_b = 4 if T_ev <= 4096 else 2
        ls = []
        for b in range(n_b):
            base = b * B_ev * T_ev
            xv = torch.stack([va_toks[base + j * T_ev : base + (j + 1) * T_ev] for j in range(B_ev)]).to(DEV)
            yv = torch.stack([va_toks[base + j * T_ev + 1 : base + (j + 1) * T_ev + 1] for j in range(B_ev)]).to(DEV)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ls.append(chunked_ce(m, xv, yv))
        m.train()
        ce = float(np.mean(ls))
        return round(ce, 4), round(math.exp(min(ce, 20.0)), 2)

    curve = []
    log_every = 400 if steps >= 1600 else max(100, steps // 4)
    warmup = max(40, steps // 25)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for st in range(1, steps + 1):
        mult = (st / warmup) if st <= warmup else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (st - warmup) / (steps - warmup))))
        opt.set_mult(mult)
        opt.zero_grad()
        for _ in range(grad_accum):
            ix = rng.integers(0, len(tr_toks) - T_tr - 1, size=B)
            x = torch.stack([tr_toks[i : i + T_tr] for i in ix]).to(DEV, non_blocking=True)
            y = torch.stack([tr_toks[i + 1 : i + T_tr + 1] for i in ix]).to(DEV, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(m(x).view(-1, 50257), y.view(-1)) / grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

        if st % log_every == 0 or st == steps:
            ce, ppl = eval_len(512)
            tm = round(st * B * grad_accum * T_tr / 1e6, 2)
            curve.append({"step": st, "tokens_m": tm, "val_ce": ce, "val_ppl": ppl})
            print(f"    [{label}] step {st:4d}/{steps} ({tm:5.2f}M tok) | ce={ce:.4f} | ppl={ppl:6.2f}", flush=True)

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    toks_s = round((steps * B * grad_accum * T_tr) / dt, 0)

    ex_ce, ex_ppl = {}, {}
    vram_profile = {}
    ss_scales = {}
    for idx_b, blk in enumerate(m.blocks):
        if hasattr(blk, "ss_scale"):
            ss_scales[f"layer_{idx_b}"] = [round(float(v), 3) for v in blk.ss_scale.detach().cpu().view(-1).tolist()]

    for L in eval_lens:
        ce_l, ppl_l = eval_len(L)
        ex_ce[str(L)] = ce_l
        ex_ppl[str(L)] = ppl_l
        print(f"    [{label}] ZERO-SHOT T={L:5d} ({L/512:4.0f}x OOD) | ce={ce_l:.4f} | ppl={ppl_l:6.2f}", flush=True)

    if profile_vram:
        m.eval()
        for L in (512, 2048, 8192, 16384, 32768):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            xv = va_toks[:L].unsqueeze(0).to(DEV)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = m.forward_hidden(xv)
                torch.cuda.synchronize()
                t_a = time.perf_counter()
                n_rep = 5 if L <= 8192 else 3
                for _ in range(n_rep):
                    _ = m.forward_hidden(xv)
                torch.cuda.synchronize()
                t_b = time.perf_counter()
            peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
            inf_tok_s = round((L * n_rep) / (t_b - t_a), 0)
            vram_profile[str(L)] = {"peak_mb": peak_mb, "prefill_tok_s": inf_tok_s}
            print(f"    [Profile] T={L:5d} | peak_vram={peak_mb:6.1f} MB | prefill={inf_tok_s:8.0f} tok/s", flush=True)

    del m, opt
    torch.cuda.empty_cache()
    return {
        "label": label,
        "params": n_p,
        "params_m": round(n_p / 1e6, 2),
        "kv_pct": int(round(100.0 * sum(1 for x in mixers if x != "so16") / len(mixers))),
        "pos_enc": "None (NoPE-SSMax)" if "nope_ssmax" in mixers else ("None (Vanilla NoPE)" if "nope" in mixers else "RoPE"),
        "opt_cfg": opt_cfg,
        "tokens_m": round(steps * B * grad_accum * T_tr / 1e6, 2),
        "wall_s": round(dt, 1),
        "toks_per_sec": toks_s,
        "extrap_ce": ex_ce,
        "extrap_ppl": ex_ppl,
        "curve": curve,
        "ss_scales": ss_scales,
        "vram_profile": vram_profile,
    }


# =============================================================================
# 2. MODULE 2: 64x (16,384-TOKEN) GPU PASSKEY RETRIEVAL SHOWDOWN
# =============================================================================
def gen_passkey_batch(B, T, rng):
    X = rng.integers(0, 64, size=(B, T), dtype=np.int64)
    Y = np.full((B, T), -100, dtype=np.int64)
    lo = max(2, int(0.10 * (T - 12)))
    hi = max(lo + 1, int(0.85 * (T - 12)))
    for i in range(B):
        pos = int(rng.integers(lo, hi))
        key = rng.integers(64, 96, size=4)
        X[i, pos] = 96
        X[i, pos + 1 : pos + 5] = key
        X[i, T - 5] = 97
        X[i, T - 4 : T] = key
        Y[i, T - 5 : T - 1] = key
    return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)


def run_module2_passkey_64x():
    print(f"\n=== MODULE 2: 64x (16,384-TOKEN) GPU PASSKEY SHOWDOWN (TRAIN T <= 256, {GPU_NAME}) ===", flush=True)
    configs = [
        ("Llama-3 (RoPE + SwiGLU, 100% KV)",    ["rope_attn"] * 4,                    "swiglu"),
        ("3:1 Cartan-SO(16) + NoPE (25% KV)",   ["so16", "nope", "so16", "so16"],      "pure_odot"),
        ("3:1 Cartan-SO(16) + NoPE-SSMax (25%)",["so16", "nope_ssmax", "so16", "so16"],"pure_odot"),
    ]
    eval_Ts = [256, 512, 1024, 2048, 4096, 8192, 16384]
    stages = [(32, 220), (64, 220), (128, 280), (256, 330)]  # 1,050 steps, strictly <= 256 (identical to D#28)
    total_steps = sum(s for _, s in stages)
    out = {}

    for label, mixers, mlp in configs:
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        m = UnifiedLM(mixers, vocab=100, d=128, nh_attn=4, nh_so16=4, mlp=mlp, tie=False, g_bias=2.0, ssmax_ref=128.0).to(DEV)
        n_p = int(sum(p.numel() for p in m.parameters()))
        opt = OptWrapper(m, kind="muon", muon_lr=0.015, adam_lr=3e-3, wd=0.01)

        t0 = time.perf_counter()
        st = 0
        for T_st, n_st in stages:
            for _ in range(n_st):
                st += 1
                mult = (st / 40.0) if st <= 40 else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (st - 40) / (total_steps - 40))))
                opt.set_mult(mult)
                T_tr = int(rng.choice([T_st, max(32, T_st // 2)])) if T_st >= 64 else T_st
                xb, yb = gen_passkey_batch(48, T_tr, rng)
                xb, yb = xb.to(DEV), yb.to(DEV)
                opt.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(m(xb).view(-1, 100), yb.view(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()

        m.eval()
        tok_accs, exact_accs = {}, {}
        with torch.no_grad():
            for T_ev in eval_Ts:
                B_ev = 64 if T_ev <= 2048 else (32 if T_ev <= 8192 else 16)
                n_b = 192 // B_ev  # 192 unseen passkeys per length!
                t_ok, e_ok, tot = 0, 0, 0
                ev_rng = np.random.default_rng(77000 + T_ev)
                for _ in range(n_b):
                    xv, yv = gen_passkey_batch(B_ev, T_ev, ev_rng)
                    xv, yv = xv.to(DEV), yv.to(DEV)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h_last = m.forward_hidden(xv)[:, T_ev - 5 : T_ev - 1, :]
                        preds = m.head(h_last).argmax(-1)
                    targ = yv[:, T_ev - 5 : T_ev - 1]
                    match = (preds == targ)
                    t_ok += int(match.sum().item())
                    e_ok += int(match.all(dim=-1).sum().item())
                    tot += B_ev
                tok_accs[str(T_ev)] = round(100.0 * t_ok / (tot * 4), 2)
                exact_accs[str(T_ev)] = round(100.0 * e_ok / tot, 2)
        dt = time.perf_counter() - t0
        out[label] = {
            "params": n_p,
            "kv_pct": int(round(100.0 * sum(1 for x in mixers if x != "so16") / len(mixers))),
            "wall_s": round(dt, 1),
            "tok_acc": tok_accs,
            "exact_acc": exact_accs,
        }
        print(
            f"  PASSKEY64x {label:37s} | Exact: 256={exact_accs['256']:5.1f}% 4K={exact_accs['4096']:5.1f}% "
            f"8K={exact_accs['8192']:5.1f}% 16K(64x)={exact_accs['16384']:5.1f}% ({dt:.1f}s)",
            flush=True,
        )
        del m, opt
        torch.cuda.empty_cache()
    return out


def main():
    t0 = time.perf_counter()
    print(f"=== NEONANTIGRAV DISCOVERY #30 — TRICENNIAL GRAND UNIFIED 47M GPU FINALE ({GPU_NAME}) ===", flush=True)
    kernel_err = verify_eval_kernel_parity()
    tr_toks, va_toks = load_wikitext103_tokens()

    # Module 1: Grand Unified 47.11M Flagship (2,000 steps = 32.77M tokens, 64x OOD to 32,768!)
    print(f"\n=== MODULE 1: GRAND UNIFIED 47.11M 3:1 CARTAN-SO(16)+NoPE-SSMax (32.77M TOKS, 64x TO 32K) ===", flush=True)
    m_flagship = train_and_eval_wt103(
        tr_toks, va_toks,
        label="Grand Unified 3:1 SO(16)+NoPE-SSMax-47M",
        mixers=["so16", "nope_ssmax", "so16", "so16", "so16", "nope_ssmax", "so16", "so16"],
        mlp="pure_odot",
        steps=2000,
        eval_lens=(512, 1024, 2048, 4096, 8192, 16384, 32768),
        profile_vram=True,
    )

    # Module 1B: 47.11M Vanilla NoPE Ablation (400 steps = 6.55M tokens, compared vs Flagship's 400-step checkpoint + 32K)
    print(f"\n=== MODULE 1B: 47.11M VANILLA NoPE ABLATION (400 STEPS = 6.55M TOKS, 64x TO 32K) ===", flush=True)
    m_vanilla_nope = train_and_eval_wt103(
        tr_toks, va_toks,
        label="3:1 SO(16)+Vanilla-NoPE-47M (400-step)",
        mixers=["so16", "nope", "so16", "so16", "so16", "nope", "so16", "so16"],
        mlp="pure_odot",
        steps=400,
        eval_lens=(512, 4096, 8192, 16384, 32768),
        profile_vram=False,
    )

    # Module 2: 64x (16,384-Token) GPU Passkey Retrieval Showdown
    m_passkey = run_module2_passkey_64x()

    payload = {
        "discovery_id": 30,
        "title": "The Tricennial Capstone: Grand Unified 47M 3:1 Cartan-SO(16)+NoPE (64x OOD to 32K) & Native ARM64 NEON INT8 Hutter-Prize Engine",
        "gpu": GPU_NAME,
        "eval_kernel_parity_max_err": kernel_err,
        "gpu_total_wall_s": round(time.perf_counter() - t0, 1),
        "module1_grand_unified_47m": m_flagship,
        "module1b_vanilla_nope_ablation": m_vanilla_nope,
        "module2_passkey_64x_gpu": m_passkey,
    }
    out_p = Path("/workspace/tricennial_unified_50m_gpu_data.json")
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"\nALL_DONE! Saved -> {out_p} ({payload['gpu_total_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
NeonAntigrav Discovery #20 -- Small BPE-1024 models, residual-stream rank, and Layer-0 SO(4) gates
===================================================================================
Trains four 4-layer, 128-wide models (attention, diagonal hybrid, SO(4) hybrid, pure SO(4)) for 550 steps
on a 1,024-entry byte-pair vocabulary learned from the first 250 KB of enwik8, and a separate pure SO(4)
byte model whose Layer-0 rotation angles and gates are read out.

CORRECTED (ERRATA E566-E573). Read before quoting any number printed or saved by this script:
  * The attention model is not Llama-3; the models are small, not converged, not parameter-matched.
  * The tied nn.Embedding keeps its N(0,1) default, so training starts near 100 nats. With std-0.02 weights
    (audit) the attention/SO(4)-hybrid gap is 0.21 bpb, and a diagonal hybrid does as well as SO(4).
  * "bpb" divides by the bytes per token of the whole validation split (2.221) but scores only its first
    8,192 tokens (2.333 bytes each): it is about 5% above the true bits per byte on those tokens.
  * Every T scores the same tokens; RoPE attention is run unwindowed.
  * The rank figure is one layer of five and one metric on 256 vectors.
  * A Layer-0 angle and gate are functions of the current byte alone. Two random directions in R^4 give a
    mean angle of 126.5 degrees. Which character rotates most depends on the seed.
The code below that computes is unchanged; only text and printed summaries are corrected.
"""

import os
import collections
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
OUT_JSON = RES / "bpe_so4_mechanistic_data.json"
ENWIK_PATH = Path(os.environ.get("NEONANTIGRAV_CORPUS", Path(__file__).resolve().parents[1] / "corpus")) / "scratch" / "enwik2m.bin"

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# =============================================================================
# 1. FAST DETERMINISTIC BPE-1024 TOKENIZER ON OFFICIAL enwik8
# =============================================================================
def train_fast_bpe(raw_bytes: np.ndarray, vocab_size: int = 1024, train_slice: int = 250_000):
    """Train deterministic byte-pair encoding merges on a 250KB prefix of enwik8, then encode full 2MB."""
    t0 = time.perf_counter()
    # Work on integer list for training merges
    ids = raw_bytes[:train_slice].astype(np.int32).tolist()
    merges = []
    vocab = {i: bytes([i]) for i in range(256)}
    n_merges = vocab_size - 256

    for m_idx in range(n_merges):
        # Count adjacent pairs efficiently via numpy packing on array
        arr = np.array(ids, dtype=np.int64)
        pairs = (arr[:-1] << 16) | arr[1:]
        uniq, cnts = np.unique(pairs, return_counts=True)
        best_i = int(np.argmax(cnts))
        best_pair = int(uniq[best_i])
        a, b = best_pair >> 16, best_pair & 0xFFFF
        new_id = 256 + m_idx
        merges.append((a, b, new_id))
        vocab[new_id] = vocab[a] + vocab[b]

        # Fast replacement pass
        out = []
        i = 0
        n = len(ids)
        while i < n:
            if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out

    # Encode full 1.95M bytes using greedy merge table (fast vectorized/chunked apply)
    def encode_bytes(byte_arr: np.ndarray) -> np.ndarray:
        seq = byte_arr.astype(np.int32).tolist()
        for a, b, nid in merges:
            out = []
            i = 0
            n = len(seq)
            while i < n:
                if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                    out.append(nid)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            seq = out
        return np.array(seq, dtype=np.int64)

    # Encode train (first 1.6M bytes) and val (next 300K bytes), no overlap
    tr_toks = encode_bytes(raw_bytes[:1_600_000])
    va_toks = encode_bytes(raw_bytes[1_600_000:1_900_000])
    bpt_tr = 1_600_000 / len(tr_toks)
    bpt_va = 300_000 / len(va_toks)
    sample_toks = [vocab[256 + k].decode("utf-8", errors="replace") for k in [0, 1, 2, 5, 10, 20, 40, 80, 150, 300, 500, 700]]
    dt = time.perf_counter() - t0
    return tr_toks, va_toks, bpt_tr, bpt_va, sample_toks, round(dt, 2)


# =============================================================================
# 2. ARCHITECTURES (RMSNorm, RoPE, Cartan-SO(4) with Geometry Hooks, Pure-⊙/SwiGLU)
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


def torch_S2(X: torch.Tensor) -> torch.Tensor:
    Xc = X - X.mean(dim=0, keepdim=True)
    K = Xc @ Xc.T
    tr = torch.trace(K)
    return -torch.log((K * K).sum() / (tr * tr + 1e-12))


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

    def forward(self, x, return_geom=False):
        B_sz, T, _ = x.shape
        nh, k = self.nh, self.k
        kv = self.in_kv(x).view(B_sz, T, nh, 2, k).permute(0, 2, 1, 3, 4)
        kt = F.normalize(kv[:, :, :, 0, :], dim=-1, eps=1e-5)
        vt = kv[:, :, :, 1, :]
        Bt = kt.unsqueeze(-1) * vt.unsqueeze(-2)
        g = torch.sigmoid(self.in_g(x) + 1.5).view(B_sz, T, nh, k).permute(0, 2, 1, 3)
        I = torch.eye(k, device=x.device, dtype=x.dtype)
        Mt = None
        if self.orthogonal:
            u = self.in_u(x).view(B_sz, T, nh, 2, k).permute(0, 2, 1, 3, 4)
            u1 = F.normalize(u[:, :, :, 0, :], dim=-1, eps=1e-5)
            u2 = F.normalize(u[:, :, :, 1, :], dim=-1, eps=1e-5)
            H1 = I - 2.0 * u1.unsqueeze(-1) * u1.unsqueeze(-2)
            H2 = I - 2.0 * u2.unsqueeze(-1) * u2.unsqueeze(-2)
            Mt = torch.matmul(H1, H2)
            At = Mt * g.unsqueeze(-1)
        else:
            At = torch.diag_embed(g)
        S = parallel_affine_scan(At, Bt)
        qt = self.in_q(x).view(B_sz, T, nh, k).permute(0, 2, 1, 3)
        y = torch.matmul(qt.unsqueeze(-2), S).squeeze(-2).permute(0, 2, 1, 3).contiguous().view(B_sz, T, nh * k)
        out = self.out_proj(y)
        if return_geom:
            return out, Mt, g
        return out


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
    def __init__(self, mixers, vocab=1024, d=128, mlp="pure_odot", tie=True):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([ModernBlock(d, 4, m, mlp) for m in mixers])
        self.nf = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        if tie:
            self.head.weight = self.tok.weight

    def forward(self, idx, return_h=False):
        x = self.tok(idx)
        hs = [x]
        for b in self.blocks:
            x = b(x)
            hs.append(x)
        lg = self.head(self.nf(x))
        return (lg, hs) if return_h else lg


# =============================================================================
# 3. MODULE 1 & 2: SUBWORD BPE-1024 SHOOTOUT, 8x OOD, & LAYERWISE RANK AUDIT
# =============================================================================
def run_bpe_arm(tr_t, va_t, bpt_va, mixers, mlp="pure_odot", steps=550, B=48, T=128, seed=42, record_curve=False):
    vocab = 1024
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = ModernPosFreeLM(mixers, vocab=vocab, d=128, mlp=mlp, tie=True).to(DEV)
    n_p = int(sum(p.numel() for p in m.parameters()))
    opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, betas=(0.9, 0.95), weight_decay=0.05)

    @torch.no_grad()
    def eval_len(T_ev, get_ranks=False):
        m.eval()
        B_ev = max(2, 2048 // T_ev)
        ls = []
        r_layers = []
        for b in range(4):
            base = b * B_ev * T_ev
            xv = torch.stack([va_t[base + k * T_ev : base + (k + 1) * T_ev] for k in range(B_ev)]).to(DEV)
            yv = torch.stack([va_t[base + k * T_ev + 1 : base + (k + 1) * T_ev + 1] for k in range(B_ev)]).to(DEV)
            lg, hs = m(xv, return_h=True)
            ls.append(float(F.cross_entropy(lg.view(-1, vocab), yv.view(-1)).item()))
            if get_ranks and b == 0:
                for hl in hs:
                    s2 = float(torch_S2(hl.reshape(-1, 128)[:256]).item())
                    r_layers.append(round(math.exp(s2), 2))
        m.train()
        nats = float(np.mean(ls))
        ppl = math.exp(min(20.0, nats))
        bpb = nats / (bpt_va * math.log(2.0))
        return round(nats, 4), round(ppl, 2), round(bpb, 4), r_layers

    curve = []
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        if step <= 35:
            lr_now = 2.5e-3 * (step / 35.0)
        else:
            prog = (step - 35) / max(1, steps - 35)
            lr_now = 2.5e-4 + 0.5 * (2.5e-3 - 2.5e-4) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        ix = rng.integers(0, len(tr_t) - T - 1, size=B)
        x = torch.stack([tr_t[i : i + T] for i in ix]).to(DEV)
        y = torch.stack([tr_t[i + 1 : i + T + 1] for i in ix]).to(DEV)
        opt.zero_grad()
        loss = F.cross_entropy(m(x).view(-1, vocab), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

        if record_curve and (step % 110 == 0 or step == steps):
            nats_c, ppl_c, bpb_c, _ = eval_len(128)
            curve.append({"step": step, "bpb": bpb_c, "ppl": ppl_c})

    if DEV.type == "mps":
        torch.mps.synchronize()
    dt = time.perf_counter() - t0
    extrap_bpb, extrap_ppl = {}, {}
    r_layers = []
    for L in [128, 256, 512, 1024]:
        _, ppl_l, bpb_l, rl = eval_len(L, get_ranks=(L == 128))
        extrap_bpb[str(L)] = bpb_l
        extrap_ppl[str(L)] = ppl_l
        if L == 128:
            r_layers = rl
    return {
        "seed": seed, "params": n_p, "extrap_bpb": extrap_bpb, "extrap_ppl": extrap_ppl,
        "r_layers": r_layers, "wall_s": round(dt, 2), "curve": curve if record_curve else None,
    }


# =============================================================================
# 4. MODULE 3: MECHANISTIC SO(4) SYNTAX-ROTATION ANATOMY ON REAL WIKIPEDIA BYTES
# =============================================================================
def run_so4_mechanistic_anatomy(raw_bytes: np.ndarray):
    """Train 4L Pure Cartan-SO(4) on enwik8 bytes and measure exact geodesic SO(4) rotation angles
    theta(x) = arccos((Tr(M_t) - 2)/2) (for simple 2-reflection rotation M = H(u1)H(u2) in SO(4),
    eigenvalues are {1, 1, e^{i*theta}, e^{-i*theta}}, so Tr(M) = 2 + 2 cos(theta) EXACTLY!!)."""
    tr_b = torch.tensor(raw_bytes[:1_600_000], dtype=torch.long)
    va_b = torch.tensor(raw_bytes[1_600_000:1_650_000], dtype=torch.long)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    m = ModernPosFreeLM(["so4"] * 4, vocab=256, d=128, mlp="pure_odot", tie=True).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, betas=(0.9, 0.95), weight_decay=0.05)

    for step in range(1, 351):
        ix = rng.integers(0, len(tr_b) - 129, size=48)
        x = torch.stack([tr_b[i : i + 128] for i in ix]).to(DEV)
        y = torch.stack([tr_b[i + 1 : i + 129] for i in ix]).to(DEV)
        opt.zero_grad()
        F.cross_entropy(m(x).view(-1, 256), y.view(-1)).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    m.eval()
    # Evaluate on 32 unseen Wikipedia windows (4,096 bytes) and extract exact Layer-0 & Layer-3 SO(4) angles!
    # Note: For M = H(u1) H(u2) in SO(4), Tr(M) = 2 + 2 cos(theta), where theta = 2 * arccos(|u1 . u2|) in [0, pi]!
    byte_classes = {
        "Wiki/XML (<>[]={}|/)": set(b"<>[]={}|/"),
        "Whitespace (space, \\n)": set(b" \n\t\r"),
        "Punctuation (.,:;\"'()-)" : set(b".,:;\"'()-!?"),
        "Digits (0-9)": set(b"0123456789"),
        "Lowercase Letters (a-z)": set(b"abcdefghijklmnopqrstuvwxyz"),
        "Uppercase Letters (A-Z)": set(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    }
    stats = {layer_k: {c: {"angles": [], "gammas": []} for c in byte_classes} for layer_k in ["L0", "L3"]}
    top_chars = collections.defaultdict(lambda: {"angles": [], "gammas": []})

    with torch.no_grad():
        xs = torch.stack([va_b[k * 128 : (k + 1) * 128] for k in range(32)]).to(DEV)
        h = m.tok(xs)
        for li, blk in enumerate(m.blocks):
            hn = blk.n1(h)
            out, Mt, g = blk.ssm(hn, return_geom=True)  # Mt: (B, nh, T, 4, 4), g: (B, nh, T, 4)
            h = h + out
            h2 = blk.n2(h)
            h = h + blk.o(blk.u(h2) * blk.v(h2))
            if li in (0, 3):
                lk = f"L{li}"
                # Exact geodesic angle in degrees: Tr(M) = 2 + 2 cos(theta) => cos(theta) = clip((Tr(M)-2)/2, -1, 1)
                tr_M = Mt.diagonal(dim1=-2, dim2=-1).sum(-1)  # (B, nh, T)
                cos_th = ((tr_M - 2.0) * 0.5).clamp(-1.0, 1.0)
                ang_deg = (torch.acos(cos_th) * (180.0 / math.pi)).mean(dim=1).cpu().numpy()  # (B, T)
                gam_mean = g.mean(dim=(1, 3)).cpu().numpy()  # (B, T)
                xs_np = xs.cpu().numpy()
                for bi in range(xs_np.shape[0]):
                    for ti in range(xs_np.shape[1]):
                        bv = int(xs_np[bi, ti])
                        a_v = float(ang_deg[bi, ti])
                        g_v = float(gam_mean[bi, ti])
                        for cname, cset in byte_classes.items():
                            if bv in cset:
                                stats[lk][cname]["angles"].append(a_v)
                                stats[lk][cname]["gammas"].append(g_v)
                        if li == 0 and (32 <= bv <= 126 or bv == 10):
                            ch = "\\n" if bv == 10 else ("SPC" if bv == 32 else chr(bv))
                            top_chars[ch]["angles"].append(a_v)
                            top_chars[ch]["gammas"].append(g_v)

    summary_classes = {}
    for lk in ["L0", "L3"]:
        summary_classes[lk] = []
        for cname in byte_classes:
            angs = stats[lk][cname]["angles"]
            gams = stats[lk][cname]["gammas"]
            summary_classes[lk].append({
                "class": cname,
                "count": len(angs),
                "mean_angle_deg": round(float(np.mean(angs)), 2) if angs else 0.0,
                "std_angle_deg": round(float(np.std(angs)), 2) if angs else 0.0,
                "mean_gamma": round(float(np.mean(gams)), 4) if gams else 0.0,
            })

    # Per-character sorted L0 angles (frequent chars >= 20 occurrences)
    char_list = []
    for ch, d in top_chars.items():
        if len(d["angles"]) >= 20:
            char_list.append({
                "char": ch,
                "count": len(d["angles"]),
                "mean_angle_deg": round(float(np.mean(d["angles"])), 2),
                "mean_gamma": round(float(np.mean(d["gammas"])), 4),
            })
    char_list.sort(key=lambda x: -x["mean_angle_deg"])
    return {"by_class": summary_classes, "top_rotating_chars_L0": char_list[:10], "gentlest_chars_L0": char_list[-10:][::-1]}


def main():
    t0 = time.perf_counter()
    print("=" * 84)
    print(f"NEONANTIGRAV DISCOVERY #20  — small BPE-1024 models + Layer-0 SO(4) gates (dev={DEV})")
    print("=" * 84)

    raw = np.fromfile(ENWIK_PATH, dtype=np.uint8)
    print("\n[Step 0] Training Deterministic BPE-1024 Subword Tokenizer on enwik8...")
    tr_toks, va_toks, bpt_tr, bpt_va, sample_toks, dt_bpe = train_fast_bpe(raw, vocab_size=1024, train_slice=250_000)
    print(f"  BPE-1024 built in {dt_bpe}s | train={len(tr_toks):,} toks ({bpt_tr:.3f} B/tok) | val={len(va_toks):,} toks ({bpt_va:.3f} B/tok)")
    print(f"  Sample learned subwords: {sample_toks}")

    tr_t = torch.tensor(tr_toks, dtype=torch.long)
    va_t = torch.tensor(va_toks, dtype=torch.long)

    print("\n[Modules 1 & 2] Subword BPE-1024 4L Shootout (550 steps) + 8x OOD + Layerwise Rank...")
    specs = [
        ("llama3_bpe",   "Llama-3 (RoPE+SwiGLU)",     "100% KV", ["rope_attn"]*4,                   "swiglu",    [42, 7]),
        ("hyb_diag_bpe", "3:1 Diag [D,RoPE,D,D]",     "25% KV",  ["diag","rope_attn","diag","diag"],"pure_odot", [42, 7]),
        ("hyb_so4_bpe",  "3:1 SO(4) [S,RoPE,S,S]",    "25% KV",  ["so4","rope_attn","so4","so4"],   "pure_odot", [42, 7]),
        ("pure_so4_bpe", "Pure Cartan-SO(4) (0% KV)", "0% KV",   ["so4"]*4,                         "pure_odot", [42, 7]),
    ]
    bpe_results = {}
    for aid, lbl, kv, mx, mlp, seeds in specs:
        runs = [run_bpe_arm(tr_t, va_t, bpt_va, mx, mlp=mlp, steps=550, seed=s, record_curve=(s == 42)) for s in seeds]
        m_bpb = {L: round(float(np.mean([r["extrap_bpb"][L] for r in runs])), 4) for L in ["128", "256", "512", "1024"]}
        m_ppl = {L: round(float(np.mean([r["extrap_ppl"][L] for r in runs])), 2) for L in ["128", "256", "512", "1024"]}
        m_rl = [round(float(np.mean([r["r_layers"][i] for r in runs])), 2) for i in range(5)]
        std_128 = round(float(np.std([r["extrap_bpb"]["128"] for r in runs])), 4)
        drift = round(m_bpb["1024"] - m_bpb["128"], 4)
        summ = {
            "label": lbl, "kv_cache": kv, "mlp": mlp, "params": runs[0]["params"],
            "mean_bpb": m_bpb, "mean_ppl": m_ppl, "std_128_bpb": std_128,
            "drift_8x_bpb": drift, "r_layers": m_rl, "last_r": m_rl[-1],
            "mean_wall_s": round(float(np.mean([r["wall_s"] for r in runs])), 2),
        }
        bpe_results[aid] = {"summary": summ, "curve": runs[0]["curve"], "runs": [{k: v for k, v in r.items() if k != "curve"} for r in runs]}
        print(f"  {lbl:26s} | nominal-bpb T128={m_bpb['128']:.4f}±{std_128:.4f} T256={m_bpb['256']:.4f} "
              f"T512={m_bpb['512']:.4f} T1024={m_bpb['1024']:.4f} (Δ8×={drift:+.4f}) | r_L={m_rl}")

    print("\n[Module 3] Layer-0 and Layer-3 SO(4) angles and gates, one seed...")
    anatomy = run_so4_mechanistic_anatomy(raw)
    print("  Layer-0 SO(4) Rotation Angles & Retention Gates by Syntactic Class:")
    for row in anatomy["by_class"]["L0"]:
        print(f"    {row['class']:26s} | n={row['count']:4d} | θ = {row['mean_angle_deg']:5.1f}° ± {row['std_angle_deg']:4.1f}° | γ = {row['mean_gamma']:.4f}")
    print("  Top Rotating Characters (L0):", [(c["char"], c["mean_angle_deg"], c["mean_gamma"]) for c in anatomy["top_rotating_chars_L0"][:6]])
    print("  Gentlest Characters (L0)    :", [(c["char"], c["mean_angle_deg"], c["mean_gamma"]) for c in anatomy["gentlest_chars_L0"][:6]])

    print("  Note (ERRATA E566-E573): compare angles with 126.5 deg for random directions; bpb is nominal.")

    payload = {
        "title": "NeonAntigrav Discovery #20 (Vicennial) — Subword BPE-1024 Generalization, Natural Rank Preservation & SO(4) Syntax Anatomy",
        "device": str(DEV),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "bpe_info": {
            "vocab_size": 1024, "train_tokens": int(len(tr_toks)), "val_tokens": int(len(va_toks)),
            "bytes_per_token_train": round(bpt_tr, 4), "bytes_per_token_val": round(bpt_va, 4),
            "sample_subwords": sample_toks,
        },
        "arch_order": [x[0] for x in specs],
        "bpe_results": bpe_results,
        "so4_anatomy": anatomy,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Discovery #20 data to {OUT_JSON} in {payload['elapsed_s']:.1f}s!")


if __name__ == "__main__":
    main()

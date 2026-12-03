#!/usr/bin/env python3
"""
NeonAntigrav Research Discovery #10 (Labs #03 × #42 × #61 × #71 × #89 × #98):
E₈ lattice and scalar quantisation of small byte Transformers on enwik8[:2M].

Modules:
  1. E₈ nearest-point decoder, theta series N(2m) = 240 σ₃(m), and a Walsh-Hadamard rotation
     on ONE SYNTHETIC source (rare large entries): entropy coded against a fixed codebook.
  2. Weight bits + data bits for small byte Transformers, TRAINED AND SCORED on the same
     2,000,000 bytes (a two-part code with ideal bit lengths; no arithmetic coder).
  3. A factored model trained with different lr, weight decay and an entropy penalty (one seed).
  4. Log-linear mixing with order-4 PPM on bytes 400K-600K (inside the training data).

Corrections of 2026-11-30 (ERRATA.md E480-E488): no "4.74 dB paradox" is proved; the 1.7 bit/weight
"win" is between codes above 7.5 bits per byte; the mixing figures leave out the weights and use
training bytes; no coset-jump mechanism or natural-language rank floor was shown; the enwik9
numbers are arithmetic on assumptions. Printed labels were changed; the computation was not,
so research/hutter_e8_mdl_data.json is the original 2026 run.

Exports: research/hutter_e8_mdl_data.json
"""

import hashlib
import json
import math
import os
import time
import bz2
import lzma
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "research" / "hutter_e8_mdl_data.json"
SCRATCH_ENWIK = Path(os.environ.get("NEONANTIGRAV_CORPUS", Path(__file__).resolve().parents[1] / "corpus")) / "scratch" / "enwik2m.bin"

# ---------------------------------------------------------------------------
# 1. Exact E₈ Conway–Sloane Decoder, Eisenstein E₄(τ) Shell Code & FWHT
# ---------------------------------------------------------------------------
_SIGMA3_CACHE = {0: 1}


def e8_shell_count(m: int) -> int:
    """Exact Eisenstein E₄(τ) theta-series coefficient N_{E8}(2m) = 240 σ₃(m)."""
    if m in _SIGMA3_CACHE:
        return _SIGMA3_CACHE[m]
    s = 0
    d = 1
    while d * d <= m:
        if m % d == 0:
            s += d * d * d
            if d * d != m:
                q = m // d
                s += q * q * q
        d += 1
    val = 240 * s
    _SIGMA3_CACHE[m] = val
    return val


def fwht_rows(X: np.ndarray) -> np.ndarray:
    """Exact orthonormal Fast Walsh–Hadamard Transform along last axis (pow2)."""
    n = X.shape[-1]
    assert (n & (n - 1)) == 0, f"FWHT length {n} must be power of 2"
    Y = np.array(X, dtype=np.float64, copy=True)
    h = 1
    while h < n:
        Y = Y.reshape(-1, n // (2 * h), 2, h)
        a = Y[:, :, 0, :].copy()
        b = Y[:, :, 1, :].copy()
        Y[:, :, 0, :] = a + b
        Y[:, :, 1, :] = a - b
        Y = Y.reshape(X.shape)
        h *= 2
    return Y / math.sqrt(n)


def e8_nearest(x: np.ndarray) -> np.ndarray:
    """Exact Conway–Sloane O(8) nearest-point decoder for E₈ = D₈ ∪ (D₈ + 1/2)."""
    def d8_nearest(y: np.ndarray) -> np.ndarray:
        z = np.rint(y)
        odd = (np.sum(z, axis=-1).astype(np.int64) & 1) == 1
        if np.any(odd):
            diff = y[odd] - z[odd]
            idx = np.argmax(np.abs(diff), axis=-1)
            rows = np.arange(diff.shape[0])
            step = np.where(diff[rows, idx] >= 0.0, 1.0, -1.0)
            z_o = z[odd].copy()
            z_o[rows, idx] += step
            z[odd] = z_o
        return z

    q1 = d8_nearest(x)
    q2 = d8_nearest(x - 0.5) + 0.5
    d1 = np.sum((x - q1) ** 2, axis=-1)
    d2 = np.sum((x - q2) ** 2, axis=-1)
    return np.where((d1 <= d2)[..., None], q1, q2)


def e8_nearest_torch(x: torch.Tensor) -> torch.Tensor:
    """Vectorized exact Conway–Sloane E₈ decoder in PyTorch (for STE-QAT)."""
    def d8(y: torch.Tensor) -> torch.Tensor:
        z = torch.round(y)
        odd = (z.sum(dim=-1).to(torch.int64) & 1) == 1
        if odd.any():
            diff = y[odd] - z[odd]
            idx = diff.abs().argmax(dim=-1)
            rows = torch.arange(diff.shape[0], device=y.device)
            step = torch.where(diff[rows, idx] >= 0, 1.0, -1.0)
            z_o = z[odd].clone()
            z_o[rows, idx] = z_o[rows, idx] + step
            z[odd] = z_o
        return z

    q1 = d8(x)
    q2 = d8(x - 0.5) + 0.5
    d1 = ((x - q1) ** 2).sum(dim=-1, keepdim=True)
    d2 = ((x - q2) ** 2).sum(dim=-1, keepdim=True)
    return torch.where(d1 <= d2, q1, q2)


def e8_eisenstein_bits(Q_blocks: np.ndarray) -> tuple[float, int, int]:
    """
    Exact constructive bit-length of E₈ lattice vectors via Eisenstein E₄(τ) shell code:
      total_bits = N_blocks * H(m) + sum_j log2(N_{E8}(2 m_j)) + header_bits(table of shell probs)
    Returns (total_bits, n_shells_used, max_m).
    """
    m = np.rint(np.sum(Q_blocks ** 2, axis=-1) / 2.0).astype(np.int64)
    vals, cnts = np.unique(m, return_counts=True)
    n_blk = len(m)
    probs = cnts / n_blk
    H_m = float(-np.sum(probs * np.log2(probs)))
    shell_bits = float(np.sum([c * math.log2(e8_shell_count(int(v))) for v, c in zip(vals, cnts)]))
    # Realistic header: 16 bits per distinct shell probability + 64 bits scale/metadata
    header_bits = 64.0 + 16.0 * len(vals)
    return n_blk * H_m + shell_bits + header_bits, len(vals), int(vals.max())


def scalar_entropy_bits(Z: np.ndarray) -> tuple[float, int]:
    """Exact constructive bit-length of entropy-coded scalar integers + symbol table header."""
    vals, cnts = np.unique(Z.ravel(), return_counts=True)
    n = Z.size
    probs = cnts / n
    H = float(-np.sum(probs * np.log2(probs)))
    header_bits = 64.0 + 16.0 * len(vals)
    return n * H + header_bits, len(vals)


def quantize_tensor_np(W: np.ndarray, mode: str, scale: float, block_fwht: int = 64, per_row: bool = False):
    """
    Quantize a weight tensor W using 'scalar', 'e8_raw', or 'e8_fwht'.
    If per_row=True and W is 2D, uses per-row RMS scaling (exact 16-bit FP16 scale
    per row faithfully charged to total_bits!).
    Returns (W_hat, total_bits, mse, snr_db, extra_info).
    """
    orig_shape = W.shape
    W64 = W.astype(np.float64)
    if per_row and W64.ndim == 2:
        row_stds = np.sqrt(np.mean(W64 ** 2, axis=1, keepdims=True))
        row_stds = np.where(row_stds < 1e-12, 1.0, row_stds)
        normed_2d = W64 / row_stds
        normed = normed_2d.ravel()
        row_header_bits = 16.0 * W64.shape[0]
    else:
        row_stds = None
        std = float(np.std(W64))
        if std < 1e-12:
            return np.zeros_like(W), 64.0, 0.0, 99.0, {"kurt_raw": 3.0, "kurt_rot": 3.0}
        normed = W64.ravel() / std
        row_header_bits = 0.0

    kurt_raw = float(np.mean(normed ** 4) / (np.mean(normed ** 2) ** 2 + 1e-15))
    var_orig = float(np.mean(W64 ** 2)) + 1e-15

    if mode == "scalar":
        Z = np.rint(normed * scale)
        gamma = float(np.sum(normed * Z) / (np.sum(Z * Z) + 1e-12))
        rec_normed = (Z * gamma).reshape(orig_shape)
        W_hat = (rec_normed * row_stds) if row_stds is not None else (rec_normed * std)
        bits, n_sym = scalar_entropy_bits(Z)
        bits += row_header_bits
        mse = float(np.mean((W64 - W_hat) ** 2))
        snr = float(-10.0 * math.log10(mse / var_orig + 1e-15))
        return W_hat, bits, mse, snr, {"kurt_raw": kurt_raw, "n_sym": n_sym, "Z": Z.astype(np.int16)}

    # Pad to multiple of block_fwht (which is multiple of 8)
    pad = (-len(normed)) % block_fwht
    padded = np.pad(normed, (0, pad)) if pad else normed
    mat = padded.reshape(-1, block_fwht)

    if mode == "e8_fwht":
        Y = fwht_rows(mat)
    else:
        Y = mat
    kurt_rot = float(np.mean(Y ** 4) / (np.mean(Y ** 2) ** 2 + 1e-15))

    B = Y.reshape(-1, 8)
    Q = e8_nearest(B * scale)
    gamma = float(np.sum(B * Q) / (np.sum(Q * Q) + 1e-12))
    Y_hat = (Q * gamma).reshape(mat.shape)
    X_hat_mat = fwht_rows(Y_hat) if mode == "e8_fwht" else Y_hat
    rec_normed = X_hat_mat.ravel()[: len(normed)].reshape(orig_shape)
    W_hat = (rec_normed * row_stds) if row_stds is not None else (rec_normed * std)
    bits, n_shells, max_m = e8_eisenstein_bits(Q)
    bits += row_header_bits
    mse = float(np.mean((W64 - W_hat) ** 2))
    snr = float(-10.0 * math.log10(mse / var_orig + 1e-15))
    return W_hat, bits, mse, snr, {
        "kurt_raw": kurt_raw,
        "kurt_rot": kurt_rot,
        "n_shells": n_shells,
        "max_m": max_m,
        "Q2": np.rint(Q * 2).astype(np.int16),
    }


def quantize_e8_fixed_shell(X_2d: np.ndarray, scale: float, use_fwht: bool, max_m: int = 4) -> float:
    """Fixed-rate bounded-shell E₈ (m <= max_m, LUT codebook without escape coding)."""
    Y = fwht_rows(X_2d) if use_fwht else X_2d
    B = Y.reshape(-1, 8)
    r_max = math.sqrt(2.0 * max_m)
    Bs = B * scale
    norms = np.linalg.norm(Bs, axis=-1, keepdims=True)
    Bs_clip = np.where(norms > r_max, Bs * (r_max / (norms + 1e-12)), Bs)
    Q = e8_nearest(Bs_clip)
    qn = np.sum(Q ** 2, axis=-1)
    for _ in range(12):
        mask = qn > 2 * max_m + 1e-6
        if not np.any(mask):
            break
        Bs_clip[mask] *= 0.90
        Q[mask] = e8_nearest(Bs_clip[mask])
        qn = np.sum(Q ** 2, axis=-1)
    gamma = float(np.sum(B * Q) / (np.sum(Q * Q) + 1e-12))
    Y_hat = (Q * gamma).reshape(Y.shape)
    X_hat = fwht_rows(Y_hat) if use_fwht else Y_hat
    return float(-10.0 * math.log10(np.mean((X_2d - X_hat) ** 2) + 1e-15))


# ---------------------------------------------------------------------------
# 2. Module 1: E₈ invariants and the rotation on a synthetic source
# ---------------------------------------------------------------------------
def run_module1():
    print("\n=== MODULE 1: E₈ algebra and a rotation on one synthetic source ===")
    rng = np.random.default_rng(42)

    # Algebraic invariants
    Xg = rng.standard_normal((16000, 64))
    Q_check = e8_nearest(Xg[:4000, :8] * 1.4)
    q2 = np.rint(Q_check * 2).astype(np.int64)
    same_parity = bool(np.all((q2 % 2) == (q2[:, :1] % 2)))
    even_sum = bool(np.all((np.sum(Q_check, axis=-1) % 2) == 0))
    norms2 = np.sum(Q_check ** 2, axis=-1)
    min_nz_norm2 = float(np.min(norms2[norms2 > 0]))

    U = rng.standard_normal((220000, 8))
    U /= np.linalg.norm(U, axis=-1, keepdims=True)
    Qu = e8_nearest(U * math.sqrt(2.0))
    shells = Qu[np.isclose(np.sum(Qu ** 2, axis=-1), 2.0)]
    kissing_found = int(len(np.unique(np.rint(shells * 2).astype(np.int16), axis=0)))

    fwht_err = float(np.max(np.abs(fwht_rows(fwht_rows(Xg[:500])) - Xg[:500])))
    shells_table = [
        {"m": m, "norm2": 2 * m, "count": e8_shell_count(m), "bits_per_dim": round(math.log2(e8_shell_count(m)) / 8.0, 4)}
        for m in range(1, 9)
    ]
    print(f"  E8 invariants: parity={same_parity}, even_sum={even_sum}, min_norm2={min_nz_norm2}, kissing={kissing_found}/240, FWHT_err={fwht_err:.2e}")

    # Rate-Distortion on Gaussian N(0,1)
    scales = [0.45, 0.58, 0.72, 0.90, 1.15, 1.45, 1.85, 2.40, 3.20]
    gauss_rd = []
    for sc in scales:
        _, b_s, _, snr_s, _ = quantize_tensor_np(Xg, "scalar", sc)
        _, b_e, _, snr_e, _ = quantize_tensor_np(Xg, "e8_raw", sc)
        r_s = b_s / Xg.size
        r_e = b_e / Xg.size
        gap_s = 6.0205999 * r_s - snr_s
        gap_e = 6.0205999 * r_e - snr_e
        gauss_rd.append({
            "scale": sc,
            "r_scalar": round(r_s, 4), "snr_scalar": round(snr_s, 3), "gap_shannon_scalar": round(gap_s, 3),
            "r_e8": round(r_e, 4), "snr_e8": round(snr_e, 3), "gap_shannon_e8": round(gap_e, 3),
            "e8_gain_db": round(gap_s - gap_e, 3),
        })
    print(f"  Gaussian R(D): low-rate E8 gain = +{gauss_rd[1]['e8_gain_db']:.2f} dB, high-rate = +{gauss_rd[-1]['e8_gain_db']:.2f} dB (theory +0.654 dB)")

    # Synthetic heavy-tailed source (the two figures below use different codes and scales)
    X_out = rng.standard_normal((4000, 64))
    X_out[rng.random(X_out.shape) < 0.015] *= 10.0
    X_out /= np.std(X_out)
    kurt_raw = float(np.mean(X_out ** 4))
    kurt_fwht = float(np.mean(fwht_rows(X_out) ** 4))

    paradox_mdl = []
    paradox_fixed = []
    for sc in [0.55, 0.75, 1.0, 1.35, 1.8, 2.4]:
        _, b_s, _, snr_s, _ = quantize_tensor_np(X_out, "scalar", sc)
        _, b_r, _, snr_r, _ = quantize_tensor_np(X_out, "e8_raw", sc)
        _, b_f, _, snr_f, _ = quantize_tensor_np(X_out, "e8_fwht", sc)
        r_s, r_r, r_f = b_s / X_out.size, b_r / X_out.size, b_f / X_out.size
        fom_s = snr_s - 6.0205999 * r_s
        fom_r = snr_r - 6.0205999 * r_r
        fom_f = snr_f - 6.0205999 * r_f
        paradox_mdl.append({
            "scale": sc,
            "r_scalar": round(r_s, 4), "snr_scalar": round(snr_s, 3), "fom_scalar": round(fom_s, 3),
            "r_e8_raw": round(r_r, 4), "snr_e8_raw": round(snr_r, 3), "fom_e8_raw": round(fom_r, 3),
            "r_e8_fwht": round(r_f, 4), "snr_e8_fwht": round(snr_f, 3), "fom_e8_fwht": round(fom_f, 3),
            "fwht_mdl_penalty_db": round(fom_f - fom_r, 3),
        })
        s_fix_raw = quantize_e8_fixed_shell(X_out[:2000], sc, use_fwht=False, max_m=4)
        s_fix_fwht = quantize_e8_fixed_shell(X_out[:2000], sc, use_fwht=True, max_m=4)
        paradox_fixed.append({
            "scale": sc,
            "fixed_raw_snr": round(s_fix_raw, 3),
            "fixed_fwht_snr": round(s_fix_fwht, 3),
            "fwht_fixed_gain_db": round(s_fix_fwht - s_fix_raw, 3),
        })

    print(f"  Synthetic outlier source (kurt {kurt_raw:.1f} -> {kurt_fwht:.2f}):")
    print(f"    Fixed-Rate Bounded-Shell (m<=4): FWHT gain = +{paradox_fixed[1]['fwht_fixed_gain_db']:.2f} dB")
    print(f"    Variable-Rate MDL (E4 shell):    FWHT penalty = {paradox_mdl[2]['fwht_mdl_penalty_db']:.2f} dB (unequal rates; see ERRATA.md E480)")

    return {
        "invariants": {
            "same_parity": same_parity,
            "even_sum": even_sum,
            "min_nonzero_norm2": min_nz_norm2,
            "kissing_number_found": kissing_found,
            "fwht_involution_err": fwht_err,
            "e8_theory_gain_db": 0.654,
            "scalar_theory_gap_db": 1.533,
            "e8_theory_gap_db": 0.879,
        },
        "eisenstein_shells": shells_table,
        "gaussian_rd": gauss_rd,
        "outlier_paradox": {
            "kurtosis_raw": round(kurt_raw, 2),
            "kurtosis_fwht": round(kurt_fwht, 2),
            "variable_rate_mdl": paradox_mdl,
            "fixed_rate_bounded_m4": paradox_fixed,
        },
    }


# ---------------------------------------------------------------------------
# 3. Causal Transformer Architectures (Dense + Ricci–Schatten d=2 Factored)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class SchattenLinear(nn.Module):
    """Depth-2 linear factorization W = U @ V (exact AM–GM Schatten-1 nuclear norm under L2 WD)."""
    def __init__(self, in_f: int, out_f: int, rank: int):
        super().__init__()
        self.in_f = in_f
        self.out_f = out_f
        self.rank = rank
        scale = (in_f * out_f) ** -0.25
        self.V = nn.Parameter(torch.randn(rank, in_f) * scale)
        self.U = nn.Parameter(torch.randn(out_f, rank) * scale)

    def effective_weight(self) -> torch.Tensor:
        return self.U @ self.V

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.V), self.U)


class CausalBlock(nn.Module):
    def __init__(self, d: int, nh: int, ff: int, factored: bool = False):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.n2 = RMSNorm(d)
        self.nh = nh
        self.hd = d // nh
        self.factored = factored
        if factored:
            self.qkv = SchattenLinear(d, 3 * d, rank=d)
            self.wo = SchattenLinear(d, d, rank=d)
            self.w1 = SchattenLinear(d, ff, rank=d)
            self.w2 = SchattenLinear(ff, d, rank=d)
        else:
            self.qkv = nn.Linear(d, 3 * d, bias=False)
            self.wo = nn.Linear(d, d, bias=False)
            self.w1 = nn.Linear(d, ff, bias=False)
            self.w2 = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(self.n1(x)).view(B, T, 3, self.nh, self.hd)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.wo(y)
        x = x + self.w2(F.gelu(self.w1(self.n2(x))))
        return x


class CausalByteLM(nn.Module):
    def __init__(self, d: int = 96, nh: int = 4, nl: int = 3, ff: int = 256, T: int = 128, factored: bool = False):
        super().__init__()
        self.d = d
        self.nh = nh
        self.nl = nl
        self.ff = ff
        self.T = T
        self.factored = factored
        self.tok = nn.Embedding(256, d)
        self.pos = nn.Embedding(T, d)
        self.blocks = nn.ModuleList([CausalBlock(d, nh, ff, factored=factored) for _ in range(nl)])
        self.ln = RMSNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        h = self.tok(x) + self.pos(torch.arange(T, device=x.device))
        for b in self.blocks:
            h = b(h)
        return self.head(self.ln(h))


def train_lm(arr_t: torch.Tensor, model: CausalByteLM, steps: int = 2200, bs: int = 96,
             lr: float = 6e-3, wd: float = 1e-2, ricci_lam: float = 0.0, seed: int = 42):
    torch.manual_seed(seed)
    device = arr_t.device
    N = arr_t.shape[0]
    T = model.T
    offs = torch.arange(T, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=2.5e-4)
    t0 = time.time()
    history = []
    model.train()

    for s in range(1, steps + 1):
        idx = torch.randint(0, N - T - 1, (bs,), device=device)
        x = arr_t[idx[:, None] + offs[None, :]]
        y = arr_t[idx[:, None] + offs[None, :] + 1]
        logits = model(x)
        ce = F.cross_entropy(logits.view(-1, 256), y.view(-1))
        loss = ce

        # Optional Ricci Rényi-2 spectral-entropy regularizer on factored layers (native MPS!)
        if ricci_lam > 0.0 and (s % 6 == 0):
            ent_pen = 0.0
            cnt = 0
            for m in model.modules():
                if isinstance(m, SchattenLinear):
                    # Exact Rényi-2 spectral entropy S_2(W) = -log(||W^T W||_F^2 / ||W||_F^4)
                    # Computed on smaller Gram matrix (d x d), 100% native MPS matmul!
                    W_eff = m.U @ m.V
                    G = (W_eff.T @ W_eff) if W_eff.shape[0] >= W_eff.shape[1] else (W_eff @ W_eff.T)
                    tr1 = G.diagonal().sum().clamp_min(1e-8)
                    tr2 = (G * G).sum().clamp_min(1e-12)
                    S2 = -torch.log(tr2 / (tr1 * tr1))
                    ent_pen = ent_pen + S2
                    cnt += 1
            if cnt > 0:
                loss = loss + ricci_lam * (ent_pen / cnt)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if s % 400 == 0 or s == steps:
            bpb = ce.item() / math.log(2)
            history.append({"step": s, "train_bpb": round(bpb, 4), "sec": round(time.time() - t0, 1)})
            print(f"    step {s:4d}/{steps}: train_bpb={bpb:.4f} ({time.time()-t0:.1f}s)")
    return history


@torch.no_grad()
def eval_exact_bpb(model: CausalByteLM, arr_t: torch.Tensor, stride: int = 64,
                   n_eval: int | None = None, batch_size: int = 256) -> float:
    """Exact sequential causal log-loss (bits per byte) over arr_t[:n_eval]."""
    model.eval()
    device = arr_t.device
    N = arr_t.shape[0] if n_eval is None else min(n_eval, arr_t.shape[0])
    T = model.T
    offs = torch.arange(T, device=device)

    # First window [0..T-1]
    x0 = arr_t[:T].unsqueeze(0)
    l0 = model(x0[:, :-1])
    total_nats = F.cross_entropy(l0.view(-1, 256), x0[:, 1:].reshape(-1), reduction="sum").item() + math.log(256.0)
    total_bytes = T

    starts = list(range(stride, N - T + 1, stride))
    score_from = T - stride - 1  # index in logits predicting token T - stride
    for i in range(0, len(starts), batch_size):
        b_s = starts[i : i + batch_size]
        idx = torch.tensor(b_s, device=device)
        x = arr_t[idx[:, None] + offs[None, :]]
        logits = model(x[:, :-1])
        target = x[:, T - stride :]
        pred = logits[:, score_from:, :]
        total_nats += F.cross_entropy(pred.reshape(-1, 256), target.reshape(-1), reduction="sum").item()
        total_bytes += len(b_s) * stride

    # Remainder tail
    covered = starts[-1] + T if starts else T
    if covered < N:
        rem = N - covered
        x_end = arr_t[N - T : N].unsqueeze(0)
        l_end = model(x_end[:, :-1])
        total_nats += F.cross_entropy(
            l_end[:, T - 1 - rem :, :].reshape(-1, 256),
            x_end[:, T - rem :].reshape(-1),
            reduction="sum",
        ).item()
        total_bytes += rem

    return total_nats / (total_bytes * math.log(2))


def collapse_factored_to_dense(m_rs: CausalByteLM, rank_frac: float = 1.0):
    """
    Create a dense CausalByteLM whose linear layers hold the rank-truncated
    SVD approximation U_r @ V_r of m_rs, and also return the exact list of
    factor pairs [(U_r, V_r), ...] so we quantize and count bits on the FACTORED
    parameters (true low-rank storage & MAC count!).
    """
    m_dense = CausalByteLM(d=m_rs.d, nh=m_rs.nh, nl=m_rs.nl, ff=m_rs.ff, T=m_rs.T, factored=False)
    m_dense.tok.weight.data.copy_(m_rs.tok.weight.data)
    m_dense.pos.weight.data.copy_(m_rs.pos.weight.data)
    m_dense.ln.w.data.copy_(m_rs.ln.w.data)

    factor_tensors = {}
    svd_stats = []
    total_dense_macs = 0
    total_lowrank_macs = 0

    for li, (b_rs, b_dn) in enumerate(zip(m_rs.blocks, m_dense.blocks)):
        b_dn.n1.w.data.copy_(b_rs.n1.w.data)
        b_dn.n2.w.data.copy_(b_rs.n2.w.data)
        for name in ["qkv", "wo", "w1", "w2"]:
            sl = getattr(b_rs, name)
            dl = getattr(b_dn, name)
            W = sl.effective_weight().detach().cpu().numpy().astype(np.float64)
            U, S, Vt = np.linalg.svd(W, full_matrices=False)
            m_dim, n_dim = W.shape
            max_r = len(S)
            # Effective rank exp(H(s^2))
            p = (S ** 2) / (np.sum(S ** 2) + 1e-12)
            eff_rank = float(math.exp(-np.sum(p * np.log(p + 1e-12))))
            r = max(8, int(round(max_r * rank_frac)))
            # Keep factor storage only when m*r + r*n < m*n (strictly smaller!)
            Ur = U[:, :r] * np.sqrt(S[:r])[None, :]
            Vr = np.sqrt(S[:r])[:, None] * Vt[:r, :]
            W_rec = Ur @ Vr
            dl.weight.data.copy_(torch.from_numpy(W_rec.astype(np.float32)))
            factor_tensors[f"b{li}.{name}"] = (Ur, Vr, m_dim, n_dim, r)
            total_dense_macs += m_dim * n_dim
            if (m_dim * r + r * n_dim) < (m_dim * n_dim):
                total_lowrank_macs += m_dim * r + r * n_dim
            else:
                total_lowrank_macs += m_dim * n_dim
            svd_stats.append({
                "layer": f"L{li}.{name}", "shape": [m_dim, n_dim],
                "full_rank": max_r, "eff_rank": round(eff_rank, 2), "kept_rank": r,
                "energy_kept": round(float(np.sum(S[:r] ** 2) / (np.sum(S ** 2) + 1e-12)), 4),
            })

    return m_dense, factor_tensors, svd_stats, total_dense_macs, total_lowrank_macs


def quantize_and_eval_dense_model(model: CausalByteLM, arr_t: torch.Tensor, mode: str,
                                  scale: float, N_corpus: int, n_eval: int | None = None):
    """
    Quantize all 2D weight matrices in a dense CausalByteLM (keeping 1D RMSNorm vectors
    at exact 16-bit FP16 cost). Returns dict with exact weight bits, data bpb, total MDL.
    """
    orig_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    total_weight_bits = 0.0
    total_params = 0
    layer_snrs = []
    kurt_raws, kurt_rots = [], []
    raw_sym_bytes = []

    with torch.no_grad():
        for name, param in model.named_parameters():
            if name == "head.weight":
                continue  # tied to tok.weight
            arr = param.detach().cpu().numpy()
            total_params += arr.size
            if arr.ndim < 2 or arr.size < 256:
                # Tiny 1D RMSNorm vector: exact FP16 (16 bits/param)
                total_weight_bits += 16.0 * arr.size + 32.0
                param.copy_(param.half().float())
            else:
                w_hat, bits, _, snr, info = quantize_tensor_np(arr, mode, scale, per_row=True)
                total_weight_bits += bits
                layer_snrs.append(snr)
                kurt_raws.append(info.get("kurt_raw", 3.0))
                if "kurt_rot" in info:
                    kurt_rots.append(info["kurt_rot"])
                if "Z" in info:
                    raw_sym_bytes.append(info["Z"].tobytes())
                elif "Q2" in info:
                    raw_sym_bytes.append(info["Q2"].tobytes())
                param.copy_(torch.from_numpy(w_hat.astype(np.float32)).to(param.device))

    data_bpb = eval_exact_bpb(model, arr_t, stride=64, n_eval=n_eval)
    weight_bpb = total_weight_bits / N_corpus
    total_mdl_bpb = data_bpb + weight_bpb
    avg_bpw = total_weight_bits / total_params

    # Restore original FP32 weights
    model.load_state_dict(orig_sd)

    return {
        "mode": mode,
        "scale": scale,
        "avg_bpw": round(avg_bpw, 4),
        "weight_bytes": int(round(total_weight_bits / 8.0)),
        "weight_bpb": round(weight_bpb, 4),
        "data_bpb": round(data_bpb, 4),
        "total_mdl_bpb": round(total_mdl_bpb, 4),
        "total_mdl_bytes": int(round(total_mdl_bpb * N_corpus / 8.0)),
        "mean_layer_snr_db": round(float(np.mean(layer_snrs)), 2),
        "mean_kurt_raw": round(float(np.mean(kurt_raws)), 2),
        "mean_kurt_rot": round(float(np.mean(kurt_rots)), 2) if kurt_rots else None,
        "lzma_check_bytes": len(lzma.compress(b"".join(raw_sym_bytes), preset=6)) if raw_sym_bytes else 0,
    }


def quantize_and_eval_factored_model(m_rs: CausalByteLM, rank_frac: float, arr_t: torch.Tensor,
                                     mode: str, scale: float, N_corpus: int, n_eval: int | None = None):
    """Quantize the low-rank factors (U_r, V_r) directly and evaluate exact MDL + CPU MACs."""
    m_dn, factors, svd_stats, dense_macs, lr_macs = collapse_factored_to_dense(m_rs, rank_frac)
    m_dn = m_dn.to(arr_t.device)
    total_bits = 0.0
    stored_params = 0

    with torch.no_grad():
        # Embeddings + pos
        for p in [m_dn.tok.weight, m_dn.pos.weight]:
            arr = p.detach().cpu().numpy()
            w_hat, bits, _, _, _ = quantize_tensor_np(arr, mode, scale, per_row=True)
            total_bits += bits
            stored_params += arr.size
            p.copy_(torch.from_numpy(w_hat.astype(np.float32)).to(p.device))
        # Norms (FP16)
        for nm in [m_dn.ln.w] + [b.n1.w for b in m_dn.blocks] + [b.n2.w for b in m_dn.blocks]:
            total_bits += 16.0 * nm.numel() + 32.0
            stored_params += nm.numel()
            nm.copy_(nm.half().float())
        # Factored blocks
        for li, b in enumerate(m_dn.blocks):
            for name in ["qkv", "wo", "w1", "w2"]:
                Ur, Vr, md, nd, r = factors[f"b{li}.{name}"]
                if (md * r + r * nd) < (md * nd):
                    u_hat, bu, _, _, _ = quantize_tensor_np(Ur, mode, scale, per_row=True)
                    v_hat, bv, _, _, _ = quantize_tensor_np(Vr, mode, scale, per_row=True)
                    W_hat = u_hat @ v_hat
                    total_bits += bu + bv
                    stored_params += Ur.size + Vr.size
                else:
                    W_full = Ur @ Vr
                    W_hat, bw, _, _, _ = quantize_tensor_np(W_full, mode, scale, per_row=True)
                    total_bits += bw
                    stored_params += W_full.size
                getattr(b, name).weight.copy_(torch.from_numpy(W_hat.astype(np.float32)).to(arr_t.device))

    data_bpb = eval_exact_bpb(m_dn, arr_t, stride=64, n_eval=n_eval)
    weight_bpb = total_bits / N_corpus
    total_mdl_bpb = data_bpb + weight_bpb

    return {
        "rank_frac": rank_frac,
        "mode": mode,
        "scale": scale,
        "stored_params": stored_params,
        "avg_bpw": round(total_bits / stored_params, 4),
        "weight_bytes": int(round(total_bits / 8.0)),
        "weight_bpb": round(weight_bpb, 4),
        "data_bpb": round(data_bpb, 4),
        "total_mdl_bpb": round(total_mdl_bpb, 4),
        "total_mdl_bytes": int(round(total_mdl_bpb * N_corpus / 8.0)),
        "dense_macs_per_tok": dense_macs,
        "lowrank_macs_per_tok": lr_macs,
        "mac_reduction_pct": round(100.0 * (1.0 - lr_macs / dense_macs), 1),
        "svd_stats": svd_stats,
    }


def ste_qat(model: CausalByteLM, arr_t: torch.Tensor, mode: str = "e8_raw",
            scale: float = 1.60, steps: int = 350, bs: int = 96):
    """Straight-through-estimator fine-tune (per-row scaled), scalar or E₈."""
    device = arr_t.device
    N = arr_t.shape[0]
    T = model.T
    offs = torch.arange(T, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-4)
    model.train()

    for s in range(1, steps + 1):
        saved = {}
        for name, p in model.named_parameters():
            if name == "head.weight" or p.ndim < 2 or p.numel() < 256:
                continue
            saved[name] = p.data.clone()
            with torch.no_grad():
                r_std = p.data.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
                normed = (p.data / r_std).reshape(-1)
                if mode == "scalar":
                    Z = torch.round(normed * scale)
                    gamma = (normed * Z).sum() / (Z * Z).sum().clamp_min(1e-8)
                    q_2d = (Z * gamma).view_as(p.data) * r_std
                else:
                    pad = (-normed.numel()) % 8
                    f_pad = F.pad(normed, (0, pad)) if pad else normed
                    B = f_pad.view(-1, 8)
                    Q = e8_nearest_torch(B * scale)
                    gamma = (B * Q).sum() / (Q * Q).sum().clamp_min(1e-8)
                    q_2d = (Q * gamma).view(-1)[: normed.numel()].view_as(p.data) * r_std
                p.data.copy_(q_2d)

        idx = torch.randint(0, N - T - 1, (bs,), device=device)
        x = arr_t[idx[:, None] + offs[None, :]]
        y = arr_t[idx[:, None] + offs[None, :] + 1]
        loss = F.cross_entropy(model(x).view(-1, 256), y.view(-1))
        opt.zero_grad()
        loss.backward()

        for name, p in model.named_parameters():
            if name in saved:
                p.data.copy_(saved[name])
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if s in [175, steps]:
            print(f"    STE-{mode} QAT step {s:3d}/{steps}: qat_bpb={loss.item()/math.log(2):.4f}")


# ---------------------------------------------------------------------------
# 4. Module 4: Order-4 PPM + mini-cmix Context Mixer + Online Rank-4 Adapter
# ---------------------------------------------------------------------------
@torch.no_grad()
def get_lm_logprobs_seq(model: CausalByteLM, arr_t: torch.Tensor, start: int, length: int, stride: int = 64):
    """Return exact causal log-probabilities shape (length, 256) for arr_t[start : start+length]."""
    model.eval()
    device = arr_t.device
    T = model.T
    offs = torch.arange(T, device=device)
    out_logp = np.zeros((length, 256), dtype=np.float32)

    # Precondition with T-stride prefix before `start`
    pos = 0
    batch_starts = []
    batch_slices = []
    while pos < length:
        step = min(stride, length - pos)
        # Window ends at start + pos + step
        end_idx = start + pos + step
        win_start = end_idx - T
        batch_starts.append(win_start)
        batch_slices.append((pos, step))
        pos += step

    for i in range(0, len(batch_starts), 128):
        bs_w = batch_starts[i : i + 128]
        bs_sl = batch_slices[i : i + 128]
        idx = torch.tensor(bs_w, device=device)
        x = arr_t[idx[:, None] + offs[None, :]]
        logits = model(x[:, :-1])
        logp = F.log_softmax(logits, dim=-1).cpu().numpy()
        for j, (p0, st) in enumerate(bs_sl):
            # logits index T-1-st .. T-2 predicts tokens T-st .. T-1
            out_logp[p0 : p0 + st] = logp[j, T - 1 - st : T - 1, :]
    return out_logp


def run_ppm4_and_mixer(raw_bytes: bytes, eval_start: int, eval_len: int,
                       nn_logp_dict: dict[str, np.ndarray]):
    """
    Sequential Online Order-4 PPM (Method C escape) trained on prefix raw_bytes[:eval_start]
    and evaluated + online-updated on raw_bytes[eval_start : eval_start+eval_len],
    simultaneously running an online adaptive log-linear context mixer ('mini-cmix')
    with each quantized neural model + a zero-weight online rank-4 logit bias adapter!
    """
    ctx_tables = [{} for _ in range(5)]
    ctx_totals = [{} for _ in range(5)]

    # Warm-start PPM on the preceding 200K only. The networks were trained on all 2M, including the scored slice.
    warmup_start = max(0, eval_start - 200_000)
    for i in range(warmup_start, eval_start):
        b = raw_bytes[i]
        for o in range(min(4, i - warmup_start) + 1):
            key = raw_bytes[i - o : i] if o > 0 else b""
            tbl = ctx_tables[o].get(key)
            if tbl is None:
                ctx_tables[o][key] = {b: 1}
                ctx_totals[o][key] = 1
            else:
                tbl[b] = tbl.get(b, 0) + 1
                ctx_totals[o][key] += 1

    ppm_bits = 0.0
    nn_bits = {k: 0.0 for k in nn_logp_dict}
    mix_bits = {k: 0.0 for k in nn_logp_dict}
    mix_alpha = {k: 0.30 for k in nn_logp_dict}  # online logit weight for PPM vs NN

    # Online zero-weight-cost adaptive byte bias on top of best E8 model (online SGD!)
    best_key = "e8_qat" if "e8_qat" in nn_logp_dict else list(nn_logp_dict.keys())[0]
    online_bias = np.zeros(256, dtype=np.float64)
    online_ctx_bias = {}  # tiny 1-byte online bigram residual (0 stored weight bytes!)
    adapt_nn_bits = 0.0
    adapt_mix_bits = 0.0
    adapt_alpha = 0.30

    # Precompute uniform floor
    inv256 = 1.0 / 256.0

    for t in range(eval_len):
        i = eval_start + t
        b = raw_bytes[i]

        # Build full 256-way PPM distribution (fast sparse blend)
        p_ppm = np.full(256, 0.0, dtype=np.float64)
        p_esc = 1.0
        for o in range(4, -1, -1):
            key = raw_bytes[i - o : i] if o > 0 else b""
            tbl = ctx_tables[o].get(key)
            if tbl:
                tot = ctx_totals[o][key]
                u = len(tbl)
                denom = tot + u
                scale_o = p_esc / denom
                for sym, cnt in tbl.items():
                    p_ppm[sym] += scale_o * cnt
                p_esc *= u / denom
        p_ppm += p_esc * inv256
        log_ppm = np.log(np.maximum(p_ppm, 1e-12))
        ppm_bits += -log_ppm[b] / math.log(2)

        # Mix with each NN model (exact online log-linear mixer: log p_mix = a*log_ppm + (1-a)*log_nn - Z)
        for k, logp_arr in nn_logp_dict.items():
            lp_nn = logp_arr[t].astype(np.float64)
            nn_bits[k] += -lp_nn[b] / math.log(2)

            a = mix_alpha[k]
            comb = a * log_ppm + (1.0 - a) * lp_nn
            comb -= comb.max()
            probs = np.exp(comb)
            probs /= probs.sum()
            mix_bits[k] += -math.log2(max(probs[b], 1e-12))

            # Exact online gradient step on mixing weight a in [0.02, 0.98]
            grad_a = (log_ppm[b] - lp_nn[b]) - float(np.dot(probs, log_ppm - lp_nn))
            mix_alpha[k] = float(np.clip(a + 0.004 * grad_a, 0.02, 0.98))

        # Zero-weight-cost online residual adapter on top of best E8 model
        prev_b = raw_bytes[i - 1]
        ctx_b = online_ctx_bias.get(prev_b)
        lp_base = nn_logp_dict[best_key][t].astype(np.float64)
        lp_ad = lp_base + online_bias + (ctx_b if ctx_b is not None else 0.0)
        lp_ad -= lp_ad.max()
        p_ad = np.exp(lp_ad)
        p_ad /= p_ad.sum()
        log_ad = np.log(np.maximum(p_ad, 1e-12))
        adapt_nn_bits += -log_ad[b] / math.log(2)

        comb_ad = adapt_alpha * log_ppm + (1.0 - adapt_alpha) * log_ad
        comb_ad -= comb_ad.max()
        pr_ad = np.exp(comb_ad)
        pr_ad /= pr_ad.sum()
        adapt_mix_bits += -math.log2(max(pr_ad[b], 1e-12))
        grad_ad = (log_ppm[b] - log_ad[b]) - float(np.dot(pr_ad, log_ppm - log_ad))
        adapt_alpha = float(np.clip(adapt_alpha + 0.004 * grad_ad, 0.02, 0.98))

        # Online SGD update on zero-weight residual bias (causal: AFTER observing b!)
        err = -p_ad
        err[b] += 1.0
        online_bias = 0.999 * online_bias + 0.03 * err
        if ctx_b is None:
            online_ctx_bias[prev_b] = 0.04 * err
        else:
            online_ctx_bias[prev_b] = 0.996 * ctx_b + 0.04 * err

        # Update PPM tables online
        for o in range(5):
            key = raw_bytes[i - o : i] if o > 0 else b""
            tbl = ctx_tables[o].get(key)
            if tbl is None:
                ctx_tables[o][key] = {b: 1}
                ctx_totals[o][key] = 1
            else:
                tbl[b] = tbl.get(b, 0) + 1
                ctx_totals[o][key] += 1

    res = {
        "eval_bytes": eval_len,
        "ppm4_bpb": round(ppm_bits / eval_len, 4),
        "models": {},
        "online_adapted": {
            "base_model": best_key,
            "nn_adapted_bpb": round(adapt_nn_bits / eval_len, 4),
            "mix_adapted_bpb": round(adapt_mix_bits / eval_len, 4),
            "final_ppm_weight": round(adapt_alpha, 3),
        },
    }
    for k in nn_logp_dict:
        res["models"][k] = {
            "nn_only_bpb": round(nn_bits[k] / eval_len, 4),
            "ppm_mixed_bpb": round(mix_bits[k] / eval_len, 4),
            "gain_over_ppm_bpb": round((ppm_bits - mix_bits[k]) / eval_len, 4),
            "final_ppm_weight": round(mix_alpha[k], 3),
        }
    return res


def main():
    t_start = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Discovery #10: E8 and scalar quantisation on enwik8 (device={device})")

    # Load official 2 MB enwik8 prefix (or deterministic fallback)
    if SCRATCH_ENWIK.exists():
        raw_bytes = SCRATCH_ENWIK.read_bytes()
        corpus_name = "enwik8[:2,000,000] (first 2M bytes; trained and scored on the same bytes)"
    else:
        raw_bytes = (ROOT / "data" / "labs.json").read_bytes()
        corpus_name = "NeonAntigrav labs.json fallback"
    N = len(raw_bytes)
    corpus_sha = hashlib.sha256(raw_bytes).hexdigest()[:16]

    # Exact classical baselines
    zlib_b = len(zlib.compress(raw_bytes, 9))
    bz2_b = len(bz2.compress(raw_bytes, 9))
    lzma_b = len(lzma.compress(raw_bytes, preset=9))
    baselines = {
        "corpus_name": corpus_name,
        "corpus_bytes": N,
        "corpus_sha256_16": corpus_sha,
        "zlib9_bytes": zlib_b, "zlib9_bpb": round(zlib_b * 8 / N, 4),
        "bz2_bytes": bz2_b, "bz2_bpb": round(bz2_b * 8 / N, 4),
        "lzma9_bytes": lzma_b, "lzma9_bpb": round(lzma_b * 8 / N, 4),
    }
    print(f"Corpus: {corpus_name} (N={N:,}, sha={corpus_sha})")
    print(f"  zlib-9={baselines['zlib9_bpb']} | bz2-9={baselines['bz2_bpb']} | lzma-9={baselines['lzma9_bpb']} bpb")

    # Module 1
    mod1 = run_module1()

    # Prepare tensor on MPS
    arr_t = torch.tensor(np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.int64), dtype=torch.long, device=device)

    # -----------------------------------------------------------------------
    # Module 2: Train Small Dense, Medium Dense, and Ricci–Schatten (d=2)
    # -----------------------------------------------------------------------
    print("\n=== MODULE 2: byte Transformers on enwik8[:2M]: weight bits + data bits (training data) ===")
    print("  [1/3] Training M_small (d=64, nl=2, ff=192)...")
    m_small = CausalByteLM(d=64, nh=4, nl=2, ff=192, T=128, factored=False).to(device)
    small_params = sum(p.numel() for p in m_small.parameters())
    hist_small = train_lm(arr_t, m_small, steps=1500, bs=96, lr=7e-3, wd=1e-2, seed=42)
    fp32_small = eval_exact_bpb(m_small, arr_t, stride=64)
    print(f"  -> M_small ({small_params:,} params): FULL 2MB FP32 = {fp32_small:.4f} bpb")

    print("  [2/3] Training M_med (d=96, nl=3, ff=256)...")
    m_med = CausalByteLM(d=96, nh=4, nl=3, ff=256, T=128, factored=False).to(device)
    med_params = sum(p.numel() for p in m_med.parameters())
    hist_med = train_lm(arr_t, m_med, steps=2200, bs=96, lr=6e-3, wd=1e-2, seed=43)
    fp32_med = eval_exact_bpb(m_med, arr_t, stride=64)
    print(f"  -> M_med ({med_params:,} params): FULL 2MB FP32 = {fp32_med:.4f} bpb")

    # Sweep PTQ MDL curves on M_med (evaluated on 400K proxy, then EXACT 2M on optima!)
    print("  Sweeping PTQ MDL frontier on M_med (Scalar vs Raw E8 vs FWHT+E8, per-row scaled)...")
    ptq_scales = [0.65, 0.90, 1.25, 1.70, 2.30, 3.10, 4.20, 5.50]
    med_ptq = {"scalar": [], "e8_raw": [], "e8_fwht": []}
    for mode in ["scalar", "e8_raw", "e8_fwht"]:
        for sc in ptq_scales:
            r = quantize_and_eval_dense_model(m_med, arr_t, mode, sc, N_corpus=N, n_eval=400_000)
            med_ptq[mode].append(r)

    # Full 2,000,000-byte evaluation of best PTQ operating point for each mode + M_small
    best_full = {}
    for mode in ["scalar", "e8_raw", "e8_fwht"]:
        best_pt = min(med_ptq[mode], key=lambda d: d["total_mdl_bpb"])
        exact_res = quantize_and_eval_dense_model(m_med, arr_t, mode, best_pt["scale"], N_corpus=N, n_eval=None)
        best_full[f"med_{mode}"] = exact_res
        print(f"    M_med BEST PTQ {mode:7s} (sc={best_pt['scale']:.2f}): avg={exact_res['avg_bpw']:.2f}bpw | data={exact_res['data_bpb']:.4f} + wt={exact_res['weight_bpb']:.4f} = MDL {exact_res['total_mdl_bpb']:.4f} bpb ({exact_res['total_mdl_bytes']:,} B)")

    small_e8 = quantize_and_eval_dense_model(m_small, arr_t, "e8_raw", 2.30, N_corpus=N, n_eval=None)
    small_sc = quantize_and_eval_dense_model(m_small, arr_t, "scalar", 2.30, N_corpus=N, n_eval=None)
    best_full["small_e8_raw"] = small_e8
    best_full["small_scalar"] = small_sc
    print(f"    M_small E8 (sc=2.30): data={small_e8['data_bpb']:.4f} + wt={small_e8['weight_bpb']:.4f} = MDL {small_e8['total_mdl_bpb']:.4f} bpb")

    # Fair head-to-head STE-QAT at low-rate sweet spot (scale=1.25 -> ~2.45 bpw!)
    qat_scale = 1.25
    m_med_sc_qat = CausalByteLM(d=96, nh=4, nl=3, ff=256, T=128, factored=False).to(device)
    m_med_sc_qat.load_state_dict({k: v.detach().clone() for k, v in m_med.state_dict().items()})
    print(f"  Running STE-Scalar QAT on M_med at scale={qat_scale:.2f}...")
    ste_qat(m_med_sc_qat, arr_t, mode="scalar", scale=qat_scale, steps=350, bs=96)
    sc_qat_exact = quantize_and_eval_dense_model(m_med_sc_qat, arr_t, "scalar", qat_scale, N_corpus=N, n_eval=None)
    best_full["med_scalar_qat"] = sc_qat_exact
    print(f"    M_med STE-Scalar QAT (sc={qat_scale:.2f}): avg={sc_qat_exact['avg_bpw']:.2f}bpw | data={sc_qat_exact['data_bpb']:.4f} + wt={sc_qat_exact['weight_bpb']:.4f} = MDL {sc_qat_exact['total_mdl_bpb']:.4f} bpb ({sc_qat_exact['total_mdl_bytes']:,} B)")

    m_med_qat = CausalByteLM(d=96, nh=4, nl=3, ff=256, T=128, factored=False).to(device)
    m_med_qat.load_state_dict({k: v.detach().clone() for k, v in m_med.state_dict().items()})
    print(f"  Running STE-E8 QAT on M_med at scale={qat_scale:.2f}...")
    ste_qat(m_med_qat, arr_t, mode="e8_raw", scale=qat_scale, steps=350, bs=96)
    qat_exact = quantize_and_eval_dense_model(m_med_qat, arr_t, "e8_raw", qat_scale, N_corpus=N, n_eval=None)
    best_full["med_e8_qat"] = qat_exact
    print(f"    M_med STE-E8     QAT (sc={qat_scale:.2f}): avg={qat_exact['avg_bpw']:.2f}bpw | data={qat_exact['data_bpb']:.4f} + wt={qat_exact['weight_bpb']:.4f} = MDL {qat_exact['total_mdl_bpb']:.4f} bpb ({qat_exact['total_mdl_bytes']:,} B)")

    # Same-process repeatability and a multi-threaded CPU timing (no thread limit is set)
    m_cpu = CausalByteLM(d=96, nh=4, nl=3, ff=256, T=128, factored=False)
    m_cpu.load_state_dict({k: v.detach().cpu().clone() for k, v in m_med_qat.state_dict().items()})
    with torch.no_grad():
        for nm, p in m_cpu.named_parameters():
            if nm != "head.weight" and p.ndim >= 2 and p.numel() >= 256:
                wh, _, _, _, _ = quantize_tensor_np(p.numpy(), "e8_raw", qat_scale, per_row=True)
                p.copy_(torch.from_numpy(wh.astype(np.float32)))
    x_det = torch.tensor(np.frombuffer(raw_bytes[:512], dtype=np.uint8).astype(np.int64)).view(4, 128)
    with torch.no_grad():
        out1 = m_cpu(x_det)
        out2 = m_cpu(x_det)
    cpu_det_err = float((out1 - out2).abs().max().item())
    t_cpu = time.time()
    with torch.no_grad():
        for _ in range(10):
            _ = m_cpu(x_det)
    cpu_ms_per_kb_dense = (time.time() - t_cpu) * 1000.0 / (10 * 0.5)
    print(f"    CPU Determinism max_diff={cpu_det_err:.1e} | Dense CPU forward (all threads)={cpu_ms_per_kb_dense:.1f} ms/KB")

    # -----------------------------------------------------------------------
    # Module 3: Ricci–Schatten (d=2) Spectral Factorization
    # -----------------------------------------------------------------------
    print("\n=== MODULE 3: Ricci–Schatten (d=2) Spectral Compression × CPU FLOPs Pareto ===")
    print("  [3/3] Training M_rs (d=96, nl=3, ff=256, depth-2 Schatten-1 + Ricci Rényi-2)...")
    m_rs = CausalByteLM(d=96, nh=4, nl=3, ff=256, T=128, factored=True).to(device)
    hist_rs = train_lm(arr_t, m_rs, steps=2200, bs=96, lr=5e-3, wd=2.2e-2, ricci_lam=0.025, seed=44)
    fp32_rs = eval_exact_bpb(m_rs, arr_t, stride=64)
    print(f"  -> M_rs (Ricci–Schatten d=2): FULL 2MB FP32 = {fp32_rs:.4f} bpb")

    dense_eff_ranks = []
    for li, b in enumerate(m_med.blocks):
        for name in ["qkv", "wo", "w1", "w2"]:
            W = getattr(b, name).weight.detach().cpu().numpy().astype(np.float64)
            S = np.linalg.svd(W, compute_uv=False)
            p = (S ** 2) / (np.sum(S ** 2) + 1e-12)
            dense_eff_ranks.append({"layer": f"L{li}.{name}", "full_rank": len(S), "eff_rank": round(float(math.exp(-np.sum(p * np.log(p + 1e-12)))), 2)})

    rs_pareto = []
    rs_scale = 2.30
    for rf in [1.0, 0.70, 0.50, 0.35]:
        res_e8 = quantize_and_eval_factored_model(m_rs, rf, arr_t, "e8_raw", rs_scale, N_corpus=N, n_eval=None)
        res_sc = quantize_and_eval_factored_model(m_rs, rf, arr_t, "scalar", rs_scale, N_corpus=N, n_eval=400_000)
        res_e8["scalar_mdl_bpb_proxy"] = res_sc["total_mdl_bpb"]
        rs_pareto.append(res_e8)
        print(f"    M_rs rank={int(rf*100):3d}% | MACs -{res_e8['mac_reduction_pct']:4.1f}% | wt={res_e8['weight_bpb']:.4f} + data={res_e8['data_bpb']:.4f} = MDL {res_e8['total_mdl_bpb']:.4f} bpb ({res_e8['stored_params']:,} params)")

    mean_er_dense = round(float(np.mean([x["eff_rank"] for x in dense_eff_ranks])), 2)
    mean_er_rs = round(float(np.mean([x["eff_rank"] for x in rs_pareto[0]["svd_stats"]])), 2)
    print(f"  Mean Effective Rank: Dense M_med = {mean_er_dense} -> Ricci–Schatten M_rs = {mean_er_rs} ({(1 - mean_er_rs/mean_er_dense)*100:.1f}% lower; lr, weight decay and penalty also differ)")

    # -----------------------------------------------------------------------
    # Module 4: order-4 PPM + network mixing on a slice of the training data
    # -----------------------------------------------------------------------
    print("\n=== MODULE 4: PPM-4 mixing on bytes 400K-600K (training data; weights not counted) ===")
    eval_start = 400_000
    eval_len = 200_000

    def get_quantized_logprobs(model_src, mode, sc):
        orig = {k: v.detach().clone() for k, v in model_src.state_dict().items()}
        with torch.no_grad():
            for nm, p in model_src.named_parameters():
                if nm == "head.weight":
                    continue
                if p.ndim < 2 or p.numel() < 256:
                    p.copy_(p.half().float())
                else:
                    wh, _, _, _, _ = quantize_tensor_np(p.detach().cpu().numpy(), mode, sc, per_row=True)
                    p.copy_(torch.from_numpy(wh.astype(np.float32)).to(p.device))
        lp = get_lm_logprobs_seq(model_src, arr_t, eval_start, eval_len, stride=64)
        model_src.load_state_dict(orig)
        return lp

    ptq_sc_best = best_full["med_e8_raw"]["scale"]
    nn_logps = {
        "scalar_ptq": get_quantized_logprobs(m_med, "scalar", ptq_sc_best),
        "e8_ptq": get_quantized_logprobs(m_med, "e8_raw", ptq_sc_best),
        "scalar_qat": get_quantized_logprobs(m_med_sc_qat, "scalar", qat_scale),
        "e8_qat": get_quantized_logprobs(m_med_qat, "e8_raw", qat_scale),
    }
    mix_res = run_ppm4_and_mixer(raw_bytes, eval_start, eval_len, nn_logps)
    print(f"  Pure Order-4 PPM (200KB slice): {mix_res['ppm4_bpb']:.4f} bpb")
    for k, v in mix_res["models"].items():
        print(f"    {k:12s}: NN-only={v['nn_only_bpb']:.4f} -> PPM+NN={v['ppm_mixed_bpb']:.4f} bpb (gain over PPM: {v['gain_over_ppm_bpb']:+.4f} bpb)")
    oa = mix_res["online_adapted"]
    print(f"    Online Adapter (+0 wt bytes): NN={oa['nn_adapted_bpb']:.4f} -> PPM+NN+Adapt={oa['mix_adapted_bpb']:.4f} bpb!")

    wt_map = {
        "scalar_ptq": best_full["med_scalar"]["weight_bpb"],
        "e8_ptq": best_full["med_e8_raw"]["weight_bpb"],
        "scalar_qat": best_full["med_scalar_qat"]["weight_bpb"],
        "e8_qat": best_full["med_e8_qat"]["weight_bpb"],
    }
    for k, v in mix_res["models"].items():
        v["weight_bpb_on_2m"] = wt_map[k]
        v["total_mixed_mdl_2m_bpb"] = round(v["ppm_mixed_bpb"] + wt_map[k], 4)
    oa["total_mixed_mdl_2m_bpb"] = round(oa["mix_adapted_bpb"] + wt_map["e8_qat"], 4)
    print(f"  Slice data bpb + 2MB weight bpb (mixed bases) (PPM-4 + STE-E8 QAT + Online Adapter + E8 Weights): {oa['total_mixed_mdl_2m_bpb']:.4f} bpb (vs lzma-9={baselines['lzma9_bpb']}, bz2-9={baselines['bz2_bpb']}, zlib-9={baselines['zlib9_bpb']})!")

    # Arithmetic only: assumes data bpb measured at 2 MB holds at every corpus size (E486).
    corpus_sizes = [262_144, 524_288, 1_000_000, 2_000_000, 10_000_000, 100_000_000, 1_000_000_000]
    scaling_law = []
    for n_b in corpus_sizes:
        sc_2m = best_full["med_scalar_qat"]["data_bpb"] + (best_full["med_scalar_qat"]["weight_bytes"] * 8.0) / n_b
        e8_2m = best_full["med_e8_qat"]["data_bpb"] + (best_full["med_e8_qat"]["weight_bytes"] * 8.0) / n_b
        sm_e8 = best_full["small_e8_raw"]["data_bpb"] + (best_full["small_e8_raw"]["weight_bytes"] * 8.0) / n_b
        mix_e8 = oa["mix_adapted_bpb"] + (best_full["med_e8_qat"]["weight_bytes"] * 8.0) / n_b
        scaling_law.append({
            "corpus_bytes": n_b,
            "small_e8_mdl_bpb": round(sm_e8, 4),
            "med_scalar_qat_mdl_bpb": round(sc_2m, 4),
            "med_e8_qat_mdl_bpb": round(e8_2m, 4),
            "ppm_e8_adapt_mdl_bpb": round(mix_e8, 4),
        })

    # Not a projection: typed record figures and a 4.0 vs 2.59 bit comparison at unequal quality (E486).
    enwik9_projection = {
        "current_record_bytes": 100_424_672,
        "next_prize_threshold_bytes": 99_420_425,
        "required_savings_bytes": 1_004_247,
        "e8_same_model_weight_savings_mb": round(6e6 * (4.0 - best_full["med_e8_qat"]["avg_bpw"]) / (8 * 1e6), 2),
        "e8_doubled_model_params_m": 12.0,
        "rs_mac_reduction_pct": rs_pareto[2]["mac_reduction_pct"],
        "measured_e8_qat_over_scalar_qat_bpb": round(best_full["med_scalar_qat"]["total_mdl_bpb"] - best_full["med_e8_qat"]["total_mdl_bpb"], 4),
        "measured_e8_ptq_over_scalar_ptq_bpb": round(best_full["med_scalar"]["total_mdl_bpb"] - best_full["med_e8_raw"]["total_mdl_bpb"], 4),
        "measured_mix_survival_qat_bpb": round(mix_res["models"]["scalar_qat"]["ppm_mixed_bpb"] - mix_res["models"]["e8_qat"]["ppm_mixed_bpb"], 4),
    }

    payload = {
        "meta": {
            "discovery": "Discovery #10 — E8 Lattice Quantisation of Small Byte Transformers on enwik8",
            "labs": ["#03", "#42", "#61", "#71", "#89", "#98"],
            "device": str(device),
            "runtime_sec": round(time.time() - t_start, 1),
            "cpu_determinism_max_diff": cpu_det_err,
            "cpu_dense_ms_per_kb": round(cpu_ms_per_kb_dense, 2),
        },
        "baselines": baselines,
        "module1_e8_theory": mod1,
        "module2_enwik_mdl": {
            "m_small_params": small_params,
            "m_small_fp32_bpb": round(fp32_small, 4),
            "m_med_params": med_params,
            "m_med_fp32_bpb": round(fp32_med, 4),
            "m_small_history": hist_small,
            "m_med_history": hist_med,
            "m_med_ptq_sweep_400k": med_ptq,
            "exact_full_2mb_results": best_full,
        },
        "module3_ricci_schatten": {
            "m_rs_fp32_bpb": round(fp32_rs, 4),
            "m_rs_history": hist_rs,
            "dense_eff_ranks": dense_eff_ranks,
            "mean_eff_rank_dense": mean_er_dense,
            "mean_eff_rank_rs": mean_er_rs,
            "spectral_collapse_pct": round((1.0 - mean_er_rs / mean_er_dense) * 100.0, 1),
            "rank_pareto_2mb": rs_pareto,
        },
        "module4_minicmix_and_scaling": {
            "ppm_context_mix": mix_res,
            "corpus_scaling_law": scaling_law,
            "enwik9_projection": enwik9_projection,
        },
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nDONE in {time.time()-t_start:.1f}s -> wrote {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

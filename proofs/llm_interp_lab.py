#!/usr/bin/env python3
"""
Lab #61: Mechanistic Interpretability — RoPE Spirals (O-dot), Induction Heads & SAEs
====================================================================================
Three separate small models of mechanisms studied in language models. None is a trained language model.

  1. Rotary Position Embeddings (RoPE, Su et al. 2021) & NTK Context Extension:
     - Multi-frequency 2D rotation blocks R_{m * theta_k}, theta_k = base^(-2k / d).
     - Verify exact relative-position shift invariance:
         <R_{m} q, R_{n} k> == <q, R_{n - m} k>  to machine precision (~1e-15)!
     - Verify long-term attention kernel decay K(Delta) = (2/d) sum_k cos(Delta * theta_k)
       and how a larger base (10,000 -> 500,000) slows the slow frequencies.

  2. Two-layer induction circuit with HAND-SET weights (it copies by construction) ([A][B] ... [A] -> [B]):
     - Layer 1 (Previous-Token Head): uses relative offset Delta = -1 to copy token x_{t-1}
       into a dedicated residual-stream subspace at position t.
     - Layer 2 (Induction Head): matches current token query Q_2(x_T = A) against Layer-1's
       shifted key K_2(x_{t-1} = A), attending straight to position t (which holds [B]!)
       and writing [B] to the unembedding logits!
     - Over 100 random sequences (V = 16, T = 24): the full circuit copies every time. With
       layer 1 removed, accuracy falls to about 19%, above the 6.25% of a guess, because the
       average over the context still contains [B].

  3. Real Sparse Autoencoder (SAE) Trained from Scratch Disentangling Superposition:
     - Pack M = 16 sparse ground-truth concepts (p_active = 0.12) into d = 6 polysemantic
       residual-stream neurons (2.67x overcomplete!).
     - Train a real Top-K Sparse Autoencoder (6 -> 24 unit-norm dictionary atoms) via
       gradient descent on 4,000 activations in pure NumPy.
     - Recovery depends on the random seed: across nine seeds it ranges from 8 to 16 of the 16
       features (all 16 in two of the seeds run here); reconstruction R^2 is about 0.9.
"""

import math
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np


# ----------------------------------------------------------------------
# [1] RoPE Exact Relative Shift Invariance & NTK Context Scaling
# ----------------------------------------------------------------------
def apply_rope(x, pos, base=10000.0):
    """Apply exact 2D rotary embeddings to vector x (even dim d) at integer position pos."""
    d = x.shape[-1]
    half = d // 2
    freqs = base ** (-2.0 * np.arange(half) / d)
    angles = pos * freqs
    c = np.cos(angles)
    s = np.sin(angles)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x_even * c - x_odd * s
    out[..., 1::2] = x_even * s + x_odd * c
    return out


def verify_rope():
    rng = np.random.default_rng(61)
    d = 64
    q = rng.normal(size=d)
    k = rng.normal(size=d)
    max_shift_err = 0.0
    for m in [0, 7, 131, 4095]:
        for delta in [0, 1, 13, 257, 1024]:
            n = m + delta
            dot_mn = float(np.dot(apply_rope(q, m), apply_rope(k, n)))
            dot_rel = float(np.dot(q, apply_rope(k, delta)))
            max_shift_err = max(max_shift_err, abs(dot_mn - dot_rel))

    results = {"shift": max_shift_err}

    def rope_kernel(delta, base):
        half = d // 2
        freqs = base ** (-2.0 * np.arange(half) / d)
        return float(np.mean(np.cos(delta * freqs)))

    print("[1] Rotary Position Embeddings (RoPE, d = 64):")
    print(f"  Exact relative-position invariance |<R_m q, R_n k> - <q, R_(n-m) k>| = {max_shift_err:.2e}")
    print("  Mean attention kernel K(Delta) = (2/d) sum cos(Delta * theta_k):")
    for delta in [0, 4, 32, 256, 2048, 16384]:
        k10 = rope_kernel(delta, 10000.0)
        k500 = rope_kernel(delta, 500000.0)
        print(f"    Delta = {delta:5d}: base=10k -> {k10:+.4f} | base=500k -> {k500:+.4f}")
    for base in (10000.0, 500000.0):
        first = next(x for x in range(200000) if rope_kernel(x, base) < 0)
        quarter = math.pi / 2 * base ** (62 / d)
        results[f"facts_{int(base)}"] = (first, quarter)
        print(f"  base {int(base):,}: K first negative at Delta = {first:,}; slowest rotation reaches 90 deg at Delta = {quarter:,.0f}")
    return results


# ----------------------------------------------------------------------
# [2] Exact 2-Layer Attention-Only Induction Head Circuit + Ablation
# ----------------------------------------------------------------------
def verify_induction_head():
    rng = np.random.default_rng(2024)
    V = 16
    T = 24
    # Residual stream has two orthogonal blocks: [curr_tok (V), prev_tok (V)] -> dim = 2*V
    E = np.eye(V)  # orthonormal token embeddings

    def run_circuit(seq, ablate_layer1=False):
        n = len(seq)
        # Initial residual stream: X0[t] = [E[seq[t]], 0]
        X0 = np.zeros((n, 2 * V))
        for t in range(n):
            X0[t, :V] = E[seq[t]]

        # Layer 1: Previous-Token Head (sharp causal attention peaking at Delta = -1)
        A1 = np.zeros((n, n))
        for i in range(n):
            logits = np.full(n, -1e9)
            for j in range(i + 1):
                # Relative positional score peaking sharply at j = i - 1 (or j = 0 if i = 0)
                target = max(0, i - 1)
                logits[j] = -12.0 * ((j - target) ** 2)
            logits -= logits.max()
            w = np.exp(logits)
            A1[i] = w / w.sum()

        # Value/Output projection W_OV1 writes attended current-token into the prev_tok subspace [V:2V]
        X1 = X0.copy()
        if not ablate_layer1:
            copied = A1 @ X0[:, :V]
            X1[:, V:] += copied

        # Layer 2: Induction Head (K-composition!)
        # Query reads current token subspace [0:V]; Key reads Layer-1's prev_tok subspace [V:2V]
        Q2 = X1[:, :V]
        K2 = X1[:, V:]
        beta2 = 10.0
        scores2 = beta2 * (Q2 @ K2.T)
        # Causal mask (and ignore t=0 which has no real previous token)
        mask = np.tril(np.ones((n, n)), k=0)
        mask[:, 0] = 0.0
        scores2 = np.where(mask > 0, scores2, -1e9)
        scores2 -= scores2.max(axis=1, keepdims=True)
        A2 = np.exp(scores2)
        A2 /= A2.sum(axis=1, keepdims=True)

        # Value/Output reads current token subspace [0:V] -> unembedding logits at final position n-1
        out_vec = A2[-1] @ X1[:, :V]
        logits_next = 10.0 * (out_vec @ E.T)
        logits_next -= logits_next.max()
        probs = np.exp(logits_next)
        probs /= probs.sum()
        return A1, A2, probs

    n_trials = 100
    acc_full = 0
    acc_abl = 0
    attn_mass_b = []
    prob_b_full = []
    prob_b_abl = []

    for _ in range(n_trials):
        # Construct sequence with unique occurrence of trigger token A at pos idx_a, followed by B
        A_tok, B_tok = rng.choice(V, size=2, replace=False)
        others = [x for x in range(V) if x != A_tok]
        seq = list(rng.choice(others, size=T))
        idx_a = int(rng.integers(2, T - 6))
        seq[idx_a] = int(A_tok)
        seq[idx_a + 1] = int(B_tok)
        seq[-1] = int(A_tok)  # Final query is [A] -> must predict [B]!

        _, A2_f, pf = run_circuit(seq, ablate_layer1=False)
        _, _, pa = run_circuit(seq, ablate_layer1=True)

        if int(np.argmax(pf)) == int(B_tok):
            acc_full += 1
        if int(np.argmax(pa)) == int(B_tok):
            acc_abl += 1
        attn_mass_b.append(float(A2_f[-1, idx_a + 1]))
        prob_b_full.append(float(pf[B_tok]))
        prob_b_abl.append(float(pa[B_tok]))

    print(f"\n[2] Exact 2-Layer Induction Head Circuit ([A][B]...[A] -> [B], {n_trials} unseen sequences):")
    print(f"  Full 2-layer circuit:   accuracy = {acc_full}/{n_trials} ({100*acc_full/n_trials:.1f}%), "
          f"attn on [B] = {100*np.mean(attn_mass_b):.2f}%, P([B]) = {100*np.mean(prob_b_full):.2f}%")
    print(f"  Layer-1 head ABLATED:   accuracy = {acc_abl}/{n_trials} ({100*acc_abl/n_trials:.1f}%), "
          f"P([B]) = {100*np.mean(prob_b_abl):.2f}% (random baseline = {100/V:.2f}%)")
    return {"full": acc_full / n_trials, "ablated": acc_abl / n_trials}


# ----------------------------------------------------------------------
# [3] Real Top-K Sparse Autoencoder (SAE) Disentangling Superposition
# ----------------------------------------------------------------------
def verify_sae_disentanglement(seed=137, verbose=True):
    rng = np.random.default_rng(seed)
    d = 6       # compressed polysemantic residual stream dimension
    M = 16      # true ground-truth sparse semantic features (2.67x overcomplete!)
    H = 24      # SAE dictionary width
    N_data = 4000

    # Generate M nearly-orthogonal unit feature directions in R^d via Thomson repulsion
    W_true = rng.normal(size=(d, M))
    W_true /= np.linalg.norm(W_true, axis=0, keepdims=True)
    for _ in range(250):
        G = W_true.T @ W_true
        np.fill_diagonal(G, 0.0)
        # Repel strongly overlapping pairs
        grad = W_true @ (G ** 3)
        W_true -= 0.15 * grad
        W_true /= np.linalg.norm(W_true, axis=0, keepdims=True)

    # Sparse activations: each sample activates exactly 1 or 2 features with positive amplitude [0.8, 1.8]
    Z = np.zeros((N_data, M))
    for i in range(N_data):
        k_act = 1 if rng.random() < 0.55 else 2
        chosen = rng.choice(M, size=k_act, replace=False)
        Z[i, chosen] = rng.uniform(0.8, 1.8, size=k_act)
    X = Z @ W_true.T  # (N_data, d) polysemantic residual activations

    # Measure raw neuron polysemanticity: how many true features strongly correlate with each raw neuron
    raw_corr = np.abs(W_true)  # (d, M)
    raw_max_cos = float(np.mean(np.max(raw_corr, axis=0)))

    # Train real Top-K Sparse Autoencoder (k = 2) with unit-norm decoder columns + Anthropic Dead-Latent Resampling!
    W_dec = rng.normal(size=(d, H))
    W_dec /= np.linalg.norm(W_dec, axis=0, keepdims=True)
    W_enc = W_dec.T.copy()
    b_enc = np.zeros(H)

    lr = 0.12
    batch = 128
    for ep in range(90):
        perm = rng.permutation(N_data)
        fire_counts = np.zeros(H)
        for st in range(0, N_data, batch):
            xb = X[perm[st : st + batch]]  # (B, d)
            pre = xb @ W_enc.T + b_enc     # (B, H)
            h = np.maximum(0.0, pre)
            thresh = np.partition(h, H - 2, axis=1)[:, H - 2 : H - 1]
            h = np.where((h >= thresh) & (h > 0), h, 0.0)
            fire_counts += np.sum(h > 0, axis=0)
            x_hat = h @ W_dec.T
            err = x_hat - xb
            B = xb.shape[0]
            g_dec = (err.T @ h) / B
            g_h = (err @ W_dec) * (h > 0)
            g_enc = (g_h.T @ xb) / B
            g_b = np.mean(g_h, axis=0)

            # Project out radial component of decoder gradient (keep unit norm cleanly)
            proj = np.sum(g_dec * W_dec, axis=0, keepdims=True)
            W_dec -= lr * (g_dec - proj * W_dec)
            W_dec /= np.linalg.norm(W_dec, axis=0, keepdims=True) + 1e-12
            W_enc -= lr * g_enc
            b_enc -= 0.5 * lr * g_b

        # Anthropic Dead-Latent Resampling every 10 epochs (first 60 epochs): re-seed dead atoms on high-error residuals!
        if ep in (8, 18, 28, 40, 52):
            dead = np.where(fire_counts < 12)[0]
            if len(dead) > 0:
                pre_all = X @ W_enc.T + b_enc
                h_all = np.maximum(0.0, pre_all)
                th_all = np.partition(h_all, H - 2, axis=1)[:, H - 2 : H - 1]
                h_all = np.where((h_all >= th_all) & (h_all > 0), h_all, 0.0)
                resid = X - h_all @ W_dec.T
                rnorm = np.linalg.norm(resid, axis=1)
                top_err_idx = np.argsort(-rnorm)[: max(len(dead) * 3, 20)]
                for di in dead:
                    pick = resid[rng.choice(top_err_idx)]
                    nrm = np.linalg.norm(pick) + 1e-12
                    vec = pick / nrm
                    W_dec[:, di] = vec
                    W_enc[di, :] = vec
                    b_enc[di] = 0.0
        lr *= 0.985

    # Evaluate final reconstruction R^2 & feature recovery (matching each of M=16 true features to best SAE atom)
    pre = X @ W_enc.T + b_enc
    h = np.maximum(0.0, pre)
    thresh = np.partition(h, H - 2, axis=1)[:, H - 2 : H - 1]
    h = np.where(h >= thresh, h, 0.0)
    X_hat = h @ W_dec.T
    r2 = 1.0 - float(np.sum((X - X_hat) ** 2) / np.sum((X - X.mean(axis=0)) ** 2))

    # Cosine similarity matrix between true features W_true (d x M) and learned SAE atoms W_dec (d x H)
    cos_mat = np.abs(W_true.T @ W_dec)  # (M, H)
    best_match = np.max(cos_mat, axis=1)
    recovered = int(np.sum(best_match > 0.95))

    if not verbose:
        return recovered, r2
    print(f"\n[3] Top-K sparse autoencoder on made-up data (M={M} features in d={d} neurons -> H={H} atoms), seed {seed}:")
    print(f"  Raw polysemantic neurons max alignment with true features = {raw_max_cos:.4f}")
    print(f"  Trained SAE reconstruction R^2                            = {r2:.5f}")
    print(f"  True features recovered (cos > 0.95)                      = {recovered}/{M} ({100*recovered/M:.1f}%)")
    print(f"  Mean / Min feature recovery cosine                        = {float(np.mean(best_match)):.5f} / {float(np.min(best_match)):.5f}")
    return recovered, r2


# ======================================================================
# Checks that can fail
# ======================================================================
PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : p === 'createImageData' ? (w, h) => ({ data: new Uint8ClampedArray(4 * w * h) })
  : () => ({ addColorStop() {} }), set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, dataset: {}, textContent: '', innerHTML: '', value: '', width: 600, height: 400,
  classList: { toggle() {}, add() {}, remove() {} }, getContext: () => ctx, getBoundingClientRect: () => ({ left: 0, top: 0, width: 600, height: 400 }),
  addEventListener() {}, appendChild() {}, setPointerCapture() {} });
let seed = 61;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root') } };
const end = src.lastIndexOf('})();');
const names = ['ropeKernel', 'ropeFacts', 'inductionStats', 'untrainedScore'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
console.log(JSON.stringify({ facts: [10000, 500000].map(b => x.ropeFacts(b)), k: [24, 725, 2000].map(d => x.ropeKernel(d, 10000)),
  stats: x.inductionStats(3000), untrained: x.untrainedScore(4000) }));
"""


def run_page(name):
    node = shutil.which("node")
    path = Path(__file__).resolve().parent.parent / "labs" / name
    if not node:
        print("node not found: page code not run")
        return path.read_text(), None
    done = subprocess.run([node, "-e", PAGE_DRIVER, str(path)], capture_output=True, text=True, check=True)
    return path.read_text(), json.loads(done.stdout)


def check(rope, ind, seeds):
    assert rope["shift"] < 1e-9
    assert rope["facts_10000"][0] == 725 and abs(rope["facts_10000"][1] - 11779) < 2
    assert ind["full"] == 1.0 and 0.10 < ind["ablated"] < 0.30             # well above 1/16, so not "random"
    recovered = [r for r, _ in seeds]
    assert min(recovered) < 12 and max(recovered) == 16 and 1 <= recovered.count(16) <= 5, recovered

    page, got = run_page("llm_interp_viz.html")
    for gone in ("collapses to random chance", "Δ ≈ 2,000", "1M Context", "128K+", "Monosemantic!", "frontier LLMs"):
        assert gone not in page, gone
    if got is None:
        return
    assert got["facts"][0]["negative"] == rope["facts_10000"][0] and got["facts"][1]["negative"] == rope["facts_500000"][0]
    freqs = 10000.0 ** (-2.0 * np.arange(32) / 64)
    assert np.allclose(got["k"], [np.mean(np.cos(d * freqs)) for d in (24, 725, 2000)], atol=1e-12)
    st = got["stats"]
    assert abs(st["full"]["top1"] - 1) < 1e-9 and 0.18 < st["ablated"]["top1"] < 0.32 and 0.13 < st["ablated"]["pB"] < 0.18, st
    rng = np.random.default_rng(5)
    w = 2 * np.pi * np.arange(8) / 8 + 0.18
    atoms = rng.uniform(0, 2 * np.pi, size=(4000, 12))
    expect = float(np.mean(np.sum(np.any(np.cos(w[None, :, None] - atoms[:, None, :]) > 0.96, axis=2), axis=1)))
    assert abs(got["untrained"] - expect) < 0.1 and expect > 4, (got["untrained"], expect)
    print({"page_ablated_top1": round(st["ablated"]["top1"], 3), "page_untrained_recovered": round(got["untrained"], 2)})


if __name__ == "__main__":
    print("=" * 78)
    print("LAB #61: RoPE, INDUCTION CIRCUIT & SPARSE AUTOENCODER")
    print("=" * 78)
    rope = verify_rope()
    ind = verify_induction_head()
    seeds = [verify_sae_disentanglement(137)]
    seeds += [verify_sae_disentanglement(k, verbose=False) for k in range(1, 9)]
    print(f"  Features recovered over nine seeds (137, 1..8): {[r for r, _ in seeds]}")
    check(rope, ind, seeds)
    print("Lab #61 checks passed")

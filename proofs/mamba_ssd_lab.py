#!/usr/bin/env python3
"""
Lab #63 — HiPPO memory, state-space duality (SSD), best-of-k and a GRPO toy
===========================================================================
1. HiPPO-LegS (Gu et al. 2020): N = 32 Legendre coefficients, updated step by step, reconstruct a
   smooth 400-step test signal (R^2 > 0.99). With N = 4 the same method fails.
2. State-space duality (Dao & Gu 2024): a recurrence with one scalar gate per token equals attention
   without softmax under a 1-semiseparable mask. An algebraic identity, checked in floating point.
   The selective-copy demo is TOLD which token to keep; nothing is learned.
3. Separate subject. Best of k with a perfect checker on a chosen Beta(1,3) difficulty spread
   (exactly k/(k+3)); voting without a checker under two extreme error models; and a five-armed
   bandit with typed success rates trained by group-normalised advantages (no ratio clipping).
The page's own code is also run in node and compared.
"""

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np


# =============================================================================
# 1. HiPPO-LegS: OPTIMAL LEGENDRE MEMORY COMPRESSION
# =============================================================================
def build_hippo_legs(N):
    A = np.zeros((N, N), dtype=float)
    B = np.zeros(N, dtype=float)
    for n in range(N):
        B[n] = math.sqrt(2 * n + 1)
        for k in range(N):
            if n > k:
                A[n, k] = math.sqrt(2 * n + 1) * math.sqrt(2 * k + 1)
            elif n == k:
                A[n, k] = n + 1.0
    return A, B


def eval_legendre_basis(N, s_norm):
    """Evaluate orthonormal shifted Legendre polynomials sqrt(2n+1) * P_n(2*s_norm - 1) on s_norm in [0, 1]."""
    x = 2.0 * s_norm - 1.0  # [-1, 1]
    P = np.zeros((N, len(x)), dtype=float)
    P[0] = 1.0
    if N > 1:
        P[1] = x
    for n in range(1, N - 1):
        P[n + 1] = ((2 * n + 1) * x * P[n] - n * P[n - 1]) / (n + 1)
    scales = np.sqrt(2.0 * np.arange(N) + 1.0)[:, None]
    return scales * P


def verify_hippo_legs():
    print("=" * 76)
    print("[1] HiPPO-LegS: COMPRESSING 400-STEP HISTORY INTO N = 32 LEGENDRE FLOATS")
    print("=" * 76)
    L = 400
    N = 32
    t_grid = np.linspace(0.0, 1.0, L)
    # Rich multi-frequency non-stationary signal with early pulse + chirp
    u = (
        0.9 * np.sin(2 * np.pi * 2.3 * t_grid)
        + 0.55 * np.cos(2 * np.pi * 5.7 * t_grid + 0.4)
        + 0.85 * np.exp(-((t_grid - 0.18) / 0.055) ** 2)
        - 0.65 * np.exp(-((t_grid - 0.72) / 0.065) ** 2)
    )

    A, B = build_hippo_legs(N)
    I = np.eye(N)
    c = np.zeros(N)
    # Bilinear (trapezoidal) discretization of dc/dt = -(1/t) A c + (1/t) B u
    for k in range(1, L + 1):
        dt = 1.0 / k
        lhs = I + 0.5 * dt * A
        rhs = (I - 0.5 * dt * A) @ c + dt * B * u[k - 1]
        c = np.linalg.solve(lhs, rhs)

    # Reconstruct full [0, 1] signal ONLY from the 32 final state floats c!
    # In HiPPO-LegS with measure 1/t on [0, t], u(s) ~ sum_n c_n * sqrt(2n+1) * P_n(2s/t - 1)
    # Note: exact normalization uses (-1)^n? Let's check sign: for standard HiPPO-LegS
    # c_n(t) = (1/t) int_0^t u(s) sqrt(2n+1) P_n(2s/t - 1) ds => P_n(1) = 1 matches +B_n = +sqrt(2n+1)!
    # Wait: let's check orthonormal norm: int_0^1 (sqrt(2n+1) P_n(2s-1))^2 ds = 1, so
    # u_hat(s) = sum_n c_n * sqrt(2n+1) * P_n(2s - 1).
    Phi = eval_legendre_basis(N, (np.arange(L) + 0.5) / L)  # (N, L)
    u_hat = c @ Phi

    sse = float(np.sum((u - u_hat) ** 2))
    sst = float(np.sum((u - np.mean(u)) ** 2))
    r2 = 1.0 - sse / sst
    early_r2 = 1.0 - float(np.sum((u[:100] - u_hat[:100]) ** 2)) / float(np.sum((u[:100] - np.mean(u[:100])) ** 2))

    # Weight that one fixed decay a = 0.97 leaves on the pulse (index 72). A weight, not a reconstruction.
    early_weight_decay = 0.97 ** (L - 1 - 72)

    # The same method with only four numbers: it must fail
    A4, B4 = build_hippo_legs(4)
    c4 = np.zeros(4)
    for k in range(1, L + 1):
        c4 = np.linalg.solve(np.eye(4) + 0.5 / k * A4, (np.eye(4) - 0.5 / k * A4) @ c4 + B4 * u[k - 1] / k)
    uhat4 = c4 @ eval_legendre_basis(4, (np.arange(L) + 0.5) / L)
    r2_n4 = 1.0 - float(np.sum((u - uhat4) ** 2)) / float(np.sum((u - np.mean(u)) ** 2))

    print(f"  Sequence length L = {L}  -->  Compressed HiPPO state dim N = {N} ({L/N:.1f}x compression!)")
    print(f"  Full-history reconstruction R^2  = {r2:.5f}")
    print(f"  Early-quarter (t in [0, 0.25]) R^2 = {early_r2:.5f}  (weight under decay 0.97 at t=0.18: {early_weight_decay:.2e})")
    assert r2 > 0.99, f"HiPPO-LegS R^2 too low: {r2}"
    assert early_r2 > 0.98, f"Early pulse forgotten: {early_r2}"
    print(f"  Same method with N = 4           R^2  = {r2_n4:.3f}  (too few numbers: it fails)")
    assert r2_n4 < 0.5
    return {"L": L, "N": N, "r2": r2, "early_r2": early_r2, "r2_n4": r2_n4}


# =============================================================================
# 2. MAMBA-2 STATE-SPACE DUALITY (SSD): O(L) RECURRENCE == 1-SEMISEPARABLE ATTN
# =============================================================================
def verify_mamba2_ssd():
    print("\n" + "=" * 76)
    print("[2] MAMBA-2 STATE-SPACE DUALITY (SSD): O(L) SSM == MASKED LINEAR ATTENTION")
    print("=" * 76)
    rng = np.random.default_rng(63)
    L = 64
    N = 16  # state dim
    D = 8   # value/head dim

    # Input-dependent selective parameters (a_t in (0, 1), B_t in R^N, C_t in R^N, x_t in R^D)
    delta = rng.uniform(0.02, 0.65, size=L)
    a = np.exp(-delta)           # (L,) scalar transition per step (Mamba-2 SSD!)
    B = rng.normal(0.0, 0.5, size=(L, N))
    C = rng.normal(0.0, 0.5, size=(L, N))
    X = rng.normal(0.0, 1.0, size=(L, D))

    # (A) Linear-time O(L * N * D) Recurrence: h_t = a_t h_{t-1} + B_t x_t^T, y_t = C_t^T h_t
    h = np.zeros((N, D), dtype=float)
    Y_rec = np.zeros((L, D), dtype=float)
    for t in range(L):
        h = a[t] * h + np.outer(B[t], X[t])
        Y_rec[t] = C[t] @ h

    # (B) Quadratic 1-Semiseparable Masked Attention: Y = (L_mask o (C B^T)) X
    #     L_mask[i, j] = prod_{k=j+1}^i a_k  for i >= j, else 0
    log_a = np.log(a)
    csum = np.cumsum(log_a)
    L_mask = np.zeros((L, L), dtype=float)
    for i in range(L):
        for j in range(i + 1):
            L_mask[i, j] = math.exp(csum[i] - csum[j])
    M_ssd = L_mask * (C @ B.T)
    Y_attn = M_ssd @ X

    max_err = float(np.max(np.abs(Y_rec - Y_attn)))
    print(f"  Dimensions: L = {L}, state N = {N}, head D = {D}")
    print(f"  Exact SSD Duality max |Y_recurrence - Y_semiseparable_attn| = {max_err:.2e}")
    assert max_err < 1e-12, f"SSD duality failed: {max_err}"

    # Selective Copying Demonstration (Mamba selective Delta_t vs fixed-Delta LTI)
    # Sequence of length 120: 1 salient signal token embedded at t = 15, followed by 104 noise tokens!
    T_copy = 120
    salient_pos = 15
    target_val = 2.75
    tokens = rng.normal(0.0, 1.0, size=T_copy)
    tokens[salient_pos] = target_val
    is_salient = np.zeros(T_copy)
    is_salient[salient_pos] = 1.0

    # Gate set BY HAND from the known position of the target: large on it, tiny elsewhere
    h_sel = 0.0
    for t in range(T_copy):
        dt = 3.0 if is_salient[t] > 0.5 else 1e-4
        a_t = math.exp(-dt)
        b_t = 1.0 - a_t  # ZOH exact discretization of dh/dt = -h + u
        h_sel = a_t * h_sel + b_t * tokens[t]
    sel_err = abs(h_sel - target_val)

    # Fixed LTI gate (constant dt = 0.08): cannot remember early token without absorbing 104 noise tokens!
    h_lti = 0.0
    a_lti = math.exp(-0.08)
    b_lti = 1.0 - a_lti
    for t in range(T_copy):
        h_lti = a_lti * h_lti + b_lti * tokens[t]
    lti_err = abs(h_lti - target_val)

    print(f"  Selective Copying across {T_copy - salient_pos} distractor tokens (target = {target_val:.2f}):")
    print(f"    Hand-set Delta_t       : recalled = {h_sel:.4f} (abs error = {sel_err:.4f})")
    print(f"    Fixed LTI Delta = 0.08 : recalled = {h_lti:.4f} (abs error = {lti_err:.4f})")
    assert sel_err < 0.20 and lti_err > 10.0 * sel_err

    # Any single fixed gate a: a value n steps back keeps weight (1-a) a^n, at most max over a
    n = T_copy - 1 - salient_pos
    grid = np.linspace(0.0, 1.0, 200001)
    bound = float(np.max((1 - grid) * grid ** n))
    print(f"    No fixed gate can keep more than {bound:.4f} of a value {n} steps back")
    assert bound < 0.01
    return {"max_err": max_err, "sel_err": sel_err, "lti_err": lti_err}


# =============================================================================
# 3. BEST OF k, VOTING, AND A FIVE-ARMED GRPO TOY
# =============================================================================
GRPO_LENS = np.array([16.0, 48.0, 128.0, 256.0, 512.0])
GRPO_PROBS = np.array([0.12, 0.30, 0.58, 0.84, 0.96])  # chosen by hand
THETA_REF = np.array([1.2, 0.7, -0.3, -1.1, -1.6])
K_VALS = [1, 2, 4, 8, 16, 32, 64]


def vote_accuracy(k, all_agree, grid=20000):
    """Vote over k answers, p ~ Beta(1,3). Either every wrong answer is the same, or all differ."""
    p = (np.arange(grid) + 0.5) / grid
    weight = 3 * (1 - p) ** 2 / grid
    if all_agree:
        win = sum(math.comb(k, r) * p ** r * (1 - p) ** (k - r) * (1.0 if 2 * r > k else 0.5 if 2 * r == k else 0.0)
                  for r in range(k + 1))
    else:  # two or more right answers win; one right answer is a 1-in-k draw
        none = (1 - p) ** k
        one = k * p * (1 - p) ** (k - 1)
        win = 1 - none - one + one / k
    return float(np.sum(win * weight))


def softmax(z):
    e = np.exp(z - np.max(z))
    return e / np.sum(e)


def run_grpo(seed, probs, steps=320, group=16, beta=0.015, lr=0.22):
    rng = np.random.default_rng(seed)
    pi_ref = softmax(THETA_REF)
    theta = THETA_REF.copy()
    for _ in range(steps):
        pi = softmax(theta)
        actions = rng.choice(len(probs), size=group, p=pi)
        rewards = (rng.random(group) < probs[actions]).astype(float)
        std = float(np.std(rewards))
        adv = (rewards - rewards.mean()) / (std + 1e-6) if std > 1e-8 else np.zeros(group)
        grad = (np.eye(len(probs))[actions] - pi).T @ adv / group
        log_ratio = np.log(np.maximum(1e-12, pi) / pi_ref)
        theta = theta + lr * (grad - beta * pi * (log_ratio - np.sum(pi * log_ratio)))
    pi = softmax(theta)
    return float(pi @ probs), float(pi @ GRPO_LENS)


def verify_test_time_and_grpo():
    print("\n" + "=" * 76)
    print("[3] BEST OF k, VOTING, AND A FIVE-ARMED GRPO TOY (separate from [1] and [2])")
    print("=" * 76)
    rng = np.random.default_rng(2025)
    p_small = rng.beta(1.0, 3.0, size=200000)
    strong = 2.6 / 4.0
    pass_k = [k / (k + 3) for k in K_VALS]
    agree = [vote_accuracy(k, True) for k in K_VALS]
    differ = [vote_accuracy(k, False) for k in K_VALS]
    print(f"  Strong solver, one try: {100 * strong:.0f}%   (chosen spread Beta(2.6,1.4), not a measured model)")
    for k, pk, ag, df in zip(K_VALS, pass_k, agree, differ):
        mc = float(np.mean(1 - (1 - p_small) ** k))
        assert abs(mc - pk) < 0.003, (k, mc, pk)
        print(f"    k={k:<2d} checker k/(k+3)={100 * pk:5.1f}%   vote, wrong all agree={100 * ag:5.1f}%   all differ={100 * df:5.1f}%")
    cross = next(k for k in range(1, 100) if k / (k + 3) > strong)
    print(f"  Best of k passes the strong single try from k = {cross}")
    assert cross == 6
    assert abs(vote_accuracy(1, True) - 0.25) < 1e-4 and abs(vote_accuracy(1, False) - 0.25) < 1e-4
    assert agree[-1] < 0.14 and differ[-1] > 0.9  # voting depends on how errors cluster

    runs = [run_grpo(seed, GRPO_PROBS) for seed in range(20)]
    accs = [r[0] for r in runs]
    lens = [r[1] for r in runs]
    flipped = [run_grpo(seed, GRPO_PROBS[::-1].copy()) for seed in range(20)]
    flen = [r[1] for r in flipped]
    init = float(softmax(THETA_REF) @ GRPO_PROBS)
    print(f"  GRPO toy, 20 seeds, 320 steps: accuracy {100 * init:.1f}% -> {100 * min(accs):.0f}..{100 * max(accs):.0f}% "
          f"(mean length {min(lens):.0f}..{max(lens):.0f})")
    print(f"  Success rates swapped (longer = worse): mean length {min(flen):.0f}..{max(flen):.0f}")
    assert min(accs) > init + 0.3
    assert max(accs) <= GRPO_PROBS.max()
    assert min(lens) > 200 and max(flen) < 40  # length follows the typed success rates
    return {"cross_k": cross, "pass_k": pass_k, "agree": agree, "differ": differ,
            "acc_range": (min(accs), max(accs))}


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
let seed = 4242;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root') } };
const end = src.lastIndexOf('})();');
const names = ['makeSignal', 'runHiPPO', 'calcR2', 'drawSSD', 'ssdOut', 'ssdSelective', 'PASS_K', 'VOTE_AGREE', 'VOTE_DIFFER', 'CROSS_K', 'grpoState', 'grpoOneStep', 'GRPO_PROBS', 'grpoMetrics', 'resetGRPO'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const out = {};
const hip = (type, N) => { const u = x.makeSignal(type); const r = x.runHiPPO(u, N); return x.calcR2(u, r.uHat, 0, u.length); };
out.hippo32 = hip('chirp', 32); out.hippo4 = hip('chirp', 4);
el('slSsdNoise').value = '0.002';
x.drawSSD();
const s = x.ssdOut;
out.sel = { err: s.maxErr, recall: s.selRecall, lti: s.ltiRecall, bound: s.bound };
// marked column j=15 against its unmarked neighbours, read on the diagonal after dividing out C.B
out.writeWeight = [1 - s.a[15], 1 - s.a[14]];
x.ssdSelective = false; x.drawSSD();
out.fixed = { err: x.ssdOut.maxErr, recall: x.ssdOut.selRecall, lti: x.ssdOut.ltiRecall };
out.passK = x.PASS_K; out.agree = x.VOTE_AGREE; out.differ = x.VOTE_DIFFER; out.cross = x.CROSS_K;
const train = () => { x.resetGRPO(); for (let i = 0; i < 340; i++) x.grpoOneStep(); const m = x.grpoMetrics(x.grpoState.theta); return [m.acc, m.len]; };
out.grpo = []; for (let i = 0; i < 12; i++) out.grpo.push(train());
x.GRPO_PROBS = [...x.GRPO_PROBS].reverse();
out.flipped = []; for (let i = 0; i < 12; i++) out.flipped.push(train());
console.log(JSON.stringify(out));
"""


def run_page(name):
    node = shutil.which("node")
    path = Path(__file__).resolve().parent.parent / "labs" / name
    if not node:
        print("node not found: page code not run")
        return path.read_text(), None
    done = subprocess.run([node, "-e", PAGE_DRIVER, str(path)], capture_output=True, text=True, check=True)
    return path.read_text(), json.loads(done.stdout)


def verify_page(res):
    print("\n" + "=" * 76)
    print("[4] THE PAGE'S OWN CODE")
    print("=" * 76)
    html, page = run_page("mamba_ssd_viz.html")
    for gone in ["18×", "10× Large", "Aha", "Exact Duality Proof", "MAJ_K", "Write Gate"]:
        assert gone not in html, gone
    assert 'id="labAbout"' in html
    if page is None:
        return
    assert page["hippo32"] > 0.99 and page["hippo4"] < 0.5
    sel, fixed = page["sel"], page["fixed"]
    assert sel["err"] < 1e-12 and fixed["err"] < 1e-12
    assert sel["recall"] > 2.0 and abs(sel["lti"]) < 1.0 and sel["bound"] < 0.005
    assert abs(fixed["recall"] - fixed["lti"]) < 1e-12  # "fixed" mode really uses one fixed gate
    assert page["writeWeight"][0] > 100 * page["writeWeight"][1]  # the marked column is the one written
    for name, key in [("passK", "pass_k"), ("agree", "agree"), ("differ", "differ")]:
        assert max(abs(x - y) for x, y in zip(page[name], res[key])) < 2e-3, name
    assert page["cross"] == res["cross_k"]
    accs = [a for a, _ in page["grpo"]]
    assert min(accs) > 0.75 and max(n for _, n in page["flipped"]) < 45 and min(n for _, n in page["grpo"]) > 180
    print(f"  HiPPO R^2 {page['hippo32']:.4f} (N=32), {page['hippo4']:.2f} (N=4); copy recall {sel['recall']:.2f} hand-set, "
          f"{sel['lti']:.2f} fixed")
    print(f"  GRPO on the page, 12 resets: accuracy {100 * min(accs):.1f}..{100 * max(accs):.1f}%")


def main():
    verify_hippo_legs()
    verify_mamba2_ssd()
    res = verify_test_time_and_grpo()
    verify_page(res)
    print("\n" + "=" * 76)
    print("ALL LAB #63 HiPPO, MAMBA-2 SSD & TEST-TIME GRPO VERIFICATION CHECKS PASSED")
    print("=" * 76)


if __name__ == "__main__":
    main()

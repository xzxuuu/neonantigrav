#!/usr/bin/env python3
"""
NeonAntigrav Discovery #15 — Rényi-2 isotropy penalty, small bilinear models and a degree-4 readout
===================================================================================================
Corrected 2026-11-30 (ERRATA.md E520-E527). "Circumpunct" is a name for these experiments, not a
theorem, and they do not unify the earlier discoveries.

  Module 1 — S_2(E) = -log( ||E_c E_c^T||_F^2 / ||E_c||_F^4 ), the Renyi-2 entropy of the centred
    Gram spectrum (a known quantity). <grad S_2, E_c> = 0 because S_2 is scale invariant (Euler).
    It is a different function from the Shannon entropy S_eff of #04/#07 and needs no
    eigendecomposition (2-6x faster for the penalty alone, about 1.2x for a whole O_32 run).
    Z_31 pinned-norm sphere, 2200 epochs: reaches 95% earlier than S_eff (20-seed audit).
    O_32 at 59,200 parameters: no gain over S_eff.

  Module 2 — small bilinear models. O_32 is learned by a 2,560-parameter model (2.5x the number of
    table entries) with either penalty; without one, a tuned learning rate reaches 95% on 7/10
    seeds. Z_31 with 222-410 parameters does better WITHOUT the penalty. Fewer parameters than
    table entries is not compression: 410 float32 values are 13,120 bits, the Z_31 table 4,761.
    The Z_31 model is commutative by construction; 43% of held-out pairs have (b,a) in training.

  Module 3 — degree-4 readout h_2 = (h_1 U_1) * (h_1 U_2) on the sedenion loop S_32. At 60% of
    pairs the 3 published seeds reached 95% at some checkpoint; over 10 seeds 6/10 do (mean final
    95.4%). A bilinear model with weight decay 4 reaches 92.9% (2/10): a modest gain, not a broken
    wall. The over-factorised arm changes width, rank, weight decay and lambda together.

  Module 4 — a hand-typed table of labels for #04-#07 and #09-#15 (not #01-#03, #08).

Exports to research/circumpunct_occam_data.json.
"""

import json
import math
import os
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
OUT_JSON = RES / "circumpunct_occam_data.json"

sys.path.insert(0, str(RES))
import grand_unification_grokking_discovery as gu  # noqa: E402


# =============================================================================
# 1. RENYI-2 ISOTROPY S_2 (NO EIGENDECOMPOSITION)
# =============================================================================
def torch_S2(E: torch.Tensor) -> torch.Tensor:
    Ec = E - E.mean(dim=0, keepdim=True)
    K = Ec @ Ec.T
    tr = torch.trace(K)
    return -torch.log((K * K).sum() / (tr * tr + 1e-12))


def verify_s2_theory():
    """Exact machine-precision check of radial orthogonality, scale invariance, and speed."""
    torch.manual_seed(0)
    E = torch.randn(32, 200, dtype=torch.float64, requires_grad=True)
    Ec = E - E.mean(dim=0, keepdim=True)
    K = Ec @ Ec.T
    tr = torch.trace(K)
    S2 = -torch.log((K * K).sum() / (tr * tr))
    g_an = torch.autograd.grad(S2, E)[0]

    ortho_err = float((g_an * Ec).sum().abs().item())

    # Scale invariance
    E_s = (3.7 * E).detach()
    Ec_s = E_s - E_s.mean(0, keepdim=True)
    K_s = Ec_s @ Ec_s.T
    S2_s = -torch.log((K_s * K_s).sum() / (torch.trace(K_s) ** 2))
    scale_err = float((S2.detach() - S2_s).abs().item())

    # Analytic closed-form gradient check: grad S_2(E) = (4/Tr(K)) C ( (Tr(K^2)/Tr(K)^2)*I - K/Tr(K^2)*Tr(K) ... )
    # Exact formula: d/dK [-log(Tr(K^2)/Tr(K)^2)] = (2/Tr(K)) I - (2/Tr(K^2)) K
    # => grad_E S_2 = 4 * C @ ((1/Tr(K)) I - (1/Tr(K^2)) K) @ E_c
    tr2 = (K * K).sum()
    n = E.shape[0]
    C = torch.eye(n, dtype=torch.float64) - torch.ones((n, n), dtype=torch.float64) / n
    g_closed = 4.0 * C @ ((1.0 / tr) * Ec - (1.0 / tr2) * (K @ Ec))
    closed_form_err = float((g_an - g_closed).abs().max().item())

    # ETF ceiling check (regular simplex achieves exact log(n-1))
    simplex = torch.eye(n, dtype=torch.float64) - 1.0 / n
    Ks = simplex @ simplex.T
    s2_etf = float((-torch.log((Ks * Ks).sum() / (torch.trace(Ks) ** 2))).item())
    etf_err = abs(s2_etf - math.log(n - 1))

    # CPU wall-clock scaling benchmark (n=32, 60, 256)
    speed_bench = []
    for nv, hv in [(32, 200), (60, 256), (256, 512)]:
        iters = 200
        Et1 = torch.randn(nv, hv, requires_grad=True)
        t0 = time.perf_counter()
        for _ in range(iters):
            torch_S2(Et1).backward()
            Et1.grad = None
        t_s2_ms = (time.perf_counter() - t0) * 1000.0

        Et2 = torch.randn(nv, hv, requires_grad=True)
        t0 = time.perf_counter()
        for _ in range(iters):
            Ec2 = Et2 - Et2.mean(0, keepdim=True)
            K2 = Ec2 @ Ec2.T
            ev = torch.linalg.eigvalsh(K2).clamp(min=1e-12)
            p = ev / ev.sum()
            (-(p * torch.log(p)).sum()).backward()
            Et2.grad = None
        t_eigh_ms = (time.perf_counter() - t0) * 1000.0
        speed_bench.append({
            "n": nv,
            "H": hv,
            "s2_ms": round(t_s2_ms, 2),
            "eigh_ms": round(t_eigh_ms, 2),
            "speedup": round(t_eigh_ms / t_s2_ms, 2),
        })

    return {
        "radial_orthogonality_err": ortho_err,
        "scale_invariance_err": scale_err,
        "closed_form_grad_err": closed_form_err,
        "etf_ceiling_err": etf_err,
        "speed_benchmark": speed_bench,
    }


# =============================================================================
# 2. MODULE 1: HEAD-TO-HEAD 1-LINE S2 vs EIGH SHANNON S_EFF
# =============================================================================
def run_z31_sphere_arm(Z31, mode="base", lam=0.0, R=16.0, H=160, epochs=1800, seed=42, record_traj=False):
    n = Z31.shape[0]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pairs = [(a, b, Z31[a, b]) for a in range(n) for b in range(n)]
    rng.shuffle(pairs)
    cut = int(len(pairs) * 0.45)
    tr, te = pairs[:cut], pairs[cut:]
    A_tr, B_tr, Y_tr = [torch.tensor([x[i] for x in tr]) for i in range(3)]
    A_te, B_te, Y_te = [torch.tensor([x[i] for x in te]) for i in range(3)]

    E = nn.Parameter(torch.randn(n, H) / math.sqrt(H))
    W = nn.Parameter(torch.randn(H, n) / math.sqrt(H))
    params = [E, W]

    def project_sphere():
        with torch.no_grad():
            tot = math.sqrt(sum(float((p * p).sum().item()) for p in params))
            if tot > 0:
                scale = R / tot
                for p in params:
                    p.mul_(scale)

    project_sphere()
    opt = torch.optim.AdamW(params, lr=5.5e-3, betas=(0.9, 0.98), weight_decay=0.0)

    t95, best_te = None, 0.0
    traj = []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        h = (E[A_tr] + E[B_tr]) ** 2
        loss = F.cross_entropy(h @ W, Y_tr)
        if mode == "eigh" and lam != 0.0:
            loss = loss - lam * gu.torch_S_eff(E)
        elif mode == "s2" and lam != 0.0:
            loss = loss - lam * torch_S2(E)
        loss.backward()
        opt.step()
        project_sphere()

        if ep % 40 == 0 or ep == epochs:
            with torch.no_grad():
                acc = float((((E[A_te] + E[B_te]) ** 2) @ W).argmax(1).eq(Y_te).float().mean().item())
                if acc > best_te:
                    best_te = acc
                if t95 is None and acc >= 0.95:
                    t95 = ep
                if record_traj and (ep % 80 == 0 or ep == epochs):
                    traj.append({"ep": ep, "te": round(acc, 4), "s2": round(float(torch_S2(E).item()), 4)})
    dt = time.perf_counter() - t0
    return {
        "seed": seed,
        "t95": t95,
        "te_final": round(acc, 4),
        "best_te": round(best_te, 4),
        "wall_s": round(dt, 2),
        "traj": traj if record_traj else None,
    }


def run_bilinear_s2(mul, H=200, r=200, wd=2.0, lam=0.5, mode="s2", epochs=2600, seed=42, lr=4e-3, train_frac=0.55,
                    tied_in=False, tied_out=False, record_traj=False):
    n = mul.shape[0]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pairs = [(a, b, mul[a, b]) for a in range(n) for b in range(n)]
    rng.shuffle(pairs)
    cut = int(len(pairs) * train_frac)
    tr, te = pairs[:cut], pairs[cut:]
    A_tr, B_tr, Y_tr = [torch.tensor([x[i] for x in tr]) for i in range(3)]
    A_te, B_te, Y_te = [torch.tensor([x[i] for x in te]) for i in range(3)]

    E = nn.Parameter(torch.randn(n, H) / math.sqrt(H))
    params = [E]
    if tied_in:
        E2 = E
    else:
        E2 = nn.Parameter(torch.randn(n, H) / math.sqrt(H))
        params.append(E2)
    W1 = nn.Parameter(torch.randn(H, r) / math.sqrt(H))
    params.append(W1)
    if tied_out:
        W2 = None
    else:
        W2 = nn.Parameter(torch.randn(r, n) / math.sqrt(r))
        params.append(W2)

    n_params = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.98), weight_decay=wd)

    t95, best_te = None, 0.0
    traj = []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        h = E[A_tr] * E2[B_tr]
        logits = (h @ W1) @ (E.T if tied_out else W2)
        loss = F.cross_entropy(logits, Y_tr)
        if lam != 0.0:
            fn = torch_S2 if mode == "s2" else gu.torch_S_eff
            reg = fn(E) if tied_in else (fn(E) + fn(E2))
            loss = loss - lam * reg
        loss.backward()
        opt.step()

        if ep % 50 == 0 or ep == epochs:
            with torch.no_grad():
                ht = E[A_te] * E2[B_te]
                lt = (ht @ W1) @ (E.T if tied_out else W2)
                acc = float(lt.argmax(1).eq(Y_te).float().mean().item())
                if acc > best_te:
                    best_te = acc
                if t95 is None and acc >= 0.95:
                    t95 = ep
                if record_traj and (ep % 100 == 0 or ep == epochs):
                    traj.append({"ep": ep, "te": round(acc, 4), "s2": round(float(torch_S2(E).item()), 4)})
    dt = time.perf_counter() - t0
    with torch.no_grad():
        We = (W1 @ (E.T if tied_out else W2)).numpy()
        sv = np.linalg.svd(We, compute_uv=False)
        p = (sv ** 2) / (np.sum(sv ** 2) + 1e-12)
        er = float(math.exp(-np.sum(p * np.log(p + 1e-15))))
    return {
        "seed": seed,
        "params": n_params,
        "occam_ratio": round(n_params / (n * n), 3),
        "t95": t95,
        "te_final": round(acc, 4),
        "best_te": round(best_te, 4),
        "eff_rank": round(er, 2),
        "wall_s": round(dt, 2),
        "traj": traj if record_traj else None,
    }


def summarize_runs(runs):
    n = len(runs)
    grokked = [r["t95"] for r in runs if r["t95"] is not None]
    tes = [r["te_final"] for r in runs]
    bests = [r["best_te"] for r in runs]
    out = {
        "n_seeds": n,
        "n_grokked": len(grokked),
        "mean_t95": round(float(np.mean(grokked)), 1) if grokked else None,
        "std_t95": round(float(np.std(grokked)), 1) if grokked else 0.0,
        "mean_te": round(float(np.mean(tes)), 4),
        "std_te": round(float(np.std(tes)), 4),
        "mean_best_te": round(float(np.mean(bests)), 4),
        "max_best_te": round(float(np.max(bests)), 4),
        "mean_wall_s": round(float(np.mean([r["wall_s"] for r in runs])), 2),
    }
    if "params" in runs[0]:
        out["params"] = runs[0]["params"]
        out["occam_ratio"] = runs[0]["occam_ratio"]
    if "eff_rank" in runs[0]:
        out["mean_eff_rank"] = round(float(np.mean([r["eff_rank"] for r in runs])), 2)
    return out


# =============================================================================
# 3. MODULE 3: DEGREE-4 READOUT FOR SEDENIONS S_32
# =============================================================================
def run_deg4_circumpunct(mul, wd=2.0, lam=0.5, H=160, r=96, epochs=3800, seed=42, lr=3e-3,
                         train_frac=0.55, factor_q=False, record_traj=False):
    n = mul.shape[0]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pairs = [(a, b, mul[a, b]) for a in range(n) for b in range(n)]
    rng.shuffle(pairs)
    cut = int(len(pairs) * train_frac)
    tr, te = pairs[:cut], pairs[cut:]
    A_tr, B_tr, Y_tr = [torch.tensor([x[i] for x in tr]) for i in range(3)]
    A_te, B_te, Y_te = [torch.tensor([x[i] for x in te]) for i in range(3)]

    E1 = nn.Parameter(torch.randn(n, H) / math.sqrt(H))
    E2 = nn.Parameter(torch.randn(n, H) / math.sqrt(H))
    U1 = nn.Parameter(torch.randn(H, r) / math.sqrt(H))
    U2 = nn.Parameter(torch.randn(H, r) / math.sqrt(H))
    W_lin = nn.Parameter(torch.randn(H, n) / math.sqrt(H))
    params = [E1, E2, U1, U2, W_lin]
    if factor_q:
        Wq1 = nn.Parameter(torch.randn(r, r) / math.sqrt(r))
        Wq2 = nn.Parameter(torch.randn(r, n) / math.sqrt(r))
        params += [Wq1, Wq2]
    else:
        Wq = nn.Parameter(torch.randn(r, n) / math.sqrt(r))
        params += [Wq]

    n_params = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.98), weight_decay=wd)

    t95, best_te = None, 0.0
    traj = []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        h1 = E1[A_tr] * E2[B_tr]
        h2 = (h1 @ U1) * (h1 @ U2)
        logits = h1 @ W_lin + (h2 @ Wq1 @ Wq2 if factor_q else h2 @ Wq)
        loss = F.cross_entropy(logits, Y_tr)
        if lam != 0.0:
            loss = loss - lam * (torch_S2(E1) + torch_S2(E2))
        loss.backward()
        opt.step()

        if ep % 100 == 0 or ep == epochs:
            with torch.no_grad():
                ht1 = E1[A_te] * E2[B_te]
                ht2 = (ht1 @ U1) * (ht1 @ U2)
                lt = ht1 @ W_lin + (ht2 @ Wq1 @ Wq2 if factor_q else ht2 @ Wq)
                acc = float(lt.argmax(1).eq(Y_te).float().mean().item())
                if acc > best_te:
                    best_te = acc
                if t95 is None and acc >= 0.95:
                    t95 = ep
                if record_traj:
                    traj.append({"ep": ep, "te": round(acc, 4), "s2": round(float(torch_S2(E1).item()), 4)})
    dt = time.perf_counter() - t0
    return {
        "seed": seed,
        "params": n_params,
        "occam_ratio": round(n_params / (n * n), 3),
        "t95": t95,
        "te_final": round(acc, 4),
        "best_te": round(best_te, 4),
        "wall_s": round(dt, 2),
        "traj": traj if record_traj else None,
    }


# =============================================================================
# 4. MODULE 4: HAND-TYPED CROSS-DISCOVERY TABLE
# =============================================================================
def build_universal_circumpunct_atlas(disc15_metrics):
    """Hand-typed labels for #04-#07 and #09-#15 (corrected 2026-11-30, ERRATA.md E526).
    The word pairs are naming, not a shared invariant; the text says what each audit left."""
    keys = ["id", "domain", "constellation", "center_dot", "boundary_ring", "decoupling_metric", "occam_law"]
    rows = [
        ["#04", "ML / Geometry", "Geometry", "Weight decay or pinned norm", "Spectral-entropy term", "On pinned-norm Z31 the term makes grokking earlier; it is not necessary for grokking (E429-E435)", "Holds in narrower form"],
        ["#05–#07", "Algebra", "Algebra", "XOR quotient", "Cayley–Dickson sign", "M32 groks early; a two-matrix readout and an entropy term raise O32 accuracy; a tuned baseline also solves O32 (E436-E463)", "No duality or wall shown"],
        ["#09", "Quantum QEC", "Topology", "Syndrome clusters", "Torus homology", "Matching threshold 10.30 ± 0.08% (a reproduction); syndrome winding depends on the linking radius (E471-E479)", "Decoder-free threshold withdrawn"],
        ["#10", "Compression", "Information", "Fixed codebook", "Entropy coding", "On a synthetic outlier source a rotation helps one code and hurts the other; the 4.74 dB figure adds two different measures (E480-E488)", "4.74 dB gap withdrawn"],
        ["#11", "Quantum Chaos", "Quantum", "Eigenvalue statistics", "Stabilizer magic", "Spacing statistics look random after a few T gates; magic needs a number linear in N (E489-E495)", "3-tier law and MBL percentage withdrawn"],
        ["#12", "Networks / Sync", "Dynamics", "Edge curvature", "Winding states", "Moving coupling to between-community edges helps high coherence and hurts weak coupling; triangle coupling gives hysteresis (E496-E503)", "-50.4% K_c and beta_1 trap law withdrawn"],
        ["#13", "Living Systems", "Complexity", "May linear bound", "Spatial lattice and flock", "A higher-order damping term bounds growth; faster swapping lowers coexistence at fixed size and run length (E504-E511)", "Vortex protection and 74x unbinding withdrawn"],
        ["#14", "Black Holes", "Relativity", "Ringdown waveform", "Overtone sensitivity", "Higher overtones move much farther than n=0; the same ripple changes the toy waveform only slightly (E512-E519)", "1.66M x shift and 100.000% invariance withdrawn"],
        ["#15", "This discovery", "Meta", "Small readout", "Rényi-2 penalty", disc15_metrics,
         "Modest gains at some settings (E520-E527)"],
    ]
    return [dict(zip(keys, r)) for r in rows]


# =============================================================================
# 5. MAIN EXECUTION
# =============================================================================
def main():
    t_start = time.perf_counter()
    print("=" * 80)
    print("NEONANTIGRAV DISCOVERY #15 — RENYI-2 PENALTY, SMALL BILINEAR MODELS, DEGREE-4 READOUT (corrected)")
    print("=" * 80)

    Z31 = gu.build_Z(31)
    M32 = gu.build_chein_M32()
    O32 = gu.direct_prod(gu.build_cd_loop(8), gu.build_Z(2))
    S32 = gu.build_cd_loop(16)
    L32 = gu.build_random_latin(32, seed=999)

    # --- MODULE 0: Exact S_2 Theory & Speed Check ---
    print("\n[Module 1A] Checking the Renyi-2 isotropy S_2 and timing the penalty alone...")
    s2_theory = verify_s2_theory()
    print(f"  <grad S_2, E_c> = {s2_theory['radial_orthogonality_err']:.3e} | "
          f"scale_err = {s2_theory['scale_invariance_err']:.3e} | "
          f"closed_form_err = {s2_theory['closed_form_grad_err']:.3e} | "
          f"ETF_err = {s2_theory['etf_ceiling_err']:.3e}")
    for sb in s2_theory["speed_benchmark"]:
        print(f"  CPU 200 grads (n={sb['n']:3d}, H={sb['H']:3d}): S_2={sb['s2_ms']:.1f}ms vs eigh={sb['eigh_ms']:.1f}ms ({sb['speedup']}x)")

    # --- MODULE 1B: Z_31 Norm-Pinned Sphere Head-to-Head (4 seeds) ---
    print("\n[Module 1B] Z_31 Norm-Pinned Hypersphere (R=16, wd=0, 4 seeds): Base vs eigh S_eff vs S_2...")
    seeds4 = [42, 7, 137, 256]
    z31_sphere = {}
    for arm_id, mode, lam in [
        ("sphere_base", "base", 0.0),
        ("sphere_eigh", "eigh", 0.6),
        ("sphere_s2",   "s2",   0.6),
        ("sphere_anti_s2", "s2", -0.3),
    ]:
        # 2200 epochs, as in the saved JSON (the earlier default of 1800 did not match it, E527)
        runs = [run_z31_sphere_arm(Z31, mode=mode, lam=lam, seed=s, epochs=2200, record_traj=(s == 42)) for s in seeds4]
        summ = summarize_runs(runs)
        z31_sphere[arm_id] = {"summary": summ, "rep_traj": runs[0]["traj"], "runs": [{k: v for k, v in r.items() if k != "traj"} for r in runs]}
        print(f"  {arm_id:16s}: grok={summ['n_grokked']}/{summ['n_seeds']} T95={summ['mean_t95']}±{summ['std_t95']} te={summ['mean_te']*100:.2f}% ({summ['mean_wall_s']}s)")

    # --- MODULE 1C: O_32 Duality Head-to-Head (4 seeds): eigh vs 1-line S_2 vs 23x-Smaller Minimal ⊙ ---
    print("\n[Module 1C] Octonion O_32 Duality (55% train, 4 seeds): eigh (59k) vs S_2 (59k) vs 2.56k models...")
    o32_head2head = {}
    for arm_id, kw in [
        ("eigh_full_59k",  dict(H=200, r=200, wd=2.0, lam=0.5, mode="eigh", epochs=2600)),
        ("s2_full_59k",    dict(H=200, r=200, wd=2.0, lam=0.5, mode="s2",   epochs=2600)),
        ("s2_minimal_2k5", dict(H=32,  r=8,   wd=1.0, lam=0.5, mode="s2",   epochs=2600)),
        ("base_minimal_2k5", dict(H=32, r=8,  wd=1.0, lam=0.0, mode="s2",   epochs=2600)),
    ]:
        runs = [run_bilinear_s2(O32, seed=s, record_traj=(s == 42), **kw) for s in seeds4]
        summ = summarize_runs(runs)
        o32_head2head[arm_id] = {"summary": summ, "rep_traj": runs[0]["traj"], "runs": [{k: v for k, v in r.items() if k != "traj"} for r in runs]}
        print(f"  {arm_id:18s}: params={summ['params']:5d} grok={summ['n_grokked']}/{summ['n_seeds']} "
              f"T95={summ['mean_t95']}±{summ['std_t95']} te={summ['mean_te']*100:.2f}%±{summ['std_te']*100:.2f}% "
              f"r_eff={summ['mean_eff_rank']} ({summ['mean_wall_s']}s)")

    # --- MODULE 2: Sub-Table Occam Compression Curve (Params < |G|^2, 3 seeds) ---
    print("\n[Module 2] Small models (3 seeds each; parameter count below |G|^2 is not compression)...")
    seeds3 = [42, 7, 137]
    occam_floor = {}
    floor_specs = [
        ("Z31_H6_222p",   Z31, dict(H=6,  r=6,  wd=0.4, lam=0.3, lr=8e-3, train_frac=0.45, tied_in=True,  tied_out=True,  epochs=2600)),
        ("Z31_H8_312p",   Z31, dict(H=8,  r=8,  wd=0.4, lam=0.3, lr=8e-3, train_frac=0.45, tied_in=True,  tied_out=True,  epochs=2600)),
        ("Z31_H10_410p",  Z31, dict(H=10, r=10, wd=0.5, lam=0.4, lr=6e-3, train_frac=0.45, tied_in=True,  tied_out=True,  epochs=2600)),
        ("Z31_H10_noS2",  Z31, dict(H=10, r=10, wd=0.5, lam=0.0, lr=6e-3, train_frac=0.45, tied_in=True,  tied_out=True,  epochs=2600)),
        ("M32_H10_976p",  M32, dict(H=10, r=8,  wd=0.5, lam=0.4, lr=6e-3, train_frac=0.55, tied_in=False, tied_out=False, epochs=2600)),
        ("M32_H10_noS2",  M32, dict(H=10, r=8,  wd=0.5, lam=0.0, lr=6e-3, train_frac=0.55, tied_in=False, tied_out=False, epochs=2600)),
        ("M32_H12_1296p", M32, dict(H=12, r=12, wd=0.6, lam=0.4, lr=6e-3, train_frac=0.55, tied_in=False, tied_out=False, epochs=2200)),
        ("O32_H16_1408p", O32, dict(H=16, r=8,  wd=0.8, lam=0.5, lr=6e-3, train_frac=0.55, tied_in=False, tied_out=False, epochs=2800)),
        ("O32_H32_r4",    O32, dict(H=32, r=4,  wd=1.0, lam=0.5, lr=4e-3, train_frac=0.55, tied_in=False, tied_out=False, epochs=2600)),
        ("O32_H32_r8",    O32, dict(H=32, r=8,  wd=1.0, lam=0.5, lr=4e-3, train_frac=0.55, tied_in=False, tied_out=False, epochs=2600)),
        ("O32_H32_r16",   O32, dict(H=32, r=16, wd=1.2, lam=0.5, lr=4e-3, train_frac=0.55, tied_in=False, tied_out=False, epochs=2600)),
    ]
    for fid, mul, kw in floor_specs:
        runs = [run_bilinear_s2(mul, seed=s, mode="s2", **kw) for s in seeds3]
        summ = summarize_runs(runs)
        occam_floor[fid] = {"summary": summ, "runs": [{k: v for k, v in r.items() if k != "traj"} for r in runs]}
        print(f"  {fid:16s}: params={summ['params']:4d} ({summ['occam_ratio']:.2f}x tbl) | "
              f"grok={summ['n_grokked']}/3 T95={summ['mean_t95']} best={summ['mean_best_te']*100:.1f}% final={summ['mean_te']*100:.1f}%")

    # --- MODULE 3: Degree-4 readout on S_32 ---
    print("\n[Module 3] Degree-4 readout on S_32 (3 seeds; bilinear arm not tuned and not run at 60%)...")
    sedenion_deg4 = {}
    s32_specs = [
        ("S32_1x_bilin_s2_55",  S32, "bilin", dict(H=200, r=200, wd=2.0, lam=0.5, mode="s2", epochs=2800, train_frac=0.55)),
        ("S32_deg4_noS2_55",    S32, "deg4",  dict(H=160, r=96,  wd=2.2, lam=0.0, epochs=3800, train_frac=0.55, factor_q=False)),
        ("S32_deg4_overfac_55", S32, "deg4",  dict(H=128, r=64,  wd=2.0, lam=0.6, epochs=3800, train_frac=0.55, factor_q=True)),
        ("S32_deg4_s2_55",      S32, "deg4",  dict(H=160, r=96,  wd=2.2, lam=0.5, epochs=3800, train_frac=0.55, factor_q=False)),
        ("S32_deg4_s2_60",      S32, "deg4",  dict(H=160, r=96,  wd=2.0, lam=0.5, epochs=3800, train_frac=0.60, factor_q=False)),
        ("L32_deg4_ctrl_60",    L32, "deg4",  dict(H=160, r=96,  wd=2.0, lam=0.5, epochs=2600, train_frac=0.60, factor_q=False)),
    ]
    for sid, mul, kind, kw in s32_specs:
        if kind == "bilin":
            runs = [run_bilinear_s2(mul, seed=s, record_traj=(s == 42), **kw) for s in seeds3]
        else:
            runs = [run_deg4_circumpunct(mul, seed=s, record_traj=(s == 42), **kw) for s in seeds3]
        summ = summarize_runs(runs)
        sedenion_deg4[sid] = {"summary": summ, "rep_traj": runs[0]["traj"], "runs": [{k: v for k, v in r.items() if k != "traj"} for r in runs]}
        print(f"  {sid:22s}: grok={summ['n_grokked']}/3 T95={summ['mean_t95']} "
              f"final={summ['mean_te']*100:.2f}%±{summ['std_te']*100:.2f}% best={summ['mean_best_te']*100:.2f}% (max {summ['max_best_te']*100:.2f}%)")

    # --- MODULE 4: Universal ⊙ Meta-Compression Table ---
    d15_headline = (
        "O32 learned with 2,560 parameters (2.5x its 1,024 entries); Z31 small models do better "
        "without the penalty; S32 degree-4 at 60%: 6/10 seeds reach 95% (audit), bilinear 2/10"
    )
    universal_atlas = build_universal_circumpunct_atlas(d15_headline)

    payload = {
        "title": "NeonAntigrav Discovery #15 — Rényi-2 penalty, small bilinear models and a degree-4 readout (corrected 2026-11-30)",
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "s2_theory": s2_theory,
        "z31_sphere": z31_sphere,
        "o32_head2head": o32_head2head,
        "occam_floor": occam_floor,
        "sedenion_deg4": sedenion_deg4,
        "universal_circumpunct_atlas": universal_atlas,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nAudit 2026-11-30 (ERRATA.md E520-E527): the 3-4 seed rows above are not rates; see the script header.")
    print(f"Saved Discovery #15 telemetry to {OUT_JSON} in {payload['elapsed_s']:.1f}s!")


if __name__ == "__main__":
    main()

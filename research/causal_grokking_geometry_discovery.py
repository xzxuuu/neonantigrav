#!/usr/bin/env python3
"""
NeonAntigrav Discovery #04 — an entropy-gradient intervention in grokking (Z_31, S_4)

Adds +lam * grad S_eff to training, where S_eff = -sum_i mu_i log mu_i is the spectral
entropy of the centered embedding Gram matrix. The term uses no group table. Because
S_eff(c*M) == S_eff(M), <grad S_eff, M_centered> == 0 (Euler's identity); this is a fact
about the gradient, not about the step Adam then applies.

Eight arms per group, 4 seeds (Z_31) and 3 seeds (S_4): free norm with wd = 0, with and
without the term; AdamW with lam = 0, > 0, < 0; and each parameter matrix rescaled to a
fixed norm R after every step (wd = 0) with lam = 0, > 0, < 0.

Correction 2026-11-30 (ERRATA.md E429-E435, errata/discovery_checks.py):
  - Pinned-norm runs without the term grok, so the term is not necessary. The negative-lam
    failures come with a collapsed spectrum and do not show necessity.
  - The 2.16x / 1.48x speed-ups are 4- and 3-seed figures. Over 20 other seeds the ratio
    of median T95 is about 1.4 on both, and on S_4 only at lam = 0.5. On Z_31 doubling lr
    does more than the term.
  - A regular-simplex Gram matrix (maximal S_eff) does not imply chance generalisation:
    AdamW + term ends there and exceeds 95% test accuracy.
  - No Ricci curvature or Ricci flow is computed; "Ricci" is only a name in the arm labels.

Writes research/causal_grokking_geometry_data.json.
"""

import itertools
import json
import math
import os
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, "research", "causal_grokking_geometry_data.json")


# =============================================================================
# EXACT ANALYTICAL GRADIENT OF SCALE-INVARIANT GRAM SPECTRAL ENTROPY S_eff
# =============================================================================
def grad_S_eff(M):
    """
    Compute scale-invariant Gram spectral entropy S_eff(M) and its exact analytical
    gradient dS_eff/dM for M in R^{n x H}.
    <dS_eff/dM, M_centered> == 0 because S_eff is scale invariant.
    """
    Mc = M - M.mean(axis=0, keepdims=True)
    G = Mc @ Mc.T
    T = float(np.trace(G)) + 1e-12
    Gn = G / T
    evals, evecs = np.linalg.eigh(Gn)
    mask = evals > 1e-10
    mu = evals[mask]
    mu_norm = mu / mu.sum()
    S = float(-np.sum(mu_norm * np.log(mu_norm)))
    coeff = (-np.log(mu_norm) - S) / T
    U = evecs[:, mask]
    dS_dG = (U * coeff) @ U.T
    gMc = 2.0 * (dS_dG @ Mc)
    gM = gMc - gMc.mean(axis=0, keepdims=True)
    return S, gM


def verify_gradient_orthogonality():
    """Verify analytical gradient against central finite differences & check exact radial orthogonality."""
    rng = np.random.default_rng(7)
    M = rng.normal(size=(14, 24))
    S0, g0 = grad_S_eff(M)
    Mc = M - M.mean(axis=0, keepdims=True)
    orth_rel = abs(float(np.sum(g0 * Mc))) / (float(np.linalg.norm(g0)) * float(np.linalg.norm(Mc)) + 1e-15)

    eps = 1e-6
    max_fd_err = 0.0
    for i in range(6):
        for j in range(6):
            Mp = M.copy(); Mp[i, j] += eps
            Mm = M.copy(); Mm[i, j] -= eps
            fd = (grad_S_eff(Mp)[0] - grad_S_eff(Mm)[0]) / (2.0 * eps)
            max_fd_err = max(max_fd_err, abs(fd - g0[i, j]))

    # Also verify exact scale invariance S_eff(c * M) == S_eff(M)
    S_scaled, _ = grad_S_eff(3.71828 * M)
    scale_err = abs(S_scaled - S0)

    assert max_fd_err < 1e-8, f"FD error too large: {max_fd_err}"
    assert orth_rel < 1e-14, f"Radial orthogonality broken: {orth_rel}"
    assert scale_err < 1e-13, f"Scale invariance broken: {scale_err}"
    return {
        "fd_error": float(f"{max_fd_err:.3e}"),
        "radial_orthogonality": float(f"{orth_rel:.3e}"),
        "scale_invariance_err": float(f"{scale_err:.3e}"),
    }


# =============================================================================
# GROUP TABLES & EXACT SYMMETRY OBSERVABLES (Z_31 AND S_4)
# =============================================================================
def build_Z31():
    p = 31
    mul = np.array([[(a + b) % p for b in range(p)] for a in range(p)], dtype=int)
    F_mat = np.fft.fft(np.eye(p)) / math.sqrt(p)

    def measure(E):
        Ec = E - E.mean(axis=0, keepdims=True)
        G = Ec @ Ec.T
        trG = float(np.trace(G)) + 1e-12
        Gn = G / trG
        evals = np.maximum(0.0, np.linalg.eigvalsh(Gn))
        evals_pos = evals[evals > 1e-12]
        evals_pos /= evals_pos.sum()
        S_eff = float(-np.sum(evals_pos * np.log(evals_pos)))

        circ_diag = np.array([float(np.mean([Gn[i, (i + d) % p] for i in range(p)])) for d in range(p)])
        G_circ = np.array([[circ_diag[(j - i) % p] for j in range(p)] for i in range(p)])
        delta_sym = float(np.linalg.norm(Gn - G_circ) / (np.linalg.norm(Gn) + 1e-12))

        Gf = F_mat @ Gn @ F_mat.conj().T
        purity = float(np.sum(np.abs(np.diag(Gf)) ** 2) / (np.sum(np.abs(Gf) ** 2) + 1e-12))
        spec = np.sort(evals)[::-1][:p - 1]
        return S_eff, delta_sym, purity, [round(float(x), 5) for x in spec]

    return "Z_31", p, mul, measure


def build_S4():
    elems = list(itertools.permutations(range(4)))
    idx = {p: i for i, p in enumerate(elems)}
    n = len(elems)
    mul = np.zeros((n, n), dtype=int)
    for i, p in enumerate(elems):
        for j, q in enumerate(elems):
            mul[i, j] = idx[tuple(p[q[k]] for k in range(4))]

    inv = np.zeros(n, dtype=int)
    for i in range(n):
        for j in range(n):
            if mul[i, j] == 0:
                inv[i] = j
                break

    def cycle_type(perm):
        seen = [False] * 4
        lens = []
        for i in range(4):
            if not seen[i]:
                c = 0; cur = i
                while not seen[cur]:
                    seen[cur] = True; cur = perm[cur]; c += 1
                lens.append(c)
        return tuple(sorted(lens))

    char_table = {
        "triv_1D":  (1, {(1,1,1,1): 1, (1,1,2):  1, (2,2):  1, (1,3):  1, (4,):  1}),
        "sign_1D":  (1, {(1,1,1,1): 1, (1,1,2): -1, (2,2):  1, (1,3):  1, (4,): -1}),
        "nat_2D":   (2, {(1,1,1,1): 2, (1,1,2):  0, (2,2):  2, (1,3): -1, (4,):  0}),
        "std_3D":   (3, {(1,1,1,1): 3, (1,1,2):  1, (2,2): -1, (1,3):  0, (4,): -1}),
        "sstd_3D":  (3, {(1,1,1,1): 3, (1,1,2): -1, (2,2): -1, (1,3):  0, (4,):  1}),
    }
    ctypes = [cycle_type(p) for p in elems]
    projs = []
    for _, (d_rho, cdict) in char_table.items():
        P = np.zeros((n, n), dtype=float)
        for x in range(n):
            for y in range(n):
                P[x, y] = (d_rho / float(n)) * cdict[ctypes[mul[x, inv[y]]]]
        projs.append(P)

    def measure(E):
        Ec = E - E.mean(axis=0, keepdims=True)
        G = Ec @ Ec.T
        trG = float(np.trace(G)) + 1e-12
        Gn = G / trG
        normG = float(np.linalg.norm(Gn)) + 1e-12
        evals = np.maximum(0.0, np.linalg.eigvalsh(Gn))
        evals_pos = evals[evals > 1e-12]
        evals_pos /= evals_pos.sum()
        S_eff = float(-np.sum(evals_pos * np.log(evals_pos)))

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
        delta_sym = float(np.linalg.norm(Gn - P_bi) / normG)

        blk_pow = sum(float(np.sum((P @ Gn @ P) ** 2)) for P in projs)
        purity = blk_pow / (normG * normG)
        spec = np.sort(evals)[::-1][:n - 1]
        return S_eff, delta_sym, purity, [round(float(x), 5) for x in spec]

    return "S_4", n, mul, measure


# =============================================================================
# PAIRED CAUSAL INTERVENTION RUNNER
# =============================================================================
def run_arm(mul, measure_fn, seed, train_frac, H, wd, lam_ricci, sphere_R,
            n_epochs=2200, lr=5.5e-3, record_traj=False, check_every=40):
    n = mul.shape[0]
    rng = np.random.default_rng(seed)
    pairs = [(a, b, mul[a, b]) for a in range(n) for b in range(n)]
    rng.shuffle(pairs)
    n_tr = int(len(pairs) * train_frac)
    tr = pairs[:n_tr]; te = pairs[n_tr:]
    A_tr = np.array([x[0] for x in tr]); B_tr = np.array([x[1] for x in tr]); Y_tr = np.array([x[2] for x in tr])
    A_te = np.array([x[0] for x in te]); B_te = np.array([x[1] for x in te]); Y_te = np.array([x[2] for x in te])

    E = rng.normal(0.0, 1.0 / math.sqrt(H), size=(n, H))
    E2 = rng.normal(0.0, 1.0 / math.sqrt(H), size=(n, H))
    W = rng.normal(0.0, 1.0 / math.sqrt(H), size=(H, n))
    if sphere_R is not None:
        for P in (E, E2, W):
            P *= sphere_R / (np.linalg.norm(P) + 1e-12)

    mE = np.zeros_like(E); vE = np.zeros_like(E)
    mE2 = np.zeros_like(E2); vE2 = np.zeros_like(E2)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    b1, b2, eps = 0.9, 0.98, 1e-8

    def acc_of(As, Bs, Ys):
        z = E[As] + E2[Bs]
        logits = (z * z) @ W
        return float(np.mean(np.argmax(logits, axis=1) == Ys))

    traj = []
    t_95 = None
    best_te = 0.0

    def snap(ep):
        tra = acc_of(A_tr, B_tr, Y_tr)
        tea = acc_of(A_te, B_te, Y_te)
        S_eff, d_sym, pur, _ = measure_fn(E)
        traj.append({
            "ep": ep,
            "tr": round(tra, 4),
            "te": round(tea, 4),
            "S_eff": round(S_eff, 4),
            "delta_sym": round(d_sym, 4),
            "purity": round(pur, 4),
            "frob": round(float(np.linalg.norm(E)), 3),
        })

    if record_traj:
        snap(0)

    for ep in range(1, n_epochs + 1):
        z = E[A_tr] + E2[B_tr]
        h = z * z
        logits = h @ W
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        probs = ex / ex.sum(axis=1, keepdims=True)
        dlogits = probs
        dlogits[np.arange(n_tr), Y_tr] -= 1.0
        dlogits /= n_tr

        gW = h.T @ dlogits
        dh = dlogits @ W.T
        dz = 2.0 * z * dh
        gE = np.zeros_like(E); np.add.at(gE, A_tr, dz)
        gE2 = np.zeros_like(E2); np.add.at(gE2, B_tr, dz)

        if lam_ricci != 0.0:
            _, gsE = grad_S_eff(E)
            _, gsE2 = grad_S_eff(E2)
            _, gsWt = grad_S_eff(W.T)
            gE -= lam_ricci * gsE
            gE2 -= lam_ricci * gsE2
            gW -= lam_ricci * gsWt.T

        b1c = 1.0 - b1 ** ep
        b2c = 1.0 - b2 ** ep
        for P, g, m, v in ((E, gE, mE, vE), (E2, gE2, mE2, vE2), (W, gW, mW, vW)):
            m[:] = b1 * m + (1.0 - b1) * g
            v[:] = b2 * v + (1.0 - b2) * (g * g)
            if wd > 0.0:
                P *= (1.0 - lr * wd)
            P -= lr * (m / b1c) / (np.sqrt(v / b2c) + eps)
            if sphere_R is not None:
                P *= sphere_R / (np.linalg.norm(P) + 1e-12)

        if ep % 25 == 0:
            ta = acc_of(A_te, B_te, Y_te)
            if ta > best_te:
                best_te = ta
            if t_95 is None and ta >= 0.95:
                t_95 = ep
        if record_traj and (ep % check_every == 0 or ep == n_epochs):
            snap(ep)

    S_fin, d_fin, pur_fin, spec_fin = measure_fn(E)
    tra_fin = acc_of(A_tr, B_tr, Y_tr)
    tea_fin = acc_of(A_te, B_te, Y_te)
    return {
        "seed": seed,
        "t_95": t_95,
        "tr_final": round(tra_fin, 4),
        "te_final": round(tea_fin, 4),
        "best_te": round(best_te, 4),
        "S_eff_final": round(S_fin, 4),
        "delta_sym_final": round(d_fin, 4),
        "purity_final": round(pur_fin, 4),
        "frob_final": round(float(np.linalg.norm(E)), 3),
        "spectrum": spec_fin if record_traj else None,
        "traj": traj if record_traj else None,
    }


def summarize_arm(runs):
    grokked = [r["t_95"] for r in runs if r["t_95"] is not None]
    return {
        "n_seeds": len(runs),
        "n_grokked": len(grokked),
        "mean_t95": round(float(np.mean(grokked)), 1) if grokked else None,
        "std_t95": round(float(np.std(grokked)), 1) if len(grokked) > 1 else 0.0,
        "mean_tr": round(float(np.mean([r["tr_final"] for r in runs])), 4),
        "mean_te": round(float(np.mean([r["te_final"] for r in runs])), 4),
        "std_te": round(float(np.std([r["te_final"] for r in runs])), 4),
        "mean_S_eff": round(float(np.mean([r["S_eff_final"] for r in runs])), 4),
        "mean_delta_sym": round(float(np.mean([r["delta_sym_final"] for r in runs])), 4),
        "mean_purity": round(float(np.mean([r["purity_final"] for r in runs])), 4),
        "mean_frob": round(float(np.mean([r["frob_final"] for r in runs])), 3),
    }


def run_group_suite(gname, n, mul, measure_fn, seeds, train_frac, H, n_epochs, arms_spec):
    print(f"\n{'=' * 78}")
    print(f"CAUSAL INTERVENTION SUITE: {gname} (|G|={n}, H={H}, train={int(train_frac*100)}%, seeds={seeds})")
    print(f"{'=' * 78}")
    S_max = math.log(n - 1)
    arms_out = {}
    for arm in arms_spec:
        aid = arm["id"]
        runs = []
        rep_traj = None
        rep_spec = None
        for s in seeds:
            rec = (s == seeds[0])
            res = run_arm(
                mul, measure_fn, seed=s, train_frac=train_frac, H=H,
                wd=arm["wd"], lam_ricci=arm["lam"], sphere_R=arm["R"],
                n_epochs=n_epochs, record_traj=rec, check_every=40
            )
            if rec:
                rep_traj = res["traj"]
                rep_spec = res["spectrum"]
            res_slim = {k: v for k, v in res.items() if k not in ("traj", "spectrum")}
            runs.append(res_slim)
        summ = summarize_arm(runs)
        t95_str = f"{summ['mean_t95']:6.1f}±{summ['std_t95']:4.1f}" if summ["mean_t95"] is not None else "    None   "
        print(
            f"  {arm['label']:30s} | grok {summ['n_grokked']}/{summ['n_seeds']} | "
            f"T95={t95_str} | te={summ['mean_te']:.3f}±{summ['std_te']:.3f} | "
            f"S={summ['mean_S_eff']:.3f} | d_sym={summ['mean_delta_sym']:.3f} | ||E||={summ['mean_frob']:5.2f}"
        )
        arms_out[aid] = {
            **arm,
            "summary": summ,
            "runs": runs,
            "rep_seed": seeds[0],
            "rep_traj": rep_traj,
            "rep_spectrum": rep_spec,
        }
    return {
        "group": gname,
        "order": n,
        "S_max": round(S_max, 4),
        "H": H,
        "train_frac": train_frac,
        "n_epochs": n_epochs,
        "seeds": seeds,
        "arms": arms_out,
    }


def main():
    t0 = time.time()
    print("NeonAntigrav Discovery #04 — entropy-gradient intervention in grokking")
    print("=" * 78)

    grad_check = verify_gradient_orthogonality()
    print(
        f"[PASS] Module 1: Analytical Gradient Verified — "
        f"FD_err={grad_check['fd_error']:.2e}, "
        f"<grad S_eff, E_c>={grad_check['radial_orthogonality']:.2e}, "
        f"scale_inv={grad_check['scale_invariance_err']:.2e}"
    )

    z_name, z_n, z_mul, z_meas = build_Z31()
    z_arms = [
        {"id": "control",     "label": "Control (wd=0, λ=0)",          "regime": "Unconstrained", "wd": 0.0, "lam":  0.00, "R": None},
        {"id": "pure_ricci",  "label": "Pure Ricci (wd=0, λ=+0.5)",    "regime": "Unconstrained", "wd": 0.0, "lam": +0.50, "R": None},
        {"id": "adamw_base",  "label": "AdamW Baseline (wd=0.5, λ=0)", "regime": "AdamW",         "wd": 0.5, "lam":  0.00, "R": None},
        {"id": "adamw_pro",   "label": "AdamW + Pro-Ricci (λ=+0.5)",   "regime": "AdamW",         "wd": 0.5, "lam": +0.50, "R": None},
        {"id": "adamw_anti",  "label": "AdamW + Anti-Ricci (λ=-0.2)",  "regime": "AdamW",         "wd": 0.5, "lam": -0.20, "R": None},
        {"id": "sphere_base", "label": "Sphere Baseline (R=16, λ=0)",  "regime": "Pinned Sphere", "wd": 0.0, "lam":  0.00, "R": 16.0},
        {"id": "sphere_pro",  "label": "Sphere + Pro-Ricci (λ=+0.5)",  "regime": "Pinned Sphere", "wd": 0.0, "lam": +0.50, "R": 16.0},
        {"id": "sphere_anti", "label": "Sphere + Anti-Ricci (λ=-0.25)","regime": "Pinned Sphere", "wd": 0.0, "lam": -0.25, "R": 16.0},
    ]
    z31_data = run_group_suite(
        z_name, z_n, z_mul, z_meas,
        seeds=[42, 7, 137, 256], train_frac=0.45, H=160, n_epochs=2200, arms_spec=z_arms
    )

    s_name, s_n, s_mul, s_meas = build_S4()
    s_arms = [
        {"id": "control",     "label": "Control (wd=0, λ=0)",           "regime": "Unconstrained", "wd": 0.0, "lam":  0.00, "R": None},
        {"id": "pure_ricci",  "label": "Pure Ricci (wd=0, λ=+0.5)",     "regime": "Unconstrained", "wd": 0.0, "lam": +0.50, "R": None},
        {"id": "adamw_base",  "label": "AdamW Baseline (wd=1.4, λ=0)",  "regime": "AdamW",         "wd": 1.4, "lam":  0.00, "R": None},
        {"id": "adamw_pro",   "label": "AdamW + Pro-Ricci (λ=+0.8)",    "regime": "AdamW",         "wd": 1.4, "lam": +0.80, "R": None},
        {"id": "adamw_anti",  "label": "AdamW + Anti-Ricci (λ=-0.4)",   "regime": "AdamW",         "wd": 1.4, "lam": -0.40, "R": None},
        {"id": "sphere_base", "label": "Sphere Baseline (R=15, λ=0)",   "regime": "Pinned Sphere", "wd": 0.0, "lam":  0.00, "R": 15.0},
        {"id": "sphere_pro",  "label": "Sphere + Pro-Ricci (λ=+0.5)",   "regime": "Pinned Sphere", "wd": 0.0, "lam": +0.50, "R": 15.0},
        {"id": "sphere_anti", "label": "Sphere + Anti-Ricci (λ=-0.45)", "regime": "Pinned Sphere", "wd": 0.0, "lam": -0.45, "R": 15.0},
    ]
    s4_data = run_group_suite(
        s_name, s_n, s_mul, s_meas,
        seeds=[42, 7, 137], train_frac=0.60, H=180, n_epochs=2200, arms_spec=s_arms
    )

    # Headline causal speedup & contrast summary
    z_sb = z31_data["arms"]["sphere_base"]["summary"]
    z_sp = z31_data["arms"]["sphere_pro"]["summary"]
    z_ab = z31_data["arms"]["adamw_base"]["summary"]
    z_ap = z31_data["arms"]["adamw_pro"]["summary"]
    s_sb = s4_data["arms"]["sphere_base"]["summary"]
    s_sp = s4_data["arms"]["sphere_pro"]["summary"]

    z_sphere_speedup = round(z_sb["mean_t95"] / z_sp["mean_t95"], 2) if (z_sb["mean_t95"] and z_sp["mean_t95"]) else None
    z_adamw_speedup = round(z_ab["mean_t95"] / z_ap["mean_t95"], 2) if (z_ab["mean_t95"] and z_ap["mean_t95"]) else None
    s_sphere_speedup = round(s_sb["mean_t95"] / s_sp["mean_t95"], 2) if (s_sb["mean_t95"] and s_sp["mean_t95"]) else None

    out = {
        "title": "NeonAntigrav Discovery #04 — Causal Geometry of Grokking",
        "grad_verification": grad_check,
        "headlines": {
            "z31_sphere_speedup": z_sphere_speedup,
            "z31_adamw_speedup": z_adamw_speedup,
            "s4_sphere_speedup": s_sphere_speedup,
            "z31_pure_ricci_te": z31_data["arms"]["pure_ricci"]["summary"]["mean_te"],
            "s4_pure_ricci_te": s4_data["arms"]["pure_ricci"]["summary"]["mean_te"],
            "z31_sphere_anti_te": z31_data["arms"]["sphere_anti"]["summary"]["mean_te"],
            "s4_sphere_anti_te": s4_data["arms"]["sphere_anti"]["summary"]["mean_te"],
        },
        "Z_31": z31_data,
        "S_4": s4_data,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n{'=' * 78}")
    print(f"SUMMARY (these few seeds only; see ERRATA.md E429-E435):")
    print(f"  Z_31 mean T95 ratio, pinned norm R=16      : {z_sphere_speedup}x")
    print(f"  Z_31 mean T95 ratio, AdamW wd=0.5          : {z_adamw_speedup}x")
    print(f"  S_4  mean T95 ratio, pinned norm R=15      : {s_sphere_speedup}x")
    print(f"  Test acc, term alone (free norm, wd=0)     : Z_31 te={out['headlines']['z31_pure_ricci_te']:.3f}, S_4 te={out['headlines']['s4_pure_ricci_te']:.3f}")
    print(f"  Test acc, pinned norm, negative lam        : Z_31 te={out['headlines']['z31_sphere_anti_te']:.3f}, S_4 te={out['headlines']['s4_sphere_anti_te']:.3f}")
    print(f"EXPORTED -> {OUT_JSON} ({time.time() - t0:.1f}s)")
    print(f"{'=' * 78}")


if __name__ == "__main__":
    main()

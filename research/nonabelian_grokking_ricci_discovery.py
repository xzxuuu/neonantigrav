#!/usr/bin/env python3
"""
NeonAntigrav Discovery #03 — Embedding Geometry During Grokking on S_4 and D_16
==============================================================================
Quadratic MLPs learn the multiplication table of S_4 (|G| = 24, 60% train, seed 42) and of
D_16 (|G| = 32, 55% train, seed 77), twice from identical initialisation:
  wd = 1.2  memorises, then reaches 98.7% (S_4) and 100% (D_16) test accuracy;
  wd = 0.0  memorises and stays at 1.3% and 8.5% within the epochs run.
At each checkpoint the script measures, on the trace-normalised Gram matrix of the centred
left-input embedding: spectral entropy S_eff (and exp(S_eff)), the distance from the nearest
left-, right- and bi-invariant matrix (delta_L, delta_R, delta_bi), the block share
pw_purity = sum ||P G P||^2 / ||G||^2, and the embedding energy in each isotypic subspace.

What the numbers show (audited 2026-11-30; ERRATA.md E424-E428, errata/discovery_checks.py):
  - With weight decay delta_bi ends far lower (S_4 0.18 against 0.32 without; D_16 0.13
    against 0.40) and pw_purity higher (0.990 against 0.938; 0.999 against 0.977).
    delta_bi is not zero: the Gram matrix moves toward bi-invariance and does not reach it.
  - Energy shares near d_rho^2/(|G|-1) are what ANY isotropic random embedding gives, before
    training. They are not evidence of learned equipartition.
  - pw_purity starts high for random embeddings (about 0.90 on S_4, 0.97 on D_16). For D_16
    the projectors here lump all 1D irreps together and all 2D irreps together; with one
    projector per irrep the final value is 0.987, not 0.999.
  - Spearman rho = +/-1 over the memorise-to-grok window does NOT mark grokking: the wd = 0
    control has it too.
  - "pre_onset_pct" is the share of the change up to the LAST epoch already made at the first
    checkpoint with test accuracy >= 25% (it was 38% on S_4, 29% on D_16). It uses the future
    and is not an early-warning test.
  - One published seed per group; the contrasts above hold on 10 further seeds.
No Ricci flow is run and no convergence law is proved. "VERIFIED" in the script's console
output only means the two accuracy assertions passed.
The JSON keys and the training code are unchanged, so the saved data reproduces.
"""

import itertools
import json
import math
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, "research", "nonabelian_grokking_data.json")


# =============================================================================
# EXACT FINITE GROUP CONSTRUCTORS: S_4 (|G|=24) & D_16 (|G|=32)
# =============================================================================
def build_S4():
    elems = list(itertools.permutations(range(4)))
    idx = {p: i for i, p in enumerate(elems)}
    n = len(elems)
    mul = np.zeros((n, n), dtype=int)
    for i, p in enumerate(elems):
        for j, q in enumerate(elems):
            # composition (p * q)(k) = p[q[k]]
            prod = tuple(p[q[k]] for k in range(4))
            mul[i, j] = idx[prod]

    # Exact Peter-Weyl unitary basis for S_4 via character projectors P_rho = (d_rho/|G|) sum_g chi_rho(g) L_g!
    # Conjugacy classes of S_4 by cycle type:
    def cycle_type(perm):
        seen = [False] * 4
        lens = []
        for i in range(4):
            if not seen[i]:
                c = 0
                cur = i
                while not seen[cur]:
                    seen[cur] = True
                    cur = perm[cur]
                    c += 1
                lens.append(c)
        return tuple(sorted(lens))

    # Character table of S_4:
    # Classes: (1,1,1,1): id, (1,1,2): trans, (2,2): double-trans, (1,3): 3-cycle, (4,): 4-cycle
    char_table = {
        "triv_1D":  (1, {(1,1,1,1): 1, (1,1,2):  1, (2,2):  1, (1,3):  1, (4,):  1}),
        "sign_1D":  (1, {(1,1,1,1): 1, (1,1,2): -1, (2,2):  1, (1,3):  1, (4,): -1}),
        "nat_2D":   (2, {(1,1,1,1): 2, (1,1,2):  0, (2,2):  2, (1,3): -1, (4,):  0}),
        "std_3D":   (3, {(1,1,1,1): 3, (1,1,2):  1, (2,2): -1, (1,3):  0, (4,): -1}),
        "sstd_3D":  (3, {(1,1,1,1): 3, (1,1,2): -1, (2,2): -1, (1,3):  0, (4,):  1}),
    }
    ctypes = [cycle_type(p) for p in elems]
    # Left-regular representation matrices L_g: (L_g)_{x, y} = 1 iff g * y = x
    # Actually character projector on functions f: G -> R is (P_rho f)(x) = (d_rho/|G|) sum_g chi(g^{-1}) f(g^{-1} x)
    # Since S_4 characters are real and chi(g^{-1}) = chi(g), P_rho[x, y] = (d_rho/|G|) chi(x * y^{-1})!
    inv = np.zeros(n, dtype=int)
    for i in range(n):
        for j in range(n):
            if mul[i, j] == 0:
                inv[i] = j
                break
    projs = {}
    for name, (d_rho, cdict) in char_table.items():
        P = np.zeros((n, n), dtype=float)
        for x in range(n):
            for y in range(n):
                g = mul[x, inv[y]]
                P[x, y] = (d_rho / float(n)) * cdict[ctypes[g]]
        # Verify exact orthogonal projection P^2 = P and Tr(P) = d_rho^2!
        assert np.max(np.abs(P @ P - P)) < 1e-12
        assert abs(np.trace(P) - d_rho * d_rho) < 1e-12
        projs[name] = P
    return "S_4", n, mul, projs


def build_D16():
    # D_16: elements (r, s) with r in 0..15, s in {0, 1} representing R^r S^s; |G| = 32
    # Multiplication: (r1, 0)(r2, s2) = ((r1 + r2) mod 16, s2)
    #                 (r1, 1)(r2, s2) = ((r1 - r2) mod 16, 1 - s2)
    m = 16
    n = 2 * m
    elems = [(r, s) for s in (0, 1) for r in range(m)]
    idx = {e: i for i, e in enumerate(elems)}
    mul = np.zeros((n, n), dtype=int)
    for i, (r1, s1) in enumerate(elems):
        for j, (r2, s2) in enumerate(elems):
            if s1 == 0:
                prod = ((r1 + r2) % m, s2)
            else:
                prod = ((r1 - r2) % m, 1 - s2)
            mul[i, j] = idx[prod]

    inv = np.zeros(n, dtype=int)
    for i in range(n):
        for j in range(n):
            if mul[i, j] == 0:
                inv[i] = j
                break

    # Exact Peter-Weyl isotypic projectors for D_16:
    # 1D abelian irreps (4 total, dim=1 -> total dim 4) vs 2D non-abelian irreps (7 total, dim=2 -> total dim 28)!
    def chi_1d_sum(g_idx):
        # Sum of the 4 1D characters of D_16:
        # (1, 1), (1, -1), ((-1)^r, 1), ((-1)^r, -1) => sum = (1 + (-1)^r) * (1 if s==0 else 0) * 2
        r, s = elems[g_idx]
        if s == 1:
            return 0.0
        return 4.0 if (r % 2 == 0) else 0.0

    P_1d = np.zeros((n, n), dtype=float)
    P_2d_all = np.zeros((n, n), dtype=float)
    for x in range(n):
        for y in range(n):
            g = mul[x, inv[y]]
            r, s = elems[g]
            P_1d[x, y] = (1.0 / n) * chi_1d_sum(g)
            # Sum of 2 * chi_{k}(g) for k = 1..7 (all 2D irreps):
            # chi_k(r, 0) = 2 cos(2*pi*k*r/16), chi_k(r, 1) = 0
            if s == 0:
                val = sum(2.0 * (2.0 * math.cos(2.0 * math.pi * k * r / m)) for k in range(1, m // 2))
                P_2d_all[x, y] = (1.0 / n) * val
    assert np.max(np.abs(P_1d @ P_1d - P_1d)) < 1e-12 and abs(np.trace(P_1d) - 4.0) < 1e-12
    assert np.max(np.abs(P_2d_all @ P_2d_all - P_2d_all)) < 1e-12 and abs(np.trace(P_2d_all) - 28.0) < 1e-12
    projs = {"abelian_1D": P_1d, "nonabelian_2D": P_2d_all}
    return "D_16", n, mul, projs


def group_metric_observables(E_mat, mul, projs):
    """
    Measure exact scale-invariant non-abelian group geometry on E_mat (|G| x H):
      - S_eff, d_eff of trace-normalized centered Gram metric Gn
      - Left-invariant defect  delta_L  = ||Gn - P_L(Gn)||_F / ||Gn||_F
      - Right-invariant defect delta_R  = ||Gn - P_R(Gn)||_F / ||Gn||_F
      - Bi-invariant defect    delta_bi = ||Gn - P_bi(Gn)||_F / ||Gn||_F
      - Peter-Weyl non-abelian irrep power fraction (sum of dim >= 2 isotypic projections!)
    """
    n = mul.shape[0]
    Ec = E_mat - E_mat.mean(axis=0, keepdims=True)
    G = Ec @ Ec.T
    trG = float(np.trace(G)) + 1e-12
    Gn = G / trG
    normG = float(np.linalg.norm(Gn)) + 1e-12

    # 1. Scale-invariant Gram Spectral Entropy
    evals = np.maximum(0.0, np.linalg.eigvalsh(Gn))
    evals = evals[evals > 1e-12]
    evals /= evals.sum()
    S_eff = float(-np.sum(evals * np.log(evals)))
    d_eff = math.exp(S_eff)

    # 2. Exact Left-, Right-, and Bi-Invariant projections on the non-abelian group G!
    # P_L(Gn)[x, y] = (1/n) sum_g Gn[g*x, g*y]
    P_L = np.zeros_like(Gn)
    P_R = np.zeros_like(Gn)
    for g in range(n):
        lg = mul[g, :]  # x -> g*x
        rg = mul[:, g]  # x -> x*g
        P_L += Gn[np.ix_(lg, lg)]
        P_R += Gn[np.ix_(rg, rg)]
    P_L /= n
    P_R /= n

    # Bi-invariant projection = P_R(P_L(Gn))!
    P_bi = np.zeros_like(Gn)
    for g in range(n):
        rg = mul[:, g]
        P_bi += P_L[np.ix_(rg, rg)]
    P_bi /= n

    delta_L = float(np.linalg.norm(Gn - P_L) / normG)
    delta_R = float(np.linalg.norm(Gn - P_R) / normG)
    delta_bi = float(np.linalg.norm(Gn - P_bi) / normG)

    # 3. Exact Peter-Weyl Irrep Energy Decomposition: ||P_rho E_c||_F^2 / ||E_c||_F^2
    tot_e2 = float(np.sum(Ec * Ec)) + 1e-12
    irrep_fracs = {}
    nonab_frac = 0.0
    for name, P_rho in projs.items():
        pe = P_rho @ Ec
        fr = float(np.sum(pe * pe) / tot_e2)
        irrep_fracs[name] = round(fr, 4)
        if "2D" in name or "3D" in name:
            nonab_frac += fr

    # 4. Peter-Weyl Block-Diagonal Purity of Gn: sum_rho ||P_rho Gn P_rho||_F^2 / ||Gn||_F^2
    blk_pow = sum(float(np.sum((P_rho @ Gn @ P_rho) ** 2)) for P_rho in projs.values())
    pw_purity = blk_pow / (normG * normG)

    return {
        "S_eff": round(S_eff, 4),
        "d_eff": round(d_eff, 3),
        "delta_L": round(delta_L, 4),
        "delta_R": round(delta_R, 4),
        "delta_bi": round(delta_bi, 4),
        "pw_purity": round(pw_purity, 4),
        "nonab_frac": round(nonab_frac, 4),
        "irreps": irrep_fracs,
    }


def train_group_mlp(n, H, mul, tr_data, te_data, E0, E20, W0, wd, n_epochs=2600, check_every=40):
    A_tr, B_tr, Y_tr = tr_data
    A_te, B_te, Y_te = te_data
    n_tr = len(Y_tr)
    E, E2, W = E0.copy(), E20.copy(), W0.copy()
    mE, vE = np.zeros_like(E), np.zeros_like(E)
    mE2, vE2 = np.zeros_like(E2), np.zeros_like(E2)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    lr = 5.5e-3
    b1, b2, eps = 0.9, 0.98, 1e-8

    def eval_split(As, Bs, Ys):
        z = E[As] + E2[Bs]
        h = z * z
        logits = h @ W
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        probs = ex / ex.sum(axis=1, keepdims=True)
        acc = float(np.mean(np.argmax(logits, axis=1) == Ys))
        return acc

    snaps = []
    for ep in range(0, n_epochs + 1):
        if ep % check_every == 0 or ep == n_epochs:
            snaps.append({
                "ep": ep,
                "tr_acc": eval_split(A_tr, B_tr, Y_tr),
                "te_acc": eval_split(A_te, B_te, Y_te),
                "E": E.copy(),
                "E2": E2.copy(),
            })
        if ep == n_epochs:
            break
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
        gE = np.zeros_like(E)
        gE2 = np.zeros_like(E2)
        np.add.at(gE, A_tr, dz)
        np.add.at(gE2, B_tr, dz)

        t = ep + 1
        bc1, bc2 = 1.0 - b1 ** t, 1.0 - b2 ** t
        for P, gP, mP, vP in ((E, gE, mE, vE), (E2, gE2, mE2, vE2), (W, gW, mW, vW)):
            mP *= b1; mP += (1.0 - b1) * gP
            vP *= b2; vP += (1.0 - b2) * (gP * gP)
            P *= (1.0 - lr * wd)
            P -= lr * (mP / bc1) / (np.sqrt(vP / bc2) + eps)

    return snaps


def spearman_corr(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def run_group_experiment(group_tuple, train_frac, wd_grok, seed, n_epochs=2800):
    gname, n, mul, projs = group_tuple
    rng = np.random.default_rng(seed)
    H = 128

    aa, bb = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    A_all, B_all = aa.ravel(), bb.ravel()
    Y_all = mul[A_all, B_all]
    perm = rng.permutation(n * n)
    n_tr = int(round(train_frac * n * n))
    tr_data = (A_all[perm[:n_tr]], B_all[perm[:n_tr]], Y_all[perm[:n_tr]])
    te_data = (A_all[perm[n_tr:]], B_all[perm[n_tr:]], Y_all[perm[n_tr:]])

    E0 = rng.normal(0.0, 1.4 / math.sqrt(H), size=(n, H)) * 2.2
    E20 = rng.normal(0.0, 1.4 / math.sqrt(H), size=(n, H)) * 2.2
    W0 = rng.normal(0.0, 1.4 / math.sqrt(H), size=(H, n)) * 2.2

    print("=" * 80)
    print(f"NON-ABELIAN GROUP {gname} (|G|={n}, H={H}, {n_tr} train / {n*n-n_tr} test, wd={wd_grok} vs 0.0)")
    print("=" * 80)
    snaps_g = train_group_mlp(n, H, mul, tr_data, te_data, E0, E20, W0, wd=wd_grok, n_epochs=n_epochs, check_every=40)
    snaps_m = train_group_mlp(n, H, mul, tr_data, te_data, E0, E20, W0, wd=0.0, n_epochs=n_epochs, check_every=40)

    # Evaluate BOTH E_L (left input) and E_R (right input) geometry!
    traj_g, traj_m = [], []
    for sg, sm in zip(snaps_g, snaps_m):
        og = group_metric_observables(sg["E"], mul, projs)
        og_r = group_metric_observables(sg["E2"], mul, projs)
        om = group_metric_observables(sm["E"], mul, projs)
        traj_g.append({
            "ep": sg["ep"], "tr_acc": round(sg["tr_acc"], 4), "te_acc": round(sg["te_acc"], 4),
            **og,
            "E2_delta_L": og_r["delta_L"], "E2_delta_R": og_r["delta_R"],
        })
        traj_m.append({
            "ep": sm["ep"], "tr_acc": round(sm["tr_acc"], 4), "te_acc": round(sm["te_acc"], 4),
            **om,
        })

    ep_mem = next((x["ep"] for x in traj_g if x["tr_acc"] >= 0.99), 40)
    ep_ons = next((x["ep"] for x in traj_g if x["te_acc"] >= 0.25), traj_g[-1]["ep"])
    ep_don = next((x["ep"] for x in traj_g if x["te_acc"] >= 0.95), traj_g[-1]["ep"])
    print(f"  Grokking Run : Memorized @ ep={ep_mem} | Onset @ ep={ep_ons} | 95%+ Grokked @ ep={ep_don} | Final test={traj_g[-1]['te_acc']*100:.1f}%")
    print(f"  Control (wd0): Final train={traj_m[-1]['tr_acc']*100:.1f}%, Final test={traj_m[-1]['te_acc']*100:.1f}%")

    pl = [x for x in traj_g if ep_mem <= x["ep"] <= ep_don]
    eps_pl = np.array([x["ep"] for x in pl], dtype=float)
    ms = next(x for x in traj_g if x["ep"] == ep_mem)
    os_s = next(x for x in traj_g if x["ep"] == ep_ons)
    fn = traj_g[-1]
    fm = traj_m[-1]

    audit = {}
    for key, lbl in [
        ("S_eff", "Spectral Entropy S_eff"),
        ("delta_L", "E_L Left-Inv Defect"),
        ("delta_R", "E_L Right-Inv Defect"),
        ("delta_bi", "E_L Bi-Inv Defect"),
        ("pw_purity", "Peter-Weyl Block Purity"),
        ("nonab_frac", "Non-Abelian Irrep Frac"),
        ("E2_delta_L", "E_R Left-Inv Defect"),
        ("E2_delta_R", "E_R Right-Inv Defect"),
    ]:
        vals = np.array([x[key] for x in pl], dtype=float)
        rho = spearman_corr(eps_pl, vals) if len(vals) > 2 else 0.0
        sgn = 1.0 if rho >= 0 else -1.0
        mono = float(np.mean(np.diff(vals) * sgn >= -1e-6) * 100.0) if len(vals) > 1 else 0.0
        tot_c = fn[key] - ms[key]
        pre_c = os_s[key] - ms[key]
        pre_p = (pre_c / tot_c * 100.0) if abs(tot_c) > 1e-9 else 0.0
        ctrl_v = fm.get(key, fm["delta_L"])
        audit[key] = {
            "label": lbl, "at_mem": ms[key], "at_onset": os_s[key],
            "final_grok": fn[key], "final_mem": ctrl_v,
            "spearman": round(rho, 4), "mono_pct": round(mono, 1), "pre_onset_pct": round(pre_p, 1),
        }
        print(f"    {lbl:24s} | mem={ms[key]:6.3f} -> onset={os_s[key]:6.3f} -> final={fn[key]:6.3f} | ctrl={ctrl_v:6.3f} | rho={rho:+.4f} ({mono:5.1f}% mono, pre={pre_p:+5.1f}%)")
    print(f"  Final Peter-Weyl Irrep Energy ({gname}): {fn['irreps']}")

    # Export cosine Gram matrix heatmaps at ep_mem, final_grok, and final_ctrl
    def gram_cos(E_m):
        Ec = E_m - E_m.mean(axis=0, keepdims=True)
        En = Ec / (np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-12)
        return [[round(float(v), 3) for v in row] for row in (En @ En.T)]

    grams = {
        "mem": gram_cos(next(s["E"] for s in snaps_g if s["ep"] == ep_mem)),
        "final": gram_cos(snaps_g[-1]["E"]),
        "ctrl": gram_cos(snaps_m[-1]["E"]),
    }

    assert fn["te_acc"] >= 0.95, f"{gname} failed to grok: {fn['te_acc']}"
    assert fm["te_acc"] < 0.30, f"{gname} control unexpectedly grokked: {fm['te_acc']}"
    return {
        "name": gname, "n": n, "ep_mem": ep_mem, "ep_ons": ep_ons, "ep_don": ep_don,
        "audit": audit, "grams": grams, "grok": traj_g, "mem": traj_m,
    }


def main():
    res_s4 = run_group_experiment(build_S4(), train_frac=0.60, wd_grok=1.2, seed=42, n_epochs=2600)
    res_d16 = run_group_experiment(build_D16(), train_frac=0.55, wd_grok=1.2, seed=77, n_epochs=2800)
    payload = {"S_4": res_s4, "D_16": res_d16}
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("\n" + "=" * 80)
    print(f"BOTH NON-ABELIAN GROUPS (S_4 & D_16) VERIFIED! Exported -> {OUT_JSON}")
    print("=" * 80)


if __name__ == "__main__":
    main()

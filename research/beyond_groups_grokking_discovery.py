#!/usr/bin/env python3
"""
NeonAntigrav Discovery #05 — Grokking Beyond Groups:
Moufang Loops and Octonion Tables
=========================================================================================
Corrections 2026-11-29 / 2026-11-30 (ERRATA.md E4, E436-E442): the stall on O32/S32 is not a
capacity limit or a fixed "50% barrier" (it moves with training fraction and weight decay; O32
groks at 80% train), the F_2 degree is not shown to cause it, rho = +/-1 also occurs with wd = 0,
and untrained embeddings already score about 97.8% on the D_8 block purity computed below.
All 7 algebraic tables share the EXACT SAME ORDER N = 32 (1,024 pairs each!):
  1. Z_32          : Abelian Group (associative, commutative, 1D Fourier irreps)
  2. D_16          : Non-Abelian Group (associative, 1D+2D Peter-Weyl irreps)
  3. Q_8 x Z_4     : Quaternion Group extension (associative, F_2 sign degree = 2, 0 3-cocycles)
  4. M_32=M(D_8,2) : Chein Non-Associative Moufang Loop (16,128 assoc violations)
  5. O_16 x Z_2    : Octonion Moufang Loop (10,752 assoc violations; Albuquerque-Majid F_2 degree = 3!)
  6. S_32          : Sedenion Non-Alternative Loop (14,784 assoc violations; F_2 degree = 4!)
  7. L_32          : Random Quasigroup / Latin Square (31,768 assoc violations; zero algebraic structure)

Modules:
  1. Exact F_2 Algebraic Normal Form (Mobius Transform) of Cayley-Dickson sign cocycles (C, H, O, S)
     proving exact Boolean degree progression 2 -> 2 -> 3 -> 4 & 3-cocycle coboundary counts.
  2. Multi-seed (3 seeds) 7-Rung Order-32 Algebraic Ladder at 55% train / 45% unseen test.
  3. Data-Fraction Phase Sweep (35% -> 90% train) (one seed).
  4. Mechanistic Anatomy of Non-Associative Moufang Grokking (M_32): D_8 coset block purity,
     loop-translation metric invariance, Spearman monotonicity, & 32x32 Gram heatmaps.

Exports telemetry to research/beyond_groups_grokking_data.json.
"""

import json
import math
import os
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, "research", "beyond_groups_grokking_data.json")


# =============================================================================
# 1. EXACT ALGEBRAIC CONSTRUCTORS (ALL ORDER N = 32)
# =============================================================================
def cd_mul_signed(dim, i, j):
    """Exact recursive Cayley-Dickson basis product e_i * e_j = (sign, k)."""
    if dim == 1:
        return (1, 0)
    half = dim // 2
    def cs(r): return 1 if r == 0 else -1
    if i < half and j < half:
        return cd_mul_signed(half, i, j)
    elif i < half and j >= half:
        s, k = cd_mul_signed(half, j - half, i)
        return (s, k + half)
    elif i >= half and j < half:
        s, k = cd_mul_signed(half, i - half, j)
        return (s * cs(j), k + half)
    else:
        s, k = cd_mul_signed(half, j - half, i - half)
        return (-s * cs(j - half), k)


def build_cd_loop(dim):
    n = 2 * dim
    mul = np.zeros((n, n), dtype=int)
    for a in range(n):
        sa, ia = (1, a) if a < dim else (-1, a - dim)
        for b in range(n):
            sb, ib = (1, b) if b < dim else (-1, b - dim)
            s, k = cd_mul_signed(dim, ia, ib)
            mul[a, b] = k if (sa * sb * s == 1) else (k + dim)
    return mul


def direct_prod(M1, M2):
    n1, n2 = M1.shape[0], M2.shape[0]
    out = np.zeros((n1 * n2, n1 * n2), dtype=int)
    for a1 in range(n1):
        for a2 in range(n2):
            for b1 in range(n1):
                for b2 in range(n2):
                    out[a1 * n2 + a2, b1 * n2 + b2] = M1[a1, b1] * n2 + M2[a2, b2]
    return out


def build_Z(n):
    return np.array([[(a + b) % n for b in range(n)] for a in range(n)], dtype=int)


def build_D(m):
    n = 2 * m
    elems = [(r, s) for s in (0, 1) for r in range(m)]
    idx = {e: i for i, e in enumerate(elems)}
    mul = np.zeros((n, n), dtype=int)
    for i, (r1, s1) in enumerate(elems):
        for j, (r2, s2) in enumerate(elems):
            mul[i, j] = idx[((r1 + r2) % m, s2) if s1 == 0 else ((r1 - r2) % m, 1 - s2)]
    return mul


def build_chein_M32():
    """Chein's indecomposable non-associative Moufang loop M(D_8, 2) of order 32."""
    G = build_D(8)
    m = 16
    inv = np.array([int(np.where(G[i] == 0)[0][0]) for i in range(m)])
    mul = np.zeros((32, 32), dtype=int)
    for g in range(m):
        for h in range(m):
            mul[g, h] = G[g, h]
            mul[g, h + m] = G[h, g] + m
            mul[g + m, h] = G[g, inv[h]] + m
            mul[g + m, h + m] = G[inv[h], g]
    return mul


def build_random_latin(n, seed=1234):
    """Exact random Latin square (quasigroup) with zero algebraic symmetry."""
    rng = np.random.default_rng(seed)
    while True:
        M = np.full((n, n), -1, dtype=int)
        ok = True
        for r in range(n):
            avail = [list(set(range(n)) - set(M[:r, c])) for c in range(n)]
            for a in avail:
                rng.shuffle(a)
            match_sym = [-1] * n
            def dfs(c, vis):
                for s in avail[c]:
                    if vis[s]:
                        continue
                    vis[s] = True
                    if match_sym[s] == -1 or dfs(match_sym[s], vis):
                        match_sym[s] = c
                        return True
                return False
            for c in range(n):
                if not dfs(c, [False] * n):
                    ok = False
                    break
            if not ok:
                break
            for s, c in enumerate(match_sym):
                M[r, c] = s
        if ok:
            return M


# =============================================================================
# 2. EXACT F_2 ALGEBRAIC NORMAL FORM & COHOMOLOGY TOWER (C, H, O, S)
# =============================================================================
def audit_cayley_dickson_cohomology():
    rows = []
    for name, sym, dim, m in [
        ("Complex Numbers", "C", 2, 1),
        ("Quaternions",     "H", 4, 2),
        ("Octonions",       "O", 8, 3),
        ("Sedenions",       "S", 16, 4),
    ]:
        S = np.array([[cd_mul_signed(dim, i, j)[0] for j in range(dim)] for i in range(dim)], dtype=float)
        sv = np.linalg.svd(S, compute_uv=False)
        p = (sv ** 2) / np.sum(sv ** 2)
        sv_rank = float(math.exp(-np.sum(p * np.log(p + 1e-15))))

        bits = np.zeros(1 << (2 * m), dtype=int)
        for x in range(dim):
            for y in range(dim):
                bits[(x << m) | y] = 1 if S[x, y] < 0 else 0

        anf = bits.copy()
        for i in range(2 * m):
            step = 1 << i
            for mask in range(1 << (2 * m)):
                if mask & step:
                    anf[mask] ^= anf[mask ^ step]
        deg_counts = {}
        max_deg = 0
        for mask, val in enumerate(anf):
            if val:
                d = bin(mask).count("1")
                deg_counts[str(d)] = deg_counts.get(str(d), 0) + 1
                if d > max_deg:
                    max_deg = d

        cob_nz = sum(
            1 for x in range(dim) for y in range(dim) for z in range(dim)
            if ((bits[(x << m) | y] ^ bits[((x ^ y) << m) | z] ^ bits[(y << m) | z] ^ bits[(x << m) | (y ^ z)]) == 1)
        )
        rows.append({
            "name": name,
            "symbol": sym,
            "dim": dim,
            "loop_order": 2 * dim,
            "f2_degree": max_deg,
            "monomials_by_deg": deg_counts,
            "cocycle_3_nz": cob_nz,
            "cocycle_3_total": dim ** 3,
            "cocycle_3_frac": round(cob_nz / float(dim ** 3), 4),
            "sign_sv_rank": round(sv_rank, 2),
        })
    return rows


def audit_algebra_axioms(mul):
    n = mul.shape[0]
    for r in range(n):
        assert len(set(mul[r, :])) == n and len(set(mul[:, r])) == n
    comm_v = int(np.sum(mul != mul.T))
    # Fast vectorized associativity count!
    lhs = mul[mul, :][range(n)]  # (n, n, n) -> mul[mul[a,b], c]
    # Actually broadcast cleanly:
    lhs = mul[mul[:, :, None], np.arange(n)[None, None, :]]
    rhs = mul[np.arange(n)[:, None, None], mul[None, :, :]]
    assoc_v = int(np.sum(lhs != rhs))
    # Alternative law check: (aa)b = a(ab) and (ab)b = a(bb)
    diag = np.diag(mul)
    alt_l = int(np.sum(mul[diag[:, None], np.arange(n)[None, :]] != mul[np.arange(n)[:, None], mul]))
    alt_r = int(np.sum(mul[mul, np.arange(n)[None, :]] != mul[np.arange(n)[:, None], diag[None, :]]))
    # Moufang identity check (only needed if alt==0): x(y(xz)) == ((xy)x)z
    return {
        "order": n,
        "comm_viol": comm_v,
        "assoc_viol": assoc_v,
        "assoc_frac": round(assoc_v / float(n ** 3), 4),
        "alt_viol": alt_l + alt_r,
    }


# =============================================================================
# 3. SCALE-INVARIANT LOOP GEOMETRY & D_8 COSET PETER-WEYL OBSERVABLES
# =============================================================================
def build_D8_isotypic_projectors():
    """Exact 1D (dim=4) and 2D (dim=12) Peter-Weyl isotypic projectors for D_8 (|D_8|=16)."""
    m = 8
    n = 16
    elems = [(r, s) for s in (0, 1) for r in range(m)]
    G = build_D(8)
    inv = np.array([int(np.where(G[i] == 0)[0][0]) for i in range(n)])
    P1 = np.zeros((n, n), dtype=float)
    P2 = np.zeros((n, n), dtype=float)
    for x in range(n):
        for y in range(n):
            g = G[x, inv[y]]
            r, s = elems[g]
            if s == 0:
                P1[x, y] = (4.0 / n) if (r % 2 == 0) else 0.0
                val = sum(2.0 * (2.0 * math.cos(2.0 * math.pi * k * r / m)) for k in range(1, m // 2))
                P2[x, y] = val / n
    assert np.max(np.abs(P1 @ P1 - P1)) < 1e-12 and abs(np.trace(P1) - 4.0) < 1e-12
    assert np.max(np.abs(P2 @ P2 - P2)) < 1e-12 and abs(np.trace(P2) - 12.0) < 1e-12
    return P1, P2


P1_D8, P2_D8 = build_D8_isotypic_projectors()


def loop_metric_observables(E, mul, is_M32=False):
    """
    Compute scale-invariant loop geometry on centered normalized Gram Gn:
      - S_eff & effective rank d_eff
      - Left/Right/Bi-invariant loop translation defect under L_g, R_g
      - If M_32: exact D_8 Peter-Weyl block purity inside both Chein cosets!
    """
    n = mul.shape[0]
    Ec = E - E.mean(axis=0, keepdims=True)
    G = Ec @ Ec.T
    trG = float(np.trace(G)) + 1e-12
    Gn = G / trG
    normG = float(np.linalg.norm(Gn)) + 1e-12

    evals = np.maximum(0.0, np.linalg.eigvalsh(Gn))
    evp = evals[evals > 1e-12]
    evp /= evp.sum()
    S_eff = float(-np.sum(evp * np.log(evp)))

    P_L = np.zeros_like(Gn)
    P_R = np.zeros_like(Gn)
    for g in range(n):
        lg = mul[g, :]
        rg = mul[:, g]
        P_L += Gn[np.ix_(lg, lg)]
        P_R += Gn[np.ix_(rg, rg)]
    P_L /= n
    P_R /= n
    P_bi = np.zeros_like(Gn)
    for g in range(n):
        rg = mul[:, g]
        P_bi += P_L[np.ix_(rg, rg)]
    P_bi /= n

    delta_L = float(np.linalg.norm(Gn - P_L) / normG)
    delta_R = float(np.linalg.norm(Gn - P_R) / normG)
    delta_bi = float(np.linalg.norm(Gn - P_bi) / normG)

    out = {
        "S_eff": round(S_eff, 4),
        "d_eff": round(math.exp(S_eff), 2),
        "delta_L": round(delta_L, 4),
        "delta_R": round(delta_R, 4),
        "delta_bi": round(delta_bi, 4),
    }

    if is_M32:
        # Check D_8 Peter-Weyl block purity on the two 16-element Chein cosets!
        purities = []
        nonab_fracs = []
        for sl in (slice(0, 16), slice(16, 32)):
            Es = E[sl] - E[sl].mean(axis=0, keepdims=True)
            Gs = Es @ Es.T
            Gs /= (float(np.trace(Gs)) + 1e-12)
            ns = float(np.linalg.norm(Gs)) + 1e-12
            blk = float(np.sum((P1_D8 @ Gs @ P1_D8) ** 2) + np.sum((P2_D8 @ Gs @ P2_D8) ** 2))
            purities.append(blk / (ns * ns))
            e2 = float(np.sum(Es * Es)) + 1e-12
            nonab_fracs.append(float(np.sum((P2_D8 @ Es) ** 2) / e2))
        out["d8_coset_pw_purity"] = round(float(np.mean(purities)), 4)
        out["d8_coset_nonab_frac"] = round(float(np.mean(nonab_fracs)), 4)
    return out, Gn


def spearman_rho(xs, ys):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    rx = np.argsort(np.argsort(xs)).astype(float)
    ry = np.argsort(np.argsort(ys)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 1e-12 else 0.0


# =============================================================================
# 4. QUADRATIC MLP TRAINER WITH QUOTIENT-VS-COCYCLE METRICS
# =============================================================================
def train_algebra(mul, seed=42, train_frac=0.55, H=200, wd=1.2, n_epochs=2200,
                  lr=5.5e-3, quot_fn=None, record_traj=False, check_every=40, is_M32=False):
    n = mul.shape[0]
    rng = np.random.default_rng(seed)
    pairs = [(a, b, mul[a, b]) for a in range(n) for b in range(n)]
    rng.shuffle(pairs)
    n_tr = int(len(pairs) * train_frac)
    tr = pairs[:n_tr]
    te = pairs[n_tr:]
    A_tr = np.array([x[0] for x in tr]); B_tr = np.array([x[1] for x in tr]); Y_tr = np.array([x[2] for x in tr])
    A_te = np.array([x[0] for x in te]); B_te = np.array([x[1] for x in te]); Y_te = np.array([x[2] for x in te])

    E = rng.normal(0.0, 1.0 / math.sqrt(H), size=(n, H))
    E2 = rng.normal(0.0, 1.0 / math.sqrt(H), size=(n, H))
    W = rng.normal(0.0, 1.0 / math.sqrt(H), size=(H, n))
    mE = np.zeros_like(E); vE = np.zeros_like(E)
    mE2 = np.zeros_like(E2); vE2 = np.zeros_like(E2)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    b1, b2, eps = 0.9, 0.98, 1e-8

    def eval_metrics(As, Bs, Ys):
        z = E[As] + E2[Bs]
        preds = np.argmax((z * z) @ W, axis=1)
        acc = float(np.mean(preds == Ys))
        if quot_fn is not None:
            qp = quot_fn(preds)
            qy = quot_fn(Ys)
            q_acc = float(np.mean(qp == qy))
            mask = (qp == qy)
            s_acc = float(np.mean(preds[mask] == Ys[mask])) if np.any(mask) else 0.0
        else:
            q_acc = acc
            s_acc = acc
        return acc, q_acc, s_acc

    traj = []
    t_95 = None
    t_quot95 = None
    best_te = 0.0
    best_q = 0.0

    def snap(ep):
        tra, _, _ = eval_metrics(A_tr, B_tr, Y_tr)
        tea, qa, sa = eval_metrics(A_te, B_te, Y_te)
        obs, _ = loop_metric_observables(E, mul, is_M32=is_M32)
        traj.append({
            "ep": ep,
            "tr": round(tra, 4),
            "te": round(tea, 4),
            "quot": round(qa, 4),
            "sign_given_q": round(sa, 4),
            "frob": round(float(np.linalg.norm(E)), 3),
            **obs,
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
        dl = probs
        dl[np.arange(n_tr), Y_tr] -= 1.0
        dl /= n_tr

        gW = h.T @ dl
        dz = 2.0 * z * (dl @ W.T)
        gE = np.zeros_like(E); np.add.at(gE, A_tr, dz)
        gE2 = np.zeros_like(E2); np.add.at(gE2, B_tr, dz)

        b1c = 1.0 - b1 ** ep
        b2c = 1.0 - b2 ** ep
        for P, g, m, v in ((E, gE, mE, vE), (E2, gE2, mE2, vE2), (W, gW, mW, vW)):
            m[:] = b1 * m + (1.0 - b1) * g
            v[:] = b2 * v + (1.0 - b2) * (g * g)
            P *= (1.0 - lr * wd)
            P -= lr * (m / b1c) / (np.sqrt(v / b2c) + eps)

        if ep % 25 == 0:
            tea, qa, _ = eval_metrics(A_te, B_te, Y_te)
            if tea > best_te:
                best_te = tea
            if qa > best_q:
                best_q = qa
            if t_quot95 is None and qa >= 0.95:
                t_quot95 = ep
            if t_95 is None and tea >= 0.95:
                t_95 = ep
        if record_traj and (ep % check_every == 0 or ep == n_epochs):
            snap(ep)

    tra_f, _, _ = eval_metrics(A_tr, B_tr, Y_tr)
    tea_f, qa_f, sa_f = eval_metrics(A_te, B_te, Y_te)
    obs_f, Gn_f = loop_metric_observables(E, mul, is_M32=is_M32)
    return {
        "seed": seed,
        "t_95": t_95,
        "t_quot95": t_quot95,
        "tr_final": round(tra_f, 4),
        "te_final": round(tea_f, 4),
        "best_te": round(best_te, 4),
        "quot_final": round(qa_f, 4),
        "best_quot": round(best_q, 4),
        "sign_given_q": round(sa_f, 4),
        "frob_final": round(float(np.linalg.norm(E)), 3),
        "obs_final": obs_f,
        "traj": traj if record_traj else None,
        "gram": [[round(float(v), 4) for v in row] for row in Gn_f] if record_traj else None,
    }


def main():
    t0 = time.time()
    print("NeonAntigrav Discovery #05 — Grokking Beyond Groups (Order-32 Algebraic Ladder)")
    print("=" * 80)

    # Module 1: Exact F_2 Cohomology Tower
    cd_cohom = audit_cayley_dickson_cohomology()
    print("\n[MODULE 1] Exact Cayley-Dickson F_2 ANF Degree & 3-Cocycle Tower:")
    for r in cd_cohom:
        print(f"  {r['name']:16s} ({r['symbol']}, dim={r['dim']:2d}) | F2_deg={r['f2_degree']} | 3-cocycle={r['cocycle_3_nz']:4d}/{r['cocycle_3_total']:4d} ({r['cocycle_3_frac']*100:4.1f}%) | sv_rank={r['sign_sv_rank']:.1f}/{r['dim']}")

    # Build all 7 exact Order-32 algebras!
    Z32 = build_Z(32)
    D16 = build_D(16)
    Q8 = build_cd_loop(4)
    O16 = build_cd_loop(8)
    Q32 = direct_prod(Q8, build_Z(4))     # Sign bit is (idx // 4) % 4? Wait: Q8 has indices 0..7 (0..3 +, 4..7 -)
    # Quotient of Q_8 x Z_4 modulo {±1}: (a1 % 4) * 4 + a2  (16 cosets!)
    q_quot_Q32 = lambda y: ((y // 4) % 4) * 4 + (y % 4)
    # Quotient of O_16 x Z_2 modulo {±1}: (a1 % 8) * 2 + a2 (16 cosets!)
    O32 = direct_prod(O16, build_Z(2))
    q_quot_O32 = lambda y: ((y // 2) % 8) * 2 + (y % 2)
    # Quotient of S_32 modulo {±1}: y % 16 (16 cosets!)
    S32 = build_cd_loop(16)
    q_quot_S32 = lambda y: y % 16
    M32 = build_chein_M32()
    L32 = build_random_latin(32, seed=1234)

    algebras = [
        {"id": "Z32", "name": "ℤ₃₂ (Abelian Group)",          "cls": "Abelian Group",       "f2_deg": 1, "mul": Z32, "qfn": None,       "is_M32": False},
        {"id": "D16", "name": "D₁₆ (Non-Abelian Group)",      "cls": "Non-Abelian Group",   "f2_deg": 1, "mul": D16, "qfn": None,       "is_M32": False},
        {"id": "Q32", "name": "Q₈×ℤ₄ (Quaternion Group)",     "cls": "Quaternion Group",    "f2_deg": 2, "mul": Q32, "qfn": q_quot_Q32, "is_M32": False},
        {"id": "M32", "name": "M₃₂ (Chein Moufang Loop)",     "cls": "Non-Assoc Moufang",   "f2_deg": 2, "mul": M32, "qfn": None,       "is_M32": True},
        {"id": "O32", "name": "O₁₆×ℤ₂ (Octonion Loop)",       "cls": "Octonion Moufang",    "f2_deg": 3, "mul": O32, "qfn": q_quot_O32, "is_M32": False},
        {"id": "S32", "name": "S₃₂ (Sedenion Loop)",          "cls": "Non-Alt Sedenion",    "f2_deg": 4, "mul": S32, "qfn": q_quot_S32, "is_M32": False},
        {"id": "L32", "name": "L₃₂ (Random Latin Square)",    "cls": "Random Quasigroup",   "f2_deg": None, "mul": L32, "qfn": None,    "is_M32": False},
    ]

    # Module 2: Multi-Seed 7-Rung Order-32 Algebraic Ladder (55% train, 3 seeds)
    seeds = [42, 7, 137]
    print(f"\n[MODULE 2] 7-Rung Order-32 Algebraic Ladder (N=32, 55% train, H=200, wd=1.2, seeds={seeds}):")
    ladder_out = {}
    for alg in algebras:
        ax = audit_algebra_axioms(alg["mul"])
        runs = []
        rep_traj = None
        rep_gram = None
        for s in seeds:
            rec = (s == seeds[0])
            res = train_algebra(
                alg["mul"], seed=s, train_frac=0.55, H=200, wd=1.2, n_epochs=2200,
                quot_fn=alg["qfn"], record_traj=rec, check_every=40, is_M32=alg["is_M32"]
            )
            if rec:
                rep_traj = res["traj"]
                rep_gram = res["gram"]
            runs.append({k: v for k, v in res.items() if k not in ("traj", "gram")})

        groks = [r["t_95"] for r in runs if r["t_95"] is not None]
        qgroks = [r["t_quot95"] for r in runs if r["t_quot95"] is not None]
        summ = {
            "n_seeds": len(runs),
            "n_grokked": len(groks),
            "mean_t95": round(float(np.mean(groks)), 1) if groks else None,
            "std_t95": round(float(np.std(groks)), 1) if len(groks) > 1 else 0.0,
            "mean_tquot95": round(float(np.mean(qgroks)), 1) if qgroks else None,
            "mean_te": round(float(np.mean([r["te_final"] for r in runs])), 4),
            "std_te": round(float(np.std([r["te_final"] for r in runs])), 4),
            "mean_best_te": round(float(np.mean([r["best_te"] for r in runs])), 4),
            "mean_quot": round(float(np.mean([r["best_quot"] for r in runs])), 4),
            "mean_sign": round(float(np.mean([r["sign_given_q"] for r in runs])), 4),
            "mean_S_eff": round(float(np.mean([r["obs_final"]["S_eff"] for r in runs])), 4),
            "mean_delta_bi": round(float(np.mean([r["obs_final"]["delta_bi"] for r in runs])), 4),
            "mean_frob": round(float(np.mean([r["frob_final"] for r in runs])), 2),
        }
        tstr = f"{summ['mean_t95']:5.1f}±{summ['std_t95']:4.1f}" if summ["mean_t95"] is not None else "   None   "
        print(
            f"  {alg['name']:28s} | assoc={ax['assoc_viol']:5d} | grok {summ['n_grokked']}/3 | "
            f"T95={tstr} | te={summ['mean_te']:.3f} | Q={summ['mean_quot']:.3f} | sign|Q={summ['mean_sign']:.3f} | "
            f"S={summ['mean_S_eff']:.3f} | d_bi={summ['mean_delta_bi']:.3f}"
        )
        ladder_out[alg["id"]] = {
            "id": alg["id"],
            "name": alg["name"],
            "cls": alg["cls"],
            "f2_deg": alg["f2_deg"],
            "axioms": ax,
            "summary": summ,
            "runs": runs,
            "rep_traj": rep_traj,
            "rep_gram": rep_gram if alg["id"] in ("M32", "O32", "S32", "L32", "Q32") else None,
        }

    # Module 3: Data-Fraction Phase Sweep (Quotient vs Cocycle Barrier!)
    fracs = [0.35, 0.50, 0.65, 0.80, 0.90]
    sweep_ids = ["Q32", "M32", "O32", "S32"]
    print(f"\n[MODULE 3] Data-Fraction Phase Sweep {fracs} (quotient vs full accuracy, one seed):")
    sweep_out = {aid: [] for aid in sweep_ids}
    alg_map = {a["id"]: a for a in algebras}
    for aid in sweep_ids:
        alg = alg_map[aid]
        line = []
        for tf in fracs:
            res = train_algebra(
                alg["mul"], seed=42, train_frac=tf, H=200, wd=1.2, n_epochs=2200,
                quot_fn=alg["qfn"], record_traj=False, is_M32=alg["is_M32"]
            )
            sweep_out[aid].append({
                "train_frac": tf,
                "t_95": res["t_95"],
                "t_quot95": res["t_quot95"],
                "best_te": res["best_te"],
                "te_final": res["te_final"],
                "best_quot": res["best_quot"],
                "sign_given_q": res["sign_given_q"],
            })
            line.append(f"{int(tf*100)}%:te={res['best_te']:.2f}/Q={res['best_quot']:.2f}")
        print(f"  {alg['name']:28s} | " + "  ".join(line))

    # Module 4: Mechanistic Anatomy of Non-Associative Moufang Grokking (M_32)
    m32_traj = ladder_out["M32"]["rep_traj"]
    # Post-memorization trajectory (from ep >= 80)
    post = [p for p in m32_traj if p["ep"] >= 80]
    rho_S = spearman_rho([p["ep"] for p in post], [p["S_eff"] for p in post])
    rho_dbi = spearman_rho([p["ep"] for p in post], [p["delta_bi"] for p in post])
    rho_pw = spearman_rho([p["ep"] for p in post], [p["d8_coset_pw_purity"] for p in post])
    m32_anatomy = {
        "assoc_violations": ladder_out["M32"]["axioms"]["assoc_viol"],
        "assoc_violation_pct": round(ladder_out["M32"]["axioms"]["assoc_frac"] * 100, 1),
        "ep0_d8_pw_purity": m32_traj[0]["d8_coset_pw_purity"],
        "final_d8_pw_purity": m32_traj[-1]["d8_coset_pw_purity"],
        "ep0_delta_bi": m32_traj[0]["delta_bi"],
        "final_delta_bi": m32_traj[-1]["delta_bi"],
        "final_d8_nonab_frac": m32_traj[-1]["d8_coset_nonab_frac"],
        "spearman_S_eff": round(rho_S, 4),
        "spearman_delta_bi": round(rho_dbi, 4),
        "spearman_d8_pw": round(rho_pw, 4),
    }
    print(f"\n[MODULE 4] Non-Associative Moufang M_32 Mechanistic Anatomy:")
    print(f"  Associativity Violations   : {m32_anatomy['assoc_violations']}/32768 ({m32_anatomy['assoc_violation_pct']}%)")
    print(f"  D_8 Coset Block Purity      : {m32_anatomy['ep0_d8_pw_purity']:.4f} -> {m32_anatomy['final_d8_pw_purity']:.4f} (Spearman rho={m32_anatomy['spearman_d8_pw']:+.4f})")
    print(f"  Loop Bi-Invariant Defect   : {m32_anatomy['ep0_delta_bi']:.4f} -> {m32_anatomy['final_delta_bi']:.4f} (Spearman rho={m32_anatomy['spearman_delta_bi']:+.4f})")
    print(f"  Scale-Invariant S_eff      : rho={m32_anatomy['spearman_S_eff']:+.4f}, final D_8 2D non-abelian power={m32_anatomy['final_d8_nonab_frac']*100:.1f}%")

    out = {
        "title": "NeonAntigrav Discovery #05 — Grokking Beyond Groups",
        "order": 32,
        "S_max": round(math.log(31), 4),
        "seeds": seeds,
        "cayley_dickson_cohomology": cd_cohom,
        "ladder_order": [a["id"] for a in algebras],
        "ladder": ladder_out,
        "phase_sweep_fracs": fracs,
        "phase_sweep": sweep_out,
        "m32_anatomy": m32_anatomy,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print("  Read with care (ERRATA.md E436-E442): untrained embeddings give purity ~0.978 and 2D power ~0.80;")
    print("  a wd=0 control has the same rho; the O32/S32 stall depends on training fraction and weight decay.")
    print(f"\nEXPORTED -> {OUT_JSON} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()

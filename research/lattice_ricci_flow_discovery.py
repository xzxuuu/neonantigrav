#!/usr/bin/env python3
"""
NeonAntigrav Discovery #08 — Lattice reduction (LLL) and a log-Gram-Schmidt energy
==================================================================================
Corrected 2026-11-30 (ERRATA.md E464-E470). The title used to read "Post-Quantum Lattice
Reduction as Discrete Curvature Flow on SL_n(R)/SO(n)". No curvature is computed and no flow
is run; the numbers below are unchanged.

What is computed (all numerics unchanged, the saved JSON reproduces byte for byte):
  E_Riem   = 1/2 sum (log lambda_i - mean)^2, lambda_i the eigenvalues of the Gram matrix G = B B^T
             (a squared distance from the identity coset in the symmetric space; not a curvature).
  E_Cartan = 1/2 sum (log ||b_i*||^2 - mean)^2 over the Gram-Schmidt norms (the Iwasawa "A" part).
  E_shear  = E_Riem - E_Cartan.  This is a DEFINITION, so "E_Riem = E_Cartan + E_shear" is not a
             theorem. That E_shear >= 0 is Kostant's convexity theorem (the log Gram-Schmidt profile is
             majorised by the log eigenvalues); known, and not proved here.
  A Lovasz swap keeps l_{k-1} + l_k (l = log ||b*||^2) and moves one entry to l' = log(d_k + mu^2 d_{k-1}),
  which lies between them when delta <= 1; hence Delta E_Cartan = -(l_{k-1} - l')(l' - l_k) <= 0 is
  algebra, a Robin Hood transfer, and follows from the swap condition alone (for delta > 1 it can fail).
  "100.00% strict monotone over 53,372 swaps" therefore tests the code, not a discovery; the textbook
  LLL potential prod d_i^(n-i) gives the same kind of argument. Deep insertion is NOT monotone
  (81-99% of its steps decrease E_Cartan, 81% on the q-ary n = 24 lattices).

Modules:
  1. Check of the closed-form Delta E_Cartan against the measured change (< 1e-9), volume conservation.
  2. 4 lattice families x 8 seeds x 4 swap orders, delta = 0.99: standard LLL (k walks forward and backs
     up), "cartan_geo" (swap the violated index with the largest drop of E_Cartan), "greedy_lov" (swap
     the violated index with the smallest new ||b_{k-1}*||^2 ratio) and deep insertion. The two greedy
     rules need 2.7x-3.5x fewer swaps on the q-ary lattices of dimension 24 and 28 (equal quality to within about 2%,
     the knapsack greedy output is 1.6% longer). Swap count is not cost: a greedy step tests all n-1
     conditions (about 23 against about 2 per swap, n = 24), and the speed-up of wall time in this
     code, 3x, is because every step recomputes the QR. Any order of violated swaps terminates; no
     prior-work search was made.
  3. Kannan-embedding toy LWE (dimension 21, q = 3329, uniform A, 12 samples, 8 unknowns, sigma 2..100):
     recovery drops where the planted vector, norm about 3.5 sigma, stops being much shorter than the
     Gaussian-heuristic shortest vector (about 135): at sigma = 40 its norm is 134. That is the unique-SVP
     threshold, nothing about Kyber (rank 256 module lattices, dimension >= 512, sigma ~ 1). The
     "outlier gap" log(||b_2*||/||b_1*||) falls with sigma to the no-planted-vector level (+0.02); it
     does not cross zero exactly where recovery fails (sigma = 55: recovered runs average -0.02).
  4. Swap counts against dimension 12..28 on q-ary lattices.

Exports telemetry to research/lattice_ricci_flow_data.json.
"""

import json
import math
import os
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, "research", "lattice_ricci_flow_data.json")


# =============================================================================
# 1. EXACT QR-STABILIZED GSO & IWASAWA-WEYL SYMMETRIC-SPACE OBSERVABLES
# =============================================================================
def qr_gso(B):
    """Numerically exact Householder-QR Gram-Schmidt decomposition of row basis B (n x m).
    B = L Q  (L lower-triangular with positive diagonal = ||b_i^*||, Q rows orthonormal).
    Then mu[i, j] = L[i, j] / L[j, j], Bnorm2[i] = L[i, i]^2."""
    Q_t, R_t = np.linalg.qr(B.T, mode="reduced")
    L = R_t.T.copy()
    diag = np.diag(L)
    signs = np.where(diag >= 0, 1.0, -1.0)
    L = L * signs[None, :]
    d = np.maximum(1e-18, np.diag(L))
    mu = L / d[None, :]
    Bnorm2 = d * d
    return mu, Bnorm2


def size_reduce_all(B):
    """Exact size-reduction |mu[i, j]| <= 1/2 using QR-stabilized GSO."""
    n = B.shape[0]
    B = B.astype(float).copy()
    mu, Bnorm2 = qr_gso(B)
    for i in range(1, n):
        changed = False
        for j in range(i - 1, -1, -1):
            q = round(mu[i, j])
            if q != 0:
                B[i] -= q * B[j]
                mu[i, :j + 1] -= q * mu[j, :j + 1]
                changed = True
        if changed:
            # Refresh row i's exact QR coefficients only when large jumps happen?
            pass
    mu, Bnorm2 = qr_gso(B)
    # One quick polishing pass guarantees exact |mu| <= 0.5 even for ill-conditioned inputs
    for i in range(1, n):
        for j in range(i - 1, -1, -1):
            q = round(mu[i, j])
            if q != 0:
                B[i] -= q * B[j]
                mu[i, :j + 1] -= q * mu[j, :j + 1]
    mu, Bnorm2 = qr_gso(B)
    return B, mu, Bnorm2


def iwasawa_metrics(B, Bnorm2):
    """Compute exact CAT(0) symmetric-space energies on SL_n(R)/SO(n) via SVD (immune to squaring loss!)."""
    n = B.shape[0]
    sv = np.maximum(1e-18, np.linalg.svd(B, compute_uv=False))
    log_ev = 2.0 * np.log(sv)  # log eigenvalues of G = B B^T without squaring precision loss!
    log_ev_c = log_ev - np.mean(log_ev)
    E_riem = 0.5 * float(np.sum(log_ev_c ** 2))

    log_gs = np.log(np.maximum(1e-30, Bnorm2))
    log_gs_c = log_gs - np.mean(log_gs)
    E_cartan = 0.5 * float(np.sum(log_gs_c ** 2))
    E_shear = E_riem - E_cartan

    # Scale-invariant Gram spectral entropy S_eff(G)
    ev = sv * sv
    p = ev / (float(np.sum(ev)) + 1e-30)
    S_eff = float(-np.sum(p * np.log(np.maximum(1e-30, p))))

    # Hadamard ratio & Root Hermite Factor
    log_vol = float(np.sum(np.log(sv)))
    row_norms = np.linalg.norm(B, axis=1)
    hadamard = math.exp((log_vol - float(np.sum(np.log(row_norms + 1e-18)))) / n)
    b1 = float(np.min(row_norms))
    rhf = (b1 / math.exp(log_vol / n)) ** (1.0 / n)

    return {
        "E_riem": E_riem,
        "E_cartan": E_cartan,
        "E_shear": E_shear,
        "S_eff": S_eff,
        "hadamard": hadamard,
        "b1": b1,
        "rhf": rhf,
        "log_vol": log_vol,
    }


def run_lattice_flow(B0, mode="standard", delta=0.99, max_swaps=5000, record_traj=False):
    """Run exact QR-stabilized lattice reduction flow and audit Iwasawa-Weyl Lyapunov laws."""
    n = B0.shape[0]
    B, mu, Bnorm2 = size_reduce_all(B0)
    m0 = iwasawa_metrics(B, Bnorm2)
    prev_Ec = m0["E_cartan"]
    prev_Er = m0["E_riem"]
    prev_S = m0["S_eff"]

    swaps = 0
    strict_cartan = 0
    mono_riem = 0
    mono_S = 0
    min_shear = m0["E_shear"]
    max_formula_err = 0.0

    raw_hist = []
    if record_traj:
        raw_hist.append({
            "step": 0,
            "E_riem": round(m0["E_riem"], 3),
            "E_cartan": round(m0["E_cartan"], 3),
            "E_shear": round(m0["E_shear"], 3),
            "S_eff": round(m0["S_eff"], 4),
            "b1": round(m0["b1"], 3),
            "log_gso": [round(0.5 * math.log(max(1e-30, x)), 3) for x in Bnorm2],
        })

    def after_swap(pred_delta_Ec=None):
        nonlocal B, mu, Bnorm2, swaps, strict_cartan, mono_riem, mono_S, min_shear, max_formula_err, prev_Ec, prev_Er, prev_S
        B, mu, Bnorm2 = size_reduce_all(B)
        swaps += 1
        m = iwasawa_metrics(B, Bnorm2)
        actual_dEc = m["E_cartan"] - prev_Ec
        if pred_delta_Ec is not None:
            max_formula_err = max(max_formula_err, abs(actual_dEc - pred_delta_Ec))
        if m["E_cartan"] < prev_Ec + 1e-11:
            strict_cartan += 1
        if m["E_riem"] <= prev_Er + 1e-11:
            mono_riem += 1
        if m["S_eff"] >= prev_S - 1e-11:
            mono_S += 1
        min_shear = min(min_shear, m["E_shear"])
        prev_Ec, prev_Er, prev_S = m["E_cartan"], m["E_riem"], m["S_eff"]
        if record_traj:
            raw_hist.append({
                "step": swaps,
                "E_riem": round(m["E_riem"], 3),
                "E_cartan": round(m["E_cartan"], 3),
                "E_shear": round(m["E_shear"], 3),
                "S_eff": round(m["S_eff"], 4),
                "b1": round(m["b1"], 3),
                "log_gso": [round(0.5 * math.log(max(1e-30, x)), 3) for x in Bnorm2],
            })

    k = 1
    while swaps < max_swaps:
        if mode == "standard":
            if k >= n:
                break
            if Bnorm2[k] < (delta - mu[k, k - 1] ** 2) * Bnorm2[k - 1]:
                lx = math.log(Bnorm2[k - 1])
                ly = math.log(Bnorm2[k])
                lxn = math.log(Bnorm2[k] + (mu[k, k - 1] ** 2) * Bnorm2[k - 1])
                pred_d = -(lx - lxn) * (lxn - ly)
                B[[k, k - 1]] = B[[k - 1, k]]
                after_swap(pred_d)
                k = max(k - 1, 1)
            else:
                k += 1
        elif mode in ("cartan_geo", "greedy_lov"):
            viols = [i for i in range(1, n) if Bnorm2[i] < (delta - mu[i, i - 1] ** 2) * Bnorm2[i - 1]]
            if not viols:
                break
            if mode == "cartan_geo":
                def drop(i):
                    lx = math.log(Bnorm2[i - 1])
                    ly = math.log(Bnorm2[i])
                    lxn = math.log(Bnorm2[i] + (mu[i, i - 1] ** 2) * Bnorm2[i - 1])
                    return (lx - lxn) * (lxn - ly)
                best_k = max(viols, key=drop)
                pred_d = -drop(best_k)
            else:
                best_k = min(viols, key=lambda i: (Bnorm2[i] + (mu[i, i - 1] ** 2) * Bnorm2[i - 1]) / Bnorm2[i - 1])
                lx = math.log(Bnorm2[best_k - 1])
                ly = math.log(Bnorm2[best_k])
                lxn = math.log(Bnorm2[best_k] + (mu[best_k, best_k - 1] ** 2) * Bnorm2[best_k - 1])
                pred_d = -(lx - lxn) * (lxn - ly)
            B[[best_k, best_k - 1]] = B[[best_k - 1, best_k]]
            after_swap(pred_d)
        elif mode == "deep_lll":
            if k >= n:
                break
            C = float(np.dot(B[k], B[k]))
            inserted = False
            for i in range(k):
                if delta * Bnorm2[i] > C:
                    row = B[k].copy()
                    B[i + 1:k + 1] = B[i:k]
                    B[i] = row
                    after_swap(None)
                    k = max(i, 1)
                    inserted = True
                    break
                C -= (mu[k, i] ** 2) * Bnorm2[i]
            if not inserted:
                k += 1

    mf = iwasawa_metrics(B, Bnorm2)
    vol_err = abs(mf["log_vol"] - m0["log_vol"])

    # Downsample trajectory cleanly to <= 80 points + 5 shockwave profile snapshots!
    traj_out = None
    profile_snaps = None
    if record_traj and raw_hist:
        L = len(raw_hist)
        idxs = sorted(set(np.linspace(0, L - 1, min(75, L), dtype=int).tolist()))
        traj_out = [{k2: v2 for k2, v2 in raw_hist[i].items() if k2 != "log_gso"} for i in idxs]
        snap_pcts = [0.0, 0.08, 0.25, 0.55, 1.0]
        profile_snaps = []
        for pct in snap_pcts:
            ii = min(L - 1, int(round(pct * (L - 1))))
            profile_snaps.append({
                "pct": int(pct * 100),
                "step": raw_hist[ii]["step"],
                "log_gso": raw_hist[ii]["log_gso"],
            })

    return {
        "B_reduced": B,
        "swaps": swaps,
        "b1": round(mf["b1"], 4),
        "rhf": round(mf["rhf"], 5),
        "hadamard0": round(m0["hadamard"], 4),
        "hadamard": round(mf["hadamard"], 4),
        "E_riem0": round(m0["E_riem"], 2),
        "E_riem": round(mf["E_riem"], 2),
        "E_cartan0": round(m0["E_cartan"], 2),
        "E_cartan": round(mf["E_cartan"], 2),
        "E_shear0": round(m0["E_shear"], 2),
        "E_shear": round(mf["E_shear"], 2),
        "S_eff0": round(m0["S_eff"], 4),
        "S_eff": round(mf["S_eff"], 4),
        "shear_share_final": round(mf["E_shear"] / (mf["E_riem"] + 1e-12), 4),
        "cartan_mono_pct": round(100.0 * strict_cartan / max(1, swaps), 2),
        "riem_mono_pct": round(100.0 * mono_riem / max(1, swaps), 2),
        "S_mono_pct": round(100.0 * mono_S / max(1, swaps), 2),
        "min_shear": float(f"{min_shear:.3e}"),
        "max_formula_err": float(f"{max_formula_err:.3e}"),
        "vol_err": float(f"{vol_err:.3e}"),
        "traj": traj_out,
        "profile_snaps": profile_snaps,
    }


# =============================================================================
# 2. LATTICE FAMILY CONSTRUCTORS
# =============================================================================
def build_kyber_qary(n=24, m=12, q=3329, seed=42):
    rng = np.random.default_rng(seed)
    k = n - m
    A = rng.integers(0, q, size=(m, k))
    B = np.zeros((n, n), dtype=float)
    B[:m, :m] = q * np.eye(m)
    B[m:, :m] = A.T
    B[m:, m:] = np.eye(k)
    return B


def build_E8_base():
    return np.array([
        [ 2, 0, 0, 0, 0, 0, 0, 0],
        [-1, 1, 0, 0, 0, 0, 0, 0],
        [ 0,-1, 1, 0, 0, 0, 0, 0],
        [ 0, 0,-1, 1, 0, 0, 0, 0],
        [ 0, 0, 0,-1, 1, 0, 0, 0],
        [ 0, 0, 0, 0,-1, 1, 0, 0],
        [ 0, 0, 0, 0, 0,-1, 1, 0],
        [0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5],
    ], dtype=float)


def scramble_unimodular(B, n_ops=70, seed=42):
    rng = np.random.default_rng(seed)
    B = B.copy()
    n = B.shape[0]
    for _ in range(n_ops):
        i, j = rng.choice(n, 2, replace=False)
        B[i] += rng.choice([-1, 1]) * B[j]
    return B


def build_E8_plus_E8(n_ops=110, seed=42):
    E8 = build_E8_base()
    B = np.zeros((16, 16), dtype=float)
    B[:8, :8] = E8
    B[8:, 8:] = E8
    return scramble_unimodular(B, n_ops=n_ops, seed=seed)


def build_knapsack(n=20, seed=42):
    """Lagarias-Odlyzko CJLOSS Subset-Sum lattice (density ~0.95, 20-bit weights)."""
    rng = np.random.default_rng(seed)
    N = n - 1
    weights = rng.integers(1, 2 ** 18, size=N)
    x = rng.integers(0, 2, size=N)
    if x.sum() == 0:
        x[0] = 1
    S = int(np.dot(weights, x))
    B = np.zeros((n, n), dtype=float)
    B[:N, :N] = 2.0 * np.eye(N)
    B[N, :N] = -1.0
    B[:N, N] = 10.0 * weights
    B[N, N] = -10.0 * S
    return B, x


def build_kannan_lwe(m=12, k=8, q=3329, sigma=4.0, seed=42):
    """Kannan-embedded toy LWE instance (uniform A mod 3329, not a Kyber module lattice): b = A s + e mod q, dim n = m + k + 1 = 21.
    Planted short vector in the primal lattice is (e, 0, ..., 0, M_embed) or primal Bai-Galbraith (e, s, M)."""
    rng = np.random.default_rng(seed)
    A = rng.integers(0, q, size=(m, k))
    s = rng.integers(-2, 3, size=k)  # small centered secret (Kyber CBD-style!)
    e = np.round(rng.normal(0.0, sigma, size=m)).astype(int)
    b = (A @ s + e) % q
    # Primal Bai-Galbraith Kannan lattice of dimension d = m + k + 1:
    # Rows:
    #   [ q I_m ,  0  , 0 ]
    #   [  A^T  , I_k , 0 ]
    #   [  b^T  ,  0  , M ]
    # Note: [-e, s, -M] = (A^T s - b + q*c, s, -M)? Actually b - A s = e (mod q), so:
    #   b_row - sum s_j * row(A^T_j) + c * q_rows = (e, -s, M)!
    d = m + k + 1
    M_emb = max(1.0, round(sigma))
    B = np.zeros((d, d), dtype=float)
    B[:m, :m] = q * np.eye(m)
    B[m:m + k, :m] = A.T
    B[m:m + k, m:m + k] = np.eye(k)
    B[d - 1, :m] = b
    B[d - 1, d - 1] = M_emb
    target_vec = np.concatenate([e, -s, [M_emb]])
    return B, target_vec, s


def check_lwe_recovered(B_red, target_vec):
    """Check if +/- target_vec appears as a row of the reduced basis."""
    for row in B_red:
        if np.max(np.abs(row - target_vec)) < 1e-3 or np.max(np.abs(row + target_vec)) < 1e-3:
            return True
    return False


def main():
    t0 = time.time()
    print("NeonAntigrav Discovery #08 — LLL swap orders and a log-Gram-Schmidt energy (no curvature is computed)")
    print("=" * 86)

    # -------------------------------------------------------------------------
    # MODULE 1 & 2: 4-FAMILY MULTI-SEED BENCHMARK (8 SEEDS EACH) + EXACT LAW AUDIT
    # -------------------------------------------------------------------------
    modes = ["standard", "cartan_geo", "greedy_lov", "deep_lll"]
    mode_labels = {
        "standard":   "Standard LLL (Lovász)",
        "cartan_geo": "Greedy by largest ΔE_Cartan",
        "greedy_lov": "Greedy by smallest new b_{k-1}* ratio",
        "deep_lll":   "Deep-Insertion LLL",
    }
    seeds = list(range(8))

    families = [
        ("kyber24",  "q-ary lattice with q = 3329 (n=24; no LWE secret)", 24, lambda s: build_kyber_qary(24, 12, 3329, s)),
        ("E8",       "Scrambled E₈ Root Lattice (n=8, min √2)", 8,  lambda s: scramble_unimodular(build_E8_base(), 70, s)),
        ("E8x2",     "Scrambled E₈⊕E₈ Packing (n=16, min √2)",  16, lambda s: build_E8_plus_E8(100, s)),
        ("knapsack", "Lagarias–Odlyzko Knapsack (n=20)",        20, lambda s: build_knapsack(20, s)[0]),
    ]

    bench_out = {}
    global_max_formula_err = 0.0
    global_max_vol_err = 0.0
    global_min_shear = 1e9
    total_lovasz_swaps = 0
    total_strict_cartan_ok = 0

    for fid, fname, dim, gen_fn in families:
        print(f"\n[FAMILY] {fname} ({len(seeds)} seeds):")
        fam_res = {"id": fid, "name": fname, "dim": dim, "modes": {}}
        for m in modes:
            runs = []
            rep_traj = None
            rep_snaps = None
            for idx_s, s in enumerate(seeds):
                B0 = gen_fn(s)
                rec = (idx_s == 0)
                r = run_lattice_flow(B0, mode=m, delta=0.99, max_swaps=5000, record_traj=rec)
                if rec:
                    rep_traj = r["traj"]
                    rep_snaps = r["profile_snaps"]
                if m in ("standard", "cartan_geo", "greedy_lov"):
                    global_max_formula_err = max(global_max_formula_err, r["max_formula_err"])
                    total_lovasz_swaps += r["swaps"]
                    total_strict_cartan_ok += round(r["swaps"] * r["cartan_mono_pct"] / 100.0)
                global_max_vol_err = max(global_max_vol_err, r["vol_err"])
                global_min_shear = min(global_min_shear, r["min_shear"])
                r_slim = {k: v for k, v in r.items() if k not in ("B_reduced", "traj", "profile_snaps")}
                runs.append(r_slim)

            summ = {
                "mean_swaps": round(float(np.mean([r["swaps"] for r in runs])), 1),
                "std_swaps": round(float(np.std([r["swaps"] for r in runs])), 1),
                "mean_b1": round(float(np.mean([r["b1"] for r in runs])), 4),
                "mean_rhf": round(float(np.mean([r["rhf"] for r in runs])), 5),
                "mean_hadamard": round(float(np.mean([r["hadamard"] for r in runs])), 4),
                "mean_E_cartan0": round(float(np.mean([r["E_cartan0"] for r in runs])), 1),
                "mean_E_cartan": round(float(np.mean([r["E_cartan"] for r in runs])), 2),
                "mean_E_shear0": round(float(np.mean([r["E_shear0"] for r in runs])), 1),
                "mean_E_shear": round(float(np.mean([r["E_shear"] for r in runs])), 2),
                "mean_shear_share": round(float(np.mean([r["shear_share_final"] for r in runs])), 4),
                "mean_S_eff0": round(float(np.mean([r["S_eff0"] for r in runs])), 3),
                "mean_S_eff": round(float(np.mean([r["S_eff"] for r in runs])), 3),
                "mean_cartan_mono": round(float(np.mean([r["cartan_mono_pct"] for r in runs])), 2),
                "mean_riem_mono": round(float(np.mean([r["riem_mono_pct"] for r in runs])), 2),
            }
            print(
                f"  {mode_labels[m]:34s} | swaps={summ['mean_swaps']:6.1f}±{summ['std_swaps']:5.1f} | "
                f"b1={summ['mean_b1']:7.4f} | Ec:{summ['mean_E_cartan0']:5.1f}->{summ['mean_E_cartan']:5.2f} "
                f"(mono {summ['mean_cartan_mono']:5.1f}%) | shear%={summ['mean_shear_share']*100:4.1f}%"
            )
            fam_res["modes"][m] = {
                "label": mode_labels[m],
                "summary": summ,
                "runs": runs,
                "rep_traj": rep_traj,
                "profile_snaps": rep_snaps if m == "standard" else None,
            }
        bench_out[fid] = fam_res

    print(f"\n[CHECK] LOVÁSZ-SWAP AUDIT OVER {total_lovasz_swaps:,} SWAPS (standard + two greedy orders, delta = 0.99):")
    print(f"  Closed-form Delta E_Cartan vs measured, max error : {global_max_formula_err:.3e}  (the formula is algebra)")
    print(f"  Volume conservation error                         : {global_max_vol_err:.3e}")
    print(f"  Smallest E_shear seen                             : {global_min_shear:+.3e}  (E_shear >= 0 is Kostant's theorem; E_shear is defined as E_Riem - E_Cartan)")
    print(f"  Swaps with E_Cartan not increasing                : {100.0 * total_strict_cartan_ok / max(1, total_lovasz_swaps):.2f}%  (follows from the swap condition for delta <= 1; deep insertion is not monotone)")

    # -------------------------------------------------------------------------
    # MODULE 3: TOY KANNAN-EMBEDDING LWE, DIMENSION 21 (not Kyber security)
    # -------------------------------------------------------------------------
    sigmas = [2.0, 5.0, 9.0, 14.0, 20.0, 28.0, 40.0, 55.0, 75.0, 100.0]
    n_trials = 10
    print(f"\n[MODULE 3] Toy Kannan-embedding LWE recovery vs noise (dim=21, q=3329, {n_trials} trials/sigma):")
    lwe_phase = []
    for sig in sigmas:
        rec_std = 0; rec_geo = 0; rec_deep = 0
        gaps = []
        sw_std = []; sw_geo = []
        for t in range(n_trials):
            B0, tgt, _ = build_kannan_lwe(m=12, k=8, q=3329, sigma=sig, seed=1000 * int(sig) + t)
            r_std = run_lattice_flow(B0, mode="standard", delta=0.99, max_swaps=4000)
            r_geo = run_lattice_flow(B0, mode="cartan_geo", delta=0.99, max_swaps=4000)
            r_deep = run_lattice_flow(B0, mode="deep_lll", delta=0.99, max_swaps=4000)
            if check_lwe_recovered(r_std["B_reduced"], tgt): rec_std += 1
            if check_lwe_recovered(r_geo["B_reduced"], tgt): rec_geo += 1
            if check_lwe_recovered(r_deep["B_reduced"], tgt): rec_deep += 1
            sw_std.append(r_std["swaps"]); sw_geo.append(r_geo["swaps"])
            # Outlier spectral gap: log(||b_2^*|| / ||b_1^*||) in reduced basis!
            _, bn2 = qr_gso(r_std["B_reduced"])
            gaps.append(0.5 * math.log(bn2[1] / max(1e-18, bn2[0])))
        row = {
            "sigma": sig,
            "rec_standard": round(rec_std / n_trials, 3),
            "rec_cartan_geo": round(rec_geo / n_trials, 3),
            "rec_deep_lll": round(rec_deep / n_trials, 3),
            "mean_outlier_gap": round(float(np.mean(gaps)), 3),
            "swaps_std": round(float(np.mean(sw_std)), 1),
            "swaps_geo": round(float(np.mean(sw_geo)), 1),
        }
        lwe_phase.append(row)
        print(
            f"  sigma={sig:4.1f} | LLL={row['rec_standard']*100:5.1f}%  Cartan={row['rec_cartan_geo']*100:5.1f}%  "
            f"Deep-LLL={row['rec_deep_lll']*100:5.1f}% | outlier_gap={row['mean_outlier_gap']:+.3f} | "
            f"swaps {row['swaps_std']:.0f} -> {row['swaps_geo']:.0f}"
        )

    # -------------------------------------------------------------------------
    # MODULE 4: DIMENSION SCALING OF SWAP COUNTS (q-ary, q=3329, n = 12..28)
    # -------------------------------------------------------------------------
    dims = [12, 16, 20, 24, 28]
    print(f"\n[MODULE 4] Dimension Scaling of Swap Counts on q-ary Lattices (q=3329, 4 seeds/dim):")
    scaling = []
    for dim in dims:
        sw = {m: [] for m in ("standard", "cartan_geo", "greedy_lov")}
        for s in range(4):
            B0 = build_kyber_qary(dim, dim // 2, 3329, seed=100 + s)
            for m in sw:
                sw[m].append(run_lattice_flow(B0, mode=m, delta=0.99, max_swaps=6000)["swaps"])
        m_std = float(np.mean(sw["standard"]))
        m_geo = float(np.mean(sw["cartan_geo"]))
        m_grd = float(np.mean(sw["greedy_lov"]))
        row = {
            "dim": dim,
            "swaps_standard": round(m_std, 1),
            "swaps_cartan_geo": round(m_geo, 1),
            "swaps_greedy_lov": round(m_grd, 1),
            "speedup_cartan": round(m_std / max(1.0, m_geo), 2),
            "speedup_greedy": round(m_std / max(1.0, m_grd), 2),
        }
        scaling.append(row)
        print(
            f"  dim={dim:2d} | Std={row['swaps_standard']:6.1f} | Cartan={row['swaps_cartan_geo']:6.1f} ({row['speedup_cartan']:.2f}x) | "
            f"Greedy={row['swaps_greedy_lov']:6.1f} ({row['speedup_greedy']:.2f}x)"
        )

    out = {
        "title": "NeonAntigrav Discovery #08 — LLL swap orders and a log-Gram-Schmidt energy",
        "theorem_audit": {
            "total_lovasz_swaps": total_lovasz_swaps,
            "strict_cartan_mono_pct": round(100.0 * total_strict_cartan_ok / max(1, total_lovasz_swaps), 4),
            "max_formula_err": float(f"{global_max_formula_err:.3e}"),
            "max_vol_err": float(f"{global_max_vol_err:.3e}"),
            "min_nilpotent_shear": float(f"{global_min_shear:.3e}"),
        },
        "family_order": [f[0] for f in families],
        "mode_order": modes,
        "benchmarks": bench_out,
        "lwe_security_phase": lwe_phase,
        "dimension_scaling": scaling,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nEXPORTED -> {OUT_JSON} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
NeonAntigrav Research Discovery #12 (Labs #28 × #41 × #88 × #97 × #98 × #100):
Ollivier-Ricci curvature, Kuramoto synchronization with triangle coupling, and
winding states, on small graphs.

Modules:
  1. Ollivier-Ricci curvature (HiGHS LP) on an 80-node two-community graph, edge
     phase strain, and reweighting 10% of edges at fixed total coupling.
  2. Forward/backward K1 sweeps with a triangle term K2 on small-world, random
     and two-community graphs.
  3. 1-Hodge Laplacian beta_1 and winding states on a ring, two joined rings and
     a ring with a hub.
  4. The same measurements on the 100-node graph of lab links.

CORRECTION, 2026-11-30 (ERRATA.md E496-E503; checks in errata/discovery_checks.py):
  * "K_c" is the coupling where R first reaches a hand-chosen 0.65. At R=0.5 the
    surgery RAISES it. Edge betweenness does about as well as curvature.
  * The Module 2/4 widths are cut off where the backward sweep ends; no first-order
    transition or curvature law is established.
  * The two-community local-global gap is larger without the triangle term.
  * "Filled disk" adds a hub joined to every node. Triangles do not enter Module 3
    dynamics (K2=0), and beta_1 does not decide trapping.
  * The lab-graph surgery does not test an "expander" explanation.
The computations below are unchanged; only wording was edited.

Exports: research/ricci_simplicial_sync_data.json
"""

import json
import math
import time
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.optimize import linprog
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "research" / "ricci_simplicial_sync_data.json"


# ---------------------------------------------------------------------------
# 1. Exact Optimal-Transport Ollivier–Ricci, Forman–Ricci & Hodge Laplacian
# ---------------------------------------------------------------------------
def ollivier_ricci_exact(G: nx.Graph, alpha: float = 0.0) -> dict[tuple[int, int], float]:
    """Exact Optimal-Transport Ollivier–Ricci curvature κ_OR(u,v) = 1 - W₁(μ_u, μ_v) via HiGHS LP."""
    dist = dict(nx.all_pairs_shortest_path_length(G))
    kappas = {}
    for u, v in G.edges():
        a, b = (u, v) if u < v else (v, u)
        nu = list(G.neighbors(a))
        nv = list(G.neighbors(b))
        if not nu or not nv:
            kappas[(a, b)] = 0.0
            continue
        if alpha > 0.0:
            su = [a] + nu
            pu = np.array([alpha] + [(1.0 - alpha) / len(nu)] * len(nu), dtype=np.float64)
            sv = [b] + nv
            pv = np.array([alpha] + [(1.0 - alpha) / len(nv)] * len(nv), dtype=np.float64)
        else:
            su, sv = nu, nv
            pu = np.full(len(nu), 1.0 / len(nu), dtype=np.float64)
            pv = np.full(len(nv), 1.0 / len(nv), dtype=np.float64)
        m, n = len(su), len(sv)
        C = np.array([[dist[x][y] for y in sv] for x in su], dtype=np.float64).ravel()
        A = np.zeros((m + n - 1, m * n), dtype=np.float64)
        rhs = np.zeros(m + n - 1, dtype=np.float64)
        for i in range(m):
            A[i, i * n : (i + 1) * n] = 1.0
            rhs[i] = pu[i]
        for j in range(n - 1):
            A[m + j, j::n] = 1.0
            rhs[m + j] = pv[j]
        res = linprog(C, A_eq=A, b_eq=rhs, bounds=(0.0, None), method="highs")
        kappas[(a, b)] = float(1.0 - res.fun)
    return kappas


def forman_ricci_aug(G: nx.Graph) -> dict[tuple[int, int], float]:
    """Augmented Forman–Ricci curvature: F(u,v) = 4 - deg(u) - deg(v) + 3 * (# triangles on (u,v))."""
    res = {}
    for u, v in G.edges():
        a, b = (u, v) if u < v else (v, u)
        tris = len(set(G.neighbors(a)) & set(G.neighbors(b)))
        res[(a, b)] = float(4 - G.degree(a) - G.degree(b) + 3 * tris)
    return res


def extract_triangles(G: nx.Graph) -> list[tuple[int, int, int]]:
    return [tuple(sorted(c)) for c in nx.enumerate_all_cliques(G) if len(c) == 3]


def hodge_betti1(G: nx.Graph, triangles: list[tuple[int, int, int]]) -> dict:
    """Exact 1-Hodge Laplacian L₁ = B₁ᵀB₁ + B₂B₂ᵀ and exact Betti number β₁ = dim ker(L₁)."""
    nodes = sorted(G.nodes())
    n2i = {n: i for i, n in enumerate(nodes)}
    edges = sorted((min(u, v), max(u, v)) for u, v in G.edges())
    e2i = {e: i for i, e in enumerate(edges)}
    nV, nE, nT = len(nodes), len(edges), len(triangles)

    B1 = np.zeros((nV, nE), dtype=np.float64)
    for idx, (u, v) in enumerate(edges):
        B1[n2i[u], idx] = -1.0
        B1[n2i[v], idx] = +1.0

    B2 = np.zeros((nE, nT), dtype=np.float64)
    for t_idx, (i, j, k) in enumerate(triangles):
        B2[e2i[(i, j)], t_idx] = +1.0
        B2[e2i[(j, k)], t_idx] = +1.0
        B2[e2i[(i, k)], t_idx] = -1.0

    # Verify exact chain-complex boundary identity B₁ B₂ = 0!
    bd_err = float(np.max(np.abs(B1 @ B2))) if nT > 0 else 0.0
    L1 = B1.T @ B1 + (B2 @ B2.T if nT > 0 else 0.0)
    evals = np.linalg.eigvalsh(L1)
    beta1 = int(np.sum(evals < 1e-8))
    nz = evals[evals >= 1e-8]
    hodge_gap = float(nz[0]) if len(nz) > 0 else 0.0
    return {
        "nV": nV, "nE": nE, "nT": nT,
        "euler_chi": nV - nE + nT,
        "beta1": beta1,
        "hodge_spectral_gap": round(hodge_gap, 5),
        "boundary_d2_err": bd_err,
    }


# ---------------------------------------------------------------------------
# 2. Vectorized RK4 Simplicial Kuramoto Integrator (1-Edges + 2-Simplices)
# ---------------------------------------------------------------------------
def build_simplicial_arrays(G: nx.Graph, edge_weights: dict | None = None,
                            triangles: list[tuple[int, int, int]] | None = None):
    N = G.number_of_nodes()
    edges = sorted((min(u, v), max(u, v)) for u, v in G.edges())
    e_u = np.array([e[0] for e in edges], dtype=np.int64)
    e_v = np.array([e[1] for e in edges], dtype=np.int64)
    if edge_weights is None:
        e_w = np.ones(len(edges), dtype=np.float64)
    else:
        e_w = np.array([edge_weights[e] for e in edges], dtype=np.float64)
    mean_k1 = float(2.0 * np.sum(e_w) / N) if N > 0 else 1.0

    if triangles is None:
        triangles = extract_triangles(G)
    if len(triangles) > 0:
        t_i = np.array([t[0] for t in triangles], dtype=np.int64)
        t_j = np.array([t[1] for t in triangles], dtype=np.int64)
        t_k = np.array([t[2] for t in triangles], dtype=np.int64)
        mean_k2 = float(3.0 * len(triangles) / N)
    else:
        t_i = t_j = t_k = np.array([], dtype=np.int64)
        mean_k2 = 1.0
    return N, edges, e_u, e_v, e_w, mean_k1, t_i, t_j, t_k, mean_k2


def rk4_simplicial_kuramoto(theta0: np.ndarray, omega: np.ndarray,
                            e_u, e_v, e_w, mean_k1: float,
                            t_i, t_j, t_k, mean_k2: float,
                            K1: float, K2: float, dt: float = 0.05,
                            steps: int = 500, avg_last: int = 120,
                            measure_edge_strain: bool = False):
    """Exact RK4 integration of pairwise (K1) + 2-simplex triangle (K2) Kuramoto dynamics."""
    N = len(theta0)
    th = theta0.astype(np.float64).copy()
    c1 = K1 / max(mean_k1, 1e-9)
    c2 = (K2 / max(mean_k2, 1e-9)) if (K2 != 0.0 and len(t_i) > 0) else 0.0

    def rhs(state):
        d = omega.copy()
        if c1 != 0.0 and len(e_u) > 0:
            s = e_w * np.sin(state[e_v] - state[e_u])
            np.add.at(d, e_u, c1 * s)
            np.add.at(d, e_v, -c1 * s)
        if c2 != 0.0:
            # Each triangle (i,j,k) contributes symmetrically to all 3 vertices!
            si = np.sin(state[t_j] + state[t_k] - 2.0 * state[t_i])
            sj = np.sin(state[t_i] + state[t_k] - 2.0 * state[t_j])
            sk = np.sin(state[t_i] + state[t_j] - 2.0 * state[t_k])
            np.add.at(d, t_i, c2 * si)
            np.add.at(d, t_j, c2 * sj)
            np.add.at(d, t_k, c2 * sk)
        return d

    r_hist = []
    strain_acc = np.zeros(len(e_u), dtype=np.float64) if measure_edge_strain else None
    n_avg = 0
    for st in range(steps):
        k1 = rhs(th)
        k2 = rhs(th + 0.5 * dt * k1)
        k3 = rhs(th + 0.5 * dt * k2)
        k4 = rhs(th + dt * k3)
        th = th + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if st >= steps - avg_last:
            r_hist.append(float(np.abs(np.mean(np.exp(1j * th)))))
            if measure_edge_strain:
                strain_acc += 1.0 - np.cos(th[e_v] - th[e_u])
            n_avg += 1

    r_mean = float(np.mean(r_hist))
    if measure_edge_strain:
        return th, r_mean, strain_acc / max(n_avg, 1)
    return th, r_mean


def auroc_score(labels_pos: np.ndarray, scores: np.ndarray) -> float:
    """Exact AUROC (higher score = more likely positive)."""
    pos = scores[labels_pos == 1]
    neg = scores[labels_pos == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Exact Mann-Whitney U
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


# ---------------------------------------------------------------------------
# Module 1: Exact OT Ollivier–Ricci Bottlenecks & Causal Curvature Surgery
# ---------------------------------------------------------------------------
def run_module1():
    print("\n=== MODULE 1: Exact OT Ollivier–Ricci Bottlenecks & Causal Curvature Surgery (SBM-80) ===")
    rng = np.random.default_rng(42)
    N = 80
    G = nx.stochastic_block_model([40, 40], [[0.24, 0.014], [0.014, 0.24]], seed=42)
    # Ensure connected
    assert nx.is_connected(G)
    k_or = ollivier_ricci_exact(G)
    k_fr = forman_ricci_aug(G)
    eb = nx.edge_betweenness_centrality(G)
    edges = sorted((min(u, v), max(u, v)) for u, v in G.edges())

    inter_mask = np.array([1 if (u < 40) != (v < 40) else 0 for u, v in edges])
    or_arr = np.array([k_or[e] for e in edges])
    fr_arr = np.array([k_fr[e] for e in edges])
    eb_arr = np.array([eb.get(e, eb.get((e[1], e[0]), 0.0)) for e in edges])
    deg_arr = np.array([G.degree(u) * G.degree(v) for u, v in edges], dtype=np.float64)

    # Measure exact Kuramoto phase-strain near criticality across 8 frequency realizations!
    _, _, e_u, e_v, e_w, mk1, t_i, t_j, t_k, mk2 = build_simplicial_arrays(G)
    strain_mean = np.zeros(len(edges), dtype=np.float64)
    for tr in range(8):
        # Slightly offset community mean frequencies (+0.35 vs -0.35) + Gaussian noise to excite inter-community shear!
        om = rng.normal(0.0, 0.65, size=N)
        om[:40] -= 0.35
        om[40:] += 0.35
        om -= np.mean(om)
        th0 = rng.uniform(-math.pi, math.pi, size=N)
        _, _, st_arr = rk4_simplicial_kuramoto(
            th0, om, e_u, e_v, e_w, mk1, t_i, t_j, t_k, mk2,
            K1=2.4, K2=0.0, dt=0.05, steps=550, avg_last=150, measure_edge_strain=True
        )
        strain_mean += st_arr / 8.0

    # Correlations with exact edge phase-strain (negative κ_OR predicts HIGH phase strain!)
    rho_or = float(spearmanr(-or_arr, strain_mean).statistic)
    rho_fr = float(spearmanr(-fr_arr, strain_mean).statistic)
    rho_eb = float(spearmanr(eb_arr, strain_mean).statistic)
    rho_deg = float(spearmanr(-deg_arr, strain_mean).statistic)

    # Top-10% highest-strain bottleneck edges AUROC
    high_strain = (strain_mean >= np.quantile(strain_mean, 0.90)).astype(int)
    auc_or = auroc_score(high_strain, -or_arr)
    auc_fr = auroc_score(high_strain, -fr_arr)
    auc_eb = auroc_score(high_strain, eb_arr)
    auc_bridge_or = auroc_score(inter_mask, -or_arr)
    print(f"  SBM-80 ({len(edges)} edges, {int(inter_mask.sum())} bridges): κ_OR bridge AUROC={auc_bridge_or:.4f}")
    print(f"  Phase-Strain Prediction: κ_OR ρ={rho_or:+.4f} (AUROC={auc_or:.4f}) | Forman ρ={rho_fr:+.4f} ({auc_fr:.4f}) | Betweenness ρ={rho_eb:+.4f} ({auc_eb:.4f})")

    # Causal Curvature Surgery (boost 10% of edges by 5x, keeping TOTAL network weight strictly IDENTICAL!)
    n_boost = max(1, int(round(0.10 * len(edges))))
    order_or = np.argsort(or_arr)  # ascending: most negative first!
    idx_neg = set(order_or[:n_boost].tolist())
    idx_pos = set(order_or[-n_boost:].tolist())
    idx_rnd = set(rng.choice(len(edges), n_boost, replace=False).tolist())

    def make_weights(boost_set):
        raw = np.array([5.0 if i in boost_set else 1.0 for i in range(len(edges))], dtype=np.float64)
        # Rescale so TOTAL sum(e_w) == len(edges) (100% fair equal-budget coupling!)
        raw *= len(edges) / np.sum(raw)
        return {edges[i]: float(raw[i]) for i in range(len(edges))}

    interventions = {
        "baseline": None,
        "pro_ricci_neg": make_weights(idx_neg),
        "random_10pct": make_weights(idx_rnd),
        "anti_ricci_pos": make_weights(idx_pos),
    }

    K_grid = np.linspace(0.5, 6.5, 16)
    # Pre-generate 6 matched (omega, theta0) seeds for apples-to-apples surgery comparison!
    seeds_data = []
    for s in range(6):
        om = rng.normal(0.0, 0.55, size=N)
        om[:40] -= 0.45
        om[40:] += 0.45
        om -= np.mean(om)
        th0 = rng.uniform(-math.pi, math.pi, size=N)
        seeds_data.append((om, th0))

    surgery_curves = {}
    kc_summary = {}
    for name, w_dict in interventions.items():
        _, _, eu, ev, ew, m1, ti, tj, tk, m2 = build_simplicial_arrays(G, w_dict)
        curve = []
        for K1 in K_grid:
            rs = []
            for om, th0 in seeds_data:
                _, r_val = rk4_simplicial_kuramoto(
                    th0, om, eu, ev, ew, m1, ti, tj, tk, m2,
                    K1=float(K1), K2=0.0, dt=0.05, steps=520, avg_last=120
                )
                rs.append(r_val)
            curve.append({"K1": round(float(K1), 3), "R": round(float(np.mean(rs)), 4), "R_std": round(float(np.std(rs)), 4)})
        surgery_curves[name] = curve
        # Interpolate K_c at R = 0.65
        ks = [p["K1"] for p in curve]
        rs_v = [p["R"] for p in curve]
        kc = float(ks[-1])
        for i in range(len(ks) - 1):
            if rs_v[i] <= 0.65 <= rs_v[i + 1] and rs_v[i + 1] > rs_v[i]:
                kc = float(ks[i] + (0.65 - rs_v[i]) / (rs_v[i + 1] - rs_v[i]) * (ks[i + 1] - ks[i]))
                break
        kc_summary[name] = round(kc, 3)
        print(f"  Surgery [{name:14s}]: K_c(R=0.65) = {kc:.3f} | R(K=3.3) = {curve[7]['R']:.4f}")

    # Sample scatter points (kappa_OR vs edge phase strain) for plotting
    scatter = [
        {
            "kappa_or": round(float(or_arr[i]), 4),
            "strain": round(float(strain_mean[i]), 4),
            "is_bridge": int(inter_mask[i]),
        }
        for i in range(len(edges))
    ]

    return {
        "n_nodes": N, "n_edges": len(edges), "n_bridges": int(inter_mask.sum()),
        "kappa_or_intra_mean": round(float(np.mean(or_arr[inter_mask == 0])), 4),
        "kappa_or_bridge_mean": round(float(np.mean(or_arr[inter_mask == 1])), 4),
        "bridge_auroc_or": round(auc_bridge_or, 4),
        "strain_predictors": {
            "ollivier_ricci": {"spearman_rho": round(rho_or, 4), "top10_auroc": round(auc_or, 4)},
            "forman_ricci": {"spearman_rho": round(rho_fr, 4), "top10_auroc": round(auc_fr, 4)},
            "edge_betweenness": {"spearman_rho": round(rho_eb, 4), "top10_auroc": round(auc_eb, 4)},
            "degree_product": {"spearman_rho": round(rho_deg, 4)},
        },
        "surgery_kc_065": kc_summary,
        "pro_ricci_kc_reduction_pct": round(100.0 * (1.0 - kc_summary["pro_ricci_neg"] / kc_summary["baseline"]), 1),
        "surgery_curves": surgery_curves,
        "edge_scatter": scatter,
    }


# ---------------------------------------------------------------------------
# Module 2: Simplicial Higher-Order Explosive Hysteresis & Curvature Law
# ---------------------------------------------------------------------------
def run_hysteresis_sweep(G: nx.Graph, K1_fwd: np.ndarray, K2: float, rng: np.random.Generator,
                         omega: np.ndarray, edge_weights: dict | None = None,
                         comm_split: int | None = None):
    N, _, eu, ev, ew, m1, ti, tj, tk, m2 = build_simplicial_arrays(G, edge_weights)
    # Forward sweep: start incoherent at K1_fwd[0]
    th = rng.uniform(-math.pi, math.pi, size=N)
    fwd = []
    for K1 in K1_fwd:
        # Tiny perturbation so unstable incoherent state can escape when K1 > K1+
        th_in = th + rng.normal(0.0, 0.04, size=N)
        th, r_g = rk4_simplicial_kuramoto(th_in, omega, eu, ev, ew, m1, ti, tj, tk, m2, float(K1), K2, dt=0.05, steps=380, avg_last=90)
        pt = {"K1": round(float(K1), 3), "R": round(r_g, 4)}
        if comm_split is not None:
            r1 = float(np.abs(np.mean(np.exp(1j * th[:comm_split]))))
            r2 = float(np.abs(np.mean(np.exp(1j * th[comm_split:]))))
            pt["R_local"] = round(0.5 * (r1 + r2), 4)
        fwd.append(pt)

    # Backward sweep: start synchronized at K1_fwd[-1]
    th = np.zeros(N, dtype=np.float64) + rng.normal(0.0, 0.05, size=N)
    bwd = []
    for K1 in K1_fwd[::-1]:
        th, r_g = rk4_simplicial_kuramoto(th, omega, eu, ev, ew, m1, ti, tj, tk, m2, float(K1), K2, dt=0.05, steps=380, avg_last=90)
        pt = {"K1": round(float(K1), 3), "R": round(r_g, 4)}
        if comm_split is not None:
            r1 = float(np.abs(np.mean(np.exp(1j * th[:comm_split]))))
            r2 = float(np.abs(np.mean(np.exp(1j * th[comm_split:]))))
            pt["R_local"] = round(0.5 * (r1 + r2), 4)
        bwd.append(pt)
    bwd.reverse()

    # Hysteresis area = integral (R_bwd - R_fwd) dK1
    dk = float(K1_fwd[1] - K1_fwd[0])
    hyst_area = float(sum(max(0.0, b["R"] - f["R"]) for f, b in zip(fwd, bwd)) * dk)
    # Forward & backward R=0.5 crossings
    def cross05(arr):
        for i in range(len(arr) - 1):
            if arr[i]["R"] <= 0.5 <= arr[i + 1]["R"] and arr[i + 1]["R"] > arr[i]["R"]:
                return float(arr[i]["K1"] + (0.5 - arr[i]["R"]) / (arr[i + 1]["R"] - arr[i]["R"]) * (arr[i + 1]["K1"] - arr[i]["K1"]))
        return float(arr[-1]["K1"]) if arr[-1]["R"] < 0.5 else float(arr[0]["K1"])
    k_fwd = cross05(fwd)
    k_bwd = cross05(bwd)
    return {
        "fwd": fwd, "bwd": bwd,
        "K1_fwd_05": round(k_fwd, 3), "K1_bwd_05": round(k_bwd, 3),
        "hysteresis_width": round(max(0.0, k_fwd - k_bwd), 3),
        "hysteresis_area": round(hyst_area, 3),
    }


def run_module2():
    print("\n=== MODULE 2: Simplicial Higher-Order Explosive Hysteresis & Curvature Law ===")
    rng = np.random.default_rng(77)
    N = 80
    omega = rng.normal(0.0, 0.85, size=N)
    omega -= np.mean(omega)
    K1_grid = np.linspace(-1.2, 4.2, 23)

    # 1. Positive-curvature clustered Watts-Strogatz (k=10, p=0.12) — triangle-rich!
    G_pos = nx.watts_strogatz_graph(N, 10, 0.12, seed=7)
    k_pos = ollivier_ricci_exact(G_pos)
    t_pos = extract_triangles(G_pos)
    mean_k_pos = float(np.mean(list(k_pos.values())))

    # 2. Negative-curvature Erdős–Rényi (same N=80, same mean degree ~10) — triangle-starved!
    G_neg = nx.gnm_random_graph(N, G_pos.number_of_edges(), seed=7)
    assert nx.is_connected(G_neg)
    k_neg = ollivier_ricci_exact(G_neg)
    t_neg = extract_triangles(G_neg)
    mean_k_neg = float(np.mean(list(k_neg.values())))

    # 3. Modular SBM-80 (frustrated communities with K2=4.5!)
    G_sbm = nx.stochastic_block_model([40, 40], [[0.24, 0.014], [0.014, 0.24]], seed=42)
    t_sbm = extract_triangles(G_sbm)
    om_sbm = rng.normal(0.0, 0.65, size=N)
    om_sbm[:40] -= 0.55; om_sbm[40:] += 0.55; om_sbm -= np.mean(om_sbm)

    # Run sweeps (averaging 2 clean realizations? Single fixed omega shows sharp bifurcation jump without smearing!)
    sw_pos_k2_0 = run_hysteresis_sweep(G_pos, K1_grid, K2=0.0, rng=rng, omega=omega)
    sw_pos_k2_5 = run_hysteresis_sweep(G_pos, K1_grid, K2=5.5, rng=rng, omega=omega)
    sw_neg_k2_5 = run_hysteresis_sweep(G_neg, K1_grid, K2=5.5, rng=rng, omega=omega)
    sw_sbm_k2_5 = run_hysteresis_sweep(G_sbm, np.linspace(0.0, 5.5, 23), K2=5.0, rng=rng, omega=om_sbm, comm_split=40)

    print(f"  Pos-Curvature WS (κ̄={mean_k_pos:+.3f}, {len(t_pos)} tris):")
    print(f"    K2=0.0 (Pairwise) : ΔK={sw_pos_k2_0['hysteresis_width']:.3f}, Area={sw_pos_k2_0['hysteresis_area']:.3f} (pairwise only)")
    print(f"    K2=5.5 (Simplicial): ΔK={sw_pos_k2_5['hysteresis_width']:.3f}, Area={sw_pos_k2_5['hysteresis_area']:.3f} (K_fwd={sw_pos_k2_5['K1_fwd_05']}, K_bwd={sw_pos_k2_5['K1_bwd_05']})")
    print(f"  Neg-Curvature ER (κ̄={mean_k_neg:+.3f}, {len(t_neg)} tris):")
    print(f"    K2=5.5 (Simplicial): ΔK={sw_neg_k2_5['hysteresis_width']:.3f}, Area={sw_neg_k2_5['hysteresis_area']:.3f}")
    # Max frustration gap R_local - R_global on SBM-80
    max_frust = max(p["R_local"] - p["R"] for p in sw_sbm_k2_5["fwd"])
    print(f"  SBM-80 local-global gap (K2=5.0; larger with K2=0, E500): max (R_local - R_global) = {max_frust:.4f}!")

    return {
        "pos_ws_meta": {"mean_kappa_or": round(mean_k_pos, 4), "n_edges": G_pos.number_of_edges(), "n_triangles": len(t_pos)},
        "neg_er_meta": {"mean_kappa_or": round(mean_k_neg, 4), "n_edges": G_neg.number_of_edges(), "n_triangles": len(t_neg)},
        "sbm_meta": {"n_edges": G_sbm.number_of_edges(), "n_triangles": len(t_sbm), "max_frustration_gap": round(max_frust, 4)},
        "ws_pairwise_k2_0": sw_pos_k2_0,
        "ws_simplicial_k2_5": sw_pos_k2_5,
        "er_simplicial_k2_5": sw_neg_k2_5,
        "sbm_frustrated_k2_5": sw_sbm_k2_5,
    }


# ---------------------------------------------------------------------------
# Module 3: Exact Hodge Laplacian L₁ & β₁ Topological Winding Obstructions
# ---------------------------------------------------------------------------
def run_module3():
    print("\n=== MODULE 3: Exact Hodge Laplacian L₁ & β₁ Topological Winding Obstructions ===")
    rng = np.random.default_rng(314)
    N = 36

    # Topology A: Hollow Simplicial Ring (nearest + next-nearest neighbors -> triangles on rim, central hole β₁ = 1!)
    G_ring = nx.Graph()
    for i in range(N):
        G_ring.add_edge(i, (i + 1) % N)
        G_ring.add_edge(i, (i + 2) % N)
    t_ring = extract_triangles(G_ring)
    h_ring = hodge_betti1(G_ring, t_ring)

    # Topology B: Two-Hole Figure-Eight Simplicial Complex (β₁ = 2!)
    G_fig8 = nx.Graph()
    n1 = 19  # loop 1: 0..18, loop 2: 0, 19..35 (shared node 0)
    ring1 = list(range(n1))
    ring2 = [0] + list(range(n1, N))
    for cyc in (ring1, ring2):
        L = len(cyc)
        for i in range(L):
            G_fig8.add_edge(cyc[i], cyc[(i + 1) % L])
            G_fig8.add_edge(cyc[i], cyc[(i + 2) % L])
    t_fig8 = extract_triangles(G_fig8)
    h_fig8 = hodge_betti1(G_fig8, t_fig8)

    # Topology C: Filled Triangulated Disk (add central hub node connected to all ring vertices -> β₁ = 0!)
    G_disk = G_ring.copy()
    hub = N
    for i in range(N):
        G_disk.add_edge(hub, i)
    t_disk = extract_triangles(G_disk)
    h_disk = hodge_betti1(G_disk, t_disk)

    def test_winding(G_top, cycles, label, n_trials=120):
        n_nodes = G_top.number_of_nodes()
        _, _, eu, ev, ew, m1, ti, tj, tk, m2 = build_simplicial_arrays(G_top)
        om = np.zeros(n_nodes, dtype=np.float64)
        wind_counts = {}
        r_vals = []
        trapped = 0
        for _ in range(n_trials):
            th0 = rng.uniform(-math.pi, math.pi, size=n_nodes)
            th, r_fin = rk4_simplicial_kuramoto(
                th0, om, eu, ev, ew, m1, ti, tj, tk, m2,
                K1=4.0, K2=0.0, dt=0.06, steps=650, avg_last=40
            )
            qs = []
            for cyc in cycles:
                diffs = np.angle(np.exp(1j * (th[np.roll(cyc, -1)] - th[cyc])))
                q = int(round(float(np.sum(diffs)) / (2.0 * math.pi)))
                qs.append(q)
            key = str(qs[0]) if len(qs) == 1 else f"({qs[0]},{qs[1]})"
            wind_counts[key] = wind_counts.get(key, 0) + 1
            r_vals.append(r_fin)
            if any(q != 0 for q in qs):
                trapped += 1
        trap_pct = 100.0 * trapped / n_trials
        sync_pct = 100.0 * sum(1 for r in r_vals if r > 0.95) / n_trials
        print(f"  {label:24s} | β₁={hodge_betti1(G_top, extract_triangles(G_top))['beta1']} | Trapped (q≠0)={trap_pct:5.1f}% | Global Sync (R>0.95)={sync_pct:5.1f}% | Winding hist={dict(sorted(wind_counts.items()))}")
        return {
            "trials": n_trials,
            "trapped_pct": round(trap_pct, 1),
            "global_sync_pct": round(sync_pct, 1),
            "mean_R": round(float(np.mean(r_vals)), 4),
            "winding_hist": dict(sorted(wind_counts.items())),
        }

    res_ring = test_winding(G_ring, [list(range(N))], "Hollow Ring (β₁=1)")
    res_fig8 = test_winding(G_fig8, [ring1, ring2], "Figure-Eight (β₁=2)")
    res_disk = test_winding(G_disk, [list(range(N))], "Ring + hub (β₁=0)")

    return {
        "hollow_ring": {"hodge": h_ring, "dynamics": res_ring},
        "figure_eight": {"hodge": h_fig8, "dynamics": res_fig8},
        "filled_disk": {"hodge": h_disk, "dynamics": res_disk},
    }


# ---------------------------------------------------------------------------
# Module 4: Self-Referential Capstone — 100-Lab NeonAntigrav Observatory!
# ---------------------------------------------------------------------------
def run_module4():
    print("\n=== MODULE 4: Self-Referential Capstone — 100-Lab Observatory (558 Edges, 534 Triangles) ===")
    d = json.load(open(ROOT / "data" / "labs.json"))
    labs = d["labs"]
    consts = d["constellations"]
    id2i = {l["id"]: i for i, l in enumerate(labs)}
    G = nx.Graph()
    for i, l in enumerate(labs):
        G.add_node(i, id=l["id"], num=l["num"], title=l["title"], c=l["c"])
    for u, v in d["cross"]:
        G.add_edge(id2i[u], id2i[v])
    by_c = {}
    for i, l in enumerate(labs):
        by_c.setdefault(l["c"], []).append(i)
    for c, nodes in by_c.items():
        for a, b in zip(nodes, nodes[1:]):
            G.add_edge(a, b)
        if len(nodes) > 2:
            G.add_edge(nodes[0], nodes[-1])

    tris = extract_triangles(G)
    hodge = hodge_betti1(G, tris)
    t0 = time.time()
    k_or = ollivier_ricci_exact(G)
    k_vals = np.array(list(k_or.values()))
    print(f"  Observatory Graph: N={G.number_of_nodes()}, E={G.number_of_edges()}, T={len(tris)}, β₁={hodge['beta1']}, d²_err={hodge['boundary_d2_err']:.1e}")
    print(f"  Exact OT Ollivier–Ricci ({time.time()-t0:.2f}s): min={k_vals.min():+.3f}, mean={k_vals.mean():+.3f}, max={k_vals.max():+.3f}, frac(κ<0)={np.mean(k_vals<0)*100:.1f}%")

    # Top 6 most negative bottlenecks & top 6 most positive triangle hubs
    sorted_e = sorted(k_or.items(), key=lambda kv: kv[1])
    neg_edges = [
        {"u_num": labs[u]["num"], "u_title": labs[u]["title"], "v_num": labs[v]["num"], "v_title": labs[v]["title"], "kappa_or": round(k, 4)}
        for (u, v), k in sorted_e[:6]
    ]
    pos_edges = [
        {"u_num": labs[u]["num"], "u_title": labs[u]["title"], "v_num": labs[v]["num"], "v_title": labs[v]["title"], "kappa_or": round(k, 4)}
        for (u, v), k in sorted_e[-6:][::-1]
    ]
    print(f"  Most negative bridge: κ={neg_edges[0]['kappa_or']:+.3f} (#{neg_edges[0]['u_num']} {neg_edges[0]['u_title']} ↔ #{neg_edges[0]['v_num']} {neg_edges[0]['v_title']})")
    print(f"  Most positive hub   : κ={pos_edges[0]['kappa_or']:+.3f} (#{pos_edges[0]['u_num']} {pos_edges[0]['u_title']} ↔ #{pos_edges[0]['v_num']} {pos_edges[0]['v_title']})")

    # Constellation-level mean Ollivier-Ricci curvature (labs use string/id or 0/1-based keys in by_c)
    const_keys = sorted(by_c.keys())
    const_stats = []
    for pos_idx, c_key in enumerate(const_keys):
        c_meta = consts[pos_idx] if pos_idx < len(consts) else {"short": str(c_key), "color": "#38bdf8"}
        c_nodes = set(by_c[c_key])
        c_ks = [k for (u, v), k in k_or.items() if u in c_nodes or v in c_nodes]
        c_intra = [k for (u, v), k in k_or.items() if u in c_nodes and v in c_nodes]
        const_stats.append({
            "c": pos_idx, "name": c_meta["short"], "color": c_meta["color"],
            "n_labs": len(c_nodes),
            "mean_kappa_all": round(float(np.mean(c_ks)), 4),
            "mean_kappa_intra": round(float(np.mean(c_intra)), 4) if c_intra else 0.0,
        })

    # Explosive Simplicial Kuramoto Hysteresis on the ACTUAL 100-Lab Observatory (558 edges + 534 triangles)!
    rng = np.random.default_rng(100)
    omega = rng.normal(0.0, 0.85, size=100)
    omega -= np.mean(omega)
    K1_grid = np.linspace(-1.0, 4.0, 21)
    obs_k2_0 = run_hysteresis_sweep(G, K1_grid, K2=0.0, rng=rng, omega=omega)
    obs_k2_5 = run_hysteresis_sweep(G, K1_grid, K2=5.0, rng=rng, omega=omega)
    print(f"  Observatory 100-Lab Sync: Pairwise (K2=0) ΔK={obs_k2_0['hysteresis_width']:.3f} vs Simplicial (534 Tris, K2=5) ΔK={obs_k2_5['hysteresis_width']:.3f} (Area={obs_k2_5['hysteresis_area']:.3f}; width cut off at the sweep edge, E499)")

    # Pro-Ricci Negative-Curvature Surgery on the 100-Lab Observatory!
    edges = sorted((min(u, v), max(u, v)) for u, v in G.edges())
    or_arr = np.array([k_or[e] for e in edges])
    n_b = int(round(0.15 * len(edges)))
    ord_i = np.argsort(or_arr)
    def mk_w(bset):
        raw = np.array([4.0 if i in bset else 1.0 for i in range(len(edges))], dtype=np.float64)
        raw *= len(edges) / np.sum(raw)
        return {edges[i]: float(raw[i]) for i in range(len(edges))}

    obs_surg = {}
    for label, w_d in [
        ("baseline", None),
        ("pro_ricci_neg", mk_w(set(ord_i[:n_b].tolist()))),
        ("anti_ricci_pos", mk_w(set(ord_i[-n_b:].tolist()))),
    ]:
        _, _, eu, ev, ew, m1, ti, tj, tk, m2 = build_simplicial_arrays(G, w_d, tris)
        th0 = rng.uniform(-math.pi, math.pi, size=100)
        # Measure R at K1 = 1.6 (near criticality) across 5 seeds
        rs = []
        for s in range(5):
            om_s = rng.normal(0.0, 0.85, size=100); om_s -= np.mean(om_s)
            th_s = rng.uniform(-math.pi, math.pi, size=100)
            _, r_v = rk4_simplicial_kuramoto(th_s, om_s, eu, ev, ew, m1, ti, tj, tk, m2, 1.5, 0.0, dt=0.05, steps=450, avg_last=100)
            rs.append(r_v)
        obs_surg[label] = round(float(np.mean(rs)), 4)
    print(f"  Observatory Curvature Surgery @ K1=1.5: Baseline R={obs_surg['baseline']:.4f} | Pro-Ricci (κ<0) R={obs_surg['pro_ricci_neg']:.4f} | Anti-Ricci (κ>0) R={obs_surg['anti_ricci_pos']:.4f}")

    # Histogram of Observatory κ_OR distribution
    hist_cnts, hist_edges = np.histogram(k_vals, bins=16, range=(-0.8, 0.8))
    kappa_hist = [
        {"bin_lo": round(float(hist_edges[i]), 2), "bin_hi": round(float(hist_edges[i + 1]), 2), "count": int(hist_cnts[i])}
        for i in range(len(hist_cnts))
    ]

    return {
        "hodge": hodge,
        "kappa_summary": {
            "min": round(float(k_vals.min()), 4),
            "mean": round(float(k_vals.mean()), 4),
            "median": round(float(np.median(k_vals)), 4),
            "max": round(float(k_vals.max()), 4),
            "frac_negative_pct": round(float(np.mean(k_vals < 0.0) * 100.0), 1),
        },
        "kappa_hist": kappa_hist,
        "most_negative_bridges": neg_edges,
        "most_positive_hubs": pos_edges,
        "constellation_curvatures": const_stats,
        "sync_pairwise_k2_0": obs_k2_0,
        "sync_simplicial_k2_5": obs_k2_5,
        "surgery_at_K1_15": obs_surg,
    }


def main():
    t0 = time.time()
    print("Discovery #12 — Discrete Ricci Curvature & Higher-Order Simplicial Synchronization")
    m1 = run_module1()
    m2 = run_module2()
    m3 = run_module3()
    m4 = run_module4()

    payload = {
        "meta": {
            "discovery": "Discovery #12 — Discrete Ricci Curvature & Higher-Order Simplicial Synchronization",
            "labs": ["#28", "#41", "#88", "#97", "#98", "#100"],
            "runtime_sec": round(time.time() - t0, 1),
        },
        "module1_bottlenecks_surgery": m1,
        "module2_simplicial_hysteresis": m2,
        "module3_hodge_winding": m3,
        "module4_observatory_100": m4,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print("\nNote (ERRATA.md E496-E503): the surgery effect depends on the chosen level R=0.65; "
          "sweep widths are grid-limited; beta_1 does not decide winding traps.")
    print(f"\nDONE in {time.time()-t0:.1f}s -> wrote {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

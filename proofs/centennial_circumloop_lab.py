#!/usr/bin/env python3
"""
Lab #100 — ⊙ THE CENTENNIAL CIRCUMLOOP: Grand Unified Spectral Atlas & Self-Referential Proof Compiler
======================================================================================================
A map of the 100 labs as a graph (hand-written links plus a ring per constellation):
  1. Normalized-Laplacian spectrum, trace identities, triangles, Cheeger's inequality with a
     sweep cut (an upper bound for h, not h itself), level-spacing ratio with its standard
     error and the range on degree-preserving rewirings.
  2. Heat kernel row sums, spectral entropy (it DECREASES with tau), Forman curvature.
  3. File presence and SHA-256 roots (nothing is run), PageRank, spine-tag overlaps. The
     recorded sealed seal is kept beside the hash of today's files.
  4. lambda_2 of today's graph kept to labs 1..N (not a historical record).
  5. Writes data/centennial_atlas.json (or the path given as first argument), then checks
     the page's in-browser recomputation against it.
"""

import collections
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(ROOT, "data", "labs.json")
ATLAS_OUT_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "centennial_atlas.json")
# the seal recorded when the 100 labs were sealed (git tag sealed-original)
SEALED_SEAL = "14b9b66e9c3d3bc685676f6cadf420c24616107df25e464dfab3809b894d6048"


def build_observatory_graph(manifest):
    """Build exact N x N unweighted symmetric adjacency matrix (intra-constellation rings + cross bridges)."""
    labs = manifest["labs"]
    n = len(labs)
    id_to_idx = {lab["id"]: i for i, lab in enumerate(labs)}
    A = np.zeros((n, n), dtype=float)

    # 1. Intra-constellation rings (same convention as observatory_synthesis_lab.py)
    by_const = collections.defaultdict(list)
    for i, lab in enumerate(labs):
        by_const[lab["c"]].append(i)
    for _, idxs in by_const.items():
        m = len(idxs)
        if m >= 2:
            for k in range(m):
                u, v = idxs[k], idxs[(k + 1) % m]
                A[u, v] = 1.0
                A[v, u] = 1.0

    # 2. Cross-domain bridges
    for pair in manifest["cross"]:
        u_id, v_id = pair[0], pair[1]
        if u_id in id_to_idx and v_id in id_to_idx and u_id != v_id:
            u, v = id_to_idx[u_id], id_to_idx[v_id]
            A[u, v] = 1.0
            A[v, u] = 1.0

    return A, id_to_idx


def sha256_merkle_root(leaves_hex):
    """Deterministic binary SHA-256 Merkle root over hex leaf digests."""
    if not leaves_hex:
        return hashlib.sha256(b"").hexdigest()
    layer = [bytes.fromhex(h) for h in leaves_hex]
    while len(layer) > 1:
        if len(layer) % 2 == 1:
            layer.append(layer[-1])
        nxt = []
        for i in range(0, len(layer), 2):
            nxt.append(hashlib.sha256(layer[i] + layer[i + 1]).digest())
        layer = nxt
    return layer[0].hex()


def run_centennial_proof_compiler():
    manifest = json.load(open(MANIFEST_PATH, encoding="utf-8"))
    labs = manifest["labs"]
    N = len(labs)
    A, id_to_idx = build_observatory_graph(manifest)
    deg = A.sum(axis=1)
    total_edges = int(round(deg.sum() / 2.0))

    # =========================================================================
    # MODULE 1: 100-LAB NORMALIZED-LAPLACIAN SPECTRAL ATLAS & CHEEGER BOUNDS
    # =========================================================================
    print("=" * 78)
    print(f"MODULE 1: {N}-Lab Normalized-Laplacian Spectral Atlas & Cheeger Inequality")
    print("=" * 78)
    inv_sqrt_d = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    L_sym = np.eye(N) - (inv_sqrt_d[:, None] * A) * inv_sqrt_d[None, :]
    evals, evecs = np.linalg.eigh(L_sym)

    lam1 = float(evals[0])
    lam2 = float(evals[1])
    lam_max = float(evals[-1])
    trace_err = abs(float(np.sum(evals)) - N)

    # Exact spectral moments: Tr(A^2) = 2|E|, Triangles = Tr(A^3) / 6
    A2 = A @ A
    tr_A2_err = abs(float(np.trace(A2)) - 2.0 * total_edges)
    triangles = int(round(float(np.trace(A2 @ A)) / 6.0))
    wedges = float(np.sum(deg * (deg - 1.0) / 2.0))
    transitivity = (3.0 * triangles) / wedges if wedges > 0 else 0.0

    # Cheeger Sweep-Cut along Fiedler vector phi_2 = D^{-1/2} v_2
    phi2 = evecs[:, 1] * inv_sqrt_d
    order = np.argsort(phi2)
    total_vol = float(np.sum(deg))
    best_h = float("inf")
    in_S = np.zeros(N, dtype=bool)
    vol_S = 0.0
    cut_edges = 0.0
    for idx_pos in range(N - 1):
        u = int(order[idx_pos])
        in_S[u] = True
        vol_S += deg[u]
        # Update boundary cut
        for v in np.nonzero(A[u])[0]:
            if in_S[v]:
                cut_edges -= 1.0
            else:
                cut_edges += 1.0
        vol_min = min(vol_S, total_vol - vol_S)
        if vol_min > 0:
            h_cur = cut_edges / vol_min
            if h_cur < best_h:
                best_h = h_cur

    cheeger_lo = 0.5 * lam2
    cheeger_hi = math.sqrt(2.0 * lam2)
    assert cheeger_lo - 1e-12 <= best_h <= cheeger_hi + 1e-12, f"Cheeger violated: {cheeger_lo} <= {best_h} <= {cheeger_hi}"

    # Bulk unfolded level-spacing ratio <r> of Laplacian eigenvalues (excluding trivial lambda_1=0)
    bulk = evals[1:]
    spacings = np.diff(bulk)
    ratios = np.minimum(spacings[:-1], spacings[1:]) / np.maximum(spacings[:-1], spacings[1:] + 1e-15)
    mean_r = float(np.mean(ratios))

    # level-spacing ratio: sampling error, and the same statistic on degree-preserving rewirings
    rmt_se = float(np.std(ratios, ddof=1) / math.sqrt(len(ratios)))

    def mean_ratio(adj):
        d = adj.sum(axis=1)
        i = 1.0 / np.sqrt(d)
        sp = np.diff(np.linalg.eigvalsh(np.eye(len(d)) - (i[:, None] * adj) * i[None, :])[1:])
        return float(np.mean(np.minimum(sp[:-1], sp[1:]) / np.maximum(sp[:-1], sp[1:] + 1e-15)))

    rng = np.random.default_rng(100)
    base = [(int(u), int(v)) for u, v in zip(*np.nonzero(np.triu(A)))]
    null = []
    for _ in range(200):
        edges = list(base)
        present = {frozenset(e) for e in edges}
        for _ in range(3000):
            i1, i2 = rng.integers(len(edges), size=2)
            (a, b), (c, d) = edges[i1], edges[i2]
            if rng.random() < 0.5:
                c, d = d, c
            if len({a, b, c, d}) < 4 or frozenset((a, d)) in present or frozenset((c, b)) in present:
                continue
            present -= {frozenset((a, b)), frozenset((c, d))}
            present |= {frozenset((a, d)), frozenset((c, b))}
            edges[i1], edges[i2] = (a, d), (c, b)
        R = np.zeros_like(A)
        for u, v in edges:
            R[u, v] = R[v, u] = 1.0
        assert np.array_equal(R.sum(axis=1), deg)
        null.append(mean_ratio(R))
    rmt_null = [float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5)), float(np.mean(null))]
    print(f"  <r> standard error {rmt_se:.3f}; 200 rewired graphs: mean {rmt_null[2]:.3f}, 95% range {rmt_null[0]:.3f}-{rmt_null[1]:.3f}")
    assert rmt_null[0] < mean_r < rmt_null[1], "the observed ratio is ordinary for graphs with these degrees"

    print(f"  Labs N = {N} | Total Edges |E| = {total_edges} | Cross-Bridges = {len(manifest['cross'])} | Triangles = {triangles}")
    print(f"  lambda_1 = {lam1:.2e} | Fiedler lambda_2 = {lam2:.5f} | lambda_max = {lam_max:.5f}")
    print(f"  Trace Identities: |Tr(L_sym)-N| = {trace_err:.2e}, |Tr(A^2)-2|E|| = {tr_A2_err:.2e}, Transitivity = {transitivity:.4f}")
    print(f"  Cheeger Inequality: lam2/2 = {cheeger_lo:.5f} <= h_sweep(G) = {best_h:.5f} <= sqrt(2*lam2) = {cheeger_hi:.5f} (h_sweep only bounds h from above)")
    print(f"  Bulk Laplacian RMT Level-Spacing Ratio <r> = {mean_r:.4f} (Poisson 0.386 | GOE 0.531 | GUE 0.600)")
    assert abs(lam1) < 1e-13 and trace_err < 1e-12 and tr_A2_err < 1e-12
    assert lam2 > 0.27, f"Fiedler unexpectedly low: {lam2}"
    print("  [PASS] Module 1: 100-Lab Spectral Atlas, Trace Identities & Cheeger Bounds Verified!\n")

    # =========================================================================
    # MODULE 2: EXACT HEAT KERNEL e^{-tau L_sym} & FORMAN-RICCI CURVATURE
    # =========================================================================
    print("=" * 78)
    print("MODULE 2: Graph Heat Kernel Diffusion & Forman-Ricci Edge Curvature")
    print("=" * 78)
    sqrt_d = np.sqrt(deg)
    taus = [0.05, 0.15, 0.4, 1.0, 2.5, 6.0, 12.0]
    max_markov_err = 0.0
    spec_entropies = []
    heat_traces = []
    for tau in taus:
        exp_lam = np.exp(-tau * evals)
        H_sym = (evecs * exp_lam[None, :]) @ evecs.T
        # Random-walk heat kernel P_tau = D^{-1/2} H_sym D^{1/2} has row sums === 1.0!
        P_tau = (inv_sqrt_d[:, None] * H_sym) * sqrt_d[None, :]
        row_err = float(np.max(np.abs(P_tau.sum(axis=1) - 1.0)))
        max_markov_err = max(max_markov_err, row_err)
        Z_tau = float(np.sum(exp_lam))
        probs = exp_lam / Z_tau
        S_tau = float(-np.sum(probs * np.log(probs + 1e-30)))
        heat_traces.append(Z_tau)
        spec_entropies.append(S_tau)

    # Return-probability spectral dimension d_s(tau) at tau = 1.0 via central log-derivative
    def log_Z(t_val):
        return math.log(float(np.sum(np.exp(-t_val * evals))))
    tau_d = 1.0
    eps_l = 1e-4
    d_spec_1 = -2.0 * (log_Z(tau_d * math.exp(eps_l)) - log_Z(tau_d * math.exp(-eps_l))) / (2.0 * eps_l)

    # Forman-Ricci Curvature on all edges (with 2D triangular faces): F(e) = 4 - deg(u) - deg(v) + 3 * #tri(u, v)
    edge_list = []
    forman_vals = []
    for u in range(N):
        for v in range(u + 1, N):
            if A[u, v] > 0:
                tri_uv = int(round(A2[u, v]))  # exact number of common neighbors = triangles containing (u, v)!
                f_uv = 4.0 - deg[u] - deg[v] + 3.0 * tri_uv
                forman_vals.append(f_uv)
                edge_list.append((u, v, tri_uv, f_uv))
    forman_arr = np.array(forman_vals)
    # Check monotonicity of spectral entropy (decreases as tau grows because higher modes decay to lambda_1=0!)
    ent_diffs = np.diff(spec_entropies)
    print(f"  Heat Kernel Markov Mass Conservation max |sum_j P_tau(i,j) - 1| = {max_markov_err:.2e}")
    print(f"  Spectral Entropy S(tau): tau=0.05 -> {spec_entropies[0]:.4f} nats, tau=12.0 -> {spec_entropies[-1]:.4f} nats (decreasing)")
    print(f"  Effective Spectral Dimension d_s(tau=1.0) = {d_spec_1:.3f}")
    print(f"  Forman-Ricci Curvature across {len(edge_list)} edges: min={forman_arr.min():+.1f}, mean={forman_arr.mean():+.2f}, max={forman_arr.max():+.1f}")
    assert max_markov_err < 1e-13, f"Heat kernel mass drift: {max_markov_err}"
    assert float(ent_diffs.max()) < 0.0, "Heat kernel spectral entropy not monotonically cooling"
    print("  [PASS] Module 2: Exact Heat Kernel Conservation & Forman-Ricci Curvature Verified!\n")

    # =========================================================================
    # MODULE 3: SELF-REFERENTIAL PROOF COMPILER, PAGERANK FIXED-POINT & MERKLE SEAL
    # =========================================================================
    print("=" * 78)
    print("MODULE 3: File presence, PageRank & hashes")
    print("=" * 78)
    # 3A. Audit EVERY HTML lab & Python script on disk (zero missing files, zero external URLs!)
    missing_html = []
    missing_py = []
    external_url_files = []
    manifest_leaves = []
    for lab in labs:
        h_path = os.path.join(ROOT, "labs", lab["file"])
        p_path = os.path.join(ROOT, "proofs", lab["py"])
        if not os.path.isfile(h_path):
            missing_html.append(lab["file"])
        else:
            html_txt = open(h_path, encoding="utf-8").read()
            if re.search(r'https?://[^\s"\'<>]+', html_txt):
                # Allow non-network comments? Check actual src/href/url references
                if re.search(r'(?:src|href|fetch)\s*[\(=]\s*[\'"]https?://', html_txt):
                    external_url_files.append(lab["file"])
        if not os.path.isfile(p_path):
            missing_py.append(lab["py"])
        canonical = json.dumps({"num": lab["num"], "id": lab["id"], "file": lab["file"], "py": lab["py"], "c": lab["c"]}, sort_keys=True)
        manifest_leaves.append(hashlib.sha256(canonical.encode("utf-8")).hexdigest())

    py_files = sorted(f for f in os.listdir(os.path.join(ROOT, "proofs")) if f.endswith(".py"))
    py_leaves = [hashlib.sha256(open(os.path.join(ROOT, "proofs", fn), "rb").read()).hexdigest() for fn in py_files]
    merkle_manifest = sha256_merkle_root(manifest_leaves)
    merkle_proofs = sha256_merkle_root(py_leaves)
    centennial_seal = hashlib.sha256((merkle_manifest + merkle_proofs).encode("utf-8")).hexdigest()

    # 3B. Exact Damped PageRank Fixed-Point vs Power Iteration (Banach Contraction Theorem!)
    alpha = 0.85
    P_rw = A / deg[:, None]  # row-stochastic transition matrix
    # Exact linear solve: (I - alpha P^T) pi = (1 - alpha)/N * 1
    pi_exact = np.linalg.solve(np.eye(N) - alpha * P_rw.T, np.full(N, (1.0 - alpha) / N))
    pi_exact /= pi_exact.sum()

    pi_iter = np.full(N, 1.0 / N)
    l1_trace = []
    for k in range(1, 160):
        pi_iter = alpha * (P_rw.T @ pi_iter) + (1.0 - alpha) / N
        err_k = float(np.sum(np.abs(pi_iter - pi_exact)))
        if k in (1, 5, 10, 20, 40, 80, 159):
            l1_trace.append((k, err_k))
    pr_err = float(np.sum(np.abs(pi_iter - pi_exact)))

    # 3C. 5-Spine Overlap Matrix & Penta-Spine Circumpunct Verification
    spine_ids = [sp["id"] for sp in manifest["spines"]]
    spine_sets = {sid: {lab["id"] for lab in labs if sid in lab.get("sp", [])} for sid in spine_ids}
    spine_matrix = [[len(spine_sets[s1] & spine_sets[s2]) for s2 in spine_ids] for s1 in spine_ids]
    penta_nodes = [lab["id"] for lab in labs if len(lab.get("sp", [])) == len(spine_ids)]

    # 8x8 Constellation Cross-Bridge Matrix
    const_names = [c["name"] for c in manifest["constellations"]]
    c_idx = {name: i for i, name in enumerate(const_names)}
    const_matrix = [[0] * len(const_names) for _ in const_names]
    for u, v, _, _ in edge_list:
        cu, cv = c_idx[labs[u]["c"]], c_idx[labs[v]["c"]]
        const_matrix[cu][cv] += 1
        if cu != cv:
            const_matrix[cv][cu] += 1

    check_files = sum(1 for fn in py_files if re.search(r"^\s*(assert|raise)\b",
                      open(os.path.join(ROOT, "proofs", fn), encoding="utf-8").read(), re.M))
    inter_links = sum(1 for p in manifest["cross"]
                      if labs[id_to_idx[p[0]]]["c"] != labs[id_to_idx[p[1]]]["c"])
    print(f"  {check_files} of {len(py_files)} Python files contain an assert or raise; none is run here. "
          f"{inter_links} of {len(manifest['cross'])} listed links join different constellations")
    print(f"  Sealed seal {SEALED_SEAL[:16]}, today's files {centennial_seal[:16]}: "
          f"{'same' if SEALED_SEAL == centennial_seal else 'DIFFERENT'}")

    # lambda_2 of today's graph restricted to labs 1..M
    milestones = []
    for M in (50, 60, 70, 80, 88, 92, 96, N):
        ids = {l["id"] for l in labs[:M]}
        sub = {"labs": labs[:M], "cross": [p for p in manifest["cross"] if p[0] in ids and p[1] in ids]}
        As, _ = build_observatory_graph(sub)
        d = As.sum(axis=1)
        i = 1.0 / np.sqrt(d)
        l2 = float(np.linalg.eigvalsh(np.eye(M) - (i[:, None] * As) * i[None, :])[1])
        milestones.append({"labs": M, "bridges": len(sub["cross"]), "fiedler": round(l2, 5), "label": f"labs 1-{M}"})
    assert abs(milestones[-1]["fiedler"] - lam2) < 1e-5
    print("  lambda_2 kept to labs 1..N: " + ", ".join(f"{m['labs']}: {m['fiedler']:.4f}" for m in milestones))

    print(f"  Files present: {N}/{N} HTML labs present ({len(missing_html)} missing, {len(external_url_files)} ext-URLs), {len(py_files)} Python scripts ({len(missing_py)} missing)")
    print(f"  SHA-256 Manifest Merkle Root : {merkle_manifest[:24]}...")
    print(f"  SHA-256 Proofs Merkle Root   : {merkle_proofs[:24]}...")
    print(f"  CENTENNIAL SEAL (SHA-256)    : {centennial_seal[:32]}...")
    print(f"  PageRank Banach Contraction  : ||pi^(159) - pi*||_1 = {pr_err:.2e} ")
    print(f"  Penta-Spine Circumpunct Nodes: {penta_nodes} (belongs to ALL {len(spine_ids)} hidden spines!)")
    assert not missing_html and not missing_py and not external_url_files, f"Disk audit failed: {missing_html}, {missing_py}, {external_url_files}"
    assert pr_err < 1e-13, f"PageRank fixed-point did not converge: {pr_err}"
    if N >= 100:
        assert "centennial" in penta_nodes, "Lab #100 must be a Penta-Spine Circumpunct node!"
    print("  [PASS] Module 3: files present, PageRank converged, hashes recorded\n")

    # =========================================================================
    # MODULE 4: EXPORT CENTENNIAL SPECTRAL ATLAS JSON FOR LIVE LAB #100
    # =========================================================================
    # Compute 3D spectral coordinates (psi2, psi3, psi4) normalized to [-1, 1]
    def norm_vec(v):
        mx = float(np.max(np.abs(v))) or 1.0
        return (v / mx).tolist()

    psi2_n = norm_vec(evecs[:, 1] * inv_sqrt_d)
    psi3_n = norm_vec(evecs[:, 2] * inv_sqrt_d)
    psi4_n = norm_vec(evecs[:, 3] * inv_sqrt_d)

    # Shortest-path all-pairs distances (BFS) for exact diameter & mean path
    dist_sum = 0
    diam = 0
    for s in range(N):
        dist = [-1] * N
        dist[s] = 0
        q = collections.deque([s])
        while q:
            u = q.popleft()
            for v in np.nonzero(A[u])[0]:
                v = int(v)
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    q.append(v)
        dist_sum += sum(dist)
        diam = max(diam, max(dist))
    mean_path = dist_sum / (N * (N - 1))

    # Top 12 edges by Forman-Ricci (6 most positive + 6 most negative bridges)
    sorted_edges_f = sorted(edge_list, key=lambda e: e[3])
    neg_bridges = [
        {"u": labs[u]["id"], "v": labs[v]["id"], "uTitle": labs[u]["title"], "vTitle": labs[v]["title"], "F": round(f, 1), "tri": tri}
        for u, v, tri, f in sorted_edges_f[:6]
    ]
    pos_bridges = [
        {"u": labs[u]["id"], "v": labs[v]["id"], "uTitle": labs[u]["title"], "vTitle": labs[v]["title"], "F": round(f, 1), "tri": tri}
        for u, v, tri, f in sorted_edges_f[-6:][::-1]
    ]

    # Exact level-spacing ratio histogram (10 bins in [0, 1])
    hist_counts, hist_edges = np.histogram(ratios, bins=10, range=(0.0, 1.0), density=True)

    atlas = {
        "meta": {
            "labCount": N,
            "proofCount": len(py_files),
            "totalEdges": total_edges,
            "crossBridges": len(manifest["cross"]),
            "triangles": triangles,
            "transitivity": round(transitivity, 4),
            "fiedlerLambda2": round(lam2, 5),
            "cheegerLower": round(cheeger_lo, 5),
            "cheegerSweep": round(best_h, 5),
            "cheegerUpper": round(cheeger_hi, 5),
            "rmtMeanR": round(mean_r, 4),
            "rmtSE": round(rmt_se, 4),
            "rmtNull": [round(v, 4) for v in rmt_null],
            "filesWithChecks": check_files,
            "interConstLinks": inter_links,
            "spectralDimTau1": round(d_spec_1, 3),
            "meanPath": round(mean_path, 4),
            "diameter": diam,
            "meanDegree": round(float(deg.mean()), 2),
            "maxDegree": int(deg.max()),
            "formanMin": round(float(forman_arr.min()), 1),
            "formanMean": round(float(forman_arr.mean()), 2),
            "formanMax": round(float(forman_arr.max()), 1),
            "heatMassErr": float(f"{max_markov_err:.2e}"),
            "pageRankErr": float(f"{pr_err:.2e}"),
            "merkleManifest": merkle_manifest,
            "merkleProofs": merkle_proofs,
            "centennialSeal": SEALED_SEAL,
            "currentSeal": centennial_seal,
            "pentaNodes": penta_nodes,
            "htmlLoc": manifest.get("stats", {}).get("htmlLoc", 0),
            "pyLoc": manifest.get("stats", {}).get("pyLoc", 0),
        },
        "eigenvalues": [round(float(v), 6) for v in evals],
        "rmtHist": [round(float(v), 4) for v in hist_counts],
        "taus": taus,
        "specEntropies": [round(float(v), 4) for v in spec_entropies],
        "pageRankTrace": [{"k": k, "err": float(f"{e:.2e}")} for k, e in l1_trace],
        "spineIds": spine_ids,
        "spineMatrix": spine_matrix,
        "constNames": const_names,
        "constMatrix": const_matrix,
        "negBridges": neg_bridges,
        "posBridges": pos_bridges,
        "nodes": [
            {
                "num": lab["num"],
                "id": lab["id"],
                "title": lab["title"],
                "c": lab["c"],
                "sp": lab.get("sp", []),
                "deg": int(deg[i]),
                "pr": round(float(pi_exact[i]), 5),
                "x": round(psi2_n[i], 4),
                "y": round(psi3_n[i], 4),
                "z": round(psi4_n[i], 4),
                "proof": lab.get("proof", ""),
            }
            for i, lab in enumerate(labs)
        ],
        "edges": [[int(u), int(v), round(float(f), 1)] for u, v, _, f in edge_list],
        "milestones": milestones,
    }

    payload = json.dumps(atlas, indent=2, ensure_ascii=False) + "\n"
    json.loads(payload)
    tmp_path = ATLAS_OUT_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(payload)
    os.replace(tmp_path, ATLAS_OUT_PATH)
    print("=" * 78)
    print(f"CENTENNIAL ATLAS EXPORTED -> {ATLAS_OUT_PATH} ({N} labs, {total_edges} edges)")
    print(f"ALL LAB #100 CENTENNIAL CIRCUMLOOP CHECKS PASSED [files hash {centennial_seal[:16]}]")
    print("=" * 78)


PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const atlas = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const grad = { addColorStop() {} };
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : () => grad, set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, textContent: '', innerHTML: '', value: '', width: 840, height: 510,
  classList: { toggle() {}, add() {}, remove() {}, contains: () => false }, getContext: () => ctx, addEventListener() {},
  getAttribute: () => null, getBoundingClientRect: () => ({ left: 0, top: 0, width: 840, height: 510 }) });
const box = { addEventListener() {}, requestAnimationFrame: () => 0,
  fetch: () => Promise.resolve({ json: () => Promise.resolve(atlas) }),
  document: { getElementById: el, documentElement: el('_root'), body: el('_body') } };
box.window = box;
vm.createContext(box); vm.runInContext(src, box);
setTimeout(() => {
  box.runLiveCompiler();
  const good = el('compilerLog').textContent;
  atlas.meta.triangles += 1;
  box.runLiveCompiler();
  console.log(JSON.stringify({ good, bad: el('compilerLog').textContent, err: el('selProof').textContent.slice(0, 40) }));
}, 50);
"""


def check_page():
    node = shutil.which("node")
    if not node:
        print("node not found: page code not run")
        return
    page = os.path.join(ROOT, "labs", "centennial_circumloop_viz.html")
    res = subprocess.run([node, "-e", PAGE_DRIVER, page, ATLAS_OUT_PATH], capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr[-2000:]
    p = json.loads(res.stdout)
    assert p["good"].count("agrees") == 4 and "DISAGREES" not in p["good"], p
    assert "DISAGREES" in p["bad"], "a wrong stored value must be caught"
    print("page recomputation agrees on edges, triangles, lambda_2 and PageRank, and catches a wrong stored value")
    stored = json.load(open(ATLAS_OUT_PATH, encoding="utf-8"))
    manifest = json.load(open(MANIFEST_PATH, encoding="utf-8"))
    assert [n["proof"] for n in stored["nodes"]] == [lab.get("proof", "") for lab in manifest["labs"]]
    assert [n["sp"] for n in stored["nodes"]] == [lab.get("sp", []) for lab in manifest["labs"]]


if __name__ == "__main__":
    run_centennial_proof_compiler()
    check_page()

import json
import os
import re
import sys
import numpy as np
from collections import deque

def build_rotated_surface_code(d):
    """
    Rotated d x d planar surface code, X errors only, perfect syndrome measurement (code capacity).
    Matching is exact up to 14 defects and greedy above that.
    Data qubits: (r, c) for 0 <= r, c < d.
    Z-stabilizers:
      - Bulk: (r, c) for 0 <= r, c < d-1 with (r + c) % 2 == 0
      - Top boundary: (-1, c) for 0 <= c < d-1 with (-1 + c) % 2 == 0 (i.e. odd c)
      - Bottom boundary: (d-1, c) for 0 <= c < d-1 with (d-1 + c) % 2 == 0 (i.e. even c for odd d)
    Returns stabilizer definitions, qubit->stabilizer incidence, and exact shortest-path
    distances + whether matching to Left boundary flips logical Z (column c=0).
    """
    stabs = []
    # Bulk Z-stabilizers
    for r in range(d - 1):
        for c in range(d - 1):
            if (r + c) % 2 == 0:
                qubits = [(r, c), (r + 1, c), (r, c + 1), (r + 1, c + 1)]
                stabs.append({"kind": "bulk", "pos": (r + 0.5, c + 0.5), "qubits": qubits})
    # Top boundary Z-stabilizers
    for c in range(d - 1):
        if (-1 + c) % 2 == 0:
            stabs.append({"kind": "top", "pos": (-0.25, c + 0.5), "qubits": [(0, c), (0, c + 1)]})
    # Bottom boundary Z-stabilizers
    for c in range(d - 1):
        if (d - 1 + c) % 2 == 0:
            stabs.append({"kind": "bot", "pos": (d - 0.75, c + 0.5), "qubits": [(d - 1, c), (d - 1, c + 1)]})

    n_stabs = len(stabs)
    LEFT = n_stabs
    RIGHT = n_stabs + 1
    n_nodes = n_stabs + 2

    # Incidence: which stabilizers each data qubit (r, c) touches
    q_to_stabs = {(r, c): [] for r in range(d) for c in range(d)}
    for idx, st in enumerate(stabs):
        for q in st["qubits"]:
            q_to_stabs[q].append(idx)

    # Matching graph: each data qubit is an edge!
    # Also record whether traversing an edge crosses column c=0 (flips logical Z parity)
    adj = [[] for _ in range(n_nodes)]
    for (r, c), inc in q_to_stabs.items():
        flips_Z = 1 if c == 0 else 0
        if len(inc) == 2:
            u, v = inc[0], inc[1]
        elif len(inc) == 1:
            u = inc[0]
            v = LEFT if c == 0 else RIGHT
        else:
            raise ValueError(f"Unexpected incidence for {(r, c)}: {inc}")
        adj[u].append((v, flips_Z))
        adj[v].append((u, flips_Z))

    # All-pairs shortest path (weight, logical_Z_parity) on stabilizer graph
    dist = np.full((n_nodes, n_nodes), 999, dtype=np.int32)
    parity = np.zeros((n_nodes, n_nodes), dtype=np.int32)
    for s in range(n_nodes):
        dist[s, s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v, fz in adj[u]:
                if dist[s, v] > dist[s, u] + 1:
                    dist[s, v] = dist[s, u] + 1
                    parity[s, v] = parity[s, u] ^ fz
                    q.append(v)

    # Precompute parity-check matrix H (n_stabs x d^2)
    H = np.zeros((n_stabs, d * d), dtype=np.uint8)
    for idx, st in enumerate(stabs):
        for (r, c) in st["qubits"]:
            H[idx, r * d + c] = 1

    return H, dist, parity, LEFT, RIGHT


def decode_mwpm_exact(defects, dist, parity, LEFT, RIGHT):
    """
    Exact minimum-weight perfect matching with open boundaries (LEFT, RIGHT)
    via memoized bitmask DP for up to 14 defects, and fast greedy fallback above 14.
    Returns total logical-Z flip parity of the minimum-weight correction chain!
    """
    k = len(defects)
    if k == 0:
        return 0

    # Precompute best boundary cost & parity for each defect
    b_cost = []
    b_par = []
    for u in defects:
        dL, dR = int(dist[u, LEFT]), int(dist[u, RIGHT])
        if dL <= dR:
            b_cost.append(dL)
            b_par.append(int(parity[u, LEFT]))
        else:
            b_cost.append(dR)
            b_par.append(int(parity[u, RIGHT]))

    if k <= 14:
        memo = {}
        full_mask = (1 << k) - 1

        def solve(mask):
            if mask == 0:
                return (0, 0)
            if mask in memo:
                return memo[mask]
            # Lowest set bit i
            lsb = mask & -mask
            i = lsb.bit_length() - 1
            rem = mask ^ lsb
            # Option 1: match i to nearest boundary
            c_rest, p_rest = solve(rem)
            best_c = b_cost[i] + c_rest
            best_p = b_par[i] ^ p_rest
            # Option 2: pair i with another defect j in rem
            m2 = rem
            u = defects[i]
            while m2:
                lsb2 = m2 & -m2
                j = lsb2.bit_length() - 1
                m2 ^= lsb2
                v = defects[j]
                c_pair = int(dist[u, v])
                if c_pair < best_c:
                    cr, pr = solve(rem ^ lsb2)
                    tot_c = c_pair + cr
                    if tot_c < best_c:
                        best_c = tot_c
                        best_p = int(parity[u, v]) ^ pr
            res = (best_c, best_p)
            memo[mask] = res
            return res

        _, corr_par = solve(full_mask)
        return corr_par
    else:
        # Fast minimum-edge greedy matching for high-noise rare events (k > 14)
        used = [False] * k
        corr_par = 0
        edges = []
        for i in range(k):
            edges.append((b_cost[i], i, -1, b_par[i]))
            for j in range(i + 1, k):
                u, v = defects[i], defects[j]
                edges.append((int(dist[u, v]), i, j, int(parity[u, v])))
        edges.sort()
        for w, i, j, p in edges:
            if used[i]:
                continue
            if j == -1:
                used[i] = True
                corr_par ^= p
            elif not used[j]:
                used[i] = True
                used[j] = True
                corr_par ^= p
        return corr_par


rng = np.random.default_rng(2026)
ps = [0.015, 0.03, 0.045, 0.06, 0.075, 0.09, 0.105, 0.12, 0.14]
distances = [3, 5, 7]
SHOTS = 400_000

results = {"ps": ps, "shots_per_point": SHOTS, "logical_err": {}, "greedy_fraction_d7": {}}

for d in distances:
    H, dist, parity, LEFT, RIGHT = build_rotated_surface_code(d)
    col0_indices = [r * d for r in range(d)]
    n_q = d * d
    weights = 1 << np.arange(H.shape[0], dtype=np.int64)
    decoded = {}  # syndrome -> correction parity, shared by all noise levels
    errs = []
    for p in ps:
        fails = greedy = 0
        for start in range(0, SHOTS, 50_000):
            samples = (rng.random((min(50_000, SHOTS - start), n_q)) < p).astype(np.uint8)
            keys = ((samples @ H.T) & 1).astype(np.int64) @ weights
            err_parities = np.sum(samples[:, col0_indices], axis=1) & 1
            unique, inverse = np.unique(keys, return_inverse=True)
            corr = np.zeros(len(unique), dtype=np.int64)
            n_def = np.zeros(len(unique), dtype=np.int64)
            for k, key in enumerate(unique.tolist()):
                defects = [i for i in range(H.shape[0]) if (key >> i) & 1]
                n_def[k] = len(defects)
                if key not in decoded:
                    decoded[key] = decode_mwpm_exact(defects, dist, parity, LEFT, RIGHT)
                corr[k] = decoded[key]
            fails += int(np.sum(err_parities.ravel() != corr[inverse.ravel()]))
            greedy += int(np.sum(n_def[inverse.ravel()] > 14))
        errs.append(round(fails / SHOTS, 5))
        if d == 7:
            results["greedy_fraction_d7"][str(p)] = round(greedy / SHOTS, 5)
    results["logical_err"][str(d)] = errs

# Error suppression factor Lambda = eps(d=3)/eps(d=5) and eps(d=5)/eps(d=7) at p = 0.03
e3 = results["logical_err"]["3"][1]
e5 = results["logical_err"]["5"][1]
e7 = results["logical_err"]["7"][1]
results["suppression_at_p_0_03"] = {
    "p": 0.03,
    "eps_d3": e3,
    "eps_d5": e5,
    "eps_d7": e7,
    "Lambda_3_to_5": round(e3 / max(e5, 1e-6), 2),
    "Lambda_5_to_7": round(e5 / max(e7, 1e-6), 2),
}

if len(sys.argv) > 1:  # optional: python3 surface_code_sim.py surface_code_results.json
    with open(sys.argv[1], "w") as f:
        json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))

# Checks that can fail
d3, d5, d7 = (results["logical_err"][k] for k in ("3", "5", "7"))
assert all(d3[i] > d5[i] > d7[i] for i in range(4)), "below threshold, larger codes must do better"
assert d7[-1] > d5[-1] > d3[-1], "above threshold, larger codes must do worse"
assert 4.5 < d3[1] / d7[1] < 6.0, "d=3 to d=7 suppression at p = 3%"
page = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "labs", "surface_code_lab.html"), encoding="utf-8").read()
for name, values in (("d3", d3), ("d5", d5), ("d7", d7)):
    typed = [float(x) for x in re.search(name + r": \[([^\]]*)\]", page).group(1).split(",")]
    assert np.allclose(typed, values, atol=1e-5), f"page data {name} differs from this run"
print("Lab #07 checks passed")

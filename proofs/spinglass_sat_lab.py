#!/usr/bin/env python3
"""
Lab #58: Spin glasses, frustration and the random 3-SAT transition
===================================================================
Numerical experiments (not proofs):
  1. 2D Edwards-Anderson +-J magnet: a square is frustrated iff the product of its bonds is -1.
     Gauge transformations leave every such product unchanged (an identity). This model is
     believed to have no spin-glass phase above zero temperature.
  2. Sherrington-Kirkpatrick (all-to-all) magnet with N = 16, enumerated exactly. It has many
     one-flip-stable states, but at this size they are NOT more ultrametric than random states,
     so nothing here shows Parisi's replica symmetry breaking (an infinite-size statement).
  3. Complete DPLL search on random 3-SAT with N = 44, 40 formulas per ratio: P(SAT) falls
     and the mean number of search nodes peaks near the large-size threshold (about 4.27),
     by a modest factor at this size.
"""

import math
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np


def verify_2d_frustration_and_gauge():
    rng = np.random.default_rng(58)
    L = 24
    Jh = rng.choice([-1, 1], size=(L, L)).astype(np.int8)
    Jv = rng.choice([-1, 1], size=(L, L)).astype(np.int8)

    def plaquette_signs(jh, jv):
        return jh * np.roll(jv, -1, axis=1) * np.roll(jh, -1, axis=0) * jv

    P0 = plaquette_signs(Jh, Jv)
    frust_frac = float(np.mean(P0 == -1))

    # Apply 1000 random local Z_2 gauge transformations (flipping spin i flips all 4 incident bonds)
    g = rng.choice([-1, 1], size=(L, L)).astype(np.int8)
    Jh_g = Jh * g * np.roll(g, -1, axis=1)
    Jv_g = Jv * g * np.roll(g, -1, axis=0)
    P1 = plaquette_signs(Jh_g, Jv_g)
    gauge_violations = int(np.sum(P0 != P1))

    # Simulated annealing energy of frustrated EA vs unfrustrated Ising (exact E/N = -2.000)
    spins = rng.choice([-1, 1], size=(L, L)).astype(np.int8)
    for step in range(40):
        T = 2.5 * (0.12 / 2.5) ** (step / 39.0)
        for _ in range(L * L):
            r = int(rng.integers(0, L))
            c = int(rng.integers(0, L))
            h_loc = (
                Jh[r, c] * spins[r, (c + 1) % L]
                + Jh[r, (c - 1) % L] * spins[r, (c - 1) % L]
                + Jv[r, c] * spins[(r + 1) % L, c]
                + Jv[(r - 1) % L, c] * spins[(r - 1) % L, c]
            )
            dE = 2.0 * spins[r, c] * h_loc
            if dE <= 0 or rng.random() < math.exp(-dE / T):
                spins[r, c] = -spins[r, c]
    E_ea = -float(np.sum(Jh * spins * np.roll(spins, -1, axis=1) + Jv * spins * np.roll(spins, -1, axis=0))) / (L * L)

    print(f"[1] 2D Edwards-Anderson (+-J) Spin Glass ({L}x{L} torus):")
    print(f"  Frustrated plaquettes (prod J = -1): {100*frust_frac:.2f}% (exact theory 50.0%)")
    print(f"  Squares changed by a gauge transformation: {gauge_violations}/{L*L} (an identity)")
    results = {"frust": frust_frac, "violations": gauge_violations}
    print(f"  Annealed ground energy E/N = {E_ea:.4f} (vs unfrustrated Ising -2.0000; literature 2D +-J ground state about -1.40)")
    results["E"] = E_ea
    return results


def verify_sk_exact_valleys():
    """Exact enumeration of all 2^15 = 32,768 spin states (fixing s_0 = +1 by Z_2 symmetry) for N = 16 SK glass."""
    rng = np.random.default_rng(2021)
    N = 16
    J = rng.normal(size=(N, N)) / math.sqrt(N)
    J = np.triu(J, 1)
    J = J + J.T

    # Vectorized evaluation of all 2^(N-1) = 32,768 states with s_0 = +1
    idx = np.arange(1 << (N - 1), dtype=np.uint32)
    bits = ((idx[:, None] >> np.arange(N - 1, dtype=np.uint32)) & 1).astype(np.int8)
    S = np.empty((len(idx), N), dtype=np.float64)
    S[:, 0] = 1.0
    S[:, 1:] = 2.0 * bits - 1.0

    # E(s) = -0.5 * s^T J s
    H_fields = S @ J
    E = -0.5 * np.sum(S * H_fields, axis=1)
    e_min = float(np.min(E))

    # Identify exact local minima (1-spin-flip stable valleys: s_i * h_i >= 0 for ALL i!)
    is_valley = np.all((S * H_fields) >= -1e-12, axis=1)
    valley_idx = np.where(is_valley)[0]
    n_valleys = len(valley_idx)

    # Low-lying valleys (within 15% of ground energy) -> check pairwise overlaps & ultrametricity
    low_v = valley_idx[np.argsort(E[valley_idx])[:min(24, n_valleys)]]
    Sv = S[low_v]
    Q = (Sv @ Sv.T) / N  # overlap matrix in [-1, 1]
    # Ultrametric distance d_ab = 1 - |q_ab|; check triangle inequality excess d_max - d_mid
    tri_diffs = []
    m = len(low_v)
    for a in range(m):
        for b in range(a + 1, m):
            for c in range(b + 1, m):
                ds = sorted([1.0 - abs(Q[a, b]), 1.0 - abs(Q[b, c]), 1.0 - abs(Q[a, c])])
                # Exact ultrametric => two largest distances are equal: ds[2] - ds[1] == 0!
                tri_diffs.append(ds[2] - ds[1])

    # Compare against random uniform states of same size
    rand_S = S[rng.choice(len(S), size=m, replace=False)]
    Qr = (rand_S @ rand_S.T) / N
    rand_diffs = []
    for a in range(m):
        for b in range(a + 1, m):
            for c in range(b + 1, m):
                ds = sorted([1.0 - abs(Qr[a, b]), 1.0 - abs(Qr[b, c]), 1.0 - abs(Qr[a, c])])
                rand_diffs.append(ds[2] - ds[1])

    off_q = np.abs(Q[np.triu_indices(m, k=1)])
    print(f"\n[2] Exact Sherrington-Kirkpatrick (SK) Spin Glass Enumeration (N = {N}, {len(S):,} states):")
    print(f"  Exact global ground energy E_min / N = {e_min / N:.5f} (Parisi infinite-N limit = -0.76317)")
    print(f"  1-spin-flip stable metastable valleys = {n_valleys} (counted with s_0 = +1; a ferromagnet has 1)")
    print(f"  Low-valley |q_ab| spread: min={off_q.min():.3f}, mean={off_q.mean():.3f}, max={off_q.max():.3f} (a 16-spin sample: no conclusion about RSB)")
    print(f"  Mean ultrametric gap (d_max - d_mid): valleys = {np.mean(tri_diffs):.4f} vs random = {np.mean(rand_diffs):.4f}")
    print("  A larger gap means LESS ultrametric: these valleys show no ultrametric structure.")
    return {"valleys": n_valleys, "gap_valleys": float(np.mean(tri_diffs)), "gap_random": float(np.mean(rand_diffs))}


# ----------------------------------------------------------------------
# [3] Fast Exact DPLL Solver for Random 3-SAT Phase Transition
# ----------------------------------------------------------------------
def dpll_solve(clauses, n_vars):
    """Exact DPLL with unit propagation & most-constrained variable branching; returns (sat, nodes)."""
    nodes = [0]

    def solve(cl_list, assign):
        nodes[0] += 1
        # Unit propagation loop
        changed = True
        while changed:
            changed = False
            new_cl = []
            for cl in cl_list:
                sat = False
                unassigned = []
                for lit in cl:
                    v = abs(lit)
                    if v in assign:
                        if (lit > 0 and assign[v]) or (lit < 0 and not assign[v]):
                            sat = True
                            break
                    else:
                        unassigned.append(lit)
                if sat:
                    continue
                if not unassigned:
                    return False
                if len(unassigned) == 1:
                    u = unassigned[0]
                    assign[abs(u)] = (u > 0)
                    changed = True
                else:
                    new_cl.append(unassigned)
            cl_list = new_cl
            if not cl_list:
                return True

        # Branch on variable occurring in shortest clause (MOM heuristic)
        min_len = min(len(c) for c in cl_list)
        counts = {}
        for c in cl_list:
            if len(c) == min_len:
                for lit in c:
                    v = abs(lit)
                    counts[v] = counts.get(v, 0) + 1
        var = max(counts, key=counts.get)

        a1 = assign.copy()
        a1[var] = True
        if solve(cl_list, a1):
            return True
        a2 = assign.copy()
        a2[var] = False
        return solve(cl_list, a2)

    ok = solve(clauses, {})
    return ok, nodes[0]


def verify_random_3sat():
    rng = np.random.default_rng(4267)
    N = 44
    trials = 40
    table = {}
    print(f"\n[3] Exact DPLL Random 3-SAT Phase Transition (N = {N} vars, {trials} formulas/alpha, alpha_c ~ 4.267):")
    print(f"  {'alpha=M/N':>9} | {'P(SAT)':>8} | {'Mean DPLL Nodes':>15} | {'90th Pct Nodes':>14}")
    for alpha in [2.0, 3.0, 3.75, 4.10, 4.30, 4.55, 5.0, 6.0]:
        M = int(round(alpha * N))
        sat_cnt = 0
        node_counts = []
        for _ in range(trials):
            clauses = []
            for _ in range(M):
                vs = rng.choice(N, size=3, replace=False) + 1
                sgns = rng.choice([-1, 1], size=3)
                clauses.append([int(vs[0] * sgns[0]), int(vs[1] * sgns[1]), int(vs[2] * sgns[2])])
            ok, nd = dpll_solve(clauses, N)
            if ok:
                sat_cnt += 1
            node_counts.append(nd)
        p_sat = 100.0 * sat_cnt / trials
        table[alpha] = (p_sat, float(np.mean(node_counts)))
        print(
            f"  {alpha:9.2f} | {p_sat:7.1f}% | {float(np.mean(node_counts)):15.2f} | "
            f"{float(np.percentile(node_counts, 90)):14.1f}"
        )


    peak = max(table, key=lambda k: table[k][1])
    ratio = table[peak][1] / table[2.0][1]
    print(f"  Mean nodes peak at alpha = {peak}: {ratio:.1f}x the value at alpha = 2.0")
    return {"table": table, "peak": peak, "ratio": ratio}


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
let seed = 58;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root') } };
const end = src.lastIndexOf('})();');
const names = ['plaquettes', 'applyZ2GaugeTransform', 'makeRandom3SAT', 'dpllSolve', 'switchTab', 'sweepData'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const out = { gauge: [], dpll: [] };
for (let t = 0; t < 20; t++) { const before = x.plaquettes(); x.applyZ2GaugeTransform(); out.gauge.push(x.plaquettes().filter((p, i) => p !== before[i]).length); }
for (let t = 0; t < 400; t++) {
  const n = 10, m = 20 + (t % 40), f = x.makeRandom3SAT(n, m);
  out.dpll.push([f, x.dpllSolve(f, n).sat]);
}
x.switchTab('sat');
out.sweep = x.sweepData.map(d => [d.alpha, d.pSat, d.meanNodes]);
out.peakLine = el('peakLine').textContent;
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


def satisfiable(formula, n):
    bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(bool)
    ok = np.ones(1 << n, dtype=bool)
    for clause in formula:
        ok &= np.any([bits[:, abs(l) - 1] == (l > 0) for l in clause], axis=0)
    return bool(ok.any())


def check(glass, sk, sat):
    assert glass["violations"] == 0 and 0.45 < glass["frust"] < 0.55 and -1.45 < glass["E"] < -1.2
    assert sk["valleys"] == 19
    assert sk["gap_valleys"] > sk["gap_random"]            # valleys are less ultrametric than random states
    t = sat["table"]
    assert t[2.0][0] == 100 and t[6.0][0] < 5 and 3.75 <= sat["peak"] <= 5.0 and 1.5 < sat["ratio"] < 3.5, sat["ratio"]

    page, got = run_page("spinglass_sat_viz.html")
    for gone in ("RSB &amp;", "RSB valley", "Irreducible conflict", "NP-HARD PEAK", "explode", "backtracks"):
        assert gone not in page, gone
    if got is None:
        return
    assert got["gauge"] == [0] * 20
    wrong = [i for i, (f, ans) in enumerate(got["dpll"]) if satisfiable(f, 10) != ans]
    assert not wrong and 40 < sum(a for _, a in got["dpll"]) < 360, wrong[:5]   # the page's solver is correct
    assert got["sweep"][0][1] == 1 and got["sweep"][-1][1] == 0 and got["peakLine"].startswith("This sweep")
    print({"page_dpll_checked": len(got["dpll"]), "page_peak": got["peakLine"]})


if __name__ == "__main__":
    print("=" * 78)
    print("LAB #58: SPIN GLASSES, FRUSTRATION & RANDOM 3-SAT")
    print("=" * 78)
    check(verify_2d_frustration_and_gauge(), verify_sk_exact_valleys(), verify_random_3sat())
    print("Lab #58 checks passed")

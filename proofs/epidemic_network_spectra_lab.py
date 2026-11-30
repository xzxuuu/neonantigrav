#!/usr/bin/env python3
"""
============================================================================
LAB #88 — EPIDEMIC PERCOLATION, R_0 THRESHOLDS & CONTACT-NETWORK SPECTRA ⊙
============================================================================
Checks what the lab page and its card state:

  [1] Well-mixed SIR: I + S - ln(S)/R0 is constant (RK4 drift < 1e-11), the run
      ends at the root of R = 1 - S0 exp(-R0 R); R0 = 2.5 gives about 89.3%.
  [2] One seeded N=120 trio of graphs: λ_max(BA) > ER > WS, and removing the top
      15% by degree cuts λ_max(BA) far more than removing 15% at random.
  [3] One seeded Watts-Strogatz graph at 5% rewiring (the page averages 20 graphs:
      path about 49% of the ring's, clustering about 87%).
  [4] The page's own code: its λ_max, path length and clustering against numpy and
      BFS on the same graphs; its outbreak test; its 20-graph means; its SIR drift.

1/λ_max as an epidemic threshold is a mean-field approximation and is not proved
or tested as a threshold here.  Nothing here is fitted to real epidemics.
"""

import collections
import math
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np


# ============================================================================
# [1] KERMACK–MCKENDRICK SIR INVARIANT, FINAL SIZE & HERD IMMUNITY
# ============================================================================
def verify_sir_exact():
    R0 = 2.5
    gamma = 0.25
    beta = R0 * gamma
    S, I, R = 0.999, 0.001, 0.0
    S0 = S
    inv0 = I + S - (1.0 / R0) * math.log(S)

    def rhs(s, i):
        return -beta * s * i, beta * s * i - gamma * i

    dt = 0.02
    max_inv_err = 0.0
    for _ in range(6000):  # T = 120
        k1s, k1i = rhs(S, I)
        k2s, k2i = rhs(S + 0.5 * dt * k1s, I + 0.5 * dt * k1i)
        k3s, k3i = rhs(S + 0.5 * dt * k2s, I + 0.5 * dt * k2i)
        k4s, k4i = rhs(S + dt * k3s, I + dt * k3i)
        S += (dt / 6.0) * (k1s + 2.0 * k2s + 2.0 * k3s + k4s)
        I += (dt / 6.0) * (k1i + 2.0 * k2i + 2.0 * k3i + k4i)
        R = 1.0 - S - I
        inv = I + S - (1.0 / R0) * math.log(S)
        max_inv_err = max(max_inv_err, abs(inv - inv0))

    # Solve exact transcendental final-size equation R_inf = 1 - S0 * exp(-R0 * R_inf)
    r_exact = 0.8
    for _ in range(40):
        f = r_exact - (1.0 - S0 * math.exp(-R0 * r_exact))
        df = 1.0 - R0 * S0 * math.exp(-R0 * r_exact)
        r_exact -= f / df

    final_err = abs(R - r_exact)
    assert max_inv_err < 1e-11, f"SIR invariant drifted: {max_inv_err}"
    assert final_err < 1e-5, f"SIR final size mismatch: sim={R:.6f}, exact={r_exact:.6f}"
    p_herd = 1.0 - 1.0 / R0
    assert abs(p_herd - 0.60) < 1e-12

    return {
        "R0": R0,
        "max_inv_err": max_inv_err,
        "r_inf": r_exact,
        "final_err": final_err,
        "p_herd": p_herd,
    }


# ============================================================================
# [2] NETWORK GENERATORS, SPECTRAL THRESHOLD 1/λ_max & HUB VACCINATION
# ============================================================================
def build_watts_strogatz(N: int, k: int, p: float, rng) -> np.ndarray:
    A = np.zeros((N, N), dtype=float)
    half = k // 2
    for i in range(N):
        for d in range(1, half + 1):
            j = (i + d) % N
            A[i, j] = A[j, i] = 1.0
    for i in range(N):
        for d in range(1, half + 1):
            j = (i + d) % N
            if rng.random() < p:
                candidates = [u for u in range(N) if u != i and A[i, u] == 0]
                if candidates:
                    new_j = int(rng.choice(candidates))
                    A[i, j] = A[j, i] = 0.0
                    A[i, new_j] = A[new_j, i] = 1.0
    return A


def build_erdos_renyi(N: int, mean_k: float, rng) -> np.ndarray:
    p = mean_k / (N - 1)
    A = np.zeros((N, N), dtype=float)
    for i in range(N):
        for j in range(i + 1, N):
            if rng.random() < p:
                A[i, j] = A[j, i] = 1.0
    return A


def build_barabasi_albert(N: int, m: int, rng) -> np.ndarray:
    A = np.zeros((N, N), dtype=float)
    m0 = m + 1
    for i in range(m0):
        for j in range(i + 1, m0):
            A[i, j] = A[j, i] = 1.0
    deg = A.sum(axis=1)
    for new_node in range(m0, N):
        probs = deg[:new_node] / np.sum(deg[:new_node])
        targets = rng.choice(new_node, size=m, replace=False, p=probs)
        for t in targets:
            A[new_node, t] = A[t, new_node] = 1.0
            deg[new_node] += 1.0
            deg[t] += 1.0
    return A


def spectral_radius(A: np.ndarray) -> float:
    return float(np.max(np.linalg.eigvalsh(A)))


def bond_percolation_tc(A: np.ndarray) -> float:
    deg = A.sum(axis=1)
    k1 = float(np.mean(deg))
    k2 = float(np.mean(deg * deg))
    return k1 / max(1e-9, k2 - k1)


def verify_network_spectra_and_vaccination():
    rng = np.random.default_rng(88)
    N = 120
    A_ws = build_watts_strogatz(N, k=6, p=0.08, rng=rng)
    A_er = build_erdos_renyi(N, mean_k=6.0, rng=rng)
    A_ba = build_barabasi_albert(N, m=3, rng=rng)

    l_ws = spectral_radius(A_ws)
    l_er = spectral_radius(A_er)
    l_ba = spectral_radius(A_ba)
    tc_ws = bond_percolation_tc(A_ws)
    tc_er = bond_percolation_tc(A_er)
    tc_ba = bond_percolation_tc(A_ba)

    assert l_ba > l_er > l_ws, f"Expected λ_max(BA) > ER > WS, got {l_ba:.2f}, {l_er:.2f}, {l_ws:.2f}"
    assert tc_ba < tc_er < tc_ws, f"Expected T_c(BA) < ER < WS, got {tc_ba:.3f}, {tc_er:.3f}, {tc_ws:.3f}"

    # Targeted 15% Hub Vaccination vs 15% Random Vaccination on Scale-Free BA network!
    n_vacc = int(0.15 * N)
    deg_ba = A_ba.sum(axis=1)
    top_hubs = np.argsort(-deg_ba)[:n_vacc]
    A_hub_v = A_ba.copy()
    A_hub_v[top_hubs, :] = 0.0
    A_hub_v[:, top_hubs] = 0.0
    l_hub_v = spectral_radius(A_hub_v)
    hub_drop_pct = 100.0 * (1.0 - l_hub_v / l_ba)

    # Average 20 random 15% vaccinations
    rand_drops = []
    for _ in range(20):
        r_nodes = rng.choice(N, size=n_vacc, replace=False)
        A_rv = A_ba.copy()
        A_rv[r_nodes, :] = 0.0
        A_rv[:, r_nodes] = 0.0
        rand_drops.append(100.0 * (1.0 - spectral_radius(A_rv) / l_ba))
    rand_drop_pct = float(np.mean(rand_drops))

    assert hub_drop_pct > 50.0, f"Hub vaccination should cut λ_max by >50%, got {hub_drop_pct:.1f}%"
    assert hub_drop_pct > 2.5 * rand_drop_pct, f"Hub drop ({hub_drop_pct:.1f}%) should crush random ({rand_drop_pct:.1f}%)"

    return {
        "l_ws": l_ws, "l_er": l_er, "l_ba": l_ba,
        "tc_ws": tc_ws, "tc_er": tc_er, "tc_ba": tc_ba,
        "l_hub_v": l_hub_v,
        "hub_drop_pct": hub_drop_pct,
        "rand_drop_pct": rand_drop_pct,
        "max_deg_ba": int(np.max(deg_ba)),
    }


# ============================================================================
# [3] WATTS–STROGATZ (1998) SMALL-WORLD TRANSITION: L(p) VS C(p)
# ============================================================================
def avg_path_and_clustering(A: np.ndarray) -> tuple[float, float]:
    N = A.shape[0]
    adj = [np.where(A[i] > 0)[0].tolist() for i in range(N)]
    # Average shortest path via BFS
    total_d, pairs = 0, 0
    for s in range(N):
        dist = [-1] * N
        dist[s] = 0
        q = collections.deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    q.append(v)
        for t in range(s + 1, N):
            if dist[t] > 0:
                total_d += dist[t]
                pairs += 1
    L_avg = total_d / max(1, pairs)

    # Local clustering coefficient C_i = 2 * triangles_i / (k_i (k_i - 1))
    c_vals = []
    for i in range(N):
        nb = adj[i]
        ki = len(nb)
        if ki < 2:
            c_vals.append(0.0)
            continue
        tri = 0
        for a_idx in range(ki):
            u = nb[a_idx]
            for b_idx in range(a_idx + 1, ki):
                if A[u, nb[b_idx]] > 0:
                    tri += 1
        c_vals.append((2.0 * tri) / (ki * (ki - 1)))
    return L_avg, float(np.mean(c_vals))


def verify_small_world():
    rng = np.random.default_rng(188)
    N = 100
    A0 = build_watts_strogatz(N, k=6, p=0.0, rng=rng)
    L0, C0 = avg_path_and_clustering(A0)
    A05 = build_watts_strogatz(N, k=6, p=0.05, rng=rng)
    L05, C05 = avg_path_and_clustering(A05)
    A1 = build_watts_strogatz(N, k=6, p=1.0, rng=rng)
    L1, C1 = avg_path_and_clustering(A1)

    l_ratio_05 = L05 / L0
    c_ratio_05 = C05 / C0
    assert l_ratio_05 < 0.48, f"Expected >52% path collapse at p=0.05, got L/L0={l_ratio_05:.3f}"
    assert c_ratio_05 > 0.72, f"Expected >72% clustering retained at p=0.05, got C/C0={c_ratio_05:.3f}"
    assert C1 / C0 < 0.20

    return {
        "L0": L0, "C0": C0,
        "L05": L05, "C05": C05,
        "l_ratio_05": l_ratio_05,
        "c_ratio_05": c_ratio_05,
        "L1": L1, "C1": C1,
    }


PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : p === 'createImageData' ? (w, h) => ({ data: new Uint8ClampedArray(4 * w * h) })
  : () => ({ addColorStop() {} }), set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, dataset: {}, textContent: '', innerHTML: '', value: '', width: 600, height: 400,
  classList: { toggle() {}, add() {}, remove() {}, contains: () => false }, getContext: () => ctx, getBoundingClientRect: () => ({ left: 0, top: 0, width: 600, height: 400 }),
  addEventListener() {}, appendChild() {}, setPointerCapture() {}, getAttribute: () => null, setAttribute() {} });
for (const m of html.matchAll(/<input[^>]*>/g)) { const i = m[0].match(/id="([^"]+)"/), v = m[0].match(/value="([^"]*)"/); if (i && v) el(i[1]).value = v[1]; }
let seed = 4242;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root'), body: el('_body') } };
const end = src.lastIndexOf('})();');
const names = ['seeded', 'wsGraph', 'baGraph', 'erGraph', 'lambdaMax', 'pathAndClustering', 'ntTopo', 'buildNetwork', 'ntLamOrig', 'ntLamMax', 'ntAdj', 'runTrials', 'vaccinateTopHubs', 'ntBeta', 'ntGam', 'smallWorldData', 'srR0', 'srPvPct', 'drawSIR', 'srLast', 'solveFinalSize'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const edges = g => g.flatMap((s, i) => [...s].filter(j => j > i).map(j => [i, j]));
const samples = [x.wsGraph(100, 0.05, x.seeded(11)), x.baGraph(120, x.seeded(12)), x.erGraph(120, x.seeded(13))]
  .map(g => ({ n: g.length, edges: edges(g), lam: x.lambdaMax(g), path: x.pathAndClustering(g) }));
const outbreaks = {};
for (const tp of ['ba', 'er']) {
  x.ntTopo = tp; x.buildNetwork(tp);
  const orig = x.ntLamOrig, adj = x.ntAdj.flatMap((s, i) => s.filter(j => j > i).map(j => [i, j]));
  const t = x.runTrials(600);
  x.vaccinateTopHubs();
  outbreaks[tp] = { orig, adj, after: x.ntLamMax, est: x.ntBeta / (x.ntGam * 0.25) * x.ntLamMax, ...t };
}
x.srR0 = 2.5; x.srPvPct = 0; x.drawSIR();
console.log(JSON.stringify({ samples, outbreaks, sw: x.smallWorldData(), sir: x.srLast, final: x.solveFinalSize(2.5, 1) }));
"""


def run_page(name):
    node = shutil.which("node")
    path = Path(__file__).resolve().parent.parent / "labs" / name
    if not node:
        print("node not found: page code not run")
        return path.read_text(), None
    done = subprocess.run([node, "-e", PAGE_DRIVER, str(path)], capture_output=True, text=True, check=True)
    return path.read_text(), json.loads(done.stdout)
def verify_page():
    html, got = run_page("epidemic_network_spectra_viz.html")
    for old in ("3.10e", "OR INFECT", "dropping R_eff below", "Verified", "val: 9.49", "L: 0.421"):
        assert old not in html, f"withdrawn text still on page: {old}"
    assert 'id="labAbout"' in html
    if got is None:
        return None
    for g in got["samples"]:
        A = np.zeros((g["n"], g["n"]))
        for u, v in g["edges"]:
            A[u, v] = A[v, u] = 1.0
        assert abs(spectral_radius(A) - g["lam"]) < 1e-6, (spectral_radius(A), g["lam"])
        L, C = avg_path_and_clustering(A)
        assert abs(L - g["path"]["L"]) < 1e-9 and abs(C - g["path"]["C"]) < 1e-9
    for name, o in got["outbreaks"].items():
        A = np.zeros((60, 60))
        for u, v in o["adj"]:
            A[u, v] = A[v, u] = 1.0
        assert abs(spectral_radius(A) - o["orig"]) < 1e-6, (name, spectral_radius(A), o["orig"])
        assert o["hubs"] < o["random"] < o["none"], (name, o)
    ba, er = got["outbreaks"]["ba"], got["outbreaks"]["er"]
    # hub targeting matters much more where there are hubs
    assert ba["random"] - ba["hubs"] > 2 * (er["random"] - er["hubs"]), (ba, er)
    # and at the starting sliders the estimate stays above 1 even after hub vaccination
    assert ba["est"] > 1, ba["est"]
    lam = got["sw"]["lam"]
    assert lam["ba"] > lam["er"] > lam["ws"]
    hub, rand = 1 - lam["baHub"] / lam["ba"], 1 - lam["baRand"] / lam["ba"]
    assert 0.6 < hub < 0.72 and 0.1 < rand < 0.22, (hub, rand)
    at5 = got["sw"]["curve"][3]
    assert at5["p"] == 0.05 and 0.45 < at5["L"] < 0.55 and 0.82 < at5["C"] < 0.92, at5
    assert got["sir"]["drift"] < 1e-8 and abs(got["final"] - 0.8926) < 1e-3
    got["hub"], got["rand"] = hub, rand
    return got


def main():
    print("=" * 78)
    print("LAB #88 — EPIDEMIC PERCOLATION, R_0 THRESHOLDS & NETWORK SPECTRA ⊙")
    print("=" * 78)

    sr = verify_sir_exact()
    print("\n[1] Kermack–McKendrick SIR Exact First Integral & Herd Immunity:")
    print(f"    First Integral Drift        = {sr['max_inv_err']:.2e} ")
    print(f"    Final Size R_∞ (R₀=2.5)     = {100*sr['r_inf']:.2f}% (RK4 err {sr['final_err']:.2e}) | Herd p_c = {100*sr['p_herd']:.1f}% ✓")

    ns = verify_network_spectra_and_vaccination()
    print("\n[2] Contact-Network Spectra (N=120, <k>≈6) & Targeted Hub Vaccination:")
    print(f"    Spectral Radius λ_max(A)    = WS {ns['l_ws']:.2f} < ER {ns['l_er']:.2f} << BA Scale-Free {ns['l_ba']:.2f} (max deg {ns['max_deg_ba']})")
    print(f"    SIS Threshold τ_c = 1/λ_max = WS {1/ns['l_ws']:.3f} > ER {1/ns['l_er']:.3f} >> BA {1/ns['l_ba']:.3f} (one finite graph each) ✓")
    print(f"    Bond Percolation T_c        = WS {ns['tc_ws']:.3f} > ER {ns['tc_er']:.3f} >> BA {ns['tc_ba']:.3f} ✓")
    print(f"    15% Vaccination λ_max Drop  = Targeted Hubs −{ns['hub_drop_pct']:.1f}% vs Random −{ns['rand_drop_pct']:.1f}% (one graph) ✓")

    sw = verify_small_world()
    print("\n[3] Watts–Strogatz (1998) Small-World Phase Transition (N=100, k=6):")
    print(f"    Ring (p=0.00) -> 5% Rewire  = L: {sw['L0']:.2f} -> {sw['L05']:.2f} ({100*sw['l_ratio_05']:.1f}%) | C: {sw['C0']:.3f} -> {sw['C05']:.3f} ({100*sw['c_ratio_05']:.1f}%!) ✓")
    print(f"    Random Graph (p=1.00)       = L: {sw['L1']:.2f} | C: {sw['C1']:.3f} ✓")

    pg = verify_page()
    if pg:
        b, e = pg["outbreaks"]["ba"], pg["outbreaks"]["er"]
        print("\n[4] Page code:")
        print(f"    20-graph λ_max              = {({k: round(v, 2) for k, v in pg['sw']['lam'].items()})}")
        print(f"    hub / random removal        = -{100*pg['hub']:.0f}% / -{100*pg['rand']:.0f}%")
        print(f"    outbreaks BA none/rand/hub  = {b['none']:.2f} / {b['random']:.2f} / {b['hubs']:.2f}   (estimate after hubs {b['est']:.2f})")
        print(f"    outbreaks ER none/rand/hub  = {e['none']:.2f} / {e['random']:.2f} / {e['hubs']:.2f}")

    print("\nALL LAB #88 CHECKS PASSED ✓")


if __name__ == "__main__":
    main()

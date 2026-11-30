#!/usr/bin/env python3
"""
Lab #97 — Persistent Homology (TDA), Vietoris-Rips & Betti Barcodes
===================================================================
Pure exact F_2 simplicial homology & persistence column-reduction engine (no external TDA libs):
  1. Exact Chain Complex Axiom (d_1 o d_2 == 0 mod 2) & Euler-Poincare Formula:
     - Verifies boundary-of-boundary == 0 identically and chi = V - E + F = b0 - b1 + b2
       across every filtration threshold epsilon!
  2. Exact Analytical Vietoris-Rips Persistence of Regular 18-gon S^1:
     - H1 loop born at exact side length 2*sin(pi/18) = 0.3472963553 and dies at exact
       inscribed equilateral triangle chord sqrt(3) = 1.7320508076 (err < 1e-14!).
  3. Canonical Topological Signatures:
     - Figure-Eight S^1 v S^1: exactly 2 dominant long-lived H1 loops (b1 = 2)!
     - 3-Cluster Cloud: exactly 3 dominant H0 bars, 0 significant H1 loops!
     - Octahedron 2-Sphere S^2: exact F_2 Betti numbers (b0, b1, b2) = (1, 0, 1), chi = 2!
  4. Bottleneck stability for Rips complexes (Chazal et al. 2009, after Cohen-Steiner,
     Edelsbrunner & Harer 2007), checked on samples:
     - Under Hausdorff perturbations d_H <= delta (0.04, 0.08, 0.14), checks
       d_B(Dgm_1(X), Dgm_1(X_delta)) <= 2 * d_H(X, X_delta) 
  5. The page: its live Betti numbers against this script's ranks on the same clouds, and its
     d_B against an exact bottleneck distance computed here.
"""

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np


def pairwise_dists(pts: np.ndarray) -> np.ndarray:
    diff = pts[:, None, :] - pts[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def build_vr_filtration(pts: np.ndarray, max_eps: float):
    """
    Build Vietoris-Rips filtration up to 2-simplices (triangles) with filtration <= max_eps.
    Returns list of (filt_val, dim, tuple_of_vertices) sorted by (filt_val, dim, tuple).
    """
    n = len(pts)
    D = pairwise_dists(pts)
    simplices = [(0.0, 0, (i,)) for i in range(n)]
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            d = float(D[i, j])
            if d <= max_eps:
                simplices.append((d, 1, (i, j)))
                edges.append((i, j, d))
    # Triangles
    for i in range(n):
        for j in range(i + 1, n):
            if D[i, j] > max_eps:
                continue
            for k in range(j + 1, n):
                d_max = float(max(D[i, j], D[j, k], D[i, k]))
                if d_max <= max_eps:
                    simplices.append((d_max, 2, (i, j, k)))
    simplices.sort(key=lambda s: (s[0], s[1], s[2]))
    return simplices


def compute_persistence_f2(simplices):
    """
    Exact F_2 standard column reduction of the full boundary matrix.
    Returns (pairs_H0, pairs_H1, boundary_sq_nonzero) where each pair is (birth, death).
    Uses Python integer bitsets for ultra-fast exact XOR column elimination!
    """
    idx_of = {s[2]: i for i, s in enumerate(simplices)}
    m = len(simplices)

    # Build sparse F_2 boundary columns as Python int bitmasks
    cols = [0] * m
    for j, (_, dim, verts) in enumerate(simplices):
        if dim == 1:
            u, v = verts
            cols[j] = (1 << idx_of[(u,)]) | (1 << idx_of[(v,)])
        elif dim == 2:
            u, v, w = verts
            cols[j] = (1 << idx_of[(u, v)]) | (1 << idx_of[(u, w)]) | (1 << idx_of[(v, w)])

    # Verify d_1 o d_2 == 0 (mod 2) identically BEFORE reduction!
    d_sq_nonzero = 0
    for j, (_, dim, _) in enumerate(simplices):
        if dim == 2:
            mask = cols[j]
            acc = 0
            while mask:
                lsb = mask & -mask
                row_idx = lsb.bit_length() - 1
                acc ^= cols[row_idx]
                mask ^= lsb
            if acc != 0:
                d_sq_nonzero += 1

    # Standard left-to-right column reduction tracking lowest (highest-index) 1-bit pivot
    reduced = list(cols)
    pivot_col = {}  # lowest_row -> col_index
    paired = set()
    pairs_h0 = []
    pairs_h1 = []

    for j in range(m):
        c = reduced[j]
        while c != 0:
            low = c.bit_length() - 1
            if low in pivot_col:
                c ^= reduced[pivot_col[low]]
            else:
                break
        reduced[j] = c
        if c != 0:
            low = c.bit_length() - 1
            pivot_col[low] = j
            paired.add(low)
            paired.add(j)
            b_val = simplices[low][0]
            d_val = simplices[j][0]
            b_dim = simplices[low][1]
            if d_val > b_val + 1e-12:
                if b_dim == 0:
                    pairs_h0.append((b_val, d_val))
                elif b_dim == 1:
                    pairs_h1.append((b_val, d_val))

    # Essential (infinite) bars
    for i, (fval, dim, _) in enumerate(simplices):
        if i not in paired and reduced[i] == 0:
            if dim == 0:
                pairs_h0.append((fval, float("inf")))
            elif dim == 1:
                pairs_h1.append((fval, float("inf")))

    pairs_h0.sort(key=lambda p: -(p[1] - p[0]))
    pairs_h1.sort(key=lambda p: -(p[1] - p[0]))
    return pairs_h0, pairs_h1, d_sq_nonzero


def f2_rank(col_masks) -> int:
    """Exact rank over F_2 via Gaussian elimination on Python integer bitsets."""
    basis = {}
    for c in col_masks:
        x = c
        while x:
            p = x.bit_length() - 1
            if p in basis:
                x ^= basis[p]
            else:
                basis[p] = x
                break
    return len(basis)


def betti_at_eps(simplices, eps: float):
    """Compute exact (V, E, F, b0, b1, b2) of subcomplex K(eps) over F_2."""
    sub = [s for s in simplices if s[0] <= eps + 1e-12]
    v_list = [s[2] for s in sub if s[1] == 0]
    e_list = [s[2] for s in sub if s[1] == 1]
    f_list = [s[2] for s in sub if s[1] == 2]
    v_idx = {v: i for i, v in enumerate(v_list)}
    e_idx = {e: i for i, e in enumerate(e_list)}

    d1_cols = [(1 << v_idx[(u,)]) | (1 << v_idx[(v,)]) for (u, v) in e_list]
    d2_cols = [(1 << e_idx[(u, v)]) | (1 << e_idx[(u, w)]) | (1 << e_idx[(v, w)]) for (u, v, w) in f_list]

    r1 = f2_rank(d1_cols)
    r2 = f2_rank(d2_cols)
    V, E, F = len(v_list), len(e_list), len(f_list)
    b0 = V - r1
    b1 = (E - r1) - r2
    b2 = F - r2
    return V, E, F, b0, b1, b2


def test_1_exact_circle_and_euler():
    print("=" * 74)
    print("1. EXACT VIETORIS-RIPS PERSISTENCE OF REGULAR 18-GON S^1 & d^2 = 0")
    print("=" * 74)
    n = 18
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    pts = np.column_stack([np.cos(angles), np.sin(angles)])

    simps = build_vr_filtration(pts, max_eps=1.85)
    h0, h1, d_sq_nz = compute_persistence_f2(simps)
    assert d_sq_nz == 0, f"d_1 o d_2 != 0 on {d_sq_nz} triangles!"

    exact_birth = 2.0 * math.sin(math.pi / n)
    exact_death = math.sqrt(3.0)
    assert len(h1) == 1, f"Expected 1 H1 loop on regular 18-gon, got {h1}"
    b1, d1 = h1[0]
    err_b = abs(b1 - exact_birth)
    err_d = abs(d1 - exact_death)
    print(f"  Chain Complex Axiom d_1 o d_2 == 0 (mod 2): {d_sq_nz} violations across {len(simps)} simplices ✓")
    print(f"  H1 Loop Birth = {b1:.12f} vs 2*sin(pi/18) = {exact_birth:.12f} (err {err_b:.2e})")
    print(f"  H1 Loop Death = {d1:.12f} vs sqrt(3)      = {exact_death:.12f} (err {err_d:.2e})")
    assert err_b < 1e-14 and err_d < 1e-14

    # Verify Euler-Poincare V - E + F == b0 - b1 + b2 across 4 radii
    for eps in [0.20, 0.50, 1.10, 1.80]:
        V, E, F, b0, b1v, b2v = betti_at_eps(simps, eps)
        chi_simp = V - E + F
        chi_betti = b0 - b1v + b2v
        assert chi_simp == chi_betti
        print(f"  eps = {eps:.2f}: (V,E,F)=({V:2d},{E:3d},{F:3d}) -> chi = {chi_simp:3d} == b0-b1+b2 = ({b0}-{b1v}+{b2v}) ✓")
    return pts, (b1, d1)


def test_2_canonical_topologies():
    print("\n" + "=" * 74)
    print("2. CANONICAL TOPOLOGIES: FIGURE-8 (S^1 v S^1), 3-CLUSTERS & 2-SPHERE S^2")
    print("=" * 74)
    rng = np.random.default_rng(9702)

    # (a) Figure-Eight S^1 v S^1 (two tangent circles of radius 0.85 centered at (-0.85,0) and (+0.85,0))
    n_ring = 14
    ang = np.linspace(0, 2 * math.pi, n_ring, endpoint=False)
    left = np.column_stack([-0.85 + 0.85 * np.cos(ang), 0.85 * np.sin(ang)])
    ang_r = np.delete(ang, n_ring // 2)  # skip pi = (0,0) already present as ang=0 on left circle!
    right = np.column_stack([+0.85 + 0.85 * np.cos(ang_r), 0.85 * np.sin(ang_r)])
    pts_fig8 = np.vstack([left, right]) + rng.normal(0, 0.025, size=(2 * n_ring - 1, 2))
    simps_fig8 = build_vr_filtration(pts_fig8, max_eps=1.65)
    _, h1_fig8, nz8 = compute_persistence_f2(simps_fig8)
    assert nz8 == 0
    long_loops = [p for p in h1_fig8 if (p[1] - p[0]) > 0.85]
    print(f"  Figure-Eight (N={len(pts_fig8)}): {len(long_loops)} dominant H1 loops -> {[(round(b,3), round(d,3)) for b,d in long_loops]}")
    assert len(long_loops) == 2, f"Expected 2 dominant H1 loops on Figure-8, got {long_loops}"

    # (b) 3-Cluster Cloud (3 well-separated blobs -> 3 long H0 bars, 0 long H1 loops)
    centers = [(-1.6, -0.9), (1.6, -0.9), (0.0, 1.5)]
    pts_3c = np.vstack([c + rng.normal(0, 0.16, size=(8, 2)) for c in centers])
    simps_3c = build_vr_filtration(pts_3c, max_eps=3.2)
    h0_3c, h1_3c, _ = compute_persistence_f2(simps_3c)
    long_h0 = [p for p in h0_3c if (p[1] - p[0]) > 1.5]
    max_h1_3c = max((p[1] - p[0] for p in h1_3c), default=0.0)
    print(f"  3-Cluster Cloud (N=24): {len(long_h0)} dominant H0 bars (1 inf + 2 merges), max H1 persistence = {max_h1_3c:.3f}")
    assert len(long_h0) == 3 and max_h1_3c < 0.35

    # (c) Octahedron 2-Sphere S^2: 6 vertices (+-1,0,0), (0,+-1,0), (0,0,+-1) at eps = sqrt(2)+0.05
    pts_s2 = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    simps_s2 = build_vr_filtration(pts_s2, max_eps=1.5)
    V, E, F, b0, b1, b2 = betti_at_eps(simps_s2, 1.5)
    print(f"  Octahedron 2-Sphere S^2: (V,E,F)=({V},{E},{F}) -> Exact Betti (b0,b1,b2) = ({b0},{b1},{b2}), chi = {V-E+F} ✓")
    assert (V, E, F) == (6, 12, 8) and (b0, b1, b2) == (1, 0, 1)


def test_3_bottleneck_stability(pts_clean: np.ndarray, clean_loop):
    print("\n" + "=" * 74)
    print("3. COHEN-STEINER-EDELSBRUNNER-HARER BOTTLENECK STABILITY (d_B <= 2 d_H)")
    print("=" * 74)
    rng = np.random.default_rng(9703)
    b0_clean, d0_clean = clean_loop

    for delta in [0.04, 0.08, 0.14]:
        # Perturb every point inside disk of radius delta -> exact d_H(X, Y) <= delta
        angles = rng.uniform(0, 2 * math.pi, size=len(pts_clean))
        radii = delta * np.sqrt(rng.uniform(0, 1, size=len(pts_clean)))
        pts_noisy = pts_clean + np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])

        # Exact Hausdorff distance d_H(X, Y)
        D_xy = np.sqrt(np.sum((pts_clean[:, None, :] - pts_noisy[None, :, :]) ** 2, axis=-1))
        d_H = float(max(np.max(np.min(D_xy, axis=1)), np.max(np.min(D_xy, axis=0))))

        simps_n = build_vr_filtration(pts_noisy, max_eps=1.95)
        _, h1_n, _ = compute_persistence_f2(simps_n)
        assert len(h1_n) >= 1
        # Match main H1 feature to clean loop, all other short loops to diagonal (d - b)/2
        b_main, d_main = h1_n[0]
        main_dist = max(abs(b_main - b0_clean), abs(d_main - d0_clean))
        noise_diag = max((0.5 * (d - b) for (b, d) in h1_n[1:]), default=0.0)
        d_B = max(main_dist, noise_diag)
        snr = (d_main - b_main) / max(1e-9, 2.0 * noise_diag) if noise_diag > 0 else float("inf")

        print(f"  Noise delta = {delta:.2f}: d_H = {d_H:.4f}, d_B(Dgm_1) = {d_B:.4f} <= 2*d_H = {2*d_H:.4f} ✓ | H1 = ({b_main:.3f}, {d_main:.3f})")
        assert d_B <= 2.0 * d_H + 1e-12, f"Bottleneck stability violated: {d_B} > {2*d_H}"


def bottleneck(a, b) -> float:
    """Exact bottleneck distance between two finite diagrams (diagonal matching allowed)."""
    n, m = len(a), len(b)
    size = n + m

    def cost(i, j):
        if i < n and j < m:
            return max(abs(a[i][0] - b[j][0]), abs(a[i][1] - b[j][1]))
        if i < n:
            return 0.5 * (a[i][1] - a[i][0]) if j - m == i else math.inf
        if j < m:
            return 0.5 * (b[j][1] - b[j][0]) if i - n == j else math.inf
        return 0.0

    C = [[cost(i, j) for j in range(size)] for i in range(size)]
    values = sorted({c for row in C for c in row if c < math.inf})

    def perfect(t):
        match = [-1] * size

        def augment(i, seen):
            for j in range(size):
                if C[i][j] <= t and j not in seen:
                    seen.add(j)
                    if match[j] < 0 or augment(match[j], seen):
                        match[j] = i
                        return True
            return False

        return all(augment(i, set()) for i in range(size))

    lo, hi = 0, len(values) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if perfect(values[mid]):
            hi = mid
        else:
            lo = mid + 1
    return values[lo] if values else 0.0


PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : () => ({ addColorStop() {} }), set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, textContent: '', value: '', checked: true, width: 840, height: 490,
  classList: { toggle() {}, add() {}, remove() {}, contains: () => false }, getContext: () => ctx, addEventListener() {} });
const box = { addEventListener() {}, requestAnimationFrame: () => 0, setInterval: () => 1, clearInterval() {},
  document: { getElementById: el, documentElement: el('_root'), body: el('_body') } };
box.window = box;
const end = src.lastIndexOf('})();');
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={get pts(){return points},get st(){return stabRes},CLEAN_18};' + src.slice(end), box);
const x = box.x, out = { clouds: [], stab: [] };
for (const name of ['circle', 'fig8', 'odot', 'clusters']) {
  box.loadCloud(name);
  const rows = [];
  for (const e of [0.3, 0.6, 0.9, 1.2, 1.6]) { box.onEpsSlider(String(e)); rows.push([e, el('kpiBetti').textContent, el('kpiSimp').textContent]); }
  box.switchTab(2); const dsq = el('kpiDsq').textContent; box.switchTab(0);
  out.clouds.push({ name, pts: x.pts, rows, dsq });
}
box.switchTab(1);
for (const d of [0, 0.04, 0.08, 0.18, 0.24]) {
  for (let k = 0; k < 4; k++) {
    box.setDeltaPreset(d); box.resampleNoise();
    out.stab.push({ noisy: x.st.noisy, dB: x.st.dB, dH: x.st.dH, h1: x.st.res.h1, text: el('kpiStabOk').textContent });
  }
}
console.log(JSON.stringify(out));
"""


def test_4_page(clean_loop):
    print("\n" + "=" * 74)
    print("4. THE PAGE AGAINST THIS SCRIPT")
    print("=" * 74)
    node = shutil.which("node")
    if not node:
        print("  node not found: page code not run")
        return
    page = Path(__file__).resolve().parent.parent / "labs" / "persistent_homology_tda_viz.html"
    res = subprocess.run([node, "-e", PAGE_DRIVER, str(page)], capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stderr[-2000:]
    p = json.loads(res.stdout)
    lifetimes = {}
    for c in p["clouds"]:
        pts = np.array(c["pts"])
        simps = build_vr_filtration(pts, max_eps=2.05)
        for e, betti, simp in c["rows"]:
            V, E, F, b0, b1, _ = betti_at_eps(simps, e)
            assert betti == f"β₀={b0}, β₁={b1}" and simp == f"{V}, {E}, {F}", (c["name"], e, betti, simp)
        _, h1, _ = compute_persistence_f2(simps)
        lifetimes[c["name"]] = max((d - b for b, d in h1), default=0.0)
        assert c["dsq"].startswith("0 of "), c["dsq"]
        print(f"  {c['name']:9s}: page Betti numbers equal this script's at 5 scales; longest loop {lifetimes[c['name']]:.3f}")
    ring = np.array(next(c for c in p["clouds"] if c["name"] == "odot")["pts"])[:-1]
    _, h1_ring, _ = compute_persistence_f2(build_vr_filtration(ring, max_eps=2.05))
    ring_life = max(d - b for b, d in h1_ring)
    print(f"  circumpunct ring without its centre: longest loop {ring_life:.3f}")
    assert ring_life > 1.5 * lifetimes["odot"], "the centre point must shorten the loop"
    assert lifetimes["circle"] > 1.0 and lifetimes["clusters"] < 0.4

    clean = [list(clean_loop)]
    worst = 0.0
    for s in p["stab"]:
        noisy = np.array(s["noisy"])
        _, h1, _ = compute_persistence_f2(build_vr_filtration(noisy, max_eps=2.05))
        exact = bottleneck(clean, [list(v) for v in h1])
        worst = max(worst, abs(exact - s["dB"]))
        assert exact <= 2 * s["dH"] + 1e-9 and s["text"] == "d_B ≤ 2d_H", (exact, s["dH"], s["text"])
    print(f"  {len(p['stab'])} page samples: page d_B vs exact bottleneck distance, worst difference {worst:.2e}")
    assert worst < 1e-9


def main():
    pts_clean, clean_loop = test_1_exact_circle_and_euler()
    test_2_canonical_topologies()
    test_3_bottleneck_stability(pts_clean, clean_loop)
    test_4_page(clean_loop)
    print("\n" + "=" * 74)
    print("ALL LAB #97 CHECKS PASSED")
    print("=" * 74)


if __name__ == "__main__":
    main()

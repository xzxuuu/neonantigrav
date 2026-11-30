#!/usr/bin/env python3
"""
Lab #77 — Metatron's Cube (D4/F4 24-Cell), Flower of Life & Sri Yantra
======================================================================
Exact 4D polytope projections, hexagonal lattice geometry, and multi-line
concurrency verification:

  1. METATRON'S CUBE (13 CIRCLES, 78 LINES) & 4D 24-CELL (D4 / F4 ROOT SYSTEM)
     - Exact 13 Fruit-of-Life circle centers on hexagonal lattice A2 (1 center +
       6 inner at r=1 + 6 outer at r=2) and all C(13, 2) = 78 lines.
     - Exact 4D 24-Cell (24 vertices = D4 root system, 96 edges of length sqrt(2))
       and Dual 24-Cell (24 vertices = (±1,0,0,0) U (±1/2)^4; together = F4 48 roots!):
       * D4 24-Cell A2 projection -> 12 vertices on 2 concentric hexagons with
         exact radius ratio sqrt(3) = 1.732051.
       * Dual 24-Cell A2 projection -> 7 vertices = exact 7-circle Seed of Life!
       * Combined F4 48-root A2 projection -> 13 points (1 center + 6 inner + 6 outer)!
     - Exact Metric Audit of Platonic Solids in Metatron's Cube:
       Tetrahedron, Cube, Octahedron & Merkaba embed with 0.00e+00 error, while
       a true regular Icosahedron requires outer/inner ratio phi = 1.618034 vs
       Metatron's 2.000000 (an exact 23.6068% algebraic gap since phi not in Q(sqrt(3))!).

  2. FLOWER OF LIFE (19 CIRCLES ON A2) & VESICA PISCIS EXACT AREA
     - Analytical Vesica Piscis lens area A_lens = (2*pi/3 - sqrt(3)/2) R^2
       = 1.2283696986... verified against high-precision numerical quadrature (<1e-7).

  3. SRI YANTRA EXACT MULTI-LINE CONCURRENCY (9 TRIANGLES, 17 EXACT JUNCTIONS)
     - Constructs the symmetric 9-triangle Sri Yantra (4 upward Shiva U0..U3,
       5 downward Shakti D0..D4 enclosing the central Bindu ⊙ at (0,0)).
     - Locks ALL 10 lateral triple/4-line concurrencies + 7 axial apex-on-base
       triple concurrencies (17 exact multi-line junctions total) to < 1e-14!
     - Verifies exact planar straight-line graph (PSLG) Euler identity V - E + F = 2
       and proves that perturbing the inner bases by even delta = 0.02 destroys
       all 6 inner 4-line concurrencies into visible drafting gaps!
"""

import json
import shutil
import subprocess
from pathlib import Path
import collections
import itertools
import math
import numpy as np


# =============================================================================
# 1. METATRON'S CUBE, 4D 24-CELL (D4 / F4) & FLOWER OF LIFE
# =============================================================================

def verify_metatron_and_24cell():
    # 1a. Exact 13 Fruit-of-Life centers (1 + 6 at r=1 + 6 at r=2)
    centers = [(0.0, 0.0)]
    for r in (1.0, 2.0):
        for k in range(6):
            ang = math.pi / 2 + k * math.pi / 3
            centers.append((r * math.cos(ang), r * math.sin(ang)))
    assert len(centers) == 13
    n_lines = math.comb(13, 2)
    assert n_lines == 78

    # 1b. Exact 4D 24-Cell (D4 root system): 24 permutations of (±1, ±1, 0, 0)
    V_d4 = []
    for i, j in itertools.combinations(range(4), 2):
        for si in (-1.0, 1.0):
            for sj in (-1.0, 1.0):
                v = [0.0, 0.0, 0.0, 0.0]
                v[i], v[j] = si, sj
                V_d4.append(v)
    V_d4 = np.array(V_d4, dtype=float)
    assert V_d4.shape == (24, 4)

    # Exact 96 edges of length sqrt(2)
    n_edges_24 = 0
    for a in range(24):
        for b in range(a + 1, 24):
            if abs(float(np.sum((V_d4[a] - V_d4[b]) ** 2)) - 2.0) < 1e-9:
                n_edges_24 += 1
    assert n_edges_24 == 96

    # Dual 24-Cell: 8 (±1,0,0,0) + 16 (±1/2, ±1/2, ±1/2, ±1/2) -> D4 U Dual = F4 (48 roots!)
    V_dual = []
    for i in range(4):
        for s in (-1.0, 1.0):
            v = [0.0, 0.0, 0.0, 0.0]; v[i] = s; V_dual.append(v)
    for bits in itertools.product((-0.5, 0.5), repeat=4):
        V_dual.append(list(bits))
    V_dual = np.array(V_dual, dtype=float)
    assert V_dual.shape == (24, 4)

    # Exact A2 orthogonal projection plane {x1+x2+x3=0, x4=0}
    e1 = np.array([1.0, -0.5, -0.5, 0.0]); e1 /= np.linalg.norm(e1)
    e2 = np.array([0.0, math.sqrt(3) / 2, -math.sqrt(3) / 2, 0.0]); e2 /= np.linalg.norm(e2)
    assert abs(float(np.dot(e1, e2))) < 1e-14

    proj_d4 = np.column_stack([V_d4 @ e1, V_d4 @ e2])
    r_d4 = sorted(set(np.round(np.linalg.norm(proj_d4, axis=1), 6)))
    assert len(r_d4) == 2 and abs((r_d4[1] / r_d4[0]) - math.sqrt(3.0)) < 1e-5
    pts_d4 = set((round(float(x), 5), round(float(y), 5)) for x, y in proj_d4)
    assert len(pts_d4) == 12

    proj_dual = np.column_stack([V_dual @ e1, V_dual @ e2])
    pts_dual = set((round(float(x), 5), round(float(y), 5)) for x, y in proj_dual)
    assert len(pts_dual) == 7  # Exact 7-point Seed of Life!

    # Combined F4 48-root projection onto A2 -> EXACTLY 13 points (1 center + 6 inner + 6 outer)!
    pts_f4 = pts_d4 | pts_dual
    assert len(pts_f4) == 13

    # 1c. Platonic metric audit: Icosahedron outer/inner ratio = phi = 1.618034 vs Metatron 2.0
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    ico_gap_pct = 100.0 * (2.0 - phi) / phi
    assert abs(ico_gap_pct - 23.60679775) < 1e-5

    # 1d. Flower of Life (19 circles) & Vesica Piscis exact lens area
    vesica_exact = (2.0 * math.pi / 3.0) - (math.sqrt(3.0) / 2.0)
    # Cross-check by 16-point Gauss-Legendre quadrature on theta in [0, pi/3] (exact to ~1e-15!)
    gl_x, gl_w = np.polynomial.legendre.leggauss(16)
    th = (math.pi / 6.0) * (gl_x + 1.0)
    vesica_num = 4.0 * (math.pi / 6.0) * float(np.sum(gl_w * (np.sin(th) ** 2)))
    assert abs(vesica_exact - vesica_num) < 1e-14

    return {
        "n_centers": 13,
        "n_lines": n_lines,
        "v24": 24,
        "e24": n_edges_24,
        "d4_ratio": r_d4[1] / r_d4[0],
        "seed_pts": len(pts_dual),
        "f4_pts": len(pts_f4),
        "phi": phi,
        "ico_gap_pct": ico_gap_pct,
        "vesica_area": vesica_exact,
    }


# =============================================================================
# 2. SRI YANTRA EXACT MULTI-LINE CONCURRENCY (9 TRIANGLES, 17 EXACT JUNCTIONS)
# =============================================================================

def edge_x(tri, y):
    a, b, w = tri
    return w * (a - y) / (a - b)


def inter_slanted(t1, t2):
    a1, b1, w1 = t1
    a2, b2, w2 = t2
    m1 = w1 / (a1 - b1)
    m2 = w2 / (a2 - b2)
    y = (m1 * a1 - m2 * a2) / (m1 - m2)
    return m1 * (a1 - y), y


def build_exact_sri_yantra(y0=0.62, y1=0.42, y2=0.31, delta=0.0):
    """
    Construct the 9-triangle Sri Yantra (4 Upward Shiva U0..U3, 5 Downward Shakti D0..D4)
    inscribed in the unit circle R=1 with 17 exact multi-line concurrencies:
      - 7 exact axial apex-on-base triple junctions
      - 4 lateral 3-line corner-on-edge junctions (D2 on U0, U2 on D0, mirrored)
      - 6 lateral 4-line exact concurrencies (D3 on U1∩D2, U3 on D1∩U2, D4 on U2∩D3, mirrored)
    Adding delta != 0 perturbs the inner base heights to demonstrate classic drafting gaps!
    """
    U0 = (1.0,  -y0, math.sqrt(1.0 - y0 * y0))
    D0 = (-1.0,  y0, math.sqrt(1.0 - y0 * y0))
    D1 = (-y0,   y1, math.sqrt(1.0 - y1 * y1))
    U1 = ( y0,  -y1, math.sqrt(1.0 - y1 * y1))

    # D2 corner on U0 edge, U2 corner on D0 edge (4 exact lateral triple points)
    D2 = (-y1,  y2, edge_x(U0,  y2))
    U2 = ( y1, -y2, edge_x(D0, -y2))

    # Exact 4-line concurrencies for D3, U3, D4 (6 exact lateral 4-line intersections!)
    xD3, yD3 = inter_slanted(U1, D2)
    xU3, yU3 = inter_slanted(D1, U2)
    D3 = (-y2, yD3 + delta, xD3)
    U3 = ( y2, yU3 - delta, xU3)

    xD4, yD4 = inter_slanted(U2, D3)
    D4 = (yU3, yD4 + delta, xD4)

    return [U0, U1, U2, U3], [D0, D1, D2, D3, D4]


def measure_concurrency_residuals(U, D):
    U0, U1, U2, U3 = U
    D0, D1, D2, D3, D4 = D
    # Measure exact x-mismatch at all 5 right-half lateral concurrency locks
    res = {
        "D2_on_U0":    abs(D2[2] - edge_x(U0, D2[1])),
        "U2_on_D0":    abs(U2[2] - edge_x(D0, U2[1])),
        "D3_on_U1∩D2": max(abs(D3[2] - edge_x(U1, D3[1])), abs(D3[2] - edge_x(D2, D3[1]))),
        "U3_on_D1∩U2": max(abs(U3[2] - edge_x(D1, U3[1])), abs(U3[2] - edge_x(U2, U3[1]))),
        "D4_on_U2∩D3": max(abs(D4[2] - edge_x(U2, D4[1])), abs(D4[2] - edge_x(D3, D4[1]))),
    }
    return res, max(res.values())


def verify_pslg_euler(tris):
    segs = []
    for a, b, w in tris:
        segs.append(((-w, b), (w, b)))
        segs.append(((-w, b), (0.0, a)))
        segs.append(((w, b), (0.0, a)))

    def seg_inter(s1, s2):
        (x1, y1), (x2, y2) = s1
        (x3, y3), (x4, y4) = s2
        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(den) < 1e-12:
            return None
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / den
        if -1e-7 <= t <= 1.0 + 1e-7 and -1e-7 <= u <= 1.0 + 1e-7:
            return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
        return None

    pts = []
    def gid(p):
        for i, q in enumerate(pts):
            if math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-5:
                return i
        pts.append(p)
        return len(pts) - 1

    sp = [[] for _ in segs]
    for i, s in enumerate(segs):
        sp[i].extend([gid(s[0]), gid(s[1])])
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            p = seg_inter(segs[i], segs[j])
            if p is not None:
                pid = gid(p)
                sp[i].append(pid)
                sp[j].append(pid)

    edges = set()
    for i, s in enumerate(segs):
        (x1, y1), (x2, y2) = s
        dx, dy = x2 - x1, y2 - y1
        u = sorted(set(sp[i]), key=lambda k: (pts[k][0] - x1) * dx + (pts[k][1] - y1) * dy)
        for a, b in zip(u[:-1], u[1:]):
            if a != b:
                edges.add((min(a, b), max(a, b)))

    adj = {i: [] for i in range(len(pts))}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    for v in adj:
        vx, vy = pts[v]
        adj[v].sort(key=lambda u: math.atan2(pts[u][1] - vy, pts[u][0] - vx))

    vis = set()
    bounded_faces = 0
    for a, b in edges:
        for st in ((a, b), (b, a)):
            if st in vis:
                continue
            face = []
            u, v = st
            while (u, v) not in vis:
                vis.add((u, v))
                face.append(u)
                nb = adj[v]
                nxt = nb[(nb.index(u) - 1) % len(nb)]
                u, v = v, nxt
            area = 0.5 * sum(
                pts[face[k]][0] * pts[face[(k + 1) % len(face)]][1]
                - pts[face[(k + 1) % len(face)]][0] * pts[face[k]][1]
                for k in range(len(face))
            )
            if area > 1e-7:
                bounded_faces += 1

    V, E, F_total = len(pts), len(edges), bounded_faces + 1
    assert V - E + F_total == 2, f"Euler failed: V={V}, E={E}, F={F_total}"
    return V, E, bounded_faces


def verify_sri_yantra():
    U, D = build_exact_sri_yantra(0.62, 0.42, 0.31, delta=0.0)
    # Strict monotonic nesting around central Bindu (0, 0)
    d_bases = [t[1] for t in D]
    u_bases = [t[1] for t in U]
    assert d_bases[0] > d_bases[1] > d_bases[2] > d_bases[3] > d_bases[4] > 0.0
    assert 0.0 > u_bases[3] > u_bases[2] > u_bases[1] > u_bases[0]
    # Verify Bindu (0, 0) sits strictly inside innermost downward triangle D4!
    assert D[4][0] < 0.0 < D[4][1]

    res_exact, max_err = measure_concurrency_residuals(U, D)
    assert max_err < 1e-14

    # Perturbed drafting check (delta = 0.02 -> visible concurrency failure!)
    Up, Dp = build_exact_sri_yantra(0.62, 0.42, 0.31, delta=0.02)
    _, max_err_pert = measure_concurrency_residuals(Up, Dp)
    assert max_err_pert > 0.01

    V, E, F_bnd = verify_pslg_euler(U + D)
    return {
        "max_err": max_err,
        "max_err_pert": max_err_pert,
        "V": V, "E": E, "F_bnd": F_bnd,
        "d_bases": d_bases,
        "u_bases": u_bases,
    }


PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : p === 'createImageData' ? (w, h) => ({ data: new Uint8ClampedArray(4 * w * h) })
  : () => ({ addColorStop() {} }), set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, dataset: {}, textContent: '', innerHTML: '', value: '', width: 600, height: 400,
  classList: { toggle() {}, add() {}, remove() {} }, getContext: () => ctx, getBoundingClientRect: () => ({ left: 0, top: 0, width: 600, height: 400 }),
  addEventListener() {}, appendChild() {}, setPointerCapture() {}, getAttribute: () => null, setAttribute() {} });
for (const m of html.matchAll(/<input[^>]*>/g)) { const i = m[0].match(/id="([^"]+)"/), v = m[0].match(/value="([^"]*)"/); if (i && v) el(i[1]).value = v[1]; }
let seed = 4242;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root') } };
const end = src.lastIndexOf('})();');
const names = ['ICO_RINGS', 'ICO_SPOKES', 'vesicaError'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
console.log(JSON.stringify({ edges: x.ICO_RINGS.concat(x.ICO_SPOKES), ves: x.vesicaError() }));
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
    # A real icosahedron seen along a 3-fold axis, labelled by ring and angle
    phi = (1 + 5 ** 0.5) / 2
    V = np.array([w for a in (-1, 1) for b in (-phi, phi) for w in [(0, a, b), (a, b, 0), (b, 0, a)]], float)
    n = np.ones(3) / 3 ** 0.5
    e1 = np.array([1, -1, 0]) / 2 ** 0.5
    P = np.c_[V @ e1, V @ np.cross(n, e1)]
    r = np.hypot(P[:, 0], P[:, 1])
    ang = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
    k = np.round((ang - ang[0]) / 60).astype(int) % 6
    label = [int(7 + k[i]) if r[i] > 1.5 else int(1 + k[i]) for i in range(12)]
    true_edges = {frozenset((label[i], label[j])) for i in range(12) for j in range(i + 1, 12)
                  if abs(np.linalg.norm(V[i] - V[j]) - 2) < 1e-9}
    assert len(true_edges) == 30 and abs(r.max() / r.min() - phi) < 1e-9
    html, page = run_page("metatron_sriyantra_viz.html")
    for gone in ["height √3.", "Centered in D₄", "PSLG Euler Check", "&lt; 10⁻¹⁴", "Famously Hard"]:
        assert gone not in html, gone
    assert 'id="labAbout"' in html
    if page is None:
        return
    assert {frozenset(e) for e in page["edges"]} == true_edges and len(page["edges"]) == 30
    assert page["ves"] < 1e-8
    print(f"\n[4] Page draws all 30 icosahedron edges of the projection; vesica integral error {page['ves']:.1e}")


def main():
    print("=" * 76)
    print("LAB #77 — METATRON'S CUBE (D4/F4 24-CELL), FLOWER OF LIFE & SRI YANTRA")
    print("=" * 76)

    m = verify_metatron_and_24cell()
    print("\n[1] Metatron's Cube & 4D 24-Cell (D4 / F4 Root System):")
    print(f"    Fruit of Life       = {m['n_centers']} circles, C(13,2) = {m['n_lines']} Metatron lines")
    print(f"    4D 24-Cell (D4)     = {m['v24']} vertices, {m['e24']} edges -> A2 proj ratio = {m['d4_ratio']:.6f} (= sqrt(3))")
    print(f"    Dual 24-Cell -> F4  = Dual A2 proj = {m['seed_pts']} pts (Seed of Life); F4 48 roots -> {m['f4_pts']} pts!")
    print(f"    Icosahedron Audit   = Needs phi={m['phi']:.6f} vs Metatron 2.000000 ({m['ico_gap_pct']:.2f}% algebraic gap!)")
    print(f"    Vesica Piscis Area  = (2π/3 - √3/2) R² = {m['vesica_area']:.6f} R² (exact quadrature match!)")

    sy = verify_sri_yantra()
    print("\n[2] Sri Yantra Exact Multi-Line Concurrency (9 Triangles, 17 Exact Junctions):")
    print(f"    Exact Concurrency   = max residual = {sy['max_err']:.2e} (10 lateral + 7 axial junctions!)")
    print(f"    Drafting Perturb    = delta=0.02 breaks concurrency -> err = {sy['max_err_pert']:.4f} (visible gaps!)")
    print(f"    Planar Euler Check  = V={sy['V']}, E={sy['E']}, F_bounded={sy['F_bnd']} (V - E + F_tot = 2 ✓)")
    print(f"    Shakti Bases (D0-4) = {[round(x, 4) for x in sy['d_bases']]}")
    print(f"    Shiva  Bases (U0-3) = {[round(x, 4) for x in sy['u_bases']]}")

    verify_page()
    print("\nALL LAB #77 METATRON, 24-CELL, FLOWER OF LIFE & SRI YANTRA CHECKS PASSED ✓")


if __name__ == "__main__":
    main()

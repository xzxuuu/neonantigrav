"""
Verification lab for Optimal Transport & Centroidal Voronoi Geometry:
1. Lloyd's Centroidal Voronoi Relaxation inside the Unit Disk (Wasserstein-2 quantization energy
   vs. exact Fejes Toth hexagonal lower bound, Delaunay empty-circumcircle check, hex fraction)
2. Exact Wasserstein-2 Optimal Transport (Monge-Kantorovich linear_sum_assignment):
   - Ring -> Circumpunct, Square -> Circle, Twin Disks -> Ring
   - W2 cost vs a random coupling; pairwise monotonicity of the optimal assignment (which rules out two\n     particles being at one place at one time)
"""
import json
import numpy as np
from scipy.spatial import Delaunay
from scipy.optimize import linear_sum_assignment

rng = np.random.default_rng(42)

# ============================================================
# 1. LLOYD'S CENTROIDAL VORONOI RELAXATION IN THE UNIT DISK
# ============================================================
N_PTS = 72
# Initial uniform random points in unit disk
r0 = np.sqrt(rng.random(N_PTS))
th0 = rng.uniform(0, 2 * np.pi, N_PTS)
pts = np.column_stack([r0 * np.cos(th0), r0 * np.sin(th0)])

# Dense uniform quadrature grid inside unit disk for exact clipped Voronoi centroids & W2 quantization energy
G = 180
lin = np.linspace(-1.0, 1.0, G)
gx, gy = np.meshgrid(lin, lin)
mask = (gx ** 2 + gy ** 2) <= 1.0
grid = np.column_stack([gx[mask], gy[mask]])  # ~25,400 samples inside unit disk

def voronoi_energy_and_centroids(sites):
    # Compute nearest site for every disk grid point in chunks for speed
    n_grid = len(grid)
    nearest = np.empty(n_grid, dtype=np.int32)
    min_d2 = np.empty(n_grid, dtype=np.float64)
    chunk = 4096
    for s in range(0, n_grid, chunk):
        sub = grid[s:s + chunk]
        d2 = ((sub[:, None, 0] - sites[None, :, 0]) ** 2
              + (sub[:, None, 1] - sites[None, :, 1]) ** 2)
        idx = np.argmin(d2, axis=1)
        nearest[s:s + chunk] = idx
        min_d2[s:s + chunk] = d2[np.arange(len(sub)), idx]
    energy = float(np.mean(min_d2))
    new_sites = sites.copy()
    for i in range(len(sites)):
        sel = grid[nearest == i]
        if len(sel) > 0:
            new_sites[i] = sel.mean(axis=0)
    return energy, new_sites

def delaunay_stats(sites):
    tri = Delaunay(sites)
    simplices = tri.simplices
    # 1) Verify empty-circumcircle property for EVERY triangle
    violations = 0
    for s in simplices:
        p1, p2, p3 = sites[s[0]], sites[s[1]], sites[s[2]]
        ax, ay = p1
        bx, by = p2
        cx, cy = p3
        d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        if abs(d) < 1e-12:
            continue
        ux = ((ax**2 + ay**2) * (by - cy) + (bx**2 + by**2) * (cy - ay) + (cx**2 + cy**2) * (ay - by)) / d
        uy = ((ax**2 + ay**2) * (cx - bx) + (bx**2 + by**2) * (ax - cx) + (cx**2 + cy**2) * (bx - ax)) / d
        r2 = (ux - ax) ** 2 + (uy - ay) ** 2
        d2_all = (sites[:, 0] - ux) ** 2 + (sites[:, 1] - uy) ** 2
        d2_all[s] = np.inf
        if np.any(d2_all < r2 - 1e-10):
            violations += 1

    # 2) Degree (= Voronoi polygon sides) of interior points (r < 0.72)
    deg = np.zeros(len(sites), dtype=int)
    edges = set()
    for a, b, c in simplices:
        for u, v in ((a, b), (b, c), (c, a)):
            e = (min(u, v), max(u, v))
            if e not in edges:
                edges.add(e)
                deg[u] += 1
                deg[v] += 1
    interior = np.hypot(sites[:, 0], sites[:, 1]) < 0.72
    hex_frac = float(np.mean(deg[interior] == 6)) if np.any(interior) else 0.0
    return int(len(simplices)), violations, round(hex_frac, 4)

E0, pts_next = voronoi_energy_and_centroids(pts)
tri0, viol0, hex0 = delaunay_stats(pts)
cur = pts_next
for _ in range(39):
    E_cur, cur = voronoi_energy_and_centroids(cur)
E40, _ = voronoi_energy_and_centroids(cur)
tri40, viol40, hex40 = delaunay_stats(cur)

# Exact Fejes Toth 2D hexagonal quantization lower bound: E_hex = (5 / (18*sqrt(3))) * (pi / N)
E_hex_bound = float((5.0 / (18.0 * np.sqrt(3.0))) * (np.pi / N_PTS))

# ============================================================
# 2. EXACT WASSERSTEIN-2 OPTIMAL TRANSPORT
# ============================================================
N_OT = 120

def make_ring(n, r=0.88):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([r * np.cos(th), r * np.sin(th)])

def make_circumpunct(n):
    # 78% outer ring + 22% central dot
    n_in = n // 4
    n_out = n - n_in
    th_out = np.linspace(0, 2 * np.pi, n_out, endpoint=False)
    outer = np.column_stack([0.86 * np.cos(th_out), 0.86 * np.sin(th_out)])
    # Golden-angle disk for center dot (r <= 0.22)
    idx = np.arange(1, n_in + 1)
    r_in = 0.22 * np.sqrt(idx / n_in)
    th_in = idx * 2.399963229728653
    inner = np.column_stack([r_in * np.cos(th_in), r_in * np.sin(th_in)])
    return np.vstack([outer, inner])

def make_square(n, half=0.78):
    # Perimeter of square
    per_side = n // 4
    pts_s = []
    for k in range(per_side):
        u = -half + 2 * half * (k / per_side)
        pts_s.append([u, -half])
    for k in range(per_side):
        u = -half + 2 * half * (k / per_side)
        pts_s.append([half, u])
    for k in range(per_side):
        u = half - 2 * half * (k / per_side)
        pts_s.append([u, half])
    for k in range(per_side):
        u = half - 2 * half * (k / per_side)
        pts_s.append([-half, u])
    return np.array(pts_s)

def make_twin_disks(n):
    half_n = n // 2
    idx = np.arange(1, half_n + 1)
    r = 0.34 * np.sqrt(idx / half_n)
    th = idx * 2.399963229728653
    left = np.column_stack([-0.55 + r * np.cos(th), r * np.sin(th)])
    right = np.column_stack([+0.55 + r * np.cos(th), r * np.sin(th)])
    return np.vstack([left, right])

def verify_w2(src, dst):
    # Shuffle source so ordering carries zero hint
    perm_shuf = rng.permutation(len(src))
    X = src[perm_shuf]
    Y = dst.copy()
    C = ((X[:, None, 0] - Y[None, :, 0]) ** 2 + (X[:, None, 1] - Y[None, :, 1]) ** 2)
    row_ind, col_ind = linear_sum_assignment(C)
    Y_opt = Y[col_ind]

    w2_opt = float(np.sqrt(np.mean(C[row_ind, col_ind])))
    w2_rand = float(np.sqrt(np.mean(np.diag(C))))

    # Check Brenier pairwise monotonicity: (X_i - X_j) . (Y_opt_i - Y_opt_j) >= 0 for ALL pairs!
    dx = X[:, None, :] - X[None, :, :]
    dy_opt = Y_opt[:, None, :] - Y_opt[None, :, :]
    dots_opt = np.sum(dx * dy_opt, axis=2)
    tri_u = np.triu_indices(len(X), k=1)
    opt_violations = int(np.sum(dots_opt[tri_u] < -1e-10))

    dy_rand = Y[:, None, :] - Y[None, :, :]
    dots_rand = np.sum(dx * dy_rand, axis=2)
    rand_violations = int(np.sum(dots_rand[tri_u] < -1e-10))

    return {
        "N": len(X),
        "W2_optimal": round(w2_opt, 6),
        "W2_random": round(w2_rand, 6),
        "kinetic_energy_ratio_rand_over_opt": round((w2_rand / w2_opt) ** 2, 3),
        "brenier_monotonicity_violations_opt": opt_violations,
        "brenier_monotonicity_violations_rand": rand_violations,
        "total_pairs_checked": int(len(tri_u[0])),
    }

ot_results = {
    "ring_to_circumpunct": verify_w2(make_ring(N_OT), make_circumpunct(N_OT)),
    "square_to_ring": verify_w2(make_square(N_OT), make_ring(N_OT)),
    "twin_disks_to_ring": verify_w2(make_twin_disks(N_OT), make_ring(N_OT)),
}

out = {
    "lloyd_voronoi": {
        "N": N_PTS,
        "E_initial_random": round(E0, 6),
        "E_after_40_lloyd": round(E40, 6),
        "E_fejes_toth_hex_floor": round(E_hex_bound, 6),
        "energy_drop_pct": round(100.0 * (1.0 - E40 / E0), 2),
        "ratio_to_hex_floor": round(E40 / E_hex_bound, 4),
        "hex_fraction_initial": hex0,
        "hex_fraction_after_40": hex40,
        "delaunay_empty_circle_violations": viol0 + viol40,
    },
    "optimal_transport_W2": ot_results,
}
print(json.dumps(out, indent=2))

# ============================================================
# Checks that can fail
# ============================================================
import shutil
import subprocess
from pathlib import Path

lv = out["lloyd_voronoi"]
assert lv["E_after_40_lloyd"] < lv["E_initial_random"] and 1.0 < lv["ratio_to_hex_floor"] < 1.06
assert lv["delaunay_empty_circle_violations"] == 0
for r in ot_results.values():
    assert r["brenier_monotonicity_violations_opt"] == 0 and r["W2_optimal"] < r["W2_random"]

page = (Path(__file__).resolve().parent.parent / "labs" / "ot_voronoi_viz.html").read_text()
assert "0 monotonicity violations" not in page
if shutil.which("node"):
    cut = lambda a, b: page[page.index(a):page.index(b)]
    js = "\n".join([
        "let hud = ''; const document = { getElementById: () => ({ set textContent(v) { hud = v; } }) };",
        "const updateVorButtons = () => {}, updateOTUI = () => {};",
        cut("  const N_VOR", "  const vorCanvas"),
        cut("  const N_OT", "  const otCanvas"),
        r"""
        const out = { lloyd: [], ot: {} };
        for (let run = 0; run < 6; run++) {
          scatterSites();
          const first = hud;
          while (lloydActive) stepLloyd();
          out.lloyd.push({ first, last: hud, edges: dualEdges.length, sites: sites.map(p => [p.x, p.y]), dual: dualEdges });
        }
        for (const key of ['ringCirc', 'sqRing', 'twinRing']) {
          buildOT(key);
          out.ot[key] = { src: srcPts, dst: dstOpt, rand: dstRand, mono: monotonicityViolations(srcPts, dstOpt),
                          monoRand: monotonicityViolations(srcPts, dstRand), gap: closestApproach(srcPts, dstOpt),
                          crossings: optCrossings, w2: w2OptVal };
        }
        console.log(JSON.stringify(out));
        """])
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    ratios = []
    for run in got["lloyd"]:
        before = float(run["first"].split("=")[1].split(" ")[0])
        after = float(run["last"].split("=")[1].split(" ")[0])
        ratios.append(after)
        assert 1.0 <= after < 1.06 and after < before
        mine = Delaunay(np.array(run["sites"]))
        edges = {tuple(sorted((int(a), int(b)))) for tri in mine.simplices for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))}
        assert {tuple(e) for e in run["dual"]} <= edges            # every drawn dual edge is a Delaunay edge
    for key, d in got["ot"].items():
        X, Y = np.array(d["src"]), np.array(d["dst"])
        C = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
        r, c = linear_sum_assignment(C)
        assert abs(np.sqrt(C[r, c].mean()) - d["w2"]) < 1e-9 and d["mono"] == 0 and d["monoRand"] > 0
        ts = np.linspace(0, 1, 2001)[:, None, None]
        path = (1 - ts) * X + ts * Y
        gap = min(np.min(np.linalg.norm(path[k][:, None, :] - path[k][None, :, :], axis=-1) + 9 * np.eye(len(X))) for k in range(0, 2001, 20))
        assert d["gap"] > 0.001 and d["gap"] <= gap + 1e-9
    print(json.dumps({"page_lloyd_E_over_hex": ratios,
                      "page_ot": {k: {q: d[q] for q in ("w2", "mono", "monoRand", "gap", "crossings")} for k, d in got["ot"].items()}}))
else:
    print("node not found: page code not run")

print("Lab #41 checks passed")

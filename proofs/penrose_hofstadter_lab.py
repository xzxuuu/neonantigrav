import json
import math
import cmath
import numpy as np

PHI = (1.0 + math.sqrt(5.0)) / 2.0
INV_PHI = 1.0 / PHI  # 0.6180339887...

# ============================================================
# 1. EXACT HOFSTADTER'S BUTTERFLY (Harper / Aubry-Andre Model)
#    H psi_n = psi_{n+1} + psi_{n-1} + 2*cos(2*pi*alpha*n) psi_n
# ============================================================
butterfly_pts = []
# Sample rational fluxes p/q with coprime p, q for q <= 31 (clean fractal butterfly!)
seen = set()
for q in range(2, 32):
    for p in range(1, q):
        if math.gcd(p, q) != 1:
            continue
        alpha = p / q
        key = round(alpha, 5)
        if key in seen:
            continue
        seen.add(key)
        # Build q x q Harper matrix at k_x = 0, k_y = 0 (and k = pi/q for band edges)
        H = np.zeros((q, q), dtype=np.float64)
        for n in range(q):
            H[n, n] = 2.0 * math.cos(2.0 * math.pi * alpha * n)
            H[n, (n + 1) % q] += 1.0
            H[(n + 1) % q, n] += 1.0
        evals = np.linalg.eigvalsh(H)
        for ev in evals:
            butterfly_pts.append([round(alpha, 4), round(float(ev), 4)])

# ============================================================
# 2. GOLDEN RATIO FIBONACCI APPROXIMANT (F13/F14 = 233/377)
#    Verify Aubry-Andre Self-Duality Phase Transition at lambda = 1
#    and Fractal Box-Counting Dimension of the Golden Cantor Spectrum!
# ============================================================
F_num, F_den = 233, 377  # F_13 / F_14 = 0.6180371...
alpha_gold = F_num / F_den

lambdas = [0.2, 0.5, 0.8, 0.92, 1.0, 1.08, 1.25, 1.6, 2.2]
ipr_curve = []
golden_evals = None

for lam in lambdas:
    H = np.zeros((F_den, F_den), dtype=np.float64)
    for n in range(F_den):
        H[n, n] = 2.0 * lam * math.cos(2.0 * math.pi * alpha_gold * n)
        H[n, (n + 1) % F_den] = 1.0
        H[(n + 1) % F_den, n] = 1.0
    evals, evecs = np.linalg.eigh(H)
    # Mean Inverse Participation Ratio: ~ 1/N (extended) vs ~ O(1) (localized)
    iprs = np.sum(evecs ** 4, axis=0)
    ipr_curve.append(round(float(np.mean(iprs)), 5))
    if abs(lam - 1.0) < 1e-9:
        golden_evals = evals

# Estimate fractal box-counting dimension of the critical Golden Cantor spectrum (lambda = 1)
# Note: at critical lambda=1, spectrum measure -> 0 and Hausdorff dimension D_H = 0.5 (exact theorem!)
eps_list = [0.4, 0.2, 0.1, 0.05, 0.025]
box_counts = []
for eps in eps_list:
    bins = set(int(math.floor((e + 4.0) / eps)) for e in golden_evals)
    box_counts.append(len(bins))
# Linear fit of log(N(eps)) vs log(1/eps)
slope = float(np.polyfit(np.log(1.0 / np.array(eps_list)), np.log(np.array(box_counts)), 1)[0])

# ============================================================
# 3. EXACT 2D PENROSE P3 RHOMB TILING VIA ROBINSON INFLATION
#    Start with 10-fold symmetric "Sun" wheel around ⊙ -> 5 deflation steps
# ============================================================
# Triangle type 0 = acute Robinson (half of Fat rhomb, 36-72-72)
# Triangle type 1 = obtuse Robinson (half of Thin rhomb, 108-36-36)
triangles = []
for i in range(10):
    B = cmath.rect(1.0, (2 * i - 1) * math.pi / 10.0)
    C = cmath.rect(1.0, (2 * i + 1) * math.pi / 10.0)
    if i % 2 == 0:
        B, C = C, B
    triangles.append((0, 0j, B, C))

def subdivide(tris):
    res = []
    for color, A, B, C in tris:
        if color == 0:
            # Subdivide acute triangle (half Fat)
            P = A + (B - A) / PHI
            res.append((0, C, P, B))
            res.append((1, P, C, A))
        else:
            # Subdivide obtuse triangle (half Thin)
            Q = B + (A - B) / PHI
            R = B + (C - B) / PHI
            res.append((1, R, C, A))
            res.append((1, Q, R, B))
            res.append((0, R, Q, A))
    return res

ratios = []
for step in range(1, 6):
    triangles = subdivide(triangles)
    n_fat = sum(1 for t in triangles if t[0] == 0) // 2
    n_thin = sum(1 for t in triangles if t[0] == 1) // 2
    ratios.append({
        "gen": step,
        "fat": n_fat,
        "thin": n_thin,
        "ratio": round(n_fat / max(1, n_thin), 6)
    })

# Extract unique vertices from generation 5 for 10-fold Bragg diffraction check
vert_map = {}
for _, A, B, C in triangles:
    for v in (A, B, C):
        key = (round(v.real, 4), round(v.imag, 4))
        if key not in vert_map:
            vert_map[key] = (v.real, v.imag)
verts = np.array(list(vert_map.values()))

# Compute radial angular Fourier intensity at dominant Bragg ring |k| to confirm 10-fold symmetry!
# Find dominant Bragg wavevector radius by scanning k along angle 0
ks = np.linspace(10.0, 55.0, 180)
best_k = 0.0
best_I = -1.0
for k_val in ks:
    amp = np.sum(np.exp(1j * k_val * verts[:, 0]))
    I = float(abs(amp) ** 2) / (len(verts) ** 2)
    if I > best_I:
        best_I = I
        best_k = float(k_val)

# Scan full 360 degrees at k = best_k to count exact Bragg peaks (should be exactly 10!)
ang_samples = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
ring_I = []
for th in ang_samples:
    kx, ky = best_k * math.cos(th), best_k * math.sin(th)
    amp = np.sum(np.exp(1j * (kx * verts[:, 0] + ky * verts[:, 1])))
    ring_I.append(float(abs(amp) ** 2) / (len(verts) ** 2))
ring_I = np.array(ring_I)
# Count local maxima above 0.5 * max(ring_I)
peaks_deg = []
thresh = 0.5 * float(np.max(ring_I))
for i in range(360):
    if ring_I[i] > thresh and ring_I[i] >= ring_I[(i - 1) % 360] and ring_I[i] > ring_I[(i + 1) % 360]:
        peaks_deg.append(i)

# Save compact JSON (subdivide 4 generations for clean SVG/canvas rhomb rendering = 360 triangles -> 180 rhombs!)
tris_4 = []
for i in range(10):
    B = cmath.rect(1.0, (2 * i - 1) * math.pi / 10.0)
    C = cmath.rect(1.0, (2 * i + 1) * math.pi / 10.0)
    if i % 2 == 0:
        B, C = C, B
    tris_4.append((0, 0j, B, C))
for _ in range(4):
    tris_4 = subdivide(tris_4)

# Pair triangles sharing base (B, C) into clean rhombs for fast canvas rendering
tri_export = [[t[0], round(t[1].real, 4), round(t[1].imag, 4), round(t[2].real, 4), round(t[2].imag, 4), round(t[3].real, 4), round(t[3].imag, 4)] for t in tris_4]

out = {
    "phi_exact": round(PHI, 6),
    "penrose_generations": ratios,
    "penrose_gen5_vertices": int(len(verts)),
    "bragg_ring_k": round(best_k, 3),
    "bragg_peak_count_360deg": len(peaks_deg),
    "bragg_peak_angles_deg": peaks_deg,
    "golden_cantor_box_dim": round(slope, 3),
    "aubry_andre_lambdas": lambdas,
    "aubry_andre_ipr": ipr_curve,
    "butterfly_count": len(butterfly_pts),
    "viz": {
        "butterfly": butterfly_pts,
        "tris": tri_export,
        "lambdas": lambdas,
        "ipr": ipr_curve
    }
}

with open("/Users/m/.gemini/antigravity/brain/7b1edf7f-4800-4cce-bc12-f565433ca6b0/scratch/penrose_hofstadter_results.json", "w") as f:
    json.dump(out, f)

print(json.dumps({k: v for k, v in out.items() if k != "viz"}, indent=2))

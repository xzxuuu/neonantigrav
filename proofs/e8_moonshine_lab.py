import json
import sys
import math
from decimal import Decimal, getcontext
import numpy as np

# ============================================================
# 1. CONSTRUCT ALL 240 EXACT ROOTS OF E8 IN R^8
#    112 integer roots: permutations of (+/-1, +/-1, 0, 0, 0, 0, 0, 0)
#    128 half-integer roots: (+/-1/2)^8 with EVEN number of minus signs
# ============================================================
roots = []
# 112 integer roots
for i in range(8):
    for j in range(i + 1, 8):
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                v = np.zeros(8)
                v[i] = s1
                v[j] = s2
                roots.append(v)

# 128 half-integer spinor roots
for mask in range(256):
    bits = [(mask >> k) & 1 for k in range(8)]
    if sum(bits) % 2 == 0:
        v = np.array([-0.5 if b else 0.5 for b in bits])
        roots.append(v)

roots = np.array(roots, dtype=np.float64)  # (240, 8)
assert roots.shape == (240, 8)

# Verify norms == sqrt(2) and count exact nearest-neighbor edges (dot == +1, angle 60 deg)
gram = roots @ roots.T
norms = np.sqrt(np.diag(gram))
edge_pairs = np.argwhere(np.triu(np.abs(gram - 1.0) < 1e-9, k=1))

# ============================================================
# 2. EXACT E8 SIMPLE ROOTS, CARTAN MATRIX, & COXETER PLANE (h = 30)
# ============================================================
simple = np.array([
    [ 1, -1,  0,  0,  0,  0,  0,  0],
    [ 0,  1, -1,  0,  0,  0,  0,  0],
    [ 0,  0,  1, -1,  0,  0,  0,  0],
    [ 0,  0,  0,  1, -1,  0,  0,  0],
    [ 0,  0,  0,  0,  1, -1,  0,  0],
    [ 0,  0,  0,  0,  0,  1, -1,  0],
    [ 0,  0,  0,  0,  0,  1,  1,  0],
    [-0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5]
], dtype=np.float64)

# Cartan matrix C_ij = <alpha_i, alpha_j> (since |alpha|^2 = 2)
cartan = simple @ simple.T
# Adjacency matrix of E8 Dynkin diagram: A = 2*I - C
A_dynkin = 2.0 * np.eye(8) - cartan
# Perron-Frobenius eigenvector of E8 Dynkin adjacency -> EXACT Zamolodchikov Ising-E8 masses!
evals_A, evecs_A = np.linalg.eigh(A_dynkin)
pf_vec = np.abs(evecs_A[:, -1])
masses = np.sort(pf_vec / np.min(pf_vec))

# Build exact Coxeter element w = s_1 s_2 ... s_8 (product of 8 reflections)
w = np.eye(8)
for a in simple:
    # Reflection s_a(v) = v - (2 <v,a>/<a,a>) a = v - <v,a> a (since <a,a>=2)
    S_a = np.eye(8) - np.outer(a, a)
    w = S_a @ w

# Eigenvalues of w are exp(2*pi*i * m_j / 30) for E8 exponents m = 1, 7, 11, 13, 17, 19, 23, 29!
eigw, vecw = np.linalg.eig(w)
# Pick the principal Coxeter plane with eigenangle 2*pi/30 = 12 degrees!
angles = np.angle(eigw)
idx_cox = int(np.argmin(np.abs(angles - 2.0 * math.pi / 30.0)))
v_cox = vecw[:, idx_cox]
u1 = v_cox.real
u1 /= np.linalg.norm(u1)
u2 = v_cox.imag
u2 -= np.dot(u2, u1) * u1
u2 /= np.linalg.norm(u2)

# Project all 240 roots onto the exact 2D Coxeter plane
proj = np.stack([roots @ u1, roots @ u2], axis=1)
proj_radii = np.linalg.norm(proj, axis=1)
unique_rings = np.unique(np.round(proj_radii, 4))

# The 8 rings form 4 pairs in the golden ratio: (1,2), (3,6), (4,7), (5,8), counting from the centre
GOLDEN_PAIRS = [(0, 1), (2, 5), (3, 6), (4, 7)]
ring_ratios = [round(float(unique_rings[j] / unique_rings[i]), 6) for i, j in GOLDEN_PAIRS]

# ============================================================
# 3. THE NEAR-INTEGER e^(pi*sqrt(163)) (50-DIGIT DECIMAL)
#    e^(pi * sqrt(163)) vs 640320^3 + 744
# ============================================================
getcontext().prec = 50
pi_50 = Decimal("3.14159265358979323846264338327950288419716939937510")
ram_val = (pi_50 * Decimal(163).sqrt()).exp()
ram_int = Decimal(640320) ** 3 + Decimal(744)
ram_diff = float(ram_val - ram_int)

# Viazovska 8D optimal sphere packing density: pi^4 / 384
viazovska_8d = (math.pi ** 4) / 384.0

# Also capture a second orthogonal Coxeter plane (exponent 7 -> 84 deg) for smooth 8D tilting!
idx_cox2 = int(np.argmin(np.abs(angles - 2.0 * math.pi * 7.0 / 30.0)))
v_c2 = vecw[:, idx_cox2]
w1 = v_c2.real; w1 /= np.linalg.norm(w1)
w2 = v_c2.imag; w2 -= np.dot(w2, w1) * w1; w2 /= np.linalg.norm(w2)
proj2 = np.stack([roots @ w1, roots @ w2], axis=1)

# Save compact 240 roots projected onto both Coxeter planes + ring index + sample edges
ring_idx = [int(np.argmin(np.abs(unique_rings - r))) for r in proj_radii]
out = {
    "n_roots": int(len(roots)),
    "n_nearest_edges": int(len(edge_pairs)),
    "all_norms_sqrt2": bool(np.allclose(norms, math.sqrt(2.0))),
    "n_concentric_rings": int(len(unique_rings)),
    "ring_radii": [round(float(r), 4) for r in unique_rings],
    "golden_pair_ring_ratios": ring_ratios,
    "zamolodchikov_E8_ising_masses": [round(float(m), 5) for m in masses],
    "m2_over_m1_exact_phi": round(float(masses[1] / masses[0]), 6),
    "viazovska_8D_packing_density": round(viazovska_8d, 6),
    "ramanujan_exp_pi_sqrt163_minus_int": ram_diff,
    "viz": {
        "p1": [[round(float(x), 4), round(float(y), 4)] for x, y in proj],
        "p2": [[round(float(x), 4), round(float(y), 4)] for x, y in proj2],
        "ring": ring_idx,
        "masses": [round(float(m), 4) for m in masses]
    }
}

if len(sys.argv) > 1:  # optional: python3 e8_moonshine_lab.py e8_results.json
    with open(sys.argv[1], "w") as f:
        json.dump(out, f)

print(json.dumps({k: v for k, v in out.items() if k != "viz"}, indent=2))

# Checks that can fail
PHI = (1 + math.sqrt(5)) / 2
assert len(roots) == 240 and len(edge_pairs) == 6720 and len(unique_rings) == 8
assert all(abs(r - PHI) < 2e-3 for r in ring_ratios)
assert abs(masses[1] / masses[0] - PHI) < 1e-6
# ring radii in units of the smallest reproduce the E8 Ising mass ratios (Zamolodchikov)
assert np.allclose(unique_rings / unique_rings[0], np.sort(masses) / np.min(masses), atol=2e-3)
assert abs(ram_diff + 7.4993e-13) < 1e-16
print("Lab #03 checks passed")

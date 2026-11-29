"""
Checks for lab #14.
1. Penrose P3 tiling by deflation of Robinson triangles: Fat/Thin -> phi, and the
   diffraction of its vertices, computed (not drawn by hand).
2. Hofstadter / Harper bands at rational flux p/q, from the two extreme Bloch matrices.
3. Golden flux: scaling of band widths (fractal dimension) and the Aubry-Andre transition.
"""
import cmath
import json
import math
import os
import re
import sys

import numpy as np

PHI = (1.0 + math.sqrt(5.0)) / 2.0
INV_PHI = 1.0 / PHI


# ---------------- 1. Penrose tiling ----------------
# type 0: acute Robinson triangle (36-72-72), half of the THIN rhomb
# type 1: obtuse Robinson triangle (108-36-36), half of the FAT rhomb
def seed():
    tris = []
    for i in range(10):
        b = cmath.rect(1.0, (2 * i - 1) * math.pi / 10.0)
        c = cmath.rect(1.0, (2 * i + 1) * math.pi / 10.0)
        if i % 2 == 0:
            b, c = c, b
        tris.append((0, 0j, b, c))
    return tris


def subdivide(tris):
    out = []
    for kind, a, b, c in tris:
        if kind == 0:
            p = a + (b - a) / PHI
            out += [(0, c, p, b), (1, p, c, a)]
        else:
            q = b + (a - b) / PHI
            r = b + (c - b) / PHI
            out += [(1, r, c, a), (1, q, r, b), (0, r, q, a)]
    return out


tris, ratios = seed(), []
for gen in range(1, 6):
    tris = subdivide(tris)
    thin = sum(t[0] == 0 for t in tris) // 2
    fat = sum(t[0] == 1 for t in tris) // 2
    ratios.append({"gen": gen, "fat": fat, "thin": thin, "ratio": round(fat / thin, 6)})

verts = {}
for _, a, b, c in tris:
    for v in (a, b, c):
        verts[(round(v.real, 5), round(v.imag, 5))] = v
verts = np.array(list(verts.values()))


def intensity(kx, ky):
    phase = np.outer(kx, verts.real) + np.outer(ky, verts.imag)
    return np.abs(np.exp(1j * phase).sum(axis=1)) ** 2 / len(verts) ** 2


radii = np.arange(30.0, 100.0, 0.1)
angles = np.radians(np.arange(0.0, 36.0, 1.0))
best = max(((float(i), float(r)) for t in angles for i, r in zip(intensity(radii * math.cos(t), radii * math.sin(t)), radii)))
peak_i, peak_k = best
probe = np.linspace(0, 2 * math.pi, 40, endpoint=False)
rot = probe + math.pi / 5
symmetry_error = float(np.max(np.abs(intensity(peak_k * np.cos(probe), peak_k * np.sin(probe))
                                     - intensity(peak_k * np.cos(rot), peak_k * np.sin(rot)))))


# ---------------- 2. Harper bands ----------------
def harper(p, q, theta, twist, lam=1.0):
    h = np.zeros((q, q))
    n = np.arange(q)
    h[n, n] = 2.0 * lam * np.cos(2.0 * math.pi * p / q * n + theta)
    for i in range(q - 1):
        h[i, i + 1] = h[i + 1, i] = 1.0
    h[0, q - 1] += twist
    h[q - 1, 0] += twist
    return h


def bands(p, q):
    """Band edges come from (theta=0, periodic) and (theta=pi/q, antiperiodic)  (Chambers' relation)."""
    a = np.linalg.eigvalsh(harper(p, q, 0.0, 1.0))
    b = np.linalg.eigvalsh(harper(p, q, math.pi / q, -1.0))
    return np.minimum(a, b), np.maximum(a, b)


# ---------------- 3. golden flux ----------------
def dimension(small, large):
    """s with sum(width^s) equal for two Fibonacci approximants of the golden flux."""
    w1 = np.subtract(*bands(*small)[::-1])
    w2 = np.subtract(*bands(*large)[::-1])
    lo, hi = 0.2, 0.9
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if np.sum(w2 ** mid) > np.sum(w1 ** mid):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


dim = dimension((144, 233), (610, 987))

lambdas = [0.2, 0.5, 0.8, 0.92, 1.0, 1.08, 1.25, 1.6, 2.2]
ipr = []
for lam in lambdas:
    _, vec = np.linalg.eigh(harper(233, 377, 0.7, 1.0, lam))  # generic phase: avoids degenerate pairs
    ipr.append(round(float(np.mean(np.sum(vec ** 4, axis=0))), 5))

out = {"penrose_generations": ratios, "gen5_vertices": int(len(verts)),
       "diffraction_strongest_peak_k": round(peak_k, 1), "diffraction_peak_intensity": round(peak_i, 3),
       "tenfold_symmetry_error": symmetry_error, "golden_band_dimension": round(dim, 3),
       "aubry_andre_lambdas": lambdas, "aubry_andre_ipr": ipr}
if len(sys.argv) > 1:
    with open(sys.argv[1], "w") as f:
        json.dump(out, f)
print(json.dumps(out, indent=2))

# Checks that can fail
assert abs(ratios[-1]["ratio"] - PHI) < 0.01
assert symmetry_error < 1e-6 and peak_i > 0.1
assert abs(dim - 0.5) < 0.02, dim
assert ipr[0] < 0.01 and ipr[-1] > 0.5 and all(x < y for x, y in zip(ipr, ipr[1:]))
for p, q in ((1, 3), (2, 5), (3, 7), (8, 13)):
    lo, hi = bands(p, q)
    assert np.all(hi - lo >= -1e-12) and np.all(lo[1:] >= hi[:-1] - 1e-9), "bands must not overlap"
    k = np.linalg.eigvalsh(harper(p, q, 0.37 / q, 1.0))  # any Bloch phase falls inside the bands
    assert np.all(k >= lo - 1e-9) and np.all(k <= hi + 1e-9)
page = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "labs", "penrose_hofstadter_viz.html"), encoding="utf-8").read()
typed = [float(x) for x in re.search(r"AA_IPR = \[([^\]]*)\]", page).group(1).split(",")]
assert np.allclose(typed, ipr, atol=1e-5), "page IPR data differs"
print("Lab #14 checks passed")

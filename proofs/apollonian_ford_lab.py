"""
Verification lab for:
1. Apollonian Integer Circle Packings (Complex Descartes Theorem in Z[i], exact tangency,
   and Kontorovich-Oh curvature power law -> Hausdorff dimension D_H ~ 1.305688)
2. Ford Circles & Farey Sequence (SL(2,Z) |ps - qr| = 1 iff mutually tangent, zero overlaps,
   and exact Descartes identity for every Farey mediant triple)
"""
import json
from math import gcd
import numpy as np

# ============================================================
# 1. APOLLONIAN INTEGER GASKET VIA EXACT COMPLEX DESCARTES
# ============================================================
def generate_apollonian(seed_quad, max_b=500):
    """
    seed_quad: list of 4 tuples (b, w_complex) where b is integer curvature and w = b * z.
    Uses exact linear Vieta reflection:
      b4' = 2*(b1 + b2 + b3) - b4
      w4' = 2*(w1 + w2 + w3) - w4
    """
    circles = {}
    def key_of(b, w):
        return (int(round(b)), int(round(w.real * 1000)), int(round(w.imag * 1000)))

    for b, w in seed_quad:
        circles[key_of(b, w)] = (b, w)

    queue = [tuple(seed_quad)]
    max_tangency_err = 0.0
    max_int_err = 0.0

    while queue:
        quad = queue.pop()
        for i in range(4):
            others = [quad[j] for j in range(4) if j != i]
            bi, wi = quad[i]
            b_new = 2 * sum(o[0] for o in others) - bi
            w_new = 2 * sum(o[1] for o in others) - wi
            # ">=" keeps the mirror twin of equal curvature; ">" silently dropped half the packing
            if b_new >= bi and b_new <= max_b:
                k = key_of(b_new, w_new)
                if k not in circles:
                    max_int_err = max(
                        max_int_err,
                        abs(b_new - round(b_new)),
                        abs(w_new.real - round(w_new.real)),
                        abs(w_new.imag - round(w_new.imag)),
                    )
                    z_new = w_new / b_new
                    r_new = 1.0 / b_new
                    for bo, wo in others:
                        zo = wo / bo
                        ro = 1.0 / bo  # negative for outer enclosing circle -> |z_new - zo| = |r_new + ro|
                        dist = abs(z_new - zo)
                        target = abs(r_new + ro)
                        max_tangency_err = max(max_tangency_err, abs(dist - target))
                    circles[k] = (b_new, w_new)
                    queue.append(tuple(others + [(b_new, w_new)]))
    return list(circles.values()), max_tangency_err, max_int_err

# Exact Gaussian-integer seed for (-1, 2, 2, 3):
# Outer: b=-1, z=0 => w=0
# Two radius-1/2 circles: b=2, z=-1/2 => w=-1; b=2, z=+1/2 => w=+1
# Top radius-1/3 circle: b=3, z=+2i/3 => w=+2i (Check dist to (-1/2,0): sqrt(1/4 + 4/9) = 5/6 = 1/2 + 1/3! Dist to origin: 2/3 = 1 - 1/3!)
seed_sym = [(-1, 0 + 0j), (2, -1 + 0j), (2, 1 + 0j), (3, 0 + 2j)]
circs_sym, tang_err_sym, int_err_sym = generate_apollonian(seed_sym, max_b=600)

# Estimate Hausdorff dimension D_H from N(b <= B) ~ C * B^{D_H} over B in [50, 600]
pos_b = np.array(sorted([b for b, _ in circs_sym if b > 0]), dtype=np.float64)
Bs = np.geomspace(50, 600, 40)
Ns = np.array([np.sum(pos_b <= B) for B in Bs], dtype=np.float64)
slope_DH, _ = np.polyfit(np.log(Bs), np.log(Ns), 1)

# Exact Gaussian-integer seed for asymmetric (-6, 11, 14, 15):
# Verify via Complex Descartes!
# Outer: b1=-6, z1=0 => w1=0
# b2=11: place on real axis at r1 - r2 = 1/6 - 1/11 = 5/66 => z2 = 5/66 => w2 = 11*5/66 = 5/6?
# Better: scale-free exact Z[i] coordinates by placing outer circle off-origin?
# Let's check exact seed (-2, 3, 6, 7):
# Outer b=-2 (R=1/2) at z=0 => w=0
# b=3 (R=1/3) at z=-1/6 => w = 3*(-1/6) = -1/2? Wait: multiply centers by 2? No, curvature fixes radius = 1/b!
# For (-1, 2, 2, 3), EVERY w = b*z is an EXACT Gaussian integer in Z[i]! Let's verify (-6, 11, 14, 15) with exact float centers:
def build_seed_quad(b1, b2, b3, b4):
    # b1 < 0 outer circle centered at 0, radius R1 = -1/b1
    r1 = -1.0 / b1
    r2 = 1.0 / b2
    r3 = 1.0 / b3
    z1 = 0.0 + 0.0j
    z2 = complex(-(r1 - r2), 0.0)
    # z3 satisfies |z3| = r1 - r3 and |z3 - z2| = r2 + r3
    d13 = r1 - r3
    d12 = r1 - r2
    d23 = r2 + r3
    # Law of cosines from z1=0, z2=-d12
    x3 = -(d13 ** 2 + d12 ** 2 - d23 ** 2) / (2.0 * d12)
    y3 = np.sqrt(max(0.0, d13 ** 2 - x3 ** 2))
    z3 = complex(x3, y3)
    # Complex Descartes for w4: w4 = w1 + w2 + w3 +/- 2*sqrt(w1*w2 + w2*w3 + w3*w1)
    w1, w2, w3 = b1 * z1, b2 * z2, b3 * z3
    disc = np.sqrt(w1 * w2 + w2 * w3 + w3 * w1)
    # Pick the root whose z4 = w4/b4 has |z4| = r1 - 1/b4
    cand1 = w1 + w2 + w3 + 2.0 * disc
    cand2 = w1 + w2 + w3 - 2.0 * disc
    e1 = abs(abs(cand1 / b4) - (r1 - 1.0 / b4))
    e2 = abs(abs(cand2 / b4) - (r1 - 1.0 / b4))
    w4 = cand1 if e1 < e2 else cand2
    return [(b1, w1), (b2, w2), (b3, w3), (b4, w4)]

seed_asym = build_seed_quad(-6, 11, 14, 15)
circs_asym, tang_err_asym, _ = generate_apollonian(seed_asym, max_b=600)
b_asym_int_err = max(abs(b - round(b)) for b, _ in circs_asym)

# ============================================================
# 2. FORD CIRCLES & FAREY SEQUENCE F_20
# ============================================================
Q_MAX = 20
farey = []
for q in range(1, Q_MAX + 1):
    for p in range(0, q + 1):
        if gcd(p, q) == 1:
            farey.append((p, q))
farey.sort(key=lambda pq: pq[0] / pq[1])

n_f = len(farey)
overlaps = 0
iff_mismatches = 0
tangent_pairs = 0
max_descartes_mediant_err = 0

for i in range(n_f):
    p, q = farey[i]
    x1, y1, r1 = p / q, 1.0 / (2.0 * q * q), 1.0 / (2.0 * q * q)
    for j in range(i + 1, n_f):
        r, s = farey[j]
        x2, y2, r2 = r / s, 1.0 / (2.0 * s * s), 1.0 / (2.0 * s * s)
        dist = np.hypot(x1 - x2, y1 - y2)
        gap = dist - (r1 + r2)
        if gap < -1e-12:
            overlaps += 1
        is_tangent = abs(gap) < 1e-12
        is_sl2z = abs(p * s - q * r) == 1
        if is_tangent != is_sl2z:
            iff_mismatches += 1
        if is_tangent:
            tangent_pairs += 1
            # Verify exact Descartes identity for (line b=0, p/q, r/s, mediant (p+r)/(q+s))
            b1, b2, b3 = 2 * q * q, 2 * s * s, 2 * (q + s) ** 2
            err = abs((b1 + b2 + b3) ** 2 - 2 * (b1 ** 2 + b2 ** 2 + b3 ** 2))
            if err > max_descartes_mediant_err:
                max_descartes_mediant_err = err

out = {
    "apollonian_sym_m1_2_2_3": {
        "circles_b_le_600": len(circs_sym),
        "first_15_curvatures": [int(x) for x in pos_b[:15]],
        "max_gaussian_integer_err_Z_i": float(f"{int_err_sym:.3e}"),
        "max_tangency_err": float(f"{tang_err_sym:.3e}"),
        "estimated_Hausdorff_dim": round(float(slope_DH), 4),
        "mcmullen_exact_dim": 1.3057,
    },
    "apollonian_asym_m6_11_14_15": {
        "circles_b_le_600": len(circs_asym),
        "max_curvature_int_err": float(f"{b_asym_int_err:.3e}"),
        "max_tangency_err": float(f"{tang_err_asym:.3e}"),
    },
    "ford_circles_F20": {
        "num_circles": n_f,
        "pairs_checked": n_f * (n_f - 1) // 2,
        "overlaps": overlaps,
        "tangent_pairs_SL2Z": tangent_pairs,
        "tangent_iff_det1_mismatches": iff_mismatches,
        "max_descartes_mediant_err": int(max_descartes_mediant_err),
    },
}
print(json.dumps(out, indent=2))

# Checks that can fail
assert len(circs_sym) == 1723, len(circs_sym)  # (-1,2,2,3), b <= 600, outer circle included
above = sum(1 for b, w in circs_sym if b > 0 and w.imag > 1e-6)
below = sum(1 for b, w in circs_sym if b > 0 and w.imag < -1e-6)
assert above == below > 800, (above, below)
assert int_err_sym == 0.0 and tang_err_sym < 1e-9
assert abs(slope_DH - 1.3057) < 0.015, slope_DH
assert overlaps == 0 and iff_mismatches == 0 and max_descartes_mediant_err == 0
print("Lab #05 checks passed")

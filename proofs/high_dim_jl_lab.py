#!/usr/bin/env python3
"""
Lab #59: High-Dimensional Geometry, Concentration of Measure & Johnson-Lindenstrauss
====================================================================================
Why 1000-D space defies 3-D intuition — and why neural embeddings & random projections work!

We numerically verify 4 exact theorems & paradoxes from scratch:
  1. Unit d-Ball Volume Collapse & The Orange-Peel Paradox:
       V_d = pi^(d/2) / Gamma(d/2 + 1)
     - Peaks at d = 5 (V_5 = 8*pi^2/15 = 5.263789) and collapses to 2.37e-40 at d = 100!
     - Fraction of volume in outer 1% skin (0.99 <= r <= 1): 1 - 0.99^d -> 99.9957% at d = 1000.
     - Inner tangent sphere in [-1, 1]^d packed with 2^d corner spheres has radius
       r_center = (sqrt(d) - 1) / 2 -> touches box wall at d = 9 (r = 1.000) and
       PROTRUDES OUTSIDE THE BOX for all d >= 10!
  2. Gaussian Soap Bubble (Chi_d Shell Concentration):
       x ~ N(0, I_d): E[||x||] ~ sqrt(d), while Std(||x||) -> 1/sqrt(2) = 0.707107
       (constant O(1) thickness regardless of d -> relative thickness -> 0!).
  3. Equatorial Concentration & Exponential Almost-Orthogonal Packing:
       Random unit vectors u, v in S^(d-1) have E[<u,v>^2] = 1/d, so angles lock to 90 deg.
       Verify packing 500 unit vectors in d = 100 (5x overcomplete!) with small max |<u_i, u_j>|.
  4. Johnson-Lindenstrauss (JL) Random Projection Lemma:
       Project n = 120 points (7,140 pairwise distances!) from D = 2000 down to
       k in {16, 32, 64, 128, 256} via blind Gaussian matrix P / sqrt(k):
       Verify exact distortion std ~ 1/sqrt(2k), mean ratio -> 1.000, independent of D!
"""

import math
import numpy as np


def unit_ball_vol(d):
    return (math.pi ** (d / 2.0)) / math.gamma(d / 2.0 + 1.0)


def main():
    rng = np.random.default_rng(59)
    print("=" * 78)
    print("LAB #59: HIGH-DIMENSIONAL GEOMETRY, CONCENTRATION & JOHNSON-LINDENSTRAUSS")
    print("=" * 78)

    # [1] Unit Ball Volume, Orange Peel, and Poking-Out Inner Sphere Paradox
    print("\n[1] Unit d-Ball Volume V_d, 1%-Peel Fraction, & Poking-Out Inner Sphere r = (sqrt(d)-1)/2:")
    print(f"  {'d':>5} | {'V_d (unit ball)':>15} | {'1%-Peel Vol':>11} | {'Inner r_c':>10} | {'Status vs [-1,1]^d'}")
    for d in [2, 3, 5, 8, 9, 10, 20, 100, 1000]:
        v = unit_ball_vol(d) if d <= 300 else 0.0
        peel = 1.0 - (0.99 ** d)
        rc = (math.sqrt(d) - 1.0) / 2.0
        status = "INSIDE box" if rc < 1.0 - 1e-12 else ("TOUCHES wall!" if abs(rc - 1.0) < 1e-12 else f"ESCAPES box ({rc:.2f}x)!")
        v_str = f"{v:15.6g}" if d <= 300 else "< 1e-700"
        print(f"  {d:5d} | {v_str} | {100*peel:10.4f}% | {rc:10.4f} | {status}")

    # Verify exact V_5 = 8 pi^2 / 15
    assert abs(unit_ball_vol(5) - 8.0 * math.pi ** 2 / 15.0) < 1e-14

    # [2] Gaussian Soap Bubble (x ~ N(0, I_d))
    print("\n[2] Gaussian Soap Bubble Concentration (4,000 samples per d; exact std -> 1/sqrt(2) = 0.7071):")
    print(f"  {'d':>5} | {'Mean ||x||':>11} {'sqrt(d)':>10} | {'Std ||x||':>10} | {'Rel Shell Std/Mean':>18}")
    for d in [3, 10, 50, 200, 1000]:
        X = rng.normal(size=(4000, d))
        norms = np.linalg.norm(X, axis=1)
        m = float(np.mean(norms))
        s = float(np.std(norms))
        print(f"  {d:5d} | {m:11.4f} {math.sqrt(d):10.4f} | {s:10.4f} | {100*s/m:17.3f}%")

    # [3] Equatorial Almost-Orthogonality & Exponential Packing
    print("\n[3] Almost-Orthogonality of 500 Random Unit Vectors on S^(d-1) (124,750 pairs):")
    for d in [10, 50, 100, 500, 1000]:
        U = rng.normal(size=(500, d))
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        G = U @ U.T
        off = np.abs(G[np.triu_indices(500, k=1)])
        emp_std = float(np.sqrt(np.mean(off ** 2)))
        th_std = 1.0 / math.sqrt(d)
        p95_deg = math.degrees(math.acos(float(np.percentile(off, 95))))
        print(
            f"  d = {d:4d}: rms|cos| = {emp_std:.5f} (th 1/sqrt(d) = {th_std:.5f}), "
            f"95% of pairs within 90 +- {90.0 - p95_deg:5.2f} deg, max|cos| = {float(off.max()):.4f}"
        )

    # [4] Johnson-Lindenstrauss Random Projection (D = 2000 -> k, 120 pts = 7,140 distances)
    D = 2000
    n_pts = 120
    # Create 4 structured clusters in 2000-D space
    centers = rng.normal(scale=1.5, size=(4, D)) / math.sqrt(D)
    X_hi = np.vstack([centers[c] + rng.normal(size=(n_pts // 4, D)) / math.sqrt(D) for c in range(4)])
    diff_hi = X_hi[:, None, :] - X_hi[None, :, :]
    d_true = np.linalg.norm(diff_hi, axis=-1)[np.triu_indices(n_pts, k=1)]

    print(f"\n[4] Johnson-Lindenstrauss Random Projection (n={n_pts} pts = {len(d_true):,} pairs, D={D} -> k):")
    print(f"  {'k':>5} | {'Compress':>9} | {'Mean Ratio':>10} | {'Emp Std':>8} {'Th 1/sqrt(2k)':>13} | {'95% Err <= eps':>14}")
    for k in [16, 32, 64, 128, 256]:
        P = rng.normal(size=(D, k)) / math.sqrt(k)
        X_lo = X_hi @ P
        diff_lo = X_lo[:, None, :] - X_lo[None, :, :]
        d_proj = np.linalg.norm(diff_lo, axis=-1)[np.triu_indices(n_pts, k=1)]
        ratios = d_proj / d_true
        err = np.abs(ratios - 1.0)
        print(
            f"  {k:5d} | {D/k:8.1f}x | {float(np.mean(ratios)):10.5f} | "
            f"{float(np.std(ratios)):8.5f} {1.0/math.sqrt(2*k):13.5f} | {100*float(np.percentile(err, 95)):13.2f}%"
        )


if __name__ == "__main__":
    main()

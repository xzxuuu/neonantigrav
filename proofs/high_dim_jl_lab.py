#!/usr/bin/env python3
"""
Lab #59: High-Dimensional Geometry, Concentration of Measure & Johnson-Lindenstrauss
====================================================================================
How high-dimensional space differs from 3-D intuition.

Numerical illustrations of 4 standard facts (the formulas are proven; the samples are samples):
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
       Compare the distortion std with its large-k value 1/sqrt(2k), from many random matrices.
       (One draw can land unusually close.)
"""

import math
import json
import shutil
import subprocess
from pathlib import Path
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

    results = {"V5": unit_ball_vol(5)}
    # [2] Gaussian Soap Bubble (x ~ N(0, I_d))
    print("\n[2] Gaussian Soap Bubble Concentration (4,000 samples per d; exact std -> 1/sqrt(2) = 0.7071):")
    print(f"  {'d':>5} | {'Mean ||x||':>11} {'sqrt(d)':>10} | {'Std ||x||':>10} | {'Rel Shell Std/Mean':>18}")
    for d in [3, 10, 50, 200, 1000]:
        X = rng.normal(size=(4000, d))
        norms = np.linalg.norm(X, axis=1)
        m = float(np.mean(norms))
        s = float(np.std(norms))
        results[f"shell_{d}"] = s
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
        results[f"cos_{d}"] = (emp_std, 90.0 - p95_deg)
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


    # the spread of the std over 40 independent projections at k = 128
    stds, sq_dev = [], []
    for _ in range(40):
        P = rng.normal(size=(D, 128)) / math.sqrt(128)
        X_lo = X_hi @ P
        sq = np.sum(X_lo * X_lo, axis=1)
        d_proj = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X_lo @ X_lo.T, 0))[np.triu_indices(n_pts, k=1)]
        stds.append(float(np.std(d_proj / d_true)))
        sq_dev.append(float(np.mean((d_proj / d_true - 1.0) ** 2)))
    print(f"  k = 128 over 40 matrices: std {min(stds):.4f} to {max(stds):.4f}, mean {np.mean(stds):.4f} (1/sqrt(256) = 0.0625)")
    rms = math.sqrt(np.mean(sq_dev))
    print(f"  Within one matrix the std is usually a little low (all pairs share it); rms of ratio - 1 over matrices: {rms:.4f}")
    results.update(stds=stds, rms=rms)
    return results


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
let seed = 59;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root') } };
const end = src.lastIndexOf('})();');
const names = ['log10BallVol', 'angleBand95', 'switchTab', 'jlK', 'runJLProjection', 'ratios'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const out = { vol: {}, band: {}, jl: [] };
for (const d of [2, 5, 100, 255, 289, 1000]) out.vol[d] = x.log10BallVol(d);
for (const d of [2, 3, 10, 100, 1000]) out.band[d] = x.angleBand95(d);
x.switchTab('jl');
for (let t = 0; t < 12; t++) { x.runJLProjection(); const r = x.ratios, m = r.reduce((a, b) => a + b, 0) / r.length; out.jl.push([m, Math.sqrt(r.reduce((a, b) => a + (b - m) ** 2, 0) / r.length)]); }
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


def check(r):
    assert abs(r["V5"] - 8 * math.pi ** 2 / 15) < 1e-12
    assert abs(r["shell_1000"] - 2 ** -0.5) < 0.03
    assert abs(r["cos_1000"][0] - 1000 ** -0.5) < 2e-4 and abs(r["cos_1000"][1] - 3.55) < 0.1
    assert 0.04 < min(r["stds"]) and max(r["stds"]) < 0.085 and max(r["stds"]) - min(r["stds"]) > 0.008
    assert abs(r["rms"] - 0.0625) < 0.006 and np.mean(r["stds"]) < r["rms"]

    page, got = run_page("high_dim_jl_viz.html")
    for gone in ("1e-180", "Why LLM Superposition works", "Miracle", "explode"):
        assert gone not in page, gone
    if got is None:
        return
    for d, lv in got["vol"].items():
        d = int(d)
        assert abs(lv - (d / 2 * math.log(math.pi) - math.lgamma(d / 2 + 1)) / math.log(10)) < 1e-8, d
    rng = np.random.default_rng(1)
    for d, band in got["band"].items():                       # exact band against a direct sample
        u = rng.normal(size=(200000 if int(d) <= 100 else 20000, int(d)))
        sample = math.degrees(math.asin(float(np.percentile(np.abs(u[:, 0]) / np.linalg.norm(u, axis=1), 95))))
        assert abs(sample - band) < (0.35 if int(d) <= 100 else 0.15), (d, band, sample)
    assert abs(got["band"]["2"] - 85.5) < 0.05 and abs(got["band"]["3"] - 71.8) < 0.05
    assert all(abs(m - 1) < 0.08 and 0.06 < sd < 0.12 for m, sd in got["jl"]), got["jl"]
    print({"page_band_deg": {k: round(v, 2) for k, v in got["band"].items()}, "log10_V_1000": round(got["vol"]["1000"], 1)})


if __name__ == "__main__":
    check(main())
    print("Lab #59 checks passed")

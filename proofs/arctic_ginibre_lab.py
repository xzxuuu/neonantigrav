"""
Verification lab for Emergent Circles from Pure Randomness:
1. Arctic Circle Theorem (Exact Jockusch-Propp-Shor Domino Shuffling on an order-40 Aztec Diamond)
2. Ginibre Circular Law, Girko-Sommers Elliptic Law, and Wigner Semicircle (Gaussian & Bernoulli Universality)
"""
import json
import numpy as np

rng = np.random.default_rng(1998)

# ============================================================
# 1. EXACT PROPP DOMINO SHUFFLING FOR AZTEC DIAMOND OF ORDER N
# ============================================================
# Coordinate convention:
# Order-k Aztec diamond consists of 2x2-indexed squares (x, y) with x, y in [-k, k-1]
# satisfying |x + 0.5| + |y + 0.5| <= k.
# Checkerboard coloring: cell (x, y) is BLACK if (x + y + k) % 2 == 0, else WHITE.
# Convention used here, on the integer grid (r, c) in [0..2k-1]:
# Cell (r, c) is inside A_k iff |r - (k - 0.5)| + |c - (k - 0.5)| <= k.
# Four domino types determined by which end sits on the BLACK square (where (r + c) % 2 == k % 2?):
# Let's use the cleanest standard active-block formulation:
# Maintain dominoes as a dict or grid of cell states:
#   0 = empty, 1 = North (horizontal, moves UP r-1), 2 = South (horizontal, moves DOWN r+1),
#   3 = West (vertical, moves LEFT c-1), 4 = East (vertical, moves RIGHT c+1).
# A domino covers 2 adjacent cells; we store its anchor (top-left cell) + direction:
#   In A_k (size 2k x 2k, centered at k-0.5):
#   Define parity: a 2x2 block with top-left (r, c) is an "active" (even) block of A_k
#   iff (r + c) % 2 == (k - 1) % 2 and all 4 cells lie inside A_k!
#   Let's verify for k=1: grid 2x2, (r,c) in {0,1}x{0,1}. Top-left (0,0) has (0+0)%2 = 0 == (1-1)%2!
#   When a horizontal pair fills an active 2x2 block at (r,c):
#     top domino at (r, c)-(r, c+1) is NORTH (slides to r-1)
#     bottom domino at (r+1, c)-(r+1, c+1) is SOUTH (slides to r+1)
#   When a vertical pair fills an active 2x2 block at (r,c):
#     left domino at (r, c)-(r+1, c) is WEST (slides to c-1)
#     right domino at (r, c+1)-(r+1, c+1) is EAST (slides to c+1)
#   After expanding grid from 2k to 2(k+1) (shift all coords by +1,+1):
#     1) Delete collisions (any N at (r,c) directly below an S at (r-1,c), or W directly right of E -> i.e. within an old odd block!)
#     2) Slide every surviving domino by 1 in its direction (N: r-1, S: r+1, W: c-1, E: c+1)
#     3) Fill every empty active 2x2 block of A_{k+1} randomly with (N+S) or (W+E)!

def aztec_shuffle(N, cut=1.07):
    # Represent dominoes as list of (r, c, kind) in current A_k coordinates [0..2k-1]
    # kind: 'N' covers (r,c),(r,c+1); 'S' covers (r,c),(r,c+1); 'W' covers (r,c),(r+1,c); 'E' covers (r,c),(r+1,c)
    dominoes = []

    def in_aztec(r, c, k):
        return abs(r - (k - 0.5)) + abs(c - (k - 0.5)) <= k + 1e-9

    for k in range(1, N + 1):
        # 1) Shift old A_{k-1} dominoes into A_k frame (+1, +1) and remove colliding pairs
        # Collisions occur when an S domino sits immediately above an N domino (same c, r_N = r_S + 1),
        # or an E domino sits immediately left of a W domino (same r, c_W = c_E + 1).
        occ = {}
        for r, c, kind in dominoes:
            occ[(r + 1, c + 1, kind)] = True

        survivors = []
        for (r, c, kind) in list(occ.keys()):
            if kind == 'N' and (r - 1, c, 'S') in occ:
                continue
            if kind == 'S' and (r + 1, c, 'N') in occ:
                continue
            if kind == 'W' and (r, c - 1, 'E') in occ:
                continue
            if kind == 'E' and (r, c + 1, 'W') in occ:
                continue
            # 2) Slide survivor by 1 unit in its direction
            if kind == 'N':
                survivors.append((r - 1, c, 'N'))
            elif kind == 'S':
                survivors.append((r + 1, c, 'S'))
            elif kind == 'W':
                survivors.append((r, c - 1, 'W'))
            elif kind == 'E':
                survivors.append((r, c + 1, 'E'))

        # Mark occupied cells in A_k (2k x 2k)
        M = 2 * k
        filled = np.zeros((M, M), dtype=np.int8)
        for r, c, kind in survivors:
            filled[r, c] += 1
            if kind in ('N', 'S'):
                filled[r, c + 1] += 1
            else:
                filled[r + 1, c] += 1

        # 3) Fill every empty active 2x2 block of A_k
        # Active 2x2 blocks have top-left (r, c) with (r + c) % 2 == (k - 1) % 2
        par = (k - 1) % 2
        for r in range(M - 1):
            for c in range(M - 1):
                if (r + c) % 2 != par:
                    continue
                if not (in_aztec(r, c, k) and in_aztec(r, c + 1, k) and in_aztec(r + 1, c, k) and in_aztec(r + 1, c + 1, k)):
                    continue
                if filled[r, c] == 0:
                    # Must be completely empty 2x2 block!
                    if rng.random() < 0.5:
                        survivors.append((r, c, 'N'))
                        survivors.append((r + 1, c, 'S'))
                    else:
                        survivors.append((r, c, 'W'))
                        survivors.append((r, c + 1, 'E'))
                    filled[r, c] += 1
                    filled[r, c + 1] += 1
                    filled[r + 1, c] += 1
                    filled[r + 1, c + 1] += 1

        dominoes = survivors

    # Verify exact tiling of A_N: every cell in A_N covered exactly once, 0 outside!
    M = 2 * N
    cover = np.zeros((M, M), dtype=np.int8)
    for r, c, kind in dominoes:
        cover[r, c] += 1
        if kind in ('N', 'S'):
            cover[r, c + 1] += 1
        else:
            cover[r + 1, c] += 1

    inside_mask = np.zeros((M, M), dtype=bool)
    for r in range(M):
        for c in range(M):
            if in_aztec(r, c, N):
                inside_mask[r, c] = True

    exact_cover = bool(np.all(cover[inside_mask] == 1) and np.all(cover[~inside_mask] == 0))

    # Check Arctic Circle (radius R = N / sqrt(2)) frozen outside vs liquid inside
    R_arctic = N / np.sqrt(2.0)
    center = N - 0.5
    frozen_total = 0
    frozen_match = 0
    liquid_counts = {'N': 0, 'S': 0, 'W': 0, 'E': 0}

    for r, c, kind in dominoes:
        dr = (r + (0.5 if kind in ('W', 'E') else 0.0)) - center
        dc = (c + (0.5 if kind in ('N', 'S') else 0.0)) - center
        rad = np.hypot(dr, dc)
        if rad > cut * R_arctic:
            frozen_total += 1
            # Expected frozen corner orientation:
            if abs(dr) > abs(dc):
                expected = 'N' if dr < 0 else 'S'
            else:
                expected = 'W' if dc < 0 else 'E'
            if kind == expected:
                frozen_match += 1
        elif rad < 0.85 * R_arctic:
            liquid_counts[kind] += 1

    liq_tot = sum(liquid_counts.values())
    liq_fracs = {k: round(v / liq_tot, 4) for k, v in liquid_counts.items()}

    return {
        "order_N": N,
        "num_dominoes": len(dominoes),
        "exact_tiling_verified": exact_cover,
        "log10_total_tilings": round((N * (N + 1) / 2) * np.log10(2.0), 2),
        "arctic_radius": round(float(R_arctic), 4),
        "frozen_share_beyond_cut": round(frozen_match / max(1, frozen_total), 5),
        "cut_in_units_of_the_arctic_radius": cut,
        "inside_liquid_orientations": liq_fracs,
    }

aztec_res = aztec_shuffle(40)

# ============================================================
# 2. GINIBRE CIRCULAR LAW, ELLIPTIC LAW & WIGNER SEMICIRCLE
# ============================================================
def elliptic_ginibre_eigs(N=400, tau=0.0, dist="gaussian"):
    def rand_herm():
        if dist == "gaussian":
            A = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / np.sqrt(2.0)
        else:
            # Pure coin-flip Rademacher (+/-1 +/- i)/sqrt(2) -> Tao-Vu universality!
            A = (rng.choice([-1.0, 1.0], (N, N)) + 1j * rng.choice([-1.0, 1.0], (N, N))) / np.sqrt(2.0)
        return (A + A.conj().T) / np.sqrt(2.0 * N)

    H = rand_herm()
    K = rand_herm()
    M = np.sqrt(0.5 * (1.0 + tau)) * H + 1j * np.sqrt(0.5 * (1.0 - tau)) * K
    eigs = np.linalg.eigvals(M)
    a = 1.0 + tau
    b = 1.0 - tau
    if abs(tau) < 0.999:
        ell_r2 = (eigs.real / a) ** 2 + (eigs.imag / b) ** 2
        inside_frac = float(np.mean(ell_r2 <= 1.06 ** 2))
        mean_r2 = float(np.mean(ell_r2))
    else:
        inside_frac = float(np.mean(np.abs(eigs.real) <= 2.05))
        mean_r2 = float(np.mean((eigs.real / 2.0) ** 2))
    return {
        "N": N,
        "tau": tau,
        "dist": dist,
        "inside_support_frac": round(inside_frac, 4),
        "mean_normalized_r2": round(mean_r2, 4),  # exact uniform disk/ellipse = 0.5000; semicircle = 0.2500!
        "max_abs_imag": float(f"{np.max(np.abs(eigs.imag)):.3e}"),
    }

rmt_results = {
    "circular_gaussian_tau0": elliptic_ginibre_eigs(400, tau=0.0, dist="gaussian"),
    "circular_bernoulli_tau0": elliptic_ginibre_eigs(400, tau=0.0, dist="bernoulli"),
    "elliptic_tau0.5": elliptic_ginibre_eigs(400, tau=0.5, dist="gaussian"),
    "wigner_semicircle_tau1": elliptic_ginibre_eigs(400, tau=1.0, dist="gaussian"),
}

out = {
    "arctic_circle_aztec": aztec_res,
    "random_matrix_laws": rmt_results,
}
print(json.dumps(out, indent=2))

# ============================================================
# Checks that can fail
# ============================================================
import shutil
import subprocess
from pathlib import Path

at_circle = [aztec_shuffle(36, cut=1.0)["frozen_share_beyond_cut"] for _ in range(30)]
assert aztec_res["exact_tiling_verified"] and aztec_res["frozen_share_beyond_cut"] > 0.99
assert 0.97 < np.mean(at_circle) < 0.995                  # right at the circle: nearly, not exactly, all frozen
r = rmt_results
for key, mean_r2 in (("circular_gaussian_tau0", 0.5), ("circular_bernoulli_tau0", 0.5), ("elliptic_tau0.5", 0.5),
                     ("wigner_semicircle_tau1", 0.25)):
    assert r[key]["inside_support_frac"] > 0.95 and abs(r[key]["mean_normalized_r2"] - mean_r2) < 0.03, key

page = (Path(__file__).resolve().parent.parent / "labs" / "arctic_ginibre_viz.html").read_text()
if shutil.which("node"):
    cut = lambda a, b: page[page.index(a):page.index(b)]
    js = "\n".join([
        "let seed = 21; Math.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;",
        cut("  const MAX_AZ", "  function resetAztec"),
        cut("  // Share of dominoes centred outside", "  const azCanvas"),
        cut("  const N_RMT", "  const rmtCanvas"),
        cut("  const HIST_LO", "  function drawRMT"),
        r"""
        const out = { shares: [], cover: true };
        for (let t = 0; t < 30; t++) {
          azOrder = 0; azDominoes = [];
          for (let i = 0; i < MAX_AZ; i++) azStepOnce();
          const M = 2 * MAX_AZ, c = new Array(M * M).fill(0);
          for (const d of azDominoes) { c[d.r * M + d.c]++; c[d.k < 2 ? d.r * M + d.c + 1 : (d.r + 1) * M + d.c]++; }
          for (let r = 0; r < M; r++) for (let k = 0; k < M; k++) if (c[r * M + k] !== (inAztec(r, k, MAX_AZ) ? 1 : 0)) out.cover = false;
          out.shares.push(frozenOutside(azDominoes, MAX_AZ));
        }
        const bins = new Array(HIST_N).fill(0);
        out.disk = [];
        for (const dist of ['gauss', 'coin']) {
          rmtDist = dist;
          for (let t = 0; t < 6; t++) {
            generateBaseMatrices();
            tau = 0; solveRMT();
            out.disk.push(curEigs.reduce((a, [x, y]) => a + x * x + y * y, 0) / N_RMT);
            tau = 1; solveRMT();
            lineHistogram(curEigs.map(e => e[0])).forEach((v, i) => bins[i] += v / 12);
          }
        }
        out.bins = bins;
        out.theory = bins.map((_, i) => { let s = 0; for (let k = 0; k < 20; k++) s += semicircle(HIST_LO + (i + (k + 0.5) / 20) * HIST_W); return s / 20; });
        console.log(JSON.stringify(out));
        """])
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert got["cover"] and 0.97 < np.mean(got["shares"]) < 0.995
    assert abs(np.mean(got["shares"]) - np.mean(at_circle)) < 0.006
    assert all(abs(x - 0.5) < 0.08 for x in got["disk"])
    assert max(abs(a - b) for a, b in zip(got["bins"], got["theory"])) < 0.05
    print(json.dumps({"page_frozen_outside_circle_n36_mean": round(float(np.mean(got["shares"])), 4),
                      "script_same": round(float(np.mean(at_circle)), 4),
                      "page_histogram_max_gap_from_semicircle": round(max(abs(a - b) for a, b in zip(got["bins"], got["theory"])), 4)}))
else:
    print("node not found: page code not run")

print("Lab #37 checks passed")

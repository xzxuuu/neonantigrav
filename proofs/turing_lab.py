import json
import math
import zlib
import numpy as np

# ============================================================
# 1. ELEMENTARY CELLULAR AUTOMATA: ENTROPY vs. STRUCTURE
#    Compare Rule 250 (Periodic), Rule 90 (Fractal Sierpinski),
#    Rule 110 (Turing Complete!), Rule 30 (Chaotic)
# ============================================================
def run_eca(rule_num, width=256, steps=256, seed_mode="random"):
    rng = np.random.default_rng(2026)
    grid = np.zeros((steps, width), dtype=np.uint8)
    if seed_mode == "single":
        grid[0, width // 2] = 1
    else:
        grid[0] = rng.integers(0, 2, size=width, dtype=np.uint8)

    lut = np.array([(rule_num >> i) & 1 for i in range(8)], dtype=np.uint8)
    for t in range(steps - 1):
        row = grid[t]
        left = np.roll(row, 1)
        right = np.roll(row, -1)
        idx = (left << 2) | (row << 1) | right
        grid[t + 1] = lut[idx]
    return grid

def analyze_grid(grid):
    # Use second half (after transient) for equilibrium statistics
    sub = grid[grid.shape[0] // 2 :]
    flat = sub.reshape(-1)
    p1 = float(np.mean(flat))
    # 4-bit spatial block entropy H_4 (max = 4.0 bits)
    counts = np.zeros(16, dtype=np.int64)
    for row in sub:
        blocks = (row[:-3] << 3) | (row[1:-2] << 2) | (row[2:-1] << 1) | row[3:]
        for b in blocks:
            counts[b] += 1
    probs = counts[counts > 0] / np.sum(counts)
    h4 = float(-np.sum(probs * np.log2(probs)))

    # Lempel-Ziv / zlib compressibility ratio (normalized bytes per cell)
    packed = np.packbits(flat).tobytes()
    comp_ratio = len(zlib.compress(packed, level=9)) / len(packed)
    return {
        "density_p1": round(p1, 4),
        "block_entropy_H4_bits": round(h4, 4),
        "zlib_complexity_ratio": round(comp_ratio, 4),
    }

eca_stats = {}
for name, rnum in [("Rule_250_Periodic", 250), ("Rule_90_Fractal", 90), ("Rule_110_Turing_Complete", 110), ("Rule_30_Chaos", 30)]:
    g = run_eca(rnum, width=256, steps=256, seed_mode="random")
    eca_stats[name] = analyze_grid(g)
    # on a ring of 256 = 2^8 cells Rule 90 always dies out, so it is measured on 257
    if rnum == 90:
        eca_stats[name] = analyze_grid(run_eca(rnum, width=257, steps=256, seed_mode="random"))

# Also verify exact Hausdorff dimension of single-seed Rule 90 (Sierpinski gasket)
g90 = run_eca(90, width=513, steps=256, seed_mode="single")
# Count active cells in first 128 rows vs first 256 rows -> ratio should be 3.0!
c128 = int(np.sum(g90[:128]))
c256 = int(np.sum(g90[:256]))
sierpinski_dim = math.log(c256 / c128) / math.log(2.0)

# ============================================================
# 2. DO THE PAGE'S GRAY-SCOTT PRESETS HAVE A TURING INSTABILITY?
#    u' = u + Du*L u - u v^2 + F (1 - u),  v' = v + Dv*L v + u v^2 - (F + k) v   (time step 1)
#    L is the page's 9-point Laplacian. A Turing instability needs a uniform state that is
#    stable without diffusion (wave number 0) and unstable for some other wave vector.
# ============================================================
Du, Dv, G_SIDE = 0.16, 0.08, 76
PRESETS = {"coral": (0.0545, 0.0620), "mitosis": (0.0367, 0.0649), "spots": (0.0300, 0.0620)}


def uniform_states(F, k):
    states = [(1.0, 0.0)]
    disc = 1.0 - 4.0 * (F + k) ** 2 / F
    if disc >= 0:
        for sign in (-1.0, 1.0):
            u = 0.5 * (1.0 + sign * math.sqrt(disc))
            states.append((u, F * (1.0 - u) / (F + k)))
    return states


def multiplier(u, v, F, k, kx, ky):
    lap = 0.4 * (math.cos(kx) + math.cos(ky)) + 0.2 * math.cos(kx) * math.cos(ky) - 1.0
    J = np.array([[-v * v - F + Du * lap, -2 * u * v], [v * v, 2 * u * v - (F + k) + Dv * lap]])
    return float(np.max(np.abs(np.linalg.eigvals(np.eye(2) + J))))


waves = [2 * math.pi * n / G_SIDE for n in range(G_SIDE // 2 + 1)]
turing_info = {}
for name, (F, k) in PRESETS.items():
    rows = []
    for u, v in uniform_states(F, k):
        flat = multiplier(u, v, F, k, 0.0, 0.0)
        worst = max(multiplier(u, v, F, k, kx, ky) for kx in waves for ky in waves if kx or ky)
        rows.append({"u": round(u, 4), "v": round(v, 4), "growth_uniform": round(flat, 5),
                     "largest_growth_patterned": round(worst, 5),
                     "turing_unstable": bool(flat < 1 - 1e-9 and worst > 1 + 1e-9)})
    turing_info[name] = rows

print(json.dumps({
    "eca_comparison": eca_stats,
    "rule90_sierpinski_dim": round(sierpinski_dim, 6),
    "exact_ln3_over_ln2": round(math.log(3.0) / math.log(2.0), 6),
    "gray_scott_uniform_states": turing_info
}, indent=2))

# ============================================================
# Checks that can fail
# ============================================================
import shutil
import subprocess
from pathlib import Path

assert abs(sierpinski_dim - math.log2(3)) < 1e-9
assert not any(row["turing_unstable"] for rows in turing_info.values() for row in rows)
assert eca_stats["Rule_90_Fractal"]["density_p1"] > 0.2
assert eca_stats["Rule_110_Turing_Complete"]["zlib_complexity_ratio"] < eca_stats["Rule_30_Chaos"]["zlib_complexity_ratio"]

page = (Path(__file__).resolve().parent.parent / "labs" / "turing_dual_viz.html").read_text()
if shutil.which("node"):
    cut = lambda a, b: page[page.index(a):page.index(b)]
    js = "\n".join([
        "const document = { getElementById: () => ({}) };",
        "let seed = 3; Math.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;",
        cut("    const ECA_SEED", "    const ecaCanvas"),
        r"""
        (async () => {
          const out = { dim: rule90Dimension(), eca: {}, gs: {} };
          for (const r of [110, 90, 30]) {
            curRule = r; runECA();
            out.eca[r] = { H: blockEntropy(ecaGrid), zip: await compressedRatio(ecaGrid),
                           packed: Array.from(packLowerHalf(ecaGrid)), grid: Array.from(ecaGrid) };
          }
          const top = () => V.reduce((m, v) => Math.max(m, v), 0);
          for (const name of Object.keys(PRESETS)) {
            curMorph = name;
            seedCircumpunct(); stepGrayScott(4000); const seeded = top();
            seedNoise(); stepGrayScott(4000);
            out.gs[name] = { seeded, noise: top() };
          }
          console.log(JSON.stringify(out));
        })();
        """])
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert got["dim"]["c64"] == 729 and got["dim"]["c32"] == 243
    for r, d in got["eca"].items():
        grid = np.array(d.pop("grid"), dtype=np.uint8).reshape(148, 192)
        lut = np.array([(int(r) >> i) & 1 for i in range(8)], dtype=np.uint8)
        assert all(np.array_equal(grid[t + 1], lut[(np.roll(grid[t], 1) << 2) | (grid[t] << 1) | np.roll(grid[t], -1)])
                   for t in range(147))
        mine = analyze_grid(grid)                       # same measurements as above, on the page's own picture
        assert abs(mine["block_entropy_H4_bits"] - d["H"]) < 1e-3
        packed = np.packbits(grid[74:].reshape(-1)).tobytes()
        assert list(packed) == d.pop("packed")
        assert abs(len(zlib.compress(packed)) / len(packed) - d["zip"]) < 0.05
    for name, d in got["gs"].items():
        assert d["seeded"] > 0.2 and d["noise"] < 0.001, (name, d)
    print(json.dumps({"page_eca": {r: {k: round(v, 3) for k, v in d.items()} for r, d in got["eca"].items()},
                      "page_gray_scott_max_v": got["gs"]}))
else:
    print("node not found: page code not run")

print("Lab #34 checks passed")

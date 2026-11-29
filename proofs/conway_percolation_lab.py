import json
import math
import numpy as np
from collections import Counter, deque
from scipy.ndimage import label

# ============================================================
# 1. CONWAY'S GAME OF LIFE: R-PENTOMINO METHUSELAH (5 CELLS!)
#    Simulate 1,200 generations on the unbounded plane and track the population
#    from 5 cells to the peak and the settled state
# ============================================================
def life_step(cells):
    """One generation on the unbounded plane; cells is a set of (x, y)."""
    count = Counter((x + dx, y + dy) for x, y in cells for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy)
    return {c for c, n in count.items() if n == 3 or (n == 2 and c in cells)}


cells = {(0, -1), (1, -1), (-1, 0), (0, 0), (0, 1)}      # the R-pentomino
pops = [len(cells)]
for g in range(1200):
    cells = life_step(cells)
    pops.append(len(cells))

peak_pop = int(max(pops))
peak_gen = int(np.argmax(pops))

# ============================================================
# 2. 2D SQUARE-LATTICE SITE PERCOLATION PHASE TRANSITION
#    Threshold p_c ~ 0.592746 (numerical); D = 91/48 is proved for the triangular lattice, expected here
# ============================================================
rng = np.random.default_rng(2026)
Lp = 64

def find_spanning_cluster(occ):
    n = occ.shape[0]
    visited = np.zeros((n, n), dtype=np.uint8)
    q = deque()
    for x in range(n):
        if occ[0, x]:
            visited[0, x] = 1
            q.append((0, x))
    spans = False
    cells = []
    while q:
        y, x = q.popleft()
        cells.append((y, x))
        if y == n - 1:
            spans = True
        for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
            if 0 <= ny < n and 0 <= nx < n and occ[ny, nx] and not visited[ny, nx]:
                visited[ny, nx] = 1
                q.append((ny, nx))
    return spans, visited

ps = [0.45, 0.52, 0.56, 0.5927, 0.62, 0.66, 0.72]
span_probs = []
for p in ps:
    hits = 0
    for _ in range(50):
        occ = rng.random((Lp, Lp)) < p
        sp, _ = find_spanning_cluster(occ)
        if sp:
            hits += 1
    span_probs.append(round(hits / 50.0, 3))

# Finite-size scaling M(L) ~ L^D of the cluster that joins top to bottom at p_c (only that cluster)
pc = 0.592746
Ls = [16, 32, 64, 128]
SAMPLES = 2000


def spanning_mass(occ):
    lab, _ = label(occ)
    spanning = (set(lab[0]) & set(lab[-1])) - {0}
    return int(np.isin(lab, list(spanning)).sum()) if spanning else 0


mean_masses = []
for LL in Ls:
    ms = []
    while len(ms) < SAMPLES:
        m = spanning_mass(rng.random((LL, LL)) < pc)
        if m:
            ms.append(m)
    mean_masses.append(float(np.mean(ms)))

df_est = float(np.polyfit(np.log(Ls), np.log(mean_masses), 1)[0])

print(json.dumps({
    "r_pentomino_start_cells": 5,
    "r_pentomino_peak_population": peak_pop,
    "r_pentomino_peak_gen": peak_gen,
    "r_pentomino_pop_at_gen_1200": pops[-1],
    "percolation_ps": ps,
    "percolation_spanning_prob": span_probs,
    "percolation_critical_masses_L16_32_64_128": [round(m, 1) for m in mean_masses],
    "measured_fractal_dim_Df": round(df_est, 4),
    "infinite_lattice_value_91_over_48": round(91.0 / 48.0, 4)
}, indent=2))

# ============================================================
# Checks that can fail
# ============================================================
import shutil
import subprocess
from pathlib import Path

assert peak_pop == 319 and peak_gen == 821 and set(pops[1103:]) == {116}
assert span_probs[0] < 0.05 and span_probs[-1] > 0.95
assert 1.82 < df_est < 1.90                              # finite sizes sit a little under 91/48

page = (Path(__file__).resolve().parent.parent / "labs" / "conway_percolation_viz.html").read_text()
assert "1.892" not in page and "370" not in page
if shutil.which("node"):
    cut = lambda a, b: page[page.index(a):page.index(b)]
    js = "\n".join([
        "const document = { querySelectorAll: () => [] };",
        "let seed = 9; Math.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;",
        cut("    const GW = 64", "    // ========================================================\n    // 2."),
        cut("    const PL = 60;", "    const golCanvas"),
        r"""
        const out = { rp: rPentominoHistory() };
        loadGol('gun');
        out.gun = [];
        for (let g = 1; g <= 600; g++) { stepGol(); if (g % 30 === 0) out.gun.push(live.size); }
        loadGol('pulsar');
        const start = [...live].sort().join();
        out.pulsar = [];
        for (let g = 1; g <= 3; g++) { stepGol(); out.pulsar.push([...live].sort().join() === start); }
        for (let k = 0; k < 400; k++) sampleDimension();
        out.df = dimensionEstimate();
        rerollPerc();
        // the page's spanning cluster against its own sample count of the same field
        out.field = Array.from(randField);
        out.span = computePercolation(0.62).spanSize;
        console.log(JSON.stringify(out));
        """])
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert got["rp"]["pops"] == pops
    gun = got["gun"]
    assert all(b - a == 5 for a, b in zip(gun, gun[1:]))          # one new glider of 5 cells every 30 generations
    assert got["pulsar"] == [False, False, True]
    assert 1.78 < got["df"] < 1.93
    field = np.array(got["field"], dtype=np.float32).reshape(60, 60)
    assert got["span"] == spanning_mass(field < 0.62)
    print(json.dumps({"page_r_pentomino": {k: got["rp"][k] for k in ("peak", "peakGen", "final")},
                      "page_gun_cells_every_30": gun[:3] + gun[-1:], "page_df_400_samples": round(got["df"], 3)}))
else:
    print("node not found: page code not run")

print("Lab #36 checks passed")

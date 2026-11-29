import json
import math
import numpy as np
from collections import deque

# ============================================================
# 1. CONWAY'S GAME OF LIFE: R-PENTOMINO METHUSELAH (5 CELLS!)
#    Simulate 1,150 generations and track population explosion
#    from 5 cells -> peak -> 1,103-generation stabilization!
# ============================================================
L_gol = 180
grid = np.zeros((L_gol, L_gol), dtype=np.uint8)
c = L_gol // 2
# Classic 5-cell R-pentomino
for dy, dx in [(-1, 0), (-1, 1), (0, -1), (0, 0), (1, 0)]:
    grid[c + dy, c + dx] = 1

pops = [int(np.sum(grid))]
for g in range(1150):
    nbrs = (
        np.roll(np.roll(grid, 1, 0), 1, 1) + np.roll(grid, 1, 0) + np.roll(np.roll(grid, 1, 0), -1, 1)
        + np.roll(grid, 1, 1) + np.roll(grid, -1, 1)
        + np.roll(np.roll(grid, -1, 0), 1, 1) + np.roll(grid, -1, 0) + np.roll(np.roll(grid, -1, 0), -1, 1)
    )
    grid = (((grid == 1) & ((nbrs == 2) | (nbrs == 3))) | ((grid == 0) & (nbrs == 3))).astype(np.uint8)
    pops.append(int(np.sum(grid)))

peak_pop = int(max(pops))
peak_gen = int(np.argmax(pops))

# ============================================================
# 2. 2D SQUARE-LATTICE SITE PERCOLATION PHASE TRANSITION
#    Exact threshold p_c = 0.592746, exact spanning cluster fractal dim D_f = 91/48 = 1.89583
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

# Measure finite-size scaling mass M(L) ~ L^{D_f} of critical spanning cluster at p_c = 0.592746
pc = 0.592746
Ls = [16, 32, 64, 128]
mean_masses = []
for LL in Ls:
    ms = []
    while len(ms) < 25:
        occ = rng.random((LL, LL)) < pc
        sp, vis = find_spanning_cluster(occ)
        if sp:
            ms.append(int(np.sum(vis)))
    mean_masses.append(float(np.mean(ms)))

df_est = float(np.polyfit(np.log(Ls), np.log(mean_masses), 1)[0])

print(json.dumps({
    "r_pentomino_start_cells": 5,
    "r_pentomino_peak_population": peak_pop,
    "r_pentomino_peak_gen": peak_gen,
    "r_pentomino_pop_at_gen_1150": pops[-1],
    "percolation_ps": ps,
    "percolation_spanning_prob": span_probs,
    "percolation_critical_masses_L16_32_64_128": [round(m, 1) for m in mean_masses],
    "measured_fractal_dim_Df": round(df_est, 4),
    "exact_Smirnov_Nienhuis_91_over_48": round(91.0 / 48.0, 4)
}, indent=2))

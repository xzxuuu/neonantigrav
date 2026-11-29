# Score the dumps. Run: python3 lab50_page_score.py sheets.json <repo root>
import sys, json, math, numpy as np
from scipy.ndimage import rotate
src=open(sys.argv[2]+"/proofs/grid_place_cells_lab.py").read()
ns={"np":np,"rotate":rotate}; exec(src[src.index("def gridness_score"):src.index("g_init, _, _")],ns)
D=json.load(open(sys.argv[1]))
for t in ("65","500","4000"):
    g=np.array([ns["gridness_score"](np.array(r[t]).reshape(32,32))[0] for r in D])
    print(f"page code, 40 starts, step {t}: median gridness {np.median(g):+.2f}; negative {int((g<0).sum())}/40; below 0.3 {int((g<0.3).sum())}/40 (label reads 'Hex Lattice (6-fold)' for all after step 45)")

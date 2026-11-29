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

# Also verify exact Hausdorff dimension of single-seed Rule 90 (Sierpinski gasket)
g90 = run_eca(90, width=513, steps=256, seed_mode="single")
# Count active cells in first 128 rows vs first 256 rows -> ratio should be 3.0!
c128 = int(np.sum(g90[:128]))
c256 = int(np.sum(g90[:256]))
sierpinski_dim = math.log(c256 / c128) / math.log(2.0)

# ============================================================
# 2. TURING 1952 MORPHOGENESIS: GRAY-SCOTT LINEAR STABILITY CHECK
#    du/dt = Du*lap(u) - u*v^2 + F*(1-u)
#    dv/dt = Dv*lap(v) + u*v^2 - (F+k)*v
#    Compute maximum Turing growth rate Re(lambda(q)) vs wavenumber q
#    at Mitosis regime (F = 0.0367, k = 0.0649, Du = 0.20, Dv = 0.10)
# ============================================================
F, k_rate = 0.0367, 0.0649
Du, Dv = 0.20, 0.10
# Non-trivial homogeneous steady state exists when F >= 4*(F+k)^2 -> check Jacobian at active state
# Or for saddle-node / excitable Gray-Scott (F = 0.055, k = 0.062 -> Coral):
# Let's check exact Turing instability for classic Pearson spots (F = 0.030, k = 0.055 -> F > 4(F+k)^2!)
F_t, k_t = 0.035, 0.057  # 4*(0.092)^2 = 0.033856 < 0.035!
disc = math.sqrt(1.0 - 4.0 * ((F_t + k_t) ** 2) / F_t)
u_star = 0.5 * (1.0 - disc)  # upper v steady state (active branch)
v_star = (F_t / (F_t + k_t)) * (1.0 - u_star)
# Jacobian of reaction terms at (u*, v*):
# f_u = -v*^2 - F,  f_v = -2*u*v*,  g_u = v*^2,  g_v = 2*u*v* - (F+k) = +(F+k)
fu = -(v_star ** 2) - F_t
fv = -2.0 * u_star * v_star
gu = v_star ** 2
gv = 2.0 * u_star * v_star - (F_t + k_t)

qs = np.linspace(0.0, 2.0, 200)
max_re = []
for q in qs:
    q2 = q * q
    # J(q) = [[fu - Du*q^2, fv], [gu, gv - Dv*q^2]]
    tr = (fu - Du * q2) + (gv - Dv * q2)
    det = (fu - Du * q2) * (gv - Dv * q2) - fv * gu
    d = tr * tr - 4.0 * det
    if d >= 0:
        lam_max = 0.5 * (tr + math.sqrt(d))
    else:
        lam_max = 0.5 * tr
    max_re.append(lam_max)

best_idx = int(np.argmax(max_re))
turing_info = {
    "homogeneous_q0_growth": round(float(max_re[0]), 5),
    "peak_turing_wavenumber_q_star": round(float(qs[best_idx]), 4),
    "peak_turing_wavelength_2pi_over_q": round(float(2.0 * math.pi / max(qs[best_idx], 1e-6)), 2),
    "peak_turing_growth_rate": round(float(max_re[best_idx]), 5),
    "diffusion_ratio_Du_over_Dv": round(Du / Dv, 2),
}

print(json.dumps({
    "eca_comparison": eca_stats,
    "rule90_sierpinski_dim": round(sierpinski_dim, 6),
    "exact_ln3_over_ln2": round(math.log(3.0) / math.log(2.0), 6),
    "turing_morphogenesis_dispersion": turing_info
}, indent=2))

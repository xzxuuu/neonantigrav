import json
import math
import cmath

# ============================================================
# 1. DAVE BOLL'S THEOREM: PI EMERGES FROM z_{n+1} = z_n^2 + 1/4 + eps
#    Count exact iterations N(eps) for z_0 = 0 to escape |z| > 2
#    Result: sqrt(eps) * N(eps) -> pi = 3.14159265...
# ============================================================
boll_rows = []
for exp in [2, 4, 6, 8, 10]:
    eps = 10.0 ** (-exp)
    c = 0.25 + eps
    z = 0.0
    n = 0
    while z <= 2.0:
        z = z * z + c
        n += 1
    pi_est = math.sqrt(eps) * n
    boll_rows.append({
        "eps": f"1e-{exp}",
        "iterations_N": n,
        "sqrt_eps_times_N": round(pi_est, 6),
        "err_from_pi": round(abs(pi_est - math.pi), 6)
    })

# ============================================================
# 2. GOLDEN MEAN SIEGEL DISK PARAMETER c_phi
#    Fixed point z* of z^2 + c has multiplier lambda = f'(z*) = 2*z* = exp(2*pi*i / phi)
#    => z* = (1/2) * exp(2*pi*i / phi),  c_phi = z* - (z*)^2
# ============================================================
PHI = (1.0 + math.sqrt(5.0)) / 2.0
lam_gold = cmath.exp(2j * math.pi / PHI)
z_star = 0.5 * lam_gold
c_gold = z_star - z_star * z_star

# Verify orbit starting slightly offset from z* stays quasi-periodically bounded for 5000 steps!
z = z_star + 0.08
max_r = 0.0
for _ in range(5000):
    z = z * z + c_gold
    r = abs(z)
    if r > max_r:
        max_r = r

# Verify main cardioid boundary parameterization c(theta) = e^{i theta}/2 - e^{2i theta}/4
# At theta = pi (period-2 tangent): c = -3/4
# At theta = 2*pi/3 (period-3 Douady rabbit tangent): c = -1/8 + i*sqrt(3)*3/8
print(json.dumps({
    "exact_pi": round(math.pi, 6),
    "dave_boll_pi_emergence": boll_rows,
    "golden_siegel_c": [round(c_gold.real, 6), round(c_gold.imag, 6)],
    "golden_siegel_fixed_pt": [round(z_star.real, 6), round(z_star.imag, 6)],
    "golden_siegel_orbit_bounded_5000_steps": max_r < 2.0,
    "golden_siegel_max_radius": round(max_r, 5)
}, indent=2))

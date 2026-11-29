import json
import math
from collections import deque
import numpy as np

# ============================================================
# 1. GAUSSIAN PRIMES IN Z[i], EULER'S n^2 + n + 41, & GAUSSIAN MOAT
# ============================================================
def is_prime(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True

def is_gaussian_prime(a, b):
    if a == 0:
        return abs(b) % 4 == 3 and is_prime(abs(b))
    if b == 0:
        return abs(a) % 4 == 3 and is_prime(abs(a))
    return is_prime(a * a + b * b)

# Verify Euler's legendary class-number-1 polynomial n^2 + n + 41 (discriminant = -163!)
euler_40 = [n * n + n + 41 for n in range(40)]
euler_all_prime = all(is_prime(x) for x in euler_40)

# Collect all Gaussian primes inside |a|, |b| <= 40 and test Gaussian Moat max reachable radius!
R = 40
gprimes = []
for a in range(-R, R + 1):
    for b in range(-R, R + 1):
        if is_gaussian_prime(a, b):
            gprimes.append((a, b))

# BFS from (1, 1) (norm sqrt(2), smallest Gaussian prime!) for step sizes sqrt(2), 2, sqrt(8)
def moat_max_radius(step_sq):
    # The whole walk from 1+i, with no bounding box: it ends by itself for these steps
    start = (1, 1)
    vis = {start}
    q = deque([start])
    max_r = math.hypot(*start)
    max_step = int(math.ceil(math.sqrt(step_sq)))
    while q:
        a, b = q.popleft()
        max_r = max(max_r, math.hypot(a, b))
        for da in range(-max_step, max_step + 1):
            for db in range(-max_step, max_step + 1):
                nb = (a + da, b + db)
                if 0 < da * da + db * db <= step_sq and nb not in vis and is_gaussian_prime(*nb):
                    vis.add(nb)
                    q.append(nb)
    return round(max_r, 3), len(vis)

moat_2 = moat_max_radius(2)   # step <= sqrt(2)
moat_4 = moat_max_radius(4)   # step <= 2
moat_8 = moat_max_radius(8)   # step <= sqrt(8)

# ============================================================
# 2. EXACT SO+(3,1) ~= PSL(2,C): RELATIVISTIC NIGHT SKY ABERRATION
#    Take a tilted circle of stars on S^2, boost incoming photon 4-vectors
#    by beta = 0.85c along +z, and verify:
#    (a) Exact match to Mobius map z' = exp(-eta) * z on Riemann sphere C_hat
#    (b) Boosted star circle stays an EXACT Euclidean circle on C_hat!
# ============================================================
beta = 0.85
gamma = 1.0 / math.sqrt(1.0 - beta * beta)
eta = math.atanh(beta)

# Build a tilted circle of 60 stars on S^2 centered at (theta0=70 deg, phi0=30 deg) with angular radius 25 deg
ang = np.linspace(0, 2 * math.pi, 60, endpoint=False)
# Start with small circle around +z of radius alpha = 25 deg, then rotate by 70 deg around y
alpha = math.radians(25.0)
th0 = math.radians(70.0)
sx0 = math.sin(alpha) * np.cos(ang)
sy0 = math.sin(alpha) * np.sin(ang)
sz0 = np.full_like(ang, math.cos(alpha))
# Rotate around y by th0
nx = sx0 * math.cos(th0) + sz0 * math.sin(th0)
ny = sy0
nz = -sx0 * math.sin(th0) + sz0 * math.cos(th0)

# Incoming photon 4-momentum from direction n_hat is k^mu = (1, -nx, -ny, -nz)
# Boost observer along +z by beta: k'^0 = gamma(1 + beta*nz), k'^z = gamma(-nz - beta)
# New apparent sky direction n'_hat = (-k'^x, -k'^y, -k'^z) / k'^0
denom = 1.0 + beta * nz
nx_p = nx / (gamma * denom)
ny_p = ny / (gamma * denom)
nz_p = (nz + beta) / denom

# Stereographic projection from South Pole (0,0,-1) -> Riemann sphere z = (nx + i*ny)/(1 + nz)
# Wait: boosting toward +z pulls stars toward +z (z = 0 in projection from South Pole!)
z_rest = (nx + 1j * ny) / (1.0 + nz)
z_boost_lorentz = (nx_p + 1j * ny_p) / (1.0 + nz_p)
z_boost_mobius = math.exp(-eta) * z_rest

mobius_err = float(np.max(np.abs(z_boost_lorentz - z_boost_mobius)))

# Verify boosted points on C_hat still lie on an EXACT circle (fit circle & measure max radial residual!)
bx, by = z_boost_lorentz.real, z_boost_lorentz.imag
A = np.column_stack([2 * bx, 2 * by, np.ones_like(bx)])
sol, _, _, _ = np.linalg.lstsq(A, bx * bx + by * by, rcond=None)
xc, yc = sol[0], sol[1]
rc = math.sqrt(sol[2] + xc * xc + yc * yc)
circle_residual = float(np.max(np.abs(np.hypot(bx - xc, by - yc) - rc)))

print(json.dumps({
    "euler_n2_n_41_all_40_prime": euler_all_prime,
    "gaussian_primes_in_box_40": len(gprimes),
    "gaussian_moat_step_sqrt2_maxR_and_count": moat_2,
    "gaussian_moat_step_2_maxR_and_count": moat_4,
    "gaussian_moat_step_sqrt8_maxR_and_count": moat_8,
    "lorentz_equals_PSL2C_mobius_err": mobius_err,
    "boosted_star_circle_exactness_err": circle_residual,
    "boost_beta_0_85_shrink_factor_exp_minus_eta": round(math.exp(-eta), 5)
}, indent=2))

# Checks that can fail
assert euler_all_prime
assert moat_2 == (11.705, 100)
assert moat_4 == (45.31, 720)
assert moat_8 == (93.472, 2996)
assert mobius_err < 1e-12 and circle_residual < 1e-9


def spiral_positions(start, count):
    """Square spiral as drawn on the page."""
    x = y = passed = turns = 0
    dx, dy, side = 1, 0, 1
    out = {}
    for k in range(start, start + count):
        out[k] = (x, y)
        x, y, passed = x + dx, y + dy, passed + 1
        if passed == side:
            passed, dx, dy, turns = 0, -dy, dx, turns + 1
            if turns % 2 == 0:
                side += 1
    return out


# started at 41, all 40 values of n^2 + n + 41 lie on the central diagonal; started at 1 they do not
assert all(x == y for x, y in (spiral_positions(41, 61 * 61)[v] for v in euler_40))
assert sum(abs(x) == abs(y) for x, y in (spiral_positions(1, 61 * 61)[v] for v in euler_40)) < 10
print("Lab #04 checks passed")

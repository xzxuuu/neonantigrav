import json
import math
import numpy as np

# ============================================================
# EXACT SCHWARZSCHILD NULL GEODESICS (G = c = M = 1)
#   Binet equation: d^2 u / dphi^2 + u = 3 * u^2   (where u = 1/r)
#   Initial condition at infinity (u = 0): du/dphi = 1/b
# ============================================================
def integrate_photon(b, dphi=0.002, max_phi=40.0):
    """
    Integrate u'' = 3u^2 - u from u(0) = 0, u'(0) = 1/b via RK4.
    Returns (captured: bool, total_phi: float, r_min: float, deflection: float)
    """
    u = 0.0
    du = 1.0 / b
    phi = 0.0
    u_max = 0.0

    def deriv(u_val, du_val):
        return du_val, 3.0 * u_val * u_val - u_val

    while phi < max_phi:
        k1u, k1v = deriv(u, du)
        k2u, k2v = deriv(u + 0.5 * dphi * k1u, du + 0.5 * dphi * k1v)
        k3u, k3v = deriv(u + 0.5 * dphi * k2u, du + 0.5 * dphi * k2v)
        k4u, k4v = deriv(u + dphi * k3u, du + dphi * k3v)

        u_next = u + (dphi / 6.0) * (k1u + 2 * k2u + 2 * k3u + k4u)
        du_next = du + (dphi / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
        phi_next = phi + dphi

        if u_next > u_max:
            u_max = u_next
        if u_next >= 0.5:  # crossed event horizon r = 2M (u = 0.5)
            return True, phi_next, 2.0, float("nan")
        if phi > 0.2 and u_next <= 0.0:
            # Linearly interpolate exact escape angle where u crosses 0
            frac = u / (u - u_next)
            phi_esc = phi + frac * dphi
            return False, phi_esc, 1.0 / u_max, phi_esc - math.pi

        u, du, phi = u_next, du_next, phi_next

    return False, phi, 1.0 / max(u_max, 1e-9), phi - math.pi

# 1. Bisect exact critical shadow radius b_crit (exact = 3*sqrt(3) = 5.19615242)
lo, hi = 5.0, 5.4
for _ in range(45):
    mid = 0.5 * (lo + hi)
    cap, _, _, _ = integrate_photon(mid, dphi=0.002, max_phi=50.0)
    if cap:
        lo = mid
    else:
        hi = mid
b_crit_num = 0.5 * (lo + hi)
b_crit_exact = 3.0 * math.sqrt(3.0)

# 2. Verify weak-field Einstein deflection at b = 50M: 4M/b + 15*pi*M^2/(4*b^2)
_, _, _, defl_50 = integrate_photon(50.0, dphi=0.001)
einstein_1st = 4.0 / 50.0
einstein_2nd = 4.0 / 50.0 + (15.0 * math.pi) / (4.0 * 50.0 * 50.0)
newton_defl = 2.0 / 50.0

# 3. Verify Photon-Ring Lyapunov Exponent gamma = pi (demagnification e^-pi = 0.043214 per half-orbit!)
# Find impact parameter excess db_n = b_n - b_crit where total deflection hits n * pi
db_list = []
for target_defl in [2.0 * math.pi, 3.0 * math.pi, 4.0 * math.pi]:
    # Bisect in log10(db) from -1 to -7
    a, c = -8.0, -0.2
    for _ in range(42):
        m = 0.5 * (a + c)
        b_try = b_crit_exact + 10.0 ** m
        cap, _, _, defl = integrate_photon(b_try, dphi=0.0015, max_phi=35.0)
        if cap or defl > target_defl:
            a = m
        else:
            c = m
    db_list.append(10.0 ** (0.5 * (a + c)))

demag_1 = db_list[1] / db_list[0]
demag_2 = db_list[2] / db_list[1]
lyap_est = -math.log(demag_2)

print(json.dumps({
    "b_crit_numeric": round(b_crit_num, 6),
    "b_crit_exact_3sqrt3": round(b_crit_exact, 6),
    "deflection_at_50M_numeric": round(defl_50, 6),
    "einstein_2nd_order_exact": round(einstein_2nd, 6),
    "newtonian_half_deflection": round(newton_defl, 6),
    "photon_ring_demag_2pi_to_3pi": round(demag_1, 6),
    "photon_ring_demag_3pi_to_4pi": round(demag_2, 6),
    "exact_exp_minus_pi": round(math.exp(-math.pi), 6),
    "measured_lyapunov_gamma": round(lyap_est, 5),
    "exact_pi": round(math.pi, 5)
}, indent=2))

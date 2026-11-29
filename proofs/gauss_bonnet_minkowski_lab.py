import json
import math
import numpy as np

# ============================================================
# 1. EXACT GAUSS-BONNET THEOREM: integral(K dA) = 2*pi * chi(M)
#    (A) Torus T^2 (R=2, r=0.8): K(v) = cos(v) / (r*(R + r*cos(v))), dA = r*(R + r*cos(v)) du dv
#    (B) Bumpy deformed torus: R(u) = 2 + 0.25*cos(3u) -> STILL EXACTLY 0!
# ============================================================
Nu, Nv = 200, 200
us = np.linspace(0, 2 * math.pi, Nu, endpoint=False)
vs = np.linspace(0, 2 * math.pi, Nv, endpoint=False)
du, dv = us[1] - us[0], vs[1] - vs[0]
UU, VV = np.meshgrid(us, vs, indexing="ij")

# Numerical first & second fundamental forms on a general parametric surface X(u, v)
def gauss_bonnet_integral(X_fn):
    eps = 1e-5
    def eval_X(u, v):
        return np.stack(X_fn(u, v), axis=-1)
    X  = eval_X(UU, VV)
    Xu = (eval_X(UU + eps, VV) - eval_X(UU - eps, VV)) / (2 * eps)
    Xv = (eval_X(UU, VV + eps) - eval_X(UU, VV - eps)) / (2 * eps)
    Xuu = (eval_X(UU + eps, VV) - 2 * X + eval_X(UU - eps, VV)) / (eps * eps)
    Xvv = (eval_X(UU, VV + eps) - 2 * X + eval_X(UU, VV - eps)) / (eps * eps)
    Xuv = (eval_X(UU + eps, VV + eps) - eval_X(UU + eps, VV - eps)
         - eval_X(UU - eps, VV + eps) + eval_X(UU - eps, VV - eps)) / (4 * eps * eps)

    E = np.sum(Xu * Xu, axis=-1)
    F = np.sum(Xu * Xv, axis=-1)
    G = np.sum(Xv * Xv, axis=-1)
    cross = np.cross(Xu, Xv)
    dA_jac = np.linalg.norm(cross, axis=-1)
    N_hat = cross / dA_jac[..., None]

    L = np.sum(Xuu * N_hat, axis=-1)
    M = np.sum(Xuv * N_hat, axis=-1)
    N_ = np.sum(Xvv * N_hat, axis=-1)

    K = (L * N_ - M * M) / (E * G - F * F)
    total_int = float(np.sum(K * dA_jac) * du * dv)
    pos_int = float(np.sum(np.maximum(0.0, K) * dA_jac) * du * dv)
    neg_int = float(np.sum(np.minimum(0.0, K) * dA_jac) * du * dv)
    return total_int, pos_int, neg_int

# Standard Torus T^2
torus_fn = lambda u, v: ((2.0 + 0.8 * np.cos(v)) * np.cos(u),
                         (2.0 + 0.8 * np.cos(v)) * np.sin(u),
                         0.8 * np.sin(v))
t_tot, t_pos, t_neg = gauss_bonnet_integral(torus_fn)

# Bumpy Deformed Torus (broken rotational symmetry -> Gauss-Bonnet STILL exact 0!)
bumpy_fn = lambda u, v: ((2.0 + (0.75 + 0.18 * np.cos(3 * u)) * np.cos(v)) * np.cos(u),
                         (2.0 + (0.75 + 0.18 * np.cos(3 * u)) * np.cos(v)) * np.sin(u),
                         (0.75 + 0.18 * np.cos(3 * u)) * np.sin(v) + 0.15 * np.sin(2 * u))
b_tot, b_pos, b_neg = gauss_bonnet_integral(bumpy_fn)

# Mobius Strip normal transport around u in [0, 4*pi]
def mobius_normal(u):
    # X(u, s) = ((R + s cos(u/2)) cos u, (R + s cos(u/2)) sin u, s sin(u/2)) at s = 0
    R = 1.5
    Xu = np.array([-R * math.sin(u), R * math.cos(u), 0.0])
    Xs = np.array([math.cos(u / 2) * math.cos(u), math.cos(u / 2) * math.sin(u), math.sin(u / 2)])
    n = np.cross(Xu, Xs)
    return n / np.linalg.norm(n)

n0 = mobius_normal(0.0)
n_2pi = mobius_normal(2.0 * math.pi)
n_4pi = mobius_normal(4.0 * math.pi)

# ============================================================
# 2. MINKOWSKI LORENTZ BOOST & HYPERBOLIC RAPIDITY ADDITION
# ============================================================
beta1, beta2 = 0.6, 0.8
eta1, eta2 = math.atanh(beta1), math.atanh(beta2)
beta_rel = (beta1 + beta2) / (1.0 + beta1 * beta2)
beta_hyp = math.tanh(eta1 + eta2)

# Verify spacetime interval invariance s^2 = t^2 - x^2 under Lorentz boost
t, x = 2.5, 1.3
s2_before = t * t - x * x
tp = math.cosh(eta2) * t - math.sinh(eta2) * x
xp = -math.sinh(eta2) * t + math.cosh(eta2) * x
s2_after = tp * tp - xp * xp

print(json.dumps({
    "torus_pos_curvature_integral": round(t_pos, 5),
    "torus_neg_curvature_integral": round(t_neg, 5),
    "torus_gauss_bonnet_total_exact_0": round(t_tot, 10),
    "bumpy_torus_gauss_bonnet_total_exact_0": round(b_tot, 8),
    "mobius_normal_after_360deg": round(float(np.dot(n0, n_2pi)), 6),
    "mobius_normal_after_720deg": round(float(np.dot(n0, n_4pi)), 6),
    "lorentz_0_6c_plus_0_8c_exact": round(beta_rel, 6),
    "hyperbolic_tanh_sum_err": abs(beta_rel - beta_hyp),
    "minkowski_interval_invariance_err": abs(s2_before - s2_after)
}, indent=2))

# Checks that can fail
assert abs(t_tot) < 1e-6 and abs(t_pos - 4 * math.pi) < 2e-3 and abs(t_neg + 4 * math.pi) < 2e-3  # grid error at the sign change
assert abs(b_tot) < 1e-3, "a deformed torus keeps total curvature zero"
assert np.dot(n0, n_2pi) < -0.999 and np.dot(n0, n_4pi) > 0.999
assert abs(beta_rel - beta_hyp) < 1e-12 and abs(s2_before - s2_after) < 1e-12
print("Lab #17 checks passed")

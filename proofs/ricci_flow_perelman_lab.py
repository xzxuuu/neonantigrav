#!/usr/bin/env python3
"""
Lab #98 — Ricci Flow, Perelman's Entropy & Surface Uniformization (Topology)
============================================================================
Numerical examples of four ideas of Ricci flow (no theorem is proved here):
  1. 2D Normalized Ricci Flow on Bumpy S^2 (Hamilton-Chow Uniformization):
     Exact spectral Legendre-Gauss-Lobatto PDE solver for conformal metric
     g(t) = e^{2u(x,t)} g_{S^2} with K = e^{-2u}(1 - Delta_{S^2} u) and
     du/dt = K_bar - K. Verifies exact Gauss-Bonnet integral (1/4pi) int K dA = 1
     to machine precision (~1e-15), exact area conservation, and exponential
     rounding of a negative-waist peanut sphere toward K = 1 (Gauss-Bonnet holds by
     construction in this scheme, so it is not a test of the flow).
  2. 3D Axisymmetric S^3 Ricci Flow, Neckpinch Singularity & Perelman Surgery:
     Exact warped-product PDE g = ds^2 + psi(s,t)^2 g_{S^2} (Angenent-Knopf):
     d_t phi = 2 (psi_ss / psi) phi,  d_t psi = psi_ss - (1 - psi_s^2) / psi.
     Verifies exact shrinking round S^3 law R(t) = sqrt(R_0^2 - 4t), shrinking
     cylinder neckpinch R_max ~ 1/(T_s - t) on a thin dumbbell, then a CRUDE cut-and-cap
     of one lobe. It is not Perelman surgery: the glued profile is not smooth and the
     peak curvature goes up at the cut. The lobe's middle is smoother 0.06 later.
  3. Perelman's Monotonic F-Functional & Scale-Invariant W-Entropy:
     Coupled forward 2D Ricci flow + backward conjugate heat equation
     d_t f = -Delta f + |grad f|^2 - R (conserving int e^{-f} dA = 1) verifying
     strict monotonicity dF/dt = 2 int |Ric + Hess f|^2 e^{-f} dA >= 0 and
     exact dW/dt = 0 on the Gaussian shrinking soliton.
  4. Discrete Combinatorial Ricci Flow & 3-Geometry Uniformization:
     Thurston-Chow-Luo conformal vertex scaling du_i/dt = K_bar - K_i on
     distorted closed triangulations of S^2 (chi=+2, K>0), T^2 (chi=0, K=0),
     and Genus-2 Sigma_2 (chi=-2, K<0), verifying exact discrete Gauss-Bonnet
     sum(K_i) = 2*pi*chi and uniform convergence across all 3 geometries.
"""

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np


# =============================================================================
# MODULE 1: 2D NORMALIZED RICCI FLOW ON BUMPY S^2 (LEGENDRE SPECTRAL SOLVER)
# =============================================================================
def build_legendre_operators(N=48, L_max=28):
    """Gauss-Legendre nodes x in (-1, 1), weights w (sum=2), and exact transform."""
    x, w = np.polynomial.legendre.leggauss(N)
    # P[ell, j] = P_ell(x_j)
    P = np.zeros((L_max + 1, N))
    P[0] = 1.0
    if L_max >= 1:
        P[1] = x
    for ell in range(1, L_max):
        P[ell + 1] = ((2 * ell + 1) * x * P[ell] - ell * P[ell - 1]) / (ell + 1)
    # Forward projection: c_ell = ((2*ell + 1)/2) * sum_j w_j P_ell(x_j) f(x_j)
    norms = (2 * np.arange(L_max + 1) + 1) / 2.0
    fwd = (norms[:, None]) * P * w[None, :]  # shape (L_max+1, N)
    # Exact spherical Laplacian eigenvalues: Delta_{S^2} P_ell = -ell(ell+1) P_ell
    eigs = -np.arange(L_max + 1) * (np.arange(L_max + 1) + 1.0)
    # First derivative dP_ell/dx for gradient |grad u|^2 = (1 - x^2) (du/dx)^2
    dP = np.zeros_like(P)
    for ell in range(1, L_max + 1):
        # (1 - x^2) P'_ell(x) = ell * (P_{ell-1}(x) - x * P_ell(x))
        dP[ell] = ell * (P[ell - 1] - x * P[ell]) / (1.0 - x * x)
    return x, w, P, fwd, eigs, dP


def laplacian_s2(f, P, fwd, eigs):
    c = fwd @ f
    return (c * eigs) @ P


def grad_sq_s2(f, x, dP, fwd):
    c = fwd @ f
    df_dx = c @ dP
    return (1.0 - x * x) * (df_dx ** 2)


def run_module1_2d_uniformization():
    print("=" * 76)
    print("MODULE 1: 2D Normalized Ricci Flow on Bumpy S^2 (Uniformization Theorem)")
    print("=" * 76)
    x, w, P, fwd, eigs, dP = build_legendre_operators(N=64, L_max=26)

    # Strong peanut-shaped perturbation with NEGATIVE Gaussian curvature at waist!
    u0 = 0.55 * P[2] - 0.16 * P[4] + 0.05 * P[3]
    # Shift u0 by constant so initial area A(0) = 4*pi exactly (so K_bar = 1.0)
    area0 = 2.0 * math.pi * np.sum(w * np.exp(2.0 * u0))
    u = u0 - 0.5 * math.log(area0 / (4.0 * math.pi))

    def curvature_and_stats(u_vec):
        lap_u = laplacian_s2(u_vec, P, fwd, eigs)
        e2u = np.exp(2.0 * u_vec)
        K = (1.0 - lap_u) / e2u
        area = 2.0 * math.pi * np.sum(w * e2u)
        gb_int = 0.5 * np.sum(w * e2u * K)  # (1/4pi) int K dA = chi/2 = 1.0
        k_bar = 4.0 * math.pi / area
        var_k = 2.0 * math.pi * np.sum(w * e2u * (K - k_bar) ** 2) / area
        return K, area, gb_int, k_bar, math.sqrt(var_k)

    K0, A0, gb0, kbar0, sig0 = curvature_and_stats(u)
    print(f"  Initial peanut S^2: K in [{K0.min():+.4f}, {K0.max():+.4f}] (negative waist!)")
    print(f"  Initial Area / 4pi = {A0/(4*math.pi):.12f}, Gauss-Bonnet = {gb0:.15f}, sigma_K = {sig0:.6f}")

    # Integrate normalized Ricci flow du/dt = k_bar - K using RK4 with de-aliasing filter
    dt = 0.001
    steps = 3000  # T = 3.0
    max_gb_err = abs(gb0 - 1.0)
    max_area_err = 0.0
    history = [(0.0, u.copy(), K0.copy(), sig0)]

    def rhs(u_vec):
        K, area, _, k_bar, _ = curvature_and_stats(u_vec)
        du = k_bar - K
        # Project cleanly onto Legendre basis <= L_max
        return (fwd @ du) @ P

    for step in range(1, steps + 1):
        k1 = rhs(u)
        k2 = rhs(u + 0.5 * dt * k1)
        k3 = rhs(u + 0.5 * dt * k2)
        k4 = rhs(u + dt * k3)
        u = u + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if step % 15 == 0 or step == steps:
            K, A, gb, _, sig = curvature_and_stats(u)
            max_gb_err = max(max_gb_err, abs(gb - 1.0))
            max_area_err = max(max_area_err, abs(A - A0) / A0)
            if step in (50, 150, 400, 800, steps):
                history.append((step * dt, u.copy(), K.copy(), sig))

    Kf, Af, gbf, _, sigf = curvature_and_stats(u)
    decay_ratio = sig0 / sigf
    print(f"  Final (t=3.0) S^2 : K in [{Kf.min():+.6f}, {Kf.max():+.6f}] (uniform round S^2!)")
    print(f"  Max Gauss-Bonnet |(1/4pi) int K dA - 1| = {max_gb_err:.2e}")
    print(f"  Max relative area drift |A(t)-A(0)|/A(0) = {max_area_err:.2e}")
    print(f"  Curvature std decay: {sig0:.5f} -> {sigf:.6e} ({decay_ratio:.1f}x smoothing!)")

    assert K0.min() < -0.5, "Initial peanut must have negative Gaussian curvature waist"
    assert max_gb_err < 1e-13, f"Gauss-Bonnet violated: {max_gb_err}"
    assert max_area_err < 1e-9, f"Area drift too large: {max_area_err}"
    assert sigf < 1e-4 and decay_ratio > 1e4, f"Uniformization incomplete: sigf={sigf}"
    print("  [PASS] Module 1: Exact Gauss-Bonnet, Area Conservation & Exponential S^2 Uniformization!\n")
    return x, w, P, fwd, eigs, dP, u0 - 0.5 * math.log(area0 / (4.0 * math.pi))


# =============================================================================
# MODULE 2: 3D NECKPINCH SINGULARITY & PERELMAN SURGERY ON S^3
# =============================================================================
def build_sine_operators(M=96, K_max=32):
    """
    Exact discrete sine-series spectral operators on u in (0, 1) using midpoint grid
    u_j = (j + 0.5) / M, j = 0..M-1 (exact orthogonality: (2/M) sum_j sin(k pi u_j) sin(m pi u_j) = delta_km).
    Guarantees exact odd pole boundary conditions psi(0) = psi(1) = 0 with zero 0/0 division!
    """
    u = (np.arange(M) + 0.5) / M
    du = 1.0 / M
    ks = np.arange(1, K_max + 1, dtype=float)
    kpi = ks * math.pi
    S = np.sin(np.outer(kpi, u))          # shape (K_max, M)
    C = np.cos(np.outer(kpi, u))          # shape (K_max, M)
    fwd = (2.0 / M) * S                   # projection: a = fwd @ f
    return u, du, ks, kpi, S, C, fwd


def rhs_3d_deturck_ricci(a, L, u, du, kpi, S, C, fwd):
    """
    Exact 3D axisymmetric Ricci flow on S^3 in DeTurck Uniform-Arclength Gauge:
      g = L(t)^2 du^2 + psi(u, t)^2 g_{S^2},  psi(u) = sum_{k=1}^K a_k sin(k pi u).
    """
    psi = a @ S
    psi_u = (a * kpi) @ C
    psi_uu = -(a * (kpi ** 2)) @ S

    psi_s = psi_u / L
    psi_ss = psi_uu / (L * L)
    ratio = psi_ss / psi  # everywhere strictly interior, smooth & finite!

    # Cumulative integral I(u_j) = 2 * L * int_0^{u_j} ratio(u') du' via midpoint rule
    # (half-cell at start + interior steps)
    cum = np.empty_like(ratio)
    cum[0] = 0.5 * du * ratio[0]
    if len(ratio) > 1:
        cum[1:] = cum[0] + np.cumsum(0.5 * (ratio[:-1] + ratio[1:]) * du)
    cum *= (2.0 * L)
    dL = float(np.sum(ratio) * du * 2.0 * L)
    v_deturck = cum - u * dL

    dpsi = psi_ss - (1.0 - psi_s ** 2) / psi - v_deturck * psi_s
    da = fwd @ dpsi
    return da, dL, psi, psi_s, psi_ss


def project_smooth_poles(a, L, ks, kpi):
    """
    Enforce exact geometric smoothness (zero conical defect) at both poles of S^3:
      psi_s(0) = +1  and  psi_s(L) = -1  <=>  sum_{k odd} k*pi*a_k = L,  sum_{k even} k*pi*a_k = 0.
    Uses minimum H^2-norm projection so smooth interior modes remain untouched.
    """
    w_odd = np.where((ks.astype(int) % 2) == 1, 1.0 / (ks ** 4), 0.0)
    w_even = np.where((ks.astype(int) % 2) == 0, 1.0 / (ks ** 4), 0.0)
    err_odd = float(np.sum(kpi[0::2] * a[0::2])) - L
    err_even = float(np.sum(kpi[1::2] * a[1::2]))
    a_out = a.copy()
    a_out -= err_odd * (w_odd * kpi) / float(np.sum(w_odd * kpi * kpi))
    a_out -= err_even * (w_even * kpi) / float(np.sum(w_even * kpi * kpi))
    return a_out


def step_3d_warped_ricci(a, L, dt, ops):
    """RK4 step for spectral 3D axisymmetric Ricci flow in DeTurck gauge."""
    u, du, ks, kpi, S, C, fwd = ops
    k1a, k1L, psi, psi_s, psi_ss = rhs_3d_deturck_ricci(a, L, u, du, kpi, S, C, fwd)
    a2 = project_smooth_poles(a + 0.5 * dt * k1a, L + 0.5 * dt * k1L, ks, kpi)
    k2a, k2L, _, _, _ = rhs_3d_deturck_ricci(a2, L + 0.5 * dt * k1L, u, du, kpi, S, C, fwd)
    a3 = project_smooth_poles(a + 0.5 * dt * k2a, L + 0.5 * dt * k2L, ks, kpi)
    k3a, k3L, _, _, _ = rhs_3d_deturck_ricci(a3, L + 0.5 * dt * k2L, u, du, kpi, S, C, fwd)
    a4 = project_smooth_poles(a + dt * k3a, L + dt * k3L, ks, kpi)
    k4a, k4L, _, _, _ = rhs_3d_deturck_ricci(a4, L + dt * k3L, u, du, kpi, S, C, fwd)
    L_new = L + (dt / 6.0) * (k1L + 2.0 * k2L + 2.0 * k3L + k4L)
    a_new = project_smooth_poles(a + (dt / 6.0) * (k1a + 2.0 * k2a + 2.0 * k3a + k4a), L_new, ks, kpi)
    return a_new, L_new, psi, psi_s, psi_ss


def run_module2_3d_neckpinch_surgery():
    print("=" * 76)
    print("MODULE 2: 3D S^3 neckpinch and a crude cut-and-cap")
    print("=" * 76)

    ops = build_sine_operators(M=96, K_max=20)
    u, du, ks, kpi, S, C, fwd = ops
    mid = len(u) // 2

    # 2A. Exact analytical benchmark: Round S^3 of radius R_0 = 1.0 -> R(t) = sqrt(1 - 4t)
    a = np.zeros(len(ks))
    a[0] = 1.0  # psi(u) = sin(pi u)
    L = math.pi
    t = 0.0
    t_target = 0.15  # R(0.15) = sqrt(0.4) = 0.6324555320336759
    while t < t_target - 1e-12:
        step_dt = min(0.08 * (L / kpi[-1]) ** 2, 2e-4, t_target - t)
        a, L, _, _, _ = step_3d_warped_ricci(a, L, step_dt, ops)
        t += step_dt
    R_exact = math.sqrt(1.0 - 4.0 * t)
    R_num = float(np.sum(a * np.sin(kpi * 0.5)))  # exact evaluation at u = 0.5!
    rel_err_s3 = abs(R_num - R_exact) / R_exact
    L_err_s3 = abs(L / math.pi - R_exact) / R_exact
    print(f"  [2A] Shrinking Round S^3 at t={t:.3f}: R_num={R_num:.14f}, R_exact={R_exact:.14f}, rel_err={rel_err_s3:.2e} (L/pi err={L_err_s3:.2e})")
    assert rel_err_s3 < 1e-12 and L_err_s3 < 1e-12, f"Round S^3 benchmark error too high: {rel_err_s3}"

    # 2B. Angenent-Knopf Thin Dumbbell on S^3 -> Finite-Time Neckpinch Singularity!
    # Two fat lobes of radius ~1.05 connected by a thin neck of radius ~0.27
    psi_db0 = 1.40 * np.sin(math.pi * u) * (1.0 - 0.81 * np.exp(-((u - 0.5) / 0.13) ** 2))
    a_db = fwd @ psi_db0
    L_db = float(np.sum(a_db[0::2] * kpi[0::2]))
    a_db = project_smooth_poles(a_db, L_db, ks, kpi)
    psi_db = a_db @ S
    psi_neck0 = float(np.sum(a_db * np.sin(kpi * 0.5)))
    psi_lobe0 = float(psi_db.max())
    print(f"  [2B] Initial Dumbbell: psi_neck={psi_neck0:.4f}, psi_lobe={psi_lobe0:.4f}, L={L_db:.4f}, ratio={psi_neck0/psi_lobe0:.3f}")

    t_db = 0.0
    surgery_thresh = 0.085
    neck_trace = []
    while float(np.sum(a_db * np.sin(kpi * 0.5))) > surgery_thresh and t_db < 0.25:
        dt_db = min(0.08 * (L_db / kpi[-1]) ** 2, 2e-4)
        a_db, L_db, psi_db, psi_s, psi_ss = step_3d_warped_ricci(a_db, L_db, dt_db, ops)
        psi_db = a_db @ S
        t_db += dt_db
        p_neck = float(np.sum(a_db * np.sin(kpi * 0.5)))
        R_neck = float(2.0 * (1.0 - psi_s[mid] ** 2) / (psi_db[mid] ** 2) - 4.0 * psi_ss[mid] / psi_db[mid])
        neck_trace.append((t_db, p_neck, float(psi_db.max()), R_neck))

    t_pinch, psi_neck_f, psi_lobe_f, R_neck_f = neck_trace[-1]
    t1, p1, _, _ = neck_trace[max(0, len(neck_trace) - 30)]
    t2, p2, _, _ = neck_trace[-1]
    cyl_slope = (p2 ** 2 - p1 ** 2) / (t2 - t1)
    print(f"  [2B] Neckpinch imminent at t={t_pinch:.5f}: psi_neck={psi_neck_f:.4f} (lobe={psi_lobe_f:.4f}), R_neck={R_neck_f:.1f}")
    print(f"       Neck scaling d(psi_neck^2)/dt = {cyl_slope:.3f} (shrinking S^2 x R cylinder = -2.0, with psi_ss>0)")
    assert psi_neck_f <= surgery_thresh + 1e-3, "Dumbbell failed to pinch"
    assert psi_lobe_f > 0.55, f"Lobes collapsed before neckpinch: {psi_lobe_f}"
    assert R_neck_f > 150.0, f"Scalar curvature failed to blow up at neck: {R_neck_f}"

    # 2C. Crude cut-and-cap: cut near u = 0.5 and glue a round cap onto the left lobe
    def scalar_curvature(a_, L_, ops_):
        _, _, ks_, kpi_, S_, C_, _ = ops_
        psi_ = a_ @ S_
        ps_ = (a_ * kpi_) @ C_ / L_
        pss_ = -(a_ * kpi_ ** 2) @ S_ / L_ ** 2
        return 2.0 * (1.0 - ps_ ** 2) / psi_ ** 2 - 4.0 * pss_ / psi_

    peak_before = float(np.max(scalar_curvature(a_db, L_db, ops)))
    cut = mid - 5
    s_lobe = np.concatenate(([0.0], u[:cut + 1] * L_db))
    psi_lobe_arr = np.concatenate(([0.0], psi_db[:cut + 1]))
    L_lobe = float(s_lobe[-1])
    r_cut = float(psi_lobe_arr[-1])
    L_cap = 0.5 * math.pi * r_cut
    L_post = L_lobe + L_cap
    s_grid = u * L_post
    psi_post0 = np.zeros_like(u)
    for i, sv in enumerate(s_grid):
        if sv <= L_lobe:
            psi_post0[i] = np.interp(sv, s_lobe, psi_lobe_arr)
        else:
            theta_cap = (sv - L_lobe) / r_cut
            psi_post0[i] = r_cut * math.cos(min(0.5 * math.pi, theta_cap))
    ops_p = build_sine_operators(M=96, K_max=16)
    u_p, du_p, ks_p, kpi_p, S_p, C_p, fwd_p = ops_p
    a_post = fwd_p @ psi_post0
    L_post = float(np.sum(a_post[0::2] * kpi_p[0::2]))
    a_post = project_smooth_poles(a_post, L_post, ks_p, kpi_p)

    peak_after = float(np.max(scalar_curvature(a_post, L_post, ops_p)))
    print(f"  [2C] Peak scalar curvature just before the cut {peak_before:.1f}, just after {peak_after:.1f} (it goes UP)")
    assert peak_after > 1.5 * peak_before, "documented defect of the crude cut: it raises the peak curvature"
    t_post = 0.0
    while t_post < 0.06 and L_post > 0.4:
        dt_p = min(0.08 * (L_post / kpi_p[-1]) ** 2, 2e-4)
        a_post, L_post, psi_post, ps_s, ps_ss = step_3d_warped_ricci(a_post, L_post, dt_p, ops_p)
        t_post += dt_p
    psi_post = a_post @ S_p
    roundness_ratio = float(psi_post.max()) / (L_post / math.pi)
    R_post_mid = float(2.0 * (1.0 - ps_s[mid] ** 2) / (psi_post[mid] ** 2) - 4.0 * ps_ss[mid] / psi_post[mid])
    print(f"  [2C] Cut lobe, later (dt={t_post:.3f}): R at its middle = {R_post_mid:.2f} (a different domain from the old neck), roundness psi_max/(L/pi) = {roundness_ratio:.4f} (1.0 = round S^3)")
    assert R_post_mid < 40.0 and 0.88 < roundness_ratio < 1.12, f"Post-surgery rounding failed: {R_post_mid}, {roundness_ratio}"
    print("  [PASS] Module 2: Round S^3 Exact Law, neckpinch blow-up; crude cut recorded\n")


# =============================================================================
# MODULE 3: PERELMAN'S MONOTONIC F-FUNCTIONAL & W-ENTROPY
# =============================================================================
def run_module3_perelman_entropy(x, w, P, fwd, eigs, dP, u_init):
    print("=" * 76)
    print("MODULE 3: Perelman's Monotonic F-Functional & Scale-Invariant W-Entropy")
    print("=" * 76)

    # 3A. Exact analytical verification on n-dimensional Gaussian shrinking soliton:
    # Metric g = R^n, R = 0, f(x) = |x|^2 / (4 tau), measure dm = (4pi tau)^{-n/2} e^{-f} dx
    # Integrand: tau |grad f|^2 + f - n = tau (|x|^2 / (4 tau^2)) + |x|^2 / (4 tau) - n = |x|^2 / (2 tau) - n
    # Since E[|x|^2] = n * (2 tau), W_gauss = n - n = 0 identically for ALL tau > 0!
    n_dim = 3
    tau_vals = [0.25, 0.5, 1.0, 2.0]
    W_gauss = []
    # Exact Gauss-Hermite check in 1D (scales linearly by n_dim)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(32)
    for tau in tau_vals:
        # y = x / sqrt(4 tau), so f = y^2, |grad f|^2 = y^2 / tau, dm_1d = e^{-y^2} dy / sqrt(pi)
        integrand_1d = (tau * (gh_x ** 2 / tau) + gh_x ** 2 - 1.0)
        W_1d = np.sum(gh_w * integrand_1d) / math.sqrt(math.pi)
        W_gauss.append(n_dim * W_1d)
    max_gauss_err = max(abs(val) for val in W_gauss)
    print(f"  [3A] Gaussian Shrinking Soliton (n=3): max |W(g,f,tau)| across tau={tau_vals} = {max_gauss_err:.2e} (exact 0)")
    assert max_gauss_err < 1e-14, f"Gaussian soliton W != 0: {max_gauss_err}"

    # 3B. Coupled Forward Unnormalized 2D Ricci Flow + Backward Conjugate Heat Eq on Bumpy S^2!
    # Forward unnormalized Ricci flow on S^2: du/dt = -K = -e^{-2u}(1 - Delta_{S^2} u), R = 2K.
    # Measure dm = e^{-f} dA = e^{2u - f} dA_{S^2}. Let v = e^{-f} (density w.r.t. dA) and
    # rho = e^{2u - f} (density w.r.t. fixed background dA_{S^2} = 2pi dx!).
    # Conjugate heat equation: d_t(v dA) = -Delta_g(v) dA => d_t rho = -Delta_{S^2}(rho e^{-2u})!
    # WAIT: Because Delta_g = e^{-2u} Delta_{S^2} and dA = e^{2u} dA_{S^2}, we have:
    #   Delta_g(v) dA = Delta_{S^2}(v) dA_{S^2} = Delta_{S^2}(rho e^{-2u}) dA_{S^2}!!
    # So solving BACKWARD in time (s = T - t, d/ds = -d/dt):
    #   d rho / ds = +Delta_{S^2}(rho * e^{-2u(t)})   (a pure forward heat equation in s!)
    # AND int rho dA_{S^2} = 2*pi * sum(w * rho) = 1 is CONSERVED TO MACHINE PRECISION!
    T = 0.28
    dt = 0.0005
    n_steps = int(round(T / dt))

    # Forward Ricci flow trajectory u(t_k) for k = 0..n_steps
    u = u_init.copy()
    u_traj = [u.copy()]
    for _ in range(n_steps):
        def rhs_u(uv):
            lap_u = laplacian_s2(uv, P, fwd, eigs)
            du = -(1.0 - lap_u) * np.exp(-2.0 * uv)
            return (fwd @ du) @ P
        k1 = rhs_u(u)
        k2 = rhs_u(u + 0.5 * dt * k1)
        k3 = rhs_u(u + 0.5 * dt * k2)
        k4 = rhs_u(u + dt * k3)
        u = u + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        u_traj.append(u.copy())

    # Backward conjugate heat equation from s = 0 (t = T) to s = T (t = 0)
    # Initial terminal condition at t = T: uniform density v(T) = 1 / A(T) => rho(T) = e^{2u(T)} / A(T)
    e2u_T = np.exp(2.0 * u_traj[-1])
    A_T = 2.0 * math.pi * np.sum(w * e2u_T)
    rho = e2u_T / A_T
    rho_traj = [None] * (n_steps + 1)
    rho_traj[n_steps] = rho.copy()

    for k in range(n_steps - 1, -1, -1):
        # RK4 backward step from k+1 to k using u at k+1, mid, k
        u_hi = u_traj[k + 1]
        u_lo = u_traj[k]
        u_mid = 0.5 * (u_hi + u_lo)
        def rhs_rho(rv, uv):
            v = rv * np.exp(-2.0 * uv)
            return laplacian_s2(v, P, fwd, eigs)
        r1 = rhs_rho(rho, u_hi)
        r2 = rhs_rho(rho + 0.5 * dt * r1, u_mid)
        r3 = rhs_rho(rho + 0.5 * dt * r2, u_mid)
        r4 = rhs_rho(rho + dt * r3, u_lo)
        rho = rho + (dt / 6.0) * (r1 + 2 * r2 + 2 * r3 + r4)
        rho_traj[k] = rho.copy()

    # Evaluate Perelman's F-functional and W-entropy along t in [0, T]
    # F(t) = int (R + |grad_g f|^2) e^{-f} dA = 2*pi * sum(w * (2K + e^{-2u}|grad_{S^2} f|^2) * rho)
    # W(t) = int [tau*(R + |grad_g f|^2) + f_tilde - 2] * rho dA_{S^2}, where (4pi tau)^{-1} e^{-f_tilde} = v = rho e^{-2u}
    #   => f_tilde = -ln(4*pi*tau * v)
    tau_end = 0.45  # tau(t) = tau_end + (T - t) > 0
    F_vals = []
    W_vals = []
    mass_errs = []
    sample_idx = np.linspace(0, n_steps, 29, dtype=int)
    for k in sample_idx:
        t_k = k * dt
        tau_k = tau_end + (T - t_k)
        uk = u_traj[k]
        rhok = rho_traj[k]
        e2uk = np.exp(2.0 * uk)
        vk = rhok / e2uk
        fk = -np.log(vk)
        mass = 2.0 * math.pi * np.sum(w * rhok)
        mass_errs.append(abs(mass - 1.0))

        K = (1.0 - laplacian_s2(uk, P, fwd, eigs)) / e2uk
        R = 2.0 * K
        grad_f_sq = grad_sq_s2(fk, x, dP, fwd) / e2uk
        F_k = 2.0 * math.pi * np.sum(w * (R + grad_f_sq) * rhok)
        f_tilde = fk - math.log(4.0 * math.pi * tau_k)
        W_k = 2.0 * math.pi * np.sum(w * (tau_k * (R + grad_f_sq) + f_tilde - 2.0) * rhok)
        F_vals.append(F_k)
        W_vals.append(W_k)

    dF_diffs = np.diff(F_vals)
    dW_diffs = np.diff(W_vals)
    min_dF = float(dF_diffs.min())
    min_dW = float(dW_diffs.min())
    max_mass_err = max(mass_errs)
    print(f"  [3B] Conjugate Heat Probability Conservation max |int e^-f dA - 1| = {max_mass_err:.2e}")
    print(f"       Perelman F-functional: {F_vals[0]:+.5f} -> {F_vals[-1]:+.5f} (Delta F = {F_vals[-1]-F_vals[0]:+.5f}, min step = {min_dF:+.2e})")
    print(f"       Perelman W-entropy   : {W_vals[0]:+.5f} -> {W_vals[-1]:+.5f} (Delta W = {W_vals[-1]-W_vals[0]:+.5f}, min step = {min_dW:+.2e})")

    assert max_mass_err < 1e-13, f"Conjugate heat mass drift: {max_mass_err}"
    assert min_dF > 0.0 and F_vals[-1] > F_vals[0], f"Perelman F not strictly increasing: {min_dF}"
    assert min_dW > 0.0 and W_vals[-1] > W_vals[0], f"Perelman W not strictly increasing: {min_dW}"
    print("  [PASS] Module 3: Strict Monotonicity of BOTH Perelman F & W-Entropy Verified!\n")


# =============================================================================
# MODULE 4: DISCRETE COMBINATORIAL RICCI FLOW & 3-GEOMETRY UNIFORMIZATION
# =============================================================================
def discrete_curvatures(V, faces, edges, l0, u):
    """Conformal edge lengths l_ij = l0_ij * exp((u_i + u_j)/2) and angle-defect K_i."""
    l = {}
    for (a, b), base in zip(edges, l0):
        l[(a, b)] = base * math.exp(0.5 * (u[a] + u[b]))
    angle_sum = np.zeros(V)
    for (i, j, k) in faces:
        a = l[(min(j, k), max(j, k))]
        b = l[(min(i, k), max(i, k))]
        c = l[(min(i, j), max(i, j))]
        # Law of cosines (clamped safely)
        cos_i = max(-1.0, min(1.0, (b * b + c * c - a * a) / (2.0 * b * c)))
        cos_j = max(-1.0, min(1.0, (a * a + c * c - b * b) / (2.0 * a * c)))
        cos_k = max(-1.0, min(1.0, (a * a + b * b - c * c) / (2.0 * a * b)))
        angle_sum[i] += math.acos(cos_i)
        angle_sum[j] += math.acos(cos_j)
        angle_sum[k] += math.acos(cos_k)
    return 2.0 * math.pi - angle_sum


def build_icosahedron_mesh():
    """Closed S^2 triangulation: V=12, E=30, F=20, chi = +2."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    pts = np.array([
        [-1,  phi, 0], [ 1,  phi, 0], [-1, -phi, 0], [ 1, -phi, 0],
        [0, -1,  phi], [0,  1,  phi], [0, -1, -phi], [0,  1, -phi],
        [ phi, 0, -1], [ phi, 0,  1], [-phi, 0, -1], [-phi, 0,  1],
    ], dtype=float)
    faces = [
        (0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),
        (1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),
        (3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),
        (4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1),
    ]
    return 12, faces, 2


def build_torus_mesh(nx=4, ny=4):
    """Closed T^2 triangulation: V=16, E=48, F=32, chi = 0."""
    faces = []
    def vid(ix, iy):
        return (iy % ny) * nx + (ix % nx)
    for iy in range(ny):
        for ix in range(nx):
            v00 = vid(ix, iy)
            v10 = vid(ix + 1, iy)
            v01 = vid(ix, iy + 1)
            v11 = vid(ix + 1, iy + 1)
            faces.append((v00, v10, v11))
            faces.append((v00, v11, v01))
    return nx * ny, faces, 0


def build_genus2_mesh():
    """
    Closed orientable genus-2 surface (V=10, E=36, F=24, chi = 10 - 36 + 24 = -2):
    Constructed by taking two disjoint icosahedra (12+12=24 V, 20+20=40 F),
    removing 1 triangle from each (38 F), and gluing along the 3 boundary vertices
    -> V = 21, F = 38, E = 57 -> chi = 21 - 57 + 38 = +2? Wait: gluing two spheres
    along a disk is still S^2! To get genus g=2, glue TWO Tori (T^2 # T^2) along
    one removed triangle each:
      T1: V=9, E=27, F=18 (chi=0); T2: V=9, E=27, F=18 (chi=0).
      Remove 1 face from each (-2 F) and identify their 3 boundary vertices (-3 V, -3 E):
      V = 15, E = 51, F = 34 => chi = 15 - 51 + 34 = -2 (exact Genus-2!).
    """
    _, f1, _ = build_torus_mesh(3, 3)  # V=9, vertices 0..8
    _, f2, _ = build_torus_mesh(3, 3)  # V=9, shift by +9 -> 9..17
    # Remove face (0, 1, 4) from T1 and (0, 1, 4) from T2 (opposite orientation for orientability)
    hole1 = f1[0]  # (0, 1, 4)
    hole2 = f2[0]  # (0, 1, 4)
    # Map T2 vertices: hole2[0]->hole1[0], hole2[1]->hole1[2], hole2[2]->hole1[1], others -> 9..14
    remap = {hole2[0]: hole1[0], hole2[1]: hole1[2], hole2[2]: hole1[1]}
    nxt = 9
    for v in range(9):
        if v not in remap:
            remap[v] = nxt
            nxt += 1
    faces = list(f1[1:])
    for (a, b, c) in f2[1:]:
        faces.append((remap[a], remap[b], remap[c]))
    return 15, faces, -2


def run_module4_discrete_uniformization():
    print("=" * 76)
    print("MODULE 4: Discrete Combinatorial Ricci Flow (Uniformization chi=+2, 0, -2)")
    print("=" * 76)
    rng = np.random.default_rng(98)

    geoms = [
        ("Spherical S^2  (chi = +2)", *build_icosahedron_mesh()),
        ("Euclidean T^2  (chi =  0)", *build_torus_mesh(4, 4)),
        ("Hyperbolic g=2 (chi = -2)", *build_genus2_mesh()),
    ]
    for label, V, faces, chi_expected in geoms:
        edge_set = set()
        for (a, b, c) in faces:
            for u_e, v_e in ((a, b), (b, c), (a, c)):
                edge_set.add((min(u_e, v_e), max(u_e, v_e)))
        edges = sorted(edge_set)
        E, F = len(edges), len(faces)
        chi = V - E + F
        assert chi == chi_expected, f"Euler mismatch for {label}: {chi} != {chi_expected}"

        # Distort initial conformal factors randomly so curvature is wildly non-uniform
        l0 = np.ones(E)
        u = rng.uniform(-0.35, 0.35, size=V)
        u -= u.mean()
        K_target = 2.0 * math.pi * chi / V

        K0 = discrete_curvatures(V, faces, edges, l0, u)
        gb0_err = abs(K0.sum() - 2.0 * math.pi * chi)
        err0 = float(np.max(np.abs(K0 - K_target)))

        # Normalized discrete Ricci flow: du_i/dt = K_target - K_i
        # Wait: in 2D discrete conformal metric, increasing u_i expands edges around i,
        # which DECREASES angles around i (WAIT: increasing u_i makes edges incident to i
        # longer, which makes the OPPOSITE edges shorter relative to them, making angles
        # AT vertex i SMALLER -> K_i = 2pi - sum(theta_i) INCREASES!).
        # So dK_i / du_i > 0 -> stable flow is du_i / dt = +(K_target - K_i) or -(K_i - K_target)!
        # Let's check: if K_i > K_target, we want K_i to decrease => du_i/dt < 0 => du_i/dt = K_target - K_i!
        dt = 0.08
        for _ in range(400):
            K = discrete_curvatures(V, faces, edges, l0, u)
            u = u + dt * (K_target - K)
            u -= u.mean()
        Kf = discrete_curvatures(V, faces, edges, l0, u)
        gbf_err = abs(Kf.sum() - 2.0 * math.pi * chi)
        errf = float(np.max(np.abs(Kf - K_target)))
        print(f"  {label} | V={V:2d} E={E:2d} F={F:2d} | K_bar={K_target:+.4f} | max|K-K_bar|: {err0:.4f} -> {errf:.2e} | GB err={gbf_err:.2e}")
        assert gb0_err < 1e-12 and gbf_err < 1e-12, f"Discrete Gauss-Bonnet failed: {gbf_err}"
        assert errf < 1e-10, f"Discrete Ricci flow did not converge on {label}: {errf}"

    print("  [PASS] Module 4: Exact 3-Geometry Discrete Uniformization (Spherical / Flat / Hyperbolic)!\n")


PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const grad = { addColorStop() {} };
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : () => grad, set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, textContent: '', value: '', checked: true, width: 840, height: 490,
  classList: { toggle() {}, add() {}, remove() {}, contains: () => false }, getContext: () => ctx, addEventListener() {}, getAttribute: () => null });
const box = { addEventListener() {}, requestAnimationFrame: () => 0, setTimeout: () => 0,
  document: { getElementById: el, documentElement: el('_root'), body: el('_body') } };
box.window = box;
const end = src.lastIndexOf('})();');
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={perelmanData,advance3DFrame,get s(){return didSurgery},get r(){return [rBeforeCut,rAfterCut]},set play(v){play1=v}};' + src.slice(end), box);
const x = box.x, out = {};
out.F = x.perelmanData.Fs; out.W = x.perelmanData.Ws;
box.loadShape('peanut'); for (let i = 0; i < 50; i++) box.stepOnce0();
out.sigma = el('kpiSigK').textContent; out.factor = el('p0Factor').textContent;
box.load3D('fat'); box.triggerSurgeryNow(); out.fat = [x.s, el('t1StatusPill').textContent];
box.load3D('thin'); x.play = true; for (let i = 0; i < 4000 && !x.s; i++) x.advance3DFrame();
out.thin = [x.s, ...x.r];
console.log(JSON.stringify(out));
"""


def test_page():
    print("=" * 76)
    print("THE PAGE")
    print("=" * 76)
    node = shutil.which("node")
    if not node:
        print("  node not found: page code not run")
        return
    page = Path(__file__).resolve().parent.parent / "labs" / "ricci_flow_perelman_viz.html"
    res = subprocess.run([node, "-e", PAGE_DRIVER, str(page)], capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stderr[-2000:]
    p = json.loads(res.stdout)
    assert all(np.diff(p["F"]) > 0) and all(np.diff(p["W"]) > 0)
    print(f"  entropy curves rise at every plotted step: F {p['F'][0]:.2f} -> {p['F'][-1]:.2f}, W {p['W'][0]:.3f} -> {p['W'][-1]:.3f}")
    print(f"  peanut at t = 3: sigma_K = {p['sigma']}, shrunk by {p['factor']}")
    assert float(p["factor"]) > 1e4
    assert p["fat"][0] is False and "NOTHING TO CUT" in p["fat"][1], p["fat"]
    done, before, after = p["thin"]
    print(f"  fat peanut: cut refused; thin dumbbell: peak R {before:.1f} -> {after:.1f} at the cut")
    assert done and after > 1.5 * before


def main():
    x, w, P, fwd, eigs, dP, u_init = run_module1_2d_uniformization()
    run_module2_3d_neckpinch_surgery()
    run_module3_perelman_entropy(x, w, P, fwd, eigs, dP, u_init)
    run_module4_discrete_uniformization()
    test_page()
    print("=" * 76)
    print("ALL LAB #98 CHECKS PASSED (numerical examples, not proofs)")
    print("=" * 76)


if __name__ == "__main__":
    main()

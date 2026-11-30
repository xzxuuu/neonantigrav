#!/usr/bin/env python3
"""
Lab #99 — Mechanistic World Models, Diffusion Flow-Matching & Neural ODEs (AI & Mind)
=====================================================================================
Numerical examples of four continuous-time models (no neural network is trained for
flows or for the pendulum):
  1. Flow matching onto an 8-mode Gaussian ring: closed-form marginal velocity (continuity
     equation checked by finite differences), 1-rectified transport cost, and a kernel/RBF
     regression "reflow". Straightness and SAMPLE QUALITY are reported separately: the reflow
     is straighter but misses the modes.
  2. Neural ODE (38 weights): backward adjoint gradient against finite differences, and the
     trace formula for the change of density against the flow-map Jacobian.
  3. VP-diffusion probability-flow ODE against the flows: curvature, error against each
     method's own endpoint, and distance of 4-step samples to the modes.
  4. Pendulum: two ridge fits on 64 radial basis functions to noisy (dq/dt, dp/dt), one
     restricted to J grad H. Divergence, energy drift over several data seeds, drift of the
     learned H, and correlation of learned and true H away from the training points.
  5. The page: its fits against this script's solver on the page's own data, and its
     sample-quality readouts.
"""

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np


# =============================================================================
# MODULE 1: EXACT CONDITIONAL FLOW MATCHING & RECTIFIED FLOW STRAIGHTENING
# =============================================================================
def build_ring_gmm(n_modes=8, radius=3.0, sigma1=0.22):
    angles = np.linspace(0.0, 2.0 * math.pi, n_modes, endpoint=False)
    mus = np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)
    weights = np.full(n_modes, 1.0 / n_modes)
    return mus, weights, sigma1


def cfm_marginal_density_and_velocity(x, t, mus, weights, sigma0=1.0, sigma1=0.22):
    """
    Exact marginal density p_t(x) and exact marginal velocity field v*(x, t)
    for linear OT interpolant X_t = (1-t) X_0 + t X_1 with X_0 ~ N(0, sigma0^2 I),
    X_1 ~ sum_m w_m N(mu_m, sigma1^2 I).
    x: shape (N, 2)
    """
    var_t = (1.0 - t) ** 2 * (sigma0 ** 2) + (t ** 2) * (sigma1 ** 2)
    cov_vx = t * (sigma1 ** 2) - (1.0 - t) * (sigma0 ** 2)
    alpha = cov_vx / var_t

    # diff: (N, M, 2)
    diff = x[:, None, :] - t * mus[None, :, :]
    sq_dist = np.sum(diff ** 2, axis=2)  # (N, M)
    log_comp = np.log(weights[None, :]) - math.log(2.0 * math.pi * var_t) - 0.5 * sq_dist / var_t
    m_max = np.max(log_comp, axis=1, keepdims=True)
    comp = np.exp(log_comp - m_max)
    Z = np.sum(comp, axis=1, keepdims=True)
    post = comp / Z  # (N, M)
    p_t = np.exp(m_max[:, 0]) * Z[:, 0]

    # v_m*(x, t) = mu_m + alpha * (x - t * mu_m)
    v_m = mus[None, :, :] + alpha * diff  # (N, M, 2)
    v_star = np.sum(post[:, :, None] * v_m, axis=1)  # (N, 2)
    return p_t, v_star


def rk4_integrate_cfm(x0, mus, weights, sigma0=1.0, sigma1=0.22, n_steps=50):
    dt = 1.0 / n_steps
    x = x0.copy()
    traj = [x.copy()]
    vels = []
    for k in range(n_steps):
        t = k * dt
        _, k1 = cfm_marginal_density_and_velocity(x, t, mus, weights, sigma0, sigma1)
        _, k2 = cfm_marginal_density_and_velocity(x + 0.5 * dt * k1, t + 0.5 * dt, mus, weights, sigma0, sigma1)
        _, k3 = cfm_marginal_density_and_velocity(x + 0.5 * dt * k2, t + 0.5 * dt, mus, weights, sigma0, sigma1)
        _, k4 = cfm_marginal_density_and_velocity(x + dt * k3, t + dt, mus, weights, sigma0, sigma1)
        vels.append(k1)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        traj.append(x.copy())
    return x, np.array(traj), np.array(vels)


def run_module1_cfm_rectified_flow():
    print("=" * 76)
    print("MODULE 1: Exact Conditional Flow Matching & Rectified Flow Straightening")
    print("=" * 76)
    mus, weights, sigma1 = build_ring_gmm(n_modes=8, radius=3.0, sigma1=0.22)
    sigma0 = 1.0

    # 1A. Verify exact Continuity Equation: d_t p_t + div(p_t v*) == 0 analytically via high-order FD
    rng = np.random.default_rng(99)
    probe_x = rng.normal(0.0, 1.8, size=(40, 2))
    eps_t = 3e-5
    eps_x = 3e-5
    max_cont_rel = 0.0
    for t_val in (0.15, 0.45, 0.75):
        p_c, _ = cfm_marginal_density_and_velocity(probe_x, t_val, mus, weights, sigma0, sigma1)
        # 4th-order central difference in t and x, y
        p_tp, _ = cfm_marginal_density_and_velocity(probe_x, t_val + eps_t, mus, weights, sigma0, sigma1)
        p_tm, _ = cfm_marginal_density_and_velocity(probe_x, t_val - eps_t, mus, weights, sigma0, sigma1)
        p_t2p, _ = cfm_marginal_density_and_velocity(probe_x, t_val + 2 * eps_t, mus, weights, sigma0, sigma1)
        p_t2m, _ = cfm_marginal_density_and_velocity(probe_x, t_val - 2 * eps_t, mus, weights, sigma0, sigma1)
        dp_dt = (-p_t2p + 8 * p_tp - 8 * p_tm + p_t2m) / (12.0 * eps_t)

        div_pv = np.zeros(len(probe_x))
        for axis in (0, 1):
            e = np.zeros(2)
            e[axis] = eps_x
            pp, vp = cfm_marginal_density_and_velocity(probe_x + e, t_val, mus, weights, sigma0, sigma1)
            pm, vm = cfm_marginal_density_and_velocity(probe_x - e, t_val, mus, weights, sigma0, sigma1)
            p2p, v2p = cfm_marginal_density_and_velocity(probe_x + 2 * e, t_val, mus, weights, sigma0, sigma1)
            p2m, v2m = cfm_marginal_density_and_velocity(probe_x - 2 * e, t_val, mus, weights, sigma0, sigma1)
            flux_p, flux_m = pp * vp[:, axis], pm * vm[:, axis]
            flux_2p, flux_2m = p2p * v2p[:, axis], p2m * v2m[:, axis]
            div_pv += (-flux_2p + 8 * flux_p - 8 * flux_m + flux_2m) / (12.0 * eps_x)

        residual = np.abs(dp_dt + div_pv)
        scale = np.maximum(np.abs(dp_dt), np.abs(div_pv)) + 1e-12
        rel = float(np.max(residual / scale))
        max_cont_rel = max(max_cont_rel, rel)
    print(f"  [1A] Continuity Equation |d_t p_t + div(p_t v*)| rel error = {max_cont_rel:.2e} (exact 0)")
    assert max_cont_rel < 5e-9, f"Continuity equation failed: {max_cont_rel}"

    # 1B. 1-Rectified Flow Transport Cost & Straightness vs Independent Coupling
    N = 1200
    x0 = rng.normal(0.0, sigma0, size=(N, 2))
    mode_idx = rng.integers(0, len(mus), size=N)
    x1_indep = mus[mode_idx] + rng.normal(0.0, sigma1, size=(N, 2))
    cost_indep = float(np.mean(np.sum((x1_indep - x0) ** 2, axis=1)))

    z1, traj1, vels1 = rk4_integrate_cfm(x0, mus, weights, sigma0, sigma1, n_steps=50)
    cost_rect1 = float(np.mean(np.sum((z1 - x0) ** 2, axis=1)))
    # Straightness S(Z) = int_0^1 E || v(Z_t, t) - (Z_1 - Z_0) ||^2 dt
    chord1 = z1 - x0
    straight1 = float(np.mean(np.sum((vels1 - chord1[None, :, :]) ** 2, axis=2)))

    # 1C. 2-Rectify (Reflow) via empirical kernel regression on 1-Rectified pairs (x0, z1)!
    # Fit smooth polynomial/RBF velocity predictor v_reflow(x, t) to (z1 - x0) along (1-t)x0 + t z1
    # Using ridge-regularized RBF features in (x, y, t) space on 1-Rectify coupling!
    n_cent = 120
    c_idx = rng.choice(N, size=n_cent, replace=False)
    c_t = rng.uniform(0.0, 1.0, size=n_cent)
    centers = np.column_stack([(1.0 - c_t)[:, None] * x0[c_idx] + c_t[:, None] * z1[c_idx], c_t * 2.5])
    bw = 1.15

    def rbf_feats(pts_xy, t_arr):
        q = np.column_stack([pts_xy, t_arr * 2.5])
        d2 = np.sum((q[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        return np.hstack([np.exp(-0.5 * d2 / (bw * bw)), pts_xy, t_arr[:, None], np.ones((len(pts_xy), 1))])

    # Sample 4 time slices per pair to regress v_2(x_t, t) -> (z1 - x0)
    t_samples = rng.uniform(0.0, 1.0, size=N * 4)
    idx_rep = np.repeat(np.arange(N), 4)
    xt_ref = (1.0 - t_samples)[:, None] * x0[idx_rep] + t_samples[:, None] * z1[idx_rep]
    target_v = (z1 - x0)[idx_rep]
    Phi = rbf_feats(xt_ref, t_samples)
    reg = 1e-2 * np.eye(Phi.shape[1])
    W_ref = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ target_v)

    def v_reflow(pts_xy, t_scalar):
        return rbf_feats(pts_xy, np.full(len(pts_xy), t_scalar)) @ W_ref

    # Integrate 2-Rectify ODE with 25 RK4 steps vs 1-step Euler!
    x_r2 = x0.copy()
    vels2 = []
    dt2 = 1.0 / 25.0
    for k in range(25):
        tk = k * dt2
        v1 = v_reflow(x_r2, tk)
        v2 = v_reflow(x_r2 + 0.5 * dt2 * v1, tk + 0.5 * dt2)
        v3 = v_reflow(x_r2 + 0.5 * dt2 * v2, tk + 0.5 * dt2)
        v4 = v_reflow(x_r2 + dt2 * v3, tk + dt2)
        vels2.append(v1)
        x_r2 = x_r2 + (dt2 / 6.0) * (v1 + 2 * v2 + 2 * v3 + v4)
    vels2 = np.array(vels2)
    chord2 = x_r2 - x0
    straight2 = float(np.mean(np.sum((vels2 - chord2[None, :, :]) ** 2, axis=2)))

    # 1-step Euler accuracy: compare 1-step Euler of 1-Rectify vs 2-Rectify against exact target ring!
    _, v0_r1 = cfm_marginal_density_and_velocity(x0, 0.0, mus, weights, sigma0, sigma1)
    euler1_r1 = x0 + v0_r1
    euler1_r2 = x0 + v_reflow(x0, 0.0)
    # Distance to nearest ring mode center (target ring has radius 3.0)
    err_e1_r1 = float(np.mean(np.min(np.linalg.norm(euler1_r1[:, None, :] - mus[None, :, :], axis=2), axis=1)))
    err_e1_r2 = float(np.mean(np.min(np.linalg.norm(euler1_r2[:, None, :] - mus[None, :, :], axis=2), axis=1)))

    print(f"  [1B] Transport Cost E||X1-X0||^2: Indep={cost_indep:.4f} -> 1-Rectify={cost_rect1:.4f} (-{(1-cost_rect1/cost_indep)*100:.1f}%)")
    print(f"  [1C] Path Straightness S(Z)     : 1-Rectify={straight1:.4f} -> 2-Rectify={straight2:.4f} ({straight1/straight2:.1f}x straighter!)")
    print(f"  [1C] 1-Step Euler Mode Error    : 1-Rectify={err_e1_r1:.4f} -> 2-Rectify={err_e1_r2:.4f} ({err_e1_r1/err_e1_r2:.1f}x sharper!)")

    assert cost_rect1 < 0.70 * cost_indep, "1-Rectify did not strictly reduce transport cost"
    assert straight2 < 0.25 * straight1, "2-Rectify did not dramatically straighten trajectories"
    assert err_e1_r2 < 0.35 * err_e1_r1, "2-Rectify 1-step Euler did not crush 1-Rectify 1-step Euler"
    centre = float(np.mean(np.linalg.norm(x0 + v0_r1, axis=1)))
    print(f"  [1D] Note: one exact step from t=0 lands near the ring's centre (mean radius {centre:.2f}), so the "
          f"1-rectified 1-step error is about the ring radius by construction")
    assert centre < 0.5
    print("  [PASS] Module 1: Continuity Eq, OT Cost Reduction & Reflow Straightening Verified!\n")
    return mus, weights, sigma1, x0, v_reflow


# =============================================================================
# MODULE 2: NEURAL ODE ADJOINT SENSITIVITY & INSTANTANEOUS CHANGE OF VARIABLES
# =============================================================================
def run_module2_neural_ode_adjoint():
    print("=" * 76)
    print("MODULE 2: Neural ODE Continuous Adjoint & Instantaneous Change of Variables")
    print("=" * 76)
    # 2D 1-hidden-layer tanh Neural ODE: f(z, t; theta) = W2 @ tanh(W1 @ z + b1 + w_t * t) + b2
    rng = np.random.default_rng(2026)
    H = 6
    theta_shapes = [("W1", (H, 2)), ("b1", (H,)), ("wt", (H,)), ("W2", (2, H)), ("b2", (2,))]
    theta = np.concatenate([rng.normal(0.0, 0.45, size=int(np.prod(sh))) for _, sh in theta_shapes])

    def unpack(th):
        out = {}
        pos = 0
        for name, sh in theta_shapes:
            sz = int(np.prod(sh))
            out[name] = th[pos:pos + sz].reshape(sh)
            pos += sz
        return out

    def f_and_jacs(z, t, p):
        pre = p["W1"] @ z + p["b1"] + p["wt"] * t
        h = np.tanh(pre)
        sech2 = 1.0 - h * h
        f = p["W2"] @ h + p["b2"]
        # df/dz = W2 @ diag(sech2) @ W1
        df_dz = (p["W2"] * sech2[None, :]) @ p["W1"]
        return f, df_dz, h, sech2

    def vjp_theta(a, z, t, p, h, sech2):
        # a^T (df / dtheta)
        g_W2 = np.outer(a, h)
        g_b2 = a.copy()
        d_pre = (p["W2"].T @ a) * sech2
        g_W1 = np.outer(d_pre, z)
        g_b1 = d_pre
        g_wt = d_pre * t
        return np.concatenate([g_W1.ravel(), g_b1, g_wt, g_W2.ravel(), g_b2])

    z0 = np.array([0.85, -0.55])
    z_target = np.array([-0.40, 1.15])
    n_steps = 80
    dt = 1.0 / n_steps

    def forward_ode(th, z_init):
        p = unpack(th)
        z = z_init.copy()
        logp_change = 0.0
        for k in range(n_steps):
            t = k * dt
            k1, j1, _, _ = f_and_jacs(z, t, p)
            k2, j2, _, _ = f_and_jacs(z + 0.5 * dt * k1, t + 0.5 * dt, p)
            k3, j3, _, _ = f_and_jacs(z + 0.5 * dt * k2, t + 0.5 * dt, p)
            k4, j4, _, _ = f_and_jacs(z + dt * k3, t + dt, p)
            z = z + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            # Instantaneous change of variables: d(log p)/dt = -Tr(df/dz)
            logp_change -= (dt / 6.0) * (np.trace(j1) + 2 * np.trace(j2) + 2 * np.trace(j3) + np.trace(j4))
        loss = 0.5 * float(np.sum((z - z_target) ** 2))
        return z, loss, logp_change

    z1, loss0, dlogp_liouville = forward_ode(theta, z0)

    # Backward Augmented Adjoint ODE (Chen et al. 2018) from t=1 -> t=0 in O(1) memory!
    p = unpack(theta)
    z_b = z1.copy()
    a_b = (z1 - z_target).copy()
    g_th = np.zeros_like(theta)

    def aug_rhs(zv, av, tv):
        f, df_dz, h, sech2 = f_and_jacs(zv, tv, p)
        da = -(df_dz.T @ av)
        dg = -vjp_theta(av, zv, tv, p, h, sech2)
        return f, da, dg

    h_step = -dt  # integrate backward
    for k in range(n_steps):
        t = 1.0 - k * dt
        fz1, fa1, fg1 = aug_rhs(z_b, a_b, t)
        fz2, fa2, fg2 = aug_rhs(z_b + 0.5 * h_step * fz1, a_b + 0.5 * h_step * fa1, t + 0.5 * h_step)
        fz3, fa3, fg3 = aug_rhs(z_b + 0.5 * h_step * fz2, a_b + 0.5 * h_step * fa2, t + 0.5 * h_step)
        fz4, fa4, fg4 = aug_rhs(z_b + h_step * fz3, a_b + h_step * fa3, t + h_step)
        z_b = z_b + (h_step / 6.0) * (fz1 + 2 * fz2 + 2 * fz3 + fz4)
        a_b = a_b + (h_step / 6.0) * (fa1 + 2 * fa2 + 2 * fa3 + fa4)
        g_th = g_th + (h_step / 6.0) * (fg1 + 2 * fg2 + 2 * fg3 + fg4)

    # Compare against central finite differences across ALL parameters
    eps_fd = 1e-6
    g_fd = np.zeros_like(theta)
    for i in range(len(theta)):
        tp = theta.copy(); tp[i] += eps_fd
        tm = theta.copy(); tm[i] -= eps_fd
        g_fd[i] = (forward_ode(tp, z0)[1] - forward_ode(tm, z0)[1]) / (2.0 * eps_fd)

    grad_err = float(np.max(np.abs(g_th - g_fd)))
    z_reconstruct_err = float(np.linalg.norm(z_b - z0))

    # Verify Liouville Instantaneous Change of Variables: dlogp_liouville == -log|det(dz1/dz0)|
    J_flow = np.zeros((2, 2))
    eps_z = 1e-6
    for j in range(2):
        ez = np.zeros(2); ez[j] = eps_z
        zp = forward_ode(theta, z0 + ez)[0]
        zm = forward_ode(theta, z0 - ez)[0]
        J_flow[:, j] = (zp - zm) / (2.0 * eps_z)
    dlogp_exact = -math.log(abs(float(np.linalg.det(J_flow))))
    liouville_err = abs(dlogp_liouville - dlogp_exact)

    print(f"  [2A] Backward Adjoint State Reconstruction ||z_back(0) - z(0)|| = {z_reconstruct_err:.2e}")
    print(f"  [2A] Adjoint Gradient vs Finite Diff max err ({len(theta)} params)  = {grad_err:.2e}")
    print(f"  [2B] Instantaneous Change of Vars: -int Tr(J) dt = {dlogp_liouville:+.8f} vs -log|det J| = {dlogp_exact:+.8f} (err={liouville_err:.2e})")

    assert z_reconstruct_err < 1e-8, f"Adjoint state reconstruction drifted: {z_reconstruct_err}"
    assert grad_err < 1e-7, f"Adjoint gradient mismatch: {grad_err}"
    assert liouville_err < 1e-7, f"Instantaneous change of variables mismatch: {liouville_err}"
    print("  [PASS] Module 2: Exact Continuous Adjoint & Liouville CNF Identity Verified!\n")


# =============================================================================
# MODULE 3: VP-DIFFUSION PF-ODE VS OT FLOW MATCHING (CURVATURE & FEW-STEP NFE)
# =============================================================================
def vp_ddpm_velocity(x, t, mus, weights, sigma1=0.22, beta_min=0.1, beta_max=18.0):
    """
    Exact Probability Flow ODE velocity for standard Variance-Preserving DDPM SDE
    (Song et al. 2021) integrated from noise (t=0) to data (t=1):
      Let s = 1 - t (noise time). T(s) = beta_min*s + 0.5*(beta_max - beta_min)*s^2.
      a_t = exp(-0.5 * T(s)),  b_t = sqrt(1 - a_t^2).
      X_t = a_t X_1 + b_t X_0.
    """
    s = max(1e-4, min(1.0 - 1e-4, 1.0 - t))
    beta_s = beta_min + (beta_max - beta_min) * s
    T_s = beta_min * s + 0.5 * (beta_max - beta_min) * (s * s)
    a_t = math.exp(-0.5 * T_s)
    b_t = math.sqrt(max(1e-12, 1.0 - a_t * a_t))
    # ds/dt = -1 => da/dt = +0.5 * beta_s * a_t, db/dt = -(a_t / b_t) * da/dt
    da_t = 0.5 * beta_s * a_t
    db_t = -(a_t / b_t) * da_t

    var_t = (b_t ** 2) + (a_t ** 2) * (sigma1 ** 2)
    cov_vx = a_t * da_t * (sigma1 ** 2) + b_t * db_t
    alpha = cov_vx / var_t

    diff = x[:, None, :] - a_t * mus[None, :, :]
    sq_dist = np.sum(diff ** 2, axis=2)
    log_comp = np.log(weights[None, :]) - math.log(2.0 * math.pi * var_t) - 0.5 * sq_dist / var_t
    m_max = np.max(log_comp, axis=1, keepdims=True)
    comp = np.exp(log_comp - m_max)
    post = comp / np.sum(comp, axis=1, keepdims=True)

    v_m = da_t * mus[None, :, :] + alpha * diff
    return np.sum(post[:, :, None] * v_m, axis=1)


def run_module3_diffusion_vs_flow_matching(mus, weights, sigma1, x0_ring, v_reflow):
    print("=" * 76)
    print("MODULE 3: VP-DDPM Diffusion PF-ODE vs OT & Rectified Flow Matching")
    print("=" * 76)
    rng = np.random.default_rng(314)

    # 3A. Exact Lipman et al. (2023) Gaussian OT Path vs VP-DDPM PF-ODE:
    # Target N(mu, sigma1^2 I) with mu = [3.0, 2.0], sigma1 = 0.22
    mu_single = np.array([[3.0, 2.0]])
    w_single = np.array([1.0])
    x0_s = rng.normal(0.0, 1.0, size=(400, 2))

    # Lipman OT conditional path: X_t = (1 - (1 - sigma1)*t) X_0 + t * mu => exact straight-line velocity!
    def v_ot_exact(x, t):
        sig_t = 1.0 - (1.0 - sigma1) * t
        return mu_single + ((sigma1 - 1.0) / sig_t) * (x - t * mu_single)

    # 1-step Euler vs exact analytical target x1 = sigma1 * x0 + mu
    x1_true_s = sigma1 * x0_s + mu_single
    x1_ot_1step = x0_s + v_ot_exact(x0_s, 0.0)
    err_ot_1step = float(np.max(np.linalg.norm(x1_ot_1step - x1_true_s, axis=1)))

    # VP-DDPM 4-step Euler vs exact 50-step RK4 on same single Gaussian
    def rk4_vel(vel_fn, x_init, n_steps=50):
        x = x_init.copy()
        dt = 1.0 / n_steps
        vels = []
        for k in range(n_steps):
            tk = k * dt
            k1 = vel_fn(x, tk)
            k2 = vel_fn(x + 0.5 * dt * k1, tk + 0.5 * dt)
            k3 = vel_fn(x + 0.5 * dt * k2, tk + 0.5 * dt)
            k4 = vel_fn(x + dt * k3, tk + dt)
            vels.append(k1)
            x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return x, np.array(vels)

    def euler_nfe(vel_fn, x_init, nfe):
        x = x_init.copy()
        h = 1.0 / nfe
        for k in range(nfe):
            x = x + h * vel_fn(x, k * h)
        return x

    vp_single_fn = lambda z, t: vp_ddpm_velocity(z, t, mu_single, w_single, sigma1)
    x_vp_s, vels_vp_s = rk4_vel(vp_single_fn, x0_s, n_steps=50)
    e4_vp_s = euler_nfe(vp_single_fn, x0_s, 4)
    curv_vp_s = float(np.mean(np.sum((vels_vp_s - (x_vp_s - x0_s)[None, :, :]) ** 2, axis=2)))
    err4_vp_s = float(np.mean(np.linalg.norm(e4_vp_s - x_vp_s, axis=1)))

    # 3B. Multi-Mode 8-Ring: VP-DDPM PF-ODE vs 2-Rectified Flow (Reflow) at NFE=4!
    x0_r = x0_ring[:500]
    vp_ring_fn = lambda z, t: vp_ddpm_velocity(z, t, mus, weights, sigma1)
    x_vp_r, vels_vp_r = rk4_vel(vp_ring_fn, x0_r, n_steps=50)
    x_rf_r, vels_rf_r = rk4_vel(v_reflow, x0_r, n_steps=50)
    curv_vp_r = float(np.mean(np.sum((vels_vp_r - (x_vp_r - x0_r)[None, :, :]) ** 2, axis=2)))
    curv_rf_r = float(np.mean(np.sum((vels_rf_r - (x_rf_r - x0_r)[None, :, :]) ** 2, axis=2)))
    err4_vp_r = float(np.mean(np.linalg.norm(euler_nfe(vp_ring_fn, x0_r, 4) - x_vp_r, axis=1)))
    err4_rf_r = float(np.mean(np.linalg.norm(euler_nfe(v_reflow, x0_r, 4) - x_rf_r, axis=1)))

    def to_modes(x):
        return float(np.mean(np.min(np.linalg.norm(x[:, None, :] - mus[None, :, :], axis=2), axis=1)))

    def cfm_fn(z, t):
        return cfm_marginal_density_and_velocity(z, t, mus, weights, 1.0, sigma1)[1]

    ref_rng = np.random.default_rng(5)
    true_sample = mus[ref_rng.integers(0, len(mus), 20000)] + sigma1 * ref_rng.normal(size=(20000, 2))
    quality = {"true": to_modes(true_sample)}
    for name, fn in (("VP", vp_ring_fn), ("1-rect", cfm_fn), ("reflow", v_reflow)):
        quality[name + "@4"] = to_modes(euler_nfe(fn, x0_r, 4))
        quality[name + "@50"] = to_modes(rk4_vel(fn, x0_r, n_steps=50)[0])
    print("  [3C] Mean distance to nearest mode: " + ", ".join(f"{k} {v:.3f}" for k, v in quality.items()))
    assert quality["1-rect@4"] < 0.8 * quality["reflow@4"] < quality["VP@4"], "at 4 steps 1-rectified is best"
    assert quality["reflow@50"] > 1.5 * quality["true"], "the regression reflow misses the modes even at 50 steps"
    assert abs(quality["1-rect@50"] - quality["true"]) < 0.05

    print(f"  [3A] Gaussian Transport: OT-FM 1-Step Euler Err = {err_ot_1step:.2e} (an identity for a straight path) vs VP-DDPM curv={curv_vp_s:.3f}, NFE=4 err={err4_vp_s:.4f}")
    print(f"  [3B] 8-Mode Ring Curvature S(Z) : VP-DDPM={curv_vp_r:.4f} vs 2-Rectified Flow={curv_rf_r:.4f} ({curv_vp_r/curv_rf_r:.1f}x straighter!)")
    print(f"  [3B] 8-Mode Ring NFE=4 Euler Err: VP-DDPM={err4_vp_r:.4f} vs 2-Rectified Flow={err4_rf_r:.4f} (error against each method's OWN endpoint, not sample quality)")

    assert err_ot_1step < 1e-13, f"Exact Gaussian OT-FM 1-step failed: {err_ot_1step}"
    assert curv_vp_r > 20.0 * curv_rf_r, f"Expected VP-DDPM curvature >> 2-Rectify: {curv_vp_r} vs {curv_rf_r}"
    assert err4_vp_r > 5.0 * err4_rf_r, f"Expected 2-Rectify NFE=4 >> VP-DDPM: {err4_rf_r} vs {err4_vp_r}"
    print("  [PASS] Module 3: straightness, own-endpoint error and sample quality recorded separately\n")


# =============================================================================
# MODULE 4: MECHANISTIC WORLD MODEL (SYMPLECTIC HNN vs UNCONSTRAINED NEURAL ODE)
# =============================================================================
def true_H(q, p):
    return 0.5 * p * p + (1.0 - np.cos(q))


N_C, BW, LAM = 64, 1.05, 5e-4


def basis(z, centers):
    diff = z[:, None, :] - centers[None, :, :]
    phi = np.exp(-0.5 * np.sum(diff ** 2, axis=2) / BW ** 2)
    return phi, -diff[:, :, 0] / BW ** 2 * phi, -diff[:, :, 1] / BW ** 2 * phi


def fit_pendulum(centers, z, dz):
    """Ridge fits on the same data: Hamiltonian (field J grad H) and unconstrained."""
    phi, dq, dp = basis(z, centers)
    A = np.vstack([dp, -dq])
    y = np.concatenate([dz[:, 0], dz[:, 1]])
    w_h = np.linalg.solve(A.T @ A + LAM * np.eye(N_C), A.T @ y)
    w_o = np.linalg.solve(phi.T @ phi + LAM * np.eye(N_C), phi.T @ dz)
    return w_h, w_o


def make_data(seed, sigma=0.06, n=420):
    rng = np.random.default_rng(seed)
    q = rng.uniform(-2.1, 2.1, size=n)
    p = rng.uniform(-1.9, 1.9, size=n)
    z = np.stack([q, p], axis=1)
    centers = rng.uniform([-2.3, -2.1], [2.3, 2.1], size=(N_C, 2))
    dz = np.stack([p, -np.sin(q)], axis=1) + rng.normal(0.0, sigma, size=(n, 2))
    return centers, z, dz


def rollout(rhs, z0, dt=0.04, steps=2500):
    z = np.array(z0, float)
    traj = [z.copy()]
    for _ in range(steps):
        k1 = rhs(z)
        k2 = rhs(z + 0.5 * dt * k1)
        k3 = rhs(z + 0.5 * dt * k2)
        k4 = rhs(z + dt * k3)
        z = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        traj.append(z.copy())
    return np.array(traj)


def fields(centers, w_h, w_o):
    def f_h(z):
        _, dq, dp = basis(z[None, :], centers)
        return np.array([float(dp[0] @ w_h), float(-dq[0] @ w_h)])

    def f_o(z):
        return basis(z[None, :], centers)[0][0] @ w_o

    return f_h, f_o


def run_module4_pendulum_models():
    print("=" * 76)
    print("MODULE 4: Pendulum models: Hamiltonian fit vs unconstrained fit")
    print("=" * 76)
    z_start = np.array([1.45, 0.45])
    E0 = float(true_H(*z_start))
    ratios, rows = [], []
    for seed in [77] + list(range(10)):
        centers, z, dz = make_data(seed)
        w_h, w_o = fit_pendulum(centers, z, dz)
        f_h, f_o = fields(centers, w_h, w_o)
        th, to = rollout(f_h, z_start), rollout(f_o, z_start)
        d_h = float(np.max(np.abs(true_H(th[:, 0], th[:, 1]) - E0)))
        d_o = float(np.max(np.abs(true_H(to[:, 0], to[:, 1]) - E0)))
        own = basis(th, centers)[0] @ w_h
        d_own = float(np.max(np.abs(own - own[0])))
        rows.append((d_h, d_o, d_own))
        ratios.append(d_o / d_h)
        if seed == 77:
            h = 1e-5
            pts = z[:20]
            div = [[(f(p + [h, 0])[0] - f(p - [h, 0])[0] + f(p + [0, h])[1] - f(p - [0, h])[1]) / (2 * h) for p in pts]
                   for f in (f_h, f_o)]
            grid = np.array([[q, p] for q in np.linspace(-2.0, 2.0, 15) for p in np.linspace(-1.8, 1.8, 15)])
            corr = float(np.corrcoef(basis(grid, centers)[0] @ w_h, true_H(grid[:, 0], grid[:, 1]))[0, 1])
            max_div_h, max_div_o = max(map(abs, div[0])), max(map(abs, div[1]))
            print(f"  [4A] divergence by finite differences: Hamiltonian {max_div_h:.1e}, unconstrained {max_div_o:.1e}")
            print(f"  [4B] T=100, seed 77: max|dE| unconstrained {d_o:.5f}, Hamiltonian {d_h:.5f} ({d_o/d_h:.1f}x); "
                  f"drift of its own H_theta {d_own:.1e}")
            print(f"  [4C] corr(H_theta, true H) on a grid not used in training: {corr:.6f}")
            assert max_div_h < 1e-4 < max_div_o
            assert d_own < 0.05 * d_h, "the Hamiltonian fit keeps ITS energy far better than the true one"
            assert corr > 0.999
    others = ratios[1:]
    print(f"  [4D] ratio over data seeds 0-9: min {min(others):.1f}x, median {np.median(others):.1f}x, max {max(others):.1f}x")
    assert min(others) > 1.5 and np.median(others) > 5.0

    # why the old "linear probe R^2 = 1" said nothing: a fixed linear mixing of ANY data inverts exactly
    M = np.array([[0.85, 0.52], [-0.45, 0.90]])
    noise = np.random.default_rng(1).normal(size=(2000, 2))
    h = noise @ M.T
    W = np.linalg.lstsq(h, noise, rcond=None)[0]
    r2 = 1.0 - float(np.sum((noise - h @ W) ** 2) / np.sum((noise - noise.mean(axis=0)) ** 2))
    print(f"  [4E] R^2 of a linear probe on mixed PURE NOISE: {r2:.12f}")
    assert r2 > 1 - 1e-12
    print("  [PASS] Module 4: pendulum fits recorded\n")


PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const grad = { addColorStop() {} };
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : () => grad, set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, textContent: '', value: '', checked: true, width: 840, height: 490,
  classList: { toggle() {}, add() {}, remove() {}, contains: () => false }, getContext: () => ctx, addEventListener() {},
  getAttribute: () => null });
const box = { addEventListener() {}, requestAnimationFrame: () => 0,
  document: { getElementById: el, documentElement: el('_root'), body: el('_body') } };
box.window = box;
const end = src.lastIndexOf('})();');
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={rhsHNN,rhsStdODE,advanceWorldStep,get m(){return wmModel}};' + src.slice(end), box);
const x = box.x, out = {};
out.model = { centers: x.m.centers, data: x.m.data, corr: x.m.corr };
out.points = [[1.45, 0.45], [-0.7, 1.1], [0.2, -1.3], [1.9, 0.1]];
out.h = out.points.map(p => x.rhsHNN(...p)); out.o = out.points.map(p => x.rhsStdODE(...p));
for (let i = 0; i < 2000; i++) x.advanceWorldStep(0.05);
box.drawTab1();
out.drift = [el('kpiEhnn').textContent, el('kpiEode').textContent, el('kpiOwn').textContent, el('t1StatusPill').textContent];
box.loadWorldPreset('whirl'); out.whirl = el('t1StatusPill').textContent;
out.quality = {};
for (const m of ['vp', 'cfm', 'reflow']) for (const n of [1, 4, 40]) {
  box.setFlowMethod(m); box.setNFE(n); out.quality[m + '@' + n] = el('kpiMode').textContent;
}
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
    page = Path(__file__).resolve().parent.parent / "labs" / "flow_matching_world_model_viz.html"
    res = subprocess.run([node, "-e", PAGE_DRIVER, str(page)], capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stderr[-2000:]
    p = json.loads(res.stdout)
    centers = np.array(p["model"]["centers"])
    data = np.array(p["model"]["data"])
    w_h, w_o = fit_pendulum(centers, data[:, :2], data[:, 2:])
    f_h, f_o = fields(centers, w_h, w_o)
    worst = 0.0
    for pt, h, o in zip(p["points"], p["h"], p["o"]):
        worst = max(worst, float(np.max(np.abs(f_h(np.array(pt)) - h))), float(np.max(np.abs(f_o(np.array(pt)) - o))))
    print(f"  page's two fitted fields vs this solver on the page's data: worst difference {worst:.1e}")
    assert worst < 1e-5
    d_h, d_o, own = float(p["drift"][0]), float(p["drift"][1]), float(p["drift"][2])
    print(f"  page rollout to t = 103: |dE| Hamiltonian {d_h}, unconstrained {d_o}; own H_theta {own:.1e}; "
          f"corr {p['model']['corr']:.5f}")
    assert own < 0.05 * d_h and d_o > d_h and p["model"]["corr"] > 0.999
    assert "LEAVES THE TRAINING REGION" in p["whirl"]
    q = {k: float(v.split()[0]) for k, v in p["quality"].items()}
    true = float(p["quality"]["cfm@4"].split(":")[1].strip(" )"))
    print(f"  page sample quality (true sample {true}): {q}")
    assert q["cfm@4"] < q["reflow@4"] and q["cfm@4"] < q["vp@4"]
    assert q["reflow@40"] > 1.5 * true and q["cfm@1"] > 2.0


def main():
    mus, weights, sigma1, x0_ring, v_reflow = run_module1_cfm_rectified_flow()
    run_module2_neural_ode_adjoint()
    run_module3_diffusion_vs_flow_matching(mus, weights, sigma1, x0_ring, v_reflow)
    run_module4_pendulum_models()
    test_page()
    print("=" * 76)
    print("ALL LAB #99 CHECKS PASSED (numerical examples, not proofs)")
    print("=" * 76)


if __name__ == "__main__":
    main()

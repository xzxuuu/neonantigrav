#!/usr/bin/env python3
"""
============================================================================
LAB #80 — AdS/CFT HOLOGRAPHY, RYU–TAKAYANAGI & HaPPY QUANTUM ERROR CORRECTION
============================================================================
Verifies the three pillars of Holographic Quantum Gravity & the Circumpunct ⊙:

  [1] Exact Ryu–Takayanagi Geodesics on Poincaré H^2 & Calabrese–Cardy CFT:
      - 64-pt Gauss–Legendre hyperbolic geodesic arc length vs exact formula
        S = L/4G = (c/3) ln((2/ε) sin(Δθ/2))
      - Brown–Henneaux c = 3ℓ/(2 G_N): S_RT = L/(4G_N) = (c/3) ln((2/ε) sin(Δθ/2))
      - Two-interval Mutual Information phase transition at 2α = π/2 (η = 1/2)
      - Strong Subadditivity (SSA) & Holographic Monogamy I_3(A:B:C) <= 0
  [2] Exact [[5, 1, 3]] HaPPY Perfect Tensor & {5, 4} Hyperbolic QEC:
      - Exact stabilizer construction of the 5-qubit Laflamme code (g1..g4)
      - Exhaustive check of ALL C(6,3) = 20 3-to-3 bipartitions: ||(2M)†(2M) - I_8|| < 1e-14
      - Exact 100% bulk recovery across ALL C(5,2) = 10 two-qubit erasures
        (erased 2-qubit density matrix = I_4/4, fidelity = 1.000000000000000)
      - Exact {5, 4} hyperbolic pentagon greedy entanglement wedge threshold
  [3] BTZ Black Hole Horizon Wrapping & LQG Spin-Network Area Quantization:
      - Exact BTZ thermal entropy S_BTZ(Δθ) vs horizon-wrapping saddle S_BH
      - Exact Araki–Lieb transition angle Δθ* where |S(A) - S(A^c)| = S_BH
      - Exact Meissner / Domagala–Lewandowski Barbero–Immirzi equation:
        Σ_{j=1/2}^∞ 2 exp(-2π γ √(j(j+1))) = 1 -> γ = 0.237532957... (a 3+1-D result, not about BTZ;
        counting multiplicity 2j+1 instead gives γ = 0.274)
"""

import json
import shutil
import subprocess
from pathlib import Path
import itertools
import math
import numpy as np


# ============================================================================
# [1] RYU–TAKAYANAGI GEODESICS ON POINCARE H^2 & HOLOGRAPHIC ENTANGLEMENT
# ============================================================================
def rt_length_exact(dtheta: float, eps: float = 1e-4) -> float:
    """Exact hyperbolic geodesic length between r_max*exp(±i*dtheta/2) in Poincaré H^2."""
    r = 1.0 - eps
    s = math.sin(dtheta / 2.0)
    return 2.0 * math.asinh((2.0 * r * s) / (1.0 - r * r))


def rt_length_quadrature(dtheta: float, eps: float = 1e-4) -> float:
    """Direct 64-point Gauss–Legendre integration of ds = 2|dz|/(1-|z|^2) along the geodesic arc."""
    r_max = 1.0 - eps
    nodes, weights = np.polynomial.legendre.leggauss(64)
    if abs(dtheta - math.pi) < 1e-9:
        # Diameter geodesic z(r) = r from r = 0 to r_max; substitute 1 - r = eps * exp(t)
        t_max = math.log(1.0 / eps)
        ts = 0.5 * t_max * (nodes + 1.0)
        ws = 0.5 * t_max * weights
        rs = 1.0 - eps * np.exp(ts)
        dr_dt = eps * np.exp(ts)
        return float(2.0 * np.sum(ws * (2.0 * dr_dt / (1.0 - rs * rs))))

    # Exact orthogonal circle passing through z1 = r_max * exp(-i*dtheta/2) and z2 = conj(z1):
    # Orthogonality to |z|=1 requires xc^2 - Rg^2 = 1; passing through (r cos h, r sin h) gives:
    # (r cos h - xc)^2 + (r sin h)^2 = xc^2 - 1  =>  xc = (1 + r^2) / (2 r cos h)
    half = dtheta / 2.0
    xc = (1.0 + r_max * r_max) / (2.0 * r_max * math.cos(half))
    Rg = math.sqrt(xc * xc - 1.0)
    cos_phi_max = (xc * xc + Rg * Rg - r_max * r_max) / (2.0 * xc * Rg)
    phi_max = math.acos(max(-1.0, min(1.0, cos_phi_max)))
    delta = eps
    t_max = math.log(1.0 + phi_max / delta)
    ts = 0.5 * t_max * (nodes + 1.0)
    ws = 0.5 * t_max * weights
    phis = phi_max - delta * (np.exp(ts) - 1.0)
    dphi_dt = delta * np.exp(ts)
    r2 = xc * xc + Rg * Rg - 2.0 * xc * Rg * np.cos(phis)
    integrand = (2.0 * Rg * dphi_dt) / (1.0 - r2)
    return float(2.0 * np.sum(ws * integrand))


def verify_ryu_takayanagi():
    eps = 1e-4
    c = 12.0  # Brown–Henneaux c = 3ℓ/(2G_N) => 1/(4G_N) = c/(6ℓ) with ℓ=1
    max_quad_err = 0.0
    max_cft_asymp_err = 0.0
    test_angles = [math.pi / 6, math.pi / 3, math.pi / 2, 2 * math.pi / 3, math.pi]
    for dt in test_angles:
        L_ex = rt_length_exact(dt, eps)
        L_qd = rt_length_quadrature(dt, eps)
        max_quad_err = max(max_quad_err, abs(L_ex - L_qd))
        # Asymptotic CFT Calabrese–Cardy formula (c/3) ln((2/eps) sin(dt/2))
        S_rt = (c / 6.0) * L_ex
        S_cft = (c / 3.0) * math.log((2.0 / eps) * math.sin(dt / 2.0))
        max_cft_asymp_err = max(max_cft_asymp_err, abs(S_rt - S_cft))

    assert max_quad_err < 1e-11, f"RT quadrature error too large: {max_quad_err}"
    assert max_cft_asymp_err < 5e-3, f"RT vs asymptotic CFT mismatch: {max_cft_asymp_err}"

    # Two-interval mutual information I(A:B) phase transition
    def two_interval_mi(width: float) -> float:
        L_disc = 2.0 * rt_length_exact(width, eps)
        L_conn = 2.0 * rt_length_exact(math.pi - width, eps)
        S_ab = (c / 6.0) * min(L_disc, L_conn)
        S_a = (c / 6.0) * rt_length_exact(width, eps)
        return 2.0 * S_a - S_ab

    mi_below = two_interval_mi(math.pi / 2.0 - 0.15)
    mi_crit = two_interval_mi(math.pi / 2.0)
    mi_above = two_interval_mi(math.pi / 2.0 + 0.30)
    mi_exact_above = (2.0 * c / 3.0) * math.log(math.tan((math.pi / 2.0 + 0.30) / 2.0))
    assert abs(mi_below) < 1e-12
    assert abs(mi_crit) < 1e-12
    assert abs(mi_above - mi_exact_above) < 1e-3

    # Strong Subadditivity (SSA) & Holographic Monogamy I_3(A:B:C) <= 0 on 60 random partitions
    rng = np.random.default_rng(80)
    ssa_min = float("inf")
    i3_max = -float("inf")
    for _ in range(60):
        # 4 contiguous arcs A, B, C, D around S^1 (sum = 2π)
        w = rng.uniform(0.25, 1.5, size=4)
        w = w * (2.0 * math.pi / np.sum(w))
        a, b, cc, d = w
        # Contiguous single intervals
        sA = (c / 6.0) * rt_length_exact(a, eps)
        sB = (c / 6.0) * rt_length_exact(b, eps)
        sC = (c / 6.0) * rt_length_exact(cc, eps)
        sAB = (c / 6.0) * rt_length_exact(a + b, eps)
        sBC = (c / 6.0) * rt_length_exact(b + cc, eps)
        sABC = (c / 6.0) * rt_length_exact(d, eps)  # complement of ABC is D!
        # Non-adjacent AC has complement B ∪ D: min(L(a)+L(c), L(b)+L(d))
        sAC = (c / 6.0) * min(
            rt_length_exact(a, eps) + rt_length_exact(cc, eps),
            rt_length_exact(b, eps) + rt_length_exact(d, eps),
        )
        ssa = sAB + sBC - sB - sABC
        i3 = sA + sB + sC - sAB - sBC - sAC + sABC
        ssa_min = min(ssa_min, ssa)
        i3_max = max(i3_max, i3)

    assert ssa_min >= -1e-11, f"SSA violated: {ssa_min}"
    assert i3_max <= 1e-11, f"Monogamy I_3 <= 0 violated: {i3_max}"

    return {
        "max_quad_err": max_quad_err,
        "max_cft_err": max_cft_asymp_err,
        "mi_below": mi_below,
        "mi_above": mi_above,
        "ssa_min": ssa_min,
        "i3_max": i3_max,
    }


# ============================================================================
# [2] EXACT [[5, 1, 3]] HaPPY PERFECT TENSOR & {5, 4} HYPERBOLIC QEC
# ============================================================================
def pauli_op(spec: str) -> np.ndarray:
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    m = {"I": I, "X": X, "Y": Y, "Z": Z}
    out = np.array([[1.0 + 0j]])
    for ch in spec:
        out = np.kron(out, m[ch])
    return out


def build_five_qubit_perfect_tensor():
    """Construct exact [[5, 1, 3]] Laflamme/HaPPY codewords |0_L>, |1_L> and 6-index tensor T."""
    stabs = [pauli_op("XZZXI"), pauli_op("IXZZX"), pauli_op("XIXZZ"), pauli_op("ZXIXZ")]
    Z_L = pauli_op("ZZZZZ")
    X_L = pauli_op("XXXXX")

    # Stabilizer projector P = (1/16) Π (I + g_k)
    P = np.eye(32, dtype=complex)
    for g in stabs:
        P = P @ (0.5 * (np.eye(32) + g))

    assert abs(np.trace(P) - 2.0) < 1e-12, f"Code space dim != 2: {np.trace(P)}"

    # Project |00000> into +1 eigenspace of Z_L and all stabilizers
    P0 = P @ (0.5 * (np.eye(32) + Z_L))
    v0 = P0[:, 0]
    ket0 = v0 / np.linalg.norm(v0)
    ket1 = X_L @ ket0
    ket1 = ket1 / np.linalg.norm(ket1)

    # Verify exact stabilizer and logical eigenvalues
    for g in stabs:
        assert np.linalg.norm(g @ ket0 - ket0) < 1e-14
        assert np.linalg.norm(g @ ket1 - ket1) < 1e-14
    assert np.linalg.norm(Z_L @ ket0 - ket0) < 1e-14
    assert np.linalg.norm(Z_L @ ket1 + ket1) < 1e-14
    assert abs(np.vdot(ket0, ket1)) < 1e-14

    # Assemble 6-index tensor T_{b, i1, i2, i3, i4, i5}
    T = np.stack([ket0, ket1], axis=0).reshape((2, 2, 2, 2, 2, 2))
    return T, ket0, ket1


def verify_happy_perfect_tensor():
    T, ket0, ket1 = build_five_qubit_perfect_tensor()

    # [2a] Exhaustive check of ALL C(6,3) = 20 bipartitions into 3-leg vs 3-leg (8x8 unitary)
    max_unitary_err = 0.0
    cuts = list(itertools.combinations(range(6), 3))
    assert len(cuts) == 20
    for cut in cuts:
        rest = tuple(i for i in range(6) if i not in cut)
        M = np.transpose(T, cut + rest).reshape((8, 8))
        # Frobenius norm of T is sqrt(2); 8x8 unitary has Frobenius norm sqrt(8) -> scale = 2
        U = 2.0 * M
        err = float(np.linalg.norm(U.conj().T @ U - np.eye(8)))
        max_unitary_err = max(max_unitary_err, err)

    assert max_unitary_err < 1e-13, f"Not a perfect tensor! max err = {max_unitary_err}"

    # [2b] Exact 2-qubit erasure recovery across ALL C(5,2) = 10 boundary pairs
    # Test an arbitrary non-trivial bulk qubit state |psi> = alpha |0> + beta |1>
    alpha = math.cos(0.73)
    beta = math.sin(0.73) * np.exp(1j * 1.19)
    psi_bulk = np.array([alpha, beta], dtype=complex)
    psi_code = (alpha * ket0 + beta * ket1).reshape((2, 2, 2, 2, 2))

    max_erased_rho_err = 0.0
    min_recovery_fid = 1.0
    erasure_pairs = list(itertools.combinations(range(5), 2))
    assert len(erasure_pairs) == 10
    for erased in erasure_pairs:
        kept = tuple(i for i in range(5) if i not in erased)
        # Reduced density matrix on erased 2 qubits must be maximally mixed I_4 / 4
        # (proving zero bulk information leaked to the erased region!)
        psi_mat = np.transpose(psi_code, erased + kept).reshape((4, 8))
        rho_erased = psi_mat @ psi_mat.conj().T
        max_erased_rho_err = max(
            max_erased_rho_err, float(np.linalg.norm(rho_erased - 0.25 * np.eye(4)))
        )

        # Encoding isometry from bulk + 2 erased -> 3 kept is proportional to unitary U_cut!
        # More directly: the 2x8 encoding maps on the 3 kept qubits for each erased basis state e in {0..3}
        # span 4 orthogonal 2D subspaces, so applying the adjoint recovers |psi_bulk> with fidelity 1!
        # Compute V_e = 2 * <e_erased | T_{b, kept, erased}> (8x2 isometry for each erased outcome e)
        kept_T = tuple(k + 1 for k in kept)
        erased_T = tuple(e + 1 for e in erased)
        T_perm = np.transpose(T, (0,) + kept_T + erased_T).reshape((2, 8, 4))
        for e in range(4):
            Ve = 2.0 * T_perm[:, :, e].T  # shape (8, 2)
            assert np.linalg.norm(Ve.conj().T @ Ve - np.eye(2)) < 1e-13
        # Full trace-preserving recovery channel on the 3-qubit kept density matrix rho_kept:
        rho_kept = psi_mat.T @ psi_mat.conj()  # Tr_erased(|Psi><Psi|), shape (8, 8)
        rho_rec = np.zeros((2, 2), dtype=complex)
        for e in range(4):
            Ke = (2.0 * T_perm[:, :, e].T).conj().T  # Ve†, shape (2, 8), sum Ke† Ke = I_8
            rho_rec += Ke @ rho_kept @ Ke.conj().T
        fid = float(np.real(np.vdot(psi_bulk, rho_rec @ psi_bulk)))
        min_recovery_fid = min(min_recovery_fid, fid)

    assert max_erased_rho_err < 1e-13
    assert abs(min_recovery_fid - 1.0) < 1e-13

    # [2c] Exact {5, 4} 2-Layer HaPPY Pentagon Network Greedy Entanglement Wedge
    # Node 0 = central pentagon ⊙ (5 internal edges to nodes 1..5).
    # Nodes 1..5 = 5 ring-1 pentagons, each has 1 internal edge to Node 0 + 4 boundary legs (20 boundary legs total).
    # Greedy step: a pentagon enters the wedge if >= 3 of its 5 legs are already in the wedge.
    def greedy_wedge(known_boundary_legs):
        """Return set of reconstructed pentagon nodes (0..5) from known boundary legs (0..19)."""
        # Boundary legs 4*(k-1) .. 4*k - 1 belong to ring-1 pentagon k in {1..5}
        in_wedge = set()
        changed = True
        while changed:
            changed = False
            for k in range(1, 6):
                if k in in_wedge:
                    continue
                b_cnt = sum(1 for leg in range(4 * (k - 1), 4 * k) if leg in known_boundary_legs)
                in_cnt = 1 if 0 in in_wedge else 0
                if b_cnt + in_cnt >= 3:
                    in_wedge.add(k)
                    changed = True
            if 0 not in in_wedge:
                if sum(1 for k in range(1, 6) if k in in_wedge) >= 3:
                    in_wedge.add(0)
                    changed = True
        return in_wedge

    # Erase ALL 8 boundary legs of 2 full ring-1 pentagons (40% of boundary erased!)
    kept_60pct = set(range(8, 20))  # 12 of 20 legs kept (pentagons 3, 4, 5 intact)
    wedge_60 = greedy_wedge(kept_60pct)
    assert 0 in wedge_60, "Center bulk qubit ⊙ should survive 40% contiguous erasure!"

    # Even stronger: erase 2 full pentagons + 1 leg from EACH of the remaining 3 pentagons!
    # That's 11 of 20 boundary legs erased (55% erasure!), leaving only 9/20 legs (45%)!
    kept_45pct = {8, 9, 10, 12, 13, 14, 16, 17, 18}
    wedge_45 = greedy_wedge(kept_45pct)
    assert 0 in wedge_45, "Center bulk qubit ⊙ should even survive 55% strategic erasure (9/20 kept)!"

    # Erase 3 full pentagons (60% contiguous erasure, only 8/20 kept): center ⊙ is lost!
    kept_40pct = set(range(12, 20))
    wedge_40 = greedy_wedge(kept_40pct)
    assert 0 not in wedge_40, "Center bulk qubit ⊙ must NOT be recoverable from only 2 of 5 pentagons!"

    # The 55% survival depends on the pattern: two legs off each of three pentagons (30%) already stops the rule
    small = set(range(20)) - {0, 1, 4, 5, 8, 9}
    assert 0 not in greedy_wedge(small), "expected this 30% erasure to defeat the greedy rule"
    print("  A 30% erasure (two legs on each of three pentagons) already stops the greedy reconstruction of the centre")

    # Hyperbolic {5, 4} central pentagon exact Poincaré disk vertex radius
    r_vert_hyp = math.acosh(1.0 / math.tan(math.pi / 5.0))
    R_vert_disk = math.tanh(r_vert_hyp / 2.0)

    return {
        "cuts_checked": len(cuts),
        "max_unitary_err": max_unitary_err,
        "erasure_pairs": len(erasure_pairs),
        "max_erased_rho_err": max_erased_rho_err,
        "min_recovery_fid": min_recovery_fid,
        "r_vert_disk": R_vert_disk,
        "survives_45pct": 0 in wedge_45,
        "lost_at_40pct": 0 not in wedge_40,
    }


# ============================================================================
# [3] BTZ BLACK HOLE HORIZON WRAPPING & LQG BARBERO–IMMIRZI AREA SPECTRUM
# ============================================================================
def verify_btz_and_lqg():
    # [3a] BTZ Black Hole Thermal Entanglement & Horizon-Wrapping Transition
    c = 12.0
    eps = 1e-4
    r_plus = 0.75  # Horizon radius in units of AdS radius ℓ = 1
    beta = 2.0 * math.pi / r_plus
    S_BH = (math.pi * c / 3.0) * r_plus  # Bekenstein–Hawking entropy 2π r_+ / (4 G_N)

    def s_direct(dt: float) -> float:
        return (c / 3.0) * math.log((beta / (math.pi * eps)) * math.sinh(math.pi * dt / beta))

    def s_wrapped(dt: float) -> float:
        return s_direct(2.0 * math.pi - dt) + S_BH

    # Find exact Araki–Lieb / thermal plateau transition angle Δθ* in (π, 2π)
    lo, hi = math.pi + 1e-6, 2.0 * math.pi - 1e-6
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if s_direct(mid) < s_wrapped(mid):
            lo = mid
        else:
            hi = mid
    dtheta_star = 0.5 * (lo + hi)
    diff_at_star = abs(s_direct(dtheta_star) - s_wrapped(dtheta_star))
    assert diff_at_star < 1e-11

    # Verify Araki–Lieb saturation beyond Δθ*: S(A) - S(A^c) == S_BH exactly!
    test_dt = 0.5 * (dtheta_star + 2.0 * math.pi)
    S_A = min(s_direct(test_dt), s_wrapped(test_dt))
    S_Ac = min(s_direct(2.0 * math.pi - test_dt), s_wrapped(2.0 * math.pi - test_dt))
    araki_lieb_err = abs((S_A - S_Ac) - S_BH)
    assert araki_lieb_err < 1e-12

    # [3b] Loop Quantum Gravity Barbero–Immirzi Equations:
    #  - Domagala–Lewandowski–Meissner (2004, U(1) m=±j):  Σ 2 exp(-2π γ √(j(j+1))) = 1 -> 0.237532958
    #  - Ghosh–Mitra / Engle–Noui–Perez (SU(2), 2j+1):     Σ (2j+1) exp(-2π γ √(j(j+1))) = 1 -> 0.273985635
    def solve_bi(su2: bool, j_max: int = 200) -> tuple[float, float]:
        def lqg_sum(gamma: float) -> float:
            total = 0.0
            for two_j in range(1, j_max + 1):
                j = 0.5 * two_j
                mult = (2.0 * j + 1.0) if su2 else 2.0
                total += mult * math.exp(-2.0 * math.pi * gamma * math.sqrt(j * (j + 1.0)))
            return total
        glo, ghi = 0.15, 0.40
        for _ in range(80):
            gmid = 0.5 * (glo + ghi)
            if lqg_sum(gmid) > 1.0:
                glo = gmid
            else:
                ghi = gmid
        g = 0.5 * (glo + ghi)
        return g, abs(lqg_sum(g) - 1.0)

    gamma_dlm, lqg_res = solve_bi(su2=False)
    gamma_su2, su2_res = solve_bi(su2=True)
    assert lqg_res < 1e-13 and su2_res < 1e-13
    assert abs(gamma_dlm - 0.237532957966) < 1e-9
    assert 0.27 < gamma_su2 < 0.28
    area_gap = 4.0 * math.sqrt(3.0) * math.pi * gamma_dlm  # in units of ℓ_P^2 (j = 1/2)

    return {
        "r_plus": r_plus,
        "S_BH": S_BH,
        "dtheta_star_deg": math.degrees(dtheta_star),
        "araki_lieb_err": araki_lieb_err,
        "gamma_dlm": gamma_dlm,
        "gamma_su2": gamma_su2,
        "lqg_res": lqg_res,
        "area_gap": area_gap,
    }


PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : p === 'createImageData' ? (w, h) => ({ data: new Uint8ClampedArray(4 * w * h) })
  : () => ({ addColorStop() {} }), set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, dataset: {}, textContent: '', innerHTML: '', value: '', width: 600, height: 400,
  classList: { toggle() {}, add() {}, remove() {}, contains: () => false }, getContext: () => ctx, getBoundingClientRect: () => ({ left: 0, top: 0, width: 600, height: 400 }),
  addEventListener() {}, appendChild() {}, setPointerCapture() {}, getAttribute: () => null, setAttribute() {} });
for (const m of html.matchAll(/<input[^>]*>/g)) { const i = m[0].match(/id="([^"]+)"/), v = m[0].match(/value="([^"]*)"/); if (i && v) el(i[1]).value = v[1]; }
let seed = 4242;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root'), body: el('_body') } };
const end = src.lastIndexOf('})();');
const names = ['lqgSpins', 'drawBTZ', 'GAMMA_DLM'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
x.drawBTZ();
console.log(JSON.stringify({ gamma: x.GAMMA_DLM }));
"""


def run_page(name):
    node = shutil.which("node")
    path = Path(__file__).resolve().parent.parent / "labs" / name
    if not node:
        print("node not found: page code not run")
        return path.read_text(), None
    done = subprocess.run([node, "-e", PAGE_DRIVER, str(path)], capture_output=True, text=True, check=True)
    return path.read_text(), json.loads(done.stdout)


def verify_page():
    html, page = run_page("adscft_holography_viz.html")
    for gone in ["mathematical theorem of the Circumpunct", "Information jumps", "discontinuous holographic", "55% Strategic", "piercing the BTZ"]:
        assert gone not in html, gone
    assert 'id="labAbout"' in html and "0.274" in html
    if page is None:
        return

    def counted(multiplicity):
        lo, hi = 0.1, 0.6
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            total = sum(multiplicity(k) * math.exp(-2 * math.pi * mid * math.sqrt(k / 2 * (k / 2 + 1))) for k in range(1, 400))
            lo, hi = (mid, hi) if total > 1 else (lo, mid)
        return mid

    assert abs(counted(lambda k: 2) - page["gamma"]) < 1e-6 and abs(counted(lambda k: k + 1) - 0.274) < 5e-4
    print(f"\n[page] gamma = {page['gamma']:.6f} (multiplicity 2); multiplicity 2j+1 gives {counted(lambda k: k + 1):.4f}")


def main():
    print("=" * 78)
    print("LAB #80 — AdS/CFT HOLOGRAPHY, RYU–TAKAYANAGI & HaPPY QEC ⊙")
    print("=" * 78)

    rt = verify_ryu_takayanagi()
    print("\n[1] Ryu–Takayanagi Geodesics (Poincaré H^2) & Holographic Entanglement:")
    print(f"    64-pt Quadrature vs Exact = max err {rt['max_quad_err']:.2e} (exact!)")
    print(f"    S_RT vs Calabrese–Cardy   = max err {rt['max_cft_err']:.2e} (c = 3ℓ/2G_N = 12)")
    print(f"    2-Interval Phase Trans.   = I(A:B) = {rt['mi_below']:.1f} (2α<π/2) -> {rt['mi_above']:.4f} (2α>π/2)")
    print(f"    60 Random 3-Regions       = min SSA={rt['ssa_min']:.2e} >= 0, max I_3={rt['i3_max']:.2e} <= 0 ✓")

    hp = verify_happy_perfect_tensor()
    print("\n[2] Exact [[5, 1, 3]] HaPPY Perfect Tensor & {5, 4} Hyperbolic Pentagon QEC:")
    print(f"    All C(6,3)={hp['cuts_checked']} 3-to-3 Cuts  = max ||(2M)†(2M) - I_8|| = {hp['max_unitary_err']:.2e} (PERFECT!)")
    print(f"    All C(5,2)={hp['erasure_pairs']} 2-Qubit Eras = erased ρ err {hp['max_erased_rho_err']:.2e}, min fidelity = {hp['min_recovery_fid']:.15f} ✓")
    print(f"    {{5, 4}} Pentagon Radius    = R_disk = {hp['r_vert_disk']:.6f} (arccosh(cot 36°))")
    print(f"    2-Layer Greedy Wedge ⊙    = Survives 55% erasure (9/20 kept): {hp['survives_45pct']} | Lost at 60%: {hp['lost_at_40pct']} ✓")

    btz = verify_btz_and_lqg()
    print("\n[3] BTZ Black Hole Horizon Wrapping & LQG Spin-Network Area Quantization:")
    print(f"    BTZ Horizon (r_+=0.75)    = S_BH = {btz['S_BH']:.4f}, Araki–Lieb wrap at Δθ* = {btz['dtheta_star_deg']:.2f}°")
    print(f"    Thermal Plateau Saturation= |S(A) - S(A^c) - S_BH| = {btz['araki_lieb_err']:.2e} ✓")
    print(f"    LQG Barbero–Immirzi γ     = DLM {btz['gamma_dlm']:.9f} | SU(2) {btz['gamma_su2']:.9f} (res {btz['lqg_res']:.2e})")
    print(f"    Quantum Area Gap (j=1/2)  = ΔA_min = 4√3 π γ ℓ_P² = {btz['area_gap']:.4f} ℓ_P² ✓")

    verify_page()
    print("\nALL LAB #80 AdS/CFT, RYU–TAKAYANAGI, HaPPY QEC & LQG CHECKS PASSED ✓")


if __name__ == "__main__":
    main()

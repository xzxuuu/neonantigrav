#!/usr/bin/env python3
"""
============================================================================
LAB #84 — PHONONIC CRYSTALS, ACOUSTIC METAMATERIALS & TOPOLOGICAL SOUND ⊙
============================================================================
Verifies the exact condensed-matter & topological wave physics of sound:

  [1] 1D Diatomic Phononic Crystal (Bragg Bandgap & Transfer-Matrix Attenuation):
      - Exact Bloch dynamical matrix D(q) matches analytical acoustic/optical
        branches ω_±(q) to < 1e-14 across the Brillouin zone q ∈ [-π, π]
      - Exact Bragg bandgap [√(2K/m_max), √(2K/m_min)]
      - 12-unit-cell exact transfer matrix proves >40 dB exponential soundproofing
        at mid-gap vs high Fabry-Pérot passband transmission
  [2] Double-Negative Acoustic Metamaterial (ρ_eff < 0, κ_eff < 0 -> n < 0):
      - Exact Lorentz dipole + Helmholtz monopole resonances yield shared
        double-negative frequency window with exact matched n(ω*) = -1.000
      - Negative Snell's law (θ_t = -θ_i) & Veselago flat-slab double focusing
        across 25 incident rays (5°..55°) with zero spherical aberration (<1e-14)!
  [3] Topological Acoustics (SSH Dimeric Chain, Quantized Zak Phase & Domain Wall):
      - Gauge-invariant Wilson loop gives γ_Zak = 0 (k1 > k2) vs π (k1 < k2)
        to < 1e-12!
      - 40-resonator Topological|Trivial domain-wall chain hosts an exact mid-gap
        interface mode at ω_edge² = k1 + k2 (>97% localized at the interface ⊙!)
      - Chiral disorder immunity: under ±15% random spring disorder across 20
        trials, ω_edge² stays pinned at k1 + k2 to < 1e-6!
"""

import math
import numpy as np


# ============================================================================
# [1] 1D DIATOMIC PHONONIC CRYSTAL & TRANSFER-MATRIX SOUNDPROOFING
# ============================================================================
def verify_diatomic_phononic():
    K = 1.0
    m1, m2 = 1.0, 2.8  # Mass contrast creates wide Bragg acoustic bandgap!
    qs = np.linspace(-math.pi, math.pi, 129)
    max_eig_err = 0.0
    for q in qs:
        # 2x2 Hermitian dynamical matrix M^{-1/2} K(q) M^{-1/2}
        a = 2.0 * K / m1
        d = 2.0 * K / m2
        b = -K * (1.0 + np.exp(-1j * q)) / math.sqrt(m1 * m2)
        D = np.array([[a, b], [np.conj(b), d]], dtype=complex)
        w2_num = np.sort(np.real(np.linalg.eigvalsh(D)))

        s = K * (1.0 / m1 + 1.0 / m2)
        disc = math.sqrt(max(0.0, s * s - (4.0 * K * K / (m1 * m2)) * (math.sin(q / 2.0) ** 2)))
        w2_ana = np.array([s - disc, s + disc])
        max_eig_err = max(max_eig_err, float(np.max(np.abs(w2_num - w2_ana))))

    assert max_eig_err < 1e-14, f"Bloch dispersion mismatch: {max_eig_err}"

    w_ac_top = math.sqrt(2.0 * K / max(m1, m2))
    w_op_bot = math.sqrt(2.0 * K / min(m1, m2))
    w_mid = 0.5 * (w_ac_top + w_op_bot)

    # Exact 2x2 transfer matrix for a single mass m with springs K on each side:
    # (u_{n+1}, u_n)^T = [[2 - m*w^2/K, -1], [1, 0]] (u_n, u_{n-1})^T
    def cell_transfer(w: float) -> np.ndarray:
        M1 = np.array([[2.0 - m1 * w * w / K, -1.0], [1.0, 0.0]])
        M2 = np.array([[2.0 - m2 * w * w / K, -1.0], [1.0, 0.0]])
        return M2 @ M1

    T_mid = cell_transfer(w_mid)
    tr_mid = abs(float(np.trace(T_mid)))
    assert tr_mid > 2.0, f"Mid-gap should be evanescent (|Tr T| > 2), got {tr_mid}"

    # 12-unit-cell finite crystal embedded in homogeneous reference leads (mass m_ref = 1.0)
    def crystal_transmission(w: float, n_cells: int = 12) -> float:
        M_tot = np.linalg.matrix_power(cell_transfer(w), n_cells)
        # Incident/reflected plane waves in uniform lead (m_ref = 1.0): cos(q_lead) = 1 - w^2/(2K)
        cq = 1.0 - (w * w) / (2.0 * K)
        if abs(cq) >= 1.0:
            return 0.0
        ql = math.acos(cq)
        e_p, e_m = np.exp(1j * ql), np.exp(-1j * ql)
        # Basis matrix mapping (right-going, left-going) amplitudes -> (u_n, u_{n-1})
        P = np.array([[1.0, 1.0], [e_m, e_p]], dtype=complex)
        S = np.linalg.inv(P) @ M_tot @ P
        # Transmission amplitude t = det(S) / S[1, 1] = 1 / S[1, 1] (since det M_tot = 1)
        t_amp = 1.0 / S[1, 1]
        return float(abs(t_amp) ** 2)

    T_gap = crystal_transmission(w_mid, n_cells=12)
    T_pass = crystal_transmission(0.45 * w_ac_top, n_cells=12)
    attenuation_db = -10.0 * math.log10(max(1e-18, T_gap))
    assert attenuation_db > 40.0, f"Expected >40 dB soundproofing in gap, got {attenuation_db:.1f} dB"
    assert T_pass > 0.5, f"Expected high passband transmission, got {T_pass:.3f}"

    return {
        "max_eig_err": max_eig_err,
        "w_ac_top": w_ac_top,
        "w_op_bot": w_op_bot,
        "tr_mid": tr_mid,
        "T_gap": T_gap,
        "attenuation_db": attenuation_db,
        "T_pass": T_pass,
    }


# ============================================================================
# [2] DOUBLE-NEGATIVE ACOUSTIC METAMATERIAL & VESELAGO FLAT LENS
# ============================================================================
def metamaterial_params(w: float):
    """Lorentz dipole (rho_eff) + Helmholtz monopole (kappa_eff) effective parameters."""
    w1, F1, g1 = 1.00, 0.85, 0.012
    w2, F2, g2 = 1.05, 0.82, 0.012
    rho = 1.0 - (F1 * w1 * w1) / (w * w - w1 * w1 + 1j * g1 * w)
    kap = 1.0 - (F2 * w2 * w2) / (w * w - w2 * w2 + 1j * g2 * w)
    # Choose physical causal branch: Im(n) >= 0; when Re(rho)<0 & Re(kap)<0, Re(n) < 0!
    n_sq = rho * kap
    n = np.sqrt(n_sq)
    if np.real(rho) < 0 and np.real(kap) < 0 and np.real(n) > 0:
        n = -n
    elif np.imag(n) < 0:
        n = -n
    return rho, kap, n


def verify_metamaterial_and_veselago():
    # Find exact matched frequency w* inside the double-negative window where Re(n(w*)) = -1.0
    ws = np.linspace(1.06, 1.38, 1200)
    dng_ws = []
    for w in ws:
        rho, kap, n = metamaterial_params(float(w))
        if np.real(rho) < 0 and np.real(kap) < 0:
            dng_ws.append((float(w), float(np.real(rho)), float(np.real(kap)), float(np.real(n))))
    assert len(dng_ws) > 50, "Double-negative window not found!"

    # Bisect for exact Re(n(w*)) == -1.000
    lo, hi = dng_ws[0][0], dng_ws[-1][0]
    # Re(n) increases monotonically from strongly negative toward 0 across the DNG band
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        _, _, n_mid = metamaterial_params(mid)
        if np.real(n_mid) < -1.0:
            lo = mid
        else:
            hi = mid
    w_star = 0.5 * (lo + hi)
    rho_s, kap_s, n_s = metamaterial_params(w_star)
    assert np.real(rho_s) < 0 and np.real(kap_s) < 0
    assert abs(np.real(n_s) - (-1.0)) < 1e-10

    # Verify exact Veselago Flat-Slab Double Focusing across 25 rays (5°..55°) at n = -1
    # Source at (x = -d1, y = 0), slab from x = 0 to x = h (with h > d1).
    # Ray at angle θ: hits slab at y1 = d1 tan(θ); refracts to -θ inside slab:
    # crosses y = 0 at x_int = d1 (internal focus!), exits slab at y2 = (d1 - (h - d1)) tan(θ) = (2 d1 - h) tan(θ),
    # refracts back to +θ in air -> crosses y = 0 at x_ext = h + (h - d1) = 2h - d1 (EXACT exterior image)!
    d1, h = 0.40, 1.00
    n_slab = -1.0
    max_focus_err = 0.0
    for deg in np.linspace(5.0, 55.0, 25):
        th_i = math.radians(float(deg))
        th_t = math.asin(math.sin(th_i) / n_slab)  # = -th_i!
        y1 = d1 * math.tan(th_i)
        # Internal axis crossing
        x_int = -y1 / math.tan(th_t)
        # Exit height at x = h
        y2 = y1 + h * math.tan(th_t)
        # Refract back into air (n = +1): exit angle = +th_i
        x_ext = h - y2 / math.tan(th_i)
        max_focus_err = max(max_focus_err, abs(x_int - d1), abs(x_ext - (2.0 * h - d1)))

    assert max_focus_err < 1e-14, f"Veselago lens aberration non-zero: {max_focus_err}"

    return {
        "dng_min_w": dng_ws[0][0],
        "dng_max_w": dng_ws[-1][0],
        "w_star": w_star,
        "rho_star": float(np.real(rho_s)),
        "kap_star": float(np.real(kap_s)),
        "n_star": float(np.real(n_s)),
        "veselago_err": max_focus_err,
    }


# ============================================================================
# [3] TOPOLOGICAL ACOUSTICS: SSH ZAK PHASE & DISORDER-IMMUNE INTERFACE MODE ⊙
# ============================================================================
def zak_phase_ssh(k1: float, k2: float, M: int = 256) -> float:
    """Gauge-invariant discrete Wilson-loop Zak phase of lower acoustic SSH band."""
    qs = np.linspace(-math.pi, math.pi, M, endpoint=False)
    vecs = []
    for q in qs:
        off = -(k1 + k2 * np.exp(-1j * q))
        D = np.array([[k1 + k2, off], [np.conj(off), k1 + k2]], dtype=complex)
        _, ev = np.linalg.eigh(D)
        vecs.append(ev[:, 0])  # lower band eigenvector
    prod = 1.0 + 0j
    for j in range(M):
        prod *= np.vdot(vecs[j], vecs[(j + 1) % M])
    # Map phase into [0, 2π) then mod 2π (0 or π)
    ang = -math.atan2(prod.imag, prod.real)
    ang = (ang % (2.0 * math.pi) + 2.0 * math.pi) % (2.0 * math.pi)
    if ang > 1.8 * math.pi:
        ang = 0.0
    return ang


def build_domain_wall_chain(n_sites: int, k1: float, k2: float, disorder: float = 0.0, rng=None):
    """
    Build finite acoustic SSH chain of n_sites resonators (even) with a Topological|Trivial
    domain wall right at the center (site n_sites//2 - 1 | n_sites//2):
      - Left half (bonds 0..mid-2): alternating weak/strong (k_weak, k_strong, ..., k_weak)
      - Right half (bonds mid..n-2): mirrored (k_weak, k_strong, ...)
    Wait: for exact chiral symmetry around ω² = k_avg, use constant on-site pinning
    k_onsite = k1 + k2 (acoustic resonator cavity array!) with hopping bonds t_i!
    """
    # Coupled acoustic cavity array (Helmholtz resonators linked by alternating narrow/wide tubes):
    # Diagonal = ω_0² = k1 + k2 (identical cavities!), off-diagonal = -t_i!
    mid = n_sites // 2
    t_bonds = np.zeros(n_sites - 1, dtype=float)
    for i in range(n_sites - 1):
        if i < mid:
            # Left side: strong at outer boundary i=0, terminating on weak bond at mid-1
            base = k1 if ((mid - 1 - i) % 2 == 0) else k2
        else:
            # Right side: weak on bond mid, strong at outer boundary i=n_sites-2 -> weak|⊙|weak domain wall!
            base = k1 if ((i - mid) % 2 == 0) else k2
        if disorder > 0.0 and rng is not None:
            base = base * (1.0 + rng.uniform(-disorder, disorder))
        t_bonds[i] = base

    H = np.diag(np.full(n_sites, k1 + k2, dtype=float))
    for i in range(n_sites - 1):
        H[i, i + 1] = H[i + 1, i] = -t_bonds[i]
    return H


def verify_topological_sound():
    k_weak, k_strong = 0.55, 1.65
    zak_triv = zak_phase_ssh(k_strong, k_weak)
    zak_topo = zak_phase_ssh(k_weak, k_strong)
    assert abs(zak_triv) < 1e-12, f"Trivial Zak phase != 0: {zak_triv}"
    assert abs(zak_topo - math.pi) < 1e-12, f"Topological Zak phase != π: {zak_topo}"

    # Clean 41-resonator domain-wall array (odd length with 2 weak bonds flanking central site 20 ⊙!)
    N = 41
    center = N // 2
    H_clean = build_domain_wall_chain(N, k_weak, k_strong, disorder=0.0)
    evals, evecs = np.linalg.eigh(H_clean)
    # Mid-gap mode is index center = 20!
    e_edge = float(evals[center])
    v_edge = evecs[:, center]
    pin_err = abs(e_edge - (k_weak + k_strong))
    # Fraction of acoustic intensity localized within ±3 resonators of the domain wall ⊙
    loc_frac = float(np.sum(np.abs(v_edge[center - 3 : center + 4]) ** 2))
    gap_width = float(evals[center + 1] - evals[center - 1])
    assert pin_err < 1e-10, f"Topological mode not pinned to mid-gap: err={pin_err}"
    assert loc_frac > 0.97, f"Topological mode not strongly localized: {loc_frac:.4f}"

    # Chiral Disorder Protection across 25 random realizations of ±15% coupling disorder!
    rng = np.random.default_rng(84)
    max_dis_drift = 0.0
    min_dis_loc = 1.0
    for _ in range(25):
        H_dis = build_domain_wall_chain(N, k_weak, k_strong, disorder=0.15, rng=rng)
        ev_d, vec_d = np.linalg.eigh(H_dis)
        max_dis_drift = max(max_dis_drift, abs(float(ev_d[center]) - (k_weak + k_strong)))
        min_dis_loc = min(min_dis_loc, float(np.sum(np.abs(vec_d[center - 4 : center + 5, center]) ** 2)))

    assert max_dis_drift < 1e-6, f"Chiral symmetry failed to pin edge mode under ±15% disorder: {max_dis_drift}"
    assert min_dis_loc > 0.90

    return {
        "zak_triv": zak_triv,
        "zak_topo": zak_topo,
        "w2_edge": e_edge,
        "pin_err": pin_err,
        "loc_frac": loc_frac,
        "gap_width": gap_width,
        "max_dis_drift": max_dis_drift,
        "min_dis_loc": min_dis_loc,
    }


def main():
    print("=" * 78)
    print("LAB #84 — PHONONIC CRYSTALS, ACOUSTIC METAMATERIALS & TOPOLOGICAL SOUND ⊙")
    print("=" * 78)

    ph = verify_diatomic_phononic()
    print("\n[1] 1D Diatomic Phononic Crystal (m1=1.0, m2=2.8) & Bragg Bandgap:")
    print(f"    Bloch D(q) vs Exact ω_±(q) = max err {ph['max_eig_err']:.2e} across [-π, π] ✓")
    print(f"    Bragg Forbidden Bandgap    = [{ph['w_ac_top']:.4f}, {ph['w_op_bot']:.4f}] (|Tr T| = {ph['tr_mid']:.3f} > 2)")
    print(f"    12-Cell Soundproofing      = -{ph['attenuation_db']:.1f} dB at mid-gap vs {100*ph['T_pass']:.1f}% passband ✓")

    mm = verify_metamaterial_and_veselago()
    print("\n[2] Double-Negative Acoustic Metamaterial (ρ_eff < 0, κ_eff < 0) & Flat Lens:")
    print(f"    Double-Negative Band       = ω ∈ [{mm['dng_min_w']:.4f}, {mm['dng_max_w']:.4f}]")
    print(f"    Exact Matched n(ω*) = −1   = ω*={mm['w_star']:.5f} (ρ={mm['rho_star']:.3f}, κ={mm['kap_star']:.3f}, n={mm['n_star']:.6f}) ✓")
    print(f"    Veselago Flat Lens (25 rays)= double-focus aberration err = {mm['veselago_err']:.2e} ✓")

    tp = verify_topological_sound()
    print("\n[3] Topological Acoustics (SSH Chain, Zak Phase & Chiral Disorder Immunity):")
    print(f"    Quantized Zak Phase γ_Zak  = Trivial {tp['zak_triv']:.2e} vs Topological {tp['zak_topo']:.6f} (π!) ✓")
    print(f"    41-Resonator Domain Wall ⊙ = ω_edge² = {tp['w2_edge']:.6f} (err {tp['pin_err']:.2e}, {100*tp['loc_frac']:.1f}% localized!)")
    print(f"    ±15% Bond Disorder (25×)   = max freq drift {tp['max_dis_drift']:.2e}, min loc {100*tp['min_dis_loc']:.1f}% ✓")

    print("\nALL LAB #84 PHONONIC, METAMATERIAL & TOPOLOGICAL SOUND CHECKS PASSED ✓")


if __name__ == "__main__":
    main()

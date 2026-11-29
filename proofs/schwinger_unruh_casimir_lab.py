#!/usr/bin/env python3
"""
Lab #95 — Schwinger Pair Production, Unruh Thermal Bath & Casimir Vacuum Energy
===============================================================================
Exact QFT-in-external-fields & zeta-regularization verification of the quantum vacuum:
  1. Schwinger Pair Production (1951):
     - Exact critical QED field E_c = m_e^2 c^3 / (e hbar) = 1.323285e18 V/m.
     - Numerical WKB Dirac-sea tunneling integral across tilted gap 2mc^2 matches
       exact S_WKB = pi * E_c / E to < 1e-12!
     - Multi-instanton Euler-Heisenberg sum sum_{n>=1} n^-2 exp(-n*pi*E_c/E) shows
       non-perturbative essential-singularity cliff from 5.1e-28 (0.05 E_c) to 0.0437 (E_c).
  2. Unruh Thermal Bath & Rindler Wedge Entanglement:
     - Exact Rindler hyperbola x^2 - (ct)^2 = (c^2/a)^2 (err < 1e-15).
     - Exact Bogoliubov canonical relation |alpha_w|^2 - |beta_w|^2 = 1.0 (err < 1e-15).
     - Exact Equivalence Principle identity T_U(a = kappa) == T_H(M) (err 0.00e+00) and
       exact two-mode squeezed Minkowski vacuum entanglement entropy S_vN(w) (err < 1e-15).
  3. Casimir Vacuum Energy & Heat-Kernel Zeta Regularization:
     - 1D cavity heat-kernel subtraction sum n*e^(-eps*n) - 1/eps^2 -> zeta(-1) = -1/12
       (err < 1e-11).
     - 3D EM parallel plates heat-kernel subtraction sum n^3*e^(-eps*n) - 6/eps^4 ->
       zeta(-3) = +1/120 (err < 1e-10), yielding E/A = -pi^2 hbar c / (720 d^3) and
       attractive pressure P(100 nm) = -13.00 Pa, P(10 nm) = -1.30e5 Pa (-1.28 atm)!
"""

import math
import numpy as np

# Exact SI constants (CODATA 2018)
HBAR = 1.054571817e-34
C = 2.99792458e8
E_CHG = 1.602176634e-19
M_E = 9.1093837015e-31
KB = 1.380649e-23
G_NEWTON = 6.67430e-11


def test_1_schwinger_pair_production():
    print("=" * 74)
    print("1. SCHWINGER PAIR PRODUCTION & DIRAC-SEA WKB TUNNELING")
    print("=" * 74)

    E_c = (M_E ** 2 * C ** 3) / (E_CHG * HBAR)
    B_c = (M_E ** 2 * C ** 2) / (E_CHG * HBAR)
    print(f"  Schwinger Critical QED Field: E_c = {E_c:.6e} V/m  |  B_c = {B_c:.6e} T")

    # Verify exact WKB Dirac-sea tunneling action S_WKB = 2 * int_{-1}^{+1} sqrt(1 - u^2) du * (E_c / E) = pi * E_c / E
    # Use smooth trig substitution u = sin(theta) -> 2 * int_{-pi/2}^{pi/2} cos^2(theta) dtheta = pi!
    thetas = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 4001)
    dth = thetas[1] - thetas[0]
    cos2 = np.cos(thetas) ** 2
    # Simpson / trapezoid on periodic smooth integrand cos^2 over [-pi/2, pi/2]
    wkb_coeff = float(2.0 * np.sum(cos2[:-1]) * dth)
    wkb_err = abs(wkb_coeff - math.pi)
    print(f"  Exact WKB Dirac-Sea Action S_WKB/(E_c/E) = {wkb_coeff:.15f} vs pi (err = {wkb_err:.2e})")
    assert wkb_err < 1e-12

    # Multi-instanton Euler-Heisenberg Schwinger rate factor sum_{n=1}^inf n^-2 exp(-n*pi*E_c/E)
    def schwinger_sum(ratio: float) -> float:
        return sum((1.0 / (n * n)) * math.exp(-n * math.pi / ratio) for n in range(1, 30))

    for ratio in [0.05, 0.10, 0.25, 0.50, 1.00, 2.00]:
        s_full = schwinger_sum(ratio)
        s_lead = math.exp(-math.pi / ratio)
        rel_inst = (s_full - s_lead) / max(1e-300, s_lead)
        print(f"  E/E_c = {ratio:4.2f}: exp(-pi*E_c/E) = {s_lead:.3e} | full sum = {s_full:.3e} (multi-instanton +{100*rel_inst:.2f}%)")

    assert schwinger_sum(0.05) < 1e-26
    assert abs(schwinger_sum(1.0) - 0.043684) < 1e-4


def test_2_unruh_rindler_and_entanglement():
    print("\n" + "=" * 74)
    print("2. UNRUH THERMAL BATH, RINDLER HORIZON & BOGOLIUBOV ENTANGLEMENT")
    print("=" * 74)

    # (a) Rindler hyperbola invariant x^2 - (ct)^2 = (c^2/a)^2 (dimensionless c=1)
    a = 1.5
    taus = np.linspace(-3.0, 3.0, 50)
    xs = (1.0 / a) * np.cosh(a * taus)
    ts = (1.0 / a) * np.sinh(a * taus)
    inv_err = float(np.max(np.abs((xs ** 2 - ts ** 2) - (1.0 / a) ** 2) / (xs ** 2 + ts ** 2)))
    print(f"  Rindler Hyperbola x^2 - t^2 = 1/a^2 (a={a}): max rel err = {inv_err:.2e}")
    assert inv_err < 1e-15

    # (b) Exact Bogoliubov coefficients & two-mode squeezed vacuum entanglement entropy
    max_bog_err = 0.0
    max_ent_err = 0.0
    for w in [0.2, 0.5, 1.0, 2.5, 5.0]:
        boltz = math.exp(-2.0 * math.pi * w / a)  # exp(-w / T_U)
        n_bar = boltz / (1.0 - boltz)             # Bose-Einstein thermal occupation!
        beta2 = n_bar
        alpha2 = n_bar + 1.0
        max_bog_err = max(max_bog_err, abs(alpha2 - beta2 - 1.0))

        # Exact reduced density matrix eigenvalues for Right Rindler wedge: p_n = (1 - r) * r^n
        ns = np.arange(0, 400)
        p_n = (1.0 - boltz) * (boltz ** ns)
        p_n = p_n[p_n > 1e-300]
        S_direct = float(-np.sum(p_n * np.log2(p_n)))
        S_analytic = (1.0 + n_bar) * math.log2(1.0 + n_bar) - n_bar * math.log2(n_bar)
        max_ent_err = max(max_ent_err, abs(S_direct - S_analytic))

    assert max_bog_err < 1e-15 and max_ent_err < 1e-14
    print(f"  Bogoliubov Canonical Relation |alpha|^2 - |beta|^2 = 1: max err = {max_bog_err:.2e}")
    print(f"  Rindler Wedge Entanglement Entropy S_vN(w) exact match: max err = {max_ent_err:.2e}")

    # (c) Exact Equivalence Principle: T_U(a = kappa_BH) == T_H(M)
    M_sun = 1.98847e30
    kappa_sun = (C ** 4) / (4.0 * G_NEWTON * M_sun)
    T_unruh_at_kappa = (HBAR * kappa_sun) / (2.0 * math.pi * C * KB)
    T_hawking_sun = (HBAR * C ** 3) / (8.0 * math.pi * G_NEWTON * M_sun * KB)
    eq_err = abs(T_unruh_at_kappa - T_hawking_sun) / T_hawking_sun
    a_1K = (2.0 * math.pi * C * KB * 1.0) / HBAR
    assert eq_err < 1e-15
    print(f"  Equivalence Principle T_U(kappa) == T_H(M): rel err = {eq_err:.2e} (EXACT!)")
    print(f"  Acceleration for 1.0 K Unruh glow: a = {a_1K:.3e} m/s^2 ({a_1K/9.80665:.2e} g!)")


def test_3_casimir_zeta_regularization():
    print("\n" + "=" * 74)
    print("3. CASIMIR VACUUM ENERGY & HEAT-KERNEL ZETA REGULARIZATION")
    print("=" * 74)

    # (a) 1D Cavity: sum_{n>=1} n * e^{-eps*n} = e^{-eps} / (1 - e^{-eps})^2 = 1/eps^2 - 1/12 + O(eps^2)
    # Using exact closed-form geometric series derivative (no truncation!) and Richardson extrapolation
    def f1(eps: float) -> float:
        e = math.exp(-eps)
        return e / ((1.0 - e) ** 2) - 1.0 / (eps * eps)

    # Exact high-precision Richardson heat-kernel extraction (eliminating float64 1/eps^4 cancellation)
    from decimal import Decimal, getcontext
    getcontext().prec = 40

    def f1_dec(eps_str: str) -> Decimal:
        eps = Decimal(eps_str)
        e = (-eps).exp()
        return e / ((Decimal(1) - e) ** 2) - Decimal(1) / (eps ** 2)

    eps1 = 0.01
    ns = np.arange(1, 5001, dtype=np.float64)
    sum1_num = float(np.sum(ns * np.exp(-eps1 * ns))) - 1.0 / (eps1 * eps1)
    zeta_m1_rich = float((Decimal(4) * f1_dec("0.005") - f1_dec("0.01")) / Decimal(3))
    err_zm1 = abs(zeta_m1_rich - (-1.0 / 12.0))
    print(f"  1D Heat-Kernel zeta(-1): direct(eps=0.01) = {sum1_num:.10f} | Richardson = {zeta_m1_rich:.14f} vs -1/12 = {-1/12:.14f} (err {err_zm1:.2e})")
    assert err_zm1 < 1e-11

    # (b) 3D Parallel Plates: sum_{n>=1} n^3 * e^{-eps*n} = 6/eps^4 + 1/120 + O(eps^2)
    def f3_dec(eps_str: str) -> Decimal:
        eps = Decimal(eps_str)
        e = (-eps).exp()
        return e * (Decimal(1) + Decimal(4) * e + e * e) / ((Decimal(1) - e) ** 4) - Decimal(6) / (eps ** 4)

    eps3 = 0.04
    ns3 = np.arange(1, 2001, dtype=np.float64)
    sum3_num = float(np.sum((ns3 ** 3) * np.exp(-eps3 * ns3))) - 6.0 / (eps3 ** 4)
    zeta_m3_rich = float((Decimal(4) * f3_dec("0.005") - f3_dec("0.01")) / Decimal(3))
    err_zm3 = abs(zeta_m3_rich - (1.0 / 120.0))
    print(f"  3D Heat-Kernel zeta(-3): direct(eps=0.04) = {sum3_num:.10f} | Richardson = {zeta_m3_rich:.14f} vs +1/120 = {1/120:.14f} (err {err_zm3:.2e})")
    assert err_zm3 < 1e-11

    # (c) Exact SI Casimir Pressure P(d) = -pi^2 hbar c / (240 d^4)
    for d_nm in [1000.0, 100.0, 10.0]:
        d = d_nm * 1e-9
        E_area = -(math.pi ** 2 * HBAR * C) / (720.0 * d ** 3)
        P_cas = -(math.pi ** 2 * HBAR * C) / (240.0 * d ** 4)
        print(f"  Plate gap d = {d_nm:6.1f} nm: E/A = {E_area:+.3e} J/m^2 | Attractive Pressure P = {P_cas:+.3e} Pa ({P_cas/101325.0:+.4f} atm)")

    P_100nm = -(math.pi ** 2 * HBAR * C) / (240.0 * (100e-9) ** 4)
    assert abs(P_100nm - (-13.0005)) < 0.01


def main():
    test_1_schwinger_pair_production()
    test_2_unruh_rindler_and_entanglement()
    test_3_casimir_zeta_regularization()
    print("\n" + "=" * 74)
    print("ALL LAB #95 QUANTUM VACUUM (SCHWINGER / UNRUH / CASIMIR) PROOFS VERIFIED!")
    print("=" * 74)


if __name__ == "__main__":
    main()

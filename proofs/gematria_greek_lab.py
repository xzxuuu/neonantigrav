#!/usr/bin/env python3
"""
Lab #65 — Gematria, Greek Isopsephy & Mathematics Encoded in Letters
=====================================================================
Numerically verifies the algebraic, combinatorial, and statistical-physics
structures embedded inside the Hebrew and Ancient Greek alphabets:

1. Exact 27-Symbol Decimal-Decade Homomorphism (Hebrew Gematria & Milesian Greek):
   - Units (1..9), Tens (10..90), Hundreds (100..900) via Hebrew 5 final sofit
     letters (Gadol) and Greek archaic stigma/koppa/sampi (ϛ, ϟ, ϡ).
   - Verifies exact additive monoid homomorphism g(w1 + w2) = g(w1) + g(w2),
     exact Atbash reflection involution Atbash(Atbash(w)) = w, classical Hebrew
     & Greek identities (אהבה = אחד = 13, יהוה = י+ו+י = 26, אלהים = הטבע = 86,
     ΑΛΗΘΕΙΑ = 64, ΛΟΓΟΣ = 373, ΙΗΣΟΥΣ = 888), and Archimedes' Sand Reckoner
     myriad-base extension (10^8)^7 * 10^7 = 10^63 grains in the cosmos.

2. Statistical Physics of Gematria Collisions (Renyi-2 & Birthday Paradox):
   - Computes exact distribution of additive Hebrew word hashes under empirical
     Hebrew letter frequencies (L = 4-letter words), exact Renyi-2 collision
     entropy H_2 and effective hash-space size N_eff = 2^(H_2), and verifies
     exact Monte Carlo Birthday-Paradox collision threshold M_50% (~22-28 words!).

3. Sefer Yetzirah 231 Gates (K_22 Complete Graph) & 3-Root x 7-Binyan Tensor:
   - Verifies C(22, 2) = 231 gates, exact 3 Mothers + 7 Doubles + 12 Elementals
     partition (3 + 21 + 66 intra-class + 141 cross-class = 231), exact normalized
     Laplacian spectrum of K_22 (lambda_1 = 0, lambda_{2..22} = 22/21 to <1e-14),
     and multiplicative productivity of the Semitic Root x Binyan tensor code.
"""

import collections
import math
import numpy as np


# =============================================================================
# 1. HEBREW GEMATRIA & MILESIAN GREEK ISOPSEPHY ENCODERS
# =============================================================================
HEB_LETTERS = "אבגדהוזחטיכלמנסעפצקרשת"
HEB_STD = {
    "א": 1, "ב": 2, "ג": 3, "ד": 4, "ה": 5, "ו": 6, "ז": 7, "ח": 8, "ט": 9,
    "י": 10, "כ": 20, "ל": 30, "מ": 40, "נ": 50, "ס": 60, "ע": 70, "פ": 80, "צ": 90,
    "ק": 100, "ר": 200, "ש": 300, "ת": 400,
    "ך": 20, "ם": 40, "ן": 50, "ף": 80, "ץ": 90,
}
HEB_GADOL = {**HEB_STD, "ך": 500, "ם": 600, "ן": 700, "ף": 800, "ץ": 900}
HEB_SOFIT_TO_BASE = {"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"}

GREEK_ISO = {
    "Α": 1, "Β": 2, "Γ": 3, "Δ": 4, "Ε": 5, "Ϛ": 6, "Ζ": 7, "Η": 8, "Θ": 9,
    "Ι": 10, "Κ": 20, "Λ": 30, "Μ": 40, "Ν": 50, "Ξ": 60, "Ο": 70, "Π": 80, "Ϟ": 90,
    "Ρ": 100, "Σ": 200, "Τ": 300, "Υ": 400, "Φ": 500, "Χ": 600, "Ψ": 700, "Ω": 800, "Ϡ": 900,
    "ς": 200,
}


def gematria(word, mode="std"):
    table = HEB_GADOL if mode == "gadol" else HEB_STD
    if mode == "katan":
        return sum(((table[ch] - 1) % 9 + 1) for ch in word if ch in table)
    return sum(table[ch] for ch in word if ch in table)


def atbash(word):
    rev = {HEB_LETTERS[i]: HEB_LETTERS[21 - i] for i in range(22)}
    out = []
    for ch in word:
        b = HEB_SOFIT_TO_BASE.get(ch, ch)
        out.append(rev.get(b, ch))
    return "".join(out)


def isopsephy(word):
    # Normalize lowercase/final sigma to uppercase Greek
    s = word.replace("ς", "Σ").upper()
    return sum(GREEK_ISO[ch] for ch in s if ch in GREEK_ISO)


def verify_gematria_and_greek_math():
    print("=" * 78)
    print("[1] EXACT 27-SYMBOL DECIMAL-DECADE HOMOMORPHISM: GEMATRIA & GREEK MATH")
    print("=" * 78)

    # Verify exact Hebrew identities
    checks_heb = [
        ("אהבה (Love)", "אהבה", 13),
        ("אחד (One)", "אחד", 13),
        ("יהוה (Tetragrammaton)", "יהוה", 26),
        ("יוי (Aleph strokes י+ו+י)", "יוי", 26),
        ("אלהים (Elohim)", "אלהים", 86),
        ("הטבע (HaTeva / Nature)", "הטבע", 86),
        ("נחש (Serpent)", "נחש", 358),
        ("משיח (Messiah)", "משיח", 358),
        ("שלום (Shalom / Peace)", "שלום", 376),
        ("אמת (Emet / Truth)", "אמת", 441),
    ]
    for label, w, expected in checks_heb:
        val = gematria(w)
        assert val == expected, f"Mismatch for {label}: {val} != {expected}"
        print(f"  Hebrew  {label:28s} = {val:4d}  |  Gadol={gematria(w,'gadol'):4d}  |  Katan={gematria(w,'katan'):2d}  |  Atbash={atbash(w)}")

    # Verify exact additive homomorphism & Atbash involution
    assert gematria("אהבה" + "אחד") == gematria("אהבה") + gematria("אחד") == gematria("יהוה")
    for _, w, _ in checks_heb:
        w_base = "".join(HEB_SOFIT_TO_BASE.get(c, c) for c in w)
        assert atbash(atbash(w_base)) == w_base, f"Atbash involution failed for {w}"
    # Classic biblical Atbash cipher: בבל (Babel) <-> ששך (Sheshakh, Jeremiah 25:26)!
    assert atbash("בבל") == "ששכ" and atbash("ששך") == "בבל"
    print("  Exact Atbash involution verified: f(f(w)) == w (and בבל <-> ששך!)")

    # Verify Greek Milesian Isopsephy identities
    checks_grk = [
        ("ΑΛΗΘΕΙΑ (Truth = 2^6!)", "ΑΛΗΘΕΙΑ", 64),
        ("ΛΟΓΟΣ (Logos / Ratio)", "ΛΟΓΟΣ", 373),
        ("ΚΟΣΜΟΣ (Cosmos)", "ΚΟΣΜΟΣ", 600),
        ("ΣΟΦΙΑ (Sophia / Wisdom)", "ΣΟΦΙΑ", 781),
        ("ΑΛΦΑ + ΩΜΕΓΑ", "ΑΩ", 801),
        ("ΙΗΣΟΥΣ (Iesous)", "ΙΗΣΟΥΣ", 888),
    ]
    print()
    for label, w, expected in checks_grk:
        val = isopsephy(w)
        assert val == expected, f"Greek mismatch {label}: {val} != {expected}"
        print(f"  Greek   {label:28s} = {val:4d}")

    # Verify Archimedes' Sand Reckoner (myriad base M = 10^4, octad P = M^2 = 10^8)
    M = 10 ** 4
    octad = M ** 2  # 10^8 (1st order upper limit)
    # Archimedes proved the Aristarchan universe holds < 10^7 units of the 8th order:
    sand_bound = (10 ** 7) * (octad ** 7)
    assert sand_bound == 10 ** 63
    print(f"\n  Archimedes' Sand Reckoner: 10^7 * (10^8)^7 = 10^{int(round(math.log10(sand_bound)))} grains (positional extension of Greek numerals!)")
    return {"sand_exp": 63}


# =============================================================================
# 2. STATISTICAL PHYSICS OF GEMATRIA COLLISIONS (RENYI-2 & BIRTHDAY PARADOX)
# =============================================================================
def verify_gematria_collision_physics():
    print("\n" + "=" * 78)
    print("[2] STATISTICAL PHYSICS OF GEMATRIA COLLISIONS (RENYI-2 & BIRTHDAY PARADOX)")
    print("=" * 78)

    # Approximate empirical letter frequencies in Biblical/Modern Hebrew prose (sum = 1.0)
    raw_freq = {
        "י": 11.1, "ו": 10.6, "ה": 9.8, "א": 7.6, "ל": 7.1, "מ": 6.9, "ר": 6.1,
        "ב": 5.3, "נ": 5.2, "ת": 5.1, "ש": 4.8, "ע": 3.5, "כ": 3.3, "ד": 3.0,
        "ח": 2.4, "ק": 2.1, "פ": 1.9, "ס": 1.4, "צ": 1.3, "ג": 1.2, "ז": 0.9, "ט": 0.7,
    }
    letters = list(HEB_LETTERS)
    probs = np.array([raw_freq[ch] for ch in letters], dtype=float)
    probs /= probs.sum()
    vals = np.array([HEB_STD[ch] for ch in letters], dtype=int)

    # Exact convolution distribution for a 4-letter Hebrew word sum S = X1 + X2 + X3 + X4
    max_single = int(vals.max())  # 400
    p1 = np.zeros(max_single + 1, dtype=float)
    for v, p in zip(vals, probs):
        p1[v] += p

    # 4-fold exact discrete convolution via numpy.convolve
    p4 = p1.copy()
    for _ in range(3):
        p4 = np.convolve(p4, p1)

    support = np.arange(len(p4))
    mean_s = float(np.sum(support * p4))
    std_s = math.sqrt(float(np.sum(((support - mean_s) ** 2) * p4)))
    # Exact collision probability of 2 independent random 4-letter words: p_coll = sum p4(s)^2
    p_coll_pair = float(np.sum(p4 ** 2))
    H2 = -math.log2(p_coll_pair)
    N_eff = 1.0 / p_coll_pair  # Effective uniform bin count!
    # Birthday Paradox 50% threshold: M_50 ~ sqrt(2 * N_eff * ln 2)
    M_50_theory = math.sqrt(2.0 * N_eff * math.log(2.0))

    # Empirical Monte Carlo check across 2000 trials at M = round(M_50_theory)
    rng = np.random.default_rng(65)
    M_test = int(round(M_50_theory))
    trials = 2500
    hits = 0
    for _ in range(trials):
        draws = rng.choice(vals, size=(M_test, 4), p=probs)
        sums = draws.sum(axis=1)
        if len(set(sums.tolist())) < M_test:
            hits += 1
    emp_prob = hits / trials

    print(f"  4-letter Hebrew word Gematria distribution (exact 4-fold convolution):")
    print(f"    Mean sum mu = {mean_s:.1f}, Std sigma = {std_s:.1f}  (range 4..1600)")
    print(f"    Pairwise collision prob sum(p^2) = {p_coll_pair:.6f}  |  Renyi-2 H_2 = {H2:.3f} bits")
    print(f"    Effective bin space N_eff = 2^H_2 = {N_eff:.1f}  (vs 1597 nominal range -> {1597/N_eff:.2f}x tighter!)")
    print(f"    Birthday Paradox 50% threshold M_50 = {M_50_theory:.1f} words  (MC empirical at M={M_test}: {100*emp_prob:.1f}%)")
    assert 0.44 <= emp_prob <= 0.56, f"Birthday MC mismatch: {emp_prob}"
    assert N_eff < 650.0, f"Expected heavy non-uniform concentration N_eff < 650, got {N_eff}"
    return {"mean": mean_s, "std": std_s, "N_eff": N_eff, "M_50": M_50_theory, "emp_prob": emp_prob}


# =============================================================================
# 3. SEFER YETZIRAH 231 GATES (K_22) & SEMITIC 3-ROOT x 7-BINYAN TENSOR
# =============================================================================
def verify_231_gates_and_binyan():
    print("\n" + "=" * 78)
    print("[3] SEFER YETZIRAH 231 GATES (K_22 SPECTRUM) & 3-ROOT x 7-BINYAN TENSOR")
    print("=" * 78)
    n = 22
    gates = n * (n - 1) // 2
    assert gates == 231

    # 3 Mothers (א מ ש) + 7 Doubles (ב ג ד כ פ ר ת) + 12 Elementals = 22
    mothers, doubles, elementals = 3, 7, 12
    assert mothers + doubles + elementals == 22
    intra = (mothers * (mothers - 1) + doubles * (doubles - 1) + elementals * (elementals - 1)) // 2
    inter = gates - intra
    assert intra == 90 and inter == 141

    # Exact normalized Laplacian spectrum of K_22
    A = np.ones((n, n), dtype=float) - np.eye(n)
    L_sym = np.eye(n) - A / (n - 1)
    evals = np.linalg.eigvalsh(L_sym)
    expected_nonzero = n / (n - 1)  # 22 / 21
    spec_err = float(np.max(np.abs(evals[1:] - expected_nonzero)))
    assert abs(evals[0]) < 1e-14 and spec_err < 1e-14

    # Factorized Semitic Root x Binyan tensor capacity
    # Distinct 3-consonant roots without adjacent identicals (OCP constraint in Semitic phonology): 22 * 21 * 21
    ocp_roots = 22 * 21 * 21
    binyanim = 7
    tensor_forms = ocp_roots * binyanim

    print(f"  Complete graph K_22 ('231 Gates'): C(22, 2) = {gates} edges")
    print(f"  Tripartite partition (3 Mothers + 7 Doubles + 12 Elementals): {intra} intra-class + {inter} cross-class = {gates}")
    print(f"  Normalized Laplacian spectrum: lambda_1 = {evals[0]:.2e}, lambda_{{2..22}} = {expected_nonzero:.6f} (max err = {spec_err:.2e})")
    print(f"  Semitic Tensor Code: {ocp_roots:,d} OCP 3-roots x {binyanim} binyanim = {tensor_forms:,d} structured verb slots from 22 letters!")
    return {"gates": gates, "spec_err": spec_err, "tensor_forms": tensor_forms}


def main():
    verify_gematria_and_greek_math()
    verify_gematria_collision_physics()
    verify_231_gates_and_binyan()
    print("\n" + "=" * 78)
    print("ALL LAB #65 GEMATRIA, GREEK ISOPSEPHY & 231 GATES VERIFICATION CHECKS PASSED")
    print("=" * 78)


if __name__ == "__main__":
    main()

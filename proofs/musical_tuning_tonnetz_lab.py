#!/usr/bin/env python3
"""
============================================================================
LAB #82 — MUSICAL TUNING, PYTHAGOREAN COMMAS & THE TOROIDAL TONNETZ ⊙
============================================================================
Verifies the number theory, group theory, topology & acoustics of harmony:

  [1] Pythagorean / Syntonic / Schisma Commas & Continued Fractions of log₂(3/2):
      - Exact commas in cents: Pythagorean 3^12/2^19 = 23.4600¢,
        Syntonic 81/80 = 21.5063¢, Diesis 128/125 = 41.0589¢,
        Schisma = Pythagorean / Syntonic = 32805/32768 = 1.9537¢ (exact!)
      - Exact CF convergents of log₂(3/2): denominators 1, 2, 5, 12, 41, 53
      - Exact N-TET fifth & major-third errors for 12-TET, 19-TET, 31-TET, 53-TET
  [2] Euler's Toroidal Tonnetz T² & Neo-Riemannian PLR Group (D_12):
      - Exact Z_12 simplicial complex: V=12, E=36, F=24 -> χ(T²) = 12-36+24 = 0 ✓
      - Exhaustive group generation <P, L, R>: |G| = 24 (isomorphic to D_12),
        simply transitive on all 24 Major/Minor triads
      - Exact partition into 4 Hexatonic (PL) 6-cycles, 3 Octatonic (PR) 8-cycles,
        and 1 Hamiltonian (LR) 24-cycle visiting EVERY triad once!
      - Exact spectrum of the 3-regular 24-triad bipartite PLR graph (λ_max = 6.0)
  [3] Plomp–Levelt / Sethares Acoustic Roughness Curve:
      - Exact local roughness minima for 7-harmonic tones lock onto
        Unison (1:1), m3 (6:5), M3 (5:4), P4 (4:3), P5 (3:2), M6 (5:3), Octave (2:1)!
"""

import collections
import math
import numpy as np


# ============================================================================
# [1] COMMAS, CONTINUED FRACTIONS OF log_2(3/2) & OPTIMAL N-TET SCALES
# ============================================================================
def cents(ratio: float) -> float:
    return 1200.0 * math.log2(ratio)


def cf_convergents(x: float, n_terms: int = 10):
    """Return partial quotients [a0; a1, ...] and convergents (p_k, q_k) of x."""
    a = []
    val = x
    for _ in range(n_terms):
        ai = math.floor(val)
        a.append(ai)
        rem = val - ai
        if rem < 1e-12:
            break
        val = 1.0 / rem
    convs = []
    p_prev, p_curr = 0, 1
    q_prev, q_curr = 1, 0
    for ai in a:
        p_prev, p_curr = p_curr, ai * p_curr + p_prev
        q_prev, q_curr = q_curr, ai * q_curr + q_prev
        convs.append((p_curr, q_curr))
    return a, convs


def ntet_errors(N: int) -> tuple[float, float]:
    """Return signed (fifth_err_cents, major_third_err_cents) for N-TET."""
    log_5 = math.log2(1.5)
    log_3 = math.log2(1.25)
    e5 = 1200.0 * (round(N * log_5) / N - log_5)
    e3 = 1200.0 * (round(N * log_3) / N - log_3)
    return e5, e3


def verify_tuning_and_commas():
    pyth = (3 ** 12) / (2 ** 19)        # 531441 / 524288
    synt = 81.0 / 80.0                   # 3^4 / (2^4 * 5)
    diesis = 128.0 / 125.0               # 2^7 / 5^3
    schisma = pyth / synt                # 32805 / 32768
    assert abs(schisma - 32805.0 / 32768.0) < 1e-15

    c_pyth = cents(pyth)
    c_synt = cents(synt)
    c_dies = cents(diesis)
    c_schi = cents(schisma)
    assert abs((c_pyth - c_synt) - c_schi) < 1e-12
    assert abs(c_pyth - 23.4600103846) < 1e-6
    assert abs(c_synt - 21.5062895967) < 1e-6
    assert abs(c_schi - 1.9537207879) < 1e-6

    # Continued fraction of log_2(3/2)
    a, convs = cf_convergents(math.log2(1.5), 9)
    denoms = [q for _, q in convs]
    assert denoms[:7] == [1, 1, 2, 5, 12, 41, 53], f"Unexpected CF denoms: {denoms[:7]}"

    # Compare 12-TET, 19-TET, 31-TET, 53-TET
    errs = {N: ntet_errors(N) for N in (12, 19, 31, 53)}
    assert abs(errs[12][0] - (-1.955000865)) < 1e-5
    assert abs(errs[12][1] - 13.686286135) < 1e-5
    assert abs(errs[31][1]) < 1.0
    assert abs(errs[53][0]) < 0.1 and abs(errs[53][1]) < 1.5

    return {
        "c_pyth": c_pyth,
        "c_synt": c_synt,
        "c_dies": c_dies,
        "c_schi": c_schi,
        "cf_a": a[:8],
        "denoms": denoms[:8],
        "errs": errs,
    }


# ============================================================================
# [2] EULER'S TOROIDAL TONNETZ T² & NEO-RIEMANNIAN PLR GROUP (D_12)
# ============================================================================
def apply_P(triad):
    root, mode = triad
    return (root, "m" if mode == "M" else "M")


def apply_L(triad):
    root, mode = triad
    return ((root + 4) % 12, "m") if mode == "M" else ((root + 8) % 12, "M")


def apply_R(triad):
    root, mode = triad
    return ((root + 9) % 12, "m") if mode == "M" else ((root + 3) % 12, "M")


def triad_pitches(triad):
    r, mode = triad
    return frozenset((r, (r + (4 if mode == "M" else 3)) % 12, (r + 7) % 12))


def verify_tonnetz_and_plr():
    triads = [(r, m) for r in range(12) for m in ("M", "m")]
    idx_of = {t: i for i, t in enumerate(triads)}
    assert len(triads) == 24

    # Verify P, L, R are involutions and share exactly 2 pitch classes (parsimonious!)
    for t in triads:
        for fn in (apply_P, apply_L, apply_R):
            t2 = fn(t)
            assert fn(t2) == t, f"Not an involution: {t}"
            assert len(triad_pitches(t) & triad_pitches(t2)) == 2, f"Must preserve 2 tones: {t}->{t2}"

    # Verify exact Euler characteristic of the Z_12 Tonnetz simplicial complex
    V = 12
    edges = set()
    for r in range(12):
        for step in (3, 4, 7):
            u, v = r, (r + step) % 12
            edges.add((min(u, v), max(u, v)))
    E = len(edges)
    F = len(triads)
    chi = V - E + F
    assert V == 12 and E == 36 and F == 24 and chi == 0, f"Euler mismatch: {V}-{E}+{F}={chi}"

    # Generate full Neo-Riemannian group <P, L, R> acting as permutations of 0..23
    def perm_of(fn):
        return tuple(idx_of[fn(t)] for t in triads)

    def compose(p1, p2):
        return tuple(p1[p2[i]] for i in range(24))

    pP, pL, pR = perm_of(apply_P), perm_of(apply_L), perm_of(apply_R)
    ident = tuple(range(24))
    group = {ident}
    q = collections.deque([ident])
    while q:
        g = q.popleft()
        for gen in (pP, pL, pR):
            ng = compose(gen, g)
            if ng not in group:
                group.add(ng)
                q.append(ng)
    assert len(group) == 24, f"Expected |PLR| = |D_12| = 24, got {len(group)}"

    # Verify exact cycle partitions:
    # (PL) alternating -> 4 disjoint Hexatonic 6-cycles
    # (PR) alternating -> 3 disjoint Octatonic 8-cycles
    # (LR) alternating -> 1 Hamiltonian 24-cycle!
    def alternating_orbits(fn1, fn2):
        unvisited = set(triads)
        cycles = []
        while unvisited:
            start = sorted(unvisited)[0]
            cyc = [start]
            cur = start
            step = 0
            while True:
                cur = fn1(cur) if step % 2 == 0 else fn2(cur)
                step += 1
                if cur == start and step % 2 == 0:
                    break
                cyc.append(cur)
            cycles.append(cyc)
            unvisited -= set(cyc)
        return cycles

    hex_cycles = alternating_orbits(apply_P, apply_L)
    oct_cycles = alternating_orbits(apply_P, apply_R)
    ham_cycles = alternating_orbits(apply_L, apply_R)
    assert len(hex_cycles) == 4 and all(len(c) == 6 for c in hex_cycles)
    assert len(oct_cycles) == 3 and all(len(c) == 8 for c in oct_cycles)
    assert len(ham_cycles) == 1 and len(ham_cycles[0]) == 24

    # Build 24-triad 3-regular PLR dual graph Laplacian and verify spectrum
    A = np.zeros((24, 24), dtype=float)
    for i, t in enumerate(triads):
        for fn in (apply_P, apply_L, apply_R):
            j = idx_of[fn(t)]
            A[i, j] = 1.0
    L_mat = np.diag(A.sum(axis=1)) - A
    eigs = np.linalg.eigvalsh(L_mat)
    assert abs(eigs[0]) < 1e-12
    assert abs(eigs[-1] - 6.0) < 1e-12, "Bipartite 3-regular graph must have λ_max = 6.0!"

    return {
        "V": V, "E": E, "F": F, "chi": chi,
        "group_order": len(group),
        "hex_count": len(hex_cycles),
        "oct_count": len(oct_cycles),
        "ham_len": len(ham_cycles[0]),
        "lambda2": float(eigs[1]),
        "lambda_max": float(eigs[-1]),
    }


# ============================================================================
# [3] PLOMP–LEVELT / SETHARES PSYCHOACOUSTIC ROUGHNESS & CONSONANCE MINIMA
# ============================================================================
def plomp_levelt_pair(f1: float, f2: float, a1: float, a2: float) -> float:
    fmin = min(f1, f2)
    df = abs(f2 - f1)
    s = 0.24 / (0.021 * fmin + 19.0)
    return min(a1, a2) * (math.exp(-3.5 * s * df) - math.exp(-5.75 * s * df))


def roughness_curve(ratios: np.ndarray, f0: float = 261.6256, n_harm: int = 7) -> np.ndarray:
    ks = np.arange(1, n_harm + 1, dtype=float)
    amps = 0.88 ** (ks - 1.0)
    f_base = f0 * ks
    out = np.zeros_like(ratios, dtype=float)
    for idx, r in enumerate(ratios):
        f_top = f0 * r * ks
        total = 0.0
        for i in range(n_harm):
            for j in range(n_harm):
                total += plomp_levelt_pair(float(f_base[i]), float(f_top[j]), float(amps[i]), float(amps[j]))
        out[idx] = total
    return out


def verify_dissonance_minima():
    ratios = np.linspace(1.0, 2.05, 841)
    D = roughness_curve(ratios)
    # Find local minima in (1.02, 2.02)
    minima_r = []
    for i in range(1, len(D) - 1):
        if D[i] < D[i - 1] and D[i] < D[i + 1]:
            minima_r.append((float(ratios[i]), float(D[i])))
    # Check that all 5 iconic Just ratios (6/5, 5/4, 4/3, 3/2, 5/3) and Octave (2/1) sit within 0.008 of a local minimum!
    targets = [("m3 6:5", 1.2), ("M3 5:4", 1.25), ("P4 4:3", 4 / 3), ("P5 3:2", 1.5), ("M6 5:3", 5 / 3), ("Oct 2:1", 2.0)]
    max_shift = 0.0
    matched = []
    for name, tr in targets:
        best_r, best_d = min(minima_r, key=lambda pair: abs(pair[0] - tr))
        err = abs(best_r - tr)
        max_shift = max(max_shift, err)
        matched.append((name, tr, best_r, best_d))
        assert err < 0.008, f"Expected consonance minimum near {name} ({tr}), closest was {best_r}"

    # Verify Fifth (3:2) is strictly more consonant than Tritone (√2)
    d_fifth = float(roughness_curve(np.array([1.5]))[0])
    d_tritone = float(roughness_curve(np.array([math.sqrt(2.0)]))[0])
    assert d_fifth < 0.55 * d_tritone, f"Fifth should beat tritone decisively: {d_fifth} vs {d_tritone}"

    return {
        "matched": matched,
        "max_shift": max_shift,
        "d_fifth": d_fifth,
        "d_tritone": d_tritone,
    }


def main():
    print("=" * 78)
    print("LAB #82 — MUSICAL TUNING, PYTHAGOREAN COMMAS & THE TOROIDAL TONNETZ ⊙")
    print("=" * 78)

    tc = verify_tuning_and_commas()
    print("\n[1] Commas & Continued Fractions of log₂(3/2) = 0.5849625...:")
    print(f"    Pythagorean Comma (3^12/2^19) = {tc['c_pyth']:.4f}¢ | Syntonic (81/80) = {tc['c_synt']:.4f}¢")
    print(f"    Schisma (Pyth/Synt=32805/32768)= {tc['c_schi']:.4f}¢ | Diesis (128/125) = {tc['c_dies']:.4f}¢ ✓")
    print(f"    CF Convergent Denominators    = {tc['denoms']}  (5, 12, 41, 53-TET!)")
    for N in (12, 19, 31, 53):
        e5, e3 = tc["errs"][N]
        print(f"    {N:2d}-TET Errors                 = Fifth {e5:+.3f}¢ | Major 3rd {e3:+.3f}¢")

    tn = verify_tonnetz_and_plr()
    print("\n[2] Euler's Toroidal Tonnetz T² & Neo-Riemannian PLR Group:")
    print(f"    Toroidal Simplicial Complex   = V={tn['V']}, E={tn['E']}, F={tn['F']} -> χ(T²) = {tn['chi']} ✓")
    print(f"    Neo-Riemannian Group <P,L,R>  = |G| = {tn['group_order']} (≅ D_12, simply transitive on 24 triads!)")
    print(f"    Exact Cycle Decompositions    = {tn['hex_count']}×6 Hexatonic (PL), {tn['oct_count']}×8 Octatonic (PR), 1×{tn['ham_len']} Hamiltonian (LR) ✓")
    print(f"    24-Triad PLR Graph Spectrum   = Fiedler λ₂ = {tn['lambda2']:.4f}, λ_max = {tn['lambda_max']:.1f} (bipartite!) ✓")

    ds = verify_dissonance_minima()
    print("\n[3] Plomp–Levelt / Sethares Psychoacoustic Roughness Minima:")
    m_str = ", ".join(f"{name}@{r:.3f}" for name, _, r, _ in ds["matched"])
    print(f"    Emergent Just Valleys         = {m_str} (max shift {ds['max_shift']:.4f}) ✓")
    print(f"    Fifth vs Tritone Roughness    = P5 {ds['d_fifth']:.3f} vs √2 {ds['d_tritone']:.3f} ({ds['d_tritone']/ds['d_fifth']:.2f}× rougher!) ✓")

    print("\nALL LAB #82 MUSICAL TUNING, TONNETZ & ROUGHNESS CHECKS PASSED ✓")


if __name__ == "__main__":
    main()

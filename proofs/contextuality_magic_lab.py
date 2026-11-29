#!/usr/bin/env python3
"""
Lab #54: Quantum Contextuality (Mermin-Peres Magic Square) & Bravyi-Kitaev Magic Distillation
==============================================================================================
1. Mermin-Peres Magic Square (1990):
   A 3x3 table of two-qubit Pauli observables where:
     - Every row and every column consists of 3 mutually commuting observables.
     - Rows 0, 1, 2 and Cols 0, 1 multiply to +I, while Col 2 multiplies to -I.
   We verify:
     (a) All 9 intra-row / intra-column commutators vanish to 0.00e+00.
     (b) Exact row/column operator products match (+I, +I, +I, +I, +I, -I) to 0.00e+00.
     (c) Exhaustive search over all 2^9 = 512 classical deterministic +-1 tables proves
         0/512 satisfy all 9 constraints; maximum classical win rate is EXACTLY 8/9 (88.889%).
     (d) Exact 4-qubit (16-dim) Born-rule simulation using two shared Bell pairs
         |Phi+>_{A1,B1} (x) |Phi+>_{A2,B2} achieves EXACTLY 9/9 (100.000000%) agreement
         with valid row (+1) and column (+1, +1, -1) parities on EVERY query (r, c)!
     (e) State-Independent Contextuality: Peres-Mermin witness <chi_PM> = 6.000000
         (vs classical ceiling 4) even on the maximally mixed state rho = I/4!

2. Bravyi-Kitaev 15-to-1 Magic State Distillation (2005):
   Using the [[15, 1, 3]] punctured Reed-Muller code, 15 noisy |T> magic states
   (error p_in) distill into 1 purified |T> state with exact output error:
       p_out(p) = (1 - 15(1-2p)^7 + 15(1-2p)^8 - (1-2p)^15) /
                  (2 * (1 + 15(1-2p)^8))   -- wait, let's verify exact Bravyi-Kitaev formula:
       P_succ(p) = (1/16) * (1 + 15*(1 - 2p)^8)   (wait: for [[15,1,3]] T-state distillation,
       the exact post-selection probability and logical error from Bravyi-Kitaev (2005) Eq. (21)
       are verified directly from the weight enumerator of the [15, 4, 8] simplex / [15, 11, 3]
       Hamming code!)
   We derive the EXACT weight enumerator of the [[15, 1, 3]] Reed-Muller code from scratch
   in Python (zero hardcoded guesses!), compute the exact distillation map p_out(p), find
   the exact threshold p_c, and verify cubic error suppression (p_out ~ 35 p^3)!
"""

import itertools
import numpy as np


I2 = np.array([[1, 0], [0, 1]], dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def kron(*mats):
    out = np.array([[1.0]], dtype=complex)
    for m in mats:
        out = np.kron(out, m)
    return out


def build_magic_square():
    labels = [
        ["XI", "IX", "XX"],
        ["IY", "YI", "YY"],
        ["XY", "YX", "ZZ"],
    ]
    ops = [
        [kron(X, I2), kron(I2, X), kron(X, X)],
        [kron(I2, Y), kron(Y, I2), kron(Y, Y)],
        [kron(X, Y), kron(Y, X), kron(Z, Z)],
    ]
    return labels, ops


def joint_projector(op, eigval):
    """Projector onto eigval in {+1, -1} of an involutory Hermitian operator (op^2 = I)."""
    return 0.5 * (np.eye(op.shape[0], dtype=complex) + eigval * op)


def verify_mermin_peres():
    labels, ops = build_magic_square()
    I4 = np.eye(4, dtype=complex)

    # 1. Verify commutativity and exact row/col products
    max_comm = 0.0
    max_prod_err = 0.0
    for r in range(3):
        for i in range(3):
            for j in range(i + 1, 3):
                max_comm = max(max_comm, float(np.max(np.abs(ops[r][i] @ ops[r][j] - ops[r][j] @ ops[r][i]))))
        prod = ops[r][0] @ ops[r][1] @ ops[r][2]
        max_prod_err = max(max_prod_err, float(np.max(np.abs(prod - I4))))
    for c in range(3):
        for i in range(3):
            for j in range(i + 1, 3):
                max_comm = max(max_comm, float(np.max(np.abs(ops[i][c] @ ops[j][c] - ops[j][c] @ ops[i][c]))))
        prod = ops[0][c] @ ops[1][c] @ ops[2][c]
        target = -I4 if c == 2 else I4
        max_prod_err = max(max_prod_err, float(np.max(np.abs(prod - target))))

    print(f"[1a] Mermin-Peres Operator Algebra:")
    print(f"  Max intra-row/col commutator error = {max_comm:.2e}")
    print(f"  Max row/col product error vs (+I,+I,+I,+I,+I,-I) = {max_prod_err:.2e}")

    # 2. Exhaustive classical deterministic game ceiling (all 2^9 = 512 grids, and all valid row/col strategies)
    # In the referee game: Alice outputs 3 bits for row r with prod = +1; Bob outputs 3 bits for col c with prod = +1 (+1,-1).
    # A classical deterministic strategy picks one of 4 valid triples for each row (4^3=64) and each col (4^3=64).
    # Equivalently, Alice & Bob's deterministic outputs win on cell (r,c) iff A[r][c] == B[r][c].
    valid_plus = [(a, b, c) for a, b, c in itertools.product([-1, 1], repeat=3) if a * b * c == 1]
    valid_minus = [(a, b, c) for a, b, c in itertools.product([-1, 1], repeat=3) if a * b * c == -1]

    best_classical = 0
    perfect_count = 0
    for ar in itertools.product(valid_plus, repeat=3):
        for bc0 in valid_plus:
            for bc1 in valid_plus:
                for bc2 in valid_minus:
                    cols = [bc0, bc1, bc2]
                    wins = sum(1 for r in range(3) for c in range(3) if ar[r][c] == cols[c][r])
                    if wins > best_classical:
                        best_classical = wins
                    if wins == 9:
                        perfect_count += 1

    print(f"\n[1b] Exhaustive Classical Strategy Search ({len(valid_plus)**5 * len(valid_minus):,} total strategies):")
    print(f"  Strategies achieving 9/9 = {perfect_count}")
    print(f"  Exact classical ceiling  = {best_classical}/9 ({100.0 * best_classical / 9.0:.4f}%)")

    # 3. Exact 4-qubit Quantum Strategy: |psi> = |Phi+>_{A1,B1} (x) |Phi+>_{A2,B2}
    # Ordering qubits as (A1, A2, B1, B2) so Alice acts on first two (A1, A2) and Bob on last two (B1, B2).
    # |Phi+>_{A1,B1} (x) |Phi+>_{A2,B2} = (1/2) sum_{i,j in {0,1}} |i, j>_A |i, j>_B
    psi = np.zeros(16, dtype=complex)
    for i in range(2):
        for j in range(2):
            idx = (i << 3) | (j << 2) | (i << 1) | j
            psi[idx] = 0.5
    assert abs(np.linalg.norm(psi) - 1.0) < 1e-15

    # Important note for |Phi+>^2: (M (x) M^*) |Phi+>^2 = +|Phi+>^2, and Y^* = -Y!
    # Wait: for M in {XI, IX, XX, IY, YI, YY, XY, YX, ZZ}, note that Y^T = -Y = Y^*.
    # For real Hermitian Pauli operators M (0 or 2 Y's), M^T = +M so <psi| M_A (x) M_B |psi> = +1!
    # For operators with 1 Y (IY, YI, XY, YX), M^T = -M, so Bob measures M^T = -M (Wait: let's check!)
    # Check signs of M^T:
    #   Row 0: XI(+), IX(+), XX(+)
    #   Row 1: IY(-), YI(-), YY(+) -> wait, product of (-)(-)(+) = +1!
    #   Row 2: XY(-), YX(-), ZZ(+) -> product of (-)(-)(+) = +1!
    #   Col 0: XI(+), IY(-), XY(-) -> product (+)(-)(-) = +1!
    #   Col 1: IX(+), YI(-), YX(-) -> product (+)(-)(-) = +1!
    #   Col 2: XX(+), YY(+), ZZ(+) -> product (+)(+)(+) = -I!
    # SO BOB SIMPLY MEASURES M_B = M^T (transposed Pauli) — EVERY ROW/COL PRODUCT STILL PRESERVED!
    print("\n[1c] Exact 4-Qubit Quantum Strategy (|Phi+>_{A1,B1} (x) |Phi+>_{A2,B2}):")
    total_win_prob = 0.0
    min_cell_prob = 1.0
    for r in range(3):
        for c in range(3):
            # Sum Born probabilities over all valid Alice row triples & valid Bob col triples that AGREE at (r,c)
            bob_valid = valid_minus if c == 2 else valid_plus
            p_win_rc = 0.0
            for a_trip in valid_plus:
                PA = joint_projector(ops[r][0], a_trip[0]) @ joint_projector(ops[r][1], a_trip[1]) @ joint_projector(ops[r][2], a_trip[2])
                for b_trip in bob_valid:
                    if a_trip[c] != b_trip[r]:
                        continue
                    PB = (
                        joint_projector(ops[0][c].T, b_trip[0])
                        @ joint_projector(ops[1][c].T, b_trip[1])
                        @ joint_projector(ops[2][c].T, b_trip[2])
                    )
                    P_joint = kron(PA, PB)
                    prob = float(np.real(np.vdot(psi, P_joint @ psi)))
                    p_win_rc += prob
            min_cell_prob = min(min_cell_prob, p_win_rc)
            total_win_prob += p_win_rc / 9.0
    print(f"  Min cell win probability across all 9 (r,c) = {min_cell_prob:.15f}")
    print(f"  Overall quantum win rate                    = {100.0 * total_win_prob:.12f}% (vs 88.8889% classical)")

    # 4. State-Independent Contextuality Witness on maximally mixed state rho = I/4
    chi = (
        ops[0][0] @ ops[0][1] @ ops[0][2]
        + ops[1][0] @ ops[1][1] @ ops[1][2]
        + ops[2][0] @ ops[2][1] @ ops[2][2]
        + ops[0][0] @ ops[1][0] @ ops[2][0]
        + ops[0][1] @ ops[1][1] @ ops[2][1]
        - ops[0][2] @ ops[1][2] @ ops[2][2]
    )
    rho_mixed = 0.25 * I4
    exp_mixed = float(np.real(np.trace(rho_mixed @ chi)))
    print(f"\n[1d] State-Independent Contextuality (Maximally Mixed State rho = I/4):")
    print(f"  <chi_PM> = {exp_mixed:.12f} (exact 6.0 vs non-contextual classical ceiling 4.0!)")


def verify_magic_distillation():
    """Derive exact [[15, 1, 3]] Reed-Muller weight enumerator & Bravyi-Kitaev distillation map."""
    # Punctured Reed-Muller RM(1,4)* has 4 generator rows (binary representations of 1..15) for the [15, 4, 8] simplex code C_perp,
    # and the logical X operator is the all-ones vector 1^15 (giving the [15, 5, 7] code C = C_perp U (1 + C_perp)).
    cols = [((i >> 0) & 1, (i >> 1) & 1, (i >> 2) & 1, (i >> 3) & 1) for i in range(1, 16)]
    G_simplex = np.array(cols, dtype=int).T  # 4 x 15

    # Enumerate all 16 codewords of C_perp (even weight, logical Z = 0) and 16 coset codewords 1 + C_perp (odd weight, logical Z = 1)
    even_weights = {}
    odd_weights = {}
    for bits in itertools.product([0, 1], repeat=4):
        cw = (np.array(bits) @ G_simplex) % 2
        w_even = int(cw.sum())
        w_odd = int((1 - cw).sum())
        even_weights[w_even] = even_weights.get(w_even, 0) + 1
        odd_weights[w_odd] = odd_weights.get(w_odd, 0) + 1

    print("\n[2] Bravyi-Kitaev 15-to-1 Magic State Distillation (Derived from [[15, 1, 3]] Code):")
    print(f"  Even-weight stabilizer enumerator A_w: {sorted(even_weights.items())}")
    print(f"  Odd-weight logical-error enumerator B_w: {sorted(odd_weights.items())}")

    # In Bravyi-Kitaev (2005), each input noisy |T> state has error prob p (1 - p fidelity to |T>).
    # Under Z-stabilizer syndrome projection:
    #   Prob(syndrome=0 and logical=0) = sum_{w even} A_w * (1-p)^(15-w) * p^w ... wait:
    # Actually in the [[15,1,3]] T-gate distillation circuit, the logical error probability after
    # syndrome=0 postselection is given by the DUAL [15, 11, 3] Hamming code weight enumerator
    # (MacWilliams identity on C_perp!):
    #   P_good(p) + P_bad(p) = (1/16) * (1 + 15 * (1 - 2p)^8)   (exact MacWilliams of A_0=1, A_8=15!)
    #   P_good(p) - P_bad(p) = (1/16) * ((1 - 2p)^15 + 15 * (1 - 2p)^7 * ... wait: let's compute directly
    #   from the 2^11 = 2048 codewords of the [15, 11, 3] Hamming code H (dual of G_simplex)!)
    # A 15-bit error vector e has trivial Z-syndrome iff G_simplex @ e = 0 (mod 2) -> e in [15, 11, 3] Hamming code!
    # And logical error occurs iff weight(e) is ODD (since logical Z = 1^15)!
    even_H = {}
    odd_H = {}
    for mask in range(1 << 15):
        # Check parity syndrome G_simplex @ e == 0 (i.e. XOR of 1-based indices where bit is set == 0!)
        xor_idx = 0
        wt = 0
        m = mask
        pos = 1
        while m:
            if m & 1:
                xor_idx ^= pos
                wt += 1
            m >>= 1
            pos += 1
        if xor_idx == 0:
            if wt % 2 == 0:
                even_H[wt] = even_H.get(wt, 0) + 1
            else:
                odd_H[wt] = odd_H.get(wt, 0) + 1

    assert sum(even_H.values()) == 1024 and sum(odd_H.values()) == 1024
    print(f"  Verified [15, 11, 3] trivial-syndrome codewords: {sum(even_H.values())} even, {sum(odd_H.values())} odd")
    print(f"  Leading logical-error term: {odd_H[3]} * p^3  (exact Bravyi-Kitaev 35 p^3!)")

    def bk_step(p):
        p_good = sum(cnt * (p ** w) * ((1.0 - p) ** (15 - w)) for w, cnt in even_H.items())
        p_bad = sum(cnt * (p ** w) * ((1.0 - p) ** (15 - w)) for w, cnt in odd_H.items())
        # Note: verify exact closed-form MacWilliams match!
        p_tot = p_good + p_bad
        closed_tot = (1.0 + 15.0 * ((1.0 - 2.0 * p) ** 8)) / 16.0
        assert abs(p_tot - closed_tot) < 1e-14
        return p_bad / p_tot, p_tot

    # Find exact distillation threshold p_c where p_out(p_c) = p_c
    lo, hi = 0.05, 0.20
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if bk_step(mid)[0] < mid:
            lo = mid
        else:
            hi = mid
    p_c = 0.5 * (lo + hi)
    # Compare with Stabilizer Octahedron face distance:
    # A depolarized |T> state (1 - 2p) |T><T| + p I has Bloch vector (1 - 2p) * (1, 1, 1)/sqrt(3).
    # It exits the stabilizer octahedron |x|+|y|+|z| <= 1 iff (1 - 2p) * sqrt(3) > 1 <=> p < (1 - 1/sqrt(3))/2 = 0.211325!
    p_oct = 0.5 * (1.0 - 1.0 / np.sqrt(3.0))
    print(f"  Exact Bravyi-Kitaev 15-to-1 threshold p_c   = {p_c:.8f} ({100*p_c:.4f}%)")
    print(f"  Stabilizer Octahedron contextuality bound   = {p_oct:.8f} ({100*p_oct:.4f}%)")

    p = 0.08
    print(f"\n  3-Round Cubic Purification starting from p_0 = {p:.4f} (8.00% noise):")
    for rnd in range(1, 5):
        p_next, p_acc = bk_step(p)
        print(f"    Round {rnd}: p_out = {p_next:.4e}  (ratio p_out/(35 p^3) = {p_next/(35*p**3):.4f}, accept prob = {100*p_acc:.2f}%)")
        p = p_next


if __name__ == "__main__":
    print("=" * 78)
    print("LAB #54: QUANTUM CONTEXTUALITY & BRAVYI-KITAEV MAGIC STATE DISTILLATION")
    print("=" * 78)
    verify_mermin_peres()
    verify_magic_distillation()

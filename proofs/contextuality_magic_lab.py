#!/usr/bin/env python3
"""
Lab #54: Quantum Contextuality (Mermin-Peres square) and Bravyi-Kitaev magic state distillation
===============================================================================================
Two separate results.

1. Mermin-Peres square (1990): a 3x3 table of two-qubit Pauli observables. Rows and columns
   commute; all products are +I except the third column, -I. Checked here:
     (a) commutators and products;
     (b) no choice of valid row and column answers (4,096 deterministic strategies) wins all 9
         queries; the best wins 8;
     (c) with two shared Bell pairs, Alice measuring a row and Bob the TRANSPOSED observables of
         a column wins every query. If Bob measures the labelled observables the rate is 5/9;
     (d) the Peres-Mermin witness is 6 in every state (classical bound 4).
   Everything in part 1 is a stabilizer state and Pauli measurements.

2. Bravyi-Kitaev 15-to-1 distillation (2005) with the [[15, 1, 3]] punctured Reed-Muller code.
   The input is the H-type magic state, here T|+> (Bloch vector (1, 1, 0)/sqrt(2)), with error p:
       p_out(p) = (1 - 15 s^7 + 15 s^8 - s^15) / (2 (1 + 15 s^8)),  s = 1 - 2p,
       P_accept = (1 + 15 s^8) / 16.
   Threshold p_c = 14.148%. The state leaves the stabilizer octahedron for p below
   (1 - 1/sqrt(2))/2 = 14.645%. (The face axis (1,1,1)/sqrt(3) belongs to the other family,
   distilled by the 5-qubit code, and is not used here.) Clifford gates are assumed perfect.
"""

import itertools
import json
import shutil
import subprocess
from pathlib import Path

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
    results = {"commutator": max_comm, "product": max_prod_err, "classical": (perfect_count, best_classical)}
    print("\n[1c] Exact 4-Qubit Quantum Strategy (|Phi+>_{A1,B1} (x) |Phi+>_{A2,B2}):")
    total_win_prob = 0.0
    min_cell_prob = 1.0
    labelled_win = 0.0       # the same game if Bob measures the labelled observables instead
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
            for a_trip in valid_plus:
                PA = joint_projector(ops[r][0], a_trip[0]) @ joint_projector(ops[r][1], a_trip[1]) @ joint_projector(ops[r][2], a_trip[2])
                for b_trip in bob_valid:
                    if a_trip[c] == b_trip[r]:
                        PB = joint_projector(ops[0][c], b_trip[0]) @ joint_projector(ops[1][c], b_trip[1]) @ joint_projector(ops[2][c], b_trip[2])
                        labelled_win += float(np.real(np.vdot(psi, kron(PA, PB) @ psi))) / 9.0
            total_win_prob += p_win_rc / 9.0
    print(f"  Min cell win probability across all 9 (r,c) = {min_cell_prob:.15f}")
    print(f"  Overall quantum win rate                    = {100.0 * total_win_prob:.12f}% (vs 88.8889% classical)")
    print(f"  If Bob measures the labelled observables      = {100.0 * labelled_win:.4f}% (5/9)")
    results.update(quantum=total_win_prob, quantum_min=min_cell_prob, labelled=labelled_win)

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
    print(f"  <chi_PM> = {exp_mixed:.12f} (exact 6.0 vs non-contextual classical ceiling 4.0)")
    classical_chi = max(
        sum(v[3 * k] * v[3 * k + 1] * v[3 * k + 2] + (-1 if k == 2 else 1) * v[k] * v[k + 3] * v[k + 6] for k in range(3))
        for v in itertools.product([1, -1], repeat=9))
    results.update(chi=exp_mixed, chi_classical=classical_chi)
    return results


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
    # Stabilizer octahedron: |x| + |y| + |z| <= 1. The noisy input (1 - p) T|+> + p (orthogonal state) has
    # Bloch vector (1 - 2p) (1, 1, 0)/sqrt(2), outside the octahedron iff (1 - 2p) sqrt(2) > 1.
    p_oct = 0.5 * (1.0 - 1.0 / np.sqrt(2.0))
    print(f"  Exact Bravyi-Kitaev 15-to-1 threshold p_c   = {p_c:.8f} ({100*p_c:.4f}%)")
    print(f"  Input enters the stabilizer octahedron at p = {p_oct:.8f} ({100*p_oct:.4f}%)")

    out = {"p_c": p_c, "p_oct": p_oct, "A3": odd_H[3], "rounds": []}
    p = 0.08
    copies = 1.0
    print(f"\n  3-Round Cubic Purification starting from p_0 = {p:.4f} (8.00% noise):")
    for rnd in range(1, 5):
        p_next, p_acc = bk_step(p)
        print(f"    Round {rnd}: p_out = {p_next:.4e}  (ratio p_out/(35 p^3) = {p_next/(35*p**3):.4f}, accept prob = {100*p_acc:.2f}%)")
        copies *= 15.0 / p_acc
        out["rounds"].append((p_next, p_acc, copies))
        p = p_next
    print(f"  Expected input copies per output after 3 rounds from 8%: {out['rounds'][2][2]:,.0f}")
    out["step"] = bk_step
    return out


PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : () => ({ addColorStop() {} }), set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, dataset: {}, textContent: '', value: '', width: 600, height: 400,
  classList: { toggle() {} }, getContext: () => ctx, getBoundingClientRect: () => ({ width: 600, height: 400 }),
  addEventListener() {}, appendChild() {}, setPointerCapture() {} });
const box = { window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0,
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root') } };
const end = src.lastIndexOf('})();');
const names = ['winProb', 'bobAsLabelled', 'buildTable', 'witness', 'bkStep'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x, out = { win: x.winProb, witness: x.witness() };
x.bobAsLabelled = true; x.buildTable(); out.labelled = x.winProb;
out.bk = [0.001, 0.05, 0.08, 0.14, 0.145, 0.2].map(p => { const r = x.bkStep(p); return [p, r.pOut, r.pAcc]; });
console.log(JSON.stringify(out));
"""


def check(a, d):
    assert a["commutator"] == 0 and a["product"] == 0
    assert a["classical"] == (0, 8)
    assert abs(a["quantum"] - 1) < 1e-12 and a["quantum_min"] > 1 - 1e-12
    assert abs(a["labelled"] - 5 / 9) < 1e-12
    assert abs(a["chi"] - 6) < 1e-12 and a["chi_classical"] == 4
    assert abs(d["p_c"] - 0.14148) < 1e-5 and d["A3"] == 35
    assert d["p_c"] < d["p_oct"] < 0.147                    # the window where this code fails but magic remains
    assert abs(d["rounds"][2][0] - 3.6e-9) < 1e-10

    page_path = Path(__file__).resolve().parent.parent / "labs" / "contextuality_magic_viz.html"
    page = page_path.read_text()
    for gone in ("BOUND MAGIC", "|T⟩ Magic", "fuels universal", "CLASSICALLY SIMULABLE", "VALID_PLUS"):
        assert gone not in page, gone
    assert "0.5 * (1 - 1 / Math.SQRT2)" in page
    node = shutil.which("node")
    if not node:
        print("node not found: page code not run")
        return
    got = json.loads(subprocess.run([node, "-e", PAGE_DRIVER, str(page_path)], capture_output=True, text=True, check=True).stdout)
    assert abs(got["win"] - a["quantum"]) < 1e-9 and abs(got["labelled"] - a["labelled"]) < 1e-9, got
    assert got["witness"] == {"quantum": 6, "classical": 4}, got["witness"]
    for p, p_out, p_acc in got["bk"]:
        want_out, want_acc = d["step"](p)
        assert abs(p_out - want_out) < 1e-9 and abs(p_acc - want_acc) < 1e-9, p
    print({"page_win": round(got["win"], 6), "page_labelled": round(got["labelled"], 6), "page_witness": got["witness"]})


if __name__ == "__main__":
    print("=" * 78)
    print("LAB #54: QUANTUM CONTEXTUALITY & BRAVYI-KITAEV MAGIC STATE DISTILLATION")
    print("=" * 78)
    square = verify_mermin_peres()
    distill = verify_magic_distillation()
    check(square, distill)
    print("Lab #54 checks passed")

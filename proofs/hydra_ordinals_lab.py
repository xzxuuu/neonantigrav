#!/usr/bin/env python3
"""
Lab #74 — Transfinite Ordinals (ω, ε₀), Kirby–Paris Hydra & Ramsey Theory
=========================================================================
Exact computational verification of unprovable arithmetic truths & unavoidable order:

  1. KIRBY-PARIS HYDRA GAME & CANTOR NORMAL FORM ORDINALS (< ε₀)
     - Exact recursive Cantor Normal Form (CNF) ordinal representation & total
       well-ordering comparison (<) below Gentzen's ordinal ε₀ = ω^ω^ω^...
     - Exact Hydra game engine: chopping any head at step n attaches n copies
       of the parent's remaining subtree to the grandparent.
     - Verifies STRICT ordinal descent ord(T_{n+1}) < ord(T_n) at EVERY chop
       across multiple Hydras (including the ω^ω chain Hydra and random-chop
       battles), proving guaranteed termination despite hyper-exponential regrowth!

  2. GOODSTEIN'S THEOREM (HEREDITARY BASE-b EXPLOSION vs ORDINAL DESCENT)
     - Exact hereditary base-b representation, base-bump (b -> b+1), and -1 step.
     - Complete verification of G(3) -> 0 in 5 steps, and step-by-step exact
       tracking of G(4) = 4, 26, 41, 60, 83, 109, ... alongside its strictly
       descending Cantor ordinal mirror ω^ω > ω²·2 + ω·2 + 2 > ...

  3. RAMSEY THEORY & VAN DER WAERDEN'S THEOREM (EXHAUSTIVE PROOFS)
     - Exact R(3, 3) = 6: exhaustive scan of all 2^10 = 1,024 colorings of K_5
       (exact 12 triangle-free C_5 witnesses) and all 2^15 = 32,768 colorings
       of K_6 (0 triangle-free; min monochromatic triangles = 2, Goodman's bound!).
     - Exact R(4, 4) >= 18 via Paley Graph P(17) (quadratic residues mod 17):
       exhaustive check of all C(17, 4) = 2,380 4-cliques yields 0 Gold K_4 and
       0 Cyan K_4 (the UNIQUE extremal Ramsey(4,4) witness!).
     - Exact Van der Waerden W(2, 3) = 9: exhaustive scan of all 2^8 = 256
       2-colorings of {1..8} (exact 6 3-AP-free witnesses) and all 2^9 = 512
       2-colorings of {1..9} (0 witnesses!).
"""

from functools import cmp_to_key
import itertools
import random


# =============================================================================
# 1. EXACT CANTOR NORMAL FORM ORDINALS (< epsilon_0) & KIRBY-PARIS HYDRA
# =============================================================================
# Represent an ordinal alpha < epsilon_0 as a tuple of exponents (e1, e2, ..., ek)
# in non-increasing order, denoting alpha = omega^{e1} + omega^{e2} + ... + omega^{ek}.
# Zero is represented as the empty tuple ().

def ord_cmp(a, b):
    """Exact well-ordering comparison for Cantor Normal Form ordinals < epsilon_0."""
    for ea, eb in zip(a, b):
        c = ord_cmp(ea, eb)
        if c != 0:
            return c
    if len(a) < len(b):
        return -1
    if len(a) > len(b):
        return 1
    return 0


def ord_lt(a, b):
    return ord_cmp(a, b) < 0


def ord_from_tree(tree):
    """Exact Kirby-Paris ordinal assignment: leaf [] -> 0, node [c1..ck] -> sum omega^{ord(ci)}."""
    exps = [ord_from_tree(c) for c in tree]
    exps.sort(key=cmp_to_key(ord_cmp), reverse=True)
    return tuple(exps)


def ord_to_str(alpha):
    if not alpha:
        return "0"
    # Group equal exponents
    groups = []
    for e in alpha:
        if groups and groups[-1][0] == e:
            groups[-1][1] += 1
        else:
            groups.append([e, 1])
    parts = []
    for e, mult in groups:
        if not e:  # omega^0 = 1
            parts.append(str(mult))
        elif e == ((),):  # omega^1 = omega
            parts.append("ω" if mult == 1 else f"ω·{mult}")
        else:
            es = ord_to_str(e)
            base = f"ω^({es})" if ("+" in es or "·" in es or "^" in es) else f"ω^{es}"
            parts.append(base if mult == 1 else f"{base}·{mult}")
    return " + ".join(parts)


def tree_size(tree):
    return 1 + sum(tree_size(c) for c in tree)


def find_leaves(tree, path=()):
    if not tree:
        return [path] if path else []
    out = []
    for i, c in enumerate(tree):
        out.extend(find_leaves(c, path + (i,)))
    return out


def clone_tree(tree):
    return [clone_tree(c) for c in tree]


def chop_hydra(tree, leaf_path, step_n):
    """
    Chop leaf at leaf_path on step_n (1-indexed).
    - If depth == 1 (parent is root): remove leaf.
    - If depth >= 2: remove leaf from parent, then append step_n copies of
      remaining parent subtree to grandparent!
    """
    t = clone_tree(tree)
    if len(leaf_path) == 1:
        t.pop(leaf_path[0])
        return t
    # Navigate to grandparent
    gp = t
    for idx in leaf_path[:-2]:
        gp = gp[idx]
    p_idx = leaf_path[-2]
    l_idx = leaf_path[-1]
    parent = gp[p_idx]
    parent.pop(l_idx)
    for _ in range(step_n):
        gp.append(clone_tree(parent))
    return t


def simulate_hydra(init_tree, strategy="leftmost", seed=74, max_steps=5000):
    rng = random.Random(seed)
    t = clone_tree(init_tree)
    o = ord_from_tree(t)
    start_ord_str = ord_to_str(o)
    max_nodes = tree_size(t)
    step = 0
    trace = [(0, tree_size(t), start_ord_str)]

    while t and step < max_steps:
        step += 1
        leaves = find_leaves(t)
        if strategy == "leftmost":
            target = leaves[0]
        elif strategy == "rightmost":
            target = leaves[-1]
        elif strategy == "deepest":
            target = max(leaves, key=len)
        else:
            target = rng.choice(leaves)
        t_next = chop_hydra(t, target, step)
        o_next = ord_from_tree(t_next)
        # FUNDAMENTAL THEOREM: EVERY chop strictly decreases the Cantor ordinal < epsilon_0!
        assert ord_lt(o_next, o), f"Ordinal failed to decrease at step {step}: {ord_to_str(o)} -> {ord_to_str(o_next)}"
        t, o = t_next, o_next
        sz = tree_size(t)
        if sz > max_nodes:
            max_nodes = sz
        if step <= 8 or not t:
            trace.append((step, sz, ord_to_str(o)))

    assert not t and o == (), f"Hydra did not terminate within {max_steps} steps"
    return {
        "start_ord": start_ord_str,
        "steps": step,
        "max_nodes": max_nodes,
        "trace": trace,
    }


def verify_hydras():
    # H1: [ [ [] ] ] -> depth-2 chain -> ord = omega
    h_w = simulate_hydra([[[]]], strategy="leftmost")
    # H2: [ [ [], [] ] ] -> ord = omega^2
    h_w2 = simulate_hydra([[[], []]], strategy="leftmost")
    # H3: [ [ [ [] ] ] ] -> depth-3 chain -> ord = omega^omega!
    h_ww_left = simulate_hydra([[[[]]]], strategy="leftmost")
    h_ww_rand = simulate_hydra([[[[]]]], strategy="random", seed=74)
    assert h_w["start_ord"] == "ω" and h_w["steps"] == 3
    assert h_w2["start_ord"] == "ω^2"
    assert h_ww_left["start_ord"] == "ω^ω"
    assert h_ww_rand["start_ord"] == "ω^ω"
    return {"h_w": h_w, "h_w2": h_w2, "h_ww_left": h_ww_left, "h_ww_rand": h_ww_rand}


# =============================================================================
# 2. GOODSTEIN'S THEOREM (HEREDITARY BASE-b + PARALLEL ORDINAL MIRROR)
# =============================================================================

def to_hereditary(n, base):
    """Return list of (exp_hered, coeff) sorted by descending exponent."""
    if n == 0:
        return []
    terms = []
    e = 0
    while n > 0:
        r = n % base
        if r > 0:
            terms.append((to_hereditary(e, base) if e > 0 else [], r))
        n //= base
        e += 1
    terms.reverse()
    return terms


def eval_hereditary(terms, base):
    total = 0
    for exp_h, coeff in terms:
        e_val = eval_hereditary(exp_h, base) if exp_h else 0
        total += coeff * (base ** e_val)
    return total


def hered_to_ord(terms):
    """Replace base b by omega everywhere -> exact Cantor Normal Form ordinal < epsilon_0!"""
    out = []
    for exp_h, coeff in terms:
        eo = hered_to_ord(exp_h) if exp_h else ()
        for _ in range(coeff):
            out.append(eo)
    out.sort(key=cmp_to_key(ord_cmp), reverse=True)
    return tuple(out)


def verify_goodstein():
    # G(3) completes to 0 in 5 exact steps
    n, b = 3, 2
    g3_vals = [n]
    prev_ord = hered_to_ord(to_hereditary(n, b))
    while n > 0:
        h = to_hereditary(n, b)
        b += 1
        n = eval_hereditary(h, b) - 1
        cur_ord = hered_to_ord(to_hereditary(n, b))
        assert ord_lt(cur_ord, prev_ord)
        prev_ord = cur_ord
        g3_vals.append(n)
    assert g3_vals == [3, 3, 3, 2, 1, 0]

    # G(4): trace first 20 exact steps — values explode while parallel ordinal strictly drops!
    n, b = 4, 2
    g4_trace = []
    prev_ord = hered_to_ord(to_hereditary(n, b))
    g4_trace.append((0, b, n, ord_to_str(prev_ord)))
    for step in range(1, 21):
        h = to_hereditary(n, b)
        b += 1
        n = eval_hereditary(h, b) - 1
        cur_ord = hered_to_ord(to_hereditary(n, b))
        assert ord_lt(cur_ord, prev_ord), f"Goodstein ordinal failed to drop at step {step}"
        prev_ord = cur_ord
        g4_trace.append((step, b, n, ord_to_str(cur_ord)))
    assert g4_trace[1][2] == 26 and g4_trace[2][2] == 41 and g4_trace[3][2] == 60
    return {"g3_vals": g3_vals, "g4_trace": g4_trace}


# =============================================================================
# 3. RAMSEY THEORY R(3,3)=6, PALEY-17 R(4,4)>=18 & VAN DER WAERDEN W(2,3)=9
# =============================================================================

def count_k3_free_colorings(n):
    edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    edge_idx = {e: k for k, e in enumerate(edges)}
    tris = [
        (edge_idx[(i, j)], edge_idx[(j, k)], edge_idx[(i, k)])
        for i in range(n) for j in range(i + 1, n) for k in range(j + 1, n)
    ]
    total = 1 << len(edges)
    free_cnt = 0
    min_tris = len(tris)
    for mask in range(total):
        t_cnt = 0
        for a, b, c in tris:
            ba = (mask >> a) & 1
            bb = (mask >> b) & 1
            bc = (mask >> c) & 1
            if ba == bb == bc:
                t_cnt += 1
        if t_cnt == 0:
            free_cnt += 1
        if t_cnt < min_tris:
            min_tris = t_cnt
    return total, free_cnt, min_tris


def verify_paley_17():
    """Exact quadratic-residue Paley graph P(17) witnessing R(4, 4) >= 18."""
    qr = {(x * x) % 17 for x in range(1, 17)}
    assert qr == {1, 2, 4, 8, 9, 13, 15, 16}
    gold_k4 = 0
    cyan_k4 = 0
    total_quads = 0
    for quad in itertools.combinations(range(17), 4):
        total_quads += 1
        colors = {((b - a) % 17) in qr for a, b in itertools.combinations(quad, 2)}
        if colors == {True}:
            gold_k4 += 1
        elif colors == {False}:
            cyan_k4 += 1
    assert total_quads == 2380 and gold_k4 == 0 and cyan_k4 == 0
    return {"qr": sorted(qr), "total_quads": total_quads, "gold_k4": gold_k4, "cyan_k4": cyan_k4}


def count_vdw_3ap_free(n):
    """Exact exhaustive check of all 2^n 2-colorings of {1..n} for monochromatic 3-APs."""
    aps = [(a, a + d, a + 2 * d) for a in range(n) for d in range(1, n) if a + 2 * d < n]
    total = 1 << n
    free_cnt = 0
    witness = None
    for mask in range(total):
        ok = True
        for a, b, c in aps:
            ba = (mask >> a) & 1
            bb = (mask >> b) & 1
            bc = (mask >> c) & 1
            if ba == bb == bc:
                ok = False
                break
        if ok:
            free_cnt += 1
            if witness is None:
                witness = "".join("G" if (mask >> i) & 1 else "C" for i in range(n))
    return total, free_cnt, witness


def verify_ramsey_and_vdw():
    k5_tot, k5_free, k5_min = count_k3_free_colorings(5)
    k6_tot, k6_free, k6_min = count_k3_free_colorings(6)
    assert k5_tot == 1024 and k5_free == 12 and k5_min == 0
    assert k6_tot == 32768 and k6_free == 0 and k6_min == 2  # Exact Goodman's bound = 2!

    p17 = verify_paley_17()

    v8_tot, v8_free, v8_wit = count_vdw_3ap_free(8)
    v9_tot, v9_free, _ = count_vdw_3ap_free(9)
    assert v8_tot == 256 and v8_free == 6
    assert v9_tot == 512 and v9_free == 0

    return {
        "k5": (k5_tot, k5_free, k5_min),
        "k6": (k6_tot, k6_free, k6_min),
        "paley17": p17,
        "vdw8": (v8_tot, v8_free, v8_wit),
        "vdw9": (v9_tot, v9_free),
    }


def main():
    print("=" * 74)
    print("LAB #74 — TRANSFINITE ORDINALS (ω, ε₀), KIRBY–PARIS HYDRA & RAMSEY THEORY")
    print("=" * 74)

    hy = verify_hydras()
    print("\n[1] Kirby-Paris Hydra Battles (STRICT Ordinal Descent < ε₀ at Every Chop):")
    for key, label in [("h_w", "Chain ω"), ("h_w2", "Hydra ω²"), ("h_ww_left", "Hydra ω^ω (Leftmost)"), ("h_ww_rand", "Hydra ω^ω (Random)")]:
        r = hy[key]
        print(f"    {label:22s}: start={r['start_ord']:5s} -> SLAIN in {r['steps']:3d} chops (peak {r['max_nodes']:3d} nodes)")
    print("    ω^ω early trace     :", " -> ".join(f"{o}({sz}n)" for _, sz, o in hy["h_ww_left"]["trace"][:5]))

    gd = verify_goodstein()
    print("\n[2] Goodstein Sequences & Parallel Cantor Ordinal Descent:")
    print(f"    G(3) exact sequence = {gd['g3_vals']} (hits 0 in 5 steps)")
    print(f"    G(4) explosion      = {[x[2] for x in gd['g4_trace'][:8]]} ... step 20 = {gd['g4_trace'][-1][2]:,}")
    print(f"    G(4) ordinal mirror = {gd['g4_trace'][0][3]} -> {gd['g4_trace'][1][3]} -> {gd['g4_trace'][2][3]} -> {gd['g4_trace'][-1][3]}")

    rm = verify_ramsey_and_vdw()
    print("\n[3] Ramsey Theory & Van der Waerden (Exhaustive Proofs):")
    print(f"    R(3,3) on K_5       = {rm['k5'][1]:2d} / {rm['k5'][0]:,} K3-free colorings (pentagon C_5 witnesses)")
    print(f"    R(3,3) on K_6       = {rm['k6'][1]:2d} / {rm['k6'][0]:,} K3-free colorings -> R(3,3) = 6 (Goodman min = {rm['k6'][2]} triangles!)")
    print(f"    Paley P(17) R(4,4)  = {rm['paley17']['gold_k4']} Gold K4 & {rm['paley17']['cyan_k4']} Cyan K4 across all {rm['paley17']['total_quads']:,} 4-subsets -> R(4,4) >= 18!")
    print(f"    Van der Waerden 3AP = {rm['vdw8'][1]}/{rm['vdw8'][0]} free at N=8 (witness: {rm['vdw8'][2]}), {rm['vdw9'][1]}/{rm['vdw9'][0]} at N=9 -> W(2,3) = 9!")

    print("\nALL LAB #74 ORDINAL, HYDRA, GOODSTEIN & RAMSEY CHECKS PASSED ✓")


if __name__ == "__main__":
    main()

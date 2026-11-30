#!/usr/bin/env python3
"""
Lab #72 — Category Theory, String Diagrams & The Yoneda Lemma
=============================================================
Exact computational & algebraic verification of the unifying roof of modern mathematics:

  1. THE YONEDA LEMMA (EXHAUSTIVE BRUTE-FORCE VERIFICATION)
     Nat(Hom(A, -), F)  ≅  F(A)
     - Non-thin 4-object category C4 (11 morphisms including parallel arrows h != p)
       and functor F: C4 -> Set: brute-force search all 324 function tuples
       (alpha_A, alpha_B, alpha_C, alpha_D) and verify EXACTLY |F(A)| = 3 survive
       all 11 naturality squares, matching Phi(alpha)=alpha_A(id_A) & Psi(x)_X(m)=F(m)(x).
     - Cayley's Theorem as a 1-line corollary of Yoneda on the 1-object groupoid BZ3:
       out of all 3^3 = 27 maps Z3 -> Z3, EXACTLY 3 are natural transformations
       Nat(y(*), y(*)), recovering the regular embedding Z3 -> S3.

  2. MONOIDAL STRING DIAGRAMS IN FdVect_C (TOPOLOGY = ALGEBRA)
     - Interchange Law: (g1 o f1) (x) (g2 o f2) = (g1 (x) g2) o (f1 (x) f2)
     - Snake / Zig-Zag Yanking Equations: (eps (x) I)(I (x) eta) = I_d
       + The snake identity is one outcome (probability 1/4) of the teleportation protocol
     - Yang-Baxter Equation (Reidemeister III):
       (R (x) I)(I (x) R)(R (x) I) = (I (x) R)(R (x) I)(I (x) R)
       for both Kauffman-Jones Temperley-Lieb R(A) (all A in C*) and unitary Bell braid R_B!
     - Trace = Closed Loop (⊙): eps o (f (x) I) o eta = Tr(f), loop(I_d) = d.

  3. ADJUNCTIONS (L -| R) & MONADS (T = R o L)
     - Tensor-Hom Currying Adjunction (- (x) V) -| Hom(V, -):
       exact verification of both Triangle Identities (eps L)(L eta) = id_L,
       (R eps)(eta R) = id_R, and natural bijection Hom(U (x) V, W) ≅ Hom(U, Hom(V, W)).
     - Free-Forgetful List Monad (T = List, eta(x)=[x], mu=flatten):
       exact verification of associativity mu o T(mu) = mu o mu_T and both unit laws.
     - Galois Connection (Poset Adjunction) ceil(./k) -| (. * k):
       exhaustive verification of ceil(m/k) <= n <=> m <= k*n across 61,206 pairs
       plus induced closure monad T(m) = k * ceil(m/k) idempotence T(T(m)) = T(m).
"""

import json
import shutil
import subprocess
from pathlib import Path
import itertools
import math
import random
import numpy as np


# =============================================================================
# 1. EXACT YONEDA LEMMA & CAYLEY COROLLARY
# =============================================================================

def verify_yoneda_c4():
    """
    Finite non-thin category C4:
      Objects: A, B, C, D
      Morphisms (11 total):
        id_A: A->A, id_B: B->B, id_C: C->C, id_D: D->D
        f: A->B, g: A->C
        h: B->D, p: B->D (parallel, h != p!), k: C->D
        d1 = h o f = k o g : A->D
        d2 = p o f         : A->D  (parallel to d1!)
    """
    objs = ["A", "B", "C", "D"]
    # morphism -> (dom, cod)
    morphs = {
        "idA": ("A", "A"), "idB": ("B", "B"), "idC": ("C", "C"), "idD": ("D", "D"),
        "f": ("A", "B"), "g": ("A", "C"),
        "h": ("B", "D"), "p": ("B", "D"), "k": ("C", "D"),
        "d1": ("A", "D"), "d2": ("A", "D"),
    }

    # Exact composition table comp(m2, m1) = m2 o m1 when dom(m2) == cod(m1)
    comp = {}
    for m, (dom, cod) in morphs.items():
        comp[(f"id{cod}", m)] = m
        comp[(m, f"id{dom}")] = m
    comp[("h", "f")] = "d1"
    comp[("k", "g")] = "d1"
    comp[("p", "f")] = "d2"

    # Verify category axioms: total composable pairs & associativity
    for m1, (d1, c1) in morphs.items():
        for m2, (d2, c2) in morphs.items():
            if c1 == d2:
                assert (m2, m1) in comp, f"Missing composite {m2} o {m1}"
                mc = comp[(m2, m1)]
                assert morphs[mc] == (d1, c2)
                for m3, (d3, c3) in morphs.items():
                    if c2 == d3:
                        lhs = comp[(m3, comp[(m2, m1)])]
                        rhs = comp[(comp[(m3, m2)], m1)]
                        assert lhs == rhs, f"Associativity failed: {m3}o({m2}o{m1})"

    # Concrete functor F: C4 -> Set
    F_obj = {
        "A": [0, 1, 2],
        "B": [0, 1, 2, 3],
        "C": [0, 1, 2],
        "D": [0, 1, 2],
    }
    F_mor = {
        "idA": {0: 0, 1: 1, 2: 2},
        "idB": {0: 0, 1: 1, 2: 2, 3: 3},
        "idC": {0: 0, 1: 1, 2: 2},
        "idD": {0: 0, 1: 1, 2: 2},
        "f":   {0: 1, 1: 2, 2: 0},
        "g":   {0: 2, 1: 0, 2: 1},
        "h":   {0: 0, 1: 1, 2: 2, 3: 1},
        "k":   {0: 2, 1: 0, 2: 1},
        "p":   {0: 2, 1: 0, 2: 1, 3: 2},
        "d1":  {0: 1, 1: 2, 2: 0},
        "d2":  {0: 0, 1: 1, 2: 2},
    }

    # Verify F is a valid functor: F(id)=id and F(m2 o m1) = F(m2) o F(m1)
    for (m2, m1), m21 in comp.items():
        dom = morphs[m1][0]
        for x in F_obj[dom]:
            assert F_mor[m21][x] == F_mor[m2][F_mor[m1][x]], f"Functor law failed on {m2} o {m1}"

    # Representable functor Hom(A, -)
    homA = {X: [m for m, (dom, cod) in morphs.items() if dom == "A" and cod == X] for X in objs}
    # Brute-force enumerate ALL families of functions alpha_X: Hom(A, X) -> F(X)
    all_maps_per_obj = {}
    for X in objs:
        dom_list = homA[X]
        cod_list = F_obj[X]
        all_maps_per_obj[X] = [
            dict(zip(dom_list, vals))
            for vals in itertools.product(cod_list, repeat=len(dom_list))
        ]

    total_candidates = math.prod(len(all_maps_per_obj[X]) for X in objs)
    natural_transforms = []

    for combo in itertools.product(*(all_maps_per_obj[X] for X in objs)):
        alpha = dict(zip(objs, combo))
        is_nat = True
        for m, (X, Y) in morphs.items():
            for u in homA[X]:
                lhs = F_mor[m][alpha[X][u]]
                rhs = alpha[Y][comp[(m, u)]]
                if lhs != rhs:
                    is_nat = False
                    break
            if not is_nat:
                break
        if is_nat:
            natural_transforms.append(alpha)

    # Verify Yoneda bijection Phi(alpha) = alpha_A(idA) and Psi(x)_X(u) = F(u)(x)
    assert len(natural_transforms) == len(F_obj["A"]), (
        f"Yoneda failed: |Nat|={len(natural_transforms)} vs |F(A)|={len(F_obj['A'])}"
    )
    seeds_found = sorted(alpha["A"]["idA"] for alpha in natural_transforms)
    assert seeds_found == F_obj["A"]

    for alpha in natural_transforms:
        x = alpha["A"]["idA"]
        for X in objs:
            for u in homA[X]:
                assert alpha[X][u] == F_mor[u][x], "Psi(Phi(alpha)) != alpha"

    return {
        "n_objs": len(objs),
        "n_morphs": len(morphs),
        "homA_sizes": {X: len(homA[X]) for X in objs},
        "total_candidates": total_candidates,
        "n_natural": len(natural_transforms),
        "size_FA": len(F_obj["A"]),
        "natural_transforms": natural_transforms,
    }


def verify_yoneda_cayley_z3():
    """
    Delooping category BZ3: 1 object '*', morphisms {0, 1, 2} under addition mod 3.
    Yoneda: Nat(Hom(*,-), Hom(*,-)) ≅ Hom(*,*) = Z3, embedding Z3 -> S3 (Cayley's Theorem!).
    """
    G = [0, 1, 2]
    # All 3^3 = 27 maps alpha: Z3 -> Z3
    # Naturality for every morphism g in Z3 and every u in Z3:
    #   (g + alpha(u)) mod 3 == alpha((g + u) mod 3)
    # Wait: in covariant Hom(*,-), action of g on u is post-composition g + u.
    # Naturality: g + alpha(u) == alpha(g + u) for all g, u -> alpha(g) = g + alpha(0)!
    natural = []
    for vals in itertools.product(G, repeat=3):
        alpha = dict(zip(G, vals))
        if all((g + alpha[u]) % 3 == alpha[(g + u) % 3] for g in G for u in G):
            natural.append(alpha)
    assert len(natural) == 3
    # Every natural transformation is a bijection (permutation in S3), proving Cayley's Theorem
    for alpha in natural:
        assert sorted(alpha.values()) == G
    return {"total_maps": 27, "n_natural": len(natural), "perms": natural}


# =============================================================================
# 2. MONOIDAL STRING DIAGRAMS IN FdVect_C
# =============================================================================

def verify_string_diagrams():
    rng = np.random.default_rng(72)

    # 2a. Interchange Law: (g1 o f1) (x) (g2 o f2) == (g1 (x) g2) o (f1 (x) f2)
    f1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    g1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    f2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    g2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    lhs_inter = np.kron(g1 @ f1, g2 @ f2)
    rhs_inter = np.kron(g1, g2) @ np.kron(f1, f2)
    err_inter = float(np.linalg.norm(lhs_inter - rhs_inter))
    assert err_inter < 1e-13

    # 2b. Snake / Zig-Zag Yanking Equations on C^d (d = 2, 3)
    snake_errs = {}
    for d in (2, 3):
        I_d = np.eye(d, dtype=complex)
        # Cup eta: C -> C^d (x) C^d, Cap eps: C^d (x) C^d -> C
        eta = np.zeros((d * d, 1), dtype=complex)
        for i in range(d):
            eta[i * d + i, 0] = 1.0
        eps = eta.T  # transpose (no conjugate needed for real basis)
        left_snake = np.kron(eps, I_d) @ np.kron(I_d, eta)
        right_snake = np.kron(I_d, eps) @ np.kron(eta, I_d)
        eL = float(np.linalg.norm(left_snake - I_d))
        eR = float(np.linalg.norm(right_snake - I_d))
        assert eL < 1e-14 and eR < 1e-14
        snake_errs[d] = max(eL, eR)

    # 2c. Quantum Teleportation = Topological Snake Yanking!
    # Apply unitary U on qubit 1, prepare Bell pair |Phi+> = eta/sqrt(2) on (2,3),
    # project (1,2) onto <Phi+| = eps/sqrt(2) -> output on wire 3 is (1/2) U |psi> (normalized = U|psi>)
    theta, phi = 1.17, 0.63
    U = np.array([
        [np.cos(theta), -np.exp(1j * phi) * np.sin(theta)],
        [np.exp(-1j * phi) * np.sin(theta), np.cos(theta)],
    ], dtype=complex)
    psi = np.array([[0.6], [0.8j]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    eta2 = np.array([[1], [0], [0], [1]], dtype=complex) / np.sqrt(2)
    eps2 = eta2.T.conj()
    # Diagram: (eps2 (x) I2) o (U (x) I2 (x) I2) o (|psi> (x) eta2)
    # = (1/2) U |psi> (exact post-selected Bell-00 branch; 4 Bell outcomes differ only by Pauli correction!)
    out_wire3 = np.kron(eps2, I2) @ np.kron(U, np.eye(4)) @ np.kron(psi, eta2)
    out_norm = out_wire3 / np.linalg.norm(out_wire3)
    target = U @ psi
    teleport_fidelity = float(abs((target.conj().T @ out_norm)[0, 0]) ** 2)
    assert abs(teleport_fidelity - 1.0) < 1e-14

    # 2d. Yang-Baxter Equation (Reidemeister III) on C^2 (x) C^2 (x) C^2 (8x8 matrices!)
    # (i) Kauffman-Jones Temperley-Lieb R(A) = A I4 + A^-1 E(A) at A = exp(i * pi / 5) (Fibonacci/Jones!)
    A = np.exp(1j * np.pi / 5)
    q = -A * A  # q = -A^2 so E^2 = -(A^2 + A^-2) E = (q + q^-1) E
    E_tl = np.array([
        [0, 0, 0, 0],
        [0, q, -1, 0],
        [0, -1, 1 / q, 0],
        [0, 0, 0, 0],
    ], dtype=complex)
    # Check Temperley-Lieb algebra relation E^2 = delta * E, delta = -A^2 - A^-2
    delta = -(A * A + 1 / (A * A))
    err_tl = float(np.linalg.norm(E_tl @ E_tl - delta * E_tl))
    assert err_tl < 1e-13

    R_jones = A * np.eye(4, dtype=complex) + (1 / A) * E_tl
    R12 = np.kron(R_jones, I2)
    R23 = np.kron(I2, R_jones)
    err_ybe_jones = float(np.linalg.norm(R12 @ R23 @ R12 - R23 @ R12 @ R23))
    assert err_ybe_jones < 1e-13

    # (ii) Unitary Bell-Basis Braid Gate R_B = (1/sqrt(2)) (I4 + i * X_anti) where X_anti flips |00><->|11|, |01><->|10|
    # Wait: let's verify the famous Kauffman-Lomonaco unitary braid matrix:
    # M = [[0,0,0,1],[0,0,1,0],[0,1,0,0],[1,0,0,0]]? No, M = [[0,0,0,-1],[0,0,1,0],[0,1,0,0],[-1,0,0,0]]!
    # Check: (1/sqrt(2)) * [[1,0,0,1],[0,1,-1,0],[0,1,1,0],[-1,0,0,1]] (exact unitary Yang-Baxter solution!)
    R_bell = np.array([
        [1, 0, 0, 1],
        [0, 1, -1, 0],
        [0, 1, 1, 0],
        [-1, 0, 0, 1],
    ], dtype=complex) / np.sqrt(2)
    err_unitary = float(np.linalg.norm(R_bell.conj().T @ R_bell - np.eye(4)))
    RB12 = np.kron(R_bell, I2)
    RB23 = np.kron(I2, R_bell)
    err_ybe_bell = float(np.linalg.norm(RB12 @ RB23 @ RB12 - RB23 @ RB12 @ RB23))
    assert err_unitary < 1e-14 and err_ybe_bell < 1e-14

    # 2e. Trace = Closed Loop (⊙): eps o (f (x) I) o eta == Tr(f)
    f_tr = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    I3 = np.eye(3, dtype=complex)
    eta3 = np.zeros((9, 1), dtype=complex)
    for i in range(3):
        eta3[i * 3 + i, 0] = 1.0
    eps3 = eta3.T
    loop_val = complex((eps3 @ np.kron(f_tr, I3) @ eta3)[0, 0])
    tr_val = complex(np.trace(f_tr))
    err_trace = abs(loop_val - tr_val)
    loop_dim = float(np.real((eps3 @ eta3)[0, 0]))
    assert err_trace < 1e-13 and abs(loop_dim - 3.0) < 1e-14

    return {
        "err_interchange": err_inter,
        "snake_errs": snake_errs,
        "teleport_fidelity": teleport_fidelity,
        "delta_jones": float(np.real(delta)),
        "err_ybe_jones": err_ybe_jones,
        "err_ybe_bell": err_ybe_bell,
        "err_unitary_bell": err_unitary,
        "err_trace": err_trace,
        "loop_dim": loop_dim,
    }


# =============================================================================
# 3. ADJUNCTIONS (L -| R) & MONADS (T = R o L)
# =============================================================================

def verify_adjunctions_and_monads():
    rng = np.random.default_rng(720)

    # 3a. Tensor-Hom Currying Adjunction: (- (x) V) -| Hom(V, -) on FdVect
    # Identify Hom(V, X) ≅ V* (x) X ≅ R^(dV * dX) (row-major matrix entries).
    dU, dV, dW = 2, 3, 2

    # Unit eta_U: U -> Hom(V, U (x) V) sends u |-> (v |-> u (x) v)
    # Represented as a (dV * dU * dV) x dU matrix:
    # For basis u_a, output tensor index (b_out, a_out, b_in) = delta_{a_out, a} * delta_{b_out, b_in}
    # Let's keep explicit coordinate ordering:
    #   L(X) = X (x) V   indexed (x, v)    size dX * dV
    #   R(Y) = Hom(V, Y) indexed (y, v)    size dY * dV  (matrix Y x V)
    def unit_eta(dX):
        # X -> R(L(X)) = Hom(V, X (x) V), codomain indexed ((x', v'), v)
        M = np.zeros((dX * dV * dV, dX))
        for x in range(dX):
            for v in range(dV):
                row = (x * dV + v) * dV + v
                M[row, x] = 1.0
        return M

    def counit_eps(dY):
        # L(R(Y)) = Hom(V, Y) (x) V -> Y, domain indexed ((y, v_in), v_eval)
        M = np.zeros((dY, dY * dV * dV))
        for y in range(dY):
            for v in range(dV):
                col = (y * dV + v) * dV + v
                M[y, col] = 1.0
        return M

    # Triangle Identity 1: (eps_{L(U)}) o L(eta_U) == id_{L(U)}
    # L(eta_U) = eta_U (x) I_V : U (x) V -> R(L(U)) (x) V
    L_eta = np.kron(unit_eta(dU), np.eye(dV))
    eps_LU = counit_eps(dU * dV)
    tri1 = eps_LU @ L_eta
    err_tri1 = float(np.linalg.norm(tri1 - np.eye(dU * dV)))

    # Triangle Identity 2: R(eps_W) o eta_{R(W)} == id_{R(W)}
    # R(f) for f: A -> B acts on Hom(V, A) -> Hom(V, B) as (f (x) I_V) in (y, v) indexing!
    R_eps = np.kron(counit_eps(dW), np.eye(dV))
    eta_RW = unit_eta(dW * dV)
    tri2 = R_eps @ eta_RW
    err_tri2 = float(np.linalg.norm(tri2 - np.eye(dW * dV)))
    assert err_tri1 < 1e-14 and err_tri2 < 1e-14

    # Currying isomorphism: Hom(U (x) V, W) ≅ Hom(U, Hom(V, W))
    F_mat = rng.normal(size=(dW, dU * dV))  # f: U (x) V -> W
    # Curry(f) = R(f) o eta_U : U -> Hom(V, W)
    curried = np.kron(F_mat, np.eye(dV)) @ unit_eta(dU)  # shape (dW*dV, dU)
    # Uncurry(g) = eps_W o L(g) : U (x) V -> W
    uncurried = counit_eps(dW) @ np.kron(curried, np.eye(dV))
    err_curry = float(np.linalg.norm(uncurried - F_mat))
    assert err_curry < 1e-14

    # 3b. Free-Forgetful List Monad: eta(x)=[x], mu=flatten
    def eta_list(x):
        return [x]

    def mu_list(xss):
        out = []
        for xs in xss:
            out.extend(xs)
        return out

    def T_map(fn, xs):
        return [fn(x) for x in xs]

    py_rng = random.Random(72)
    n_list_tests = 100
    for _ in range(n_list_tests):
        # Random 3-level nested list T(T(T(X)))
        t3 = [
            [[py_rng.randint(1, 9) for _ in range(py_rng.randint(0, 3))]
             for _ in range(py_rng.randint(0, 3))]
            for _ in range(py_rng.randint(0, 3))
        ]
        # Associativity: mu o T(mu) == mu o mu_T
        assert mu_list(T_map(mu_list, t3)) == mu_list(mu_list(t3))
        # Unit laws on 1-level list xs
        xs = [py_rng.randint(1, 9) for _ in range(py_rng.randint(0, 5))]
        assert mu_list(T_map(eta_list, xs)) == xs
        assert mu_list(eta_list(xs)) == xs

    # 3c. Galois Connection (Poset Adjunction): ceil(m / k) <= n  <=>  m <= k * n
    galois_checks = 0
    closure_checks = 0
    for k in range(2, 8):
        for m in range(-50, 51):
            # Induced closure monad T(m) = R(L(m)) = k * ceil(m / k)
            Tm = k * math.ceil(m / k)
            TTm = k * math.ceil(Tm / k)
            assert m <= Tm and TTm == Tm  # inflationary + idempotent
            closure_checks += 1
            for n in range(-50, 51):
                lhs = (math.ceil(m / k) <= n)
                rhs = (m <= k * n)
                assert lhs == rhs
                galois_checks += 1

    return {
        "err_tri1": err_tri1,
        "err_tri2": err_tri2,
        "err_curry": err_curry,
        "n_list_tests": n_list_tests,
        "galois_checks": galois_checks,
        "closure_checks": closure_checks,
    }


PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : p === 'createImageData' ? (w, h) => ({ data: new Uint8ClampedArray(4 * w * h) })
  : () => ({ addColorStop() {} }), set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, dataset: {}, textContent: '', innerHTML: '', value: '', width: 600, height: 400,
  classList: { toggle() {}, add() {}, remove() {} }, getContext: () => ctx, getBoundingClientRect: () => ({ left: 0, top: 0, width: 600, height: 400 }),
  addEventListener() {}, appendChild() {}, setPointerCapture() {}, getAttribute: () => null, setAttribute() {} });
for (const m of html.matchAll(/<input[^>]*>/g)) { const i = m[0].match(/id="([^"]+)"/), v = m[0].match(/value="([^"]*)"/); if (i && v) el(i[1]).value = v[1]; }
let seed = 4242;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root') } };
const end = src.lastIndexOf('})();');
const names = ['countNatural', 'CAT_C4', 'CAT_BZ3', 'adjunctionErrors', 'listUnitLaws', 'adjMul', 'adjEye', 'adjKron', 'evalMat', 'unitMat', 'adjDist'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const adj = x.adjunctionErrors([1, 2, -3, 4, 0.5, -1, 2, 2, 0, 1, -2, 3]);
const wrong = x.unitMat(2).map(r => r.slice().reverse());
const broken = x.adjDist(x.adjMul(x.evalMat(6), x.adjKron(wrong, x.adjEye(3))), x.adjEye(6));
console.log(JSON.stringify({ c4: x.countNatural(x.CAT_C4), bz3: x.countNatural(x.CAT_BZ3), adj, adjBroken: broken,
  unit: x.listUnitLaws([[1, 2], [3], []]) }));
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
    print("\n" + "=" * 78)
    print("THE PAGE'S OWN CODE")
    print("=" * 78)
    html, page = run_page("category_yoneda_viz.html")
    for gone in ["321 of 324", "fidelity = 1.000000", "0.00e+00", "Eckmann–Hilton", "stay invariant", ">id_T ✓<"]:
        assert gone not in html, gone
    assert 'id="labAbout"' in html
    if page is None:
        return
    assert page["c4"] == {"natural": 3, "total": 324} and page["bz3"] == {"natural": 3, "total": 27}, page
    assert max(page["adj"].values()) < 1e-12
    assert page["adjBroken"] > 0.5  # a wrong unit must fail the first triangle
    assert page["unit"] == {"left": True, "right": True}
    print(f"  page counts natural families: C4 {page['c4']['natural']}/{page['c4']['total']}, "
          f"Z3 {page['bz3']['natural']}/{page['bz3']['total']}; triangle errors {page['adj']['tri1']:.1e}, {page['adj']['tri2']:.1e}")


def main():
    print("=" * 74)
    print("LAB #72 — CATEGORY THEORY, STRING DIAGRAMS & THE YONEDA LEMMA")
    print("=" * 74)

    y4 = verify_yoneda_c4()
    print(f"\n[1a] Yoneda Lemma on non-thin 4-object category C4 ({y4['n_morphs']} morphisms):")
    print(f"     Hom(A, -) sizes     = {y4['homA_sizes']}")
    print(f"     Exhaustive search   = {y4['total_candidates']:,} candidate function families")
    print(f"     Surviving Nat Trans = {y4['n_natural']}  ==  |F(A)| = {y4['size_FA']}  (EXACT BIJECTION!)")

    yc = verify_yoneda_cayley_z3()
    print(f"\n[1b] Yoneda Corollary -> Cayley's Theorem on BZ3:")
    print(f"     Exhaustive maps     = {yc['total_maps']}  ->  {yc['n_natural']} natural transformations (Z3 ↪ S3)")

    sd = verify_string_diagrams()
    print(f"\n[2]  Monoidal String Diagrams in FdVect_C (Topology = Algebra):")
    print(f"     Interchange Law err = {sd['err_interchange']:.2e}")
    print(f"     Snake Yanking errs  = d=2: {sd['snake_errs'][2]:.2e}, d=3: {sd['snake_errs'][3]:.2e}")
    print(f"     Teleport Fidelity   = {sd['teleport_fidelity']:.15f} (snake yanking!)")
    print(f"     Yang-Baxter (Jones) = {sd['err_ybe_jones']:.2e}  (A=e^(i*pi/5), delta={sd['delta_jones']:.6f})")
    print(f"     Yang-Baxter (Bell)  = {sd['err_ybe_bell']:.2e}  (unitarity err={sd['err_unitary_bell']:.2e})")
    print(f"     Trace Loop (⊙) err  = {sd['err_trace']:.2e}  (empty loop dim={sd['loop_dim']:.1f})")

    am = verify_adjunctions_and_monads()
    print(f"\n[3]  Adjunctions (L -| R) & Monads (T = R o L):")
    print(f"     Currying Triangle 1 = {am['err_tri1']:.2e}  ((eps L)(L eta) = id_L)")
    print(f"     Currying Triangle 2 = {am['err_tri2']:.2e}  ((R eps)(eta R) = id_R)")
    print(f"     Uncurry(Curry(f))   = {am['err_curry']:.2e}")
    print(f"     List Monad tests    = {am['n_list_tests']}/{am['n_list_tests']} (assoc + left/right unit)")
    print(f"     Galois Adjunction   = {am['galois_checks']:,}/{am['galois_checks']:,} exact (ceil(m/k)<=n <=> m<=kn)")
    print(f"     Closure Idempotence = {am['closure_checks']:,}/{am['closure_checks']:,} exact (T(T(m)) = T(m))")

    verify_page()

    print("\nALL LAB #72 CATEGORY THEORY, STRING DIAGRAM & YONEDA CHECKS PASSED ✓")


if __name__ == "__main__":
    main()

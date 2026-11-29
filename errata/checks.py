#!/usr/bin/env python3
"""
Runnable evidence for the corrections listed in ../ERRATA.md.

    python3 errata/checks.py            # everything (needs numpy + torch, a minute or two)

Reads the repository, writes nothing. Every section ends in assertions, so the
script fails if a correction stops being true.
"""
import importlib.util
import inspect
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "research" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # import only: the scripts write files from main(), not at import
    return mod


def radix_grid_artifact():
    print("\n[E1] Radix 'paradox' (Preprint 8): same learned matrices, fair quantizers")
    mod = load("ternary_completeness_discovery")
    src = inspect.getsource(mod.run_radix_barrington_phase_transition)
    marker = "    radices = [\n"
    assert marker in src
    hook = '''
    def go(tag, Mq):
        S, U, V = Mq
        al, be = U @ S @ U.T, V @ S @ V.T
        comm = float(np.linalg.norm(al @ be @ al.T @ be.T - S))
        acc = [eval_barrington_depth(S, U, V, depth=d) for d in (1, 4, 7)]
        print(f"  {tag:34s} comm={comm:.6f}  depth 1/4/7 = {acc}")
        RESULTS[tag] = acc[2]
    def as_published(M, h):
        s = np.abs(M).max() / h
        return np.round(M / s) * s
    def reorthogonalise(q):
        u, _, vt = np.linalg.svd(q)
        return u @ vt
    for b in (5, 9, 255):
        h = (b - 1) // 2
        go(f"b={b} as published", [as_published(M, h) for M in M_cryst])
        go(f"b={b} step 1/{h}", [np.round(M * h) / h for M in M_cryst])
        go(f"b={b} published + SVD", [reorthogonalise(as_published(M, h)) for M in M_cryst])
    print("  largest |entry - nearest integer| =", float(np.abs(M_cryst - np.round(M_cryst)).max()))
    return None
'''
    ns = dict(mod.__dict__)
    ns["RESULTS"] = {}
    exec(src.replace(marker, hook + marker), ns)
    ns["run_radix_barrington_phase_transition"]()
    res = ns["RESULTS"]
    assert res["b=5 as published"] == 0.0 and res["b=9 as published"] == 0.0
    assert res["b=5 step 1/2"] == 1.0 and res["b=9 step 1/4"] == 1.0
    assert res["b=5 published + SVD"] == 1.0 and res["b=9 published + SVD"] == 1.0
    assert res["b=255 published + SVD"] >= 0.9  # 32 random inputs at depth 7: 97-100% across draws
    tested = [row for row in src.split("radices = [")[1].split("]")[0].splitlines() if "INT4" in row]
    assert not tested, "INT4 was never evaluated on the Barrington circuit"
    print("  INT4 is not in the evaluated radices, so Table 2's 'INT4 0.0%' had no source")


def orthogonality_census():
    print("\n[E2] A real census (the C++ one prints closed-form values)")
    for k in (1, 2, 3, 4):
        counts = []
        for alphabet in ((-1, 1), (-1, 0, 1), (-2, -1, 0, 1, 2)):
            rows = [r for r in itertools.product(alphabet, repeat=k) if sum(x * x for x in r) == 1]

            def count(chosen):
                if len(chosen) == k:
                    return 1
                return sum(count(chosen + [r]) for r in rows
                           if all(np.dot(r, c) == 0 for c in chosen))

            counts.append(count([]))
        print(f"  k={k}: binary/ternary/quinary = {counts}")
        assert counts[1] == counts[2] == [2, 8, 48, 384][k - 1]
        assert counts[0] == (2 if k == 1 else 0)


def three_state_and_landauer():
    print("\n[E3] Three-state classification and the Landauer bound")
    mul = lambda a, b: (a[0] * b[0], a[1] * b[1])
    for name, w in (("idempotent (1,0)", (1, 0)), ("involution (1,-1)", (1, -1))):
        s = [(0, 0), (1, 1), w]
        closed = all(mul(a, b) in s for a in s for b in s)
        print(f"  {{0, 1, {name}}} in R x R is multiplicatively closed: {closed}")
        assert closed
    assert abs(sum(x * x for x in (0.5,) * 4) - 1.0) < 1e-12
    for b in (2, 3, 4, 256):
        assert abs(np.log(b) / np.log(b) - 1.0) < 1e-12  # kT ln b per digit, ln b nats per digit
    print("  erasure cost of a uniform b-ary digit is kT ln b = kT per nat for every b")


def octonion_capacity():
    print("\n[E4] A quadratic MLP with H=200 fits the O32 and S32 tables completely")
    g = load("beyond_groups_grokking_discovery")
    torch.set_num_threads(4)
    tables = {"O32": np.array(g.direct_prod(g.build_cd_loop(8), g.build_Z(2))),
              "S32": np.array(g.build_cd_loop(16))}
    for name, table in tables.items():
        n, hidden = len(table), 200
        a, b = (torch.tensor(v) for v in np.divmod(np.arange(n * n), n))
        y = torch.tensor(table.reshape(-1))
        torch.manual_seed(0)
        E = torch.nn.Parameter(torch.randn(n, hidden) * 0.3)
        F = torch.nn.Parameter(torch.randn(n, hidden) * 0.3)
        W = torch.nn.Parameter(torch.randn(hidden, n) * 0.05)
        opt = torch.optim.Adam([E, F, W], lr=1e-2)
        for _ in range(3000):
            z = ((E[a] + F[b]) ** 2) @ W
            loss = torch.nn.functional.cross_entropy(z, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = float((z.argmax(1) == y).float().mean())
        print(f"  {name}: accuracy on all {n * n} pairs (no hold-out) = {acc:.3f}")
        assert acc == 1.0


def coxeter():
    print("\n[E5] S4 and products of two reflections: depends on the embedding")
    needed = {}
    for p in itertools.permutations(range(4)):
        P = np.eye(4)[list(p)]
        M = np.eye(8)
        M[:4, :4] = P
        M[4, 4] = round(np.linalg.det(P))
        r = int(np.linalg.matrix_rank(M - np.eye(8)))  # Cartan-Dieudonne minimum
        needed[r] = needed.get(r, 0) + 1
    print("  embedding in the original theorem, {reflections needed: elements} =", needed)
    assert needed == {0: 1, 2: 17, 4: 6}

    roots = [np.array(u, float) for u in itertools.product((-1, 0, 1), repeat=3) if any(u)]
    refl = [np.eye(3) - 2 * np.outer(u, u) / (u @ u) for u in roots]
    refl = [R for R in refl if np.allclose(R, np.round(R))]
    rotations = []
    for p in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            M = np.eye(3)[list(p)] * np.array(s)[:, None]
            if np.linalg.det(M) > 0:
                rotations.append(M)
    ok = sum(any(np.allclose(A @ B, M) for A in refl for B in refl) for M in rotations)
    print(f"  cube-rotation embedding: {ok}/{len(rotations)} are two ternary-root reflections")
    assert ok == len(rotations) == 24


def depth_laws():
    print("\n[E6] Test-time depth: necessity and convergence claims")
    perm = np.eye(5)[[1, 2, 3, 4, 0]]
    h = np.eye(5)[0].copy()
    for _ in range(10_000):  # snap-to-state update: piecewise constant, Jacobian zero
        h = np.eye(5)[np.argmax(perm @ (h + 0.01))]
    assert np.array_equal(h, np.linalg.matrix_power(perm, 10_000) @ np.eye(5)[0])
    print("  zero-Jacobian snapping update computes a permutation exactly at depth 10,000")

    theta, alpha = 1.0, 0.5
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    rmsnorm = lambda v: v / np.sqrt(np.mean(v * v))
    h = rmsnorm(np.array([1.0, 0.3]))
    residuals = []
    for _ in range(1000):  # gate fixed at 0.5, beta = 0, F = rotation (1-Lipschitz)
        nxt = rmsnorm((1 - alpha) * h + alpha * rmsnorm(R @ h))
        residuals.append(np.linalg.norm(nxt - h) / np.linalg.norm(nxt))
        h = nxt
    print(f"  damped gate with rotating F: residual at step 1 = {residuals[0]:.4f}, "
          f"at step 1000 = {residuals[-1]:.4f} (does not decay)")
    assert abs(residuals[-1] - residuals[0]) < 1e-9 and residuals[-1] > 0.1


def qec_threshold():
    print("\n[E7] d=5 surface code: figures recorded in the data but left out of Preprint 7")
    d = json.loads((ROOT / "research" / "cryo_bitnet_qec_data.json").read_text())
    m = d["module2_d5_willow_benchmark"]
    print(f"  threshold: MWPM {m['threshold_mwpm']}, ternary hybrid {m['threshold_odot_hybrid_158b']}")
    print(f"  suppression at p=0.05: MWPM {m['lambda_mwpm_p05']}, ternary {m['lambda_odot_158b_p05']}")
    zs = []
    for r in m["sweep"]:
        a, b = r["mwpm"], r["odot_hybrid_158b"]
        zs.append((a - b) / np.sqrt((a * (1 - a) + b * (1 - b)) / 8000))
    print(f"  per-point unpaired z, MWPM minus ternary: {min(zs):.2f} to {max(zs):.2f}")
    assert m["threshold_odot_hybrid_158b"] < m["threshold_mwpm"]
    assert m["lambda_odot_158b_p05"] < m["lambda_mwpm_p05"]
    assert max(zs) < 1.2


if __name__ == "__main__":
    for check in (orthogonality_census, three_state_and_landauer, coxeter, depth_laws,
                  qec_threshold, radix_grid_artifact, octonion_capacity):
        check()
    print("\nAll errata checks passed.")

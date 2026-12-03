#!/usr/bin/env python3
"""Reruns for the Discovery #50 audit (ERRATA.md, E815 on).

    python3 -B errata/d50_rerun.py barr|hop|misc <out.json>
    python3 -B errata/d50_rerun.py export <export.txt>     # weight export for d50_bench.cpp

Reads the repository, writes only the file named on the command line.
"""
import contextlib
import importlib.util
import inspect
import io
import itertools
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("tc", ROOT / "research" / "ternary_completeness_discovery.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def barr():
    mod = load()
    src = inspect.getsource(mod.run_radix_barrington_phase_transition)
    marker = "    radices = [\n"
    assert src.count(marker) == 1
    ns = dict(mod.__dict__)
    exec(src.replace(marker, "    return M_cryst, eval_barrington_depth\n" + marker), ns)
    with contextlib.redirect_stdout(io.StringIO()):
        M, ev = ns["run_radix_barrington_phase_transition"]()
    S, U, V = np.round(M)
    out = {"max_round_gap": float(np.abs(M - np.round(M)).max()),
           "ternary_entries_all_nonneg": bool((np.round(M) >= 0).all()),
           "ternary_is_signed_perm": all(np.array_equal(np.abs(m).sum(0), np.ones(5)) and
                                         np.array_equal(np.abs(m).sum(1), np.ones(5)) for m in (S, U, V))}
    com = lambda a, b: a @ b @ a.T @ b.T
    out["ternary_commutator_exact"] = bool(np.array_equal(com(U @ S @ U.T, V @ S @ V.T), S))

    # The script's own circuit generator: leaves uniform bits, NAND at every node.
    rng = np.random.default_rng(1)
    def label_cache(d):
        if d == 0:
            return rng.integers(0, 2, size=20000).astype(bool)
        return ~(label_cache(d - 1) & label_cache(d - 1))
    p = 0.5
    exact = []
    for d in range(1, 8):
        p = 1 - p * p
        exact.append(round(p, 4))
    out["p_root_true_by_depth_exact"] = exact
    out["p_root_true_sampled_1_4_7"] = [round(float(label_cache(d).mean()), 4) for d in (1, 4, 7)]

    # Labels actually drawn by the script's rng for the saved table (seed 5050, shared across rows).
    r = np.random.default_rng(5050)
    def bit(d):
        if d == 0:
            return int(r.integers(0, 2))
        a, b = bit(d - 1), bit(d - 1)
        return 1 - (a & b)
    drawn = []
    for row in range(6):
        rec = {}
        for d, n in ((1, 200), (4, 200), (7, 32)):
            rec[f"d{d}"] = [sum(bit(d) for _ in range(n)), n]
        drawn.append(rec)
    out["script_true_labels_per_row"] = drawn

    # Work actually done per depth-D tree: nodes and 5x5 products.
    out["nand_nodes_depth7"] = 2 ** 7 - 1
    out["word_length_4^7"] = 4 ** 7
    body = src[src.index("def run_nand"):src.index("M_out, b_true")]
    body = "\n".join(l for l in body.splitlines() if not l.strip().startswith("#"))
    assert body.count("@") == 8  # W S W^T (2), W U, W V, Ma Mb Ma^T Mb^T (3), targ Mand^T (1)
    out["matmuls_per_depth7_evaluation"] = 2 * 128 + (2 + 2 + 3 + 1) * 127

    # Zero-gate controls on the script's labels: a constant answer scored by the same bit rule.
    out["constant_true_score_by_row_d7"] = [round(x["d7"][0] / 32, 4) for x in drawn]

    # Balanced test: draw circuits and keep equal numbers of each label.
    I = np.eye(5)
    def tree(Sm, Um, Vm, d, W, g):
        targ = W @ Sm @ W.T
        if d == 0:
            b = int(g.integers(0, 2))
            return (targ if b else I), b
        a, ba = tree(Sm, Um, Vm, d - 1, W @ Um, g)
        b_, bb = tree(Sm, Um, Vm, d - 1, W @ Vm, g)
        return targ @ (a @ b_ @ a.T @ b_.T).T, 1 - (ba & bb)
    g = np.random.default_rng(7)
    need, got, ok = {0: 32, 1: 32}, 0, 0
    while any(need.values()):
        m, b = tree(S, U, V, 7, I, g)
        if need[b]:
            need[b] -= 1
            got += 1
            ok += np.array_equal(m, S if b else I)
    out["ternary_depth7_balanced_exact"] = [int(ok), got]
    return out


def hop():
    d, N, nq = 64, 1024, 1000
    def unit(x):
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
    def maxscaled(K, half):
        sc = np.abs(K).max(1, keepdims=True) / half
        return np.clip(np.round(K / sc), -half, half)
    def beststep(K, half):
        # per-row step chosen for the largest cosine with the original, same alphabet
        sd = K.std(1, keepdims=True)
        best, bc = None, np.full(len(K), -1.0)
        for s in np.linspace(0.05, 2.5, 99):
            q = np.clip(np.round(K / (s * sd)), -half, half)
            c = (unit(q) * K).sum(1)
            take = c > bc
            if best is None:
                best = q.copy()
            best[take] = q[take]
            bc[take] = c[take]
        return best
    rows = {}
    for seed in [5048] + list(range(1, 12)):
        rng = np.random.default_rng(seed)
        K = rng.standard_normal((N, d)).astype(np.float32)
        K /= np.linalg.norm(K, axis=1, keepdims=True)
        idx = rng.integers(0, N, size=nq)
        Q = K[idx] + rng.normal(0.0, 0.12, size=(nq, d)).astype(np.float32)
        Q = unit(np.where(rng.random((nq, d)) >= 0.20, Q, 0.0))
        t = 0.612 * K.std(1, keepdims=True)
        banks = {"b2": np.where(K >= 0, 1.0, -1.0),
                 "b3": np.where(K > t, 1.0, np.where(K < -t, -1.0, 0.0)),
                 "b5_maxscaled": maxscaled(K, 2), "b5_beststep": beststep(K, 2),
                 "b15_maxscaled": maxscaled(K, 7), "b15_beststep": beststep(K, 7),
                 "fp32": K}
        for name, B in banks.items():
            Bq = unit(B)
            rows.setdefault(name, []).append(
                [round(float((Bq * K).sum(1).mean()), 4), round(float((np.argmax(Q @ Bq.T, 1) == idx).mean()), 4)])
    return {"seeds": [5048] + list(range(1, 12)), "fidelity_recall": rows}


def ski_reducer():
    def step(e):
        if not isinstance(e, tuple):
            return e, False
        f, x = e
        if isinstance(f, tuple) and f[0] == "K":
            return f[1], True
        if isinstance(f, tuple) and isinstance(f[0], tuple) and f[0][0] == "S":
            a, b = f[0][1], f[1]
            return ((a, x), (b, x)), True
        if f == "i":                       # Barker's iota: i x = x S K
            return ((x, "S"), "K"), True
        f2, ch = step(f)
        if ch:
            return (f2, x), True
        x2, ch = step(x)
        return ((f, x2), True) if ch else (e, False)

    def run(e, n=2000):
        for _ in range(n):
            e, ch = step(e)
            if not ch:
                return e
        raise RuntimeError("no normal form")
    return run


def misc():
    mod = load()
    with contextlib.redirect_stdout(io.StringIO()):
        out = {"yoneda_ski": mod.verify_yoneda_and_ski_combinators()}
    # One-combinator basis: iota rebuilds K and S (checked by their behaviour on fresh atoms).
    run = ski_reducer()
    i = "i"
    K = (i, (i, (i, i)))
    S = (i, (i, (i, (i, i))))
    out["iota_K_ok"] = run(((K, "a"), "b")) == "a"
    out["iota_S_ok"] = run((((S, "f"), "g"), "x")) == (("f", "x"), ("g", "x"))

    # Binary weights with a scale: how many +-1 matrices have orthogonal rows (so M/sqrt(k) is orthogonal)?
    had = {}
    for k in range(1, 7):
        rows = list(itertools.product((-1, 1), repeat=k))
        def count(ch):
            if len(ch) == k:
                return 1
            return sum(count(ch + [r]) for r in rows if all(sum(a * b for a, b in zip(r, c)) == 0 for c in ch))
        had[k] = count([])
    out["pm1_matrices_with_orthogonal_rows"] = had

    out["radix_economy"] = {b: round(b / math.log(b), 4) for b in (2, 3, 4, 255, 256)}

    # Typed project counts, recomputed from app.js and research/.
    js = (ROOT / "app.js").read_text()
    prog = ("const s=require('fs').readFileSync(process.argv[1],'utf8');"
            "const a=s.indexOf('[',s.indexOf('const DISCOVERIES'));"
            "const b=s.indexOf('const EXPEDITIONS');"
            "const t=s.slice(a,s.lastIndexOf('];',b)+1);"
            "const D=eval(t);console.log(JSON.stringify(D.map(d=>[d.id,d.labNums])))")
    D = json.loads(subprocess.run(["node", "-e", prog, str(ROOT / "app.js")], check=True,
                                  capture_output=True, text=True).stdout)
    seen, first = set(), {}
    for did, labs in D:
        first[did] = sorted(set(labs) - seen)
        seen |= set(labs)
    out["discoveries"] = len(D)
    out["labs_cited"] = len(seen)
    out["lab_links"] = sum(len(l) for _, l in D)
    out["first_citations_by_50"] = first["50"]
    out["cpp_files_in_research"] = len(list((ROOT / "research").glob("*.cpp")))

    # Does anything in the script build the Cayley embeddings or use the A5 generators?
    src = (ROOT / "research" / "ternary_completeness_discovery.py").read_text()
    out["build_a5_generators_calls"] = len(re.findall(r"(?<!def )build_a5_generators\(", src))
    return out


def export(path):
    mod = load()
    tmp = Path(tempfile.mkdtemp())
    mod.CPP_SRC = ROOT / "research" / "ternary_completeness_cpu.cpp"
    mod.CPP_BIN = tmp / "bin"
    mod.EXPORT_TXT = Path(path)
    real = subprocess.run
    def run(cmd, **kw):
        if cmd[0] == "clang++":
            cmd = cmd + ["-I", str(ROOT / "research")]
        return real(cmd, **kw)
    mod.subprocess.run = run
    try:
        r = mod.run_cpp_5prec_benchmark()
    finally:
        mod.subprocess.run = real
    return r


if __name__ == "__main__":
    mode, dest = sys.argv[1], sys.argv[2]
    if mode == "export":
        print(json.dumps(export(dest)["silicon_bench"]))
    else:
        res = {"barr": barr, "hop": hop, "misc": misc}[mode]()
        Path(dest).write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps(res, indent=1))

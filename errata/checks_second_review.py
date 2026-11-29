#!/usr/bin/env python3
"""
Runnable evidence for E9, E10, E12-E15 in ../ERRATA.md (second review).

    python3 errata/checks_second_review.py      # reads the repository, writes nothing

Every section ends in assertions. Needs NumPy and PyTorch; about two minutes.
"""
import ast
import importlib.util
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.dont_write_bytecode = True
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "research" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # import only: these scripts write files from main()
    return mod


def stark_accepts_empty_proof():
    print("\n[E9] 'ZK-STARK' verifier")
    z = load("zk_bitnet_stark_discovery")
    proof = z.fri_prove_with_wavelet_telemetry([0] * 2048, blowup=8, n_queries=43)
    accepted = z.fri_verify(proof)
    params = list(inspect.signature(z.fri_verify).parameters)
    print(f"  all-zero vector, no program/trace/input: accepted={accepted}; verifier arguments={params}")
    print(f"  field size {z.P} (challenges come from this field, no extension)")
    assert accepted and params == ["pf"] and z.P < 2 ** 17


def lookup_table_beats_d3_decoder():
    print("\n[E10] d=3 surface code: one 64-byte table vs the 1,228-byte network")
    q = load("cryo_bitnet_qec_discovery")
    code = q.build_rotated_css_surface_code(3)
    idx = np.arange(512)
    bits = ((idx[:, None] >> np.arange(9)) & 1).astype(np.uint8)
    w = np.array([1, 2, 4, 8])
    sz, sx = ((bits @ code["H_Z"].T) & 1) @ w, ((bits @ code["H_X"].T) & 1) @ w
    yx, yz = (bits @ code["Z_L"]) & 1, (bits @ code["X_L"]) & 1
    weight = np.array([bin(k).count("1") for k in range(512)])

    def joint(p):
        table = np.zeros((256, 4))
        prob = (1 - p) ** (9 - np.arange(10)) * (p / 3) ** np.arange(10)
        for ix in range(512):
            np.add.at(table, (sz[ix] + 16 * sx, 2 * yx[ix] + yz), prob[weight[ix | idx]])
        return table

    lut = joint(0.09).argmax(1)  # 256 entries x 2 bits = 64 bytes, built once

    def rows(node):
        if isinstance(node, list) and node and isinstance(node[0], dict) and "exact_spin_glass_ml" in node[0]:
            return node
        if isinstance(node, dict):
            for v in node.values():
                found = rows(v)
                if found:
                    return found

    table_err, net_err = [], []
    for r in rows(json.loads((ROOT / "research" / "cryo_bitnet_qec_data.json").read_text())):
        P = joint(r["p"])
        err = 1 - P[np.arange(256), lut].sum()
        ml = 1 - P.max(1).sum()
        assert abs(err - ml) < 1e-9, "table is not exact maximum likelihood at this p"
        table_err.append(err)
        net_err.append(r["bitnet_158b"])
    print(f"  table equals exact ML at all {len(table_err)} noise levels; mean logical error "
          f"table {np.mean(table_err):.5f} vs network (recorded) {np.mean(net_err):.5f}")
    below = sum(n < t for n, t in zip(net_err, table_err))
    print(f"  network appears below ML at {below} levels (only possible through sampling noise)")
    assert np.mean(table_err) < np.mean(net_err)


def nine_hours_was_35_seconds():
    print("\n[E12] Preprint 5: '1.0 MB blind SHA-256 stress test ... in 9.78 h'")
    d = json.loads((ROOT / "research" / "fx2_cmix_bitnet_v2_data.json").read_text())
    r = d["module3_stress1mb"]["v2_390m"]
    hours_1gb = 1e9 / (1_000_000 / r["dec_sec"]) / 3600
    print(f"  recorded decode time for the 1 MB test: {r['dec_sec']} s; "
          f"scaled to 1 GB: {hours_1gb:.2f} h (recorded enwik9_hrs_1core {r['enwik9_hrs_1core']})")
    assert r["dec_sec"] < 60 and abs(hours_1gb - r["enwik9_hrs_1core"]) < 0.02 and r["enwik9_hrs_1core"] == 9.78


def compressed_output_plus_model_exceeds_input():
    print("\n[E13] Compression: payload plus the stated archive, 1 MB test")
    d = json.loads((ROOT / "research" / "fx2_cmix_bitnet_v2_data.json").read_text())
    payload = d["module3_stress1mb"]["v2_390m"]["cso_bytes"]
    archive = round(857.4 * 1024)  # '857.4 KB total self-contained archive' (Preprint 5)
    print(f"  {payload:,} + {archive:,} = {payload + archive:,} bytes for a 1,000,000 byte input")
    assert payload + archive > 1_000_000


def described_checks_that_never_run():
    print("\n[E14] Capstone script: checks it used to advertise have no code behind them")
    src = (ROOT / "research" / "ternary_completeness_discovery.py").read_text()
    tree = ast.parse(src)
    called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    code_only = src.replace(ast.get_docstring(tree), "")
    print(f"  build_a5_generators is never called: {'build_a5_generators' not in called}; "
          f"no factorial test in the code: {'FACT' not in code_only}")
    assert "build_a5_generators" not in called and "FACT" not in code_only


def snapping_is_rare_across_seeds(n_seeds=20):
    print("\n[E15] How often does the published training reach an exact computer? (all seeds, no best-of-N)")
    torch.set_num_threads(4)
    I = torch.eye(5)
    ex = lambda A: torch.linalg.matrix_exp(0.5 * (A - A.T))

    def run(seed, penalty):
        torch.manual_seed(seed)
        A = [torch.nn.Parameter(0.8 * torch.randn(5, 5)) for _ in range(3)]
        opt = torch.optim.Adam(A, lr=0.06)
        for step in range(1500):
            opt.zero_grad()
            S, U, V = map(ex, A)
            al, be = U @ S @ U.T, V @ S @ V.T
            c1 = al @ be @ al.T @ be.T
            a2 = U @ c1 @ U.T
            c2 = a2 @ be @ a2.T @ be.T
            sep = F.relu(torch.trace(S) - 1.8) ** 2 + F.relu(5.0 - ((S - I) ** 2).sum()) ** 2
            ramp = min(1.0, max(0.0, (step - 250) / 700.0))
            lq = sum(5.0 - (M ** 4).sum() for M in (S, U, V)) / 3.0
            (F.mse_loss(c1, S) + 0.5 * F.mse_loss(c2, S) + 0.35 * sep + penalty * ramp * lq).backward()
            opt.step()
            for at, lr in ((900, 0.02), (1250, 0.005)):
                if step == at:
                    for g in opt.param_groups:
                        g["lr"] = lr
        with torch.no_grad():
            M = torch.stack([ex(a) for a in A])
        best, aligned = 1e9, None
        for q in range(5):  # same gauge alignment as the script
            torch.manual_seed(5200 + q)
            Aq = torch.nn.Parameter(torch.randn(5, 5) * 0.4)
            o = torch.optim.Adam([Aq], lr=6e-2)
            for _ in range(400):
                o.zero_grad()
                Q = ex(Aq)
                (5.0 - ((Q.T @ M @ Q) ** 4).sum((-1, -2))).mean().backward()
                o.step()
            with torch.no_grad():
                Q = ex(Aq)
                Mr = Q.T @ M @ Q
                value = float((5.0 - (Mr ** 4).sum((-1, -2))).mean())
            if value < best:
                best, aligned = value, Mr.numpy().astype(float)
        s, u, v = np.round(aligned)
        if not all(np.array_equal(m.T @ m, np.eye(5)) for m in (s, u, v)):
            return False
        a, b = u @ s @ u.T, v @ s @ v.T
        return bool(np.array_equal(a @ b @ a.T @ b.T, s) and not np.array_equal(s, np.eye(5)))

    seeds = [1185 + 13 * i for i in range(n_seeds)]
    with_penalty = [run(s, 0.08) for s in seeds]
    without = [run(s, 0.0) for s in seeds]
    print(f"  with Quartimax penalty: {sum(with_penalty)}/{n_seeds} (the 5 published seeds: {sum(with_penalty[:5])}/5)")
    print(f"  without penalty (control): {sum(without)}/{n_seeds}")
    assert 0 < sum(with_penalty) < n_seeds / 2 and sum(without) <= sum(with_penalty)


if __name__ == "__main__":
    for check in (stark_accepts_empty_proof, lookup_table_beats_d3_decoder, nine_hours_was_35_seconds,
                  compressed_output_plus_model_exceeds_input, described_checks_that_never_run,
                  snapping_is_rare_across_seeds):
        check()
    print("\nAll second-review checks passed.")

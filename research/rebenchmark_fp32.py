#!/usr/bin/env python3
"""
Re-measure every C++ speedup over FP32 against vectorized baselines (ERRATA.md, E8).

    python3 research/rebenchmark_fp32.py --inputs DIR [--reps 7] [--out research/fp32_rebenchmark.json]

DIR holds the weight exports and run specs the experiment scripts write to /tmp (they are not in the
repository). Each engine is built twice, with the hand-written NEON baseline and with Apple Accelerate,
and every build times its original scalar FP32 kernel in the same run. Builds go to a temporary
directory. Run on an otherwise idle machine. Reported values are medians over --reps runs.
"""
import argparse
import hashlib
import json
import platform
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

RES = Path(__file__).resolve().parent

# engine source -> [(case, argv with input file names)]
CASES = {
    "ternary_completeness": [("ternary", ["ternary_completeness_export.txt"])],
    "cryo_spacetime_qec": [("spacetime_d5", ["cryo_spacetime_qec_export.txt"])],
    "ising_turbulence_chaos": [("ising", ["ising_turbulence_chaos_export.txt"])],
    "crystal_hippocampus": [("hopfield", ["crystal_hippocampus_export.txt"])],
    "topo_chern_arctic": [("chern", ["topo_chern_arctic_export.txt"])],
    "symplectic_maxwell_arago": [("oam", ["symplectic_maxwell_arago_export.txt"])],
    "modular_heegner": [("modular", ["modular_heegner_export.txt"])],
    "cryo_bitnet_qec": [
        ("D3_BITNET_QEC", ["D3_BITNET_QEC", "d41_d3_bitnet_qec.spec"]),
        ("D5_ODOT_QEC", ["D5_ODOT_QEC", "d41_d5_odot_qec.spec"]),
        ("D5_STD_REF", ["D5_STD_REF", "d41_d5_std_ref.spec"]),
    ],
    "quantum_crystallographic": [("q1", ["q1", "d40_q1_10m.spec"]), ("q2", ["q2", "d40_q2_10m.spec"])],
    "optima_24cell_ot": [("f4_24cell", ["d42_f4_10m.spec"])],
    "barrington_circumpunct": [
        ("barrington_integer", ["barrington", "d38_barrington.spec"]),
        ("barrington_golden_k3", ["barrington_fp32", "d38_fp32_golden_k3.spec"]),
        ("barrington_presnap_k5", ["barrington_fp32", "d38_fp32_presnap_k5.spec"]),
    ],
}

# case -> (label, speedup as originally published)
PUBLISHED = {
    "ternary": ("#50 ternary MLP vs FP32", 16.30),
    "spacetime_d5": ("#43 3D space-time decoder vs FP32 RNN", 51.49),
    "ising": ("#49 Ising classifier", 14.17),
    "hopfield": ("#45 Hopfield memory, N=4096", 11.01),
    "chern": ("#46 Chern classifier", 10.11),
    "oam": ("#48 OAM classifier", 11.07),
    "modular": ("#47 modular-curve classifier", 4.69),
    "D3_BITNET_QEC": ("#41 d=3 decoder vs same net in FP32", 3.98),
    "D5_ODOT_QEC": ("#41 d=5 hybrid vs same net in FP32", 8.52),
    "d5_vs_standalone": ("#41 d=5 hybrid vs larger standalone FP32 net", 22.39),
    "q1": ("#40 1-qubit Clifford composition (3x3)", 7.28),
    "q2": ("#40 2-qubit Clifford composition (15x15)", 114.01),
    "f4_24cell": ("#42 24-cell composition (4x4)", 0.31),
    "barrington_golden_k3": ("#38 Barrington steps vs FP32 k=3", 6.9),
    "barrington_presnap_k5": ("#38 Barrington steps vs FP32 k=5", 14.3),
}

LINE = re.compile(r"FP32BASE label=(\S+) backend=(\S+) ours_ns=(\S+) scalar_ns=(\S+) fast_ns=(\S+) agree=(\d+) n=(\d+)")


def build(engine, backend, outdir):
    exe = outdir / f"{engine}_{backend}"
    cmd = ["clang++", "-O3", "-std=c++17", "-mcpu=native", str(RES / f"{engine}_cpu.cpp"), "-o", str(exe)]
    if backend == "accelerate":
        cmd += ["-DFP32_ACCELERATE", "-framework", "Accelerate"]
    subprocess.run(cmd, check=True)
    return exe


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", required=True, type=Path)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--out", type=Path, default=RES / "fp32_rebenchmark.json")
    args = ap.parse_args()

    needed = sorted({a for cases in CASES.values() for _, argv in cases for a in argv if "." in a})
    missing = [n for n in needed if not (args.inputs / n).is_file()]
    if missing:
        sys.exit(f"missing inputs in {args.inputs}: {missing}")

    # samples[case][backend] = list of dicts, one per run
    samples, integer_depth_mops, parity, shallow = {}, {}, [], {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        exes = {(e, b): build(e, b, tmp) for e in CASES for b in ("neon", "accelerate")}
        for rep in range(args.reps):
            for engine, cases in CASES.items():
                for case, argv in cases:
                    argv = [str(args.inputs / a) if "." in a else a for a in argv]
                    for backend in ("neon", "accelerate"):
                        if case == "barrington_integer" and backend == "accelerate":
                            continue
                        p = subprocess.run([str(exes[engine, backend])] + argv, capture_output=True, text=True)
                        if p.returncode != 0:
                            sys.exit(f"{engine} {case} [{backend}] exited {p.returncode}: {p.stderr[-400:]}")
                        for exact, n in re.findall(r"^EXACT_\w+ (\d+) (\d+)", p.stdout, re.M):
                            parity.append(exact == n)
                        if case == "barrington_integer":
                            for d, mops in re.findall(r"^DEPTH_(\d+)_EXACT=.*MOPS=([\d.eE+-]+)", p.stdout, re.M):
                                integer_depth_mops.setdefault(int(d), []).append(float(mops))
                            continue
                        found = LINE.findall(p.stderr)
                        assert found, (engine, case, p.stderr[-400:])
                        for label, _, ours, scalar, fast, agree, n in found:
                            if label.startswith("barrington_"):
                                depth = int(label.rsplit("_D", 1)[1])
                                key = (case, depth)
                                if depth <= 10:  # deeper, the FP32 state has diverged and answers are noise
                                    tally = shallow.setdefault((case, backend), {})
                                    tally[depth] = (int(agree), int(n))
                            elif engine == "quantum_crystallographic":
                                key = (case, None)  # the engine labels these Q1_.../Q2_...
                            else:
                                key = (label, None)
                            samples.setdefault(key, {}).setdefault(backend, []).append(
                                dict(ours=float(ours), scalar=float(scalar), fast=float(fast),
                                     agree=int(agree), n=int(n)))
            print(f"run {rep + 1}/{args.reps} done", flush=True)

    med = statistics.median
    rows, int8_ratio = [], None

    def add(case, label, ours, scalar, neon, acc, agree, published):
        spread = [v / o for v, o in zip(neon[1], ours[1])] if len(neon[1]) == len(ours[1]) else []
        rows.append(dict(
            case=case, label=label, published_speedup=published,
            ours_ns=round(med(ours[1]), 2), fp32_scalar_ns=round(med(scalar[1]), 2),
            fp32_neon_ns=round(med(neon[1]), 2), fp32_accelerate_ns=round(med(acc[1]), 2),
            speedup_scalar=round(med(scalar[1]) / med(ours[1]), 2),
            speedup_neon=round(med(neon[1]) / med(ours[1]), 2),
            speedup_accelerate=round(med(acc[1]) / med(ours[1]), 2),
            # the headline figure: against whichever vectorized FP32 baseline was faster
            speedup_best_fp32=round(min(med(neon[1]), med(acc[1])) / med(ours[1]), 2),
            speedup_neon_range=[round(min(spread), 2), round(max(spread), 2)] if spread else None,
            agreement=agree))

    def col(runs, key):
        return (key, [r[key] for r in runs])

    def agreement(by_backend):
        return {b: f"{min(r['agree'] for r in v)}/{v[0]['n']}" for b, v in by_backend.items()}

    for (case, depth), by in samples.items():
        neon, acc = by["neon"], by["accelerate"]
        if case == "ternary_vs_int8":
            int8_ratio = round(med([r["fast"] for r in neon]) / med([r["ours"] for r in neon]), 3)
            continue
        if depth is not None:
            if depth != 11:  # the deepest circuit is the one the manuscript quotes
                continue
            ours = ("ours", [1e3 / med(integer_depth_mops[11])] * len(neon))
        else:
            ours = col(neon, "ours")
        label, published = PUBLISHED.get(case, (case, None))
        if case == "D5_STD_REF":
            continue
        agreed = agreement(by)
        if depth is not None:
            agreed = {b: f"{sum(a for a, _ in shallow[case, b].values())}/"
                         f"{sum(n for _, n in shallow[case, b].values())} at depth<=10; {v} at depth 11 (diverged)"
                      for b, v in agreed.items()}
        add(case, label, ours, col(neon, "scalar"), col(neon, "fast"), col(acc, "fast"), agreed, published)

    std, odot = samples[("D5_STD_REF", None)], samples[("D5_ODOT_QEC", None)]
    add("d5_vs_standalone", PUBLISHED["d5_vs_standalone"][0], col(odot["neon"], "ours"),
        col(std["neon"], "scalar"), col(std["neon"], "fast"), col(std["accelerate"], "fast"),
        agreement(std), PUBLISHED["d5_vs_standalone"][1])

    order = list(PUBLISHED)
    rows.sort(key=lambda r: order.index(r["case"]))
    out = dict(
        machine=subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
        os=platform.platform(),
        compiler=subprocess.run(["clang++", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
        flags="-O3 -std=c++17 -mcpu=native", runs_per_case=args.reps,
        integer_parity_all_exact=bool(parity) and all(parity), parity_lines_checked=len(parity),
        int8_time_over_ternary_time=int8_ratio,
        inputs_sha256={n: hashlib.sha256((args.inputs / n).read_bytes()).hexdigest() for n in needed},
        results=rows)
    args.out.write_text(json.dumps(out, indent=2) + "\n")

    print(f"\n{'case':44s} {'published':>9s} {'scalar':>8s} {'NEON':>8s} {'Accel':>8s} {'BEST':>8s}   agreement (NEON)")
    for r in rows:
        print(f"{r['label']:44s} {r['published_speedup']!s:>9s} {r['speedup_scalar']:8.2f} "
              f"{r['speedup_neon']:8.2f} {r['speedup_accelerate']:8.2f} {r['speedup_best_fp32']:8.2f}   {r['agreement']['neon']}")
    print(f"\nINT8 time / ternary time: {int8_ratio}; integer parity exact in all runs: {out['integer_parity_all_exact']}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

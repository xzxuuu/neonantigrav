"""Re-check #41's headline numbers on this Mac (ERRATA E738-).
   python3 -I errata/d41_rerun.py train OUT.json SEED [SPECDIR]   # script recipe at SEED: exact d=3 error of every decoder (256 syndromes), d=5 on the script's 8,000-shot eval and on 100,000 shots per p, paired counts
   python3 -I errata/d41_rerun.py cpp OUT.json SPECDIR            # C++ engine x7 per size (specs written by `train ... 41 SPECDIR`), prints fp32 numbers of the same binary
   python3 -I errata/d41_rerun.py bytes OUT.json SPECDIR          # what the 1.2 KB / 9.45 KB count includes and leaves out
"""
import sys, json, subprocess, time, math
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, 'research')
import cryo_bitnet_qec_discovery as D

mode, OUT = sys.argv[1], sys.argv[2]
torch.set_num_threads(1)
PS = [0.03, 0.05, 0.07, 0.09, 0.11, 0.13, 0.15, 0.17, 0.19, 0.21]


def d3_tables(code, p):
    """probs[syndrome(8 bits), class] summed over all 4^9 Paulis (same enumeration as the script)."""
    idx = np.arange(512, dtype=np.uint16)
    bits = ((idx[:, None] >> np.arange(9, dtype=np.uint16)) & 1).astype(np.uint8)
    sz = ((bits @ code["H_Z"].T) & 1) @ np.array([1, 2, 4, 8], dtype=np.int32)
    sx = ((bits @ code["H_X"].T) & 1) @ np.array([1, 2, 4, 8], dtype=np.int32)
    yx = (bits @ code["Z_L"]) & 1
    yz = (bits @ code["X_L"]) & 1
    probs = np.zeros((256, 4))
    p3, q0 = p / 3.0, 1.0 - p
    wt = np.array([(q0 ** (9 - w)) * (p3 ** w) for w in range(10)])
    pop = np.array([bin(k).count("1") for k in range(512)], dtype=np.int32)
    for ix in range(512):
        np.add.at(probs, (int(sz[ix]) + 16 * sx, 2 * int(yx[ix]) + yz), wt[pop[ix | idx]])
    return probs


def syn_bits_all():
    s = np.arange(256)
    return ((s[:, None] >> np.arange(8)) & 1).astype(np.uint8)  # column j = bit j; code order is [sz(4), sx(4)] = sz + 16*sx


def write_spec(path, layers, syn_ver, y_ref, packed_lut=None):
    with open(path, "w") as f:
        f.write(f"{len(layers)} {len(syn_ver)} 1000000 {int(packed_lut is not None)}\n")
        if packed_lut is not None:
            f.write(" ".join(str(int(b)) for b in packed_lut) + "\n")
        for L in layers:
            f.write(f"{L['in_dim']} {L['out_dim']} {L['mul_q16']} {L['clip_max']} {L['is_res']} {L['alpha_f']:.8f}\n")
            for row in L["W"]:
                f.write(" ".join(str(int(v)) for v in row) + "\n")
            f.write(" ".join(str(int(v)) for v in L["b_q16"]) + "\n")
        for s in range(len(syn_ver)):
            f.write(" ".join(str(int(v)) for v in syn_ver[s]) + f" {int(y_ref[s])}\n")


if mode in ("train", "d3"):
    seed = int(sys.argv[3]); specdir = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    torch.manual_seed(seed); np.random.seed(seed)
    code3, code5 = D.build_rotated_css_surface_code(3), D.build_rotated_css_surface_code(5)
    lut3 = D.build_exact_single_sector_crystal_lut(code3); lut5 = D.build_exact_single_sector_crystal_lut(code5)
    m3_fp = D.FP32QECDecoder(8, 64, 2); m3_bit = D.BitNetQECDecoder(8, 64, 2)
    m5_st = D.FP32QECDecoder(24, 192, 3)
    m5_ht = D.FP32QECDecoder(26, 192, 3); m5_hb = D.BitNetQECDecoder(26, 128, 3)
    t0 = time.time()
    D.train_decoder(code3, m3_fp, (0.04, 0.18), 1500, lr=4e-3, seed=seed, name="d3fp", weight_decay=1e-4)
    D.train_decoder(code3, m3_bit, (0.04, 0.18), 3000, lr=4e-3, seed=seed, name="d3bit", teacher=m3_fp)
    if mode == "d3":
        m5_st = m5_ht = m5_hb = None
    if mode == "train": D.train_decoder(code5, m5_st, (0.04, 0.19), 6500, lr=3.5e-3, seed=seed, name="d5std", weight_decay=1e-4)
    if mode == "train": D.train_decoder(code5, m5_ht, (0.04, 0.19), 6000, lr=3.5e-3, seed=seed, name="d5hyt", base_lut=lut5, weight_decay=1e-4)
    if mode == "train": D.train_decoder(code5, m5_hb, (0.04, 0.19), 14000, lr=3.5e-3, seed=seed, name="d5hyb", teacher=m5_ht, base_lut=lut5)
    res = {"seed": seed, "train_sec": round(time.time() - t0, 1)}
    # ---- d=3 exact: error of ANY syndrome decoder = 1 - sum_s P(s, decision(s)); no sampling.
    sb = syn_bits_all()
    # decision tables
    bit_dec = D.predict_exact_integer_bitnet(m3_bit, sb)
    with torch.no_grad():
        fp_dec = m3_fp(torch.tensor((2 * sb.astype(np.int16) - 1).astype(np.float32))).argmax(-1).numpy()
    b3 = D.lookup_mwpm_batch(lut3, sb, code3["n_z"]); mw_dec = (2 * b3[:, 0] + b3[:, 1]).astype(np.int64)
    d3 = []
    for p in PS:
        P = d3_tables(code3, p)
        ml_dec = P.argmax(1)
        ex = lambda dec: float(1.0 - P[np.arange(256), dec].sum())
        d3.append({"p": p, "ml": ex(ml_dec), "mwpm": ex(mw_dec), "fp32": ex(fp_dec), "bit": ex(bit_dec),
                   "script_ml_fn": D.build_exact_ml_d3(code3, p) if p in (0.03, 0.09) else None,
                   "bit_equals_ml_syndromes": int((bit_dec == ml_dec).sum()),
                   "bit_equals_ml_prob_mass": float(P.sum(1)[bit_dec == ml_dec].sum())})
    res["d3_exact"] = d3
    if mode == "d3":
        json.dump(res, open(OUT, "w"), indent=1); print("d3 done", seed); sys.exit(0)
    # ---- d=5 eval A: the script's own eval (rng 4141, d3 then d5 draws interleaved, 10,000 / 8,000 shots)
    def eval_d5(syn5, cls5):
        b5 = D.lookup_mwpm_batch(lut5, syn5, 12); b5c = (2 * b5[:, 0] + b5[:, 1]).astype(np.int64)
        inp = np.concatenate([syn5, b5], axis=1)
        with torch.no_grad():
            xs = torch.tensor((2 * syn5.astype(np.int16) - 1).astype(np.float32))
            st = m5_st(xs).argmax(-1).numpy()
            hy = b5c ^ m5_ht(torch.tensor((2 * inp.astype(np.int16) - 1).astype(np.float32))).argmax(-1).numpy()
        bt = b5c ^ D.predict_exact_integer_bitnet(m5_hb, inp)
        w = lambda pred: (pred != cls5)
        return {"mwpm": w(b5c), "fp32_std": w(st), "fp32_hyb": w(hy), "bit": w(bt)}
    ev = np.random.default_rng(4141); A = []
    for p in PS:
        D.sample_depolarizing(code3, p, 10000, ev)
        s5, c5 = D.sample_depolarizing(code5, p, 8000, ev)
        e = eval_d5(s5, c5)
        A.append({"p": p, **{k: int(v.sum()) for k, v in e.items()}, "n": 8000,
                  "bit_better_only": int((~e["bit"] & e["mwpm"]).sum()), "mwpm_better_only": int((e["bit"] & ~e["mwpm"]).sum())})
    res["d5_script_eval"] = A
    # ---- d=5 eval B: 100,000 shots per p, fresh stream
    ev2 = np.random.default_rng(777); B = []
    for p in PS:
        s5, c5 = D.sample_depolarizing(code5, p, 100000, ev2)
        e = eval_d5(s5, c5)
        B.append({"p": p, **{k: int(v.sum()) for k, v in e.items()}, "n": 100000,
                  "bit_better_only": int((~e["bit"] & e["mwpm"]).sum()), "mwpm_better_only": int((e["bit"] & ~e["mwpm"]).sum())})
    res["d5_big_eval"] = B
    # thresholds as the script defines them (d=3 net vs d=5 net crossing)
    res["thr_script_eval"] = {
        "mwpm": D.find_crossing(PS, [r["mwpm"] for r in d3], [a["mwpm"] / 8000 for a in A]),
        "bit": D.find_crossing(PS, [r["bit"] for r in d3], [a["bit"] / 8000 for a in A]),
        "fp32_hyb": D.find_crossing(PS, [r["fp32"] for r in d3], [a["fp32_hyb"] / 8000 for a in A])}
    res["thr_big_eval"] = {
        "mwpm": D.find_crossing(PS, [r["mwpm"] for r in d3], [a["mwpm"] / 1e5 for a in B]),
        "bit": D.find_crossing(PS, [r["bit"] for r in d3], [a["bit"] / 1e5 for a in B]),
        "fp32_hyb": D.find_crossing(PS, [r["fp32"] for r in d3], [a["fp32_hyb"] / 1e5 for a in B])}
    if specdir is not None:
        specdir.mkdir(parents=True, exist_ok=True)
        l3 = [l.export_int(is_last=(i == len(m3_bit.layers) - 1)) for i, l in enumerate(m3_bit.layers)]
        l5 = [l.export_int(is_last=(i == len(m5_hb.layers) - 1)) for i, l in enumerate(m5_hb.layers)]
        ev3 = np.random.default_rng(4141)
        s3, _ = D.sample_depolarizing(code3, 0.09, 10000, ev3)
        write_spec(specdir / "d3.spec", l3, s3[:2000], D.predict_exact_integer_bitnet(m3_bit, s3[:2000]))
        s5, _ = D.sample_depolarizing(code5, 0.09, 8000, np.random.default_rng(99))
        s5 = s5[:2000]
        b5 = D.lookup_mwpm_batch(lut5, s5, 12); b5c = (2 * b5[:, 0] + b5[:, 1]).astype(np.int64)
        y5 = b5c ^ D.predict_exact_integer_bitnet(m5_hb, np.concatenate([s5, b5], axis=1))
        write_spec(specdir / "d5.spec", l5, s5, y5, np.packbits(lut5, bitorder="little"))
        # reference-free spec for the standalone FP32 timing net (random ternary, same dims as script's dummy)
        dm = D.BitNetQECDecoder(24, 192, 3)
        ld = [l.export_int(is_last=(i == len(dm.layers) - 1)) for i, l in enumerate(dm.layers)]
        write_spec(specdir / "d5std.spec", ld, s5, D.predict_exact_integer_bitnet(dm, s5))
        np.save(specdir / "lut5.npy", lut5)
        # layer inventory for the byte accounting
        res["layers_d3"] = [{k: (v if not hasattr(v, "shape") else list(v.shape)) for k, v in L.items() if k in ("in_dim", "out_dim", "W", "b_q16")} for L in l3]
        res["layers_d5"] = [{k: (v if not hasattr(v, "shape") else list(v.shape)) for k, v in L.items() if k in ("in_dim", "out_dim", "W", "b_q16")} for L in l5]
    json.dump(res, open(OUT, "w"), indent=1)
    print("done seed", seed, res["train_sec"], "s")

elif mode == "cpp":
    specdir = Path(sys.argv[3])
    binp = Path(sys.argv[3]) / "qec_bin"
    subprocess.run(["clang++", "-O3", "-std=c++17", "-mcpu=native", "research/cryo_bitnet_qec_cpu.cpp", "-o", str(binp)], check=True)
    out = {}
    for tag, spec in [("D3", "d3.spec"), ("D5", "d5.spec"), ("D5STD", "d5std.spec")]:
        runs = []
        for _ in range(7):
            p = subprocess.run([str(binp), tag, str(specdir / spec)], capture_output=True, text=True, check=True)
            d = {}
            for line in (p.stdout + p.stderr).strip().splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    try: d[k.split("_", 1)[1] if k.startswith(tag + "_") else k] = float(v)
                    except ValueError: d[k] = v
            runs.append(d)
        out[tag] = runs
    json.dump(out, open(OUT, "w"), indent=1)
    for tag, runs in out.items():
        print(tag, [round(r.get("BITNET_NS", -1), 1) for r in runs], "fp32 vec", [round(r.get("FP32_NS", -1), 1) for r in runs], "exact", [int(r.get("EXACT_MATCHES", -1)) for r in runs])

elif mode == "bytes":
    specs = json.load(open(sys.argv[3]))
    out = {}
    for name, key in [("d3", "layers_d3"), ("d5", "layers_d5")]:
        L = specs[key]
        w = sum(l["in_dim"] * l["out_dim"] for l in L)
        biases = sum(l["out_dim"] for l in L)
        out[name] = {"weights": w, "packed_ternary_B": (w + 3) // 4, "bias_int32_B": 4 * biases, "mul_q16_int32_B": 4 * len(L),
                     "layers": len(L)}
    json.dump(out, open(OUT, "w"), indent=1); print(out)

if mode == "lut":
    # plain lookup-table decoders timed in the same loop shape as the engine: d=3 ML table (256 x 2 bits = 64 B), d=5 two lookups in the 512 B MWPM table
    specdir = Path(sys.argv[3]); specdir.mkdir(parents=True, exist_ok=True)
    code3, code5 = D.build_rotated_css_surface_code(3), D.build_rotated_css_surface_code(5)
    ml = d3_tables(code3, 0.09).argmax(1)
    lut5 = D.build_exact_single_sector_crystal_lut(code5)
    rng = np.random.default_rng(5)
    s3 = rng.integers(0, 256, 2000); s5z = rng.integers(0, 4096, 2000); s5x = rng.integers(0, 4096, 2000)
    with open(specdir / "lut.txt", "w") as f:
        f.write(" ".join(map(str, ml)) + "\n" + " ".join(map(str, lut5)) + "\n")
        f.write(" ".join(map(str, s3)) + "\n" + " ".join(map(str, s5z)) + "\n" + " ".join(map(str, s5x)) + "\n")
    src = Path("errata/d41_lut_bench.cpp"); binp = specdir / "lut_bin"
    subprocess.run(["clang++", "-O3", "-std=c++17", "-mcpu=native", str(src), "-o", str(binp)], check=True)
    runs = []
    for _ in range(7):
        p = subprocess.run([str(binp), str(specdir / "lut.txt")], capture_output=True, text=True, check=True)
        runs.append(dict(l.split("=") for l in p.stdout.split()))
    json.dump(runs, open(OUT, "w"), indent=1); print(runs)

if mode == "merge":
    # python3 -I errata/d41_rerun.py merge OUT.json DIR   (DIR holds t<seed>.json from `train` and d3_<seed>.json from `d3`; the d=3 exact error comes from d3_*.json,
    # the first ten `train` runs predate a one-line fix of the d=3 table in this script, their own d3_exact block is ignored; d=5 parts are unaffected)
    d = Path(sys.argv[3]); out = {}
    for s in [41, 7, 19, 1, 2, 3, 4, 5, 6, 8, 9, 101]:
        t = json.load(open(d / f"t{s}.json")); e3 = json.load(open(d / f"d3_{s}.json"))["d3_exact"]
        A, B = t["d5_script_eval"], t["d5_big_eval"]
        cr = lambda key, L, n: D.find_crossing(PS, [x[{"mwpm": "mwpm", "bit": "bit", "fp32_hyb": "fp32"}[key]] for x in e3], [a[key] / n for a in L])
        out[str(s)] = {"d3_exact": e3, "d5_script_eval": A, "d5_big_eval": B, "train_sec": t["train_sec"],
                       "thr_script_eval": {k: cr(k, A, 8000) for k in ("mwpm", "bit", "fp32_hyb")},
                       "thr_big_eval": {k: cr(k, B, 100000) for k in ("mwpm", "bit", "fp32_hyb")}}
    json.dump(out, open(OUT, "w"), indent=1); print("merged", len(out))

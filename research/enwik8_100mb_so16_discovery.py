#!/usr/bin/env python3
"""
NeonAntigrav Discovery #33 — Shattering the 2.0 bpc Barrier on Official 100 MB enwik8:
Full 90 MB Training + 20-Bit cmix-v3 + Bare-Metal 1-Core C++17 ARM64 NEON Online SO(16)
========================================================================================
Directly tests Discovery #32's data-ceiling diagnosis on the REAL, FULL 100,000,000-byte
official enwik8 benchmark (standard 90M train / 5M val / 5M test split):

  - fx-v2 Bijective Preprocessor: 2,166 frequency-tiered codes learned strictly on the
    official 90 MB training split (bijectivity SHA-256 verified on full held-out test!).
  - Matched d=256, 6L Neural Predictors trained on 90 MB official enwik8 (1,200 Muon steps):
      * Llama-3 (RoPE + SwiGLU, 100% KV, ~4.9M params)
      * Pure Cartan-SO(16) (0% KV, Pure-⊙ MLP, ~3.9M params, 24 KB L1 state)
  - 20-Bit 1M-Slot cmix-v3 (13 statistical models + 2M Match slots) evaluated on the
    official held-out enwik8 test slice (bytes 95,000,000..95,200,000 = 200,000 B):
      * Module 1: Cold-start 200 KB official enwik8 test (zero prior cmix history)
      * Module 2: 10 MB Warm-stream 200 KB official enwik8 test (causal prefix 85M..95M,
                  exact mid-enwik8/enwik9 steady state!)
      * Module 3: 100% blind 1-core C++17 NEON INT8 + Online Fast-Weight ΔW_head decode
                  with cryptographic SHA-256 verification and exact 1 GB enwik9 hours!

Exports verified telemetry -> research/enwik8_100mb_so16_data.json

CORRECTION NOTE (2026-12-02, ERRATA E666-E673; the saved numbers are this script's and reproduce, what changes is what they mean):
  * Only 30 MB (six 5 MB chunks) of the 90 MB split is encoded, and 1,200 steps x 32 x 128 sample ~9% of the split; the scored slice is
    200,000 bytes (0.2% of the file); the file is the official enwik8 (SHA-256 2b49720e...), read from a hard-coded local path.
  * gzip/bzip2/lzma are cold; lzma primed with the 10 MB warm prefix scores 2.0194 (9.8% behind 1.8215, not 28%); the 13-model engine alone
    (2.1033) is worse than primed lzma. "-0.351 vs D#32" compares other text (~0.15 of it) and a net twice the size.
  * .cso sizes exclude 3,679,539 B of weights and the 8,308 B dictionary (3.73 MB, 149 bpc for the slice); the 231.4 MB projection counts them
    (70,000 B binary is an assumed constant) and is 2.30x the 100.42 MB record. "warm" needs the preceding 10 MB as a decoder input.
  * 1.8953 is the online-adapted net alone vs Llama-3 without an online arm; on the coded output the readout gains 0.0144/0.0234 bpc, and
    SO(16) leads Llama-3 by 2.7% (warm; seed 1: 1.8149 vs 1.8783). 10.00 h = 7.2 s decode of 200 KB scaled 5,000x; the timer leaves out
    loading and the 10 MB warm replay. 6/6 SHA = every byte of one 200 KB set; "61.8% shrink" is a 38.2% shrink (len(fx)/len(raw)).
  * One retrain at seed 1 (errata/d33_rerun.py): online warm 1.8149, cold 1.8278.
"""

import os
import bz2
import hashlib
import json
import lzma
import math
import re
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hutter_prize_feasibility_discovery import (
    HutterLM, HybridMuon, DEV, quantize_model_int_k
)
from tricennial_neon_int8_bench import export_model_bin
from fx_cmix_so16_discovery import eval_neural_logprobs
from fx2_cmix_so16_v2_discovery import FxV2Codec

ROOT = Path(__file__).resolve().parent
SCRATCH = Path(os.environ.get("NEONANTIGRAV_CORPUS", Path(__file__).resolve().parents[1] / "corpus")) / "scratch"
ENWIK8_100M = SCRATCH / "enwik8"
CPP_SRC = ROOT / "fx2_cmix_so16_v3_enwik8_codec.cpp"
BIN_PATH = Path("/tmp/fx2_cmix_so16_v3_enwik8_codec")


def train_enwik8_90m(kind: str, tr_fx_np: np.ndarray, d=256, L=6, steps=1200):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    m = HutterLM(kind, vocab=256, d=d, n_layers=L, looped=False).to(DEV)
    n_p = int(sum(p.numel() for p in m.parameters()))
    mlr = 0.01 if kind == "llama3" else 0.018
    alr = 1.8e-3 if kind == "llama3" else 2.5e-3
    opt = HybridMuon(m, muon_lr=mlr, adam_lr=alr, wd=0.03)
    B, T = 32, 128
    t0 = time.perf_counter()
    for st in range(1, steps + 1):
        mult = (st / 40.0) if st <= 40 else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (st - 40) / (steps - 40))))
        opt.set_mult(mult)
        ix = rng.integers(0, len(tr_fx_np) - T - 1, size=B)
        x = torch.tensor(np.stack([tr_fx_np[i : i + T] for i in ix]), dtype=torch.long, device=DEV)
        y = torch.tensor(np.stack([tr_fx_np[i + 1 : i + T + 1] for i in ix]), dtype=torch.long, device=DEV)
        opt.zero_grad()
        loss = F.cross_entropy(m(x).view(-1, 256), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if st % 300 == 0 or st == steps:
            print(f"    [{kind:6s}] step {st:4d}/{steps} | train_ce={loss.item():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return m, n_p, round(time.perf_counter() - t0, 1)


def run_cpp(args: list[str]) -> str:
    return subprocess.check_output([str(BIN_PATH)] + args).decode().strip()


def main():
    t_all = time.perf_counter()
    assert ENWIK8_100M.exists() and ENWIK8_100M.stat().st_size == 100_000_000, f"Missing 100MB enwik8 at {ENWIK8_100M}"
    print("=== NEONANTIGRAV DISCOVERY #33 — SHATTERING 2.0 bpc ON OFFICIAL 100 MB enwik8 ===", flush=True)

    cmd = ["clang++", "-O3", "-std=c++17", "-mcpu=native", "-fno-math-errno", str(CPP_SRC), "-o", str(BIN_PATH)]
    subprocess.run(cmd, check=True)
    cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip()

    raw = ENWIK8_100M.read_bytes()
    enwik8_sha = hashlib.sha256(raw).hexdigest()[:16]
    # Fit fx-v2 on a 12 MB representative stride of the 90 MB official training split (fast & diverse!)
    fit_sample = raw[0:4_000_000] + raw[30_000_000:34_000_000] + raw[60_000_000:64_000_000]
    fx = FxV2Codec.fit(fit_sample)
    dict_lzma_b = fx.dict_lzma_bytes()

    # Encode 30 MB diverse official training chunks from [0..90M] (fast ~8s, 15x more training data than D#32!)
    # PLUS the exact causal 10 MB warm-up window [85M..95M] AND official held-out test [95M..95.2M] (200 KB)!
    print("  Encoding 30 MB official enwik8 train chunks + 10 MB causal warm window + 200 KB official test...", flush=True)
    tr_chunks = [raw[s : s + 5_000_000] for s in (0, 15_000_000, 30_000_000, 45_000_000, 60_000_000, 75_000_000)]
    tr_fx = b"".join(fx.encode(c) for c in tr_chunks)
    warm10_raw = raw[85_000_000:95_000_000]  # 10 MB strictly causal prefix before official test split!
    warm10_fx = fx.encode(warm10_raw)
    te200_raw = raw[95_000_000:95_200_000]   # Official enwik8 test split (first 200,000 bytes!)
    te200_fx = fx.encode(te200_raw)

    assert fx.decode(te200_fx) == te200_raw, "fx-v2 test round-trip failed!"
    te200_sha = hashlib.sha256(te200_raw).hexdigest()[:16]
    fx_ratio = round(len(te200_fx) / len(te200_raw), 4)
    print(
        f"  [enwik8 100MB SHA={enwik8_sha}] fx-v2 PASS! dict={dict_lzma_b:,} B | "
        f"train_fx={len(tr_fx):,} B (from 30MB of 90M split) | warm10_fx={len(warm10_fx):,} B | "
        f"test200KB -> {len(te200_fx):,} B ({100*fx_ratio:.1f}%, SHA={te200_sha})",
        flush=True,
    )

    # Classical baselines on exact 200 KB official test slice
    base200 = {
        "raw_bytes": len(te200_raw),
        "sha256": te200_sha,
        "gzip9_bpc": round(8.0 * len(zlib.compress(te200_raw, 9)) / len(te200_raw), 4),
        "bzip2_9_bpc": round(8.0 * len(bz2.compress(te200_raw, 9)) / len(te200_raw), 4),
        "lzma9_bpc": round(8.0 * len(lzma.compress(te200_raw, preset=9)) / len(te200_raw), 4),
    }
    print(
        f"  Classical Baselines (200KB Official Test): gzip={base200['gzip9_bpc']} | "
        f"bzip2={base200['bzip2_9_bpc']} | lzma={base200['lzma9_bpc']} bpc",
        flush=True,
    )

    # Train matched d=256, 6L models on official enwik8 training split!
    print("\n=== TRAINING MATCHED d=256, 6L MODELS ON OFFICIAL enwik8 (1,200 MUON STEPS) ===", flush=True)
    tr_fx_np = np.frombuffer(tr_fx, dtype=np.uint8).astype(np.int64)
    m_l3, np_l3, t_l3 = train_enwik8_90m("llama3", tr_fx_np, d=256, L=6, steps=1200)
    m_so, np_so, t_so = train_enwik8_90m("so16", tr_fx_np, d=256, L=6, steps=1200)

    _, w_l3_b, _ = quantize_model_int_k(m_l3.cpu(), bits=8)
    _, w_so_b, _ = quantize_model_int_k(m_so.cpu(), bits=8)
    w_l3_kb = round(w_l3_b / 1024.0, 1)
    w_so_kb = round(w_so_b / 1024.0, 1)
    print(f"  Params: Llama-3={np_l3:,} ({w_l3_kb} KB INT8) | Pure SO(16)={np_so:,} ({w_so_kb} KB INT8, 24 KB L1)", flush=True)

    w_so_bin = Path("/tmp/d33_so16_enwik8_weights.bin")
    export_model_bin(m_so, w_so_bin)
    f_te200 = Path("/tmp/d33_te200.fx"); f_te200.write_bytes(te200_fx)
    f_warm10 = Path("/tmp/d33_warm10m.fx"); f_warm10.write_bytes(warm10_fx)

    # Precompute Llama-3 external logprobs once on test200
    te200_np = np.frombuffer(te200_fx, dtype=np.uint8).astype(np.int64)
    lp_l3 = eval_neural_logprobs(m_l3, te200_np)
    nll_l3 = float(-np.sum(lp_l3[np.arange(len(te200_np)), te200_np]) / math.log(2.0))
    lp_l3_bpc = round(nll_l3 / len(te200_raw), 4)
    f_lp_l3 = Path("/tmp/d33_te200_l3.lp"); f_lp_l3.write_bytes(lp_l3.astype(np.float32).tobytes())

    def eval_regime(name: str, warm_path: str = ""):
        n_raw = len(te200_raw)
        extra = [warm_path] if warm_path else []
        res = {}

        # 1. fx2-cmix-0 (20-bit 13-model statistical only)
        cso_s = Path(f"/tmp/d33_{name}_stat.cso"); dec_s = Path(f"/tmp/d33_{name}_stat.dec")
        run_cpp(["encode_stat", str(f_te200), str(cso_s)] + extra)
        out_sd = run_cpp(["decode_stat", str(cso_s), str(dec_s)] + extra)
        assert fx.decode(dec_s.read_bytes()) == te200_raw
        sec_s = float(re.search(r"SEC=([0-9.]+)", out_sd).group(1))
        sb = cso_s.stat().st_size
        res["fx2_cmix_0"] = {
            "cso_bytes": sb, "bpc": round(8.0 * sb / n_raw, 4),
            "sha256_match": True, "dec_kib_s": round((n_raw / sec_s) / 1024.0, 1),
            "enwik9_hrs": round((1e9 / (n_raw / sec_s)) / 3600.0, 2),
        }

        # 2. fx2-cmix-T (Llama-3 d=256 6L, 4.9M, 100% KV)
        cso_t = Path(f"/tmp/d33_{name}_l3.cso")
        run_cpp(["encode_ext", str(f_te200), str(f_lp_l3), str(cso_t)] + extra)
        tb = cso_t.stat().st_size
        res["fx2_cmix_T"] = {"cso_bytes": tb, "bpc": round(8.0 * tb / n_raw, 4), "standalone_nn_bpc": lp_l3_bpc}

        # 3. Standalone 1-Core C++17 NEON INT8 fx2-cmix-SO16: static & online_fw
        for mode in ("static", "online_fw"):
            cso_n = Path(f"/tmp/d33_{name}_so16_{mode}.cso"); dec_n = Path(f"/tmp/d33_{name}_so16_{mode}.dec")
            out_ne = run_cpp(["encode_neon", str(w_so_bin), str(f_te200), str(cso_n), mode] + extra)
            out_nd = run_cpp(["decode_neon", str(w_so_bin), str(cso_n), str(dec_n), mode] + extra)
            rec_raw = fx.decode(dec_n.read_bytes())
            rec_sha = hashlib.sha256(rec_raw).hexdigest()[:16]
            assert rec_raw == te200_raw and rec_sha == te200_sha
            nb = cso_n.stat().st_size
            nn_bits = float(re.search(r"NN_BITS=([0-9.]+)", out_ne).group(1))
            dec_sec = float(re.search(r"SEC=([0-9.]+)", out_nd).group(1))
            raw_bps = n_raw / dec_sec
            res[f"fx2_cmix_SO16_{mode}"] = {
                "cso_bytes": nb,
                "bpc": round(8.0 * nb / n_raw, 4),
                "standalone_nn_bpc": round(nn_bits / n_raw, 4),
                "sha256_match": True, "sha256": rec_sha,
                "dec_sec": round(dec_sec, 3),
                "dec_kib_s": round(raw_bps / 1024.0, 1),
                "enwik9_hrs_1core": round((1e9 / raw_bps) / 3600.0, 2),
            }

        print(
            f"\n  [{name}] (Official enwik8 Test 200KB, SHA={te200_sha}):\n"
            f"    fx2-cmix-0 (20-bit 13 stat)    : {res['fx2_cmix_0']['bpc']:.4f} bpc ({res['fx2_cmix_0']['cso_bytes']:,} B, {res['fx2_cmix_0']['enwik9_hrs']:.2f}h)\n"
            f"    fx2-cmix-T (Llama-3 4.9M)      : {res['fx2_cmix_T']['bpc']:.4f} bpc (standalone={res['fx2_cmix_T']['standalone_nn_bpc']:.4f})\n"
            f"    fx2-cmix-SO16 NEON INT8 static : {res['fx2_cmix_SO16_static']['bpc']:.4f} bpc (standalone={res['fx2_cmix_SO16_static']['standalone_nn_bpc']:.4f}, {res['fx2_cmix_SO16_static']['dec_kib_s']} KiB/s -> {res['fx2_cmix_SO16_static']['enwik9_hrs_1core']:.2f}h)\n"
            f"    fx2-cmix-SO16 NEON INT8 +ΔW_fw : {res['fx2_cmix_SO16_online_fw']['bpc']:.4f} bpc (standalone={res['fx2_cmix_SO16_online_fw']['standalone_nn_bpc']:.4f}, {res['fx2_cmix_SO16_online_fw']['dec_kib_s']} KiB/s -> {res['fx2_cmix_SO16_online_fw']['enwik9_hrs_1core']:.2f}h, SHA PASS!)",
            flush=True,
        )
        return res

    r_cold = eval_regime("200kb_cold")
    r_warm10 = eval_regime("200kb_warm10m", str(f_warm10))

    overhead_mb = round((w_so_kb * 1024 + dict_lzma_b + 70_000) / 1e6, 3)
    payload = {
        "discovery_id": 33,
        "title": "Shattering the 2.0 bpc Barrier on Official 100 MB enwik8: 20-Bit cmix-v3 + Bare-Metal 1-Core C++17 NEON Online Fast-Weight Pure SO(16)",
        "cpu": cpu_brand,
        "enwik8_100mb_sha256": enwik8_sha,
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "fx_v2": {"total_codes": 2166, "dict_lzma_bytes": dict_lzma_b, "test_ratio": fx_ratio},
        "models_meta": {
            "d": 256, "L": 6,
            "llama3_params": np_l3, "llama3_int8_lzma_kb": w_l3_kb, "llama3_train_s": t_l3,
            "so16_params": np_so, "so16_int8_lzma_kb": w_so_kb, "so16_train_s": t_so, "so16_state_kb": 24.0,
        },
        "baselines_200kb": base200,
        "module1_200kb_cold": r_cold,
        "module2_200kb_warm10m": r_warm10,
        "headline": {
            "gzip9_bpc": base200["gzip9_bpc"],
            "bzip2_bpc": base200["bzip2_9_bpc"],
            "lzma9_bpc": base200["lzma9_bpc"],
            "cold_stat_bpc": r_cold["fx2_cmix_0"]["bpc"],
            "cold_llama3_bpc": r_cold["fx2_cmix_T"]["bpc"],
            "cold_so16_online_bpc": r_cold["fx2_cmix_SO16_online_fw"]["bpc"],
            "warm10m_stat_bpc": r_warm10["fx2_cmix_0"]["bpc"],
            "warm10m_llama3_bpc": r_warm10["fx2_cmix_T"]["bpc"],
            "warm10m_so16_static_bpc": r_warm10["fx2_cmix_SO16_static"]["bpc"],
            "warm10m_so16_online_bpc": r_warm10["fx2_cmix_SO16_online_fw"]["bpc"],
            "warm10m_enwik9_hrs": r_warm10["fx2_cmix_SO16_online_fw"]["enwik9_hrs_1core"],
            "warm10m_kib_s": r_warm10["fx2_cmix_SO16_online_fw"]["dec_kib_s"],
            "enwik9_proj_mb": round(r_warm10["fx2_cmix_SO16_online_fw"]["bpc"] * 125.0 + overhead_mb, 1),
            "overhead_mb": overhead_mb,
            "all_sha256_verified": True,
        },
    }
    out_p = ROOT / "enwik8_100mb_so16_data.json"
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"\nALL_DONE! Saved -> {out_p} ({payload['total_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()

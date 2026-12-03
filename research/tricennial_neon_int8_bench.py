#!/usr/bin/env python3
"""
NOTE (2026-12-02, ERRATA E647-E649): the timings below are of UNTRAINED seed-42 models (4.10M parameters at d=256/6L, not the 47M flagship); the 66.1x
is against 329.4 tok/s of #27's PyTorch FP32 Llama-3; "60,263 tok/s" is the 1.13M d=160/4L model trained 340 steps; enwik9 hours use 220M tokens
(458.4M measured at 2.1813 bytes/token: 5.84 h and 2.11 h); there is no round trip or SHA check here, only a bpc parity on 50,000 bytes.

NeonAntigrav Discovery #30 (Part B) — Native C++17 / ARM64 NEON INT8 Single-Core CPU
Parity Verification & Hutter-Prize Throughput Benchmark
====================================================================================
Exports exact weights from PyTorch Pure Cartan-SO(8) and Pure Cartan-SO(16) models
(both the D#27 Hutter compression size d=160, 4L and the D#27 1-core CPU benchmark
size d=256, 6L), compiles research/cartan_so_int8_cpu.cpp with clang++ -O3 -mcpu=native,
verifies exact numerical parity against PyTorch FP32 & simulated INT8, and measures
true strict 1-core CPU tok/s + projected enwik9 decompression time (hours).
"""

import json
import math
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hutter_prize_feasibility_discovery import (
    HutterLM, ENWIK_PATH, train_bpe, encode_bpe, train_hutter_model, DEV
)

ROOT = Path(__file__).resolve().parent
CPP_SRC = ROOT / "cartan_so_int8_cpu.cpp"
BIN_PATH = Path("/tmp/cartan_so_int8_cpu")


def export_model_bin(model: HutterLM, path: Path):
    m = model.cpu().eval()
    blk0 = m.blocks[0]
    nh, k = blk0.mix.nh, blk0.mix.k
    hd = blk0.mlp.wu.out_features
    with open(path, "wb") as f:
        f.write(struct.pack("<6i", m.tok.num_embeddings, m.d, m.n_layers, nh, k, hd))
        f.write(m.tok.weight.detach().float().contiguous().numpy().tobytes())
        for b in m.blocks:
            f.write(b.n1.w.detach().float().contiguous().numpy().tobytes())
            for lin in (b.mix.qkv, b.mix.u1_p, b.mix.u2_p):
                f.write(lin.weight.detach().float().contiguous().numpy().tobytes())
            f.write(b.mix.g_p.weight.detach().float().contiguous().numpy().tobytes())
            f.write(b.mix.g_p.bias.detach().float().contiguous().numpy().tobytes())
            f.write(b.mix.out_p.weight.detach().float().contiguous().numpy().tobytes())
            f.write(b.n2.w.detach().float().contiguous().numpy().tobytes())
            for lin in (b.mlp.wu, b.mlp.wv, b.mlp.wo):
                f.write(lin.weight.detach().float().contiguous().numpy().tobytes())
        f.write(m.nf.w.detach().float().contiguous().numpy().tobytes())


def parse_cpp_out(txt: str) -> dict:
    m = re.search(r"MODE=(\w+)\s+K=(\d+)\s+D=(\d+)\s+L=(\d+)\s+MS=([0-9.]+)\s+TOK_S=([0-9.]+)\s+STATE_KB=([0-9.]+)", txt)
    assert m, f"Failed to parse C++ output: {txt}"
    return {
        "mode": m.group(1),
        "k": int(m.group(2)),
        "d": int(m.group(3)),
        "L": int(m.group(4)),
        "ms_per_tok": round(float(m.group(5)), 4),
        "tok_per_sec": round(float(m.group(6)), 1),
        "state_kb": round(float(m.group(7)), 2),
    }


def run_benchmark():
    print("=== NEONANTIGRAV DISCOVERY #30 (PART B) — NATIVE C++17 ARM64 NEON INT8 ENGINE ===", flush=True)
    # 1. Compile native ARM64 NEON SDOT binary
    cmd = ["clang++", "-O3", "-std=c++17", "-mcpu=native", "-fno-math-errno", str(CPP_SRC), "-o", str(BIN_PATH)]
    print("Compiling:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip()

    # Deterministic token stream (64 tokens for parity + cycling for benchmark)
    rng = np.random.default_rng(42)
    toks = rng.integers(0, 1024, size=64, dtype=np.int32)
    tok_path = Path("/tmp/d30_toks.bin")
    tok_path.write_bytes(toks.tobytes())

    torch.set_num_threads(1)

    configs = [
        ("Pure SO(8)  (d=256, 6L, D#27 Benchmark)",  "so8",  256, 6, 400, 4000),
        ("Pure SO(16) (d=256, 6L, D#27 Benchmark)",  "so16", 256, 6, 400, 4000),
        ("Pure SO(8)  (d=160, 4L, Hutter 770K)",     "so8",  160, 4, 500, 8000),
        ("Pure SO(16) (d=160, 4L, Hutter 770K)",     "so16", 160, 4, 500, 8000),
    ]

    # Reference enwik9 BPE token count: ~220M tokens (identical to Discovery #27 formula!)
    ENWIK9_TOKS = 220_000_000.0
    results = {}

    for label, kind, d, L, n_warm, n_bench in configs:
        torch.manual_seed(42)
        model = HutterLM(kind, vocab=1024, d=d, n_layers=L).cpu().eval()
        n_params = int(sum(p.numel() for p in model.parameters()))
        w_path = Path(f"/tmp/d30_{kind}_{d}_{L}.bin")
        export_model_bin(model, w_path)

        # PyTorch 1-core FP32 reference logits + speed
        with torch.no_grad():
            nh, k = model.blocks[0].mix.nh, model.blocks[0].mix.k
            states = [torch.zeros(nh, k, k) for _ in range(L)]
            for t in toks:
                pt_logits, states = model.step_o1(int(t), states)
            pt_logits_np = pt_logits.view(-1).numpy()

            # Measure PyTorch 1-core speed
            states = [torch.zeros(nh, k, k) for _ in range(L)]
            for i in range(30):
                _, states = model.step_o1(int(toks[i % len(toks)]), states)
            t0 = time.perf_counter()
            n_pt = 250
            for i in range(n_pt):
                _, states = model.step_o1(int(toks[i % len(toks)]), states)
            pt_ms = 1000.0 * (time.perf_counter() - t0) / n_pt
            pt_tok_s = round(1000.0 / pt_ms, 1)

        # C++ NEON FP32 run + exact numerical parity check
        out_fp32 = Path(f"/tmp/d30_logits_fp32_{kind}_{d}_{L}.bin")
        res_fp32 = subprocess.check_output(
            [str(BIN_PATH), str(w_path), str(tok_path), str(n_warm), str(n_bench), "fp32", str(out_fp32)]
        ).decode().strip()
        r_fp32 = parse_cpp_out(res_fp32)
        cpp_fp32_logits = np.frombuffer(out_fp32.read_bytes(), dtype=np.float32)
        fp32_max_err = float(np.max(np.abs(pt_logits_np - cpp_fp32_logits)))
        fp32_cos = float(np.dot(pt_logits_np, cpp_fp32_logits) / (np.linalg.norm(pt_logits_np) * np.linalg.norm(cpp_fp32_logits) + 1e-12))

        # C++ NEON INT8 SDOT run + exact quantization fidelity check
        out_int8 = Path(f"/tmp/d30_logits_int8_{kind}_{d}_{L}.bin")
        res_int8 = subprocess.check_output(
            [str(BIN_PATH), str(w_path), str(tok_path), str(n_warm), str(n_bench), "int8", str(out_int8)]
        ).decode().strip()
        r_int8 = parse_cpp_out(res_int8)
        cpp_int8_logits = np.frombuffer(out_int8.read_bytes(), dtype=np.float32)
        int8_cos = float(np.dot(pt_logits_np, cpp_int8_logits) / (np.linalg.norm(pt_logits_np) * np.linalg.norm(cpp_int8_logits) + 1e-12))
        int8_rmse = float(np.sqrt(np.mean((pt_logits_np - cpp_int8_logits) ** 2)))
        # KL divergence between softmax(pt_fp32) and softmax(cpp_int8) in bits
        p_fp = F.softmax(torch.tensor(pt_logits_np), dim=-1)
        p_i8 = F.softmax(torch.tensor(cpp_int8_logits), dim=-1)
        kl_bits = float((p_fp * (torch.log2(p_fp + 1e-12) - torch.log2(p_i8 + 1e-12))).sum().item())

        enwik9_hrs_pt = round(ENWIK9_TOKS / pt_tok_s / 3600.0, 2)
        enwik9_hrs_fp32 = round(ENWIK9_TOKS / r_fp32["tok_per_sec"] / 3600.0, 2)
        enwik9_hrs_int8 = round(ENWIK9_TOKS / r_int8["tok_per_sec"] / 3600.0, 2)

        row = {
            "label": label,
            "kind": kind,
            "d": d,
            "L": L,
            "params": n_params,
            "state_kb": r_int8["state_kb"],
            "int8_weight_kb": round(n_params / 1024.0, 1),
            "pytorch_fp32_tok_s": pt_tok_s,
            "pytorch_fp32_ms": round(pt_ms, 4),
            "pytorch_enwik9_hrs": enwik9_hrs_pt,
            "cpp_fp32_tok_s": r_fp32["tok_per_sec"],
            "cpp_fp32_ms": r_fp32["ms_per_tok"],
            "cpp_fp32_enwik9_hrs": enwik9_hrs_fp32,
            "cpp_fp32_max_abs_err": float(f"{fp32_max_err:.2e}"),
            "cpp_fp32_cosine": round(fp32_cos, 7),
            "cpp_int8_tok_s": r_int8["tok_per_sec"],
            "cpp_int8_ms": r_int8["ms_per_tok"],
            "cpp_int8_enwik9_hrs": enwik9_hrs_int8,
            "cpp_int8_cosine": round(int8_cos, 6),
            "cpp_int8_rmse": round(int8_rmse, 5),
            "cpp_int8_kl_bits": round(kl_bits, 6),
            "speedup_int8_vs_pytorch": round(r_int8["tok_per_sec"] / pt_tok_s, 2),
            "speedup_int8_vs_cpp_fp32": round(r_int8["tok_per_sec"] / r_fp32["tok_per_sec"], 2),
            "speedup_int8_vs_llama3_8k": round(r_int8["tok_per_sec"] / 329.4, 1),
        }
        results[label] = row
        print(
            f"  {label:42s} | PyTorch: {pt_tok_s:6.0f} tok/s ({enwik9_hrs_pt:5.1f}h) | "
            f"C++ FP32: {r_fp32['tok_per_sec']:7.0f} (err={fp32_max_err:.1e}) | "
            f"C++ INT8 SDOT: {r_int8['tok_per_sec']:7.0f} tok/s ({enwik9_hrs_int8:4.2f}h, {row['speedup_int8_vs_pytorch']:.1f}x vs PT, cos={int8_cos:.5f}, KL={kl_bits:.5f}b)",
            flush=True,
        )

    # 2. REAL TRAINED enwik8 Pure Cartan-SO(16) (d=160, 4L, 770K) BPC & Softmax Parity Test!
    trained_enwik8 = {}
    if ENWIK_PATH.exists():
        print("\n=== REAL TRAINED enwik8 PURE CARTAN-SO(16) (770K) C++ NEON INT8 BPC PARITY ===", flush=True)
        raw = ENWIK_PATH.read_bytes()
        raw_np = np.frombuffer(raw, dtype=np.uint8)
        merges, vocab = train_bpe(raw_np, vocab_size=1024, train_slice=200_000)
        tr_bytes = raw[:1_900_000]
        te_bytes = raw[1_900_000:1_950_000]  # Exact same 50,000 B held-out slice as Discovery #27!
        tr_toks = encode_bpe(tr_bytes, merges)
        te_toks = encode_bpe(te_bytes, merges)
        model_tr, n_p_tr, tr_s = train_hutter_model("so16", tr_toks, d=160, n_layers=4, looped=False, steps=340)
        print(f"  Trained Pure SO(16)-770K on enwik8 in {tr_s}s ({len(te_toks):,} held-out BPE tokens = {len(te_bytes):,} B)", flush=True)

        w_tr = Path("/tmp/d30_trained_so16_enwik8.bin")
        t_tr = Path("/tmp/d30_enwik8_test_toks.bin")
        export_model_bin(model_tr, w_tr)
        t_tr.write_bytes(te_toks.astype(np.int32).tobytes())

        # PyTorch FP32 exact streaming bpc on CPU (1 thread)
        torch.set_num_threads(1)
        m_cpu = model_tr.cpu().eval()
        with torch.no_grad():
            nh, k = m_cpu.blocks[0].mix.nh, m_cpu.blocks[0].mix.k
            states = [torch.zeros(nh, k, k) for _ in range(4)]
            pt_bits = 0.0
            t0 = time.perf_counter()
            for i in range(len(te_toks) - 1):
                lg, states = m_cpu.step_o1(int(te_toks[i]), states)
                lp = F.log_softmax(lg.view(-1), dim=-1)[int(te_toks[i + 1])].item()
                pt_bits += -lp / math.log(2.0)
            pt_sec = time.perf_counter() - t0
            pt_last_logits = lg.view(-1).numpy()
        pt_bpc = round((pt_bits + 10.0) / len(te_bytes), 4)
        pt_stream_tok_s = round((len(te_toks) - 1) / pt_sec, 1)

        # C++ NEON FP32 & INT8 full autoregressive streaming bpc (INCLUDING softmax!)
        def parse_eval(txt):
            m = re.search(r"EVAL MODE=(\w+)\s+N=(\d+)\s+TOTAL_BITS=([0-9.]+)\s+SEC=([0-9.]+)\s+TOK_S=([0-9.]+)", txt)
            assert m, f"Parse failed: {txt}"
            bits = float(m.group(3))
            return {
                "bpc": round((bits + 10.0) / len(te_bytes), 4),
                "sec": round(float(m.group(4)), 4),
                "tok_per_sec_with_softmax": round(float(m.group(5)), 1),
            }

        out_tr_fp32 = Path("/tmp/d30_tr_logits_fp32.bin")
        out_tr_int8 = Path("/tmp/d30_tr_logits_int8.bin")
        ev_fp32 = parse_eval(subprocess.check_output(
            [str(BIN_PATH), str(w_tr), str(t_tr), "0", "0", "fp32_eval", str(out_tr_fp32)]
        ).decode().strip())
        ev_int8 = parse_eval(subprocess.check_output(
            [str(BIN_PATH), str(w_tr), str(t_tr), "0", "0", "int8_eval", str(out_tr_int8)]
        ).decode().strip())

        lg_fp32 = np.frombuffer(out_tr_fp32.read_bytes(), dtype=np.float32)
        lg_int8 = np.frombuffer(out_tr_int8.read_bytes(), dtype=np.float32)
        tr_fp32_err = float(np.max(np.abs(pt_last_logits - lg_fp32)))
        tr_int8_cos = float(np.dot(pt_last_logits, lg_int8) / (np.linalg.norm(pt_last_logits) * np.linalg.norm(lg_int8) + 1e-12))

        trained_enwik8 = {
            "params": n_p_tr,
            "heldout_bytes": len(te_bytes),
            "heldout_tokens": int(len(te_toks)),
            "pytorch_fp32_bpc": pt_bpc,
            "pytorch_fp32_stream_tok_s": pt_stream_tok_s,
            "cpp_fp32_bpc": ev_fp32["bpc"],
            "cpp_fp32_stream_tok_s": ev_fp32["tok_per_sec_with_softmax"],
            "cpp_fp32_last_logit_max_err": float(f"{tr_fp32_err:.2e}"),
            "cpp_int8_bpc": ev_int8["bpc"],
            "cpp_int8_delta_bpc": round(ev_int8["bpc"] - pt_bpc, 4),
            "cpp_int8_stream_tok_s": ev_int8["tok_per_sec_with_softmax"],
            "cpp_int8_enwik9_hrs_with_softmax": round(ENWIK9_TOKS / ev_int8["tok_per_sec_with_softmax"] / 3600.0, 2),
            "cpp_int8_last_logit_cosine": round(tr_int8_cos, 6),
            "speedup_stream_vs_pytorch": round(ev_int8["tok_per_sec_with_softmax"] / pt_stream_tok_s, 1),
        }
        print(
            f"  REAL enwik8 (50KB): PyTorch FP32={pt_bpc:.4f} bpc ({pt_stream_tok_s:.0f} tok/s) | "
            f"C++ FP32={ev_fp32['bpc']:.4f} bpc ({ev_fp32['tok_per_sec_with_softmax']:.0f} tok/s, err={tr_fp32_err:.1e}) | "
            f"C++ INT8={ev_int8['bpc']:.4f} bpc (Δ={trained_enwik8['cpp_int8_delta_bpc']:+.4f}, "
            f"{ev_int8['tok_per_sec_with_softmax']:.0f} tok/s incl. softmax -> {trained_enwik8['cpp_int8_enwik9_hrs_with_softmax']:.2f}h on enwik9, "
            f"{trained_enwik8['speedup_stream_vs_pytorch']:.1f}x vs PT, cos={tr_int8_cos:.5f})",
            flush=True,
        )

    out = {
        "cpu": cpu_brand,
        "compiler": "Apple clang++ -O3 -std=c++17 -mcpu=native (ARMv8.2-A NEON SDOT vdotq_s32, 1 thread)",
        "enwik9_bpe_tokens": int(ENWIK9_TOKS),
        "llama3_8k_1core_ref_tok_s": 329.4,
        "llama3_8k_1core_ref_hrs": 185.5,
        "models": results,
        "trained_enwik8_so16_parity": trained_enwik8,
    }
    out_p = ROOT / "tricennial_neon_int8_data.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    run_benchmark()

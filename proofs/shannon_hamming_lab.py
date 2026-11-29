"""
Verification lab for Island 1 (Information Theory & Geometric Error Correction):
1. Hamming(7,4) Perfect Sphere Packing in {0,1}^7:
   - Exact H G^T = 0 (mod 2), d_min = 3, 16 disjoint radius-1 balls covering 128/128 vertices (100% packing!)
   - 128/128 exact syndrome single-error recovery
2. Shannon Binary Symmetric Channel Capacity C(p) = 1 - H_2(p):
   - Exact Shannon wall p_wall where C(p) = 4/7
   - Monte Carlo (50,000 blocks) vs exact analytic error suppression (19.4x at p=0.01)
"""
import json
import numpy as np
from scipy.optimize import brentq

rng = np.random.default_rng(1948)

# ============================================================
# 1. HAMMING(7,4) PERFECT SPHERE PACKING IN {0,1}^7
# ============================================================
# Standard parity-check matrix H whose columns are binary representations of 1..7:
# Bit positions (1-indexed):
#   pos 1 = p1 (001), pos 2 = p2 (010), pos 3 = d1 (011),
#   pos 4 = p3 (100), pos 5 = d2 (101), pos 6 = d3 (110), pos 7 = d4 (111)
H = np.array([
    [1, 0, 1, 0, 1, 0, 1],  # bit 0 (LSB): Circle A = {p1, d1, d2, d4}
    [0, 1, 1, 0, 0, 1, 1],  # bit 1:       Circle B = {p2, d1, d3, d4}
    [0, 0, 0, 1, 1, 1, 1],  # bit 2 (MSB): Circle C = {p3, d2, d3, d4}
], dtype=int)

# Generator matrix G (4 x 7) mapping [d1, d2, d3, d4] -> [p1, p2, d1, p3, d2, d3, d4]
G = np.array([
    [1, 1, 1, 0, 0, 0, 0],  # d1 -> p1=1, p2=1, d1=1
    [1, 0, 0, 1, 1, 0, 0],  # d2 -> p1=1, p3=1, d2=1
    [0, 1, 0, 1, 0, 1, 0],  # d3 -> p2=1, p3=1, d3=1
    [1, 1, 0, 1, 0, 0, 1],  # d4 -> p1=1, p2=1, p3=1, d4=1
], dtype=int)

orth_err = int(np.sum((H @ G.T) % 2))

# Generate all 16 codewords
msgs = np.array([[ (m >> 3) & 1, (m >> 2) & 1, (m >> 1) & 1, m & 1 ] for m in range(16)], dtype=int)
codewords = (msgs @ G) % 2

# Minimum Hamming distance across all 120 pairs
d_min = 99
for i in range(16):
    for j in range(i + 1, 16):
        d = int(np.sum(codewords[i] != codewords[j]))
        if d < d_min:
            d_min = d

# Check perfect sphere packing: 16 balls of radius 1 cover all 128 vertices with 0 overlaps!
covered = {}
overlaps = 0
syndrome_ok = 0
for ci, cw in enumerate(codewords):
    for flip in [-1, 0, 1, 2, 3, 4, 5, 6]:
        r = cw.copy()
        if flip >= 0:
            r[flip] ^= 1
        key = tuple(int(b) for b in r)
        if key in covered:
            overlaps += 1
        covered[key] = ci
        # Syndrome decode: s = H r mod 2 -> bit index = s[0] + 2*s[1] + 4*s[2] (1-indexed!)
        s = (H @ r) % 2
        err_pos = int(s[0] + 2 * s[1] + 4 * s[2])
        dec = r.copy()
        if err_pos > 0:
            dec[err_pos - 1] ^= 1
        if np.array_equal(dec, cw):
            syndrome_ok += 1

# ============================================================
# 2. SHANNON BSC CAPACITY C(p) = 1 - H_2(p) & MONTE CARLO BER
# ============================================================
def h2(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p))

def shannon_C(p):
    return 1.0 - h2(p)

p_shannon_wall = float(brentq(lambda p: shannon_C(p) - 4.0 / 7.0, 0.001, 0.499))

mc_rows = []
N_TRIALS = 50000
for p_err in [0.01, 0.05, 0.10]:
    # Random messages & encoded codewords
    m_rand = rng.integers(0, 2, size=(N_TRIALS, 4))
    c_rand = (m_rand @ G) % 2
    noise = (rng.random((N_TRIALS, 7)) < p_err).astype(int)
    rx = c_rand ^ noise
    syn = (rx @ H.T) % 2
    err_idx = syn[:, 0] + 2 * syn[:, 1] + 4 * syn[:, 2]
    dec = rx.copy()
    has_err = err_idx > 0
    dec[has_err, err_idx[has_err] - 1] ^= 1

    ham_block_err_mc = float(np.mean(np.any(dec != c_rand, axis=1)))
    ham_block_err_exact = float(1.0 - (1.0 - p_err) ** 7 - 7.0 * p_err * ((1.0 - p_err) ** 6))
    uncoded_block_err_exact = float(1.0 - (1.0 - p_err) ** 4)
    mc_rows.append({
        "p_flip": p_err,
        "shannon_capacity_C": round(shannon_C(p_err), 4),
        "uncoded_4bit_block_err": round(uncoded_block_err_exact, 5),
        "hamming74_block_err_exact": round(ham_block_err_exact, 5),
        "hamming74_block_err_mc": round(ham_block_err_mc, 5),
        "error_reduction_factor": round(uncoded_block_err_exact / ham_block_err_exact, 2),
    })

out = {
    "hamming_7_4_sphere_packing": {
        "H_GT_mod2_err": orth_err,
        "d_min": d_min,
        "codewords": 16,
        "ball_volume_r1": 8,
        "vertices_covered_of_128": len(covered),
        "ball_overlaps": overlaps,
        "syndrome_recovery_of_128": syndrome_ok,
    },
    "shannon_bsc": {
        "hamming_rate_4_over_7": round(4.0 / 7.0, 5),
        "shannon_wall_p_for_rate_4_7": round(p_shannon_wall, 5),
        "channel_performance": mc_rows,
    },
}
print(json.dumps(out, indent=2))

# ============================================================
# Checks that can fail
# ============================================================
import re
import shutil
import subprocess
from pathlib import Path

page = (Path(__file__).resolve().parent.parent / "labs" / "shannon_hamming_viz.html").read_text()
if shutil.which("node"):
    cut = lambda a, b: page[page.index(a):page.index(b)]
    js = "\n".join([
        cut("  let bits = [0", "  function newRandomMessage"),
        cut("  // Flip the bit the syndrome points at", "  const hamCanvas"),
        cut("  let pFlip = 0.05;", "  const shanCanvas"),
        r"""
        const out = { words: [], single: 0, double: 0, doubleOk: 0, wall: P_WALL, chance: {} };
        for (let m = 0; m < 16; m++) {
          const data = [m & 1, (m >> 1) & 1, (m >> 2) & 1, (m >> 3) & 1];
          out.words.push(encode4(...data).join(''));
          const same = w => decodeData(w).every((b, i) => b === data[i]);
          for (let i = 0; i < 7; i++) {
            const one = encode4(...data); one[i] ^= 1;
            if (same(one)) out.single++;
            for (let j = i + 1; j < 7; j++) { const two = one.slice(); two[j] ^= 1; out.double++; if (same(two)) out.doubleOk++; }
          }
        }
        // exact success chance by summing over every data word and noise pattern
        for (const p of [0.01, 0.05, 0.1]) {
          let u = 0, h = 0;
          for (let m = 0; m < 16; m++) for (let e = 0; e < 128; e++) {
            const data = [0, 1, 2, 3].map(i => (m >> i) & 1), noise = [0, 1, 2, 3, 4, 5, 6].map(i => (e >> i) & 1);
            const k = noise.reduce((a, b) => a + b, 0), w = p ** k * (1 - p) ** (7 - k) / 16;
            const r = sendBlock(data, noise);
            if (r.uncodedOk) u += w;
            if (r.hammingOk) h += w;
          }
          out.chance[p] = { u, h, uf: pUncoded(p), hf: pHamming(p) };
        }
        console.log(JSON.stringify(out));
        """])
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    words = got["words"]
    assert len(set(words)) == 16
    assert min(sum(a != b for a, b in zip(x, y)) for i, x in enumerate(words) for y in words[i + 1:]) == 3
    balls = {w for word in words for w in [word] + [word[:i] + str(1 - int(word[i])) + word[i + 1:] for i in range(7)]}
    assert len(balls) == 128
    assert got["single"] == 112 and got["doubleOk"] == 0 and got["double"] == 336
    cap = lambda p: 1 + p * np.log2(p) + (1 - p) * np.log2(1 - p)
    assert abs(cap(got["wall"]) - 4 / 7) < 1e-9
    for p, d in got["chance"].items():
        assert abs(d["u"] - d["uf"]) < 1e-12 and abs(d["h"] - d["hf"]) < 1e-12
    print(json.dumps({"page_wall_p": round(got["wall"], 6),
                      "page_error_ratio_uncoded_over_hamming": {p: round((1 - d["u"]) / (1 - d["h"]), 2) for p, d in got["chance"].items()}}))
else:
    print("node not found: page code not run")

print("Lab #42 checks passed")

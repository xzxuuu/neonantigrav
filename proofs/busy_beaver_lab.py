#!/usr/bin/env python3
"""
Lab #71 — Busy Beaver, a toy halting probability, and description length
========================================================================
1. The step champions for 1-5 states. This script runs 1-4 to the end (and the first 10,000 steps of
   5); the page's own code, run in node, takes the 5-state one to its halt. BB(3)'s step champion
   leaves 5 ones; another 3-state machine, run here, leaves Sigma(3) = 6.
2. A one-counter prefix-free machine. Halting is DECIDABLE for it, so its Omega is computable and
   not random; it only illustrates how Omega is approached from below.
3. Single-bit entropy and a compressor on strings with known short rules. Kolmogorov complexity is
   not computable and no value of it is claimed.
"""

import collections
import math
import zlib
import itertools
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np


# =============================================================================
# 1. EXACT BUSY BEAVER CHAMPIONS BB(1) .. BB(5)
# =============================================================================
# Standard TNF notation: state -> {0: (write, dir, next), 1: (write, dir, next)}
# dir: +1 = R, -1 = L; next = 'H' means HALT
BB_MACHINES = {
    1: {
        "A": {0: (1, 1, "H"), 1: (1, 1, "H")},
    },
    2: {
        "A": {0: (1, 1, "B"), 1: (1, -1, "B")},
        "B": {0: (1, -1, "A"), 1: (1, 1, "H")},
    },
    # S(3) = 21 steps champion (Lin & Rado 1965: 1RB 1RH_1LB 0RC_1LC 1LA -> 21 steps, 5 ones!)
    3: {
        "A": {0: (1, 1, "B"), 1: (1, 1, "H")},
        "B": {0: (1, -1, "B"), 1: (0, 1, "C")},
        "C": {0: (1, -1, "C"), 1: (1, -1, "A")},
    },
    4: {
        "A": {0: (1, 1, "B"), 1: (1, -1, "B")},
        "B": {0: (1, -1, "A"), 1: (0, -1, "C")},
        "C": {0: (1, 1, "H"), 1: (1, -1, "D")},
        "D": {0: (1, 1, "D"), 1: (0, 1, "A")},
    },
    # Historic BB(5) champion (Marxen & Buntrock 1990; Coq-proven exact July 2024: 47,176,870 steps, 4,098 ones!)
    5: {
        "A": {0: (1, 1, "B"), 1: (1, -1, "C")},
        "B": {0: (1, 1, "C"), 1: (1, 1, "B")},
        "C": {0: (1, 1, "D"), 1: (0, -1, "E")},
        "D": {0: (1, -1, "A"), 1: (1, -1, "D")},
        "E": {0: (1, 1, "H"), 1: (0, -1, "A")},
    },
}


def run_tm(table, max_steps=10000):
    tape = collections.defaultdict(int)
    head = 0
    state = "A"
    min_h, max_h = 0, 0
    steps = 0
    while state != "H" and steps < max_steps:
        sym = tape[head]
        write, move, nxt = table[state][sym]
        tape[head] = write
        head += move
        if head < min_h:
            min_h = head
        if head > max_h:
            max_h = head
        state = nxt
        steps += 1
    ones = sum(1 for v in tape.values() if v == 1)
    return {"halted": state == "H", "steps": steps, "ones": ones, "span": max_h - min_h + 1}


def verify_busy_beaver():
    print("=" * 78)
    print("[1] EXACT BUSY BEAVER CHAMPIONS BB(1)..BB(4) & BB(5) (COQ-PROVEN JULY 2024)")
    print("=" * 78)
    expected = {
        1: (1, 1),
        2: (6, 4),
        3: (21, 5),
        4: (107, 13),
    }
    for n in [1, 2, 3, 4]:
        res = run_tm(BB_MACHINES[n], max_steps=500)
        exp_steps, exp_ones = expected[n]
        print(f"  BB({n}): halted={res['halted']} | exact steps S({n}) = {res['steps']:3d} | ones Sigma({n}) = {res['ones']:2d} | tape span = {res['span']:2d}")
        assert res["halted"] and res["steps"] == exp_steps and res["ones"] == exp_ones

    res5 = run_tm(BB_MACHINES[5], max_steps=10000)
    print(
        f"  BB(5): still running at step {res5['steps']:,d} (ones = {res5['ones']}, span = {res5['span']})\n"
        f"         -> Proven exact halting milestone (July 2024): S(5) = 47,176,870 steps, Sigma(5) = 4,098 ones!"
    )
    assert not res5["halted"] and res5["ones"] > 50 and res5["span"] > 80
    return {"bb4": expected[4], "bb5_10k": res5}


# =============================================================================
# 2. CHAITIN'S HALTING PROBABILITY OMEGA (EXACT PREFIX-FREE BINARY VM)
# =============================================================================
# Prefix-free binary instruction grammar (self-delimiting by trailing '00' HALT/END opcode):
#   00 -> END / HALT (terminates program parsing! Guarantees prefix-free code!)
#   01 -> INC register (r += 1)
#   10 -> DEC register (r -= 1; halts immediately if r < 0!)
#   11 -> LOOP_BACK (if r != 0, jump back to instruction 0; else continue!)
# Because EVERY valid program is a sequence of 2-bit opcodes in {01, 10, 11}
# terminated by the unique delimiter '00', NO valid program can be a prefix of
# another valid program!
# Kraft sum over all lengths L = 2k (k >= 1):
#   At length 2k, there are 3^(k-1) valid programs, each of weight 2^(-2k) = (1/4)^k.
#   Total Kraft sum = sum_{k=1}^inf 3^(k-1) / 4^k = (1/4) / (1 - 3/4) = 1.000000 EXACTLY!
def run_prefix_vm(ops, max_steps=256):
    r = 0
    pc = 0
    steps = 0
    n = len(ops)
    while steps < max_steps:
        if pc >= n:
            return True, steps
        op = ops[pc]
        steps += 1
        if op == 0:      # 00: HALT
            return True, steps
        elif op == 1:    # 01: INC
            r += 1
            pc += 1
        elif op == 2:    # 10: DEC (underflow halts!)
            r -= 1
            if r < 0:
                return True, steps
            pc += 1
        elif op == 3:    # 11: JNZ 0
            if r != 0:
                pc = 0
            else:
                pc += 1
    return False, steps


def decides_halting(ops):
    """One counter, jumps only to the start: halting can be decided outright."""
    r, seen = 0, set()
    while True:
        jumped = False
        for op in ops:
            if op == 0:
                return True
            if op == 1:
                r += 1
            elif op == 2:
                if r == 0:
                    return True
                r -= 1
            elif r != 0:
                jumped = True
                break
        if not jumped:
            return True
        if r in seen:
            return False
        seen.add(r)
        if r > 2 * len(ops):  # every later test now sees a non-zero counter
            delta = 0
            for op in ops:
                if op == 3:
                    break
                delta += 1 if op == 1 else -1 if op == 2 else 0
            if delta >= 0:
                return False


def verify_chaitin_omega():
    print("\n" + "=" * 78)
    print("[2] A HALTING PROBABILITY FOR A DELIBERATELY WEAK MACHINE")
    print("=" * 78)
    max_k = 7  # up to 14-bit programs (sum_{k=1}^7 3^(k-1) = 1,093 exact prefix-free programs!)
    programs = []
    kraft_sum = 0.0

    def gen(prefix, k):
        if len(prefix) == k - 1:
            programs.append(prefix + [0])
            return
        for op in (1, 2, 3):
            gen(prefix + [op], k)

    for k in range(1, max_k + 1):
        gen([], k)
        kraft_sum += (3 ** (k - 1)) * (2.0 ** (-2 * k))

    # Exact theoretical Kraft sum up to max_k = 1 - (3/4)^max_k
    exact_kraft = 1.0 - (0.75 ** max_k)
    assert abs(kraft_sum - exact_kraft) < 1e-14 and kraft_sum <= 1.0

    # Run all prefix-free programs once to record exact halting step
    halt_records = []
    for ops in programs:
        bit_len = 2 * len(ops)
        halted, st = run_prefix_vm(ops, max_steps=256)
        halt_records.append((bit_len, halted, st))

    print(f"  Enumerated {len(programs):,d} exact prefix-free programs (lengths 2..{2*max_k} bits)")
    print(f"  Exact Kraft sum = {kraft_sum:.6f}  (theory 1 - (3/4)^{max_k} = {exact_kraft:.6f} <= 1.000000 ✓)")
    prev_om = 0.0
    for T in [1, 2, 4, 8, 16, 64, 256]:
        om = sum((2.0 ** (-bl)) for bl, h, st in halt_records if h and st <= T)
        n_h = sum(1 for _, h, st in halt_records if h and st <= T)
        print(f"    Step budget T = {T:3d}  |  Halted = {n_h:4d}/{len(programs)}  |  Omega_T = {om:.6f}  (binary: 0.{format(int(om * (2**16)), '016b')}...)")
        assert om >= prev_om - 1e-15 and om <= kraft_sum + 1e-15
        prev_om = om

    n_nonhalt = sum(1 for _, h, _ in halt_records if not h)
    print(f"  Non-halting loops (e.g. 01 11 00 = INC; JNZ 0): {n_nonhalt} programs -> Omega strictly < 1 ({prev_om:.6f} < {kraft_sum:.6f})!")
    assert n_nonhalt > 50 and 0.40 < prev_om < kraft_sum

    # A decision procedure for this machine, checked against simulation up to 22-bit programs
    count = 0
    for k in range(1, 12):
        for body in itertools.product((1, 2, 3), repeat=k - 1):
            ops = list(body) + [0]
            assert decides_halting(ops) == run_prefix_vm(ops, max_steps=3000)[0], ops
            count += 1
    slowest = max(st for _, h, st in halt_records if h)
    n_loop = sum(1 for p in programs if not decides_halting(p))
    print(f"  Halting is decidable here: decider = simulation on all {count:,d} programs up to 22 bits")
    print(f"  So at 14 bits Omega = {prev_om:.6f} exactly: {n_loop} programs loop, no halter needs more than {slowest} steps")
    assert n_loop == n_nonhalt and slowest <= 7
    return {"n_progs": len(programs), "omega": prev_om, "kraft": kraft_sum, "loopers": n_loop, "slowest": slowest}


# =============================================================================
# 3. KOLMOGOROV COMPLEXITY K(x) vs SHANNON ENTROPY H(x)
# =============================================================================
def shannon_bit_entropy(bits):
    p1 = float(np.mean(bits))
    p0 = 1.0 - p1
    H = 0.0
    if p0 > 0:
        H -= p0 * math.log2(p0)
    if p1 > 0:
        H -= p1 * math.log2(p1)
    return H


def lz_ratio(bits):
    # Pack 8 bits per byte and measure lossless zlib compressed bits / raw bits
    packed = np.packbits(bits).tobytes()
    comp_bits = 8.0 * len(zlib.compress(packed, level=9))
    return comp_bits / len(bits)


def verify_kolmogorov_vs_shannon():
    print("\n" + "=" * 78)
    print("[3] KOLMOGOROV COMPLEXITY K(x) vs SHANNON ENTROPY H(x) (N = 4,096 BITS)")
    print("=" * 78)
    N = 4096
    rng = np.random.default_rng(71)

    # 1. All Zeros
    b_zero = np.zeros(N, dtype=np.uint8)
    # 2. Periodic 0110...
    b_per = np.tile(np.array([0, 1, 1, 0], dtype=np.uint8), N // 4)
    # 3. Thue-Morse sequence (aperiodic yet K = O(log N)!)
    b_tm = np.array([bin(i).count("1") & 1 for i in range(N)], dtype=np.uint8)
    # 4. Binary digits of pi (via exact integer Machin formula to ~1300 decimal digits -> 4096 bits!)
    #    pi/4 = 4*atan(1/5) - atan(1/239) in fixed-point integer arithmetic
    prec_bits = N + 64
    scale = 1 << prec_bits
    def atan_inv(m):
        term = scale // m
        total = term
        m2 = m * m
        k = 1
        sign = -1
        while term:
            term //= m2
            total += sign * (term // (2 * k + 1))
            sign = -sign
            k += 1
        return total
    pi_fixed = 4 * (4 * atan_inv(5) - atan_inv(239))
    pi_frac = pi_fixed & ((1 << prec_bits) - 1)  # fractional bits of pi
    b_pi = np.array([(pi_frac >> (prec_bits - 1 - i)) & 1 for i in range(N)], dtype=np.uint8)
    # 5. Pseudo-random bits: they pass these tests, although a short description (generator + seed) exists
    b_rand = rng.integers(0, 2, size=N, dtype=np.uint8)

    rows = [
        ("All Zeros (0000...)", b_zero, "print N zeros"),
        ("Periodic (0110...)", b_per, "repeat 0110"),
        ("Thue-Morse (Aperiodic)", b_tm, "parity of the bits of n"),
        ("Binary Digits of pi", b_pi, "a program for pi"),
        ("Pseudo-random bits", b_rand, "generator and seed 71"),
    ]
    print(f"  {'String (N = 4,096 bits)':25s} | {'Shannon H':>9s} | {'LZ Ratio':>9s} | Short rule that produces it")
    print("  " + "-" * 86)
    ratios = {}
    for name, arr, rule in rows:
        H = shannon_bit_entropy(arr)
        rz = lz_ratio(arr)
        ratios[name] = (H, rz)
        print(f"  {name:25s} | {H:8.4f}b | {rz:8.4f}  | {rule}")

    assert ratios["All Zeros (0000...)"][1] < 0.05
    assert ratios["Thue-Morse (Aperiodic)"][1] < 0.15
    assert ratios["Binary Digits of pi"][0] > 0.995 and ratios["Binary Digits of pi"][1] > 0.98
    assert ratios["Pseudo-random bits"][0] > 0.995 and ratios["Pseudo-random bits"][1] > 0.98
    # Counting: fewer than 2^(N-9) programs have length <= N-10, so at least 1 - 2^-9 of all strings resist
    print(f"\n  pi: H = 1.000 and this compressor does not shrink it, yet a short program produces it.")
    print(f"  Counting: at least {100 * (1 - 2 ** -9):.1f}% of all N-bit strings cannot be shortened by 10 bits or more.")
    return ratios


PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : p === 'createImageData' ? (w, h) => ({ data: new Uint8ClampedArray(4 * w * h) })
  : () => ({ addColorStop() {} }), set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, dataset: {}, textContent: '', innerHTML: '', value: '', width: 600, height: 400,
  classList: { toggle() {}, add() {}, remove() {} }, getContext: () => ctx, getBoundingClientRect: () => ({ left: 0, top: 0, width: 600, height: 400 }),
  addEventListener() {}, appendChild() {}, setPointerCapture() {} });
for (const m of html.matchAll(/<input[^>]*>/g)) { const i = m[0].match(/id="([^"]+)"/), v = m[0].match(/value="([^"]*)"/); if (i && v) el(i[1]).value = v[1]; }
let seed = 4242;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root') } };
const end = src.lastIndexOf('})();');
const names = ['runChampionToHalt', 'drawOmega', 'omOut', 'BB_TABLES', 'decidesHalting'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
el('slOmL').value = '14'; el('slOmT').value = '24'; x.drawOmega();
const r = x.runChampionToHalt(5);
console.log(JSON.stringify({ bb5: [r.step, r.ones.length], bb3: x.runChampionToHalt(3).ones.length, om: x.omOut }));
"""


def run_page(name):
    node = shutil.which("node")
    path = Path(__file__).resolve().parent.parent / "labs" / name
    if not node:
        print("node not found: page code not run")
        return path.read_text(), None
    done = subprocess.run([node, "-e", PAGE_DRIVER, str(path)], capture_output=True, text=True, check=True)
    return path.read_text(), json.loads(done.stdout)


def verify_sigma3():
    # state: ((write, move, next) on 0, on 1)
    other = {"A": ((1, 1, "B"), (1, -1, "C")), "B": ((1, -1, "A"), (1, 1, "B")), "C": ((1, -1, "B"), (1, 1, "H"))}
    tape, head, state, steps = {}, 0, "A", 0
    while state != "H" and steps < 100:
        write, move, state = other[state][tape.get(head, 0)]
        tape[head] = write
        head += move
        steps += 1
    ones = sum(tape.values())
    print(f"\n  Another 3-state machine halts after {steps} steps leaving {ones} ones (Sigma(3) = 6 > 5)")
    assert state == "H" and ones == 6


def verify_page(om):
    print("\n" + "=" * 78)
    print("[4] THE PAGE'S OWN CODE")
    print("=" * 78)
    html, page = run_page("busy_beaver_viz.html")
    for gone in ["Σ(3) = 5 (Lin–Rado)", "True Kolmogorov", "Martin-Löf Random Real", "~120 bits", "Uncomputably Slow", "99.90%"]:
        assert gone not in html, gone
    assert 'id="labAbout"' in html
    if page is None:
        return
    assert page["bb5"] == [47176870, 4098] and page["bb3"] == 5
    p = page["om"]
    assert p["n"] == om["n_progs"] and abs(p["exact"] - om["omega"]) < 1e-12
    assert p["exactLoopers"] == om["loopers"] and p["slowest"] == om["slowest"] and p["decided"]
    print(f"  page runs the 5-state champion to its halt: {page['bb5'][0]:,d} steps, {page['bb5'][1]:,d} ones")
    print(f"  page's decider: Omega = {p['exact']:.6f}, {p['exactLoopers']} loopers, agrees with its simulation")


def main():
    verify_busy_beaver()
    verify_sigma3()
    om = verify_chaitin_omega()
    verify_kolmogorov_vs_shannon()
    verify_page(om)
    print("\n" + "=" * 78)
    print("ALL LAB #71 BUSY BEAVER, CHAITIN OMEGA & KOLMOGOROV CHECKS PASSED")
    print("=" * 78)


if __name__ == "__main__":
    main()

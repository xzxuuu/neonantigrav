import json
import math
import numpy as np

# ============================================================
# 1. PYTHAGOREAN COMMA & CONTINUED FRACTION OF log_2(3)
#    Why 12 pure fifths (3/2)^12 != 7 octaves 2^7:
#    log_2(3) = ln(3)/ln(2) = 1.5849625... (= Sierpinski fractal dim!)
# ============================================================
log2_3 = math.log2(3.0)
comma_ratio = ((3.0 / 2.0) ** 12) / (2.0 ** 7)
comma_cents = 1200.0 * math.log2(comma_ratio)

# Continued fraction convergents p_k / q_k of log2(3) -> optimal musical tuning systems!
# Note: q_k fifths ~ (p_k - q_k) octaves => q_k notes per octave!
x = log2_3
cf = []
for _ in range(9):
    a = int(math.floor(x))
    cf.append(a)
    frac = x - a
    if frac < 1e-12:
        break
    x = 1.0 / frac

convergents = []
p_prev, p_cur = 1, cf[0]
q_prev, q_cur = 0, 1
for idx, a in enumerate(cf):
    if idx == 0:
        p, q = p_cur, q_cur
    else:
        p = a * p_cur + p_prev
        q = a * q_cur + q_prev
        p_prev, p_cur = p_cur, p
        q_prev, q_cur = q_cur, q
    # q pure fifths vs (p - q) octaves => error in cents = 1200 * (q*log2(3/2) - (p-q))
    err_cents = 1200.0 * (q * math.log2(1.5) - (p - q))
    convergents.append({
        "notes_per_octave_q": q,
        "octaves_span": p - q,
        "fraction_p_over_q": f"{p}/{q}",
        "comma_error_cents": round(err_cents, 3)
    })

# ============================================================
# 2. COMPLEX FOURIER EPICYCLES & PARSEVAL'S THEOREM
#    Decompose closed complex shapes into rotating Euler circles c_k e^{i k t}
# ============================================================
N = 256
ts = np.linspace(0.0, 2.0 * math.pi, N, endpoint=False)
# 5-pointed star / Pentagram closed path
star_z = []
verts = [np.exp(1j * (math.pi / 2 + k * 4 * math.pi / 5)) for k in range(5)]
per_edge = N // 5
for e in range(5):
    v0, v1 = verts[e], verts[(e + 1) % 5]
    steps_e = per_edge if e < 4 else N - 4 * per_edge
    for s in range(steps_e):
        u = s / steps_e
        star_z.append((1 - u) * v0 + u * v1)
star_z = np.array(star_z, dtype=np.complex128)

coeffs = np.fft.fft(star_z) / N
parseval_space = float(np.mean(np.abs(star_z) ** 2))
parseval_freq = float(np.sum(np.abs(coeffs) ** 2))

# Check energy captured by top 10 epicycles
sorted_idx = np.argsort(np.abs(coeffs))[::-1]
top10_energy_frac = float(np.sum(np.abs(coeffs[sorted_idx[:10]]) ** 2) / parseval_freq)

print(json.dumps({
    "log2_3_equals_sierpinski_dim": round(log2_3, 7),
    "pythagorean_comma_ratio": round(comma_ratio, 6),
    "pythagorean_comma_cents": round(comma_cents, 3),
    "continued_fraction_log2_3": cf,
    "optimal_musical_scales": convergents[2:7],
    "parseval_theorem_err": abs(parseval_space - parseval_freq),
    "pentagram_top10_epicycles_energy_pct": round(top10_energy_frac * 100.0, 3)
}, indent=2))

# ============================================================
# Checks that can fail
# ============================================================
import shutil
import subprocess
from pathlib import Path

denoms = [row["notes_per_octave_q"] for row in convergents[2:7]]
assert denoms == [2, 5, 12, 41, 53]
assert abs(comma_cents - 23.46) < 0.005
# each convergent denominator beats every smaller number of fifths
dist = lambda k: abs(k * math.log2(1.5) - round(k * math.log2(1.5)))
for q in denoms:
    assert all(dist(q) < dist(k) for k in range(1, q))
assert abs(parseval_space - parseval_freq) < 1e-12

page = (Path(__file__).resolve().parent.parent / "labs" / "pythagoras_fourier_viz.html").read_text()
if shutil.which("node"):
    cut = lambda a, b: page[page.index(a):page.index(b)]
    js = "\n".join([
        cut("    const LOG2_32", "    // Optional Web Audio"),
        r"""
        const out = { good: GOOD, cents12: centsFromC(12), shapes: {} };
        for (const kind of ['star', 'trefoil', 'inf']) {
          const list = buildEpicycles(kind), pts = sampleShape(kind, 160);
          // rebuild the curve from every circle and compare with the samples
          let worst = 0;
          for (let n = 0; n < 160; n++) {
            const t = 2 * Math.PI * n / 160;
            let x = 0, y = 0;
            for (const e of list) { x += e.amp * Math.cos(e.freq * t + e.phase); y += e.amp * Math.sin(e.freq * t + e.phase); }
            worst = Math.max(worst, Math.hypot(x - pts[n][0], y - pts[n][1]));
          }
          out.shapes[kind] = { worst, gap: list.parsevalGap, top10: list.slice(0, 10).reduce((a, e) => a + e.amp ** 2, 0) / list.totE, pts };
        }
        console.log(JSON.stringify(out));
        """])
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert got["good"] == [1, 2, 5, 12, 41, 53, 306] and abs(got["cents12"] - comma_cents) < 1e-6
    for kind, d in got["shapes"].items():
        z = np.array([complex(x, y) for x, y in d.pop("pts")])
        c = np.fft.fft(z) / len(z)
        mine = np.sum(np.sort(np.abs(c) ** 2)[::-1][:10]) / np.mean(np.abs(z) ** 2)
        assert d["worst"] < 1e-9 and d["gap"] < 1e-12 and abs(mine - d["top10"]) < 1e-12, kind
    print(json.dumps({"page_convergents": got["good"], "page_shapes": got["shapes"]}))
else:
    print("node not found: page code not run")

print("Lab #39 checks passed")

"""Lab #44: two separate experiments.

A. Negative levels of the prolate operator W_lambda = -d/dx((lambda^2 - x^2) d/dx) + (2 pi lambda x)^2
   studied by Connes and Moscovici, outside |x| < lambda, with solutions finite at x = lambda and behaving like
   sin(2 pi lambda x)/x far out. For lambda = sqrt(2), 2 sqrt(-E_n) rises at the average rate of the Riemann
   zeta zeros. No primes enter, and the levels follow the smooth zero count, not the individual zeros.
   (The choice of far-out behaviour was not checked against the paper.)
B. Four small attention heads learning ancestor targets on a 63-node tree (supervised).

An earlier version diagonalised W_lambda in a truncated Hermite basis of 520 states; those values move with the
basis size and were not the operator's spectrum.

Usage: python3 prolate_lorentz_lab.py [results.json]
"""
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

ZETA_20 = np.array([
    14.134725, 21.022040, 25.010858, 30.424876, 32.935062,
    37.586178, 40.918719, 43.327073, 48.005151, 49.773832,
    52.970321, 56.446248, 59.347044, 60.831779, 65.112544,
    67.079811, 69.546402, 72.067158, 75.704691, 77.144840
])


# ---------------------------------------------------------------- A. levels by shooting
def mismatch(lam, g, T=40.0):
    """Phase of the regular solution far out, relative to sin(ct - (E + c^2)/(2ct))/t; zero at a level."""
    c, E = 2 * np.pi * lam ** 2, (g / 2) ** 2
    d = 1e-7
    du = -(c * c + E) / 2
    sol = solve_ivp(lambda t, y: [y[1] / (t * t - 1), -(c * c * t * t + E) * y[0]], (1 + d, T),
                    [1 + du * d, ((1 + d) ** 2 - 1) * du], method="DOP853", rtol=1e-10, atol=1e-12)
    u, up = sol.y[0, -1], sol.y[1, -1] / (T * T - 1)
    w, dw = T * u, u + T * up
    k = c + (E + c * c) / (2 * c * T * T)
    phase = math.atan2(k * w, dw) - c * T + (E + c * c) / (2 * c * T)
    return math.atan2(math.sin(2 * phase), math.cos(2 * phase)) / 2


def levels(lam, count):
    found, g = [], 1.0
    f = mismatch(lam, g)
    while len(found) < count:
        g2 = g + 0.6
        f2 = mismatch(lam, g2)
        if f * f2 < 0 and abs(f - f2) < 2.2:
            found.append(brentq(lambda x: mismatch(lam, x), g, g2, xtol=1e-6))
        g, f = g2, f2
    return np.array(found)


def smooth_zero(n):
    return brentq(lambda g: g / (2 * np.pi) * (np.log(g / (2 * np.pi)) - 1) + 7 / 8 - (n - 0.5), 8, 200)


# ---------------------------------------------------------------- B. attention heads
N = 63
target = np.zeros((N, N))
target[0, 0] = 1.0
for i in range(1, N):
    chain, a = [], i
    while a > 0:
        a = (a - 1) // 2
        chain.append(a)
    w = np.array([0.55 ** k for k in range(len(chain))])
    target[i, chain] = w / w.sum()
entropy_floor = float(-np.mean(np.sum(target * np.log(target + 1e-12), axis=1)))
parents = np.array([(i - 1) // 2 for i in range(1, N)])


def train(kind, Q, K, steps=900, lr=0.06):
    Q, K = Q.copy(), K.copy()
    m = [np.zeros_like(Q), np.zeros_like(K)]
    v = [np.zeros_like(Q), np.zeros_like(K)]
    for step in range(1, steps + 1):
        if kind == "dot":
            logits = Q @ K.T
        elif kind == "dist":
            logits = -((Q[:, None, :] - K[None, :, :]) ** 2).sum(-1)
        else:
            q0 = np.sqrt(1 + (Q ** 2).sum(1))
            k0 = np.sqrt(1 + (K ** 2).sum(1))
            Lm = np.outer(q0, k0) - Q @ K.T                       # cosh of the geodesic distance
            if kind == "lor":
                logits, dl = -Lm, -np.ones_like(Lm)
            else:
                Lc = np.maximum(1 + 1e-12, Lm)
                dist = np.arccosh(Lc)
                logits = -dist ** 2
                dl = np.where(Lc - 1 < 1e-9, -2.0, -2 * dist / np.sqrt(Lc * Lc - 1))
        z = np.exp(logits - logits.max(1, keepdims=True))
        probs = z / z.sum(1, keepdims=True)
        loss = float(-np.sum(target * np.log(probs + 1e-12)) / N)
        found = float(np.mean(probs[1:].argmax(1) == parents))
        G = (probs - target) / N
        if kind == "dot":
            gQ, gK = G @ K, G.T @ Q
        elif kind == "dist":
            gQ = 2 * (G @ K - G.sum(1, keepdims=True) * Q)
            gK = 2 * (G.T @ Q - G.sum(0)[:, None] * K)
        else:
            G = G * dl
            gQ = (G @ k0)[:, None] * (Q / q0[:, None]) - G @ K
            gK = (G.T @ q0)[:, None] * (K / k0[:, None]) - G.T @ Q
        for idx, (param, grad) in enumerate(((Q, gQ), (K, gK))):
            m[idx] = 0.9 * m[idx] + 0.1 * grad
            v[idx] = 0.999 * v[idx] + 0.001 * grad ** 2
            param -= lr * (m[idx] / (1 - 0.9 ** step)) / (np.sqrt(v[idx] / (1 - 0.999 ** step)) + 1e-8)
    return loss, found, K


KINDS = ("dot", "dist", "lor", "geo")
rng = np.random.default_rng(42)
runs = {kind: [] for kind in KINDS}
for _ in range(5):
    Q0, K0 = rng.normal(0, 0.3, (N, 2)), rng.normal(0, 0.3, (N, 2))
    for kind in KINDS:
        loss, found, _ = train(kind, Q0, K0)
        runs[kind].append((loss, found))

root2, one = levels(math.sqrt(2.0), 20), levels(1.0, 20)
smooth = np.array([smooth_zero(n) for n in range(1, 21)])
out = {
    "prolate_2sqrt_minus_E_lambda_sqrt2": [round(float(x), 3) for x in root2],
    "prolate_2sqrt_minus_E_lambda_1": [round(float(x), 3) for x in one],
    "mean_gap_to_zeros": {"sqrt2": round(float(np.mean(np.abs(root2 - ZETA_20))), 3),
                          "1": round(float(np.mean(np.abs(one - ZETA_20))), 3)},
    "mean_gap_sqrt2_to_smooth_count": round(float(np.mean(np.abs(root2 - smooth))), 3),
    "correlation_of_offsets_from_smooth_levels_vs_zeros": round(float(np.corrcoef(root2 - smooth, ZETA_20 - smooth)[0, 1]), 3),
    "entropy_floor": round(entropy_floor, 4),
    "attention_5_random_starts": {kind: {"final_loss_mean": round(float(np.mean([r[0] for r in runs[kind]])), 4),
                                         "parent_found_each": [round(r[1], 3) for r in runs[kind]]} for kind in KINDS},
}
print(json.dumps(out, indent=2))
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps(out))

# ---------------------------------------------------------------- Checks that can fail
assert out["mean_gap_to_zeros"]["sqrt2"] < 1.0 and out["mean_gap_to_zeros"]["1"] > 5
assert np.max(np.abs(root2 - smooth)[4:]) < 1.0                      # follows the smooth count
assert abs(out["correlation_of_offsets_from_smooth_levels_vs_zeros"]) < 0.5   # but not the individual offsets
loss = {k: out["attention_5_random_starts"][k]["final_loss_mean"] for k in KINDS}
assert entropy_floor < loss["dist"] < min(loss["lor"], loss["geo"]) and max(loss["lor"], loss["geo"]) < loss["dot"]
assert max(r[1] for r in runs["dot"]) < min(r[1] for r in runs["dist"])
try:
    import mpmath
    assert max(abs(float(mpmath.zetazero(n).imag) - ZETA_20[n - 1]) for n in range(1, 21)) < 1e-5
except ImportError:
    print("mpmath not found: zeta zeros not rechecked")

page = (Path(__file__).resolve().parent.parent / "labs" / "prolate_lorentz_viz.html").read_text()
assert "PROLATE_SQRT2" not in page and "POINCARE_GEO" not in page and "0.99897" not in page
typed = np.array(json.loads(re.search(r"const ZETA_20 = (\[.*?\]);", page).group(1)))
assert np.array_equal(typed, ZETA_20)
if shutil.which("node"):
    cut = lambda a, b: page[page.index(a):page.index(b)]
    code = cut("    const ZETA_20", "    // 3. DRAWING")
    js = code[:code.rindex("// ===")] + r"""
        const out = { root2: prolateLevels(Math.SQRT2, 20), one: prolateLevels(1, 20), floor: FLOOR, heads: {} };
        const start = randomStart(42);
        out.start = start;
        for (const { key } of MODELS) {
          const head = newHead(key, start);
          for (let s = 0; s < N_STEPS; s++) trainStep(head);
          out.heads[key] = { loss: head.losses[N_STEPS - 1], found: head.parentFound, first: head.losses[0] };
        }
        console.log(JSON.stringify(out));
        """
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert np.max(np.abs(np.array(got["root2"]) - root2)) < 0.02 and np.max(np.abs(np.array(got["one"]) - one)) < 0.02
    assert abs(got["floor"] - entropy_floor) < 1e-9
    start = np.array(got["start"])
    Q0, K0 = start[:2 * N].reshape(N, 2), start[2 * N:].reshape(N, 2)
    for kind, head in got["heads"].items():
        assert abs(train(kind, Q0, K0, steps=1)[0] - head["first"]) < 1e-9, kind
        mine = train(kind, Q0, K0)
        assert abs(mine[0] - head["loss"]) < 0.03 and abs(mine[1] - head["found"]) < 0.08, (kind, mine[:2], head)
    print(json.dumps({"page_heads_seed_42": got["heads"]}))
else:
    print("node not found: page code not run")

print("Lab #44 checks passed")

"""Lab #47: a toy active-inference agent in two dimensions.

Model: the target's offset eta from the agent is expected near zero, eta ~ N(0, 1) per axis; the sensory reading
is s = eta + noise. Belief q(eta) = N(mu, Sigma). Variational free energy F = E_q[-ln p(s, eta)] - H[q], in nats,
satisfies F = KL(q || posterior) - ln p(s) >= -ln p(s).

Earlier versions used the hidden state in "F", compared with a particle charged for a belief it never updated,
and reported a "Landauer heat" that grew with the number of animation frames; those figures are gone.
"""
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np

PRIOR_VAR = 1.0


def free_energy(s, mu, noise, Sigma=None):
    v = noise ** 2
    S = Sigma if Sigma is not None else 1 / (1 / v + 1 / PRIOR_VAR)
    return float(((s - mu) @ (s - mu) + 2 * S) / (2 * v) + math.log(2 * math.pi * v)
                 + (mu @ mu + 2 * S) / (2 * PRIOR_VAR) + math.log(2 * math.pi * PRIOR_VAR)
                 - math.log(2 * math.pi * math.e * S))


def surprise(s, noise):
    V = noise ** 2 + PRIOR_VAR
    return float(s @ s / (2 * V) + math.log(2 * math.pi * V))


def run(seed, noise=0.30, steps=1500):
    rng = np.random.default_rng(seed)
    x, y = np.array([-1.4, -0.6]), np.array([-1.2, 0.8])
    mu, mu_still = np.zeros(2), np.zeros(2)
    gain = PRIOR_VAR / (PRIOR_VAR + noise ** 2)
    acting, still, bound_gap = [], [], []
    t = 0.0
    for _ in range(steps):
        t += 0.032
        target = np.array([1.35 * math.cos(0.72 * t), 0.95 * math.sin(0.95 * t)])
        s = target - x + rng.normal(0, noise, 2)
        mu = mu + 0.22 * (gain * s - mu)
        x = np.clip(x + 0.075 * mu + rng.normal(0, 0.012, 2), [-2.4, -1.85], [2.4, 1.85])
        y = y + rng.normal(0, 0.065, 2)
        y = np.where(np.abs(y) > [2.35, 1.80], 0.92 * y, y)
        s2 = target - y + rng.normal(0, noise, 2)
        mu_still = mu_still + 0.22 * (gain * s2 - mu_still)
        F = free_energy(s, mu, noise)
        acting.append(F)
        still.append(free_energy(s2, mu_still, noise))
        bound_gap.append(F - surprise(s, noise))
    return float(np.mean(acting[100:])), float(np.mean(still[100:])), float(min(bound_gap))


out = {}
for noise in (0.05, 0.30, 0.90):
    rows = [run(seed, noise) for seed in range(40)]
    out[f"noise_{noise}"] = {
        "mean_F_acting_nats": round(float(np.mean([r[0] for r in rows])), 3),
        "mean_F_only_sensing_nats": round(float(np.mean([r[1] for r in rows])), 3),
        "starts_where_acting_is_lower": sum(r[0] < r[1] for r in rows),
        "smallest_F_minus_surprise": round(min(r[2] for r in rows), 8),
    }
out["landauer_bound_per_bit_in_kBT"] = round(math.log(2), 6)
print(json.dumps(out, indent=2))

# ---------------------------------------------------------------- Checks that can fail
rng = np.random.default_rng(3)
for _ in range(200):
    s, mu, noise = rng.normal(0, 2, 2), rng.normal(0, 2, 2), rng.uniform(0.05, 0.9)
    v = noise ** 2
    post_mu, post_S = s * PRIOR_VAR / (PRIOR_VAR + v), 1 / (1 / v + 1 / PRIOR_VAR)
    assert abs(free_energy(s, post_mu, noise) - surprise(s, noise)) < 1e-9      # equality at the exact posterior
    kl = (post_mu - mu) @ (post_mu - mu) / (2 * post_S)                          # same variance
    assert abs(free_energy(s, mu, noise) - surprise(s, noise) - kl) < 1e-8
for key, r in out.items():
    if key.startswith("noise_"):
        assert r["smallest_F_minus_surprise"] >= -1e-9
        assert r["mean_F_acting_nats"] < r["mean_F_only_sensing_nats"] and r["starts_where_acting_is_lower"] >= 36

page = (Path(__file__).resolve().parent.parent / "labs" / "active_inference_viz.html").read_text()
assert "34.5" not in page and "totalBits" not in page
if shutil.which("node"):
    cut = lambda a, b: page[page.index(a):page.index(b)]
    js = "\n".join([
        "let seed = 8; Math.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;",
        cut("    let autoDrift", "    const worldCanvas"),
        r"""
        const out = { pairs: [], runs: [] };
        for (const [s, m, n] of [[[0.4, -1.1], [0.2, -0.7], 0.3], [[2, 1], [-1, 0.5], 0.9]]) {
          out.pairs.push([s, m, n, freeEnergy(s[0], s[1], m[0], m[1], n), surprise(s[0], s[1], n)]);
        }
        let low = Infinity, a = 0, b = 0, n = 0;
        for (let i = 0; i < 6000; i++) {
          stepSim();
          const row = history[history.length - 1];
          low = Math.min(low, row[0] - row[1]);
          if (i >= 100) { a += row[0]; b += row[2]; n++; }
        }
        out.runs = [low, a / n, b / n, smoothed(0).length];
        console.log(JSON.stringify(out));
        """])
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    for s, m, n, F, S in got["pairs"]:
        assert abs(F - free_energy(np.array(s), np.array(m), n)) < 1e-9 and abs(S - surprise(np.array(s), n)) < 1e-9
    low, acting, still, length = got["runs"]
    assert low >= -1e-9 and acting < still and length == 150
    print(json.dumps({"page_mean_F_acting": round(acting, 3), "page_mean_F_only_sensing": round(still, 3)}))
else:
    print("node not found: page code not run")

print("Lab #47 checks passed")

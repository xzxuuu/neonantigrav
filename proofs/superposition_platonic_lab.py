import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

def train_superposition(M, d, sparsity=0.92, steps=1800, batch=512, seed=42):
    """
    Anthropic's Toy Model of Superposition (Elhage et al. 2022):
      h = W @ x           (W: d x M, compresses M features into d dimensions)
      x_hat = ReLU(W^T @ h + b)
    Minimize E[ ||x - x_hat||^2 ] where each feature x_i is non-zero with
    probability (1 - sparsity) and drawn Uniform(0, 1).
    """
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.5 / math.sqrt(d), size=(d, M))
    b = np.zeros((M, 1))

    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    b1, b2, eps = 0.9, 0.999, 1e-8

    p_active = 1.0 - sparsity
    for t in range(1, steps + 1):
        # Sample sparse non-negative feature vectors X: (M, batch)
        mask = (rng.random((M, batch)) < p_active).astype(np.float64)
        X = mask * rng.random((M, batch))

        # Forward: H = W @ X, pre = W^T @ H + b, Xhat = ReLU(pre)
        H = W @ X
        pre = W.T @ H + b
        relu_mask = (pre > 0.0).astype(np.float64)
        Xhat = pre * relu_mask

        # Loss = mean over batch of sum_i (Xhat - X)^2
        diff = Xhat - X
        dpre = (2.0 / batch) * diff * relu_mask  # (M, batch)

        # Backprop through W^T @ (W @ X) + b
        # dL/dW = H @ dpre^T + (W @ dpre) @ X^T
        dW = (H @ dpre.T) + ((W @ dpre) @ X.T)
        db = np.sum(dpre, axis=1, keepdims=True)

        lr = 0.04 if t < steps * 0.65 else 0.012
        mW = b1 * mW + (1 - b1) * dW
        vW = b2 * vW + (1 - b2) * (dW ** 2)
        mb = b1 * mb + (1 - b1) * db
        vb = b2 * vb + (1 - b2) * (db ** 2)
        W -= lr * (mW / (1 - b1 ** t)) / (np.sqrt(vW / (1 - b2 ** t)) + eps)
        b -= lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)

    # Normalize columns to measure exact emergent geometry (angles & norms)
    norms = np.linalg.norm(W, axis=0)
    U = W / np.maximum(norms[None, :], 1e-9)
    G = U.T @ U  # pairwise cosines (M x M)

    # For each vertex, find angle to nearest neighbors
    nn_angles = []
    for i in range(M):
        cos_others = np.delete(G[i], i)
        max_cos = float(np.max(cos_others))
        nn_angles.append(math.degrees(math.acos(np.clip(max_cos, -1.0, 1.0))))

    # Measure final loss on clean test batch
    mask = (rng.random((M, 2000)) < p_active).astype(np.float64)
    X = mask * rng.random((M, 2000))
    Xhat = np.maximum(0.0, W.T @ (W @ X) + b)
    final_mse = float(np.mean(np.sum((Xhat - X) ** 2, axis=0)))

    return {
        "M": M,
        "d": d,
        "sparsity": sparsity,
        "final_mse": round(final_mse, 5),
        "mean_norm": round(float(np.mean(norms)), 4),
        "std_norm": round(float(np.std(norms)), 4),
        "mean_nearest_angle_deg": round(float(np.mean(nn_angles)), 2),
        "std_nearest_angle_deg": round(float(np.std(nn_angles)), 2),
        "vectors": [[round(float(x), 4) for x in W[:, i]] for i in range(M)]
    }

pentagon = train_superposition(M=5, d=2, sparsity=0.94, steps=2200, seed=7)
octahedron = train_superposition(M=6, d=3, sparsity=0.92, steps=2200, seed=11)
icosahedron = train_superposition(M=12, d=3, sparsity=0.96, steps=3200, seed=19)

# Compare against exact Platonic angles:
# Pentagon (M=5, d=2): 360 / 5 = 72.00 deg
# Octahedron (M=6, d=3): 90.00 deg
# Icosahedron (M=12, d=3): arccos(1/sqrt(5)) = 63.43 deg (where 1/sqrt(5) = 2/(phi + 1/phi)!)
results = {
    "pentagon_M5_d2": {**pentagon, "ideal_angle_deg": 72.0},
    "octahedron_M6_d3": {**octahedron, "ideal_angle_deg": 90.0},
    "icosahedron_M12_d3": {**icosahedron, "ideal_angle_deg": round(math.degrees(math.acos(1.0 / math.sqrt(5.0))), 2)},
}

if len(sys.argv) > 1:
    with open(sys.argv[1], "w") as f:
        json.dump(results, f)

summary = {k: {kk: vv for kk, vv in v.items() if kk != "vectors"} for k, v in results.items()}
print(json.dumps(summary, indent=2))

# ============================================================
# How often does a random start give the icosahedron?
# ============================================================
ICO_ANGLE = math.degrees(math.acos(1.0 / math.sqrt(5.0)))


def pair_angles(vectors):
    U = np.array(vectors, dtype=float)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(U @ U.T, -1, 1)))


def is_icosahedron(vectors, tol=8.0):
    A = pair_angles(vectors)[np.triu_indices(12, 1)]
    ideal = np.array([ICO_ANGLE, 180 - ICO_ANGLE, 180.0])
    return bool(np.max(np.min(np.abs(A[:, None] - ideal[None, :]), axis=1)) < tol)


trials = [train_superposition(M=12, d=3, sparsity=0.96, steps=3200, seed=s) for s in range(12)]
ico_hits = sum(is_icosahedron(r["vectors"]) for r in trials)
print(json.dumps({"icosahedron_from_seeds_0_to_11": ico_hits,
                  "losses_hit_vs_miss": [[r["final_mse"] for r in trials if is_icosahedron(r["vectors"])],
                                         [r["final_mse"] for r in trials if not is_icosahedron(r["vectors"])]]}))

# ============================================================
# Checks that can fail
# ============================================================
assert abs(pentagon["mean_nearest_angle_deg"] - 72) < 2 and abs(octahedron["mean_nearest_angle_deg"] - 90) < 1
assert is_icosahedron(icosahedron["vectors"])

page = (Path(__file__).resolve().parent.parent / "labs" / "platonic_diffusion_viz.html").read_text()
for key, run in (("pent", pentagon), ("oct", octahedron), ("ico", icosahedron)):
    block = re.search(key + r": \{.*?vecs: (\[\[.*?\]\])", page, re.S).group(1)
    typed = np.array(json.loads(block))[:, :run["d"]]
    assert np.max(np.abs(typed - np.array(run["vectors"]))) < 2e-3, key
assert f"({ico_hits} of 12 tried in the script)" in page
if shutil.which("node"):
    cut = lambda a, b: page[page.index(a):page.index(b)]
    js = "\n".join([
        "let seed = 4; Math.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;",
        cut("    const SOLIDS", "    let curSolid"),
        cut("    const ANCHORS", "    function randn"),
        cut("    function randn", "    // Mean over the weight vectors").split("const solidCanvas")[0],
        cut("    // Mean over the weight vectors", "    const solidCanvas"),
        r"""
        const out = { angles: Object.values(SOLIDS).map(S => meanNearestAngle(S.vecs)) };
        resetDiffusion();
        while (diffT > 0.021) stepDiffusion(0.022);
        const core = particles.filter(p => Math.hypot(p.x, p.y) < 0.45);
        out.coreShare = core.length / particles.length;
        const ring = particles.filter(p => Math.hypot(p.x, p.y) >= 0.45);
        out.ringRadius = ring.reduce((a, p) => a + Math.hypot(p.x, p.y), 0) / ring.length;
        // score against a finite difference of the log density at one point and time
        const logp = (x, y, t) => {
          const al = Math.exp(-0.5 * t), v = 1 - Math.exp(-t) + SIGMA0_SQ * Math.exp(-t);
          return Math.log(ANCHORS.reduce((a, c) => a + c.w * Math.exp(-((x - al * c.x) ** 2 + (y - al * c.y) ** 2) / (2 * v)), 0));
        };
        const h = 1e-5, sc = exactScore(0.3, -0.4, 0.7);
        out.score = [sc, [(logp(0.3 + h, -0.4, 0.7) - logp(0.3 - h, -0.4, 0.7)) / (2 * h), (logp(0.3, -0.4 + h, 0.7) - logp(0.3, -0.4 - h, 0.7)) / (2 * h)]];
        console.log(JSON.stringify(out));
        """])
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    for angle, run in zip(got["angles"], (pentagon, octahedron, icosahedron)):
        assert abs(angle - run["mean_nearest_angle_deg"]) < 0.05
    assert abs(got["coreShare"] - 0.24) < 0.08 and abs(got["ringRadius"] - 1) < 0.35
    assert np.allclose(got["score"][0], got["score"][1], rtol=1e-5)
    print(json.dumps({"page_angles": [round(a, 2) for a in got["angles"]], "final_core_share": got["coreShare"],
                      "final_ring_radius": round(got["ringRadius"], 3)}))
else:
    print("node not found: page code not run")

print("Lab #45 checks passed")

import json
import math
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

out_path = "/Users/m/.gemini/antigravity/brain/7b1edf7f-4800-4cce-bc12-f565433ca6b0/scratch/superposition_results.json"
with open(out_path, "w") as f:
    json.dump(results, f)

summary = {k: {kk: vv for kk, vv in v.items() if kk != "vectors"} for k, v in results.items()}
print(json.dumps(summary, indent=2))

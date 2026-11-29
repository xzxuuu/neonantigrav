import json
import math
import numpy as np

# Load previous results and add Geodesic Hyperbolic Distance Attention (-d_H^2)
with open("/Users/m/.gemini/antigravity/brain/7b1edf7f-4800-4cce-bc12-f565433ca6b0/scratch/prolate_lorentz_results.json") as f:
    res = json.load(f)

rng = np.random.default_rng(42)
depth = 5
N_nodes = (1 << (depth + 1)) - 1  # 63 nodes
parents = [-1] * N_nodes
ancestors = [[] for _ in range(N_nodes)]
for i in range(1, N_nodes):
    p = (i - 1) // 2
    parents[i] = p
    ancestors[i] = [p] + ancestors[p]

target_attn = np.zeros((N_nodes, N_nodes))
target_attn[0, 0] = 1.0
for i in range(1, N_nodes):
    anc = ancestors[i]
    w_anc = np.array([0.55 ** k for k in range(len(anc))])
    w_anc /= w_anc.sum()
    for a, wa in zip(anc, w_anc):
        target_attn[i, a] = wa

def adam_step(params, grads, m, v, t, lr=0.06, b1=0.9, b2=0.999, eps=1e-8):
    for i in range(len(params)):
        m[i] = b1 * m[i] + (1.0 - b1) * grads[i]
        v[i] = b2 * v[i] + (1.0 - b2) * (grads[i] ** 2)
        mh = m[i] / (1.0 - b1 ** t)
        vh = v[i] / (1.0 - b2 ** t)
        params[i] -= lr * mh / (np.sqrt(vh) + eps)

# Model 4: Geodesic Lorentzian Distance Attention: logits = -d_H(q, k)^2
# where d_H(q, k) = arccosh(-<q, k>_L)
uQ = rng.normal(0, 0.3, size=(N_nodes, 2))
uK = rng.normal(0, 0.3, size=(N_nodes, 2))
m_g = [np.zeros_like(uQ), np.zeros_like(uK)]
v_g = [np.zeros_like(uQ), np.zeros_like(uK)]
geo_losses = []

for step in range(1, 901):
    q0 = np.sqrt(1.0 + np.sum(uQ ** 2, axis=1, keepdims=True))
    k0 = np.sqrt(1.0 + np.sum(uK ** 2, axis=1, keepdims=True))
    # c = -<q, k>_L >= 1
    c = np.maximum(1.0 + 1e-7, (q0 @ k0.T) - (uQ @ uK.T))
    dH = np.arccosh(c)
    logits = -(dH ** 2)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    loss = float(-np.mean(np.sum(target_attn * np.log(probs + 1e-12), axis=1)))
    geo_losses.append(loss)

    dlogits = (probs - target_attn) / N_nodes
    # d(-dH^2)/dc = -2 * dH / sqrt(c^2 - 1)
    dc = dlogits * (-2.0 * dH / np.sqrt(np.maximum(1e-10, c * c - 1.0)))
    # c = q0 k0^T - uQ uK^T
    duQ = (dc @ k0) * (uQ / q0) - (dc @ uK)
    duK = (dc.T @ q0) * (uK / k0) - (dc.T @ uQ)
    np.clip(duQ, -5.0, 5.0, out=duQ)
    np.clip(duK, -5.0, 5.0, out=duK)
    adam_step([uQ, uK], [duQ, duK], m_g, v_g, step, lr=0.06)

geo_top1 = float(np.mean([np.argmax(probs[i]) == parents[i] for i in range(1, N_nodes)]))

# Radii by depth for Geodesic Hyperbolic Attention
depth_radii_geo = []
for d in range(depth + 1):
    st, en = (1 << d) - 1, (1 << (d + 1)) - 1
    radii = np.arcsinh(np.linalg.norm(uK[st:en], axis=1))
    depth_radii_geo.append(round(float(np.mean(radii)), 3))

# Project learned Geodesic H^2 keys onto the Poincare disk!
poincare_geo = []
for i in range(N_nodes):
    k0_i = math.sqrt(1.0 + uK[i, 0]**2 + uK[i, 1]**2)
    poincare_geo.append([round(float(uK[i, 0] / (1.0 + k0_i)), 4),
                         round(float(uK[i, 1] / (1.0 + k0_i)), 4)])

res["geodesic_H2_loss"] = round(geo_losses[-1], 4)
res["geodesic_H2_top1"] = round(geo_top1, 4)
res["geodesic_H2_radius_by_depth"] = depth_radii_geo
res["viz"]["geo_h2"] = [round(geo_losses[i], 4) for i in range(0, 900, 18)]
res["viz"]["poincare_geo"] = poincare_geo

with open("/Users/m/.gemini/antigravity/brain/7b1edf7f-4800-4cce-bc12-f565433ca6b0/scratch/prolate_lorentz_results.json", "w") as f:
    json.dump(res, f)

print(json.dumps({
    "entropy_floor": res["entropy_floor"],
    "euclidean_dot_loss": res["euclidean_dot_loss"],
    "lorentzian_inner_loss": res["lorentzian_H2_loss"],
    "euclidean_dist_loss": res["euclidean_dist_loss"],
    "geodesic_H2_loss": res["geodesic_H2_loss"],
    "euclidean_dot_top1": res["euclidean_dot_top1"],
    "lorentzian_inner_top1": res["lorentzian_H2_top1"],
    "euclidean_dist_top1": res["euclidean_dist_top1"],
    "geodesic_H2_top1": res["geodesic_H2_top1"],
    "geodesic_H2_radius_by_depth": depth_radii_geo
}, indent=2))

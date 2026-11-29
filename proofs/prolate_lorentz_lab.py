import json
import math
import numpy as np

# ============================================================
# EXPERIMENT A: Connes-Moscovici Prolate Spheroidal Operator W_lambda
#   Check exact UV match against Riemann-von Mangoldt & Zeta zeros!
# ============================================================
def prolate_negative_eigs(lam=1.0, M=520):
    a = np.zeros((M, M), dtype=np.float64)
    for n in range(1, M):
        a[n - 1, n] = math.sqrt(n)
    ad = a.T
    s = 1.0 / math.sqrt(4.0 * math.pi)
    Q = s * (a + ad)
    iP = s * (a - ad)
    P2 = -(iP @ iP)
    Q2 = Q @ Q
    neg_PQ2P = iP @ Q2 @ iP
    # Connes-Moscovici operator: -d/dx((lam^2 - x^2) d/dx) + (2*pi*lam*x)^2
    W = ((2.0 * math.pi) ** 2) * (lam * lam * (P2 + Q2) + neg_PQ2P)
    W = 0.5 * (W + W.T)
    K = M - 8
    ev_e = np.linalg.eigvalsh(W[0:K:2, 0:K:2])
    ev_o = np.linalg.eigvalsh(W[1:K:2, 1:K:2])
    neg_e = np.sort(-ev_e[ev_e < -1.0])
    neg_o = np.sort(-ev_o[ev_o < -1.0])
    return neg_e, neg_o

# In Connes-Moscovici (PNAS 2022, Theorem 1):
# The operator is W_lam = -d/dx((lam^2 - x^2)d/dx) + (2*pi*lam*x)^2
# Wait: for W_lam, the eigenvalue equation on |x| > lam has phase space
# (x^2 - lam^2) * xi^2 - (2*pi*lam*x)^2 = E (where xi = 2*pi*p)
# So xi ~ sqrt(E)/x from x = lam to x = sqrt(E)/(2*pi*lam).
# Phase space area (1 side x > lam, xi > 0 and xi < 0) divided by 2*pi is:
# N_1side(E) = (2 / (2*pi)) * integral_lam^{sqrt(E)/(2pi lam)} sqrt(E)/x dx
#            = (sqrt(E) / pi) * ln(sqrt(E) / (2*pi*lam^2)) ... WAIT!
# Let's check the EXACT factor: 2*sqrt(-E_n) vs sqrt(-E_n) for lam = sqrt(2) and lam = 1!
neg_e1, neg_o1 = prolate_negative_eigs(lam=1.0, M=520)
neg_e2, neg_o2 = prolate_negative_eigs(lam=math.sqrt(2.0), M=520)

# Exact first 20 Riemann zeta zeros
ZETA_20 = np.array([
    14.134725, 21.022040, 25.010858, 30.424876, 32.935062,
    37.586178, 40.918719, 43.327073, 48.005151, 49.773832,
    52.970321, 56.446248, 59.347044, 60.831779, 65.112544,
    67.079811, 69.546402, 72.067158, 75.704691, 77.144840
])

# Notice: for lam = sqrt(2), 2 * sqrt(-E_n) (from one parity = 1 side, since Connes-Moscovici
# takes W_{sqrt(2)} with 4*W or 2*sqrt(-E_n)!) Let's check BOTH 2*sqrt(-E_n) for lam=sqrt(2) and lam=1!
p_e2_x2 = 2.0 * np.sqrt(neg_e2[:20])
p_e1_x2 = 2.0 * np.sqrt(neg_e1[:20])

# ============================================================
# EXPERIMENT B: Train Toy Euclidean vs. Lorentzian Attention Head (Adam)
#   Task: Ancestor/Hierarchy Attention on 63-node tree (depth 5, root ⊙)
#   Same 2D embedding budget per Q and K (4 floats/node)
# ============================================================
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

entropy_floor = float(-np.mean(np.sum(target_attn * np.log(target_attn + 1e-12), axis=1)))

def adam_step(params, grads, m, v, t, lr=0.06, b1=0.9, b2=0.999, eps=1e-8):
    for i in range(len(params)):
        m[i] = b1 * m[i] + (1.0 - b1) * grads[i]
        v[i] = b2 * v[i] + (1.0 - b2) * (grads[i] ** 2)
        mh = m[i] / (1.0 - b1 ** t)
        vh = v[i] / (1.0 - b2 ** t)
        params[i] -= lr * mh / (np.sqrt(vh) + eps)

# Model 1: Euclidean Dot-Product Attention in R^2
Q_euc = rng.normal(0, 0.3, size=(N_nodes, 2))
K_euc = rng.normal(0, 0.3, size=(N_nodes, 2))
m_e = [np.zeros_like(Q_euc), np.zeros_like(K_euc)]
v_e = [np.zeros_like(Q_euc), np.zeros_like(K_euc)]
euc_losses = []

for step in range(1, 901):
    logits = Q_euc @ K_euc.T
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    loss = float(-np.mean(np.sum(target_attn * np.log(probs + 1e-12), axis=1)))
    euc_losses.append(loss)
    dlogits = (probs - target_attn) / N_nodes
    adam_step([Q_euc, K_euc], [dlogits @ K_euc, dlogits.T @ Q_euc], m_e, v_e, step, lr=0.06)

euc_top1 = float(np.mean([np.argmax(probs[i]) == parents[i] for i in range(1, N_nodes)]))

# Model 2: Lorentzian Hyperbolic Attention on H^2 subset R^{2,1}
#   x(u) = (sqrt(1 + ||u||^2), u_1, u_2), logits = <q, k>_L = -q0*k0 + uQ . uK
uQ = rng.normal(0, 0.3, size=(N_nodes, 2))
uK = rng.normal(0, 0.3, size=(N_nodes, 2))
m_l = [np.zeros_like(uQ), np.zeros_like(uK)]
v_l = [np.zeros_like(uQ), np.zeros_like(uK)]
lor_losses = []

for step in range(1, 901):
    q0 = np.sqrt(1.0 + np.sum(uQ ** 2, axis=1, keepdims=True))
    k0 = np.sqrt(1.0 + np.sum(uK ** 2, axis=1, keepdims=True))
    logits = -(q0 @ k0.T) + (uQ @ uK.T)
    logits -= logits.max(axis=1, keepdims=True)
    probs_l = np.exp(logits)
    probs_l /= probs_l.sum(axis=1, keepdims=True)
    loss = float(-np.mean(np.sum(target_attn * np.log(probs_l + 1e-12), axis=1)))
    lor_losses.append(loss)
    dlogits = (probs_l - target_attn) / N_nodes
    duQ = (dlogits @ uK) - (dlogits @ k0) * (uQ / q0)
    duK = (dlogits.T @ uQ) - (dlogits.T @ q0) * (uK / k0)
    adam_step([uQ, uK], [duQ, duK], m_l, v_l, step, lr=0.06)

lor_top1 = float(np.mean([np.argmax(probs_l[i]) == parents[i] for i in range(1, N_nodes)]))

# Also test Euclidean Distance Attention (-||q - k||^2) for total scientific fairness!
Q_ed = rng.normal(0, 0.3, size=(N_nodes, 2))
K_ed = rng.normal(0, 0.3, size=(N_nodes, 2))
m_ed = [np.zeros_like(Q_ed), np.zeros_like(K_ed)]
v_ed = [np.zeros_like(Q_ed), np.zeros_like(K_ed)]
ed_losses = []
for step in range(1, 901):
    # -||q_i - k_j||^2 = -||q||^2 - ||k||^2 + 2 q.k
    qn2 = np.sum(Q_ed ** 2, axis=1, keepdims=True)
    kn2 = np.sum(K_ed ** 2, axis=1, keepdims=True)
    logits = -(qn2 + kn2.T - 2.0 * (Q_ed @ K_ed.T))
    logits -= logits.max(axis=1, keepdims=True)
    probs_ed = np.exp(logits)
    probs_ed /= probs_ed.sum(axis=1, keepdims=True)
    loss = float(-np.mean(np.sum(target_attn * np.log(probs_ed + 1e-12), axis=1)))
    ed_losses.append(loss)
    dlogits = (probs_ed - target_attn) / N_nodes
    # d(-||q_i - k_j||^2)/dq_i = -2(q_i - k_j)
    dQ = 2.0 * (dlogits @ K_ed - np.sum(dlogits, axis=1, keepdims=True) * Q_ed)
    dK = 2.0 * (dlogits.T @ Q_ed - np.sum(dlogits, axis=0)[:, None] * K_ed)
    adam_step([Q_ed, K_ed], [dQ, dK], m_ed, v_ed, step, lr=0.06)

ed_top1 = float(np.mean([np.argmax(probs_ed[i]) == parents[i] for i in range(1, N_nodes)]))

# Learned Lorentzian Key radii by depth
depth_radii = []
for d in range(depth + 1):
    st, en = (1 << d) - 1, (1 << (d + 1)) - 1
    radii = np.arcsinh(np.linalg.norm(uK[st:en], axis=1))
    depth_radii.append(round(float(np.mean(radii)), 3))

# Project learned Lorentzian keys to Poincare disk for visualization!
poincare_K = []
for i in range(N_nodes):
    k0_i = math.sqrt(1.0 + uK[i, 0]**2 + uK[i, 1]**2)
    poincare_K.append([round(float(uK[i, 0] / (1.0 + k0_i)), 4),
                       round(float(uK[i, 1] / (1.0 + k0_i)), 4)])

out = {
    "prolate_2sqrt_lam_sqrt2_first_10": [round(float(x), 2) for x in p_e2_x2[:10]],
    "prolate_2sqrt_lam_1_first_10": [round(float(x), 2) for x in p_e1_x2[:10]],
    "zeta_first_10": [round(float(x), 2) for x in ZETA_20[:10]],
    "prolate_lam1_corr_with_zeta_20": round(float(np.corrcoef(p_e1_x2, ZETA_20)[0, 1]), 5),
    "prolate_lam1_mean_ratio_n5_to_20": round(float(np.mean(p_e1_x2[4:] / ZETA_20[4:])), 4),
    "prolate_lam2_mean_ratio_n5_to_20": round(float(np.mean(p_e2_x2[4:] / ZETA_20[4:])), 4),
    "entropy_floor": round(entropy_floor, 4),
    "euclidean_dot_loss": round(euc_losses[-1], 4),
    "euclidean_dist_loss": round(ed_losses[-1], 4),
    "lorentzian_H2_loss": round(lor_losses[-1], 4),
    "euclidean_dot_top1": round(euc_top1, 4),
    "euclidean_dist_top1": round(ed_top1, 4),
    "lorentzian_H2_top1": round(lor_top1, 4),
    "lorentzian_key_radius_by_depth": depth_radii,
    "viz": {
        "steps": list(range(0, 900, 18)),
        "euc_dot": [round(euc_losses[i], 4) for i in range(0, 900, 18)],
        "euc_dist": [round(ed_losses[i], 4) for i in range(0, 900, 18)],
        "lor_h2": [round(lor_losses[i], 4) for i in range(0, 900, 18)],
        "floor": round(entropy_floor, 4),
        "zeta_20": [round(float(x), 2) for x in ZETA_20],
        "prolate_20": [round(float(x), 2) for x in p_e2_x2],
        "poincare_K": poincare_K,
        "parents": parents
    }
}

with open("/Users/m/.gemini/antigravity/brain/7b1edf7f-4800-4cce-bc12-f565433ca6b0/scratch/prolate_lorentz_results.json", "w") as f:
    json.dump(out, f)

print(json.dumps({k: v for k, v in out.items() if k != "viz"}, indent=2))

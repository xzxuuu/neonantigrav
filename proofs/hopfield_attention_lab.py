"""
Verification lab for 1982 Spin-Glass Hopfield Networks -> Modern Transformer Self-Attention:
1. Classical 1982 Binary Hopfield Network (N=200):
   - Sharp Amit-Gutfreund-Sompolinsky storage capacity collapse across alpha_c = 0.138
   - Exact Lyapunov energy descent (0 uphill flips)
2. Modern Continuous Hopfield Network = Transformer Self-Attention (q_new = X softmax(beta X^T q)):
   - Exponential capacity: retrieving 1 of P=2000 memories in N=200 dims (alpha=10.0, 72x classical limit!) in 1 step
   - Exact 2D symmetry-breaking bifurcation at beta_c = 2.0 for 6 unit-circle keys
"""
import json
import numpy as np

rng = np.random.default_rng(2024)

# ============================================================
# 1. CLASSICAL 1982 BINARY HOPFIELD NETWORK (N = 200)
# ============================================================
def test_classical_hopfield(N=200, P=20, noise_frac=0.18, trials=30):
    overlaps = []
    uphill_flips = 0
    total_flips = 0

    for _ in range(trials):
        pats = rng.choice([-1.0, 1.0], size=(P, N))
        W = (pats.T @ pats) / N
        np.fill_diagonal(W, 0.0)

        # Corrupt pattern 0
        s = pats[0].copy()
        n_flip = int(round(noise_frac * N))
        flip_idx = rng.choice(N, size=n_flip, replace=False)
        s[flip_idx] *= -1.0

        def energy(state):
            return -0.5 * float(state @ (W @ state))

        E_prev = energy(s)
        # Asynchronous Glauber zero-temperature updates (4 full sweeps)
        for _sweep in range(4):
            order = rng.permutation(N)
            changed = False
            for i in order:
                h = float(W[i] @ s)
                new_si = 1.0 if h >= 0 else -1.0
                if new_si != s[i]:
                    s[i] = new_si
                    changed = True
                    total_flips += 1
                    E_now = energy(s)
                    if E_now > E_prev + 1e-11:
                        uphill_flips += 1
                    E_prev = E_now
            if not changed:
                break

        m = abs(float(s @ pats[0])) / N
        overlaps.append(m)

    return {
        "N": N,
        "P": P,
        "load_alpha": round(P / N, 3),
        "mean_overlap_m": round(float(np.mean(overlaps)), 4),
        "exact_recall_rate_m_gt_0.95": round(float(np.mean(np.array(overlaps) > 0.95)), 3),
        "uphill_energy_flips": uphill_flips,
        "total_flips_checked": total_flips,
    }

classical_curve = [
    test_classical_hopfield(N=200, P=p, trials=25)
    for p in [10, 20, 26, 32, 44]
]

# ============================================================
# 2. MODERN CONTINUOUS HOPFIELD = TRANSFORMER SELF-ATTENTION
# ============================================================
N_M = 200
P_M = 2000  # alpha = P/N = 10.0 (72x past classical Hopfield's 0.138 limit!)
X = rng.standard_normal((N_M, P_M))
X /= np.linalg.norm(X, axis=0, keepdims=True)  # unit-norm stored keys

def softmax(z):
    z_shift = z - np.max(z)
    e = np.exp(z_shift)
    return e / np.sum(e)

def modern_energy(q, keys, beta):
    scores = beta * (keys.T @ q)
    m = np.max(scores)
    lse = m + np.log(np.sum(np.exp(scores - m)))
    return float(-lse / beta + 0.5 * np.dot(q, q))

# Test 1-step attention retrieval of 50 noisy queries out of P = 2000 memories!
beta_hi = 30.0
cos_before_list = []
cos_after1_list = []
energy_drop_ok = True
for idx in range(50):
    target = X[:, idx]
    noise = rng.standard_normal(N_M)
    noise /= np.linalg.norm(noise)
    # Heavy corruption: mix 0.55 target + 0.835 random noise (cosine ~ 0.55!)
    q0 = 0.55 * target + 0.835 * noise
    q0 /= np.linalg.norm(q0)
    cos_before_list.append(float(np.dot(q0, target)))

    E0 = modern_energy(q0, X, beta_hi)
    q1 = X @ softmax(beta_hi * (X.T @ q0))  # EXACT Transformer self-attention head!
    E1 = modern_energy(q1, X, beta_hi)
    if E1 > E0 + 1e-11:
        energy_drop_ok = False
    cos_after1_list.append(float(np.dot(q1, target) / (np.linalg.norm(q1) + 1e-12)))

# Verify exact 2D critical temperature beta_c = 2.0 for 6 unit-circle keys
angs = np.linspace(0, 2 * np.pi, 6, endpoint=False)
K6 = np.vstack([np.cos(angs), np.sin(angs)])  # 2 x 6
def fixed_point_radius(beta_val):
    q = np.array([0.45, 0.18])
    for _ in range(120):
        q = K6 @ softmax(beta_val * (K6.T @ q))
    return round(float(np.linalg.norm(q)), 5)

bifurcation_check = {
    "beta_1.5_below_bc2": fixed_point_radius(1.5),
    "beta_1.9_below_bc2": fixed_point_radius(1.9),
    "beta_2.5_above_bc2": fixed_point_radius(2.5),
    "beta_5.0_above_bc2": fixed_point_radius(5.0),
}

out = {
    "classical_hopfield_1982": classical_curve,
    "modern_hopfield_attention_2020": {
        "N": N_M,
        "P_memories": P_M,
        "load_alpha": P_M / N_M,
        "multiple_of_classical_limit": round((P_M / N_M) / 0.138, 1),
        "mean_cosine_before": round(float(np.mean(cos_before_list)), 4),
        "mean_cosine_after_1_attention_step": round(float(np.mean(cos_after1_list)), 6),
        "exact_lyapunov_descent_all_50": energy_drop_ok,
    },
    "2d_hex_ring_bifurcation_bc_2.0": bifurcation_check,
}
print(json.dumps(out, indent=2))

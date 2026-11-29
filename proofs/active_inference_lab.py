import json
import math
import numpy as np

# ============================================================
# ACTIVE INFERENCE AGENT WITH MARKOV BLANKET (FRISTON FEP)
#   External world: hidden oasis at x_target(t) in R^2
#   Blanket sensory state: noisy relative signal s = (x_target - x_agent) + noise
#   Internal state mu: agent's variational belief about (x_target - x_agent)
#   Preferred homeostatic prior: s_pref = (0, 0) with precision pi_p
#   Variational Free Energy:
#     F(mu, s) = 0.5 * pi_s * ||s - mu||^2 + 0.5 * pi_p * ||mu||^2 + const
#   Perception: dmu/dt = -grad_mu F = pi_s*(s - mu) - pi_p*mu  (or pure inference: pi_s*(s - mu))
#   Action:     da/dt  = -grad_a F  = +pi_s*(s - mu_pref) -> moves x_agent toward inferred target!
# ============================================================
rng = np.random.default_rng(2026)

sigma_s = 0.35      # sensory noise std
pi_s = 1.0 / (sigma_s ** 2)
pi_p = 1.2          # homeostatic prior precision around preferred state (0,0)
steps = 240
dt = 0.12

def run_agent(mode="active"):
    x = np.array([-2.2, 1.8], dtype=np.float64)
    mu = np.array([0.0, 0.0], dtype=np.float64)  # internal belief of target offset
    F_hist = []
    dist_hist = []
    bits_erased = 0.0

    for t in range(steps):
        # Slowly drifting hidden oasis (external world dynamics)
        ang = 0.025 * t
        target = np.array([1.2 * math.cos(ang), 0.9 * math.sin(1.3 * ang)])
        true_offset = target - x
        # Noisy sensory observation across the Markov blanket ○
        s = true_offset + rng.normal(0.0, sigma_s, size=2)

        # Perception update (minimizing KL divergence between belief q(eta) and posterior p(eta|s))
        if mode in ("perception_only", "active"):
            dmu = 0.45 * (s - mu)
            mu = mu + dmu
            # Information update (in bits) ~ 0.5 * log2(1 + SNR_update)
            bits_erased += 0.5 * math.log2(1.0 + float(np.dot(dmu, dmu)) / (sigma_s ** 2))

        # Action update across the Markov blanket ○ (minimizing expected surprise)
        if mode == "active":
            vel = 0.38 * mu
            x = x + dt * vel * 3.2 + rng.normal(0.0, 0.04, size=2)
        elif mode == "passive":
            # Dead Brownian diffusion
            x = x + rng.normal(0.0, 0.14, size=2)
        else:
            # Perception-only: stationary observer with tiny thermal jitter
            x = x + rng.normal(0.0, 0.04, size=2)

        # Compute Variational Free Energy F = Prediction Error (KL proxy) + Homeostatic Surprise
        err_pred = 0.5 * float(np.sum((s - mu) ** 2)) / (sigma_s ** 2)
        surprise = 0.5 * pi_p * float(np.sum((target - x) ** 2))
        F_hist.append(err_pred + surprise)
        dist_hist.append(float(np.linalg.norm(target - x)))

    return {
        "mean_free_energy_nats": round(float(np.mean(F_hist[40:])), 4),
        "final_distance_to_oasis": round(float(np.mean(dist_hist[-30:])), 4),
        "info_bits_processed": round(bits_erased, 2),
        "landauer_min_heat_kBT": round(bits_erased * math.log(2.0), 2),
    }

res_passive = run_agent("passive")
res_percept = run_agent("perception_only")
res_active  = run_agent("active")

print(json.dumps({
    "passive_dead_matter": res_passive,
    "perception_only_observer": res_percept,
    "active_inference_markov_blanket": res_active,
    "free_energy_reduction_ratio_vs_passive": round(res_passive["mean_free_energy_nats"] / res_active["mean_free_energy_nats"], 2),
    "landauer_1bit_kBT": round(math.log(2.0), 6)
}, indent=2))

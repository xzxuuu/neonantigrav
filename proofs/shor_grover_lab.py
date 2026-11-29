import json
import math
import numpy as np

# ============================================================
# 1. EXACT GROVER QUANTUM SEARCH STATE-VECTOR SIMULATION
#    N = 64 (6 qubits) and N = 256 (8 qubits)
# ============================================================
def simulate_grover(N, target=19, steps=18):
    psi = np.ones(N, dtype=np.float64) / math.sqrt(N)
    probs = [float(psi[target] ** 2)]
    for _ in range(steps):
        # Oracle O_w: flip sign of target amplitude
        psi[target] = -psi[target]
        # Diffusion D = 2|s><s| - I: reflect about mean amplitude
        mean_amp = float(np.mean(psi))
        psi = 2.0 * mean_amp - psi
        probs.append(float(psi[target] ** 2))
    theta0 = math.asin(1.0 / math.sqrt(N))
    exact = [math.sin((2 * k + 1) * theta0) ** 2 for k in range(steps + 1)]
    max_err = max(abs(a - b) for a, b in zip(probs, exact))
    k_opt = int(np.argmax(probs[: max(1, int(math.pi * math.sqrt(N) / 2))]))
    return {
        "N": N,
        "optimal_k": k_opt,
        "peak_prob": round(probs[k_opt], 6),
        "classical_avg_queries": N // 2,
        "speedup_ratio": round((N / 2.0) / k_opt, 2),
        "exact_rotation_err": max_err,
        "probs": [round(p, 5) for p in probs]
    }

g64 = simulate_grover(64, target=19, steps=16)
g256 = simulate_grover(256, target=73, steps=26)

# ============================================================
# 2. EXACT SHOR QUANTUM FOURIER TRANSFORM FACTORING
#    Register size Q >= N^2. The state after reading a^x mod N = 1 is transformed;
#    the period comes from sampled outcomes and continued fractions, nothing else.
# ============================================================
def convergent_denominator(k, Q, N):
    """Last continued-fraction convergent of k/Q with denominator below N."""
    num, den, q0, q1, best = k, Q, 1, 0, 1
    while den:
        t = num // den
        num, den = den, num - t * den
        q1, q0 = t * q1 + q0, q1
        if q1 >= N:
            break
        best = q1
    return best


def simulate_shor_qft(N, a, Q, trials=2000, seed=0):
    """Sample the QFT spectrum and recover the period from the samples only."""
    psi = np.array([1.0 if pow(a, x, N) == 1 else 0.0 for x in range(Q)], dtype=np.complex128)
    psi /= np.linalg.norm(psi)
    probs = np.abs(np.fft.ifft(psi) * math.sqrt(Q)) ** 2
    probs /= probs.sum()
    rng = np.random.default_rng(seed)
    shots_needed, periods, one_shot = [], set(), 0
    for _ in range(trials):
        accum, shots = 1, 0
        while True:
            k = int(rng.choice(Q, p=probs))
            shots += 1
            d = convergent_denominator(k, Q, N)
            l = accum * d // math.gcd(accum, d)
            accum = l if l < N else d
            if accum > 1 and pow(a, accum, N) == 1:
                break
        r = next(m for m in range(1, accum + 1) if accum % m == 0 and pow(a, m, N) == 1)
        periods.add(r)
        shots_needed.append(shots)
        one_shot += shots == 1
    r = periods.pop()
    assert not periods, "every run must find the same period"
    half = pow(a, r // 2, N)
    factors = sorted(f for f in (math.gcd(half - 1, N), math.gcd(half + 1, N)) if 1 < f < N)
    return {"N": N, "a": a, "Q": Q, "period_r": r, "factors": factors,
            "mean_measurements": round(float(np.mean(shots_needed)), 2),
            "one_measurement_success": round(one_shot / trials, 3)}

s15 = simulate_shor_qft(15, 7, Q=256)
s21 = simulate_shor_qft(21, 2, Q=512)
s35 = simulate_shor_qft(35, 2, Q=2048)

print(json.dumps({
    "grover_64": {k: v for k, v in g64.items() if k != "probs"},
    "grover_256": {k: v for k, v in g256.items() if k != "probs"},
    "shor_15": s15,
    "shor_21": s21,
    "shor_35": s35
}, indent=2))

# Checks that can fail
assert g64["exact_rotation_err"] < 1e-12 and g256["exact_rotation_err"] < 1e-12
assert g256["peak_prob"] > 0.9999 and g64["optimal_k"] == 6
assert (s15["period_r"], s15["factors"]) == (4, [3, 5])
assert (s21["period_r"], s21["factors"]) == (6, [3, 7])
assert (s35["period_r"], s35["factors"]) == (12, [5, 7])
print("Lab #10 checks passed")

import json
import math
from fractions import Fraction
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
#    Register size Q = 256 (8 qubits), collapse output register to
#    a^x mod N = 1 (periodic comb), apply exact QFT (roots of unity!),
#    measure peak, extract period r via Continued Fractions, factor via Euclid GCD!
# ============================================================
def simulate_shor_qft(N, a, Q=256):
    # Compute f(x) = a^x mod N for x = 0..Q-1
    vals = [pow(a, x, N) for x in range(Q)]
    # Collapse second register to value y = vals[0] = 1 (all outcomes give identical QFT probabilities!)
    psi = np.array([1.0 if v == 1 else 0.0 for v in vals], dtype=np.complex128)
    psi /= np.linalg.norm(psi)

    # Exact Quantum Fourier Transform: (QFT psi)_k = (1/sqrt(Q)) sum_x psi_x exp(2*pi*i*x*k/Q)
    qft_psi = np.fft.ifft(psi) * math.sqrt(Q)
    probs = np.abs(qft_psi) ** 2

    # Find strongest non-zero frequency peak k > 0
    peaks = np.argsort(probs)[::-1]
    meas_k = int([k for k in peaks if k > 0][0])
    # Continued fraction approximation to meas_k / Q with denominator <= N
    frac = Fraction(meas_k, Q).limit_denominator(N)
    r_est = frac.denominator
    # If r_est is a divisor of true period r, test multiples up to N
    r_found = None
    for mult in range(1, N):
        cand = r_est * mult
        if pow(a, cand, N) == 1:
            r_found = cand
            break

    factors = None
    if r_found and r_found % 2 == 0:
        half = pow(a, r_found // 2, N)
        f1 = math.gcd(half - 1, N)
        f2 = math.gcd(half + 1, N)
        if 1 < f1 < N or 1 < f2 < N:
            p = f1 if 1 < f1 < N else f2
            factors = sorted([p, N // p])

    return {
        "N": N,
        "a": a,
        "Q": Q,
        "measured_peak_k": meas_k,
        "continued_fraction": f"{frac.numerator}/{frac.denominator}",
        "period_r": r_found,
        "factors": factors,
        "top_peak_prob": round(float(probs[meas_k]), 4)
    }

s15 = simulate_shor_qft(15, 7, Q=256)
s21 = simulate_shor_qft(21, 2, Q=256)
s35 = simulate_shor_qft(35, 2, Q=256)

print(json.dumps({
    "grover_64": {k: v for k, v in g64.items() if k != "probs"},
    "grover_256": {k: v for k, v in g256.items() if k != "probs"},
    "shor_15": s15,
    "shor_21": s21,
    "shor_35": s35
}, indent=2))

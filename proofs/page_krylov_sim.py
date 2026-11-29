import json
import math
import os
import re
import sys
import numpy as np

rng = np.random.default_rng(2026)

# ============================================================
# 1. THE PAGE CURVE IN A RANDOM-CIRCUIT TOY MODEL OF EVAPORATION
#    N = 10 qubits (dim = 1024). Each step: chaotic Haar scrambling
#    on remaining BH qubits, then emit 1 Hawking qubit to radiation.
# ============================================================
N_QUBITS = 10
N_TRIALS = 20

def haar_unitary(dim, rng):
    Z = (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))) / math.sqrt(2.0)
    Q, R = np.linalg.qr(Z)
    d = np.diag(R)
    ph = d / np.abs(d)
    return Q * ph[None, :]

def page_exact_bits(k, N):
    m = 1 << min(k, N - k)
    n = 1 << max(k, N - k)
    if m == 1:
        return 0.0
    # Page's exact formula in nats: sum_{j=n+1}^{mn} 1/j - (m-1)/(2n)
    j = np.arange(n + 1, m * n + 1, dtype=np.float64)
    s_nats = np.sum(1.0 / j) - (m - 1.0) / (2.0 * n)
    return float(s_nats / math.log(2.0))

s_sim_accum = np.zeros(N_QUBITS + 1)
s_bh_area = np.array([N_QUBITS - k for k in range(N_QUBITS + 1)], dtype=np.float64)
s_hawking = np.array([k for k in range(N_QUBITS + 1)], dtype=np.float64)
s_page_theory = np.array([page_exact_bits(k, N_QUBITS) for k in range(N_QUBITS + 1)])

for trial in range(N_TRIALS):
    # Start with pure product state |00...0> of the black hole
    psi = np.zeros(1 << N_QUBITS, dtype=np.complex128)
    psi[0] = 1.0
    for k in range(N_QUBITS + 1):
        # Compute exact entanglement entropy between k radiation qubits and (N-k) BH qubits
        mat = psi.reshape(1 << k, 1 << (N_QUBITS - k))
        svals = np.linalg.svd(mat, compute_uv=False)
        probs = svals ** 2
        probs = probs[probs > 1e-15]
        s_bits = float(-np.sum(probs * np.log2(probs)))
        s_sim_accum[k] += s_bits

        # Scramble remaining (N-k) BH qubits before emitting next Hawking quantum
        rem_q = N_QUBITS - k
        if rem_q >= 2:
            U_bh = haar_unitary(1 << rem_q, rng)
            # Apply U_bh to the BH factor (columns of mat)
            psi = (mat @ U_bh.T).reshape(-1)

s_sim = s_sim_accum / N_TRIALS

# ============================================================
# 2. EXACT LANCZOS ALGORITHM -> KRYLOV STATE COMPLEXITY C_K(t)
#    A GUE random-matrix Hamiltonian against a disordered 1D tight-binding chain
#    (D = 48), both from the SAME starting state. Krylov complexity depends strongly
#    on the starting state, so this is not by itself a test of chaos (see the end).
# ============================================================
D = 48

def lanczos_krylov(H, psi0):
    # Full reorthogonalized Lanczos to build exact Krylov basis |K_0>, ..., |K_{D-1}>
    basis = np.zeros((D, D), dtype=np.complex128)
    a_list = []
    b_list = []
    v = psi0 / np.linalg.norm(psi0)
    basis[0] = v
    for n in range(D):
        w = H @ v
        a_n = np.vdot(v, w).real
        a_list.append(float(a_n))
        w = w - a_n * v
        if n > 0:
            w = w - b_list[-1] * basis[n - 1]
        # Full reorthogonalization (Gram-Schmidt) for machine-precision Krylov basis
        for j in range(n + 1):
            w -= np.vdot(basis[j], w) * basis[j]
        if n < D - 1:
            b_n = float(np.linalg.norm(w))
            if b_n < 1e-12:
                break
            b_list.append(b_n)
            v = w / b_n
            basis[n + 1] = v
    return basis[: len(a_list)], np.array(a_list), np.array(b_list)

def evolve_krylov_complexity(H, psi0, times):
    basis, a_arr, b_arr = lanczos_krylov(H, psi0)
    K_dim = basis.shape[0]
    evals, evecs = np.linalg.eigh(H)
    c0 = evecs.conj().T @ psi0
    ns = np.arange(K_dim, dtype=np.float64)
    ck = []
    wavepackets = []
    for t in times:
        psi_t = evecs @ (np.exp(-1j * evals * t) * c0)
        amps = basis.conj() @ psi_t
        probs = np.abs(amps) ** 2
        ck.append(float(np.sum(ns * probs)))
        wavepackets.append([round(float(p), 4) for p in probs])
    return np.array(ck), wavepackets, b_arr

times = np.linspace(0.0, 28.0, 71)

# Chaotic GUE Black Hole (averaged over 25 realizations for clean curve, plus 1 single realization for live wavepacket)
ck_gue_acc = np.zeros_like(times)
single_wavepackets = None
single_b = None
for idx in range(25):
    A = rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D))
    H_gue = (A + A.conj().T) / (2.0 * math.sqrt(2.0 * D)) * 3.0  # spectral width ~ 6
    # Maximally coherent thermal-like initial state (|K_0> = equal superposition in energy/computational basis)
    psi0 = np.ones(D, dtype=np.complex128) / math.sqrt(D)
    ck_i, wps, b_arr = evolve_krylov_complexity(H_gue, psi0, times)
    ck_gue_acc += ck_i
    if idx == 0:
        single_wavepackets = wps
        single_b = b_arr
ck_gue = ck_gue_acc / 25.0

# Disordered 1D chain (localisation limits its spread)
H_int = np.zeros((D, D), dtype=np.complex128)
for i in range(D - 1):
    H_int[i, i + 1] = H_int[i + 1, i] = 0.65
for i in range(D):
    H_int[i, i] = rng.uniform(-1.2, 1.2)
psi0_same = np.ones(D, dtype=np.complex128) / math.sqrt(D)  # same start as the random-matrix runs
ck_int, _, _ = evolve_krylov_complexity(H_int, psi0_same, times)

# Counter-example kept on purpose: a clean (integrable) chain started on one site
H_clean = np.zeros((D, D), dtype=np.complex128)
for i in range(D - 1):
    H_clean[i, i + 1] = H_clean[i + 1, i] = 0.65
psi0_site = np.zeros(D, dtype=np.complex128)
psi0_site[0] = 1.0
ck_clean, _, _ = evolve_krylov_complexity(H_clean, psi0_site, times)

# Pick 15 evenly spaced wavepacket snapshots for compact HTML embedding
snap_indices = [int(round(i * (len(times) - 1) / 14)) for i in range(15)]
wp_snaps = [single_wavepackets[i] for i in snap_indices]
wp_times = [round(float(times[i]), 2) for i in snap_indices]

out = {
    "page_curve": {
        "k": list(range(N_QUBITS + 1)),
        "sim_unitary": [round(float(x), 4) for x in s_sim],
        "page_exact": [round(float(x), 4) for x in s_page_theory],
        "hawking_paradox": [round(float(x), 4) for x in s_hawking],
        "bh_area_bound": [round(float(x), 4) for x in s_bh_area],
        "page_time_k": N_QUBITS // 2,
        "peak_entropy_bits": round(float(np.max(s_sim)), 4),
        "final_entropy_bits": round(float(s_sim[-1]), 6),
    },
    "krylov": {
        "D": D,
        "times": [round(float(t), 2) for t in times],
        "ck_chaotic_bh": [round(float(x), 3) for x in ck_gue],
        "ck_integrable": [round(float(x), 3) for x in ck_int],
        "peak_ck": round(float(np.max(ck_gue)), 2),
        "plateau_ck": round(float(np.mean(ck_gue[-15:])), 2),
        "snap_times": wp_times,
        "wavepackets": wp_snaps,
    }
}

if len(sys.argv) > 1:  # optional: python3 page_krylov_sim.py results.json
    with open(sys.argv[1], "w") as f:
        json.dump(out, f)

print(json.dumps({
    "page_sim": out["page_curve"]["sim_unitary"],
    "page_exact": out["page_curve"]["page_exact"],
    "peak_entropy_bits": out["page_curve"]["peak_entropy_bits"],
    "final_entropy_bits": out["page_curve"]["final_entropy_bits"],
    "krylov_peak_chaotic": out["krylov"]["peak_ck"],
    "krylov_plateau_chaotic": out["krylov"]["plateau_ck"],
    "krylov_peak_disordered_same_start": round(float(np.max(ck_int)), 2),
    "krylov_peak_clean_chain_one_site": round(float(np.max(ck_clean)), 2)
}, indent=2))

# Checks that can fail
assert np.allclose(s_sim, s_page_theory, atol=0.02) and s_sim[-1] < 1e-9
assert 20.0 < ck_gue.max() < 24.0
assert ck_int.max() < 0.75 * ck_gue.max()
assert ck_clean.max() > ck_gue.max(), "the contrast is not a general chaos criterion"
page = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "labs", "page_krylov_viz.html"), encoding="utf-8").read()
for name, values in (("sim", out["page_curve"]["sim_unitary"]), ("bh", out["krylov"]["ck_chaotic_bh"]), ("integ", out["krylov"]["ck_integrable"])):
    typed = [float(x) for x in re.search(r"\b%s: \[([^\]]*)\]" % name, page).group(1).split(",")]
    assert len(typed) == len(values) and np.allclose(typed, values, atol=2e-3), f"page data {name} differs"
print("Lab #08 checks passed")

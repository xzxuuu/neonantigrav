import json
import math
import cmath
import numpy as np

PHI = (1.0 + math.sqrt(5.0)) / 2.0

# ============================================================
# 1. FIBONACCI ANYON TOPOLOGICAL QUANTUM COMPUTING
#    Fusion rule: tau x tau = 1 + tau  =>  d_tau = phi = 1.618034
# ============================================================
R1 = cmath.exp(-4j * math.pi / 5.0)  # vacuum channel 1
Rt = cmath.exp( 3j * math.pi / 5.0)  # tau channel

sigma1 = np.array([[R1, 0.0], [0.0, Rt]], dtype=np.complex128)
F = np.array([
    [1.0 / PHI, 1.0 / math.sqrt(PHI)],
    [1.0 / math.sqrt(PHI), -1.0 / PHI]
], dtype=np.complex128)
sigma2 = F @ sigma1 @ F.conj().T

# Verify exact Yang-Baxter Braid Relation: s1 s2 s1 == s2 s1 s2
yb_err = float(np.linalg.norm(sigma1 @ sigma2 @ sigma1 - sigma2 @ sigma1 @ sigma2))
unitary_err = float(np.linalg.norm(sigma2 @ sigma2.conj().T - np.eye(2)))

# Find short exact golden braids approximating Quantum NOT (X) and Hadamard (H)
# Use beam search over generators {s1, s1^-1, s2, s2^-1} up to length 12!
gens = {
    "s1": sigma1,
    "S1": sigma1.conj().T,
    "s2": sigma2,
    "S2": sigma2.conj().T,
}
inv_map = {"s1": "S1", "S1": "s1", "s2": "S2", "S2": "s2"}

def gate_fidelity(U, target):
    # Projective SU(2) fidelity: |Tr(U^dag target)| / 2 in [0, 1]
    return float(abs(np.trace(U.conj().T @ target)) / 2.0)

X_gate = np.array([[0, 1], [1, 0]], dtype=np.complex128)
H_gate = np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2.0)

def compile_braid(target, max_len=12, beam_width=350):
    beam = [([], np.eye(2, dtype=np.complex128), gate_fidelity(np.eye(2), target))]
    best = beam[0]
    for depth in range(1, max_len + 1):
        cand = []
        for word, U, _ in beam:
            last = word[-1] if word else None
            for gname, G in gens.items():
                if last and inv_map[last] == gname:
                    continue
                U2 = G @ U
                fid = gate_fidelity(U2, target)
                w2 = word + [gname]
                if fid > best[2]:
                    best = (w2, U2, fid)
                cand.append((w2, U2, fid))
        # Deduplicate roughly by trace & keep top beam_width
        cand.sort(key=lambda x: x[2], reverse=True)
        beam = cand[:beam_width]
    return best[0], round(best[2], 6)

x_word, x_fid = compile_braid(X_gate, max_len=12, beam_width=320)
h_word, h_fid = compile_braid(H_gate, max_len=12, beam_width=320)

# ============================================================
# 2. EXACT BELL-CHSH VIOLATION ON ENTANGLED PAIR |Phi+>
#    |Phi+> = (|00> + |11>)/sqrt(2), spin-1/2 angles (0, th, 2th, 3th)
# ============================================================
phi_plus = np.array([1, 0, 0, 1], dtype=np.complex128) / math.sqrt(2.0)
sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)

def op_angle(ang):
    return math.cos(ang) * sz + math.sin(ang) * sx

def corr(a, b):
    M = np.kron(op_angle(a), op_angle(b))
    return float(np.vdot(phi_plus, M @ phi_plus).real)

chsh_45 = abs(corr(0, math.pi/4) + corr(math.pi/2, math.pi/4) + corr(math.pi/2, 3*math.pi/4) - corr(0, 3*math.pi/4))

# Verify Fibonacci Hilbert space dimensions for N = 2..10 anyons fusing to vacuum
fib_dims = [1, 0]  # N=0: 1, N=1: 0, N=2: 1, N=3: 1, N=4: 2, N=5: 3, N=6: 5...
for n in range(2, 11):
    # Track counts of [1, tau] channels
    pass
# Exact fusion matrix [[0, 1], [1, 1]]^N applied to [1, 0]
FM = np.array([[0, 1], [1, 1]])
v = np.array([1, 0])
fusion_vac_dims = []
for n in range(1, 10):
    v = FM @ v
    fusion_vac_dims.append(int(v[0]))

print(json.dumps({
    "golden_quantum_dimension_d_tau": round(PHI, 6),
    "yang_baxter_error": yb_err,
    "unitary_error": unitary_err,
    "fibonacci_hilbert_dims_N1_to_9": fusion_vac_dims,
    "compiled_NOT_X_braid": x_word,
    "compiled_NOT_X_fidelity": x_fid,
    "compiled_Hadamard_braid": h_word,
    "compiled_Hadamard_fidelity": h_fid,
    "bell_CHSH_at_45deg": round(chsh_45, 6),
    "tsirelson_bound_2sqrt2": round(2.0 * math.sqrt(2.0), 6),
    "classical_bell_limit": 2.0
}, indent=2))

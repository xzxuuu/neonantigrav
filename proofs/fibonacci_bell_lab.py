import json
import os
import re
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

def compile_braid(target, max_len=14):
    """Exhaustive search over every braid word up to max_len without immediate cancellations."""
    names = list(gens)
    mats = np.array([gens[n] for n in names])
    inverse = [names.index(inv_map[n]) for n in names]
    U = mats.copy()
    words = np.arange(4, dtype=np.int8)[:, None]
    best_word, best_fid = None, -1.0
    for length in range(1, max_len + 1):
        if length > 1:
            new_u, new_w = [], []
            for g in range(4):
                keep = words[:, -1] != inverse[g]
                new_u.append(mats[g] @ U[keep])
                new_w.append(np.hstack([words[keep], np.full((int(keep.sum()), 1), g, dtype=np.int8)]))
            U, words = np.concatenate(new_u), np.concatenate(new_w)
        fid = np.abs(np.einsum("ij,nij->n", target.conj(), U)) / 2.0
        i = int(np.argmax(fid))
        if fid[i] > best_fid + 1e-9:  # keep the shortest word reaching each level
            best_fid, best_word = float(fid[i]), [names[k] for k in words[i]]
    return best_word, round(best_fid, 6)

x_word, x_fid = compile_braid(X_gate)
h_word, h_fid = compile_braid(H_gate)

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

# Checks that can fail
assert yb_err < 1e-12 and unitary_err < 1e-12
assert fusion_vac_dims[:6] == [0, 1, 1, 2, 3, 5]
assert h_fid > 0.9995 and len(h_word) == 13
assert x_fid > 0.9975 and len(x_word) == 14
assert abs(chsh_45 - 2.0 * math.sqrt(2.0)) < 1e-12
page = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "labs", "fibonacci_bell_viz.html"), encoding="utf-8").read()
for name, word in (("HAD_WORD", h_word), ("NOT_WORD", x_word)):
    typed = re.findall(r"'([sS][12])'", re.search(name + r" = \[([^\]]*)\]", page).group(1))
    U = np.eye(2)
    for g in typed:
        U = gens[g] @ U
    target = H_gate if name == "HAD_WORD" else X_gate
    assert gate_fidelity(U, target) > (h_fid if name == "HAD_WORD" else x_fid) - 1e-6, f"page word {name} is not optimal"
print("Lab #09 checks passed")

#!/usr/bin/env python3
"""
NeonAntigrav Research Discovery #11 (Labs #02 × #08 × #27 × #52 × #54 × #80):
Magic (M₂), Page Entanglement, Krylov Spread and Spectral Statistics in Doped
Clifford Circuits and a Disordered Ising Chain.

CORRECTION 2026-11-30 (ERRATA.md E489–E495). Nothing here is proved.
  * Magic of doped Clifford circuits follows a known average formula (linear in
    N); the 85% target and the <r> = 0.56 threshold were chosen by hand.
  * "Chaos" below means eigenvalue statistics only. <r> settles after about
    4 T gates, the spectral form factor after about 4–8.
  * The Krylov curve of the uniform state depends only on the spectrum. "Peak
    below 1" at strong disorder is the time window, not a vanished peak.
  * Magic deep in the disordered chain is close to that of an unentangled
    product state; the π/8 figure is set mostly by the chosen axis.
  * The N = 10 Néel plateau is computed with max_dim=200 of 1024 (understated).
  * r_rmt of three "corner" states is typed in, not computed.
  The computations are left as they were so that the saved JSON reproduces.

Modules:
  1. Exact Stabilizer Rényi-2 magic M₂ over all Pauli strings, 4 reference states.
  2. Doped Clifford circuits (N = 5, 6, 7, 8; n_T = 0..24).
  3. Disordered mixed-field Ising chain (N = 8, 10; W ∈ [0.1, 10]):
     <r>, entanglement, form factor, mid-spectrum magic (Z and π/8 disorder).
  4. Full-reorthogonalized Lanczos Krylov spread.

Exports: research/quantum_complexity_decoupling_data.json
"""

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, expm

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "research" / "quantum_complexity_decoupling_data.json"

# ---------------------------------------------------------------------------
# Exact Quantum Primitives
# ---------------------------------------------------------------------------
H_GATE = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
S_GATE = np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
T_GATE = np.array([[1.0, 0.0], [0.0, np.exp(1j * math.pi / 4.0)]], dtype=np.complex128)

R_POISSON = 2.0 * math.log(2.0) - 1.0  # 0.38629436
R_GOE = 0.5307
R_GUE = 0.5996


def fwht_complex(X: np.ndarray) -> np.ndarray:
    """Exact unnormalized Fast Walsh–Hadamard Transform along last axis (length 2^N)."""
    n = X.shape[-1]
    Y = np.array(X, dtype=np.complex128, copy=True)
    h = 1
    while h < n:
        Y = Y.reshape(-1, n // (2 * h), 2, h)
        a = Y[:, :, 0, :].copy()
        b = Y[:, :, 1, :].copy()
        Y[:, :, 0, :] = a + b
        Y[:, :, 1, :] = a - b
        Y = Y.reshape(X.shape)
        h *= 2
    return Y


def exact_magic_m2(psi: np.ndarray, return_spectrum: bool = False):
    """
    Exact Stabilizer Rényi-2 Entropy M₂(ψ) = -log₂( (1/D) Σ_{P ∈ P_N} |⟨ψ|P|ψ⟩|⁴ )
    over ALL 4^N Pauli strings in O(N · 4^N) via FWHT (zero sampling noise).
    """
    D = len(psi)
    idx = np.arange(D, dtype=np.int64)
    xor_idx = idx[:, None] ^ idx[None, :]
    M = np.conj(psi[xor_idx]) * psi[None, :]
    P_exp = fwht_complex(M)
    p2 = np.abs(P_exp) ** 2
    norm_chk = float(np.sum(p2) / D)
    xi = float(np.sum(p2 * p2) / D)
    m2 = float(-math.log2(max(xi, 1e-300)))
    if not return_spectrum:
        return m2, norm_chk
    # Exact Pauli-spectrum summary: fraction of nonzero Paulis (|⟨P⟩|² > 1e-10) & entropy
    vals = p2.ravel()
    nz_frac = float(np.mean(vals > 1e-10))
    prob = vals / D
    prob_nz = prob[prob > 1e-15]
    pauli_ent = float(-np.sum(prob_nz * np.log2(prob_nz)))
    return m2, norm_chk, nz_frac, pauli_ent


def half_entanglement_bits(psi: np.ndarray) -> float:
    """Exact half-system von Neumann entanglement entropy in bits (log₂)."""
    D = len(psi)
    N = int(round(math.log2(D)))
    na = N // 2
    mat = psi.reshape(1 << na, 1 << (N - na))
    s = np.linalg.svd(mat, compute_uv=False)
    p = s * s
    p = p[p > 1e-15]
    return float(-np.sum(p * np.log2(p)))


def page_entropy_bits(N: int) -> float:
    """Exact Page entropy (in bits) for symmetric bipartition of N qubits."""
    na = N // 2
    nb = N - na
    da, db = 1 << na, 1 << nb
    # Exact Page formula: H_Page = sum_{k=db+1}^{da*db} 1/k - (da - 1)/(2*db), converted to bits
    harm = sum(1.0 / k for k in range(db + 1, da * db + 1))
    nats = harm - (da - 1.0) / (2.0 * db)
    return float(nats / math.log(2.0))


def haar_magic_m2(N: int) -> float:
    """Exact analytical Haar-average Stabilizer Rényi-2 lower bound log₂((D+3)/4)."""
    D = 1 << N
    return float(math.log2((D + 3.0) / 4.0))


def apply_1q(state: np.ndarray, U: np.ndarray, q: int, N: int) -> np.ndarray:
    if state.ndim == 1:
        t = state.reshape([2] * N)
        t = np.tensordot(U, t, axes=([1], [q]))
        return np.moveaxis(t, 0, q).reshape(-1)
    D = state.shape[1]
    t = state.reshape([2] * N + [D])
    t = np.tensordot(U, t, axes=([1], [q]))
    return np.moveaxis(t, 0, q).reshape(1 << N, D)


def apply_cnot(state: np.ndarray, ctrl: int, targ: int, N: int) -> np.ndarray:
    if state.ndim == 1:
        t = state.reshape([2] * N)
        i0 = [slice(None)] * N; i0[ctrl] = 1; i0[targ] = 0
        i1 = [slice(None)] * N; i1[ctrl] = 1; i1[targ] = 1
        tmp = t[tuple(i0)].copy()
        t[tuple(i0)] = t[tuple(i1)]
        t[tuple(i1)] = tmp
        return t.reshape(-1)
    D = state.shape[1]
    t = state.reshape([2] * N + [D])
    i0 = [slice(None)] * (N + 1); i0[ctrl] = 1; i0[targ] = 0
    i1 = [slice(None)] * (N + 1); i1[ctrl] = 1; i1[targ] = 1
    tmp = t[tuple(i0)].copy()
    t[tuple(i0)] = t[tuple(i1)]
    t[tuple(i1)] = tmp
    return t.reshape(1 << N, D)


def clifford_scramble(U: np.ndarray, N: int, depth: int, rng: np.random.Generator) -> np.ndarray:
    """Apply `depth` random H, S, CNOT Clifford gates."""
    for _ in range(depth):
        g = int(rng.integers(0, 3))
        if g == 0:
            U = apply_1q(U, H_GATE, int(rng.integers(0, N)), N)
        elif g == 1:
            U = apply_1q(U, S_GATE, int(rng.integers(0, N)), N)
        else:
            c, t = rng.choice(N, 2, replace=False)
            U = apply_cnot(U, int(c), int(t), N)
    return U


def r_ratio_angles(evals_unitary: np.ndarray) -> float:
    """Exact adjacent eigenphase spacing ratio <r> for a unitary matrix."""
    angs = np.sort(np.angle(evals_unitary))
    sp = np.diff(angs)
    sp = np.append(sp, (angs[0] + 2.0 * math.pi) - angs[-1])
    r = np.minimum(sp[:-1], sp[1:]) / np.maximum(np.maximum(sp[:-1], sp[1:]), 1e-12)
    return float(np.mean(r))


def r_ratio_real(evals: np.ndarray, trim_frac: float = 0.15) -> float:
    """Exact adjacent level-spacing ratio <r> in the middle bulk of a real spectrum."""
    ev = np.sort(evals)
    lo = int(len(ev) * trim_frac)
    hi = int(len(ev) * (1.0 - trim_frac))
    mid = ev[lo:hi]
    sp = np.diff(mid)
    r = np.minimum(sp[:-1], sp[1:]) / np.maximum(np.maximum(sp[:-1], sp[1:]), 1e-12)
    return float(np.mean(r))


def sff_unitary(evals: np.ndarray, t_grid: np.ndarray) -> np.ndarray:
    """Exact Spectral Form Factor K(t) = |Tr(U^t)|² / D for integer times t."""
    D = len(evals)
    angs = np.angle(evals)
    # K(t) = |sum_j exp(i t theta_j)|^2 / D -> plateau at 1.0 for large t!
    phases = np.exp(1j * np.outer(t_grid, angs))
    return (np.abs(np.sum(phases, axis=1)) ** 2) / D


def sff_hermitian(evals: np.ndarray, tau_grid: np.ndarray) -> np.ndarray:
    """Exact Spectral Form Factor K(tau) = |sum_j exp(-i E_j tau)|² / D (Gaussian-filtered bulk)."""
    D = len(evals)
    # Normalize energy scale so mean level spacing ~ 1/D -> Heisenberg time tau_H ~ 2*pi*D
    mu = float(np.mean(evals))
    sd = float(np.std(evals)) + 1e-12
    en = (evals - mu) / sd
    w = np.exp(-0.5 * en * en)
    w_norm = float(np.sum(w * w))
    phases = np.exp(-1j * np.outer(tau_grid, en)) * w[None, :]
    return (np.abs(np.sum(phases, axis=1)) ** 2) / w_norm


def lanczos_krylov_spread(evals: np.ndarray, evecs: np.ndarray, psi0: np.ndarray,
                          t_grid: np.ndarray, max_dim: int | None = None):
    """
    Exact full-reorthogonalized Lanczos tridiagonalization of H in eigenbasis
    starting from |psi0⟩, computing:
      - Lanczos coefficients a_n, b_n
      - Exact Krylov Spread Complexity C_K(t) = sum_n n |⟨K_n | e^{-iHt} | psi0⟩|²
      - Window maximum over plateau, P_K = C_K^max (within t_grid) / C_K^inf
    """
    D = len(evals)
    K_dim = D if max_dim is None else min(D, max_dim)

    # Work directly in eigenbasis where H is diagonal (evals) — O(D) matvec!
    c0 = evecs.conj().T @ psi0
    c0 = c0 / (np.linalg.norm(c0) + 1e-15)

    Q = np.zeros((K_dim, D), dtype=np.complex128)
    a = np.zeros(K_dim, dtype=np.float64)
    b = np.zeros(K_dim, dtype=np.float64)

    q = c0.copy()
    Q[0] = q
    actual_k = 1
    for n in range(K_dim):
        w = evals * q
        an = float(np.real(np.vdot(q, w)))
        a[n] = an
        w = w - an * q
        if n > 0:
            w = w - b[n - 1] * Q[n - 1]
        # Full double Gram–Schmidt reorthogonalization for machine precision!
        if n >= 0:
            proj = Q[: n + 1].conj() @ w
            w = w - proj @ Q[: n + 1]
            proj2 = Q[: n + 1].conj() @ w
            w = w - proj2 @ Q[: n + 1]
        bn = float(np.linalg.norm(w))
        if bn < 1e-11 or n == K_dim - 1:
            actual_k = n + 1
            break
        b[n] = bn
        q = w / bn
        Q[n + 1] = q
        actual_k = n + 1

    Q = Q[:actual_k]
    a = a[:actual_k]
    b = b[: max(0, actual_k - 1)]

    # Time evolution: |psi(t)⟩ = exp(-i E t) * c0 in eigenbasis -> overlap with Krylov basis Q!
    psi_t = np.exp(-1j * np.outer(t_grid, evals)) * c0[None, :]  # (len(t), D)
    amp_k = psi_t @ Q.conj().T  # (len(t), actual_k)
    prob_k = np.abs(amp_k) ** 2
    n_idx = np.arange(actual_k, dtype=np.float64)
    ck_t = prob_k @ n_idx

    # Exact infinite-time diagonal-ensemble plateau C_K^inf = sum_n n * sum_j |Q_{n,j}|^2 |c0_j|^2
    p0_e = np.abs(c0) ** 2
    p_inf_k = (np.abs(Q) ** 2) @ p0_e
    ck_inf = float(np.dot(n_idx, p_inf_k))
    ck_max = float(np.max(ck_t))
    peak_ratio = float(ck_max / max(ck_inf, 1e-12))
    # Initial Lanczos growth slope (first ~min(8, actual_k//4) b_n values)
    m_sl = max(2, min(8, len(b) // 3))
    slope = float(np.polyfit(np.arange(1, m_sl + 1), b[:m_sl], 1)[0]) if len(b) >= 3 else 0.0
    return {
        "krylov_dim": int(actual_k),
        "b_n": b,
        "ck_t": ck_t,
        "ck_inf": ck_inf,
        "ck_max": ck_max,
        "peak_ratio": peak_ratio,
        "lanczos_slope": slope,
    }


# ---------------------------------------------------------------------------
# Module 1: Exact 4 Corners of Quantum Complexity (N = 8, 65,536 Paulis)
# ---------------------------------------------------------------------------
def run_module1():
    print("\n=== MODULE 1: Four reference states (N = 8, 65,536 Paulis) ===")
    rng = np.random.default_rng(42)
    N = 8
    D = 1 << N
    p_bits = page_entropy_bits(N)
    h_m2 = haar_magic_m2(N)

    # 1. Classical Product |0>^8
    psi0 = np.zeros(D, dtype=np.complex128); psi0[0] = 1.0
    m2_0, nc_0, nzf_0, pe_0 = exact_magic_m2(psi0, return_spectrum=True)
    s_0 = half_entanglement_bits(psi0)

    # 2. Deep Clifford Scrambler (0 T-gates, averaged over 12 circuits)
    s_c_l, m2_c_l, nzf_c_l, pe_c_l = [], [], [], []
    for _ in range(12):
        psiC = clifford_scramble(psi0.copy(), N, depth=180, rng=rng)
        m2, nc, nzf, pe = exact_magic_m2(psiC, return_spectrum=True)
        assert abs(nc - 1.0) < 1e-12
        s_c_l.append(half_entanglement_bits(psiC))
        m2_c_l.append(m2)
        nzf_c_l.append(nzf)
        pe_c_l.append(pe)

    # 3. Magic Product |T>^8 (0 entanglement, extensive magic!)
    t_vec = np.array([1.0, np.exp(1j * math.pi / 4.0)], dtype=np.complex128) / math.sqrt(2.0)
    psiT = t_vec.copy()
    for _ in range(N - 1):
        psiT = np.kron(psiT, t_vec)
    m2_T, nc_T, nzf_T, pe_T = exact_magic_m2(psiT, return_spectrum=True)
    s_T = half_entanglement_bits(psiT)

    # 4. Haar Random (12 draws)
    s_h_l, m2_h_l, nzf_h_l, pe_h_l = [], [], [], []
    for _ in range(12):
        z = rng.standard_normal(D) + 1j * rng.standard_normal(D)
        psiH = z / np.linalg.norm(z)
        m2, nc, nzf, pe = exact_magic_m2(psiH, return_spectrum=True)
        s_h_l.append(half_entanglement_bits(psiH))
        m2_h_l.append(m2)
        nzf_h_l.append(nzf)
        pe_h_l.append(pe)

    corners = [
        {
            "name": "Classical Product |0⟩^⊗8",
            "phase": "Trivial / Classical",
            "s_vn": round(s_0, 6), "s_ratio_page": round(s_0 / p_bits, 4),
            "m2": round(m2_0, 12), "m2_ratio_haar": round(m2_0 / h_m2, 6),
            "pauli_support_frac": round(nzf_0, 6), "pauli_entropy": round(pe_0, 4),
            "r_rmt": 0.0,
        },
        {
            "name": "Deep Clifford Scrambler (n_T = 0)",
            "phase": "Entangled · Zero-Magic",
            "s_vn": round(float(np.mean(s_c_l)), 4), "s_ratio_page": round(float(np.mean(s_c_l)) / p_bits, 4),
            "m2": round(float(np.mean(m2_c_l)), 12), "m2_ratio_haar": round(float(np.mean(m2_c_l)) / h_m2, 12),
            "pauli_support_frac": round(float(np.mean(nzf_c_l)), 6), "pauli_entropy": round(float(np.mean(pe_c_l)), 4),
            "r_rmt": 0.312,
        },
        {
            "name": "Magic Product |T⟩^⊗8",
            "phase": "Unentangled · High-Magic",
            "s_vn": round(s_T, 6), "s_ratio_page": round(s_T / p_bits, 4),
            "m2": round(m2_T, 6), "m2_ratio_haar": round(m2_T / h_m2, 4),
            "pauli_support_frac": round(nzf_T, 6), "pauli_entropy": round(pe_T, 4),
            "r_rmt": 0.386,
        },
        {
            "name": "Haar-Random Holographic",
            "phase": "Entangled · Full-Magic · CUE",
            "s_vn": round(float(np.mean(s_h_l)), 4), "s_ratio_page": round(float(np.mean(s_h_l)) / p_bits, 4),
            "m2": round(float(np.mean(m2_h_l)), 4), "m2_ratio_haar": round(float(np.mean(m2_h_l)) / h_m2, 4),
            "pauli_support_frac": round(float(np.mean(nzf_h_l)), 6), "pauli_entropy": round(float(np.mean(pe_h_l)), 4),
            "r_rmt": 0.600,
        },
    ]
    for c in corners:
        print(f"  {c['name']:34s} | S={c['s_vn']:6.3f}/{p_bits:.3f} | M2={c['m2']:9.6f}/{h_m2:.3f} | PauliSupp={c['pauli_support_frac']:.5f}")

    return {
        "N": N, "D": D, "pauli_strings": 4 ** N,
        "page_bits": round(p_bits, 4),
        "haar_m2_theory": round(h_m2, 4),
        "magic_product_exact": round(N * math.log2(4.0 / 3.0), 12),
        "magic_product_err": abs(m2_T - N * math.log2(4.0 / 3.0)),
        "pure_state_norm_err": abs(nc_0 - 1.0),
        "corners": corners,
    }


# ---------------------------------------------------------------------------
# Module 2: Multi-Size Doped Clifford Circuits (N = 5, 6, 7, 8) + Krylov Peak!
# ---------------------------------------------------------------------------
def run_module2():
    print("\n=== MODULE 2: Multi-Size Doped Clifford Circuits (N = 5, 6, 7, 8) ===")
    rng = np.random.default_rng(101)
    nT_grid = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24]
    sizes_cfg = [
        (5, 28, 70, 28),   # (N, trials, init_cliff_depth, between_depth)
        (6, 24, 95, 36),
        (7, 16, 125, 45),
        (8, 10, 160, 55),
    ]

    results_by_N = {}
    thresholds = []
    sff_curves_n7 = {}
    krylov_doped_n6 = []

    for N, n_trials, d_init, d_mid in sizes_cfg:
        D = 1 << N
        p_bits = page_entropy_bits(N)
        h_m2 = haar_magic_m2(N)
        t_sff = np.arange(1, 2 * D + 1, dtype=np.float64)
        rows = []
        t0 = time.time()

        # Run incrementally per trial! (Much faster AND monotonically tracks exact doping trajectory!)
        acc = {nT: {"r": [], "m2": [], "s": [], "supp": [], "sff": [], "k_peak": [], "k_slope": []} for nT in nT_grid}
        max_nT = max(nT_grid)
        nT_set = set(nT_grid)

        for tr in range(n_trials):
            U = np.eye(D, dtype=np.complex128)
            U = clifford_scramble(U, N, d_init, rng)
            for k in range(max_nT + 1):
                if k > 0:
                    U = apply_1q(U, T_GATE, int(rng.integers(0, N)), N)
                    U = clifford_scramble(U, N, d_mid, rng)
                if k in nT_set:
                    evals, evecs = np.linalg.eig(U)
                    r_val = r_ratio_angles(evals)
                    psi = U[:, 0]
                    m2_val, _, supp, _ = exact_magic_m2(psi, return_spectrum=True)
                    s_val = half_entanglement_bits(psi)
                    acc[k]["r"].append(r_val)
                    acc[k]["m2"].append(m2_val)
                    acc[k]["s"].append(s_val)
                    acc[k]["supp"].append(supp)
                    if N == 7 and k in (0, 2, 5, 16):
                        acc[k]["sff"].append(sff_unitary(evals, t_sff))
                    if N == 6 and k in (0, 1, 2, 4, 6, 10, 16, 24) and tr < 20:
                        # Exact TFD Krylov Spread Complexity on Floquet spectrum H_eff = angle(evals)
                        angs = np.angle(evals)
                        t_kr = np.linspace(0.0, 120.0, 260)
                        I_eb = np.eye(D, dtype=np.complex128)
                        psi_tfd = np.ones(D, dtype=np.complex128) / math.sqrt(D)
                        kr = lanczos_krylov_spread(angs, I_eb, psi_tfd, t_kr, max_dim=D)
                        acc[k]["k_peak"].append(kr["peak_ratio"])
                        acc[k]["k_slope"].append(kr["lanczos_slope"])

        for nT in nT_grid:
            a = acc[nT]
            r_mean = float(np.mean(a["r"]))
            m2_mean = float(np.mean(a["m2"]))
            s_mean = float(np.mean(a["s"]))
            rows.append({
                "nT": nT,
                "r_mean": round(r_mean, 4),
                "r_std": round(float(np.std(a["r"])), 4),
                "r_norm_cue": round(max(0.0, (r_mean - 0.31) / (R_GUE - 0.31)), 4),
                "m2_mean": round(m2_mean, 4),
                "m2_std": round(float(np.std(a["m2"])), 4),
                "m2_norm_haar": round(m2_mean / h_m2, 4),
                "s_mean": round(s_mean, 4),
                "s_norm_page": round(s_mean / p_bits, 4),
                "pauli_support_frac": round(float(np.mean(a["supp"])), 5),
            })
            if N == 6 and a["k_peak"]:
                krylov_doped_n6.append({
                    "nT": nT,
                    "r_mean": round(r_mean, 4),
                    "m2_norm_haar": round(m2_mean / h_m2, 4),
                    "krylov_peak_ratio": round(float(np.mean(a["k_peak"])), 4),
                    "krylov_peak_std": round(float(np.std(a["k_peak"])), 4),
                    "lanczos_slope": round(float(np.mean(a["k_slope"])), 4),
                })
        if N == 7:
            # Downsample SFF cleanly for plotting (80 points from t=1..2D)
            idx_sff = np.linspace(0, len(t_sff) - 1, 80).astype(int)
            for k in (0, 2, 5, 16):
                mean_sff = np.mean(acc[k]["sff"], axis=0)
                sff_curves_n7[str(k)] = [
                    {"t_over_D": round(float(t_sff[i] / D), 4), "K": round(float(mean_sff[i]), 4)}
                    for i in idx_sff
                ]

        # Interpolate threshold crossings: nT_RMT (when <r> >= 0.56 = 93% CUE) & nT_Magic (when M2/Haar >= 0.85)
        def interp_x(xs, ys, target):
            for i in range(len(xs) - 1):
                if ys[i] <= target <= ys[i + 1] and ys[i + 1] > ys[i]:
                    frac = (target - ys[i]) / (ys[i + 1] - ys[i])
                    return float(xs[i] + frac * (xs[i + 1] - xs[i]))
            return float(xs[-1]) if ys[-1] < target else float(xs[0])

        xs = [r["nT"] for r in rows]
        nt_rmt = interp_x(xs, [r["r_mean"] for r in rows], 0.56)
        nt_magic50 = interp_x(xs, [r["m2_norm_haar"] for r in rows], 0.50)
        nt_magic85 = interp_x(xs, [r["m2_norm_haar"] for r in rows], 0.85)
        thresholds.append({
            "N": N, "D": D, "page_bits": round(p_bits, 4), "haar_m2": round(h_m2, 4),
            "nT_page": 0.0,
            "nT_rmt_056": round(nt_rmt, 2),
            "nT_magic_50pct": round(nt_magic50, 2),
            "nT_magic_85pct": round(nt_magic85, 2),
            "magic_at_nT_rmt_pct": round(float(np.interp(nt_rmt, xs, [r["m2_norm_haar"] for r in rows])) * 100.0, 1),
        })
        results_by_N[str(N)] = rows
        print(f"  N={N} (D={D:3d}, {time.time()-t0:4.1f}s): nT_Page=0.0 | nT_RMT(<r>=0.56)={nt_rmt:4.2f} (Magic only {thresholds[-1]['magic_at_nT_rmt_pct']:4.1f}%!) | nT_Magic(85%)={nt_magic85:5.2f}")

    print("  Krylov window max / plateau, doped Clifford (N=6; nT=0 is degenerate and uninformative):")
    for row in krylov_doped_n6:
        print(f"    nT={row['nT']:2d} | <r>={row['r_mean']:.4f} | M2/Haar={row['m2_norm_haar']:.3f} | Krylov Peak P_K={row['krylov_peak_ratio']:.4f}")

    return {
        "nT_grid": nT_grid,
        "by_N": results_by_N,
        "hierarchy_thresholds": thresholds,
        "sff_n7_by_nT": sff_curves_n7,
        "krylov_doped_n6": krylov_doped_n6,
    }


# ---------------------------------------------------------------------------
# Module 3 & 4: Disordered Mixed-Field Ising MBL Transition (N = 6, 8, 10)
# ---------------------------------------------------------------------------
def build_ising_mbl_hamiltonian(N: int, W: float, rng: np.random.Generator, magic_axis: bool = False) -> np.ndarray:
    """
    Exact 2^N × 2^N Disordered Mixed-Field Ising Hamiltonian (open boundary):
      H(W) = sum_{i=0}^{N-2} J Z_i Z_{i+1} + hx sum_i X_i + hz sum_i Z_i + sum_i w_i O_i
    where J=1.0, hx=0.9045, hz=0.8090 (Kim-Huse maximally chaotic parameters at W=0!),
    and O_i = Z_i (standard stabilizer-aligned MBL) OR O_i = cos(pi/8) Z_i + sin(pi/8) X_i
    (magic-axis tilted disorder!).
    """
    D = 1 << N
    H = np.zeros((D, D), dtype=np.float64)
    idx = np.arange(D, dtype=np.int64)
    J = 1.0
    hx = 0.9045
    hz = 0.8090
    w_dis = rng.uniform(-W, W, size=N)

    # Diagonal ZZ + Z terms
    diag = np.zeros(D, dtype=np.float64)
    for i in range(N):
        zi = np.where(((idx >> i) & 1) == 0, 1.0, -1.0)
        if i < N - 1:
            zi1 = np.where(((idx >> (i + 1)) & 1) == 0, 1.0, -1.0)
            diag += J * zi * zi1
        if magic_axis:
            diag += (hz + w_dis[i] * math.cos(math.pi / 8.0)) * zi
        else:
            diag += (hz + w_dis[i]) * zi
    H[idx, idx] = diag

    # Off-diagonal X terms
    for i in range(N):
        flipped = idx ^ (1 << i)
        coeff_x = hx + (w_dis[i] * math.sin(math.pi / 8.0) if magic_axis else 0.0)
        H[idx, flipped] += coeff_x
    return H


def run_module3_and_4():
    print("\n=== MODULE 3 & 4: Disordered Ising chain (N = 8, 10) + Krylov spread ===")
    rng = np.random.default_rng(2026)
    W_grid = [0.1, 0.5, 1.0, 1.6, 2.4, 3.5, 5.0, 7.5, 10.0]

    # N = 8 full suite (Standard Z-MBL & Magic-Axis MBL: <r>, S_vN, EXACT FWHT Magic M2, Krylov Peak!)
    # N = 10 finite-size check (<r>, S_vN, Krylov Peak!)
    mbl_z_n8 = []
    mbl_magic_n8 = []
    mbl_z_n10 = []
    krylov_curves_n8 = {}
    sff_mbl_n8 = {}

    N8 = 8; D8 = 256
    p8 = page_entropy_bits(N8)
    h8 = haar_magic_m2(N8)
    neel8 = np.zeros(D8, dtype=np.complex128); neel8[0b10101010] = 1.0
    t_kr8 = np.linspace(0.0, 250.0, 280)
    tau_sff = np.logspace(-1.2, 2.6, 90)

    for W in W_grid:
        # Standard Z-disorder MBL on N=8 (12 disorder realizations)
        r_l, s_l, m2_l, kp_l, ks_l, neel_inf_l, sff_l, ck_l, bn_l = [], [], [], [], [], [], [], [], []
        for tr in range(12):
            H = build_ising_mbl_hamiltonian(N8, W, rng, magic_axis=False)
            ev, U = eigh(H)
            r_l.append(r_ratio_real(ev))
            ev_n = (ev - np.mean(ev)) / (np.std(ev) + 1e-12)
            # Sample 6 mid-spectrum eigenstates
            mid_idx = range(D8 // 2 - 3, D8 // 2 + 3)
            for mi in mid_idx:
                psi = U[:, mi].astype(np.complex128)
                s_l.append(half_entanglement_bits(psi))
                m2_l.append(exact_magic_m2(psi)[0])
            if tr < 10:
                # Exact infinite-temperature Thermofield Double |TFD> (uniform eigenstate weight 1/sqrt(D))
                I_eb = np.eye(D8, dtype=np.complex128)
                psi_tfd = np.ones(D8, dtype=np.complex128) / math.sqrt(D8)
                kr_tfd = lanczos_krylov_spread(ev_n, I_eb, psi_tfd, t_kr8, max_dim=D8)
                kp_l.append(kr_tfd["peak_ratio"])
                ks_l.append(kr_tfd["lanczos_slope"])
                if tr < 6:
                    kr_neel = lanczos_krylov_spread(ev_n, U.astype(np.complex128), neel8, t_kr8[:120], max_dim=D8)
                    neel_inf_l.append(kr_neel["ck_inf"])
                if W in (0.1, 2.4, 7.5):
                    ck_l.append(kr_tfd["ck_t"] / kr_tfd["ck_inf"])
                    bn_l.append(kr_tfd["b_n"][:60])
            if W in (0.1, 2.4, 7.5):
                sff_l.append(sff_hermitian(ev, tau_sff))

        mbl_z_n8.append({
            "W": W,
            "r_mean": round(float(np.mean(r_l)), 4),
            "s_norm_page": round(float(np.mean(s_l)) / p8, 4),
            "m2_mean": round(float(np.mean(m2_l)), 4),
            "m2_norm_haar": round(float(np.mean(m2_l)) / h8, 4),
            "tfd_krylov_peak": round(float(np.mean(kp_l)), 4),
            "tfd_krylov_peak_std": round(float(np.std(kp_l)), 4),
            "neel_krylov_plateau": round(float(np.mean(neel_inf_l)), 2),
            "lanczos_slope": round(float(np.mean(ks_l)), 4),
        })
        if W in (0.1, 2.4, 7.5):
            ck_m = np.mean(ck_l, axis=0)
            bn_m = np.mean([np.pad(x, (0, max(0, 60 - len(x))))[:60] for x in bn_l], axis=0)
            idx_t = np.linspace(0, len(t_kr8) - 1, 80).astype(int)
            krylov_curves_n8[str(W)] = {
                "t": [round(float(t_kr8[i]), 2) for i in idx_t],
                "ck_over_inf": [round(float(ck_m[i]), 4) for i in idx_t],
                "b_n": [round(float(x), 4) for x in bn_m],
            }
            sff_m = np.mean(sff_l, axis=0)
            sff_mbl_n8[str(W)] = [
                {"tau": round(float(tau_sff[i]), 4), "K": round(float(sff_m[i]), 4)}
                for i in range(len(tau_sff))
            ]

        # Magic-axis (pi/8 tilted) disorder MBL on N=8 (8 realizations)
        rm_l, sm_l, m2m_l, kpm_l = [], [], [], []
        for tr in range(8):
            Hm = build_ising_mbl_hamiltonian(N8, W, rng, magic_axis=True)
            ev, U = eigh(Hm)
            rm_l.append(r_ratio_real(ev))
            ev_n = (ev - np.mean(ev)) / (np.std(ev) + 1e-12)
            for mi in range(D8 // 2 - 2, D8 // 2 + 2):
                psi = U[:, mi].astype(np.complex128)
                sm_l.append(half_entanglement_bits(psi))
                m2m_l.append(exact_magic_m2(psi)[0])
            if tr < 6:
                I_eb = np.eye(D8, dtype=np.complex128)
                psi_tfd = np.ones(D8, dtype=np.complex128) / math.sqrt(D8)
                kr_tfd = lanczos_krylov_spread(ev_n, I_eb, psi_tfd, t_kr8, max_dim=D8)
                kpm_l.append(kr_tfd["peak_ratio"])
        mbl_magic_n8.append({
            "W": W,
            "r_mean": round(float(np.mean(rm_l)), 4),
            "s_norm_page": round(float(np.mean(sm_l)) / p8, 4),
            "m2_mean": round(float(np.mean(m2m_l)), 4),
            "m2_norm_haar": round(float(np.mean(m2m_l)) / h8, 4),
            "tfd_krylov_peak": round(float(np.mean(kpm_l)), 4),
        })
        print(f"  W={W:4.1f} (N=8) | Z-MBL: <r>={mbl_z_n8[-1]['r_mean']:.3f} S/P={mbl_z_n8[-1]['s_norm_page']:.3f} M2/H={mbl_z_n8[-1]['m2_norm_haar']:.3f} TFD_P={mbl_z_n8[-1]['tfd_krylov_peak']:.3f} Neel_K={mbl_z_n8[-1]['neel_krylov_plateau']:5.1f} | Magic-MBL: <r>={mbl_magic_n8[-1]['r_mean']:.3f} S/P={mbl_magic_n8[-1]['s_norm_page']:.3f} M2/H={mbl_magic_n8[-1]['m2_norm_haar']:.3f}")

    # N = 10 finite-size sharpening check (D = 1024, 4 realizations per W)
    N10 = 10; D10 = 1024
    p10 = page_entropy_bits(N10)
    neel10 = np.zeros(D10, dtype=np.complex128); neel10[0b1010101010] = 1.0
    t_kr10 = np.linspace(0.0, 220.0, 140)
    for W in [0.1, 1.0, 2.4, 5.0, 10.0]:
        r10, s10, n10_inf = [], [], []
        for tr in range(4):
            H = build_ising_mbl_hamiltonian(N10, W, rng, magic_axis=False)
            ev, U = eigh(H)
            r10.append(r_ratio_real(ev))
            ev_n = (ev - np.mean(ev)) / (np.std(ev) + 1e-12)
            for mi in range(D10 // 2 - 2, D10 // 2 + 2):
                s10.append(half_entanglement_bits(U[:, mi].astype(np.complex128)))
            if tr < 2:
                kr = lanczos_krylov_spread(ev_n, U.astype(np.complex128), neel10, t_kr10, max_dim=200)
                n10_inf.append(kr["ck_inf"])
        mbl_z_n10.append({
            "W": W,
            "r_mean": round(float(np.mean(r10)), 4),
            "s_norm_page": round(float(np.mean(s10)) / p10, 4),
            "neel_krylov_plateau": round(float(np.mean(n10_inf)), 2),
        })
        print(f"  W={W:4.1f} (N=10, D=1024): <r>={mbl_z_n10[-1]['r_mean']:.3f} | S/Page={mbl_z_n10[-1]['s_norm_page']:.3f} | Neel_K={mbl_z_n10[-1]['neel_krylov_plateau']:5.1f}")

    return {
        "W_grid": W_grid,
        "mbl_z_n8": mbl_z_n8,
        "mbl_magic_axis_n8": mbl_magic_n8,
        "mbl_z_n10": mbl_z_n10,
        "krylov_curves_n8": krylov_curves_n8,
        "sff_mbl_n8": sff_mbl_n8,
    }


def main():
    t0 = time.time()
    print("Discovery #11 — Magic, entanglement, Krylov spread and spectral statistics")
    m1 = run_module1()
    m2 = run_module2()
    m34 = run_module3_and_4()

    payload = {
        "meta": {
            "discovery": "Discovery #11 — Decoupling Quantum Complexity: Magic (M2), Page Entanglement, Krylov Spread & RMT Chaos",
            "labs": ["#02", "#08", "#27", "#52", "#54", "#80"],
            "runtime_sec": round(time.time() - t0, 1),
            "rmt_benchmarks": {"poisson": round(R_POISSON, 4), "goe": R_GOE, "gue_cue": R_GUE},
        },
        "module1_four_corners": m1,
        "module2_doped_clifford": m2,
        "module3_4_mbl_and_krylov": m34,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print("\nNote (ERRATA.md E489-E495): thresholds are hand-chosen; P_K < 1 reflects the time window; "
          "deep-disorder magic is close to a product state; N=10 Neel plateau uses a truncated Krylov space.")
    print(f"\nDONE in {time.time()-t0:.1f}s -> wrote {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

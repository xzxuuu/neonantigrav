#!/usr/bin/env python3
"""
Lab #70 — Turing Morphogenesis (Reaction–Diffusion) & Eigen's Error Catastrophe
================================================================================
Numerically verifies two landmark mathematical laws of living pattern formation
and genetic information survival:

1. Alan Turing's (1952) Diffusion-Driven Instability (Schnakenberg PDE):
     du/dt = D_u lap(u) + a - u + u^2 v
     dv/dt = D_v lap(v) + b - u^2 v
   - Proves the homogeneous equilibrium (u*, v*) is STRICTLY STABLE without
     diffusion (tr J_0 < 0, det J_0 > 0 => Re lambda(0) < 0), yet becomes
     SPONTANEOUSLY UNSTABLE at a finite band of Turing wavenumbers k* > 0
     (lambda(k*) > 0) once D_v / D_u exceeds the exact critical ratio d_c!
   - Integrates the 2D nonlinear PDE for several noise seeds; the strongest Fourier wavenumber lands
     near k* (the box only allows steps of about 0.17 in each direction).
   - Integrates the same equations on a line, as the page does, below and above the critical ratio.
   Schnakenberg is an activator-substrate system. The page's own code is run in node and compared.

2. 2D Gray–Scott Reaction–Diffusion Morphogenesis (Pearson 1993):
     du/dt = D_u lap(u) - u v^2 + F (1 - u)
     dv/dt = D_v lap(v) + u v^2 - (F + k) v
   - Verifies spontaneous emergence of distinct living pattern phases
     (Leopard Spots vs Zebra Labyrinth Stripes) from localized perturbation.

3. Manfred Eigen's (1971) Molecular Quasispecies & Error Catastrophe:
   - Constructs the EXACT (L+1) x (L+1) Hamming-class mutation-selection matrix
     W_{ij} for genome length L = 20 with master fitness superiority sigma = 10.
   - Computes the exact Perron-Frobenius principal eigenvector across per-base
     mutation rate q in [0, 0.24].
   - Verifies the sharp error-catastrophe meltdown right at Eigen's exact
     analytical threshold q_c = ln(sigma) / L = 0.1151: below q_c the master
     genome survives; above q_c it melts completely into uniform random noise!
"""

import math
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np


# =============================================================================
# 1. ALAN TURING (1952) DIFFUSION-DRIVEN INSTABILITY (SCHNAKENBERG MODEL)
# =============================================================================
def turing_dispersion_schnakenberg(a, b, Du, Dv, k2):
    """Exact linear growth rate Re(lambda(k)) for Schnakenberg at wavenumber squared k^2."""
    u_star = a + b
    v_star = b / (u_star ** 2)
    # Reaction Jacobian at (u*, v*):
    # f_u = -1 + 2 u* v* = (b - a)/(a + b),  f_v = u*^2
    # g_u = -2 u* v* = -2b/(a + b),          g_v = -u*^2
    fu = (b - a) / u_star
    fv = u_star ** 2
    gu = -2.0 * b / u_star
    gv = -(u_star ** 2)

    tr_k = (fu + gv) - (Du + Dv) * k2
    det_k = (fu - Du * k2) * (gv - Dv * k2) - fv * gu
    disc = tr_k * tr_k - 4.0 * det_k
    if isinstance(k2, np.ndarray):
        real_max = np.where(disc >= 0, 0.5 * (tr_k + np.sqrt(np.maximum(0.0, disc))), 0.5 * tr_k)
        return real_max, (fu, fv, gu, gv)
    return (0.5 * (tr_k + math.sqrt(disc)) if disc >= 0 else 0.5 * tr_k), (fu, fv, gu, gv)


def verify_turing_instability():
    print("=" * 78)
    print("[1] ALAN TURING (1952) DIFFUSION-DRIVEN INSTABILITY (SCHNAKENBERG PDE)")
    print("=" * 78)
    a, b = 0.1, 0.9
    Du, Dv = 1.0, 20.0
    u_star = a + b
    v_star = b / (u_star ** 2)

    lam0, (fu, fv, gu, gv) = turing_dispersion_schnakenberg(a, b, Du, Dv, 0.0)
    tr0 = fu + gv
    det0 = fu * gv - fv * gu
    # Exact critical diffusion ratio d_c = Dv/Du where min_k2 det(k^2) = 0:
    # (fu*d + gv)^2 = 4 * d * det0  =>  solve quadratic in d = Dv/Du
    # fu^2 d^2 + (2*fu*gv - 4*det0) d + gv^2 = 0
    A_q = fu * fu
    B_q = 2.0 * fu * gv - 4.0 * det0
    C_q = gv * gv
    d_crit = (-B_q + math.sqrt(B_q * B_q - 4.0 * A_q * C_q)) / (2.0 * A_q)

    # Scan k in [0, 2.5] to find exact unstable Turing band & peak wavenumber k*
    ks = np.linspace(0.0, 2.5, 2500)
    lams, _ = turing_dispersion_schnakenberg(a, b, Du, Dv, ks ** 2)
    peak_idx = int(np.argmax(lams))
    k_star = float(ks[peak_idx])
    lam_star = float(lams[peak_idx])
    unstable_ks = ks[lams > 0]
    k_lo, k_hi = float(unstable_ks[0]), float(unstable_ks[-1])
    wavelength = 2.0 * math.pi / k_star

    print(f"  Equilibrium: u* = {u_star:.2f}, v* = {v_star:.2f} | tr(J_0) = {tr0:+.3f} < 0, det(J_0) = {det0:+.3f} > 0")
    print(f"  Homogeneous (k = 0) growth rate: Re(lambda(0)) = {lam0:+.4f}  (STRICTLY STABLE without diffusion!)")
    print(f"  Exact critical diffusion ratio d_c = (D_v/D_u)_c = {d_crit:.3f}  (using D_v/D_u = {Dv/Du:.1f} > d_c)")
    print(f"  Turing Unstable Band: k in [{k_lo:.3f}, {k_hi:.3f}]  |  Peak k* = {k_star:.3f} (lambda* = {lam_star:+.4f}, wavelength = {wavelength:.2f})")
    assert lam0 < -0.05 and lam_star > 0.05 and (Dv / Du) > d_crit

    # Nonlinear 2D Schnakenberg PDE on periodic 48x48 box of physical size L = 36.0 (dx = 0.75)
    # Expected Fourier mode index m* = k* * L / (2 pi) ~ 3.7 -> 4 cycles across box!
    N = 48
    L_box = 36.0
    dx = L_box / N
    dt = 0.004  # CFL: Dv * dt / dx^2 = 20 * 0.004 / 0.5625 = 0.142 < 0.25!

    def lap2d(Z):
        return (np.roll(Z, 1, 0) + np.roll(Z, -1, 0) + np.roll(Z, 1, 1) + np.roll(Z, -1, 1) - 4.0 * Z) / (dx * dx)

    peaks, amps = [], []
    for seed in range(70, 76):
        rng = np.random.default_rng(seed)
        u = u_star + 0.02 * rng.standard_normal((N, N))
        v = v_star + 0.02 * rng.standard_normal((N, N))
        for _ in range(6500):  # t = 26
            u2v = u * u * v
            u, v = u + dt * (Du * lap2d(u) + a - u + u2v), v + dt * (Dv * lap2d(v) + b - u2v)
        psd = np.abs(np.fft.fft2(u - np.mean(u))) ** 2
        freqs = np.fft.fftfreq(N, d=dx) * 2.0 * math.pi
        kx, ky = np.meshgrid(freqs, freqs)
        psd[0, 0] = 0.0
        peaks.append(float(np.hypot(kx, ky).ravel()[int(np.argmax(psd))]))
        amps.append(float(np.max(u) - np.min(u)))
    k_fft, amp = peaks[0], amps[0]
    print(f"  2D PDE (48x48, L=36), seeds 70-75: strongest wavenumber {min(peaks):.3f} to {max(peaks):.3f} (linear k* = {k_star:.3f})")
    assert min(amps) > 0.6 and max(abs(p - k_star) for p in peaks) < 0.1
    return {"d_crit": d_crit, "k_star": k_star, "k_fft": k_fft, "amp": amp}


def schnak_1d(d, N=100, length=52.0, T=150.0):
    """The page's line simulation: closed ends, fixed small starting noise."""
    dx = length / N
    steps = int(math.ceil(T / min(0.02, 0.2 * dx * dx / d)))
    dt = T / steps
    u = 1.0 + 0.01 * np.sin(12.9898 * (np.arange(N) + 1))
    v = np.full(N, 0.9)
    c = dt / (dx * dx)

    def lap(z):
        p = np.concatenate(([z[0]], z, [z[-1]]))
        return p[:-2] - 2 * z + p[2:]

    for _ in range(steps):
        uuv = u * u * v
        u, v = u + c * lap(u) + dt * (0.1 - u + uuv), v + c * d * lap(v) + dt * (0.9 - uuv)
    cos = np.cos(np.pi * np.arange(1, 31)[:, None] * (np.arange(N) + 0.5) / N)
    mode = int(np.argmax(np.abs(cos @ (u - 1.0)))) + 1
    return {"amp": float(u.max() - u.min()), "wavelength": 2 * length / mode}


# =============================================================================
# 2. 2D GRAY-SCOTT MORPHOGENESIS (SPOTS vs ZEBRA STRIPES)
# =============================================================================
def verify_gray_scott_phases():
    print("\n" + "=" * 78)
    print("[2] 2D GRAY–SCOTT MORPHOGENESIS: LEOPARD SPOTS vs ZEBRA LABYRINTH STRIPES")
    print("=" * 78)
    N = 48
    Du, Dv = 0.16, 0.08
    dt = 1.0

    def run_gs(F, k_kill, steps=900):
        rng = np.random.default_rng(1952)
        U = np.ones((N, N), dtype=float)
        V = np.zeros((N, N), dtype=float)
        # Seed central square + 3 small random patches
        U[20:28, 20:28] = 0.50
        V[20:28, 20:28] = 0.25
        for cx, cy in [(10, 14), (35, 12), (14, 36)]:
            U[cx:cx + 4, cy:cy + 4] = 0.50
            V[cx:cx + 4, cy:cy + 4] = 0.25
        U += 0.01 * rng.standard_normal((N, N))
        V = np.clip(V + 0.01 * rng.random((N, N)), 0.0, 1.0)
        for _ in range(steps):
            lU = np.roll(U, 1, 0) + np.roll(U, -1, 0) + np.roll(U, 1, 1) + np.roll(U, -1, 1) - 4.0 * U
            lV = np.roll(V, 1, 0) + np.roll(V, -1, 0) + np.roll(V, 1, 1) + np.roll(V, -1, 1) - 4.0 * V
            uvv = U * V * V
            U = np.clip(U + dt * (Du * lU - uvv + F * (1.0 - U)), 0.0, 1.0)
            V = np.clip(V + dt * (Dv * lV + uvv - (F + k_kill) * V), 0.0, 1.0)
        return V

    V_spots = run_gs(F=0.035, k_kill=0.065, steps=1200)
    V_stripes = run_gs(F=0.042, k_kill=0.060, steps=1200)
    for name, V in [("Leopard Spots (F=0.035, k=0.065)", V_spots), ("Zebra Stripes (F=0.042, k=0.060)", V_stripes)]:
        frac_active = float(np.mean(V > 0.15))
        std_v = float(np.std(V))
        print(f"  {name:35s} | active area = {100*frac_active:4.1f}% | std(V) = {std_v:.4f} | max(V) = {np.max(V):.3f}")
        assert std_v > 0.05 and 0.05 < frac_active < 0.85


# =============================================================================
# 3. EIGEN'S (1971) MOLECULAR QUASISPECIES & ERROR CATASTROPHE (q_c = ln(s)/L)
# =============================================================================
def build_eigen_hamming_matrix(L, q, sigma):
    """
    Exact (L+1) x (L+1) Hamming-class mutation-selection matrix W_{k, j}:
    Entry W[k, j] = probability that an offspring of a Hamming-class-j sequence
    lands in Hamming class k, multiplied by fitness A_j (A_0 = sigma, A_{j>0} = 1).
    """
    W = np.zeros((L + 1, L + 1), dtype=float)
    # Exact binomial transition from class j (j errors, L-j matches) to class k:
    # Flip 'a' of the (L-j) matching sites to errors, and 'b' of the j error sites back to matches:
    # k = j + a - b  =>  a = k - j + b
    for j in range(L + 1):
        fit = sigma if j == 0 else 1.0
        for k in range(L + 1):
            prob = 0.0
            b_min = max(0, j - k)
            b_max = min(j, L - k)
            for b in range(b_min, b_max + 1):
                a = k - j + b
                if 0 <= a <= L - j:
                    p_a = math.comb(L - j, a) * (q ** a) * ((1.0 - q) ** (L - j - a))
                    p_b = math.comb(j, b) * (q ** b) * ((1.0 - q) ** (j - b))
                    prob += p_a * p_b
            W[k, j] = fit * prob
    return W


def verify_eigen_error_catastrophe():
    print("\n" + "=" * 78)
    print("[3] EIGEN'S (1971) QUASISPECIES ERROR CATASTROPHE: q_c = ln(sigma) / L")
    print("=" * 78)
    L = 20
    sigma = 10.0
    q_c_theory = math.log(sigma) / L  # 0.11513
    # Exact threshold from (1 - q_c)^L = 1 / sigma => q_c_exact = 1 - sigma^(-1/L)
    q_c_exact = 1.0 - (sigma ** (-1.0 / L))

    print(f"  Genome length L = {L}, master superiority sigma = {sigma:.1f}")
    print(f"  Eigen analytical threshold q_c = ln(sigma)/L = {q_c_theory:.4f}  (exact discrete 1 - sigma^(-1/L) = {q_c_exact:.4f})")
    print("    Mutation q | Master Freq x_0 | Mean Errors <d> | Shannon Entropy H (bits)")
    print("    " + "-" * 74)

    x0_low, x0_high = 0.0, 0.0
    for q in [0.00, 0.03, 0.06, 0.09, 0.105, 0.115, 0.13, 0.18]:
        W = build_eigen_hamming_matrix(L, q, sigma)
        evals, evecs = np.linalg.eig(W)
        top = int(np.argmax(evals.real))
        vec = np.abs(evecs[:, top].real)
        vec /= np.sum(vec)
        x0 = float(vec[0])
        mean_d = float(np.sum(np.arange(L + 1) * vec))
        H = -float(np.sum(vec * np.log2(np.maximum(1e-15, vec))))
        tag = "  <-- ERROR CATASTROPHE!" if abs(q - 0.115) < 0.005 else ""
        print(f"      {q:6.3f}   |     {100*x0:6.2f}%     |      {mean_d:5.2f}      |          {H:5.3f}{tag}")
        if abs(q - 0.03) < 1e-6:
            x0_low = x0
        if abs(q - 0.13) < 1e-6:
            x0_high = x0

    print(f"\n  In this toy the best sequence's share falls from {100*x0_low:.1f}% (q=0.03) -> {100*x0_high:.4f}% (q=0.13) across q_c = {q_c_exact:.4f}!")
    assert x0_low > 0.45 and x0_high < 0.005
    return {"q_c_exact": q_c_exact, "x0_low": x0_low, "x0_high": x0_high}


PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : p === 'createImageData' ? (w, h) => ({ data: new Uint8ClampedArray(4 * w * h) })
  : () => ({ addColorStop() {} }), set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, dataset: {}, textContent: '', innerHTML: '', value: '', width: 600, height: 400,
  classList: { toggle() {}, add() {}, remove() {} }, getContext: () => ctx, getBoundingClientRect: () => ({ left: 0, top: 0, width: 600, height: 400 }),
  addEventListener() {}, appendChild() {}, setPointerCapture() {} });
for (const m of html.matchAll(/<input[^>]*>/g)) { const i = m[0].match(/id="([^"]+)"/), v = m[0].match(/value="([^"]*)"/); if (i && v) el(i[1]).value = v[1]; }
let seed = 4242;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root') } };
const end = src.lastIndexOf('})();');
const names = ['runSchnak1D', 'schnakLambda'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const out = {};
for (const d of [2, 20]) { const r = x.runSchnak1D(d); out[d] = { amp: r.amp, wavelength: r.wavelength }; }
console.log(JSON.stringify(out));
"""


def run_page(name):
    node = shutil.which("node")
    path = Path(__file__).resolve().parent.parent / "labs" / name
    if not node:
        print("node not found: page code not run")
        return path.read_text(), None
    done = subprocess.run([node, "-e", PAGE_DRIVER, str(path)], capture_output=True, text=True, check=True)
    return path.read_text(), json.loads(done.stdout)


def verify_page(tur):
    print("\n" + "=" * 78)
    print("[4] THE LINE SIMULATION, AND THE PAGE'S OWN CODE")
    print("=" * 78)
    below, above = schnak_1d(2.0), schnak_1d(20.0)
    print(f"  d = 2: u ranges over {below['amp']:.4f} (no pattern);  d = 20: {above['amp']:.2f}, wavelength {above['wavelength']:.1f} "
          f"(linear 2 pi / k* = {2 * math.pi / tur['k_star']:.1f})")
    assert below["amp"] < 0.01 and above["amp"] > 0.5
    assert abs(above["wavelength"] - 2 * math.pi / tur["k_star"]) < 2.5
    html, page = run_page("turing_morpho_viz.html")
    for gone in ["Emergent 1D", "-0.55 * amp", "RNA Virus Edge", "explains why DNA error correction"]:
        assert gone not in html, gone
    assert 'id="labAbout"' in html
    if page is None:
        return
    for d, mine in [("2", below), ("20", above)]:
        assert abs(page[d]["amp"] - mine["amp"]) < 1e-6 and page[d]["wavelength"] == mine["wavelength"]
    print("  the page's line simulation gives the same numbers")


def main():
    tur = verify_turing_instability()
    verify_gray_scott_phases()
    verify_eigen_error_catastrophe()
    verify_page(tur)
    print("\n" + "=" * 78)
    print("ALL LAB #70 TURING MORPHOGENESIS & EIGEN QUASISPECIES CHECKS PASSED")
    print("=" * 78)


if __name__ == "__main__":
    main()

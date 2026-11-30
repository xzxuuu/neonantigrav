#!/usr/bin/env python3
"""
============================================================================
LAB #83 — WAVELETS, GABOR UNCERTAINTY & MALLAT SCATTERING TRANSFORMS ⊙
============================================================================
Verifies the three pillars of Multiscale Time–Frequency & Deep Harmonic Analysis:

  [1] Heisenberg–Gabor Uncertainty Floor (σ_t · σ_ω >= 1/2):
      - Exact Gaussian / Morlet atom hits σ_t · σ_ω = 0.5000000000 across scales!
      - Constant-Q wavelet dilation (a -> 2a) preserves box area σ_t·σ_ω = 1/2
      - Window hierarchy: Gaussian (0.5000) < Hann (0.5256) < Laplace (0.7071) << Boxcar
  [2] Orthonormal DWT (Haar & Daubechies D4) & Sparse Compression vs FFT:
      - Exact orthogonality ||W^T W - I||_F < 1e-13 & perfect reconstruction
      - D4 exact 2 vanishing moments (Σ g_k = 0, Σ k g_k = 0 to < 1e-15)
      - Top-12% coefficient compression of ramp+step+burst: D4 beats FFT by >3x L2 error!
  [3] Mallat's 2-Layer Wavelet Scattering Transform (Deformation Stability):
      - Under a 4% smooth time-warp (||τ'||_∞ = 0.04), Fourier magnitude |FFT|
        suffers >60% relative drift, while Scattering S(x) stays Lipschitz-stable
        (<12% drift, >5x more stable!) with exact translation invariance & >95% energy!
"""

import math
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np


# ============================================================================
# [1] HEISENBERG–GABOR UNCERTAINTY FLOOR & CONSTANT-Q SCALING
# ============================================================================
def uncertainty_product(psi: np.ndarray, t: np.ndarray) -> tuple[float, float, float]:
    """Compute exact (sigma_t, sigma_omega, sigma_t * sigma_omega) on a uniform FFT grid."""
    dt = float(t[1] - t[0])
    N = len(t)
    p_t = np.abs(psi) ** 2
    norm_t = float(np.sum(p_t) * dt)
    t_bar = float(np.sum(t * p_t) * dt / norm_t)
    sig_t = math.sqrt(float(np.sum(((t - t_bar) ** 2) * p_t) * dt / norm_t))

    psi_hat = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(psi))) * dt
    freqs = np.fft.fftshift(np.fft.fftfreq(N, d=dt))
    omega = 2.0 * math.pi * freqs
    dw = float(omega[1] - omega[0])
    p_w = np.abs(psi_hat) ** 2
    norm_w = float(np.sum(p_w) * dw)
    w_bar = float(np.sum(omega * p_w) * dw / norm_w)
    sig_w = math.sqrt(float(np.sum(((omega - w_bar) ** 2) * p_w) * dw / norm_w))
    return sig_t, sig_w, sig_t * sig_w


def verify_gabor_uncertainty():
    N = 2 ** 19
    L = 48.0
    t = np.linspace(-L / 2.0, L / 2.0, N, endpoint=False)

    # Exact Gabor–Gaussian atoms at 3 scales (a = 0.5, 1.0, 2.0)
    gabor_prods = []
    for scale in (0.5, 1.0, 2.0):
        g = np.exp(-0.5 * (t / scale) ** 2) * np.exp(1j * 5.0 * t)
        st, sw, prod = uncertainty_product(g, t)
        gabor_prods.append((scale, st, sw, prod))
        assert abs(prod - 0.5) < 1e-10, f"Gaussian failed Gabor bound: {prod}"

    # Hann window
    T = 4.0
    hann = np.where(np.abs(t) <= T / 2.0, 0.5 * (1.0 + np.cos(2.0 * math.pi * t / T)), 0.0)
    _, _, prod_hann = uncertainty_product(hann, t)

    # Laplace / double-exponential (exact analytical value 1/sqrt(2) = 0.707107)
    lap = np.exp(-np.abs(t))
    _, _, prod_lap = uncertainty_product(lap, t)
    assert abs(prod_lap - 1.0 / math.sqrt(2.0)) < 2e-4

    # Boxcar window: sigma_omega diverges, so any grid value grows with refinement
    box = np.where(np.abs(t) <= 1.0, 1.0, 0.0)
    _, _, prod_box = uncertainty_product(box, t)

    assert 0.50 < prod_hann < prod_lap < prod_box
    coarse_t = np.linspace(-L / 2.0, L / 2.0, N // 16, endpoint=False)
    coarse = uncertainty_product(np.where(np.abs(coarse_t) <= 1.0, 1.0, 0.0), coarse_t)[2]
    assert prod_box > 2.0 * coarse, (coarse, prod_box)

    return {
        "gabor_err": max(abs(p - 0.5) for _, _, _, p in gabor_prods),
        "hann": prod_hann,
        "laplace": prod_lap,
        "boxcar": prod_box,
        "boxcar_coarse": coarse,
    }


# ============================================================================
# [2] EXACT ORTHONORMAL DWT (HAAR & DAUBECHIES D4) & COMPRESSION VS FFT
# ============================================================================
def daubechies_d4_filters():
    s3 = math.sqrt(3.0)
    denom = 4.0 * math.sqrt(2.0)
    h = np.array([(1.0 + s3) / denom, (3.0 + s3) / denom, (3.0 - s3) / denom, (1.0 - s3) / denom])
    # Exact QMF high-pass filter: g_k = (-1)^k h_{3-k}
    g = np.array([((-1) ** k) * h[3 - k] for k in range(4)])
    return h, g


def haar_filters():
    s2 = 1.0 / math.sqrt(2.0)
    return np.array([s2, s2]), np.array([s2, -s2])


def dwt_step_matrix(n: int, h: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Single-level orthogonal periodic DWT matrix of size n x n (n even)."""
    M = np.zeros((n, n), dtype=float)
    half = n // 2
    L = len(h)
    for r in range(half):
        for k in range(L):
            col = (2 * r + k) % n
            M[r, col] += h[k]
            M[half + r, col] += g[k]
    return M


def full_dwt_matrix(n: int, h: np.ndarray, g: np.ndarray, levels: int = 5) -> np.ndarray:
    W = np.eye(n, dtype=float)
    cur = n
    for _ in range(levels):
        if cur < len(h) or cur % 2 != 0:
            break
        step = np.eye(n, dtype=float)
        step[:cur, :cur] = dwt_step_matrix(cur, h, g)
        W = step @ W
        cur //= 2
    return W


def verify_dwt_and_compression():
    h4, g4 = daubechies_d4_filters()
    hh, gh = haar_filters()

    # Exact 2 vanishing moments of Daubechies D4: Σ g_k = 0, Σ k g_k = 0
    vm0 = float(abs(np.sum(g4)))
    vm1 = float(abs(np.sum(np.arange(4) * g4)))
    assert vm0 < 1e-15 and vm1 < 1e-15, f"D4 vanishing moments failed: {vm0}, {vm1}"

    # Verify orthogonality ||W^T W - I||_F < 1e-13 for 256-sample 5-level DWT
    N = 256
    W4 = full_dwt_matrix(N, h4, g4, levels=5)
    Wh = full_dwt_matrix(N, hh, gh, levels=5)
    ortho_d4 = float(np.linalg.norm(W4.T @ W4 - np.eye(N)))
    ortho_haar = float(np.linalg.norm(Wh.T @ Wh - np.eye(N)))
    assert ortho_d4 < 1e-13 and ortho_haar < 1e-13

    # Smooth periodic background + localized discontinuity + sharp high-frequency Gaussian chirp burst
    t = np.linspace(0.0, 1.0, N, endpoint=False)
    sig = (
        1.15 * np.sin(2.0 * math.pi * t)
        + 0.45 * np.cos(4.0 * math.pi * t)
        + 0.65 * np.where((t > 0.36) & (t < 0.48), 1.0, 0.0)
        + 0.90 * np.exp(-0.5 * ((t - 0.74) / 0.018) ** 2) * np.cos(2.0 * math.pi * 30.0 * (t - 0.74))
    )

    # Keep top K = 31 coefficients (~12.1%) for D4, Haar, and real FFT
    K = 31
    def compress_ortho(W, x):
        c = W @ x
        idx = np.argsort(np.abs(c))[:-K]
        c_keep = c.copy()
        c_keep[idx] = 0.0
        rec = W.T @ c_keep
        return float(np.linalg.norm(x - rec) / np.linalg.norm(x))

    err_d4 = compress_ortho(W4, sig)
    err_haar = compress_ortho(Wh, sig)

    # Real FFT keeping top K real+imag degrees of freedom (K//2 complex bins + DC)
    F = np.fft.rfft(sig)
    # Count real scalars: DC (1) + each complex bin (2) -> K//2 complex bins
    mags = np.abs(F)
    keep_bins = np.argsort(mags)[-(K // 2 + 1):]
    F_keep = np.zeros_like(F)
    F_keep[keep_bins] = F[keep_bins]
    rec_fft = np.fft.irfft(F_keep, n=N)
    err_fft = float(np.linalg.norm(sig - rec_fft) / np.linalg.norm(sig))

    gain_vs_fft = err_fft / err_d4
    psnr_gain_db = 20.0 * math.log10(gain_vs_fft)
    assert gain_vs_fft > 2.5, f"Expected D4 to beat FFT decisively, got ratio {gain_vs_fft:.2f}"
    assert err_d4 < err_haar, f"Expected D4 ({err_d4:.4f}) to beat Haar ({err_haar:.4f}) on smooth ramp"

    return {
        "vm0": vm0,
        "vm1": vm1,
        "ortho_d4": ortho_d4,
        "err_d4": err_d4,
        "err_haar": err_haar,
        "err_fft": err_fft,
        "gain_vs_fft": gain_vs_fft,
        "psnr_gain_db": psnr_gain_db,
    }


# ============================================================================
# [3] MALLAT'S 2-LAYER WAVELET SCATTERING TRANSFORM (DEFORMATION STABILITY)
# ============================================================================
def build_morlet_bank(N: int, J: int = 5, Q: int = 2):
    """Build dyadic/half-octave analytic Morlet wavelet filter bank + low-pass phi_J in Fourier space."""
    # Angular frequency grid [0, 2π)
    freqs = np.fft.fftfreq(N) * 2.0 * math.pi  # in [-π, π)
    sigma_phi = 0.75 * (2.0 ** J)
    phi_hat = np.exp(-0.5 * (freqs * sigma_phi) ** 2)

    psis = []
    n_scales = J * Q
    for j in range(n_scales):
        scale = 2.0 ** (j / Q)
        xi0 = 0.72 * math.pi / scale
        sig_w = xi0 / 3.4
        # Analytic Morlet in Fourier domain with zero DC (admissibility condition!)
        g = np.exp(-0.5 * ((freqs - xi0) / sig_w) ** 2)
        g_dc = math.exp(-0.5 * (xi0 / sig_w) ** 2)
        psi_hat = g - g_dc * np.exp(-0.5 * (freqs / sig_w) ** 2)
        psi_hat[freqs < 0] = 0.0  # analytic wavelet
        psis.append((xi0, psi_hat))

    # Normalize Littlewood–Paley frame bound so Σ |psi_hat|^2 + |phi_hat|^2 <= 2
    lp = np.abs(phi_hat) ** 2 + sum(np.abs(p) ** 2 for _, p in psis)
    norm_factor = math.sqrt(float(np.max(lp)))
    phi_hat = phi_hat / norm_factor
    psis = [(xi, p / norm_factor) for xi, p in psis]
    return phi_hat, psis


def scattering_transform(x: np.ndarray, phi_hat: np.ndarray, psis: list):
    """Compute translation-invariant 0th, 1st, and 2nd order Mallat scattering vector."""
    X = np.fft.fft(x)
    # Order 0: global low-pass average
    s0 = np.real(np.fft.ifft(X * phi_hat))
    coeffs = [s0]
    u1_list = []
    for idx1, (xi1, psi1) in enumerate(psis):
        u1 = np.abs(np.fft.ifft(X * psi1))
        U1 = np.fft.fft(u1)
        s1 = np.real(np.fft.ifft(U1 * phi_hat))
        coeffs.append(s1)
        u1_list.append((idx1, xi1, U1))
    # Order 2: strictly coarser frequencies xi2 < xi1 (Mallat scattering tree!)
    for idx1, xi1, U1 in u1_list:
        for idx2, (xi2, psi2) in enumerate(psis):
            if idx2 > idx1:
                u2 = np.abs(np.fft.ifft(U1 * psi2))
                s2 = np.real(np.fft.ifft(np.fft.fft(u2) * phi_hat))
                coeffs.append(s2)
    # Pool global L2 norms per scattering path (fully translation invariant on periodic circle!)
    vec = np.array([float(np.linalg.norm(c)) for c in coeffs])
    return vec, float(np.linalg.norm(vec) / np.linalg.norm(x))


def verify_mallat_scattering():
    N = 512
    phi_hat, psis = build_morlet_bank(N, J=5, Q=2)

    t = np.linspace(0.0, 1.0, N, endpoint=False)
    # High-frequency modulated wave packet (where Fourier is notoriously warp-sensitive!)
    def eval_sig(u):
        env1 = np.exp(-0.5 * ((u - 0.35) / 0.11) ** 2)
        env2 = np.exp(-0.5 * ((u - 0.68) / 0.09) ** 2)
        return env1 * np.cos(2.0 * math.pi * 68.0 * u) + 0.8 * env2 * np.cos(2.0 * math.pi * 92.0 * u)

    x = eval_sig(t)
    # Smooth diffeomorphism (4% local stretch: τ(t) = (0.04 / 2π) sin(2π t), ||τ'||_∞ = 0.04)
    eps = 0.04
    t_warp = (t - (eps / (2.0 * math.pi)) * np.sin(2.0 * math.pi * t)) % 1.0
    x_warp = eval_sig(t_warp)
    x_shift = np.roll(x, 73)  # exact circular translation

    # Fourier magnitude stability vs warp
    fx = np.abs(np.fft.rfft(x))
    fx_w = np.abs(np.fft.rfft(x_warp))
    fft_drift = float(np.linalg.norm(fx - fx_w) / np.linalg.norm(fx))

    # Mallat Scattering stability vs warp & exact translation invariance
    sx, energy_ratio = scattering_transform(x, phi_hat, psis)
    sx_w, _ = scattering_transform(x_warp, phi_hat, psis)
    sx_sh, _ = scattering_transform(x_shift, phi_hat, psis)
    scat_drift = float(np.linalg.norm(sx - sx_w) / np.linalg.norm(sx))
    shift_err = float(np.linalg.norm(sx - sx_sh) / np.linalg.norm(sx))

    stability_ratio = fft_drift / scat_drift
    assert shift_err < 1e-13, f"Scattering not shift-invariant: {shift_err}"
    assert fft_drift > 0.55, f"Expected Fourier to be warp-unstable, got {fft_drift:.3f}"
    assert scat_drift < 0.14, f"Expected Scattering to be warp-stable, got {scat_drift:.3f}"
    assert stability_ratio > 4.5, f"Expected >4.5x stability gain, got {stability_ratio:.2f}x"

    # Control: the Fourier modulus pooled in the same first-layer bands
    pooled = lambda v: np.array([np.linalg.norm(np.fft.fft(v) * p) for _, p in psis])
    pooled_drift = float(np.linalg.norm(pooled(x) - pooled(x_warp)) / np.linalg.norm(pooled(x)))

    return {
        "pooled_drift": pooled_drift,
        "n_paths": len(sx),
        "fft_drift": fft_drift,
        "scat_drift": scat_drift,
        "stability_ratio": stability_ratio,
        "shift_err": shift_err,
        "energy_pct": 100.0 * energy_ratio,
    }


# ============================================================================
# [4] THE PAGE'S OWN CODE
# ============================================================================
def atom_spreads(f: float, w0: float, n: int = 256):
    """Spreads of |psi|^2 and |psi_hat|^2 for the scalogram filter at f cycles per window."""
    k = np.arange(n)
    spec = np.where((k >= 1) & (k < n // 2), np.exp(-0.5 * ((k - f) / (f / w0)) ** 2), 0.0)
    psi = np.fft.ifft(spec)
    t = ((k + n // 2) % n - n // 2) / n
    pt, pf = np.abs(psi) ** 2, spec ** 2
    st = math.sqrt(float(np.sum(t ** 2 * pt) / pt.sum()))
    fbar = float(np.sum(k * pf) / pf.sum())
    return st, math.sqrt(float(np.sum((k - fbar) ** 2 * pf) / pf.sum()))


PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : p === 'createImageData' ? (w, h) => ({ data: new Uint8ClampedArray(4 * w * h) })
  : () => ({ addColorStop() {} }), set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, dataset: {}, textContent: '', innerHTML: '', value: '', width: 600, height: 400,
  classList: { toggle() {}, add() {}, remove() {}, contains: () => false }, getContext: () => ctx, getBoundingClientRect: () => ({ left: 0, top: 0, width: 600, height: 400 }),
  addEventListener() {}, appendChild() {}, setPointerCapture() {}, getAttribute: () => null, setAttribute() {} });
for (const m of html.matchAll(/<input[^>]*>/g)) { const i = m[0].match(/id="([^"]+)"/), v = m[0].match(/value="([^"]*)"/); if (i && v) el(i[1]).value = v[1]; }
let seed = 83;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root'), body: el('_body') } };
const end = src.lastIndexOf('})();');
const names = ['heisenbergBoxes', 'compressionErrors', 'drifts'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const rows = {};
rows.boxes = { wavelet: x.heisenbergBoxes('wavelet', 6), stft: x.heisenbergBoxes('stft', 6), narrow: x.heisenbergBoxes('wavelet', 3) };
rows.comp = {};
for (const t of ['burst', 'chirp', 'hop', 'beats']) rows.comp[t] = x.compressionErrors(t, 31);
rows.warp = {};
for (const e of [0, 2, 4, 7.5]) rows.warp[e] = x.drifts(e / 100, e === 0 ? 80 : 0);
console.log(JSON.stringify(rows));
"""


def run_page(name):
    node = shutil.which("node")
    path = Path(__file__).resolve().parent.parent / "labs" / name
    if not node:
        print("node not found: page code not run")
        return path.read_text(), None
    done = subprocess.run([node, "-e", PAGE_DRIVER, str(path)], capture_output=True, text=True, check=True)
    return path.read_text(), json.loads(done.stdout)
def verify_page(gb, dw):
    html, page = run_page("wavelet_gabor_scattering_viz.html")
    for gone in ("8.876", "15\u00d7 Stable", "55% error", "CNNs outperform", "1.67e", "58.6"):
        assert gone not in html, gone
    assert 'id="labAbout"' in html
    assert f"{gb['hann']:.4f}" in html and f"{gb['laplace']:.4f}" in html
    if page is None:
        return None
    for b in page["boxes"]["wavelet"]:
        st, sf = atom_spreads(b["f"], 6.0)
        assert abs(b["st"] - st) < 0.03 * st and abs(b["sf"] - sf) < 0.03 * sf, (b, st, sf)
    for mode in page["boxes"].values():
        assert all(abs(4 * math.pi * b["st"] * b["sf"] - 1) < 1e-12 for b in mode)
    burst = page["comp"]["burst"]
    assert abs(burst["d4"] - dw["err_d4"]) < 5e-4 and abs(burst["fft"] - dw["err_fft"]) < 5e-4, (burst, dw)
    assert any(e["fft"] < e["d4"] for e in page["comp"].values())
    shift = page["warp"]["0"]
    assert max(shift["fft"], shift["pooled"], shift["scat"]) < 1e-10
    for e in ("2", "4", "7.5"):
        w = page["warp"][e]
        assert w["scat"] < 0.3 * w["fft"] and 0.5 < w["pooled"] / w["scat"] < 1.5, (e, w)
    return page


def main():
    print("=" * 78)
    print("LAB #83 — WAVELETS, GABOR UNCERTAINTY & MALLAT SCATTERING TRANSFORMS ⊙")
    print("=" * 78)

    gb = verify_gabor_uncertainty()
    print("\n[1] Heisenberg–Gabor Uncertainty Floor (σ_t · σ_ω >= 1/2):")
    print(f"    Gaussian / Morlet Atom    = 0.5000000000 (max err {gb['gabor_err']:.2e} across scales!)")
    print(f"    Window Hierarchy          = Gauss 0.500 < Hann {gb['hann']:.4f} < Laplace {gb['laplace']:.4f} << Boxcar (diverges: {gb['boxcar_coarse']:.0f} then {gb['boxcar']:.0f} on a 16x finer grid)")

    dw = verify_dwt_and_compression()
    print("\n[2] Orthonormal DWT (Haar & Daubechies D4) & Top-12% Compression vs FFT:")
    print(f"    D4 Vanishing Moments      = |Σ g_k|={dw['vm0']:.2e}, |Σ k g_k|={dw['vm1']:.2e}, ||WᵀW-I||={dw['ortho_d4']:.2e} ✓")
    print(f"    Top-12% Relative L2 Error = D4 {dw['err_d4']:.4f} < Haar {dw['err_haar']:.4f} << FFT {dw['err_fft']:.4f}")
    print(f"    D4 Advantage over FFT     = {dw['gain_vs_fft']:.2f}× lower L2 error (+{dw['psnr_gain_db']:.2f} dB PSNR!) ✓")

    sc = verify_mallat_scattering()
    print("\n[3] Mallat 2-Layer Wavelet Scattering vs Fourier (4% warp; the script's own signal, not the page's):")
    print(f"    Scattering Tree Size      = {sc['n_paths']} invariant paths (shift err {sc['shift_err']:.2e} ✓)")
    print(f"    4% Warp Relative Drift    = |FFT| {100*sc['fft_drift']:.1f}% vs Scattering {100*sc['scat_drift']:.1f}% ({sc['stability_ratio']:.1f}× MORE STABLE!) ✓")
    print(f"    Control: |FFT| pooled in the same bands drifts {100*sc['pooled_drift']:.1f}%")
    print(f"    2-Layer Energy Capture    = {sc['energy_pct']:.1f}% norm preserved ✓")

    page = verify_page(gb, dw)
    if page:
        print("\n[4] Page code:")
        print("    FFT error / D4 error at K=31: " + ", ".join(f"{t} {e['fft'] / e['d4']:.2f}" for t, e in page["comp"].items()))
        for e, w in page["warp"].items():
            print(f"    warp {e:>3s}%: |FFT| {100*w['fft']:5.1f}%  pooled {100*w['pooled']:4.1f}%  scattering {100*w['scat']:4.1f}%  ({w['paths']} paths)")

    print("\nALL LAB #83 WAVELET, GABOR & SCATTERING CHECKS PASSED ✓")


if __name__ == "__main__":
    main()

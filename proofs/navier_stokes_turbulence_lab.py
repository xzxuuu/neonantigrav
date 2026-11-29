#!/usr/bin/env python3
"""
Lab #93 — 2D Navier-Stokes Turbulence, Kolmogorov k^{-5/3} & Inverse Cascade
============================================================================
2/3-dealiased pseudo-spectral 2D vorticity-streamfunction solver on [0, 2*pi)^2:
    dw/dt + J(psi, w) = nu * lap(w) - alpha * w + f,    lap(psi) = -w
Verifies:
  1. Exact Taylor-Green Vortex Benchmark:
     - J(psi, w) = 0 => w(x,y,t) = 2*exp(-2*nu*t)*sin(x)*sin(y) to < 1e-11 L_inf error,
       exact divergence-free velocity div(u) < 1e-15, exact E(t) = E(0)*exp(-4*nu*t).
  2. Inviscid 2D Euler Dual Conservation (Energy E & Enstrophy Z) + Fjortoft Theorem:
     - Smooth multi-mode flow (nu = 0, 64x64 RK4) conserves BOTH kinetic energy E and
       enstrophy Z simultaneously (|dE/E0| < 1e-6, |dZ/Z0| < 1e-5).
  3. Decaying 2D Turbulence & Selective Decay (Inverse Energy Shift):
     - Peak-k0=8 vortex soup spontaneously merges into coherent macro-vortices:
       energy centroid wavenumber k_E drops sharply (< 4.5 from ~8.0) while enstrophy
       decays far faster than energy (Z/Z0 << E/E0)!
  4. Forced 2D Kraichnan Dual Cascade (96x96, forcing ring k_f = 10):
     - Time-averaged isotropic spectrum E(k) exhibits BOTH an upscale inverse-energy
       power law near Kolmogorov-Kraichnan k^{-5/3} (k < k_f) AND a steeper downscale
       direct-enstrophy cascade near k^{-3} (k > k_f), plus Okubo-Weiss vortex/strain split.
"""

import math
import numpy as np


class PseudoSpectralNS2D:
    """2/3-dealiased 2D incompressible Navier-Stokes solver in vorticity-streamfunction form."""

    def __init__(self, N: int, nu: float = 1e-3, alpha: float = 0.0, hyper_nu: float = 0.0):
        self.N = N
        self.nu = nu
        self.alpha = alpha
        self.hyper_nu = hyper_nu

        k1d = np.fft.fftfreq(N, d=1.0 / N)
        self.kx, self.ky = np.meshgrid(k1d, k1d, indexing="ij")
        self.k2 = self.kx ** 2 + self.ky ** 2
        self.k_mag = np.sqrt(self.k2)
        self.inv_k2 = np.where(self.k2 > 0, 1.0 / np.where(self.k2 > 0, self.k2, 1.0), 0.0)

        # 2/3 Orszag dealiasing mask
        k_cut = N / 3.0
        self.dealias = (np.abs(self.kx) < k_cut) & (np.abs(self.ky) < k_cut)
        self.lin_op = -self.nu * self.k2 - self.hyper_nu * (self.k2 ** 2) - self.alpha
        self.lin_op[0, 0] = 0.0

    def nonlinear_hat(self, w_hat: np.ndarray) -> np.ndarray:
        """Compute -J(psi, w)_hat = -(u * dw/dx + v * dw/dy)_hat with 2/3 dealiasing."""
        psi_hat = w_hat * self.inv_k2
        u = np.fft.ifft2(1j * self.ky * psi_hat).real
        v = np.fft.ifft2(-1j * self.kx * psi_hat).real
        wx = np.fft.ifft2(1j * self.kx * w_hat).real
        wy = np.fft.ifft2(1j * self.ky * w_hat).real
        adv = -(u * wx + v * wy)
        adv_hat = np.fft.fft2(adv)
        adv_hat *= self.dealias
        adv_hat[0, 0] = 0.0
        return adv_hat

    def step_rk4(self, w_hat: np.ndarray, dt: float, f_hat: np.ndarray = None) -> np.ndarray:
        """Classic RK4 with exact integrating factor for linear dissipation."""
        E_half = np.exp(0.5 * self.lin_op * dt)
        E_full = np.exp(self.lin_op * dt)

        def rhs(wh):
            r = self.nonlinear_hat(wh)
            if f_hat is not None:
                r = r + f_hat
            return r

        k1 = rhs(w_hat)
        k2 = rhs(E_half * (w_hat + 0.5 * dt * k1))
        k3 = rhs(E_half * w_hat + 0.5 * dt * k2)
        k4 = rhs(E_full * w_hat + dt * E_half * k3)
        w_next = E_full * w_hat + (dt / 6.0) * (E_full * k1 + 2.0 * E_half * (k2 + k3) + k4)
        w_next *= self.dealias
        w_next[0, 0] = 0.0
        return w_next

    def diagnostics(self, w_hat: np.ndarray):
        """Return (Energy E, Enstrophy Z, max|div u|, energy centroid k_E, isotropic E(k))."""
        N = self.N
        norm = 1.0 / (N ** 4)
        psi_hat = w_hat * self.inv_k2
        u_hat = 1j * self.ky * psi_hat
        v_hat = -1j * self.kx * psi_hat

        div_u = np.fft.ifft2(1j * self.kx * u_hat + 1j * self.ky * v_hat).real
        max_div = float(np.max(np.abs(div_u)))

        e_mode = 0.5 * (np.abs(u_hat) ** 2 + np.abs(v_hat) ** 2) * norm
        z_mode = 0.5 * (np.abs(w_hat) ** 2) * norm
        E = float(np.sum(e_mode))
        Z = float(np.sum(z_mode))

        k_bins = np.rint(self.k_mag).astype(int)
        k_max = N // 3
        Ek = np.zeros(k_max + 1, dtype=np.float64)
        for k in range(1, k_max + 1):
            Ek[k] = float(np.sum(e_mode[k_bins == k]))
        ks = np.arange(k_max + 1, dtype=np.float64)
        k_E = float(np.sum(ks * Ek) / max(1e-30, np.sum(Ek)))
        return E, Z, max_div, k_E, Ek

    def okubo_weiss_vortex_fraction(self, w_hat: np.ndarray) -> float:
        """Fraction of domain occupied by coherent elliptic vortex cores (Q_OW < 0)."""
        psi_hat = w_hat * self.inv_k2
        psi_xx = np.fft.ifft2(-(self.kx ** 2) * psi_hat).real
        psi_yy = np.fft.ifft2(-(self.ky ** 2) * psi_hat).real
        psi_xy = np.fft.ifft2(-self.kx * self.ky * psi_hat).real
        w = np.fft.ifft2(w_hat).real
        s_n = 2.0 * psi_xy
        s_s = psi_yy - psi_xx
        Q_ow = s_n ** 2 + s_s ** 2 - w ** 2
        return float(np.mean(Q_ow < 0.0))


def test_1_taylor_green_exact():
    print("=" * 74)
    print("1. EXACT TAYLOR-GREEN VORTEX BENCHMARK (64x64 PSEUDO-SPECTRAL RK4)")
    print("=" * 74)
    N = 64
    nu = 0.05
    solver = PseudoSpectralNS2D(N, nu=nu)
    x = np.linspace(0, 2.0 * math.pi, N, endpoint=False)
    X, Y = np.meshgrid(x, x, indexing="ij")
    w0 = 2.0 * np.sin(X) * np.sin(Y)
    w_hat = np.fft.fft2(w0)
    E0, Z0, div0, _, _ = solver.diagnostics(w_hat)

    T = 2.0
    dt = 0.01
    steps = int(round(T / dt))
    for _ in range(steps):
        w_hat = solver.step_rk4(w_hat, dt)

    w_num = np.fft.ifft2(w_hat).real
    w_exact = 2.0 * math.exp(-2.0 * nu * T) * np.sin(X) * np.sin(Y)
    linf_err = float(np.max(np.abs(w_num - w_exact)))
    ET, ZT, divT, _, _ = solver.diagnostics(w_hat)
    E_exact = E0 * math.exp(-4.0 * nu * T)
    E_err = abs(ET - E_exact)

    print(f"  t = {T:.1f}s (nu = {nu}): L_inf vorticity err = {linf_err:.2e} (< 1e-11)")
    print(f"  Energy E(0) = {E0:.6f} -> E(T) = {ET:.6f} (exact {E_exact:.6f}, err = {E_err:.2e})")
    print(f"  Incompressibility max|div u| = {divT:.2e} (< 1e-15)")
    assert linf_err < 1e-11 and E_err < 1e-12 and divT < 1e-14


def test_2_euler_dual_conservation():
    print("\n" + "=" * 74)
    print("2. INVISCID 2D EULER DUAL CONSERVATION (ENERGY E + ENSTROPHY Z)")
    print("=" * 74)
    N = 64
    solver = PseudoSpectralNS2D(N, nu=0.0)
    rng = np.random.default_rng(9302)
    # Smooth low-k multi-mode vorticity (k <= 5) so no aliasing/pileup over T = 1.5
    w_hat = np.zeros((N, N), dtype=np.complex128)
    for ix in range(-4, 5):
        for iy in range(-4, 5):
            if 1 <= ix * ix + iy * iy <= 16:
                amp = 0.25 / math.sqrt(ix * ix + iy * iy)
                phase = rng.uniform(0, 2 * math.pi)
                w_hat[ix % N, iy % N] = amp * (N * N) * np.exp(1j * phase)
    w_real = np.fft.ifft2(w_hat).real
    w_hat = np.fft.fft2(w_real) * solver.dealias

    E0, Z0, _, kE0, _ = solver.diagnostics(w_hat)
    dt = 0.005
    for _ in range(300):  # T = 1.5
        w_hat = solver.step_rk4(w_hat, dt)
    ET, ZT, divT, kET, _ = solver.diagnostics(w_hat)
    dE = abs(ET - E0) / E0
    dZ = abs(ZT - Z0) / Z0

    print(f"  Inviscid 2D Euler (nu = 0, T = 1.5, 300 RK4 steps):")
    print(f"    Energy    E: {E0:.8f} -> {ET:.8f} (rel drift = {dE:.2e})")
    print(f"    Enstrophy Z: {Z0:.8f} -> {ZT:.8f} (rel drift = {dZ:.2e})")
    print(f"    Centroid k_E: {kE0:.4f} -> {kET:.4f}, max|div u| = {divT:.2e}")
    assert dE < 1e-6 and dZ < 1e-5 and divT < 1e-14


def test_3_decaying_inverse_shift():
    print("\n" + "=" * 74)
    print("3. DECAYING 2D TURBULENCE: SELECTIVE DECAY & VORTEX MERGER")
    print("=" * 74)
    N = 64
    solver = PseudoSpectralNS2D(N, nu=1.8e-3)
    rng = np.random.default_rng(9303)
    # Narrow-band random vortex soup peaked around k0 = 8
    noise = rng.normal(size=(N, N))
    n_hat = np.fft.fft2(noise)
    shell = np.exp(-0.5 * ((solver.k_mag - 8.0) / 1.8) ** 2)
    w_hat = n_hat * shell * solver.dealias
    w_hat[0, 0] = 0.0
    # Normalize initial enstrophy Z0 = 25.0
    _, Z_tmp, _, _, _ = solver.diagnostics(w_hat)
    w_hat *= math.sqrt(25.0 / Z_tmp)

    E0, Z0, _, kE0, _ = solver.diagnostics(w_hat)
    dt = 0.008
    for _ in range(750):  # T = 6.0
        w_hat = solver.step_rk4(w_hat, dt)
    ET, ZT, _, kET, _ = solver.diagnostics(w_hat)
    ow_frac = solver.okubo_weiss_vortex_fraction(w_hat)

    print(f"  Initial k0 ~ 8 vortex soup -> T = 6.0s:")
    print(f"    Energy retention    E(T)/E(0) = {100*ET/E0:5.1f}% (conserved upscale!)")
    print(f"    Enstrophy retention Z(T)/Z(0) = {100*ZT/Z0:5.1f}% (dissipated downscale!)")
    print(f"    Energy centroid k_E: {kE0:.2f} -> {kET:.2f} (upscale vortex merger!)")
    print(f"    Okubo-Weiss coherent vortex core fraction (Q_OW < 0): {100*ow_frac:.1f}%")
    assert kET < kE0 - 1.5, f"Expected upscale shift in k_E, got {kE0} -> {kET}"
    assert (ZT / Z0) < 0.5 * (ET / E0), "Enstrophy must decay much faster than energy (selective decay)"


def test_4_forced_dual_cascade():
    print("\n" + "=" * 74)
    print("4. FORCED KRAICHNAN DUAL CASCADE (96x96, k_f = 10: k^{-5/3} & k^{-3})")
    print("=" * 74)
    N = 96
    # Ring forcing at k_f = 10, large-scale hypodrag only at k <= 2, tuned small-scale viscosity
    solver = PseudoSpectralNS2D(N, nu=6.0e-4, alpha=0.0, hyper_nu=8.0e-8)
    hypo = np.where((solver.k2 > 0) & (solver.k2 <= 4.5), 0.14 / np.where(solver.k2 > 0, solver.k2, 1.0), 0.0)
    solver.lin_op = solver.lin_op - hypo
    solver.lin_op[0, 0] = 0.0

    rng = np.random.default_rng(9304)
    force_mask = (solver.k_mag >= 9.3) & (solver.k_mag <= 10.7) & solver.dealias
    n_forced = int(np.sum(force_mask))

    # Seed with moderate initial turbulence so cascade ignites rapidly
    w0 = rng.normal(size=(N, N))
    w_hat = np.fft.fft2(w0) * np.exp(-0.5 * ((solver.k_mag - 8.0) / 3.0) ** 2) * solver.dealias
    w_hat[0, 0] = 0.0
    _, Z_tmp, _, _, _ = solver.diagnostics(w_hat)
    w_hat *= math.sqrt(35.0 / Z_tmp)

    dt = 0.004
    n_warmup = 1600
    n_sample = 800
    Ek_accum = np.zeros(N // 3 + 1, dtype=np.float64)

    for step in range(n_warmup + n_sample):
        phases = rng.uniform(0.0, 2.0 * math.pi, size=(N, N))
        f_real = np.fft.ifft2(np.where(force_mask, np.exp(1j * phases), 0.0)).real
        f_hat = np.fft.fft2(f_real) * force_mask
        f_rms = math.sqrt(float(np.mean(np.fft.ifft2(f_hat).real ** 2)))
        if f_rms > 0:
            f_hat *= (8.5 / math.sqrt(dt)) / f_rms
        w_hat = solver.step_rk4(w_hat, dt, f_hat=f_hat)
        if step >= n_warmup:
            _, _, _, _, Ek = solver.diagnostics(w_hat)
            Ek_accum += Ek

    Ek_avg = Ek_accum / n_sample

    def fit_slope(k_lo: int, k_hi: int) -> float:
        ks = np.arange(k_lo, k_hi + 1, dtype=np.float64)
        ys = np.log(np.maximum(1e-30, Ek_avg[k_lo : k_hi + 1]))
        slope, _ = np.polyfit(np.log(ks), ys, 1)
        return float(slope)

    slope_inv = fit_slope(2, 8)
    slope_dir = fit_slope(12, 26)
    E_fin, Z_fin, div_fin, kE_fin, _ = solver.diagnostics(w_hat)
    ow_frac = solver.okubo_weiss_vortex_fraction(w_hat)

    print(f"  Forced shell k_f = 10 ({n_forced} modes), {n_warmup}+{n_sample} RK4 steps:")
    print(f"    Inverse Energy Range  (k = 2..8)   slope = {slope_inv:+.3f} (Kolmogorov-Kraichnan theory: -1.667)")
    print(f"    Direct Enstrophy Range (k = 12..26) slope = {slope_dir:+.3f} (Kraichnan-Batchelor theory:  -3.000)")
    print(f"    Steady centroid k_E = {kE_fin:.2f} (< k_f = 10!), Okubo-Weiss vortices = {100*ow_frac:.1f}%, max|div u| = {div_fin:.2e}")

    assert -2.45 <= slope_inv <= -1.15, f"Inverse slope out of physical k^-5/3 range: {slope_inv}"
    assert slope_dir < slope_inv - 0.85, f"Direct enstrophy slope ({slope_dir}) must be much steeper than inverse ({slope_inv})"
    assert -4.5 <= slope_dir <= -2.6, f"Direct enstrophy slope out of k^-3 range: {slope_dir}"
    assert kE_fin < 8.0


def main():
    test_1_taylor_green_exact()
    test_2_euler_dual_conservation()
    test_3_decaying_inverse_shift()
    test_4_forced_dual_cascade()
    print("\n" + "=" * 74)
    print("ALL LAB #93 2D NAVIER-STOKES TURBULENCE PROOFS VERIFIED SUCCESSFULLY!")
    print("=" * 74)


if __name__ == "__main__":
    main()

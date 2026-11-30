#!/usr/bin/env python3
"""
Lab #52: Free Probability & The BBP Phase Transition
=====================================================
How Signal Escapes Pure Random Noise & Why Non-Commuting Sums Obey a Different CLT.

Numerical illustrations of 4 proven large-N results of random matrix theory and free probability
(finite matrices only: nothing here is a proof):
  1. Baik-Ben Arous-Peche (BBP) Phase Transition (Spiked GOE/Wigner):
       M(theta) = W + theta * u u^T,   W ~ GOE normalized to support [-2, 2]
     - Subcritical (theta <= 1): lambda_max = 2, signal overlap |<v_1, u>|^2 -> 0 (invisible!)
     - Supercritical (theta > 1): lambda_max = theta + 1/theta,
                                  |<v_1, u>|^2 = 1 - 1/theta^2 (signal snaps free!)
  2. Complex Non-Hermitian Ginibre BBP Transition (Tao, 2013):
       M(theta) = G + theta * u v^H,   G ~ complex Ginibre on unit disk |z| <= 1
     - For |theta| <= 1, all eigenvalues stay inside the unit circle.
     - For |theta| > 1, a lone outlier escapes to |lambda_max| -> |theta|.
  3. Voiculescu Free Convolution of Two +-1 Bernoulli Spectra (A + U B U^T):
     - Classical commuting sum: discrete spikes at {-2, 0, +2} with weights {1/4, 1/2, 1/4}.
     - Free non-commuting sum (Haar random U): continuous Arcsine Law
         rho(x) = 1 / (pi * sqrt(4 - x^2)) on (-2, 2)   (for (A+B)/sqrt(2): 1/(pi sqrt(2 - x^2)))
       (exact opposite of a bell curve: minimum at 0, infinite horns at +-2!).
  4. Voiculescu Free Central Limit Theorem & Catalan Moments:
     - Sum of K freely independent +-1 matrices scaled by 1/sqrt(K) converges to
       the Wigner Semicircle (NOT Gaussian!).
     - Even moments match Catalan numbers C_k = (2k)! / ((k+1)! k!):
         m_2 = C_1 = 1, m_4 = C_2 = 2 (vs Gaussian 3), m_6 = C_3 = 5 (vs Gaussian 15).
     - At finite K the free law is that of the K-regular tree (Kesten-McKay), not yet the semicircle.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np


def sample_goe(N, rng):
    A = rng.normal(size=(N, N))
    W = (A + A.T) / np.sqrt(2.0 * N)
    return W


def haar_orthogonal(N, rng):
    """Exact Haar-distributed orthogonal matrix via QR with positive R diagonal."""
    Z = rng.normal(size=(N, N))
    Q, R = np.linalg.qr(Z)
    d = np.sign(np.diag(R))
    d[d == 0] = 1.0
    return Q * d[None, :]


def free_law_density(x, K):
    """Sum of K freely independent +-1 variables divided by sqrt(K) (K >= 2): Kesten-McKay."""
    y = np.asarray(x, dtype=float) * np.sqrt(K)
    inside = np.maximum(0.0, 4.0 * (K - 1) - y * y)
    return np.sqrt(K) * K * np.sqrt(inside) / (2.0 * np.pi * np.maximum(K * K - y * y, 1e-12))


def free_law_cdf(ev, K):
    R = 2.0 * np.sqrt((K - 1) / K)
    th = np.linspace(-np.pi / 2, np.pi / 2, 20001)          # x = R sin(th) removes the end singularities
    x = R * np.sin(th)
    g = free_law_density(x, K) * R * np.cos(th)
    g[0], g[-1] = g[1], g[-2]
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(th))])
    return np.interp(ev, x, cdf / cdf[-1])


def main():
    results = {}
    rng = np.random.default_rng(2025)
    print("=" * 76)
    print("LAB #52: FREE PROBABILITY & THE BBP PHASE TRANSITION VERIFICATION")
    print("=" * 76)

    # ------------------------------------------------------------------
    # [1] Real Spiked Wigner (GOE) BBP Phase Transition (averaged over 16 draws)
    # ------------------------------------------------------------------
    N = 500
    trials = 16
    thetas = [0.4, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5]
    lam_acc = {th: [] for th in thetas}
    ov_acc = {th: [] for th in thetas}
    for _ in range(trials):
        W = sample_goe(N, rng)
        u = rng.normal(size=N)
        u /= np.linalg.norm(u)
        outer = np.outer(u, u)
        for th in thetas:
            evals, evecs = np.linalg.eigh(W + th * outer)
            lam_acc[th].append(float(evals[-1]))
            ov_acc[th].append(float(np.dot(evecs[:, -1], u) ** 2))

    print(f"\n[1] BBP Phase Transition on Spiked GOE (N = {N}, {trials}-trial mean, critical theta_c = 1.0)")
    print(f"  {'theta':>6} | {'emp lam1':>9} {'th lam1':>9} {'err':>8} | {'emp ovlp':>9} {'th ovlp':>9} {'err':>8}")
    for th in thetas:
        results[f"bbp_{th}"] = (float(np.mean(lam_acc[th])), float(np.mean(ov_acc[th])))
        lam1 = float(np.mean(lam_acc[th]))
        ovlp = float(np.mean(ov_acc[th]))
        th_lam = 2.0 if th <= 1.0 else (th + 1.0 / th)
        th_ovlp = 0.0 if th <= 1.0 else (1.0 - 1.0 / (th ** 2))
        print(
            f"  {th:6.2f} | {lam1:9.4f} {th_lam:9.4f} {abs(lam1 - th_lam):8.4f} | "
            f"{ovlp:9.4f} {th_ovlp:9.4f} {abs(ovlp - th_ovlp):8.4f}"
        )

    # ------------------------------------------------------------------
    # [2] Complex Ginibre BBP Outlier Escape from Unit Disk
    # ------------------------------------------------------------------
    Ng = 400
    G = (rng.normal(size=(Ng, Ng)) + 1j * rng.normal(size=(Ng, Ng))) / np.sqrt(2.0 * Ng)
    ug = rng.normal(size=Ng) + 1j * rng.normal(size=Ng)
    ug /= np.linalg.norm(ug)
    spike_g = np.outer(ug, ug.conj())

    print(f"\n[2] Complex Ginibre Disk BBP Outlier Escape (N = {Ng}, disk radius = 1.000)")
    for theta in [0.6, 1.0, 1.5, 2.2]:
        eigs = np.linalg.eigvals(G + theta * spike_g)
        mags = np.sort(np.abs(eigs))
        th_r = 1.0 if theta <= 1.0 else theta
        print(
            f"  theta = {theta:4.1f} -> max |lambda| = {mags[-1]:.4f} (theory {th_r:.4f}, err {abs(mags[-1]-th_r):.4f}), "
            f"2nd largest = {mags[-2]:.4f}"
        )

    # ------------------------------------------------------------------
    # [3] Voiculescu Free Convolution: Bern(+-1) [+] Bern(+-1) = Arcsine
    # ------------------------------------------------------------------
    Nf = 1000
    diag_bern = np.concatenate([np.ones(Nf // 2), -np.ones(Nf // 2)])
    A = np.diag(diag_bern)
    U = haar_orthogonal(Nf, rng)
    B_rot = U @ A @ U.T
    C = A + B_rot
    evals_c = np.sort(np.linalg.eigvalsh(C))

    # Empirical CDF vs exact Arcsine CDF: F(x) = 1/2 + (1/pi) * arcsin(x/2)
    emp_cdf = (np.arange(1, Nf + 1) - 0.5) / Nf
    clipped = np.clip(evals_c / 2.0, -1.0, 1.0)
    arcsine_cdf = 0.5 + np.arcsin(clipped) / np.pi
    ks_dist = float(np.max(np.abs(emp_cdf - arcsine_cdf)))

    # Compare moments of Arcsine vs Classical 2-coin sum
    m2_emp = float(np.mean(evals_c ** 2))
    m4_emp = float(np.mean(evals_c ** 4))
    m6_emp = float(np.mean(evals_c ** 6))
    # Exact Arcsine on [-2, 2]: E[X^{2k}] = binom(2k, k) -> m2=2, m4=6, m6=20
    # Classical sum of two +-1 coins: {-2(1/4), 0(1/2), +2(1/4)} -> m2=2, m4=8, m6=32
    results["arcsine_ks"] = ks_dist
    print(f"\n[3] Free Convolution A + U B U^T of +-1 Bernoulli Spectra (N = {Nf})")
    print(f"  KS distance to exact Arcsine CDF 1/2 + arcsin(x/2)/pi = {ks_dist:.5f}")
    print(f"  Moments (m2, m4, m6): empirical = ({m2_emp:.4f}, {m4_emp:.4f}, {m6_emp:.4f})")
    print(f"                        exact Arcsine = (2.0000, 6.0000, 20.0000)")
    print(f"                        classical sum = (2.0000, 8.0000, 32.0000)")

    # ------------------------------------------------------------------
    # [4] Voiculescu Free Central Limit Theorem & Catalan Moments
    # ------------------------------------------------------------------
    Nc = 600
    d_c = np.concatenate([np.ones(Nc // 2), -np.ones(Nc // 2)])
    print(f"\n[4] Free Central Limit Theorem: (1/sqrt(K)) sum_{{k=1}}^K U_k B U_k^T (N = {Nc})")
    print("  Target Wigner Semicircle Catalan moments: m2=1.000 (C1), m4=2.000 (C2), m6=5.000 (C3)")
    print("  (Classical Gaussian CLT would give:       m2=1.000,      m4=3.000,      m6=15.000)")
    print(f"  {'K':>4} | {'m2':>8} {'m4 emp':>8} {'2-1/K':>8} {'m6 (C3=5)':>10} | {'KS vs Semicircle':>17}")

    # Pre-tabulate exact Wigner semicircle CDF on [-2, 2]:
    # F_sc(x) = 1/2 + (x*sqrt(4-x^2) + 4*arcsin(x/2)) / (4*pi)
    def sc_cdf(x):
        xc = np.clip(x, -2.0, 2.0)
        return 0.5 + (xc * np.sqrt(np.maximum(0.0, 4.0 - xc ** 2)) + 4.0 * np.arcsin(xc / 2.0)) / (4.0 * np.pi)

    S_acc = np.zeros((Nc, Nc))
    k_targets = [1, 2, 4, 8, 16]
    max_k = max(k_targets)
    for k in range(1, max_k + 1):
        Uk = haar_orthogonal(Nc, rng)
        # Fast U diag(d) U^T
        S_acc += (Uk * d_c[None, :]) @ Uk.T
        if k in k_targets:
            M_k = S_acc / np.sqrt(float(k))
            ev = np.sort(np.linalg.eigvalsh(M_k))
            m2 = float(np.mean(ev ** 2))
            m4 = float(np.mean(ev ** 4))
            m6 = float(np.mean(ev ** 6))
            ecdf = (np.arange(1, Nc + 1) - 0.5) / Nc
            ks_sc = float(np.max(np.abs(ecdf - sc_cdf(ev))))
            if k >= 2:
                ks_km = float(np.max(np.abs(ecdf - free_law_cdf(ev, k))))
                results[f"free_{k}"] = (m4, m6, ks_km, ks_sc)
            print(f"  {k:4d} | {m2:8.4f} {m4:8.4f} {2.0 - 1.0/k:8.4f} {m6:10.4f} | {ks_sc:17.5f}")

    print("\n  At finite K the spectrum follows the K-regular tree law, not the semicircle:")
    for k in (2, 4, 8):
        m4, m6, ks_km, ks_sc = results[f"free_{k}"]
        print(f"    K = {k}: KS to K-tree law {ks_km:.4f}, to semicircle {ks_sc:.4f}; m6 {m6:.3f} "
              f"(5 - 6/K + 2/K^2 = {5 - 6 / k + 2 / k ** 2:.3f})")
    return results


# ======================================================================
# Checks that can fail
# ======================================================================
def check(r):
    for th in (1.25, 1.6, 2.0, 2.5):
        lam, ov = r[f"bbp_{th}"]
        assert abs(lam - th - 1 / th) < 0.012 and abs(ov - (1 - 1 / th ** 2)) < 0.03, (th, lam, ov)
    assert abs(r["bbp_0.4"][0] - 2) < 0.03 and r["bbp_0.4"][1] < 0.01
    assert r["bbp_1.0"][1] > 0.03                      # finite N: overlap is not yet zero at theta = 1
    assert r["arcsine_ks"] < 0.006
    for k in (2, 4, 8):
        m4, m6, ks_km, ks_sc = r[f"free_{k}"]
        assert ks_km < 0.008 and abs(m4 - (2 - 1 / k)) < 0.02 and abs(m6 - (5 - 6 / k + 2 / k ** 2)) < 0.08, (k, m4, m6, ks_km)
    assert r["free_2"][3] > 10 * r["free_2"][2]        # the semicircle is visibly wrong at K = 2

    root = Path(__file__).resolve().parent.parent
    page_path = root / "labs" / "free_bbp_viz.html"
    page = page_path.read_text()
    for gone in ("100% invisible", "attention heads", "4 − x²", "C₃ = 5 vs 15"):
        assert gone not in page, gone
    node = shutil.which("node")
    if not node:
        print("node not found: page code not run")
        return
    core = page[page.index("  function mulberry32"):page.index("  // ---------------- UI STATE")]
    js = core + r"""
    sampleGOE(); buildFreeEnsemble();
    const out = { goe: Array.from(goeEigs), w2: Array.from(goeW2), bbp: {}, law: {}, eigDev: 0, spikes: {} };
    for (const th of [0.5, 1.0, 1.8, 2.5]) { const r = solveBBP(th); out.bbp[th] = [r.lam1, r.overlap]; }
    for (const K of [2, 3, 6, 12]) out.law[K] = [-1.3, -0.7, 0, 0.4, 1.1].map(x => freeLawDensity(x, K));
    for (const t of [0.3, 0.5, 1]) for (let k = 1; k < 12; k++)
      for (const v of symmetricEigs(rotatedSummand(k, t), N_FREE)) out.eigDev = Math.max(out.eigDev, Math.abs(Math.abs(v) - 1));
    computeFreeSpectrum(2, 0); out.spikes.classical = freeEigs;
    computeFreeSpectrum(3, 100); out.spikes.free3 = freeEigs;
    console.log(JSON.stringify(out));
    """
    got = json.loads(subprocess.run([node, "-e", js], capture_output=True, text=True, check=True).stdout)
    # the page's secular-equation answer is the top eigenpair of diag(goe) + theta w w^T
    lam = np.array(got["goe"])
    w = np.sqrt(np.array(got["w2"]))
    for th, (l1, ov) in got["bbp"].items():
        ev, V = np.linalg.eigh(np.diag(lam) + float(th) * np.outer(w, w))
        assert abs(ev[-1] - l1) < 1e-8 and abs(float(V[:, -1] @ w) ** 2 - ov) < 1e-6, th
    for K, vals in got["law"].items():
        assert np.allclose(vals, free_law_density([-1.3, -0.7, 0, 0.4, 1.1], int(K)), atol=1e-12), K
    assert got["eigDev"] < 1e-10                        # every summand keeps eigenvalues +-1 at every psi
    c = np.array(got["spikes"]["classical"])
    weights = [int((np.abs(c - v) < 1e-6).sum()) for v in (-2 ** 0.5, 0.0, 2 ** 0.5)]
    assert sum(weights) == 76 and weights[1] > 1.4 * max(weights[0], weights[2]), weights
    e3 = np.sort(np.array(got["spikes"]["free3"]))
    ks = float(np.max(np.abs((np.arange(1, 77) - 0.5) / 76 - free_law_cdf(e3, 3))))
    assert ks < 0.06, ks
    print({"page_top_eigenvalues": {k: round(v[0], 3) for k, v in got["bbp"].items()}, "summand_eig_dev": got["eigDev"],
           "classical_weights": weights, "page_K3_KS": round(ks, 4)})


if __name__ == "__main__":
    check(main())
    print("Lab #52 checks passed")

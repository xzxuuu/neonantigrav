#!/usr/bin/env python3
"""
============================================================================
LAB #81 — CHLADNI PLATES, DRUM EIGENMODES & ACOUSTIC CYMATICS ⊙
============================================================================
Verifies the exact wave-equation & spectral geometry of acoustic cymatics:

  [1] Square Chladni Plate (Neumann Helmholtz ∇²u + k²u = 0):
      - Exact analytical PDE residual ||∇²u + k²u|| / (k²||u||) < 1e-14
      - Exact L2 orthogonality of degenerate symmetric/antisymmetric modes u+ ⊥ u-
      - Courant Nodal Domain Theorem: N_domains(u_k) <= k across first 25 modes
      - Stochastic Chladni sand-grain accumulation (>90% drop in mean |u(x)|!)
  [2] Circular Drum (Dirichlet Bessel Eigenmodes J_m(j_{m,k} r) cos(mθ)):
      - Pure-Python Newton-Raphson Bessel zeros j_{m,k} to < 1e-13
      - Exact inharmonic overtone spectrum: 1.000, 1.5933, 2.1355, 2.2954 (⊙!)
      - 64-pt Gauss-Legendre orthogonality ∫ r J_m(j_{m,k} r) J_m(j_{m,l} r) dr
      - Weyl's Law ("Hearing the Area & Perimeter of a Drum") N(k) ≈ (A/4π)k² - (P/4π)k
  [3] N-Fold Faraday / Quasicrystal Standing-Wave Cymatics:
      - Exact Helmholtz verification of u_N(x,y) = Σ cos(k(x cos φ_j + y sin φ_j))
        for N = 3, 4, 5 (Penrose!), 6 (Honeycomb), 7 (Heptagon), 8, 12 (err < 1e-14)
"""

import collections
import math
import numpy as np


# ============================================================================
# [1] SQUARE CHLADNI PLATE, COURANT NODAL DOMAINS & SAND ACCUMULATION
# ============================================================================
def chladni_field(x, y, m: int, n: int, alpha: float = math.pi / 4.0):
    return math.cos(alpha) * np.cos(m * math.pi * x) * np.cos(n * math.pi * y) + \
           math.sin(alpha) * np.cos(n * math.pi * x) * np.cos(m * math.pi * y)


def count_nodal_domains(field: np.ndarray) -> int:
    """Count 4-connected sign components (+ and -) of a 2D eigenfunction grid."""
    h, w = field.shape
    sign = np.where(field >= 0.0, 1, -1)
    vis = np.zeros((h, w), dtype=bool)
    domains = 0
    for r in range(h):
        for c in range(w):
            if vis[r, c]:
                continue
            domains += 1
            s0 = sign[r, c]
            q = collections.deque([(r, c)])
            vis[r, c] = True
            while q:
                cr, cc = q.popleft()
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not vis[nr, nc] and sign[nr, nc] == s0:
                        vis[nr, nc] = True
                        q.append((nr, nc))
    return domains


def verify_square_chladni():
    # [1a] Exact Helmholtz residual & degenerate orthogonality on fine spectral grid
    xs = np.linspace(0.0, 1.0, 200)
    X, Y = np.meshgrid(xs, xs)
    m, n = 3, 5
    alpha = 0.63
    u = chladni_field(X, Y, m, n, alpha)
    # Exact analytical Laplacian of u_{m,n}
    k2 = (math.pi ** 2) * (m * m + n * n)
    lap_u = (
        -math.cos(alpha) * ((m * math.pi) ** 2 + (n * math.pi) ** 2) * np.cos(m * math.pi * X) * np.cos(n * math.pi * Y)
        - math.sin(alpha) * ((n * math.pi) ** 2 + (m * math.pi) ** 2) * np.cos(n * math.pi * X) * np.cos(m * math.pi * Y)
    )
    pde_res = float(np.max(np.abs(lap_u + k2 * u)) / (k2 * np.max(np.abs(u))))
    assert pde_res < 1e-14, f"Helmholtz PDE residual too large: {pde_res}"

    # 32-pt Gauss-Legendre L2 inner product <u+, u-> == 0 for m != n
    nodes, weights = np.polynomial.legendre.leggauss(32)
    gx = 0.5 * (nodes + 1.0)
    gw = 0.5 * weights
    GX, GY = np.meshgrid(gx, gx)
    GW = np.outer(gw, gw)
    u_plus = chladni_field(GX, GY, 3, 5, math.pi / 4.0)
    u_minus = chladni_field(GX, GY, 3, 5, -math.pi / 4.0)
    ortho_err = float(abs(np.sum(GW * u_plus * u_minus)))
    assert ortho_err < 1e-14, f"Degenerate modes not orthogonal: {ortho_err}"

    # [1b] Courant Nodal Domain Theorem across first 25 sorted Neumann modes (m, n >= 0)
    modes = []
    for mi in range(7):
        for ni in range(7):
            modes.append((mi * mi + ni * ni, mi, ni))
    modes.sort()
    gxs = np.linspace(0.005, 0.995, 96)
    CX, CY = np.meshgrid(gxs, gxs)
    courant_ok = 0
    max_ratio = 0.0
    for idx, (lam_idx, mi, ni) in enumerate(modes[:25], start=1):
        field = np.cos(mi * math.pi * CX) * np.cos(ni * math.pi * CY)
        nd = count_nodal_domains(field)
        # Courant theorem: k-th eigenfunction has <= k nodal domains
        assert nd <= idx, f"Courant violated at k={idx} ({mi},{ni}): {nd} > {idx}"
        courant_ok += 1
        max_ratio = max(max_ratio, nd / idx)

    # [1c] Stochastic Chladni Sand Accumulation Simulation (1,200 grains on (3, 5)+ mode)
    rng = np.random.default_rng(81)
    N_grains = 1200
    px = rng.uniform(0.02, 0.98, size=N_grains)
    py = rng.uniform(0.02, 0.98, size=N_grains)
    init_amp = float(np.mean(np.abs(chladni_field(px, py, 3, 5, math.pi / 4.0))))
    for step in range(260):
        amp = np.abs(chladni_field(px, py, 3, 5, math.pi / 4.0))
        kick = 0.045 * amp
        px = np.clip(px + rng.normal(0.0, 1.0, size=N_grains) * kick, 0.01, 0.99)
        py = np.clip(py + rng.normal(0.0, 1.0, size=N_grains) * kick, 0.01, 0.99)
    final_amp = float(np.mean(np.abs(chladni_field(px, py, 3, 5, math.pi / 4.0))))
    drop_pct = 100.0 * (1.0 - final_amp / init_amp)
    assert drop_pct > 90.0, f"Sand did not lock onto nodal lines: drop={drop_pct:.1f}%"

    return {
        "pde_res": pde_res,
        "ortho_err": ortho_err,
        "courant_ok": courant_ok,
        "max_courant_ratio": max_ratio,
        "init_amp": init_amp,
        "final_amp": final_amp,
        "sand_drop_pct": drop_pct,
    }


# ============================================================================
# [2] CIRCULAR DRUM BESSEL J_m EIGENMODES, ORTHOGONALITY & WEYL'S LAW
# ============================================================================
def bessel_j(m: int, x: float) -> float:
    """High-precision Bessel J_m(x) via alternating power series (accurate to 1e-15 for x <= 25)."""
    half_x = 0.5 * x
    term = (half_x ** m) / math.factorial(m)
    total = term
    x2 = -0.25 * x * x
    for k in range(1, 90):
        term *= x2 / (k * (k + m))
        total += term
        if abs(term) < 1e-16 * (abs(total) + 1e-30):
            break
    return total


def bessel_jp(m: int, x: float) -> float:
    """Exact derivative J_m'(x) = (m/x) J_m(x) - J_{m+1}(x) (or -J_1(x) for m=0)."""
    if m == 0:
        return -bessel_j(1, x)
    return (m / x) * bessel_j(m, x) - bessel_j(m + 1, x)


def find_bessel_zeros(m: int, n_zeros: int = 5) -> list[float]:
    """Bracket and refine first n_zeros positive roots of J_m(x) via Newton-Raphson."""
    zeros = []
    dx = 0.25
    x = 0.5
    prev_val = bessel_j(m, x)
    while len(zeros) < n_zeros:
        nx = x + dx
        val = bessel_j(m, nx)
        if prev_val * val <= 0.0:
            # Bisect briefly then Newton polish to machine precision
            lo, hi = x, nx
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                if bessel_j(m, lo) * bessel_j(m, mid) <= 0.0:
                    hi = mid
                else:
                    lo = mid
            r = 0.5 * (lo + hi)
            for _ in range(8):
                r -= bessel_j(m, r) / bessel_jp(m, r)
            zeros.append(r)
        x, prev_val = nx, val
    return zeros


def verify_circular_drum():
    # Compute exact zeros for m = 0..8, k = 1..5
    table = {m: find_bessel_zeros(m, 5) for m in range(9)}
    j01 = table[0][0]
    j11 = table[1][0]
    j21 = table[2][0]
    j02 = table[0][1]
    assert abs(j01 - 2.404825557695773) < 1e-12
    assert abs(j11 - 3.831705970207512) < 1e-12
    assert abs(j21 - 5.135622301840683) < 1e-12
    assert abs(j02 - 5.520078110286311) < 1e-12

    # Verify Bessel orthogonality ∫_0^1 r J_m(j_{m,k} r) J_m(j_{m,l} r) dr = 0.5 [J_{m+1}(j_{m,k})]^2 δ_{kl}
    nodes, weights = np.polynomial.legendre.leggauss(64)
    rs = 0.5 * (nodes + 1.0)
    ws = 0.5 * weights
    max_ortho_err = 0.0
    max_norm_err = 0.0
    for m in (0, 1, 2):
        for k in range(3):
            jk = table[m][k]
            Jk = np.array([bessel_j(m, jk * float(r)) for r in rs])
            for l in range(3):
                jl = table[m][l]
                Jl = np.array([bessel_j(m, jl * float(r)) for r in rs])
                val = float(np.sum(ws * rs * Jk * Jl))
                if k == l:
                    exact = 0.5 * (bessel_j(m + 1, jk) ** 2)
                    max_norm_err = max(max_norm_err, abs(val - exact))
                else:
                    max_ortho_err = max(max_ortho_err, abs(val))
    assert max_ortho_err < 1e-13, f"Bessel orthogonality err: {max_ortho_err}"
    assert max_norm_err < 1e-13, f"Bessel norm err: {max_norm_err}"

    # Weyl's Law check on unit disk (Area = π, Perimeter = 2π)
    # Collect all eigenvalues k <= 16.0 with multiplicity (1 for m=0, 2 for m>=1)
    k_cut = 16.0
    all_eigs = []
    for m in range(15):
        zs = find_bessel_zeros(m, 6)
        mult = 1 if m == 0 else 2
        for z in zs:
            if z <= k_cut:
                all_eigs.extend([z] * mult)
    n_actual = len(all_eigs)
    # Weyl Dirichlet formula: N(k) ≈ (A/(4π)) k² - (P/(4π)) k + 1/6 = k²/4 - k/2 + 1/6
    n_weyl = 0.25 * (k_cut ** 2) - 0.5 * k_cut + (1.0 / 6.0)
    weyl_rel_err = abs(n_actual - n_weyl) / n_actual
    assert weyl_rel_err < 0.05, f"Weyl mismatch: actual={n_actual}, weyl={n_weyl:.2f}"

    return {
        "j01": j01,
        "ratios": [
            ("(0,1)", j01 / j01),
            ("(1,1)", j11 / j01),
            ("(2,1)", j21 / j01),
            ("(0,2) ⊙", j02 / j01),
        ],
        "max_ortho_err": max_ortho_err,
        "max_norm_err": max_norm_err,
        "n_actual": n_actual,
        "n_weyl": n_weyl,
    }


# ============================================================================
# [3] N-FOLD FARADAY / QUASICRYSTAL CYMATICS STANDING WAVES
# ============================================================================
def verify_faraday_cymatics():
    # u_N(x,y) = Σ_{j=0}^{N-1} cos(k (x cos φ_j + y sin φ_j) + phase)
    # Exact Helmholtz eigenfunction: ∇² u_N + k² u_N = 0 for ANY N!
    xs = np.linspace(-1.0, 1.0, 120)
    X, Y = np.meshgrid(xs, xs)
    k = 14.0
    max_res = 0.0
    rot_sym_err = 0.0
    for N in (3, 4, 5, 6, 7, 8, 12):
        u = np.zeros_like(X)
        lap = np.zeros_like(X)
        for j in range(N):
            phi = 2.0 * math.pi * j / N
            kx, ky = k * math.cos(phi), k * math.sin(phi)
            arg = kx * X + ky * Y
            c = np.cos(arg)
            u += c
            lap += -(kx * kx + ky * ky) * c
        res = float(np.max(np.abs(lap + (k * k) * u)) / (k * k * N))
        max_res = max(max_res, res)

        # Verify exact N-fold rotational invariance at random radius r=0.63
        theta0 = 0.41
        r0 = 0.63
        vals = []
        for s in range(N):
            th = theta0 + 2.0 * math.pi * s / N
            xx, yy = r0 * math.cos(th), r0 * math.sin(th)
            v = sum(math.cos(k * (xx * math.cos(2 * math.pi * j / N) + yy * math.sin(2 * math.pi * j / N))) for j in range(N))
            vals.append(v)
        rot_sym_err = max(rot_sym_err, max(vals) - min(vals))

    assert max_res < 1e-14
    assert rot_sym_err < 1e-12
    return {"max_res": max_res, "rot_sym_err": rot_sym_err}


def main():
    print("=" * 78)
    print("LAB #81 — CHLADNI PLATES, DRUM EIGENMODES & ACOUSTIC CYMATICS ⊙")
    print("=" * 78)

    sq = verify_square_chladni()
    print("\n[1] Square Chladni Plate (Neumann Helmholtz) & Stochastic Sand:")
    print(f"    Helmholtz PDE Residual    = {sq['pde_res']:.2e} (exact!)")
    print(f"    Degenerate Orthogonality  = |<u+, u->| = {sq['ortho_err']:.2e}")
    print(f"    Courant Nodal Domains     = {sq['courant_ok']}/25 modes obey N(u_k) <= k (max ratio {sq['max_courant_ratio']:.2f}) ✓")
    print(f"    1,200-Grain Sand Lock-In  = mean |u| drops {sq['init_amp']:.3f} -> {sq['final_amp']:.4f} (-{sq['sand_drop_pct']:.1f}%) ✓")

    dr = verify_circular_drum()
    print("\n[2] Circular Drum (Dirichlet Bessel J_m) & Weyl's Law:")
    r_str = ", ".join(f"{lbl}={val:.4f}" for lbl, val in dr["ratios"])
    print(f"    Inharmonic Overtones      = {r_str}  (j_01 = {dr['j01']:.6f})")
    print(f"    64-pt Bessel Orthogonality= off-diag {dr['max_ortho_err']:.2e}, norm {dr['max_norm_err']:.2e} ✓")
    print(f"    Weyl's Drum Law (k<=16)   = Exact N(k) = {dr['n_actual']} vs Weyl {dr['n_weyl']:.2f} ✓")

    fc = verify_faraday_cymatics()
    print("\n[3] N-Fold Faraday / Quasicrystal Standing-Wave Cymatics (N=3..12):")
    print(f"    Exact Helmholtz Residual  = {fc['max_res']:.2e} (N=5 Penrose, N=6 Honeycomb, N=7 Dee, N=12!)")
    print(f"    N-Fold Rotational Symm.   = max drift {fc['rot_sym_err']:.2e} ✓")

    print("\nALL LAB #81 CHLADNI, BESSEL DRUM & CYMATICS CHECKS PASSED ✓")


if __name__ == "__main__":
    main()

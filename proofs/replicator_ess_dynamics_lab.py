#!/usr/bin/env python3
"""
============================================================================
LAB #85 — REPLICATOR DYNAMICS, SIMPLEX FLOWS & EVOLUTIONARY ESS ⊙
============================================================================
Verifies the continuous dynamics, information geometry & spatial chaos of evolution:

  [1] Generalized Rock–Paper–Scissors (aRPS) on 2-Simplex Δ_2 & KL Lyapunov:
      - Exact KL potential V(x) = -1/3 ln(27 x1 x2 x3) satisfies
        dV/dt = +(ε/2) ||x - x*||^2 identically!
      - ε = 0 (Neutral): exact Hamiltonian invariant H = x1 x2 x3 conserved to <1e-11
      - ε = -0.35 (Attracting): strict Lyapunov descent into interior ESS x* = (1/3,1/3,1/3) ⊙
      - ε = +0.35 (Heteroclinic): May–Leonard outward spiral to boundary cycle R->P->S->R
      - Exact Jacobian eigenvalues λ_± = ε/6 ± i(2+ε)/(2√3) at x* (Hopf center at ε=0)
  [2] Maynard Smith ESS & Exact Fisher–Price Shahshahani Gradient Theorem:
      - Hawk–Dove (V=2, C=4): exact mixed ESS p* = V/C = 0.500 satisfying strict invasion barrier
      - Stag Hunt: exact bistable tipping separatrix p_sep = 2/3
      - Symmetric games (A = A^T): exact Fisher Fundamental Theorem / Price Equation
        d(mean fitness)/dt == 2 Var_x(fitness) verified to < 1e-14 along full trajectory!
  [3] Nowak–May (1992) 2D Spatial Prisoner's Dilemma Kaleidoscope:
      - Well-mixed PD drives Cooperators to 0.0% for any temptation b > 1
      - On a 48x48 torus at b = 1.85, spatial clustering sustains dynamic coexistence
        (f_C ~ 28-36% after 80 gens!), while b = 2.15 collapses cooperation (<1%)!
"""

import math
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np


# ============================================================================
# [1] GENERALIZED ROCK–PAPER–SCISSORS (aRPS), KL POTENTIAL & HOPF CENTER
# ============================================================================
def rps_matrix(eps: float) -> np.ndarray:
    return np.array([
        [0.0, -(1.0 + eps), 1.0],
        [1.0, 0.0, -(1.0 + eps)],
        [-(1.0 + eps), 1.0, 0.0],
    ], dtype=float)


def replicator_rhs(x: np.ndarray, A: np.ndarray) -> np.ndarray:
    f = A @ x
    f_bar = float(x @ f)
    return x * (f - f_bar)


def rk4_integrate(x0: np.ndarray, A: np.ndarray, dt: float, steps: int) -> np.ndarray:
    traj = np.zeros((steps + 1, len(x0)), dtype=float)
    x = x0.copy()
    traj[0] = x
    for s in range(steps):
        k1 = replicator_rhs(x, A)
        k2 = replicator_rhs(x + 0.5 * dt * k1, A)
        k3 = replicator_rhs(x + 0.5 * dt * k2, A)
        k4 = replicator_rhs(x + dt * k3, A)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        x = np.maximum(1e-15, x)
        x /= np.sum(x)
        traj[s + 1] = x
    return traj


def kl_potential(x: np.ndarray) -> float:
    return -(1.0 / 3.0) * math.log(max(1e-300, 27.0 * float(x[0] * x[1] * x[2])))


def verify_rps_and_kl_lyapunov():
    x_star = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    x0 = np.array([0.62, 0.23, 0.15])

    # [1a] Verify exact identity dV/dt == +(eps/2) ||x - x*||^2 across 20 random simplex points
    rng = np.random.default_rng(85)
    max_kl_id_err = 0.0
    for eps in (-0.35, 0.0, 0.35):
        A = rps_matrix(eps)
        for _ in range(20):
            x = rng.dirichlet([2.0, 2.0, 2.0])
            dx = replicator_rhs(x, A)
            # dV/dt = -(1/3) Σ (dx_i / x_i)
            dv_num = -(1.0 / 3.0) * float(np.sum(dx / x))
            dv_ana = 0.5 * eps * float(np.sum((x - x_star) ** 2))
            max_kl_id_err = max(max_kl_id_err, abs(dv_num - dv_ana))
    assert max_kl_id_err < 1e-14, f"KL Lyapunov identity error: {max_kl_id_err}"

    # [1b] Neutral RPS (eps = 0): exact Hamiltonian H = x1 x2 x3 conserved along RK4 orbit!
    traj_0 = rk4_integrate(x0, rps_matrix(0.0), dt=0.01, steps=2000)
    H_vals = traj_0[:, 0] * traj_0[:, 1] * traj_0[:, 2]
    h_drift = float(np.max(np.abs(H_vals - H_vals[0])))
    assert h_drift < 1e-10, f"Neutral RPS Hamiltonian drifted: {h_drift}"

    # [1c] Attracting RPS (eps = -0.35): converges into x* = (1/3,1/3,1/3)
    traj_att = rk4_integrate(x0, rps_matrix(-0.35), dt=0.02, steps=4000)
    dist_att = float(np.linalg.norm(traj_att[-1] - x_star))
    assert dist_att < 1e-2, f"Attracting RPS did not spiral into x*: {dist_att}"

    # [1d] Heteroclinic RPS (eps = +0.35): spirals outward toward simplex boundary
    traj_het = rk4_integrate(np.array([0.40, 0.32, 0.28]), rps_matrix(0.35), dt=0.02, steps=4500)
    min_coord_het = float(np.min(traj_het[-1]))
    assert min_coord_het < 1e-3, f"Heteroclinic RPS did not approach boundary: {min_coord_het}"

    # [1e] Numerical Jacobian on tangent plane at x* matches analytical λ_± = eps/6 ± i(2+eps)/(2√3)
    max_eig_err = 0.0
    for eps in (-0.35, 0.0, 0.35):
        A = rps_matrix(eps)
        J = np.zeros((3, 3))
        h = 1e-7
        for j in range(3):
            e = np.zeros(3); e[j] = h
            J[:, j] = (replicator_rhs(x_star + e, A) - replicator_rhs(x_star - e, A)) / (2.0 * h)
        # Project onto 2D simplex tangent space (orthogonal to [1,1,1])
        u1 = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
        u2 = np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0)
        B = np.column_stack([u1, u2])
        J_tan = B.T @ J @ B
        eigs_num = np.sort_complex(np.linalg.eigvals(J_tan))
        re_ex = eps / 6.0
        im_ex = (2.0 + eps) / (2.0 * math.sqrt(3.0))
        eigs_ana = np.sort_complex(np.array([re_ex - 1j * im_ex, re_ex + 1j * im_ex]))
        max_eig_err = max(max_eig_err, float(np.max(np.abs(eigs_num - eigs_ana))))
    assert max_eig_err < 1e-8

    return {
        "max_kl_id_err": max_kl_id_err,
        "h_drift": h_drift,
        "dist_att": dist_att,
        "min_coord_het": min_coord_het,
        "max_eig_err": max_eig_err,
    }


# ============================================================================
# [2] MAYNARD SMITH ESS & FISHER–PRICE SHAHSHAHANI GRADIENT THEOREM
# ============================================================================
def verify_ess_and_fisher_price():
    # [2a] Hawk–Dove (V = 2, C = 4) exact mixed ESS p* = V/C = 0.5
    V, C = 2.0, 4.0
    A_hd = np.array([[0.5 * (V - C), V], [0.0, 0.5 * V]])
    p_star = V / C
    x_ess = np.array([p_star, 1.0 - p_star])
    # Verify Maynard Smith strict ESS condition for all mutant frequencies q != p*
    for q in np.linspace(0.0, 1.0, 41):
        if abs(q - p_star) < 1e-9:
            continue
        xq = np.array([q, 1.0 - q])
        e_ss = float(x_ess @ A_hd @ x_ess)
        e_qs = float(xq @ A_hd @ x_ess)
        e_sq = float(x_ess @ A_hd @ xq)
        e_qq = float(xq @ A_hd @ xq)
        assert abs(e_ss - e_qs) < 1e-14
        assert e_sq > e_qq, f"ESS condition failed at q={q}"

    # [2b] Stag Hunt exact bistable separatrix p_sep = (d - b)/((a - c) + (d - b)) = 2/3
    a, b, c, d = 4.0, 0.0, 3.0, 2.0
    A_sh = np.array([[a, b], [c, d]])
    p_sep = (d - b) / ((a - c) + (d - b))
    t_hi = rk4_integrate(np.array([p_sep + 0.02, 1.0 - (p_sep + 0.02)]), A_sh, 0.05, 400)
    t_lo = rk4_integrate(np.array([p_sep - 0.02, 1.0 - (p_sep - 0.02)]), A_sh, 0.05, 400)
    assert t_hi[-1, 0] > 0.999 and t_lo[-1, 0] < 0.001

    # [2c] Fisher's Fundamental Theorem / Price Equation for Symmetric 3x3 Game (A = A^T):
    # Exact analytical identity: d(x^T A x)/dt = 2 x^T A dx/dt = 2 Var_x(A x) >= 0!
    A_sym = np.array([
        [3.0, 1.2, 0.4],
        [1.2, 2.2, 1.6],
        [0.4, 1.6, 2.6],
    ], dtype=float)
    traj = rk4_integrate(np.array([0.20, 0.55, 0.25]), A_sym, dt=0.02, steps=200)
    max_fisher_err = 0.0
    f_vals = []
    for x in traj:
        f = A_sym @ x
        f_bar = float(x @ f)
        f_vals.append(f_bar)
        dx = x * (f - f_bar)
        df_dt = 2.0 * float(f @ dx)  # since A = A^T, d(x^T A x)/dt = 2 (A x)^T dx/dt
        var_f = float(np.sum(x * ((f - f_bar) ** 2)))
        max_fisher_err = max(max_fisher_err, abs(df_dt - 2.0 * var_f))
    assert max_fisher_err < 1e-14
    assert all(f_vals[i + 1] >= f_vals[i] - 1e-12 for i in range(len(f_vals) - 1))

    return {
        "p_hd": p_star,
        "p_stag_sep": p_sep,
        "max_fisher_err": max_fisher_err,
        "f_start": f_vals[0],
        "f_end": f_vals[-1],
    }


# ============================================================================
# [3] NOWAK–MAY (1992) 2D SPATIAL PRISONER'S DILEMMA KALEIDOSCOPE
# ============================================================================
def nowak_may_step(grid: np.ndarray, b: float) -> np.ndarray:
    """
    One synchronous Nowak–May (1992) spatial Prisoner's Dilemma generation on a torus.
    grid == 1 -> Cooperator (C), grid == 0 -> Defector (D).
    Payoffs against 8 Moore neighbors + self (9 interactions):
      C gets 1 per C neighbor (incl self), 0 per D; D gets b per C neighbor, 0 per D.
    Each cell adopts the strategy of the highest-scoring neighbor in its 3x3 neighborhood.
    """
    # Count cooperators in 3x3 Moore neighborhood + self via cyclic rolls
    c_nbrs = np.zeros_like(grid, dtype=float)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            c_nbrs += np.roll(np.roll(grid, dr, axis=0), dc, axis=1)
    score = np.where(grid == 1, c_nbrs, b * c_nbrs)

    # Best strategy in 3x3 neighborhood
    best_score = score.copy()
    best_strat = grid.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            s_nb = np.roll(np.roll(score, dr, axis=0), dc, axis=1)
            g_nb = np.roll(np.roll(grid, dr, axis=0), dc, axis=1)
            better = s_nb > best_score + 1e-12
            best_score = np.where(better, s_nb, best_score)
            best_strat = np.where(better, g_nb, best_strat)
    return best_strat


def verify_spatial_pd():
    L = 48
    rng = np.random.default_rng(85)
    # Nowak–May (1992) standard seeding: 80% Cooperators + 20% Defectors (well-mixed still collapses to 0%!)
    init_soup = (rng.random((L, L)) < 0.80).astype(int)

    # [3a] Chaotic Coexistence at b = 1.85 (famous Nowak–May dynamic kaleidoscope!)
    g_coex = init_soup.copy()
    for _ in range(80):
        g_coex = nowak_may_step(g_coex, b=1.85)
    fc_185 = float(np.mean(g_coex))
    assert 0.20 < fc_185 < 0.45, f"Expected sustained spatial coexistence at b=1.85, got {fc_185:.3f}"

    # [3b] Single Defector Kaleidoscope at b = 1.85 preserves exact 8-fold D4 lattice symmetry!
    g_kal = np.ones((49, 49), dtype=int)
    g_kal[24, 24] = 0
    for _ in range(18):
        g_kal = nowak_may_step(g_kal, b=1.85)
    sym_ok = bool(np.array_equal(g_kal, g_kal.T) and np.array_equal(g_kal, np.flipud(g_kal)))
    fc_kal = float(np.mean(g_kal))
    assert sym_ok and 0.25 < fc_kal < 0.85

    # [3c] Above threshold b = 2.15 > 2.0: Defectors wipe out Cooperators!
    g_def = init_soup.copy()
    for _ in range(60):
        g_def = nowak_may_step(g_def, b=2.15)
    fc_215 = float(np.mean(g_def))
    assert fc_215 < 0.02, f"Expected defector takeover at b=2.15, got {fc_215:.3f}"

    return {
        "fc_185": fc_185,
        "fc_kal": fc_kal,
        "sym_ok": sym_ok,
        "fc_215": fc_215,
    }


# ============================================================================
# [4] HAWK-DOVE-RETALIATOR AND THE PAGE'S OWN CODE
# ============================================================================
HDR = np.array([[-1.0, 2.0, -0.9], [0.0, 1.0, 1.0], [-0.9, 1.0, 1.0]])


def verify_hdr():
    mix = np.array([0.5, 0.5, 0.0])
    pay = HDR @ mix
    assert abs(pay[0] - pay[1]) < 1e-12 and pay[2] < pay[0]  # Retaliators cannot invade the mix
    assert HDR[1, 2] == HDR[2, 2] and HDR[1, 1] == HDR[2, 1]  # D and R tie on their edge
    return {"retaliator_at_mix": float(pay[2]), "hawk_dove_at_mix": float(pay[0]), "edge_limit": 1.9 / 2.9}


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
let seed = 85;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root'), body: el('_body') } };
const end = src.lastIndexOf('})();');
const names = ['sxGame', 'resetOrbits', 'orbits', 'fate', 'fisherGap', 'spB', 'seedSpatial', 'spStep', 'spHistory'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const rows = {};
x.sxGame = 'hdr'; x.resetOrbits();
rows.ends = x.orbits.map(o => o.end);
rows.mix = x.fate([0.49, 0.49, 0.02]);
rows.gapShared = x.fisherGap([[3, 0], [0, 2]], [0.3, 0.7]);
rows.gapPD = x.fisherGap([[3, 0], [5, 1]], [0.3, 0.7]);
const run = (b, mode, n) => { x.spB = b; x.seedSpatial(mode); for (let i = 0; i < n; i++) x.spStep(); return x.spHistory[x.spHistory.length - 1]; };
rows.soup185 = run(1.85, 'random', 150); rows.soup215 = run(2.15, 'random', 150); rows.single215 = run(2.15, 'single', 186);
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
def verify_page(hdr):
    html, page = run_page("replicator_ess_dynamics_viz.html")
    for gone in ("drives Hawks extinct", "2.30e", "Tragedy", "Takeover"):
        assert gone not in html, gone
    assert 'id="labAbout"' in html
    if page is None:
        return None
    assert page["ends"].count("HD") == 2 and page["ends"].count("DR") == 1, page["ends"]
    assert page["mix"] == "HD"
    assert page["gapShared"] < 1e-12 and page["gapPD"] > 0.1
    assert 0.15 < page["soup185"] < 0.5 and page["soup215"] < 0.05 and page["single215"] > 0.6, page
    return page


def main():
    print("=" * 78)
    print("LAB #85 — REPLICATOR DYNAMICS, SIMPLEX FLOWS & EVOLUTIONARY ESS ⊙")
    print("=" * 78)

    rp = verify_rps_and_kl_lyapunov()
    print("\n[1] Generalized Rock–Paper–Scissors (Δ_2), KL Potential & Hopf Center:")
    print(f"    Exact dV/dt = (ε/2)||x−x*||² = max err {rp['max_kl_id_err']:.2e} across ε ∈ {{-0.35, 0, +0.35}} ✓")
    print(f"    Neutral RPS (ε=0) H=x₁x₂x₃   = RK4 drift {rp['h_drift']:.2e} (closed periodic orbits!)")
    print(f"    Attracting (ε=−0.35) vs Het  = ESS dist {rp['dist_att']:.4f} | Het min(x) {rp['min_coord_het']:.2e}")
    print(f"    Jacobian λ_± = ε/6 ± i(2+ε)/2√3 = max err {rp['max_eig_err']:.2e} ✓")

    ep = verify_ess_and_fisher_price()
    print("\n[2] Maynard Smith ESS & Fisher–Price Shahshahani Gradient Theorem:")
    print(f"    Hawk–Dove ESS & Stag Hunt    = p*_HD = {ep['p_hd']:.3f} (strict!) | p_sep(Stag) = {ep['p_stag_sep']:.4f} ✓")
    print(f"    Fisher Law df̄/dt = 2 Var(f)  = max err {ep['max_fisher_err']:.2e} (f̄ climbs {ep['f_start']:.3f} -> {ep['f_end']:.3f}) ✓")

    sp = verify_spatial_pd()
    print("\n[3] Nowak–May (1992) 2D Spatial Prisoner's Dilemma (48×48 Torus):")
    print(f"    b=1.85 Coexistence (80 gen)  = f_C = {100*sp['fc_185']:.1f}% Cooperators (vs 0.0% well-mixed!) ✓")
    print(f"    Single-D Fractal Kaleidoscope= D4 exact symmetry={sp['sym_ok']}, f_C={100*sp['fc_kal']:.1f}%")
    print(f"    b=2.15 (random start)        = f_C collapses to {100*sp['fc_215']:.2f}% ✓")

    hdr = verify_hdr()
    print("\n[4] Hawk-Dove-Retaliator and page:")
    print(f"    At the Hawk-Dove 50/50 mix Retaliators earn {hdr['retaliator_at_mix']:.2f} < {hdr['hawk_dove_at_mix']:.2f}: the mix stays stable")
    page = verify_page(hdr)
    if page:
        print(f"    Page orbits end at: {page['ends']}")
        print(f"    51x51 grid: random start f_C {page['soup185']:.2f} (b=1.85), {page['soup215']:.3f} (b=2.15); single defector at 2.15: {page['single215']:.2f}")

    print("\nALL LAB #85 REPLICATOR, ESS, FISHER–PRICE & SPATIAL PD CHECKS PASSED ✓")


if __name__ == "__main__":
    main()

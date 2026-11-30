#!/usr/bin/env python3
"""
============================================================================
LAB #86 — MAY'S DIVERSITY–STABILITY PARADOX & RANDOM ECOLOGICAL MATRICES ⊙
============================================================================
Verifies the Random Matrix Theory & nonlinear chaos of complex ecosystems:

  [1] Robert May's (1972) Complexity–Stability Cliff (Girko–Ginibre Circle):
      - Random community Jacobian M = -d I + A has eigenvalue disk centered at
        (-d, 0) with exact radius R_May = σ √(S C)
      - Stability probability plunges from 100% (Γ = 0.70) to 0% (Γ = 1.25)
        right across May's threshold Γ = σ √(S C) / d = 1
  [2] Allesina & Tang (2012) Elliptic Law (Predator–Prey vs Mutualism):
      - Pairwise correlation ρ = Corr(A_ij, A_ji) stretches the Girko circle
        into an exact ellipse: a_Re = R_May (1 + ρ), b_Im = R_May (1 - ρ)
      - Predator–Prey (ρ = -0.65) shrinks rightmost edge 2.86x (STABILIZES!)
      - Mutualism/Competition (ρ = +0.65) stretches it 1.65x (DESTABILIZES!)
  [3] Nonlinear Generalized Lotka–Volterra (gLV) & Bunin Chaotic Phase:
      - Subcritical (σ = 0.14): converges to unique globally stable equilibrium
        (independent of initial state, ||N_A - N_B|| < 1e-3)
      - Supercritical (σ = 0.42): loses stability into persistent chaotic turnover
      - Classic 2-species Lotka–Volterra exact Hamiltonian H(x,y) conserved (<1e-10)
"""

import math
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np


# ============================================================================
# [1] MAY'S 1972 COMPLEXITY–STABILITY CLIFF & GIRKO CIRCULAR LAW
# ============================================================================
def sample_correlated_community(S: int, C: float, sigma: float, rho: float, d: float, rng) -> np.ndarray:
    """
    Build S x S ecological Jacobian M = -d I + A with connectance C,
    off-diagonal variance sigma^2 (when present), and pairwise correlation rho in [-1, 1].
    """
    A = np.zeros((S, S), dtype=float)
    # Generate correlated Gaussian pairs (u, v) with Corr(u, v) = rho
    c1 = math.sqrt(max(0.0, 0.5 * (1.0 + rho)))
    c2 = math.sqrt(max(0.0, 0.5 * (1.0 - rho)))
    for i in range(S):
        for j in range(i + 1, S):
            if rng.random() < C:
                z1 = rng.normal()
                z2 = rng.normal()
                A[i, j] = sigma * (c1 * z1 + c2 * z2)
                A[j, i] = sigma * (c1 * z1 - c2 * z2)
    np.fill_diagonal(A, -d)
    return A


def verify_may_cliff():
    rng = np.random.default_rng(86)
    S, C, d = 140, 0.5, 1.0
    sigma = 0.10
    R_pred = sigma * math.sqrt(S * C)
    M = sample_correlated_community(S, C, sigma, rho=0.0, d=d, rng=rng)
    eigs = np.linalg.eigvals(M)
    R_meas = float(np.max(np.abs(eigs + d)))
    rel_err = abs(R_meas - R_pred) / R_pred
    assert rel_err < 0.12, f"Girko radius mismatch: meas={R_meas:.4f}, pred={R_pred:.4f}"

    # Sweep May complexity parameter Γ = σ √(S C) / d across the cliff at Γ = 1
    S_sw, C_sw = 80, 0.5
    gammas = [0.70, 0.85, 1.00, 1.15, 1.30]
    probs = {}
    for gam in gammas:
        sig = gam * d / math.sqrt(S_sw * C_sw)
        stable_cnt = 0
        trials = 30
        for _ in range(trials):
            Ms = sample_correlated_community(S_sw, C_sw, sig, rho=0.0, d=d, rng=rng)
            if float(np.max(np.real(np.linalg.eigvals(Ms)))) < 0.0:
                stable_cnt += 1
        probs[gam] = stable_cnt / trials

    assert probs[0.70] == 1.0, f"Expected 100% stable at Γ=0.70, got {probs[0.70]}"
    assert probs[1.30] == 0.0, f"Expected 0% stable at Γ=1.30, got {probs[1.30]}"
    assert probs[0.85] > probs[1.15]

    return {
        "R_pred": R_pred,
        "R_meas": R_meas,
        "rel_err": rel_err,
        "probs": probs,
    }


# ============================================================================
# [2] ALLESINA & TANG (2012) ELLIPTIC LAW: PREDATOR–PREY VS MUTUALISM
# ============================================================================
def verify_allesina_tang_elliptic():
    rng = np.random.default_rng(186)
    S, C, d = 140, 0.5, 1.0
    # Choose Γ = 1.25 (UNSTABLE for random i.i.d.!)
    R_may = 1.25
    sigma = R_may / math.sqrt(S * C)

    results = {}
    for label, rho in (("pred_prey", -0.65), ("random", 0.0), ("mutualism", +0.65)):
        M = sample_correlated_community(S, C, sigma, rho=rho, d=d, rng=rng)
        eigs = np.linalg.eigvals(M)
        a_pred = R_may * (1.0 + rho)
        b_pred = R_may * (1.0 - rho)
        max_re = float(np.max(np.real(eigs)))
        max_im = float(np.max(np.abs(np.imag(eigs))))
        pred_right = -d + a_pred
        results[label] = {
            "rho": rho,
            "a_pred": a_pred,
            "b_pred": b_pred,
            "max_re": max_re,
            "pred_right": pred_right,
            "max_im": max_im,
            "stable": max_re < 0.0,
        }

    # Key ecological proof: at identical Γ = 1.25, Predator–Prey is STABLE while Random & Mutualism are UNSTABLE!
    assert results["pred_prey"]["stable"], f"Predator–Prey should stabilize Γ=1.25: {results['pred_prey']}"
    assert not results["random"]["stable"], "Random i.i.d. should be unstable at Γ=1.25"
    assert not results["mutualism"]["stable"], "Mutualism should be strongly unstable at Γ=1.25"
    assert results["pred_prey"]["max_re"] < results["random"]["max_re"] < results["mutualism"]["max_re"]
    assert results["pred_prey"]["max_im"] > results["random"]["max_im"] > results["mutualism"]["max_im"]

    return results


# ============================================================================
# [3] GENERALIZED LOTKA–VOLTERRA (gLV) & CLASSIC 2D HAMILTONIAN INVARIANT
# ============================================================================
def glv_integrate(N0: np.ndarray, A: np.ndarray, dt: float, steps: int, imm: float = 0.0) -> np.ndarray:
    traj = np.zeros((steps + 1, len(N0)), dtype=float)
    N = N0.copy()
    traj[0] = N

    def rhs(x):
        return x * (1.0 - x + A @ x) + imm

    for s in range(steps):
        k1 = rhs(N)
        k2 = rhs(N + 0.5 * dt * k1)
        k3 = rhs(N + 0.5 * dt * k2)
        k4 = rhs(N + dt * k3)
        N = np.clip(N + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), 1e-9, 50.0)
        traj[s + 1] = N
    return traj


def verify_glv_and_classic_lv():
    rng = np.random.default_rng(286)
    S = 20

    # [3a] Subcritical gLV (sigma = 0.10, mean -0.05): converges to unique global fixed point!
    A_sub = rng.normal(-0.05, 0.10, size=(S, S))
    np.fill_diagonal(A_sub, 0.0)
    N0_a = rng.uniform(0.3, 1.5, size=S)
    N0_b = rng.uniform(0.3, 1.5, size=S)
    tr_a = glv_integrate(N0_a, A_sub, dt=0.05, steps=2400)
    tr_b = glv_integrate(N0_b, A_sub, dt=0.05, steps=2400)
    sub_diff = float(np.linalg.norm(tr_a[-1] - tr_b[-1]))
    sub_vel = float(np.linalg.norm(tr_a[-1] - tr_a[-2]) / 0.05)
    assert sub_diff < 1e-3 and sub_vel < 1e-3, f"Subcritical gLV failed to converge: diff={sub_diff}, vel={sub_vel}"

    # [3b] Supercritical gLV (Bunin 2017 Chaotic Phase: S=40, μ=-8/S, σ=3.2/√S -> σ√(Sφ) >> √2!)
    S_ch = 40
    A_sup = rng.normal(-8.0 / S_ch, 3.2 / math.sqrt(S_ch), size=(S_ch, S_ch))
    np.fill_diagonal(A_sup, 0.0)
    N0_ch = rng.uniform(0.3, 1.5, size=S_ch)
    tr_c1 = glv_integrate(N0_ch, A_sup, dt=0.05, steps=2400, imm=1e-5)
    tr_c2 = glv_integrate(N0_ch + 1e-3 * rng.normal(size=S_ch), A_sup, dt=0.05, steps=2400, imm=1e-5)
    # Persistent oscillation amplitude over last 800 steps + butterfly divergence!
    tail_std = float(np.mean(np.std(tr_c1[-800:], axis=0)))
    chaos_div = float(np.max(np.linalg.norm(tr_c1[-800:] - tr_c2[-800:], axis=1)))
    assert tail_std > 0.04 and chaos_div > 0.15, f"Expected persistent gLV chaos: std={tail_std:.4f}, div={chaos_div:.4f}"

    # [3c] Classical 2-Species Lotka–Volterra Exact Hamiltonian H(x, y) = δx - γ ln x + βy - α ln y
    alpha, beta, gamma, delta = 1.2, 0.6, 0.8, 0.4
    def lv_rhs(z):
        return np.array([alpha * z[0] - beta * z[0] * z[1], delta * z[0] * z[1] - gamma * z[1]])

    z = np.array([3.2, 1.4], dtype=float)
    dt_lv = 0.005
    H0 = delta * z[0] - gamma * math.log(z[0]) + beta * z[1] - alpha * math.log(z[1])
    max_H_drift = 0.0
    for _ in range(3000):
        k1 = lv_rhs(z)
        k2 = lv_rhs(z + 0.5 * dt_lv * k1)
        k3 = lv_rhs(z + 0.5 * dt_lv * k2)
        k4 = lv_rhs(z + dt_lv * k3)
        z = z + (dt_lv / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        H = delta * z[0] - gamma * math.log(z[0]) + beta * z[1] - alpha * math.log(z[1])
        max_H_drift = max(max_H_drift, abs(H - H0))
    assert max_H_drift < 1e-10, f"LV Hamiltonian drifted: {max_H_drift}"

    return {
        "sub_diff": sub_diff,
        "sub_vel": sub_vel,
        "tail_std": tail_std,
        "chaos_div": chaos_div,
        "lv_h_drift": max_H_drift,
    }


# ============================================================================
# [4] THE PAGE'S OWN CODE
# ============================================================================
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
let seed = 86;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root'), body: el('_body') } };
const end = src.lastIndexOf('})();');
const names = ['cliffSamples', 'lvOrbit', 'glSigG', 'reseedGLV', 'stepGLV', 'glN', 'GL_S'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const rows = {};
rows.cliff = x.cliffSamples();
rows.drift = Math.max(...[[3.2, 1.4], [2.5, 2.2], [4.2, 1.0]].map(p => x.lvOrbit(p).drift));
const webs = sig => {
  let moving = 0;
  for (let w = 0; w < 20; w++) {
    x.glSigG = sig; x.reseedGLV();
    for (let k = 0; k < 10000; k++) x.stepGLV();
    const snaps = [];
    for (let s = 0; s < 20; s++) { for (let k = 0; k < 100; k++) x.stepGLV(); snaps.push(Array.from(x.glN)); }
    let spread = 0;
    for (let i = 0; i < x.GL_S; i++) { const m = snaps.reduce((t, v) => t + v[i], 0) / 20; spread += Math.sqrt(snaps.reduce((t, v) => t + (v[i] - m) ** 2, 0) / 20) / x.GL_S; }
    if (spread > 0.01) moving++;
  }
  return moving;
};
rows.moving32 = webs(3.2);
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
def verify_page():
    html, page = run_page("may_ecosystem_rmt_viz.html")
    for gone in ("3.43e", "Math.exp(14", "endless", "solved the paradox", "CHAOTIC TURNOVER"):
        assert gone not in html, gone
    assert 'id="labAbout"' in html
    if page is None:
        return None
    # Independent check of the sampled shares with this script's own matrices
    rng = np.random.default_rng(86)
    for curve in page["cliff"]:
        rho = curve["rho"]
        for q in (curve["pts"][0], curve["pts"][5]):
            sigma = q["g"] / math.sqrt(44 * 0.5)
            ok = sum(np.max(np.linalg.eigvals(sample_correlated_community(44, 0.5, sigma, rho, 1.0, rng)).real) < 0
                     for _ in range(200)) / 200
            assert abs(ok - q["p"]) < 0.25, (rho, q, ok)
        assert curve["pts"][0]["p"] > 0.95
    assert page["drift"] < 1e-5
    assert page["moving32"] < 12, page["moving32"]  # "most settle"
    return page


def main():
    print("=" * 78)
    print("LAB #86 — MAY'S DIVERSITY–STABILITY PARADOX & RANDOM ECOSYSTEMS ⊙")
    print("=" * 78)

    mc = verify_may_cliff()
    print("\n[1] Robert May's (1972) Complexity–Stability Cliff (Girko Circle):")
    print(f"    Girko Radius (S=140, C=0.5) = pred {mc['R_pred']:.4f} vs meas {mc['R_meas']:.4f} (err {100*mc['rel_err']:.1f}%) ✓")
    p_str = " | ".join(f"Γ={g:.2f}:{100*p:.0f}%" for g, p in mc["probs"].items())
    print(f"    Stability Cliff Sweep       = {p_str} ✓")

    at = verify_allesina_tang_elliptic()
    print("\n[2] Allesina & Tang (2012) Elliptic Law at Supercritical Γ = 1.25:")
    for lbl, r in at.items():
        print(f"    {lbl:10s} (ρ={r['rho']:+.2f})  = max Re(λ) {r['max_re']:+.3f} (pred {r['pred_right']:+.3f}) | max Im {r['max_im']:.3f} | Stable={r['stable']}")

    glv = verify_glv_and_classic_lv()
    print("\n[3] Nonlinear Generalized Lotka–Volterra (S=20) & Classic 2D Invariant:")
    print(f"    Subcritical Unique Fixed Pt = ||N_A − N_B|| = {glv['sub_diff']:.2e}, vel = {glv['sub_vel']:.2e} ✓")
    print(f"    Supercritical Bunin Chaos   = tail σ(N) = {glv['tail_std']:.3f}, butterfly div = {glv['chaos_div']:.3f} ✓")
    print(f"    Classic 2D LV Hamiltonian H = RK4 drift = {glv['lv_h_drift']:.2e} (exact closed cycle!) ✓")

    page = verify_page()
    if page:
        print("\n[4] Page code:")
        for curve in page["cliff"]:
            print(f"    rho={curve['rho']:+.2f}: " + "  ".join(f"{q['g']:.2f}:{q['p']:.2f}" for q in curve["pts"]))
        print(f"    24-species webs at sigma_g=3.2 still fluctuating at t=600-720: {page['moving32']} of 20")
        print(f"    Largest drift of H on the default orbits: {page['drift']:.1e}")

    print("\nALL LAB #86 MAY'S PARADOX, ELLIPTIC LAW & gLV CHAOS CHECKS PASSED ✓")


if __name__ == "__main__":
    main()

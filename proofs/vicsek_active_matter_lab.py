#!/usr/bin/env python3
"""
============================================================================
LAB #87 — COLLECTIVE SWARMS, VICSEK FLOCKING & ACTIVE NEMATICS ⊙
============================================================================
Checks what the lab page and its card state:

  [1] Vicsek flocking (Python run, N=220): order falls as noise grows; in one run
      the 5x5 box counts of the ordered flock are far more uneven than the gas.
      One box size on a small system is not a scaling law.
  [2] Nematic textures θ = ±φ/2: winding ±1/2; net active-stress force on a disc
      -ζπR x̂ for +1/2 and zero for -1/2.  The equality N(+1/2) = N(-1/2) on a
      periodic grid holds for ANY field, so it is shown as an identity, not a test.
  [3] Mill: it needs the built-in ring force, and in the Python run also a start
      with the birds already circling (control runs without each).
  [4] The page's own code: Φ(η) for moving and frozen birds, the table the page
      plots, the fluctuation slopes, the mill with and without the ring, the force.

Not checked: Toner-Tu long-range order or exponents, the order of the transition,
the Mermin-Wagner theorem (it concerns equilibrium; nothing here tests it).
"""

import math
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np


# ============================================================================
# [1] VICSEK (1995) 2D FLOCKING MODEL & GIANT NUMBER FLUCTUATIONS
# ============================================================================
def run_vicsek(N: int, L: float, v0: float, R: float, eta: float, steps: int, rng):
    pos = rng.uniform(0.0, L, size=(N, 2))
    theta = rng.uniform(-math.pi, math.pi, size=N)
    R2 = R * R
    phi_hist = []

    fano_hist = []
    for step in range(steps):
        # Periodic pairwise squared distances (vectorized)
        dx = pos[:, 0:1] - pos[None, :, 0]
        dy = pos[:, 1:2] - pos[None, :, 1]
        dx -= L * np.round(dx / L)
        dy -= L * np.round(dy / L)
        nbr = (dx * dx + dy * dy) <= R2

        c_sum = nbr @ np.cos(theta)
        s_sum = nbr @ np.sin(theta)
        avg_ang = np.arctan2(s_sum, c_sum)
        theta = avg_ang + rng.uniform(-0.5 * eta, 0.5 * eta, size=N)
        pos[:, 0] = (pos[:, 0] + v0 * np.cos(theta)) % L
        pos[:, 1] = (pos[:, 1] + v0 * np.sin(theta)) % L
        phi = math.hypot(float(np.mean(np.cos(theta))), float(np.mean(np.sin(theta))))
        phi_hist.append(phi)
        if step >= steps - 30:
            counts, _, _ = np.histogram2d(pos[:, 0], pos[:, 1], bins=5, range=[[0, L], [0, L]])
            fano_hist.append(float(np.var(counts) / max(1e-9, np.mean(counts))))

    return float(np.mean(phi_hist[-30:])), float(np.mean(fano_hist))


def verify_vicsek_transition():
    rng = np.random.default_rng(87)
    N, L, v0, R = 220, 10.0, 0.5, 1.0
    etas = [0.30, 1.20, 2.20, 3.20, 4.80]
    phis = {}
    fano_ord = 1.0
    fano_gas = 1.0
    for eta in etas:
        phi_avg, fano = run_vicsek(N, L, v0, R, eta, steps=150, rng=rng)
        phis[eta] = phi_avg
        if abs(eta - 0.30) < 0.05:
            fano_ord = fano
        if abs(eta - 4.80) < 0.05:
            fano_gas = fano

    assert phis[0.30] > 0.90, f"Expected ordered flock at η=0.30, got Φ={phis[0.30]:.3f}"
    assert phis[4.80] < 0.25, f"Expected disordered gas at η=4.80, got Φ={phis[4.80]:.3f}"
    assert phis[0.30] > phis[2.20] > phis[4.80]
    assert fano_ord > 1.5 * fano_gas and fano_ord > 1.5, f"Expected Giant Number Fluctuations: ord={fano_ord:.2f} vs gas={fano_gas:.2f}"

    return {"phis": phis, "fano_mid": fano_ord, "fano_gas": fano_gas}


# ============================================================================
# [2] ACTIVE NEMATICS: ±1/2 DEFECTS, EXACT PROPULSION FORCE & CHARGE CONSERVATION
# ============================================================================
def nematic_winding(angles: np.ndarray) -> float:
    """Compute head-tail symmetric winding number q = (1/2π) Σ wrap_pi(Δθ)."""
    total = 0.0
    m = len(angles)
    for i in range(m):
        d = angles[(i + 1) % m] - angles[i]
        # Wrap difference into (-π/2, π/2] because n ≡ -n (period π!)
        while d > 0.5 * math.pi:
            d -= math.pi
        while d <= -0.5 * math.pi:
            d += math.pi
        total += d
    return total / (2.0 * math.pi)


def active_defect_force(charge: float, zeta: float = 1.0, R: float = 1.0, M: int = 256) -> tuple[float, float]:
    """
    Exact contour integral of active stress force F^a = -ζ ∮_{r=R} Q · r̂ ds
    for a nematic defect with director θ(φ) = charge * φ (S = 1).
    """
    phis = np.linspace(0.0, 2.0 * math.pi, M, endpoint=False)
    ds = (2.0 * math.pi * R) / M
    fx, fy = 0.0, 0.0
    for phi in phis:
        th = charge * phi
        nx, ny = math.cos(th), math.sin(th)
        # Traceless Q_ij = n_i n_j - 1/2 δ_ij
        qxx = nx * nx - 0.5
        qxy = nx * ny
        qyy = ny * ny - 0.5
        rx, ry = math.cos(phi), math.sin(phi)
        fx += -zeta * (qxx * rx + qxy * ry) * ds
        fy += -zeta * (qxy * rx + qyy * ry) * ds
    return fx, fy


def verify_active_nematics():
    # [2a] Exact half-integer topological charges q = +1/2 (comet) and q = -1/2 (trefoil)
    phis = np.linspace(0.0, 2.0 * math.pi, 256, endpoint=False)
    q_plus = nematic_winding(0.5 * phis)
    q_minus = nematic_winding(-0.5 * phis)
    assert abs(q_plus - 0.5) < 1e-14
    assert abs(q_minus - (-0.5)) < 1e-14

    # [2b] Exact Giomi et al. (2013) self-propulsion force:
    # For q = +1/2: Q·r̂ = 1/2 (cos(2θ - φ), sin(2θ - φ)) = 1/2 (1, 0) everywhere on the circle!
    # So F^a_+ = -ζ * 1/2 * (2π R) = -ζ π R along x-axis!
    # For q = -1/2: Q·r̂ = 1/2 (cos(-2φ), sin(-2φ)) integrates identically to (0, 0)!
    zeta, R = 1.0, 1.0
    fx_p, fy_p = active_defect_force(+0.5, zeta=zeta, R=R)
    fx_m, fy_m = active_defect_force(-0.5, zeta=zeta, R=R)
    err_comet = math.hypot(fx_p - (-zeta * math.pi * R), fy_p)
    err_tref = math.hypot(fx_m, fy_m)
    assert err_comet < 1e-13, f"Comet force mismatch: ({fx_p}, {fy_p})"
    assert err_tref < 1e-13, f"Trefoil force non-zero: ({fx_m}, {fy_m})"

    # [2c] Exact Topological Charge Conservation Σ q_k == 0 on a periodic 20x20 nematic torus T²!
    rng = np.random.default_rng(187)
    G = 20
    ang = rng.uniform(0.0, math.pi, size=(G, G))
    # Perform 6 nematic Lebwohl–Lasher alignment relaxation sweeps
    for _ in range(6):
        c2 = np.cos(2.0 * ang)
        s2 = np.sin(2.0 * ang)
        c_nb = np.roll(c2, 1, 0) + np.roll(c2, -1, 0) + np.roll(c2, 1, 1) + np.roll(c2, -1, 1)
        s_nb = np.roll(s2, 1, 0) + np.roll(s2, -1, 0) + np.roll(s2, 1, 1) + np.roll(s2, -1, 1)
        ang = 0.5 * np.arctan2(s_nb, c_nb) % math.pi

    # Count all +1/2 and -1/2 plaquette defects across the periodic torus
    n_plus, n_minus = 0, 0
    for r in range(G):
        for c in range(G):
            loop = np.array([
                ang[r, c],
                ang[r, (c + 1) % G],
                ang[(r + 1) % G, (c + 1) % G],
                ang[(r + 1) % G, c],
            ])
            q = nematic_winding(loop)
            if q > 0.25:
                n_plus += 1
            elif q < -0.25:
                n_minus += 1
    assert n_plus == n_minus and n_plus >= 2, f"Charge count: +={n_plus}, -={n_minus}"

    # The same equality holds for an unrelaxed random field: it is an identity on a torus.
    raw = rng.uniform(0.0, math.pi, size=(G, G))
    total = sum(nematic_winding(np.array([raw[r, c], raw[r, (c + 1) % G], raw[(r + 1) % G, (c + 1) % G], raw[(r + 1) % G, c]]))
                for r in range(G) for c in range(G))
    assert abs(total) < 1e-9

    return {
        "q_plus": q_plus,
        "q_minus": q_minus,
        "fx_comet": fx_p,
        "err_comet": err_comet,
        "err_tref": err_tref,
        "n_plus": n_plus,
        "n_minus": n_minus,
    }


# ============================================================================
# [3] EMERGENT CIRCULAR MILLING VORTEX (⊙)
# ============================================================================
def verify_circular_mill(ring: float = 1.0, circling_start: bool = True):
    rng = np.random.default_rng(287)
    N = 100
    # Place swimmers in a ring with biased tangential + noisy headings under harmonic attraction + alignment
    angles = rng.uniform(0.0, 2.0 * math.pi, size=N)
    radii = rng.uniform(1.2, 3.0, size=N)
    pos = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
    # This run starts the birds already circling (noisy), unless circling_start is False
    noisy = angles + 0.5 * math.pi + rng.uniform(-1.2, 1.2, size=N)
    vel_ang = noisy if circling_start else rng.uniform(0.0, 2.0 * math.pi, size=N)
    vel = np.column_stack([np.cos(vel_ang), np.sin(vel_ang)])
    dt = 0.08
    for _ in range(180):
        # Alignment with neighbors within R=1.6 + soft spring to target ring r0=2.2
        dx = pos[:, 0:1] - pos[None, :, 0]
        dy = pos[:, 1:2] - pos[None, :, 1]
        nbr = (dx * dx + dy * dy) < 2.56
        align = nbr @ vel
        align_norm = np.linalg.norm(align, axis=1, keepdims=True) + 1e-9
        align /= align_norm
        r = np.linalg.norm(pos, axis=1, keepdims=True) + 1e-9
        radial_pull = ring * -1.10 * (r - 2.2) * (pos / r)
        vel = vel + dt * (1.8 * align + radial_pull)
        vel /= np.linalg.norm(vel, axis=1, keepdims=True) + 1e-9
        pos = pos + dt * 0.9 * vel

    # Compute Polar order Φ vs Rotational Milling order M_rot = |mean(r̂ × v̂)|
    phi = float(np.linalg.norm(np.mean(vel, axis=0)))
    r_hat = pos / (np.linalg.norm(pos, axis=1, keepdims=True) + 1e-9)
    cross_z = r_hat[:, 0] * vel[:, 1] - r_hat[:, 1] * vel[:, 0]
    m_rot = float(abs(np.mean(cross_z)))
    if ring and circling_start:
        assert m_rot > 0.90 and phi < 0.20, f"Expected a mill with the ring force: M_rot={m_rot:.3f}, Φ={phi:.3f}"
    return {"m_rot": m_rot, "phi": phi}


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
let seed = 4242;
const M = Object.create(Math);
M.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const box = { Math: M, window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, setTimeout: () => 0,
  fetch: () => new Promise(() => {}),
  document: { getElementById: el, querySelectorAll: () => [], createElement: () => el('_new'), documentElement: el('_root'), body: el('_body') } };
const end = src.lastIndexOf('})();');
const names = ['vcEta', 'vcFrozen', 'vcMode', 'vcRing', 'scatterSwarm', 'stepVicsek', 'vcPhiNow', 'vcMrotNow', 'gnfPoints', 'logSlope', 'VC_SWEEP', 'defectNumbers'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const etas = [0, 0.3, 0.8, 1.2, 1.7, 2.2, 2.7, 3.2, 4, 4.8, 5.4];
const sweep = [], gnf = {};
for (const eta of etas) {
  const row = [eta];
  for (const frozen of [false, true]) {
    let a = 0;
    for (let t = 0; t < 3; t++) {
      x.vcMode = 'torus'; x.vcEta = eta; x.vcFrozen = frozen; x.scatterSwarm();
      for (let i = 0; i < 365; i++) x.stepVicsek();
      for (let i = 0; i < 400; i++) { x.stepVicsek(); a += x.vcPhiNow; }
      if (!frozen && (eta === 0.3 || eta === 4.8) && t === 0) {
        const g = x.gnfPoints();
        gnf[eta] = { run: x.logSlope(g, 'dn'), ind: x.logSlope(g, 'ind'), fano5: g[3].dn ** 2 / g[3].mean };
      }
    }
    row.push(Math.round(a / 1200 * 1000) / 1000);
  }
  sweep.push(row);
}
const mill = {};
for (const ring of [true, false]) {
  x.vcMode = 'mill'; x.vcEta = 0.25; x.vcFrozen = false; x.vcRing = ring;
  const m = [];
  for (let t = 0; t < 8; t++) { x.scatterSwarm(); for (let i = 0; i < 300; i++) x.stepVicsek(); m.push(x.vcMrotNow); }
  mill[ring ? 'ring' : 'free'] = m.reduce((p, q) => p + q) / m.length;
}
console.log(JSON.stringify({ sweep, shown: x.VC_SWEEP, gnf, mill, plus: x.defectNumbers(0.5, 1), minus: x.defectNumbers(-0.5, 1) }));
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
    html, got = run_page("vicsek_active_matter_viz.html")
    for old in ("200-bird", "200-AGENT", "28.56", "BROKEN", "ΔN ~ ⟨N⟩^0.80", "8.44e"):
        assert old not in html, f"withdrawn text still on page: {old}"
    assert 'id="labAbout"' in html and "VC_N = 180" in html and "180 model birds" in html
    if got is None:
        return None
    sweep = got["sweep"]
    assert len(got["shown"]) == len(sweep), "page Φ(η) table is missing rows"
    for a, b in zip(sweep, got["shown"]):
        assert a[0] == b[0] and abs(a[1] - b[1]) < 0.002 and abs(a[2] - b[2]) < 0.002, f"page table {b} differs from run {a}"
    moving = {row[0]: row[1] for row in sweep}
    frozen = {row[0]: row[2] for row in sweep}
    assert moving[0.3] > 0.95 and moving[2.2] > 0.5 and moving[5.4] < 0.15
    # the control: frozen birds order too at low noise, so order alone does not show that motion matters
    assert frozen[0.3] > 0.9
    g = got["gnf"]
    assert g["0.3"]["run"] > g["0.3"]["ind"] + 0.08, g
    assert abs(g["4.8"]["run"] - g["4.8"]["ind"]) < 0.08, g
    assert got["mill"]["ring"] > 0.6 and got["mill"]["free"] < 0.4, got["mill"]
    assert abs(got["plus"]["fx"] + math.pi) < 1e-12 and abs(got["plus"]["q"] - 0.5) < 1e-12
    assert math.hypot(got["minus"]["fx"], got["minus"]["fy"]) < 1e-12 and abs(got["minus"]["q"] + 0.5) < 1e-12
    return got


def main():
    print("=" * 78)
    print("LAB #87 — COLLECTIVE SWARMS, VICSEK FLOCKING & ACTIVE NEMATICS ⊙")
    print("=" * 78)

    vc = verify_vicsek_transition()
    p_str = " | ".join(f"η={e:.1f}:Φ={p:.2f}" for e, p in vc["phis"].items())
    print("\n[1] Vicsek model, Python run (N=220, v0=0.5):")
    print(f"    Order Parameter Sweep       = {p_str} ✓")
    print(f"    Box-count unevenness        = Var/mean {vc['fano_mid']:.2f} ordered vs {vc['fano_gas']:.2f} gas (one box size, one run) ✓")

    nm = verify_active_nematics()
    print("\n[2] Nematic textures θ = ±φ/2:")
    print(f"    Half-Integer Winding Loop   = q_+ = {nm['q_plus']:+.10f}, q_- = {nm['q_minus']:+.10f} ✓")
    print(f"    +1/2 net force on disc      = F_x = {nm['fx_comet']:.6f} (-ζπR, err {nm['err_comet']:.2e}) ✓")
    print(f"    -1/2 Trefoil Active Force   = |F| = {nm['err_tref']:.2e} (zero by three-fold symmetry) ✓")
    print(f"    20×20 torus identity        = N(+½)={nm['n_plus']} == N(−½)={nm['n_minus']} (holds for any periodic field)")

    ml = verify_circular_mill()
    free = verify_circular_mill(ring=0.0)
    rand = verify_circular_mill(circling_start=False)
    assert free["m_rot"] < 0.5 and rand["m_rot"] < 0.5, (free, rand)
    print("\n[3] Ring-forced mill (a built-in force, not flocking alone):")
    print(f"    Vortex Mill vs Polar Order  = M_rot = {ml['m_rot']:.4f} with ring, Φ = {ml['phi']:.4f}; M_rot = {free['m_rot']:.4f} without ring ✓")
    print(f"    Same force, random headings = M_rot = {rand['m_rot']:.4f}: this run needs its circling start")

    pg = verify_page()
    if pg:
        print("\n[4] Page code (N=180, v0=0.18, R=1.15):")
        print("    η, Φ moving, Φ frozen       =", pg["sweep"])
        print("    fluctuation slopes          =", {k: {a: round(b, 2) for a, b in v.items()} for k, v in pg["gnf"].items()})
        print("    mill M_rot ring / no ring   = %.2f / %.2f" % (pg["mill"]["ring"], pg["mill"]["free"]))

    print("\nALL LAB #87 CHECKS PASSED ✓")


if __name__ == "__main__":
    main()

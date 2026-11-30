#!/usr/bin/env python3
"""
Lab #56: Kerr Rotating Black Hole — Ergosphere, Penrose Extraction & D-Shaped Shadow
=====================================================================================
Exact General Relativity in Boyer-Lindquist coordinates (G = c = M = 1):
  ds^2 = -(1 - 2r/Sigma) dt^2 - (4 a r sin^2(th)/Sigma) dt dphi
         + (Sigma/Delta) dr^2 + Sigma dth^2
         + (r^2 + a^2 + 2 a^2 r sin^2(th)/Sigma) sin^2(th) dphi^2
  where Sigma = r^2 + a^2 cos^2(th), Delta = r^2 - 2r + a^2.

Standard results of general relativity, checked numerically:
  1. Horizon r_+ = 1 + sqrt(1 - a^2), equatorial ergosphere edge r = 2, Omega_H = a / (2 r_+),
     photon orbits r_ph(a) (Bardeen-Press-Teukolsky) and the marginally bound radius
     r_mb = 2 - a + 2 sqrt(1 - a).
  2. Penrose split: a particle falling from rest far away (E0 = 1) reaches its closest point r0
     inside the ergosphere and breaks into two photons moving along +phi and -phi.
       - the local split conserves E and L, both photons are null, E_B < 0, E_A = 1 - E_B > 1;
       - the gain is (sqrt(2 / r0) - 1) / 2;
       - the ORBITS exist only if r0 >= r_mb (the particle can get there from far away). Since
         r_mb < 2 only for a > 2 sqrt(2) - 2 = 0.828, this construction needs a > 0.828, and its
         largest gain, 20.71%, is approached as a -> 1. Below r_mb the numbers are local only.
  3. Hawking's area theorem for each such split: dM - Omega_H dJ > 0. The irreducible mass gives
     at most 1 - 1/sqrt(2) = 29.29% of M from an extremal hole.
  4. Bardeen shadow outline for a distant equatorial observer.
"""

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np


def kerr_metric_eq(r, a):
    """Exact equatorial (theta = pi/2) Boyer-Lindquist metric components (M = 1)."""
    g_tt = -(1.0 - 2.0 / r)
    g_tphi = -2.0 * a / r
    g_phiphi = r * r + a * a + (2.0 * a * a) / r
    Delta = r * r - 2.0 * r + a * a
    g_rr = r * r / Delta
    return g_tt, g_tphi, g_phiphi, g_rr, Delta


def kerr_inv_metric_eq(r, a):
    """Exact inverse equatorial metric components g^{tt}, g^{tphi}, g^{phiphi}, g^{rr}."""
    Delta = r * r - 2.0 * r + a * a
    g_tt_inv = -((r * r + a * a) ** 2 - a * a * Delta) / (r * r * Delta)
    g_tphi_inv = -(2.0 * a) / (r * Delta)
    g_phiphi_inv = (1.0 - 2.0 / r) / Delta
    g_rr_inv = Delta / (r * r)
    return g_tt_inv, g_tphi_inv, g_phiphi_inv, g_rr_inv


def photon_orbits_eq(a):
    """Bardeen-Press-Teukolsky (1972) exact equatorial photon sphere radii & impact parameters."""
    r_pro = 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos(-a)))
    r_ret = 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos(+a)))
    def impact(r, sgn):
        if abs(a) < 1e-12:
            return sgn * 3.0 * math.sqrt(3.0)
        return -(r * r * (r - 3.0) + a * a * (r + 1.0)) / (a * (r - 1.0))
    return r_pro, r_ret, impact(r_pro, +1.0), impact(r_ret, -1.0)


def exact_penrose_split(r0, a):
    """
    Exact Chandrasekhar-Wald Equatorial Penrose Split at Periapsis Turning Point r0 in (r_+, 2):
    A rest-mass m0 = 1 particle arrives from infinity (E0 = 1) on a grazing flyby orbit whose
    exact turning point (p0_r = 0) lies at r0 inside the ergosphere:
      g^{phiphi} L0^2 - 2 g^{tphi} L0 + (g^{tt} + 1) = 0  => prograde root L0.
    At r0 (p_r = 0), it decays into two future-directed equatorial photons (pA_r = pB_r = 0)
    moving along the two local null directions:
      p_mu = (-E, 0, 0, L) with g^{tt} E^2 - 2 g^{tphi} E L + g^{phiphi} L^2 = 0.
    In the local ZAMO frame (omega = -g_{tphi}/g_{phiphi}), future-directedness requires
      E_ZAMO = E - omega * L > 0  (even when Killing energy E_B < 0!!).
    """
    gtt, gtphi, gpp, grr, Delta = kerr_metric_eq(r0, a)
    gtt_i, gtphi_i, gpp_i, grr_i = kerr_inv_metric_eq(r0, a)
    omega = -gtphi / gpp  # frame-dragging angular velocity at r0

    # Solve turning-point angular momentum L0 for E0 = 1, m0 = 1, p0_r = 0:
    # g^{phiphi} L0^2 - 2 g^{tphi} L0 + (g^{tt} + 1) = 0
    disc_0 = gtphi_i * gtphi_i - gpp_i * (gtt_i + 1.0)
    assert disc_0 >= 0.0, f"No turning point at r0={r0}"
    r1 = (gtphi_i + math.sqrt(disc_0)) / gpp_i
    r2 = (gtphi_i - math.sqrt(disc_0)) / gpp_i
    cand_L = [L for L in (r1, r2) if (1.0 - omega * L) > 0]
    # Null rays satisfy g^{tt} E^2 - 2 g^{tphi} E L + g^{phiphi} L^2 = 0.
    # Parameterize future-directed null rays by ZAMO energy e > 0:
    # Using metric directly: E_ZAMO = alpha_lapse * |p^phi_ZAMO| =>
    #   L = +e * sqrt(gpp) / alpha_lapse (prograde) or -e * sqrt(gpp) / alpha_lapse (retrograde)
    #   E = alpha_lapse * e + omega * L = e * (alpha_lapse +- omega * sqrt(gpp))!
    # Lapse function alpha_lapse = sqrt(-1 / g^{tt}) = r * sqrt(Delta) / sqrt((r^2+a^2)^2 - a^2 Delta)
    alpha_lapse = math.sqrt(-1.0 / gtt_i)
    sqrt_gpp = math.sqrt(gpp)

    # Two future-directed null 4-momentum basis vectors (unit ZAMO energy e = 1):
    # Prograde (+phi):  E_hat_A = alpha_lapse + omega * sqrt_gpp,  L_hat_A = +sqrt_gpp
    # Retrograde (-phi): E_hat_B = alpha_lapse - omega * sqrt_gpp,  L_hat_B = -sqrt_gpp
    # NOTE: inside the ergosphere (r0 < 2), omega * sqrt_gpp > alpha_lapse  =>  E_hat_B < 0 AUTOMATICALLY!!
    E_hat_A = alpha_lapse + omega * sqrt_gpp
    L_hat_A = +sqrt_gpp
    E_hat_B = alpha_lapse - omega * sqrt_gpp
    L_hat_B = -sqrt_gpp

    # Conservation of (E, L): e_A * (E_hat_A, L_hat_A) + e_B * (E_hat_B, L_hat_B) = (1, L0)
    # Solve 2x2 linear system for positive ZAMO energies (e_A, e_B):
    best = None
    for L_try in cand_L:
        det = E_hat_A * L_hat_B - E_hat_B * L_hat_A
        e_A = (1.0 * L_hat_B - E_hat_B * L_try) / det
        e_B = (E_hat_A * L_try - 1.0 * L_hat_A) / det
        if e_A > 0 and e_B > 0:
            E_A = e_A * E_hat_A
            E_B = e_B * E_hat_B
            L_A = e_A * L_hat_A
            L_B = e_B * L_hat_B
            if best is None or E_A > best["E_A"]:
                best = {"L0": L_try, "e_A": e_A, "e_B": e_B, "E_A": E_A, "E_B": E_B, "L_A": L_A, "L_B": L_B}

    assert best is not None, f"No valid future-directed split at r0={r0}"
    E_A, E_B, L_A, L_B, L0 = best["E_A"], best["E_B"], best["L_A"], best["L_B"], best["L0"]

    def norm2(E, L):
        return gtt_i * E * E - 2.0 * gtphi_i * E * L + gpp_i * L * L

    err_0 = abs(norm2(1.0, L0) - (-1.0))
    err_A = abs(norm2(E_A, L_A))
    err_B = abs(norm2(E_B, L_B))
    err_cons = abs((E_A + E_B) - 1.0) + abs((L_A + L_B) - L0)

    # Hawking Area Law check: dM = E_B < 0, dJ = L_B < 0, Omega_H = a / (2 r_+)
    r_plus = 1.0 + math.sqrt(1.0 - a * a)
    Omega_H = a / (2.0 * r_plus)
    dA_factor = E_B - Omega_H * L_B  # MUST be >= 0!

    return {
        "L0": L0,
        "E_A": E_A,
        "E_B": E_B,
        "L_A": L_A,
        "L_B": L_B,
        "eff": E_A - 1.0,
        "dA_factor": dA_factor,
        "max_err": max(err_0, err_A, err_B, err_cons),
    }


def marginally_bound(a):
    return 2.0 - a + 2.0 * math.sqrt(1.0 - a)


def radial_potential(r, a, E, L, mu):
    """(r^2 dr/dlambda)^2 for equatorial motion; motion is possible only where this is >= 0."""
    return (E * (r * r + a * a) - a * L) ** 2 - (r * r - 2.0 * r + a * a) * (mu * mu * r * r + (L - a * E) ** 2)


def reaches_far(r0, a, E, L, mu):
    """True if the orbit starting at the turning point r0 can move outward all the way to large r."""
    r = r0 + 1e-6
    while r < 2000.0:
        if radial_potential(r, a, E, L, mu) < 0:
            return False
        r += max(2e-5, (r - r0) * 2e-3)
    return True


def bardeen_shadow_eq(a, n_pts=400):
    """Exact Bardeen (1973) equatorial Kerr shadow parametric contour (alpha, beta)."""
    r_pro, r_ret, _, _ = photon_orbits_eq(a)
    rs = np.linspace(r_pro + 1e-6, r_ret - 1e-6, n_pts)
    alphas = []
    betas = []
    for r in rs:
        Delta = r * r - 2.0 * r + a * a
        # Bardeen exact formulas for spherical photon orbits:
        xi = -((r * r * (r - 3.0) + a * a * (r + 1.0)) / (a * (r - 1.0)))
        eta = -(r * r * r * (r * (r - 3.0) ** 2 - 4.0 * a * a)) / (a * a * (r - 1.0) ** 2)
        if eta >= 0.0:
            alphas.append(-xi)  # standard convention: prograde on left or right; use alpha = -xi
            betas.append(math.sqrt(eta))
    return np.array(alphas), np.array(betas)


def main():
    print("=" * 78)
    print("LAB #56: KERR ROTATING BLACK HOLE — ERGOSPHERE, PENROSE PROCESS & SHADOW")
    print("=" * 78)

    print("\n[1] Kerr Horizon r_+, Photon Orbits r_ph^+(pro) & r_ph^-(ret), & Extractable Mass:")
    print(f"  {'a/M':>6} | {'r_+':>7} | {'r_ph+':>7} {'r_ph-':>7} | {'b_pro':>7} {'b_ret':>7} | {'M_irr/M':>8} {'Max E_rot':>9}")
    for a in [0.0, 0.5, 0.8, 0.95, 0.998]:
        r_plus = 1.0 + math.sqrt(1.0 - a * a)
        r_pro, r_ret, b_pro, b_ret = photon_orbits_eq(a)
        m_irr = math.sqrt((r_plus * r_plus + a * a) / 4.0)
        e_rot = 1.0 - m_irr
        print(
            f"  {a:6.3f} | {r_plus:7.4f} | {r_pro:7.4f} {r_ret:7.4f} | "
            f"{b_pro:7.3f} {b_ret:7.3f} | {m_irr:8.5f} {100*e_rot:8.3f}%"
        )

    results = {"rows": []}
    a_spin = 0.998
    r_plus = 1.0 + math.sqrt(1.0 - a_spin * a_spin)
    r_mb = marginally_bound(a_spin)
    r_ph = photon_orbits_eq(a_spin)[0]
    print(f"\n[2 & 3] Penrose split, a = 0.998 (r_+ = {r_plus:.4f}, r_ph = {r_ph:.4f}, r_mb = {r_mb:.4f})")
    print(f"  {'r_0/M':>6} | {'E_A (out)':>10} {'E_B (in)':>10} | {'Gain %':>8} | {'dM-Om*dJ':>10} | {'4-mom err':>9} | orbits")
    for r0 in [1.95, 1.70, 1.45, 1.25, 1.12, r_mb + 1e-3, 1.07]:
        res = exact_penrose_split(r0, a_spin)
        assert res["dA_factor"] > 0.0, "Hawking Area Law violated!"
        arrives = reaches_far(r0, a_spin, 1.0, res["L0"], 1.0)
        escapes = reaches_far(r0, a_spin, res["E_A"], res["L_A"], 0.0)
        results["rows"].append((r0, res["eff"], res["max_err"], arrives, escapes))
        note = "exist" if arrives and escapes else "NONE: local numbers only"
        print(
            f"  {r0:6.3f} | {res['E_A']:10.5f} {res['E_B']:10.5f} | "
            f"{100*res['eff']:7.2f}% | {res['dA_factor']:+10.5f} | {res['max_err']:9.2e} | {note}"
        )
    results["best_gain"] = (math.sqrt(2.0 / r_mb) - 1.0) / 2.0
    results["r_mb"] = r_mb
    print(f"\n  Largest gain at a = 0.998 with real orbits (r0 = r_mb): {100 * results['best_gain']:.2f}%")
    print(f"  Christodoulou maximum extractable mass (a -> 1): {100*(1 - 1/math.sqrt(2)):.4f}%")
    print(f"  Largest gain of this construction (a -> 1, r0 -> 1): {100*(math.sqrt(2)-1)/2:.4f}%")

    print("\n[4] Exact Bardeen Kerr D-Shaped Shadow Asymmetry (Equatorial Observer):")
    for a in [0.001, 0.70, 0.95, 0.998]:
        al, be = bardeen_shadow_eq(a)
        width = float(al.max() - al.min())
        height = float(2.0 * be.max())
        shift = float(0.5 * (al.max() + al.min()))
        print(
            f"  a/M = {a:5.3f}: alpha in [{al.min():+6.3f}, {al.max():+6.3f}], "
            f"width = {width:6.3f}, height = {height:6.3f}, centroid shift = {shift:+6.3f} M"
        )
        results[f"shadow_{a:g}"] = (float(al.min()), float(al.max()), height)
    return results


# ======================================================================
# Checks that can fail
# ======================================================================
PAGE_DRIVER = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : () => ({ addColorStop() {} }), set: (t, p, v) => (t[p] = v, true) });
const els = {};
const el = id => els[id] || (els[id] = { style: {}, dataset: {}, textContent: '', value: '', width: 600, height: 400,
  classList: { toggle() {} }, getContext: () => ctx, getBoundingClientRect: () => ({ width: 600, height: 400 }), addEventListener() {} });
const box = { window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0,
  document: { getElementById: el, querySelectorAll: () => [], documentElement: el('_root') } };
const end = src.lastIndexOf('})();');
const names = ['splitR0', 'paths', 'syncSpin', 'solvePenrose'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const out = JSON.parse(process.argv[2]).map(([a, r0]) => {
  x.splitR0 = r0; x.syncSpin(a);
  const res = x.solvePenrose(x.splitR0, a), p = x.paths;
  return { a, r0: x.splitR0, E_A: res.E_A, E_B: res.E_B, L0: res.L0, L_A: res.L_A, gain: el('valGain').textContent,
    parentFrom: p.parent[0][0], aEnd: p.a[p.a.length - 1][0] };
});
console.log(JSON.stringify(out));
"""


def check(r):
    for r0, eff, err, arrives, escapes in r["rows"]:
        assert abs(eff - (math.sqrt(2 / r0) - 1) / 2) < 1e-9 and err < 1e-9
        assert arrives == (r0 >= r["r_mb"]), (r0, arrives)
    assert r["rows"][-1][3] is False and r["rows"][-1][4] is False       # r0 = 1.07: neither orbit exists
    assert abs(r["best_gain"] - 0.1768) < 5e-4
    lo, hi, height = r["shadow_0.001"]
    assert abs(hi - 3 * math.sqrt(3)) < 0.01 and abs(height - 6 * math.sqrt(3)) < 0.01
    lo, hi, _ = r["shadow_0.998"]
    assert abs(lo + 2.11) < 0.02 and abs(hi - 7.0) < 0.02

    page_path = Path(__file__).resolve().parent.parent / "labs" / "kerr_ergosphere_viz.html"
    page = page_path.read_text()
    for gone in ("Doppler", "exceeds c", "1.1583</div>", "net gain!"):
        assert gone not in page, gone
    node = shutil.which("node")
    if not node:
        print("node not found: page code not run")
        return
    cases = [(0.99, 1.22), (0.99, 1.18), (0.8, 1.68), (0.9, 1.75), (0.998, 1.14), (0.5, 1.94)]
    got = json.loads(subprocess.run([node, "-e", PAGE_DRIVER, str(page_path), json.dumps(cases)],
                                    capture_output=True, text=True, check=True).stdout)
    for g in got:
        a, r0 = g["a"], g["r0"]
        want = exact_penrose_split(r0, a)
        assert abs(g["E_A"] - want["E_A"]) < 1e-9 and abs(g["E_B"] - want["E_B"]) < 1e-9, (a, r0)
        arrives = reaches_far(r0, a, 1.0, g["L0"], 1.0)
        escapes = reaches_far(r0, a, g["E_A"], g["L_A"], 0.0)
        # the drawn orbits go where the radial potential says they go
        assert (g["parentFrom"] > 5.5) == arrives and (g["aEnd"] > 5.5) == escapes, g
        assert g["gain"].startswith("+") == (arrives and escapes), g
    print({f"a={g['a']} r0={g['r0']:.2f}": g["gain"] for g in got})


if __name__ == "__main__":
    check(main())
    print("Lab #56 checks passed")

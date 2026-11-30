#!/usr/bin/env python3
"""
Lab #68 — Hodgkin-Huxley action potentials and cable spikes
============================================================
1. The 1952 Hodgkin-Huxley model (rate functions fitted to squid axon), at 6.3 C: threshold,
   refractory block, where repetitive firing starts under a current step, and the Hopf point of rest.
2. FitzHugh-Nagumo, a separate two-variable caricature: both Hopf points.
3. The Hodgkin-Huxley equations on a 1D cable: conduction speed (6.3 C and 18.5 C), speed against
   sqrt(diameter), head-on annihilation.
The page's own code is run in node and compared.
"""

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np


# =============================================================================
# 1. EXACT 1952 HODGKIN-HUXLEY 4-ODE MODEL (T = 6.3 C, V_rest ~ -65 mV)
# =============================================================================
C_M = 1.0       # uF / cm^2
G_NA = 120.0    # mS / cm^2
G_K = 36.0      # mS / cm^2
G_L = 0.3       # mS / cm^2
E_NA = 50.0     # mV
E_K = -77.0     # mV
E_L = -54.387   # mV


def _vtrap(x, y):
    # Safe x / (exp(x/y) - 1) avoiding 0/0 removable singularities
    if isinstance(x, np.ndarray):
        ratio = x / y
        return np.where(np.abs(ratio) < 1e-6, y * (1.0 - 0.5 * ratio), x / np.expm1(ratio))
    ratio = x / y
    if abs(ratio) < 1e-6:
        return y * (1.0 - 0.5 * ratio)
    return x / math.expm1(ratio)


def hh_rates(V):
    am = 0.1 * _vtrap(-(V + 40.0), 10.0)
    bm = 4.0 * np.exp(-(V + 65.0) / 18.0)
    ah = 0.07 * np.exp(-(V + 65.0) / 20.0)
    bh = 1.0 / (np.exp(-(V + 35.0) / 10.0) + 1.0)
    an = 0.01 * _vtrap(-(V + 55.0), 10.0)
    bn = 0.125 * np.exp(-(V + 65.0) / 80.0)
    return am, bm, ah, bh, an, bn


def hh_steady_state(V0=-65.0):
    am, bm, ah, bh, an, bn = hh_rates(V0)
    return np.array([V0, am / (am + bm), ah / (ah + bh), an / (an + bn)], dtype=float)


def hh_deriv(state, I_ext):
    V, m, h, n = state
    am, bm, ah, bh, an, bn = hh_rates(V)
    I_na = G_NA * (m ** 3) * h * (V - E_NA)
    I_k = G_K * (n ** 4) * (V - E_K)
    I_l = G_L * (V - E_L)
    dV = (I_ext - I_na - I_k - I_l) / C_M
    dm = am * (1.0 - m) - bm * m
    dh = ah * (1.0 - h) - bh * h
    dn = an * (1.0 - n) - bn * n
    return np.array([dV, dm, dh, dn], dtype=float)


def simulate_hh(I_func, T_ms=40.0, dt=0.01):
    steps = int(round(T_ms / dt))
    y = hh_steady_state(-65.0)
    ts = np.arange(steps + 1) * dt
    traj = np.zeros((steps + 1, 4), dtype=float)
    traj[0] = y
    for k in range(steps):
        t = k * dt
        k1 = hh_deriv(y, I_func(t))
        k2 = hh_deriv(y + 0.5 * dt * k1, I_func(t + 0.5 * dt))
        k3 = hh_deriv(y + 0.5 * dt * k2, I_func(t + 0.5 * dt))
        k4 = hh_deriv(y + dt * k3, I_func(t + dt))
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        traj[k + 1] = y
    return ts, traj


def count_spikes(ts, V, thresh=0.0):
    peaks = []
    for i in range(1, len(V) - 1):
        if V[i] > thresh and V[i] >= V[i - 1] and V[i] > V[i + 1]:
            peaks.append(float(ts[i]))
    return peaks


def verify_hodgkin_huxley():
    print("=" * 78)
    print("[1] 1952 HODGKIN-HUXLEY MODEL (THRESHOLD, REFRACTORY, ONSET OF REPEATED FIRING)")
    print("=" * 78)

    # (A) All-or-None Threshold Test (1.0 ms pulse starting at t = 5.0 ms)
    _, tr_sub = simulate_hh(lambda t: 6.0 if 5.0 <= t <= 6.0 else 0.0, T_ms=25.0)
    _, tr_sup = simulate_hh(lambda t: 7.5 if 5.0 <= t <= 6.0 else 0.0, T_ms=25.0)
    v_sub = float(np.max(tr_sub[:, 0]))
    v_sup = float(np.max(tr_sup[:, 0]))
    v_min = float(np.min(tr_sup[:, 0]))
    g_na_peak = float(np.max(G_NA * (tr_sup[:, 1] ** 3) * tr_sup[:, 2]))
    g_k_peak = float(np.max(G_K * (tr_sup[:, 3] ** 4)))

    print(f"  All-or-None Threshold (1 ms pulse):")
    print(f"    Sub-threshold  I = 6.0 uA/cm^2 -> V_peak = {v_sub:+6.2f} mV (decays back to -65 mV)")
    print(f"    Supra-threshold I = 7.5 uA/cm^2 -> V_peak = {v_sup:+6.2f} mV, undershoot = {v_min:+6.2f} mV (swing = {v_sup - v_min:.1f} mV!)")
    print(f"    Peak conductances: g_Na = {g_na_peak:.1f} mS/cm^2, g_K = {g_k_peak:.1f} mS/cm^2")
    assert v_sub < -50.0 and v_sup > 30.0 and v_min < -72.0

    # (B) Absolute Refractory Period (Paired 1 ms pulses of 12 uA/cm^2)
    ts_r1, tr_r1 = simulate_hh(lambda t: 12.0 if (5.0 <= t <= 6.0 or 10.0 <= t <= 11.0) else 0.0, T_ms=35.0)
    ts_r2, tr_r2 = simulate_hh(lambda t: 12.0 if (5.0 <= t <= 6.0 or 23.0 <= t <= 24.0) else 0.0, T_ms=40.0)
    sp_r1 = count_spikes(ts_r1, tr_r1[:, 0])
    sp_r2 = count_spikes(ts_r2, tr_r2[:, 0])
    print(f"  Refractory Period (paired 12 uA/cm^2 pulses):")
    print(f"    dt =  5 ms -> {len(sp_r1)} spike  (2nd pulse BLOCKED by Na+ h-gate inactivation!)")
    print(f"    dt = 18 ms -> {len(sp_r2)} spikes (full recovery: t = {sp_r2[0]:.2f}, {sp_r2[1]:.2f} ms)")
    assert len(sp_r1) == 1 and len(sp_r2) == 2

    # (C) Type-II Tonic Firing f-I Curve (Discontinuous Hopf jump!)
    print("  Type-II f-I Curve (sustained DC drive):")
    f_low, f_mid, f_hi = 0.0, 0.0, 0.0
    for I_dc in [5.0, 10.0, 15.0, 25.0]:
        ts_dc, tr_dc = simulate_hh(lambda t, val=I_dc: val, T_ms=120.0)
        pks = [t for t in count_spikes(ts_dc, tr_dc[:, 0]) if t >= 30.0]
        freq = 1000.0 / float(np.mean(np.diff(pks))) if len(pks) >= 2 else 0.0
        print(f"    I_DC = {I_dc:4.1f} uA/cm^2 -> {freq:6.1f} Hz ({len(pks)} steady spikes)")
        if I_dc == 5.0:
            f_low = freq
        elif I_dc == 10.0:
            f_mid = freq
        elif I_dc == 25.0:
            f_hi = freq
    assert f_low == 0.0 and f_mid > 50.0 and f_hi > f_mid

    # Where does a held current step first give repeated firing?
    def train_rate(current):
        ts_s, tr_s = simulate_hh(lambda t, v=current: v if t >= 4.0 else 0.0, T_ms=400.0, dt=0.02)
        late = [t for t in count_spikes(ts_s, tr_s[:, 0]) if t >= 100.0]
        return 1000.0 / float(np.mean(np.diff(late))) if len(late) >= 10 else 0.0

    lo, hi = 5.0, 10.0
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if train_rate(mid) > 0 else (mid, hi)
    onset, onset_rate = hi, train_rate(hi)

    # Where does the resting state lose stability? Largest real part of the Jacobian's eigenvalues.
    def growth(current):
        a_v, b_v = -66.0, -50.0  # resting voltage: solve the steady-state current balance
        for _ in range(60):
            v = 0.5 * (a_v + b_v)
            if hh_deriv(hh_steady_state(v), current)[0] > 0:
                a_v = v
            else:
                b_v = v
        y = hh_steady_state(v)
        J = np.zeros((4, 4))
        for j in range(4):
            d = np.zeros(4)
            d[j] = 1e-6
            J[:, j] = (hh_deriv(y + d, current) - hh_deriv(y - d, current)) / 2e-6
        return float(np.max(np.linalg.eigvals(J).real))

    lo, hi = 7.0, 13.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if growth(mid) > 0 else (mid, hi)
    hopf = hi
    print(f"  Repeated firing after a held current step starts near I = {onset:.2f}, at {onset_rate:.1f} Hz (not from 0 Hz)")
    print(f"  The resting state itself becomes unstable at I = {hopf:.2f} (Hopf point)")
    assert 6.0 < onset < 6.6 and 45.0 < onset_rate < 60.0 and 9.5 < hopf < 10.1
    return {"v_sup": v_sup, "v_min": v_min, "f_mid": f_mid, "f_hi": f_hi, "onset": onset, "hopf": hopf}


# =============================================================================
# 2. FITZHUGH-NAGUMO (FHN) 2D PHASE PLANE & EXACT HOPF BIFURCATION
# =============================================================================
def verify_fhn_hopf():
    print("\n" + "=" * 78)
    print("[2] FITZHUGH-NAGUMO 2D REDUCTION: EXACT HOPF BIFURCATION ANALYSIS")
    print("=" * 78)
    a, b, tau = 0.7, 0.8, 12.5
    # Exact Hopf condition: tr(J) = (1 - v*^2) - b/tau = 0  =>  v*_H = -sqrt(1 - b/tau)
    v_hopf = -math.sqrt(1.0 - b / tau)
    w_hopf = (v_hopf + a) / b
    I_hopf = w_hopf - (v_hopf - (v_hopf ** 3) / 3.0)

    def sim_fhn(I_val, T=220.0, dt=0.05):
        v, w = -1.0, -0.5
        vs = []
        steps = int(T / dt)
        for k in range(steps):
            dv = v - (v ** 3) / 3.0 - w + I_val
            dw = (v + a - b * w) / tau
            v += dt * dv
            w += dt * dw
            if k > steps // 2:
                vs.append(v)
        return max(vs) - min(vs)

    amp_sub = sim_fhn(0.20)
    amp_sup = sim_fhn(0.50)
    print(f"  Analytical Hopf threshold: v*_H = {v_hopf:.4f}, I_Hopf = {I_hopf:.4f}")
    print(f"  Steady oscillation amplitude: I = 0.20 (sub-Hopf) -> {amp_sub:.4f}  |  I = 0.50 (limit cycle) -> {amp_sup:.3f}")
    assert amp_sub < 0.02 and amp_sup > 3.2

    # Second Hopf point: the same condition with v* = +sqrt(1 - b/tau)
    v_up = -v_hopf
    I_block = (v_up + a) / b - (v_up - v_up ** 3 / 3.0)
    amp_115, amp_150 = sim_fhn(1.15), sim_fhn(1.50, T=600.0)
    print(f"  Second Hopf point I = {I_block:.4f}: amplitude {amp_115:.2f} at I = 1.15, {amp_150:.4f} at I = 1.50 (block)")
    assert 1.41 < I_block < 1.43 and amp_115 > 3.0 and amp_150 < 0.02
    return {"I_hopf": I_hopf, "I_block": I_block, "amp_sup": amp_sup}


# =============================================================================
# 3. 1D ACTIVE HODGKIN-HUXLEY AXONAL CABLE PDE (SPEED & HEAD-ON ANNIHILATION!)
# =============================================================================
def run_hh_cable(stim_both_ends=False, T_ms=14.0, D=0.336, phi=1.0):
    # Squid giant axon (radius a = 0.0238 cm, R_i = 35.4 ohm*cm => D = a / (2 R_i C_m) = 0.336 cm^2/ms)
    # Using dx = 0.05 cm (L = 6.0 cm across N = 120 nodes) and dt = 0.002 ms (CFL: D*dt/dx^2 = 0.269 < 0.5!)
    N = 120
    dx = 0.05       # cm
    # D in cm^2/ms (0.336 for the squid giant axon); phi multiplies all gate rates (temperature)
    dt = 0.002      # ms
    steps = int(round(T_ms / dt))

    ss = hh_steady_state(-65.0)
    V = np.full(N, ss[0], dtype=float)
    m = np.full(N, ss[1], dtype=float)
    h = np.full(N, ss[2], dtype=float)
    n = np.full(N, ss[3], dtype=float)

    t_pass_30 = None
    t_pass_90 = None
    mid_max = -100.0
    end_max_late = -100.0

    for k in range(steps):
        t = k * dt
        # Zero-flux Neumann boundaries
        lap = np.zeros(N, dtype=float)
        lap[1:-1] = (V[2:] - 2.0 * V[1:-1] + V[:-2]) / (dx * dx)
        lap[0] = (V[1] - V[0]) / (dx * dx)
        lap[-1] = (V[-2] - V[-1]) / (dx * dx)

        I_ext = np.zeros(N, dtype=float)
        if 0.5 <= t <= 1.5:
            I_ext[:4] = 120.0
            if stim_both_ends:
                I_ext[-4:] = 120.0

        am, bm, ah, bh, an, bn = hh_rates(V)
        I_ion = G_NA * (m ** 3) * h * (V - E_NA) + G_K * (n ** 4) * (V - E_K) + G_L * (V - E_L)
        V = V + dt * (D * lap + (I_ext - I_ion) / C_M)
        m = m + dt * phi * (am * (1.0 - m) - bm * m)
        h = h + dt * phi * (ah * (1.0 - h) - bh * h)
        n = n + dt * phi * (an * (1.0 - n) - bn * n)

        if t_pass_30 is None and V[30] > 0.0:
            t_pass_30 = t
        if t_pass_90 is None and V[90] > 0.0:
            t_pass_90 = t
        if V[60] > mid_max:
            mid_max = float(V[60])
        if t > 7.5:
            end_max_late = max(end_max_late, float(np.max(V)))

    return t_pass_30, t_pass_90, mid_max, end_max_late, dx


def verify_axonal_cable():
    print("\n" + "=" * 78)
    print("[3] HODGKIN-HUXLEY CABLE (SPEED AND ANNIHILATION)")
    print("=" * 78)
    t30, t90, mid_max, _, dx = run_hh_cable(stim_both_ends=False, T_ms=14.0)
    assert t30 is not None and t90 is not None and t90 > t30
    dist_cm = (90 - 30) * dx
    vel_cm_ms = dist_cm / (t90 - t30)
    vel_m_s = vel_cm_ms * 10.0  # 1 cm/ms = 10 m/s
    print(f"  Single Traveling Spike across 3.0 cm of squid giant axon:")
    print(f"    Node 30 crossed 0 mV at t = {t30:.3f} ms  |  Node 90 at t = {t90:.3f} ms")
    print(f"    Conduction velocity = {vel_m_s:.2f} m/s at T = 6.3 C  ")
    print(f"    Mid-axon peak V = {mid_max:+.2f} mV (zero attenuation!)")
    assert 10.0 <= vel_m_s <= 16.0 and mid_max > 25.0

    speed = {}
    for label, D, phi in [("18.5 C", 0.336, 3.0 ** 1.22), ("D = 0.14", 0.14, 1.0), ("D = 0.50", 0.50, 1.0)]:
        a30, a90, _, _, _ = run_hh_cable(T_ms=14.0, D=D, phi=phi)
        speed[label] = (90 - 30) * dx / (a90 - a30) * 10.0
        print(f"  {label:9s}: {speed[label]:.2f} m/s")
    assert 17.0 < speed["18.5 C"] < 20.5
    for D in [0.14, 0.50]:
        assert abs(speed[f"D = {D:.2f}"] / (vel_m_s * math.sqrt(D / 0.336)) - 1.0) < 0.03  # speed ~ sqrt(D)

    # Head-on collision annihilation test!
    _, _, coll_mid, post_coll_max, _ = run_hh_cable(stim_both_ends=True, T_ms=12.0)
    print(f"  Head-On Collision Test (two spikes launched from x=0 & x=6 cm):")
    print(f"    Midpoint collision peak V = {coll_mid:+.2f} mV  -->  Post-collision max V (t > 7.5 ms) = {post_coll_max:+.2f} mV (ANNIHILATED!)")
    assert coll_mid > 25.0 and post_coll_max < -50.0, f"Spikes did not annihilate: post_coll_max={post_coll_max}"
    return {"vel_m_s": vel_m_s, "post_coll_max": post_coll_max}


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
const names = ['hhMode', 'runHHSim', 'fhnFixedPoint', 'fhnPointFromClick', 'drawFHN', 'resetCable', 'fireCable', 'stepCable', 'measuredVel', 'drawCable', 'travel'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const out = {};
el('slHhI').value = '7.5'; x.hhMode = 'single'; let r = x.runHHSim(); out.hh = [Math.max(...r.Vs), Math.min(...r.Vs)];
const run = () => { for (let i = 0; i < 220; i++) x.stepCable(18); x.drawCable(); return x.measuredVel; };
x.resetCable(); x.fireCable(true, false); out.left = run(); out.leftText = el('valCableVel').textContent;
x.resetCable(); x.fireCable(false, true); out.right = run();
x.resetCable(); x.fireCable(true, true); out.collide = run(); out.collideText = el('valCableVel').textContent;
el('slFhnI').value = '1.50'; x.drawFHN(); out.badge150 = el('fhnBadge').textContent;
el('slFhnI').value = '1.15'; x.drawFHN(); out.badge115 = el('fhnBadge').textContent;
// a click at the pixel of (v, w) = (1, 0) on a 600 x 345 plot
out.click = x.fhnPointFromClick(40 + (3.4 / 4.8) * 544, 16 + (2.5 / 3.7) * 303, 600, 345);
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


def verify_page(hh, fhn, cable):
    print("\n" + "=" * 78)
    print("[4] THE PAGE'S OWN CODE")
    print("=" * 78)
    html, page = run_page("hodgkin_huxley_viz.html")
    for gone in ["Tonic 68 Hz", "(1.15)", "measuredVel = 12.3", "Passive Exponential", "Exact RK4"]:
        assert gone not in html, gone
    assert 'id="labAbout"' in html and "6.3 μA/cm²" in html and "9.8 μA/cm²" in html and "1.419" in html
    assert f"{hh['onset']:.1f}" == "6.3" and f"{hh['hopf']:.1f}" == "9.8" and f"{fhn['I_block']:.3f}" == "1.419"
    if page is None:
        return
    assert abs(page["hh"][0] - hh["v_sup"]) < 0.5 and abs(page["hh"][1] - hh["v_min"]) < 0.5
    assert abs(page["left"] - cable["vel_m_s"]) < 0.3 and abs(page["right"] - page["left"]) < 0.3
    assert page["collide"] is None and page["collideText"] == "—"  # no speed from two spikes
    assert "BLOCK" in page["badge150"] and "OSCILLATION" in page["badge115"]
    assert abs(page["click"][0] - 1.0) < 1e-9 and abs(page["click"][1]) < 1e-9
    print(f"  page: AP {page['hh'][0]:+.1f} mV; speed {page['left']:.2f} / {page['right']:.2f} m/s (left / right), "
          f"none for a collision; block shown at I = 1.50")


def main():
    hh = verify_hodgkin_huxley()
    fhn = verify_fhn_hopf()
    cable = verify_axonal_cable()
    verify_page(hh, fhn, cable)
    print("\n" + "=" * 78)
    print("ALL LAB #68 HODGKIN-HUXLEY, FHN HOPF & AXONAL CABLE CHECKS PASSED")
    print("=" * 78)


if __name__ == "__main__":
    main()

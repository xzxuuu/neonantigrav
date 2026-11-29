import json
import math
import numpy as np

# ============================================================
# 1. 2D PSEUDO-SPECTRAL NAVIER-STOKES: TWO LIKE-SIGNED VORTICES (64x64 FFT)
#    dw/dt + u . grad(w) = nu * lap(w),  lap(psi) = -w,  u = (dpsi/dy, -dpsi/dx)
#    At t = 5.6 the pair is still merging (two maxima of vorticity); continued, one
#    maximum remains by t = 12.6. The mean wavenumber <k> falls a little. This is a
#    separate run: the lab page moves point vortices and does not solve this equation.
# ============================================================
N = 64
L = 2.0 * math.pi
xs = np.linspace(0, L, N, endpoint=False)
X, Y = np.meshgrid(xs, xs)
kx = np.fft.fftfreq(N, d=L / N) * 2.0 * math.pi
ky = np.fft.fftfreq(N, d=L / N) * 2.0 * math.pi
KX, KY = np.meshgrid(kx, ky)
K2 = KX * KX + KY * KY
K2_safe = np.where(K2 == 0, 1.0, K2)
K_mag = np.sqrt(K2)
# 2/3 dealiasing mask
kmax = (N // 3) * (2.0 * math.pi / L)
dealias = (np.abs(KX) < kmax) & (np.abs(KY) < kmax)

# Two same-sign Gaussian vortices separated by d = 1.56, close enough to merge
cx, cy = math.pi, math.pi
r1_sq = (X - (cx - 0.78)) ** 2 + (Y - cy) ** 2
r2_sq = (X - (cx + 0.78)) ** 2 + (Y - cy) ** 2
w = 6.0 * np.exp(-r1_sq / 0.22) + 6.0 * np.exp(-r2_sq / 0.22)
w -= np.mean(w)  # zero net circulation in periodic box

nu = 0.0025
dt = 0.02

def ns_rhs(w_hat):
    psi_hat = w_hat / K2_safe
    psi_hat[0, 0] = 0.0
    u = np.fft.ifft2(1j * KY * psi_hat).real
    v = np.fft.ifft2(-1j * KX * psi_hat).real
    wx = np.fft.ifft2(1j * KX * w_hat).real
    wy = np.fft.ifft2(1j * KY * w_hat).real
    adv = u * wx + v * wy
    adv_hat = np.fft.fft2(adv) * dealias
    return -adv_hat - nu * K2 * w_hat

def fluid_diagnostics(w_hat):
    psi_hat = w_hat / K2_safe
    psi_hat[0, 0] = 0.0
    u_hat = 1j * KY * psi_hat
    v_hat = -1j * KX * psi_hat
    E_spec = 0.5 * (np.abs(u_hat) ** 2 + np.abs(v_hat) ** 2) / (N ** 4)
    E = float(np.sum(E_spec))
    Z = 0.5 * float(np.sum(np.abs(w_hat) ** 2) / (N ** 4))  # enstrophy
    k_mean = float(np.sum(K_mag * E_spec) / max(E, 1e-12))
    return E, Z, k_mean

w_hat = np.fft.fft2(w)
E_init, Z_init, k_init = fluid_diagnostics(w_hat)
for _ in range(280):
    k1 = ns_rhs(w_hat)
    k2 = ns_rhs(w_hat + 0.5 * dt * k1)
    k3 = ns_rhs(w_hat + 0.5 * dt * k2)
    k4 = ns_rhs(w_hat + dt * k3)
    w_hat += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

E_fin, Z_fin, k_fin = fluid_diagnostics(w_hat)
w_fin = np.fft.ifft2(w_hat).real
# Vorticity at the midpoint, which starts in the gap between the two
w_center_init = float(w[N // 2, N // 2])
w_center_fin = float(w_fin[N // 2, N // 2])

# ============================================================
# 2. DOUBLE PENDULUM (configuration space is a torus; equations exact, paths numerical)
#    m1 = m2 = l1 = l2 = 1, g = 9.81
# ============================================================
g_acc = 9.81

def dp_deriv(s):
    t1, t2, w1, w2 = s
    d = t1 - t2
    cd, sd = math.cos(d), math.sin(d)
    den = 2.0 - cd * cd
    a1 = (-g_acc * (2.0 * math.sin(t1) - math.sin(t2) * cd)
          - sd * (w2 * w2 + w1 * w1 * cd)) / den
    a2 = (sd * (2.0 * w1 * w1 + 2.0 * g_acc * math.cos(t1) + w2 * w2 * cd)) / den
    return np.array([w1, w2, a1, a2])

def dp_energy(s):
    t1, t2, w1, w2 = s
    T = w1 * w1 + 0.5 * w2 * w2 + w1 * w2 * math.cos(t1 - t2)
    V = -g_acc * (2.0 * math.cos(t1) + math.cos(t2))
    return T + V

def run_dp_twins(th1_0, th2_0, T_tot=14.0, dt=0.005):
    sA = np.array([th1_0, th2_0, 0.0, 0.0], dtype=np.float64)
    sB = np.array([th1_0 + 0.001, th2_0, 0.0, 0.0], dtype=np.float64)
    E0 = dp_energy(sA)
    max_dE = 0.0
    div_time = None
    max_sep = 0.0
    steps = int(T_tot / dt)
    for k in range(1, steps + 1):
        for s in (sA, sB):
            k1 = dp_deriv(s)
            k2 = dp_deriv(s + 0.5 * dt * k1)
            k3 = dp_deriv(s + 0.5 * dt * k2)
            k4 = dp_deriv(s + dt * k3)
            s += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        max_dE = max(max_dE, abs(dp_energy(sA) - E0))
        sep = math.hypot(sA[0] - sB[0], sA[1] - sB[1])
        if sep > max_sep:
            max_sep = sep
        if div_time is None and sep > 1.0:
            div_time = round(k * dt, 3)
    return round(max_dE, 9), round(max_sep, 4), div_time

e_reg, sep_reg, t_reg = run_dp_twins(0.25, 0.25)
e_cha, sep_cha, t_cha = run_dp_twins(2.25, 2.40)

print(json.dumps({
    "navier_stokes_vortex_merger": {
        "center_vorticity_before_merge": round(w_center_init, 3),
        "center_vorticity_at_t_5_6": round(w_center_fin, 3),
        "mean_k_before": round(k_init, 4),
        "mean_k_at_t_5_6": round(k_fin, 4),
        "energy_retained_pct": round(100.0 * E_fin / E_init, 2),
        "enstrophy_dissipated_pct": round(100.0 * (1.0 - Z_fin / Z_init), 2)
    },
    "double_pendulum_low_energy_regular": {"max_dE": e_reg, "max_twin_sep_rad": sep_reg, "div_time_s": t_reg},
    "double_pendulum_high_energy_chaos": {"max_dE": e_cha, "max_twin_sep_rad": sep_cha, "div_time_s": t_cha}
}, indent=2))

# ============================================================
# Checks that can fail
# ============================================================
import shutil
import subprocess
from pathlib import Path


def vorticity_maxima(field):
    """Separate peaks above half the largest vorticity."""
    top = field > 0.5 * field.max()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx or dy:
                top &= field >= np.roll(np.roll(field, dy, 0), dx, 1)
    return int(top.sum())


assert vorticity_maxima(w_fin) == 2                       # not yet merged when the run stops
w_late = w_hat.copy()
for _ in range(350):                                      # on to t = 12.6
    k1 = ns_rhs(w_late)
    k2 = ns_rhs(w_late + 0.5 * dt * k1)
    k3 = ns_rhs(w_late + 0.5 * dt * k2)
    k4 = ns_rhs(w_late + dt * k3)
    w_late += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
assert vorticity_maxima(np.fft.ifft2(w_late).real) == 1
assert E_fin < E_init and Z_fin < Z_init and k_fin < k_init
assert np.fft.ifft2(w_hat).real.max() < w.max()           # the peak falls
assert abs(w_center_fin / w_center_init - 6) < 0.5 and abs(1 - w_fin.max() / w.max() - 0.27) < 0.02
assert abs(E_fin / E_init - 0.93) < 0.01
assert t_reg is None and abs(t_cha - 8.82) < 0.05 and e_cha < 1e-3

page = (Path(__file__).resolve().parent.parent / "labs" / "vortex_pendulum_viz.html").read_text()
if shutil.which("node"):
    cut = lambda a, b: page[page.index(a):page.index(b)]
    rng = np.random.default_rng(1)
    states = rng.uniform(-3, 3, size=(20, 4)).tolist()
    js = "\n".join([
        "const document = { querySelectorAll: () => [], getElementById: () => ({}) };",
        "let seed = 11; Math.random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;",
        cut("let vortices = [];", "const vortCanvas"),
        "const STATES = " + json.dumps(states) + ";",
        r"""
        const out = { deriv: STATES.map(q => dpDeriv(...q)), vort: {} };
        for (const mode of ['merge', 'dipole', 'quad']) {
          initVortices(mode);
          const I0 = angularImpulse(vortices), seen = [];
          for (let f = 1; f <= 3600; f++) {
            stepFluid(0.026);
            if (f % 300 === 0) seen.push(mode === 'merge' ? clusterDistance(vortices)
              : mode === 'dipole' ? pairSpacing(vortices) : Math.max(...vortices.map(v => Math.hypot(v.x, v.y))));
          }
          out.vort[mode] = { seen, drift: Math.abs(angularImpulse(vortices) - I0) };
        }
        // tracers: one page step against the same tracers taken in 200 small steps
        initVortices('dipole');
        const v0 = vortices.map(v => ({ ...v })), t0 = tracers.map(p => ({ ...p }));
        for (let f = 0; f < 20; f++) stepFluid(0.026);
        const coarse = tracers.map(p => [p.x, p.y]);
        vortices = v0; tracers = t0;
        for (let f = 0; f < 4000; f++) stepFluid(0.00013);
        const err = tracers.map((p, i) => Math.hypot(wrapX(p.x - coarse[i][0]), p.y - coarse[i][1])).sort((a, b) => a - b);
        out.tracerMedianError = err[err.length >> 1];
        out.dp = {};
        for (const mode of ['chaos', 'reg']) {
          initDP(mode);
          while (dpT < 14) stepPendulums();
          out.dp[mode] = { split: dpSplit, drift: Math.abs(dpEnergy(dpA) - dpE0) };
        }
        console.log(JSON.stringify(out));
        """])
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    for q, mine in zip(states, got["deriv"]):
        assert np.allclose(dp_deriv(np.array(q)), mine, rtol=1e-9)
    v = got["vort"]
    assert 1.0 < min(v["merge"]["seen"]) and max(v["merge"]["seen"]) < 1.07 and v["merge"]["drift"] < 1e-3
    assert max(abs(x - 0.68) for x in v["dipole"]["seen"]) < 1e-3
    assert max(v["quad"]["seen"]) < 0.85 and v["quad"]["drift"] < 1e-4
    assert got["tracerMedianError"] < 0.04
    assert abs(got["dp"]["chaos"]["split"] - 8.77) < 0.1 and got["dp"]["chaos"]["drift"] < 1e-3
    assert got["dp"]["reg"]["split"] is None
    print(json.dumps({"page_vortices": {k: {"first": round(x["seen"][0], 3), "last": round(x["seen"][-1], 3),
                                            "impulse_drift": x["drift"]} for k, x in v.items()},
                      "page_tracer_median_error_20_dipole_steps": round(got["tracerMedianError"], 4),
                      "page_pendulum": got["dp"]}))
else:
    print("node not found: page code not run")

print("Lab #30 checks passed")

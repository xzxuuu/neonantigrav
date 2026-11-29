import json
import math
import numpy as np

# ============================================================
# 1. EXACT 2D MAXWELL'S EQUATIONS (TM_z YEE-GRID FDTD)
#    dHx/dt = -dEz/dy,  dHy/dt = +dEz/dx,  eps*dEz/dt = dHy/dx - dHx/dy
#    Verify: (a) Energy conservation U = 0.5 * sum(eps*Ez^2 + Hx^2 + Hy^2)
#            (b) Wave speed c_vacuum = 1.0 vs c_dielectric (eps=4) = 0.50
# ============================================================
N = 96
S = 0.5  # Courant number c*dt/dx <= 1/sqrt(2) = 0.7071

def run_fdtd_energy_check(steps=160):
    Ez = np.zeros((N, N), dtype=np.float64)
    Hx = np.zeros((N, N), dtype=np.float64)
    Hy = np.zeros((N, N), dtype=np.float64)
    eps = np.ones((N, N), dtype=np.float64)
    # Place a dielectric disk (n = 2 => eps = 4) inside the PEC cavity
    yy, xx = np.mgrid[0:N, 0:N]
    eps[(xx - N//2)**2 + (yy - N//2)**2 < 14**2] = 4.0

    # Smooth Gaussian initial pulse in Ez (no source injection -> strict energy conservation!)
    Ez = np.exp(-((xx - 30)**2 + (yy - N//2)**2) / 16.0)
    Ez[0, :] = Ez[-1, :] = Ez[:, 0] = Ez[:, -1] = 0.0

    energies = []
    for _ in range(steps):
        # Leapfrog H update (half-step ahead)
        Hx[:-1, :] -= S * (Ez[1:, :] - Ez[:-1, :])
        Hy[:, :-1] += S * (Ez[:, 1:] - Ez[:, :-1])
        # Compute symplectic staggered energy (exact conserved discrete Poynting invariant!)
        # Note: exact conserved energy uses H^{n-1/2} * H^{n+1/2}, or measure Ez^2 + H^2 average
        Ez_old = Ez.copy()
        Ez[1:-1, 1:-1] += (S / eps[1:-1, 1:-1]) * (
            (Hy[1:-1, 1:-1] - Hy[1:-1, :-2]) - (Hx[1:-1, 1:-1] - Hx[:-2, 1:-1])
        )
        # Symplectic discrete energy: 0.5 * (eps * Ez_old * Ez_new + Hx^2 + Hy^2)
        U = 0.5 * float(np.sum(eps * Ez_old * Ez) + np.sum(Hx * Hx) + np.sum(Hy * Hy))
        energies.append(U)
    E0 = energies[0]
    rel_drift = max(abs(u - E0) / E0 for u in energies)
    return E0, rel_drift

E0, rel_drift = run_fdtd_energy_check(180)

# Measure wave speed in vacuum (eps=1) vs glass (eps=4, n=2) via 1D wave pulse peak tracking
def measure_speed(eps_val):
    L = 160
    Ez = np.zeros(L)
    Hy = np.zeros(L)
    x = np.arange(L)
    Ez = np.exp(-((x - 40.0) ** 2) / 12.0)
    # Traveling right-going wave: Hy = -sqrt(eps) * Ez
    Hy = -math.sqrt(eps_val) * np.exp(-((x + 0.5 - 40.0) ** 2) / 12.0)
    t_steps = 80
    for _ in range(t_steps):
        Hy[:-1] += (S / 1.0) * (Ez[1:] - Ez[:-1])
        Ez[1:-1] += (S / eps_val) * (Hy[1:-1] - Hy[:-2])
    # Center of mass of Ez^2
    x_final = float(np.sum(x * Ez * Ez) / np.sum(Ez * Ez))
    return (x_final - 40.0) / (t_steps * S)

c_vac = measure_speed(1.0)
c_glass = measure_speed(4.0)

# ============================================================
# 2. EXACT OPTICAL VORTEX (ORBITAL ANGULAR MOMENTUM LIGHT BEAM ⊙)
#    E(r, theta) = (r / w)^|l| * exp(-r^2 / w^2) * exp(i * l * theta)
#    Verify exact OAM-to-Energy ratio: L_z / U = l / omega  (l*hbar per photon!)
# ============================================================
w0 = 1.0
g = np.linspace(-4.5, 4.5, 240)
dx = g[1] - g[0]
X, Y = np.meshgrid(g, g)
R = np.hypot(X, Y)
TH = np.arctan2(Y, X)

oam_checks = []
for ell in [0, 1, 2, 3]:
    E = ((R / w0) ** abs(ell)) * np.exp(-(R * R) / (w0 * w0)) * np.exp(1j * ell * TH)
    # Angular momentum operator L_z = -i (x d/dy - y d/dx)
    dEy, dEx = np.gradient(E, dx, dx)
    Lz_E = -1j * (X * dEy - Y * dEx)
    ratio = float(np.real(np.sum(np.conj(E) * Lz_E) / np.sum(np.conj(E) * E)))
    center_intensity = float(abs(E[120, 120]) ** 2 / np.max(np.abs(E) ** 2))
    oam_checks.append({
        "topological_charge_ell": ell,
        "measured_OAM_per_photon_hbar": round(ratio, 5),
        "center_intensity_ratio": round(center_intensity, 6)
    })

print(json.dumps({
    "maxwell_symplectic_energy_E0": round(E0, 5),
    "maxwell_relative_energy_drift_180_steps": rel_drift,
    "measured_c_vacuum": round(c_vac, 5),
    "measured_c_glass_n2": round(c_glass, 5),
    "refractive_index_ratio": round(c_vac / c_glass, 5),
    "optical_vortex_OAM_per_photon": oam_checks
}, indent=2))

# ============================================================
# 3. THE PAGE'S OWN SOLVER (84x84, damped edge), parameters read from the page
# ============================================================
import re
from pathlib import Path

page = (Path(__file__).resolve().parent.parent / "labs" / "maxwell_vortex_viz.html").read_text()
def num(name):
    return float(re.search(name + r" = ([0-9.]+)", page).group(1))
OM, OMW, DR, RR, M = num("const OMEGA"), num("const OMEGA_WGM"), num("const DISK_R"), int(num("RING_R")), 84
yy, xx = np.mgrid[0:M, 0:M]
edge = np.minimum.reduce([xx, yy, M - 1 - xx, M - 1 - yy])
damp = np.where(edge < 7, 1.0 - 0.055 * ((7 - edge) / 7.0) ** 2, 1.0)
radius = np.hypot(xx - M // 2, yy - M // 2)

def solve(steps, source, inv_eps=1.0, wall=None, watch=None):
    ez, hx, hy = (np.zeros((M, M)) for _ in range(3))
    inv = np.broadcast_to(inv_eps, (M, M))
    for t in range(1, steps + 1):
        hx[:-1, :-1] = damp[:-1, :-1] * (hx[:-1, :-1] - S * (ez[1:, :-1] - ez[:-1, :-1]))
        hy[:-1, :-1] = damp[:-1, :-1] * (hy[:-1, :-1] + S * (ez[:-1, 1:] - ez[:-1, :-1]))
        curl = (hy[1:-1, 1:-1] - hy[1:-1, :-2]) - (hx[1:-1, 1:-1] - hx[:-2, 1:-1])
        ez[1:-1, 1:-1] = damp[1:-1, 1:-1] * (ez[1:-1, 1:-1] + S * inv[1:-1, 1:-1] * curl)
        if wall is not None:
            ez[wall] = 0.0
        source(ez, t)
        if watch is not None:
            watch(ez, t)

# (a) spiral antennas: the wave on the measuring circle has azimuthal order l
th = 2 * np.pi * np.arange(64) / 64
ri = np.floor(M / 2 - RR * np.sin(th) + 0.5).astype(int)
ci = np.floor(M / 2 + RR * np.cos(th) + 0.5).astype(int)
for ell in range(4):
    def src(ez, t, ell=ell):
        for k in range(12):
            a = 2 * np.pi * k / 12
            ez[int(math.floor(42 - 5.2 * math.sin(a) + 0.5)), int(math.floor(42 + 5.2 * math.cos(a) + 0.5))] += 0.26 * math.sin(OM * t - ell * a)
    amp = np.zeros(64, complex)
    def watch(ez, t):
        amp[:] += 0.015 * (ez[ri, ci] * np.exp(1j * OM * t) - amp)
    solve(600, src, watch=watch)
    power = {m: abs(np.sum(amp * np.exp(-1j * m * th))) ** 2 for m in range(-8, 9)}
    best = max(power, key=power.get)
    share = power[best] / sum(power.values())
    # the square grid has fourfold symmetry, so whatever leaks goes to l +- 4, l +- 8
    family = sum(v for m, v in power.items() if (m - ell) % 4 == 0) / sum(power.values())
    print(f"spiral l={ell}: measured order {best}, share {share:.2f}, orders l mod 4: {family:.2f}")
    assert best == ell and share > 0.5 and family > 0.9

# (b) double slit: bright centre, dark near +-14 cells, bright again further out
wall = (np.zeros((M, M)) > 1)
wall[:, 30:32] = ~((np.abs(yy[:, 30:32] - 32) <= 3) | (np.abs(yy[:, 30:32] - 52) <= 3))
screen = np.zeros(M)
def plane(ez, t):
    ez[10:M - 10, 12] += 0.42 * math.sin(OM * t)
solve(2100, plane, wall=wall, watch=lambda ez, t: screen.__iadd__(ez[:, 70] ** 2) if t > 1200 else None)
centre, dark, side = screen[42], max(screen[42 - 14], screen[42 + 14]), min(screen[42 - 24 - 2:42 - 24 + 3].max(), screen[42 + 24 - 2:42 + 24 + 3].max())
print(f"slit screen: centre {centre:.1f}, dark {dark:.2f}, side {side:.1f}")
assert dark < 0.1 * centre and side > 5 * dark

# (c) whispering gallery: rim-hugging at the page's frequency, not at the old fixed 0.32
inv_disk = np.where(radius < DR, 0.21, 1.0)
def rim_share(omega):
    acc = [0.0, 0.0]
    def src(ez, t):
        ez[M // 2 - int(DR) - 1, M // 2] += math.sin(omega * t)
    def watch(ez, t):
        if t > 3300:
            acc[0] += float(np.sum(ez[(radius >= 12) & (radius < DR)] ** 2))
            acc[1] += float(np.sum(ez[radius < DR] ** 2))
    solve(3600, src, inv_eps=inv_disk, watch=watch)
    return acc[0] / acc[1]
on, off = rim_share(OMW), rim_share(0.32)
print(f"rim share of disk E^2: {on:.3f} at {OMW}, {off:.3f} at 0.32")
assert on > 0.9 and off < 0.85

# earlier results, now asserted
assert rel_drift < 1e-12, "closed lossless cavity conserves the staggered energy"
assert abs(c_vac / c_glass - 2.0) < 0.02
for row in oam_checks:  # the operator applied to exp(i l theta) returns l by construction: a grid check only
    assert abs(row["measured_OAM_per_photon_hbar"] - row["topological_charge_ell"]) < 0.01
assert "energy drift" not in page and "2.7×10" not in page, "the closed-cavity figure does not describe the page"
print("Lab #22 checks passed")

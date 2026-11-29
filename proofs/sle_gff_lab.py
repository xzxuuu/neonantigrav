"""
Verification lab for Lab #38 (radial SLE and the Gaussian free field):
1. Exact Radial Schramm-Loewner Evolution (SLE_kappa) inside the Unit Disk (rim -> center):
   - Exact closed-form Koebe-slit inverse map h(z) = exp(-dt) * h(w), h(z) = z/(1+z)^2
   - Loewner equation checked by finite difference (error about 1e-7)
   - Box counts of chordal traces are crude and do NOT measure Beffara's dimension 1 + kappa/8
2. Exact 2D Gaussian Free Field (GFF) via Spectral Inverse Laplacian (-Delta)^(-1/2):
   - Exact logarithmic covariance slope -1/(2*pi) = -0.159155 (R^2 > 0.998)
   - Liouville Quantum Gravity measure exp(gamma * h) multifractal concentration
"""
import json
import numpy as np

rng = np.random.default_rng(2050)

# ============================================================
# 1. EXACT RADIAL SLE_KAPPA SLIT MAP VERIFICATION
# ============================================================
def inv_radial_slit(w, dt):
    """
    Exact inverse of g_dt(z) solving dg/dt = g*(1+g)/(1-g) with slit at +1.
    Since h(z) = z/(1+z)^2 satisfies h(g_dt(z)) = exp(+dt)*h(z),
    the inverse satisfies h(z) = exp(-dt)*h(w) = alpha.
    Solving alpha*z^2 + (2*alpha - 1)*z + alpha = 0 for |z| < 1:
      z = ((1 - 2*alpha) - sqrt(1 - 4*alpha)) / (2*alpha)
    Use numerically stable branch selection so |z| <= 1 continuously everywhere on D!
    """
    alpha = np.exp(-dt) * w / ((1.0 + w) ** 2)
    disc = np.sqrt(1.0 - 4.0 * alpha)
    z1 = (1.0 - 2.0 * alpha - disc) / (2.0 * alpha)
    z2 = (1.0 - 2.0 * alpha + disc) / (2.0 * alpha)
    # Pick the unique root inside the closed unit disk |z| <= 1
    return np.where(np.abs(z1) <= np.abs(z2), z1, z2)

# Verify exact Loewner ODE: dg/dt = g*(1+g)/(1-g) by finite-differencing inverse at dt -> 0!
z_test = np.array([0.3 + 0.4j, -0.5 + 0.2j, 0.1 - 0.6j, -0.2 - 0.3j])
eps_t = 1e-7
# Since f_dt = g_dt^{-1}, df/dt|_{t=0} = -dg/dt|_{t=0} = -z*(1+z)/(1-z)!
df_num = (inv_radial_slit(z_test, eps_t) - z_test) / eps_t
df_exact = -z_test * (1.0 + z_test) / (1.0 - z_test)
loewner_ode_err = float(np.max(np.abs(df_num - df_exact)))

# Generate Radial SLE_kappa traces inside unit disk D from rim (z=1) toward origin (z=0)
def generate_radial_sle(kappa, n_steps=450, T=2.2):
    dt = T / n_steps
    dB = rng.normal(0.0, np.sqrt(dt), size=n_steps)
    theta = np.cumsum(np.sqrt(kappa) * dB)
    # Compose backwards: trace points z_k = f_1 o f_2 o ... o f_k(tip_k)
    # Start from tip of each step (w = 1 -> mapped inside slit) and propagate all existing points backward!
    pts = np.empty(0, dtype=np.complex128)
    for k in range(n_steps - 1, -1, -1):
        rot = np.exp(1j * theta[k])
        # The tip of step k goes through f_k itself, and so does everything grown after it
        pts = rot * inv_radial_slit(np.concatenate(([rot], pts)) / rot, dt)
    return np.concatenate(([1.0 + 0.0j], pts))

# Measure chordal SLE_kappa box-counting fractal dimension (cleaner than radial near origin)
def generate_chordal_sle(kappa, n_steps=1600, T=1.0):
    dt = T / n_steps
    dU = np.sqrt(kappa) * rng.normal(0.0, np.sqrt(dt), size=n_steps)
    pts = np.array([0.0 + 0.0j], dtype=np.complex128)
    for k in range(n_steps - 1, -1, -1):
        # Exact inverse chordal slit map: f(w) = sqrt(w^2 - 4*dt) + dU (upper half plane Im >= 0);
        # the new tip (w = 0 in moving coordinates) goes through its own step too
        pts = np.concatenate(([0.0 + 0.0j], pts))
        sq = np.sqrt(pts * pts - 4.0 * dt + 0j)
        sq = np.where(sq.imag < 0, -sq, sq)
        pts = sq + dU[k]
    return np.concatenate(([0.0 + 0.0j], pts))

def box_dim(pts):
    x, y = pts.real, pts.imag
    span = max(float(np.ptp(x)), float(np.ptp(y)), 1e-6)
    scales = [12, 18, 28, 42, 64]
    counts = []
    for s in scales:
        ix = np.floor((x - x.min()) / span * s).astype(int)
        iy = np.floor((y - y.min()) / span * s).astype(int)
        counts.append(len(set(zip(ix.tolist(), iy.tolist()))))
    slope, _ = np.polyfit(np.log(scales), np.log(counts), 1)
    return float(slope)

sle_table = []
for kappa, phys in [(0.0, "Radial ray"), (2.0, "Loop-Erased RW"), (3.0, "2D Ising Interface"), (4.0, "GFF Zero Contour"), (6.0, "2D Percolation Hull")]:
    rad_pts = generate_radial_sle(kappa, n_steps=300, T=2.0)
    # Average chordal box dim over 6 samples for crisp estimate
    dims = [box_dim(generate_chordal_sle(kappa, n_steps=1200, T=1.0)) for _ in range(6)]
    sle_table.append({
        "kappa": kappa,
        "universality_class": phys,
        "beffara_theorem_D": round(min(2.0, 1.0 + kappa / 8.0), 4),
        "crude_box_count_slope": round(float(np.mean(dims)), 3),
        "radial_tip_final_r": round(float(abs(rad_pts[-1])), 4),
    })

# ============================================================
# 2. EXACT 2D GAUSSIAN FREE FIELD (SPECTRAL (-Delta)^(-1/2))
# ============================================================
M = 128
# Average exact 2-point covariance C(r) over 80 independent 2D GFF realizations
kx = 2.0 * np.pi * np.fft.fftfreq(M)
ky = 2.0 * np.pi * np.fft.fftfreq(M)
KX, KY = np.meshgrid(kx, ky)
# Exact discrete lattice Laplacian eigenvalue: lambda(k) = 4 sin^2(kx/2) + 4 sin^2(ky/2)
lam_k = 4.0 * (np.sin(0.5 * KX) ** 2 + np.sin(0.5 * KY) ** 2)
inv_sqrt_lam = np.zeros_like(lam_k)
inv_sqrt_lam[lam_k > 0] = 1.0 / np.sqrt(lam_k[lam_k > 0])

n_ens = 80
cov_accum = np.zeros((M, M), dtype=np.float64)
lqg_gini = {}
for idx_e in range(n_ens):
    noise = rng.standard_normal((M, M))
    h_hat = np.fft.fft2(noise) * inv_sqrt_lam
    h = np.real(np.fft.ifft2(h_hat))
    # Autocorrelation via Wiener-Khinchin
    ac = np.real(np.fft.ifft2(np.abs(np.fft.fft2(h)) ** 2)) / (M * M)
    cov_accum += ac
    if idx_e == 0:
        # Check Liouville Quantum Gravity exp(gamma * h) mass concentration (top 5% pixels share of total mass)
        # (this gamma multiplies h itself; the usual LQG convention, correlation -ln r, has gamma_usual = gamma / sqrt(2 pi))
        for gam in [0.0, 0.8, 1.6, 2.4]:
            mu = np.exp(gam * h).ravel()
            mu /= mu.sum()
            top5 = float(np.sum(np.sort(mu)[-int(0.05 * M * M):]))
            lqg_gini[f"gamma_{gam}"] = round(top5, 4)

cov_mean = cov_accum / n_ens
# Radial profile for r in [2..16] (well inside M=128 torus)
rs = np.arange(2, 17, dtype=np.float64)
C_r = np.array([cov_mean[0, int(r)] for r in rs])
slope_gff, intercept_gff = np.polyfit(np.log(rs), C_r, 1)
pred = slope_gff * np.log(rs) + intercept_gff
r2_gff = 1.0 - float(np.sum((C_r - pred) ** 2) / np.sum((C_r - C_r.mean()) ** 2))
exact_slope = -1.0 / (2.0 * np.pi)

out = {
    "radial_sle_loewner_ode_err": float(f"{loewner_ode_err:.3e}"),
    "sle_universality_classes": sle_table,
    "gff_2d_vacuum": {
        "grid": M,
        "measured_log_slope": round(float(slope_gff), 5),
        "exact_slope_minus_1_over_2pi": round(float(exact_slope), 5),
        "log_fit_R2": round(r2_gff, 5),
        "lqg_top5pct_mass_concentration": lqg_gini,
    },
}
print(json.dumps(out, indent=2))

# ============================================================
# Checks that can fail
# ============================================================
import shutil
import subprocess
from pathlib import Path


def trace_from_increments(increments, dt):
    theta = np.cumsum(increments)
    pts = np.empty(0, dtype=np.complex128)
    for k in range(len(theta) - 1, -1, -1):
        rot = np.exp(1j * theta[k])
        pts = rot * inv_radial_slit(np.concatenate(([rot], pts)) / rot, dt)
    return np.concatenate(([1.0 + 0.0j], pts))


assert loewner_ode_err < 1e-5
assert abs(exact_slope - slope_gff) < 0.006 and r2_gff > 0.998
straight = trace_from_increments(np.zeros(240), 0.01)
assert np.max(np.abs(straight.imag)) < 1e-9 and np.all(np.diff(straight.real) < 0)   # kappa = 0 is a ray

page = (Path(__file__).resolve().parent.parent / "labs" / "sle_gff_viz.html").read_text()
assert "isZeroLine" not in page
if shutil.which("node"):
    cut = lambda a, b: page[page.index(a):page.index(b)]
    inc = (rng.standard_normal(240) * np.sqrt(0.01)).tolist()
    js = "\n".join([
        cut("  let kappa = 3.0;", "  function resampleBrownian"),
        cut("  // Inverse slit map", "  const sleCanvas"),
        cut("  const MG = 128;", "  const gffOff"),
        cut("  // Exact correlation of this lattice field", "  const gffCanvas"),
        "const INC = " + json.dumps(inc) + ";",
        r"""
        const out = { traces: {}, slope: CORR_SLOPE };
        for (const k of [0, 2, 3, 6]) {
          kappa = k; brownianIncrements = Float64Array.from(INC); buildRadialSLE();
          out.traces[k] = slePts;
        }
        console.log(JSON.stringify(out));
        """])
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    for k, pts in got["traces"].items():
        mine = trace_from_increments(np.sqrt(float(k)) * np.array(inc), 2.4 / 240)
        theirs = np.array([complex(x, y) for x, y in pts])
        assert len(mine) == len(theirs) and np.max(np.abs(mine - theirs)) < 1e-6, k
        assert np.max(np.abs(theirs[1:])) < 1.0                       # never back on the rim
    assert abs(got["slope"] - exact_slope) < 0.001
    mine_slope = np.polyfit(np.log(rs), [np.sum(np.cos(KX * r)[lam_k > 0] / lam_k[lam_k > 0]) / M ** 2 for r in rs], 1)[0]
    assert abs(got["slope"] - mine_slope) < 1e-9
    z = np.array([complex(x, y) for x, y in got["traces"]["3"]])
    print(json.dumps({"page_corr_slope": round(got["slope"], 6), "page_kappa3_longest_over_median_segment":
                      round(float(np.max(np.abs(np.diff(z))) / np.median(np.abs(np.diff(z)))), 1)}))
else:
    print("node not found: page code not run")

print("Lab #38 checks passed")

import json
import math
import cmath

# ============================================================
# 1. DAVE BOLL'S THEOREM: PI EMERGES FROM z_{n+1} = z_n^2 + 1/4 + eps
#    Count exact iterations N(eps) for z_0 = 0 to escape |z| > 2
#    Result: sqrt(eps) * N(eps) -> pi = 3.14159265...
# ============================================================
boll_rows = []
for exp in [2, 4, 6, 8, 10]:
    eps = 10.0 ** (-exp)
    c = 0.25 + eps
    z = 0.0
    n = 0
    while z <= 2.0:
        z = z * z + c
        n += 1
    pi_est = math.sqrt(eps) * n
    boll_rows.append({
        "eps": f"1e-{exp}",
        "iterations_N": n,
        "sqrt_eps_times_N": round(pi_est, 6),
        "err_from_pi": round(abs(pi_est - math.pi), 6)
    })

# ============================================================
# 2. GOLDEN MEAN SIEGEL DISK PARAMETER c_phi
#    Fixed point z* of z^2 + c has multiplier lambda = f'(z*) = 2*z* = exp(2*pi*i / phi)
#    => z* = (1/2) * exp(2*pi*i / phi),  c_phi = z* - (z*)^2
# ============================================================
PHI = (1.0 + math.sqrt(5.0)) / 2.0
lam_gold = cmath.exp(2j * math.pi / PHI)
z_star = 0.5 * lam_gold
c_gold = z_star - z_star * z_star

# Verify orbit starting slightly offset from z* stays quasi-periodically bounded for 5000 steps!
z = z_star + 0.08
max_r = 0.0
for _ in range(5000):
    z = z * z + c_gold
    r = abs(z)
    if r > max_r:
        max_r = r

# Verify main cardioid boundary parameterization c(theta) = e^{i theta}/2 - e^{2i theta}/4
# At theta = pi (period-2 tangent): c = -3/4
# At theta = 2*pi/3 (period-3 Douady rabbit tangent): c = -1/8 + i*sqrt(3)*3/8
print(json.dumps({
    "exact_pi": round(math.pi, 6),
    "dave_boll_pi_emergence": boll_rows,
    "golden_siegel_c": [round(c_gold.real, 6), round(c_gold.imag, 6)],
    "golden_siegel_fixed_pt": [round(z_star.real, 6), round(z_star.imag, 6)],
    "golden_siegel_orbit_bounded_5000_steps": max_r < 2.0,
    "golden_siegel_max_radius": round(max_r, 5)
}, indent=2))

# ============================================================
# Checks that can fail
# ============================================================
import shutil
import subprocess
from pathlib import Path

errors = [row["err_from_pi"] for row in boll_rows]
assert all(a > b for a, b in zip(errors, errors[1:])) and errors[-1] < 1e-4
assert boll_rows[-1]["iterations_N"] == 314157
assert max_r < 2.0
z = 0j
for _ in range(3):
    z = z * z + complex(-0.122561, 0.744862)
assert abs(z) < 1e-5                                     # the rabbit's critical point has period 3

page = (Path(__file__).resolve().parent.parent / "labs" / "mandelbrot_julia_viz.html").read_text()
if shutil.which("node"):
    cut = lambda a, b: page[page.index(a):page.index(b)]
    js = "\n".join([
        "const document = { createElement: () => ({ getContext: () => ({}) }) };",
        cut("    const PRESETS = {", "    let curC ="),
        cut("    const RH = 168;", "    function palette("),
        cut("    // √ε·N for c", "    let curTags"),
        r"""
        const out = { small: PI_SMALL, near: piEstimate(0.004), presets: PRESETS, esc: {}, views: [] };
        for (const [k, p] of Object.entries(PRESETS)) out.esc[k] = criticalEscape(p.re, p.im, STATUS_CAP);
        out.esc.just_outside = criticalEscape(0.2501, 0, STATUS_CAP);
        for (const [w, h] of [[494, 275], [344, 275], [200, 275]])
          for (const box of [M_BOX, J_BOX]) {
            const v = viewFor(box, w, h);
            out.views.push([(v.re1 - v.re0) / w, (v.im1 - v.im0) / h, v.re1 - v.re0 - box.w, v.im1 - v.im0 - box.h]);
          }
        console.log(JSON.stringify(out));
        """])
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert got["small"]["n"] == boll_rows[-1]["iterations_N"]
    assert abs(got["small"]["value"] - boll_rows[-1]["sqrt_eps_times_N"]) < 1e-5
    sieg = got["presets"]["siegel"]
    assert abs(complex(sieg["re"], sieg["im"]) - c_gold) < 1e-6

    def escape(c, cap=20000):
        z = 0j
        for n in range(1, cap + 1):
            z = z * z + c
            if abs(z) > 2:
                return n
        return None

    for key, p in got["presets"].items():
        assert got["esc"][key] == escape(complex(p["re"], p["im"])), key
    assert got["esc"]["just_outside"] == escape(0.2501) is not None
    assert got["esc"]["cantor"] is not None and got["esc"]["cusp"] is not None and got["esc"]["rabbit"] is None
    for ux, uy, extra_w, extra_h in got["views"]:
        assert abs(ux - uy) < 1e-12 and min(extra_w, extra_h) > -1e-12      # square pixels, whole box visible
    print(json.dumps({"page_steps_at_1e-10": got["small"]["n"], "page_sqrt_eps_N_at_0_004": round(got["near"]["value"], 3),
                      "page_escape_steps": got["esc"]}))
else:
    print("node not found: page code not run")

print("Lab #35 checks passed")

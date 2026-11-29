"""Lab #27: round drum modes, and a circle vs a Sinai billiard.

Computes the level lists typed into labs/quantum_drum_viz.html and checks the page against them.
The link between chaotic rays and random-matrix level spacings (Bohigas-Giannoni-Schmit) and between
integrable motion and Poisson spacings (Berry-Tabor) is conjectured; this is a numerical illustration.
"""
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigs
from scipy.special import jn_zeros, jv

R_SCATTER = 0.38   # the radius the page draws


def disk_levels(count):
    """Squared Bessel zeros j_{m,n}^2, m >= 0: one of each +-m pair. m and n run far enough to miss none."""
    m_max, n_max = 80, 30
    levels = np.sort([z * z for m in range(m_max) for z in jn_zeros(m, n_max)])[:count]
    assert jn_zeros(m_max, 1)[0] ** 2 > levels[-1] and jn_zeros(0, n_max)[-1] ** 2 > levels[-1]
    return levels


def sinai_levels(count, N=480, r0=R_SCATTER):
    """Dirichlet levels of the wedge 0 < y < x < 1 outside the disk, finite differences with the
    Shortley-Weller treatment of the curved wall (the matrix is then slightly non-symmetric)."""
    h = 1.0 / N
    idx = {}
    for iy in range(1, N):
        for ix in range(iy + 1, N):
            if math.hypot(ix * h, iy * h) > r0 + 1e-9:
                idx[(ix, iy)] = len(idx)
    I, J, V = [], [], []
    for (x, y), i in idx.items():
        X, Y = x * h, y * h
        arm = {}
        for key, (dx, dy) in dict(W=(-1, 0), E=(1, 0), S=(0, -1), N=(0, 1)).items():
            if math.hypot(X + dx * h, Y + dy * h) <= r0 + 1e-9:
                a = abs(X - math.sqrt(r0 * r0 - Y * Y)) / h if dx else abs(Y - math.sqrt(r0 * r0 - X * X)) / h
                arm[key] = (a, None)
            else:
                arm[key] = (1.0, idx.get((x + dx, y + dy)))
        diag = 0.0
        for p, q in (("W", "E"), ("S", "N")):
            ap, aq = arm[p][0], arm[q][0]
            diag += 2 / (ap * aq * h * h)
            for side, a, b in ((p, ap, aq), (q, aq, ap)):
                if arm[side][1] is not None:
                    I.append(i); J.append(arm[side][1]); V.append(-2 / (a * (a + b) * h * h))
        I.append(i); J.append(i); V.append(diag)
    w = eigs(coo_matrix((V, (I, J))).tocsc(), k=count + 10, sigma=0, which="LM", return_eigenvectors=False)
    assert np.max(np.abs(w.imag)) < 1e-6
    return np.sort(w.real)[:count]


def weyl_disk(E):
    return E / 8 - (math.pi - 2) * np.sqrt(E) / (4 * math.pi)


def weyl_sinai(E):
    area = (4 - math.pi * R_SCATTER ** 2) / 8
    edge = (1 - R_SCATTER) + 1 + (math.sqrt(2) - R_SCATTER) + math.pi * R_SCATTER / 4
    return (area * E - edge * np.sqrt(E)) / (4 * math.pi)


def spacing_stats(E, weyl):
    s = np.diff(E)
    r = np.mean(np.minimum(s[1:], s[:-1]) / np.maximum(s[1:], s[:-1]))
    u = np.diff(weyl(E))
    return {"levels": len(E), "mean_r": float(r), "frac_gap_below_quarter": float(np.mean(u < 0.25)),
            "mean_unfolded_gap": float(u.mean()), "count_minus_weyl_at_top": float(len(E) - weyl(E[-1]))}


disk = disk_levels(350)
sinai = sinai_levels(200)
summary = {
    "disk": spacing_stats(disk, weyl_disk),
    "sinai_r_0_38": spacing_stats(sinai, weyl_sinai),
    "reference_mean_r": {"Poisson": round(2 * math.log(2) - 1, 4), "GOE_large_matrix": 0.5307},
    "reference_gap_below_quarter": {"Poisson": round(1 - math.exp(-0.25), 4),
                                    "Wigner_surmise": round(1 - math.exp(-math.pi / 64), 4)},
    "bessel_zeros_m0_to_7": {str(m): [round(float(z), 5) for z in jn_zeros(m, 5)] for m in range(8)},
}
print(json.dumps(summary, indent=2))

# ---------------------------------------------------------------- Checks that can fail
d, q = summary["disk"], summary["sinai_r_0_38"]
# no levels missed or doubled: the count follows Weyl's law and the rescaled gaps average 1
for s in (d, q):
    assert abs(s["count_minus_weyl_at_top"]) < 4 and abs(s["mean_unfolded_gap"] - 1) < 0.01
# the two spectra differ in the way the page says (statistical scatter of <r> is about 0.02)
assert abs(d["mean_r"] - 0.3863) < 0.04 and abs(q["mean_r"] - 0.5307) < 0.04
assert d["frac_gap_below_quarter"] > 0.14 and q["frac_gap_below_quarter"] < 0.08

page = (Path(__file__).resolve().parent.parent / "labs" / "quantum_drum_viz.html").read_text()


def typed(name):
    body = re.search(name + r" = \[(.*?)\n    \];", page, re.S).group(1)
    return np.array(json.loads("[" + body + "]"), dtype=float)


assert np.max(np.abs(typed("DISK_LEVELS") - disk)) < 0.011
page_sinai = typed("SINAI_LEVELS")
assert len(page_sinai) == len(sinai)
mean_gap = 4 * math.pi / ((4 - math.pi * R_SCATTER ** 2) / 8)
assert np.max(np.abs(page_sinai - sinai)) < 0.35 * mean_gap   # the page's come from the same grid
table = np.array(json.loads("[" + re.search(r"BESSEL_Z = \[(.*?)\n    \];", page, re.S).group(1) + "]"))
assert np.max(np.abs(table - np.array([jn_zeros(m, 5) for m in range(8)]))) < 1e-5
assert f"const SINAI_R = {R_SCATTER};" in page

if shutil.which("node"):
    cut = lambda a, b: page[page.index(a):page.index(b)]
    js = "\n".join([
        cut("const BESSEL_Z", "let modeM"), cut("let bilMode", "const drumCanvas"),
        r"""
        const out = { J: [], runs: {} };
        for (let m = 0; m < 8; m++) for (const x of [0.5, 5, 12, 24]) out.J.push([m, x, besselJ(m, x)]);
        for (const mode of ['circle', 'sinai']) {
          bilMode = mode; initRays();
          const r = rays[0], L0 = Math.abs(r.x * r.vy - r.y * r.vx);
          let dL = 0, outside = 0, speed = 0;
          for (let i = 0; i < 40000; i++) {
            stepRay(r, FRAME_STEP);
            dL = Math.max(dL, Math.abs(Math.abs(r.x * r.vy - r.y * r.vx) - L0));
            speed = Math.max(speed, Math.abs(Math.hypot(r.vx, r.vy) - 1));
            const bad = mode === 'circle' ? Math.hypot(r.x, r.y) - 1
                      : Math.max(Math.abs(r.x) - 1, Math.abs(r.y) - 1, SINAI_R - Math.hypot(r.x, r.y));
            outside = Math.max(outside, bad);
          }
          out.runs[mode] = { dL, outside, speed, sep: separationCurve(mode) };
        }
        out.stats = { disk: spacingStats(DISK_LEVELS, weylDisk), sinai: spacingStats(SINAI_LEVELS, weylSinai) };
        for (const k in out.stats) delete out.stats[k].s;
        console.log(JSON.stringify(out));
        """])
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert max(abs(v - jv(m, x)) for m, x, v in got["J"]) < 1e-3
    circle, chaotic = got["runs"]["circle"], got["runs"]["sinai"]
    for run in (circle, chaotic):
        assert run["outside"] < 1e-9 and run["speed"] < 1e-9
    assert circle["dL"] < 1e-9          # a circle billiard conserves |L|
    assert chaotic["dL"] > 0.1          # the square walls do not
    step = 0.048
    sc, ss = np.array(circle["sep"]), np.array(chaotic["sep"])
    at = lambda curve, path: float(np.max(curve[: int(path / step) + 1]))
    # circle: gap grows no faster than in proportion to distance; Sinai: it reaches the table size
    assert at(sc, 40) < 0.002 * 40 * 3 and at(ss, 40) > 0.5
    first = lambda curve, level: float(np.argmax(curve > level) * step)
    assert first(ss, 0.5) > first(ss, 0.05) > 0
    for key, mine in (("disk", d), ("sinai", q)):
        assert abs(got["stats"][key]["r"] - mine["mean_r"]) < 0.01
        assert abs(got["stats"][key]["small"] - mine["frac_gap_below_quarter"]) < 0.015
    print(json.dumps({"circle_max_gap_to_path_40": at(sc, 40), "sinai_path_when_gap_first_exceeds": {
        "0.05": first(ss, 0.05), "0.5": first(ss, 0.5)}, "circle_L_drift": circle["dL"]}))
else:
    print("node not found: page code not run")

print("Lab #27 checks passed")

#!/usr/bin/env python3
"""
Lab #69 — Protein folding on a toy lattice, and Levinthal's paradox in a second model
=====================================================================================
1. Every 12-bead self-avoiding walk (one per symmetry class), two H/P sequences picked for contrast
   (one lowest shape vs 36). Exact level counts, ground-state occupancy, specific heat.
2. A different model: Zwanzig, Szabo & Bagchi (1992), independent residues. Mean folding time with
   and without a bias, compared within that one model.
3. Metropolis Monte Carlo on the 12-bead chain.
The page's own code is run in node and compared.
"""

import collections
import itertools
import json
import math
import shutil
import subprocess
from pathlib import Path
import numpy as np


# =============================================================================
# 1. EXACT SYMMETRY-REDUCED 2D SAW ENUMERATION (L = 12 -> 15,037 CONFORMATIONS!)
# =============================================================================
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def enumerate_saws_2d(L):
    """Enumerate ALL D_4-symmetry-reduced self-avoiding walks of length L (L beads, L-1 steps)."""
    # Bead 0 at (0,0), Bead 1 at (1,0); first non-horizontal move must go North (+y)
    walks = []
    coords = [(0, 0), (1, 0)]
    occupied = {(0, 0), (1, 0)}

    def dfs(step, turned):
        if step == L:
            walks.append(tuple(coords))
            return
        x, y = coords[-1]
        for dx, dy in DIRS:
            if not turned and dy < 0:
                continue  # break vertical reflection symmetry
            nx, ny = x + dx, y + dy
            if (nx, ny) not in occupied:
                occupied.add((nx, ny))
                coords.append((nx, ny))
                dfs(step + 1, turned or (dy > 0))
                coords.pop()
                occupied.remove((nx, ny))

    dfs(2, False)
    return walks


def precompute_topological_contacts(walks):
    """For each walk, extract list of non-bonded lattice neighbor pairs (i, j) with j > i + 1."""
    all_contacts = []
    for w in walks:
        pos_map = {pt: idx for idx, pt in enumerate(w)}
        pairs = []
        for i, (x, y) in enumerate(w):
            for dx, dy in ((1, 0), (0, 1)):
                j = pos_map.get((x + dx, y + dy))
                if j is not None and abs(j - i) > 1:
                    pairs.append((i, j) if i < j else (j, i))
        all_contacts.append(tuple(pairs))
    return all_contacts


def evaluate_hp_landscape(seq, all_contacts):
    is_h = [c == "H" for c in seq]
    energies = np.empty(len(all_contacts), dtype=np.int32)
    for idx, pairs in enumerate(all_contacts):
        e = 0
        for i, j in pairs:
            if is_h[i] and is_h[j]:
                e -= 1
        energies[idx] = e
    return energies


def verify_exact_hp_funnel():
    print("=" * 78)
    print("[1] EVERY 12-BEAD SHAPE: ONE LOWEST SHAPE vs MANY")
    print("=" * 78)
    L = 12
    walks = enumerate_saws_2d(L)
    all_contacts = precompute_topological_contacts(walks)
    print(f"  Exact D_4-reduced 2D Self-Avoiding Walks of length L = {L}: {len(walks):,d} total conformations!")

    # Famous unique-native designable L = 12 HP sequence vs equal-composition glassy decoy!
    # Let's verify exact ground-state degeneracy on our full exact enumeration.
    # Search a small set of classic 6H-6P / 7H-5P sequences to pick a guaranteed unique-native (g=1, E_min=-6)
    # and a guaranteed high-degeneracy glassy sequence with the EXACT SAME H/P count!
    candidates_7H = [
        "HPHHPHHPHHPH", "HHPPHHPHHPHH", "HPPHHPHPPHHH", "HPHPHHPHPHHH",
        "HPHHPHPPHHPH", "HHPHPHPHHPHH", "HPHHHPHPHHPH", "HHPPPHPHHHPH",
        "PHPHHPHHHPHP", "HPHPHHPPHHPH", "HHPPHPHHPHHP", "HPHHPHPPPHHH",
    ]
    # Also scan 120 balanced 6H/7H sequences systematically (takes <0.15s!) to guarantee exact g(E_min)=1!
    rng = np.random.default_rng(69)
    best_native = None
    best_glass = None
    pool = list(candidates_7H)
    for _ in range(180):
        arr = ["H"] * 7 + ["P"] * 5
        rng.shuffle(arr)
        pool.append("".join(arr))

    for seq in pool:
        if seq.count("H") != 7:
            continue
        E = evaluate_hp_landscape(seq, all_contacts)
        emin = int(E.min())
        deg = int(np.sum(E == emin))
        if deg == 1 and (best_native is None or emin < best_native[1]):
            best_native = (seq, emin, deg, E)
        if deg >= 25 and (best_glass is None or (emin == -5 and deg > best_glass[2])):
            best_glass = (seq, emin, deg, E)

    # Ensure we picked a glassy sequence too
    if best_glass is None:
        for seq in pool:
            if seq.count("H") != 7:
                continue
            E = evaluate_hp_landscape(seq, all_contacts)
            emin = int(E.min())
            deg = int(np.sum(E == emin))
            if best_glass is None or deg > best_glass[2]:
                best_glass = (seq, emin, deg, E)

    assert best_native is not None, "Failed to find unique-native L=12 sequence!"
    seq_nat, emin_nat, deg_nat, E_nat = best_native
    seq_gls, emin_gls, deg_gls, E_gls = best_glass

    # Exact native state contacts for computing Fraction of Native Contacts Q(c) in [0, 1]
    nat_idx = int(np.argmin(E_nat))
    is_h_nat = [c == "H" for c in seq_nat]
    nat_hh_contacts = {(i, j) for (i, j) in all_contacts[nat_idx] if is_h_nat[i] and is_h_nat[j]}
    n_nat_contacts = len(nat_hh_contacts)
    assert n_nat_contacts == -emin_nat

    # Compute exact Q(c) across all conformations & mean energy E(Q) along the funnel!
    Qs = np.zeros(len(walks), dtype=float)
    for idx, pairs in enumerate(all_contacts):
        shared = sum(1 for p in pairs if p in nat_hh_contacts)
        Qs[idx] = shared / n_nat_contacts

    # Pearson correlation r(Q, E) across entire landscape (strong negative = funnel!)
    r_funnel = float(np.corrcoef(Qs, E_nat)[0, 1])

    # Exact Thermodynamics Z(T), P_native(T), Specific Heat C_v(T)
    Ts = np.linspace(0.08, 2.5, 200)
    p_nat_curve = []
    cv_curve = []
    for T in Ts:
        # Shifted energies for numerical stability
        dE = E_nat - emin_nat
        w = np.exp(-dE / T)
        Z = float(np.sum(w))
        p_nat_curve.append(1.0 / Z)
        e_mean = float(np.sum(dE * w) / Z)
        e2_mean = float(np.sum((dE ** 2) * w) / Z)
        cv_curve.append((e2_mean - e_mean ** 2) / (T ** 2))
    p_nat_curve = np.array(p_nat_curve)
    cv_curve = np.array(cv_curve)
    Tf_idx = int(np.argmin(np.abs(p_nat_curve - 0.5)))
    T_fold = float(Ts[Tf_idx])
    cv_peak_T = float(Ts[int(np.argmax(cv_curve))])

    print(f"  Designable Protein Sequence (7H-5P) : {seq_nat}")
    print(f"    Ground State Energy E_min = {emin_nat}  |  EXACT Degeneracy g(E_min) = {deg_nat} (UNIQUE NATIVE!)")
    print(f"    Funnel Correlation r(Q_native, E) = {r_funnel:+.4f}  |  Folding Temp T_f = {T_fold:.3f} (C_v peak at T = {cv_peak_T:.3f})")
    print(f"  Frustrated Spin-Glass Decoy (7H-5P) : {seq_gls}")
    print(f"    Ground State Energy E_min = {emin_gls}  |  Degeneracy g(E_min) = {deg_gls} COMPETING TRAPS!")
    print("  Exact Funnel Profile <E(Q)> & Conformational Entropy S(Q) = ln Omega(Q):")
    for k in range(n_nat_contacts + 1):
        mask = np.abs(Qs - k / n_nat_contacts) < 1e-6
        cnt = int(np.sum(mask))
        if cnt > 0:
            print(f"    Q = {k}/{n_nat_contacts} ({100*k/n_nat_contacts:5.1f}%) | Omega(Q) = {cnt:6,d} states (S = {math.log(cnt):5.2f}) | <E> = {np.mean(E_nat[mask]):+.3f}")

    assert deg_nat == 1 and deg_gls >= 15 and r_funnel < -0.50
    # Exact level counts, half-occupancy temperature and specific-heat peak for both sequences
    marks = {}
    fine = np.arange(0.08, 1.6, 0.0005)
    for key, E in [("funnel", E_nat), ("glass", E_gls)]:
        levels = {int(e): int(c) for e, c in zip(*np.unique(E, return_counts=True))}
        emin = min(levels)
        lev = np.array([e - emin for e in levels], dtype=float)
        g = np.array(list(levels.values()), dtype=float)
        w = g[None, :] * np.exp(-lev[None, :] / fine[:, None])
        Z = w.sum(axis=1)
        mean = (w * lev).sum(axis=1) / Z
        cv = ((w * lev ** 2).sum(axis=1) / Z - mean ** 2) / fine ** 2
        p0 = levels[emin] / Z
        marks[key] = {"levels": levels, "t_half": float(fine[np.argmin(np.abs(p0 - 0.5))]),
                      "t_peak": float(fine[np.argmax(cv)]), "deg": levels[emin]}
        print(f"  {key:6s} levels {levels}  half occupancy T = {marks[key]['t_half']:.3f}, C_v peak T = {marks[key]['t_peak']:.3f}")

    # How special is the first sequence? All sequences with seven H beads.
    unique = 0
    total = 0
    for hs in itertools.combinations(range(L), 7):
        seq = "".join("H" if i in hs else "P" for i in range(L))
        E = evaluate_hp_landscape(seq, all_contacts)
        total += 1
        unique += int(np.sum(E == E.min()) == 1)
    print(f"  Of {total} sequences with 7 H beads, {unique} have a single lowest-energy shape")
    assert (total, unique) == (792, 18)

    return {
        "marks": marks, "unique7": unique,
        "seq_nat": seq_nat, "emin_nat": emin_nat, "seq_gls": seq_gls,
        "deg_gls": deg_gls, "T_fold": T_fold, "r_funnel": r_funnel, "n_walks": len(walks)
    }


# =============================================================================
# 2. LEVINTHAL'S PARADOX vs ZWANZIG-SZABO-BAGCHI FOLDING FUNNEL MFPT
# =============================================================================
def verify_levinthal_and_zwanzig():
    print("\n" + "=" * 78)
    print("[2] LEVINTHAL'S PARADOX (10^27 YRS) vs ZWANZIG–SZABO–BAGCHI FUNNEL (MS!)")
    print("=" * 78)
    L = 100
    nu = 2          # 2 incorrect rotamers per residue (1 native + 2 non-native = 3 states/residue)
    k0 = 1e13       # 10^13 attempts / sec (0.1 ps bond rotation)
    sec_per_yr = 365.25 * 86400.0
    age_universe_yr = 1.38e10

    # Flat golf-course search: tau_golf = (1 + nu)^L / k0
    log10_states = L * math.log10(1 + nu)
    tau_golf_yr = ((1 + nu) ** L) / (k0 * sec_per_yr)

    # Exact Zwanzig-Szabo-Bagchi (PNAS 1992) mean first-passage folding time:
    # Each residue flips independently with native stabilization energy eps (in k_B T):
    #   tau_ZSB(L, eps) = (1/k0) * sum_{n=1}^L C(L, n) * ... exact closed-form integral / sum!
    # Specifically, for birth-death chain on incorrect count n in {0..L}:
    #   rate(n -> n-1) = n * k0  (downhill toward native)
    #   rate(n -> n+1) = (L - n) * nu * k0 * exp(-eps)  (uphill out of native)
    # Exact MFPT from equilibrium / unfolded state (n = L) to native (n = 0):
    #   tau = (1/k0) * sum_{m=1}^L [ 1/(m * pi_m) * sum_{j=m}^L pi_j ], where pi_j = C(L,j) * (nu * exp(-eps))^j
    def exact_zsb_mfpt_sec(L_res, eps_kT):
        q = nu * math.exp(-eps_kT)
        # Work in log-space for exact arbitrary-scale numerical stability!
        log_pi = np.array([math.lgamma(L_res + 1) - math.lgamma(j + 1) - math.lgamma(L_res - j + 1) + j * math.log(q) for j in range(L_res + 1)])
        # Compute tail sums S_m = sum_{j=m}^L pi_j stably
        total_steps = 0.0
        for m in range(1, L_res + 1):
            mx = float(np.max(log_pi[m:]))
            tail_over_pim = float(np.sum(np.exp(log_pi[m:] - mx))) * math.exp(mx - log_pi[m])
            total_steps += tail_over_pim / m
        return total_steps / k0

    print(f"  L = {L} residues, 3 states/residue -> 3^{L} = 10^{log10_states:.2f} conformations")
    print(f"  Flat Golf Course (eps = 0.0 k_B T) : {tau_golf_yr:.2e} years ({tau_golf_yr/age_universe_yr:.2e}x age of universe!)")
    for eps in [0.0, 1.0, 1.5, 2.0, 3.0]:
        t_sec = exact_zsb_mfpt_sec(L, eps)
        if t_sec > 3600:
            disp = f"{t_sec / sec_per_yr:.2e} years"
        elif t_sec >= 1e-3:
            disp = f"{t_sec * 1e3:.3f} ms"
        else:
            disp = f"{t_sec * 1e6:.2f} us"
        print(f"    Funnel bias eps = {eps:3.1f} k_B T / res -> exact ZSB folding time = {disp}")

    t_2kT = exact_zsb_mfpt_sec(L, 2.0)
    t_0 = exact_zsb_mfpt_sec(L, 0.0)
    print(f"  Within the ZSB model: eps = 0 -> {t_0 / sec_per_yr:.2e} years, eps = 2 -> {t_2kT * 1e6:.1f} us "
          f"(ratio {t_0 / t_2kT:.1e}). The blind-search figure is a different calculation.")
    assert t_2kT < 1e-3 and t_0 / t_2kT > 1e30
    return {"tau_golf_yr": tau_golf_yr, "t_2kT": t_2kT, "t_0": t_0}


# =============================================================================
# 3. LIVE METROPOLIS MONTE CARLO 2D HP FOLDING (GOLDILOCKS vs GLASS TRAP!)
# =============================================================================
def hp_energy_coords(coords, is_h):
    pos = {pt: i for i, pt in enumerate(coords)}
    e = 0
    for i, (x, y) in enumerate(coords):
        if not is_h[i]:
            continue
        for dx, dy in ((1, 0), (0, 1)):
            j = pos.get((x + dx, y + dy))
            if j is not None and abs(j - i) > 1 and is_h[j]:
                e -= 1
    return e


def mc_fold_hp(seq, T_schedule, rng):
    """Real 2D lattice Metropolis MC with end-flips, corner-flips & rigid pivot rotations."""
    L = len(seq)
    is_h = [c == "H" for c in seq]
    coords = [(i, 0) for i in range(L)]
    E = hp_energy_coords(coords, is_h)
    best_E = E

    for T in T_schedule:
        # Propose either pivot move (60%) or local corner/end move (40%)
        occ = set(coords)
        prop = None
        r = rng.random()
        if r < 0.65:
            # Rigid 90/-90/180 deg pivot of shorter tail around random interior bead k
            k = int(rng.integers(1, L - 1))
            rot = int(rng.integers(0, 3))  # 0: +90, 1: -90, 2: 180
            px, py = coords[k]
            move_right = (L - 1 - k) <= k
            new_c = list(coords)
            ok = True
            indices = range(k + 1, L) if move_right else range(0, k)
            static = set(coords[:k + 1] if move_right else coords[k:])
            for i in indices:
                dx, dy = coords[i][0] - px, coords[i][1] - py
                if rot == 0:
                    nx, ny = px - dy, py + dx
                elif rot == 1:
                    nx, ny = px + dy, py - dx
                else:
                    nx, ny = px - dx, py - dy
                if (nx, ny) in static:
                    ok = False
                    break
                new_c[i] = (nx, ny)
            if ok:
                prop = new_c
        else:
            # Corner flip or end move
            i = int(rng.integers(0, L))
            if i == 0 or i == L - 1:
                nb = coords[1] if i == 0 else coords[L - 2]
                dx, dy = DIRS[int(rng.integers(0, 4))]
                cand = (nb[0] + dx, nb[1] + dy)
                if cand not in occ:
                    new_c = list(coords)
                    new_c[i] = cand
                    prop = new_c
            else:
                x1, y1 = coords[i - 1]
                x2, y2 = coords[i + 1]
                if abs(x1 - x2) == 1 and abs(y1 - y2) == 1:
                    # Corner bead: flip to opposite diagonal corner
                    cx, cy = coords[i]
                    cand = (x1 + x2 - cx, y1 + y2 - cy)
                    if cand not in occ:
                        new_c = list(coords)
                        new_c[i] = cand
                        prop = new_c

        if prop is not None:
            E_new = hp_energy_coords(prop, is_h)
            dE = E_new - E
            if dE <= 0 or rng.random() < math.exp(-dE / T):
                coords = prop
                E = E_new
                if E < best_E:
                    best_E = E
    return best_E, E


def verify_mc_folding(seq_nat, emin_nat):
    print("\n" + "=" * 78)
    print("[3] METROPOLIS MONTE CARLO 2D HP FOLDING (ANNEALED FUNNEL vs HOT vs FROZEN)")
    print("=" * 78)
    rng = np.random.default_rng(314)
    n_steps = 9500
    trials = 12

    # 1. Optimal Simulated Annealing across T_f (1.4 -> 0.18)
    sched_ann = np.geomspace(1.4, 0.18, n_steps)
    ann_hits = 0
    ann_bests = []
    for _ in range(trials):
        bE, _ = mc_fold_hp(seq_nat, sched_ann, rng)
        ann_bests.append(bE)
        if bE == emin_nat:
            ann_hits += 1

    # 2. Too Hot (T = 4.0 entropic coil)
    hot_ends = [mc_fold_hp(seq_nat, np.full(n_steps, 4.0), rng)[1] for _ in range(trials)]
    # 3. Too Cold Quench (T = 0.04 glass trap)
    cold_bests = [mc_fold_hp(seq_nat, np.full(n_steps, 0.04), rng)[0] for _ in range(trials)]

    print(f"  Sequence: {seq_nat} (exact unique native E_min = {emin_nat})")
    print(f"    Funnel Annealing (T: 1.4->0.18): exact native hit rate = {ann_hits}/{trials} ({100*ann_hits/trials:.0f}%), mean best E = {np.mean(ann_bests):.2f}")
    print(f"    Too Cold Quench  (T = 0.04)    : mean best E = {np.mean(cold_bests):.2f} (kinetic glass trapping!)")
    print(f"    Too Hot Coil     (T = 4.00)    : mean final E = {np.mean(hot_ends):.2f} (entropic unfolded coil!)")
    assert ann_hits >= 9 and np.mean(ann_bests) < np.mean(cold_bests) - 0.5 and np.mean(ann_bests) < np.mean(hot_ends) - 2.0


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
const names = ['SEQS', 'landscape', 'thermoMarks', 'calcThermo', 'funnelMode', 'log10ZsbSec', 'allWalks12'];
vm.createContext(box);
vm.runInContext(src.slice(0, end) + 'globalThis.x={' + names.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',') + '};' + src.slice(end), box);
const x = box.x;
const out = { walks: x.allWalks12().length, seqs: [x.SEQS.funnel12.str, x.SEQS.glass12.str], land: {} };
for (const [mode, key] of [['funnel', 'funnel12'], ['glass', 'glass12']]) {
  x.funnelMode = mode;
  const l = x.landscape(key), m = x.thermoMarks();
  out.land[mode] = { levels: l.levels, deg: l.deg, tHalf: m.tHalf, tPeak: m.tPeak, ground: l.rows.reduce((a, r) => a + r.ground, 0) };
}
out.zsb = [x.log10ZsbSec(100, 0), x.log10ZsbSec(100, 2)];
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


def verify_page(info, lev):
    print("\n" + "=" * 78)
    print("[4] THE PAGE'S OWN CODE")
    print("=" * 78)
    html, page = run_page("protein_folding_viz.html")
    for gone in ["9850", "T_f = 0.287", "36 DEGENERATE", "10³⁸", "0.85 * Math.cos(17 * u)"]:
        assert gone not in html, gone
    assert 'id="labAbout"' in html and "only 18" in html
    if page is None:
        return
    assert page["walks"] == info["n_walks"] and page["seqs"] == [info["seq_nat"], info["seq_gls"]]
    for mode, m in info["marks"].items():
        p = page["land"][mode]
        assert {int(k): v for k, v in p["levels"].items()} == m["levels"], mode
        assert p["deg"] == m["deg"] == p["ground"]
        assert abs(p["tHalf"] - m["t_half"]) < 0.002 and abs(p["tPeak"] - m["t_peak"]) < 0.002
    assert abs(10 ** page["zsb"][1] / lev["t_2kT"] - 1) < 1e-6 and abs(10 ** page["zsb"][0] / lev["t_0"] - 1) < 1e-6
    f = page["land"]["funnel"]
    print(f"  page enumerates {page['walks']:,d} shapes; levels agree; half occupancy {f['tHalf']:.3f}, peak {f['tPeak']:.3f}")


def main():
    info = verify_exact_hp_funnel()
    lev = verify_levinthal_and_zwanzig()
    verify_mc_folding(info["seq_nat"], info["emin_nat"])
    verify_page(info, lev)
    print("\n" + "=" * 78)
    print("ALL LAB #69 2D HP PROTEIN FOLDING FUNNEL & LEVINTHAL CHECKS PASSED")
    print("=" * 78)


if __name__ == "__main__":
    main()

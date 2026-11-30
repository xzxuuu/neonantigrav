#!/usr/bin/env python3
"""
Runnable evidence for corrections to the research discoveries (ERRATA.md, "Discovery audit").

    python3 -B errata/discovery_checks.py        # NumPy only, about five minutes

Reads the repository, writes nothing. Each check ends in assertions.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

# The sieving primes of Discovery #01, one per associate class: 1+i, 2±i, 3, 3±2i.
SIEVE = [(2, 1), (2, -1), (3, 0), (3, 2), (3, -2)]


def d01_symmetry_not_sieve():
    """E416, E417: give the parity-only null the primes' D4 symmetry and the gap is already gone."""
    import gaussian_moat_tda_discovery as g

    saved = json.loads((ROOT / "research/gaussian_moat_tda_data.json").read_text())["comparison"]
    z = saved["entropy"]
    print(f"\n[E416/E417] #01 saved entropy z-scores: parity {z['z_chk']:+}, Poisson {z['z_pois']:+}")
    assert z["z_chk"] < -5 < 0 < z["z_pois"], "the -5.9 sigma figure is against the parity null, not Poisson"

    parity = lambda a, b: (a + b) % 2 == 1  # the script's parity null
    # The same, keeping the four primes 1±i that the sieve null keeps.
    parity_with_1i = lambda a, b: (a + b) % 2 == 1 or (abs(a), abs(b)) == (1, 1)

    # The script's sieve survival rule (it also lets the four units through).
    exempt = {(sa * x, sb * y) for a, b in [(1, 1), (2, 1), (3, 0), (3, 2)]
              for x, y in [(a, b), (b, a)] for sa in (-1, 1) for sb in (-1, 1)}

    def sieve(a, b):
        if (a, b) in exempt:
            return True
        if (a + b) % 2 == 0:
            return False
        return not any((a * x + b * y) % (x * x + y * y) == 0 and (b * x - a * y) % (x * x + y * y) == 0
                       for x, y in SIEVE)

    def images(a, b):
        return {(sa * x, sb * y) for x, y in [(a, b), (b, a)] for sa in (-1, 1) for sb in (-1, 1)}

    def stats(pts):
        return g.persistence_summary(g.compute_vr_h0_h1_exact(np.array(sorted(pts), dtype=float), 4.6)[1])

    keys = ("count", "total_life", "max_life", "entropy", "unique_b", "unique_d")
    for radius, trials in [(20, 200), (45, 64)]:
        primes = g.generate_gaussian_primes_disk(radius)
        octant = g.generate_gaussian_primes_octant(radius)
        edges = np.linspace(0.0, radius + 1e-6, 6)
        annulus = lambda p: min(4, int(np.searchsorted(edges, math.hypot(*p), "right")) - 1)
        grid = [(a, b) for a in range(-radius, radius + 1) for b in range(-radius, radius + 1)
                if a * a + b * b <= radius * radius]
        real = stats(primes)
        share = len(set(primes)) / sum(sieve(*p) for p in grid)
        print(f"  R={radius}: {len(primes)} primes, {share:.0%} of the points that survive the sieve")
        spread, score = {}, {}
        for name, rule, symmetric in [("parity", parity, False), ("parity + D4", parity, True),
                                      ("parity + 1±i + D4", parity_with_1i, True),
                                      ("sieve + D4", sieve, True)]:
            pool = [p for p in grid if rule(*p) and (not symmetric or 0 <= p[1] <= p[0])]
            pools = [[p for p in pool if annulus(p) == k] for k in range(5)]
            counts = [sum(annulus(p) == k for p in (octant if symmetric else primes)) for k in range(5)]
            rng = np.random.default_rng(100)
            null = []
            for _ in range(trials):
                pts = set()
                for k in range(5):
                    for i in rng.choice(len(pools[k]), size=min(counts[k], len(pools[k])), replace=False):
                        pts |= images(*pools[k][i]) if symmetric else {pools[k][i]}
                null.append(stats(pts))
            zs, sd = {}, {}
            for key in keys:
                v = np.array([s[key] for s in null], dtype=float)
                sd[key] = v.std(ddof=1)
                zs[key] = (real[key] - v.mean()) / sd[key] if sd[key] > 0 else float("nan")
            spread[name], score[name] = sd, zs
            print(f"    {name:17s} z: " + ", ".join(f"{k} {zs[k]:+.1f}" for k in keys))
        ratio = spread["parity + D4"]["entropy"] / spread["parity"]["entropy"]
        print(f"    D4 symmetry widens the entropy spread {ratio:.1f}x (sqrt 8 = 2.8)")
        assert ratio > 2
        if radius == 20:
            assert share > 0.9
            # Symmetry alone removes more than half of the entropy gap, before any odd prime is sieved.
            assert abs(score["parity + D4"]["entropy"]) < abs(score["parity"]["entropy"]) / 2
            assert max(abs(v) for v in score["parity + 1±i + D4"].values()) < 2
        else:
            # At a larger radius the symmetric parity null shows no gap in the four continuous or count
            # metrics (the two "unique scale" counts are small integers, near -2 and +1).
            assert max(abs(score["parity + D4"][k]) for k in keys[:4]) < 2


def d01_lattice_quantization():
    """E419: few distinct birth scales is true of every lattice null, not only of the primes."""
    c = json.loads((ROOT / "research/gaussian_moat_tda_data.json").read_text())["comparison"]["unique_b"]
    print(f"\n[E419] #01 distinct birth scales: primes {c['gp']:.0f}, lattice nulls {c['d4_mean']} / "
          f"{c['sieve_mean']} / {c['chk_mean']}, continuum Poisson {c['pois_mean']}")
    assert max(c["d4_mean"], c["sieve_mean"], c["chk_mean"]) < 6 < c["pois_mean"]


def d01_moat_cutoff():
    """E418: the last three rows of the moat table are the search radius, not moat reaches."""
    data = json.loads((ROOT / "research/gaussian_moat_tda_data.json").read_text())
    reach = {m["d2"]: m["r_max"] for m in data["moat_table"]}
    print(f"\n[E418] #01 saved reach by step^2: {reach}")
    assert all(reach[d] > 1059.9 for d in (16, 18, 20)) and reach[10] < 1030


def d02_control_is_monotone_too():
    """E420-E423: rho = +/-1 also holds without weight decay, so it does not mark grokking."""
    import grokking_ricci_entropy_discovery as g

    data = json.loads((ROOT / "research/grokking_ricci_entropy_data.json").read_text())
    p, H = 31, 96
    runs = ("grok", "grok_strong", "mem")

    # E421: one quantity under two names, and exp() of another (tolerances are the JSON's rounding).
    gap = max(abs(x["circ_defect"] ** 2 - (1 - x["fourier_diag"])) for r in runs for x in data[r])
    assert gap < 2e-4 and all(abs(x["d_eff"] - math.exp(x["S_eff"])) < 5e-3 for r in runs for x in data[r])

    # E422, E423: the saved numbers behind "+29.7% pre-onset", the "Perelman W" and the ep 840 label.
    at = {r: {x["ep"]: x for x in data[r]} for r in runs}
    s = [at["grok"][e]["S_eff"] for e in (80, 360, 3200)]
    assert data["ep_grok_start"] == 360 and 0.2 <= at["grok"][360]["te_acc"] < 0.23
    assert abs((s[1] - s[0]) / (s[2] - s[0]) - 0.297) < 0.002
    assert data["audit"]["W_rep"]["mono_pct"] < 60 and at["grok"][3200]["W_rep"] < at["grok"][80]["W_rep"]
    assert abs(at["grok"][840]["circ_defect"] - 0.308) < 0.001

    def setup(seed):  # the script's split and initialisation, with the seed free
        rng = np.random.default_rng(seed)
        a, b = (m.ravel() for m in np.meshgrid(np.arange(p), np.arange(p), indexing="ij"))
        y = (a + b) % p
        perm, n = rng.permutation(p * p), int(round(0.45 * p * p))
        splits = [(a[i], b[i], y[i]) for i in (perm[:n], perm[n:])]
        init = [rng.normal(0.0, 1.4 / math.sqrt(H), size=shape) * 2.3 for shape in [(p, H), (p, H), (H, p)]]
        return splits + init

    def measure(E):
        m = g.measure_representation_geometry(E, 0, 1, 1, p)  # the three used here ignore the neuron pair
        Ec = E - E.mean(axis=0)
        return m["S_eff"], m["fourier_diag"], float(np.linalg.norm(Ec))

    def rho(rows, key):
        return g.spearman_corr(np.arange(len(rows)), np.array([r[key] for r in rows]))

    seen = {k: [] for k in ("ctrl_rho", "grok_rho", "strong_rho", "ctrl_te", "ctrl_share", "grok_share",
                            "pre_S", "pre_norm")}
    for seed in [137, *range(10)]:
        args, traj = setup(seed), {}
        for wd in (1.2, 2.4, 0.0):
            traj[wd] = []
            for x in g.train_modular_mlp(p, H, *args, wd, n_epochs=3200, check_every=40):
                S, F, norm = measure(x["E"])
                traj[wd].append({"ep": x["ep"], "tr": x["tr_acc"], "te": x["te_acc"], "S": S, "F": F, "norm": norm})
        a = traj[1.2]
        mem, onset, done = (next(r["ep"] for r in a if r[k] >= v) for k, v in
                            [("tr", 0.99), ("te", 0.2), ("te", 0.98)])
        window = {wd: [r for r in t if mem <= r["ep"] <= done] for wd, t in traj.items()}
        assert a[-1]["te"] > 0.99 and traj[2.4][-1]["te"] > 0.99 and traj[0.0][-1]["tr"] == 1.0
        for k in ("S", "F"):
            seen["ctrl_rho"].append(rho(window[0.0], k))
            seen["grok_rho"].append(rho(window[1.2], k))
            seen["strong_rho"].append(rho([r for r in traj[2.4] if r["ep"] >= mem], k))
        seen["ctrl_te"].append(traj[0.0][-1]["te"])
        seen["ctrl_share"].append(traj[0.0][-1]["F"])
        seen["grok_share"].append(a[-1]["F"])
        by = {r["ep"]: r for r in a}
        for name, k in [("pre_S", "S"), ("pre_norm", "norm")]:
            seen[name].append((by[onset][k] - by[mem][k]) / (a[-1][k] - by[mem][k]))
        if seed == 137:
            assert [round(r["S"], 4) for r in a] == [r["S_eff"] for r in data["grok"]], "published run"
            for wd in (1.2, 0.0):  # every epoch, not only every 40th
                fine = [measure(x["E"])[:2] for x in
                        g.train_modular_mlp(p, H, *args, wd, n_epochs=840, check_every=1) if x["ep"] >= 80]
                assert np.all(np.diff(np.array(fine), axis=0) >= 0), "never falls, with or without wd (4-decimal values)"
                assert np.all(np.array(fine[-1]) > np.array(fine[0]))

    print("\n[E420-E423] #02 on 11 seeds (min .. max):")
    for k, v in seen.items():
        print(f"    {k:11s} {min(v):+.3f} .. {max(v):+.3f}")
    assert min(seen["ctrl_rho"]) >= 0.995, "the control is as monotone as the grokking run"
    assert min(seen["grok_rho"]) >= 0.97
    assert min(seen["strong_rho"]) < 0.5 and max(seen["strong_rho"]) < 0.95
    assert max(seen["ctrl_te"]) < 0.025
    assert max(seen["ctrl_share"]) < 0.83 < 0.95 < min(seen["grok_share"]), "the size of the change does separate"
    assert min(seen["pre_S"]) < 0.15 and max(seen["pre_S"]) < 0.35


def d03_random_embeddings_and_control():
    """E424-E428: equipartition holds untrained, and rho = +/-1 holds without weight decay."""
    import nonabelian_grokking_ricci_discovery as g

    data = json.loads((ROOT / "research/nonabelian_grokking_data.json").read_text())
    H = 128

    def per_irrep(name, n, mul, projs):  # one projector per non-trivial irrep
        if name == "S_4":
            return [P for k, P in projs.items() if k != "triv_1D"]
        el = [(r, s) for s in (0, 1) for r in range(16)]
        inv = [int(np.where(mul[i] == 0)[0][0]) for i in range(n)]
        chars = [(1, lambda r, s, a=a, b=b: (-1) ** (a * r + b * s)) for a, b in [(0, 1), (1, 0), (1, 1)]]
        chars += [(2, lambda r, s, k=k: 0.0 if s else 2 * math.cos(2 * math.pi * k * r / 16)) for k in range(1, 8)]
        out = [np.array([[d / n * chi(*el[mul[x, inv[y]]]) for y in range(n)] for x in range(n)]) for d, chi in chars]
        assert all(np.allclose(P @ P, P) for P in out) and np.allclose(sum(out), np.eye(n) - 1 / n)
        return out

    def setup(n, mul, frac, seed):  # the script's split and initialisation, with the seed free
        rng = np.random.default_rng(seed)
        a, b = (m.ravel() for m in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
        y = mul[a, b]
        perm, k = rng.permutation(n * n), int(round(frac * n * n))
        splits = [(a[i], b[i], y[i]) for i in (perm[:k], perm[k:])]
        init = [rng.normal(0.0, 1.4 / math.sqrt(H), size=shape) * 2.2 for shape in [(n, H), (n, H), (H, n)]]
        return splits + init

    for build, frac, published, epochs in [(g.build_S4, 0.60, 42, 2600), (g.build_D16, 0.55, 77, 2800)]:
        name, n, mul, projs = build()
        irr = per_irrep(name, n, mul, projs)
        saved = data[name]

        def measure(E):
            o = g.group_metric_observables(E, mul, projs)
            Ec = E - E.mean(axis=0)
            G = Ec @ Ec.T
            shares = [((P @ Ec) ** 2).sum() / (Ec ** 2).sum() for P in irr]
            off = [abs(s - np.trace(P) / (n - 1)) for s, P in zip(shares, irr)]
            return {"S_eff": o["S_eff"], "delta_bi": o["delta_bi"], "pw": o["pw_purity"],
                    "pw_irrep": float(sum(((P @ G @ P) ** 2).sum() for P in irr) / (G ** 2).sum()),
                    "off_max": float(max(off)), "off_sum": float(sum(off)), "norm": float(np.linalg.norm(Ec))}

        def train(args, wd, n_epochs, every):
            return [{"ep": x["ep"], "tr": x["tr_acc"], "te": x["te_acc"], **measure(x["E"])}
                    for x in g.train_group_mlp(n, H, mul, *args, wd, n_epochs=n_epochs, check_every=every)]

        def rho(rows, key):
            return g.spearman_corr(np.arange(len(rows)), np.array([r[key] for r in rows]))

        # E424, E426: untrained random embeddings already have the shares and a high block share.
        rng = np.random.default_rng(0)
        random = [measure(rng.normal(size=(n, H))) for _ in range(200)]
        mean = {k: float(np.mean([r[k] for r in random])) for k in ("pw", "pw_irrep", "delta_bi", "off_max")}

        keys = ("S_eff", "delta_bi", "pw", "pw_irrep")
        seen, closer, pre = {}, 0, {"pw": [], "S_eff": [], "norm": []}
        for seed in [published, *range(10)]:
            args = setup(n, mul, frac, seed)
            a, c = train(args, 1.2, epochs, 40), train(args, 0.0, epochs, 40)
            mem, onset, done = (next(r["ep"] for r in a if r[k] >= v) for k, v in
                                [("tr", 0.99), ("te", 0.25), ("te", 0.95)])
            for run, tag in [(a, "grok"), (c, "ctrl")]:
                window = [r for r in run if mem <= r["ep"] <= done]
                for k in keys:
                    seen.setdefault((tag, "rho", k), []).append(rho(window, k))
                    seen.setdefault((tag, "end", k), []).append(run[-1][k])
                seen.setdefault((tag, "te"), []).append(run[-1]["te"])
            assert c[-1]["tr"] > 0.99
            closer += a[-1]["off_sum"] < c[-1]["off_sum"]
            by = {r["ep"]: r for r in a}
            for k in pre:
                pre[k].append((by[onset][k] - by[mem][k]) / (a[-1][k] - by[mem][k]))
            assert all(1 - r["pw"] <= r["delta_bi"] ** 2 + 2e-4 for r in a + c)
            if seed == published:
                for run, key in [(a, "grok"), (c, "mem")]:
                    assert [r["S_eff"] for r in run] == [r["S_eff"] for r in saved[key]], "published run"
                assert a[0]["off_max"] < 0.015 and (mem, onset, done) == (80, saved["ep_ons"], saved["ep_don"])
                assert len([r for r in a if mem <= r["ep"] <= done]) == (27 if name == "S_4" else 8)
                assert by[onset]["te"] > 0.28
                assert all(abs(rho([r for r in c if mem <= r["ep"] <= done], k)) > 0.999 for k in keys)
                for wd in (0.0,):  # every epoch, not only every 40th: the control never goes backwards
                    fine = [r for r in train(args, wd, done, 1) if r["ep"] >= mem]
                    for k, sign, tol in [("S_eff", 1, 1e-9), ("delta_bi", -1, 1e-9), ("pw", 1, 1e-9)]:
                        assert np.all(sign * np.diff([r[k] for r in fine]) >= -tol), (name, k)

        def span(*k):
            return f"{min(seen[k]):+.3f}..{max(seen[k]):+.3f}"

        print(f"\n[E424-E428] #03 {name}, 11 seeds")
        print("    random embeddings: " + ", ".join(f"{k} {v:.3f}" for k, v in mean.items()))
        for k in keys:
            print(f"    {k:9s} rho grok {span('grok', 'rho', k)} ctrl {span('ctrl', 'rho', k)} | "
                  f"end grok {span('grok', 'end', k)} ctrl {span('ctrl', 'end', k)}")
        print(f"    test grok {span('grok', 'te')} ctrl {span('ctrl', 'te')}; grokked shares nearer "
              f"d^2/(n-1) than control on {closer}/11")
        print("    share of change made by onset: " + ", ".join(f"{k} {min(v):.2f}..{max(v):.2f}" for k, v in pre.items()))

        assert mean["off_max"] < 0.02 and mean["pw"] > (0.89 if name == "S_4" else 0.96)
        assert closer <= 7, "training does not systematically move the shares toward equipartition"
        if name == "S_4":
            assert closer < 6
        for k in ("S_eff", "delta_bi"):
            assert min(map(abs, seen["ctrl", "rho", k])) > 0.999, "the control is as monotone as the grokking run"
        assert min(seen["ctrl", "rho", "pw_irrep"]) > 0.999
        # What survives: the size of the change separates the two runs on every seed.
        assert min(seen["grok", "te"]) > 0.95 and max(seen["ctrl", "te"]) < 0.13
        assert max(seen["grok", "end", "delta_bi"]) < 0.19 < 0.28 < min(seen["ctrl", "end", "delta_bi"])
        assert min(seen["grok", "end", "pw_irrep"]) > 0.98 > 0.96 > max(seen["ctrl", "end", "pw_irrep"])
        assert min(seen["grok", "end", "S_eff"]) > max(seen["ctrl", "end", "S_eff"])


if __name__ == "__main__":
    d01_symmetry_not_sieve()
    d01_lattice_quantization()
    d01_moat_cutoff()
    d02_control_is_monotone_too()
    d03_random_embeddings_and_control()
    print("\nAll discovery checks hold.")

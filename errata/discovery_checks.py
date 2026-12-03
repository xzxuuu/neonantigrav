#!/usr/bin/env python3
"""
Runnable evidence for corrections to the research discoveries (ERRATA.md, "Discovery audit").

    python3 -B errata/discovery_checks.py        # NumPy, PyTorch (#07, #15, #16, #17, #18, #19, #20, #21, #22, #23, #24, #25), SciPy and mpmath (#14), about ten minutes on 10 cores (#08 adds about 4 s, #09 about 12 s, #10 about 1 s, #11 about 10 s, #12 about 55 s, #13 about 23 s, #14 about 5 s, #15 about 15 s, #16 about 10 s, #17 about 20 s, #18 about 8 s, #19 about 15 s, #20 about 12 s, #21 about 5 s, #22 about 4 s, #23 about 3 s, #24 about 3 s, #25 about 2 s; two #16 parts, one #18 part, one #19 part, one #20 part, one #21 part and one #22 part need the enwik8 bytes in ~/neonantigrav-artifacts-2026-11-29 and are skipped without them)

Reads the repository, writes nothing. Each check ends in assertions.
"""
import json
import math
import multiprocessing
import os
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


# Discovery #04's two experiments, as (group builder, training fraction, width, sphere radius, weight decay).
D04 = {"Z31": ("build_Z31", 0.45, 160, 16.0, 0.5), "S4": ("build_S4", 0.60, 180, 15.0, 1.4)}


def d04_run(job):
    """One run of the script's run_arm with a free seed, force strength, norm radius and step size."""
    import causal_grokking_geometry_discovery as g

    group, seed, arm, wd_on, lam, pinned, lr = job
    builder, frac, H, radius, wd = D04[group]
    _, n, mul, measure = getattr(g, builder)()
    true_grad = g.grad_S_eff
    if arm == "noise":  # a random direction, tangential and of the same size as the entropy gradient
        rng = np.random.default_rng(10_000 + seed)

        def random_tangential(M):
            S, grad = true_grad(M)
            Mc, D = M - M.mean(axis=0), rng.normal(size=M.shape)
            D -= D.mean(axis=0)
            D -= (D * Mc).sum() / (Mc * Mc).sum() * Mc
            return S, D * np.linalg.norm(grad) / np.linalg.norm(D)

        g.grad_S_eff = random_tangential
    try:
        r = g.run_arm(mul, measure, seed, frac, H, wd if wd_on else 0.0, lam, radius if pinned else None, lr=lr)
    finally:
        g.grad_S_eff = true_grad
    return (group, arm, seed), r


def d04_entropy_force():
    """E429-E435: what the entropy-gradient term does, over 20 seeds and against fairer controls."""
    import causal_grokking_geometry_discovery as g

    data = json.loads((ROOT / "research/causal_grokking_geometry_data.json").read_text())

    # E429: the orthogonality is Euler's identity for any function with S(cM) = S(M).
    g.verify_gradient_orthogonality()
    M = np.random.default_rng(1).normal(size=(9, 12))
    Mc = M - M.mean(axis=0)
    D = np.random.default_rng(2).normal(size=M.shape)

    def invariant(X):  # an arbitrary scale-invariant function, unrelated to spectra
        Xc = X - X.mean(axis=0)
        return float(np.sin((D * Xc).sum() / np.linalg.norm(Xc)))

    assert abs(invariant((1 + 1e-6) * Mc) - invariant((1 - 1e-6) * Mc)) / 2e-6 < 1e-6, "radial derivative"

    # The saved numbers behind the card.
    z, s = data["Z_31"]["arms"], data["S_4"]["arms"]
    assert data["headlines"]["z31_sphere_speedup"] == 2.16 and data["headlines"]["s4_sphere_speedup"] == 1.48
    assert abs(z["sphere_base"]["summary"]["std_t95"] / z["sphere_pro"]["summary"]["std_t95"] - 9.1) < 0.05
    assert s["sphere_anti"]["summary"]["mean_S_eff"] < 0.01 and s["sphere_anti"]["summary"]["mean_tr"] < 0.15

    seeds = range(20)
    lr = 5.5e-3
    jobs = []
    for group in D04:
        for seed in seeds:
            for arm, wd_on, lam, pinned, step in [
                ("base", False, 0.0, True, lr), ("pro0.1", False, 0.1, True, lr), ("pro0.5", False, 0.5, True, lr),
                ("pro2", False, 2.0, True, lr), ("noise", False, 0.5, True, lr), ("lr2", False, 0.0, True, 2 * lr),
                ("anti0.05", False, -0.05, True, lr),
                ("adamw_pro", True, 0.5 if group == "Z31" else 0.8, False, lr),
            ]:
                jobs.append((group, seed, arm, wd_on, lam, pinned, step))
        for seed in range(5):  # unpinned norm, no weight decay
            for lam in (0.0, 0.05, 0.5, 2.0):
                jobs.append((group, seed, f"free{lam}", False, lam, False, lr))
        for arm, wd_on, lam in [("base", False, 0.0), ("pro0.5", False, 0.5)]:  # one published seed
            jobs.append((group, 42, arm, wd_on, lam, True, lr))

    # One BLAS thread per worker; spawned workers read these when they import NumPy.
    os.environ.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with multiprocessing.get_context("spawn").Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        out = dict(pool.map(d04_run, jobs, chunksize=1))

    for group, saved in [("Z31", z), ("S4", s)]:
        for arm, key in [("base", "sphere_base"), ("pro0.5", "sphere_pro")]:
            assert out[group, arm, 42]["t_95"] == saved[key]["runs"][0]["t_95"], "published seed reproduces"

        def t95(arm):  # runs that never reach 95% are placed after the last checkpoint
            return np.array([out[group, arm, k]["t_95"] or 2225 for k in seeds])

        def grokked(arm):
            return int(sum(out[group, arm, k]["t_95"] is not None for k in seeds))

        def wins(a, b):
            return int((t95(a) < t95(b)).sum()), int((t95(a) > t95(b)).sum())

        def col(arm, key):
            return [out[group, arm, k][key] for k in seeds]

        print(f"\n[E430-E434] #04 {group}, 20 seeds (grokked, median T95, faster/slower than the baseline)")
        for arm in ("base", "pro0.1", "pro0.5", "pro2", "noise", "lr2", "anti0.05"):
            print(f"    {arm:9s} {grokked(arm):2d}/20  {np.median(t95(arm)):6.0f}  {wins(arm, 'base')}")
        print(f"    force 0.5 vs random tangential {wins('pro0.5', 'noise')}, vs doubled step {wins('pro0.5', 'lr2')}")

        # E431: the unperturbed norm-pinned run groks, so the force is not needed.
        assert grokked("base") >= 17
        # E431: a weak reversed force does not block grokking.
        assert grokked("anti0.05") >= 12
        # E430, E432: the speed-up over 20 seeds is smaller than the 4-seed and 3-seed figures.
        ratio = np.median(t95("base")) / np.median(t95("pro0.5"))
        assert 1.25 < ratio < (1.6 if group == "Z31" else 1.45)
        assert wins("pro0.5", "noise")[0] >= 18, "a random tangential push of the same size does less"
        if group == "Z31":
            assert all(wins(a, "base")[0] >= 13 and wins(a, "base")[1] <= 5 for a in ("pro0.1", "pro0.5", "pro2"))
            assert wins("lr2", "pro0.5")[0] == 20, "doubling the step size beats the force on every seed"
            assert np.std([t for t in col("base", "t_95") if t]) / np.std(col("pro0.5", "t_95")) < 4
        else:
            assert wins("pro0.5", "base")[0] >= 13
            assert all(wins(a, "base")[0] <= 12 for a in ("pro0.1", "pro2")), "other strengths: no clear gain"
            assert grokked("lr2") < 10

        # E433: the maximal-entropy, zero-defect Gram matrix also occurs in runs that generalise.
        order = 31 if group == "Z31" else 24
        assert min(col("adamw_pro", "S_eff_final")) > math.log(order - 1) - 1e-3
        assert max(col("adamw_pro", "delta_sym_final")) < 0.002
        assert min(col("adamw_pro", "te_final")) > 0.95
        assert min(col("pro0.5", "delta_sym_final")) > 0.05, "the pinned-sphere runs do not reach that point"

        # E434: with a free norm and no weight decay no run groks, with or without the force.
        free = [r for (gr, arm, _), r in out.items() if gr == group and arm.startswith("free")]
        assert len(free) == 20 and all(r["t_95"] is None and r["best_te"] < 0.35 for r in free)


def d05_run(job):
    """One training run of Discovery #05 (module level so that a spawned process can find it)."""
    import beyond_groups_grokking_discovery as g

    table, tag, kw = job
    mul = {"Z32": lambda: g.build_Z(32), "D16": lambda: g.build_D(16),
           "Q32": lambda: g.direct_prod(g.build_cd_loop(4), g.build_Z(4)), "M32": g.build_chein_M32,
           "O32": lambda: g.direct_prod(g.build_cd_loop(8), g.build_Z(2))}[table]()
    quot = {"Q32": lambda y: ((y // 4) % 4) * 4 + (y % 4), "O32": lambda y: ((y // 2) % 8) * 2 + (y % 2)}.get(table)
    r = g.train_algebra(mul, quot_fn=quot, **kw)
    return (table, tag, kw["seed"]), r


def d05_moufang_and_octonion():
    """E436-E442: what the order-32 ladder supports."""
    import beyond_groups_grokking_discovery as g

    saved = json.loads((ROOT / "research/beyond_groups_grokking_data.json").read_text())

    # E442: degrees, coboundaries, associators and the Moufang identity, computed here.
    rows = g.audit_cayley_dickson_cohomology()
    assert [r["f2_degree"] for r in rows] == [2, 2, 3, 4]
    assert [r["cocycle_3_nz"] for r in rows] == [0, 0, 168, 1848]
    M = g.build_chein_M32()
    O = g.direct_prod(g.build_cd_loop(8), g.build_Z(2))
    x, y, z = np.meshgrid(*[np.arange(32)] * 3, indexing="ij")
    for table, assoc in [(M, 16128), (O, 10752)]:
        assert int((table[table[x, y], z] != table[x, table[y, z]]).sum()) == assoc
        assert np.array_equal(table[z, table[x, table[z, y]]], table[table[table[z, x], z], y]), "Moufang"
    # E441: Q8 x Z4 has a non-cyclic centre (order 8), so no faithful irrep.
    Q = g.direct_prod(g.build_cd_loop(4), g.build_Z(4))
    centre = [a for a in range(32) if np.array_equal(Q[a], Q[:, a])]
    assert len(centre) == 8 and all(Q[Q[a, a], Q[a, a]] == 0 for a in centre)

    # E438: untrained embeddings, and the written Pi_PW.
    rng = np.random.default_rng(0)
    obs = [g.loop_metric_observables(rng.normal(0, 200 ** -0.5, (32, 200)), M, is_M32=True)[0] for _ in range(200)]
    pur, two = [np.array([o[k] for o in obs]) for k in ("d8_coset_pw_purity", "d8_coset_nonab_frac")]
    print(f"\n[E438] #05 untrained: block purity {pur.mean():.4f}, 2-D share {two.mean():.4f}")
    assert 0.975 < pur.mean() < 0.981 and 0.79 < two.mean() < 0.81
    assert np.allclose(g.P1_D8 + g.P2_D8, np.eye(16)), "summed over all irreps the energy fraction is 1"

    seeds = range(4)
    traj = dict(record_traj=True, is_M32=True)
    jobs = [(t, "base", dict(seed=s)) for t in ("Z32", "D16", "Q32", "M32") for s in seeds]
    jobs += [(t, "lr2", dict(seed=s, lr=1.1e-2)) for t in ("D16", "M32") for s in seeds]
    jobs += [("O32", tag, dict(seed=s, **kw)) for s in seeds[:3]
             for tag, kw in [("base", {}), ("wd.3", dict(wd=0.3)), ("wd2.4", dict(wd=2.4)), ("f.8", dict(train_frac=0.8))]]
    jobs += [("Q32", "f.4", dict(seed=s, train_frac=0.4)) for s in seeds[:3]]
    jobs += [("M32", tag, dict(seed=s, wd=wd, **traj)) for s in (42, 0) for tag, wd in [("grok", 1.2), ("ctrl", 0.0)]]

    os.environ.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with multiprocessing.get_context("spawn").Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        out = dict(pool.map(d05_run, jobs, chunksize=1))

    def col(table, tag, key, n=4):
        return [out[table, tag, s][key] for s in range(n)]

    # E436: at equal settings M32 is earlier on every seed; a doubled step on D16 overtakes it.
    for table in ("Z32", "D16", "Q32"):
        assert all(m < o for m, o in zip(col("M32", "base", "t_95"), col(table, "base", "t_95"))), table
    assert all(m <= o for m, o in zip(col("M32", "lr2", "t_95"), col("D16", "lr2", "t_95")))
    assert np.median(col("D16", "lr2", "t_95")) < np.median(col("M32", "base", "t_95"))

    # E439, E440: the stall level moves; more data removes it; Q8xZ4 shows the same shape.
    low, base, high = [np.mean(col("O32", t, "te_final", 3)) for t in ("wd.3", "base", "wd2.4")]
    print(f"[E439] #05 O32 test accuracy at wd 0.3 / 1.2 / 2.4: {low:.3f} / {base:.3f} / {high:.3f}")
    assert low < 0.3 < base < 0.55 < high < 0.75
    assert all(t is None for t in col("O32", "base", "t_95", 3))
    assert min(col("O32", "base", "best_quot", 3)) > 0.99
    assert all(t is not None for t in col("O32", "f.8", "t_95", 3))
    assert all(t is None for t in col("Q32", "f.4", "t_95", 3))
    assert np.mean(col("Q32", "f.4", "best_quot", 3)) > 0.95 > 0.9 > np.mean(col("Q32", "f.4", "te_final", 3))

    # E437, E438: the weight-decay-0 control.
    for seed in (42, 0):
        end = {}
        for tag in ("grok", "ctrl"):
            run = out["M32", tag, seed]["traj"]
            post = [p for p in run if p["ep"] >= 80]
            rho = {k: g.spearman_rho([p["ep"] for p in post], [p[k] for p in post]) for k in ("S_eff", "delta_bi")}
            if tag == "ctrl":
                assert rho["S_eff"] > 0.998 and rho["delta_bi"] < -0.999, "the control is monotone too"
            end[tag] = run[-1]
        assert end["ctrl"]["delta_bi"] > 0.25 > 0.13 > end["grok"]["delta_bi"]
        assert pur.max() < end["ctrl"]["d8_coset_pw_purity"] < end["grok"]["d8_coset_pw_purity"]
    assert out["M32", "grok", 42]["traj"] == saved["ladder"]["M32"]["rep_traj"], "published run"
    print("[E436-E442] #05 assertions hold")


def d06_copy():
    """Discovery #06's script, run from memory with the readout's penalty ratio added to its result."""
    path = ROOT / "research/schatten_octonion_grokking_discovery.py"
    old = '"seed": seed,\n        "t_95"'
    new = ('"ratio": float(np.mean([np.sum(W * W) for W in params[2:]]) / np.sum(sv ** (2.0 / len(params[2:]))))'
           ' if arch.startswith("bilin_d") else None,\n        ' + old)
    src = path.read_text()
    assert src.count(old) == 1
    ns = {"__name__": "d06_copy", "__file__": str(path)}
    exec(compile(src.replace(old, new), str(path), "exec"), ns)
    return ns


def d06_run(job):
    tag, seed, kw = job
    g = d06_copy()
    O = g["direct_prod"](g["build_cd_loop"](8), g["build_Z"](2))
    r = g["train_model"](O, lambda y: ((y // 2) % 8) * 2 + (y % 2), seed=seed, **kw)
    return (tag, seed), r


def d06_factored_readout():
    """E443-E450: what the depth-d readout comparison supports (octonion table, 55% of pairs)."""
    g = d06_copy()
    saved = json.loads((ROOT / "research/schatten_octonion_grokking_data.json").read_text())

    # E443: the balanced factorisation attains the penalty; a rescaled one with the same product costs more.
    rng = np.random.default_rng(0)
    M = rng.normal(size=(40, 24))
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    A, B = U * np.sqrt(s), np.sqrt(s)[:, None] * Vt
    G = rng.normal(size=(24, 24)) + 5 * np.eye(24)
    A2, B2 = A @ G, np.linalg.solve(G, B)
    assert np.allclose(A2 @ B2, M) and np.sum(A ** 2) + np.sum(B ** 2) < np.sum(A2 ** 2) + np.sum(B2 ** 2)
    assert math.isclose((np.sum(A ** 2) + np.sum(B ** 2)) / 2, s.sum())
    ids = [v["identity_rel_err"] for v in saved["schatten_identity"].values()]
    assert max(ids) == 2.39e-16

    # E448: the rank 8 is that of the 8x8 octonion sign matrix.
    sign = np.array([[g["cd_mul_signed"](8, i, j)[0] for j in range(8)] for i in range(8)])
    assert np.linalg.matrix_rank(sign) == 8

    def kw(arch, wd, lr=4e-3):
        return dict(arch=arch, wd=wd, lr=lr, train_frac=0.55, n_epochs=3200)

    arms = {"quad": kw("quad", 4.0), "d1": kw("bilin_d1", 2.0, 1.6e-2), "d2": kw("bilin_d2", 2.0),
            "d2wd4": kw("bilin_d2", 4.0), "d3": kw("bilin_d3", 2.2), "d3t": kw("bilin_d3", 4.0, 8e-3),
            "relu": kw("bilin_relu", 2.2), "relu4": kw("bilin_relu", 4.0),
            "d1wd0": kw("bilin_d1", 0.0), "d2wd0": kw("bilin_d2", 0.0)}
    jobs = [(t, k, v) for t, v in arms.items() for k in range(3)]
    jobs += [("d3", 42, arms["d3"]), ("d2", 42, arms["d2"])]
    os.environ.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with multiprocessing.get_context("spawn").Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        out = dict(pool.map(d06_run, jobs, chunksize=1))

    for arch, tag in [("bilin_d2", "d2"), ("bilin_d3", "d3")]:
        pub = saved["octonion_shootout"][arch]["runs"][0]
        assert all(out[tag, 42][k] == pub[k] for k in ("t_95", "te_final", "eff_rank_W")), "published run"

    te = {t: np.mean([out[t, k]["te_final"] for k in range(3)]) for t in arms}
    ratio = {t: np.mean([out[t, k]["ratio"] for k in range(3)]) for t in ("d2", "d3", "d2wd4", "d2wd0")}
    print("\n[E443-E450] #06 test accuracy, seeds 0-2: " + ", ".join(f"{t} {v:.3f}" for t, v in te.items()))
    print("    sum of factor norms / variational minimum: " + ", ".join(f"{t} {v:.3f}" for t, v in ratio.items()))

    # E444: near the minimum at the published settings, not at the stronger decay that does better.
    assert ratio["d2"] < 1.1 and ratio["d3"] < 1.1 and ratio["d2wd4"] > 1.25
    # E445 (kept): two factors beat one and the quadratic MLP, with those two tuned; decay is needed.
    assert min(te["d2"], te["d2wd4"]) > max(te["d1"], te["quad"]) + 0.15
    assert te["d2wd0"] < te["d1wd0"] < 0.45
    # E446: tuned Bilinear-ReLU matches depth 2.
    assert te["relu"] < te["d2"] and abs(te["relu4"] - te["d2wd4"]) < 0.04
    # E447: depth 3 is low at the published setting and not at another.
    assert te["d3"] < 0.85 < 0.9 < te["d3t"]
    # E448: a published run above 95% test with fewer than 8 singular values above 1% of the largest.
    pub3 = saved["octonion_shootout"]["bilin_d3"]
    assert sum(v > 0.01 for v in pub3["rep_sv"]) == 7 and pub3["runs"][0]["te_final"] > 0.95
    # E449: the Latin control was run at depth 3 only and sits near 1/32.
    assert abs(saved["latin_control"]["mean_te"] - 1 / 32) < 0.01
    print("[E443-E450] #06 assertions hold")


def d07_copy():
    """Discovery #07's script, run from memory with a free step size, data fraction and a random push."""
    path = ROOT / "research/grand_unification_grokking_discovery.py"
    src = path.read_text()

    def sub(old, new, count=1):
        nonlocal src
        assert src.count(old) == count, old
        src = src.replace(old, new)

    sub("n_epochs=2800, record_traj=False):", 'n_epochs=2800, record_traj=False, lr=4e-3, push="entropy"):')
    sub("lr=4e-3, betas=(0.9, 0.98), weight_decay=wd)", "lr=lr, betas=(0.9, 0.98), weight_decay=wd)")
    sub("if lam != 0.0:", 'if lam != 0.0 and push == "entropy":')
    sub("        loss.backward()\n        opt.step()\n\n        if ep % 40 == 0 or ep == n_epochs:\n            te_a, q_a, er, Se",
        '        loss.backward()\n        if push == "random":\n            random_push(E, lam, gen); random_push(E2, lam, gen)\n'
        "        opt.step()\n\n        if ep % 40 == 0 or ep == n_epochs:\n            te_a, q_a, er, Se")
    sub("    def eval_now():", "    gen = torch.Generator().manual_seed(seed + 10**6)\n\n    def eval_now():")
    src += """
def random_push(M, lam, gen):  # a tangential direction with the norm of the entropy term's gradient
    X = M.detach().clone().requires_grad_(True)
    g, = torch.autograd.grad(lam * torch_S_eff(X), X)
    Mc = M.detach() - M.detach().mean(0)
    D = torch.randn(M.shape, generator=gen)
    D -= D.mean(0)
    D -= (D * Mc).sum() / (Mc * Mc).sum() * Mc
    M.grad += D * g.norm() / D.norm()
"""
    ns = {"__name__": "d07_copy", "__file__": str(path)}
    exec(compile(src, str(path), "exec"), ns)
    ns["torch"].set_num_threads(1)
    return ns


def d07_tables(g):
    cd, Z, times = g["build_cd_loop"], g["build_Z"], g["direct_prod"]
    return {"Z32": (Z(32), None), "D16": (g["build_D"](16), None),
            "Q32": (times(cd(4), Z(4)), lambda y: ((y // 4) % 4) * 4 + (y % 4)),
            "O32": (times(cd(8), Z(2)), lambda y: ((y // 2) % 8) * 2 + (y % 2)), "S32": (cd(16), lambda y: y % 16)}


def d07_run(job):
    kind, table, tag, seed, kw = job
    g = d07_copy()
    if kind == "a5":
        r = g["run_A5_experiment"](*g["build_A5_with_projectors"](), seed=seed, record_traj=True, **kw)
    else:
        fn = "run_ricci_schatten" if kind == "rs" else "run_transformer"
        r = g[fn](*d07_tables(g)[table], seed=seed, **kw)
        del r["traj"]
    return (kind, table, tag, seed), r


def d07_entropy_a5_transformer():
    """E451-E463: what the third module-by-module follow-up supports."""
    g = d07_copy()
    saved = json.loads((ROOT / "research/grand_unification_grokking_data.json").read_text())

    # E453: the 15.8 is a ratio of standard deviations over four seeds.
    arms = saved["ricci_schatten_duality"]["O32"]["arms"]
    sd = {k: arms[k]["summary"]["std_te"] for k in ("base", "pro")}
    assert arms["pro"]["summary"]["n_seeds"] == 4 and abs(sd["base"] / sd["pro"] - 15.8) < 0.1

    # E457, E459: untrained A5 embeddings, and the written Pi_PW.
    mul, projs = g["build_A5_with_projectors"]()
    assert np.allclose(sum(P for _, P in projs.values()), np.eye(60)), "summed over all irreps the fraction is 1"
    rng = np.random.default_rng(0)
    obs = [g["a5_observables"](rng.normal(0, 1 / 16, (60, 256)), mul, projs) for _ in range(300)]
    pred = np.array([0, 9, 9, 16, 25]) / 59

    def off(o):
        return float(np.abs(np.array(list(o["irreps"].values())) - pred).max())

    untrained = {k: np.mean([o[k] for o in obs]) for k in ("delta_bi", "pw_purity")}
    assert np.mean([off(o) for o in obs]) < 0.01 and untrained["pw_purity"] < 0.88

    rs = {"base": {}, "pro": {"lam": 0.5}, "rand": {"lam": 0.5, "push": "random"}, "lr16": {"lr": 1.6e-2},
          "wd4pro": {"wd": 4.0, "lam": 0.5}, "anti": {"lam": -0.3}}
    jobs = [("rs", t, tag, s, kw) for t in ("O32", "S32") for tag, kw in rs.items() for s in range(3)]
    jobs += [("rs", "O32", "pub", 42, {})]
    jobs += [("a5", None, tag, s, {"wd": wd}) for tag, wd in [("grok", 1.4), ("ctrl", 0.0)] for s in range(3)]
    jobs += [("tf", t, "base", s, {"wd": 1.0 if t == "Z32" else 0.8}) for t in ("Z32", "D16", "Q32", "O32", "S32")
             for s in range(3)]
    os.environ.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with multiprocessing.get_context("spawn").Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        out = dict(pool.map(d07_run, jobs, chunksize=1))

    def col(kind, table, tag, key):
        return [out[kind, table, tag, s][key] for s in range(3)]

    te = {(t, a): np.mean(col("rs", t, a, "te_final")) for t in ("O32", "S32") for a in rs}
    print("\n[E451-E456] #07 test accuracy, seeds 0-2: " + ", ".join(f"{t} {a} {v:.3f}" for (t, a), v in te.items()))
    assert abs(out["rs", "O32", "pub", 42]["te_final"] - arms["base"]["runs"][0]["te_final"]) < 0.02, "published run"
    # E452 (kept): the term helps at equal settings and a random push does not.
    for t in ("O32", "S32"):
        assert te[t, "pro"] > te[t, "base"] + 0.05 > te[t, "rand"], t
    assert te["S32", "wd4pro"] > 0.85 and all(x is None for x in col("rs", "S32", "wd4pro", "t_95"))
    # E452: a faster-learning baseline solves O32 without the term.
    assert te["O32", "lr16"] > 0.95 and all(x is not None for x in col("rs", "O32", "lr16", "t_95"))
    # E454: the negative sign collapses the embeddings.
    assert max(col("rs", "O32", "anti", "S_eff")) < 1.0 < 2.5 < min(col("rs", "O32", "base", "S_eff"))
    # E455: no lock at 8: the sedenion rank is near 8 too, and the faster baseline sits below 7.
    assert np.mean(col("rs", "S32", "pro", "eff_rank_W")) < 10 and np.mean(col("rs", "O32", "lr16", "eff_rank_W")) < 7

    # E457-E459: A5 with and without weight decay.
    end = {}
    for tag in ("grok", "ctrl"):
        runs = [out["a5", None, tag, s] for s in range(3)]
        assert all((r["t_95"] is not None) == (tag == "grok") for r in runs)
        end[tag] = {k: np.mean([r["obs_final"][k] for r in runs]) for k in ("delta_bi", "pw_purity")}
        end[tag]["off"] = np.mean([off(r["obs_final"]) for r in runs])
        if tag == "ctrl":
            for r in runs:
                post = [p for p in r["traj"] if p["ep"] >= 80]
                for k, sign in [("S_eff", 1), ("delta_bi", -1), ("pw_purity", 1)]:
                    rho = g["spearman_rho"]([p["ep"] for p in post], [p[k] for p in post])
                    assert abs(rho - sign) < 1e-9, "the control is monotone too"
    print(f"[E457-E459] #07 A5 worst share error: untrained {np.mean([off(o) for o in obs]):.4f}, "
          f"wd=0 {end['ctrl']['off']:.4f}, grokked {end['grok']['off']:.4f}")
    assert end["grok"]["off"] > end["ctrl"]["off"] > np.mean([off(o) for o in obs])
    assert end["grok"]["delta_bi"] < end["ctrl"]["delta_bi"] < untrained["delta_bi"]
    assert end["grok"]["pw_purity"] > 0.96 > 0.93 > end["ctrl"]["pw_purity"] > untrained["pw_purity"]

    # E460 (single-threaded runs, loose bounds): groups without a sign cocycle fail in the Transformer too.
    full = {t: np.mean(col("tf", t, "base", "te_final")) for t in ("Z32", "D16", "Q32", "O32", "S32")}
    quot = {t: np.mean(col("tf", t, "base", "best_quot")) for t in ("Q32", "O32", "S32")}
    print("[E460] #07 Transformer, seeds 0-2: " + ", ".join(f"{t} {v:.3f}" for t, v in full.items()))
    assert all(x is not None for x in col("tf", "Z32", "base", "t_95"))
    for t in ("D16", "Q32", "O32", "S32"):
        assert all(x is None for x in col("tf", t, "base", "t_95")) and full[t] < 0.85, t
    assert min(quot.values()) > 0.9
    print("[E451-E463] #07 assertions hold")


def d08_lattice_energy_and_cliff():
    """E464-E470: the "decomposition" is a subtraction, the monotonicity is the Lovász condition, the cliff is the shortest-vector threshold."""
    import lattice_ricci_flow_discovery as L

    saved = json.loads((ROOT / "research/lattice_ricci_flow_data.json").read_text())
    rng = np.random.default_rng(8)

    # E464: E_shear is defined as E_Riem - E_Cartan, so the sum is an identity. Its sign is Kostant's convexity theorem
    # (the log Gram-Schmidt profile is majorised by the log eigenvalues); it is 0 for orthogonal bases.
    for n in (4, 9, 16):
        B = rng.normal(size=(n, n)) * np.exp(rng.normal(size=n))[:, None]
        _, bn = L.qr_gso(B)
        m = L.iwasawa_metrics(B, bn)
        assert m["E_shear"] >= -1e-9 and abs(m["E_riem"] - m["E_cartan"] - m["E_shear"]) < 1e-12
    _, bn = L.qr_gso(np.diag([1.0, 5.0, 0.2]))
    assert abs(L.iwasawa_metrics(np.diag([1.0, 5.0, 0.2]), bn)["E_shear"]) < 1e-12

    # E465: a swap changes two entries of the log profile and keeps their sum, so the closed form is algebra, and the
    # sign follows from the Lovász condition alone (delta <= 1). No lattice is needed: sample the profile directly.
    def swap_change(delta, bad):
        for _ in range(100000):
            d = np.exp(rng.normal(size=2) * 3)                      # d_{k-1}, d_k
            mu2 = rng.uniform(0, 0.25)
            if d[1] < (delta - mu2) * d[0]:
                a, b, a2 = math.log(d[0]), math.log(d[1]), math.log(d[1] + mu2 * d[0])
                dE = 0.5 * (a2 ** 2 + (a + b - a2) ** 2 - a ** 2 - b ** 2)     # half the change of the sum of squares
                assert abs(dE - (-(a - a2) * (a2 - b))) < 1e-9 * (1 + abs(dE))
                if (dE >= 0) == bad:
                    return True
                assert bad, "a swap allowed by delta <= 1 raised E_Cartan"
        return False
    assert not swap_change(0.99, True) and not swap_change(1.0, True)
    assert swap_change(1.6, True), "with delta > 1 the swap condition no longer forces a decrease"

    # E466: the saved counts reproduce (E8+E8 and knapsack, seed 0) and deep insertion is not monotone.
    for fid, gen in [("E8x2", lambda: L.build_E8_plus_E8(100, 0)), ("knapsack", lambda: L.build_knapsack(20, 0)[0])]:
        for mode in ("standard", "greedy_lov", "cartan_geo", "deep_lll"):
            r = L.run_lattice_flow(gen(), mode=mode, delta=0.99, max_swaps=5000)
            assert r["swaps"] == saved["benchmarks"][fid]["modes"][mode]["runs"][0]["swaps"], (fid, mode)
            if mode != "deep_lll":
                assert r["cartan_mono_pct"] == 100.0, (fid, mode)
    assert min(saved["benchmarks"][f]["modes"]["deep_lll"]["summary"]["mean_cartan_mono"] for f in saved["benchmarks"]) < 90
    ta = saved["theorem_audit"]
    n_swaps = sum(sum(r["swaps"] for r in saved["benchmarks"][f]["modes"][m]["runs"])
                  for f in saved["benchmarks"] for m in ("standard", "cartan_geo", "greedy_lov"))
    assert n_swaps == ta["total_lovasz_swaps"] == 53372
    # E467: fewer swaps, same quality within about 2%; the E8+E8 and knapsack output is the same or slightly longer.
    for fid in saved["benchmarks"]:
        mo = saved["benchmarks"][fid]["modes"]
        assert mo["greedy_lov"]["summary"]["mean_swaps"] < mo["standard"]["summary"]["mean_swaps"]
        assert abs(mo["greedy_lov"]["summary"]["mean_b1"] / mo["standard"]["summary"]["mean_b1"] - 1) < 0.02
    assert saved["benchmarks"]["kyber24"]["modes"]["deep_lll"]["summary"]["mean_swaps"] > \
        saved["benchmarks"]["kyber24"]["modes"]["greedy_lov"]["summary"]["mean_swaps"]

    # E468-E469: the toy "LWE cliff" is where the planted vector stops being the shortest one.
    for sig, expect in [(14.0, 1.0), (75.0, 0.0)]:
        hit, ratio = [], []
        for t in range(3):
            B0, tgt, _ = L.build_kannan_lwe(12, 8, 3329, sig, seed=1000 * int(sig) + t)
            hit.append(L.check_lwe_recovered(L.run_lattice_flow(B0, "standard", 0.99, 4000)["B_reduced"], tgt))
            d = len(B0)
            gh = math.sqrt(d / (2 * math.pi * math.e)) * math.exp(np.sum(np.log(np.linalg.svd(B0, compute_uv=False))) / d)
            ratio.append(np.linalg.norm(tgt) / gh)
        assert np.mean(hit) == expect and (np.mean(ratio) < 0.6 if expect else np.mean(ratio) > 1.5), (sig, hit, ratio)
    print("[E464-E470] #08 identity, closed form and cliff checks hold")


def d09_toric_threshold_and_winding():
    """E471-E478: the 10.30% match is two exact ties on one grid point, and winding crosses wherever the radius puts it."""
    import qec_tda_threshold_discovery as q

    saved = json.loads((ROOT / "research/qec_tda_threshold_data.json").read_text())
    at = {L: next(r for r in saved["fss"][L] if r["p"] == 0.103) for L in ("8", "12", "16")}
    assert {r["P_L"] for r in at.values()} == {0.3136}, "69 of 220 failures at all three sizes"
    assert at["8"]["P_wind"] == at["16"]["P_wind"] == 0.75, "165 of 220 windings at L = 8 and 16"
    iso = saved["noise_models"]["iso"]
    assert (iso["p_c_mwpm"], iso["p_wind_r2"]) == (0.1102, 0.082), "same noise, same file, other sizes"
    near = next(s for s in saved["torus_snapshots"] if s["p"] == 0.103)
    assert not near["has_h1_winding"], "the near-threshold snapshot does not wind"

    # E472: the winding crossing is set by the radius.
    rng = np.random.default_rng(9)
    wind = {}
    for L in (12, 32):
        for p in (0.045, 0.08):
            hit = {1: 0, 2: 0, 3: 0}
            for _ in range(200):
                pts = q.sample_toric_noise(L, p, rng, "iso")[2]
                for r in hit:
                    hit[r] += q.vr_torus_winding(pts, L, rad=r)[0]
            wind[L, p] = {r: h / 200 for r, h in hit.items()}
    print("\n[E472] P_wind by (L, p) and radius:", wind)
    assert max(w[1] for w in wind.values()) < 0.02, "radius 1 does not wind"
    assert wind[32, 0.08][2] < wind[12, 0.08][2] - 0.2 and wind[32, 0.08][3] > 0.95, "p = 8% is below r=2 and above r=3"
    assert wind[32, 0.045][3] < wind[12, 0.045][3] and wind[32, 0.045][2] < 0.02, "p = 4.5% is below both"

    # E475: under the burst model p is not the error rate per qubit; at an equal rate MWPM still does worse.
    p_burst = 0.095
    q_rate = (1 - (1 - p_burst) * (1 - p_burst / 2) ** 2) / 2
    measured = np.mean([q.sample_toric_noise(64, p_burst, rng, "burst")[0].mean() for _ in range(400)])
    assert abs(measured - q_rate) < 0.001 < p_burst - q_rate, (measured, q_rate)
    fail = {}
    for kind, p in (("iso", q_rate), ("burst", p_burst)):
        shots = (q.sample_toric_noise(12, p, rng, kind) for _ in range(600))
        fail[kind] = sum(q.mwpm_decode(eh, ev, pts, 12) for eh, ev, pts in shots) / 600
    print(f"[E475] per-qubit rate {q_rate:.4f}, L=12 MWPM failure: {fail}")
    assert fail["burst"] > fail["iso"] + 0.05, fail

    # E476: neighbouring syndromes are positively correlated, and beta_0 never exceeds the null's.
    fields = np.zeros((600, 32, 32))
    for field in fields:
        for r, c in q.sample_toric_noise(32, 0.095, rng, "iso")[2]:
            field[r, c] = 1
    cov = np.mean(fields * np.roll(fields, 1, axis=2)) - fields.mean() ** 2
    u = 1 - 2 * 0.095
    assert cov > 0.015 and abs(cov - (u ** 6 - u ** 8) / 4) < 0.003, cov
    for p in (0.12, 0.15):
        d0 = []
        for _ in range(500):
            pts = q.sample_toric_noise(14, p, rng, "iso")[2]
            null = [divmod(int(x), 14) for x in rng.choice(196, size=len(pts), replace=False)]
            d0.append(q.exact_f2_betti(pts, 14, 2)[0] - q.exact_f2_betti(null, 14, 2)[0])
        print(f"[E476] beta_0 excess at p={p}: {np.mean(d0):+.3f}")
        assert np.mean(d0) < 0, (p, np.mean(d0))
    print("[E471-E479] #09 tie, radius, burst-rate and correlation checks hold")


def d10_e8_paradox_and_equal_rate():
    """E480-E485: both rotation effects are real on one synthetic source; the compression headlines are not what they were called."""
    import hutter_e8_mdl_discovery as h

    # The theta series, counted directly: doubled coordinates y, all of one parity, sum(y) = 0 mod 4, |y|^2 = 8m.
    top = 8
    count = [0] * (top + 1)
    for parity in (0, 1):
        states = {(0, 0): 1}  # (|y|^2, sum y mod 4) -> number of vectors
        for _ in range(8):
            new = {}
            for (n2, s), c in states.items():
                for y in range(-16, 17):
                    if y % 2 == parity and n2 + y * y <= 8 * top:
                        k = (n2 + y * y, (s + y) % 4)
                        new[k] = new.get(k, 0) + c
            states = new
        for m in range(1, top + 1):
            count[m] += states.get((8 * m, 0), 0)
    assert count[1:] == [h.e8_shell_count(m) for m in range(1, top + 1)] and count[1] == 240

    # One synthetic source (Gaussian with 1.5% entries ten times larger), compared at EQUAL rate.
    penalty, gain = [], []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((4000, 64))
        x[rng.random(x.shape) < 0.015] *= 10.0
        x /= np.std(x)
        snr = {}
        for mode in ("e8_raw", "e8_fwht"):
            pts = [h.quantize_tensor_np(x, mode, s) for s in (0.55, 0.75, 1.0, 1.35, 1.8, 2.4)]
            snr[mode] = float(np.interp(2.0, [p[1] / x.size for p in pts], [p[3] for p in pts]))
        penalty.append(snr["e8_fwht"] - snr["e8_raw"])
        best = [max(h.quantize_e8_fixed_shell(x[:2000], s, use_fwht=u, max_m=4) for s in (0.55, 0.75, 1.0))
                for u in (False, True)]
        gain.append(best[1] - best[0])
    print(f"\n[E480] #10 synthetic source: rotation at equal rate {min(penalty):+.2f}..{max(penalty):+.2f} dB, "
          f"with the m<=4 codebook {min(gain):+.2f}..{max(gain):+.2f} dB (3 seeds)")
    assert max(penalty) < -1.4 and min(gain) > 2.8

    d = json.loads((ROOT / "research/hutter_e8_mdl_data.json").read_text())
    par = d["module1_e8_theory"]["outlier_paradox"]
    fixed, var = par["fixed_rate_bounded_m4"][1], par["variable_rate_mdl"][2]
    assert (fixed["scale"], var["scale"]) == (0.75, 1.0), "the two halves of 4.74 dB are at different scales"
    assert abs(fixed["fwht_fixed_gain_db"] - var["fwht_mdl_penalty_db"] - 4.74) < 0.01

    # The "-1.26 bpb win": both codes cost more than 7.5 bits per byte, against 2.29 for lzma.
    m = d["module2_enwik_mdl"]
    low = {k: v[0] for k, v in m["m_med_ptq_sweep_400k"].items()}
    assert abs(low["scalar"]["total_mdl_bpb"] - low["e8_fwht"]["total_mdl_bpb"] - 1.26) < 0.01
    assert min(p["total_mdl_bpb"] for p in low.values()) > 7.5 and d["baselines"]["lzma9_bpb"] < 2.3
    assert all(v[0]["mean_kurt_raw"] < 3.5 for v in m["m_med_ptq_sweep_400k"].values()), "trained weights are not heavy-tailed"
    # At each method's best point scalar wins. E8 spends more bits at the same scale for the same data cost.
    best = m["exact_full_2mb_results"]
    assert best["med_scalar"]["total_mdl_bpb"] < best["med_e8_fwht"]["total_mdl_bpb"] < best["med_e8_raw"]["total_mdl_bpb"]
    assert abs(best["med_scalar"]["data_bpb"] - best["med_e8_raw"]["data_bpb"]) < 0.002
    assert best["med_e8_raw"]["avg_bpw"] - best["med_scalar"]["avg_bpw"] > 0.15
    # The fine-tune observation that holds: scalar ahead of E8 afterwards, behind it before.
    sweep = m["m_med_ptq_sweep_400k"]
    assert sweep["e8_raw"][2]["total_mdl_bpb"] < sweep["scalar"][2]["total_mdl_bpb"]
    assert best["med_scalar_qat"]["total_mdl_bpb"] < best["med_e8_qat"]["total_mdl_bpb"]

    # "PPM-4 + NN: 1.911 bpb": a scalar-quantised network, weights not counted, scored on bytes it was trained on.
    mix = d["module4_minicmix_and_scaling"]["ppm_context_mix"]
    top_mix = mix["models"]["scalar_ptq"]
    assert top_mix["ppm_mixed_bpb"] == 1.9109 == min(v["ppm_mixed_bpb"] for v in mix["models"].values())
    assert min(v["total_mixed_mdl_2m_bpb"] for v in mix["models"].values()) > mix["ppm4_bpb"]
    assert 400_000 + mix["eval_bytes"] <= d["baselines"]["corpus_bytes"], "the scored slice is inside the training data"

    # The "-49% MACs" point and the 73.9% effective-rank figure belong to different, much worse, settings.
    rs = d["module3_ricci_schatten"]["rank_pareto_2mb"]
    assert rs[0]["mac_reduction_pct"] == 0.0 and rs[-1]["mac_reduction_pct"] == 49.4 and rs[-1]["data_bpb"] > 4.7
    print("[E481-E485] #10 saved results: 1.72 bpw codes above 7.5 bpb; scalar best at the best settings; "
          "mixing total above PPM alone once weights are counted")


def d11_complexity_saturation_and_controls():
    """E489-E495: the doped-circuit saturation holds and has known explanations; the localisation headlines do not survive their controls."""
    import quantum_complexity_decoupling_discovery as q

    d = json.loads((ROOT / "research/quantum_complexity_decoupling_data.json").read_text())
    m2d, mbl = d["module2_doped_clifford"], d["module3_4_mbl_and_krylov"]

    def haar_unitary(D, rng):
        Q, R = np.linalg.qr(rng.standard_normal((D, D)) + 1j * rng.standard_normal((D, D)))
        diag = np.diag(R)
        return Q * (diag / np.abs(diag))

    def krylov(levels, t_max, points):
        D = len(levels)
        return q.lanczos_krylov_spread(levels, np.eye(D), np.ones(D) / D ** 0.5, np.linspace(0, t_max, points), max_dim=D)

    # E489: the magic curve is an average formula, so its linear growth with N is not an extrapolation from N = 5..8.
    def magic(N, k):
        D = 2 ** N
        haar, f = 4 / (D + 3), (3 * D * D - 3 * D - 4) / (4 * (D * D - 1))
        return -math.log2(haar + (1 - haar) * f ** k) / math.log2((D + 3) / 4)

    def k_at(N, target):
        k = 0
        while magic(N, k + 1) < target:
            k += 1
        return k + (target - magic(N, k)) / (magic(N, k + 1) - magic(N, k))

    worst = max(abs(r["m2_norm_haar"] - magic(int(N), r["nT"])) for N, rows in m2d["by_N"].items() for r in rows)
    slope85, slope50 = ((k_at(128, t) - k_at(64, t)) / 64 for t in (0.85, 0.5))
    print(f"\n[E489] #11 magic: saved curves within {worst:.3f} of the formula; T gates per qubit at large N: "
          f"{slope85:.2f} for 85% of Haar, {slope50:.2f} for 50%")
    assert worst < 0.04 and 2.0 < slope85 < 2.1 and 1.15 < slope50 < 1.3

    # E490: spacing ratio at fixed T count does not depend on N; the form factor needs a few more T gates than 2.
    r_by_N, sff = {}, {}
    for N, trials, d0, dm in ((5, 150, 70, 28), (6, 120, 95, 36), (7, 100, 125, 45)):
        rng, D = np.random.default_rng(50 + N), 2 ** N
        ts = np.arange(5, 17, dtype=float)
        acc = {k: [] for k in (1, 2, 4, 8)}
        for _ in range(trials):
            U = q.clifford_scramble(np.eye(D, dtype=complex), N, d0, rng)
            for k in range(1, 9):
                U = q.clifford_scramble(q.apply_1q(U, q.T_GATE, int(rng.integers(N)), N), N, dm, rng)
                if k in acc:
                    ev = np.linalg.eigvals(U)
                    acc[k].append((q.r_ratio_angles(ev), np.mean(q.sff_unitary(ev, ts) * D / ts)))
        r_by_N[N] = {k: float(np.mean([a[0] for a in v])) for k, v in acc.items()}
        sff[N] = {k: float(np.mean([a[1] for a in v])) for k, v in acc.items()}
        print(f"[E490] N={N}: <r> " + " ".join(f"{k}T {r_by_N[N][k]:.3f}" for k in acc)
              + " | SFF/random-unitary, t=5..16: " + " ".join(f"{k}T {sff[N][k]:.2f}" for k in acc))
    assert all(v[1] < 0.52 and v[4] > 0.57 and abs(v[8] - 0.5996) < 0.015 for v in r_by_N.values())
    assert all(v[2] > 1.25 and abs(v[8] - 1) < 0.12 for v in sff.values())
    at8 = m2d["hierarchy_thresholds"][3]
    assert at8["magic_at_nT_rmt_pct"] == 13.6 and at8["nT_rmt_056"] < 2, "13.6% is read where <r> first reaches 0.56"

    # E491: with uniform eigenstate weights the Krylov curve sees only the spectrum, so random unitaries are the control.
    rng = np.random.default_rng(1)
    cue = np.mean([krylov(np.angle(np.linalg.eigvals(haar_unitary(64, rng))), 120, 260)["peak_ratio"] for _ in range(20)])
    iid = np.mean([krylov(rng.uniform(-math.pi, math.pi, 64), 120, 260)["peak_ratio"] for _ in range(20)])
    doped = {r["nT"]: r for r in m2d["krylov_doped_n6"]}
    print(f"[E491] Krylov peak ratio: 24 T {doped[24]['krylov_peak_ratio']:.3f}, random unitary {cue:.3f}, "
          f"independent phases {iid:.3f}; zero T {doped[0]['krylov_peak_ratio']:.2f} +- {doped[0]['krylov_peak_std']:.2f}")
    assert abs(doped[24]["krylov_peak_ratio"] - cue) < 0.03 and cue - iid > 0.15 and doped[0]["krylov_peak_std"] > 1.5

    # E492: "peak below 1 at W = 2.4" is the time window. Control: independent levels with the same density of states.
    for W in (2.4, 7.5):
        rng = np.random.default_rng(11)
        E = [np.linalg.eigvalsh(q.build_ising_mbl_hamiltonian(8, W, rng)) for _ in range(6)]
        E = [(e - e.mean()) / e.std() for e in E]
        pool = np.concatenate(E)
        control = [np.sort(rng.choice(pool, 256, replace=False)) for _ in E]
        res = {(name, T): float(np.mean([krylov(e, T, n)["peak_ratio"] for e in levels]))
               for name, levels in (("model", E), ("iid", control)) for T, n in ((250, 280), (2000, 2240))}
        print(f"[E492] W={W}: peak ratio to t=250 {res['model', 250]:.3f}, to t=2000 {res['model', 2000]:.3f} "
              f"(independent levels {res['iid', 2000]:.3f})")
        assert res["model", 250] < 1.01 and res["model", 2000] > 1.025 and abs(res["model", 2000] - res["iid", 2000]) < 0.03

    # E493: deep-disorder magic is what an unentangled product state in the same local fields already has.
    idx, h8 = np.arange(256), q.haar_magic_m2(8)

    def qubit_magic(hx, hz):
        th = math.atan2(hx, hz)
        return -math.log2((1 + math.cos(th) ** 4 + math.sin(th) ** 4) / 2)

    for axis, name in ((False, "Z"), (True, "pi/8")):
        for W in (10.0, 50.0):
            rng, eig, product = np.random.default_rng(3), [], []
            c, s = (math.cos(math.pi / 8), math.sin(math.pi / 8)) if axis else (1.0, 0.0)
            for _ in range(10):
                replay = np.random.default_rng()
                replay.bit_generator.state = rng.bit_generator.state
                H = q.build_ising_mbl_hamiltonian(8, W, rng, magic_axis=axis)
                w = replay.uniform(-W, W, size=8)
                _, U = np.linalg.eigh(H)
                for mi in range(126, 130):
                    psi = U[:, mi]
                    eig.append(q.exact_magic_m2(psi.astype(complex))[0])
                    z = [np.where((idx >> i) & 1, -1.0, 1.0) for i in range(8)]  # bit i, as in the Hamiltonian
                    product.append(sum(qubit_magic(0.9045 + w[i] * s, 0.8090 + w[i] * c + sum(
                        float(psi ** 2 @ z[j]) for j in (i - 1, i + 1) if 0 <= j < 8)) for i in range(8)))
            a, b = float(np.mean(eig)) / h8, float(np.mean(product)) / h8
            print(f"[E493] {name}-axis disorder W={W:.0f}: eigenstate magic {a:.3f} of Haar, product state {b:.3f}")
            assert abs(a - b) < 0.04
    fixed = 8 * qubit_magic(math.sin(math.pi / 8), math.cos(math.pi / 8)) / h8
    assert abs(fixed - 0.256) < 0.001 and mbl["mbl_magic_axis_n8"][-1]["m2_norm_haar"] == 0.2911

    # E494: the N = 10 Neel plateau was computed in a Krylov space cut at 200 of 1024.
    H = q.build_ising_mbl_hamiltonian(10, 0.1, np.random.default_rng(9))
    ev, U = np.linalg.eigh(H)
    neel = np.zeros(1024, complex)
    neel[0b1010101010] = 1.0
    full, cut = (q.lanczos_krylov_spread((ev - ev.mean()) / ev.std(), U.astype(complex), neel, np.array([0.0]),
                                         max_dim=m)["ck_inf"] for m in (1024, 200))
    print(f"[E494] N=10, W=0.1 Neel plateau: full Krylov space {full:.0f}, cut at 200 {cut:.0f}")
    assert full > 2 * cut and mbl["mbl_z_n10"][0]["neel_krylov_plateau"] < 40

    # E495: three of the four "corner" spacing ratios are typed constants.
    corners = d["module1_four_corners"]["corners"]
    assert [c["r_rmt"] for c in corners] == [0.0, 0.312, 0.386, 0.6]


def _d12_run(th, om, eu, ev, w, K1, norm1, steps=520, avg=120, dt=0.05, tri=None, K2=0.0, norm2=1.0):
    """Batched copy of the #12 RK4 Kuramoto step: th, om are (trials, nodes). Returns final phases and mean R."""
    B, N = th.shape
    off = (np.arange(B) * N)[:, None]
    iu, iv = (off + eu).ravel(), (off + ev).ravel()
    it = [(off + t).ravel() for t in tri] if tri is not None and K2 else None

    def f(x):
        e = (K1 / norm1) * (w * np.sin(x[:, ev] - x[:, eu])).ravel()
        d = np.bincount(iu, e, B * N) - np.bincount(iv, e, B * N)
        if it is not None:
            a, b, c = (x[:, t] for t in tri)
            for idx, v in zip(it, (b + c - 2 * a, a + c - 2 * b, a + b - 2 * c)):
                d += (K2 / norm2) * np.bincount(idx, np.sin(v).ravel(), B * N)
        return om + d.reshape(B, N)

    acc = 0.0
    for step in range(steps):
        k1 = f(th); k2 = f(th + dt / 2 * k1); k3 = f(th + dt / 2 * k2); k4 = f(th + dt * k3)
        th = th + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if step >= steps - avg:
            acc = acc + np.abs(np.exp(1j * th).mean(1))
    return th, acc / avg


def _d12_cross(K, R, level):
    for i in range(len(K) - 1):
        if R[i] <= level <= R[i + 1] and R[i + 1] > R[i]:
            return float(K[i] + (level - R[i]) / (R[i + 1] - R[i]) * (K[i + 1] - K[i]))
    return float("nan")


def d12_ricci_surgery_hysteresis_and_traps():
    """E496-E503: the headline numbers of #12 depend on the threshold, the grid floor and an added hub."""
    import networkx as nx
    import ricci_simplicial_sync_discovery as D12

    d = json.loads((ROOT / "research" / "ricci_simplicial_sync_data.json").read_text())
    m1, m2, m4 = (d["module1_bottlenecks_surgery"], d["module2_simplicial_hysteresis"], d["module4_observatory_100"])

    # E496: in the saved curves themselves the sign of the surgery effect depends on the threshold.
    K = [p["K1"] for p in m1["surgery_curves"]["baseline"]]
    saved = {(n, t): _d12_cross(K, [p["R"] for p in c], t)
             for n, c in m1["surgery_curves"].items() for t in (0.5, 0.65)}
    base5, neg5 = saved["baseline", 0.5], saved["pro_ricci_neg", 0.5]
    print(f"\n[E496] saved SBM-80 curves: K at R=0.5 uniform {base5:.2f}, Pro-Ricci {neg5:.2f}; "
          f"at R=0.65 {saved['baseline', 0.65]:.2f}, {saved['pro_ricci_neg', 0.65]:.2f}")
    assert neg5 > 1.2 * base5 and saved["pro_ricci_neg", 0.65] < 0.6 * saved["baseline", 0.65]

    sp = m1["strain_predictors"]
    assert abs(sp["ollivier_ricci"]["spearman_rho"] - sp["degree_product"]["spearman_rho"]) < 0.01

    # E496, E497: five graphs, wider K grid, and boosting by betweenness or by the community labels.
    grid = np.linspace(0.5, 8.5, 21)
    got = {}
    for g in range(5):
        G = nx.stochastic_block_model([40, 40], [[0.24, 0.014], [0.014, 0.24]], seed=42 + g)
        _, edges, eu, ev, *_ = D12.build_simplicial_arrays(G)
        E, n = len(edges), int(round(0.10 * len(edges)))
        rng = np.random.default_rng(1000 + g)
        kap = D12.ollivier_ricci_exact(G)
        kap = np.array([kap[e] for e in edges])
        eb = nx.edge_betweenness_centrality(G)
        eb = np.array([eb.get(e, eb.get(e[::-1])) for e in edges])
        inter = [i for i, (u, v) in enumerate(edges) if (u < 40) != (v < 40)]
        flag = np.isin(np.arange(E), inter).astype(int)
        assert D12.auroc_score(flag, -kap) > 0.998 and D12.auroc_score(flag, eb) > 0.998
        k = min(n, len(inter))
        labels = list(rng.choice(inter, k, replace=False)) + list(
            rng.choice([i for i in range(E) if i not in inter], n - k, replace=False))
        sets = {"uniform": [], "kappa": np.argsort(kap)[:n], "betweenness": np.argsort(eb)[-n:],
                "labels": labels, "random": rng.choice(E, n, replace=False)}
        om = rng.normal(0.0, 0.55, (8, 80))
        om[:, :40] -= 0.45
        om[:, 40:] += 0.45
        om -= om.mean(1, keepdims=True)
        th0 = rng.uniform(-np.pi, np.pi, (8, 80))
        for name, idx in sets.items():
            w = np.ones(E)
            w[np.array(idx, dtype=int)] = 5.0
            w *= E / w.sum()
            R = [_d12_run(th0, om, eu, ev, w, k1, 2 * w.sum() / 80)[1].mean() for k1 in grid]
            for t in (0.5, 0.65, 0.8):
                got.setdefault((name, t), []).append(_d12_cross(grid, R, t))
    mean = {key: float(np.nanmean(v)) if np.isfinite(v).any() else float("nan") for key, v in got.items()}
    miss = {key: int(np.isnan(v).sum()) for key, v in got.items()}
    for name in ("uniform", "kappa", "betweenness", "labels", "random"):
        print(f"[E496/E497] {name:11s} K at R=0.5 {mean[name, 0.5]:.2f}, 0.65 {mean[name, 0.65]:.2f}, "
              f"0.8 {mean[name, 0.8]:.2f} (not reached on {miss[name, 0.8]}/5 graphs)")
    assert mean["kappa", 0.5] > 1.4 * mean["uniform", 0.5]
    assert 0.0 < 1 - mean["kappa", 0.65] / mean["uniform", 0.65] < 0.3
    assert miss["uniform", 0.8] >= 3 and miss["kappa", 0.8] == 0
    assert mean["betweenness", 0.65] < 1.1 * mean["kappa", 0.65] and mean["labels", 0.65] < 1.15 * mean["kappa", 0.65]
    assert mean["betweenness", 0.8] < 1.1 * mean["kappa", 0.8]

    # E498: on the Observatory graph, other 15% reweightings do about what the curvature one does.
    lab = json.loads((ROOT / "data" / "labs.json").read_text())
    ids = {x["id"]: i for i, x in enumerate(lab["labs"])}
    O = nx.Graph()
    O.add_nodes_from(range(len(ids)))
    O.add_edges_from((ids[u], ids[v]) for u, v in lab["cross"])
    groups = {}
    for i, x in enumerate(lab["labs"]):
        groups.setdefault(x["c"], []).append(i)
    for g in groups.values():
        O.add_edges_from(zip(g, g[1:]))
        if len(g) > 2:
            O.add_edge(g[0], g[-1])
    N, edges, eu, ev, w1, norm1, ti, tj, tk, norm2 = D12.build_simplicial_arrays(O)
    kap = D12.ollivier_ricci_exact(O)
    kap = np.array([kap[e] for e in edges])
    E, n = len(edges), int(round(0.15 * len(edges)))
    rng = np.random.default_rng(9)
    om = rng.normal(0.0, 0.85, (20, N))
    om -= om.mean(1, keepdims=True)
    th0 = rng.uniform(-np.pi, np.pi, (20, N))
    pick = np.random.default_rng(5)
    sets = {"uniform": [], "kappa": np.argsort(kap)[:n]}
    sets.update({f"random{i}": pick.choice(E, n, replace=False) for i in range(3)})
    obs = {}
    for K1 in (1.5, 2.5):
        for name, idx in sets.items():
            w = np.ones(E)
            w[np.array(idx, dtype=int)] = 4.0
            w *= E / w.sum()
            obs[name, K1] = float(_d12_run(th0, om, eu, ev, w, K1, 2 * w.sum() / N, 450, 100)[1].mean())
        rnd = np.mean([obs[f"random{i}", K1] for i in range(3)])
        print(f"[E498] Observatory R at K1={K1}: uniform {obs['uniform', K1]:.3f}, kappa {obs['kappa', K1]:.3f}, random {rnd:.3f}")
        assert obs["kappa", K1] > rnd - 0.01
    assert abs(obs["kappa", 2.5] - obs["uniform", 2.5]) < 0.02

    # E499: the saved backward branches never fall below 0.5, so the width was set by where the grid stops.
    for sweep in (m4["sync_simplicial_k2_5"], m2["er_simplicial_k2_5"]):
        assert sweep["bwd"][0]["R"] > 0.5 and sweep["K1_bwd_05"] == sweep["bwd"][0]["K1"]
    Kg = np.arange(-4.0, 3.01, 0.25)
    rng = np.random.default_rng(3)
    om = rng.normal(0.0, 0.85, (4, N))
    om -= om.mean(1, keepdims=True)
    widths = {}
    for K2 in (0.0, 5.0):
        branch = []
        for direction in (1, -1):
            th = rng.uniform(-np.pi, np.pi, (4, N)) if direction == 1 else rng.normal(0.0, 0.05, (4, N))
            R = []
            for K1 in Kg[::direction]:
                if direction == 1:
                    th = th + rng.normal(0.0, 0.04, th.shape)
                th, r = _d12_run(th, om, eu, ev, w1, K1, norm1, 380, 90, tri=(ti, tj, tk), K2=K2, norm2=norm2)
                R.append(r)
            branch.append(np.array(R[::direction]))
        assert (branch[1][0] < 0.5).all()
        widths[K2] = np.array([_d12_cross(Kg, branch[0][:, i], 0.5) - _d12_cross(Kg, branch[1][:, i], 0.5)
                               for i in range(4)])
        print(f"[E499] Observatory width, K2={K2}: " + ", ".join(f"{x:.2f}" for x in widths[K2]))
    assert np.abs(widths[0.0]).max() < 0.5 and widths[5.0].min() > 1.9

    # E500: the local-global gap on the two-community graph is larger without triangle coupling.
    G = nx.stochastic_block_model([40, 40], [[0.24, 0.014], [0.014, 0.24]], seed=42)
    _, _, eu, ev, w, norm1, ti, tj, tk, norm2 = D12.build_simplicial_arrays(G)
    gap = {}
    for K2 in (0.0, 5.0):
        rng = np.random.default_rng(5)
        om = rng.normal(0.0, 0.65, (8, 80))
        om[:, :40] -= 0.55
        om[:, 40:] += 0.55
        om -= om.mean(1, keepdims=True)
        th = rng.uniform(-np.pi, np.pi, (8, 80))
        best = np.zeros(8)
        for K1 in np.linspace(0.0, 5.5, 23):
            th, _ = _d12_run(th + rng.normal(0.0, 0.04, th.shape), om, eu, ev, w, K1, norm1, 380, 90,
                             tri=(ti, tj, tk), K2=K2, norm2=norm2)
            z = np.exp(1j * th)
            best = np.maximum(best, 0.5 * (np.abs(z[:, :40].mean(1)) + np.abs(z[:, 40:].mean(1))) - np.abs(z.mean(1)))
        gap[K2] = float(best.mean())
    print(f"[E500] largest local-global gap: no triangles {gap[0.0]:.2f}, K2=5 {gap[5.0]:.2f}")
    assert gap[0.0] > gap[5.0]

    # E501, E502: beta_1 does not decide trapping. Only edges enter these runs (K2 = 0).
    def trapped(G, steps=650):
        _, _, eu, ev, w, norm1, *_ = D12.build_simplicial_arrays(G)
        n = G.number_of_nodes()
        th = np.random.default_rng(1).uniform(-np.pi, np.pi, (120, n))
        th, _ = _d12_run(th, np.zeros((120, n)), eu, ev, w, 4.0, norm1, steps, 1, 0.06)
        rim = th[:, : min(n, 36)]
        q = np.rint(np.angle(np.exp(1j * (np.roll(rim, -1, 1) - rim))).sum(1) / (2 * np.pi))
        return 100.0 * float((q != 0).mean())

    beta = lambda G: D12.hodge_betti1(G, D12.extract_triangles(G))["beta1"]
    ring = nx.Graph()
    ring.add_nodes_from(range(36))
    ring.add_edges_from((i, (i + j) % 36) for i in range(36) for j in (1, 2))
    assert beta(ring) == 1 and D12.hodge_betti1(ring, [])["beta1"] == 37
    sparse_hub = ring.copy()
    sparse_hub.add_edges_from((36, i) for i in range(0, 36, 6))

    # A planar triangulated disk with the same rim size and no hub: concentric rings joined by triangles.
    disk, prev, base = nx.Graph(), None, 0
    for size in (36, 36, 36, 18, 9, 1):
        cur = list(range(base, base + size))
        base += size
        if size > 1:
            disk.add_edges_from((cur[i], cur[(i + 1) % size]) for i in range(size))
        if prev is not None:
            i = j = 0
            P = len(prev)
            disk.add_edge(prev[0], cur[0])
            if size == 1:
                disk.add_edges_from((u, cur[0]) for u in prev)
                i, j = P, size
            while i < P or j < size:
                if j >= size or (i < P and (i + 1) / P <= (j + 1) / size):
                    i += 1
                else:
                    j += 1
                disk.add_edge(prev[i % P], cur[j % size])
        prev = cur
    assert nx.check_planarity(disk)[0] and beta(disk) == 0
    assert disk.number_of_nodes() - disk.number_of_edges() + len(D12.extract_triangles(disk)) == 1

    t_ring, t_hub, t_disk, t_c4 = trapped(ring), trapped(sparse_hub), trapped(disk, 1500), trapped(nx.cycle_graph(4))
    print(f"[E501/E502] trapped: ring (beta1=1) {t_ring:.0f}%, hub on every 6th (beta1={beta(sparse_hub)}) {t_hub:.0f}%, "
          f"hubless disk (beta1=0) {t_disk:.0f}%, 4-cycle (beta1={beta(nx.cycle_graph(4))}) {t_c4:.0f}%")
    assert t_ring > 30 and t_hub > 30 and beta(sparse_hub) == 6 and t_disk > 20 and t_c4 == 0

    # E503: the explorer's typed curvature means were not the saved ones.
    assert (m1["kappa_or_bridge_mean"], m1["kappa_or_intra_mean"]) == (-0.7069, 0.0202)


def d13_damping_mixing_and_vortex_baselines():
    """E504-E511: the headline effects of #13 under matched controls."""
    import living_systems_may_vicsek_discovery as D13

    d = json.loads((ROOT / "research" / "living_systems_may_vicsek_data.json").read_text())
    S = 36

    # E504-E506: paired gLV runs, vectorised copy of D13.simulate_glv (same RK4, floor and blow-up rule).
    def draws(sig, n, seed, **kw):
        r = np.random.default_rng(seed)
        A = np.array([D13.sample_elliptic_matrix(S, sig, 0.0, r, **kw) for _ in range(n)])
        return A, r.uniform(0.2, 1.1, (n, S))

    def sim(A, x0, extra=None, dt=0.04, steps=1000, last=280):
        M = A + (-1.2 / S) * (1 - np.eye(S))
        x, dead, H = x0.copy(), np.zeros(len(x0), bool), []

        def f(z):
            lin = 1 - z + np.einsum("tij,tj->ti", M, z)
            return z * (lin + extra(z) if extra else lin)

        for st in range(steps):
            k1 = f(x)
            k2 = f(np.maximum(x + 0.5 * dt * k1, 0))
            k3 = f(np.maximum(x + 0.5 * dt * k2, 0))
            k4 = f(np.maximum(x + dt * k3, 0))
            x = np.maximum(x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), 1e-7)
            dead |= ~np.isfinite(x).all(1) | (x.max(1) > 80)
            x[dead] = 1e-7
            if st >= steps - last:
                H.append(x.copy())
        H = np.array(H)
        mean, ok = H.mean(0), ~dead
        alive = mean > 1e-2
        moving = np.mean([ok[t] and alive[t].any() and H[:, t, alive[t]].std(0).mean() > 0.02
                          for t in range(len(x0))])
        return float(dead.mean()), float(alive[ok].mean()), float(moving)

    def cross(c):
        return lambda z: -(c / S) * ((z * z).sum(1, keepdims=True) - z * z)

    n = 40
    for sig in (2.2, 3.0):
        A, x0 = draws(sig, n, 11)
        C = np.random.default_rng(3).uniform(0, 5, (n, S, S)) * (1 - np.eye(S))
        runs = {
            "pairwise only": None,
            "script damping 2.5": cross(2.5),
            "damping 0.25": cross(0.25),
            "random coefficients U(0,5)": lambda z: -np.einsum("tij,tj->ti", C, z * z) / S,
            "own cubic -0.1 x_i^2": lambda z: -0.1 * z * z,
            "own cubic -2.5 x_i^2": lambda z: -2.5 * z * z,
            "extra pairwise competition 2.5": lambda z: -(2.5 / S) * (z.sum(1, keepdims=True) - z),
        }
        got = {name: sim(A, x0, ex) for name, ex in runs.items()}
        print(f"\n[E504] sigma={sig}, {n} paired webs (blow-up, surviving share, still moving): "
              + "; ".join(f"{k} {v[0]:.2f}/{v[1]:.2f}/{v[2]:.2f}" for k, v in got.items()))
        assert got["pairwise only"][0] > 0.5
        assert all(got[k][0] == 0 for k in list(runs)[1:6])
        assert got["own cubic -2.5 x_i^2"][2] == 0 and got["own cubic -2.5 x_i^2"][1] > got["script damping 2.5"][1] + 0.2
    assert got["extra pairwise competition 2.5"][0] > 0.4
    saved = d["module2_higher_order_modularity"]["regimes"]["ho_dissipative"][-1]
    assert saved["blowup_frac"] == 0 and saved["stable_coexist_frac"] == 0 and saved["chaotic_frac"] == 0.7

    keep = math.sqrt((8 + 27 * 0.08 ** 2) / 35)
    for sig in (1.8, 2.2):
        got = {}
        for name, s, kw in (("base", sig, {}), ("modular, same rms", sig, dict(modular_blocks=4, inter_scale=0.08)),
                            ("cut", sig, dict(modular_blocks=4, inter_scale=0.08, keep_frobenius=False)),
                            ("unstructured, variance of cut", sig * keep, {})):
            got[name] = sim(*draws(s, 100, 21, **kw))
        print(f"[E506] sigma={sig}, 100 webs, blow-up: " + ", ".join(f"{k} {v[0]:.2f}" for k, v in got.items())
              + f" (the cut multiplies sigma by {keep:.2f})")
        assert got["modular, same rms"][0] > got["base"][0] + 0.2
        assert got["unstructured, variance of cut"][0] <= got["cut"][0] <= 0.1

    # E507: past the linear threshold the plain pairwise web already persists; no onset for predator-prey.
    m1 = d["module1_may_glv_elliptic"]["sweeps"]
    row = m1["random"][5]
    assert row["sigma"] == 1.5 and row["linear_stable_frac"] == 0 and row["blowup_frac"] == 0 and row["survival_frac"] > 0.5
    assert all(r["blowup_frac"] < 0.3 and r["chaotic_frac"] < 0.3 for r in m1["predator_prey"])

    # E508, E509: rock-paper-scissors.
    def rps(D, L, T, trials, seed, conserve=False):
        rng = np.random.default_rng(seed)
        N = L * L

        def pairs(k):
            rx, ry, q = rng.integers(0, L, k), rng.integers(0, L, k), rng.integers(0, 4, k)
            return rx * L + ry, ((rx + (q == 0) - (q == 1)) % L) * L + (ry + (q == 2) - (q == 3)) % L

        coex, vort, changed = 0, [], []
        for _ in range(trials):
            g = rng.integers(0, 3, N).astype(np.int8)
            for _t in range(T):
                rem = int(round(D * N * 0.35))
                while rem > 0:
                    k = min(N // 2, rem)
                    rem -= k
                    a, b = pairs(k)
                    if conserve:  # keep only swaps whose two sites nobody else touches
                        _, idx, c = np.unique(np.concatenate([a, b]), return_inverse=True, return_counts=True)
                        ok = (c[idx[:k]] == 1) & (c[idx[k:]] == 1)
                        a, b = a[ok], b[ok]
                        rem += k - int(ok.sum())
                    before = np.bincount(g, minlength=3)
                    va = g[a].copy()
                    g[a] = g[b]
                    g[b] = va
                    changed.append(np.abs(np.bincount(g, minlength=3) - before).sum() / 2)
                a, b = pairs(N // 2)
                s1, s2 = g[a], g[b]
                p, q = (s1 + 1) % 3 == s2, (s2 + 1) % 3 == s1
                g[b[p]] = s1[p]
                g[a[q]] = s2[q]
                if len(np.unique(g)) == 1:
                    break
            if len(np.unique(g)) == 3:
                coex += 1
                vort.append(D13.count_rps_vortices(g.reshape(L, L)))
        return coex / trials, float(np.mean(vort)) if vort else float("nan"), float(np.mean(changed)) if changed else 0.0

    short = {D: rps(D, 22, 180, 16, 1) for D in (0.25, 3, 6)}
    long_ = rps(0.75, 22, 2880, 16, 2)
    big = rps(12, 44, 180, 6, 3)
    cons = rps(6, 22, 180, 16, 1, conserve=True)
    mid = rps(0.75, 22, 180, 16, 2)
    print("[E508] three-species runs, plaquette count: " + ", ".join(f"D={D} {v[1]:.0f}" for D, v in short.items() if v[0] > 0)
          + f"; coexistence at D=0.75: T=180 {mid[0]:.2f}, T=2880 {long_[0]:.2f}; L=44, D=12: {big[0]:.2f}")
    print(f"[E509] net individuals changed per swap batch {short[6][2]:.1f}; conserving swaps: {cons[2]:.1f}, "
          f"coexistence at D=6 {cons[0]:.2f}")
    assert all(v[1] > 15 for v in short.values() if v[0] > 0) and short[0.25][0] > 0.8 and short[6][0] < 0.5
    assert mid[0] > 0.7 and long_[0] < 0.4 and big[0] == 1.0
    assert short[6][2] > 2 and cons[2] == 0 and cons[0] <= short[6][0]

    # E510: the plaquette winding count of independent random headings.
    rng = np.random.default_rng(5)
    iid = np.array([D13.velocity_vortex_count(rng.uniform(0, 10, (200, 2)), rng.uniform(-np.pi, np.pi, 200), 10.0)
                    for _ in range(2000)])
    sw = {r["eta"]: r for r in d["module4_vicsek_tda_vortices"]["sweep"]}
    print(f"[E510] random headings {iid.mean():.1f} +- {iid.std():.1f} windings; saved at eta=0.92 {sw[0.92]['vortices_mean']}")
    assert abs(sw[0.92]["vortices_mean"] - iid.mean()) < iid.std()
    assert sw[0.05]["vortices_mean"] == 0.33 and sw[0.25]["vortices_mean"] == 0.0

    # E511: clustering peaks in the ordered flock, and the susceptibility peak moves with size.
    assert d["module4_vicsek_tda_vortices"]["eta_c_tda_clustering"] == 0.05

    def chi(eta, N, L, seed, burn=600, steps=900):
        rng = np.random.default_rng(seed)
        pos, th, phi = rng.uniform(0, L, (N, 2)), rng.uniform(-np.pi, np.pi, N), []
        for st in range(burn + steps):
            dx = pos[:, 0:1] - pos[:, 0]
            dx -= L * np.round(dx / L)
            dy = pos[:, 1:2] - pos[:, 1]
            dy -= L * np.round(dy / L)
            nbr = dx * dx + dy * dy <= 1
            th = np.arctan2(nbr @ np.sin(th), nbr @ np.cos(th)) + rng.uniform(-np.pi * eta, np.pi * eta, N)
            pos = (pos + 0.5 * np.c_[np.cos(th), np.sin(th)]) % L
            if st >= burn:
                phi.append(abs(np.exp(1j * th).mean()))
        return N * np.var(phi)

    small = {e: np.mean([chi(e, 200, 10, 100 + k) for k in range(8)]) for e in (0.45, 0.55)}
    large = {e: np.mean([chi(e, 800, 20, 200 + k) for k in range(2)]) for e in (0.45, 0.55)}
    print(f"[E511] chi at eta=0.45/0.55: N=200 {small[0.45]:.2f}/{small[0.55]:.2f}, N=800 {large[0.45]:.2f}/{large[0.55]:.2f}")
    assert small[0.55] > small[0.45] and large[0.45] > large[0.55]


def d14_roundoff_convergence_and_causality():
    """E512-E519: overtone figures were float64 roundoff, kappa follows the grid, prompt invariance depends on the bump."""
    import mpmath as mp
    from scipy.linalg import eig
    import blackhole_qnm_pseudospectrum_discovery as b

    saved = json.loads((ROOT / "research/blackhole_qnm_pseudospectrum_data.json").read_text())
    audit = saved["module1_pseudospectrum"]["overtone_audit"]
    leaver = b.LEAVER_L2_S2

    def weighted(N, dq=None):
        s = b.cheb_lobatto(N)[0]
        _, A, _, W = b.build_hyperboloidal_rw(N=N, delta_q=None if dq is None else dq(s))
        return W @ A @ np.linalg.inv(W)

    def modes(T):
        return 0.5j * np.linalg.eigvals(T)

    def ripple(eps):  # module 2's perturbation (its amplitude in q is 12*eps)
        return lambda s: eps * 12 * np.exp(-0.5 * ((s - 0.25) / 0.06) ** 2) * np.cos(12 * np.pi * s)

    # E512: float64 finds n=2 at N=48 and loses it at N=96; exact arithmetic does not lose it.
    err48 = [float(np.min(abs(modes(weighted(48)) - leaver[n]))) for n in range(3)]
    print(f"\n[E512] #14 float64 errors n=0..2 at N=48 {err48}; saved at N=96 {[a['abs_err'] for a in audit]}")
    assert max(err48) < 5e-6 and audit[2]["abs_err"] > 0.01 and audit[3]["abs_err"] > 0.1

    with mp.workdps(32):  # Newton on the quadratic eigenproblem, n=2 on N=72
        N, m = 72, 73
        c = [(2 if j in (0, N) else 1) * (-1) ** j for j in range(m)]
        x = [mp.cos(mp.pi * j / N) for j in range(m)]
        D = mp.matrix(m, m)
        for i in range(m):
            for j in range(m):
                if i != j:
                    D[i, j] = c[i] / c[j] / (x[i] - x[j])
            D[i, i] = -mp.fsum(D[i, j] for j in range(m) if j != i)
        D, sg = -2 * D, [(1 - v) / 2 for v in x]
        P = mp.matrix([[sg[i] ** 2 * (1 - sg[i]) * D[i, j] for j in range(m)] for i in range(m)])
        L1 = D * P
        L2 = mp.matrix([[2 * (1 - 2 * sg[i] ** 2) * D[i, j] for j in range(m)] for i in range(m)])
        w = [4 * (1 + v) for v in sg]
        for i in range(m):
            L1[i, i] -= 6 - 3 * sg[i]
            L2[i, i] -= 4 * sg[i]
        target = mp.mpc("0.30105345", "-0.47827698")
        lam, u = -2j * target, mp.matrix([1] * m)
        for _ in range(8):
            M = L1 + lam * L2
            du = L2 * u
            for i in range(m):
                M[i, i] -= lam ** 2 * w[i]
                du[i] -= 2 * lam * w[i] * u[i]
            y = mp.lu_solve(M, du)
            k = max(range(m), key=lambda i: abs(y[i]))
            step = u[k] / y[k]
            lam, u = lam - step, y / y[k]
            if abs(step) < mp.mpf("1e-18"):
                break
        exact_err = float(abs(0.5j * lam - target))
    print(f"[E512] n=2 on N=72 in 32-digit arithmetic: error {exact_err:.2e}")
    assert abs(step) < mp.mpf("1e-18") and exact_err < 2e-8

    # E513: the saved n=2 shift is noise; at N=48 it is resolved.
    def nearest(N, eps, n):
        base = modes(weighted(N))
        z = base[np.argmin(abs(base - leaver[n]))]
        return float(np.min(abs(modes(weighted(N, ripple(eps))) - z)))

    _, A88, _, _ = b.build_hyperboloidal_rw(N=88)
    order = np.random.default_rng(0).permutation(len(A88))
    base88 = modes(A88)
    z2 = base88[np.argmin(abs(base88 - leaver[2]))]
    reorder = float(np.min(abs(modes(A88[np.ix_(order, order)]) - z2)))
    tiny = float(np.min(abs(0.5j * np.linalg.eigvals(b.build_hyperboloidal_rw(
        N=88, delta_q=ripple(1e-14)(b.cheb_lobatto(88)[0]))[1]) - z2)))
    shifts = {e: [nearest(48, e, n) for n in range(3)] for e in (1e-5, 1e-4)}
    row = saved["module2_flea_perturbation"]["migration"][0]
    print(f"[E513] N=88 n=2 'shift' from reordering alone {reorder:.1e}, from eps=1e-14 {tiny:.1e}; "
          f"saved at eps=1e-8 {row['shift_n2']:.1e}; resolved N=48 shifts {shifts}")
    assert reorder > 1e-3 and tiny > 1e-3
    assert abs(shifts[1e-5][2] / 0.0227 - 1) < 0.05 and abs(shifts[1e-4][2] / 0.0758 - 1) < 0.05
    assert 5e3 < shifts[1e-5][2] / shifts[1e-5][0] < 1.2e4 and 2e3 < shifts[1e-4][2] / shifts[1e-4][0] < 4e3

    # E514: kappa and the pseudospectrum levels follow the grid size.
    def kappa(N, n):
        ev, vl, vr = eig(weighted(N), left=True, right=True)
        i = np.argmin(abs(0.5j * ev - leaver[n]))
        return float(np.linalg.norm(vr[:, i]) * np.linalg.norm(vl[:, i]) / abs(np.vdot(vl[:, i], vr[:, i])))

    k0 = [kappa(N, 0) for N in (32, 48, 64, 96)]
    smin = [float(np.log10(np.linalg.svd(0.5j * weighted(N) - (0.37 - 0.3j) * np.eye(2 * N + 2),
                                         compute_uv=False)[-1])) for N in (42, 64, 96)]
    print(f"[E514] kappa_0 at N=32,48,64,96: {[round(k) for k in k0]}; log10 eps at 0.37-0.3i, N=42,64,96: {smin}")
    assert all(b_ > 1.8 * a for a, b_ in zip(k0, k0[1:])) and smin[0] - smin[1] > 1 and smin[1] - smin[2] > 1

    # E515-E518: the time domain.
    x = np.arange(-55.0, 155.0, 0.08)
    r = b.invert_tortoise(x)
    V = (1 - 1 / r) * (6 / r ** 2 - 3 / r ** 3)

    def run(pot, **kw):
        return b.evolve_regge_wheeler_1d(x, pot, 115.0, 0.04, 32.0, **kw)

    t, h0 = run(V)
    tp = t[np.argmax(abs(h0))]
    prompt, ring = (t >= tp) & (t <= tp + 42), t >= tp - 5

    def diff(h, win):
        return float(np.linalg.norm(h[win] - h0[win]) / np.linalg.norm(h0[win]))

    bumps = {(e, c): diff(run(V + e * np.exp(-0.5 * (x - c) ** 2))[1], prompt)
             for e, c in ((1.0, -14), (1.0, -4), (1e-2, 6), (1e-2, 18))}
    sig = 1 / r
    same = diff(run(V + (1 - sig) * sig ** 2 * ripple(1e-2)(sig))[1], prompt)
    print(f"[E515/E516] prompt relative change {bumps}; module 2's own ripple at eps=1e-2: {same:.2e}")
    assert bumps[1.0, -14] < 2e-3 and bumps[1.0, -4] > 0.3 and min(bumps[1e-2, 6], bumps[1e-2, 18]) > 0.04
    assert 3e-3 < same < 1e-2

    def eco(wall, R):
        return run(V, eco_wall_idx=int(np.argmin(abs(x - wall))), eco_refl=R)[1]

    rel = {R: diff(eco(-16, R), ring) for R in (0.0, 0.08, 0.25, 0.65)}
    onset = {w: t[np.argmax(abs(eco(w, 0.65) - h0) > 0.01 * abs(h0).max())] for w in (-16, -24)}
    snr = {R: 2.32617 / rel[R] for R in rel}
    print(f"[E517/E518] echo ||dh||/||h|| {rel}; SNR_95 {snr}; onset shift {onset[-24] - onset[-16]:.1f} M")
    assert abs(snr[0.65] - 7.2) < 0.1 and abs(snr[0.25] - 18.6) < 0.2 and abs(snr[0.08] - 57.8) < 0.5
    assert abs(onset[-24] - onset[-16] - 32) < 1 and 4e-3 < rel[0.0] < 6e-3


def d15_penalty_small_models_and_degree4():
    """E520-E527: S_2 is a Renyi-2 entropy, the small-model result is not S_2's, and the sedenion wall stands as a gap."""
    import torch
    import circumpunct_occam_discovery as c

    torch.set_num_threads(4)
    d = json.loads((ROOT / "research/circumpunct_occam_data.json").read_text())

    # The radial identity holds for S_2 and equally for any other scale-invariant function; S_2 <= S_eff.
    torch.manual_seed(1)
    E = torch.randn(32, 40, dtype=torch.float64, requires_grad=True)
    Ec = (E - E.mean(0)).detach()
    for fn in (c.torch_S2, lambda M: (M - M.mean(0)).abs().sum() / torch.linalg.norm(M - M.mean(0))):
        g, = torch.autograd.grad(fn(E), E)
        assert abs(float((g * Ec).sum())) < 1e-9
    assert float(c.torch_S2(E.detach())) < float(c.gu.torch_S_eff(E.detach()))

    # Saved data: the 410-parameter Z31 figure of 99.3% is the arm without the penalty; bits exceed the table.
    floor = d["occam_floor"]
    assert floor["Z31_H10_noS2"]["summary"]["mean_te"] > 0.99 > 0.9 > floor["Z31_H10_410p"]["summary"]["mean_te"]
    assert 410 * 32 > 961 * np.log2(31) and 976 * 32 > 1024 * 5

    # The Z31 model is commutative; many held-out pairs have their mirror in training.
    mirror = []
    for seed in range(20):
        pairs = [(a, b) for a in range(31) for b in range(31)]
        np.random.default_rng(seed).shuffle(pairs)
        train = set(pairs[:int(961 * 0.45)])
        mirror.append(np.mean([(b, a) in train for a, b in pairs[int(961 * 0.45):]]))
    assert 0.40 < np.mean(mirror) < 0.47

    Z31 = c.gu.build_Z(31)
    kw = dict(H=10, r=10, wd=0.5, lr=6e-3, train_frac=0.45, tied_in=True, tied_out=True, epochs=2600)
    acc = {lam: np.mean([c.run_bilinear_s2(Z31, lam=lam, seed=s, **kw)["te_final"] for s in range(6)])
           for lam in (0.0, 0.4)}
    print(f"[E523] #15 Z31 410 parameters, seeds 0-5: no penalty {acc[0.0]:.3f}, with S_2 {acc[0.4]:.3f}")
    assert acc[0.0] > acc[0.4] + 0.05

    # The small O32 model does not need S_2: the Shannon penalty of #07 works too.
    O32 = c.gu.direct_prod(c.gu.build_cd_loop(8), c.gu.build_Z(2))
    small = [c.run_bilinear_s2(O32, H=32, r=8, wd=1.0, lam=0.5, mode="eigh", epochs=2600, seed=s)["te_final"]
             for s in (0, 1)]
    print(f"[E522] #15 O32, 2,560 parameters with S_eff, seeds 0-1: {small}")
    assert min(small) > 0.97

    # S32 at 60%: a bilinear model at weight decay 4 can reach 95%, and beats degree 4 on some seeds.
    S32 = c.gu.build_cd_loop(16)
    bil = c.run_bilinear_s2(S32, H=200, r=200, wd=4.0, lam=0.5, epochs=3800, seed=0, train_frac=0.60)
    deg = c.run_deg4_circumpunct(S32, H=160, r=96, wd=2.0, lam=0.5, epochs=3800, seed=2, train_frac=0.60)
    print(f"[E525] #15 S32 60%: bilinear wd=4 seed 0 {bil['te_final']}, degree-4 seed 2 {deg['te_final']}")
    assert bil["best_te"] >= 0.95 and deg["best_te"] < 0.95

    # The cross-discovery table no longer carries the withdrawn figures.
    atlas = json.dumps(d["universal_circumpunct_atlas"], ensure_ascii=False)
    for gone in ("1,660,971", "74×", "29.1%", "48.3%", "shatters", "Vortices ○ govern"):
        assert gone not in atlas, gone


def d16_init_scale_penalty_collapse_and_group_control():
    """E528-E535: the shared initialisation, the saved comparisons, and A5's fall being no barrier."""
    import torch
    import torch.nn.functional as F
    import circumpunct_transformer_discovery as c

    torch.set_num_threads(4)
    c.DEV = torch.device("cpu")
    d = json.loads((ROOT / "research/circumpunct_transformer_data.json").read_text())
    arms, words = d["enwik_arms"], d["word_results"]

    # Saved runs: the penalty is worse on seed 42 for the bilinear and SwiGLU models; lam = 0 beats the
    # non-negative sweep values; the mean cosine stays near 0.97 with or without the penalty.
    for base in ("odot", "swiglu"):
        assert arms[base + "_s2_hid"]["runs"][0]["val_bpb"] > arms[base + "_base"]["runs"][0]["val_bpb"]
    sweep = {r["lam"]: r["val_bpb"] for r in d["lam_goldilocks_sweep"]}
    assert min((v, lam) for lam, v in sweep.items() if lam >= 0)[1] == 0.0
    assert all(a["summary"]["cos_layers"][-1] > 0.96 for a in arms.values())
    # 3 layers below 2 at step 4; with S_2 on S4 one seed is above and one below the unpenalised mean.
    assert words["S4_3L_odot"]["summary"]["pos_accs"][3] < words["S4_2L_odot"]["summary"]["pos_accs"][3]
    pen = [r["pos_accs"][3] for r in words["S4_2L_odot_s2"]["runs"]]
    assert min(pen) < words["S4_2L_odot"]["summary"]["pos_accs"][3] < max(pen)

    # The tied N(0,1) embedding: first loss tens of nats, against log(256) = 5.5 for uniform guessing.
    torch.manual_seed(42)
    m = c.CircumpunctGPT(256, 128, mlp="gelu")
    x = torch.randint(0, 256, (16, 129), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        ce = F.cross_entropy(m(x[:, :-1]).reshape(-1, 256), x[:, 1:].reshape(-1)).item()
    print(f"[E528] #16 first-step loss of the saved initialisation: {ce:.1f} nats")
    assert ce > 40

    # An order-2 byte count model beats every saved arm (needs the enwik8 bytes, kept outside the repository).
    path = Path.home() / "neonantigrav-artifacts-2026-11-29/gemini-scratch/enwik2m.bin"
    if path.exists():
        raw = path.read_bytes()
        train, val = raw[:1_800_000], raw[1_800_000:1_808_193]
        tables = []
        for order in range(3):
            t = {}
            for i in range(order, len(train)):
                row = t.setdefault(train[i - order:i], {})
                row[train[i]] = row.get(train[i], 0) + 1
            tables.append({k: (sum(v.values()), v) for k, v in t.items()})
        bits = 0.0
        for i in range(1, len(val)):
            p = 1 / 256
            for order, t in enumerate(tables):  # Witten-Bell interpolation
                e = t.get(val[i - order:i]) if i >= order else None
                if e:
                    n, row = e
                    p = (row.get(val[i], 0) + len(row) * p) / (n + len(row))
            bits -= np.log2(p)
        bpb = bits / (len(val) - 1)
        print(f"[E528] #16 order-2 count model {bpb:.3f} bpb; lowest saved arm "
              f"{min(a['summary']['mean_bpb'] for a in arms.values()):.3f}")
        assert bpb < min(a["summary"]["mean_bpb"] for a in arms.values()) - 0.1
    else:
        print("[E528] #16 enwik8 bytes not found; count-model comparison skipped")

    # With a std-0.02 initialisation the saved penalty weight stops the bilinear model learning (50 steps).
    if path.exists():
        data = torch.tensor(np.frombuffer(train, dtype=np.uint8).astype(np.int64))
        last = {}
        for lam in (0.0, 0.05):
            torch.manual_seed(42)
            rng = np.random.default_rng(42)
            m = c.CircumpunctGPT(256, 128, mlp="pure_odot")
            g = torch.Generator().manual_seed(1042)
            with torch.no_grad():
                for name, p in m.named_parameters():
                    if p.dim() == 2:
                        p.copy_(torch.randn(p.shape, generator=g) * 0.02)
                    elif name.endswith("bias"):
                        p.zero_()
            opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, betas=(0.9, 0.95), weight_decay=0.05)
            for step in range(1, 51):
                for group in opt.param_groups:
                    group["lr"] = 2.5e-3 * step / 50
                ix = rng.integers(0, len(data) - 129, size=48)
                xb = torch.stack([data[i:i + 128] for i in ix])
                yb = torch.stack([data[i + 1:i + 129] for i in ix])
                opt.zero_grad()
                logits, hs = m(xb, return_h=True)
                ce = F.cross_entropy(logits.view(-1, 256), yb.view(-1))
                loss = ce - lam * c.torch_S2(hs[-1].reshape(-1, 128)[:128]) if lam else ce
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            last[lam] = ce.item() / np.log(2)
        print(f"[E532] #16 std-0.02 init, step-50 training bpb: no penalty {last[0.0]:.2f}, with S_2 {last[0.05]:.2f}")
        assert last[0.05] > last[0.0] + 0.5

    # Same data budget, cyclic group of order 60: it falls at step 3 as A5 does (chance 1.7%).
    Z60 = np.array([[(a + b) % 60 for b in range(60)] for a in range(60)])
    z = c.run_word_arm(Z60, seq_len=5, nl=2, mlp="gelu", steps=700, seed=42)["pos_accs"]
    print(f"[E534] #16 cyclic group of order 60, positions 1-5: {z}")
    assert z[1] > 50 and z[2] < 10 and words["A5_2L_gelu"]["summary"]["pos_accs"][2] < 10


def d17_selected_seeds_forced_solid_and_baselines():
    """E536-E546: seed counts, finite horizon of one SO(4) model, the chosen solid, and the order-60 controls."""
    import torch
    import barrington_so_ssm_discovery as b

    torch.set_num_threads(4)
    d = json.loads((ROOT / "research/barrington_so_ssm_data.json").read_text())
    pt, show = d["phase_transition"], d["showdown"]

    # Saved seeds holding 95% at L = 1,000: no clean step at a minimal dimension, and larger k does worse.
    held = {(g, k): sum(r["accs"]["1000"] >= 95 for r in v["runs"]) for g in pt for k, v in pt[g].items()}
    print(f"\n[E536] #17 seeds (of 5) at L=1000: A5 SO3 {held['A5', '3']}, SO4 {held['A5', '4']}, "
          f"SO5 {held['A5', '5']}; Z31 SO2 {held['Z31', '2']}, SO3 {held['Z31', '3']}")
    assert (held["A5", "3"], held["A5", "4"], held["A5", "5"]) == (3, 1, 0)
    assert held["Z31", "2"] == 1 and held["Z31", "3"] == 0 and held["S4", "4"] == 1
    # The diagonal SSM does not extrapolate even on the abelian group, and the saved GRU is short of 100% there.
    assert show["Z31"]["diag_ssm"]["mean_accs"]["24"] < 10 and show["Z31"]["gru"]["mean_accs"]["6"] < 90
    # The unconstrained model never learned the group law, so its fall is not drift of a learned representation.
    assert min(r["hom_err"] for r in show["A5"]["gl_ssm"]["runs"]) > 1

    A5, _ = b.gu.build_A5_with_projectors()
    D30 = np.array([[((x % 30 + (-(y % 30) if x // 30 else y % 30)) % 30) + 30 * ((x // 30) ^ (y // 30))
                     for y in range(60)] for x in range(60)])

    # The same seed (42) the figure used for the baselines is at chance for SO(3); seed 137 reproduces exactly.
    r42, _ = b.train_paradigm("lie_so", A5, k=3, lam=0.5, steps=2400, seed=42, lengths=(6, 1000))
    r137, M = b.train_paradigm("lie_so", A5, k=3, lam=0.5, steps=2400, seed=137, lengths=(6, 1000))
    print(f"[E536] #17 A5 SO(3) at L=6: seed 42 {r42['accs']['6']}%, seed 137 {r137['accs']['6']}%")
    assert r42["accs"]["6"] < 10 and r137["accs"]["1000"] > 99

    # Orthogonality is not a horizon: the SO(4) seed behind "100% at 1,000" decays at 3,000 and 10,000.
    r4, _ = b.train_paradigm("lie_so", A5, k=4, steps=2400, seed=42, lengths=(1000, 3000, 10000))
    print(f"[E537] #17 A5 SO(4) seed 42: {r4['accs']}")
    assert r4["accs"]["1000"] > 99 and r4["accs"]["3000"] < 90 and r4["accs"]["10000"] < 30

    # The solid is picked by the axis that is orbited: 12, 20 or 30 points from the same matrices.
    traces = np.trace(M, axis1=1, axis2=2)
    sizes = []
    for target in (1.618034, 0.0, -1.0):
        w, v = np.linalg.eig(M[int(np.argmin(np.abs(traces - target)))])
        axis = np.real(v[:, int(np.argmin(np.abs(w - 1)))])
        axis /= np.linalg.norm(axis)
        pts = []
        for g in range(60):
            p = M[g] @ axis
            if all(np.linalg.norm(p - q) > 0.15 for q in pts):
                pts.append(p)
        sizes.append(len(pts))
    print(f"[E539] #17 orbit sizes of a 5-, 3- and 2-fold axis: {sizes}")
    assert sizes == [12, 20, 30]
    five = traces[np.abs(traces - (1 - 5 ** 0.5) / 2) < 0.05]
    assert np.abs(five - (1 - 5 ** 0.5) / 2).max() > 1e-4 > abs(five.mean() - (1 - 5 ** 0.5) / 2) * 100

    # A solvable group of order 60 is harder for this model than A5.
    r, _ = b.train_paradigm("lie_so", D30, k=3, lam=0.5, steps=2400, seed=137, lengths=(6,))
    print(f"[E544] #17 dihedral group of order 60 in SO(3), L=6: {r['accs']['6']}%")
    assert r["accs"]["6"] < 80


def d18_two_reflections_init_counts_and_unconstrained_control():
    """E547-E556: what two reflections span, the initialisation, count models, and a non-orthogonal control."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import cartan_so4_hybrid_discovery as c

    torch.set_num_threads(4)
    c.DEV = torch.device("cpu")
    d = json.loads((ROOT / "research/cartan_so4_hybrid_data.json").read_text())
    lm, mq, s4 = d["enwik8_4L"], d["mqar_2L"], d["s4_state_2L"]

    # Two reflections fix a 2-plane (rank(M - I) = 2); a general rotation of R^4 moves all four directions.
    g = torch.Generator().manual_seed(0)
    u = F.normalize(torch.randn(100, 2, 4, generator=g, dtype=torch.float64), dim=-1)
    I = torch.eye(4, dtype=torch.float64)
    H = I - 2 * u[..., :, None] * u[..., None, :]
    sv = torch.linalg.svdvals(H[:, 0] @ H[:, 1] - I)
    A = torch.randn(4, 4, generator=g, dtype=torch.float64)
    general = torch.linalg.matrix_exp(A - A.T)
    print(f"\n[E547] #18 two reflections: largest 3rd singular value of M - I {sv[:, 2].max():.1e}")
    assert sv[:, 2].max() < 1e-12 and torch.linalg.svdvals(general - I)[-1] > 1e-2

    # The scan is exact and causal, but does about T log T matrix products against T for the loop.
    At = torch.randn(1, 1, 128, 4, 4, generator=g) * 0.4
    Bt = torch.randn(1, 1, 128, 4, 4, generator=g)
    cur, seq = Bt[:, :, 0], [Bt[:, :, 0]]
    for t in range(1, 128):
        cur = cur @ At[:, :, t] + Bt[:, :, t]
        seq.append(cur)
    assert (c.parallel_affine_scan(At, Bt) - torch.stack(seq, 2)).abs().max() < 1e-4
    products = sum(2 * (128 - 2 ** j) for j in range(7))
    assert products == 1538

    # Saved runs: not parameter matched, SO(4) about 4x slower to train than attention, hybrids not separable.
    assert lm["pure_attn"]["summary"]["params"] - lm["pure_diag"]["summary"]["params"] > 150_000
    assert lm["pure_so4"]["summary"]["mean_wall_s"] > 3.5 * lm["pure_attn"]["summary"]["mean_wall_s"]
    gap = lm["hyb_diag"]["summary"]["mean_bpb"] - lm["hyb_so4"]["summary"]["mean_bpb"]
    assert 0 < gap < lm["hyb_diag"]["summary"]["std_bpb"] + lm["hyb_so4"]["summary"]["std_bpb"]
    assert mq["hyb_diag"]["summary"]["mean_acc"] > mq["hyb_so4"]["summary"]["mean_acc"]
    assert mq["pure_so4"]["summary"]["mean_acc"] < mq["pure_diag"]["summary"]["mean_acc"]
    assert min(r["pos_accs"][5] for r in s4["pure_so4"]["runs"]) < 85

    # The tied N(0,1) embedding again: first loss tens of nats.
    torch.manual_seed(42)
    m = c.CircumpunctHybridLM(["so4"] * 4, ctx=128)
    x = torch.randint(0, 256, (16, 129), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        ce = F.cross_entropy(m(x[:, :-1]).reshape(-1, 256), x[:, 1:].reshape(-1)).item()
    print(f"[E549] #18 first-step loss of the saved initialisation: {ce:.1f} nats")
    assert ce > 40

    # Byte count models on the 8,192 bytes actually scored (the bytes are kept outside the repository).
    path = Path.home() / "neonantigrav-artifacts-2026-11-29/gemini-scratch/enwik2m.bin"
    if path.exists():
        raw = path.read_bytes()
        train, val = raw[:1_800_000], raw[1_800_000:1_808_192]
        tables = []
        for order in range(4):
            t = {}
            for i in range(order, len(train)):
                row = t.setdefault(train[i - order:i], {})
                row[train[i]] = row.get(train[i], 0) + 1
            tables.append({k: (sum(v.values()), v) for k, v in t.items()})
        bpb = {}
        for top in (2, 3):
            bits = 0.0
            for i in range(1, len(val)):
                p = 1 / 256
                for order in range(top + 1):  # Witten-Bell interpolation
                    e = tables[order].get(val[i - order:i]) if i >= order else None
                    if e:
                        n, row = e
                        p = (row.get(val[i], 0) + len(row) * p) / (n + len(row))
                bits -= np.log2(p)
            bpb[top] = bits / (len(val) - 1)
        print(f"[E550] #18 count models: order 2 {bpb[2]:.3f}, order 3 {bpb[3]:.3f} bpb")
        assert bpb[3] < lm["pure_so4"]["summary"]["mean_bpb"] < lm["pure_diag"]["summary"]["mean_bpb"] < bpb[2]
        assert bpb[2] < lm["pure_attn"]["summary"]["mean_bpb"]
    else:
        print("[E550] #18 enwik8 bytes not found; count-model comparison skipped")

    # Drop the orthogonality: the same mixer with an unconstrained (norm-scaled) 4x4 transition on S_4.
    class Dense(c.CartanSO4SSM):
        def __init__(self):
            super().__init__(orthogonal=False)
            self.in_u = nn.Linear(128, 8 * 16, bias=False)

        def forward(self, x):
            B, T, _ = x.shape
            kv = self.in_kv(x).view(B, T, 8, 2, 4).permute(0, 2, 1, 3, 4)
            Bt = F.normalize(kv[:, :, :, 0], dim=-1, eps=1e-5)[..., None] * kv[:, :, :, 1][..., None, :]
            gate = torch.sigmoid(self.in_g(x) + 1.5).view(B, T, 8, 4).permute(0, 2, 1, 3)
            M = self.in_u(x).view(B, T, 8, 4, 4).permute(0, 2, 1, 3, 4)
            M = 2 * M / M.flatten(-2).norm(dim=-1).clamp_min(1e-5)[..., None, None]
            S = c.parallel_affine_scan(M * gate[..., None], Bt)
            q = self.in_q(x).view(B, T, 8, 4).permute(0, 2, 1, 3)
            return self.out_proj((q[..., None, :] @ S).squeeze(-2).permute(0, 2, 1, 3).reshape(B, T, 32))

    original = c.CircumpunctHybridLM

    def dense_model(mixers, **kw):
        model = original(["diag"] * len(mixers), **kw)
        for block in model.blocks:
            block.ssm = Dense()
        return model

    c.CircumpunctHybridLM = dense_model
    try:
        r = c.run_s4_word(c.build_S4(), ["diag", "diag"], steps=600, seed=42)
    finally:
        c.CircumpunctHybridLM = original
    print(f"[E552] #18 unconstrained 4x4 transition on S4, positions 1-6: {r['pos_accs']}")
    assert r["pos_accs"][5] > 98 > s4["pure_so4"]["summary"]["pos_accs"][5]


def d19_window_counts_causality_and_diagonal_recall():
    """E557-E565: initialisation, scored bytes, count models, causality, and layer order without SO(4)."""
    import torch
    import torch.nn.functional as F
    import llama3_vs_cartan_so4_discovery as v

    torch.set_num_threads(4)
    v.DEV = torch.device("cpu")
    d = json.loads((ROOT / "research/llama3_vs_cartan_so4_data.json").read_text())
    lm, mq = d["enwik8_converged"], d["mqar_sandwich"]

    # Not parameter matched, still falling at step 800, and every T scores the same 8,192 bytes.
    assert lm["llama3_rope"]["summary"]["params"] - lm["pure_so4"]["summary"]["params"] > 140_000
    for arm in lm.values():
        assert arm["curve"][-2]["val_bpb"] - arm["curve"][-1]["val_bpb"] > 0.04
    assert all(4 * max(2, 2048 // T) * T == 8192 for T in (128, 256, 512, 1024))

    # The tied N(0,1) embedding: first loss near 100 nats.
    torch.manual_seed(42)
    attn = v.ModernPosFreeLM(["rope_attn"] * 4, mlp="swiglu")
    so4 = v.ModernPosFreeLM(["so4"] * 4)
    x = torch.randint(0, 256, (4, 257), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        ce = F.cross_entropy(attn(x[:, :128]).reshape(-1, 256), x[:, 1:129].reshape(-1)).item()
        # Causal models: a longer window changes nothing before position 128, so only the context differs.
        for model in (attn, so4):
            short, long = model(x[:, :128]), model(x[:, :256])[:, :128]
            assert (short - long).abs().max() < 1e-3 * short.abs().max()
    print(f"\n[E558] #19 first-step loss of the saved attention initialisation: {ce:.1f} nats")
    assert ce > 40

    # Layer-0 attention: the score on position s does not depend on the token before s.
    block = attn.blocks[0]

    def scores(tokens):
        h = block.n1(attn.tok(tokens))
        q, k, _ = block.qkv(h).chunk(3, dim=-1)
        q = v.apply_rope(q.view(1, -1, 4, 32).transpose(1, 2))
        k = v.apply_rope(k.view(1, -1, 4, 32).transpose(1, 2))
        return q @ k.transpose(-1, -2)

    tokens = x[:1, :16].clone()
    changed = tokens.clone()
    changed[0, 4] = (changed[0, 4] + 1) % 256
    with torch.no_grad():
        assert torch.allclose(scores(tokens)[..., 12, 5], scores(changed)[..., 12, 5])

    # Byte count models on the 8,192 bytes actually scored (the bytes are kept outside the repository).
    path = Path.home() / "neonantigrav-artifacts-2026-11-29/gemini-scratch/enwik2m.bin"
    if path.exists():
        raw = path.read_bytes()
        train, val = raw[:1_800_000], raw[1_800_000:1_808_192]
        tables = []
        for order in range(6):
            t = {}
            for i in range(order, len(train)):
                row = t.setdefault(train[i - order:i], {})
                row[train[i]] = row.get(train[i], 0) + 1
            tables.append({k: (sum(r.values()), r) for k, r in t.items()})
        bpb = {}
        for top in (4, 5):
            bits = 0.0
            for i in range(1, len(val)):
                p = 1 / 256
                for order in range(top + 1):  # Witten-Bell interpolation
                    e = tables[order].get(val[i - order:i]) if i >= order else None
                    if e:
                        n, row = e
                        p = (row.get(val[i], 0) + len(row) * p) / (n + len(row))
                bits -= np.log2(p)
            bpb[top] = bits / (len(val) - 1)
        print(f"[E562] #19 count models: order 4 {bpb[4]:.3f}, order 5 {bpb[5]:.3f} bpb")
        so4_bpb = lm["pure_so4"]["summary"]["mean_extrap"]["128"]
        assert bpb[5] < so4_bpb < bpb[4] + 0.01
        assert bpb[4] < lm["llama3_rope"]["summary"]["mean_extrap"]["128"] - 0.25
    else:
        print("[E562] #19 enwik8 bytes not found; count-model comparison skipped")

    # Layer order does not need SO(4): a diagonal mixer then attention, two layers, solves the recall task.
    assert mq["pos_L0"]["summary"]["mean_acc"] < 20 < 99 < mq["pos_L1"]["summary"]["mean_acc"]
    r = v.run_mqar(["diag", "rope_attn"], steps=450, seed=42)
    print(f"[E564] #19 diagonal mixer then attention, 8-pair recall: {r['acc']:.2f}%")
    assert r["acc"] > 98


def d20_scored_bytes_random_angles_and_untrained_rank():
    """E566-E573: the bpb divisor, last-layer rank, untrained rank, Layer-0 locality, random angles, space gate."""
    import torch
    import torch.nn.functional as F
    import bpe_so4_mechanistic_discovery as v

    torch.set_num_threads(4)
    d = json.loads((ROOT / "research/bpe_so4_mechanistic_data.json").read_text())
    res, anat, bpt = d["bpe_results"], d["so4_anatomy"], d["bpe_info"]["bytes_per_token_val"]

    # "7.4x" is layer 2; at the last layer pure SO(4) is below attention.
    so4_r, att_r = (res[k]["summary"]["r_layers"] for k in ("pure_so4_bpe", "llama3_bpe"))
    assert so4_r[2] > 7 * att_r[2] and so4_r[4] < att_r[4]

    # A two-reflection rotation of two random directions in R^4: mean angle 126.5 degrees, like every class.
    u = np.random.default_rng(0).standard_normal((2, 200_000, 4))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    mean = np.degrees(2 * np.arccos(np.abs((u[0] * u[1]).sum(-1)).clip(0, 1))).mean()
    print(f"\n[E571] #20 mean rotation angle for random directions: {mean:.1f} degrees")
    assert abs(mean - 126.5) < 0.5
    assert all(abs(r["mean_angle_deg"] - mean) < 6 for r in anat["by_class"]["L0"])

    # A Layer-0 angle and gate depend on the current byte only.
    torch.manual_seed(42)
    m = v.ModernPosFreeLM(["so4"] * 4, vocab=256)
    x = torch.randint(0, 256, (1, 32), generator=torch.Generator().manual_seed(0))
    y = x.clone()
    y[0, :20] = (y[0, :20] + 1) % 256
    with torch.no_grad():
        parts = [m.blocks[0].ssm(m.blocks[0].n1(m.tok(t)), return_geom=True)[1:] for t in (x, y)]
    assert torch.allclose(parts[0][0][:, :, 20:], parts[1][0][:, :, 20:])
    assert torch.allclose(parts[0][1][:, :, 20:], parts[1][1][:, :, 20:])

    # With small weights, attention is low-rank at depth before any training; a recurrence is not.
    ids = torch.randint(0, 1024, (2, 128), generator=torch.Generator().manual_seed(1))
    last = {}
    for name, mixer, mlp in (("attn", "rope_attn", "swiglu"), ("diag", "diag", "pure_odot")):
        torch.manual_seed(42)
        m = v.ModernPosFreeLM([mixer] * 4, mlp=mlp)
        for mod in m.modules():
            if isinstance(mod, (torch.nn.Linear, torch.nn.Embedding)):
                torch.nn.init.normal_(mod.weight, std=0.02)
                if getattr(mod, "bias", None) is not None:
                    torch.nn.init.zeros_(mod.bias)
        with torch.no_grad():
            last[name] = math.exp(float(v.torch_S2(m(ids, return_h=True)[1][-1].reshape(-1, 128))))
    print(f"[E570] #20 untrained last-layer r_eff: attention {last['attn']:.1f}, diagonal {last['diag']:.1f}")
    assert last["attn"] < 10 and last["diag"] > 40

    path = Path.home() / "neonantigrav-artifacts-2026-11-29/gemini-scratch/enwik2m.bin"
    if not path.exists():
        print("[E567/E568/E573] #20 enwik8 bytes not found; skipped")
        return
    raw = path.read_bytes()

    def merge(seq, a, b, new):
        out, i, n = [], 0, len(seq)
        while i < n:
            if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                out.append(new)
                i += 2
            else:
                out.append(seq[i])
                i += 1
        return out

    # The script's tokenizer, applied only to the start of validation.
    train, val = list(raw[:250_000]), list(raw[1_600_000:1_640_000])
    length = {i: 1 for i in range(256)}
    for new in range(256, 1024):
        arr = np.array(train, dtype=np.int64)
        pairs, counts = np.unique((arr[:-1] << 16) | arr[1:], return_counts=True)
        a, b = divmod(int(pairs[np.argmax(counts)]), 1 << 16)
        length[new] = length[a] + length[b]
        train, val = merge(train, a, b, new), merge(val, a, b, new)
    assert len(val) > 8193
    scored = sum(length[t] for t in val[1:8193])
    print(f"[E567] #20 bytes per scored token {scored / 8192:.3f}, divisor used {bpt}")
    assert 1.04 < scored / 8192 / bpt < 1.06

    # A byte count model of order 4 on the same bytes is below every saved arm's true bits per byte.
    start = 1_600_000 + length[val[0]]
    fit, test = raw[:1_600_000], raw[start - 4:start + scored]
    tables = []
    for order in range(5):
        t = {}
        for i in range(order, len(fit)):
            row = t.setdefault(fit[i - order:i], {})
            row[fit[i]] = row.get(fit[i], 0) + 1
        tables.append({k: (sum(r.values()), r) for k, r in t.items()})
    bits = 0.0
    for i in range(4, len(test)):
        p = 1 / 256
        for order in range(5):  # Witten-Bell interpolation
            e = tables[order].get(test[i - order:i])
            if e:
                n, row = e
                p = (row.get(test[i], 0) + len(row) * p) / (n + len(row))
        bits -= np.log2(p)
    count_bpb = bits / (len(test) - 4)
    best = min(a["summary"]["mean_bpb"]["128"] for a in res.values()) * bpt / (scored / 8192)
    print(f"[E568] #20 byte order-4 count model {count_bpb:.3f}, best saved arm {best:.3f} true bpb")
    assert count_bpb < best

    # The space gate does not need SO(4): one diagonal layer, briefly trained, already gives spaces the lower gate.
    data = torch.tensor(list(raw[:1_600_000]))
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    m = v.ModernPosFreeLM(["diag"], vocab=256)

    def gates():
        with torch.no_grad():
            h = m.blocks[0].n1(m.tok(torch.arange(256)[None]))
            g = torch.sigmoid(m.blocks[0].ssm.in_g(h) + 1.5)[0].mean(-1)
        return float(g[32]), float(g[97:123].mean())

    before = gates()
    opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, betas=(0.9, 0.95), weight_decay=0.05)
    for _ in range(200):
        ix = rng.integers(0, len(data) - 65, size=24)
        x = torch.stack([data[i:i + 64] for i in ix])
        y = torch.stack([data[i + 1:i + 65] for i in ix])
        opt.zero_grad()
        F.cross_entropy(m(x).reshape(-1, 256), y.reshape(-1)).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    after = gates()
    print(f"[E573] #20 diagonal gate, space / letters: untrained {before[0]:.2f}/{before[1]:.2f}, "
          f"trained {after[0]:.2f}/{after[1]:.2f}")
    assert abs(before[0] - before[1]) < 0.05 and after[1] - after[0] > 0.15


def d21_polar_set_vacuous_bound_and_tuned_adamw():
    """E574-E582: S2 does not pick out UV^T, the "speed limit" holds for any trajectory, no soliton, tuned AdamW."""
    import torch
    import thermo_muon_speedlimit_discovery as w

    torch.set_num_threads(4)
    d = json.loads((ROOT / "research/thermo_muon_speedlimit_data.json").read_text())
    grok, traces = d["module2_grokking_speed_limit"], d["module2_grokking_speed_limit"]["soliton_traces_M32"]

    # S2 has the same maximum, log r, at every scaled semi-orthogonal matrix, related to G or not.
    gen = torch.Generator().manual_seed(0)
    G = torch.randn(32, 64, generator=gen)
    U, _, Vh = torch.linalg.svd(G, full_matrices=False)
    P = U @ Vh
    Q = torch.linalg.qr(torch.randn(64, 64, generator=gen))[0][:32]
    for X in (P, Q, -P, 7 * P):
        assert abs(w.matrix_s2_isotropy(X) - math.log(32)) < 1e-4
    assert abs(float((P * Q).sum()) / 32) < 0.1
    # Five quintic steps approximate the polar factor loosely, even for a well-conditioned input.
    A = U @ torch.diag(torch.logspace(0, -1, 32)) @ Vh
    sv = torch.linalg.svdvals(w.newton_schulz_5(A)) / 1.6
    print(f"\n[E574] #21 singular values after 5 steps, condition number 10: {sv.min():.2f} to {sv.max():.2f}")
    assert sv.min() < 0.75 and sv.max() > 1.1

    # A_FR*K >= L^2 >= d^2 holds for a trajectory of random outputs: it cannot fail and tests nothing.
    ps = [torch.randn(50, 31, generator=gen) for _ in range(12)]
    step = [w.fisher_rao_dist(a, b) for a, b in zip(ps, ps[1:])]
    L = sum(step)
    assert len(step) * sum(x * x for x in step) >= L * L - 1e-6 and L >= w.fisher_rao_dist(ps[0], ps[-1])
    # Path efficiency does not rank learning: on Z31 SGD never groks and is "most efficient".
    z = grok["Z31"]
    assert z["SGD+Mom"]["n_grok"] == 0 and z["SGD+Mom"]["mean_eta_fr_pct"] > z["All-Muon"]["mean_eta_fr_pct"]
    # No test-velocity pulse at T95: it peaks early and has decayed by then.
    for mode, tr in traces.items():
        t95 = next(p["step"] for p in tr if p["te_acc"] >= 0.95)
        at = next(p for p in tr if p["step"] == t95)["v_fr_te"]
        peak = max(tr, key=lambda p: p["v_fr_te"])
        print(f"[E576] #21 {mode}: test velocity peaks at step {peak['step']} ({peak['v_fr_te']:.1f}), "
              f"{at:.1f} at T95 = {t95}")
        assert peak["step"] < t95 and at < 0.2 * peak["v_fr_te"]

    # A high embedding S2 is what an untrained 32 x 64 Gaussian already nearly has.
    untrained = np.mean([w.safe_s2(torch.randn(32, 64, generator=gen)) for _ in range(20)])
    assert 2.95 < untrained < 3.1 < math.log(31)

    # Grokking on M32 (seeds 42-44, CPU): the saved gap goes when AdamW gets Muon's decay per step, and
    # reverses when its learning rate is tuned.
    T = np.array(w.gu.build_chein_M32(), dtype=np.int64)
    base = w.HybridMuonAdamW

    def t95(mode, steps, **over):
        w.HybridMuonAdamW = lambda m, a, **k: base(m, a, **{**k, **over})
        try:
            runs = [w.run_grokking_optimizer(T, 0.55, mode, seed=s, steps=steps) for s in (42, 43, 44)]
        finally:
            w.HybridMuonAdamW = base
        return runs

    # Muon: lr 0.015 x wd 0.25. AdamW: 0.004 x 0.25; wd 0.9375 gives the same decay per step.
    matched = t95("All-AdamW", 900, wd=0.9375)
    tuned = t95("All-AdamW", 200, adam_lr=0.064, wd=0.9375)
    muon_best = t95("All-Muon", 400, muon_lr=0.48)
    m, a, b = ([r["t95"] for r in x] for x in (matched, tuned, muon_best))
    print(f"[E577] #21 M32 T95: AdamW decay-matched {m}, AdamW lr 0.064 {a}, Muon lr 0.48 {b}")
    saved_adam = [s["t95"] for s in grok["M32"]["All-AdamW"]["seeds"]]
    saved_muon = [s["t95"] for s in grok["M32"]["All-Muon"]["seeds"]]
    assert np.mean(m) < 1.15 * np.mean(saved_muon) < 0.6 * np.mean(saved_adam)
    assert max(a) < min(b) and max(b) < min(saved_muon)
    # Grokking without a high S2.
    assert np.mean([r["s2_e"] for r in tuned]) < 3.0

    # The enwik8 runs start near 150 bits per byte (uniform output: 8).
    for r in d["module3_enwik8_thermo"].values():
        assert r["curve_seed42"][0]["val_bpb"] > 100

    path = Path.home() / "neonantigrav-artifacts-2026-11-29/gemini-scratch/enwik2m.bin"
    if not path.exists():
        print("[E581] #21 enwik8 bytes not found; count-model comparison skipped")
        return
    raw = path.read_bytes()
    train, val = raw[:1_750_000], raw[1_750_000:1_750_000 + 8193]  # the script's split and scored bytes
    tables = [{} for _ in range(6)]
    for order in range(6):
        for i in range(order, len(train)):
            row = tables[order].setdefault(train[i - order:i], {})
            row[train[i]] = row.get(train[i], 0) + 1
    totals = [{k: (sum(v.values()), len(v)) for k, v in t.items()} for t in tables]
    bits = 0.0
    for i in range(1, 8193):
        p = 1 / 256
        for order in range(6):  # Witten-Bell interpolation
            ctx = val[i - order:i] if i >= order else None
            row = tables[order].get(ctx) if ctx is not None else None
            if row:
                n, types = totals[order][ctx]
                p = (row.get(val[i], 0) + types * p) / (n + types)
        bits -= math.log2(p)
    bpb = bits / 8192
    best = min(r["mean_extrap_bpb"]["128"] for r in d["module3_enwik8_thermo"].values())
    print(f"[E581] #21 order-5 byte count model {bpb:.3f} bpb on the scored bytes; best saved network {best:.3f}")
    assert bpb < best - 0.05


def d22_built_in_permutation_baselines_at_chance_and_depth_controls():
    """E583-E590: the exact pointer chaser needs no training, the A5 baselines had not learned, what the grid compares."""
    import torch
    import torch.nn.functional as F
    import testtime_depth_extrap_discovery as w

    torch.set_num_threads(4)
    d = json.loads((ROOT / "research/testtime_depth_extrap_data.json").read_text())

    # Untrained, with the readout set to its own frame: 100% at any depth.
    torch.manual_seed(42)
    m = w.LoopedPointerOperator(mode="exact_iso", d=48)
    with torch.no_grad():
        m.head.weight.copy_(m._orthonormal_frame())
        for D in (1, 4, 256, 1024):
            P, u, y = w.gen_pointer_batch(256, D, np.random.default_rng(D))
            assert bool((m(P, u, D).argmax(-1) == y).all())
    print("\n[E583] #22 untrained exact-isometric pointer chaser: 100% at D = 1, 4, 256 and 1024")

    # A5: the baselines sat at the "answer s0" rate, i.e. they had not learned the training depths.
    T = w.build_a5_table()
    ident = next(g for g in range(60) if all(T[a, g] == a for a in range(60)))
    same2 = np.mean([T[a, b] == ident for a in range(60) for b in range(60)])
    same4 = np.mean([T[T[T[a, b], a], b] == ident for a in range(60) for b in range(60)])
    a5 = d["module2_a5_depth"]
    for name in ("Looped Residual MLP", "Looped Unconstrained GL(4)"):
        acc = a5[name]["mean_accs"]
        print(f"[E584] #22 saved {name}: D=1 {acc['1']}%, D=2 {acc['2']}%, D=4 {acc['4']}% "
              f"(answering s0 gets {100 * same2:.1f}% at D=2, {100 * same4:.1f}% at D=4)")
        assert acc["1"] < 3 and acc["2"] < 3 and acc["4"] < 100 * same4 + 1

    # The same GL(4) at the SO(4) arm's learning rate (2.5e-2, not 1e-2) learns, then fails in depth.
    torch.manual_seed(44)
    rng = np.random.default_rng(44)
    m = w.A5DepthModel(mode="gl4")
    lr = 2.5e-2
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    for step in range(1, 751):
        for g in opt.param_groups:
            g["lr"] = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * step / 750)))
        D = int(rng.integers(1, 5))
        s0, g1, g2, y = w.gen_a5_depth_batch(T, 256, D, rng)
        opt.zero_grad()
        F.cross_entropy(m(s0, g1, g2, D), y).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    acc = {}
    with torch.no_grad():
        for D in (1, 2, 256):
            s0, g1, g2, y = w.gen_a5_depth_batch(T, 512, D, np.random.default_rng(2000 + 44 * 41 + D))
            acc[D] = 100 * float((m(s0, g1, g2, D).argmax(-1) == y).float().mean())
    print(f"[E585] #22 GL(4) at lr 2.5e-2, seed 44: D=1 {acc[1]:.1f}%, D=2 {acc[2]:.1f}%, D=256 {acc[256]:.1f}%")
    assert acc[1] > 95 and acc[2] > 95 and acc[256] < 40 < a5["Looped Cartan-SO(4) (|λ|=1)"]["mean_accs"]["256"]

    # The alternating product is periodic in D (period divides 60), so D = 256 repeats a shallow answer.
    s0, g1, g2 = np.arange(60).repeat(3600), np.tile(np.arange(60).repeat(60), 60), np.tile(np.arange(60), 3600)
    cur, seen = s0.copy(), {}
    for step in range(64):
        cur = T[cur, g1 if step % 2 == 0 else g2]
        seen[step + 1] = cur.copy()
    assert all((seen[k] == seen[k + 60]).all() for k in (1, 2, 3, 4))

    # enwik8 grid: the gated attention model is ahead at the training length; 4.36x is against the naive arm.
    e = d["module3_enwik8_2d_grid"]
    geo, tri = e["Looped Llama-3 + Geodesic-⊙"]["corners"], e["Looped Triple-⊙ (SO4+Geo+Muon)"]["corners"]
    naive = e["Looped Llama-3 (Naive)"]["corners"]
    assert geo["in_dist_T128_D4"] < tri["in_dist_T128_D4"]
    assert round(2 ** (naive["joint_32x_T1024_D16"] - tri["joint_32x_T1024_D16"]), 2) == 4.36

    path = Path.home() / "neonantigrav-artifacts-2026-11-29/gemini-scratch/enwik2m.bin"
    if not path.exists():
        print("[E589] #22 enwik8 bytes not found; count-model comparison skipped")
        return
    raw = path.read_bytes()
    train, val = raw[:1_750_000], raw[1_750_000:1_750_000 + 4097]  # the script's split and scored bytes
    tables = [{} for _ in range(6)]
    for order in range(6):
        for i in range(order, len(train)):
            row = tables[order].setdefault(train[i - order:i], {})
            row[train[i]] = row.get(train[i], 0) + 1
    bits = 0.0
    for i in range(1, 4097):
        p = 1 / 256
        for order in range(min(i, 5) + 1):  # Witten-Bell interpolation
            row = tables[order].get(val[i - order:i])
            if row:
                p = (row.get(val[i], 0) + len(row) * p) / (sum(row.values()) + len(row))
        bits -= math.log2(p)
    best = min(v for r in e.values() for g in r["grid_T_D"].values() for v in g.values())
    print(f"[E589] #22 order-5 byte count model {bits / 4096:.3f} bpb on the scored bytes; best network cell {best:.3f}")
    assert bits / 4096 < best - 0.05


def d23_kernel_timings_widths_tuned_baseline_and_kernel_math():
    import ast
    import torch
    research = ROOT / "research"
    d = json.loads((research / "triton_so4_scaleup_data.json").read_text())
    rows = {r["T"]: r for r in d["module1_triton_kernel"]["benchmark"]}
    # E591: forward+backward, the kernel is slower than SDPA at six of the seven lengths
    ratio = {T: r["flash_fb_ms"] / r["triton_fb_ms"] for T, r in rows.items()}
    slow = {T: round(1 / v, 2) for T, v in ratio.items() if v < 1}
    assert sorted(slow) == [256, 512, 1024, 2048, 4096, 8192] and max(slow.values()) > 2.9
    assert [T for T, r in rows.items() if r["triton_fwd_ms"] < r["flash_fwd_ms"]] == [16384]
    naive = {T: r["speedup_vs_pytorch_fb"] for T, r in rows.items() if r["speedup_vs_pytorch_fb"]}
    assert max(naive, key=naive.get) == 512 and min(naive.values()) == 13.48
    assert rows[256]["triton_fb_ms"] > rows[512]["triton_fb_ms"]  # twice the work, less time: noisy timings
    print(f"[E591] #23 kernel slower than SDPA (fwd+bwd) by {slow}; faster only at 16,384 ({ratio[16384]:.2f}x)")
    # E592: the two operators had different widths, so the tensors differ in size
    flash_in, scan_in = 3 * 4 * 8 * 16384 * 64 * 2, 6 * 4 * 32 * 16384 * 4 * 2
    assert flash_in == 2 * scan_in and 8 * 64 == 4 * 32 * 4
    print(f"[E592] #23 at 16K: SDPA inputs {flash_in >> 20} MiB (512 channels), scan inputs {scan_in >> 20} MiB (128 channels)")

    # E593: kernel maths, run on the CPU through a stand-in for triton.language
    src = (research / "triton_so4_scaleup_gpu.py").read_text()
    defs = {n.name: n for n in ast.parse(src).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}

    class Val(float):
        def to(self, _):
            return self

    class Ptr:
        def __init__(self, a, i=0):
            self.a, self.i = a, i

        def __add__(self, j):
            return Ptr(self.a, self.i + j)

    class TL:
        float32 = None
        constexpr = None
        stores = []

        def program_id(self, _):
            return 0

        def load(self, p):
            return Val(p.a[p.i])

        def store(self, p, v):
            self.stores.append(p.a)
            p.a[p.i] = v

    tl = TL()
    ns = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional, "math": math, "tl": tl}
    for name in ("_so4_fwd_kernel", "_so4_bwd_kernel", "pytorch_hillis_steele_so4"):
        defs[name].decorator_list = []
        exec(compile(ast.Module([defs[name]], []), name, "exec"), ns)
    gen = torch.Generator().manual_seed(0)
    T = 24
    x = [torch.randn(1, 1, T, 4, generator=gen, dtype=torch.float64) for _ in range(6)]
    for i in (1, 4, 5):
        x[i] = torch.nn.functional.normalize(x[i], dim=-1)
    x[3] = torch.sigmoid(x[3] + 1.5)
    x = [t.requires_grad_(True) for t in x]
    ref = ns["pytorch_hillis_steele_so4"](*x)
    dy = torch.randn(ref.shape, generator=gen, dtype=torch.float64)
    grads = torch.autograd.grad(ref, x, dy)
    flat = [t.detach().numpy().ravel() for t in x]
    y, hist = np.zeros(4 * T), np.zeros(16 * T)
    ns["_so4_fwd_kernel"](*[Ptr(a) for a in flat], Ptr(y), Ptr(hist), 4 * T, 4, 16 * T, 16, T)
    assert sum(a is hist for a in tl.stores) == 16 * T  # the state goes to memory at every step
    out = [np.zeros(4 * T) for _ in range(6)]
    ns["_so4_bwd_kernel"](*[Ptr(a) for a in flat], Ptr(dy.numpy().ravel()), Ptr(hist),
                          *[Ptr(a) for a in out], 4 * T, 4, 16 * T, 16, T)
    err = max([np.abs(y - ref.detach().numpy().ravel()).max()] +
              [np.abs(a - g.numpy().ravel()).max() for a, g in zip(out, grads)])
    assert err < 1e-10
    assert not [n for n in ast.walk(ast.parse(src))  # defined, never used: no chunk checkpointing
                if isinstance(n, ast.Name) and n.id == "CHUNK_SIZE" and isinstance(n.ctx, ast.Load)]
    assert "bwd_rel" not in d["module1_triton_kernel"]  # the quoted relative error was printed, not saved
    print(f"[E593] #23 kernel forward and backward agree with autograd in float64 to {err:.1e}; state stored every step")

    # E594: parameters, and the same Llama model with another Muon rate in #26's script
    for name in ("RMSNorm", "apply_rope", "TritonCartanSO4Mixer", "FrontierBlock", "FrontierLM"):
        exec(compile(ast.Module([defs[name]], []), name, "exec"), ns)
    m = d["module2_scaleup_50m"]
    l3, hyb, pure = m.values()
    with torch.device("meta"):
        for mixers, mlp, row in (("rope_attn", "swiglu", l3), ("so4", "pure_odot", pure)):
            net = ns["FrontierLM"]([mixers] * 8, mlp=mlp)
            assert sum(p.numel() for p in net.parameters()) == row["params"]
        attn = ns["FrontierBlock"](mixer="rope_attn")
        scan = ns["FrontierBlock"](mixer="so4")
    n_attn = sum(p.numel() for k in (attn.qkv, attn.proj) for p in k.parameters())
    n_scan = sum(p.numel() for p in scan.ssm.parameters())
    assert (n_attn, n_scan) == (1_048_576, 458_880) and l3["params"] - pure["params"] == 8 * (n_attn - n_scan)
    sweep = json.loads((research / "reviewer2_stress_data.json").read_text())["module1_llama3_fairness_sweep"]
    tuned = sweep["arms"]["Llama-3 Muon (0.01 / 1.5e-3)"]
    assert tuned["params"] == l3["params"] and tuned["tokens_m"] == 7.37 and l3["curve"][-1]["tokens_m"] == 10.65
    assert tuned["extrap_ppl"]["512"] == 137.4 and l3["extrap_ppl"]["512"] == 197.39
    assert tuned["extrap_ppl"]["4096"] == 170.52 and l3["extrap_ppl"]["4096"] == 231.78
    print(f"[E594] #23 Llama arm 197.4 / 231.8 PPL at 10.65M tokens; Muon lr 0.01 (#26) 137.4 / 170.5 at 7.37M; "
          f"SO(4) arms {hyb['extrap_ppl']['512']} and {pure['extrap_ppl']['512']} at 10.65M")
    # E595: every evaluation length scores the same 32,768 tokens
    spans = {L: 4 * max(2, 8192 // L) * L for L in (512, 1024, 2048, 4096)}
    assert set(spans.values()) == {32768}
    gain = pure["extrap_ppl"]["512"] / pure["extrap_ppl"]["4096"] - 1
    assert 0.012 < gain < 0.015 and hyb["extrap_ppl"]["4096"] > hyb["extrap_ppl"]["2048"]
    print(f"[E595] #23 same {spans[512]} tokens at every length; Pure SO(4) 512 -> 4,096 PPL falls {100 * gain:.1f}%")
    # E596: speed of the whole models
    assert l3["toks_per_sec"] > hyb["toks_per_sec"] > pure["toks_per_sec"]
    print(f"[E596] #23 training throughput: attention model {l3['toks_per_sec'] / pure['toks_per_sec']:.2f}x the pure SO(4) model's")


def d24_block_size_guessing_floors_head_sum_recall_and_reruns():
    """E597-E602: #24 saved numbers, guessing floors, a k = 2 recall construction, audit reruns."""
    research = Path(__file__).resolve().parent.parent / "research"
    d = json.loads((research / "holographic_sok_capacity_data.json").read_text())
    m1, m2, m3 = (d[k] for k in ("module1_capacity_phase", "module2_three_pillars", "module3_enwik8_iso_k"))
    so = [f"Cartan-SO({k}) ({n}×{k})" for n, k in ((16, 2), (8, 4), (4, 8), (2, 16))]

    # E597: sixteen SO(2) heads (M_t = I), summed in the readout, recall 31 pairs exactly
    H = np.array([[1.0]])
    while len(H) < 32:
        H = np.block([[H, H], [H, -H]])
    keys = H[1:].reshape(31, 16, 2) / math.sqrt(2.0)  # unit norm per head, as the model normalises
    vals = np.random.default_rng(0).standard_normal((31, 2))
    S = np.einsum("ihk,iv->hkv", keys, vals)
    assert np.abs(np.einsum("ihk,hkv->iv", keys, S) / 16 - vals).max() < 1e-12
    acc = lambda name, M: m1[name]["by_M"][str(M)]["mean_acc"]
    assert acc(so[2], 8) == 97.5 and acc(so[2], 12) == 71.42 and acc(so[1], 4) == 90.77
    print("[E597] 16 x SO(2) hand-set: 31 pairs recalled exactly with k = 2; saved SO(8) 97.5% at M = 8, 71.4% at M = 12")

    # E598: the saved DeltaNet and diagonal arms sit near the floor of guessing a value from the sequence
    def floor(M, n=1500):
        rng = np.random.default_rng(542)
        hit = 0.0
        for _ in range(n):
            rng.choice(32, size=M, replace=False)
            vs = rng.integers(32, 64, size=M)
            rng.permutation(M)
            hit += (vs[:, None] == vs[None, :]).mean()
        return 100 * hit / n

    floors = [floor(M) for M in (4, 8, 12)]
    assert all(abs(a - b) < 0.2 for a, b in zip(floors, (27.5, 15.4, 11.2))), floors
    delta = [acc("DeltaNet (4×8)", M) for M in (4, 8, 12)]
    assert all(0 < a - f < 4.5 for a, f in zip(delta, floors))
    assert abs(m2["DeltaNet (4×8)"]["overwrite_mqar"]["mean_acc"] - 19.3) < 0.5
    assert m1["DeltaNet (4×8)"]["state_slots"] == 256 and m1[so[3]]["state_slots"] == 512
    run = json.loads((Path(__file__).resolve().parent / "d24_recall_rerun.json").read_text())["runs"]

    def got(task, mode, k, steps, lr=0.004):
        return [r["acc"] for r in run if (r["task"], r["mode"], r["k"], r["schedule_steps"], r["lr"]) == (task, mode, k, steps, lr)]

    assert got("mqar8", "deltanet", 8, 2400) == [98.6, 98.61] and got("mqar8", "deltanet", 8, 2400, 0.001) == [98.01]
    assert got("mqar8", "deltanet", 8, 480) == [18.57] and got("mqar8", "so", 16, 480) == [99.92]
    assert got("mqar8", "deltanet", 16, 480) == [98.03, 18.0] and got("mqar8", "deltanet", 16, 2400) == [99.74, 99.82]
    assert got("overwrite", "deltanet", 8, 2400) == [96.24] and got("overwrite", "deltanet", 16, 480) == [82.72, 18.76]
    print(f"[E598] guessing floors {floors[0]:.1f}/{floors[1]:.1f}/{floors[2]:.1f}%, saved DeltaNet {delta}; at 2,400 steps 98.6/98.6%")
    # E599: no rotation, SO(16)'s state, same budget
    assert got("mqar8", "diag", 16, 480) == [99.32, 91.15] and got("overwrite", "diag", 16, 480) == [48.9, 47.11]
    assert got("mqar8", "so", 2, 2400) == [11.75, 13.16] and got("mqar8", "so", 4, 2400) == [45.71, 60.13]
    print("[E599] diagonal 2x16 at 480 steps: 99.3 / 91.2% MQAR-8, 48.9 / 47.1% overwrite")

    # E827-E828: longer budgets for Cartan-Delta SO(8) (#24) and the Pure SO(16) passkey arm (#26)
    assert got("mqar8", "cartan_delta", 8, 2400) == [92.29, 97.23] and got("overwrite", "cartan_delta", 8, 2400) == [87.3, 97.38]
    long26 = json.loads((Path(__file__).resolve().parent / "d26_pure_longer.json").read_text())
    arm26 = long26["models"]["Pure Cartan-SO(16) (0% KV)"]
    assert long26["steps"] == 4200 and max(arm26["tok_acc"].values()) < 4 and set(arm26["exact_acc"].values()) == {0.0}
    print("[E827-E828] Cartan-Delta 92.3 / 97.2% MQAR-8, 87.3 / 97.4% overwrite at 2,400 steps; Pure SO(16) passkey still at chance at 4,200")

    # E600: equal parameters for the SO(k) arms only; the state grows 8x
    assert {m1[n]["params"] for n in so} == {336320}
    assert (m1["DeltaNet (4×8)"]["params"], m1["Diag-SSM (4×8)"]["params"]) == (320968, 319936)
    assert [m1[n]["state_slots"] for n in so] == [64, 128, 256, 512]
    arms = list(m3.values())
    assert {a["params"] for a in arms} == {672512} and (arms[0]["mean_wall_s"], arms[-1]["mean_wall_s"]) == (71.8, 175.1)
    print("[E600] state 64 -> 512 numbers (8x); enwik8 run time 71.8 -> 175.1 s")
    # E601: enwik8 means fall with k, the first step inside the seed spread; same bytes at every length
    at128 = [a["mean_extrap_bpb"]["128"] for a in arms]
    assert all(x > y for x, y in zip(at128, at128[1:])) and at128[0] - at128[1] < arms[1]["std_128"]
    assert {4 * max(2, 2048 // L) * L for L in (128, 256, 512, 1024)} == {8192}
    print(f"[E601] T=128 means {at128}; k=4 seed std {arms[1]['std_128']}; every length scores 8,192 bytes")
    # E602: the S4 pillar is at chance for every arm
    t6 = [r["s4_tracking"]["t6_acc"] for r in m2.values()]
    assert max(t6) < 6.5 and m2["Cartan-Delta SO(8)"]["overwrite_mqar"]["std_acc"] == 27.3
    print(f"[E602] S4 t = 6 accuracy {min(t6)}-{max(t6)}% (chance 4.2%)")


def d25_kernel_widths_state_sizes_untuned_baseline_and_bos_seeds():
    """E603-E610: #25 saved timings and perplexities, kernel math, <BOS> S4 rerun."""
    import torch
    root = Path(__file__).resolve().parent.parent
    d = json.loads((root / "research" / "triton_so16_jubilee_data.json").read_text())
    src = (root / "research" / "triton_so16_jubilee_gpu.py").read_text()
    m1, m2, m3, h = d["module1_triton_sok"], d["module2_scaleup_46m_sok"], d["module3_bos_s4"], d["headline"]

    # E603/E604: attention time / scan time, by length; widths and backend
    r = {k: [round(b["flash_fb_ms"] / b[f"so{k}_fb_ms"], 2) for b in m1["benchmark"]] for k in (4, 8, 16)}
    assert [b["T"] for b in m1["benchmark"]] == [512, 1024, 2048, 4096, 8192, 16384]
    assert r[4] == [0.85, 0.47, 0.44, 0.67, 1.22, 2.36] and r[8] == [0.89, 0.27, 0.24, 0.37, 0.67, 1.28]
    assert r[16] == [0.54, 0.16, 0.14, 0.22, 0.39, 0.76]
    slow16 = max(b["so16_fb_ms"] / b["flash_fb_ms"] for b in m1["benchmark"])
    assert round(slow16, 2) == 6.93
    assert "randn(B_b, 8, T_len, 64" in src and "[(32, 4), (16, 8), (8, 16)]" in src
    assert "sdpa_kernel" not in src and "enable_flash_sdp" not in src
    fwd = src[src.index("def _sok_fwd_kernel"):src.index("def _sok_bwd_kernel")]
    assert "tl.store(SHIST_ptr" in fwd and "dtype=q.dtype)\n\n        _sok_fwd_kernel" in src
    print("[E603] attention/scan time at 16K: SO(4) 2.36, SO(8) 1.28, SO(16) 0.76; at short T the scans are slower (up to 6.9x)")
    print("[E604] 128 scan channels vs 512; SDPA backend not forced; state stored at every step in input precision")

    # E605: the kernel's forward and backward, written out in float64, match autograd; saved FP32 errors
    assert max(v["max_bwd_rel_err"] for v in m1["exactness"].values()) < 4.04e-7
    for K in (4, 8, 16):
        g_ = torch.Generator().manual_seed(K)
        q, k, v, g, u1, u2 = (torch.randn(9, K, dtype=torch.float64, generator=g_) for _ in range(6))
        k, u1, u2 = (x / x.norm(dim=-1, keepdim=True) for x in (k, u1, u2))
        g = torch.sigmoid(g + 1.5)
        leaves = [x.clone().requires_grad_(True) for x in (q, k, v, g, u1, u2)]
        def step(S, t, a):
            R = S * a[3][t]
            R1 = R - 2 * torch.outer(R @ a[4][t], a[4][t])
            return R, R1, R1 - 2 * torch.outer(R1 @ a[5][t], a[5][t]) + torch.outer(a[1][t], a[2][t])
        S, hist, ys = torch.zeros(K, K, dtype=torch.float64), [], []
        for t in range(9):
            hist.append(S.detach())
            S = step(S, t, leaves)[2]
            ys.append(leaves[0][t] @ S)
        dy = torch.randn(9, K, dtype=torch.float64, generator=g_)
        auto = torch.autograd.grad(torch.stack(ys), leaves, dy)
        a = [x.detach() for x in leaves]
        man = [torch.zeros_like(x) for x in a]
        dS = torch.zeros(K, K, dtype=torch.float64)
        for t in reversed(range(9)):
            P = hist[t]
            R, R1, S = step(P, t, a)
            au, aw = R @ a[4][t], R1 @ a[5][t]
            man[0][t] = S @ dy[t]
            dS = dS + torch.outer(a[0][t], dy[t])
            man[1][t], man[2][t] = dS @ a[2][t], a[1][t] @ dS
            bw = dS @ a[5][t]
            man[5][t] = -2 * (aw @ dS + bw @ R1)
            dR1 = dS - 2 * torch.outer(bw, a[5][t])
            bu = dR1 @ a[4][t]
            man[4][t] = -2 * (au @ dR1 + bu @ R)
            dR = dR1 - 2 * torch.outer(bu, a[4][t])
            man[3][t] = (dR * P).sum(0)
            dS = dR * a[3][t]
        assert max(float((x - y).abs().max()) for x, y in zip(man, auto)) < 1e-12
    print("[E605] kernel recurrence and hand backward match autograd in float64 for k = 4, 8, 16; saved FP32 errors <= 4.03e-7")

    # E606/E607: perplexities, equal parameters, unequal state, untuned baseline from another run
    a8, a16, h16 = (m2[n] for n in ("Pure Cartan-SO(8)-46M + Muon (0% KV)", "Pure Cartan-SO(16)-46M + Muon (0% KV)",
                                    "3:1 Cartan-SO(16)-47M + Muon (25% KV)"))
    d23 = json.loads((root / "research" / "triton_so4_scaleup_data.json").read_text())
    s4 = d23["module2_scaleup_50m"]["Pure Cartan-SO(4)-46M + Muon (0%)"]
    assert a8["params"] == a16["params"] == s4["params"] == 45926400
    assert (a8["state_slots_per_layer"], a16["state_slots_per_layer"]) == (1024, 2048)
    assert d["gpu"] == "NVIDIA A40" and d23["gpu"] == "NVIDIA L40"
    assert [s4["extrap_ppl"]["4096"], a8["extrap_ppl"]["4096"], a16["extrap_ppl"]["4096"]] == [116.44, 100.66, 95.15]
    for arm in (a8, a16, h16):
        assert arm["curve"][-2]["val_ppl"] - arm["curve"][-1]["val_ppl"] > 10  # still falling
        assert arm["extrap_ppl"]["512"] / arm["extrap_ppl"]["4096"] < 1.02
    assert "B_ev = max(2, 8192 // T_ev)" in src and "base = b * B_ev * T_ev" in src
    assert h["hyb_so16_vs_llama3_4k_ratio"] == 2.47 == round(231.78 / h16["extrap_ppl"]["4096"], 2)
    d26 = json.loads((root / "research" / "reviewer2_stress_data.json").read_text())
    tuned = d26["module1_llama3_fairness_sweep"]["arms"]
    t = tuned["Llama-3 Muon (0.01 / 1.5e-3)"]["extrap_ppl"]
    assert t["4096"] == 170.52 and round(t["4096"] / a16["extrap_ppl"]["4096"], 2) == 1.79
    print("[E606] 4K PPL 116.4 (#23, other GPU) / 100.7 / 95.2 at equal parameters, state 512/1024/2048, one seed, still falling")
    print("[E607] the 231.8 attention figure is one untuned setting; #26's 170.5 (fewer tokens) would make the ratio 1.79, not 2.44")

    # E608/E609: S4
    assert [m3[f"SO({k})"]["mean_t6"] for k in (4, 8, 16)] == [95.13, 97.5, 46.7]
    rr = json.loads((root / "errata" / "d25_s4_rerun.json").read_text())
    assert len(rr["runs"]) == 48 and rr["seeds"] == list(range(42, 50))
    t6 = {(b, k): [x["acc_by_pos"][5] for x in rr["runs"] if x["bos"] == b and x["k"] == k] for b in (True, False) for k in (4, 8, 16)}
    assert [round(float(np.mean(t6[True, k])), 1) for k in (4, 8, 16)] == [97.0, 51.5, 38.3]
    assert [sum(v >= 90 for v in t6[True, k]) for k in (4, 8, 16)] == [7, 4, 1]
    assert all(2.0 < v < 6.0 for k in (4, 8, 16) for v in t6[False, k])
    assert min(x["acc_by_pos"][1] for x in rr["runs"]) > 98
    print("[E608] with <BOS>, 8 seeds >= 90% at t = 6: SO(4) 7, SO(8) 4, SO(16) 1 (means 97.0, 51.5, 38.3); SO(8) is not the sweet spot")
    print("[E609] without <BOS> all 24 runs are at chance at t = 6 (positions 1-2 learned)")

    # E610: card numbers and provenance
    assert "cost" not in json.dumps(d) and "0.145" not in json.dumps(d)
    print("[E610] cloud cost and live verification are not in the saved data")


def d26_sweep_edge_eval_windows_passkey_metrics_and_seeds():
    """E611-E618: the tuned-baseline sweep, the 8K windows, and what the passkey figures are."""
    root = ROOT
    d = json.loads((root / "research" / "reviewer2_stress_data.json").read_text())
    src = (root / "research" / "reviewer2_stress_gpu.py").read_text()
    psrc = (root / "research" / "reviewer2_passkey_mps.py").read_text()
    arms = d["module1_llama3_fairness_sweep"]["arms"]
    m2 = d["module2_deep_33m_16x"]

    # E611: the sweep is real, short, and the SO(16) arms were not swept
    ppl512 = {k: v["extrap_ppl"]["512"] for k, v in arms.items()}
    assert min(ppl512, key=ppl512.get) == "Llama-3 Muon (0.01 / 1.5e-3)"
    assert round(ppl512["Llama-3 AdamW (1.5e-3)"] - ppl512["Llama-3 Muon (0.01 / 1.5e-3)"], 1) == 76.9
    assert all(a["tokens_m"] == 7.37 for a in arms.values()) and len(arms) == 4
    muon = sorted(a["opt_cfg"]["muon_lr"] for a in arms.values() if a["opt_cfg"]["kind"] == "muon")
    assert muon == [0.01, 0.04], "the best Muon setting is the smaller of only two tried"
    assert not any("SO(16)" in k or "Cartan" in k for k in arms), "no SO(16) arm was in the sweep"
    so = [v for k, v in m2.items() if "Cartan" in k]
    assert len(so) == 2 and all(v["opt_cfg"] == {"kind": "muon", "muon_lr": 0.02, "adam_lr": 0.0025, "wd": 0.05} for v in so)
    assert 'steps=450' in src and 'steps=2000' in src and "torch.manual_seed(42)" in src
    print("[E611] 4 Llama-3 recipes x 450 steps x 1 seed; Muon tried at 0.01 and 0.04 only (best at the lower one); SO(16) arms: one setting, never swept")

    # E612: the 8K figure is two windows, and the lengths score different text
    assert "n_b = 4 if T_ev <= 4096 else 2" in src and "B_ev = max(1, 8192 // T_ev)" in src
    scored = {}
    for T in (512, 1024, 2048, 4096, 8192):
        B_ev = max(1, 8192 // T)
        n_b = 4 if T <= 4096 else 2
        scored[T] = B_ev * n_b * T
    assert scored == {512: 32768, 1024: 32768, 2048: 32768, 4096: 32768, 8192: 16384}
    L, P, H = (m2[k]["extrap_ppl"] for k in m2)
    assert round(L["8192"] / P["8192"], 2) == 1.90 and round(L["8192"] / H["8192"], 2) == 1.84
    assert round(L["512"] / P["512"], 2) == 1.42 and round(L["4096"] / P["4096"], 2) == 1.65
    print("[E612] 8K is 2 sequences = the first 16,384 validation tokens (32,768 at the other lengths); in-distribution the ratio is 1.42, at 4K 1.65, at 8K 1.90")

    # E613: parameters and the saved facts the card quotes
    assert 50643968 - 45926400 == 4717568  # "4.71M" is 4.72M
    assert P["8192"] < P["4096"] < P["2048"] < P["1024"] and L["8192"] > L["4096"]
    assert abs(m2[[k for k in m2 if "Pure" in k][0]]["curve"][2]["val_ppl"] - 72.34) < 1e-9
    print("[E613] 4.72M fewer parameters (not 4.71M); the 72.34-at-19.7M-tokens point is in the saved curve")

    # E614: the passkey figures are per-token accuracies from one seed and a few hundred answers
    cur = d["module3_passkey_curriculum"]["models"]
    L3, P16, PC, H31 = (cur[k] for k in ("Llama-3 (RoPE+SwiGLU, 100% KV)", "Pure Cartan-SO(16) (0% KV)", "Pure Cartan-SO(16) Convex (0% KV)", "3:1 Cartan-SO(16) (25% KV)"))
    assert d["module3_passkey_curriculum"]["device"] == "mps"
    assert round(H31["tok_acc"]["4096"] / L3["tok_acc"]["4096"], 2) == 2.97
    assert L3["exact_acc"]["4096"] == H31["exact_acc"]["4096"] == 0.0
    assert round(L3["tok_acc"]["4096"] * 384 / 100) == 33 and round(H31["tok_acc"]["4096"] * 384 / 100) == 98  # 96 passkeys x 4 tokens
    assert round(L3["exact_acc"]["256"] * 192 / 100) == 188 and H31["exact_acc"]["256"] == 100.0  # 4 of 192
    assert "B_ev, n_batches = 2, 48  # 96 passkeys" in psrc and "torch.manual_seed(42)" in psrc
    for T in ("512", "1024"):
        assert L3["tok_acc"][T] > H31["tok_acc"][T] and L3["exact_acc"][T] > H31["exact_acc"][T]
    assert H31["tok_acc"]["2048"] > L3["tok_acc"]["2048"] and H31["tok_acc"]["4096"] > L3["tok_acc"]["4096"]
    assert psrc.count("rng.integers(64, 96") == 1  # keys are 32 symbols: chance per token is 1/32 = 3.1%
    assert P16["tok_acc"] == PC["tok_acc"] and all(v < 3.1 for v in P16["tok_acc"].values())
    print("[E614] 2.97x = 25.52/8.59 per-token accuracy (98/384 vs 33/384 tokens, 96 passkeys, one seed); exact recall at 4K is 0.0% for both; Llama-3 is ahead at 512 and 1K")
    print("[E615] 'Pure SO(16)' is at chance (1/32 = 3.1%) at every length including 256, the length it trained at; the Convex copy is identical: it did not train")

    # E616: the same task on the GPU at T_train = 512 is all at chance and was not reported
    g = d["module3_passkey_4k"]
    assert all(v == 0.0 for m in g.values() for v in m["exact_acc"].values())
    assert g["Llama-3 (RoPE+SwiGLU, 100% KV)"]["tok_acc"] == g["3:1 Cartan-SO(16) (25% KV)"]["tok_acc"]
    assert max(v for m in g.values() for v in m["tok_acc"].values()) < 4.0
    print("[E616] the A40 passkey run (train T = 512): exact 0.0% everywhere, 3:1 and Llama-3 give identical token accuracies (3.1-3.9%, chance)")

    # E617: other seeds, CPU
    rr = json.loads((root / "errata" / "d26_passkey_rerun.json").read_text())["runs"]
    by = {(r["seed"], r["arm"][:5]): r for r in rr}
    assert len(rr) == 4
    ratios = []
    for s in (1, 2):
        a, b = by[s, "Llama"], by[s, "3:1 C"]
        ratios.append(round(b["tok_acc"]["4096"] / a["tok_acc"]["4096"], 2))
        assert a["tok_acc"]["1024"] > b["tok_acc"]["1024"] and b["tok_acc"]["4096"] > a["tok_acc"]["4096"] > 10
        assert a["exact_acc"]["4096"] == 0.0 and 0 < b["exact_acc"]["4096"] < 5 and b["tok_acc"]["256"] == 100.0
    assert ratios == [1.64, 1.47]
    print(f"[E617] CPU seeds 1 and 2: 3:1 / Llama-3 token accuracy at 4K = {ratios} (Llama-3 13.0 and 13.8%, 3:1 21.4 and 20.3%); exact 4.2 and 1.0% against 0.0%; Llama-3 still ahead at 1K")

    # E618: card numbers that are not in the saved data
    txt = json.dumps(d)
    assert "0.368" not in txt and "MQAR" not in txt and "99.9" not in txt
    print("[E618] the $0.368 spend and 'Dense MQAR 99.9%' are not in the saved data")


def d27_baselines_sha_scope_timing_hours_and_projection():
    """E619-E626: cold vs primed baselines, what the SHA covers, the one-shot timing, the hours and the 181.7 MB."""
    import math
    root = ROOT
    d = json.loads((root / "research" / "hutter_prize_feasibility_data.json").read_text())
    src = (root / "research" / "hutter_prize_feasibility_discovery.py").read_text()
    a = json.loads((root / "errata" / "d27_audit_basics.json").read_text())
    m1 = d["module1_lossless_enwik8"]
    L3, S8, S16, LP = (m1[k] for k in m1)

    # E619: the classical numbers are cold starts; primed with the same 1.9 MB, lzma and bzip2 beat the net's 2.584
    assert d["corpus"]["train_bytes"] == 1900000 and d["corpus"]["test_bytes"] == 50000
    assert (d["corpus"]["classical_50k"]["bzip2_9"]["bpc"], d["corpus"]["classical_50k"]["lzma_9"]["bpc"]) == (2.9283, 3.0131)
    assert a["lzma9"]["cold_bpc"] == 3.0131 and a["bz2_9"]["cold_bpc"] == 2.9283  # rerun reproduces the cold figures
    assert a["lzma9"]["primed_bpc"] < a["bz2_9"]["primed_bpc"] < S16["bpc_online8_actual"] < S16["bpc_int8_actual"] + 0.0001
    assert S16["lzma_int8_kb"] + S16["online_stream_bytes_50k"] / 1024 > 50000 / 1024  # weights + stream: 742 KB for a 49 KB file
    assert round(1 - S16["lzma_int8_kb"] / L3["lzma_int8_kb"], 2) == 0.16
    print("[E619] cold bzip2/lzma 2.93/3.01; primed with the same 1.9 MB 2.51/2.36 < 2.584; weights (727 KB) are not in the 2.584")

    # E620: setup, comparison conditions
    assert 'raw[:1_900_000]' in src and 'raw[1_900_000:1_950_000]' in src and "torch.manual_seed(42)" in src
    assert 'steps=420' in src and 'd=128, n_layers=4' in src and "d=160, 4L" in src  # docstring says 160, run is 128
    assert "non-overlapping causal chunks" in src  # Llama-3 context resets every 128 tokens; SO carries state
    assert 2.7248 - 2.5971 > 0.12  # the offline gap is 0.128 bpc, one seed
    sd = json.loads((root / "errata" / "d27_seed_rerun_1.json").read_text())
    assert 0.10 < sd["llama3_fp32_bpc"] - sd["so16_fp32_bpc"] < 0.13 and sd["llama3_window256_stride128_bpc_approx"] > sd["llama3_fp32_bpc"]
    print("[E620] 420 steps, d=128, one seed; Llama-3 scored in 128-token chunks, SO arms with an unbounded state; test slice follows the training slice")

    # E621: online adaptation
    gains = {k: v["online_gain_bpc"] for k, v in m1.items()}
    assert gains["Llama-3 (RoPE+SwiGLU, 100% KV)"] < 0 < gains["Pure Cartan-SO(16) (0% KV)"] < 0.014
    assert 'lr=1.2e-3' in src and src.count("compute_online_adaptive_probs(qm8, te_toks, DEV") >= 1
    assert "m = copy.deepcopy(model).to(device).train()" in src  # runs on DEV (mps), in train mode, never decoded
    assert "blind_streaming_roundtrip_verify(qm8" in src and "blind_streaming_roundtrip_verify(" in src and src.count("blind_streaming_roundtrip_verify(") == 2
    print("[E621] online gain: Llama-3 -0.067, SO(16) +0.013, looped -0.005, one seed, one shared lr; the online stream is never decoded")

    # E622: the SHA check covers 500 tokens of the INT8 stream
    assert "verify_toks = te_toks[:500]" in src
    assert len({v["sha256_prefix"] for v in m1.values()}) == 1 and d["corpus"]["test_sha256"] != S16["sha256_prefix"]
    assert round(500 * d["corpus"]["bpe_bytes_per_tok"]) in range(1050, 1120)
    print("[E622] SHA e77dc6af6eb79923 is the hash of the first ~1.1 KB of the slice, the same for all four; the 50 KB slice hash is 03102d2c834c3bed")

    # E623: the timing
    bt = d["module2_single_core_cpu"]["by_T"]
    assert len({r["so16_ms"] for r in bt}) == 1 and len({r["so8_ms"] for r in bt}) == 1, "one SO timing copied to every T"
    assert "so16_ms = 1000.0 * (time.perf_counter() - t0) / n_steps" in src and src.count("n_steps = 250") == 1
    ms = {r["T"]: r["llama3_ms"] for r in bt}
    assert ms[512] > ms[1024] and ms[512] > ms[2048] and ms[4096] > ms[2048], "Llama-3 times are not monotone in T"
    assert (bt[0]["so16_vs_llama3_speedup"], bt[-1]["so16_vs_llama3_speedup"]) == (1.2, 3.63)
    assert 'm_s16 = HutterLM("so16",  vocab=1024, d=d, n_layers=L).cpu().eval()' in src and "train_hutter_model" not in src.split("def run_module2_single_core_cpu")[1].split("def main")[0]
    print("[E623] speed ratio 1.2x at T=128, 3.63x at 8K; the SO(16) time is one 250-step run; Llama-3 times not monotone; random weights")

    # E624: memory ratio is KV against state, weights left out
    assert d["module2_single_core_cpu"]["enwik9_projection"]["kv_mem_ratio_8k_so16"] == 4096.0
    assert a["params_d256_L6"]["so16"] > 4_000_000 and round(a["params_d256_L6"]["so16"] * 4 / 1e6) == 16
    assert a["params_d256_L6"]["llama3"] * 4 / 1e6 > 19
    print("[E624] 96 MB KV vs 24 KB state; the d=256 6-layer weights are 16.4 MB (SO(16)) and 19.9 MB (Llama-3) in FP32")

    # E625: hours
    p = d["module2_single_core_cpu"]["enwik9_projection"]
    assert p["enwik9_tokens_assumed"] == 220_000_000
    toks = 1e9 / d["corpus"]["bpe_bytes_per_tok"]
    assert round(toks / 1e6) == 458 and a["hours_at_that_token_count"] == {"so16": 106.6, "so8": 109.0, "llama3_8k": 386.6}
    assert round(220e6 * bt[-1]["so16_ms"] / 1000 / 3600, 1) == p["so16_hours_1core_fp32"] == 51.1
    print("[E625] 51.1 h assumes 220M tokens; at 2.1813 B/token enwik9 is 458M tokens: 106.6 h (SO(16)), 386.6 h (Llama-3 at 8K)")

    # E626: 181.7 MB
    q = d["d26_46m_projection"]
    assert q["pure_so16_46m_enwik9_est_mb"] == 181.7 and q["llama3_50m_enwik9_est_mb"] == 210.1
    assert round(q["llama3_50m_enwik9_est_mb"] - q["pure_so16_46m_enwik9_est_mb"], 1) == 28.4
    assert "ce_so16_8k / math.log(2.0)) / 4.40" in src and "+ 45.93 * 0.45" in src and 'RES / "reviewer2_stress_data.json"' in src
    assert q["pure_so16_46m_wt103_8k_bpc_est"] < 0.5 * S16["bpc_online8_actual"]
    assert S16["proj_enwik9_total_mb"] == 323.72 and L3["proj_enwik9_total_mb"] == 349.86
    print("[E626] 181.7 MB = WikiText-103 8K loss / ln2 / 4.40 B per token applied to enwik9 (bpc 1.29 vs 2.58 measured on enwik8); this run's own projection is 323.7 / 349.9 MB")


def d28_passkey_baseline_seeds_easy_task_and_enwik_windows():
    """E627-E634: sample counts, the NoPE baseline on more seeds, the task's vocabulary, the bpb arithmetic and per-length text."""
    import math
    root = ROOT
    d = json.loads((root / "research" / "nope_so16_passkey_data.json").read_text())
    src = (root / "research" / "nope_so16_passkey_discovery.py").read_text()
    m1, m2 = d["module1_passkey_16x_32x"], d["module2_enwik8_8x_ood"]
    NP, HY, RP = "Llama-3 (NoPE, 100% KV)", "3:1 SO(16) + NoPE (25% KV)", "Llama-3 (RoPE, 100% KV)"

    # E627: the headline is as saved, on 48 sequences at 8K (96 at 4K), one seed; a CPU seed 1 repeats it
    assert all(v == 100.0 for v in m1[HY]["exact_acc"].values()) and all(v == 100.0 for v in m1[HY]["tok_acc"].values())
    assert "B_ev, n_batches = 1, 48" in src and "B_ev, n_batches = 2, 48" in src and src.count("torch.manual_seed(42)") == 1  # 48 at 8K, 96 at 4K, seed 42
    h = json.loads((root / "errata" / "d28_passkey_rerun_hybrid_s1.json").read_text())["result"][HY]
    assert all(v == 100.0 for v in h["exact_acc"].values()) and all(v == 100.0 for v in h["needle_attn_mass_pct"].values())
    print("[E627] 100% exact at every length, 48 sequences at 8K, 96 at 4K, seed 42; CPU seed 1 repeats it (all lengths, needle mass 100%)")

    # E628: the Llama-3 NoPE baseline is one seed; two more seeds are far above 75%
    assert m1[NP]["exact_acc"]["8192"] == 75.0 and m1[NP]["needle_attn_mass_pct"]["4096"] == 48.56
    rs = [json.loads((root / "errata" / f"d28_passkey_rerun_nope_llama_s{k}.json").read_text())["result"][NP] for k in (1, 2)]
    assert [r["exact_acc"]["8192"] for r in rs] == [91.67, 89.58] and all(r["needle_attn_mass_pct"]["4096"] > 85 for r in rs)
    assert m1[RP]["exact_acc"]["8192"] == 0.0 and 100 - 91.67 < 10
    print("[E628] Llama-3 NoPE: 75.0% exact at 8K on seed 42, 91.7% and 89.6% on CPU seeds 1 and 2; needle mass 48.6% vs 86%")

    # E629: the task is easy: one unique marker, haystack tokens disjoint from keys; the mass metric is best-of-heads in one layer
    assert "rng.integers(0, 64, size=(B, T)" in src and "rng.integers(64, 96, size=key_len)" in src and "X[i, pos] = 96" in src and "X[i, q_pos] = 97" in src
    assert ".max()" in src and "p0 : p0 + 6" in src and "b_i < 16" in src and "probe_layer=1" in src
    assert m1["3:1 SO(16) + NoPE-SSMax (25% KV)"]["exact_acc"] == m1[HY]["exact_acc"]  # SSMax makes no measurable difference here
    print("[E629] haystack tokens 0-63, keys 64-95, one marker token 96; needle mass = best of 4 heads, 6 positions, layer 1, 16 batches; SSMax = NoPE")

    # E630: the bpb arithmetic
    s0 = m2["3:1 SO(16) + NoPE-SSMax (25% KV)"]["mean_extrap_bpb"]
    n0 = m2[NP.replace(", 100% KV", ", 100% KV")]["mean_extrap_bpb"]
    assert round(n0["128"] - s0["128"], 3) == 0.947 and s0["128"] == 2.1518 and s0["1024"] == 2.3632  # -0.947 is a T=128 gap; 2.152->2.363 is the model's own T=128->1024
    assert round(2 ** (n0["1024"] - m2["3:1 SO(16) + NoPE (25% KV)"]["mean_extrap_bpb"]["1024"]), 2) == 2.43
    assert m2["Pure Cartan-SO(16) (0% KV)"]["mean_extrap_bpb"]["1024"] < min(m2[k]["mean_extrap_bpb"]["1024"] for k in m2 if k.startswith("3:1"))
    assert m2["3:1 SO(16) + RoPE (25% KV)"]["mean_extrap_bpb"]["128"] < s0["128"] and abs(m2["Llama-3 (RoPE, 100% KV)"]["mean_extrap_bpb"]["128"] - s0["128"]) < m2["Llama-3 (RoPE, 100% KV)"]["std_128"]
    print("[E630] -0.947 = 3.0990 - 2.1518 at T=128; 2.152->2.363 is the SSMax model's own T=128->1024; 2.43x = 2^(3.6546-2.3709); pure SO(16) 2.3305 beats every hybrid")

    # E631: lengths are scored on different bytes; the same trained model differs by text alone
    assert "B_ev = max(4, 2048 // L)" in src and "n_b = 8" in src  # 16,384 bytes for L<=512, 32,768 for L=1024
    w = json.loads((root / "errata" / "d28_enwik_windows.json").read_text())
    assert w["Llama-3 (RoPE)"]["L128_first32768"] - w["Llama-3 (RoPE)"]["L128_first16384"] > 0.2  # same model, same length, longer slice of text
    assert w["Llama-3 (RoPE)"]["L1024_first32768"] - w["Llama-3 (RoPE)"]["L128_first32768"] > 1.2  # the Llama-3 length loss is real on equal text
    print("[E631] one trained Llama-3 scores 2.145 / 2.361 at T=128 on the first 16,384 / 32,768 bytes: the SO(16) arms' 0.2 bpb 'drift' is mostly text")

    # E632-E634: data and setup
    assert "enwik2m.bin" in src and "raw[:1_800_000]" in src and "raw[1_800_000:1_950_000]" in src and "seeds = [42, 7]" in src and "steps = 400" in src
    assert "mlr = 0.012" in src and "else 0.02" in src and "total_wall_s" in d
    print("[E632-E634] enwik8 = first 2 MB, validation bytes 1.80-1.95 M, 2 seeds, 400 steps, Muon 0.012 (Llama) / 0.02 (SO) unswept")


def d29_looped_grid_ratios_step_delta_and_eval_windows():
    """E635-E641: the ratios' composition, the D16 column, the step delta, the eval windows and the CPU depth rerun."""
    root = ROOT
    d = json.loads((root / "research" / "looped_30m_2d_data.json").read_text())
    src = (root / "research" / "looped_30m_2d_gpu.py").read_text()
    A = d["arms"]
    NV, GL, PU, HY = (A[k] for k in ("Looped Llama-3 (RoPE + Naive Depth)", "Looped Llama-3 (RoPE + Geodesic \u2299)",
                                     "Looped Pure SO(16) (0% KV + Geodesic \u2299)", "Looped 1:1 SO(16)+NoPE (50% + Geo \u2299)"))
    g = lambda a, T, D: a["grid_ppl"][str(T)][str(D)]

    # E635: 1.70x as saved; 1.30x of it is the gap at T=512; 1.45x against the geodesic arm; in-distribution losses differ
    assert round(g(NV, 4096, 8) / g(PU, 4096, 8), 2) == 1.70 and round(g(NV, 512, 8) / g(PU, 512, 8), 2) == 1.30
    assert round(g(GL, 4096, 8) / g(PU, 4096, 8), 2) == 1.45 and round(g(GL, 512, 8) / g(PU, 512, 8), 2) == 1.38
    assert "muon_lr=(0.01 if is_l3 else 0.02)" in src and "adam_lr=(1.5e-3 if is_l3 else 2.5e-3)" in src and '"swiglu"' in src and '"pure_odot"' in src
    print("[E635] 1.70x = 1.30x at 512 (509.05/392.19) x 1.31x from length; 1.45x vs geodesic Llama-3; Muon 0.01 vs 0.02, SwiGLU vs ⊙")

    # E636: the hybrid wins the D16 column only
    assert g(HY, 4096, 16) == 529.52 and round(g(NV, 4096, 16) / g(HY, 4096, 16), 2) == 1.47 and round(g(GL, 4096, 16) / g(HY, 4096, 16), 2) == 1.06
    assert g(HY, 4096, 4) == 470.69 and g(PU, 4096, 4) == 386.65 and g(PU, 512, 8) == 392.19 and g(PU, 512, 16) == 572.16
    print("[E636] 529.52 = 1.47x vs naive, 1.06x vs geodesic Llama-3; the hybrid's own D4 is 470.69, Pure SO(16) at D4 386.65")

    # E637: the step delta is a ratio of step sizes, measured on 4 sequences at T=512, and does not track quality
    dl = lambda a: a["step_deltas_d1_to_16"][-1]
    assert dl(NV) == 0.04553 and dl(GL) == 0.00229 and dl(PU) == 0.00285 and round(dl(NV) / dl(GL), 1) == 19.9 and round(dl(NV) / dl(PU)) == 16
    assert "for j in range(4)" in src and "n_loops=16, return_deltas=True" in src and "num / den" in src and "norm(dim=-1).mean()" in src
    assert g(PU, 4096, 16) / g(PU, 4096, 8) > 1.45 and dl(PU) < 0.003
    cpu = json.loads((root / "errata" / "d29_looped_cpu.json").read_text())
    for s in (1, 2):
        nv, ge = cpu[f"naive_s{s}"], cpu[f"geodesic_s{s}"]
        assert nv["delta1_16"][-1] / ge["delta1_16"][-1] > 50  # the cut reproduces on the CPU
        for r in (nv, ge):
            assert min(r["bpb"]["T128"], key=r["bpb"]["T128"].get) in ("D4",) and r["bpb"]["T128"]["D16"] > r["bpb"]["T128"]["D4"]
        assert ge["bpb"]["T128"]["D16"] / ge["bpb"]["T128"]["D4"] < 1.04 < 1.2 < nv["bpb"]["T128"]["D16"] / nv["bpb"]["T128"]["D4"]
    print("[E637] delta16 0.04553/0.00229 = 19.9x (pure 0.00285 = 16x) but Pure SO(16) +47% PPL from D8 to D16; CPU rerun: cut 60-100x, D4 still best")

    # E638: the best depth is the trained D=4 in every arm; D=1 is clipped at exp(20); length effects
    for a in (NV, GL, PU, HY):
        assert min(a["grid_ppl"]["512"][k] for k in ("2", "4", "8", "16")) == a["grid_ppl"]["512"]["4"]
    assert all(g(a, T, 1) == round(math.exp(20), 2) for a in (GL, PU, HY) for T in (512, 1024, 2048, 4096)) and "math.exp(min(ce, 20.0))" in src
    assert round(g(PU, 4096, 4) / g(PU, 512, 4), 3) < 1.0 and round(1 - g(PU, 4096, 4) / g(PU, 512, 4), 3) == 0.004
    assert round(g(GL, 4096, 4) / g(GL, 512, 4), 3) == 1.049 and round(g(NV, 4096, 4) / g(NV, 512, 4), 1) == 1.3
    print("[E638] D4 best at 512 in all four arms; D1 = exp(20) in 12 cells; Pure SO(16) -0.4% over 8x length, Llama-3 +4.9% (geodesic), +30% (naive)")

    # E639: one seed, the same 16,384 validation tokens at every length (4 sequences at 4K)
    assert src.count("torch.manual_seed(42)") == 1 and "B_ev = max(1, 4096 // T_ev)" in src and "n_b = 4" in src and "base = b * B_ev * T_ev" in src
    assert 4096 // 4096 * 4096 * 4 == 16384 and 4096 // 4096 == 1
    print("[E639] seed 42 only; every (T, D) cell scores tokens 0..16,384 of validation (32 windows at 512, 4 at 4096)")

    # E640: 900 steps / 14.75M tokens / A40, against the docstring's 1,000 steps / 16.38M / RTX 4090; curves still falling
    assert "steps=900" in src and "for 1,000 steps (16.38M tokens" in src and "RTX 4090 / A40" in src and d["gpu"] == "NVIDIA A40"
    assert all(a["tokens_m"] == 14.75 for a in (NV, GL, PU, HY))
    c = PU["curve"]
    assert [x["val_ppl"] for x in c] == [2775.6, 773.05, 471.12, 388.18] and c[-2]["val_ppl"] / c[-1]["val_ppl"] > 1.2
    print("[E640] 900 steps, 14.75M tokens, A40 (docstring: 1,000 / 16.38M / 4090); pure SO(16) curve 2776 -> 773 -> 471 -> 388, still falling")

    # E641: the geodesic gate costs in-distribution perplexity and adds parameters; the gate's depth loss is small
    assert g(GL, 512, 4) == 539.77 and g(NV, 512, 4) == 488.66 and GL["params"] - NV["params"] == 526848
    assert round(g(GL, 512, 16) / g(GL, 512, 4), 3) == 1.006 and round(g(NV, 512, 16) / g(NV, 512, 4), 2) == 1.21
    print("[E641] geodesic Llama-3 539.77 vs naive 488.66 at (512, D4), +0.53M parameters; D16 costs +0.6% vs +21%")


def d30_grand_unified_windows_passkey_model_and_neon_hours():
    """E642-E649: the per-length eval windows, the ratios, the passkey model and generator, the NEON models and hours."""
    root = ROOT
    d = json.loads((root / "research" / "tricennial_unified_50m_data.json").read_text())
    g_ = json.loads((root / "research" / "tricennial_unified_50m_gpu_data.json").read_text())
    n_ = json.loads((root / "research" / "tricennial_neon_int8_data.json").read_text())
    src = (root / "research" / "tricennial_unified_50m_gpu.py").read_text()
    F = d["module1_grand_unified_47m"]
    P = F["extrap_ppl"]
    ref = d["d26_reference_33m_a40"]

    # E642: the windows score different text at 8K and 32K; on the same first 32,768 tokens the curve is flat
    assert "B_ev = max(1, 8192 // T_ev)" in src and "n_b = 4 if T_ev <= 4096 else 2" in src and "base = b * B_ev * T_ev" in src
    scored = {T: max(1, 8192 // T) * T * (4 if T <= 4096 else 2) for T in (512, 1024, 2048, 4096, 8192, 16384, 32768)}
    assert [scored[T] for T in (512, 1024, 2048, 4096, 8192, 16384, 32768)] == [32768] * 4 + [16384, 32768, 65536]
    same = [P[k] for k in ("512", "1024", "2048", "4096", "16384")]
    assert max(same) / min(same) < 1.02 and P["16384"] / P["512"] > 0.99 and P["8192"] / P["512"] < 0.94
    vn = d["module1b_vanilla_nope_ablation"]["extrap_ppl"]
    assert vn["16384"] / vn["512"] < 1.0 and vn["8192"] / vn["512"] < 0.95 and vn["16384"] > vn["8192"]
    print("[E642] 512..4K and 16K score the first 32,768 tokens (56.81, 56.14, 55.95, 56.00, 56.32: flat); 8K scores 16,384 (52.92) and 32K 65,536 (53.38)")

    # E643: ratios and the unification
    L3, SO, HY = (ref[k]["extrap_ppl"] for k in ("tuned_llama3_50m", "pure_so16_46m", "hyb_3to1_rope_47m"))
    assert round(L3["8192"] / P["8192"], 2) == 1.82 and round(L3["512"] / P["512"], 2) == 1.40 and round(L3["4096"] / P["4096"], 2) == 1.61
    assert SO["512"] < P["512"] and SO["8192"] < P["8192"] and round(P["8192"] / SO["8192"], 3) == 1.041 and round(P["512"] / HY["512"], 3) == 0.996
    assert HY["8192"] < P["8192"]
    print("[E643] 1.82x at 8K = 1.40x at 512 = 1.61x at 4K; Pure SO(16) of #26 is better at 512 (56.07) and 8K (50.84); 3:1+RoPE is 52.44 at 8K")

    # E644: VRAM / prefill are the hidden-state forward only, batch 1
    assert "_ = m.forward_hidden(xv)" in src and "xv = va_toks[:L].unsqueeze(0)" in src and F["vram_profile"]["32768"]["peak_mb"] == 1389.4
    assert round(1389.4 / 1024, 2) == 1.36 and "def chunked_ce" in src
    print("[E644] 1,389.4 MiB = 1.36 GiB: weights + one 32K forward_hidden in bf16, no logits (scoring needs 4096-position logits chunks)")

    # E645: the passkey models are 0.76-0.78M parameters, trained 1,050 steps on T <= 256, seed 42, 192 sequences per length
    pk = g_["module2_passkey_64x_gpu"]
    A = pk["3:1 Cartan-SO(16) + NoPE (25% KV)"]; S = pk["3:1 Cartan-SO(16) + NoPE-SSMax (25%)"]; Ll = pk["Llama-3 (RoPE + SwiGLU, 100% KV)"]
    assert A["params"] == 756032 and Ll["params"] == 780416 and F["params"] == 47105808
    assert all(v == 100.0 for v in A["exact_acc"].values()) and S["exact_acc"]["16384"] == 97.92 and Ll["exact_acc"]["256"] == 99.48
    assert Ll["exact_acc"]["8192"] == 0.0 and Ll["exact_acc"]["16384"] == 0.0 and Ll["exact_acc"]["4096"] == 4.17
    assert "d=128, nh_attn=4" in src and "stages = [(32, 220), (64, 220), (128, 280), (256, 330)]" in src and src.count("torch.manual_seed(42)") == 2
    assert "n_b = 192 // B_ev" in src and round(0.9792 * 192) == 188 and round(0.9948 * 192) == 191
    print("[E645] the 100% is a 756K-parameter 4-layer d=128 model (one attention layer), 1,050 steps, seed 42, 192 sequences per length; SSMax arm 188/192")

    # E646: the generator is the easy unique-marker task
    assert "X = rng.integers(0, 64, size=(B, T)" in src and "key = rng.integers(64, 96, size=4)" in src and "X[i, pos] = 96" in src and "X[i, T - 5] = 97" in src
    cpu = root / "errata" / "d30_passkey_cpu_llama_nope_s1.json"
    r = json.loads(cpu.read_text())["result"]["Llama-3 NoPE"]
    assert r["exact_acc"]["16384"] == 73.96 and r["exact_acc"]["256"] == 71.88 and min(r["exact_acc"].values()) > 67 and max(r["exact_acc"].values()) < 78
    print("[E646] haystack 0-63, key 64-95, one marker 96, query 97; CPU rerun, Llama-3 with NoPE (seed 1): 16K exact", r["exact_acc"]["16384"])

    # E647: the NEON timing is a 4.10M-parameter random-weight model; the 60,263 is another (1.13M) trained model
    m256 = n_["models"]["Pure SO(16) (d=256, 6L, D#27 Benchmark)"]
    assert m256["params"] == 4101248 and m256["cpp_int8_tok_s"] == 21787.5 and round(m256["cpp_int8_tok_s"] / 329.4, 1) == 66.1
    assert n_["trained_enwik8_so16_parity"]["params"] == 1128608 and n_["trained_enwik8_so16_parity"]["cpp_int8_stream_tok_s"] == 60263.2
    bench = (root / "research" / "tricennial_neon_int8_bench.py").read_text()
    assert "model = HutterLM(kind, vocab=1024, d=d, n_layers=L).cpu().eval()" in bench and "torch.manual_seed(42)" in bench and "329.4" in bench
    t = json.loads((root / "errata" / "d30_neon_timing.json").read_text())["so16_d256_6L"]["int8"]
    assert 0.8 < min(t) / 21787.5 < 1.1 and max(t) / min(t) < 1.1
    print("[E647] 21,788 tok/s = untrained 4.10M model, one timing; rerun here (7 times) 19.4-19.7k; 66.1x is vs 329.4 tok/s of #27's PyTorch FP32 Llama-3")

    # E648: enwik9 hours with the measured 2.1813 bytes per token
    tp = n_["trained_enwik8_so16_parity"]
    bpt = tp["heldout_bytes"] / tp["heldout_tokens"]
    toks = 1e9 / bpt
    assert round(bpt, 4) == 2.1813 and round(toks / 1e6, 1) == 458.4 and n_["enwik9_bpe_tokens"] == 220000000
    assert round(toks / m256["cpp_int8_tok_s"] / 3600, 2) == 5.84 and round(toks / tp["cpp_int8_stream_tok_s"] / 3600, 2) == 2.11
    assert round(toks / 329.4 / 3600, 1) == 386.6
    print("[E648] 458.4M tokens: 5.84 h (not 2.80) at 21,788 tok/s, 2.11 h (not 1.01) at 60,263 tok/s, Llama-3 386.6 h")

    # E649: the bpc parity is one 50 KB slice, no decode/SHA in this discovery
    assert tp["heldout_bytes"] == 50000 and tp["cpp_int8_delta_bpc"] == 0.0062 and tp["pytorch_fp32_bpc"] == tp["cpp_fp32_bpc"] == 2.6654
    assert "sha256" not in bench.lower().replace("-", "") and "hashlib" not in bench and "steps=340" in bench
    print("[E649] delta 0.0062 bpc on 50,000 bytes (22,922 tokens), one model trained 340 steps; no round trip or SHA in #30")


def d31_fx_cmix_baselines_archive_sha_timing_and_shrink():
    """E650-E657: primed baselines, what the archive size leaves out, the SHA scope, the timing and the shrink."""
    root = ROOT
    d = json.loads((root / "research" / "fx_cmix_so16_data.json").read_text())
    r = json.loads((root / "errata" / "d31_rerun.json").read_text())
    src = (root / "research" / "fx_cmix_so16_discovery.py").read_text()
    cpp = (root / "research" / "fx_cmix_so16_codec.cpp").read_text()
    M1, M2, M3 = d["module1_50kb_cold"], d["module2_100kb_cold"], d["module3_100kb_warm"]

    # E650: the nets are trained on raw[:1.9M]; classical tools primed with that text are much closer
    assert "tr_raw = raw[:1_900_000]" in src and "te50_raw = raw[1_900_000:1_950_000]" in src and "train_fx_neural(\"so16\", tr_fx_np" in src
    c50, c100 = r["classical"]["50KB"], r["classical"]["100KB"]
    assert c50["cold"]["lzma"] == d["baselines_50kb"]["lzma9_bpc"] == 3.0131 and c50["cold"]["bzip2"] == 2.9283
    assert c50["primed_1900KB"]["lzma"] == 2.3578 and c50["primed_400KB"]["bzip2"] == 2.3699 and c50["primed_100KB"]["gzip(32K dict)"] == 3.0501
    assert round(1 - M1["fx_cmix_SO16_neon_int8"]["bpc"] / 2.3578, 3) == 0.06 and round(1 - M3["fx_cmix_SO16_neon_int8"]["bpc"] / c100["primed_1900KB"]["lzma"], 3) == 0.063
    assert M1["fx_cmix_0"]["bpc"] > c50["primed_400KB"]["bzip2"] and M3["fx_cmix_0"]["bpc"] > c100["primed_1900KB"]["lzma"]
    print("[E650] primed lzma 2.3578 (1.9 MB) / bzip2 2.3699 (400 KB) vs 2.2157: 6.0% apart; fx-cmix-0 loses to both")

    # E651: weights and dictionary are outside the .cso; the script's projection is 2.75x the record
    w_b = round(d["models_meta"]["so16_int8_lzma_kb"] * 1024)
    total = M1["fx_cmix_SO16_neon_int8"]["cso_bytes"] + w_b + d["fx_lite"]["dict_lzma_bytes"]
    assert w_b == 962458 and total == 977950 and round(8 * total / 50000, 1) == 156.5
    pj = d["enwik9_1gb_projection"]
    assert pj["fx_cmix_SO16_warm_online_mb"] == 278.0 and pj["fx_cmix_SO16_warm_neon_int8_mb"] == 276.1 and round(276.1 / pj["hutter_record_2026_mb"], 2) == 2.75
    assert "overhead_mb_so = round((w_so_kb * 1024 + dict_lzma_b + 60_000) / 1e6, 3)" in src
    print("[E651] weights 962,458 B + dict 1,644 B + 13,848 B = 977,950 B for 50 KB; projected 276-278 MB vs 100.42 MB record (2.75x)")

    # E652: the decoder regenerates n symbols, Python compares every raw byte; fx-lite expansion is Python
    assert "assert rec_raw == raw_blob and rec_sha == orig_sha" in src and "rec_raw = fx.decode(rec_fx)" in src
    assert "std::vector<uint8_t> out(n32);" in cpp
    ok = [v for k, v in M1.items() if isinstance(v, dict) and "sha256_match" in v]
    assert len(ok) == 3 and all(v["sha256_match"] for v in ok)
    n_neon = sum(1 for M in (M1, M2, M3) for k in M if k.startswith("fx_cmix_SO16_neon"))
    assert n_neon == 6 and r["seeds"]["42"]["neon_int8"]["sha_ok_all_50000_bytes"] and r["seeds"]["1"]["neon_int8"]["sha_ok_all_50000_bytes"]
    assert r["fxlite_python_decode"]["raw_kb_s"] > 30000 and "t0 = std::chrono::steady_clock::now();" in cpp
    print("[E652] 6 = FP32/INT8 x 3 slices of one model; all 50,000 bytes compared (rerun, two seeds); fx-lite expansion is Python (>30 MB/s)")

    # E653: hours scale one timing; the rerun reproduces it and a 1 MB stream is a little slower
    q = M2["fx_cmix_SO16_neon_int8"]
    assert M3["fx_cmix_SO16_neon_int8"]["enwik9_hrs_1core"] == 3.21 and round(M3["fx_cmix_SO16_neon_int8"]["dec_raw_bytes_per_sec"] / 1024, 1) == 84.4
    assert round(1e9 / q["dec_raw_bytes_per_sec"] / 3600, 2) == 3.17 == q["enwik9_hrs_1core"] and round(q["dec_raw_bytes_per_sec"] / 1024, 1) == 85.6 and round(50 / 3.17, 1) == 15.8
    for sd in ("42", "1"):
        kb = r["seeds"][sd]["neon_int8"]["raw_kb_s_median"]
        assert 83.0 < kb < 86.0 and max(r["seeds"][sd]["neon_int8"]["dec_sec"]) < 0.6
    big = r["seeds"]["42"]["neon_int8_1MB_fx_stream"]
    assert big["roundtrip_ok"] and 62.0 < big["fx_kb_s"] < 64.0 and big["fx_kb_s"] < M1["fx_cmix_SO16_neon_int8"]["dec_fx_bps"] / 1024
    print("[E653] 3.17 h = 1e9 / 87,650 B/s; rerun 84.0-84.6 KiB/s; 1 MB fx stream 63.3 fx-KiB/s (3% slower)")

    # E654-E655: the Llama-3 gap and the INT8 cost over two seeds and the saved run
    for sd in ("42", "1"):
        R = r["seeds"][sd]
        assert 0.025 < 1 - R["so16_static"]["bpc"] / R["llama3_static"]["bpc"] < 0.035
        assert 0.0030 < R["neon_int8"]["bpc"] - R["so16_static"]["bpc"] < 0.0040
    assert round(M1["fx_cmix_T_static"]["bpc"] - M1["fx_cmix_SO16_static"]["bpc"], 4) == 0.0601
    assert round(M3["fx_cmix_SO16_neon_int8"]["bpc"] - M3["fx_cmix_SO16_neon_fp32"]["bpc"], 4) == 0.0017
    assert round(M1["fx_cmix_SO16_neon_int8"]["bpc"] - M1["fx_cmix_SO16_neon_fp32"]["bpc"], 4) == 0.0024
    assert round(d["models_meta"]["llama3_int8_lzma_kb"] / d["models_meta"]["so16_int8_lzma_kb"], 2) == 1.26
    assert "s0 = max(0, pos - chunk // 2)" in src and "torch.manual_seed(42)" in src
    print("[E654-E655] SO(16) beats Llama-3 by 3% at seeds 42 and 1; INT8 costs +0.0017 (100 KB warm), +0.0024 (50 KB cold), +0.0035/+0.0038 (reruns)")

    # E656-E657: the shrink is 23.0%, the warm-up, the hard-coded 2.5838 and the 8 KB state
    assert d["fx_lite"]["ratio_50kb"] == 0.7703 and r["fxlite_python_decode"]["te50_fx_bytes"] == 38513 and round(1 - 38513 / 50000, 3) == 0.23
    assert "round(len(te50_fx) / len(te50_raw), 4)" in src and "tr_fx[-300_000:]" in src and '"cold50_d27_standalone_so16_bpc": 2.5838' in src
    assert round(1 - M3["fx_cmix_SO16_neon_int8"]["bpc"] / M2["fx_cmix_SO16_neon_int8"]["bpc"], 2) == 0.01 and round(1 - M3["fx_cmix_0"]["bpc"] / M2["fx_cmix_0"]["bpc"], 2) == 0.09
    assert "states.assign((size_t)L * nh * k * k, 0.0f)" in cpp and 4 * 2 * 16 * 16 * 4 == 8192
    print("[E656-E657] 77.0% is len(fx)/len(raw): a 23.0% shrink; warm = 300,000 fx bytes through PPM only; 2.5838 hard-coded; state 4*2*16*16 floats = 8 KB")


def d32_fx2_cmix_online_gain_baselines_archive_hours_and_shrink():
    """E658-E665: primed baselines, what the archive size leaves out, the net-alone vs coded gain, Llama-3 gap, hours, shrink."""
    root = ROOT
    d = json.loads((root / "research" / "fx2_cmix_so16_v2_data.json").read_text())
    r = json.loads((root / "errata" / "d32_rerun.json").read_text())
    r31 = json.loads((root / "errata" / "d31_rerun.json").read_text())
    src = (root / "research" / "fx2_cmix_so16_v2_discovery.py").read_text()
    M1, M2, M3 = d["module1_50kb_cold"], d["module2_100kb_cold"], d["module3_100kb_warm"]
    S = lambda M, k: M["fx2_cmix_SO16_" + k]

    # E658: primed lzma is 6.6% / 7.5% behind; v2 over v1 is small
    assert "tr_raw = raw[:1_900_000]" in src and "te50_raw = raw[1_900_000:1_950_000]" in src
    l50, l100 = r31["classical"]["50KB"]["primed_1900KB"]["lzma"], r31["classical"]["100KB"]["primed_1900KB"]["lzma"]
    assert (l50, l100) == (2.3578, 2.3494)
    assert round(1 - S(M1, "online_fw")["bpc"] / l50, 3) == 0.066 and round(1 - S(M3, "online_fw")["bpc"] / l100, 3) == 0.075
    assert M3["fx2_cmix_0"]["bpc"] > l100 and M1["fx2_cmix_0"]["bpc"] > r31["classical"]["50KB"]["primed_400KB"]["bzip2"]
    assert round(1 - S(M1, "online_fw")["bpc"] / 2.2157, 3) == 0.006 and round(1 - S(M3, "online_fw")["bpc"] / 2.2003, 3) == 0.013
    for sd in ("42", "1"):
        R = r["seeds"][sd]
        assert 2.19 < R["cold50"]["online_fw"]["bpc"] < 2.20 and 2.16 < R["warm100"]["online_fw"]["bpc"] < 2.17
    print("[E658] primed lzma 2.3578/2.3494 vs 2.2016/2.1721: 6.6%/7.5%; v2 over v1 0.6%/1.3%; reruns 2.1928/2.1939, 2.1689/2.1674")

    # E659: weights and dictionary are outside the .cso; projection is 2.72x the record
    w_b = round(d["models_meta"]["so16_int8_lzma_kb"] * 1024)
    total = S(M1, "online_fw")["cso_bytes"] + w_b + d["fx_v2"]["dict_lzma_bytes"]
    assert w_b == 1759027 and total == 1781035 and round(8 * total / 50000) == 285
    assert round(8 * (S(M3, "online_fw")["cso_bytes"] + w_b + 8248) / 100000, 1) == 143.6
    assert d["headline"]["warm_enwik9_proj_mb"] == 273.3 and round(273.3 / 100.42, 2) == 2.72
    assert "overhead_mb = round((w_so_kb * 1024 + dict_lzma_b + 65_000) / 1e6, 3)" in src
    print("[E659] 13,760 + 1,759,027 + 8,248 = 1,781,035 B for 50 KB (285 bpc); projected 273.3 MB vs 100.42 MB (2.72x)")

    # E660: -0.042/-0.061 is the net alone; the coded gain is 0.004-0.016 and the online arm is slower
    assert d["headline"]["online_fw_standalone_gain_50kb_bpc"] == 0.0421
    assert round(S(M2, "static")["standalone_nn_bpc"] - S(M2, "online_fw")["standalone_nn_bpc"], 4) == 0.0607
    g = [round(S(M, "static")["bpc"] - S(M, "online_fw")["bpc"], 4) for M in (M1, M2, M3)]
    assert g == [0.0038, 0.0094, 0.0164]
    assert 0.09 < g[0] / 0.0421 < 0.10 and 0.26 < g[2] / 0.0607 < 0.28
    assert "nn_only_bits += -e4[sym]" in (root / "research" / "fx2_cmix_so16_v2_codec.cpp").read_text()
    for sd in ("42", "1"):
        for sl in ("cold50", "cold100", "warm100"):
            q = r["seeds"][sd][sl]
            assert 0.004 < q["static"]["bpc"] - q["online_fw"]["bpc"] < 0.020 and q["static"]["standalone_bpc"] - q["online_fw"]["standalone_bpc"] > 0.042
        q = r["seeds"][sd]["cold50"]
        assert 1.15 < min(q["online_fw"]["dec_sec"]) / max(q["static"]["dec_sec"]) < 1.25
    assert 1.18 < S(M1, "online_fw")["dec_sec"] / S(M1, "static")["dec_sec"] < 1.20 and 1.29 < S(M3, "online_fw")["dec_sec"] / S(M3, "static")["dec_sec"] < 1.31
    print("[E660] net-alone gain 0.0421/0.0607; coded gain 0.0038/0.0094/0.0164 (9-27%); online decodes 19-30% longer")

    # E661: SO(16) beats Llama-3 on every slice at two reruns; the static warm gap is small
    for M in (M1, M2, M3):
        assert S(M, "online_fw")["bpc"] < M["fx2_cmix_T"]["bpc"] and S(M, "static")["bpc"] < M["fx2_cmix_T"]["bpc"]
    for sd in ("42", "1"):
        for sl in ("cold50", "cold100", "warm100"):
            assert r["seeds"][sd][sl]["online_fw"]["bpc"] < r["seeds"][sd][sl]["llama3_mixed_bpc"]
    assert round(1 - S(M3, "static")["bpc"] / M3["fx2_cmix_T"]["bpc"], 3) == 0.006
    assert abs(r["seeds"]["42"]["cold50"]["llama3_mixed_bpc"] / r["seeds"]["1"]["cold50"]["llama3_mixed_bpc"] - 1) > 0.017
    mm = d["models_meta"]
    assert round(1 - mm["so16_params"] / mm["llama3_params"], 3) == 0.183 and round(mm["llama3_int8_lzma_kb"] - mm["so16_int8_lzma_kb"], 1) == 378.3
    assert M2["fx2_cmix_SO16_online_fw"]["sha256"] == M3["fx2_cmix_SO16_online_fw"]["sha256"] and M1["fx2_cmix_SO16_online_fw"]["sha256"] != M2["fx2_cmix_SO16_online_fw"]["sha256"]
    print("[E661] 3/3 holds at 2 seeds; static warm gap 0.6%; Llama-3 seed spread 1.8%; cold and warm 100 KB are the same bytes")

    # E662: 5.92 h is the 100 KB cold timing; warm is 6.67 h; the rerun and a 1 MB stream
    assert d["headline"]["online_fw_enwik9_hrs"] == 5.92 == S(M2, "online_fw")["enwik9_hrs_1core"] and S(M3, "online_fw")["enwik9_hrs_1core"] == 6.67
    assert round(1e9 / S(M2, "online_fw")["dec_raw_bps"] / 3600, 2) == 5.92 and round(50 / 5.92, 1) == 8.4 and round(50 / 6.67, 1) == 7.5
    for sd in ("42", "1"):
        assert 46.0 < r["seeds"][sd]["cold100"]["online_fw"]["raw_kib_s_median"] < 47.0 and 48.0 < r["seeds"][sd]["cold50"]["online_fw"]["raw_kib_s_median"] < 49.0
    big = r["seeds"]["42"]
    assert big["big_online_fw"]["roundtrip_ok"] and big["big_static"]["roundtrip_ok"] and 30.0 < big["big_online_fw"]["fx_kib_s"] < 31.5
    assert "t0 = std::chrono::steady_clock::now();" in (root / "research" / "fx2_cmix_so16_v2_codec.cpp").read_text()
    print("[E662] 5.92 h = 100 KB cold online (warm 6.67 h); rerun 46-49 KiB/s; 1 MB stream 30.7 fx-KiB/s")

    # E663-E665: shrink, SHA scope, warm, hard-coded
    assert d["fx_v2"]["ratio_50kb"] == 0.6338 and round(1 - 0.6338, 3) == 0.366 and r["fx_ratio_50"] == 0.6338 and r["fx_ratio_train"] == 0.5985
    assert "r50_fx = round(len(te50_fx) / len(te50_raw), 4)" in src and d["fx_v2"]["total_codes"] == 2166
    assert all(v["sha256_match"] for M in (M1, M2, M3) for k, v in M.items() if k.startswith("fx2_cmix_SO16") or k == "fx2_cmix_0")
    assert "assert rec_raw == raw_blob and rec_sha == orig_sha" in src and r["warm_raw_bytes_approx"] == 734292
    for sd in ("42", "1"):
        assert all(r["seeds"][sd][sl][m]["sha_ok_all_bytes"] for sl in ("cold50", "cold100", "warm100") for m in ("static", "online_fw"))
    assert "tr_fx[-450_000:]" in src and '"gzip9_bpc": 3.2234, "lzma9_bpc": 3.0131' in src and d["headline"]["warm100_v2_so16_online_fw_bpc"] > 2.0
    print("[E663-E665] 63.4% = len(fx)/len(raw): 36.6% shrink; every decoded byte compared; warm = 450,000 fx bytes (734,292 raw) via PPM only; best 2.1721, not <2.0")


def d33_enwik8_100mb_baselines_training_text_archive_hours_and_shrink():
    """E666-E673: primed baselines, 30 of 90 MB, slice difficulty, weights outside the sizes, net-alone vs coded gain, hours, SHA, shrink."""
    root = ROOT
    d = json.loads((root / "research" / "enwik8_100mb_so16_data.json").read_text())
    r = json.loads((root / "errata" / "d33_rerun.json").read_text())
    src = (root / "research" / "enwik8_100mb_so16_discovery.py").read_text()
    cpp = (root / "research" / "fx2_cmix_so16_v3_enwik8_codec.cpp").read_text()
    C, W, H = d["module1_200kb_cold"], d["module2_200kb_warm10m"], d["headline"]
    S = lambda M, k: M["fx2_cmix_SO16_" + k]
    pr = r["classical"]

    # E666: primed lzma 2.0194 vs 1.8215 is 9.8%; the 13-model engine alone loses to it; cold columns as saved
    assert r["enwik8_sha256"].startswith(d["enwik8_100mb_sha256"]) and r["enwik8_sha1"] == "57b8363b814821dc9d47aa4d41f58733519076b2"
    assert pr["cold"] == {"gzip": 2.8488, "bzip2": 2.4578, "lzma": 2.5317} and pr["primed_10000KB"]["lzma"] == 2.0194
    assert round(1 - S(W, "online_fw")["bpc"] / 2.0194, 3) == 0.098 and round(2.0194 - 1.8215, 3) == 0.198
    assert W["fx2_cmix_0"]["bpc"] == 2.1033 > 2.0194 and round(S(W, "online_fw")["bpc"] - 1.8728, 4) == -0.0513
    q = r["seeds"]["1"]["warm10m"]
    assert 1.80 < q["online_fw"]["bpc"] < 1.83 and q["online_fw"]["bpc"] < q["llama3_mixed_bpc"] and q["static"]["bpc"] < q["llama3_mixed_bpc"]
    print("[E666] primed lzma 2.0194 vs 1.8215: 9.8% (cold -0.710); cmix-0 2.1033 loses to it; seed 1 warm 1.8149 vs Llama-3 1.8783")

    # E667: 30 MB of 90 MB, ~9% sampled, 200 KB slice
    assert "tr_chunks = [raw[s : s + 5_000_000] for s in (0, 15_000_000, 30_000_000, 45_000_000, 60_000_000, 75_000_000)]" in src
    assert "fit_sample = raw[0:4_000_000] + raw[30_000_000:34_000_000] + raw[60_000_000:64_000_000]" in src
    assert r["train_fx_bytes"] == 18926189 and r["train_tokens_sampled_1200x32x128"] == 4915200 and r["fraction_of_subset_sampled"] == 0.26
    assert round(4915200 / (3 * 18926189), 2) == 0.09 and d["baselines_200kb"]["raw_bytes"] == 200000
    print("[E667] 6 x 5 MB chunks = 30 MB (18.9M fx bytes); 4.9M tokens sampled = 26% of them, ~9% of 90 MB; slice 200 KB")

    # E668: other text is easier: lzma cold 2.7139 vs 2.5317
    assert r["classical_slice_1.9M_200KB_cold"]["lzma"] == 2.7139 and round(1 - 2.5317 / 2.7139, 3) == 0.067
    assert round(2.1721 - 1.8215, 3) == 0.351 and round(2.1721 * 2.5317 / 2.7139, 3) == 2.026 and round(2.1721 - 2.026, 2) == 0.15
    print("[E668] -0.351 = 2.1721 - 1.8215 on other text (lzma 2.7139 vs 2.5317: ~0.15 of it) and a 2x net")

    # E669: weights and dictionary outside the sizes; projection 2.30x
    w_b = round(d["models_meta"]["so16_int8_lzma_kb"] * 1024)
    total = S(W, "online_fw")["cso_bytes"] + w_b + d["fx_v2"]["dict_lzma_bytes"]
    assert w_b == 3679539 and total == 3733384 and round(8 * total / 200000) == 149 and round(S(W, "online_fw")["cso_bytes"] / 200000, 3) == 0.228
    assert "(w_so_kb * 1024 + dict_lzma_b + 70_000) / 1e6" in src and H["enwik9_proj_mb"] == 231.4 and round(231.4 / 100.42, 2) == 2.30
    assert r["warm_fx_bytes"] == 6320511
    print("[E669] 45,537 + 3,679,539 + 8,308 = 3,733,384 B (149 bpc) for 200 KB; projection 231.4 MB = 2.30x the record")

    # E670: net-alone gain vs coded gain; Llama-3 lead
    assert round(S(W, "static")["standalone_nn_bpc"] - S(W, "online_fw")["standalone_nn_bpc"], 4) == 0.0434 and S(W, "online_fw")["standalone_nn_bpc"] == 1.8954
    g = [round(S(M, "static")["bpc"] - S(M, "online_fw")["bpc"], 4) for M in (C, W)]
    assert g == [0.0144, 0.0234] and round(2.0330 - 1.9388, 4) == 0.0942
    assert round(1 - S(W, "static")["bpc"] / W["fx2_cmix_T"]["bpc"], 3) == 0.015 and round(1 - S(W, "online_fw")["bpc"] / W["fx2_cmix_T"]["bpc"], 3) == 0.027
    for sl in ("cold", "warm10m"):
        g1 = r["seeds"]["1"][sl]["static"]["bpc"] - r["seeds"]["1"][sl]["online_fw"]["bpc"]
        assert 0.010 < g1 < 0.025
    assert "nn_bits += -e4[sym] / log(2.0)" in cpp and 1.14 < S(W, "online_fw")["dec_sec"] / S(W, "static")["dec_sec"] < 1.16
    mm = d["models_meta"]
    assert round(1 - mm["so16_params"] / mm["llama3_params"], 3) == 0.185 and round(mm["llama3_int8_lzma_kb"] - mm["so16_int8_lzma_kb"], 1) == 790.7
    print("[E670] net-alone gain 0.0434, coded 0.0144/0.0234 (seed 1 0.012/0.020); Llama-3 lead 1.5% static / 2.7% online; online +15% time")

    # E671: hours
    assert H["warm10m_enwik9_hrs"] == 10.0 == S(W, "online_fw")["enwik9_hrs_1core"] and S(W, "static")["enwik9_hrs_1core"] == 8.71
    assert round(1e9 / (200000 / S(W, "online_fw")["dec_sec"]) / 3600, 2) == 10.0 and round(50 / 10.0, 1) == 5.0
    blk = cpp[cpp.index('cmd == "encode_neon"'):]
    assert blk.index("warm_cmix(cmix, warm_p, &eng, e4);") < blk.index("auto t0 = std::chrono::steady_clock::now();")
    assert 26.5 < q["online_fw"]["raw_kib_s_median"] < 28.0 and 30.5 < q["static"]["raw_kib_s_median"] < 32.0
    print("[E671] 10.00 h = 200 KB decode 7.2 s scaled 5,000x; rerun 27.3 KiB/s; timer starts after the warm replay")

    # E672-E673: SHA scope, shrink
    assert "assert rec_raw == te200_raw and rec_sha == te200_sha" in src and "fx_ratio = round(len(te200_fx) / len(te200_raw), 4)" in src
    assert all(v["sha256_match"] for M in (C, W) for k, v in M.items() if k != "fx2_cmix_T")
    assert "sha256_match" not in C["fx2_cmix_T"] and S(C, "online_fw")["sha256"] == S(W, "static")["sha256"]
    assert all(r["seeds"]["1"][sl][m]["sha_ok_all_bytes"] for sl in ("cold", "warm10m") for m in ("static", "online_fw"))
    assert d["fx_v2"]["test_ratio"] == 0.6181 and r["te_fx_bytes"] == 123623 and round(1 - 123623 / 200000, 3) == 0.382
    assert d["fx_v2"]["total_codes"] == 2166 and '"total_codes": 2166' in src
    print("[E672-E673] SHA compares all 200,000 bytes of one byte set (Llama-3 arm never decoded); 61.8% = len(fx)/len(raw): 38.2% shrink")


def d34_bitnet_odot_vs_llama3_bytes_zeros_multiplies_s4_chance_and_engine():
    """E674-E682: crossover with the FP32 Llama-3, 22.4x vs ternary bytes, a 0.4% drift, zeros, multiplies in the engine, S4 at chance, untrained engine."""
    root = ROOT
    d = json.loads((root / "research" / "bitnet_odot_data.json").read_text())
    r = json.loads((root / "errata" / "d34_rerun.json").read_text())
    r2 = json.loads((root / "errata" / "d34_rerun_s4_neon.json").read_text())
    src = (root / "research" / "bitnet_odot_discovery.py").read_text()
    cpp = (root / "research" / "bitnet_odot_cpu.cpp").read_text()
    M = d["module1_enwik8_8x"]
    fl3, bl3, fso, bso, hyb = (M[k] for k in ("FP32 Llama-3 (100% KV)", "BitNet b1.58 Llama-3 (100% KV)", "FP32 Pure SO(16) (0% KV)", "BitNet-\u2299 Pure SO(16) (5 Zeros!)", "BitNet-\u2299 3:1 SO(16)+NoPE (25% KV)"))

    # E674: FP32 Llama-3 is ahead at the trained length and crosses between 256 and 512 at every seed; FP32 SO(16) beats ternary everywhere
    assert fl3["extrap_bpc"]["128"] < bso["extrap_bpc"]["128"] and fl3["extrap_bpc"]["256"] < bso["extrap_bpc"]["256"] and fl3["extrap_bpc"]["512"] > bso["extrap_bpc"]["512"]
    assert round(bso["extrap_bpc"]["128"] - fl3["extrap_bpc"]["128"], 3) == 0.162 and round(fl3["extrap_bpc"]["1024"] - bso["extrap_bpc"]["1024"], 4) == 0.2575
    for sd in ("1", "2"):
        a = r["m1"][sd]
        L3, TS, FS = a["FP32 Llama-3"]["script_eval"], a["BitNet-odot SO16"]["script_eval"], a["FP32 SO16"]["script_eval"]
        assert L3["128"] < TS["128"] and L3["256"] < TS["256"] and L3["512"] > TS["512"] and L3["1024"] > TS["1024"]
        assert all(FS[k] < TS[k] - 0.18 for k in FS)
    assert all(fso["extrap_bpc"][k] < bso["extrap_bpc"][k] - 0.18 for k in fso["extrap_bpc"]) and fl3["params"] == 1967808 and bso["params"] == 1636224
    print("[E674] FP32 Llama-3 ahead at T=128, 256 (2.3569 vs 2.5187), crosses before 512 at 3 seeds; FP32 SO(16) 0.19-0.20 better than ternary at every length")

    # E675: 22.4x = FP32 blocks vs ternary blocks; the ternary Llama-3 is 348.4 KB; blocks only
    assert round(fl3["weights"]["lzma_block_kb"] / bso["weights"]["lzma_block_kb"], 1) == 22.4 and bl3["weights"]["lzma_block_kb"] == 348.4
    assert round(bl3["weights"]["lzma_block_kb"] / bso["weights"]["lzma_block_kb"], 2) == 1.22 and round(fl3["weights"]["lzma_block_kb"] / bl3["weights"]["lzma_block_kb"], 1) == 18.3
    assert round(fl3["weights"]["lzma_total_kb"] / bso["weights"]["lzma_total_kb"], 1) == 13.9 and r["m1"]["1"]["FP32 Llama-3"]["int8_linear_kb"] == 1728.0
    assert "emb = model.tok.weight" in src and "lzma_block_kb" in src
    print("[E675] 6374.6 / 284.6 = 22.4x is FP32 vs ternary bytes: 1.22x vs the ternary Llama-3 (348.4 KB), 13.9x with the embedding, INT8 L3 matrices 1,728 KB")

    # E676: the drift is 0.2-0.4%, repeats in sign, FP32 SO(16) shows it too, hybrid is not monotone, same 8,192 tokens at every length
    e = bso["extrap_bpc"]
    assert e["128"] > e["256"] > e["512"] > e["1024"] and bso["drift_8x"] == -0.0093 and hyb["drift_8x"] == 0.0024 and fso["drift_8x"] < 0
    for sd in ("1", "2"):
        t, f = r["m1"][sd]["BitNet-odot SO16"], r["m1"][sd]["FP32 SO16"]
        assert -0.012 < t["delta_script"] < 0 and -0.012 < t["delta_big"] < 0 and f["delta_script"] < 0 and f["delta_big"] < t["delta_big"]
        assert r["m1"][sd]["BitNet-odot 3:1 hybrid"]["delta_script"] > 0
    lv = [e["128"]] + [r["m1"][sd]["BitNet-odot SO16"]["script_eval"]["128"] for sd in ("1", "2")]
    assert round((max(lv) - min(lv)) / min(lv), 3) == 0.017 and round(0.0093 / 2.5187, 4) == 0.0037
    assert "B_ev = max(2, 2048 // L_ev)" in src and "for bi in range(4)" in src and "tr_raw = raw[:3_500_000]" in src and "va_raw = raw[95_000_000:95_120_000]" in src
    assert r["va_tokens"] == 52407 and r["train_tokens"] == 1537336 and 460 * 32 * 128 == 1884160
    print("[E676] -0.0093 = 0.4% (seed spread of the level 1.7%), same sign at seeds 1, 2 and on a 222K-token slice, FP32 SO(16) as large, hybrid +0.0024; 8,192 tokens at every length")

    # E677: zeros are the quantiser's rate
    assert bso["weights"]["pct_zero"] == 33.28 and bl3["weights"]["pct_zero"] == 33.98 and hyb["weights"]["pct_zero"] == 33.25 and r2["zero_pct_gaussian_init"] == 30.87
    assert "torch.round(self.weight / gamma)" in src and "ps[ps > 0]" in src
    print("[E677] 33.3% zeros: 30.9% on Gaussian weights, 34.0% on the ternary Llama-3 (quantiser rate, not learned sparsity)")

    # E678: the engine multiplies
    assert "vdotq_s32" in cpp and "vmulq_f32" in cpp and "expf(-g_buf[i])" in cpp and "vmulq_f32(vld1q_f32(u_buf.data() + i), vld1q_f32(v_buf.data() + i))" in cpp
    assert "x_scale = x.detach().abs().amax" in src and "torch.sigmoid(self.g_p(x)" in src and "F.normalize(self.u1_p(x)" in src
    print("[E678] engine: vdotq_s32 multiply-accumulate, float vmulq in norms/gates/u*v, expf sigmoid gate, INT8 activation quantiser")

    # E679/E680: S4 at chance on reruns; saved Llama-3 at chance; seed 42 not reproduced; reflection vectors continuous
    assert r2["chance_pct"] == 4.17 and round(100 / 24, 2) == 4.17
    allv = [a for v in r2["s4"].values() for sd in v.values() for a in sd.values()]
    assert len(allv) == 72 and min(allv) == 3.37 and max(allv) == 4.79
    assert {len(v) for v in r2["s4"].values()} == {6}
    S = d["module2_s4_group_8x"]
    assert S["BitNet b1.58 Llama-3 (RoPE)"]["accs"]["256"] == 3.82 and S["BitNet-\u2299 Exact Iso Cartan-SO(8)"]["accs"]["32"] == 24.02
    assert r2["s4"]["BitNet-odot SO(8)"]["42"]["32"] < 5 and round(24.02 / 9.36, 2) == 2.57
    print("[E679] S4 at chance (4.17%): 72 rerun accuracies 3.37-4.79%, none near the saved 24.02 / 13.62; saved Llama-3 3.82% is chance")

    # E681: engine: speed/parity hold, untrained, by construction, 938 KB packed only, hours
    n = r2["neon"]["d256L6"]; n4 = r2["neon"]["d160L4"]
    assert 9900 < min(n["timings_tok_s"]) and max(n["timings_tok_s"]) < 10100 and 36700 < min(n4["timings_tok_s"]) and max(n4["timings_tok_s"]) < 37000
    assert min(n["cos"]) > 0.9996 and all(x > 0.99999 for x in (r["m1"]["1"]["BitNet-odot SO16"]["engine_trained"]["cos"], r["m1"]["2"]["BitNet-odot SO16"]["engine_trained"]["cos"]))
    assert "tok_s / 329.4" in src and "220_000_000.0 / tok_s" in src and "round(fp32_blk_kb / packed_kb, 1)" in src and "fp32_blk_kb = round(wstats[\"ternary_weights\"] * 4 / 1024.0, 1)" in src
    assert "torch.manual_seed(42)" in src and ".cpu().eval()" in src and "torch.manual_seed(42)\n        m = BitLM([\"so16\"]*L" in src
    res = n["packed_kb"] + n["fp32_emb_kb"] + n["int8_head_kb"] + 24 + 13
    assert round(res) == 2253 and round(n["params"] * 4 / 1024 / res) == 7
    bpt = r["bytes_per_tok"][0]
    assert round(1e9 / bpt / d["module3_neon_2bit_cpu"]["models"]["BitNet-\u2299 Pure SO(16) (d=256, 6L, 4.10M)"]["tok_per_sec"] / 3600, 1) == 12.1 and round(1e9 / bpt / 36715.6 / 3600, 1) == 3.3
    print("[E681] engine untrained: 10.0k / 36.8k tok/s repeat, cos 0.9997+ random / 0.999997 trained; 16.0x by construction; ~2.25 MB resident; hours 12.1 h / 3.3 h at 437M tokens")


def d35_bitnet_tl1_online_gain_projection_archive_and_llama3_margin():
    """E683-E692: multiplies left in the TL1 engine, speed vs #30, net-alone vs coded gain, projection tie, archive bytes, 1.85M vs Llama-3, scaled hours."""
    root = ROOT
    d = json.loads((root / "research" / "fx2_cmix_bitnet_odot_data.json").read_text())
    r = json.loads((root / "errata" / "d35_rerun.json").read_text())
    t = json.loads((root / "errata" / "d35_timing.json").read_text())
    d33 = json.loads((root / "research" / "enwik8_100mb_so16_data.json").read_text())
    r33all = json.loads((root / "errata" / "d33_rerun.json").read_text())
    r33 = r33all["seeds"]["1"]
    cpp = (root / "research" / "fx2_cmix_bitnet_odot_codec.cpp").read_text()
    src = (root / "research" / "fx2_cmix_bitnet_odot_discovery.py").read_text()
    W, C = d["module3_warm10m"], d["module3_cold"]
    b39, b18, bl3 = W["bitnet_390m_online_fw"], W["bitnet_185m_online_fw"], W["fx2_cmix_BitNet_Llama3"]
    s39, s18 = W["bitnet_390m_static"], W["bitnet_185m_static"]
    d33w = d33["module2_200kb_warm10m"]
    x = r["b39"]["coded"]["warm10m"]

    # E683: the block products are LUT adds (98% of the MACs) but the head is INT8 vdot and the rest is float multiplies
    tl1 = cpp[cpp.index("static inline void gemv_tl1_neon"):cpp.index("static inline void gemv_sdot2b_neon")] if "static inline void gemv_tl1_neon" in cpp else cpp[cpp.index("gemv_tl1_neon("):cpp.index("gemv_sdot2b_neon(")]
    assert "vqtbl1q_s8" in tl1 and "vaddw_s8" in tl1 and "vdotq_s32" not in tl1 and "vmulq_f32(vcvtq_f32_s32" in tl1
    head = cpp[cpp.index("gemv_head_int8(const HeadINT8"):cpp.index("rmsnorm_neon(const float")]
    assert "vdotq_s32" in head and "expf(-g_buf[i])" in cpp and "quantize_act_neon(xn.data(), d, pad4(d), xq_d.data(), 63.0f)" in cpp
    assert "gemv_head_int8(head, xq_d.data(), xsc, logits.data())" in cpp
    assert t["macs_3.90M"]["ternary_block_macs_actual"] == 3835392 and t["macs_3.90M"]["int8_head_vdot_macs"] == 65536 and t["macs_3.90M"]["head_share_of_macs_pct"] == 1.68
    assert t["macs_1.85M"]["head_share_of_macs_pct"] == 2.66
    k = d["module2_neon_kernels"]
    assert k["b39_tl1"]["parity_cos"] == 0.99993 and k["b39_sdot2b"]["parity_cos"] == 0.999997 and k["b39_tl1"]["parity_max_err"] == 0.1324
    print("[E683] TL1 block products are vqtbl1q+vaddw (98.3% / 97.3% of the MACs); head is INT8 vdot (1.7% / 2.7%), floats elsewhere; 6-bit activations, cos 0.99993 vs 0.999997")

    # E684: speed repeats, 1.36x the SDOT2B arm, 21,787.5 is typed in and #30's model
    assert "21787.5" in src and "10001.9" in src and k["b39_tl1"]["tok_s"] == 22458.3 and k["d30_int8_sdot_410m_tok_s"] == 21787.5
    assert all(22000 < v < 24000 for v in r["b39"]["bench_tok_s"]["tl1"]) and all(45000 < v < 47000 for v in r["b18"]["bench_tok_s"]["tl1"])
    assert 1.35 < k["b39_tl1"]["tok_s"] / k["b39_sdot2b"]["tok_s"] < 1.38
    tl = t["timing_3.90M"]
    med = lambda v: sorted(v)[len(v) // 2]
    assert 25000 < med(tl["tl1"]) < 26000 and 21500 < med(tl["d30_int8_sdot"]) < 22000 and 17900 < med(tl["sdot2b"]) < 18300
    assert 1.09 < min(tl["tl1"][1:]) / max(tl["d30_int8_sdot"]) < 1.2 and tl["tl1"][0] < 0.93 * med(tl["tl1"])
    assert round(W["bitnet_390m_online_fw_sdot2b"]["dec_sec"] / b39["dec_sec"], 2) == 1.32
    print("[E684] TL1 1.36x SDOT2B of the same script (22.5k / 16.5k saved; 23.7k / 16.6k rerun), vs #30's engine re-timed 21.7k (TL1 +17% on the medians, not 3%); 21,787.5 is typed in")

    # E685: net alone vs coded gain, tax against a different recipe, same-recipe FP32 twin
    fw = d["fast_weight_recovery"]
    assert round(s39["standalone_nn_bpc"] - b39["standalone_nn_bpc"], 4) == 0.1256 == fw["b39_158bit_nn_gain_bpc"] and round(fw["b39_158bit_nn_gain_bpc"] / fw["d33_int8_nn_gain_bpc"], 2) == 2.89
    assert round(s39["bpc"] - b39["bpc"], 4) == 0.0522 and round(d33w["fx2_cmix_SO16_static"]["bpc"] - d33w["fx2_cmix_SO16_online_fw"]["bpc"], 4) == 0.0234
    tax_nn = s39["standalone_nn_bpc"] - d33w["fx2_cmix_SO16_static"]["standalone_nn_bpc"]
    tax_nn_fw = b39["standalone_nn_bpc"] - d33w["fx2_cmix_SO16_online_fw"]["standalone_nn_bpc"]
    assert round(100 * (1 - tax_nn_fw / tax_nn), 1) == 80.8
    tax_c = s39["bpc"] - d33w["fx2_cmix_SO16_static"]["bpc"]
    tax_c_fw = b39["bpc"] - d33w["fx2_cmix_SO16_online_fw"]["bpc"]
    assert round(100 * (1 - tax_c_fw / tax_c)) == 63 and round(tax_c_fw, 4) == 0.0167
    assert round(b39["dec_sec"] / s39["dec_sec"], 2) == 1.16
    assert round(x["static"]["standalone_bpc"] - x["online_fw"]["standalone_bpc"], 4) == 0.1245 and round(x["static"]["bpc"] - x["online_fw"]["bpc"], 4) == 0.0534
    assert round(r33["warm10m"]["static"]["standalone_bpc"] - r33["warm10m"]["online_fw"]["standalone_bpc"], 3) == 0.043
    f = r["fp32_twin"]
    assert f["fp32_windowed128_standalone_bpc"] == 1.9081 and r["b39"]["windowed128_standalone_bpc"] == 2.0282 and f["fp32_warm10m_static_mixed_bpc"] == 1.835 and r["b39"]["windowed128_warm10m_static_mixed_bpc"] == 1.8899
    assert "mlr = 0.014 if is_l3 else 0.022" in src and "steps: int = 1000" in src
    assert "mlr = 0.01 if kind == \"llama3\" else 0.018" in (root / "research" / "enwik8_100mb_so16_discovery.py").read_text() and "steps=1200" in (root / "research" / "enwik8_100mb_so16_discovery.py").read_text()
    print("[E685] -0.1256 is NN_BITS (coded -0.0522; seed 1 -0.1245 / -0.0534, 2.9x on the net); 80.8% = vs INT8 of another recipe (63% coded, still +0.0167); +16% decode; FP32 twin 1.9081 / 1.835 vs ternary 2.0282 / 1.8899")

    # E686: projection arithmetic, tie at seed 1, ternary worse in bpc
    h = d["headline"]
    assert h["b39_enwik9_proj_mb"] == round(1.8382 * 125 + h["b39_total_overhead_mb"], 1) == 230.7 and round(1.8215 * 125 + 3.718, 1) == 231.4
    assert h["b39_warm_bpc"] > d33w["fx2_cmix_SO16_online_fw"]["bpc"] and h["overhead_shrink_vs_d33_x"] == 4.21
    p_t = round(x["online_fw"]["bpc"] * 125 + 0.882, 1)
    p_i = round(r33["warm10m"]["online_fw"]["bpc"] * 125 + 3.718, 1)
    assert (p_t, p_i) == (230.5, 230.6)
    print("[E686] 230.7 = 1.8382 x 125 + 0.882; ternary is 0.0167 worse in bpc; at seed 1 the projections are 230.5 vs 230.6 MB")

    # E687: bytes add up; rebuilt-from-archive model codes the same; the archive is never built
    assert h["b39_total_overhead_kb"] == 861.7 and d["binary_audit"]["lzma9_bytes"] == 29812 and d["binary_audit"]["fx_dict_lzma_bytes"] == 8308 and d["models"]["bitnet_390m"]["archive"]["total_model_lzma_bytes"] == 844248
    assert 844248 + 8308 + 29812 == 882368 and d["binary_audit"]["stripped_bytes"] == 102016
    assert abs(r["b39"]["archive_reconstructed_warm_online"]["cso"] - x["online_fw"]["cso"]) <= 3
    assert abs(r["b18"]["archive_reconstructed_warm_online"]["cso"] - r["b18"]["coded"]["warm10m"]["online_fw"]["cso"]) <= 5
    assert r["b39"]["archive_reconstructed_warm_online"]["sha_ok_all_bytes"] and "lzma.decompress" not in src
    print("[E687] 844,248 + 8,308 + 29,812 = 882,368 B = 861.7 KB; the model rebuilt from INT8 embedding / fp16 norms codes the same (+-3 B); nothing unpacks the archive")

    # E688: 1.85M vs the FP32 Llama-3 is the online arm; static is behind; seed 1 margin 0.0096
    assert d33w["fx2_cmix_T"]["bpc"] == 1.8728 == d["d33_reference"]["llama3_fp32_warm_bpc"] and b18["bpc"] == 1.8717 and s18["bpc"] == 1.923 and bl3["bpc"] == 1.9073
    assert round(1.8728 - 1.8717, 4) == 0.0011 and round(s18["bpc"] - 1.8728, 3) == 0.05
    assert round(r33["warm10m"]["llama3_mixed_bpc"] - r["b18"]["coded"]["warm10m"]["online_fw"]["bpc"], 4) == 0.0096
    print("[E688] 1.8717 vs 1.8728 (0.0011; seed 1 0.0096) needs the online arm: static 1.923; ternary Llama-3 1.9073")

    # E689: hours are one 200 KB decode x 5,000
    for m, hrs in ((b39, 9.33), (b18, 5.31)):
        assert round(m["dec_sec"] * 5000 / 3600, 2) == hrs == m["enwik9_hrs_1core"]
    w0 = x["online_fw"]["dec_sec_and_wall"][0]
    assert w0[1] - w0[0] > 2.4
    print("[E689] 6.717 s x 5000 / 3600 = 9.33 h, 3.824 s -> 5.31 h; rerun wall 9.18 s vs 6.63 s timer (10 MB replay + load excluded)")

    # E690/E691: training scope, baselines cold, nine decodes of one slice
    assert "steps: int = 1000" in src and 1000 * 32 * 128 == 4096000 and round(4096000 / 18926189, 3) == 0.216
    assert "(0, 15_000_000, 30_000_000, 45_000_000, 60_000_000, 75_000_000)" in src
    prim = r33all["classical"]["primed_10000KB"]
    assert prim["lzma"] == 2.0194 and round(1 - 1.8382 / 2.0194, 3) == 0.09 and round(1 - 1.8717 / 2.0194, 3) == 0.073
    n_sha = sum(1 for sl in (C, W) for v in sl.values() if v.get("sha256_match"))
    assert n_sha == 9 and all(v["sha256"] == "d8714bbe393b07b4" for sl in (C, W) for v in sl.values() if "sha256" in v)
    assert "sha256" not in C["fx2_cmix_BitNet_Llama3"] and "sha256" not in W["fx2_cmix_BitNet_Llama3"]
    print("[E690-E691] 4.1M tokens = 21.6% of the 18.9M fx bytes, lzma primed 2.0194 (1.8382 is 9.0% below), nine decodes of one slice, BitNet-L3 only encoded")

    # E692: typed-in numbers in the script and explorer
    ex = (root / "research" / "fx2_cmix_bitnet_odot_explorer.html").read_text()
    assert "t_b39, t_b18 = 893.6, 568.8" in src and "3,593.3 KB" in ex and "ERRATA E683" in ex
    print("[E692] 10,001.9 / 21,787.5 / 893.6 / 568.8 typed in the script; explorer has the D#30 row with D#33's 3,593.3 KB and the correction note")


def d36_bitnet_dual_readout_baseline_slices_projection_and_sha_scope():
    """E693-E701: 96.0% is net alone, the zero-retrain baseline (1.8059 vs 1.8382), dual vs single readout on five slices, slice and projection, 1 MB, looped, SHA scope."""
    root = ROOT
    d = json.loads((root / "research" / "fx2_cmix_bitnet_v2_data.json").read_text())
    r = json.loads((root / "errata" / "d36_rerun.json").read_text())
    src = (root / "research" / "fx2_cmix_bitnet_v2_discovery.py").read_text()
    cpp = (root / "research" / "fx2_cmix_bitnet_v2_codec.cpp").read_text()
    html = (root / "research" / "fx2_cmix_bitnet_v2_explorer.html").read_text()
    ab, e2, st = d["module1_zero_retrain_ablation"], d["module3_eval200kb"], d["module3_stress1mb"]
    mean = lambda v: sum(v) / len(v)

    # E693: 96.0% is typed in; the two nets compared are NN_BITS of different recipes and readouts
    assert "96.0%" not in src.split("The text below is the original.")[1]
    assert ab["d35_390m_dual_v3_warm"]["standalone_nn_bpc"] == 1.8995 and "1.8954" in html
    assert round((2.0405 - 1.8995) / (2.0405 - 1.8954) * 100, 1) == 97.2
    print("[E693] 96.0% is not in the script: 1.8995 (dual net alone) vs 1.8954 (#33 INT8 net, other recipe); the nearest formula gives 97.2%")

    # E694: the saved JSON's own single_fw + v2 arm is 1.8059, not the 1.8382 the card starts from; the codec rewrite is -0.032 on the same weights
    assert ab["d35_390m_single_v2_warm"]["bpc"] == 1.8059 and "1.8382 → 1.7713" in html
    gain = round(ab["d35_390m_single_v2_warm"]["bpc"] - ab["d35_390m_dual_v3_warm"]["bpc"], 4)
    assert gain == 0.0346 and round(1.8382 - ab["d35_390m_dual_v3_warm"]["bpc"], 4) == 0.0669
    a = r["arms_d35_weights_s1"]
    assert all(v["dual_v3"]["sha_ok"] for v in a.values())
    codec = [v["d35_codec_online_fw"]["bpc"] - v["single_v2"]["bpc"] for v in a.values()]
    assert all(0.026 < c < 0.036 for c in codec) and 0.031 < mean(codec) < 0.034
    assert 0.027 < mean([v["static_v2"]["bpc"] - v["static_v3"]["bpc"] for v in a.values()]) < 0.032
    print("[E694] saved single_fw+v2 arm 1.8059 (card starts at 1.8382): rewritten codec alone -%.4f on five slices; dual+v3 gain on the saved baseline -0.0346; v3 mixer helps static (-0.029)" % mean(codec))

    # E695: dual vs single readout is real on every slice and both models, costs decode time, and the fast term alone is worse than single
    for key in ("arms_d35_weights_s1", "arms_v2_s1"):
        arms = r[key]
        dv2 = [v["single_v2"]["bpc"] - v["dual_v2"]["bpc"] for v in arms.values()]
        dv3 = [v["single_v3"]["bpc"] - v["dual_v3"]["bpc"] for v in arms.values()]
        assert all(0.0055 < x < 0.009 for x in dv2 + dv3) and len(arms) == 5
        assert all(v["dual_v3"]["bpc"] < v["single_v3"]["bpc"] < v["dualfastonly_v3"]["bpc"] for v in arms.values())
        assert all(v["dual_v3"]["sha_ok"] for v in arms.values())
        assert 1.0 < mean([v["dual_v3"]["dec_sec"] / v["single_v3"]["dec_sec"] for v in arms.values()]) < 1.06
    assert "D36_NOSLOW" in (root / "errata" / "d36_rerun.py").read_text() and "lr_wf = 0.28f / (norm2 + 14.0f)" in cpp
    print("[E695] dual beats single readout by 0.006-0.009 coded on five slices x two models (byte-exact), +3.4% decode time; fast term alone (dual constants, slow off) is worse than single")

    # E696: slice choice and projection
    v2 = r["arms_v2_s1"]; mv = mean([v["dual_v3"]["bpc"] for v in v2.values()])
    assert v2["d36_audit_v2_s1.bin@95M"]["dual_v3"]["bpc"] == 1.7488 and e2["v2_390m_warm"]["bpc"] == 1.7472 and round(mv, 4) == 1.7856
    assert round((mv - 1.7488) / mv * 100, 1) == 2.1 and round(mv * 125 + 0.878, 1) == 224.1
    assert round(r["stress_v2_s1"]["1MB_chunked10"]["bpc"] * 125 + 0.878, 1) == 226.2 and round((2.0194 - 1.7472) / 2.0194 * 100, 1) == 13.5
    assert r["train_v2_s1"]["archive"]["total_model_lzma_bytes"] == 844144 and d["module2_models"]["v2_390m"]["total_overhead_bytes"] == 844156 + 8308 + 25544
    print("[E696] 1.7472 reproduces (1.7488) but is 2.1% below the five-slice mean 1.7856: projection 224.1 MB (226.2 on 1 MB) vs 219.3; primed lzma 2.0194 is 13.5% above")

    # E697: 1 MB stress
    assert st["v2_390m"]["bpc"] == 1.7994 and st["v2_390m"]["cso_bytes"] == 224929 and r["stress_v2_s1"]["1MB_chunked10"]["bpc"] == 1.8029
    assert r["stress_v2_s1"]["1MB_chunked10"]["cso"] == r["stress_v2_s1"]["1MB_unchunked"]["cso"] and r["stress_v2_s1"]["1MB_chunked10"]["fx_bytes"] == 631237
    assert st["v2_390m"]["chunks"][1]["cum_bpc"] == 1.7818 and 224929 + d["module2_models"]["v2_390m"]["total_overhead_bytes"] > 1_000_000
    print("[E697] 1 MB reproduces (1.8029 at seed 1; chunked = unchunked size); chunk boundaries are tenths of 631,237 fx bytes; the 'first 200 KB' reads 1.7818 vs 1.7472")

    # E698: NN-alone comparison and recipe effect
    assert e2["v2_390m_warm"]["standalone_nn_bpc"] == 1.8515 and round(1.8954 - 1.8515, 4) == 0.0439
    assert round(r["arms_d35_weights_s1"]["d35_audit_b39_s1.bin@95M"]["dual_v3"]["nn_bpc"] - v2["d36_audit_v2_s1.bin@95M"]["dual_v3"]["nn_bpc"], 3) == 0.04
    assert "steps: int = 1400" in src and "T: int = 256" in src and d["binary_audit"]["fx_dict_lzma_bytes"] == 8308
    print("[E698] 1.8515 is a net alone with the readout; the v2 recipe (T=256, 1,400 steps) is -0.040 on the net and -0.020 coded vs #35's recipe on the same architecture")

    # E699: looped
    assert e2["looped_204m_warm"]["bpc"] == 1.7696 and round(ab["d35_390m_dual_v3_warm"]["bpc"] - e2["looped_204m_warm"]["bpc"], 4) == 0.0017
    assert st["looped_204m"]["bpc"] == 1.8264 > st["v2_390m"]["bpc"] and e2["looped_204m_cold"]["bpc"] > e2["v2_390m_cold"]["bpc"]
    print("[E699] looped 1.7696 is 0.0017 ahead of the zero-retrain net; on 1 MB 1.8264 vs 1.7994")

    # E700-E701: hours and SHA scope
    assert round(e2["v2_390m_warm"]["dec_sec"] * 5000 / 3600, 2) == 9.63 and round(st["v2_390m"]["dec_sec"] * 1000 / 3600, 2) == 9.78
    sha = [x["sha256"] for x in list(ab.values()) + list(e2.values()) + list(st.values())]
    assert len(sha) == 14 and sha.count("d8714bbe393b07b4") == 11 and sha.count("9fb4d776b32de68d") == 3
    assert "/tmp/d35_bitnet_390m.bin" in src and "NEONANTIGRAV_CORPUS" in src
    print("[E700-E701] hours are 200 KB x 5,000 and 1 MB x 1,000; the 14 SHA round trips are 11 on one 200 KB slice and 3 on the 1 MB slice; /tmp/d35 weights not in the repo")


def d37_lagrange_textbook_snap_rate_fp32_before_snap_cpp_table_and_bytes():
    """E702-E710: ternary orthogonal = signed permutations, divisibility necessary not sufficient, snap rate over seeds, S5 already exact before the snap, C++ for textbook matrices, Cayley-table speed, sizes."""
    root = ROOT
    d = json.loads((root / "research" / "crystallographic_bitnet_nc1_data.json").read_text())
    ar = json.loads((root / "errata" / "d37_rerun_arith.json").read_text())
    tr = json.loads((root / "errata" / "d37_rerun_train.json").read_text())
    cp = json.loads((root / "errata" / "d37_rerun_cpp.json").read_text())
    src = (root / "research" / "crystallographic_bitnet_nc1_discovery.py").read_text()
    m1, m2, m3, m4 = d["module1_lagrange_phase"], d["module2_topological_denoising"], d["module3_mechanistic_anatomy"], d["module4_cpp_10m_zerofloat"]

    # E702: signed permutations, divisibility is necessary only
    assert ar["ternary_orthogonal_k3"]["count"] == ar["ternary_orthogonal_k3"]["full_enum_count"] == 48
    assert ar["ternary_orthogonal_k4"]["count"] == 384
    assert [k for k in range(2, 9) if ar["divides"]["A5"][str(k)]] == list(range(5, 9))
    assert ar["divides"]["S4"]["4"] and ar["divides"]["S4"]["6"] and ar["divides"]["S5"]["6"]
    assert m1["S4"]["bit158_quartimax"]["4"]["acc1000_best"] < 11 and m1["S4"]["bit158_quartimax"]["6"]["acc1000_best"] < 7 and m1["S5"]["bit158_quartimax"]["6"]["acc1000_best"] < 3
    print("[E702] ternary orthogonal = signed permutations (48, 384); S4 k=4, 6 and S5 k=6 divide and are at chance")

    # E703: the crystals are the textbook representations; the snap lands in 2/12, 2/12, 3/12 seeds; saved trial counts
    tr_s = lambda g: {x["trace"]: x["count"] for x in m3[g]["trace_spectrum"]}
    assert tr_s("A5_bit158_k5_crystal") == {0.0: 24, 1.0: 15, 2.0: 20, 5.0: 1}
    assert tr_s("S4_bit158_k3_crystal") == {-1.0: 9, 0.0: 8, 1.0: 6, 3.0: 1}
    wins = {g: [x for x in tr[g]["snap"] if x["snap_1k"] >= 99.0] for g in tr}
    assert {g: len(w) for g, w in wins.items()} == {"S4": 2, "A5": 2, "S5": 3}
    assert all(x["exact_rep"] and x["faithful"] and x["snap_100k"] == 100.0 for w in wins.values() for x in w)
    assert all(not (x["snap_1k"] >= 99.0) or x["exact_rep"] for g in tr for x in tr[g]["snap"])
    assert len(m1["S4"]["bit158_quartimax"]["3"]["acc1000_seeds"]) == 6 and m1["S4"]["bit158_quartimax"]["3"]["acc1000_seeds"][-1] == 100.0
    assert m1["A5"]["bit158_quartimax"]["5"]["acc1000_seeds"] == [2.34, 100.0] and m1["S5"]["bit158_quartimax"]["5"]["acc1000_seeds"] == [100.0]
    assert "if best_t_acc >= 99.9" in src
    print("[E703] snap lands in 2/12 (S4), 2/12 (A5), 3/12 (S5) seeds; every success exact, faithful, 100.0% at 100K; the script keeps the best of up to 6 restarts")

    # E704: FP32 before the snap, float64, FP32 twin
    assert m2["S5"]["fp32_before_snap"]["100000"] == 100.0 and m2["A5"]["fp32_before_snap"]["100000"] == 1.56
    s5 = [x for x in wins["S5"] if x["mode"] == "q_ramp"]
    assert all(x["fp32_before_100k"] >= 99.0 and x["fp32_before_100k_fp64"] == x["fp32_before_100k"] for x in s5)
    assert all(x["fp32_before_100k_fp64"] == x["fp32_before_100k"] for w in wins.values() for x in w)
    a5k3 = [x for x in tr["A5"]["fp32"] if x["k"] == 3]
    assert sum(x["acc_1k"] >= 99.0 for x in a5k3) == 4 and [x["acc_100k"] for x in a5k3 if "acc_100k" in x] == [41.41, 23.83]
    assert max(x["acc_1k"] for x in tr["S5"]["fp32"]) < 2.4 and max(x["acc_1k"] for x in tr["A5"]["fp32"] if x["k"] == 5) < 54
    print("[E704] S5 net is already >= 99.6% at 100K before the snap (same in float64); FP32 k=3 A5 is 100% at 1K on 4/6 seeds and 24-41% at 100K")

    # E706-E707: the C++ matches for the textbook matrices; a Cayley-table loop is much faster
    for tag in ("S4_k3_cube", "A5_k5_perm", "S5_k5_perm"):
        assert all(x["exact"] == 1 for x in cp[tag]["crystal"]) and len(cp[tag]["crystal"]) == 5
    assert min(cp["S5_k5_perm"]["table_lookup_mops"]) > 300 and max(x["mops"] for x in cp["S5_k5_perm"]["crystal"]) < 14
    assert m4["S4_k3"]["million_comp_per_sec"] == 30.31 and m4["S5_k5"]["million_comp_per_sec"] == 12.35 and "% (uint64_t)G" in (root / "research" / "crystallographic_s5_cpu.cpp").read_text().replace("%(", "% (")
    print("[E706-E707] the C++ loop matches exactly for untrained textbook matrices; a Cayley-table loop runs at >300M steps/s against 10-33M")

    # E708: sizes
    assert (m3["S4_bit158_k3_crystal"]["weights"]["raw_2bit_bytes"], m3["S4_bit158_k3_crystal"]["weights"]["lzma_bytes"]) == (54, 112)
    assert (m3["S5_bit158_k5_crystal"]["weights"]["raw_2bit_bytes"], m3["S5_bit158_k5_crystal"]["weights"]["lzma_bytes"]) == (750, 552)
    assert ar["head_fp32_bytes_S4"] == 864 and ar["head_fp32_bytes_A5"] == 6000 and ar["head_fp32_bytes_S5"] == 12000
    print("[E708] 112 B is larger than the 54 B packed table; the FP32 readout (864 / 6,000 / 12,000 B) is not counted")


def d38_barrington_textbook_cell_fp32_blowup_is_nonorthogonality_hybrid_scope():
    """E711-E719: enumerated textbook cells, restarts, exact C++, FP32 blow-up is the learned cell's non-orthogonality, hybrid test set and bytes."""
    root = ROOT
    d = json.loads((root / "research" / "barrington_circumpunct_data.json").read_text())
    ce = json.loads((root / "errata" / "d38_rerun_cell.json").read_text())
    fp = json.loads((root / "errata" / "d38_rerun_fp.json").read_text())
    cp = json.loads((root / "errata" / "d38_rerun_cpp.json").read_text())
    hy = json.loads((root / "errata" / "d38_rerun_hybrid.json").read_text())
    src = (root / "research" / "barrington_circumpunct_discovery.py").read_text()

    # E712: the saved cell is a signed-permutation Barrington cell; cells can be enumerated; restarts
    assert ce["enum"] == {"B5": 3840, "conjugates_of_sigma": 384, "pairs_alpha_beta_commutator_is_sigma": 160, "sec_for_enumeration": ce["enum"]["sec_for_enumeration"]}
    assert ce["saved_crystal_group_order"] == 960 and ce["saved_crystal_perm_images"] == 60
    cr = d["discovered_b5_barrington_crystal"]
    for n in ("sigma", "U", "V"):
        assert sorted(abs(x) for r in cr[n] for x in r).count(1) == 5
    assert cr["check"]["sigma_order"] == 5 and cr["check"]["sigma_trace"] == 0
    r = ce["restarts"]
    assert sum(x["exact"] for x in r if x["script_restart"]) == 1 and sum(x["exact"] for x in r) == 1 and len(r) == 32
    tr5 = [x for x in ce["train"] if x["k"] == 5 and x["lam"] == 0.12]
    assert len(tr5) == 12 and not any(x["exact"] for x in tr5) and all(x["fp_comm_err"] > 0.05 for x in tr5)
    fp_ok = {k: sum(1 for x in ce["train"] if x["k"] == k and x["lam"] == 0.0 and x["fp_comm_err"] < 1e-3 and x["fp_sep"] > 1.5) for k in (3, 4, 5, 6)}
    assert fp_ok == {3: 12, 4: 12, 5: 12, 6: 10}
    assert not any(x["exact"] for x in ce["train"] if x["k"] in (3, 4))
    assert "restarts=16 if k >= 5 else 6" in src and "tr_cap" in src and "F.mse_loss(comm1, sig)" in src
    print("[E711-E712] 384 conjugates / 160 (alpha, beta) pairs in B5; saved cell generates order 960 with the 60 A5 permutations; exact in 1 of the script's 16 restarts (1/32 in all), 0/12 independent seeds; FP32 closes at every k")

    # E714: C++ exact, idle timings, signed-permutation loop faster
    for run in cp["runs"]:
        assert run["adder"] == "512/512" and 0.4 < run["adder_ms"] < 0.6 and all(run[f"D{k}"]["exact"].split("/")[0] == run[f"D{k}"]["exact"].split("/")[1] for k in (2, 4, 6, 8, 9, 10, 11))
        assert 125 < run["D11"]["mops"] < 145
    assert d["module4_cpp17_zero_float_engine"]["barrington_cpp17"]["adder_4bit_ms"] == 1.212 and d["module4_cpp17_zero_float_engine"]["barrington_cpp17"]["depth_benchmarks"][-1]["steps_per_formula"] == 7002142
    assert min(cp["spvec_baseline_mops"]) > 250
    print("[E714] adder 512/512 at 0.49-0.55 ms (saved 1.212), D=11 at 135-138M ops/s; a signed-permutation loop does 259-266M steps/s")

    # E715: FP32 blow-up is the learned cell's non-orthogonality
    k3 = fp["k3"]
    assert k3["as_saved_float32_spec"][-1]["depth"] == 11 and abs(k3["as_saved_float32_spec"][-1]["max_err"] - 1.49792e9) < 1e6
    assert d["module4_cpp17_zero_float_engine"]["barrington_cpp17"]["fp32_cpp17_head_to_head"]["fp32_golden_k3"][-1]["max_err"] == 9999.0
    assert max(k3["sv_max"]) - 1 > 2e-7 and max(fp["k5"]["sv_max"]) - 1 > 2e-7
    assert k3["polar_orthogonalised"][-1]["max_err"] < 1 and fp["k5"]["polar_orthogonalised"][-1]["max_err"] < 1
    g = fp["golden_exact"]["as_float32_spec"][-1]
    assert g["depth"] == 11 and g["max_err"] < 0.1 and g["exact"] == "4/4"
    assert all(x["exact"].split("/")[0] == x["exact"].split("/")[1] for x in k3["as_saved_float32_spec"])
    assert fp["k5"]["as_saved_float32_spec"][-1]["max_err"] < 1e7
    assert "sig64 = sig.astype(np.float64)" in src
    html = (root / "research" / "barrington_circumpunct_explorer.html").read_text()
    assert "1.49792e9" in html and "4.78" not in d["module4_cpp17_zero_float_engine"]["barrington_cpp17"]["fp32_cpp17_head_to_head"]["fp32_presnap_k5"][-1].__str__()
    print("[E715] learned k=3 cell: 1.498e9 at D=11 (sv_max 1+4.4e-7); orthogonalised 0.65 / 0.35; exact golden float32 0.081, all decisions correct")

    # E717-E718: hybrid set structure, bytes, seeds
    assert hy["n_train_phrases"] == 40 and hy["n_test_phrases"] == 20 and hy["test_words_not_in_train"] == [] and hy["phrase_overlap_train_test"] == 0
    assert hy["distinct_test_sentences_in_100K"] == 2720 and hy["keyword_rule_test_phrases_correct"] == "20/20" and hy["chance_pct"] == 1.67
    h = d["module4_cpp17_zero_float_engine"]["hybrid_100k_cpp17"]
    assert h["router_ternary_weights"] == 65 * 32 + 32 * 5 == 2240 and h["crystal_ternary_weights"] == 125
    assert (2240 + 125 + 3) // 4 == 592 and 592 + 32 + 5 == h["total_packed_bytes"] == 629 and 25 * 60 * 4 == 6000
    assert "for r_idx, seed in enumerate([7, 19])" in src and 'ev_c["ood_acc"]["100000"], -ev_c["quartimax_energy"]' in src
    ok = lambda x: x["crystal"]["8"] == 100.0 and x["crystal"]["1000"] == 100.0
    s5 = [x for x in hy["hybrid_seeds"]]
    assert sum(ok(x) for x in s5 if x["lam"] == 0.12) == 1 and sum(ok(x) for x in s5 if x["lam"] == 0.25) == 1
    assert sum(ok(x) for x in hy["hy2"]) == 4 and len(hy["hy2"]) == 8
    assert all(x["fp32"]["1000"] < 8 for x in s5 if not ok(x))
    print("[E717-E718] 20 test phrases of training words, 2,720 distinct sentences in 100K, keyword rule 20/20; 629 = 592 + 37, FP32 readout 6,000 B excluded; snap lands in 5 of 13 seeds at lam 0.25")


def d39_crystal_lm_snap_rate_labels_baseline_positions_bytes_and_timing():
    """E720-E727: seed lottery of the snap, answer-id supervision, untrained position table, n-gram floor, 58 B scope, repeated-stream timing."""
    root = ROOT
    d = json.loads((root / "research" / "crystallographic_lm_data.json").read_text())
    tr = json.loads((root / "errata" / "d39_rerun_train.json").read_text())["seeds"]
    ba = json.loads((root / "errata" / "d39_rerun_base.json").read_text())
    cp = json.loads((root / "errata" / "d39_rerun_cpp.json").read_text())
    src = (root / "research" / "crystallographic_lm_discovery.py").read_text()

    # E721: snap lands in 1 of 12 seeds (101, the script's fourth); the others are far from exact at 100K
    assert len(tr) == 12 and [s for s, v in tr.items() if v["crys"]["joint_1440_acc"]["100000"] == 100.0] == ["101"]
    assert all(v["crys"]["joint_1440_acc"]["100000"] <= 12.5 for s, v in tr.items() if s != "101")
    assert all(v["all_signed_perms"] for v in tr.values())
    assert tr["101"]["faithful_(consistent,injective,n_states)"]["H1"]["S4(36-38)"] == [True, True, 24]
    assert tr["101"]["faithful_(consistent,injective,n_states)"]["H2"]["A5(32-35)"] == [True, True, 60]
    assert not any(tr[s]["crys"]["joint_1440_acc"]["100000"] == 100.0 for s in ("42", "7", "19"))
    assert "for seed in [42, 7, 19, 101]:" in src and 'if ev_crys["joint_1440_acc"]["100000"] == 100.0:' in src and "break" in src
    assert d["models"]["crystallographic_bitnet_158b"]["joint_1440_acc"]["100000"] == 100.0
    assert "B = 64 if L <= 2048 else 16" in src and src.count("B = 64 if L <= 1024 else 16") == 1
    print("[E721] snap lands in 1 of 12 seeds (101, the fourth of the script's four; 42, 7, 19 fail); others 0-12.5% at 100K; 16 sequences per point at 100K")

    # E720: answer-id supervision and model-free identifiability; token sets
    assert "ce_a5 = F.cross_entropy(lg[ma_t], tgt[ma_t])" in src and "2.5 * (ce_a5 + ce_s4)" in src and "A5_BASE + sa" in src and "S4_BASE + ss" in src
    mi = ba["token_identifiability_MI"]
    assert set(mi["A5"]["top10_tokens"][:4]) == {32, 33, 34, 35} and set(mi["S4"]["top10_tokens"][:3]) == {36, 37, 38}
    assert min(mi["A5"]["top10_bits"][:4]) > 0.5 and max(mi["A5"]["top10_bits"][4:]) < 0.1 and max(mi["S4"]["top10_bits"][3:]) < 0.1
    exact = sorted(s for s, v in tr.items() if sorted([v["crys"]["discovered_h1_tokens"], v["crys"]["discovered_h2_tokens"]]) == [[32, 33, 34, 35], [36, 37, 38]])
    assert exact == ["1", "101", "3", "7"] and len(tr["19"]["crys"]["discovered_h2_tokens"]) == 32
    print("[E720] answer id is the target (masks, weight 2.5); the 7 tokens carry 0.54-0.69 bits vs <= 0.08; exact token sets in 4 of 12 seeds")

    # E723: parameter table, positions, n-gram floor, retrained baselines
    pa = ba["params"]
    assert pa["llama_total"] == 230976 == d["models"]["llama3_transformer_fp32"]["params"] and pa["llama_pos_table"] == 2048 * 64 == 131072 and pa["llama_without_pos"] == 99904
    assert pa["hybrid_total"] == 87618 and 230976 / 87618 > 2.63 and 99904 / 87618 < 1.15
    assert "def __init__(self, V: int = VOCAB_SIZE, d: int = 64, max_len: int = 2048)" in src and "steps=900" in src and "steps=1500" in src and "steps=2200" in src
    b = ba["baselines"]
    ll = [v for k, v in b.items() if k.startswith("llama_steps900")]
    assert len(ll) == 3 and all(3.2 < v["prose_bpt_L64"] < 3.4 and 2.8 < v["prose_bpt_L44"] < 2.85 for v in ll)
    assert b["llama_steps2200_seed2026"]["prose_bpt_L44"] < 2.75 and b["llama_steps2200_seed2026"]["prose_bpt_L64"] > 3.4
    lq = [v for k, v in b.items() if k.startswith("liquid")]
    assert len(lq) == 6 and all(2.75 < v["prose_bpt_L64"] < 2.79 for v in lq)
    ng = ba["ngram_prose_bpt_L64"]
    assert ng["3-gram"] < 2.77 and ng["1-gram"] > 5.2 and ng["4-gram"] > ng["3-gram"]
    pr = [v["crys"]["prose_bpt"] for v in tr.values()]
    assert 2.70 < sum(pr) / len(pr) < 2.74 and min(pr) > 2.65 and max(pr) < 2.77
    m = d["models"]
    assert (m["uncrystallized_fp32_hybrid_lam0"]["prose_bpt"], m["crystallographic_bitnet_presnap_fp32"]["prose_bpt"], m["crystallographic_bitnet_158b"]["prose_bpt"]) == (2.7122, 2.6956, 2.7142)
    print("[E723] Llama pos table 131,072 of 230,976 (99,904 without); 3.22-3.33 at L=64 vs 2.81-2.84 at L=44; 3-gram 2.76; hybrid 2.72 +- 0.03 over 12 seeds; liquid 2.75-2.79")

    # E722: baselines only to L=1024; hybrid control evaluated in float64
    assert max(int(k) for k in m["llama3_transformer_fp32"]["joint_1440_acc"]) == 1024 and max(int(k) for k in m["pure_liquid_bitnet_odot"]["joint_1440_acc"]) == 1024
    assert "ops1 = M1_fp.astype(np.float64)" in src
    print("[E722] Llama and liquid are scored only to L=1,024; the lam=0 / pre-snap nets are float64 evaluations")

    # E724-E726: bytes, one run, repeated-stream timing
    ac = cp["accounting"]
    assert ac["engine_packed_bytes"] == 58 == ac["ternary_bytes_ceil_175_over_4"] + ac["map_bytes_2_per_active_token"] == 44 + 14 and ac["readout_state_proj_fp32_bytes"] == 25600
    assert d["cpp17_zero_float_100k"]["lm_packed_bytes"] == 58 and d["cpp17_zero_float_100k"]["lm_crystal_weights"] == 175 == 7 * 25
    assert "int total_packed_bytes = (crystal_ternary_weights + 3) / 4 + (n_act_a5 + n_act_s4) * 2;" in (root / "research" / "crystallographic_lm_cpu.cpp").read_text()
    assert pa["state_proj_fp32_bytes"] == 25600 and pa["hybrid_fp32_bytes_total"] == 350472
    runs = cp["engine_runs"]
    assert len(runs) == 7 and all(r["exact"] == "1" for r in runs) and 250 < min(r["LM_SPARSE_MTOK_S"] for r in runs) and max(r["LM_SPARSE_MTOK_S"] for r in runs) < 440
    tb = {l.split("=")[0]: float(l.split("=")[1].split()[0]) for l in cp["table_runs"][0][1:5]}
    assert tb["SPSPARSE_MTOK_S"] > 700 and tb["TABLE2_MTOK_S"] > 350 and tb["JOINT_MTOK_S"] < tb["TABLE2_MTOK_S"]
    print("[E724-E726] 58 B = 44 + 14, FP32 readout 25,600 B excluded; one-run timing 252-437M sparse; repeated-stream sparse signed-perm loop 790-833M, tables 390-400M")


def d40_quantum_magic_definition_snap_rate_fp32_bytes_barrier_and_timing():
    """E728-E737: M2 is the definition (published Choi entropy has d+1), closed-form maximiser, Clifford=signed perm, snap rate, FP32 scope, bytes, sigma_2 power, timing."""
    import itertools
    root = ROOT
    d = json.loads((root / "research" / "quantum_crystallographic_data.json").read_text())
    al = json.loads((root / "errata" / "d40_rerun_algebra.json").read_text())
    tr = json.loads((root / "errata" / "d40_rerun_train.json").read_text())["seeds"]
    cp = json.loads((root / "errata" / "d40_rerun_cpp.json").read_text())
    src = (root / "research" / "quantum_crystallographic_discovery.py").read_text()

    # E728: the "equivalence" is the definition; the published Choi-state entropy has d+1 (recomputed here on a few random unitaries)
    assert "M_2(R) = -log2( (1/d) * sum_{i,j} R_{ij}^4 ) = -log2(1 - L_Q(R) / d)" in src and "s4 = float(np.sum(R ** 4)) / d" in src
    I2 = np.eye(2, dtype=complex); P1 = [I2, np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]).astype(complex)]

    def strings(n):
        out = []
        for idx in itertools.product(range(4), repeat=n):
            P = np.array([[1]], dtype=complex)
            for i in idx:
                P = np.kron(P, P1[i])
            out.append(P)
        return out

    def ptm(U):
        n = int(round(math.log2(U.shape[0]))); B = strings(n)[1:]
        return np.array([[np.real(np.trace(Pi @ U @ Pj @ U.conj().T)) / U.shape[0] for Pj in B] for Pi in B])

    def choi(U):
        n = int(round(math.log2(U.shape[0]))); D = U.shape[0]
        psi = np.kron(U, np.eye(D)) @ (np.eye(D).reshape(D * D) / math.sqrt(D))
        return -math.log2(sum(np.real(psi.conj() @ P @ psi) ** 4 for P in strings(2 * n)) / 2 ** (2 * n))

    rng = np.random.default_rng(5)
    for n in (1, 1, 1, 2):
        z = rng.normal(size=(2 ** n, 2 ** n)) + 1j * rng.normal(size=(2 ** n, 2 ** n)); U, _ = np.linalg.qr(z)
        R = ptm(U); dd = R.shape[0]; lq = dd - np.sum(R ** 4)
        assert abs(choi(U) + math.log2(1 - lq / (dd + 1))) < 1e-9
        assert -math.log2(1 - lq / dd) > choi(U) * 1.05
    T = np.diag([1, np.exp(1j * math.pi / 4)]); R = ptm(T)
    assert abs(3 - np.sum(R ** 4) - 1) < 1e-12 and abs(-math.log2(np.sum(R ** 4) / 3) - 0.584963) < 1e-6 and abs(choi(T) - (-math.log2(0.75))) < 1e-9
    e = al["equivalence"]
    assert e["max_def_gap"] < 1e-14 and e["max_choi_gap_with_d_plus_1"] < 1e-13 and 1.1 < e["min_script_over_choi"] and e["max_script_over_choi"] < 1.53
    print("[E728] M2 = -log2(1 - L_Q/d) is the script's definition; the Choi-state entropy is -log2(1 - L_Q/(d+1)) (T: 0.585 vs 0.415; ratio 1.12-1.52 over 65 unitaries)")

    # E729: trig identity and closed-form maximiser
    assert al["rz"]["max_gap_2001_angles"] < 1e-14 and d["module1_quartimax_magic_duality"]["rz_max_analytic_err"] < 1e-14
    assert al["anti_quartimax"]["converged_within_1e-3_of_1/sqrt3"] == 2000 == al["anti_quartimax"]["starts"]
    th = np.linspace(0, 2 * math.pi, 7)
    assert max(abs(1 + 2 * (np.cos(th) ** 4 + np.sin(th) ** 4) - (3 - np.sin(2 * th) ** 2))) < 1e-12
    print("[E729] R_Z law is 1 + 2(cos^4 + sin^4) = 3 - sin^2(2 theta); 2,000 of 2,000 Anti-Quartimax starts reach (1,1,1)/sqrt3")

    # E730: group sizes
    g = al["groups"]
    assert g["C1_ptm_elements"] == 24 and g["C2_ptm_elements"] == 11520 == 720 * 16 and g["C2_dets"] == [1] and g["fraction_of_B15plus"] < 1e-12
    print("[E730] Clifford PTM groups: 24 and 11,520 (= 720 x 16) elements, 5e-13 of B15+")

    # E731: snap rates over 12 seeds; script's seed reproduces the saved JSON
    assert len(tr) == 12
    s1 = sorted(int(s) for s, v in tr.items() if v["q1"]["hom_max"] == 0.0 and v["q1"]["acc100k"] == 100.0)
    s2 = sorted(int(s) for s, v in tr.items() if v["q2"]["hom_max"] == 0.0 and v["q2"]["acc100k"] == 100.0)
    assert s1 == [3, 4, 5, 7, 9, 40] and s2 == [40]
    assert all(v["q1"]["acc100k"] <= 12.5 for s, v in tr.items() if int(s) not in s1) and all(v["q2"]["acc100k"] == 0.0 for s, v in tr.items() if int(s) != 40)
    assert sorted(int(s) for s, v in tr.items() if v["q1_lam0"]["hom_max"] == 0.0) == [4, 8] and sorted(int(s) for s, v in tr.items() if v["q2_lam0"]["hom_max"] == 0.0) == [101]
    m2 = d["module2_neural_clifford_synthesis"]
    assert abs(tr["40"]["q1"]["q_al"] - m2["q1_bit158_crystal"]["aligned_quartimax"]) < 1e-5 and abs(tr["40"]["q2"]["q_al"] - m2["q2_bit158_crystal"]["aligned_quartimax"]) < 1e-5
    assert "for s in [40, 7, 19]:" in src and 'cand["crystal_hom_max_err"] == 0.0 and cand["bit158_acc"]["100000"] == 100.0' in src and "B_ev = 32" in src
    print("[E731] snap lands in 6 of 12 seeds (1Q: 3,4,5,7,9,40) and 1 of 12 (2Q: 40 only); lam=0 twins 2 and 1 of 12; seed 40 reproduces the JSON")

    # E732: gate index is an input, frame check uses the true Q_env
    assert "M_t = ops[seq[:, t]]" in src and "P_eff = Q_env_np.T @ W_obs_al" in src and "(shot_noise / math.sqrt(d)) * torch.randn_like(r_gt)" in src
    print("[E732] gate index is the model input; sigma = 0.15 is the vector norm; the frame is compared with the true Q_env")

    # E733: FP32 0.0% is 2Q only; float64 evaluation; non-orthogonality tiny against the entry error
    assert all(v["q2"]["fp_acc100k"] == 0.0 and v["q2_lam0"]["fp_acc100k"] == 0.0 for v in tr.values())
    f1 = [v["q1_lam0"]["fp_acc100k"] for v in tr.values()]
    assert min(f1) > 65 and max(f1) == 100.0 and 84 < sum(f1) / 12 < 85 and d["module2_neural_clifford_synthesis"]["q1_fp32_lam0"]["fp32_acc"]["100000"] == min(f1)
    assert "ops_fp.astype(np.float64)" in src and max(v[t]["fp_nonorth"] for v in tr.values() for t in v) < 3e-6
    assert all(0.0005 < tr[str(s)]["q1"]["snap_gap"] < 0.02 for s in s1) and 0.005 < tr["40"]["q2"]["snap_gap"] < 0.02
    print("[E733] FP32 0.0% at 2Q in 12/12 seeds; 1Q lam=0 FP32 keeps 65.6-100% (mean 84.4); float64 evaluation; non-orthogonality < 3e-6 vs entry error 0.001-0.014")

    # E734: bytes
    q1, q2 = d["module4_cpp17_10m_gates"]["q1"], d["module4_cpp17_10m_gates"]["q2"]
    assert q1["ternary_weights"] == 5 * 9 == 45 and q1["packed_bytes"] == 12 and q2["ternary_weights"] == 5 * 225 == 1125 and q2["packed_bytes"] == 282
    assert abs(math.log2(math.factorial(15)) + 15 - 55.25) < 0.01 and m2["q2_bit158_crystal"]["fp32_bytes"] == 4500
    print("[E734] 12 B = ceil(45/4) and 282 B = ceil(1125/4): five generator matrices; the FP32 gauge and the 11,520-element group are not in it")

    # E735: single-gate powers at p = 1.0
    pw = al["powers"]
    assert pw["T_order_in_ptm"] == 8 and pw["T_pow32_is_identity"] and abs(pw["sigma2_rotation_angle_over_pi"] - 0.6) < 1e-9
    assert abs(pw["sigma2_pow32_m2"] - 0.90097) < 1e-5 and pw["sigma2_m2_by_power"]["32"] == pw["sigma2_m2_by_power"]["2"] == pw["sigma2_m2_by_power"]["8"] == 0.901
    sw = d["module3_quantum_advantage_barrier"]["magic_injection_sweep"]
    assert abs(sw[-1]["clifford_plus_Fib_magic_m2"] - 0.90097) < 1e-5 and sw[-1]["clifford_plus_T_magic_m2"] == 0.0 and sw[-2]["clifford_plus_Fib_magic_m2"] < 0.79
    assert 0.9 < al["snap_vs_m2_haar"]["spearman"] < 0.99 and al["snap_vs_m2_haar"]["snap_err_range_at_m2_0.9_1.1"][1] - al["snap_vs_m2_haar"]["snap_err_range_at_m2_0.9_1.1"][0] > 0.1
    print("[E735] T has order 8, sigma_2 order 10: the p=1.0 circuits are T^32=I and sigma_2^32=sigma_2^2 (0.901 bits); snap error is rank-correlated with M2 (0.968), not a function of it")

    # E736/E737: timing and typed numbers
    for k, lo, hi in (("q1", "Q1_CLIFFORD_B3", None), ("q2", "Q2_ENTANGLING_B15", None)):
        runs = cp["engine"][k]
        assert len(runs) == 7 and all(r[lo + "_EXACT_MATCH"] == "1" for r in runs)
    m2s = [float(r["Q2_ENTANGLING_B15_MGATES_S"]) for r in cp["engine"]["q2"]]; m1s = [float(r["Q1_CLIFFORD_B3_MGATES_S"]) for r in cp["engine"]["q1"]]
    sp2 = [float(r["Q2_ENTANGLING_B15_SPEEDUP"]) for r in cp["engine"]["q2"]]; sp1 = [float(r["Q1_CLIFFORD_B3_SPEEDUP"]) for r in cp["engine"]["q1"]]
    assert 245 < min(m2s) and max(m2s) < 262 and 15 < min(sp2) and max(sp2) < 17.1 and 3 < min(sp1) and max(sp1) < 4.2 and 670 < min(m1s) and 1050 < sorted(m1s)[1]
    t2 = {l.split("=")[0]: float(l.split("=")[1].split()[0]) for l in cp["table"]["q2"][0][1:]}
    t1 = {l.split("=")[0]: float(l.split("=")[1].split()[0]) for l in cp["table"]["q1"][0][1:]}
    assert "GROUP_STATES=11520" in cp["table"]["q2"][0][0] and "GROUP_STATES=24" in cp["table"]["q1"][0][0]
    assert t2["SPLOOP_20PASS_MGATES_S"] > 300 and t2["TABLE_20PASS_MGATES_S"] > 250 and t1["SPLOOP_20PASS_MGATES_S"] > 1000 and t1["TABLE_20PASS_MGATES_S"] < 460
    assert (q1["speedup"], q2["speedup"], q1["mgates_s"], q2["mgates_s"]) == (7.2805, 114.014, 858.084, 243.723)
    html = (root / "research" / "quantum_crystallographic_explorer.html").read_text()
    assert "pad.t + ph * (1 - v / 114)" in html and "114.0&times; faster than hardware FP32" not in html and "m4.q2.speedup.toFixed(1)" in html
    print("[E736-E737] engine 2Q 250-260M, 1Q ~1,060M after a cold run; 4.0x / 15.3-17.0x vectorized FP32; signed-perm loop 311-322M / 1,100M; table 266-277M / 441M; JSON still holds 7.28x / 114.01x")


def d41_surface_code_decoder_ml_gap_mwpm_margin_timing_lookup_bytes_and_exactness():
    """E738-E746: d=3 net above exact ML, d=5 margin over independent MWPM, scalar-loop ratios, lookup table, bytes, scale multiplies, bit-exact scope."""
    root = ROOT
    sv = json.loads((root / "research" / "cryo_bitnet_qec_data.json").read_text())
    tr = json.loads((root / "errata" / "d41_rerun_train.json").read_text())
    cp = json.loads((root / "errata" / "d41_rerun_cpp.json").read_text())
    src = (root / "research" / "cryo_bitnet_qec_discovery.py").read_text()
    cpp = (root / "research" / "cryo_bitnet_qec_cpu.cpp").read_text()
    assert len(tr) == 12

    # E738: the ML ceiling is exact (recomputed here, no torch needed: the code is rebuilt from the script's own module); the net is above it in every seed and p
    import cryo_bitnet_qec_discovery as D
    code3 = D.build_rotated_css_surface_code(3)
    for row, t in zip(sv["module1_d3_spin_glass_benchmark"], tr["41"]["d3_exact"]):
        assert abs(D.build_exact_ml_d3(code3, row["p"]) - t["ml"]) < 1e-12 and abs(row["exact_spin_glass_ml"] - t["ml"]) < 1e-5
        assert 1.05 < t["mwpm"] / t["ml"] < 1.18
    rel = {s: [(x["bit"] - x["ml"]) / x["ml"] for x in v["d3_exact"]] for s, v in tr.items()}
    assert all(min(r) > 0 for r in rel.values()) and 0.008 < min(rel["41"]) and max(rel["41"]) < 0.0220 and 0.0050 < min(min(r) for r in rel.values()) and max(max(r) for r in rel.values()) < 0.0715
    assert sorted(sum(r) / 10 for r in rel.values()).index(sum(rel["41"]) / 10) == 4
    assert max((x["fp32"] - x["ml"]) / x["ml"] for v in tr.values() for x in v["d3_exact"]) < 0.0011
    assert 142 <= min(x["bit_equals_ml_syndromes"] for v in tr.values() for x in v["d3_exact"]) and max(x["bit_equals_ml_syndromes"] for v in tr.values() for x in v["d3_exact"]) <= 170
    assert "torch.manual_seed(41)" in src and "seed=" not in src.split("def main")[1] and "best-of" not in src.split("def main")[1].lower()
    print("[E738] d=3 exact ML reproduces; the ternary net is 0.9-2.2% above it (seed 41; 0.5-7.1% over 12 seeds), MWPM 6-17% above, FP32 teacher <0.11%; one seed, no best-of")

    # E739: d=5 margin over the independent MWPM
    for a, row in zip(tr["41"]["d5_script_eval"], sv["module2_d5_willow_benchmark"]["sweep"]):
        assert a["mwpm"] == round(row["mwpm"] * 8000) and a["bit"] == round(row["odot_hybrid_158b"] * 8000) and a["fp32_std"] == round(row["fp32_standalone"] * 8000) and a["fp32_hyb"] == round(row["fp32_hybrid"] * 8000)
    assert tr["41"]["d5_script_eval"][0]["mwpm"] == 36 and tr["41"]["d5_script_eval"][0]["bit"] == 30
    wins = [sum(a["bit"] < a["mwpm"] for a in v["d5_script_eval"]) for v in tr.values()]
    assert sum(w == 10 for w in wins) == 7 and sorted(wins)[:5] == [9] * 5
    nz = 0
    for v in tr.values():
        for b in v["d5_big_eval"]:
            assert b["bit"] < b["mwpm"] and b["fp32_std"] < b["bit"] and b["n"] == 100000
            nz += (b["bit_better_only"] - b["mwpm_better_only"]) / math.sqrt(b["bit_better_only"] + b["mwpm_better_only"]) >= 2
    assert nz == 113
    r03 = [v["d5_big_eval"][0]["mwpm"] / v["d5_big_eval"][0]["bit"] for v in tr.values()]
    r21 = [v["d5_big_eval"][9]["mwpm"] / v["d5_big_eval"][9]["bit"] for v in tr.values()]
    assert 1.039 < min(r03) and max(r03) < 1.098 and 1.002 < min(r21) and max(r21) < 1.015
    assert all(v["thr_script_eval"]["bit"] < v["thr_script_eval"]["mwpm"] and v["thr_big_eval"]["bit"] < v["thr_big_eval"]["mwpm"] for v in tr.values())
    assert 1.09 < min(b["mwpm"] / b["fp32_std"] for v in tr.values() for b in v["d5_big_eval"]) and max(b["mwpm"] / b["fp32_std"] for v in tr.values() for b in v["d5_big_eval"]) < 1.59
    assert "(0.04, 0.18)" in src and "(0.04, 0.19)" in src
    print("[E739] d=5 ternary hybrid below Y-blind MWPM at 120/120 points (z>=2 at 113) by 1.04-1.10x at p=0.03 and ~1.00-1.01x at p=0.21; 10/10 on the script stream in 7/12 seeds; FP32 standalone better everywhere; threshold below MWPM in 12/12")

    # E740/E741: timing against vectorized FP32 and a lookup table
    c3, c5, cs = [r["BITNET_NS"] for r in cp["cpp"]["D3"]], [r["BITNET_NS"] for r in cp["cpp"]["D5"]], [r["BITNET_NS"] for r in cp["cpp"]["D5STD"]]
    assert min(c3[1:]) > 185 and max(c3[1:]) < 200 and 880 < min(c5) and max(c5) < 935 and all(r["EXACT_MATCHES"] == 2000 for k in cp["cpp"] for r in cp["cpp"][k])
    assert all(r["FP32_NS"] < r["BITNET_NS"] for r in cp["cpp"]["D3"]) and all(1.3 < r["FP32_NS"] / r["BITNET_NS"] < 1.7 for r in cp["cpp"]["D5"])
    assert all(3.4 < r["FP32_NS"] / b < 4.0 for r, b in zip(cp["cpp"]["D5STD"], [x["BITNET_NS"] for x in cp["cpp"]["D5"]]))
    m4 = sv["module4_cpp17_1m_cycles"]
    assert abs(m4["d5_speedup_vs_standalone_fp32"] - 22.39) < 0.01 and m4["d5_standalone_fp32_ns"] > 19000 and 190 < m4["d3"]["bitnet_ns"] < 195 and 890 < m4["d5_odot"]["bitnet_ns"] < 900
    lut3 = [float(r["lut3_ns"]) for r in cp["lut"]]; lut5 = [float(r["lut5_ns"]) for r in cp["lut"]]
    assert max(lut3) < 1.0 and min(c3[1:]) / max(lut3[2:]) > 500 and max(lut5) < 5 and max(lut5[2:]) / min(c5) < 0.005
    print("[E740/E741] engine 192-194 ns (d=3, 0.88x FP32 vectorized) and 898-923 ns (d=5, 1.5x same shape, 3.7-3.9x standalone); 22.39x is the scalar loop of the larger net; a 64 B table decides in 0.2-0.7 ns")

    # E742/E743/E744: bytes, multiplies, what the 2,000 compares
    l3, l5 = cp["layers"]["d3"], cp["layers"]["d5"]
    w3 = sum(l["in_dim"] * l["out_dim"] for l in l3); w5 = sum(l["in_dim"] * l["out_dim"] for l in l5)
    n3 = sum(l["out_dim"] for l in l3); n5 = sum(l["out_dim"] for l in l5)
    assert (w3, w5, n3, n5) == (4864, 36608, 132, 388) and (w3 + 3) // 4 + 12 == m4["d3"]["total_cryo_bytes"] == 1228 and (w5 + 3) // 4 + 512 + 12 == m4["d5_odot"]["total_cryo_bytes"] == 9676
    assert 1228 + 4 * n3 + 4 * len(l3) == 1768 and 9676 + 4 * n5 + 4 * len(l5) == 11244 and round(316416 / 9676, 1) == 32.7 and round(146944 / 9676, 1) == 15.2
    assert "(static_cast<int32_t>(tmp_acc[i]) * M + B[i]) >> 16" in cpp and "total_cryo_bytes = neural_packed_bytes + (use_crystal_base ? 512 : 0) + 12" in cpp
    assert "int idx = c % n_verify;" in cpp and m4["d3"]["n_verify"] == 2000 and m4["d3"]["bench_cycles"] // 2000 == 500 and "predict_exact_integer_bitnet" in src and "y_ref = base_cls ^ delta" in src
    print("[E742-E744] 1,228 / 9,676 B omit int32 biases and scales (1,768 / 11,244 B); 32.7x is a different net (15.2x same shape); 132 / 388 scale multiplies per cycle; 2,000 syndromes repeated 500x and compared with a numpy copy")

    # E745/E746: typed numbers and the correction text
    app = (root / "app.js").read_text(); card = app.split("\n    {\n      id: '41',")[1].split("\n    {\n      id: '42',")[0]
    assert "E738-E746" in card and "22.4× vs FP32" not in card and "Matches Exact Spin-Glass ML'" not in card and "898–923" in card
    assert "ERRATA E738&ndash;E746" in (root / "research" / "cryo_bitnet_qec_explorer.html").read_text() and "ERRATA.md E738-E746" in src
    print("[E745/E746] one seed (41) reproduces the saved counts; the card, explorer and script carry the correction")


def d42_f4_theorem_trace_obstruction_snap_without_regulariser_engine_quantiser_and_sinkhorn():
    """E747-E756: the F4 theorem equals the brute-force symmetry group, trace argument and SL(2,3) in B4+, snap at lambda=0, engine vs FP32 / table, D4 quantiser, Sinkhorn, 4,784x."""
    import itertools
    root = ROOT
    sv = json.loads((root / "research" / "optima_24cell_ot_data.json").read_text())
    al = json.loads((root / "errata" / "d42_rerun_algebra.json").read_text())
    tr = json.loads((root / "errata" / "d42_rerun_train.json").read_text())
    sk = json.loads((root / "errata" / "d42_rerun_sink.json").read_text())
    cp = json.loads((root / "errata" / "d42_rerun_cpp.json").read_text())
    src = (root / "research" / "optima_24cell_ot_discovery.py").read_text()
    cpp = (root / "research" / "optima_24cell_ot_cpu.cpp").read_text()
    assert len(tr["rows"]) == 12

    # E747: rebuild the symmetry group of the 24-cell by brute force here and compare with 384 + 768
    v16 = [np.eye(4)[i] * s_ for i in range(4) for s_ in (-1, 1)]
    V = np.stack(v16 + [np.array(v) * .5 for v in itertools.product((-1, 1), repeat=4)])
    Vset = {tuple(np.round(v * 2).astype(int)) for v in V}
    ortho = [[j for j in range(24) if abs(V[i] @ V[j]) < 1e-12] for i in range(24)]
    sym = set()
    for i0 in range(24):
        for i1 in ortho[i0]:
            for i2 in ortho[i0]:
                if i2 not in ortho[i1]:
                    continue
                for i3 in ortho[i0]:
                    if i3 in ortho[i1] and i3 in ortho[i2]:
                        M = np.stack([V[i0], V[i1], V[i2], V[i3]], axis=1)
                        if {tuple(np.round((M @ v) * 2).astype(int)) for v in V} == Vset:
                            sym.add(tuple(np.round(M * 2).astype(int).ravel()))
    pm = []
    for perm in itertools.permutations(range(4)):
        for sg in itertools.product((-1, 1), repeat=4):
            M = np.zeros((4, 4), dtype=int)
            for i in range(4):
                M[i, perm[i]] = 2 * sg[i]
            pm.append(tuple(M.ravel()))
    hd = []
    for rows in itertools.product(itertools.product((-1, 1), repeat=4), repeat=4):
        M = np.array(rows)
        if (M @ M.T == 4 * np.eye(4, dtype=int)).all():
            hd.append(tuple(M.ravel()))
    assert len(pm) == 384 and len(hd) == 768 and sym == set(pm) | set(hd) and len(sym) == 1152
    assert al["sym_group_order"] == 1152 and al["sym_equals_B4_union_Hadamard"] and 1.0 < al["random_O4_s4_range"][0] and al["random_O4_s4_range"][1] < 4.0 and al["random_O4_exact_zero"] == 0 and al["random_O4_min_L24"] > 0.05
    assert sv["module1_24cell_bimodal_quartimax"]["max_l24_across_f4"] == 0.0 and "l24_b4 = [lq * (3.0 - lq)" in src
    print("[E747] L24 = 0 on O(4) exactly on the 384 + 768 matrices = the brute-force symmetry group of the 24-cell (1,152); the script only enumerates the two sets; elementary (sum of fourth powers in [1, 4])")

    # E748: anti-Quartimax and the 'duality'
    st = al["starts_300"]
    assert st["aq_in_hadamard"] == 300 and st["aq_lq_min"] > 2.99999 and st["l24_in_F4"] == 217 and st["l24_final_max"] < 1e-3 and al["hadamard_maps_16cell_to_tesseract_err"] == 0.0
    assert "M_aq_f4 = snap_to_f4(M_aq" in src
    print("[E748] anti-Quartimax reaches L_Q = 3 from 300 of 300 starts; the 0.00 duality error is measured after snapping to F4 and holds for any +-1/2 matrix; L24 descent reaches F4 from 217 of 300 starts")

    # E749: trace argument; SL(2,3) inside B4+
    assert al["b4plus_order3_traces"] == [1] and al["b4_order3_traces_all_B4"] == [1] and sv["module1_24cell_bimodal_quartimax"]["hurwitz_omega_trace"] == -2 and "Tr in {-1, +1}" in src
    sl = al["SL23_in_B4plus"]
    assert sl["order"] == 24 and sl["in_B4plus"] and sl["element_orders"] == al["left_mult_2T"]["element_orders"] == {"1": 1, "2": 1, "3": 8, "4": 6, "6": 8} and sl["trace_of_order3"] == [1] and al["left_mult_2T"]["in_B4plus"] == 8
    print("[E749] every order-3 signed permutation has trace +1, the quaternion representation -2; the abstract SL(2,3) embeds in B4+ (order 24, same element orders)")

    # E750: snap at lambda = 0 and with each term
    for k, n in (("fp32", 12), ("b4", 12), ("f4", 10)):
        assert sum(r[k]["hom_f4"] == 0.0 for r in tr["rows"]) == n and sum(r[k]["f4_acc"]["100000"] == 100.0 for r in tr["rows"]) == n
    bad = [(r["seed"], r["f4"]["hom_f4"], r["f4"]["f4_acc"]["100000"]) for r in tr["rows"] if r["f4"]["hom_f4"] != 0.0]
    assert bad == [(8, 0.5, 6.25), (10, 1.0, 9.38)]
    assert all(r["fp32"]["hom_b4"] == 0.5 and r["b4"]["hom_b4"] == 0.5 for r in tr["rows"])
    f32 = [r["fp32"]["fp32_acc"]["100000"] for r in tr["rows"]]
    assert sum(a == 0.0 for a in f32) == 10 and sorted(f32)[-2:] == [15.62, 21.88] and sum(r["fp32"]["fp32_acc"]["1000"] == 0.0 for r in tr["rows"]) == 2
    assert all(tr["seed42_matches_saved"].values()) and sv["module2_neural_2t_f4_synthesis"]["fp32_lam0"]["f4_acc"]["100000"] == 100.0
    assert "for s in [42, 7, 19]:" in src and "if cand[\"hom_f4\"] == 0.0 and cand[\"f4_acc\"][\"100000\"] == 100.0:" in src
    print("[E750] the dyadic F4 snap lands in 12/12 seeds at lambda = 0, 12/12 with the B4 term, 10/12 with the Bimodal term; FP32 unsnapped 0.0% at 100K in 10/12 (15.6 and 21.9 otherwise); seed 42 reproduces the saved JSON exactly")

    # E751/E752: bytes, engine vs FP32 / table / scalar integer
    assert "int packed_bytes = G * 4;" in cpp and sv["module4_cpp17_10m_f4_and_d4_vq"]["f4_24cell_packed_bytes"] == 16
    eng, ben = cp["engine"], cp["bench"]
    assert len(eng) == len(ben) == 7 and all(e["F4_24CELL_EXACT_MATCH"] == 1.0 and e["rc"] == 0 for e in eng)
    assert 100 < min(e["F4_24CELL_MOPS_S"] for e in eng) and max(e["F4_24CELL_MOPS_S"] for e in eng) < 110 and abs(sv["module4_cpp17_10m_f4_and_d4_vq"]["f4_24cell_mops_s"] - 102.741) < 1e-3
    assert all(0.40 < e["F4_24CELL_SPEEDUP"] < 0.44 for e in eng) and sv["module4_cpp17_10m_f4_and_d4_vq"]["f4_24cell_speedup"] == 0.3106
    assert all(b["GROUP_ORDER"] == 24 and b["TABLE_MATCHES_SCALAR"] == 1 for b in ben) and 700 < min(b["TABLE_MOPS"] for b in ben) and max(b["TABLE_MOPS"] for b in ben) < 745 and 140 < min(b["SCALAR_INT_MOPS"] for b in ben) and max(b["SCALAR_INT_MOPS"] for b in ben) < 160
    print("[E751/E752] 16 B = G*4; engine 102-108M steps/s, exact, 0.41-0.43x the vectorized FP32 loop (saved JSON 0.31x); 24-entry table 710-741M, scalar integer loop 146-158M")

    # E753: D4 quantiser
    assert al["d4_quantiser_matches_bruteforce"] and all(b["D4_BRUTE_MISMATCH"] == 0 for b in ben) and abs(al["d4_exact_G"]["gain_pct"] - 8.076) < 0.001
    assert all(8.04 < g < 8.12 for g in al["d4_mc_5x2M"]["gain_pct"]) and sv["module1_24cell_bimodal_quartimax"]["vq_mse_reduction_pct"] == 8.06
    assert all(5.0 < e["D4_VQ_NS_PER_VEC"] < 6.2 for e in eng) and max(sorted(b["Z4_NS"] for b in ben)[:6]) < 0.75 and "~18% lower quantization MSE" in cpp
    print("[E753] the D4 quantiser is exactly nearest (0 mismatches), 8.076% by theory, 5.2-6.1 ns vs 0.64-0.73 ns for Z4 rounding")

    # E754/E755: Sinkhorn
    assert sk["reproduces_saved"] and sk["argmax_acc_at_every_eps"] == [100.0] and sk["lbirk_eps_0.2_0.1_0.05"] == [5.61009, 0.2465, 0.00052]
    assert abs(sk["saved_ratio"] - 4784.46) < 0.01 and 2.0e4 < sk["highd_200_seeds"]["script_noise_0.15_per_coord"]["median_ratio_d2_over_d32"] < 3.5e4
    lo, hi = sk["highd_200_seeds"]["script_noise_0.15_per_coord"]["p10_p90"]
    assert 4.5e3 < lo < 5.5e3 and 2.4e5 < hi < 2.8e5 and sk["highd_200_seeds"]["matched_total_noise_0.15*sqrt(2/d)"]["median_ratio_d2_over_d32"] > 5e8
    print("[E754/E755] the sweep reproduces and the argmax is optimal at every eps; 4,784x is one draw (median 27,000 over 200 draws, 10-90% 4,900-260,000)")

    # E756: typed numbers and the correction text
    app = (root / "app.js").read_text(); card = app.split("\n    {\n      id: '42',")[1].split("\n    {\n      id: '43',")[0]
    assert "E747-E756" in card and "4,784x is one random draw" in card and "4.81 ns/vec (2.00×" not in card and "100.0% @ 10M Steps" not in card
    assert "ERRATA E747&ndash;E756" in (root / "research" / "optima_24cell_ot_explorer.html").read_text() and "ERRATA.md E747-E756" in src
    print("[E756] the card, explorer and script carry the correction")


def d43_spacetime_decoder_y_blind_baseline_crossing_of_two_decoders_wormhole_scope_timing_and_bytes():
    """E757-E765: exact weights vs NetworkX, the Y-blind baseline, 12/12 in 12 seeds, the thresholds as crossings, the Y-Wormhole alone, block timing, 7.3-8.0x, bytes."""
    root = ROOT
    sv = json.loads((root / "research" / "cryo_spacetime_qec_data.json").read_text())
    ex = json.loads((root / "errata" / "d43_rerun_exact.json").read_text())
    tr = json.loads((root / "errata" / "d43_rerun_train.json").read_text())
    mw = json.loads((root / "errata" / "d43_rerun_mwpm.json").read_text())
    cp = json.loads((root / "errata" / "d43_rerun_cpp.json").read_text())
    src = (root / "research" / "cryo_spacetime_qec_discovery.py").read_text()
    cpp = (root / "research" / "cryo_spacetime_qec_cpu.cpp").read_text()
    hpp = (root / "research" / "cryo_spacetime_qec_mwpm.hpp").read_text()

    # E757: exact weights, both sectors; the script's check is the Z sector and the weight only
    assert sum(v[0] for v in ex.values()) == sum(v[1] for v in ex.values()) == 5000 and len(ex) == 12 and ex["d5_p0.025_Z"][:2] == [1000, 1000]
    assert "nx_w == int(res[\"wZ1\"][s])" in src and "w_space: int = 11, w_time: int = 10" in src and "solve_mwpm3d_sector(T, z_ids, kz, true)" in src
    print("[E757] C++ matching weight equals NetworkX's in 5,000 of 5,000 shots (both sectors, 3 noise levels, d = 3, 5); the script's check is one sector and the weight of the Y-blind two-sector matching")

    # E758: the networks beat the Y-blind MWPM at 12/12 levels in 12/12 seeds (paired z), ratios
    assert len(tr) == 12 and sorted(map(int, tr)) == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 43]
    zz = lambda b, c: (b - c) / math.sqrt(b + c) if b + c else 0.0
    PS = [r["p"] for r in tr["43"]["big100k"]]
    assert len(PS) == 12
    tot3 = tot5 = 0
    for k in tr:
        rows = tr[k]["big100k"]
        assert all(r["d3_st"] < r["d3_mw"] and r["d5_st"] < r["d5_mw"] for r in rows)
        tot3 += sum(zz(r["d3_st_vs_mw"][4], r["d3_st_vs_mw"][3]) >= 2 for r in rows)
        tot5 += sum(zz(r["d5_st_vs_mw"][4], r["d5_st_vs_mw"][3]) >= 2 for r in rows)
    assert tot3 == 144 and tot5 == 142
    yw_wins = [sum(r["d5_st"] < r["d5_yw"] for r in tr[k]["big100k"]) for k in tr]
    assert sorted(yw_wins) == [11, 11] + [12] * 10
    sw, r43 = sv["sweep"], tr["43"]["script30k"]
    for a, b in zip(r43, sw):
        n = a["n"]
        assert n == 30000 and all(abs(a[k] / n - b[kk]) < 5e-7 for k, kk in (("d3_mw", "d3_mwpm"), ("d3_yw", "d3_yw"), ("d3_st", "d3_stream"), ("d5_mw", "d5_mwpm"), ("d5_yw", "d5_yw"), ("d5_st", "d5_stream")))
    rat = [[r["d5_mw"] / r["d5_st"] for r in tr[k]["big100k"] if r["p"] == 0.01][0] for k in tr]
    assert 1.4 < min(rat) and max(rat) < 2.1 and 1.7 < sum(rat) / 12 < 1.85 and abs(sw[1]["d5_mwpm"] / sw[1]["d5_stream"] - 1.8947) < 1e-3
    print("[E758] seed 43 reproduces the saved sweep; the d = 3 stream and the d = 5 hybrid beat the Y-blind MWPM at 12/12 points in 12/12 seeds (z >= 2 at 144 and 142 of 144); the 1.89x at p = 1% is one draw (mean 1.79x)")

    # E759: the Y-Wormhole alone is worse than plain MWPM at low p
    d3_better = [sum(r["d3_yw"] < r["d3_mw"] for r in tr[k]["big100k"]) for k in tr]
    d5_better = [sum(r["d5_yw"] < r["d5_mw"] for r in tr[k]["big100k"]) for k in tr]
    assert 5 <= min(d3_better) and max(d3_better) <= 6 and 10 <= min(d5_better) and max(d5_better) <= 11
    lo = [r for r in tr["43"]["big100k"] if r["p"] == 0.005][0]
    assert lo["d3_yw"] > 2 * lo["d3_mw"] and lo["d5_yw"] > lo["d5_mw"]
    assert "lifts 3D matching\n       strictly above independent 3D MWPM across the full noise sweep" in src and "x_stabs = [[(c, d - 1 - r) for (r, c) in qs] for qs in z_stabs]" in src
    print("[E759] the Y-Wormhole alone has more errors than plain MWPM at 6-7 of 12 points at d = 3 in every seed and is worse at p = 0.5% at d = 5; the 90 degree automorphism is the construction of x_stabs")

    # E760: thresholds as crossings, the Y-Wormhole's is higher
    def cross(ps, a, b):
        for i in range(len(ps) - 1):
            d0, d1 = a[i] - b[i], a[i + 1] - b[i + 1]
            if d0 >= 0 and d1 <= 0 and d0 - d1 > 1e-12:
                return ps[i] + d0 / (d0 - d1) * (ps[i + 1] - ps[i])
    th = {"mw": [], "yw": [], "st": []}
    for k in tr:
        rows = tr[k]["big100k"]
        g = lambda key: [r[key] / r["n"] for r in rows]
        th["mw"].append(cross(PS, g("d3_mw"), g("d5_mw")))
        th["yw"].append(cross(PS, g("d3_yw"), g("d5_yw")))
        th["st"].append(cross(PS, g("d3_st"), g("d5_st")))
    assert all(v is not None for t in th.values() for v in t)
    assert 0.0303 < min(th["mw"]) and max(th["mw"]) < 0.0315 and 0.0352 < min(th["st"]) and max(th["st"]) < 0.0369 and 0.0385 < min(th["yw"]) and max(th["yw"]) < 0.0407
    assert all(a < b for a, b in zip(th["st"], th["yw"])) and all(a > b for a, b in zip(th["st"], th["mw"]))
    pr = lambda p, T: 0.5 * (1 - (1 - 2 * p) ** (1 / T))
    rnd = [cross(PS, [pr(r["d3_st"] / r["n"], 3) for r in tr[k]["big100k"]], [pr(r["d5_st"] / r["n"], 5) for r in tr[k]["big100k"]]) for k in tr]
    assert sum(v is None for v in rnd) == 3
    assert sv["thresholds"]["cum_mwpm"] == 0.03098 and sv["thresholds"]["cum_stream"] == 0.03606 and sv["thresholds"]["cum_yw"] == 0.03868 > sv["thresholds"]["cum_stream"]
    m = [r["p"] for r in mw]
    mc = cross(m, [r["d3_mw"] / r["n"] for r in mw], [r["d5_mw"] / r["n"] for r in mw])
    yc = cross(m, [r["d3_yw"] / r["n"] for r in mw], [r["d5_yw"] / r["n"] for r in mw])
    assert abs(mc - 0.0312) < 5e-4 and abs(yc - 0.0394) < 5e-4 and all(r["n"] == 300000 for r in mw)
    print("[E760] crossings over 12 seeds: MWPM 3.04-3.14%, stream 3.53-3.68% (above MWPM in 12/12), the Y-Wormhole alone 3.86-4.06% (above the stream in 12/12); per-round stream has no crossing below 6% in 3 seeds; 300K shots: 3.12% / 3.94%")

    # E761/E762: timing, block structure, plain MWPM, vectorized FP32
    runs = cp["runs"]
    assert len(runs) == 7 and all(r["exact"] == [2000, 2000, 2000, 2000] for r in runs)
    assert 150 < min(r["d3_ns_round"] for r in runs) and max(r["d3_ns_round"] for r in runs) < 185 and 895 < min(r["d5_ns_round"] for r in runs) and max(r["d5_ns_round"] for r in runs) < 915
    assert 225 < min(r["mwpm5_ns_round"] for r in runs) and max(r["mwpm5_ns_round"] for r in runs) < 240 and all(r["mwpm5_ns_round"] * 3.5 < r["d5_ns_round"] for r in runs)
    assert 7.2 < min(r["speedup_d5"] for r in runs) and max(r["speedup_d5"] for r in runs) < 8.1 and 6600 < min(r["fp32_ns_round"] for r in runs)
    assert "blk % n_t5" in cpp and "D5_BLOCKS * 5" in cpp and "solve_mwpm3d_sector(T5, z_ids, kz, true)" in cpp.split("for (int t = 0; t < 5; ++t) {", 3)[-1] and "fp.init();" in cpp and "uint32_t s = 434343u;" in cpp
    assert sv["cpp_benchmark"]["fp32_ns_round"] == 45166.51 and sv["cpp_benchmark"]["speedup_d5_vs_fp32"] == 51.49 and sv["cpp_benchmark"]["d5_ns_round"] == 877.19
    bl = cp["bench_lines"]
    assert len(bl) == 10 and all("FP32 NEON gemv" in l for l in bl)
    print("[E761/E762] d = 3 155-180 ns and d = 5 900-912 ns (seven runs, exact), plain MWPM 232-237 ns, one matching per 5-round block; the vectorized FP32 loop of the larger net is 6.6-7.3 us (7.3-8.0x); the 45,166 ns / 51.49x is the scalar loop with random weights")

    # E763/E764: bytes and the exactness reference
    b = sv["cpp_benchmark"]
    assert b["d5_ring_bytes"] == 5712 == 64 * 144 // 4 + 64 * 64 // 4 + 64 * 96 // 4 + 64 * 4 // 4 + (64 + 64 + 64 + 4) * 4 and b["d3_bytes"] == 5980 == 96 * 128 // 4 + 128 * 64 // 4 + 64 + (128 + 64 + 4) * 4 + 12
    assert b["d5_crystal_bytes"] == 22085 == 2 * 60 * 61 + 2 * 60 * 61 * 2 + 125 and b["d5_total_bytes"] == 5712 + 22085 + 12
    assert "uint8_t d0[60][61];" in hpp and "uint8_t next_v[60][61][2];" in hpp and "uint16_t D0[MAX_M][MAX_M], D1[MAX_M][MAX_M];" in hpp
    assert "predict_int_exact" in src and "exp5 = yw5 ^ delta5" in src and "lib.batch_mwpm3d_2pass" in src and "int32_t M = L.mul_q16;" in cpp and "(static_cast<int32_t>(acc[i]) * M + B[i]) >> 16" in cpp
    assert sv["sparsity"] == {"d3_ternary_zeros": 0.4105, "d5_ternary_zeros": 0.4207}
    print("[E763/E764] 5,712 B = 4,928 weights + 784 biases, 22,085 B of tables (KiB: 5.58, 21.57, 27.16), scales and solver code not counted, one scale multiply per neuron; the 2,000/2,000 reference is a numpy integer copy and the matching comes from the same header")

    # E765: the card, explorer and script carry the correction
    app = (root / "app.js").read_text()
    card = app.split("\n    {\n      id: '43',")[1].split("\n    {\n      id: '44',")[0]
    assert "E757-E765" in card and "Y-blind" in card and "51.5× vs FP32!" not in card and "12/12 Beat Blossom" not in card and "100% exact 3D Blossom MWPM (1,000/1,000" not in card
    assert "ERRATA E757&ndash;E765" in (root / "research" / "cryo_spacetime_qec_explorer.html").read_text() and "ERRATA.md E757-E765" in src
    print("[E765] the card, explorer and script carry the correction")


def d44_stark_conjectured_query_bound_verifier_takes_queries_from_proof_grinding_assumed_constraint_constants_and_timing():
    """E766-E774: 129 = 43 x log2 8, 0-query proof accepted, a degree-2047 word accepted after grinding, per-query catch rate 0, Haar = degree halving, 26,214x = assumed constants, timings, parity and bytes."""
    root = ROOT
    import random
    import zk_bitnet_stark_discovery as Z

    st = json.loads((root / "errata" / "d44_rerun_static.json").read_text())
    gr = json.loads((root / "errata" / "d44_rerun_grind.json").read_text())
    cp = json.loads((root / "errata" / "d44_rerun_cpp.json").read_text())
    sv = json.loads((root / "research" / "zk_bitnet_stark_data.json").read_text())
    src = (root / "research" / "zk_bitnet_stark_discovery.py").read_text()
    cpp = (root / "research" / "zk_bitnet_stark_cpu.cpp").read_text()

    # E766: 129 = 43 x log2(8); the field has 16-bit challenges; the constant is typed
    b = st["bits"]
    assert b["conjectured_delta_1_minus_rho"] == 129.0 and abs(b["johnson_delta_1_minus_sqrt_rho"] - 64.5) < 1e-9 and 35.6 < b["unique_decoding_delta"] < 35.8
    assert abs(b["challenge_space_bits_per_fold"] - 16) < 1e-9 and abs(b["n_over_field_bits"] - 5) < 1e-3 and Z.P == 65537
    assert "pq_soundness_bits=129" in src and "return 1 + (v % (P - 1))" in src
    print("[E766] 129 = 43 x log2(8) (Johnson radius 64.5, unique decoding 35.7); challenges are 16 bits, N/|F| = 2^-5; the script types 129")

    # E767: the verifier takes n0, blowup, n_rounds and the queries from the proof (live)
    rnd = random.Random(1)
    far = [rnd.randrange(Z.P) for _ in range(2048)]
    assert Z.poly_degree_from_coset(far) == 2047
    fin = [12345] * 8
    roots = [Z.MerkleTree(far).root] + [Z.hashlib.sha256(bytes([i])).digest() for i in range(7)] + [Z.MerkleTree(fin).root]
    fake = dict(n0=2048, blowup=8, n_rounds=8, roots=roots, final_layer=fin, queries=[], wavelet_scales=[])
    assert Z.fri_verify(fake)
    fin2 = [7] * 8
    assert Z.fri_verify(dict(n0=8, blowup=8, n_rounds=0, roots=[Z.MerkleTree(fin2).root], final_layer=fin2, queries=[], wavelet_scales=[]))
    assert Z.fri_verify(Z.fri_prove_with_wavelet_telemetry([0] * 2048, 8, 43))
    assert "for q_steps in pf[\"queries\"]:" in src and "pf[\"n0\"]" in src and "for (size_t q = 0; q < pf.queries.size(); ++q)" in cpp
    assert st["zero_query_fake_proof"]["accepted"] and st["zero_query_fake_proof"]["layer0_degree"] == 2047 and st["n0_8_proof"] and st["all_zero_accept"]
    print("[E767] fri_verify accepts a 0-query proof with a random degree-2047 layer 0, an n0 = 8 proof and the all-zero vector; the query count comes from the proof (Python and C++)")

    # E768: grinding (saved, 6 successes): degree 2047, 43 queries, layer 1 zero
    assert len(gr) == 6 and all(g["accepted"] and g["queries"] == 43 and g["layer0_degree"] == 2047 and g["layer1_is_zero"] for g in gr)
    assert 9000 < min(g["tries"] for g in gr) and max(g["tries"] for g in gr) < 240000 and max(g["seconds"] for g in gr) < 350
    # live: the fold of the construction is zero when the guessed challenge equals the real one (one pair)
    b0, k = 12345, 7
    om = pow(Z.G, (Z.P - 1) // 2048, Z.P)
    x = Z.G * pow(om, k, Z.P) % Z.P
    r = 99
    ek, eh = (x - b0) * r % Z.P, (-(x + b0)) * r % Z.P
    assert ((ek + eh) * Z.INV2 + b0 * ((ek - eh) * Z.INV2 % Z.P) * Z.f_inv(x)) % Z.P == 0
    print("[E768] a degree-2047 word is accepted with all 43 queries after 9,328-233,091 grinding tries (6 of 8 runs, 17-345 s); the construction's fold is zero when the guess equals the challenge")

    # E769: forged proofs: all 43 queries pass, only the final constant rejects; 99.5% never computed
    assert st["honest_accept"] and not st["tamper_accept"] and st["forged_proof_queries_passing"] == [43, 43] and st["forged_final_layer_distinct"] == 8
    assert all(c["sound"] == [100, 100] for c in cp) and src.count("empirical per-query catch rate ~99.5%!") == 1 and "99.5" not in cpp
    print("[E769] the forged proof has 43/43 queries passing and 8 distinct final values; honest 100/100, tamper 100/100 in 7 C++ runs; the 99.5% appears only in the docstring")

    # E770: Haar telemetry = degree halving, same for any random degree-255 polynomial
    rd = st["random_deg255"]
    assert rd["accepted"] and rd["degs"] == rd["saved_degs_honest"] == [s["poly_deg"] for s in sv["engines"]["dyadic_f4_24cell"]["wavelet_honest"]]
    assert rd["detail_nonzero"] == [1.0] * 8 + [0.0] and sv["engines"]["dyadic_f4_24cell"]["wavelet_forged"][-1]["poly_deg"] == 7
    print("[E770] a random degree-255 polynomial gives the saved honest degrees 255..0 and detail fraction 1.0 at every scale")

    # E771: 26,214x is a formula over assumed constants; the proof is a 16x16 cell
    c = st["constraints"]
    assert c["fp32"] == 128 * 128 * 1024 and c["int8"] == 128 * 128 * 32 and c["ternary"] == 640 and abs(c["ratio_fp32"] - 26214.4) < 1e-9
    assert "fp32_per_mac = 1024" in src and "int8_per_mac = 32" in src and "bitnet_per_neuron = 5" in src and sv["engines"]["bitnet_158b"]["width"] == 16 and sv["engines"]["bitnet_158b"]["T"] == 128
    print("[E771] 26,214.4 = 16,777,216/640 with typed 1,024 / 32 / 5 per MAC / MAC / neuron; the proved cell is 16x16, T = 128")

    # E772/E773: timings repeat as ranges, bytes and parity exact
    assert len(cp) == 7 and all(c["root0_match"] and c["rootf_match"] and c["bytes256"] == 241120 for c in cp)
    pr = [c["scale"]["256"]["prove_ms"] for c in cp]
    vf = [c["scale"]["256"]["verify_us"] for c in cp]
    nt = [c["ntt"][1] for c in cp]
    assert 2.2 < min(pr) and max(pr) < 2.4 and 2500 < min(vf) and max(vf) < 2750 and 430 < min(nt) and max(nt) < 520
    assert st["proof_bytes_formula_T256"] == 241120 == sv["cpp_benchmark"]["cpp_t256_proof_bytes"] and "150-300 us" in src
    assert 20 < st["python_ms"]["quotient_build"] < 40 and sv["cpp_benchmark"]["python_t256_prove_ms"] == 6.28 and sv["cpp_benchmark"]["cpp_speedup_vs_python"] == 2.9
    print("[E772/E773] C++ T = 256 prove 2.26-2.35 ms, verify 2.6 ms, NTT 433-514M butterflies/s in 7 runs; roots, final constant and 241,120 B equal Python's and the formula; docstring 150-300 us vs 2.6 ms")

    # E774: the card, explorer, script carry the correction
    app = (root / "app.js").read_text()
    card = app.split("\n    {\n      id: '44',")[1].split("\n    {\n      id: '45',")[0]
    assert "E766-E774" in card and "26,214× AIR Compression" not in card and "129-Bit PQ Prover" not in card and "100/100 Forged Reject" not in card and "Zero-Knowledge Crystallographic" not in card
    assert "ERRATA E766&ndash;E774" in (root / "research" / "zk_bitnet_stark_explorer.html").read_text() and "ERRATA.md E766-E774" in src
    print("[E774] the card, explorer and script carry the correction")


def d45_hopfield_is_lookup_crt_is_a_counter_snap_lands_in_4_of_12_flow_loses_to_the_clue_timing_and_bytes():
    """E775-E783: exhaustive argmax over a stored table, 12 B CRT = 4 B counter, grid snap 4/12 seeds, flow net worse than snapping its own clue, 11.0x scalar, bytes, typed constants."""
    root = ROOT
    import numpy as np

    full = json.loads((root / "errata" / "d45_rerun_full.json").read_text())
    hx = json.loads((root / "errata" / "d45_rerun_hopx.json").read_text())
    cp = json.loads((root / "errata" / "d45_rerun_cpp.json").read_text())
    sv = json.loads((root / "research" / "crystal_hippocampus_data.json").read_text())
    src = (root / "research" / "crystal_hippocampus_discovery.py").read_text()
    cpp = (root / "research" / "crystal_hippocampus_cpu.cpp").read_text()
    runs = full["runs"]
    r45 = [r for r in runs if r["seed"] == 45][0]

    # seed 45 reproduces the saved JSON (sweep and flow exactly; the grid net up to the L_Q digit)
    assert r45["sweep"] == sv["hopfield_sweep"] and r45["flow"] == sv["flow_matching"]
    assert r45["neural"]["crystal_158b"]["ood_acc"] == sv["entorhinal"]["neural_dead_reckoning"]["crystal_158b"]["ood_acc"]
    assert r45["neural"]["fp32"]["ood_acc"] == sv["entorhinal"]["neural_dead_reckoning"]["fp32"]["ood_acc"]
    # E775: recall is an argmax over a stored table; the readout never beats the lookup; plain L2 nearest neighbour is at least as good
    n4 = [h["N4096"] for h in hx]
    assert all(h["readout_vs_lookup_equal"] >= 0.998 for h in hx)
    assert sum(h["readout_fixes_wrong_argmax"] for h in hx) == 0
    assert min(x["dot_idx"] for x in n4) >= 0.9997 and min(x["l2_idx"] for x in n4) >= 0.9999 and all(8.5 < x["changed"] < 8.8 for x in n4)
    assert min(h["N262144"]["dot_idx"] for h in hx) >= 0.99 and min(h["nc26"] for h in hx) > 0.90 - 0.01 and max(h["nc32"] for h in hx) < 0.72
    assert all(r["sweep"][-1]["classical_acc"] == 0.0 for r in runs) and min(r["sweep"][-1]["tl1_158b_acc"] for r in runs) >= 0.998
    assert min(r["sweep"][-1]["fp32_modern_acc"] for r in runs) >= 0.998 and sv["hopfield_sweep"][-1]["tl1_158b_acc"] == 0.998
    print("[E775] N=4,096: argmax lookup 99.97-100% (4,000 queries x 12 seeds), 8.6-8.7 of 64 coordinates actually change, the readout equals the lookup and never repairs a wrong argmax, L2 nearest neighbour >= 99.99%, N=262,144 >= 99.25%; 99.8% is seed 45 (2 misses in 1,000); classical 0.0%")
    # E776: max|cos| over 256 of 4,096 Gaussian vectors; the ternary patterns reach 0.60-0.66
    assert "sample_m = min(N, 256)" in src and min(h["max_cos_ternary_all"] for h in hx) > 0.60 and sv["hopfield_sweep"][-1]["max_sphere_cos"] == 0.5562
    assert "diff <= 10" in cpp and "1 << (10 - diff)" in cpp and "1 << max(0, 12 - (s_max - s_i) >> 1)" in cpp
    print("[E776] max|cos| = 0.556 from 256 Gaussian vectors; all 4,096 ternary patterns reach 0.60-0.66; the comment's 12 - gap/2 weights are the code's 10 - gap")
    # E777: timing
    us = lambda k: [r["us"][k] for r in cp["runs"]]
    assert len(cp["runs"]) == 7 and all(r["parity"] == [20000, 20000, 20000, 20000] for r in cp["runs"])
    assert 3.2 < min(us("tl1_1000q")) and max(us("tl1_1000q")) < 3.5 and 43 < min(us("fp32_scalar")) and max(us("fp32_scalar")) < 45 and 13.5 < min(us("fp32_fast")) and max(us("fp32_fast")) < 14.2
    assert 6.3 < min(us("plain_1000q")) and max(us("plain_1000q")) < 6.8 and 2.9 < min(us("tl1_1q")) and max(us("tl1_all")) < 3.5
    assert abs(sv["cpp_benchmark"]["hopfield_speedup"] - 11.01) < 1e-9 and sv["cpp_benchmark"]["fp32_us"] == 43.98
    print("[E777, E779] 20,000/20,000 equal (numpy copy, NEON and plain C++ loop); TL1 3.31-3.37 us (1,000 queries; 2.94-2.97 for one repeated query); FP32 scalar 43.5-44.4 (= the 11.0x), vectorized 13.7-14.1 (4.1x), plain scalar int8 loop 6.5-6.7 us (1.9-2.0x)")
    # E778: bytes
    assert all(r["bytes"] == [65536, 262144, 1048576] for r in cp["runs"]) and "std::vector<int8_t> pats_row" in cpp and "const int8_t* __restrict__ p = &pats_row" in cpp
    assert 51_900 < 262144 * math.log2(3) / 8 < 51_950
    print("[E778] 65,536 B is the 2-bit packed scoring table; the readout also reads the 262,144 B int8 table (4x, not 16x, smaller than FP32's 1,048,576 B); ternary entropy 51.9 KB")
    # E779/E780: CRT
    c = [r["crt"] for r in cp["runs"]]
    assert all(x["agree"] == 1 for x in c) and 369 < min(x["b12"] for x in c) and max(x["b12"] for x in c) < 372 and min(x["b4"] for x in c) > 1099 and min(x["b8"] for x in c) > 4200
    assert len({(x % 7, x % 11, x % 13) for x in range(1001)}) == 1001 and 7 * 11 * 13 == 1001
    assert "crt_unique_cells=1001 * 1001, crt_state_bytes=12" in src and "g_d4 = 0.076603" in src and "ratio_d4_z4=2.0" in src
    print("[E780] CRT 369.7-371.2M steps/s (exact); the same residues from a 4-byte (u,v) mod 1001 counter at 1,099-1,108M/s and an int32 pair at 4,208-4,435M/s; cells, bytes and G(D4) are typed constants")
    # E781: grid net snap
    ok = [r["seed"] for r in runs if r["neural"]["crystal_158b"]["ood_acc"]["100000"] == 1.0]
    bad = [r["neural"]["crystal_158b"]["ood_acc"]["100000"] for r in runs if r["neural"]["crystal_158b"]["ood_acc"]["100000"] < 1.0]
    assert ok == [45, 47, 51, 56] and len(bad) == 7 and 0.11 < min(bad) and max(bad) < 0.20 and full["crash_seeds"] == [52] and len(runs) == 11
    assert 'assert np.allclose(Ms_eval[g] @ Ms_eval[g].T, np.eye(m_mod)), f"Snap {g} non-orthogonal!"' in src
    assert all(r["neural"]["fp32"]["ood_acc"]["100000"] < 0.25 for r in runs) and max(r["neural"]["fp32"]["ood_acc"]["10000"] for r in runs) > 0.8
    print("[E781] grid net: the snap lands (100% to T=100,000) in 4 of 12 seeds (45, 47, 51, 56), 7 give 12.5-19.5% (chance 14%), 1 (seed 52) trips the script's own orthogonality assert")
    # E782: flow
    f1 = [r["flow"][0]["odot_snap_acc"] for r in runs]; b = [r["base"]["acc"] for r in runs]
    assert min(f1) >= 0.99 and max(f1) < 0.997 and min(b) > 0.998 and all(x < y for x, y in zip(f1, b))
    assert all(r["base"]["mse"] < r["flow"][0]["odot_snap_mse"] for r in runs) and all(r["base"]["mse_raw"] < r["flow"][0]["fp32_ode_mse"] for r in runs)
    assert sv["flow_matching"][0]["odot_snap_acc"] == 0.996 and abs(sv["flow_matching"][0]["fp32_ode_mse"] / sv["flow_matching"][0]["odot_snap_mse"] - 14.44) < 0.01
    print("[E782] flow net at NFE=1 99.18-99.67% vs 99.83-99.92% for snapping the noisy clue to the nearest landmark (11 of 11 seeds); its raw MSE 0.033-0.039 is worse than the clue's 0.025-0.026; 14.4x = unsnapped ODE MSE / snapped MSE")
    # E783: A2 Monte Carlo and docstring
    pk = sv["entorhinal"]["packing"]
    assert abs((pk["g2_a2_mc"] / pk["g2_z2_mc"] - 1) * 100 + 3.30) < 0.01 and pk["mse_drop_d4_pct"] == 8.08 and "-8.06% MSE" in src
    print("[E783] A2 Monte Carlo is -3.30% against the quoted -3.77% (theory); D4 -8.08% against the docstring's -8.06%")


def d46_chern_baseline_is_unwrapped_template_matching_beats_net_sle_schramm_cherry_pick_gff_slope_timing_and_bytes():
    """E784-E792: the 45.6-point gain is over an unwrapped sum; wrapped sum, nearest-library map; Schramm +-0.0002 is two of five rows; Aztec exact; GFF slope; timing; bytes."""
    root = ROOT
    import numpy as np

    ch = json.loads((root / "errata" / "d46_rerun_chern.json").read_text())
    cl = json.loads((root / "errata" / "d46_rerun_clean.json").read_text())
    az = json.loads((root / "errata" / "d46_rerun_aztec.json").read_text())
    cp = json.loads((root / "errata" / "d46_rerun_cpp.json").read_text())
    sv = json.loads((root / "research" / "topo_chern_arctic_data.json").read_text())
    src = (root / "research" / "topo_chern_arctic_discovery.py").read_text()
    cpp = (root / "research" / "topo_chern_arctic_cpu.cpp").read_text()
    runs = ch["runs"]
    assert [r["seed"] for r in runs] == list(range(46, 58))
    # seed 46 reproduces the saved sweep
    assert [(a["naive_acc"], a["tl1_acc"]) for a in runs[0]["sweep"]] == [(a["naive_acc"], a["tl1_acc"]) for a in sv["chern_disorder_sweep"]]
    # E784: the spikes are added after the flux is wrapped, to a baseline that does not wrap
    assert "F_noisy + v_sign * (2.0 * math.pi)" in src and "physical Wilson plaquette arg(W) wraps into (-pi, pi]" in src and "np.sum(F_meas, axis=1) / (2.0 * math.pi)" in src
    def gap(f):
        return ([min(f(r["sweep"][i]) for r in runs) * 100 for i in range(8)], [max(f(r["sweep"][i]) for r in runs) * 100 for i in range(8)])
    lo, hi = gap(lambda x: x["wrapped_acc"] - x["naive_acc"])
    assert lo[2] > 40 and hi[2] < 46 and max(x["gain_pts"] for r in runs for x in r["sweep"]) < 47.6 and min(max(x["gain_pts"] for x in r["sweep"]) for r in runs) > 45.0
    lo, hi = gap(lambda x: x["tl1_acc"] - x["wrapped_div_acc"])
    assert -0.7 < lo[1] and hi[1] < -0.1 and -0.2 < lo[2] and hi[2] < 0.8 and 3.7 < lo[3] and hi[3] < 7.3 and 8.0 < lo[4] and hi[4] < 10.6 and 5.9 < lo[5] and 3.2 < lo[6] and hi[7] < 4.3
    assert max(hi) < 10.6 and all(r["sweep"][0]["tl1_acc"] == r["sweep"][0]["naive_acc"] == r["sweep"][0]["wrapped_div_acc"] == 1.0 for r in runs)
    assert all(0.44 < t["thr"] < 0.55 for t in ch["thr"])
    print("[E784] the 45.6 points are over an unwrapped sum (45.1-47.5 over 12 seeds); wrapping alone gives +43 points at sigma = 0.08; against the wrapped sum the net is -0.6..-0.2 / -0.1..+0.7 points at sigma 0.04 / 0.08 and at most +10.5 (sigma 0.22)")
    # E785: nearest clean-library map beats the net at every noisy level, 84 of 84
    nn = ch["nn"]
    assert all(nn[k]["nn_all"][i] > runs[k]["sweep"][i]["tl1_acc"] for i in range(2, 8) for k in range(12)) and all(nn[k]["nn_masked"][i] >= runs[k]["sweep"][i]["tl1_acc"] for i in range(1, 8) for k in range(12))
    assert min(nn[k]["nn_masked"][2] for k in range(12)) >= 0.9992 and max(runs[k]["sweep"][2]["tl1_acc"] for k in range(12)) < 0.984
    print("[E785] nearest of the 90 clean maps (no learning): 99.9-100% at sigma 0.08 against the net's 97.6-98.3%, 79.8-81.6% against 67.0-69.3% at sigma 0.32; the net is below it at 84 of 84 (level, seed) pairs")
    # E786: timing
    ns = lambda k: [r["ns"][k] for r in cp["runs"]]
    assert len(cp["runs"]) == 7 and all(r["parity"]["tl1"] == r["parity"]["plain"] == r["parity"]["n"] == 20000 for r in cp["runs"]) and all(r["parity"]["fp32scalar"] == 19937 for r in cp["runs"])
    assert 505 < min(ns("tl1_all")) and max(ns("tl1_all")) < 520 and 450 < min(ns("tl1_2000")) and max(ns("tl1_2000")) < 485 and 340 < min(ns("tl1_1")) and max(ns("tl1_1")) < 355
    assert 5200 < min(ns("fp32_scalar")) and max(ns("fp32_scalar")) < 5300 and 575 < min(ns("fp32_fast")) and max(ns("fp32_fast")) < 700 and 11600 < min(ns("plain_int8")) and max(ns("plain_int8")) < 11900
    assert abs(sv["cpp_benchmark"]["tl1_ns"] - 526.54) < 1e-9 and sv["cpp_benchmark"]["chern_speedup"] == 10.11
    print("[E786] 20,000/20,000 equal (numpy copy, NEON, plain C++ loop); TL1 511-514 ns (456-479 over 2,000 maps, 342-351 for one repeated map); FP32 scalar 5.25-5.28 us (the 10.1x), vectorized 579-697 ns (1.13-1.36x); a plain scalar int8 loop 11.6-11.8 us; the float copy of the net agrees on 19,937 of 20,000")
    # E787: bytes
    b = cp["runs"][0]["bytes"]
    assert b == dict(l1=4096, l2=1024, head=48, biases=524, counted=5692, int8_weights=20672) and sv["cpp_benchmark"]["tl1_bytes"] == 5692 and sv["cpp_benchmark"]["fp32_bytes"] == 83212 and abs(83212 / 5692 - 14.62) < 0.01
    assert (256 * 64 + 64 * 64 + 64 * 3 + 131) * 4 == 83212 and abs(sv["chern_ternary_sparsity"] - 0.3826) < 1e-9
    print("[E787] 5,692 B = 4,096 + 1,024 + 48 + 524 biases (omits the three 4-byte multipliers); the 83,212 B 'FP32' is the same ternary net in float, int8 weights 20,672 B (3.6x)")
    # E788: Schramm
    ex = {k["kappa"]: k["schramm_exact"] for k in cl[0]["sle"]}
    dev = {kk: [abs(r["sle"][i]["schramm_emp"] - r["sle"][i]["schramm_exact"]) for r in cl] for i, kk in enumerate(ex)}
    s0 = [abs(k["schramm_emp"] - k["schramm_exact"]) for k in sv["sle_scaling"]]
    assert s0[0] < 0.00021 and s0[4] < 0.00021 and min(s0[1:4]) > 0.012
    assert max(dev[3.0]) > 0.02 and max(dev[4.0]) > 0.035 and min(dev[3.0]) > 0.015 and min(dev[4.0]) > 0.012
    assert all(0.4978 <= r["ginibre"]["mean_r2"] <= 0.505 for r in cl) and sv["ginibre"]["mean_r2"] == 0.5029
    assert all(k["loewner_emp_dim"] < k["beffara_exact"] - 0.09 for k in sv["sle_scaling"]) and "matching Beffara" in src
    print("[E788] Schramm P_left error 0.0002 only for kappa = 2 and 6; kappa = 8/3, 3, 4 are off by 0.013, 0.022, 0.019 (all six seeds: kappa 3 by 0.015-0.025, kappa 4 by 0.012-0.038); box dimensions 1.15-1.27 against Beffara's 1.25-1.75; Ginibre E|z|^2 0.498-0.505")
    # E789: SSH
    lo = [min(r["ssh"][i]["edge_6site_loc"] for r in cl) for i in range(5)]; hi = [max(r["ssh"][i]["edge_6site_loc"] for r in cl) for i in range(5)]
    assert lo[0] == hi[0] == 0.9706 and 0.90 < lo[4] and hi[4] <= 0.9418 and sv["ssh_phononic_disorder"][4]["edge_6site_loc"] == 0.9418
    print("[E789] SSH 6-site edge weight 97.1% -> 90.4-94.2% at W = 0.55 over six disorder draws (saved 94.2% is the highest); no trivial-phase control in the script")
    # E790: Aztec sampler exact; GFF
    for c in az["counts"]:
        assert c["distinct"] == c["expected"] == 2 ** (c["N"] * (c["N"] + 1) // 2) and c["bad_cells"] == 0 and c["chi2"] < c["dof"] + 5 * (2 * c["dof"]) ** 0.5
    assert all(g["badcov"] == 0 for g in az["gff"]) and len(az["gff"]) == 12
    def fit(c, lo_, hi_):
        dx = np.arange(lo_, hi_ + 1, dtype=float); y = np.array(c[lo_ - 1:hi_]); sl, ic = np.polyfit(np.log(dx), y, 1)
        return sl, 1 - ((y - (ic + sl * np.log(dx))) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    C = np.array([g["cov"] for g in az["gff"]]); per = [fit(c, 1, 20) for c in C]; pooled = fit(C.mean(0), 1, 20)
    assert -0.0518 < pooled[0] < -0.0515 and -0.055 < min(p[0] for p in per) and max(p[0] for p in per) < -0.047 and min(p[1] for p in per) > 0.985
    assert -0.0507 > pooled[0] and abs(pooled[0] / -0.05066 - 1) < 0.03 and abs(sv["cpp_benchmark"]["gff_log_slope"] - (-0.04975)) < 1e-9 and "R_arc = AZ_N / std::sqrt(2.0)" in cpp
    print("[E790] the Propp shuffler is exactly uniform at N = 2, 3, 4 (8, 64, 1,024 tilings, chi2 in range, every Aztec cell covered); N = 64 GFF slope over 12 x 4,000 tilings -0.0517 (2% from Kenyon's -0.05066; per seed -0.047..-0.055, R2 0.987-0.997; saved -0.04975 is one 1,000-tiling draw)")
    # E791: card/typed
    assert "5.7 KB" in src and "~200 ns/map" in src and "N=64, 200 tilings" in src and "25% missing" in src and "0.20 if sigma_flux > 0" in src
    print("[E791] docstring says ~200 ns/map, 200 tilings, 25% missing plaquettes, 5.7 KB; the code does 20% dropout (0 at sigma = 0), 1,000 tilings, 5.56 KiB, 512 ns")


def d47_modular_baseline_is_fixed_threshold_likelihood_ratio_and_template_beat_net_identity_tree_prolate_is_two_increasing_sequences_timing_and_bytes():
    """E792-E799: the 50% is a fixed-threshold rule; theory-only likelihood ratio and nearest template; the SL(2,Z) tree is an identity; float64 walk; prolate r; census; timing; bytes."""
    root = ROOT
    import re
    R = json.loads((root / "errata" / "d47_rerun_clf.json").read_text())
    HM = json.loads((root / "errata" / "d47_rerun_hyp_misc.json").read_text())
    txt = (root / "errata" / "d47_rerun_cpp.txt").read_text()
    sv = json.loads((root / "research" / "modular_heegner_data.json").read_text())
    src = (root / "research" / "modular_heegner_discovery.py").read_text()
    cpp = (root / "research" / "modular_heegner_cpu.cpp").read_text()
    runs = [R[str(s)] for s in range(47, 59)]
    assert len(runs) == 12
    sw = lambda r, i, k: r["sweep"][i][k]
    # seed 47 reproduces the saved sweep
    assert [(a["zero_spike_acc"], a["m4_moment_acc"], a["tl1_acc"]) for a in runs[0]["sweep"]] == [(a["zero_spike_acc"], a["m4_moment_acc"], a["tl1_acc"]) for a in sv["modular_tl1_sweep"]]
    rng = lambda k, i: (min(sw(r, i, k) for r in runs) * 100, max(sw(r, i, k) for r in runs) * 100)
    # E794: fixed thresholds not told sigma; theory-only likelihood ratio; corrected moment
    assert "X_noisy < 0.04" in src and "m4 > 0.156" in src and "np.minimum(X_noisy, 1.0)" in src
    assert rng("zero_spike_acc", 0) == (100.0, 100.0) and rng("zero_spike_acc", 1)[0] > 97.7 and rng("zero_spike_acc", 5)[1] < 50.05 and rng("m4_moment_acc", 5)[1] < 48.3
    lo, hi = rng("m4_corrected_acc", 5); assert 58.5 < lo and hi < 60.8
    assert min(sw(r, 5, "m4_corrected_best_thr") for r in runs) > 0.60 and max(sw(r, 5, "m4_corrected_best_thr") for r in runs) < 0.617
    for i, (a, b) in {2: (100.0, 100.0), 3: (99.7, 99.9), 4: (97.2, 98.0), 5: (90.3, 91.8), 6: (78.2, 79.9), 7: (67.2, 70.2)}.items():
        lo, hi = rng("iid_llr_acc", i); assert abs(lo - a) < 0.06 and abs(hi - b) < 0.06, (i, lo, hi)
    d = lambda i, k: [(sw(r, i, "tl1_acc") - sw(r, i, k)) * 100 for r in runs]
    assert all(-1.9 < x < -0.6 for i in (1, 2, 3) for x in d(i, "iid_llr_acc")) and all(0.4 < x < 1.8 for x in d(4, "iid_llr_acc")) and all(5.9 < x < 8.5 for x in d(5, "iid_llr_acc"))
    assert all(13.5 < x < 16.8 for x in d(6, "iid_llr_acc")) and all(7.6 < x < 13.9 for x in d(7, "iid_llr_acc"))
    print("[E794] the 50% is a fixed-threshold rule not told sigma; theory-only likelihood ratio (known sigma, no learning) 100% to sigma 0.08, 97.2-98.0% at 0.18, 90.3-91.8% at 0.24; net +6.0..+8.4 over it at 0.24, below it by 0.7-1.8 at sigma 0.04-0.12")
    # E795: nearest template beats the net; held-out CM curves
    below = sum(sw(r, i, "tl1_acc") < sw(r, i, "nn_template_acc") for r in runs for i in range(8))
    assert below == 60 and all(sw(r, i, "tl1_acc") > sw(r, i, "nn_template_acc") for r in runs for i in (6, 7)) and rng("nn_template_acc", 5)[0] > 99.7 and all(rng("nn_template_acc", i)[0] > 99.97 for i in range(5))
    assert rng("tl1_acc", 5)[0] > 97.7 and rng("tl1_acc", 5)[1] < 99.1 and rng("tl1_acc", 6)[0] > 93.2 and rng("tl1_acc", 7)[0] > 77.2 and sv["modular_tl1_sweep"][5]["tl1_acc"] == 0.9895
    h = lambda i, k: [r["heldout_cm"][i][k] * 100 for r in runs]
    assert min(h(2, "net_cm_recall")) > 98.4 and min(h(3, "net_cm_recall")) > 93.3 and max(h(2, "nn_cm_recall")) < 95.4 and max(h(3, "nn_cm_recall")) < 86.5
    assert "cm_idx = rng.integers(0, len(cm_bank)" in src and "noncm_bank[:160], noncm_bank[160:]" in src and "cm_bank, nc_train, nc_test = build_elliptic_banks" in src
    print("[E795] nearest of the 169 library spectra (no network) 99.98-100% to sigma 0.18, 99.80-99.98% at 0.24; the net is below it in 60 of 96 pairs and above it only at sigma 0.32-0.40; the nine CM spectra are shared by training and test; four unseen non-maximal CM curves are recalled 98.5-99.9% / 93.4-98.8% at sigma 0.18 / 0.24 (template 93-95 / 84-86%)")
    # E792: the identity tree; float64 walk
    w = {r["depth"]: r for r in HM["hyp"]["walk"]}
    assert HM["hyp"]["trie_all_depths_2_60_ok"] is True and HM["hyp"]["sb_fits_int64"] is True and 3.0e11 < HM["hyp"]["sb_max_entry_D60"] < 3.2e11 and HM["hyp"]["sb_max_entry_D60"] < HM["hyp"]["F62"]
    assert w[12]["fp64"] == 1.0 and 0.15 < w[16]["fp64"] < 0.16 and all(w[D]["fp64"] == 0.0 for D in (20, 24, 28, 32, 36, 40, 48, 60)) and all(0.03 < w[D]["fp32"] < 0.1 for D in (20, 24, 28, 32, 36, 40, 48, 60))
    assert "return 2 * (D - lcp)" in src and "w_leaf ^ (1 << (D - 1))" in src and "w_leaf ^ (1 << (D - 2))" in src
    assert sv["hyperbolic_tree_curve"][-1]["fp32_poincare_acc"] == 0.048 and all(x["sl2z_exact_acc"] == 1.0 for x in sv["hyperbolic_tree_curve"])
    print("[E792] the exact-tree 100% is ctz(a^b) on the bits the node is handed (true for every word at depths 2-60, no matrix formed; Stern-Brocot entries <= 3.1e11 < F62); the same Poincare walk in float64 is 100% at D <= 12, 15.3% at 16 and 0.0% at every D >= 20, float32 3.7-9.3%")
    # E793/E796: timing, parity, bytes
    f = lambda pat, grp: [float(x) for x in re.findall(pat, txt)]
    hyp = f(r"HYP_SL2Z NS ([0-9.]+)", 1); assert len(hyp) == 3 and all(0.71 < x < 0.76 for x in hyp) and sv["cpp_suite"]["hyp_sl2z_ns"] == 0.712
    m = re.search(r"HYP N 4096 script_loop_ns ([0-9.]+) ctz_only_ns ([0-9.]+) sequential_pairs_ns ([0-9.]+) fp32_poincare_dist_ns ([0-9.]+)", txt); assert float(m[1]) < 0.4 and float(m[4]) > 2.3
    m = re.search(r"HYP N 1048576 script_loop_ns ([0-9.]+)", txt); assert 0.7 < float(m[1]) < 0.8
    assert "nodes[i] = HyperbolicNode{rng & ((1ull << 60) - 1ull), 60u, 0u}" in cpp and "__builtin_ctzll(diff)" in cpp
    c = re.search(r"CLF n (\d+) parity tl1 (\d+) plain (\d+) fp32scalar (\d+) fp32fast (\d+) zero_frac ([0-9.]+)", txt); assert c.groups()[:5] == ("2000",) * 5 and 0.26 < float(c[6]) < 0.262
    n = re.search(r"CLF_NS tl1 ([0-9.]+) tl1_1input ([0-9.]+) plain_int8 ([0-9.]+) fp32_scalar ([0-9.]+) fp32_fast ([0-9.]+)", txt)
    assert 245 < float(n[1]) < 256 and 185 < float(n[2]) < 195 and 3400 < float(n[3]) < 3600 and 1210 < float(n[4]) < 1230 and 245 < float(n[5]) < 256
    assert all(245 < x < 260 for x in f(r"MOD_TL1 NS ([0-9.]+)", 1)) and sv["cpp_suite"]["tl1_ns"] == 261.23 and sv["cpp_suite"]["mod_speedup"] == 4.69
    b = re.search(r"CLF_BYTES packed (\d+)\+(\d+) head 32 biases (\d+) mul_q16 12 int8_weights (\d+)", txt)
    assert int(b[1]) + int(b[2]) + 32 + int(b[3]) == 2600 == sv["cpp_suite"]["tl1_bytes"] and int(b[4]) == 8320 and sv["cpp_suite"]["fp32_bytes"] == 33800 and (64 * 64 * 2 + 64 * 2 + 64 + 64 + 2) * 4 == 33800
    print("[E793/E796] 0.712 ns repeats at 0.71-0.75 (xor + ctz; 0.33 ns at 20M reps, 0.74 over 1M nodes; the FP32 Poincare distance 2.36 ns); TL1 247-285 ns, FP32 scalar 1,218-1,223, vectorized 248-259 (0.88-1.05x), plain int8 3.5 us; 2,000/2,000 on five kernels; 2,600 B omits 12 B of multipliers, int8 weights 8,320 B")
    # E797/E798/E799: census, Sato-Tate, Apollonian, prolate, explicit formula
    ms = HM["misc"]
    assert ms["fund_count"] == 30392 == sv["cpp_suite"]["census_fundamental_discriminants"] and ms["h_95471"] == 533 == sv["cpp_suite"]["max_class_number"] and ms["h_163"] == 1 and ms["h1_below_200"] == [-7, -8, -11, -19, -43, -67, -163]
    assert 12.0 < ms["st_chi2_10bins"] < 12.4 and abs(sv["apollonian_gasket"]["hausdorff_dim"] - 1.2667) < 1e-9 and "exact_dim=1.3057" in src
    assert abs(HM["hyp"]["apollonian_k600"]["slope"] - 1.2667) < 1e-3 and HM["hyp"]["apollonian_k600"]["n"] == 863 and abs(HM["hyp"]["apollonian_k20000"]["slope"] - 1.3006) < 1e-3
    assert 0.9971 < ms["r_uv_gamma"] < 0.9972 and 0.9945 < ms["r_gamma_index"] < 0.9947 and 0.9934 < ms["r_uv_index"] < 0.9936 and ms["uv_first_last"][1] < 40 and ms["gamma_first_last"][1] > 101 and ms["mean_abs_err_uv_vs_gamma"] > 35
    assert all(0.988 < v["r"] < 0.9980 for v in ms["c_scan"].values()) and 0.59 < ms["r_spacings"] < 0.6 and all(0.97 < x < 0.994 for x in ms["r_uv_randsorted"])
    assert abs(ms["psi_r_vs_x"] - 0.9975) < 1e-4 and abs(ms["psi_mae_vs_x"] - 1.885) < 0.01 and abs(ms["psi_mae_30zeros"] - 0.382) < 0.001 and sv["riemann_connes_prolate"]["psi_pearson_r"] == 0.99937
    assert "c_val = 28.0" in src and "-163, -262537412640768000" in src and "assert p[\"heegner_list\"] == [-3, -4, -7, -8, -11, -19, -43, -67, -163]" in src
    print("[E797-E799] census 30,392 / 9 fields / h(-95,471) = 533 recounted independently; Sato-Tate histogram chi2 12.2 on 9 df (one curve); Apollonian fit 1.2667 (k <= 600) vs 1.3006 (k <= 20,000); prolate r = 0.9972 is two increasing sequences (index alone 0.9946, c = 10-60 gives 0.989-0.998, levels 15.5-39.1 vs zeros 14.1-101.3); psi(x) = x already r 0.9975")


def d48_oam_one_line_estimator_beats_net_winding_baseline_breaks_yee_roundoff_kepler_ratio_grows_gr_quantised_timing_and_bytes():
    """E800-E807: the winding baseline breaks on occlusion/speckle and a one-line angle of the summed links beats the net; Yee is round-off; 47.7x grows with run length; GR 99.58% is grid quantisation; timing; bytes."""
    root = ROOT
    import re
    R = json.loads((root / "errata" / "d48_rerun_oam.json").read_text())["runs"]
    P = json.loads((root / "errata" / "d48_rerun_phys.json").read_text())
    txt = (root / "errata" / "d48_rerun_cpp.txt").read_text()
    sv = json.loads((root / "research" / "symplectic_maxwell_arago_data.json").read_text())
    src = (root / "research" / "symplectic_maxwell_arago_discovery.py").read_text()
    cpp = (root / "research" / "symplectic_maxwell_arago_cpu.cpp").read_text()
    assert len(R) == 12
    # seed 48 reproduces the saved sweep
    assert [(a["naive_acc"], a["tl1_acc"]) for a in R[0]["script_sweep"]] == [(a["naive_acc"], a["tl1_acc"]) for a in sv["oam_tl1_sweep"]]
    rg = lambda grp, i, k: (min(r[grp][i][k] for r in R) * 100, max(r[grp][i][k] for r in R) * 100)
    # E800: the net beats the script's baseline everywhere, but the angle of the summed links beats the net above sigma 0.05 in 12/12 seeds
    assert sum(r["script_sweep"][i]["tl1_acc"] > r["script_sweep"][i]["naive_acc"] for r in R for i in range(1, 8)) == 84
    assert all(r["levels"][i]["net"] < r["levels"][i]["angle_of_summed_links"] for r in R for i in range(3, 10))
    assert all(r["levels"][i]["net"] <= r["levels"][i]["angle_of_summed_links"] for r in R for i in (0, 1, 2))
    lo, hi = rg("levels", 2, "net"); assert 99.4 < lo and hi < 99.9
    lo, hi = rg("levels", 2, "angle_of_summed_links"); assert lo > 99.98
    lo, hi = rg("levels", 3, "angle_of_summed_links"); assert 99.6 < lo and hi < 99.8
    lo, hi = rg("levels", 3, "net"); assert 96.7 < lo and hi < 98.6
    gaps = [(r["levels"][i]["net"] - r["levels"][i]["angle_of_summed_links"]) * 100 for r in R for i in range(3, 10)]
    assert -7.4 < min(gaps) and max(gaps) < -0.7
    # baseline failure: already ~68-69% with no occlusion at sigma 0.15; chance at 40% missing; mean of valid angles still ~67% at 25%
    lo, hi = rg("drops", 0, "naive_winding"); assert 68.0 < lo and hi < 69.3
    lo, hi = rg("drops", 6, "naive_winding"); assert 20.3 < lo and hi < 21.7
    lo, hi = rg("drops", 5, "mean_valid_link"); assert 66.6 < lo and hi < 68.4
    lo, hi = rg("drops", 6, "net"); assert 93.9 < lo and hi < 97.7
    lo, hi = rg("drops", 6, "angle_of_summed_links"); assert lo > 99.89
    assert "dphi = np.where(np.abs(U_th) > 1e-6, np.angle(U_th), 0.0)" in src and "np.sum(dphi, axis=2)" in src and "speckle = rng.random" in src
    print("[E800] net beats the script's winding sum at 84/84 (level, seed) pairs; the angle of the sum of the complex links (no training) is 100.0% at sigma 0.15 and beats the net at every level above 0.05 in 12/12 seeds; the winding sum is 68-69% with no occlusion")
    # E801: timing, parity, bytes
    f = lambda pat: [float(x) for x in re.findall(pat, txt)]
    tl1 = f(r"OAM_NS run \d tl1 ([0-9.]+)"); assert len(tl1) == 10 and 478 < min(tl1) and max(tl1) < 512 and sv["cpp_suite"]["tl1_ns"] == 484.63
    sc = f(r"fp32_scalar ([0-9.]+)"); assert 5270 < min(sc) and max(sc) < 5385 and sv["cpp_suite"]["oam_speedup"] == 11.07
    ff = f(r"fp32_fast ([0-9.]+)"); assert 577 < min(ff) and max(ff) < 640
    pl = f(r"plain_int8 ([0-9.]+)"); assert 8000 < min(pl) and max(pl) < 8800
    one = f(r"tl1_1input ([0-9.]+)"); assert 293 < min(one) and max(one) < 307
    ratios = f(r"fast/tl1 ([0-9.]+)"); assert 1.13 < min(ratios) and max(ratios) < 1.34
    m = re.search(r"OAM n (\d+) parity tl1 (\d+) plain (\d+) fp32scalar (\d+) fp32fast (\d+) zero_input_frac ([0-9.]+)", txt); assert m.groups()[:3] == ("2000",) * 3 and m[4] == m[5] == "1996" and 0.44 < float(m[6]) < 0.442
    b = re.search(r"OAM_BYTES packed (\d+) head_2bit (\d+) biases (\d+) mul_q16 12 -> script_formula (\d+) ; true_int8_head_bytes (\d+) fp32 (\d+)", txt)
    assert int(b[1]) + int(b[2]) + int(b[3]) == 5732 == int(b[4]) == sv["cpp_suite"]["tl1_bytes"] and int(b[6]) == 83732 == sv["cpp_suite"]["fp32_bytes"] and int(b[5]) == 320
    print("[E801] TL1 478-512 ns over ten runs, scalar FP32 5,272-5,384 (10.5-11.2x), vectorized 577-639 (1.14-1.33x), plain int8 8.0-8.8 us; 44% zero input bytes; 2,000/2,000 on three kernels; 5,732 B omits 12 B multipliers")
    # E802: Yee
    assert abs(sv["cpp_suite"]["yee_max_rel_drift"] - 5.281e-15) < 1e-18
    m = re.search(r"YEE_ENERGY double steps 10000 max_rel_staggered_every_step ([0-9.e+-]+) at_1000_checkpoints ([0-9.e+-]+) naive_energy_ratio_min ([0-9.]+) max ([0-9.]+)", txt)
    assert float(m[2]) == 5.281e-15 and 1.4e-14 < float(m[1]) < 1.5e-14 and float(m[3]) < 0.96 and float(m[4]) > 1.04
    m = re.search(r"YEE_ENERGY float steps 10000 max_rel_staggered_every_step ([0-9.e+-]+)", txt); assert 2e-7 < float(m[1]) < 3e-7
    y = f(r"YEE_SCRIPT run \d max_rel 5.281e-15 ms [0-9.]+ Mcells/s ([0-9.]+)"); assert len(y) == 13 and sum(2460 < v < 2551 for v in y) == 9 and min(y) < 1000
    ys = f(r"YEE_SCRIPT run \d max_rel 5.396e-15 ms [0-9.]+ Mcells/s ([0-9.]+)"); assert len(ys) == 5 and all(1200 < v < 1240 for v in ys)
    assert "(st % 1000) == 999" in cpp and "static double Ez[N][N]" in cpp
    print("[E802] Yee 5.281e-15 at the 10 checkpoints (1.46e-14 every step, float32 2.5e-7); unstaggered energy moves +-4%; 2,463-2,550 M cells/s in 9 of 13 calls, 1,229-1,235 with the vectorizer off")
    # E803: Kepler ratio grows with run length; RK4 better on LRL
    k = re.findall(r"KEPLER steps (\d+) dt 0.015.*?\n  Yoshida4 dE_end ([0-9.e+-]+) dE_max ([0-9.e+-]+) LRLerr_end ([0-9.e+-]+).*?\n  RK4      dE_end ([0-9.e+-]+) dE_max ([0-9.e+-]+) LRLerr_end ([0-9.e+-]+)", txt)
    assert [int(x[0]) for x in k] == [2500, 25000, 250000, 1000000]
    rat = [float(x[4]) / float(x[2]) for x in k]
    assert rat[0] < 1 and 4.7 < rat[1] < 5.1 and 47.5 < rat[2] < 47.9 and 190 < rat[3] < 191 and abs(rat[2] - sv["cpp_suite"]["kepler_symp_ratio_E"]) < 0.1
    assert all(6.9 < float(x[3]) / float(x[6]) < 7.4 for x in k) and all(float(x[2]) < 1.04e-6 for x in k)
    e = re.search(r"EQUAL_COST T=3750: Yoshida dt .015 evals (\d+) dE_end ([0-9.e+-]+) dE_max ([0-9.e+-]+) LRL_end ([0-9.e+-]+) \| RK4 dt .01125 evals (\d+) dE_end ([0-9.e+-]+) dE_max ([0-9.e+-]+) LRL_end ([0-9.e+-]+)", txt)
    assert int(e[1]) == 750000 and int(e[5]) == 1333332 and 11 < float(e[6]) / float(e[2]) < 12 and 22 < float(e[4]) / float(e[8]) < 24
    assert "constexpr double dt = 0.015" in cpp and "same dt = 0.025, same 100,000 steps" in cpp and "rk4_end_dE / (symp_max_dE + 1e-18)" in cpp
    print("[E803] Yoshida-4 / RK4 energy ratio 0.6 at 6 orbits, 4.9 at 60, 47.7 at 597, 190.6 at 2,387; RK4 is 7.3x better on the Runge-Lenz vector; at equal cost RK4 is 11x worse in energy, 23x better in LRL")
    # E804: GR quantisation
    g = re.search(r"GR script inv_c2 0.0020 dt 0.0020 exact_formula ([0-9.]+) \| perihelia (\d+)\n  script-style grid diffs \(rad, minus 2pi\): ([0-9. -]+)\n  parabolic-refined diffs: ([0-9. -]+)", txt)
    grid = [float(x) for x in g[3].split()]; ref = [float(x) for x in g[4].split()]
    assert abs(float(g[1]) - 0.058905) < 1e-6 and grid[:2] == [0.059155, 0.059155] and max(grid) > 0.069 and all(abs(x - 0.060409) < 1e-6 for x in ref)
    assert sv["cpp_suite"]["gr_emp_dphi"] == 0.059155 and sv["cpp_suite"]["gr_exact_dphi"] == 0.058905 and abs(0.060409 / 0.058905 - 1.0255) < 1e-3
    assert len(re.findall(r"parabolic-refined diffs: 0.060409 0.060409 0.060409 0.060409 0.060409 0.060409", txt)) == 3
    n = re.search(r"GR Newtonian control inv_c2 0.0000 dt 0.0020 .*?\n  script-style grid diffs \(rad, minus 2pi\): ([0-9. -]+)", txt); nv = [float(x) for x in n[1].split()]; assert min(nv) < -0.005 and max(nv) > 0.004
    assert "6.0 * PI * inv_c2 / (1.0 * (1.0 - e_ecc * e_ecc))" in cpp and "peri_phis.push_back(phi_prev1)" in cpp
    print("[E804] GR grid diffs 0.059155 / 0.069155 ...; the Newtonian control reads -0.0059..+0.0041; parabolic-refined precession 0.060409 rad = 102.5% of the first-order formula at every dt")
    # E805: FPUT holds
    fp = re.findall(r"FPUT dt ([0-9.]+) amp ([0-9.]+) alpha ([0-9.]+) T (\d+): min_mode1 ([0-9.]+) at t=(\d+) ; rebound peak ([0-9.]+) at t=(\d+)", txt)
    d = {(x[0], x[1], x[2]): x for x in fp}
    assert d[("0.100", "1.00", "0.25")][4:5] == ("0.0874",) and d[("0.100", "1.00", "0.25")][6] == "0.9810" and sv["cpp_suite"]["fput_peak_rec"] == 0.981
    assert d[("0.200", "1.00", "0.25")][6] == "0.9802" and d[("0.050", "1.00", "0.25")][6] == "0.9811" and d[("0.100", "0.50", "0.25")][6] == "0.9659" and d[("0.100", "2.00", "0.25")][6] == "0.9711" and d[("0.100", "1.00", "0.00")][4] == "1.0000"
    print("[E805] FPUT rebound 0.9802 / 0.9810 / 0.9811 at dt 0.2 / 0.1 / 0.05, 0.9659 at amp 0.5, 0.9711 at amp 2.0, no rebound at alpha = 0")
    # E806: physics identities
    assert all(abs(v - 1) < 1e-12 for v in P["I0_vs_NF"].values()) and abs(P["script_reproduced"]["contrast"] - 25.39) < 0.01
    assert all(abs(a - b) < 1e-12 and abs(a - c) < 1e-12 for _, a, b, c in P["quad_check_r_adaptive_gl1024_gl256"])
    c = P["casimir_rel_err_vs_eps"]; assert abs(c["1e-6"] - 2.38e-13) < 1e-15 and abs(c["1e-2"] / 2.38095e-5 - 1) < 1e-3 and abs(c["1e-8"] - 2.38e-17) < 1e-19
    assert P["unruh_hawking"]["rel"] == 0.0 and sv["quantum_vacuum"]["unruh_hawking_rel_err"] == 0.0 and abs(P["casimir_100nm_Pa"] + 13.0) < 0.01 and abs(P["schwinger_Ec"] / 1.3233e18 - 1) < 1e-4
    ct = P["contrast_vs_NF_window"]; assert 8.6 < ct["NF2.0_win0.15-0.85"] < 8.8 and 92 < ct["NF32.0_win0.15-0.85"] < 93 and min(ct.values()) < 4.3 and max(ct.values()) > 126
    html = (root / "research" / "symplectic_maxwell_arago_explorer.html").read_text()
    ex = [float(x) for x in re.search(r"aragoI:\s*\[([^\]]*)\]", html)[1].replace("\n", " ").split(",") if x.strip()]
    dj = sv["arago_circumpunct"]["sample_I"]; assert len(ex) == len(dj) == 28 and ex[0] == dj[0] == 1.0 and max(abs(a - b) for a, b in zip(ex, dj)) > 0.74 and abs(ex[1] - 0.0548) < 1e-9 and dj[1] == 0.0038
    assert "eps_d = Decimal(\"1e-6\")" in src and "T_hawking = hbar" in src
    print("[E806] I(0) = 1 for N_F 0.1-30 (identity), quadrature agrees with adaptive and 1,024-point Gauss to 1e-12, contrast 8.7-127 over N_F and window, Casimir error 0.238 eps^2, T_U = T_H the same expression; the explorer's Arago curve differs from the saved one by up to 0.75")
    # banner/docstring/card carry the correction
    app = (root / "app.js").read_text()
    assert "E800-E807" in app and "E800-E807" in src and "E800&ndash;E807" in html


def d49_ising_baseline_refit_beats_net_timing_bytes_wolff_one_seed_fig8_ic_rule110_entropy_and_trivial_ns_checks():
    """E808-E814: (|m|,E) refitted at the test noise beats the net; no-training Onsager rule; timing and bytes; Wolff is one seed; Figure-8 return error is the initial data; Rule 110 entropy is not special; NS/Chladni controls."""
    root = ROOT
    import re
    CL = json.loads((root / "errata" / "d49_rerun_clf.json").read_text())
    C, Fl = CL["ternary_seeds"], CL["float_seeds"]
    P = json.loads((root / "errata" / "d49_rerun_phys.json").read_text())
    K = json.loads((root / "errata" / "d49_rerun_kaufman.json").read_text())
    txt = (root / "errata" / "d49_rerun_cpp.txt").read_text()
    sv = json.loads((root / "research" / "ising_turbulence_chaos_data.json").read_text())
    src = (root / "research" / "ising_turbulence_chaos_discovery.py").read_text()
    cpp = (root / "research" / "ising_turbulence_chaos_cpu.cpp").read_text()
    html = (root / "research" / "ising_turbulence_chaos_explorer.html").read_text()
    assert len(C) == 12 and len(Fl) == 4 and all(len(c["levels"]) == 14 for c in C)
    # seed 49 reproduces the saved sweep (all 16 numbers)
    assert [(a["naive_acc"], a["tl1_acc"]) for a in C[0]["script_sweep"]] == [(a["naive_acc"], a["tl1_acc"]) for a in sv["ising_tl1_sweep"]]
    rg = lambda i, k: (min(c["levels"][i][k] for c in C) * 100, max(c["levels"][i][k] for c in C) * 100)
    # E808
    noisy = range(1, 8)
    assert sum(c["levels"][i]["centroid_refit_me"] > c["levels"][i]["net"] for c in C for i in noisy) == 84
    assert sum(c["levels"][i]["qda_refit_me"] > c["levels"][i]["net"] for c in C for i in noisy) == 84
    assert sum(c["levels"][i]["qda_refit_me"] > c["levels"][i]["net"] for c in C for i in range(14)) == 168
    assert sum(c["levels"][i]["centroid_refit_me"] > c["levels"][i]["net"] for c in C for i in range(14)) == 151
    assert sum(c["levels"][i]["qda_refit_5"] > c["levels"][i]["net"] for c in C for i in range(14)) == 163
    assert sum(c["levels"][i]["onsager_energy_told_noise"] > c["levels"][i]["net"] for c in C for i in noisy) == 11
    assert sum(c["levels"][i]["onsager_energy_told_noise"] > c["levels"][i]["net"] for c in C for i in range(14)) == 75
    mean = lambda i, k: sum(c["levels"][i][k] for c in C) / 12 * 100
    assert [round(mean(i, "centroid_refit_me"), 1) for i in noisy] == [85.4, 83.7, 81.8, 79.4, 76.7, 72.8, 66.9]
    assert [round(mean(i, "net"), 1) for i in noisy] == [82.0, 80.6, 79.2, 77.7, 74.3, 65.7, 52.6]
    gaps = [(c["levels"][i]["centroid_refit_me"] - c["levels"][i]["net"]) * 100 for c in C for i in noisy]; assert 0.48 < min(gaps) < 0.5 and 17.9 < max(gaps) < 18.1
    lo, hi = rg(2, "net"); assert 79.0 < lo and hi < 81.7
    lo, hi = rg(2, "naive_clean_centroids"); assert 35.3 < lo and hi < 36.2
    lo, hi = rg(2, "centroid_refit_me"); assert 83.3 < lo and hi < 84.4
    lo, hi = rg(2, "qda_refit_me"); assert 84.7 < lo and hi < 85.9
    lo, hi = rg(0, "net"); assert 90.5 < lo and hi < 93.0
    lo, hi = rg(0, "qda_refit_me"); assert 92.9 < lo and hi < 93.7
    lo, hi = rg(0, "onsager_energy_told_noise"); assert 94.0 < lo and hi < 94.9
    assert all(c["levels"][i]["naive_clean_centroids"] < 0.3338 for c in C for i in (4, 5, 6, 7)) and all(0.3333 <= s["naive_acc"] <= 0.3337 for c in C for s in c["script_sweep"][4:])
    gain = [c["script_sweep"][2]["gain_pts"] for c in C]; assert 41.4 < min(gain) and max(gain) < 46.9 and gain[0] == 44.9
    fg = [(c["levels"][i]["net"] - c["levels"][i]["naive_clean_centroids"]) * 100 for c in C for i in range(8)]; assert min(fg) > 1.9 and max(fg) < 47.1 and len(fg) == 96 and all(v > 0 for v in fg)
    lo, hi = rg(12, "net"); assert 54.1 < lo and hi < 61.6
    lo, hi = rg(13, "net"); assert 50.7 < lo and hi < 57.5
    assert 83.9 < mean(12, "centroid_refit_me") < 84.1 and 80.7 < mean(13, "centroid_refit_me") < 80.9
    dif = [sum(f["levels"][i]["net"] for f in Fl) / 4 - sum(c["levels"][i]["net"] for c in C[:4]) / 4 for i in range(8)]; assert -0.018 < min(dif) and max(dif) < 0.029
    print("[E808] (|m|,E) refitted at the test noise beats the net at 84/84 (level, seed) pairs (QDA 168/168 over 14 levels); no-training Onsager-energy rule 94.4% on clean lattices vs net 92.1; net falls to 54-61% at 50% occlusion; float net within 3 points")
    # E809
    f = lambda pat: [float(x) for x in re.findall(pat, txt)]
    tl1 = f(r"ISING_NS run \d tl1 ([0-9.]+)"); assert len(tl1) == 10 and 365 < min(tl1) and max(tl1) < 376.1 and sv["cpp_suite"]["tl1_ns"] == 376.59
    sc = f(r"fp32_scalar ([0-9.]+)"); assert 5293 < min(sc) and max(sc) < 5324 and sv["cpp_suite"]["ising_speedup"] == 14.17
    ff = f(r"fp32_fast ([0-9.]+)"); assert 594 < min(ff) and max(ff) < 683
    rt = f(r"fast/tl1 ([0-9.]+)"); assert 1.59 <= min(rt) and max(rt) < 1.87
    sr = f(r"scalar/tl1 ([0-9.]+)"); assert 14.0 < min(sr) and max(sr) < 14.6
    pl = f(r"plain_int8 ([0-9.]+)"); assert 12260 < min(pl) and max(pl) < 12436
    one = f(r"tl1_1input ([0-9.]+)"); assert 360 < min(one) and max(one) < 372
    ms = re.findall(r"ISING n (\d+) expected_label_hist (\d+) (\d+) (\d+) parity tl1 (\d+) plain (\d+) fp32scalar (\d+) fp32fast (\d+) zero_input_frac ([0-9.]+)", txt)
    assert len(ms) == 2 and all(m[:4] == ("2000", "1226", "675", "99") and m[4:6] == ("2000", "2000") and m[6:8] == ("1971", "1971") and 0.074 < float(m[8]) < 0.076 for m in ms)
    b = re.search(r"ISING_BYTES packed (\d+) head_2bit (\d+) biases (\d+) mul_q16 12 -> script_formula (\d+) ; true_int8_head_bytes (\d+) fp32 (\d+)", txt)
    assert int(b[1]) + int(b[2]) + int(b[3]) == 5692 == int(b[4]) == sv["cpp_suite"]["tl1_bytes"] and int(b[6]) == 83212 == sv["cpp_suite"]["fp32_bytes"] and int(b[1]) + int(b[5]) + int(b[3]) + 12 == 5848
    assert "S_te, y_te = generate_ising_16x16_bank(1000" in src and "export_x = xi[:2000]" in src and "S = np.concatenate([s0, s1, s2], axis=0)" in src
    print("[E809] TL1 365-376 ns over ten runs, scalar FP32 5,293-5,323 (14.1-14.5x), vectorized 594-683 (1.59-1.86x), plain int8 12.3-12.4 us; parity 2,000/2,000 on two integer kernels, 1,971 on the float kernels; the 2,000 frames have no disordered lattice; 5,692 B omits 12 B (5,848)")
    # E810
    w = re.findall(r"WOLFF_SCRIPT run \d ms ([0-9.]+) cv@2.27 2.0078 chi@2.32 63.32 chi@1.50 0.0257", txt); assert len(w) == 5 and 664 < min(map(float, w)) and max(map(float, w)) < 676.1 and sv["cpp_suite"]["wolff_ms"] == 671.1
    pts = {p["T"]: p for p in sv["cpp_suite"]["wolff_curve"]}; assert pts[2.27]["cv"] == 2.0078 and pts[2.32]["chi"] == 63.32 and pts[1.5]["chi"] == 0.03 and abs(63.32 / 0.03 - 2110.7) < 0.1 and 2460 < 63.32 / 0.0257 < 2470
    s27 = re.search(r"SCRIPT_SETTINGS_8SEEDS T 2.27 m [0-9.]+ \+- [0-9.]+ chi ([0-9.]+) \+- [0-9.]+ cv ([0-9.]+) \+- ([0-9.]+)", txt); assert 46.0 < float(s27[1]) < 46.2 and abs(float(s27[2]) - 2.1646) < 1e-4 and abs(float(s27[3]) - 0.1153) < 1e-4
    s32 = re.search(r"SCRIPT_SETTINGS_8SEEDS T 2.32 m [0-9.]+ \+- [0-9.]+ chi ([0-9.]+) \+- ([0-9.]+)", txt); assert abs(float(s32[1]) - 65.13) < 0.01 and abs(float(s32[2]) - 2.46) < 0.01
    assert abs(K["L64"]["2.27"][1] - 2.1994) < 1e-4 and abs(2.0078 / K["L64"]["2.27"][1] - 1 + 0.087) < 0.001 and abs(K["L64_cv_peak"][0] - 2.2512) < 1e-3 and abs(K["L64_cv_peak"][1] - 2.28) < 1e-9
    assert abs(K["check_4x4_T2.5"]["kaufman"][1] - K["check_4x4_T2.5"]["brute"][1]) < 1e-12 and abs(K["check_4x4_T2.5"]["kaufman"][0] - K["check_4x4_T2.5"]["brute"][0]) < 1e-12
    fp = {m[0]: (float(m[1]), float(m[2])) for m in re.findall(r"FINE_PEAK L (\d+) chi_peak ([0-9.]+) at T [0-9.]+ cv_peak ([0-9.]+) at T [0-9.]+", txt)}
    assert fp["64"][0] == 70.50 and fp["32"][0] == 20.78 and fp["64"][1] == 2.2696 and fp["32"][1] == 1.8902 and fp["16"][1] == 1.5503 and 1.75 < math.log2(70.50 / 20.78) < 1.77
    assert re.search(r"FINE_PEAK L 64 chi_peak 70.50 at T 2.30 cv_peak 2.2696 at T 2.28", txt) and re.search(r"LOWT T 1.50 m 0.98650 chi 0.02701", txt)
    print("[E810] Wolff 664-676 ms and deterministic; C_v(2.27) 2.0078 vs 2.16 +- 0.12 (8 seeds) vs 2.199 exact (Kaufman = brute force on 4x4); chi peak 70.5 at T = 2.30; 2,110x is 63.32 / rounded 0.03 (2,464x unrounded); C_v peak grows ln L, chi peak L^1.76")
    # E811
    fg8 = {(m[0], int(m[1]), int(m[2])): (float(m[3]), float(m[4]), float(m[5])) for m in re.findall(r"FIG8 (\w+) steps_per_period (\d+) periods (\d+) max_relE ([0-9.e+-]+) return_err_period1 ([0-9.e+-]+) return_err_end ([0-9.e+-]+)", txt)}
    assert fg8[("yoshida4", 4000, 10)][0] == 1.219e-11 and fg8[("yoshida4", 4000, 10)][1] == 2.743e-08 and sv["cpp_suite"]["fig8_max_dE"] == 1.219e-11 and sv["cpp_suite"]["fig8_return1_err"] == 2.743e-08
    assert [fg8[("yoshida4", n, 10)][1] for n in (8000, 16000, 32000)] == [2.736e-08] * 3 and fg8[("rk4", 4000, 10)][1] == 2.734e-08 and fg8[("rk4", 16000, 10)][1] == 2.736e-08
    assert 4.6 < fg8[("yoshida4", 4000, 10)][0] / fg8[("rk4", 4000, 10)][0] < 4.8 and 2.0 < fg8[("rk4", 4000, 100)][0] / fg8[("yoshida4", 4000, 100)][0] < 2.2
    assert 2.64e-7 < fg8[("yoshida4", 4000, 10)][2] < 2.67e-7 and 2.66e-6 < fg8[("yoshida4", 4000, 100)][2] < 2.68e-6 and fg8[("verlet", 4000, 10)][0] > 1.4e-6
    print("[E811] Figure-8 return error 2.743e-8 -> 2.736e-8 as dt shrinks, RK4 the same: it is the 8-digit initial data; grows 10x per 10x periods; RK4's energy is 4.7x smaller at 10 periods and 2.1x larger at 100")
    # E812
    er = P["feigenbaum_err_by_n"]; assert abs(er[-1] - 1.06e-5) < 1e-7 and er[-2] > 4e-5 and abs(P["feigenbaum_R"][-1] - 3.5699388) < 1e-7 and sv["feigenbaum_rule90"]["feigenbaum_err"] == 1.06e-5
    assert all(P["rule90_equals_3_pow_k"].values()) and len(P["rule90_equals_3_pow_k"]) == 10 and P["rule90_cumulative_at_powers_of_2"]["256"] == 6561
    assert P["eca_rank_of_110_from_top"] == 26 and P["eca_n_rules_above_0_95"] == 26 and P["eca_n_rules_in_0.93_0.97"] == 12
    h = P["eca_h_named"]; assert abs(h["110"][0] - 0.9508) < 1e-3 and h["90"][0] == 0.0 and h["30"][0] > 0.9999 and abs(sv["cpp_suite"]["eca_H_rule110"] - 0.9527) < 1e-9
    assert sum(v > 0.9999 for v in P["eca_all_rules_h_mean20"].values()) == 10
    print("[E812] Feigenbaum errors fall ~4x a step; Rule 90's count is 3^k for k = 0..9; 26 of 256 rules have block entropy above 0.95 (Rule 110 0.951 +- 0.005, rank 26), ten at 0.9999-1.0000, Rule 90 reads 0 on a 256-cell ring")
    # E813
    tg = P["taylor_green_linf"]; assert tg["script"] == tg["advection_off"] and abs(tg["script"] - 1.33e-15) < 1e-17 and tg["dt_x4"] < 1e-15 and P["advection_matters_for_two_mode_field_linf"] > 0.12
    ic = P["inverse_cascade_controls"]; assert len(ic) == 6 and abs(ic[0]["nonlinear"]["dk_pct"] + 2.31) < 0.01
    assert all(-2.35 < r["nonlinear"]["dk_pct"] < -2.1 and -2.0 < r["linear_viscous_only"]["dk_pct"] < -1.8 and -0.34 < r["inviscid_nonlinear"]["dk_pct"] < -0.24 for r in ic)
    assert all(0.83 <= r["linear_viscous_only"]["dk_pct"] / r["nonlinear"]["dk_pct"] <= 0.86 for r in ic) and all(0.626 < r["nonlinear"]["E_ret"] < 0.636 for r in ic)
    assert all(abs(v) < 1.5e-17 for v in P["chladni_orthogonality_other_pairs"].values()) and abs(P["turing_J0_eigs"][0][0] + 0.1) < 1e-12
    assert "adv = np.fft.fft2(u * wx + v * wy) * dealias" in src and "w_tg = 2.0 * np.sin(X) * np.sin(Y)" in src
    print("[E813] Taylor-Green 1.33e-15 with and without advection; k_E shift -2.1..-2.3% with advection, -1.8..-2.0% without (83-86%), -0.25..-0.33% without viscosity; Chladni 2.6e-18..1.4e-17 for any pair; Re lambda(0) = trace/2")
    # E814 scope + corrections reached the files
    assert "(1.45, 1.95)" in src or "T in [1.45, 1.95]" in src and "T in [2.18, 2.38]" in src and "T in [2.75, 3.60]" in src and "for _ in range(90):" in src
    assert "{ p: 0.10, n: 35.3, t: 80.2, g: 44.9 }" in html and "63.3 (2,110×)" in html
    app = (root / "app.js").read_text()
    assert "E808-E814" in app and "E808-E814" in src and "E808&ndash;E814" in html
    print("[E814] windows, 90 sweeps, typed explorer numbers, and the correction notes are in place")


def d50_unbalanced_nand_circuits_tuned_quinary_one_bit_arm_scaled_binary_one_combinator_and_counts():
    root = ROOT
    B = json.loads((root / "errata" / "d50_rerun_barr.json").read_text())
    H = json.loads((root / "errata" / "d50_rerun_hop.json").read_text())["fidelity_recall"]
    M = json.loads((root / "errata" / "d50_rerun_misc.json").read_text())
    txt = (root / "errata" / "d50_rerun_cpp.txt").read_text()
    p = 0.5
    for _ in range(7):
        p = 1 - p * p
    d7 = [row["d7"][0] for row in B["script_true_labels_per_row"]]
    assert round(p, 4) == 0.9492 and (min(d7), max(d7), d7[1]) == (28, 31, 28)
    assert B["nand_nodes_depth7"] == 127 and B["matmuls_per_depth7_evaluation"] == 1272
    assert B["ternary_is_signed_perm"] and B["ternary_commutator_exact"] and B["ternary_depth7_balanced_exact"] == [64, 64]
    print(f"\n[E815] #50 root true at depth 7 with probability {p:.4f}; script draws {min(d7)}-{max(d7)} of 32")
    rec = {k: [r[1] for r in v] for k, v in H.items()}
    assert all(a > b for a, b in zip(rec["b5_beststep"], rec["b3"])) and len(rec["b3"]) == 12
    assert (min(rec["b2"]), max(rec["b2"]), min(rec["b3"]), max(rec["b3"])) == (0.921, 0.949, 0.982, 0.994)
    print("[E816] quinary with a tuned step recalls more than ternary in 12 of 12 seeds")
    assert "AGREE of 2000: 1bit 91 tl1 2000 int4 2000 int8 2000 fp32 1967 fp32neon 1967" in txt
    assert "classes_used 44 largest 512" in txt
    print("[E817] the 1-bit kernel agrees on 91 of 2,000; TL1, INT4, INT8 on 2,000")
    had = M["pm1_matrices_with_orthogonal_rows"]
    assert [had[str(k)] for k in range(1, 7)] == [2, 8, 0, 768, 0, 0]
    assert M["iota_K_ok"] and M["iota_S_ok"]
    assert (M["yoneda_ski"]["ski_plus_steps"], M["yoneda_ski"]["ski_mult_steps"]) == (579, 486)
    print("[E818/E819] scaled +-1 matrices are orthogonal at k = 2, 4; one combinator rebuilds S and K")
    assert (M["discoveries"], M["labs_cited"], M["lab_links"], M["first_citations_by_50"]) == (50, 77, 318, [47, 72, 73])
    assert M["build_a5_generators_calls"] == 0 and M["radix_economy"]["256"] == 46.1662
    app = (root / "app.js").read_text()
    src = (root / "research" / "ternary_completeness_discovery.py").read_text()
    html = (root / "research" / "ternary_completeness_explorer.html").read_text()
    assert "E815-E820" in app and "E815-E820" in src and "E815&ndash;E820" in html
    print("[E820] project counts reproduce and the correction notes are in place")


if __name__ == "__main__":
    d01_symmetry_not_sieve()
    d01_lattice_quantization()
    d01_moat_cutoff()
    d02_control_is_monotone_too()
    d03_random_embeddings_and_control()
    d04_entropy_force()
    d05_moufang_and_octonion()
    d06_factored_readout()
    d07_entropy_a5_transformer()
    d08_lattice_energy_and_cliff()
    d09_toric_threshold_and_winding()
    d10_e8_paradox_and_equal_rate()
    d11_complexity_saturation_and_controls()
    d12_ricci_surgery_hysteresis_and_traps()
    d13_damping_mixing_and_vortex_baselines()
    d14_roundoff_convergence_and_causality()
    d15_penalty_small_models_and_degree4()
    d16_init_scale_penalty_collapse_and_group_control()
    d17_selected_seeds_forced_solid_and_baselines()
    d18_two_reflections_init_counts_and_unconstrained_control()
    d19_window_counts_causality_and_diagonal_recall()
    d20_scored_bytes_random_angles_and_untrained_rank()
    d21_polar_set_vacuous_bound_and_tuned_adamw()
    d22_built_in_permutation_baselines_at_chance_and_depth_controls()
    d23_kernel_timings_widths_tuned_baseline_and_kernel_math()
    d24_block_size_guessing_floors_head_sum_recall_and_reruns()
    d25_kernel_widths_state_sizes_untuned_baseline_and_bos_seeds()
    d26_sweep_edge_eval_windows_passkey_metrics_and_seeds()
    d27_baselines_sha_scope_timing_hours_and_projection()
    d28_passkey_baseline_seeds_easy_task_and_enwik_windows()
    d29_looped_grid_ratios_step_delta_and_eval_windows()
    d30_grand_unified_windows_passkey_model_and_neon_hours()
    d31_fx_cmix_baselines_archive_sha_timing_and_shrink()
    d32_fx2_cmix_online_gain_baselines_archive_hours_and_shrink()
    d33_enwik8_100mb_baselines_training_text_archive_hours_and_shrink()
    d34_bitnet_odot_vs_llama3_bytes_zeros_multiplies_s4_chance_and_engine()
    d35_bitnet_tl1_online_gain_projection_archive_and_llama3_margin()
    d36_bitnet_dual_readout_baseline_slices_projection_and_sha_scope()
    d37_lagrange_textbook_snap_rate_fp32_before_snap_cpp_table_and_bytes()
    d38_barrington_textbook_cell_fp32_blowup_is_nonorthogonality_hybrid_scope()
    d39_crystal_lm_snap_rate_labels_baseline_positions_bytes_and_timing()
    d40_quantum_magic_definition_snap_rate_fp32_bytes_barrier_and_timing()
    d41_surface_code_decoder_ml_gap_mwpm_margin_timing_lookup_bytes_and_exactness()
    d42_f4_theorem_trace_obstruction_snap_without_regulariser_engine_quantiser_and_sinkhorn()
    d43_spacetime_decoder_y_blind_baseline_crossing_of_two_decoders_wormhole_scope_timing_and_bytes()
    d44_stark_conjectured_query_bound_verifier_takes_queries_from_proof_grinding_assumed_constraint_constants_and_timing()
    d45_hopfield_is_lookup_crt_is_a_counter_snap_lands_in_4_of_12_flow_loses_to_the_clue_timing_and_bytes()
    d46_chern_baseline_is_unwrapped_template_matching_beats_net_sle_schramm_cherry_pick_gff_slope_timing_and_bytes()
    d47_modular_baseline_is_fixed_threshold_likelihood_ratio_and_template_beat_net_identity_tree_prolate_is_two_increasing_sequences_timing_and_bytes()
    d48_oam_one_line_estimator_beats_net_winding_baseline_breaks_yee_roundoff_kepler_ratio_grows_gr_quantised_timing_and_bytes()
    d49_ising_baseline_refit_beats_net_timing_bytes_wolff_one_seed_fig8_ic_rule110_entropy_and_trivial_ns_checks()
    d50_unbalanced_nand_circuits_tuned_quinary_one_bit_arm_scaled_binary_one_combinator_and_counts()
    print("\nAll discovery checks hold.")

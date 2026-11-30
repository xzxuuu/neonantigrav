#!/usr/bin/env python3
"""
Runnable evidence for corrections to the research discoveries (ERRATA.md, "Discovery audit").

    python3 -B errata/discovery_checks.py        # NumPy only, about a minute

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


if __name__ == "__main__":
    d01_symmetry_not_sieve()
    d01_lattice_quantization()
    d01_moat_cutoff()
    print("\nAll discovery checks hold.")

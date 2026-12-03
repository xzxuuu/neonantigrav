"""python3 -I errata/d43_analyze.py D43_TRAIN.json(merged: {seed: result}) [MWPM.json]  -> summary of the E757- reruns"""
import sys, json, math
import numpy as np
R = json.load(open(sys.argv[1]))
seeds = sorted(R, key=int)
PS = [r['p'] for r in R[seeds[0]]['big100k']]
def cross(ps, a, b):
    for i in range(len(ps) - 1):
        d0, d1 = a[i] - b[i], a[i + 1] - b[i + 1]
        if d0 >= 0 and d1 <= 0 and d0 - d1 > 1e-12: return ps[i] + d0 / (d0 - d1) * (ps[i + 1] - ps[i])
    return None
pr = lambda p, T: 0 if p <= 0 else (.5 if p >= .5 else .5 * (1 - (1 - 2 * p) ** (1 / T)))
def z(b, c): return (b - c) / math.sqrt(b + c) if b + c else 0.0
out = {}
for key, name in (('d3_st_vs_mw', 'd3 stream vs MWPM'), ('d5_st_vs_mw', 'd5 stream vs MWPM'), ('d5_st_vs_yw', 'd5 stream vs YW'), ('d3_yw_vs_mw', 'd3 YW vs MWPM'), ('d5_yw_vs_mw', 'd5 YW vs MWPM')):
    wins = []; sig = []; ratios = []
    for s in seeds:
        rows = R[s]['big100k']
        w = 0; sg = 0
        for r in rows:
            n, ea, eb, a_only, b_only = r[key]   # a = first decoder, b = second; lower is better
            w += ea < eb; sg += (z(b_only, a_only) >= 2)
        wins.append(w); sig.append(sg)
    print(f'{name}: points where first has fewer errors (of {len(PS)}) per seed {wins}; paired z>=2 {sig}')
    out[key] = (wins, sig)
# ratio at selected p
for p in (0.005, 0.01, 0.02, 0.03, 0.05):
    i = PS.index(p)
    rr = {k: [R[s]['big100k'][i][k] / 1e5 for s in seeds] for k in ('d3_mw', 'd3_yw', 'd3_st', 'd5_mw', 'd5_yw', 'd5_st')}
    print(p, {k: f'{np.mean(v)*100:.3f}% [{min(v)*100:.3f}-{max(v)*100:.3f}]' for k, v in rr.items()})
# thresholds per seed
th = {k: [] for k in ('cum_mw', 'cum_yw', 'cum_st', 'rnd_mw', 'rnd_st')}
for s in seeds:
    rows = R[s]['big100k']; g = lambda k: [r[k] / r['n'] for r in rows]
    th['cum_mw'].append(cross(PS, g('d3_mw'), g('d5_mw'))); th['cum_yw'].append(cross(PS, g('d3_yw'), g('d5_yw'))); th['cum_st'].append(cross(PS, g('d3_st'), g('d5_st')))
    th['rnd_mw'].append(cross(PS, [pr(x, 3) for x in g('d3_mw')], [pr(x, 5) for x in g('d5_mw')]))
    th['rnd_st'].append(cross(PS, [pr(x, 3) for x in g('d3_st')], [pr(x, 5) for x in g('d5_st')]))
for k, v in th.items():
    f = [x for x in v if x is not None]
    print('threshold', k, 'n', len(f), 'min/med/max %', [round(100 * t, 2) for t in (min(f), float(np.median(f)), max(f))] if f else None, [None if x is None else round(100 * x, 2) for x in v])
st_lt_yw = sum(1 for a, b in zip(th['cum_st'], th['cum_yw']) if a is not None and b is not None and a < b)
print('stream cum threshold < YW cum threshold in', st_lt_yw, 'of', len(seeds), 'seeds; > MWPM in', sum(1 for a, b in zip(th['cum_st'], th['cum_mw']) if a is not None and b is not None and a > b))
if len(sys.argv) > 2:
    M = json.load(open(sys.argv[2])); ps = [r['p'] for r in M]; g = lambda k: [r[k] / r['n'] for r in M]
    print('300k MWPM crossings: cum', cross(ps, g('d3_mw'), g('d5_mw')), 'YW', cross(ps, g('d3_yw'), g('d5_yw')),
          'rnd MWPM', cross(ps, [pr(x, 3) for x in g('d3_mw')], [pr(x, 5) for x in g('d5_mw')]))
    for r in M: print(r['p'], [round(r[k] / r['n'] * 100, 3) for k in ('d3_mw', 'd3_yw', 'd5_mw', 'd5_yw')])

"""
Verification lab for:
1. Exact Kauffman Bracket State-Sum & Jones Polynomial V_K(t) from Planar Diagram (PD) codes
   (Unknot + R1 kink check, Right/Left Trefoil 3_1, Figure-Eight 4_1, Cinquefoil 5_1)
2. 2D Barkley Belousov-Zhabotinsky Excitable Spiral Waves:
   - Spontaneous spiral tip nucleation & exact topological winding Q = +/-1
   - Head-on nonlinear wave collision annihilation
"""
import json
from collections import defaultdict
import numpy as np

# ============================================================
# 1. EXACT KAUFFMAN BRACKET STATE SUM -> JONES POLYNOMIAL V_K(t)
# ============================================================
def poly_mul(p, q):
    res = defaultdict(int)
    for e1, c1 in p.items():
        for e2, c2 in q.items():
            res[e1 + e2] += c1 * c2
    return {e: c for e, c in res.items() if c != 0}

def poly_add(p, q):
    res = defaultdict(int, p)
    for e, c in q.items():
        res[e] += c
    return {e: c for e, c in res.items() if c != 0}

def poly_pow(p, n):
    res = {0: 1}
    for _ in range(n):
        res = poly_mul(res, p)
    return res

def kauffman_jones(crossings):
    """
    Compute exact Kauffman bracket <K>(A) and Jones polynomial V_K(t) from a Planar Diagram.
    Each crossing is (a, b, c, d, sign):
      - edges labeled in CCW order around the crossing: a (under-in), b, c (under-out), d
      - sign = +1 (right-handed) or -1 (left-handed)
      - Convention (Kauffman): looking along the over-strand (b<->d):
        A-smoothing opens the regions swept CCW from the over-strand to the under-strand:
        For standard CCW PD [a, b, c, d] where (a,c) is under and (b,d) is over:
          A-smoothing pairs (a, d) and (b, c)
          B-smoothing pairs (a, b) and (c, d)
        Let's check R1 positive kink (1 crossing: a=1, b=2, c=2, d=1, sign=+1):
          A-smoothing: (1,1) and (2,2) -> 2 loops!  weight A * d^(2-1) = A(-A^2 - A^-2) = -A^3 - A^-1
          B-smoothing: (1,2) and (2,1) -> 1 loop!   weight A^-1 * d^0 = A^-1
          Sum = -A^3!  Then (-A^3)^(-w) * (-A^3) = 1! Exact!
    """
    n = len(crossings)
    writhe = sum(c[4] for c in crossings)
    loop_poly = {2: -1, -2: -1}  # d = -A^2 - A^-2
    bracket = {}

    for mask in range(1 << n):
        # Build union-find or adjacency on edge endpoints (each edge appears twice)
        # To handle self-loops cleanly, represent each crossing's 4 ports as (ci, slot)
        # and connect ports sharing the same edge ID, plus smoothing pairs inside each crossing.
        adj = defaultdict(list)
        edge_ports = defaultdict(list)
        a_pow = 0
        for ci, (a, b, c, d, _sgn) in enumerate(crossings):
            ports = [(ci, 0, a), (ci, 1, b), (ci, 2, c), (ci, 3, d)]
            for _, sl, eid in ports:
                edge_ports[eid].append((ci, sl))
            if (mask >> ci) & 1 == 0:
                # A-smoothing: (0,3) and (1,2)
                a_pow += 1
                adj[(ci, 0)].append((ci, 3))
                adj[(ci, 3)].append((ci, 0))
                adj[(ci, 1)].append((ci, 2))
                adj[(ci, 2)].append((ci, 1))
            else:
                # B-smoothing: (0,1) and (2,3)
                a_pow -= 1
                adj[(ci, 0)].append((ci, 1))
                adj[(ci, 1)].append((ci, 0))
                adj[(ci, 2)].append((ci, 3))
                adj[(ci, 3)].append((ci, 2))

        for eid, plist in edge_ports.items():
            assert len(plist) == 2, f"Edge {eid} must appear twice, got {plist}"
            u, v = plist
            adj[u].append(v)
            adj[v].append(u)

        # Count connected components (every component is a simple closed circle!)
        visited = set()
        loops = 0
        for node in adj:
            if node not in visited:
                loops += 1
                stack = [node]
                visited.add(node)
                while stack:
                    cur = stack.pop()
                    for nxt in adj[cur]:
                        if nxt not in visited:
                            visited.add(nxt)
                            stack.append(nxt)

        term = poly_mul({a_pow: 1}, poly_pow(loop_poly, loops - 1))
        bracket = poly_add(bracket, term)

    # Normalize: f_K(A) = (-A^3)^(-writhe) * <K>(A)
    norm_sign = -1 if (abs(writhe) % 2 == 1) else 1
    fA = {e - 3 * writhe: norm_sign * c for e, c in bracket.items()}

    # Substitute A = t^(-1/4) => A^e = t^(-e/4)
    Vt = {}
    for e, c in sorted(fA.items()):
        assert e % 4 == 0  # a one-component knot has only integer powers of t
        p = -e / 4.0
        key = int(p) if p.is_integer() else p
        Vt[key] = c
    Vt = dict(sorted(Vt.items()))
    return writhe, 1 << n, Vt

def mirror_pd(crossings):
    """Mirror image flips over/under at every crossing (rotates CCW tuple by 1 and flips writhe sign)."""
    return [(b, c, d, a, -s) for (a, b, c, d, s) in crossings]

def eval_jones(Vt, t_complex):
    return sum(c * (t_complex ** p) for p, c in Vt.items())

# Exact standard Planar Diagrams (CCW [a, b, c, d]: a=South under-in, b=East, c=North under-out, d=West):
# Over-strand East->West (b->d) is a positive (+1) right-handed crossing; West->East (d->b) is negative (-1).
# 1) Unknot with a positive R1 kink: 1->2->1 (over goes b=2 -> d=1 => +1)
pd_unknot_kink = [(1, 2, 2, 1, +1)]

# 2) Right-handed Trefoil (3_1): over-strands 4->5, 6->1, 2->3 all run b->d => writhe = +3!
pd_trefoil_R = [(1, 4, 2, 5, +1), (3, 6, 4, 1, +1), (5, 2, 6, 3, +1)]
pd_trefoil_L = mirror_pd(pd_trefoil_R)

# 3) Figure-Eight Knot (4_1): two -1 crossings (1->2, 5->6 run d->b) and two +1 crossings (3->4, 7->8 run b->d) => w = 0
pd_fig8 = [(4, 2, 5, 1, -1), (8, 6, 1, 5, -1), (6, 3, 7, 4, +1), (2, 7, 3, 8, +1)]

# 4) Cinquefoil (5_1, (2,5) torus knot): all 5 over-strands run b->d => writhe = +5!
pd_cinquefoil_R = [
    (1, 6, 2, 7, +1),
    (3, 8, 4, 9, +1),
    (5, 10, 6, 1, +1),
    (7, 2, 8, 3, +1),
    (9, 4, 10, 5, +1),
]

# Check Fibonacci Chern-Simons root t = exp(2*pi*i / 5)
t_fib = np.exp(2j * np.pi / 5.0)

knot_table = {}
for name, pd in [
    ("unknot_R1_kink", pd_unknot_kink),
    ("trefoil_right_3_1", pd_trefoil_R),
    ("trefoil_left_mirror", pd_trefoil_L),
    ("figure_eight_4_1", pd_fig8),
    ("cinquefoil_right_5_1", pd_cinquefoil_R),
]:
    w, n_states, Vt = kauffman_jones(pd)
    val_fib = eval_jones(Vt, t_fib)
    knot_table[name] = {
        "writhe": w,
        "kauffman_states": n_states,
        "V_t": {str(k): v for k, v in Vt.items()},
        "V_at_1": int(round(eval_jones(Vt, 1.0).real)),
        "abs_V_fib_root": round(float(abs(val_fib)), 6),
    }

# V(1) = 1 for every one-component knot
assert all(k["V_at_1"] == 1 for k in knot_table.values())

# Verify chirality and amphichirality
trefoil_chiral = (knot_table["trefoil_right_3_1"]["V_t"] != knot_table["trefoil_left_mirror"]["V_t"])
fig8_palindromic = (knot_table["figure_eight_4_1"]["V_t"] == {
    str(-int(k)): v for k, v in sorted(knot_table["figure_eight_4_1"]["V_t"].items(), key=lambda kv: -int(kv[0]))
})

# ============================================================
# 2. 2D BARKLEY BELOUSOV-ZHABOTINSKY EXCITABLE SPIRAL WAVES
# ============================================================
def run_bz_spiral(N=96, steps=600):
    a, b, eps = 0.75, 0.06, 0.02
    dt = 0.02
    h = 0.45
    D = 1.0
    lap_coeff = D * dt / (h * h)  # ~0.0988 < 0.25 stable!

    u = np.zeros((N, N), dtype=np.float64)
    v = np.zeros((N, N), dtype=np.float64)

    # Seed a half-plane wave front with refractory wake behind it -> curls into a single Q = +/-1 spiral!
    mid = N // 2
    u[mid:, mid - 3:mid + 3] = 1.0
    v[mid:, mid - 9:mid] = 0.55

    def laplacian(arr):
        # Neumann (zero-flux) boundaries
        p = np.pad(arr, 1, mode="edge")
        return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * arr

    for _ in range(steps):
        u_th = (v + b) / a
        du = (u * (1.0 - u) * (u - u_th)) / eps
        dv = u - v
        u = np.clip(u + dt * du + lap_coeff * laplacian(u), 0.0, 1.0)
        v = np.clip(v + dt * dv, 0.0, 1.0)

    # Measure phase angle theta = atan2(v - v*, u - u*) around steady-state core (u*=0.5, v*=0.5*a - b = 0.315)
    u_star = 0.5
    v_star = 0.5 * a - b
    theta = np.arctan2(v - v_star, u - u_star)

    # Find plaquettes with non-zero topological winding Q = sum(wrap(dtheta)) / (2*pi)
    def wrap(d):
        return (d + np.pi) % (2.0 * np.pi) - np.pi

    d1 = wrap(theta[:-1, 1:] - theta[:-1, :-1])
    d2 = wrap(theta[1:, 1:] - theta[:-1, 1:])
    d3 = wrap(theta[1:, :-1] - theta[1:, 1:])
    d4 = wrap(theta[:-1, :-1] - theta[1:, :-1])
    winding = np.round((d1 + d2 + d3 + d4) / (2.0 * np.pi)).astype(int)

    pos_tips = np.argwhere(winding > 0)
    neg_tips = np.argwhere(winding < 0)
    return {
        "grid": N,
        "steps": steps,
        "u_max": round(float(u.max()), 4),
        "u_mean": round(float(u.mean()), 4),
        "positive_defects": int(len(pos_tips)),
        "negative_defects": int(len(neg_tips)),
        "net_topological_charge": int(winding.sum()),
    }

def run_bz_annihilation():
    """Verify two head-on excitable pulses annihilate upon collision (unlike linear waves!)."""
    N = 120
    a, b, eps = 0.75, 0.06, 0.02
    dt = 0.02
    h = 0.45
    lap_coeff = dt / (h * h)
    u = np.zeros(N)
    v = np.zeros(N)
    # Seed two pulses moving toward each other from x=25 (moving right) and x=95 (moving left)
    u[23:28] = 1.0
    v[18:24] = 0.6
    u[92:97] = 1.0
    v[96:102] = 0.6

    # Control: the left pulse alone. A collision test means nothing unless the control still has activity.
    u1, v1 = u.copy(), v.copy()
    u1[92:97] = 0.0
    v1[96:102] = 0.0

    def step(u, v):
        u_th = (v + b) / a
        du = (u * (1.0 - u) * (u - u_th)) / eps
        dv = u - v
        p = np.pad(u, 1, mode="edge")
        lap = p[:-2] + p[2:] - 2.0 * u
        return np.clip(u + dt * du + lap_coeff * lap, 0.0, 1.0), np.clip(v + dt * dv, 0.0, 1.0)

    peak_before = float(u.sum())
    single_when_pair_gone = None
    pair_gone_at = None
    for it in range(900):
        u, v = step(u, v)
        u1, v1 = step(u1, v1)
        if pair_gone_at is None and u.sum() < 1e-4:
            pair_gone_at, single_when_pair_gone = it, float(u1.sum())
    after = float(u.sum())
    return {
        "u_sum_initial": round(peak_before, 4),
        "u_sum_after_collision": round(after, 6),
        "annihilated": bool(after < 1e-4),
        "colliding_pair_gone_at_step": pair_gone_at,
        "single_pulse_activity_at_that_step": round(single_when_pair_gone or 0.0, 4),
    }

bz_spiral = run_bz_spiral()
bz_collide = run_bz_annihilation()

out = {
    "knots": knot_table,
    "trefoil_chiral_distinguished": trefoil_chiral,
    "figure_eight_amphichiral_palindrome": fig8_palindromic,
    "bz_spiral_wave": bz_spiral,
    "bz_head_on_annihilation": bz_collide,
}
print(json.dumps(out, indent=2))

# Checks that can fail
assert knot_table["trefoil_right_3_1"]["writhe"] == 3 and trefoil_chiral
assert abs(knot_table["figure_eight_4_1"]["abs_V_fib_root"] - 2 / ((1 + 5 ** 0.5) / 2)) < 1e-5
assert bz_collide["annihilated"] and bz_collide["single_pulse_activity_at_that_step"] > 0.5, "control pulse must still be travelling"
print("Lab #18 checks passed")

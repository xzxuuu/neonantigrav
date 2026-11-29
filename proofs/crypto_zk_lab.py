"""
Verification lab for Island 4 (Cryptography & Zero-Knowledge Proofs):
1. Elliptic Curve E(F_p): y^2 = x^3 + 7 (mod p) (secp256k1 equation):
   - Exact prime group order n, Hasse bound check, 200/200 associativity checks
   - Exact Schnorr Zero-Knowledge Proof of discrete log (100/100 verified without revealing secret x)
2. Goldreich-Micali-Wigderson Interactive Zero-Knowledge Graph 3-Coloring:
   - Exact 10-vertex, 16-edge circumpunct web graph
   - Perfect zero-knowledge marginal uniformity & cheater soundness curve 1 - (1 - 1/|E|)^k
"""
import json
import numpy as np

rng = np.random.default_rng(256)

# ============================================================
# 1. ELLIPTIC CURVE E(F_p): y^2 = x^3 + 7 (mod p) & SCHNORR ZKP
# ============================================================
def is_prime(m):
    if m < 2:
        return False
    for d in range(2, int(m ** 0.5) + 1):
        if m % d == 0:
            return False
    return True

def ec_points(p, a=0, b=7):
    pts = []
    for x in range(p):
        rhs = (x * x * x + a * x + b) % p
        for y in range(p):
            if (y * y) % p == rhs:
                pts.append((x, y))
    return pts

# Find a crisp prime p near 70..107 where y^2 = x^3 + 7 (mod p) has PRIME group order n = len(pts) + 1!
chosen_p = None
chosen_pts = None
for p_cand in [79, 83, 89, 97, 101, 103, 107]:
    pts = ec_points(p_cand, 0, 7)
    order = len(pts) + 1
    if is_prime(order):
        chosen_p = p_cand
        chosen_pts = pts
        break

p = chosen_p
n_order = len(chosen_pts) + 1
hasse_bound = 2.0 * np.sqrt(p)
hasse_diff = abs(n_order - (p + 1))

def ec_add(P, Q, mod_p=p, a=0):
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2 and (y1 + y2) % mod_p == 0:
        return None
    if P == Q:
        lam = ((3 * x1 * x1 + a) * pow(2 * y1, -1, mod_p)) % mod_p
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % mod_p, -1, mod_p)) % mod_p
    x3 = (lam * lam - x1 - x2) % mod_p
    y3 = (lam * (x1 - x3) - y1) % mod_p
    return (x3, y3)

def ec_mul(k, P, mod_p=p):
    R = None
    Q = P
    k = k % n_order
    while k > 0:
        if k & 1:
            R = ec_add(R, Q, mod_p)
        Q = ec_add(Q, Q, mod_p)
        k >>= 1
    return R

# Verify associativity across 200 random triples
assoc_failures = 0
all_elems = [None] + chosen_pts
for _ in range(200):
    P = all_elems[int(rng.integers(0, n_order))]
    Q = all_elems[int(rng.integers(0, n_order))]
    R = all_elems[int(rng.integers(0, n_order))]
    if ec_add(ec_add(P, Q), R) != ec_add(P, ec_add(Q, R)):
        assoc_failures += 1

G = chosen_pts[0]
order_closure_ok = (ec_mul(n_order, G) is None) and (ec_mul(n_order - 1, G) == (G[0], (-G[1]) % p))

# Exact Schnorr ZKP over E(F_p)
schnorr_pass = 0
schnorr_cheat_pass = 0
for _ in range(100):
    x_secret = int(rng.integers(1, n_order))
    Y_pub = ec_mul(x_secret, G)
    # Honest prover: commit R = r*G, receive challenge c, respond s = (r + c*x) mod n
    r_nonce = int(rng.integers(1, n_order))
    R_comm = ec_mul(r_nonce, G)
    c_chal = int(rng.integers(1, n_order))
    s_resp = (r_nonce + c_chal * x_secret) % n_order
    # Verifier checks s*G == R + c*Y
    if ec_mul(s_resp, G) == ec_add(R_comm, ec_mul(c_chal, Y_pub)):
        schnorr_pass += 1
    # Cheater without x_secret guesses random s_fake
    s_fake = int(rng.integers(1, n_order))
    if ec_mul(s_fake, G) == ec_add(R_comm, ec_mul(c_chal, Y_pub)):
        schnorr_cheat_pass += 1

# ============================================================
# 2. ZERO-KNOWLEDGE GRAPH 3-COLORING (10-VERTEX, 16-EDGE CIRCUMPUNCT WEB)
# ============================================================
# 10 vertices: 0,1 = inner core pair; 2..9 = 8-node outer ring
EDGES_ZK = [
    # Outer ring (8 edges)
    (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 2),
    # Inner core edge (1 edge)
    (0, 1),
    # Spokes from core to ring (7 edges -> 16 total!)
    (0, 2), (0, 4), (0, 6), (0, 8),
    (1, 3), (1, 5), (1, 7),
]
# Valid 3-coloring in {0, 1, 2}:
# Core: 0->2, 1->0
# Outer ring alternates 0, 1 around 2..9? Check: 0 connects to 2,4,6,8 (so 2,4,6,8 != 2 -> color 0 or 1!)
# 1 (color 0) connects to 3,5,7 (so 3,5,7 != 0 -> color 1 or 2!)
# Set: 2:0, 3:1, 4:0, 5:1, 6:0, 7:1, 8:0, 9:2! Wait: check (8,9): 0!=2; (9,2): 2!=0; (0,2/4/6/8): 2!=0; (1,3/5/7): 0!=1; (0,1): 2!=0!
COLORS_SECRET = [2, 0, 0, 1, 0, 1, 0, 1, 0, 2]
conflicts = sum(1 for u, v in EDGES_ZK if COLORS_SECRET[u] == COLORS_SECRET[v])

# Verify perfect zero-knowledge marginal uniformity on a fixed edge across 12,000 random color permutations
perms = [
    (0, 1, 2), (0, 2, 1), (1, 0, 2),
    (1, 2, 0), (2, 0, 1), (2, 1, 0),
]
pair_counts = {}
for _ in range(12000):
    pi = perms[int(rng.integers(0, 6))]
    u, v = EDGES_ZK[0]
    pair = (pi[COLORS_SECRET[u]], pi[COLORS_SECRET[v]])
    pair_counts[pair] = pair_counts.get(pair, 0) + 1
freqs = np.array(list(pair_counts.values()), dtype=np.float64) / 12000.0
tv_dist_uniform_6 = 0.5 * float(np.sum(np.abs(freqs - 1.0 / 6.0)))

# The page's cheating colouring, and how often a random challenge catches it
COLORS_CHEAT = [2, 0, 0, 0, 0, 1, 0, 1, 0, 2]
bad_edges = [i for i, (u, v) in enumerate(EDGES_ZK) if COLORS_CHEAT[u] == COLORS_CHEAT[v]]
# Worst case for the verifier: a cheater with exactly one bad edge, (15/16)^45 survival
k_rounds = 45
cheat_survive_exact = (1.0 - 1.0 / len(EDGES_ZK)) ** k_rounds
mc_caught = 0
page_cheat_caught = 0
for _ in range(4000):
    picks = rng.integers(0, len(EDGES_ZK), size=k_rounds)
    mc_caught += bool(np.any(picks == 0))
    page_cheat_caught += int(picks[0]) in bad_edges  # one round against the page's cheater

out = {
    "elliptic_curve_secp_mod_p": {
        "equation": f"y^2 = x^3 + 7 (mod {p})",
        "prime_p": p,
        "prime_group_order_n": n_order,
        "hasse_diff_vs_bound": [round(hasse_diff, 3), round(float(hasse_bound), 3)],
        "generator_G": list(G),
        "associativity_failures_of_200": assoc_failures,
        "exact_order_closure": order_closure_ok,
        "schnorr_honest_pass_of_100": schnorr_pass,
        "schnorr_cheater_pass_of_100": schnorr_cheat_pass,
    },
    "zk_graph_3coloring": {
        "vertices": len(COLORS_SECRET),
        "edges": len(EDGES_ZK),
        "secret_coloring_conflicts": conflicts,
        "page_cheater_bad_edges": len(bad_edges),
        "page_cheater_caught_per_random_round": round(page_cheat_caught / 4000.0, 4),
        "zk_marginal_tv_from_uniform_6": round(tv_dist_uniform_6, 4),
        "cheater_caught_45_rounds_exact": round(1.0 - cheat_survive_exact, 4),
        "cheater_caught_45_rounds_mc": round(mc_caught / 4000.0, 4),
    },
}
print(json.dumps(out, indent=2))

# Checks that can fail
assert (p, n_order) == (79, 67) and assoc_failures == 0 and order_closure_ok
assert schnorr_pass == 100 and schnorr_cheat_pass <= 8  # a guess succeeds with probability about 1/67
assert conflicts == 0 and len(bad_edges) == 3
assert abs(page_cheat_caught / 4000.0 - 3 / 16) < 0.025
assert abs(mc_caught / 4000.0 - (1.0 - cheat_survive_exact)) < 0.02
print("Lab #06 checks passed (a toy 67-element group: no security, no commitments)")

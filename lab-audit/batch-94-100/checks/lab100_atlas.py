"""Lab 100 independent recomputation from the project's own data files (own code; nothing written).
Run: python3 lab-audit/batch-94-100/checks/lab100_atlas.py <project root>"""
import json, os, re, sys, hashlib, itertools, ast, collections
import numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else "."
m = json.load(open(f"{R}/data/labs.json")); a = json.load(open(f"{R}/data/centennial_atlas.json"))
labs = m["labs"]; N = len(labs); idx = {l["id"]: i for i, l in enumerate(labs)}

def graph(nlab, cross):
    sub = labs[:nlab]; A = np.zeros((nlab, nlab)); groups = collections.defaultdict(list)
    for i, l in enumerate(sub): groups[l["c"]].append(i)
    ring = set()
    for g in groups.values():
        for k in range(len(g)):
            if len(g) > 1: ring.add(frozenset((g[k], g[(k+1) % len(g)])))
    cr = set(frozenset((idx[p[0]], idx[p[1]])) for p in cross if p[0] != p[1] and idx[p[0]] < nlab and idx[p[1]] < nlab)
    for e in ring | cr:
        if len(e) == 2:
            u, v = tuple(e); A[u, v] = A[v, u] = 1
    return A, ring, cr
def lam2(A):
    d = A.sum(1); s = 1/np.sqrt(d); return np.linalg.eigvalsh(np.eye(len(d)) - s[:, None]*A*s[None, :])

A, ring, cr = graph(N, m["cross"]); d = A.sum(1); ev = lam2(A); E = int(d.sum()/2)
print("== counts ==")
print(f"  labs {N}; html on disk {len([f for f in os.listdir(R+'/labs') if f.endswith('.html')])}; py on disk {len([f for f in os.listdir(R+'/proofs') if f.endswith('.py')])}; distinct py named by manifest {len(set(l['py'] for l in labs))}")
dup = [k for k, v in collections.Counter(l['py'] for l in labs).items() if v > 1]
print(f"  shared scripts: {[(k, [l['num'] for l in labs if l['py']==k]) for k in dup]}")
print(f"  scripts not belonging to any lab: {sorted(set(f for f in os.listdir(R+'/proofs') if f.endswith('.py')) - set(l['py'] for l in labs))}")
print(f"  cross pairs listed {len(m['cross'])}, distinct {len(cr)}; ring edges {len(ring)}; ring&cross {len(ring & cr)}; total edges {E}")
cross_const = sum(1 for e in cr for u, v in [tuple(e)] if labs[u]['c'] != labs[v]['c'])
print(f"  page says '550+ cross-domain bridges': bridges={len(cr)}, of which join different constellations={cross_const}")

print("== spectrum ==")
tri = int(round(np.trace(A@A@A)/6))
print(f"  lambda2={ev[1]:.5f} lambda_max={ev[-1]:.5f} triangles={tri}")
w, V = np.linalg.eigh(np.eye(N) - (1/np.sqrt(d))[:, None]*A*(1/np.sqrt(d))[None, :])
order = np.argsort(V[:, 1]/np.sqrt(d)); best = 9
for k in range(1, N):
    S = np.zeros(N, bool); S[order[:k]] = True
    cut = A[S][:, ~S].sum(); best = min(best, cut/min(d[S].sum(), d[~S].sum()))
print(f"  sweep-cut h={best:.4f} (an UPPER bound on the Cheeger constant h(G), not h(G) itself)")
# local search for a better cut than the sweep
rng = np.random.default_rng(1); bl = best
def h_of(S):
    vs = d[S].sum(); return 9 if not 0 < vs < d.sum() else A[S][:, ~S].sum()/min(vs, d.sum()-vs)
starts = [np.isin(np.arange(N), order[:k]) for k in range(5, 96, 5)] + [np.array([l['c'] == c for l in labs]) for c in set(l['c'] for l in labs)]
for S in starts:
    S = S.copy(); cur = h_of(S)
    while True:
        trials = []
        for i in range(N):
            S[i] ^= True; trials.append(h_of(S)); S[i] ^= True
        j = int(np.argmin(trials))
        if trials[j] >= cur - 1e-12: break
        S[j] ^= True; cur = trials[j]
    bl = min(bl, cur)
print(f"  best cut found by local search: h <= {bl:.4f}")
gaps = np.diff(ev[1:]); r = np.minimum(gaps[1:], gaps[:-1])/np.maximum(gaps[1:], gaps[:-1])
print(f"  <r>={r.mean():.4f} from {len(r)} ratios, standard error {r.std()/np.sqrt(len(r)):.3f} (GOE 0.531, GUE 0.600, Poisson 0.386)")
deg_seq = d.astype(int); rr = []
for s in range(40):                                  # degree-preserving rewiring
    g = np.random.default_rng(s); edges = [tuple(x) for x in np.argwhere(np.triu(A))]; es = set(edges)
    for _ in range(6000):
        i, j = g.choice(len(edges), 2, replace=False); (p, q), (u, v) = edges[i], edges[j]
        e1, e2 = tuple(sorted((p, v))), tuple(sorted((u, q)))
        if len({p, q, u, v}) == 4 and e1 not in es and e2 not in es:
            es -= {edges[i], edges[j]}; es |= {e1, e2}; edges[i], edges[j] = e1, e2
    B = np.zeros_like(A)
    for u, v in es: B[u, v] = B[v, u] = 1
    gp = np.diff(lam2(B)[1:]); rr.append(np.mean(np.minimum(gp[1:], gp[:-1])/np.maximum(gp[1:], gp[:-1])))
print(f"  40 random graphs with the same degrees: <r> mean {np.mean(rr):.3f}, range {min(rr):.3f}-{max(rr):.3f}")
F = [4-d[u]-d[v]+3*(A[u]@A[v]) for u, v in np.argwhere(np.triu(A))]
print(f"  Forman min {min(F):.0f} max {max(F):.0f} mean {np.mean(F):.2f}")
alpha = .85; P = A/d[:, None]; pi = np.linalg.solve(np.eye(N)-alpha*P.T, np.full(N, (1-alpha)/N)); it = np.full(N, 1/N)
for k in range(159): it = alpha*P.T@it + (1-alpha)/N
print(f"  PageRank L1 err after 159 its {np.abs(it-pi).sum():.2e}")

print("== typed '50 -> 100' milestones vs recomputation (first n labs + cross pairs among them / first b pairs) ==")
for ms in a["milestones"]:
    n, b = ms["labs"], ms["bridges"]
    A1 = graph(n, m["cross"][:b])[0]; A2, _, cr2 = graph(n, m["cross"])
    print(f"  {ms['label']:15s} n={n:3d} typed b={b} lambda2={ms['fiedler']}:  first-b pairs -> {lam2(A1)[1]:.5f} ;  all {len(cr2)} pairs among first n -> {lam2(A2)[1]:.5f}")

print("== spines / lab 100 ==")
sp = [s["id"] for s in m["spines"]]
print("  labs carrying all 5 spine tags:", [l["num"] for l in labs if len(l.get("sp", [])) == len(sp)], "(hand-typed tags in data/labs.json)")
c = idx["centennial"]; nb = collections.Counter(labs[j]["c"] for j in np.nonzero(A[c])[0])
print(f"  lab 100 degree {int(d[c])}; neighbour constellations {len(nb)}/8: {dict(nb)}")

print("== Merkle seal: is the stored value that of today's files? ==")
def root(h):
    L = [bytes.fromhex(x) for x in h]
    while len(L) > 1:
        if len(L) % 2: L.append(L[-1])
        L = [hashlib.sha256(L[i]+L[i+1]).digest() for i in range(0, len(L), 2)]
    return L[0].hex()
mm = root([hashlib.sha256(json.dumps({k: l[k] for k in ("num", "id", "file", "py", "c")}, sort_keys=True).encode()).hexdigest() for l in labs])
py = sorted(f for f in os.listdir(R+"/proofs") if f.endswith(".py"))
mp = root([hashlib.sha256(open(f"{R}/proofs/{f}", "rb").read()).hexdigest() for f in py])
seal = hashlib.sha256((mm+mp).encode()).hexdigest()
for n_, now, st in (("manifest root", mm, a["meta"]["merkleManifest"]), ("proofs root", mp, a["meta"]["merkleProofs"]), ("seal", seal, a["meta"]["centennialSeal"])):
    print(f"  {n_:13s} now {now[:16]}  stored {st[:16]}  {'MATCH' if now == st else 'DIFFERENT'}")
print("  (the seal covers no HTML file at all)")

print("== what 'verified' means ==")
noassert, unparsable = [], []
for f in py:
    try: t = ast.parse(open(f"{R}/proofs/{f}", encoding="utf-8").read())
    except SyntaxError: unparsable.append(f); continue
    if not any(isinstance(n, (ast.Assert, ast.Raise)) for n in ast.walk(t)): noassert.append(f)
print(f"  scripts with no assert/raise statement at all: {len(noassert)}/{len(py)}; syntax errors: {unparsable}")
src = open(f"{R}/proofs/centennial_circumloop_lab.py").read()
print("  compiler runs other scripts?", any(s in src for s in ("subprocess", "runpy", "importlib", "exec(", "os.system")))
ext = []
for dp, _, fs in itertools.chain(os.walk(R+"/labs"), os.walk(R+"/shared")):
    for f in fs:
        t = open(os.path.join(dp, f), errors="ignore").read()
        if re.search(r"(?:src|href)\s*=\s*['\"](?:https?:)?//|fetch\(\s*['\"]https?:|@import\s+url\(['\"]?https?:", t) and f.endswith(".html"): ext.append(f)
print("  lab pages loading external URLs:", ext)
print("== line counts vs data/labs.json stats ==")
hl = sum(open(f"{R}/labs/{l['file']}", "rb").read().count(b"\n") for l in labs); pl = sum(open(f"{R}/proofs/{f}", "rb").read().count(b"\n") for f in py)
print(f"  html lines {hl} (stats {m['stats']['htmlLoc']}); py lines {pl} (stats {m['stats']['pyLoc']})")

print("== paths, matrices, heat kernel ==")
from scipy.sparse.csgraph import shortest_path
from scipy.linalg import expm
D = shortest_path(A, unweighted=True); print(f"  mean path {D.sum()/(N*(N-1)):.4f}  diameter {int(D.max())}")
sm = [[sum(1 for l in labs if x in l.get('sp', []) and y in l.get('sp', [])) for y in sp] for x in sp]
print("  5x5 spine matrix matches stored:", sm == a["spineMatrix"])
cn = a["constNames"]; cm = a["constMatrix"]
print(f"  8x8 'bridge' matrix: diagonal sum {sum(cm[i][i] for i in range(8))} + upper triangle {sum(cm[i][j] for i in range(8) for j in range(i+1, 8))} = {E} edges, i.e. it includes the {len(ring)} artificial ring edges (not only the {len(cr)} bridges)")
Dm = 1/np.sqrt(d); Ls = np.eye(N) - Dm[:, None]*A*Dm[None, :]
Prw = np.diag(Dm) @ expm(-1.0*Ls) @ np.diag(1/Dm); print(f"  heat kernel row-sum error at tau=1: {np.abs(Prw.sum(1)-1).max():.1e}")
x = np.zeros(N); x[c] = 1
for k in range(1, 86): x = 0.78*x + 0.22*(A/d[None, :]) @ x
y = np.diag(1/Dm) @ expm(-0.22*85*Ls) @ np.diag(Dm); y = y[:, c]
print(f"  page 'e^-tL pulse' is a lazy random walk; after 85 steps its total-variation distance to e^(-18.7 L) is {0.5*np.abs(x-y).sum():.1e}")
x = np.zeros(N); x[c] = 1
for k in range(1, 6): x = 0.78*x + 0.22*(A/d[None, :]) @ x
y = (np.diag(1/Dm) @ expm(-0.22*5*Ls) @ np.diag(Dm))[:, c]; print(f"  after 5 steps: {0.5*np.abs(x-y).sum():.3f}")
print(f"  spectral dimension at tau=1: {2*(ev*np.exp(-ev)).sum()/np.exp(-ev).sum():.3f}")

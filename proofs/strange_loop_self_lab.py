import glob
import json
import math
import re
from collections import Counter
import numpy as np

# ============================================================
# 1. EXACT LAMBDA-CALCULUS Z-COMBINATOR (STRICT Y-COMBINATOR)
#    Computing Fibonacci & Factorial purely from anonymous functions
#    (Zero named recursion: Z f = (λx. f(λv. x x v))(λx. f(λv. x x v)))
# ============================================================
Z = lambda f: (lambda x: f(lambda v: x(x)(v)))(lambda x: f(lambda v: x(x)(v)))

fib_anonymous = Z(lambda self: lambda n: n if n < 2 else self(n - 1) + self(n - 2))
fib_seq = [fib_anonymous(k) for k in range(1, 13)]
phi_from_Z = fib_seq[-1] / fib_seq[-2]

# Kleene's Recursion Theorem: an exact fixed-point Quine (eval(Q) == Q)
quine_src = 's = %r; result = s %% s'
ns = {}
exec(quine_src % quine_src, ns)
quine_exact_match = (ns["result"] == (quine_src % quine_src))

# ============================================================
# 2. STRANGE LOOP SELF-ANALYSIS OF OUR OWN ⊙ CORPUS
#    Inspect all Python labs & HTML prose generated in this session
#    to measure Zipf's Law, Heaps' Law, Shannon Entropy, & Concept Graph!
# ============================================================
base_dir = "/Users/m/.gemini/antigravity/brain/7b1edf7f-4800-4cce-bc12-f565433ca6b0"
files = sorted(glob.glob(f"{base_dir}/*.html") + glob.glob(f"{base_dir}/scratch/*.py"))

# Extract human-readable text + comments + labels (strip pure hex/numeric noise)
all_words = []
doc_texts = []
for fp in files:
    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    # Keep alphabetic words of length >= 2 (lowercase)
    words = re.findall(r"[a-zA-Z]{2,}", raw.lower())
    all_words.extend(words)
    doc_texts.append((fp.split("/")[-1], set(words)))

# Measure Zipf's Law: frequency(rank) ~ C * rank^(-alpha) over ranks 5..300
counts = Counter(all_words)
ranked = counts.most_common(400)
ranks = np.arange(1, len(ranked) + 1, dtype=np.float64)
freqs = np.array([c for _, c in ranked], dtype=np.float64)

# Fit log(freq) = -alpha * log(rank) + c on ranks 5..250
r_fit = ranks[4:250]
f_fit = freqs[4:250]
zipf_alpha, zipf_intercept = np.polyfit(np.log(r_fit), np.log(f_fit), 1)
zipf_alpha = float(-zipf_alpha)
r2_zipf = float(np.corrcoef(np.log(r_fit), np.log(f_fit))[0, 1] ** 2)

# Measure Heaps' Law: unique vocabulary V(N) ~ K * N^beta as tokens stream in
seen = set()
heaps_N = []
heaps_V = []
step_sz = max(1, len(all_words) // 40)
for idx, w in enumerate(all_words, 1):
    seen.add(w)
    if idx % step_sz == 0:
        heaps_N.append(idx)
        heaps_V.append(len(seen))
heaps_beta = float(np.polyfit(np.log(heaps_N[3:]), np.log(heaps_V[3:]), 1)[0])

# Shannon Unigram Entropy H_1 and Character Entropy H_char
total_w = len(all_words)
p_w = np.array(list(counts.values()), dtype=np.float64) / total_w
H_word = float(-np.sum(p_w * np.log2(p_w)))

# Build Concept Resonance Graph across our 12 core thematic pillars
CONCEPTS = [
    ("quantum", ["quantum", "qubit", "qubits", "hilbert", "berry", "bell"]),
    ("gravity", ["gravity", "black", "hole", "schwarzschild", "horizon", "wormhole"]),
    ("primes",  ["prime", "primes", "zeta", "riemann", "euler", "shor"]),
    ("hyperbolic", ["poincare", "hyperbolic", "lorentz", "geodesic", "geodesics"]),
    ("chaos",   ["chaos", "chaotic", "gue", "lyapunov", "feigenbaum", "sinai"]),
    ("golden",  ["phi", "golden", "fibonacci", "penrose", "icosahedron", "pentagon"]),
    ("neural",  ["attention", "neural", "superposition", "diffusion", "score"]),
    ("topology",["hopf", "braid", "anyon", "surface", "mwpm", "syndrome"]),
    ("entropy", ["entropy", "page", "krylov", "ising", "critical", "fisher"]),
    ("turing",  ["turing", "rule", "morphogenesis", "kuramoto", "chimera"]),
]

concept_docs = {}
for cname, kws in CONCEPTS:
    matched = set()
    for fname, wset in doc_texts:
        if any(kw in wset for kw in kws):
            matched.add(fname)
    concept_docs[cname] = matched

edges = []
for i in range(len(CONCEPTS)):
    for j in range(i + 1, len(CONCEPTS)):
        c1, c2 = CONCEPTS[i][0], CONCEPTS[j][0]
        shared = len(concept_docs[c1] & concept_docs[c2])
        if shared > 0:
            edges.append([i, j, shared])

# Export Zipf curve sample (40 log-spaced points) + concept graph for live visualization
zipf_idx = sorted(set(int(round(x)) for x in np.geomspace(1, min(350, len(ranked)), 45)))
zipf_pts = [[int(i), int(ranked[i - 1][1]), ranked[i - 1][0]] for i in zipf_idx]

out = {
    "n_artifacts_analyzed": len(files),
    "total_tokens_analyzed": total_w,
    "unique_vocab": len(counts),
    "zipf_exponent_alpha": round(zipf_alpha, 4),
    "zipf_r_squared": round(r2_zipf, 4),
    "heaps_exponent_beta": round(heaps_beta, 4),
    "shannon_word_entropy_bits": round(H_word, 4),
    "Z_combinator_fibonacci_1_to_12": fib_seq,
    "Z_combinator_phi_ratio": round(phi_from_Z, 6),
    "kleene_quine_self_match": quine_exact_match,
    "concept_doc_counts": {k: len(v) for k, v in concept_docs.items()},
    "viz": {
        "zipf_pts": zipf_pts,
        "zipf_alpha": round(zipf_alpha, 4),
        "zipf_intercept": round(float(zipf_intercept), 4),
        "concepts": [[c[0], len(concept_docs[c[0]])] for c in CONCEPTS],
        "edges": edges
    }
}

with open(f"{base_dir}/scratch/strange_loop_results.json", "w") as f:
    json.dump(out, f)

print(json.dumps({k: v for k, v in out.items() if k != "viz"}, indent=2))

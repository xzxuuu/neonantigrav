import glob
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path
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
# The corpus lives outside the repository; give its folder as the first argument to use another copy.
# The published figures are for the 34 files created first (more were added there later).
base_dir = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("NEONANTIGRAV_CORPUS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "corpus"))
found = glob.glob(f"{base_dir}/*.html") + glob.glob(f"{base_dir}/scratch/*.py")
files = sorted(sorted(found, key=lambda f: getattr(os.stat(f), "st_birthtime", os.stat(f).st_mtime))[:34])
HAVE_CORPUS = len(files) == 34

# Every run of two or more letters, from the whole source of each file (code included)
all_words = []
doc_texts = []
for fp in files:
    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    # Keep alphabetic words of length >= 2 (lowercase)
    words = re.findall(r"[a-zA-Z]{2,}", raw.lower())
    all_words.extend(words)
    doc_texts.append((fp.split("/")[-1], set(words)))

out = None
if HAVE_CORPUS:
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

    print(json.dumps({k: v for k, v in out.items() if k != "viz"}, indent=2))
else:
    print("corpus not found: word statistics not rechecked")

# ============================================================
# Checks that can fail
# ============================================================
assert fib_seq[:6] == [1, 1, 2, 3, 5, 8] and abs(phi_from_Z - (1 + 5 ** 0.5) / 2) < 1e-3 and quine_exact_match
page = (Path(__file__).resolve().parent.parent / "labs" / "strange_loop_viz.html").read_text()
typed_pts = re.search(r"const ZIPF_PTS = (\[\[.*?\]\]);", page).group(1)
typed_concepts = re.findall(r"\['(\w+)', (\d+)\]", page.split("const REMAP")[0])
if out:
    assert out["total_tokens_analyzed"] == 37774 and out["unique_vocab"] == 2750
    assert abs(out["zipf_exponent_alpha"] - 0.855) < 5e-4
    assert json.loads(typed_pts.replace("'", '"')) == out["viz"]["zipf_pts"]
    assert {k: int(v) for k, v in typed_concepts} == out["concept_doc_counts"]
    words_by_file = [re.findall(r"[a-zA-Z]{2,}", open(f, errors="ignore").read().lower()) for f in files]
    betas = []
    shuffler = random.Random(1)
    for trial in range(6):
        order = words_by_file if trial == 0 else shuffler.sample(words_by_file, len(words_by_file))
        seen_w, ns_, vs_, count = set(), [], [], 0
        for doc in order:
            for w in doc:
                count += 1
                seen_w.add(w)
                if count % step_sz == 0:
                    ns_.append(count)
                    vs_.append(len(seen_w))
        betas.append(float(np.polyfit(np.log(ns_[3:]), np.log(vs_[3:]), 1)[0]))
    assert 0.45 < min(betas) and max(betas) < 0.7 and max(betas) - min(betas) > 0.08
    print(json.dumps({"heaps_beta_over_file_orders": [round(b, 3) for b in betas]}))
if shutil.which("node"):
    cut = lambda a, b: page[page.index(a):page.index(b)]
    js = "\n".join([
        cut("    const Z = (f)", "    let selectedNode"),
        "console.log(JSON.stringify({ fib: [1,2,3,4,5,6,7,8].map(fibZ), quine: runQuine() === QUINE, length: QUINE.length }));",
    ])
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert got["fib"] == fib_seq[:8] and got["quine"] and got["length"] > 40
    print(json.dumps({"page": got}))
else:
    print("node not found: page code not run")

print("Lab #46 checks passed")

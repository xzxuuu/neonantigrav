"""CPU rerun of #26's Pure Cartan-SO(16) passkey arm on a longer schedule, for ERRATA E615.

    python3 -B errata/d26_pure_longer.py SEED MULT OUT.json     # run from the repository root

Takes research/reviewer2_passkey_mps.py as written, moves it to the CPU (3 threads), keeps only the
"Pure Cartan-SO(16)" arm (not the Convex copy) and multiplies the step count of each curriculum stage
by MULT (1 = the saved 1,050 steps); the cosine schedule stretches with it, the 40-step warm-up does not.
"""
import json
import sys

seed, mult, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
src = open("research/reviewer2_passkey_mps.py").read().split("def main():")[0]


def sub(a, b):
    global src
    assert a in src, a
    src = src.replace(a, b)


sub('torch.device("mps" if torch.backends.mps.is_available() else "cpu")', 'torch.device("cpu")')
sub('torch.set_float32_matmul_precision("high")', 'torch.set_float32_matmul_precision("high"); torch.set_num_threads(3)')
sub("torch.manual_seed(42)\n        rng = np.random.default_rng(42)", "torch.manual_seed(SEED)\n        rng = np.random.default_rng(SEED)")
sub("    eval_Ts =", '    configs = [c for c in configs if c[0] == "Pure Cartan-SO(16) (0% KV)"]\n    eval_Ts =')
sub("    total_steps =", "    stages = [(n * MULT, t) for n, t in stages]\n    total_steps =")
g = {"SEED": seed, "MULT": mult, "__name__": "x"}
exec(src, g)
result = g["run_passkey_curriculum"]()
json.dump({"seed": seed, "steps": 1050 * mult, "models": result}, open(out, "w"), indent=1)

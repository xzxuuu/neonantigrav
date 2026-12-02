"""CPU rerun of #28's curriculum passkey test (one arm, another seed), for ERRATA E627-E634.

    python3 -I errata/d28_passkey_rerun.py SEED "ARM LABEL" OUT.json     # run from the repository root

ARM LABEL is a configs label in research/nope_so16_passkey_discovery.py, e.g. "Llama-3 (NoPE, 100% KV)" or
"3:1 SO(16) + NoPE (25% KV)". Takes run_module1_passkey() as written, moves it to the CPU (3 threads), replaces
seed 42 by SEED and keeps only that arm. The saved results are errata/d28_passkey_rerun_*.json.
"""
import sys, json
seed = int(sys.argv[1]); arm = sys.argv[2]
src = open('research/nope_so16_passkey_discovery.py').read().split('def run_module2_enwik8')[0]
src = src.replace('torch.device("mps" if torch.backends.mps.is_available() else "cpu")', 'torch.device("cpu")')
src = src.replace('torch.manual_seed(42)\n        rng = np.random.default_rng(42)', 'torch.manual_seed(SEED)\n        rng = np.random.default_rng(SEED)')
src = src.replace('torch.set_float32_matmul_precision("high")', 'torch.set_float32_matmul_precision("high"); torch.set_num_threads(3)')
src = src.replace('    eval_Ts = [256', '    configs = [c for c in configs if c[0] == ARM]\n    eval_Ts = [256')
g = {'SEED': seed, 'ARM': arm, '__name__': 'x', '__file__': 'research/nope_so16_passkey_discovery.py'}
exec(src, g)
r = g['run_module1_passkey']()
json.dump({'seed': seed, 'arm': arm, 'result': r}, open(sys.argv[3], 'w'), indent=1)

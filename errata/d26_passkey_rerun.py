"""CPU rerun of #26's curriculum passkey test (Llama-3 and 3:1 arms) with another seed, for ERRATA E617.

    python3 -I errata/d26_passkey_rerun.py SEED ARM OUT.json     # ARM: "Llama-3" or "3:1"; run from the repository root

Takes research/reviewer2_passkey_mps.py as written, moves it to the CPU (3 threads) and replaces seed 42 by SEED.
About 3 minutes for Llama-3 and 28 minutes for 3:1 per seed. The saved results are errata/d26_passkey_rerun.json.
"""
import sys,json,re
seed=int(sys.argv[1]); arm=sys.argv[2]
src=open('research/reviewer2_passkey_mps.py').read().split('def main():')[0]
src=src.replace('torch.device("mps" if torch.backends.mps.is_available() else "cpu")','torch.device("cpu")')
src=src.replace('torch.manual_seed(42)\n        rng = np.random.default_rng(42)','torch.manual_seed(SEED)\n        rng = np.random.default_rng(SEED)')
src=src.replace('torch.set_float32_matmul_precision("high")','torch.set_float32_matmul_precision("high"); torch.set_num_threads(3)')
g={'SEED':seed,'__name__':'x'}
exec(src,g)
orig=g['run_passkey_curriculum']
# restrict configs: patch by filtering list text
code=src.replace('    eval_Ts =','    configs=[c for c in configs if c[0].startswith(ARM)]\n    eval_Ts =')
g={'SEED':seed,'ARM':arm,'__name__':'x'}
exec(code,g)
r=g['run_passkey_curriculum']()
json.dump(r,open(f'{sys.argv[3]}','w'))

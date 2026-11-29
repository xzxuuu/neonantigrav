# Lab 61: the script's SAE with its seed and 8 others. Run from the project root: python3 -B <this file>
import re,io,contextlib,numpy as np
src=open('proofs/llm_interp_lab.py').read()
for seed in [137,0,1,2,3,4,5,6,7]:
    ns={'__name__':'x'};exec(src.replace('default_rng(137)',f'default_rng({seed})'),ns)
    f=io.StringIO()
    with contextlib.redirect_stdout(f): ns['verify_sae_disentanglement']()
    o=f.getvalue();print('seed',seed,re.findall(r'R\^2\s+= ([\d.]+)',o)[0],'R^2 |',re.findall(r'= (\d+/\d+)',o)[0],'recovered')

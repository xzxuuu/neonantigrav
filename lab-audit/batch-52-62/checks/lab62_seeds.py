# Lab 62: script's Edge-of-Stability and double-descent numbers across seeds, and the rows behind "21.4x". Run from the project root: python3 -B <this file>
import io,contextlib,re,numpy as np
src=open('proofs/scaling_eos_lab.py').read()
def run(code,fn):
    ns={'__name__':'x'};exec(code,ns);f=io.StringIO()
    try:
        with contextlib.redirect_stdout(f): ns[fn]()
        st='asserts pass'
    except AssertionError as e: st='ASSERT FAILS'
    return f.getvalue(),st
for seed in [11,0,1,2,3,4,5,6,7]:
    o,st=run(src.replace('default_rng(11)',f'default_rng({seed})'),'verify_edge_of_stability')
    print('EoS seed',seed,'ratios',re.findall(r'\(([\d.]+) x 2/eta\)',o),'LR-drop jump',re.findall(r'\(([\d.]+)x jump',o),st)
for seed in [42,0,1,2,3,4]:
    o,st=run(src.replace('default_rng(42)',f'default_rng({seed})'),'verify_double_descent')
    print('DD seed',seed,'|',re.findall(r'([\d.]+)x reduction',o),re.findall(r'\|gamma-1\|>=0.12\): ([\d.]+%)',o),st)
o,_=run(src,'verify_double_descent')
print('\n'.join(l for l in o.splitlines() if l.strip().startswith(('0.98','1.02','Interp'))))

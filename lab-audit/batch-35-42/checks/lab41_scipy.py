# Compares the page's Hungarian cost with scipy. Run: python3 lab41_scipy.py <dir used with lab41_page.js>
import json,sys,glob,numpy as np
from scipy.optimize import linear_sum_assignment
for f in sorted(glob.glob(sys.argv[1]+'/lab41_*.json')):
    d=json.load(open(f));C=np.array(d['C']);r,c=linear_sum_assignment(C);print(f.split('/')[-1],'page cost - scipy optimum =',d['cost']-C[r,c].sum())

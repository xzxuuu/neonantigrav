# python3 lab-audit/batch-18-24/checks/lab18_script_annihilation_control.py
# Control for the proof script's 1D "annihilation" test: does ONE pulse also vanish in 900 steps?
import numpy as np
def run(two, steps=900):
    N=120; u=np.zeros(N); v=np.zeros(N); u[23:28]=1; v[18:24]=.6
    if two: u[92:97]=1; v[96:102]=.6
    gone=None
    for k in range(steps):
        p=np.pad(u,1,mode="edge"); lap=p[:-2]+p[2:]-2*u
        du=u*(1-u)*(u-(v+.06)/.75)/.02; dv=u-v
        u=np.clip(u+.02*du+.02/.45**2*lap,0,1); v=np.clip(v+.02*dv,0,1)
        if gone is None and u.sum()<1e-4: gone=k
    return u.sum(), gone
for two in (False,True): print("pulses", 2 if two else 1, "final sum %.4g, first step with sum<1e-4: %s" % run(two))

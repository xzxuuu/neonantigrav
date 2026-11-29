# Own check of lab 47 (numpy). Run: python3 lab47_active.py <repo root>
import sys, re, math, json, numpy as np
root=sys.argv[1]; src=open(root+"/proofs/active_inference_lab.py").read(); html=open(root+"/labs/active_inference_viz.html").read()
body=src[:src.index('res_passive = run_agent')]
def script(seed=2026, passive_noise=0.14, pi_p=1.2):
    s=body.replace("default_rng(2026)",f"default_rng({seed})").replace("0.0, 0.14, size=2",f"0.0, {passive_noise}, size=2").replace("pi_p = 1.2",f"pi_p = {pi_p}")
    ns={}; exec(s,ns); p=ns["run_agent"]("passive"); ns["run_agent"]("perception_only"); a=ns["run_agent"]("active"); return a,p   # same order as the script (shared RNG)
a,p=script(); print("script defaults: F active %.4f passive %.4f ratio %.2f"%(a["mean_free_energy_nats"],p["mean_free_energy_nats"],p["mean_free_energy_nats"]/a["mean_free_energy_nats"]))
r=[(lambda a,p:p["mean_free_energy_nats"]/a["mean_free_energy_nats"])(*script(s)) for s in range(200)]
print("script ratio over 200 seeds: median %.1f, 5%%-95%% %.1f..%.1f, min %.1f max %.1f"%(np.median(r),*np.percentile(r,[5,95]),min(r),max(r)))
for pn in (0.04,0.14,0.30):
    a,p=script(passive_noise=pn); print("  passive jitter %.2f -> ratio %.1f"%(pn,p["mean_free_energy_nats"]/a["mean_free_energy_nats"]))
x={}; exec(body,x); a=x["run_agent"]("active"); p=x["run_agent"]("passive")
print("same script, only the run order swapped (active first): ratio %.1f"%(p["mean_free_energy_nats"]/a["mean_free_energy_nats"]))
for k in ("const fAct","const fPas","const predErr","const surpAct","const dBits"): print("page:",[l.strip() for l in html.splitlines() if k in l][0])
def page(sigma,seed,frames=6000):
    g=np.random.default_rng(seed); t=0; ax,ay,mx,my=-1.4,-.6,0,0; px,py=-1.2,.8; A=[];P=[];bits=0
    for i in range(frames):
        t+=.032; ox,oy=1.35*math.cos(t*.72),.95*math.sin(t*.95)
        dx,dy=ox-ax,oy-ay; sx,sy=dx+g.standard_normal()*sigma,dy+g.standard_normal()*sigma
        ux,uy=.22*(sx-mx),.22*(sy-my); mx+=ux; my+=uy; bits+=.5*math.log2(1+(ux*ux+uy*uy)/(sigma**2+.01))
        ax=min(2.4,max(-2.4,ax+.075*mx+g.standard_normal()*.012)); ay=min(1.85,max(-1.85,ay+.075*my+g.standard_normal()*.012))
        px+=g.standard_normal()*.065; py+=g.standard_normal()*.065
        if abs(px)>2.35: px*=.92
        if abs(py)>1.80: py*=.92
        A.append(min(18,.35*.5*((sx-mx)**2+(sy-my)**2)/(sigma**2+.05)+.65*(dx*dx+dy*dy)))
        P.append(min(18,.65*((ox-px)**2+(oy-py)**2)+1.2))
    return np.mean(A[200:]),np.mean(P[200:]),bits/frames
for sig in (0.05,0.30,0.90):
    R=np.array([page(sig,s) for s in range(10)]).mean(0)
    print(f"page rules, noise={sig:.2f}: mean 'F' active {R[0]:.3f}, passive {R[1]:.3f}, ratio {R[1]/R[0]:.1f}x ; 'bits' per frame {R[2]:.3f}")

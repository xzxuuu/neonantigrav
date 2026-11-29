# Own check of lab 49 (numpy). Run: python3 lab49_grokking.py <repo root> [<grokking_data.json written by the script>]
# (the script writes to a hard-coded .gemini path: point it elsewhere in a copy before running it)
import sys, re, json, numpy as np
root=sys.argv[1]; html=open(root+"/labs/grokking_circle_viz.html").read()
D=json.loads(re.search(r"const DATA = (\{.*?\});\n",html).group(1)); p=D["p"]; H=D["history"]
if len(sys.argv)>2:
    S=json.load(open(sys.argv[2]))
    print("page DATA = fresh script output:",D==S)
    if D!=S:
        print("  max |history diff|",max(abs(a[k]-b[k]) for a,b in zip(D["history"],S["history"]) for k in a),
              "; max |xy diff| at 2800",np.abs(np.array(D["snapshots"]["ep_2800"]["xy"])-np.array(S["snapshots"]["ep_2800"]["xy"])).max())
first=lambda k,v: next((r["ep"] for r in H if r[k]>=v),None)
print("train first 99%%: ep %s; train first exactly 100%%: ep %s; test first 50%%/99%%: %s/%s; first test %.1f%% last %.1f%%"%(first("tr_acc",.99),first("tr_acc",1.0),first("te_acc",.5),first("te_acc",.99),100*H[0]["te_acc"],100*H[-1]["te_acc"]))
print("train accuracy at ep 105 =",[r["tr_acc"] for r in H if r["ep"]==105])
print("purity vs test accuracy:",[(r["ep"],r["purity"],r["te_acc"]) for r in H if r["ep"] in (1,105,210,350,490,700,910,1400,2800)])
for k,s in D["snapshots"].items():
    xy=np.array(s["xy"]); x,y=xy[:,0],xy[:,1]; w=s["dom_freq"]; n=np.arange(p)
    def coef(v): c=np.exp(-2j*np.pi*w*n/p)@v; return c, 2*abs(c)**2/p/((v-v.mean())**2).sum()
    cx,px=coef(x); cy,py=coef(y); dphi=np.degrees(np.angle(cy/cx))
    r=np.hypot(x,y); ang=np.arctan2(y,x)
    corr=np.corrcoef(x,y)[0,1]
    step=np.angle(np.exp(1j*np.diff(ang))); expect=2*np.pi*w/p
    err=min(np.abs(np.angle(np.exp(1j*(step-s_*expect)))).mean() for s_ in (1,-1))
    print(f"{k}: test {s['te_acc']:.3f} w={w} pair purities {px:.3f},{py:.3f} (page {s['pair_purities']}) phase between neurons {dphi:+.0f} deg, corr(x,y) {corr:+.2f}; radius CV {r.std()/r.mean():.3f} (min {r.min():.2f} max {r.max():.2f}); mean neuron purity {s['mean_neuron_purity']}")

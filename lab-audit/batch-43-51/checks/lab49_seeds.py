# Lab 49: other seeds, and how the plotted neuron pair is chosen. Run: python3 lab49_seeds.py <repo root>
import sys, io, contextlib, re, numpy as np
src=open(sys.argv[1]+"/proofs/grokking_circle_lab.py").read()
src=src[:src.index("# Persist full compact JSON")]
src=src[:src.rindex("full_data") if "full_data" in src else len(src)]
for seed in (137,0,1,2,3,4):
    ns={}; exec(src.replace("default_rng(137)",f"default_rng({seed})"),ns)
    s=ns["snapshots"]["ep_2800"]; E=ns["E"]; Ec=E-E.mean(0); F=np.abs(np.fft.rfft(Ec,axis=0))**2; F[0]=0
    best=F.argmax(0); freqs,cnt=np.unique(best,return_counts=True); order=np.argsort(-cnt)
    n_dom=int((best==s["dom_freq"]).sum())
    print(f"seed {seed}: train99 ep {ns['ep_tr_99']}, test99 ep {ns['ep_te_99']}, final test {s['te_acc']:.3f}; plotted pair purity {s['pair_purities']}, mean {s['mean_neuron_purity']}, CV {s['raw_neuron_circle_cv']}; "
          f"neurons per top frequency: {[(int(freqs[i]),int(cnt[i])) for i in order[:5]]} -> pair picked from {n_dom} of 96")

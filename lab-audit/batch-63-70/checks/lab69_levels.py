# Lab 69: page's typed EXACT_LEVELS vs the true level counts, and the readouts they produce. run from project root.
import re, math, collections
h=open('labs/protein_folding_viz.html').read()
page={int(e):int(g) for e,g in re.findall(r"\{ E: (-?\d+),\s+g: (\d+) \}",h)}
src=open('proofs/protein_folding_lab.py').read(); ns={}; exec(src.replace('    main()','    pass'),ns)
W=ns['enumerate_saws_2d'](12); C=ns['precompute_topological_contacts'](W); true=collections.Counter(ns['evaluate_hp_landscape']('HPHPHPHPHHPH',C).tolist())
print('E     page   true'); [print(f'{e:3d} {page[e]:6d} {true[e]:6d}') for e in sorted(page,reverse=True)]
print('totals',sum(page.values()),sum(true.values()))
def th(g,T):
    w={e:n*math.exp(-(e+5)/T) for e,n in g.items()}; Z=sum(w.values()); a=sum((e+5)*v for e,v in w.items())/Z; b=sum((e+5)**2*v for e,v in w.items())/Z; return 100/Z,(b-a*a)/T/T
for T in (.20,.29,.32,.50):
    print('T=%.2f  P_nat page %.1f%% true %.1f%%   Cv page %.2f true %.2f'%(T,th(page,T)[0],th(true,T)[0],th(page,T)[1],th(true,T)[1]))
for n,g in (('page',page),('true',true)):
    Ts=[.08+i*.0005 for i in range(3000)]; print(n,'P=0.5 at T=%.3f'%min(Ts,key=lambda t:abs(th(g,t)[0]-50)),'Cv peak at T=%.3f'%max(Ts,key=lambda t:th(g,t)[1]))

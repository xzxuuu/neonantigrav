# Lab 66 checks. run from project root.
import re, unicodedata, math, ast, collections, numpy as np
src=open('proofs/lang_evolution_lab.py').read()
ns={}; exec(src.replace('if __name__ == "__main__":\n    main()',''),ns)
h=open('labs/lang_evolution_viz.html').read()
LANGS=ns['LANGS']
page=[ast.literal_eval(m) for m in re.findall(r"w: (\[[^\]]*\])",h)]
ex=ast.literal_eval('['+h.split('const EXTRA_SWADESH = [')[1].split('];')[0]+']')
def clean(s): return ''.join(c for c in unicodedata.normalize('NFD',s) if not unicodedata.combining(c)).replace('ß','ss').replace('œ','oe').lower()
def dist(rows):
    D=np.zeros((9,9))
    for i in range(9):
        for j in range(9):
            if i!=j: D[i,j]=np.mean([ns['norm_edit_dist'](r[i],r[j]) for r in rows])
    return D
for name,rows in [('script',list(ns['SWADESH'].values())),('page',[[clean(w) for w in r] for r in page]+ex)]:
    D=dist(rows); m,nw=ns['neighbor_joining'](D,LANGS)
    print(name,'rows',len(rows),'d(ES,PT)=%.3f d(DE,EN)=%.3f'%(D[4,5],D[7,8])); print('  newick:',re.sub(r':[0-9.]+','',nw))
# bootstrap stability of clades
rng=np.random.default_rng(1); rows=list(ns['SWADESH'].values()); c=collections.Counter()
for _ in range(500):
    D=dist([rows[i] for i in rng.integers(0,20,20)]); m,nw=ns['neighbor_joining'](D,LANGS)
    names=lambda s:frozenset(re.findall(r'[A-Z][a-z]+',s))
    cl=set()
    for a,b,_,_ in m: u=names(a)|names(b); cl.add(u); cl.add(frozenset(LANGS)-u)
    for k,s in [('DE+EN',{'German','English'}),('Romance4',{'Italian','Spanish','Portuguese','French'}),('Romance4+Latin',{'Italian','Spanish','Portuguese','French','Latin'})]:
        c[k]+=frozenset(s) in cl
print('bootstrap support /500:',dict(c))
print('compression formula: 100*(1-8/21)=%.1f'%(100*(1-8/21)),'(eau /o/=1, nuit=3, pied=2, poisson=2 typed; poisson /pwasɔ̃/ is 5 phonemes, pied /pje/ 3)')
print('with true phoneme counts o=1, nɥi=3, pje=3, pwasɔ̃=5: %.1f%%'%(100*(1-12/21)))
# Heaps/Zipf from page text
txt=h.split('const SHAK_TEXT = (')[1].split(').split(')[0]
words=''.join(re.findall(r'"([^"]*)"',txt)).split()
cnt=collections.Counter(words); f=sorted(cnt.values(),reverse=True)
def fit(x,y):
    s,i=np.polyfit(x,y,1); return s,1-((y-s*x-i)**2).sum()/((y-y.mean())**2).sum()
def heaps(ws,start=15,step=6):
    seen=set(); t=[]; v=[]
    for i,w in enumerate(ws,1):
        seen.add(w)
        if i>=start and i%step==0: t.append(i); v.append(len(seen))
    return fit(np.log(t),np.log(v))
nz=[(r+1,k) for r,k in enumerate(f) if k>=2]
za=fit(np.log([a for a,_ in nz]),np.log([b for _,b in nz])); zall=fit(np.log(np.arange(1,len(f)+1)),np.log(f))
print('page N=%d V=%d top=%s'%(len(words),len(cnt),cnt.most_common(2)),'Heaps beta %.3f R2 %.4f'%heaps(words),'Zipf(f>=2) alpha %.3f R2 %.3f'%(-za[0],za[1]),'Zipf(all ranks) alpha %.3f R2 %.3f'%(-zall[0],zall[1]))
sh=list(words); rng.shuffle(sh); print('shuffled-word control: Heaps beta %.3f R2 %.4f'%heaps(sh))
D=ns; db=[("kingly","royal"),("ask","interrogate"),("begin","commence"),("freedom","liberty"),("cow","beef"),("house","mansion"),("deep","profound"),("red","incarnadine")]
print('page 8 shown doublets ratio %.2f'%(sum(len(b) for a,b in db)/sum(len(a) for a,b in db)),'(page headline 1.85 is from 18 script pairs)')
# GVS gap along slider
for yr in (1400,1500,1600,1640,1660,1680,1700):
    L=lambda a,b,t:(a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t)
    me=[(390,2100),(295,2220),(280,2250)]; ma=[(540,1900),(400,2080),(280,2250)]
    a,b,t=(0,1,(yr-1400)/200) if yr<=1600 else (1,2,(yr-1600)/100)
    p,q=L(me[a],me[b],t),L(ma[a],ma[b],t); print('year',yr,'meat-meet gap %.0f'%math.dist(p,q))

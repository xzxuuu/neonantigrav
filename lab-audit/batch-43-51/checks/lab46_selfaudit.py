# Own recount of lab 46 (numpy). Run: python3 lab46_selfaudit.py <repo root> [<copy of the original build folder>]
# The second argument holds *.html and scratch/*.py (copy with cp -p). Only counts are printed, never file text.
import sys, os, re, glob, json, time, math, numpy as np
from collections import Counter
root=sys.argv[1]; html=open(root+"/labs/strange_loop_viz.html").read(); py=open(root+"/proofs/strange_loop_self_lab.py").read()
C=json.loads(re.search(r"const CONCEPTS = (\[\s*\[.*?\]\s*\]);",html,re.S).group(1).replace("'",'"'))
E=json.loads(re.search(r"const RAW_EDGES = (\[.*?\]);",html).group(1))
orig=["quantum","gravity","primes","hyperbolic","chaos","golden","neural","topology","entropy","turing"]
ring=[c[0] for c in C]; remap=json.loads(re.search(r"const REMAP = (\[.*?\]);",html).group(1))
print("pairs present:",len(E),"of 45 (K10 =",len(E)==45,")")
good=[ring.index(n) for n in orig]
print("REMAP in page:",remap,"\nREMAP that matches the names:",good,"-> correct:",remap==good)
sel=max(E,key=lambda e:e[2]); print("strongest data edge:",orig[sel[0]],"-",orig[sel[1]],sel[2],"| drawn between:",ring[remap[sel[0]]],"-",ring[remap[sel[1]]])
wrong=sum(1 for a,b,w in E if {ring[remap[a]],ring[remap[b]]}!={orig[a],orig[b]}); print("edges drawn between the wrong pair of names:",wrong,"of",len(E))
for k,n in enumerate(ring):
    drawn=sorted(((ring[remap[b if remap[a]==k else a]],w) for a,b,w in E if k in (remap[a],remap[b])),key=lambda x:-x[1])
    o=orig.index(n); true=sorted(((orig[b if a==o else a],w) for a,b,w in E if o in (a,b)),key=lambda x:-x[1])
    print(f"  click '{n}': shows strongest {drawn[0]}, data strongest {true[0]}")
P=np.array([[p[0],p[1]] for p in json.loads(re.search(r"const ZIPF_PTS = (\[.*?\]);",html).group(1).replace("'",'"'))],float)
top=[w for _,_,w in json.loads(re.search(r"const ZIPF_PTS = (\[.*?\]);",html).group(1).replace("'",'"'))]
print("top 10 plotted 'words':",top[:10])
fib=[0,1]
while len(fib)<15: fib.append(fib[-1]+fib[-2])
print("phi=1.618034; F8/F7=%.5f F13/F12=%.5f"%(fib[8]/fib[7],fib[13]/fib[12]))
if len(sys.argv)>2:
    base=sys.argv[2]; orig_dir="/Users/m/.gemini/antigravity/brain/7b1edf7f-4800-4cce-bc12-f565433ca6b0"
    files=sorted(glob.glob(base+"/*.html")+glob.glob(base+"/scratch/*.py"))
    def stats(fs,strip=None):
        words=[];docs=[]
        for f in fs:
            raw=open(f,encoding="utf-8",errors="ignore").read()
            if strip: raw=strip(f,raw)
            w=re.findall(r"[a-zA-Z]{2,}",raw.lower()); words+=w; docs.append(set(w))
        c=Counter(words); fr=np.array([v for _,v in c.most_common(400)],float); r=np.arange(1,len(fr)+1)
        def fit(lo,hi):
            x,y=np.log(r[lo:hi]),np.log(fr[lo:hi]); s=np.polyfit(x,y,1)[0]; return round(float(-s),3),round(float(np.corrcoef(x,y)[0,1]**2),4)
        p=np.array(list(c.values()))/len(words)
        return len(fs),len(words),len(c),fit(4,250),float(-(p*np.log2(p)).sum()),fit,docs
    print("all current files: n=%d tokens=%d vocab=%d (alpha,R2)=%s"%stats(files)[:4])
    key=lambda f: os.stat(f.replace(base,orig_dir)).st_birthtime
    ordered=sorted(files,key=key)
    for n in (34,):
        s=stats(ordered[:n]); print("34 oldest-created files: n=%d tokens=%d vocab=%d (alpha,R2)=%s H1=%.2f"%s[:5])
        for lo,hi in ((0,250),(4,100),(4,250),(4,400),(19,400)): print("    fit ranks %d-%d (alpha,R2):"%(lo+1,hi),s[5](lo,hi))
    def prose(f,raw):
        if f.endswith(".html"):
            raw=re.sub(r"<(script|style)\b.*?</\1>"," ",raw,flags=re.S|re.I); return re.sub(r"<[^>]+>"," ",raw)
        return " ".join(re.findall(r'#(.*)',raw)+re.findall(r'"""(.*?)"""',raw,re.S))
    s=stats(ordered[:34],prose); print("same files, visible text + comments only: tokens=%d vocab=%d (alpha,R2)=%s H1=%.2f"%(s[1],s[2],s[3],s[4]))
    # concept ring, Heaps exponent and the generic keywords
    w34=[];sets=[]
    for f in sorted(ordered[:34]):
        w=re.findall(r"[a-zA-Z]{2,}",open(f,encoding="utf-8",errors="ignore").read().lower()); w34+=w; sets.append(set(w))
    ns={}; exec(py[py.index("CONCEPTS = ["):py.index("concept_docs = {}")],ns); K=ns["CONCEPTS"]
    def graph(drop=()):
        m=[{i for i,s in enumerate(sets) if any(k in s for k in kw if k not in drop)} for _,kw in K]
        return [len(x) for x in m],[[i,j,len(m[i]&m[j])] for i in range(10) for j in range(i+1,10) if m[i]&m[j]]
    n,e=graph(); print("recounted docs per concept:",{K[i][0]:n[i] for i in range(10)})
    print("page counts match:",all(dict((a,b) for a,b in C)[K[i][0]]==n[i] for i in range(10)),"| edge list matches:",e==E)
    gen=("black","page","score","rule","surface","bell","critical","hole")
    n2,e2=graph(gen); mx=max(e2,key=lambda x:x[2]); print("without generic words",gen,":",{K[i][0]:n2[i] for i in range(10)},"pairs",len(e2),"strongest",K[mx[0]][0],K[mx[1]][0],mx[2])
    seen=set();N=[];V=[];st=max(1,len(w34)//40)
    for i,x in enumerate(w34,1):
        seen.add(x)
        if i%st==0: N.append(i);V.append(len(seen))
    def beta(N,V,k): return float(np.polyfit(np.log(N[k:]),np.log(V[k:]),1)[0])
    print("Heaps beta: name-sorted order %.3f"%beta(N,V,3))
    base_sorted=[f for f in sorted(ordered[:34],key=lambda f:(("/scratch/" in f),f))]
    for seed in range(5):
        idx=np.random.default_rng(seed).permutation(34); ww=[x for i in idx for x in re.findall(r"[a-zA-Z]{2,}",open(ordered[i],encoding="utf-8",errors="ignore").read().lower())]
        s=set();N=[];V=[]
        for i,x in enumerate(ww,1):
            s.add(x)
            if i%st==0:N.append(i);V.append(len(s))
        print("  shuffled file order %d: beta=%.3f"%(seed,beta(N,V,3)))

"""Lab 75: page corpora statistics, shuffled-letter control, Monas proportions, 7x7 diagonals.
Run from repo root: python3 lab-audit/batch-71-78/checks/lab75_enochian.py [repo_root]"""
import re,sys,math,random,collections
root=sys.argv[1] if len(sys.argv)>1 else '.'
s=open(root+'/labs/dee_monas_enochian_viz.html').read()
C={k:re.search(k+r': `(.*?)`',s,re.S).group(1) for k in ('enochian','english','latin','hebrew')}
al='abcdefghilmnopqrstuvz'; l=1584.0; t=''
for i in range(740):
    # JS: double multiply (rounded), then ToInt32 & mask
    l=float(int(float(l*1103515245.0)+12345.0)&0x7fffffff); t+=al[int(l)%21]
C['random(page LCG)']=t
clean=lambda x:re.sub('[^a-z]','',x.lower())
def H(c): n=sum(c.values()); return -sum(v/n*math.log2(v/n) for v in c.values())
def stats(x):
    n=len(x); h1=H(collections.Counter(x)); h2=H(collections.Counter(x[i:i+2] for i in range(n-1)))-h1
    return h1,h2,sum(x.count(v) for v in 'aeiou')/n
P=lambda x:{k:v/len(x) for k,v in collections.Counter(x).items()}
def jsd(a,b):
    p,q=P(a),P(b); r=0
    for k in set(p)|set(q):
        m=(p.get(k,0)+q.get(k,0))/2
        for d in (p,q):
            if d.get(k,0): r+=0.5*d[k]*math.log2(d[k]/m)
    return r
en=clean(C['enochian'])
for k,v in C.items():
    x=clean(v); h1,h2,vf=stats(x)
    print(f"{k:17s} n={len(x)} H1={h1:.3f} H2={h2:.3f} vowels={vf:.1%} JSD to Enochian={jsd(en,x):.4f} 'x' count={x.count('x')}")
rng=random.Random(0); sh=[]
for _ in range(2000):
    y=list(en); rng.shuffle(y); sh.append(stats(''.join(y))[1])
m=sum(sh)/len(sh); h1,h2,_=stats(en)
print(f"Enochian shuffled (same letters, no order): H2 mean={m:.3f} min={min(sh):.3f}; actual {h2:.3f}")
print(f"  of the {h1-h2:.2f}-bit H1->H2 'drop', {h1-m:.2f} appears with no order at all; order-dependent part = {m-h2:.2f}")
w=re.findall('[a-z]+',C['enochian'].lower()); f=sorted(collections.Counter(w).values(),reverse=True)
xs=[math.log(i+1) for i in range(len(f))]; ys=[math.log(v) for v in f]; mx=sum(xs)/len(xs); my=sum(ys)/len(ys)
print("Zipf exponent of Enochian words:",round(-sum((a-mx)*(b-my) for a,b in zip(xs,ys))/sum((a-mx)**2 for a in xs),2),"words",len(w))
print("Monas drawing, in units of R (from page code): crossbar at 2.1, base 3.4, half-bar 1.35, horn radius 0.62, moon radius 0.92")
print("Moon arc lowest point above sun centre:",1-0.92,"R; gap moon->stem top when circle removed:",1.0+0.08,"R")
g=['SAAIEME','BTZKASE','HEIDENE','DEIMOMO','IMEGCBE','ILAOIVN','IHRLAAL']
print("wrapped diagonals:",[''.join(g[r][(r+k)%7] for r in range(7)) for k in range(7)])
rng2=random.Random(5); rg=[[rng2.choice(al) for _ in range(7)] for _ in range(7)]
print("random grid: cells covered by its 7 wrapped diagonals =",len({(r,(r+k)%7) for r in range(7) for k in range(7)}))
c=2*math.cos(2*math.pi/7); s7,d2,d3=[2*math.sin(k*math.pi/7) for k in (1,2,3)]
print("cubic",c**3+c*c-2*c-1,"1/s-1/d2-1/d3",1/s7-1/d2-1/d3,d2/s7,d3/s7)

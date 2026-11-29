# Lab 65 checks. run from project root.
import re, math, numpy as np
h=open('labs/gematria_greek_viz.html').read()
V=dict(zip('אבגדהוזחטיכלמנסעפצקרשת',[1,2,3,4,5,6,7,8,9,10,20,30,40,50,60,70,80,90,100,200,300,400])); V.update({'ך':20,'ם':40,'ן':50,'ף':80,'ץ':90})
rows=re.findall(r"heb: '([^']+)', tr: '([^']+)'.*?g: (\d+)",h)
bad=[(w,t,int(g),sum(V[c] for c in w)) for w,t,g in rows if sum(V[c] for c in w)!=int(g)]
print('binyan rows',len(rows),'typed gematria mismatches:',bad)
F={'י':11.1,'ו':10.6,'ה':9.8,'א':7.6,'ל':7.1,'מ':6.9,'ר':6.1,'ב':5.3,'נ':5.2,'ת':5.1,'ש':4.8,'ע':3.5,'כ':3.3,'ד':3.0,'ח':2.4,'ק':2.1,'פ':1.9,'ס':1.4,'צ':1.3,'ג':1.2,'ז':0.9,'ט':0.7}
p1=np.zeros(401)
for c,f in F.items(): p1[V[c]]+=f/sum(F.values())
for L in (2,4,6):
    d=p1.copy()
    for _ in range(L-1): d=np.convolve(d,p1)
    d=d[d>1e-300]; Neff=1/(d**2).sum()
    # exact non-uniform birthday: P(no collision)=M! e_M(p)
    e=np.zeros(81); e[0]=1
    for p in d:
        for m in range(80,0,-1): e[m]+=e[m-1]*p*(81-m)**0  if False else 0
        break
    e=np.zeros(81); e[0]=1.0   # e[m] holds m!*e_m
    m_idx=np.arange(1,81)
    for p in d: e[1:]=e[1:]+m_idx*p*e[:-1]
    P=1-e; M50=int(np.argmax(P>=.5))
    approx=lambda M:1-math.exp(-M*(M-1)/(2*Neff))
    print(f'L={L} reachable sums={len(d)} (nominal {400*L-L+1}) N_eff={Neff:.1f} page M50={math.sqrt(2*Neff*math.log(2)):.1f} exact P(M=24)={P[24]:.4f} page-formula P(24)={approx(24):.4f} smallest M with exact P>=0.5: {M50}')
W=lambda s:sum(dict(zip('ΑΒΓΔΕϚΖΗΘΙΚΛΜΝΞΟΠϞΡΣΤΥΦΧΨΩϠ',[1,2,3,4,5,6,7,8,9,10,20,30,40,50,60,70,80,90,100,200,300,400,500,600,700,800,900]))[c] for c in s)
G='ΑΛΗΘΕΙΑ'; print(G,'value',W(G),'digital root',(W(G)-1)%9+1,'| page "Digital Root (Katan)" shows sum of letter katan =',sum((W(c)-1)%9+1 for c in G))
print('roots: C1!=C2!=C3-adjacent',22*21*21,'| OCP forbids only C1=C2 (geminate C2=C3 allowed):',22*21*22)

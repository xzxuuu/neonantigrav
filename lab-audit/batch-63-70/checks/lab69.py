# Lab 69: independent enumeration of 2D HP landscape and ZSB times. run: python3 lab69.py
import math, itertools, collections, numpy as np
def walks(L):
    out=[]
    def go(p,turned):
        if len(p)==L: out.append(p); return
        x,y=p[-1]
        for d in ((1,0),(-1,0),(0,1),(0,-1)):
            if not turned and d[1]<0: continue
            q=(x+d[0],y+d[1])
            if q not in p: go(p+[q],turned or d[1]>0)
    go([(0,0),(1,0)],False); return out
W=walks(12)
C=[[(i,j) for i in range(12) for j in range(i+3,12,2) if abs(w[i][0]-w[j][0])+abs(w[i][1]-w[j][1])==1] for w in W]
print('reduced walks',len(W))
def land(seq):
    E=np.array([-sum(seq[i]=='H' and seq[j]=='H' for i,j in c) for c in C]); return E
for name,seq in [('funnel','HPHPHPHPHHPH'),('glass','PHPHHPHHHPHP')]:
    E=land(seq); m=E.min(); print(name,seq,'H=%d P=%d'%(seq.count('H'),seq.count('P')),'Emin',m,'degeneracy',(E==m).sum(),'levels',dict(sorted(collections.Counter(E.tolist()).items(),reverse=True)))
    # Q relative to a ground state (average r over all choices of ground state)
    rs=[]
    for g in np.flatnonzero(E==m):
        nat={(i,j) for i,j in C[g] if seq[i]=='H' and seq[j]=='H'}
        Q=np.array([len(nat&set(c))/len(nat) for c in C]); rs.append(np.corrcoef(Q,E)[0,1])
    print('   r(Q,E) over ground states as reference: %.3f..%.3f'%(min(rs),max(rs)))
    T=np.linspace(.08,2.5,200000); d=E-m; cnt=np.bincount(d); lv=np.arange(len(cnt))
    w=cnt[:,None]*np.exp(-lv[:,None]/T[None,:]); Z=w.sum(0); e1=(lv[:,None]*w).sum(0)/Z; cv=((lv**2)[:,None]*w).sum(0)/Z-e1**2; cv/=T**2
    print('   P_ground=0.5 at T=%.3f'%T[np.argmin(abs(cnt[0]/Z-.5))] if cnt[0]/Z[0]>.5 else '   P_ground never 0.5','Cv peak T=%.3f value %.2f'%(T[cv.argmax()],cv.max()))
# how rare is a unique ground state at 7H5P (all 792 sequences)
res=collections.Counter(); 
M=np.zeros((len(C),144),dtype=np.int8)
for k,c in enumerate(C):
    for i,j in c: M[k,i*12+j]=1
uniq=[]
for pos in itertools.combinations(range(12),7):
    v=np.zeros(144,dtype=np.int8)
    for i in pos:
        for j in pos: v[i*12+j]=1
    E=-(M@v.astype(np.int32)); res[int((E==E.min()).sum()==1)]+=1
print('7H5P sequences with unique ground state: %d of %d'%(res[1],res[0]+res[1]))
def zsb(L,eps):
    q=2*math.exp(-eps); lp=[math.lgamma(L+1)-math.lgamma(j+1)-math.lgamma(L-j+1)+j*math.log(q) for j in range(L+1)]
    tot=sum(sum(math.exp(lp[j]-lp[m]) for j in range(m,L+1))/m for m in range(1,L+1)); return tot/1e13
yr=365.25*86400
print('golf yrs %.3e ratio to 13.8e9 yr %.2e'%(3**100/1e13/yr,3**100/1e13/yr/1.38e10))
for e in (0,1.2,2): t=zsb(100,e); print('ZSB L=100 eps',e,'%.4e s = %.3e yr'%(t,t/yr),'speedup vs golf %.2e'%(3**100/1e13/t))
for L,e in [(20,0),(20,3),(140,3),(140,0),(100,3)]: t=zsb(L,e); print('slider end L',L,'eps',e,'tau %.3e s'%t,'golf %.3e s'%(3**L/1e13))
print('2 kT at 300 K = %.2f kcal/mol'%(2*0.0019872*300))

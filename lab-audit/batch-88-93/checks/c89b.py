# usage: python3 c89b.py  (is the page's "SAFE PQ ZONE" toy LWE n=16,m=32,q=257,sigma=1.5 breakable by plain LLL?)
import numpy as np,time
n,m,q=16,32,257;g=np.random.default_rng(5);A=g.integers(0,q,(m,n));s=g.integers(0,q,n);e=np.round(g.normal(0,1.5,m)).astype(int);b=(A@s+e)%q
def solve(M,B):  # M x = B mod q
    M=np.hstack([M,B])%q
    for c in range(n):
        p=c+int(np.nonzero(M[c:,c])[0][0]);M[[c,p]]=M[[p,c]];M[c]=M[c]*pow(int(M[c,c]),-1,q)%q
        for r in range(len(M)):
            if r!=c:M[r]=(M[r]-M[r,c]*M[c])%q
    return M[:n,n:]
Ab=A[n:]@solve(A[:n],np.eye(n,dtype=int))%q
d=m+1;K=np.zeros((d,d),np.int64);K[:n,:n]=np.eye(n);K[n:m,:n]=Ab;K[n:m,n:m]=q*np.eye(m-n);K[:m,m]=b;K[m,m]=1
V=list(K.T.copy());mu=np.zeros((d,d));N=np.zeros(d)
def gs(k):
    for j in range(k):
        mu[k,j]=(V[k]@V[j]-(mu[j,:j]*mu[k,:j]*N[:j]).sum())/N[j]
    N[k]=V[k]@V[k]-(mu[k,:k]**2*N[:k]).sum()
t=time.time();gs(0);k=1
while k<d and time.time()-t<80:
    gs(k)
    for j in range(k-1,-1,-1):
        r=round(mu[k,j])
        if r:V[k]=V[k]-r*V[j];mu[k,:j]-=r*mu[j,:j];mu[k,j]-=r
    gs(k)
    if N[k]>=(0.99-mu[k,k-1]**2)*N[k-1]:k+=1
    else:
        V[k-1],V[k]=V[k],V[k-1];gs(k-1);k=max(k-1,1)
ok=False
for v in V:
    if abs(v[m])==1:
        ee=v[:m]*v[m]
        if np.array_equal(ee,e): ok=np.array_equal(solve(A[:n],((b-ee)[:n]%q).reshape(-1,1)).ravel(),s)
print('finished',k==d,'secret recovered',ok,'seconds',round(time.time()-t,1))

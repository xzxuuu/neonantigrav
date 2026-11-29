"""Lab 76: typed page centralities/eigenmodes vs computation; King Wen; entropies; projection overlaps.
Run from repo root: python3 lab-audit/batch-71-78/checks/lab76_checks.py [repo_root]"""
import re,sys,math,itertools,numpy as np
root=sys.argv[1] if len(sys.argv)>1 else '.'
s=open(root+'/labs/iching_tree_viz.html').read()
kw=re.findall(r"\['\w+','([01]{6})'\]",s); assert len(set(kw))==64
rev=sum(kw[i]!=kw[i][::-1] and kw[i+1]==kw[i][::-1] for i in range(0,64,2))
comp=sum(kw[i]==kw[i][::-1] and all(a!=b for a,b in zip(kw[i],kw[i+1])) for i in range(0,64,2))
print("reversal",rev,"complement",comp,"jumps",sum(sum(a!=b for a,b in zip(x,y)) for x,y in zip(kw,kw[1:])),
      "p",math.factorial(32)*2**32/math.factorial(64),"binary-order jumps",sum(bin(i^(i+1)).count('1') for i in range(63)))
for p in ([1,5,7,3],[2,6,6,2]): print("H",-sum(v/16*math.log2(v/16) for v in p))
paths=[(int(a),int(b)) for a,b in re.findall(r"\[(\d+),(\d+),'(?:Mother|Double|Simple)'",s)]
A=np.zeros((10,10))
for u,v in paths: A[u-1,v-1]=A[v-1,u-1]=1
D=np.where(A>0,1.,99.); np.fill_diagonal(D,0)
for k in range(10): D=np.minimum(D,D[:,[k]]+D[[k],:])
nsp=[[0]*10 for _ in range(10)]
for i in range(10):
    for j in sorted(range(10),key=lambda j:D[i,j]):
        nsp[i][j]=1 if i==j else sum(nsp[i][k] for k in range(10) if A[k,j] and D[i,k]==D[i,j]-1)
bw=[sum(nsp[a][v]*nsp[v][b]/nsp[a][b] for a,b in itertools.combinations(range(10),2) if v not in(a,b) and D[a,v]+D[v,b]==D[a,b])/36 for v in range(10)]
w,V=np.linalg.eigh(A); ev=np.abs(V[:,-1]); lw,LV=np.linalg.eigh(np.diag(A.sum(1))-A)
typed=re.findall(r"deg: (\d), betw: ([\d.]+), close: ([\d.]+), eig: ([\d.]+), fied:\s+(-?[\d.]+), anti:\s+(-?[\d.]+)",s)
T=np.array(typed,float)
print("max |typed - computed|: deg %g betw %.4f close %.4f eig %.4f"%(abs(T[:,0]-A.sum(1)).max(),abs(T[:,1]-bw).max(),abs(T[:,2]-9/D.sum(1)).max(),abs(T[:,3]-ev).max()))
print("Laplacian eigenvalues",np.round(lw,4))
f=LV[:,1]*np.sign(LV[0,1]); print("computed Fiedler vector",np.round(f,2)); print("typed fiedler         ",T[:,4])
sig=[0,2,1,4,3,5,7,6,8,9]
for k in range(10):
    v=LV[:,k]
    if np.allclose(v[sig],-v,atol=1e-8): print(f"antisym mode lambda={lw[k]:.4f}",np.round(v*np.sign(v[1] if abs(v[1])>1e-9 else v[3]),2))
a=T[:,5]/np.linalg.norm(T[:,5]); r=a@(np.diag(A.sum(1))-A)@a
print("typed anti mode: Rayleigh quotient %.3f, eigen-residual %.3f"%(r,np.linalg.norm((np.diag(A.sum(1))-A)@a-r*a)))
B=[((1-0.08*(k%2))*math.cos(k*math.pi/6+0.14),(1-0.08*(k%2))*math.sin(k*math.pi/6+0.14)) for k in range(6)]
P=[np.sum([np.array(B[k])*(1 if (i>>(5-k))&1 else -1) for k in range(6)],axis=0) for i in range(64)]
print("closest projected vertices (units of scale):",min(np.linalg.norm(P[i]-P[j]) for i in range(64) for j in range(i)))
names="betweenness closeness eigenvector".split()
comp3=[bw,list(9/D.sum(1)),list(ev)]
for nm,c,col in zip(names,comp3,(1,2,3)):
    print(f"{nm:12s} typed   ",T[:,col]); print(f"{'':12s} computed",np.round(c,4))
cl=[]
for i in range(64):
    for g in cl:
        if np.linalg.norm(P[i]-P[g[0]])<1e-9: g.append(i); break
    else: cl.append([i])
print("distinct screen points for 64 vertices:",len(cl),"coincident groups:",[[format(i,'06b') for i in g] for g in cl if len(g)>1])

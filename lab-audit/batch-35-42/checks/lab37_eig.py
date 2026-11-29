# Compares page eigensolver with numpy and inspects coin-matrix entries. Run after lab37_page.js: python3 lab37_eig.py
import json,numpy as np,collections
worst=collections.defaultdict(float)
for d in json.load(open('lab37_eigs.json')):
    M=(np.array(d['r'])+1j*np.array(d['im'])).reshape(72,72); ref=list(np.linalg.eigvals(M)); err=0
    for a,b in d['e']:
        z=a+1j*b; i=int(np.argmin([abs(z-w) for w in ref])); err=max(err,abs(z-ref.pop(i)))
    worst[(d['dist'],d['tau'])]=max(worst[(d['dist'],d['tau'])],err)
    if d['dist']=='coin' and d['tau']==0 and err>=0:
        off=M[~np.eye(72,dtype=bool)]*np.sqrt(72); vals=collections.Counter(np.round(off.real,6)+0)
print("max |page-numpy| per case:",{k:float(f"{v:.1e}") for k,v in worst.items()})
print("coin, tau=0: sqrt(N)*Re(M_ij) values and share:",{float(k):round(v/len(off),3) for k,v in vals.items()})

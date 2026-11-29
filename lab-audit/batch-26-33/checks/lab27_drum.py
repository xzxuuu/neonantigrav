#!/usr/bin/env python3
# Own checks for lab 27. Run from the project root: python3 <path>/lab27_drum.py
import numpy as np, math, re
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from scipy.special import jn_zeros, jv

src = open('labs/quantum_drum_viz.html').read()
tab = np.array(eval(re.search(r'BESSEL_Z = (\[.*?\n    \]);', src, re.S).group(1)))
print("Bessel table max error:", np.max(np.abs(tab - np.array([jn_zeros(m,5) for m in range(8)]))))
# page's 40-step Simpson J_m
def page_J(m,x):
    t = np.arange(1,40)*math.pi/40; w = np.where(np.arange(1,40)%2==0,2,4)
    return (1+math.cos(m*math.pi)+np.sum(w*np.cos(m*t-x*np.sin(t))))*(math.pi/40)/(3*math.pi)
print("page J_m max error over m<=7, x<=25:", max(abs(page_J(m,x)-jv(m,x)) for m in range(8) for x in np.linspace(0,25,501)))

def r_ratio(E):
    s = np.diff(E); return np.mean(np.minimum(s[:-1],s[1:])/np.maximum(s[:-1],s[1:]))
def p_small(E, skip_u, win):
    s = np.diff(E); sm = np.convolve(s, np.ones(win)/win, mode='same'); k=skip_u
    u = s[k:-k]/sm[k:-k]; u/=u.mean(); return np.mean(u<0.25)
def wedge(r0, N, k):
    h = 1/(N+1); idx={}
    for iy in range(1,N+1):
        for ix in range(1,N+1):
            if iy<ix and (ix*h)**2+(iy*h)**2>r0*r0: idx[(iy,ix)]=len(idx)
    I=[];J=[];V=[]
    for (y,x),i in idx.items():
        I.append(i);J.append(i);V.append(4/h**2)
        for n in ((y+1,x),(y-1,x),(y,x+1),(y,x-1)):
            if n in idx: I.append(i);J.append(idx[n]);V.append(-1/h**2)
    A=coo_matrix((V,(I,J))).tocsc()
    return np.sort(eigsh(A,k=k,sigma=0,which='LM')[0])

print("\nlarge-N references: Poisson <r>=0.3863, GOE <r>=0.5307; P(s<.25) Poisson 0.221, GOE 0.048")
print("\nSinai 1/8 wedge. Script setting r0=.42,N=84,levels 15..150; page draws r0=.38")
for r0 in (0.38,0.42):
    for N in (84,200):
        E = wedge(r0,N,420)
        for lo,hi in ((15,150),(0,150),(15,100),(15,250),(15,400),(150,400)):
            print(f"  r0={r0} N={N} levels {lo}-{hi}: <r>={r_ratio(E[lo:hi]):.4f}  P(s<.25)={p_small(E[lo:hi],6,11):.4f}")
print("\nDisk (zeros m=0..44, 25 each, as the script)")
Z = np.sort([z*z for m in range(45) for z in jn_zeros(m,25)])
for lo,hi in ((20,350),(0,350),(20,200),(20,500),(20,700)):
    print(f"  levels {lo}-{hi}: <r>={r_ratio(Z[lo:hi]):.4f}  P(s<.25)={p_small(Z[lo:hi],10,15):.4f}")

# Page paints every pixel with |v|/max < 0.055 in the "nodal line" colour: how big is the solid central patch?
print()
for m,n in ((0,1),(1,1),(3,2),(5,1),(7,1),(7,5)):
    k=tab[m][n-1]; r=np.linspace(0,1,20001); v=jv(m,k*r)/np.max(np.abs(jv(m,k*r)))
    i=int(np.argmax(np.abs(v)>=0.055)); print(f"m={m} n={n}: solid 'nodal' patch from the centre out to r={r[i]:.2f} (a true node there is a point/lines only)")

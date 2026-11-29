# Independent rebuild of the "••→○" preset with scipy's assignment; counts drawn-ray crossings.
# Run: python3 lab41_crossings.py   (needs numpy, scipy)
import numpy as np
from scipy.optimize import linear_sum_assignment
n=84;g=2.399963229728653;i=np.arange(1,43);r=.34*np.sqrt(i/42);d=np.c_[r*np.cos(i*g),r*np.sin(i*g)]
A=np.vstack([d+[-.54,0],d+[.54,0]]);a=2*np.pi*np.arange(n)/n;B=.86*np.c_[np.cos(a),np.sin(a)]
C=((A[:,None]-B[None])**2).sum(2);_,c=linear_sum_assignment(C);T=B[c]
o=lambda p,q,s:(q[0]-p[0])*(s[1]-p[1])-(q[1]-p[1])*(s[0]-p[0])
print("segment pairs that cross:",sum(o(A[i],T[i],A[j])*o(A[i],T[i],T[j])<-1e-12 and o(A[j],T[j],A[i])*o(A[j],T[j],T[i])<-1e-12 for i in range(n) for j in range(i+1,n)))

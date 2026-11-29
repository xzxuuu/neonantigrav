# Lab 53 tau(p), KS, data file, and the script's circular invariance test. Run from the project root: python3 <this file>
import json,math,sys,importlib.util,numpy as np,cmath
d=json.load(open('proofs/sato_tate_primes.json'))
N=10000
# independent tau(n): q*prod(1-q^n)^24 via sigma recursion  tau(n) = -24/(n-1) * sum_{k<n} sigma(k) tau(n-k)
sig=[0]*(N+1)
for a in range(1,N+1):
    for m in range(a,N+1,a): sig[m]+=a
tau=[0,1]
for n in range(2,N+1):
    s=sum(sig[k]*tau[n-k] for k in range(1,n)); assert (24*s)%(n-1)==0; tau.append(-24*s//(n-1))
P=d['primes']; x=np.array([tau[p]/(2*p**5.5) for p in P])
print('primes',len(P),'max |data - own xp| =',np.abs(x-np.array(d['xp'])).max())
s=np.sort(x);n=len(s);F=.5+(s*np.sqrt(1-s*s)+np.arcsin(s))/np.pi
print('midpoint "KS" (page/script)',np.abs((np.arange(n)+.5)/n-F).max().round(5),' true sup KS',max((np.arange(1,n+1)/n-F).max(),(F-np.arange(n)/n).max()).round(5))
print('max|x_p|',np.abs(x).max().round(6))
spec=importlib.util.spec_from_file_location('m','proofs/modular_j_satotate_lab.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
t0=0.27+0.63j; tg=(5*t0+3)/(3*t0+2)
print('script reduces both to the same point before evaluating:',m.reduce_fundamental(t0)[0],m.reduce_fundamental(tg)[0])
print('script "E4(gamma tau)" equals E4(tau):',abs(m.eisenstein_E4_E6(tg)[0]-m.eisenstein_E4_E6(t0)[0]), '(true E4 differs by factor |c tau+d|^4 =',round(abs(3*t0+2)**4,2),')')

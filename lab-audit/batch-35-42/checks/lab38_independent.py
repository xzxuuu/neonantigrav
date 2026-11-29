# Lab 38, own implementation: radial slit map + page-style vs correct composition for one driving path.
# Run: python3 lab38_independent.py   (needs numpy)
import numpy as np
dt,N,k=0.01,240,3.0
def f(w):                       # inverse slit map, slit at +1; boundary points keep their half-plane
    w=np.asarray(w,complex); a=np.exp(-dt)*w/(1+w)**2; s=np.sqrt(1-4*a+0j)
    z1=(1-2*a-s)/(2*a); z2=(1-2*a+s)/(2*a)
    z=np.where(abs(z1)<=abs(z2),z1,z2)
    tie=abs(abs(z1)-abs(z2))<1e-6
    return np.where(tie,np.where(np.sign(z1.imag)==np.sign(w.imag),z1,z2),z)
rng=np.random.default_rng(5); rim_w=rim_c=0; err=[]; jump=0
for t in range(100):
    th=np.cumsum(np.sqrt(k*dt)*rng.standard_normal(N)); rot=np.exp(1j*th)
    page=np.empty(0,complex); true=np.empty(0,complex)
    for m in range(N-1,-1,-1):
        g=lambda p: rot[m]*f(p/rot[m])
        page=np.r_[rot[m],g(page)] if page.size else np.array([rot[m]])      # page: new point not mapped by f_m
        true=g(np.r_[rot[m],true])                                           # correct: f_m applied to its own tip
    err+=list(abs(page-true))
    jump+=np.sum(abs(abs(page[1:])-1)<1e-4)
print("kappa=3, 100 paths: |page-style vertex - true trace point| median %.4f, 95th pct %.4f; page-style vertices on the rim %.2f%%"%(np.median(err),np.percentile(err,95),100*jump/(100*(N-1))))
z=0.3+0.2j; w=f(z); h=lambda u:u/(1+u)**2
print("slit identity h(f(z)) = e^-dt h(z):",abs(h(w)-np.exp(-dt)*h(z)))

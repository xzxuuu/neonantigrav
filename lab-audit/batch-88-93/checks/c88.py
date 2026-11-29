# usage: python3 c88.py <dir containing proofs/>   (independent checks, lab 88)
import sys,math,numpy as np; sys.path.insert(0,sys.argv[1]+'/proofs')
import epidemic_network_spectra_lab as m
# final size by bisection, R0=2.5 S0=.999
lo,hi=0.5,1.0
for _ in range(60):
    x=(lo+hi)/2; lo,hi=(x,hi) if x-(1-.999*math.exp(-2.5*x))<0 else (lo,x)
print('Rinf',x)
res=[];ordered=0
for s in range(200):
    g=np.random.default_rng(s)
    W=m.build_watts_strogatz(120,6,.08,g);E=m.build_erdos_renyi(120,6,g);B=m.build_barabasi_albert(120,3,g)
    l=[m.spectral_radius(a) for a in (W,E,B)];ordered+=l[0]<l[1]<l[2]
    def cut(A,idx):
        A=A.copy();A[idx,:]=0;A[:,idx]=0;return 100*(1-m.spectral_radius(A)/l[2])
    h=cut(B,np.argsort(-B.sum(1))[:18]);r=np.mean([cut(B,g.choice(120,18,replace=False)) for _ in range(20)]);res.append((h,r,h/r))
res=np.array(res);print('order ok',ordered,'/200; hub/rand/ratio median',np.median(res,0).round(1),'min',res.min(0).round(1),'max',res.max(0).round(1))
# live-page size: N=60 BA, default beta=.085 gamma=.35, delta=gamma*.25
tau=.085/(.35*.25);b=[];a=[]
for s in range(300):
    B=m.build_barabasi_albert(60,3,np.random.default_rng(s));l=m.spectral_radius(B)
    idx=np.argsort(-B.sum(1))[:9];A=B.copy();A[idx,:]=0;A[:,idx]=0
    b.append(tau*l);a.append(tau*m.spectral_radius(A))
print('N=60 R_eff before',round(np.median(b),2),'after hub vacc min/med/max',round(min(a),2),round(np.median(a),2),round(max(a),2))
# small world: real L(p)/L0, C(p)/C0 vs page's typed points
L0,C0=m.avg_path_and_clustering(m.build_watts_strogatz(100,6,0,np.random.default_rng(0)))
for p,tl,tc in [(.001,.96,.99),(.005,.8,.96),(.02,.55,.90),(.05,.421,.772),(.15,.36,.54),(.4,.33,.25),(1,.311,.083)]:
    v=np.array([m.avg_path_and_clustering(m.build_watts_strogatz(100,6,p,np.random.default_rng(s))) for s in range(60)])/[L0,C0]
    print('p',p,'L/L0',v[:,0].mean().round(3),'(page',tl,') C/C0',v[:,1].mean().round(3),'(page',tc,') Lsd',v[:,0].std().round(3))

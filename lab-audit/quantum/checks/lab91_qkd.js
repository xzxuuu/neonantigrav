// Page's BB84 simulator, E91 and rate functions vs independent state-vector / binomial calculations.
const s=require('fs').readFileSync('labs/qkd_bb84_e91_bell_viz.html','utf8');
const cut=(a,b)=>s.slice(s.indexOf(a),s.indexOf(b));
const lib=cut('function h2(p)','let activeTab = 0;');
const sim=cut('let pEve = 0.0;','function resetBB84Stats');
const F=new Function(lib+sim+cut('function computeE91Exact','window.sampleE91Pairs')+`;return {h2,rShorPreskill,rDIQKD,computeE91Exact,
 run(p,n){pEve=p;totalSent=totalSifted=totalErrors=0;for(let i=0;i<n;i++)simulateOnePhoton();return {qber:totalErrors/totalSifted,sifted:totalSifted/totalSent};}};`)();
for(const p of [0,0.24,0.44,1]){const r=F.run(p,2e6); console.log('p_eve',p,'QBER',r.qber.toFixed(4),'theory',(p/4).toFixed(4),'sifted',r.sifted.toFixed(4));}
// singlet correlations from the state vector
const E=(a,b)=>{const A=[[Math.cos(a),Math.sin(a)],[Math.sin(a),-Math.cos(a)]],B=[[Math.cos(b),Math.sin(b)],[Math.sin(b),-Math.cos(b)]],psi=[0,Math.SQRT1_2,-Math.SQRT1_2,0];let e=0;
 for(let i=0;i<4;i++)for(let j=0;j<4;j++)e+=psi[i]*A[i>>1][j>>1]*B[i&1][j&1]*psi[j];return e;};
const d=Math.PI/180; console.log('own S',Math.abs(E(0,45*d)-E(0,135*d)+E(90*d,45*d)+E(90*d,135*d)).toFixed(6),'page S',F.computeE91Exact(0).S.toFixed(6),'key corr',E(45*d,45*d).toFixed(3));
const root=(f,lo,hi)=>{for(let i=0;i<60;i++){const m=(lo+hi)/2; if(f(m)>0)lo=m;else hi=m;}return lo;};
console.log('Q_c',(100*root(q=>1-2*F.h2(q),0.01,0.2)).toFixed(4),'% Q_DI',(100*root(q=>F.rDIQKD(q)-1e-12,0.001,0.12)).toFixed(4),'%');
// pill logic between 11% and 14.64%
for(const q of [0.08,0.12,0.14]){const x=F.computeE91Exact(q); console.log('Q',q,'S',x.S.toFixed(3),'r_DI',x.rDi.toFixed(3),'BB84 rate',F.rShorPreskill(q).toFixed(3),'-> pill says "BB84 OK":',x.rDi<=0&&x.S>2.0005);}
const binTail=(n,p,k0)=>{let t=0,c=1;for(let k=0;k<=n;k++){if(k>=k0)t+=c*p**k*(1-p)**(n-k);c=c*(n-k)/(k+1);}return t;};
console.log('40 test bits, full Eve: P(>=1 error)',binTail(40,.25,1).toFixed(6),' P(observed QBER > 11%, i.e. >=5 errors)',binTail(40,.25,5).toFixed(4),'| honest 5% noise channel P(>=1 error)',binTail(40,.05,1).toFixed(3));
console.log('intercept-resend Eve information at Q_c: p/2 =',(4*0.110028/2).toFixed(3),'bits vs bound h2(Q_c)=',F.h2(0.110028).toFixed(3));

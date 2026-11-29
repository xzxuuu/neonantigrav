// node lab-audit/batch-18-24/checks/lab23_hydrogen.js
const L=require('./load_lab')('labs/hydrogen_lrl_viz.html',['ORBITALS','updateOrbUI','curOrbKey','epsGR','st','resetOrbit','stepOrbit','drawOrbit','L_ang']);const x=L.x;
// own check of the five wavefunctions: H psi = E psi by finite differences (m = azimuthal number), and <r> by quadrature
for(const [k,O] of Object.entries(x.ORBITALS)){const f=(r,t)=>O.evalPsi(r,Math.cos(t),Math.sin(t)),h=1e-3,E=-0.5/O.n**2;let worst=0;
 for(const r of [0.7,2.3,5.1,11,17])for(const t of [0.4,1.1,2.2]){const p=f(r,t);const lap=(f(r+h,t)-2*p+f(r-h,t))/h/h+(f(r+h,t)-f(r-h,t))/h/r+((f(r,t+h)-2*p+f(r,t-h))/h/h+Math.cos(t)/Math.sin(t)*(f(r,t+h)-f(r,t-h))/2/h)/r/r-O.m**2*p/(r*Math.sin(t))**2;
  if(Math.abs(p)>1e-4)worst=Math.max(worst,Math.abs((-0.5*lap-p/r)/p-E))}
 let a=0,b=0;for(let r=0.005;r<250;r+=0.01){let q=0;const t=O.l===0?1:O.l===2?0.3:O.m===2?0.9:0.5;const v=f(r,t)**2*r*r;a+=v;b+=v*r}
 x.curOrbKey=k;x.updateOrbUI();console.log(k,'max |H psi/psi - E_n| =',worst.toExponential(1),'| <r> numeric',(b/a).toFixed(3),'|',L.get('orbNodes').textContent,'|',L.get('orbStat').textContent)}
// orbit: page integrator
function run(eps,T){x.epsGR=eps;x.resetOrbit();let prev2=1e9,prev1=1e9,last=0,cum=0,pang=0,peri=[0],mn=1e9,mx=0,rmin=9;
 for(let i=0;i<T;i++){x.stepOrbit(1);const s=x.st,r=Math.hypot(s[0],s[1]),th=Math.atan2(s[1],s[0]);let d=th-last;d-=2*Math.PI*Math.round(d/2/Math.PI);cum+=d;last=th;
  if(i>20&&prev1<prev2&&prev1<=r)peri.push(pang);prev2=prev1;prev1=r;pang=cum;const Lz=s[0]*s[3]-s[1]*s[2],A=Math.hypot(s[3]*Lz-s[0]/r,-s[2]*Lz-s[1]/r);mn=Math.min(mn,A);mx=Math.max(mx,A);rmin=Math.min(rmin,r)}
 const d=peri.slice(1).map((v,i)=>v-peri[i]-2*Math.PI);return{prec:d.reduce((a,b)=>a+b,0)/d.length*180/Math.PI,mn,mx,rmin,n:d.length}}
// exact for u''+u = 1/L^2 + 3 eps u^2 with the same start
function exact(eps){const rp=.45,L2=rp*rp*1.55/.45,u1=1/rp,E2=1.55/.45-2/rp-2*eps*L2/rp**3; // 2E
 const g=u=>(E2+2*u)/L2-u*u+2*eps*u**3; // (du/dphi)^2
 // other turning point below u1
 let lo=1e-6,hi=u1-1e-4;for(let i=0;i<80;i++){const m=(lo+hi)/2;g(m)<0?lo=m:hi=m}const u2=lo,N=200000;let s=0;
 for(let i=0;i<N;i++){const th=Math.PI*(i+.5)/N,u=(u1+u2)/2-(u1-u2)/2*Math.cos(th);s+=(u1-u2)/2*Math.sin(th)/Math.sqrt(g(u))*Math.PI/N}return (2*s-2*Math.PI)*180/Math.PI}
for(const eps of [0,0.001,0.01,0.032,0.042]){const r=run(eps,60000);console.log('eps',eps,'page precession/orbit',r.prec.toFixed(3),'deg | exact quadrature',exact(eps).toFixed(3),'| 6 pi eps/(a(1-e^2))',(6*Math.PI*eps/.6975*180/Math.PI).toFixed(3),'| |A| range',r.mn.toFixed(4),r.mx.toFixed(4),'orbits',r.n)}
x.epsGR=0.032;x.resetOrbit();x.drawOrbit();console.log('readout',L.get('lrlStat').textContent,L.log.text.filter(s=>/SO|∠/.test(s)));console.log('errors',L.log.errors,'bad',L.badText());

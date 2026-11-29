// Runs the page's own KdV and FPUT steppers. Run from the project root: node <path>/lab31_soliton_fput.js
const load=require('./load_page');
const {api}=load('labs/soliton_fput_viz.html',`globalThis.__api={initKdV,stepKdV,drawKdV,u:()=>uPhys,t:()=>kdvT,stat:()=>({I2:uPhys.reduce((s,v)=>s+v*v,0)*dxK,I20:I2_init}),
 reset:resetFPUT,step:stepFPUT,setA:a=>{alphaF=a},h:()=>history,
 energy:()=>{let K=0,V=0;for(let j=0;j<NF;j++)K+=0.5*pF[j]*pF[j];for(let j=0;j<=NF;j++){const d=(j<NF?qF[j]:0)-(j>0?qF[j-1]:0);V+=d*d/2+alphaF*d*d*d/3}return K+V},
 total16:()=>{let s=0;for(let m=1;m<=NF;m++){let Q=0,P=0;for(let j=0;j<NF;j++){const b=Math.sqrt(2/(NF+1))*Math.sin(Math.PI*m*(j+1)/(NF+1));Q+=b*qF[j];P+=b*pF[j]}const w=2*Math.sin(Math.PI*m/(2*(NF+1)));s+=0.5*(P*P+w*w*Q*Q)}return s}};`,{iife:true});
// --- KdV phase shift as drawn: peak position minus dashed free-flight position
const N=128,L=40,dx=L/N;
const peak=(u,guess,hw)=>{let best=-1e9,bi=0;for(let i=0;i<N;i++){let d=((i*dx-guess+L/2)%L+L)%L-L/2;if(Math.abs(d)<hw&&u[i]>best){best=u[i];bi=i}}const a=u[(bi+N-1)%N],b=u[bi],c=u[(bi+1)%N],e=0.5*(a-c)/(a-2*b+c);return{x:(bi+e)*dx,amp:b-0.25*(a-c)*e}};
const s1=2/Math.sqrt(2)*Math.log((Math.SQRT2+Math.sqrt(.65))/(Math.SQRT2-Math.sqrt(.65))), s2=-2/Math.sqrt(.65)*Math.log((Math.SQRT2+Math.sqrt(.65))/(Math.SQRT2-Math.sqrt(.65)));
api.initKdV('2sol'); console.log(`exact shifts: tall ${s1.toFixed(3)}, short ${s2.toFixed(3)}`);
let steps=0; for(const T of [15,18]){const n=Math.round(T/0.015);api.stepKdV(n-steps);steps=n;const t=api.t();
  for(const [x0,c,s] of [[8,2,s1],[19,.65,s2]]){const free=(x0+c*t)%L,p=peak(api.u(),(free+s+L)%L,3);console.log(`t=${t.toFixed(1)} c=${c}: measured offset ${((((p.x-free+L/2)%L)+L)%L-L/2).toFixed(3)} amplitude ${p.amp.toFixed(3)} (initial ${(c/2).toFixed(3)})`)}}
for(const mode of ['2sol','cos']){api.initKdV(mode);let worst=0,hi=0,lo=0,n=0;for(let f=0;f<36000;f++){api.stepKdV(3);const s=api.stat();worst=Math.max(worst,Math.abs(s.I2-s.I20)/s.I20);for(const v of api.u()){hi=Math.max(hi,v);lo=Math.min(lo,v)} if([600,3600,36000-1].includes(f))console.log(`${mode} after ${(f+1)/60|0}s on screen (t=${api.t().toFixed(0)}): max I2 drift ${(100*worst).toFixed(3)}%, u range [${lo.toFixed(2)},${hi.toFixed(2)}] (plot top is 1.38)`)}}
// --- FPUT
function run(alpha,tmax=1300){api.setA(alpha);api.reset();const E0=api.energy();let drift=0,min=2,tmin=0,pk=0,tp=0,minT=2,pkT=0,late=false;
  let n=0;while(n*4<tmax){api.step(80);n++;const h=api.h(),p=h[h.length-1],e=p.m[0],f=e*1; const tot=api.total16(); const E1abs=null; drift=Math.max(drift,Math.abs(api.energy()-E0)/E0);
    if(e<min){min=e;tmin=p.t} if(p.t>450&&e>pk){pk=e;tp=p.t}}
  return `alpha=${alpha.toFixed(2)}: shown E1 min ${(100*min).toFixed(1)}% at t=${tmin.toFixed(0)}, later max ${(100*pk).toFixed(1)}% at t=${tp.toFixed(0)}; energy drift ${drift.toExponential(1)}`}
for(const a of [0,0.05,0.10,0.18,0.25,0.30,0.34]) console.log(run(a));
console.log('alpha=0.25 over a long run (second and later recurrences):');
api.setA(0.25);api.reset();const peaks=[];let prev=[];for(let i=0;i<2500;i++){api.step(80);const p=api.h().at(-1);prev.push(p);if(prev.length>3)prev.shift();if(prev.length===3&&prev[1].m[0]>0.8&&prev[1].m[0]>=prev[0].m[0]&&prev[1].m[0]>prev[2].m[0]&&prev[1].t>500)peaks.push(`${(100*prev[1].m[0]).toFixed(1)}%@${prev[1].t.toFixed(0)}`)}
console.log(' ',peaks.join(' '));

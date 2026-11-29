// Lab 38: page's radial SLE vs the correct tip composition gamma_m = f_0∘...∘f_m(e^{i theta_m}).
// Run: node lab38_sle.js <path/to/sle_gff_viz.html>
const src=require('fs').readFileSync(process.argv[2],'utf8');
const a=src.indexOf('function invRadialSlit'),b=src.indexOf('const sleCanvas');
const body=src.slice(a,b);
let s=1;const R=()=>(s=(s*48271)%2147483647)/2147483647;const g=()=>Math.sqrt(-2*Math.log(R()))*Math.cos(2*Math.PI*R());
const page=new Function(`const N_SLE=240,T_SLE=2.4;let kappa,slePts,revealIdx;const brownianIncrements=new Float64Array(N_SLE);${body};
return (k,inc)=>{kappa=k;brownianIncrements.set(inc);buildRadialSLE();return {pts:slePts,f:invRadialSlit};};`)();
const dt=.01,E=Math.exp(-dt);
function correct(k,inc,f){let acc=0;const th=inc.map(x=>acc+=Math.sqrt(k)*x);const out=[];
 for(let m=0;m<inc.length;m++){let x=Math.cos(th[m]),y=Math.sin(th[m]);for(let j=m;j>=0;j--){const c=Math.cos(th[j]),sn=Math.sin(th[j]);const [u,v]=f(x*c+y*sn,y*c-x*sn,E);x=u*c-v*sn;y=u*sn+v*c;}out.push([x,y]);}return out;}
for(const k of [0,2,3,4,6,7]){let onC=0,onC2=0,n=0,jump=0,jump2=0,last=0,last2=0,T=100,dev=0;
 for(let t=0;t<T;t++){const inc=Array.from({length:240},()=>g()*Math.sqrt(dt));const {pts,f}=page(k,inc);const C=correct(k,inc,f);
  pts.forEach((p,i)=>{if(i){const r=Math.hypot(...p);if(r>0.9999)onC++;jump=Math.max(jump,0);}});
  C.forEach(p=>{if(Math.hypot(...p)>0.9999)onC2++;});n+=240;
  const seg=(P)=>{const L=P.slice(1).map((p,i)=>Math.hypot(p[0]-P[i][0],p[1]-P[i][1])).sort((x,y)=>x-y);return L[L.length-1]/L[L.length>>1];};
  jump+=seg(pts);jump2+=seg(C);
  const e=pts[pts.length-1],c=C[C.length-1];last+=Math.hypot(e[0]-c[0],e[1]-c[1]);dev+=Math.hypot(...e)>0.9999?1:0;}
 console.log(`kappa=${k}: page vertices on rim ${(100*onC/n).toFixed(1)}% (correct tips ${(100*onC2/n).toFixed(1)}%); longest/median segment page ${(jump/T).toFixed(0)} correct ${(jump2/T).toFixed(0)}; mean |page end - true tip| ${(last/T).toFixed(3)}; page end on rim ${dev}%`);}
// vertex-by-vertex distance between the plotted point and the true trace point at the same time
for(const k of [0,2,3,4,6]){let d=0,med=[],step=0,T=60,flip=0,bd=0;
 for(let t=0;t<T;t++){const inc=Array.from({length:240},()=>g()*Math.sqrt(dt));const {pts,f}=page(k,inc);const C=correct(k,inc,f);
  for(let m=0;m<240;m++){const e=Math.hypot(pts[m][0]-C[m][0],pts[m][1]-C[m][1]);med.push(e);}
  for(let m=1;m<240;m++)step+=Math.hypot(C[m][0]-C[m-1][0],C[m][1]-C[m-1][1])/239;}
 for(let t=0;t<2000;t++){const phi=0.3+R()*2.8;const w=[Math.cos(phi),Math.sin(phi)];const z=page(0,new Array(240).fill(0)).f; const [u,v]=z(w[0],w[1],E);bd++;if(v<0)flip++;if(t>300)break;}
 med.sort((a,b)=>a-b);console.log(`kappa=${k}: |plotted - true vertex| median ${med[med.length>>1].toFixed(4)} 95th pct ${med[Math.floor(.95*med.length)].toFixed(4)}; true mean step ${(step/T).toFixed(4)}; boundary points reflected by root tie ${(100*flip/bd).toFixed(0)}%`);}

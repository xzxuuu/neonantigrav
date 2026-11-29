// node lab-audit/batch-18-24/checks/lab18_knot_bz.js   (from repo root)
const load=require('./load_lab');
const L=load('labs/knot_bz_viz.html',['KNOTS','seedBZ','stepBZ','detectBZDefects','u','v']);
const K=L.x.KNOTS;
// ---- 1. Jones polynomial of the DRAWN 3D curves (own Gauss-code state sum) ----
function jonesFromCurve(curve){
  const N=3000, rot=[[0.0137,0.0071]]; const [a,b]=rot[0];
  const P=[...Array(N)].map((_,i)=>{let [x,y,z]=curve(2*Math.PI*(i+0.5)/N);
    let x1=x*Math.cos(a)+z*Math.sin(a), z1=-x*Math.sin(a)+z*Math.cos(a);
    return [x1, y*Math.cos(b)-z1*Math.sin(b), y*Math.sin(b)+z1*Math.cos(b)];});
  const ev=[], cr=[];
  for(let i=0;i<N;i++)for(let j=i+2;j<N;j++){ if(i===0&&j===N-1)continue;
    const p=P[i],p2=P[(i+1)%N],q=P[j],q2=P[(j+1)%N];
    const r=[p2[0]-p[0],p2[1]-p[1]],s=[q2[0]-q[0],q2[1]-q[1]], d=r[0]*s[1]-r[1]*s[0]; if(!d)continue;
    const t=((q[0]-p[0])*s[1]-(q[1]-p[1])*s[0])/d, w=((q[0]-p[0])*r[1]-(q[1]-p[1])*r[0])/d;
    if(t<0||t>=1||w<0||w>=1)continue;
    const zi=p[2]+t*(p2[2]-p[2]), zj=q[2]+w*(q2[2]-q[2]);
    const over = zi>zj; const sign = Math.sign(over? d : -d); // sign = z of (over x under)
    const c=cr.length; cr.push(sign); ev.push([i+t,c],[j+w,c]); }
  ev.sort((x,y)=>x[0]-y[0]);
  const n=cr.length, M=2*n, pos=cr.map(()=>[]); ev.forEach((e,k)=>pos[e[1]].push(k));
  const br={};
  for(let m=0;m<(1<<n);m++){
    // node 2k = start of arc k (leaving event k), 2k+1 = end of arc k (arriving at event k+1)
    const par=[...Array(2*M)].map((_,i)=>i), f=x=>{while(par[x]!==x)x=par[x]=par[par[x]];return x}, un=(x,y)=>{par[f(x)]=f(y)};
    for(let k=0;k<M;k++)un(2*k,2*k+1);
    let e=0;
    for(let c=0;c<n;c++){const isA=!((m>>c)&1); e+=isA?1:-1; const [i,j]=pos[c];
      const inI=2*((i-1+M)%M)+1,inJ=2*((j-1+M)%M)+1,outI=2*i,outJ=2*j;
      const oriented = (cr[c]>0)===isA;
      if(oriented){un(inI,outJ);un(inJ,outI)} else {un(inI,inJ);un(outI,outJ)}}
    const loops=n?new Set([...Array(2*M)].map((_,i)=>f(i))).size:1;
    let poly={[e]:1};
    for(let l=1;l<loops;l++){const nx={};for(const k in poly){for(const s of[2,-2])nx[+k+s]=(nx[+k+s]||0)-poly[k]}poly=nx}
    for(const k in poly)br[k]=(br[k]||0)+poly[k];
  }
  const w=cr.reduce((a,b)=>a+b,0), V={};
  for(const k in br){if(!br[k])continue; const ex=+k-3*w; V[-ex/4]=br[k]*(Math.abs(w)%2?-1:1)}
  return {crossings:n,writhe:w,V};
}
const absAt=(V,th)=>{let r=0,i=0;for(const p in V){r+=V[p]*Math.cos(p*th);i+=V[p]*Math.sin(p*th)}return Math.hypot(r,i)};
for(const key in K){
  const j=jonesFromCurve(K[key].curve); const typed=Object.fromEntries(K[key].terms);
  const same=JSON.stringify(Object.entries(j.V).map(([a,b])=>[+a,b]).sort((x,y)=>x[0]-y[0]))===JSON.stringify(K[key].terms.slice().sort((x,y)=>x[0]-y[0]));
  console.log(key,'drawn curve: n=',j.crossings,'w=',j.writhe,JSON.stringify(j.V),'| typed matches drawn:',same,'| |V(z5)| typed=',absAt(typed,2*Math.PI/5).toFixed(4),'label:',K[key].fibStr);
}
// ---- 2. BZ presets run with the page's own stepper/detector ----
for(const mode of ['single','pair','collide']){
  L.x.seedBZ(mode); let t=0; const out=[];
  for(const T of [0,60,200,500,1000,2000,4000,8000,16000]){ L.x.stepBZ(T-t); t=T;
    const d=L.x.detectBZDefects(); const p=d.filter(q=>q.q>0).length, m=d.filter(q=>q.q<0).length;
    const u=L.x.u; let mx=0,ex=0; for(const a of u){if(a>mx)mx=a;if(a>0.5)ex++}
    out.push(`${T}:${p}+/${m}- umax=${mx.toFixed(2)} n(u>.5)=${ex}`);}
  console.log(mode,'(frame = 5 steps)\n  '+out.join('\n  '));
}
console.log('errors',L.log.errors,'bad text',L.badText());
// ---- 3. convention-free handedness: Gauss writhe integral (positive = right-handed) ----
for(const key of ['trefR','trefL','cinq','fig8']){ const N=800,P=[...Array(N)].map((_,i)=>K[key].curve(2*Math.PI*i/N));
  const d=P.map((p,i)=>P[(i+1)%N].map((v,k)=>v-p[k])), m=P.map((p,i)=>p.map((v,k)=>v+d[i][k]/2)); let W=0;
  for(let i=0;i<N;i++)for(let j=0;j<N;j++){if(i===j)continue;const r=m[i].map((v,k)=>v-m[j][k]),a=d[i],b=d[j];
    W+=((a[1]*b[2]-a[2]*b[1])*r[0]+(a[2]*b[0]-a[0]*b[2])*r[1]+(a[0]*b[1]-a[1]*b[0])*r[2])/Math.hypot(...r)**3;}
  console.log('Gauss writhe',key,(W/4/Math.PI).toFixed(3));}

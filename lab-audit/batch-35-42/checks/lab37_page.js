// Lab 37: runs the page's own shuffling + eigensolver. Run: node lab37_page.js <path/to/arctic_ginibre_viz.html>
const fs=require('fs');const src=fs.readFileSync(process.argv[2],'utf8');
const grab=(name,end)=>{const a=src.indexOf('function '+name);const b=src.indexOf(end,a);return src.slice(a,b);};
const az=grab('inAztec','function resetAztec'), qr=grab('complexEigvals','function solveRMT');
const api=new Function(`let azOrder=0,azDominoes=[];${az};${qr};
 return {run(n){azOrder=0;azDominoes=[];for(let i=0;i<n;i++)azStepOnce();return azDominoes;},eig:complexEigvals,inA:inAztec};`)();
// exact cover + uniformity
function cover(D,n){const M=2*n,c=new Array(M*M).fill(0);for(const d of D){c[d.r*M+d.c]++;c[d.k<2?d.r*M+d.c+1:(d.r+1)*M+d.c]++;}
 for(let r=0;r<M;r++)for(let k=0;k<M;k++)if(c[r*M+k]!==(api.inA(r,k,n)?1:0))return false;return true;}
let ok=true;for(let t=0;t<200;t++)ok=ok&&cover(api.run(36),36);console.log('n=36 exact tiling x200:',ok);
for(const n of [2,3]){const cnt={};const T=n==2?80000:320000;for(let t=0;t<T;t++){const key=api.run(n).map(d=>d.r+','+d.c+','+d.k).sort().join(';');cnt[key]=(cnt[key]||0)+1;}
 const v=Object.values(cnt),E=T/2**(n*(n+1)/2);console.log('n',n,'distinct',v.length,'of',2**(n*(n+1)/2),'chi2/df',(v.reduce((s,x)=>s+(x-E)**2/E,0)/(v.length-1)).toFixed(2));}
// frozen purity vs radius cut, n=36 and 40
const expd=(dr,dc)=>Math.abs(dr)>Math.abs(dc)?(dr<0?0:1):(dc<0?2:3);
for(const n of [36,40]){const cuts=[0.95,1.0,1.03,1.07,1.1];const acc=cuts.map(()=>[0,0]);let all=cuts.map(()=>0);const T=400;
 for(let t=0;t<T;t++){const D=api.run(n);const bad=cuts.map(()=>0);for(const d of D){const dr=d.r+(d.k>1?.5:0)-(n-.5),dc=d.c+(d.k<2?.5:0)-(n-.5),rad=Math.hypot(dr,dc)/(n/Math.SQRT2);
   cuts.forEach((c,i)=>{if(rad>c){acc[i][1]++;if(d.k===expd(dr,dc))acc[i][0]++;else bad[i]++;}});} bad.forEach((b,i)=>{if(b===0)all[i]++;});}
 cuts.forEach((c,i)=>console.log(`n=${n} r>${c}R: frozen fraction ${(acc[i][0]/acc[i][1]).toFixed(4)}, runs with 100% ${(100*all[i]/T).toFixed(0)}%`));}
// eigen matrices for numpy comparison
const n=72;let s=12345;const R=()=>(s=(s*48271)%2147483647)/2147483647;const gn=()=>Math.sqrt(-2*Math.log(R()))*Math.cos(2*Math.PI*R());
const out=[];for(const dist of ['gauss','coin'])for(const tau of [-1,-0.95,-0.5,0,0.5,0.95,1])for(let t=0;t<5;t++){
 const f=()=>dist==='gauss'?gn():(R()<.5?-1:1);const herm=()=>{const A=new Float64Array(n*n),B=new Float64Array(n*n);for(let i=0;i<n;i++){A[i*n+i]=f()/Math.sqrt(n);for(let j=i+1;j<n;j++){const a=f()/Math.sqrt(2*n),b=f()/Math.sqrt(2*n);A[i*n+j]=a;B[i*n+j]=b;A[j*n+i]=a;B[j*n+i]=-b;}}return[A,B];};
 const[H,Hi]=herm(),[K,Ki]=herm(),cH=Math.sqrt(.5*(1+tau)),cK=Math.sqrt(.5*(1-tau));const Mr=H.map((v,i)=>cH*v-cK*Ki[i]),Mi=Hi.map((v,i)=>cH*v+cK*K[i]);
 const r=Array.from(Mr),im=Array.from(Mi);out.push({dist,tau,r,im,e:api.eig(Mr,Mi,n)});}
fs.writeFileSync('lab37_eigs.json',JSON.stringify(out));

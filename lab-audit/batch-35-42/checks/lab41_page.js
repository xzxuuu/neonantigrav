// Lab 41: runs the page's own Voronoi/Lloyd and Hungarian code, then counts with separate code.
// Run: node lab41_page.js <path/to/ot_voronoi_viz.html> [dir]   (dir: dump cost matrices for lab41_scipy.py)
const src=require('fs').readFileSync(process.argv[2],'utf8');
const cut=(a,b)=>src.slice(src.indexOf(a),src.indexOf(b));
const code=cut('const N_VOR','const vorCanvas')+cut('const N_OT','let otPreset');
let stat='';const doc={getElementById:()=>({set textContent(v){stat=v}})};
const api=new Function('document','updateVorButtons',`${code};return{scatter(){scatterSites()},step(){stepLloyd()},active:()=>lloydActive,iter:()=>lloydIter,cells:()=>cells,
hungarian,makeRing,makeCircumpunct,makeSquare,makeTwins};`)(doc,()=>{});
const hist=[];
for(let r=0;r<40;r++){api.scatter();while(api.active())api.step();const m=stat.match(/=([\d.]+) · Hex (\d+)/);hist.push([+m[1],+m[2],api.iter()]);}
console.log('first load: E/Ehex',hist[0][0],'Hex%',hist[0][1],'iters',hist[0][2]);
const col=i=>hist.map(h=>h[i]).sort((a,b)=>a-b);const med=a=>a[a.length>>1];
console.log(`40 scatters: E/Ehex min ${col(0)[0]} median ${med(col(0))} max ${col(0)[39]}; interior hex% min ${col(1)[0]} median ${med(col(1))} max ${col(1)[39]}`);
const cross=(p,q,r,s)=>{const o=(a,b,c)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]),e=1e-12;return o(p,q,r)*o(p,q,s)<-e&&o(r,s,p)*o(r,s,q)<-e;};
for(const [name,A,B] of [['ringCirc',api.makeRing(84),api.makeCircumpunct(84)],['sqRing',api.makeSquare(84),api.makeRing(84)],['twinRing',api.makeTwins(84),api.makeRing(84)]]){
 const C=A.map(p=>B.map(q=>(p[0]-q[0])**2+(p[1]-q[1])**2));const as=api.hungarian(C),T=Array.from(as,j=>B[j]);
 let x=0,v=0,minD=9;for(let i=0;i<84;i++)for(let j=i+1;j<84;j++){if(cross(A[i],T[i],A[j],T[j]))x++;
  if((A[i][0]-A[j][0])*(T[i][0]-T[j][0])+(A[i][1]-A[j][1])*(T[i][1]-T[j][1])<-1e-10)v++;
  for(let t=.05;t<.96;t+=.01){const d=Math.hypot((1-t)*(A[i][0]-A[j][0])+t*(T[i][0]-T[j][0]),(1-t)*(A[i][1]-A[j][1])+t*(T[i][1]-T[j][1]));if(d<minD)minD=d;}}
 let two=0;for(let i=0;i<84;i++)for(let j=i+1;j<84;j++)if(C[i][as[i]]+C[j][as[j]]>C[i][as[j]]+C[j][as[i]]+1e-12)two++;
 console.log(`${name}: crossing segment pairs ${x}; monotonicity violations ${v}/3486; improving swaps ${two}; closest same-time pair for 0.05<t<0.95: ${minD.toFixed(4)}; W2=${Math.sqrt(A.reduce((s,_,i)=>s+C[i][as[i]],0)/84).toFixed(4)}`);
 if(process.argv[3])require('fs').writeFileSync(`${process.argv[3]}/lab41_${name}.json`,JSON.stringify({C,cost:A.reduce((s,_,i)=>s+C[i][as[i]],0)}));}

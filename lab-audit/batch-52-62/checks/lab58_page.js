// Lab 58: page's DPLL and Metropolis code with many replicates. Run from the project root: node <this file>
const fs=require('fs');const s=fs.readFileSync('labs/spinglass_sat_viz.html','utf8');
const cut=(a,b)=>s.slice(s.indexOf(a),s.indexOf(b));
const D=new Function('const N_SAT=36;'+cut('function makeRandom3SAT','function runLiveAlpha')+'return {runBatchAt};')();
for(const N of [36]){console.log('page DPLL N=36, 4000 formulas per alpha:');
 for(const a of [1.5,2.25,2.5,3.0,3.5,3.9,4.15,4.25,4.35,4.65,5.1,5.75,6.0,6.5]){const b=D.runBatchAt(a,4000);console.log(`  alpha ${a}: P(SAT) ${(100*b.pSat).toFixed(1)}%  mean nodes ${b.meanNodes.toFixed(1)}  max ${b.maxNodes}`);}}
const G=new Function("const document={getElementById:()=>({}),querySelectorAll:()=>[]};function drawGlass(){}"+cut('const L = 20','  function applyZ2GaugeTransform')+
 `return {set(p,T){disorderPct=p;glassT=T;},run(){initBonds();let e=0,u=0;for(let r=0;r<L;r++)for(let c=0;c<L;c++){const i=r*L+c;const h=Jh[i]*sA[i]*sA[idx(r,c+1)],v=Jv[i]*sA[i]*sA[idx(r+1,c)];e-=h+v;u+=(h<0)+(v<0);}let q=0;for(let i=0;i<L*L;i++)q+=sA[i]*sB[i];return [e/400,u/8,Math.abs(q/400)];}};`)();
for(const [p,T] of [[0,0.45],[0,3.0],[50,0.45],[50,3.0],[50,0.1]]){G.set(p,T);let a=[0,0,0],full=0;const R=300;for(let k=0;k<R;k++){const x=G.run();x.forEach((v,i)=>a[i]+=v/R);if(x[1]>0.01)full++;}
 console.log(`p_-=${p}% T=${T}: mean E/N ${a[0].toFixed(3)}, "Unsatisfied Bonds ... Irreducible conflict" ${a[1].toFixed(1)}% (nonzero in ${full}/${R} runs), |q_AB| ${a[2].toFixed(2)}`);}

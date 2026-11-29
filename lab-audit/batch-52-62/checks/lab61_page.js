// Lab 61: page's SAE, induction circuit and RoPE kernel over many replicates. Run from the project root: node <this file>
const fs=require('fs');const s=fs.readFileSync('labs/llm_interp_viz.html','utf8');
const cut=(a,b)=>s.slice(s.indexOf(a),s.indexOf(b));
// --- SAE: page's init + training, evaluated with the page's own recovery rule (cos > 0.96) ---
const S=new Function('function drawSAE(){}'+cut('const M_SAE = 8','const saeCanvas')+cut('function initSAE','function drawSAE')+
 `return {init:initSAE,train:trainSAEEpochs,eval(){let sse=0,sst=0;const used=new Array(H_SAE).fill(0);for(const x of saeSamples){let a=0,j=0;W_DEC.forEach((w,k)=>{const v=w[0]*x[0]+w[1]*x[1];if(v>a){a=v;j=k;}});used[j]++;sse+=(a*W_DEC[j][0]-x[0])**2+(a*W_DEC[j][1]-x[1])**2;sst+=x[0]**2+x[1]**2;}
 const best=W_TRUE.map(t=>Math.max(...W_DEC.map(w=>t[0]*w[0]+t[1]*w[1])));const off=W_DEC.filter(w=>Math.max(...W_TRUE.map(t=>t[0]*w[0]+t[1]*w[1]))<=0.96).length;
 return {rec:best.filter(v=>v>0.96).length,cos:best.reduce((a,b)=>a+b)/8,r2:1-sse/sst,off};}};`)();
for(const [name,ep] of [['untrained random init',0],['after 60 epochs',60],['after 200 epochs',200]]){let a={rec:0,cos:0,r2:0,off:0},all=0,R=300;
 for(let i=0;i<R;i++){S.init();if(ep)S.train(ep);const e=S.eval();for(const k in a)a[k]+=e[k]/R;all+=e.rec===8;}
 console.log(`SAE ${name}: features "recovered" ${a.rec.toFixed(2)}/8 (8/8 in ${(100*all/R).toFixed(0)}% of runs), mean cos ${a.cos.toFixed(3)}, R^2 ${a.r2.toFixed(3)}, atoms not on any ray ${a.off.toFixed(1)}/12`);}
// --- induction: re-run page logic without drawing ---
const body=cut('const TOK_CHARS','const tokenRibbon')+cut('function makeInductionSeq','function runAndDrawInduction');
const run=cut('const n = T_IND;\n    // Layer 1','    // Update Token Ribbon');
const I=new Function(body+`return function(abl){ablateL1=abl;makeInductionSeq();${run} return {hit:bestV===tokB,pB};}`)();
for(const abl of [false,true]){let h=0,p=0,R=100000;for(let i=0;i<R;i++){const r=I(abl);h+=r.hit;p+=r.pB;}console.log(`induction ${abl?'ABLATED':'intact '}: top-1 copy ${(100*h/R).toFixed(1)}%, mean P(B) ${(100*p/R).toFixed(1)}%   (chance 1/12 = 8.3%)`);}
// --- RoPE ---
const K=(D,b)=>{let t=0;for(let k=0;k<32;k++)t+=Math.cos(D*b**(-2*k/64));return t/32;};
console.log('base 10k, Delta=2000: slowest clock angle',(2000*1e4**(-62/64)*180/Math.PI).toFixed(1),'deg; it reaches 90 deg only at Delta =',Math.round(Math.PI/2/1e4**(-62/64)),'; K(2000) =',K(2000,1e4).toFixed(3));
let first=0;for(let D=1;D<=4096;D++)if(K(D,1e4)<0){first=D;break;}console.log('first Delta with K<0 at base 10k:',first);

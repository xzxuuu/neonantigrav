// Runs the page's own runExactMWPM on all 4096 syndromes and compares correction weight with brute force.
const fs=require('fs');
const html=fs.readFileSync('labs/surface_code_lab.html','utf8');
const src=html.slice(html.indexOf('const D = 5;'), html.indexOf('// 2. Monte Carlo Threshold Data'));
const f=new Function(src+'; return {STABS,getDefects,runExactMWPM,setErr:(e)=>{physErr=e;}};')();
const best=new Map();
const syn=bits=>f.STABS.reduce((s,st,i)=>s|((st.qubits.reduce((p,[r,c])=>p^((bits>>>(r*5+c))&1),0))<<i),0);
const col=[]; for(let q=0;q<25;q++) col.push(syn(1<<q));
let fr=[0]; best.set(0,0);
while(fr.length){const nx=[]; for(const s of fr) for(const c of col){const t=s^c; if(!best.has(t)){best.set(t,best.get(s)+1); nx.push(t);}} fr=nx;}
let bad=0, wrongSyn=0;
for(let s=0;s<4096;s++){
  const defs=[]; for(let i=0;i<12;i++) if(s>>i&1) defs.push(i);
  const m=Array(25).fill(0); for(const [r,c] of f.runExactMWPM(defs)) m[r*5+c]^=1;
  let out=0, w=0; m.forEach((v,q)=>{ if(v){out^=col[q]; w++;} });
  if(out!==s) wrongSyn++; if(w!==best.get(s)) bad++;
}
console.log('syndromes reachable',best.size,'page decoder: wrong syndrome',wrongSyn,'non-minimal weight',bad);

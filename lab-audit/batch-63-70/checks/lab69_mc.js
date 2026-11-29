// Lab 69: page's live MC (same move set), how often the "Anneal" and "Quench" buttons reach E*. run from project root: node lab69_mc.js
const h=require('fs').readFileSync('labs/protein_folding_viz.html','utf8');
const body=h.slice(h.indexOf('const SEQS = {'),h.indexOf('const hpLatticeCanvas'))+h.slice(h.indexOf('function stepMC'),h.indexOf('const hpLatticeCanvas'))*0;
const a=h.indexOf('const SEQS = {'),b=h.indexOf('const hpLatticeCanvas = ');
const src=h.slice(a,b).replace(/function resetHP[\s\S]*?(?=function stepMC)/,'');
const run=new Function(src+`return function(key,mode,runs,ticks){let hit=0,end=0,best=0;for(let r=0;r<runs;r++){const s=SEQS[key].str;Object.assign(hpState,{isH:[...s].map(c=>c==='H'),coords:[...s].map((_,i)=>[i,0]),E:0,bestE:0,step:0,histE:[],histT:[]});
 for(let k=1;k<=ticks;k++){hpState.T=mode==='anneal'?1.4*Math.pow(.18/1.4,Math.min(1,k/260)):.04;stepMC(35)}hit+=hpState.bestE<=SEQS[key].targetE;end+=hpState.E<=SEQS[key].targetE;best+=hpState.bestE}return {key,mode,moves:ticks*35,everHit:hit+'/'+runs,atTargetAtEnd:end+'/'+runs,meanBest:(best/runs).toFixed(2),min:0}}`)();
for(const k of['funnel12','glass12','dill20']){console.log(run(k,'anneal',60,260));console.log(run(k,'quench',60,260))}

// Lab 58: page's DPLL answer vs brute force on small formulas. Run from the project root: node <this file>
const fs=require('fs');const s=fs.readFileSync('labs/spinglass_sat_viz.html','utf8');
const D=new Function(s.slice(s.indexOf('function makeRandom3SAT'),s.indexOf('function runBatchAt'))+'return {makeRandom3SAT,dpllSolve};')();
let bad=0,N=14,T=4000;for(let t=0;t<T;t++){const m=Math.round(N*(2+4*Math.random())),f=D.makeRandom3SAT(N,m);let sat=false;
 for(let x=0;x<(1<<N)&&!sat;x++)sat=f.every(c=>c.some(l=>(l>0)===!!(x>>(Math.abs(l)-1)&1)));if(sat!==D.dpllSolve(f,N).sat)bad++;}
console.log(`${bad} disagreements in ${T} formulas`);

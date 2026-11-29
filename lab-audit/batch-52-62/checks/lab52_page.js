// Lab 52: run the page's own eigen-solvers headless. Run from the project root: node <this file>
const fs=require('fs');
const src=fs.readFileSync('labs/free_bbp_viz.html','utf8');
const core=src.slice(src.indexOf('function mulberry32'), src.indexOf('// ---------------- UI STATE'));
const out={};
eval(core+`
sampleGOE(); buildFreeEnsemble();
out.bbp={};
for(const th of [0.5,1.0,1.8,2.5]){const r=solveBBP(th); out.bbp[th]=[+r.lam1.toFixed(3),+r.overlap.toFixed(3)];}
// spread over 40 matrices at theta=1.0 and 1.25
for(const th of [0.5,1.0,1.25]){const o=[],l=[];for(goeSeed=11;goeSeed<51;goeSeed++){sampleGOE();const r=solveBBP(th);o.push(r.overlap);l.push(r.lam1);}
 out['spread_'+th]={ovMin:Math.min(...o).toFixed(3),ovMean:(o.reduce((a,b)=>a+b)/40).toFixed(3),ovMax:Math.max(...o).toFixed(3),lamMin:Math.min(...l).toFixed(3),lamMax:Math.max(...l).toFixed(3)};}
out.free={};
for(const [K,p] of [[2,0],[2,50],[2,100],[3,100],[12,100],[12,0]]){computeFreeSpectrum(K,p);
 const nb=38,bw=5.2/nb,c=new Array(nb).fill(0);for(const e of freeEigs){const i=Math.floor((e+2.6)/bw);if(i>=0&&i<nb)c[i]++;}
 const dens=c.map(v=>v/(freeEigs.length*bw));
 out.free[K+'_'+p]={m2:+freeMoments.m2.toFixed(3),m4:+freeMoments.m4.toFixed(3),m6:+freeMoments.m6.toFixed(3),maxAbs:+Math.max(...freeEigs.map(Math.abs)).toFixed(3),
 barsClippedAt085:dens.filter(d=>d>0.85).map(d=>+d.toFixed(2))};}
// eigensolver check: dump one dense matrix and its eigenvalues
const n=24,A=new Float64Array(n*n);const rr=mulberry32(5);for(let i=0;i<n;i++)for(let j=i;j<n;j++){A[i*n+j]=A[j*n+i]=randN(rr);}
out.solver={n,A:Array.from(A),ev:symmetricEigs(A,n)};
`);
process.stdout.write(JSON.stringify(out));

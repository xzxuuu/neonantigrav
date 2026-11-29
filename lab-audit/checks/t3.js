const X=require('./extract'); const fs=require('fs');
let seed=7; Math.random=()=>{seed=(seed*16807)%2147483647;return (seed-1)/2147483646;};
console.log('=== #34 do patterns appear from the uniform state plus 1% noise (a Turing instability would)? page stepper');
{ const s=X.page('turing_dual_viz.html'); eval(X.between(s,'const G = 76;','let curMorph').replace(/const |let /g,'var '));
  var curMorph='coral', Du=0.16, Dv=0.08; eval(X.fn(s,'stepGrayScott')+'\n'+X.fn(s,'seedCircumpunct'));
  for(const m of ['coral','mitosis','spots']){ curMorph=m;
    for(let i=0;i<GN;i++){U[i]=1-0.01*Math.random();V[i]=0.01*Math.random();} stepGrayScott(6000); const a=Math.max(...V);
    seedCircumpunct(); stepGrayScott(6000); console.log(`  ${m.padEnd(8)} max v after 6000 steps: from 1% noise ${a.toExponential(1)} | from the page's large seed ${Math.max(...V).toFixed(2)}`); } }
console.log('=== #28 coherent and incoherent parts together');
{ const s=X.page('kuramoto_chimera_viz.html'); eval(X.between(s,'const M_CHI','function seedChimera').replace(/const /g,'var '));
  eval(['seedChimera','stepChimera','computeLocalR'].map(n=>X.fn(s,n)).join('\n'));
  const out=[]; for(const sd of [5,17,29,41,53,67]){ seed=sd; seedChimera(); for(let i=0;i<Math.round(2000/0.055);i++)stepChimera(0.055); let lo=0,hi=0; for(let k=0;k<40;k++){for(let q=0;q<20;q++)stepChimera(0.055); const r=computeLocalR(); lo+=Math.min(...r); hi+=Math.max(...r);} out.push(`${(lo/40).toFixed(2)}/${(hi/40).toFixed(2)}`);} console.log('  min/max local order at t=2000 over 6 seeds:',out.join('  ')); }
console.log('=== #13 quantum walk panel');
{ const s=X.page('walks_quantum_levy_viz.html'); eval(X.between(s,'const T_QW = 64;','// Precompute exact classical').replace(/const |let /g,'var ')); eval(X.fn(s,'computeQuantumWalk'));
  for(const p of [0,1]){pDecoh=p; computeQuantumWalk(); console.log(`  p=${p}: sigma ${qwSigma.toFixed(2)}, sigma/T ${(qwSigma/64).toFixed(4)}, total probability ${qwProb.reduce((a,b)=>a+b,0).toFixed(6)}  (theory: ${p?'sqrt(64)=8':'sigma/T -> 0.5412'})`);} }
console.log('=== #97 presets and stability perturbations');
{ const s=X.page('persistent_homology_tda_viz.html');
  eval(['rand','dist2','bitLengthBig','computeVRPersistence','buildPresetPoints'].map(n=>X.fn(s,n)).join('\n').replace(/^/,'var rngS=9701;\n'));
  const cnt=(b,e)=>b.filter(([x,y])=>x<=e+1e-9&&y>e+1e-9).length;
  for(const [n,e] of [['circle',0.78],['fig8',0.78],['odot',0.78],['clusters',0.65]]){const r=computeVRPersistence(buildPresetPoints(n)); console.log(`  ${n.padEnd(8)} at eps=${e}: b0=${cnt(r.h0,e)} b1=${cnt(r.h1,e)}`);}
  const clean=[...Array(18)].map((_,i)=>[Math.cos(i*Math.PI/9),Math.sin(i*Math.PI/9)]); const cases=[];
  for(const delta of [0.08,0.16,0.24]) for(let t=0;t<150;t++){ const noisy=clean.map(p=>{const a=Math.random()*6.2832,r=Math.sqrt(Math.random());return[p[0]+delta*r*Math.cos(a),p[1]+delta*r*Math.sin(a)];});
    const d=(A,B)=>Math.max(...A.map(a=>Math.min(...B.map(b=>dist2(a,b))))); const dH=Math.max(d(clean,noisy),d(noisy,clean));
    const r=computeVRPersistence(noisy), bC=2*Math.sin(Math.PI/18), dC=Math.sqrt(3); let dB;
    if(r.h1.length){const[bm,dm]=r.h1[0]; let nd=0; for(let i=1;i<r.h1.length;i++)nd=Math.max(nd,0.5*(r.h1[i][1]-r.h1[i][0])); dB=Math.max(Math.max(Math.abs(bm-bC),Math.abs(dm-dC)),nd);} else dB=0.5*(dC-bC);
    cases.push({delta,dH,shown:dB,h1:r.h1,clean:[[bC,dC]]}); }
  fs.mkdirSync('out',{recursive:true}); fs.writeFileSync('out/b97.json',JSON.stringify(cases)); }

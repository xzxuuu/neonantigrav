const X=require('./extract'); const zlib=require('zlib');
let seed=1; Math.random=()=>{seed=(seed*16807)%2147483647;return (seed-1)/2147483646;};
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;

console.log('=== #34 ECA readouts vs what is on screen');
{ const s=X.page('turing_dual_viz.html');
  eval(X.between(s,'const ECA_META','function runECA')+';globalThis.M=ECA_META;');
  const W=192,H=148;
  for(const rule of [110,90,30]){ const h4=[],zl=[];
    for(let tr=0;tr<(M[rule].seed==='single'?1:20);tr++){ const g=new Uint8Array(W*H);
      if(M[rule].seed==='single') g[W/2]=1; else for(let x=0;x<W;x++) g[x]=Math.random()<0.5?1:0;
      for(let t=0;t<H-1;t++)for(let x=0;x<W;x++){const i=(g[t*W+(x+W-1)%W]<<2)|(g[t*W+x]<<1)|g[t*W+(x+1)%W]; g[(t+1)*W+x]=(rule>>i)&1;}
      const c=new Array(16).fill(0); let n=0; for(let t=H>>1;t<H;t++)for(let x=0;x<W-3;x++){c[(g[t*W+x]<<3)|(g[t*W+x+1]<<2)|(g[t*W+x+2]<<1)|g[t*W+x+3]]++;n++;}
      h4.push(-c.filter(v=>v).reduce((a,v)=>a+v/n*Math.log2(v/n),0));
      const sub=g.slice((H>>1)*W), by=Buffer.alloc(sub.length>>3); for(let i=0;i<sub.length;i++) if(sub[i]) by[i>>3]|=128>>(i&7);
      zl.push(zlib.deflateSync(by,{level:9}).length/by.length); }
    console.log(`  rule ${rule}: label "${M[rule].label}" | on-screen grid: H4=${mean(h4).toFixed(2)} zlib=${mean(zl).toFixed(2)}`); } }

console.log('=== #48 classical recall of the displayed memory (page code, 400 trials per P)');
{ const s=X.page('hopfield_attention_viz.html');
  eval(X.between(s,'const SIDE = 10;','let numMemories').replace(/const /g,'var '));
  const ov=(a,b)=>a.reduce((t,v,i)=>t+v*b[i],0)/N_HOP;
  console.log('  overlap between the three picture memories: circle/X',ov(PAT_CIRC,PAT_X).toFixed(2),' circle/pi',ov(PAT_CIRC,PAT_PI).toFixed(2),' X/pi',ov(PAT_X,PAT_PI).toFixed(2));
  var numMemories=3, W_hop=new Float32Array(N_HOP*N_HOP), state=new Int8Array(PAT_CIRC), recalling=false, recallTickCount=0;
  eval(['trainHopfield','corruptState','hopfieldStepBatch'].map(n=>X.fn(s,n)).join('\n'));
  for(const P of [3,5,8,11,13,16,22]){ numMemories=P; trainHopfield(); let ok=0,perfectStart=0;
    for(let t=0;t<400;t++){ corruptState(0.30); for(let k=0;k<37;k++) hopfieldStepBatch(14); if(ov(state,PAT_CIRC)>0.95) ok++; }
    state.set(PAT_CIRC); for(let k=0;k<400;k++) hopfieldStepBatch(14); perfectStart=ov(state,PAT_CIRC);
    console.log(`  P=${String(P).padStart(2)} alpha=${(P/100).toFixed(2)} page says "${P/100>0.14?'Overloaded':'Below capacity'}": recall from 30% noise ${(ok/4).toFixed(0)}% | clean start ends at overlap ${perfectStart.toFixed(2)}`); } }

console.log('=== #48 attractors of the 6-key attention map');
{ const KEYS=[...Array(6)].map((_,k)=>[Math.cos(Math.PI*k/3),Math.sin(Math.PI*k/3)]);
  const s=X.page('hopfield_attention_viz.html'); eval(X.fn(s,'attentionStep'));
  for(const b of [1.9,2.05,2.5,4.2,6]){ const set=new Set();
    for(let t=0;t<300;t++){let x=Math.random()*2.4-1.2,y=Math.random()*2.4-1.2; for(let i=0;i<6000;i++)[x,y]=attentionStep(x,y,b); set.add(Math.hypot(x,y)<0.05?'origin':String(Math.round(Math.atan2(y,x)/(Math.PI/6)+12)%12*30));}
    console.log(`  beta=${b}: attractor directions ${[...set].sort((a,c)=>a-c).join(',')}`); } }

console.log('=== #28 does the 96-oscillator chimera persist? (page code)');
{ const s=X.page('kuramoto_chimera_viz.html');
  eval(X.between(s,'const M_CHI','function seedChimera').replace(/const /g,'var '));
  eval(['seedChimera','stepChimera','computeLocalR'].map(n=>X.fn(s,n)).join('\n'));
  for(const sd of [5,17,29,41,53,67]){ seed=sd; seedChimera(); const out=[]; let t=0;
    // page advances 2 x dt(0.055) per frame; 60 fps => 6.6 time units per second
    for(const mark of [20,400,2000,6000]){ while(t<mark){stepChimera(0.055);t+=0.055;} let lo=0,N=40; for(let k=0;k<N;k++){for(let q=0;q<20;q++){stepChimera(0.055);t+=0.055;} lo+=Math.min(...computeLocalR());} out.push(`t=${mark}:minR=${(lo/N).toFixed(2)}`);}
    console.log(`  seed ${sd}: ${out.join('  ')}`); } }

console.log('=== #13 foraging: add a straight-line walker (page code, 2000 races)');
{ const s=X.page('walks_quantum_levy_viz.html');
  eval(X.between(s,'const BOX = 60;','function makeWalker').replace(/const |let /g,'var '));
  eval(['makeWalker','resetRace','advanceWalker'].map(n=>X.fn(s,n)).join('\n'));
  for(const a of [1.05,1.2,1.5,2.0]){ levyAlpha=a; let L=0,B=0,St=0,n=2000;
    for(let r=0;r<n;r++){ resetRace(); const st=makeWalker(true); st.rem=1e9; const th=Math.random()*6.283; st.dx=Math.cos(th); st.dy=Math.sin(th);
      for(let d=0;d<BUDGET;d+=1.8){advanceWalker(brWalker,1.8);advanceWalker(lvWalker,1.8);}
      targets.forEach(t=>t.byLv=false); for(let d=0;d<BUDGET;d+=1.8)advanceWalker(st,1.8);
      L+=lvWalker.hits;B+=brWalker.hits;St+=st.hits; }
    console.log(`  alpha=${a}: Levy ${(L/n).toFixed(2)}  Brownian ${(B/n).toFixed(2)}  straight line ${(St/n).toFixed(2)} targets of 18`); } }

console.log('=== #97 stability readout over random perturbations (page code)');
{ const s=X.page('persistent_homology_tda_viz.html');
  const js=['dist2','bitLengthBig','computeVRPersistence'].map(n=>X.fn(s,n)).join('\n');
  eval(js);
  const clean=[...Array(18)].map((_,i)=>[Math.cos(i*Math.PI/9),Math.sin(i*Math.PI/9)]);
  console.log('  clean 18-gon top H1 bar',computeVRPersistence(clean).h1[0].map(v=>v.toFixed(4)).join(' -> '));
  const fs=require('fs'); const dumps=[];
  for(let i=0;i<60;i++){ const n=8+(i%17); const pts=[...Array(n)].map(()=>[Math.random()*2-1,Math.random()*2-1]); const r=computeVRPersistence(pts);
    dumps.push({pts,h0:r.h0.map(b=>[b[0],isFinite(b[1])?b[1]:1e9]),h1:r.h1.map(b=>[b[0],isFinite(b[1])?b[1]:1e9])}); }
  fs.mkdirSync('out',{recursive:true}); fs.writeFileSync('out/h97.json',JSON.stringify(dumps)); }

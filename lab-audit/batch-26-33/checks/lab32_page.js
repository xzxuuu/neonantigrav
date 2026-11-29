// Runs the page's own PD and replicator code. Run from the project root: node <path>/lab32_page.js
const load=require('./load_page');
const {api}=load('labs/game_evolution_viz.html',`globalThis.__api={seed:seedPD,step:stepPD,setb:b=>{bTemp=b},coop:()=>curG.reduce((s,v)=>s+v,0)/curG.length,g:()=>curG,L:L_PD,
 setEps:e=>{rpsEps=e;resetRPS()},rps:stepRPS,orbits:()=>orbits};`,{iife:true});
const hist=(mode,b,n)=>{api.setb(b);api.seed(mode);const h=[];for(let i=0;i<n;i++){api.step();h.push(api.coop())}return h};
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
console.log('Default view (single defector, 65x65, b=1.85): cooperation % by generation');
const h=hist('persian',1.85,4000); console.log(' ',[1,10,20,30,40,50,75,100,150,200,300,500,1000,2000,4000].map(g=>`${g}:${(100*h[g-1]).toFixed(0)}`).join('  '));
console.log('  one generation every 7 frames = ',(60/7).toFixed(1),'generations per second;  first generation with 0% cooperation:',h.findIndex(v=>v===0)+1,
 '; mean over generations 100-300:',(100*mean(h.slice(100,300))).toFixed(1)+'%','; min..max over all after 30:',(100*Math.min(...h.slice(30))).toFixed(0),(100*Math.max(...h.slice(30))).toFixed(0));
console.log('\n90% C random start, 40 runs per b: cooperation after generations 91-120');
for(const b of [1.2,1.45,1.75,1.8,1.85,1.9,1.95,2.0,2.05,2.15]){const m=[];for(let r=0;r<40;r++)m.push(mean(hist('rand',b,120).slice(90)));console.log(`  b=${b.toFixed(2)}: mean ${(100*mean(m)).toFixed(1)}%  range ${(100*Math.min(...m)).toFixed(0)}-${(100*Math.max(...m)).toFixed(0)}%`)}
console.log('\nSingle defector start per slider b: mean cooperation generations 100-300');
for(const b of [1.2,1.45,1.8,1.85,1.95,2.0,2.05,2.15]){const q=hist('persian',b,300);console.log(`  b=${b.toFixed(2)}: ${(100*mean(q.slice(100))).toFixed(1)}%  (gen 300: ${(100*q[299]).toFixed(1)}%)`)}
console.log('\nReplicator, page stepper (3 substeps per frame, 60 s of frames):');
for(const e of [0,-0.3,0.3,-0.4,0.4]){api.setEps(e);const H=()=>api.orbits()[0].x.reduce((p,v)=>p*v,1);const H0=H();let w=0,mn=1;for(let f=0;f<3600;f++){api.rps(3);w=Math.max(w,Math.abs(H()-H0));mn=Math.min(mn,...api.orbits()[0].x)}
 console.log(`  eps=${e}: H ${H0.toFixed(5)} -> ${H().toFixed(5)}  max |dH| ${w.toExponential(1)}  smallest frequency reached ${mn.toExponential(1)}`)}

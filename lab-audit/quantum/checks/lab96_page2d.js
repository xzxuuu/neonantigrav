// Page's 2D Metropolis and gauge transforms vs exact 2D results; flux-tube numbers.
const s=require('fs').readFileSync('labs/lattice_gauge_wilson_viz.html','utf8');
const cut=(a,b)=>s.slice(s.indexOf(a),s.indexOf(b));
const api=new Function(cut('function besselI','let activeTab = 0;')+cut('const L = 12;','function applyLocalGaugeAt')+cut('function applyLocalGaugeAt','window.setGaugeGroup').replace('window.scrambleGlobalGauge = function','const scramble = function')
 +`;return {besselI,run(g,b,n){gaugeGrp=g;betaVal=b;initLattice();let p=0,w=0;for(let i=0;i<500;i++)mcSweep();for(let i=0;i<n;i++){mcSweep();p+=computeWilsonLoop(1,1);w+=computeWilsonLoop(2,2);}return [p/n,w/n];},
 gauge(){const q=[...Array(144)].map((_,i)=>plaquetteVal(i%12,i/12|0));const X=linkX.slice(),Y=linkY.slice();scramble.call(null);let ch=0;for(let i=0;i<144;i++){if(Math.abs(Math.cos(linkX[i])-Math.cos(X[i]))+Math.abs(linkX[i]-X[i])>1e-12)ch++;if(linkY[i]!==Y[i])ch++;}
  const d=Math.max(...q.map((v,i)=>Math.abs(v-plaquetteVal(i%12,i/12|0))));return {reportedLinks:lastLinksFlipped,actualLinksChanged:ch,maxPlaqChange:d,reportedDrift:lastGaugeDrift};},state:()=>({...wLoopHistory})};`.replace('const d=','shockWaves.length=0;const d='))();
global.drawTab0=()=>{};
for(const [g,b] of [['u1',0.2],['u1',1.5],['u1',2.5],['u1',3.5],['z2',0.85]]){const [p,w]=api.run(g,b,20000); const ex=g==='u1'?api.besselI(1,b)/api.besselI(0,b):Math.tanh(b);
  console.log(g,'beta',b,'<P>',p.toFixed(4),'exact',ex.toFixed(4),'| W22',w.toFixed(4),'exact P^4',(ex**4).toFixed(4));}
for(const g of ['u1','z2']){api.run(g,g==='u1'?1.5:0.85,10); console.log(g,'global scramble',JSON.stringify(api.gauge()));}
console.log('flux tube: break at R = 4.8/0.9 =',(4.8/0.9).toFixed(2),'(page units); force 0.9 GeV/fm =',(0.9*1.602176634e-10/1e-15/9806.65).toFixed(1),'tonnes-force');

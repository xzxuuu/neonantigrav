// node lab-audit/batch-18-24/checks/lab19_topo.js  -> prints page values as JSON for lab19_topo.py
const load=require('./load_lab');
const L=load('labs/topo_insulator_viz.html',['solveSSH','updateSSHUI','sshMinE','sshEvals','sshEdgeProb','wHop','noiseOn','bondNoise','solveQWZ','updateQWZUI','drawQWZ','qwzBands','mMass','chernNumber']);
const x=L.x, out={ssh:[],noise:[...x.bondNoise],qwz:{}};
for(const noise of [false,true]) for(let i=10;i<=110;i++){ const w=+(i*0.02).toFixed(2); x.wHop=w; x.noiseOn=noise; x.solveSSH(); x.updateSSHUI();
  const p=x.sshEdgeProb; out.ssh.push({w,noise,E0:x.sshMinE,stat:L.get('sshStat').textContent,edge:p[0]+p[1]+p[2]+p[17]+p[18]+p[19]}); }
for(const m of [-2.6,-2.4,-2,-1,0,1,2,2.6]){ x.mMass=m; x.solveQWZ(); x.updateQWZUI(); L.log.text.length=0; x.drawQWZ();
  const b=x.qwzBands; let gap=1e9; for(const k of b) for(const q of k.pts) gap=Math.min(gap,Math.abs(q.E));
  out.qwz[m]={stat:L.get('qwzStat').textContent,caption:L.log.text.find(s=>/current|Insulating/.test(s)),minAbsE:gap,E_k0:b[19].pts.map(q=>q.E)}; }
out.bad=L.badText(); out.errors=L.log.errors; console.log(JSON.stringify(out));

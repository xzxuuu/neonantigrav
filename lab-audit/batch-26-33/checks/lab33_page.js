// Runs the page's own pendulum and ion steppers. Run from the project root: node <path>/lab33_page.js
const load=require('./load_page');
const {api,els}=load('labs/kapitza_paul_viz.html',`globalThis.__api={setW:r=>{wRatio=r;updateKapUI()},setTh:(t)=>{theta=t;omegaDot=0;kapT=0},stepK:stepKapitza,th:()=>theta,
 setQ:q=>{qParam=q;resetIon();updatePaulUI()},stepP:stepPaul,ion:()=>ion,esc:()=>escaped,ui:updatePaulUI};`,{iife:true});
console.log('Kapitza: where the pendulum is after 60 s (angle from straight up, degrees) for each start; status text');
for(const r of [0,0.5,0.95,1.0,1.05,1.1,1.2,1.45,2.1]){
  const out=[['default 16deg',0.28],['Kick 25deg',0.44],['Up button 4.6deg',0.08],['hanging',Math.PI-0.05]].map(([n,o])=>{api.setW(r);api.setTh(Math.PI+o);for(let f=0;f<3750;f++)api.stepK(0.016);return `${n}: ${(Math.abs(api.th()-Math.PI)*180/Math.PI).toFixed(0)}`});
  console.log(`  w/wc=${r.toFixed(2)} "${els.kapStat.textContent}" | ${out.join(' | ')}`)}
console.log('\nPaul: each slider q from the page\'s start state, 5 minutes of frames. Drawn electrode tips are at distance 0.975');
const rows=[];
for(let i=12;i<=106;i++){const q=i/100;api.setQ(q);let mx=0,f=0,tHit=null;for(;f<18000&&!api.esc();f++){api.stepP(0.11);const r=Math.max(Math.abs(api.ion().x),Math.abs(api.ion().y));mx=Math.max(mx,Math.hypot(api.ion().x,api.ion().y));if(tHit===null&&api.ion().x**2>0.95+api.ion().y**2||tHit===null&&api.ion().y**2>0.95+api.ion().x**2)tHit=f/60}
  api.ui();rows.push({q,esc:api.esc(),mx,t:f/60,tHit,txt:els.paulStat.textContent})}
const bad=rows.filter(r=>r.q<0.908&&(r.esc||r.tHit!==null));
console.log('  q<0.908 where the ion reaches a drawn electrode or is removed:',bad.map(r=>`${r.q.toFixed(2)}(${r.esc?'removed':'crosses electrode'}, "${r.txt}")`).join(' ')||'none');
for(const q of [0.45,0.60,0.70,0.80,0.85,0.88,0.90,0.91,0.92,0.98,1.06]){const r=rows.find(x=>Math.abs(x.q-q)<1e-9);console.log(`  q=${q.toFixed(2)}: max radius ${r.mx.toFixed(2)}${r.esc?` removed at ${r.t.toFixed(1)} s`:''}; crosses electrode ${r.tHit===null?'never':'at '+r.tHit.toFixed(1)+' s'}; status "${r.txt}"`)}

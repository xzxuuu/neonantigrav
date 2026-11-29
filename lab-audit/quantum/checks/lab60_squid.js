// Page's SQUID solver and RCSJ time-average against brute-force / long-time integration.
const s=require('fs').readFileSync('labs/josephson_squid_viz.html','utf8');
const cut=(a,b)=>s.slice(s.indexOf(a),s.indexOf(b));
const ic=new Function(cut('function squidIcMax','function rebuildSquidCurve')+';return squidIcMax')();
// brute force: for each psi, find every root d of the flux relation by sign change + bisection
function brute(pe,bL){ let best=0; for(let k=0;k<=1500;k++){ const psi=Math.PI*k/1500, a=0.5*Math.PI*bL*Math.cos(psi), g=d=>d+a*Math.sin(d)-Math.PI*pe;
    const lo=Math.PI*pe-3, step=6/600; let x=lo, gx=g(x);
    for(let j=1;j<=600;j++){ const y=lo+j*step, gy=g(y); if(gx===0||gx*gy<0){ let l=x,r=y; for(let it=0;it<40;it++){const m=(l+r)/2; if(g(l)*g(m)<=0) r=m; else l=m;}
          best=Math.max(best,Math.abs(2*Math.cos(l)*Math.sin(psi))); } x=y; gx=gy; } } return best; }
let worst={e:0};
for(const bL of [0.05,0.2,0.4,0.65,0.8,1,1.2,1.4,1.6]) for(let i=0;i<=100;i++){ const pe=i/100, e=ic(pe,bL)-brute(pe,bL); if(Math.abs(e)>Math.abs(worst.e)) worst={e,pe,bL,page:ic(pe,bL),brute:brute(pe,bL)}; }
console.log('SQUID worst page-brute difference', JSON.stringify(worst));
// RCSJ
const rc=new Function('const OMEGA_RF=0.8;'+cut('function rcsjAvgV','function rebuildIVCurve')+';return rcsjAvgV')();
function accurate(i,bc,rf){ const dt=Math.PI*2/0.8/400; let p=0,v=0,t=0,p0,t0;
  const acc=(p,v,t)=>(i+rf*Math.sin(0.8*t)-v-Math.sin(p))/bc, f=(p,t)=>i+rf*Math.sin(0.8*t)-Math.sin(p);
  for(let k=0;k<400*600;k++){ if(k===400*200){p0=p;t0=t;}
    if(bc<0.05){const a=f(p,t),b=f(p+dt/2*a,t+dt/2),c=f(p+dt/2*b,t+dt/2),d=f(p+dt*c,t+dt); p+=dt/6*(a+2*b+2*c+d);}
    else{const a1=v,b1=acc(p,v,t),a2=v+dt/2*b1,b2=acc(p+dt/2*a1,a2,t+dt/2),a3=v+dt/2*b2,b3=acc(p+dt/2*a2,a3,t+dt/2),a4=v+dt*b3,b4=acc(p+dt*a3,a4,t+dt);
      p+=dt/6*(a1+2*a2+2*a3+a4); v+=dt/6*(b1+2*b2+2*b3+b4);} t+=dt; }
  return (p-p0)/(t-t0); }
// replicate rebuildIVCurve (ramp up with carried state)
function pageIV(bc,rf){ let p=0,v=0; const up=[],down=[]; for(let k=0;k<=64;k++){const i=3*k/64,r=rc(i,bc,rf,p,v); p=r.p%(2*Math.PI); v=r.v; up.push([i,r.vAvg]);}
  if(bc>=0.5&&rf<0.05) for(let k=64;k>=0;k--){const i=3*k/64,r=rc(i,bc,rf,p,v); p=r.p%(2*Math.PI); v=r.v; down.push([i,r.vAvg]);} return {up,down}; }
for(const [name,bc,rf] of [['shapiro preset',0,1.6],['overdamped preset',0,0],['beta_c=4 driven',4,1.6]]){
  const {up}=pageIV(bc,rf); let m={e:0}; for(const [i,v] of up){const e=v-accurate(i,bc,rf); if(Math.abs(e)>Math.abs(m.e)) m={e:+e.toFixed(3),i:+i.toFixed(3),page:+v.toFixed(3),accurate:+(v-e).toFixed(3)};}
  const at=up.find(x=>x[0]>=(name.startsWith('overdamped')?1.4:1.15));
  console.log(name,'worst IV error',JSON.stringify(m),'| readout point i=',at[0].toFixed(3),'page V=',at[1].toFixed(3),'V/Omega=',(at[1]/0.8).toFixed(3)); }
{ // Shapiro plateaus: page points that should be on a step
  const {up}=pageIV(0,1.6); let rows=[]; for(const [i,v] of up){const a=accurate(i,0,1.6), n=Math.round(a/0.8); if(n>0&&Math.abs(a-n*0.8)<1e-3) rows.push([n,v/0.8]);}
  for(const n of [1,2,3]){const r=rows.filter(x=>x[0]===n).map(x=>x[1]); if(r.length) console.log('true step n='+n,': page V/Omega ranges',Math.min(...r).toFixed(3),'..',Math.max(...r).toFixed(3),'; points flagged locked',r.filter(x=>Math.abs(x-n)<0.04).length,'/',r.length);} }
{ const {up,down}=pageIV(4,0); const sw=up.find(x=>x[1]>0.2), rt=down.find(x=>x[1]<0.05); console.log('hysteresis preset: page switches at i=',sw[0].toFixed(3),'retraps at i=',rt[0].toFixed(3),'| hysteresis readout i=0.85 shows V=',up.find(x=>x[0]>=0.85)[1].toFixed(3),'| overdamped i=1.4 exact sqrt(i^2-1) at grid pt 1.40625:',Math.sqrt(1.40625**2-1).toFixed(3),'at 1.40:',Math.sqrt(0.96).toFixed(3)); }
console.log('drawn washboard slope at i_bias=3:',Math.min(1.6,3)*0.28,'(minima persist while slope<1)');

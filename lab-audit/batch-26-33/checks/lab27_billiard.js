// Runs the page's own stepRay/initRays. Run from the project root: node <path>/lab27_billiard.js
const fs=require('fs');
const src=fs.readFileSync('labs/quantum_drum_viz.html','utf8');
const code=src.slice(src.indexOf("let bilMode"), src.indexOf("const drumCanvas"));
const api=new Function(code+"; return {set:m=>{bilMode=m;initRays()}, step:()=>{stepRay(rays[0],0.016);stepRay(rays[1],0.016)}, rays:()=>rays};")();
for(const mode of ['sinai','circle']){
  api.set(mode); const out=[]; let Lmin=1e9,Lmax=-1e9;
  for(let f=1;f<=36000;f++){ for(let s=0;s<3;s++){api.step(); const r=api.rays()[0]; const L=r.x*r.vy-r.y*r.vx; Lmin=Math.min(Lmin,L);Lmax=Math.max(Lmax,L);}
    if([60,300,600,1200,1800,3600,18000,36000].includes(f)){const [a,b]=api.rays(); out.push(`t=${(f/60).toFixed(0)}s Δr=${Math.hypot(a.x-b.x,a.y-b.y).toFixed(3)}`)}}
  console.log(mode,out.join(' | '));
  console.log(mode,'angular momentum of ray 0 ranges',Lmin.toFixed(4),Lmax.toFixed(4),mode==='circle'?'(exactly conserved in a true circle billiard)':'');
}
api.set('circle'); const L0=Math.abs((()=>{const r=api.rays()[0];return r.x*r.vy-r.y*r.vx})());
for(let f=1;f<=36000;f++){for(let s=0;s<3;s++)api.step(); if([300,600,1800,3600,7200,18000,36000].includes(f)){const r=api.rays()[0];console.log(`circle t=${f/60}s: |L|=${Math.abs(r.x*r.vy-r.y*r.vx).toFixed(4)} (start ${L0.toFixed(4)})`)}}

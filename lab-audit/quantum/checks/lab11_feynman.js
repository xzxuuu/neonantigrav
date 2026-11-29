// Page's Cornu sum (same loop as drawCornu) against the exact Fresnel integral sqrt(hbar)(1+i).
const s=require('fs').readFileSync('labs/feynman_path_viz.html','utf8');
const a=s.indexOf('const L = 2.6;'), b=s.indexOf('// Recenter spiral', a);
const run=new Function('hbar', s.slice(a,b)+'; return pts;');
let worstA=0, worstP=0;
for (let i=0;i<=57;i++){
  const h=0.06+i*0.02, p=run(h), e=p[p.length-1];
  const amp=Math.hypot(e.x,e.y)/Math.sqrt(2*h)-1, ph=Math.atan2(e.y,e.x)*180/Math.PI-45;
  worstA=Math.max(worstA,Math.abs(amp)); worstP=Math.max(worstP,Math.abs(ph));
  if([0,11,27,47,57].includes(i)) console.log('hbar',h.toFixed(2),'|amp| error',(100*amp).toFixed(1)+'%','phase error',ph.toFixed(1)+' deg');
}
console.log('worst over slider: amplitude',(100*worstA).toFixed(1)+'%, phase',worstP.toFixed(1),'deg');
console.log('at 45 deg: V=',Math.cos(Math.PI/4).toFixed(3),'D=',Math.sin(Math.PI/4).toFixed(3),'(slider label says 50%)');

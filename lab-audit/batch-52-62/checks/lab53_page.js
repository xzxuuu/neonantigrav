// Lab 53: page's evaluator vs direct (unreduced) q-series. Run from the project root: node <this file>
const fs=require('fs');
const src=fs.readFileSync('labs/modular_j_satotate_viz.html','utf8');
const cut=(a,b)=>src.slice(src.indexOf(a),src.indexOf(b));
const F=new Function(cut('function cAdd','// Cayley maps')+cut('function reduceFundamentalWithOrbit','function hslToRgb')+'return {reduceFundamentalWithOrbit,evalModularInF,cMul,cDiv,cPowInt};')();
const {reduceFundamentalWithOrbit:red,evalModularInF:ev,cMul,cDiv,cPowInt}=F;
function direct(x,y,mode){const r=Math.exp(-2*Math.PI*y),q=[r*Math.cos(2*Math.PI*x),r*Math.sin(2*Math.PI*x)];
 let s=[0,0],p=[1,0],qn=q.slice();for(let n=1;n<=600;n++){const o=[1-qn[0],-qn[1]];p=cMul(p,o);const t=cDiv(qn,o);s[0]+=n**3*t[0];s[1]+=n**3*t[1];qn=cMul(qn,q);}
 const E4=[1+240*s[0],240*s[1]],D=cMul(q,cPowInt(p,24));return mode==='e4'?E4:mode==='delta'?D:cDiv(cMul(cMul(E4,E4),E4),D);}
const show=z=>`|f|=${Math.hypot(...z).toExponential(3)} arg=${(Math.atan2(z[1],z[0])*180/Math.PI).toFixed(1)}deg`;
for(const [x,y] of [[0,0.5],[0.32,0.42],[0.1,0.25]]){const o=red(x,y);
 for(const m of ['j','delta','e4']) console.log(`tau=${x}+${y}i ${m.padEnd(5)} page colours ${show(ev(o.x,o.y,m))} | true ${show(direct(x,y,m))}`);}
for(const [n,x,y] of [['d=-163',0.5,Math.sqrt(163)/2],['d=-19',0.5,Math.sqrt(19)/2],['omega',-0.5,Math.sqrt(3)/2],['i',0,1]]){const o=red(x,y),j=ev(o.x,o.y,'j');console.log(n,'readout j =',j[0],'+',j[1],'i');}

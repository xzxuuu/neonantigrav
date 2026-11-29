// Lab 56: do the particles of the page's "Penrose split" actually travel as claimed? Run from the project root: node <this file>
const fs=require('fs');const s=fs.readFileSync('labs/kerr_ergosphere_viz.html','utf8');
const {solvePenrose,photonOrbits,kerrInvEq}=new Function(s.slice(s.indexOf('function kerrInvEq'),s.indexOf('// ---------------- STATE & DOM'))+'return {solvePenrose,photonOrbits,kerrInvEq};')();
// Equatorial Kerr radial potential (M=1): R(r) = [E(r^2+a^2)-aL]^2 - Delta [mu^2 r^2 + (L-aE)^2]; motion needs R>=0.
const R=(r,a,E,L,mu)=>((E*(r*r+a*a)-a*L)**2-(r*r-2*r+a*a)*(mu*mu*r*r+(L-a*E)**2));
// follow outward from r0: returns the radius where the particle turns back, or null if it reaches infinity
function turnsBack(r0,a,E,L,mu){let r=r0+1e-6;if(R(r,a,E,L,mu)<0)return r0;for(;r<1e4;r+=Math.max(2e-5,(r-r0)*2e-3))if(R(r,a,E,L,mu)<0)return r;return null;}
function check(a,r0){const res=solvePenrose(r0,a);if(!res.valid)return null;
 // recover L0 and L_A the same way the page does
 const g=r0*r0+a*a+2*a*a/r0,om=(2*a/r0)/g,{gtt_i,gtphi_i,gpp_i}=kerrInvEq(r0,a),al=Math.sqrt(-1/gtt_i),sg=Math.sqrt(g);
 const EhA=al+om*sg,LhA=sg,EhB=al-om*sg,LhB=-sg,det=EhA*LhB-EhB*LhA;let best;
 for(const L of [1,-1].map(k=>(gtphi_i+k*Math.sqrt(gtphi_i**2-gpp_i*(gtt_i+1)))/gpp_i).filter(L=>1-om*L>0)){const eA=(LhB-EhB*L)/det,eB=(EhA*L-LhA)/det;
  if(eA>0&&eB>0&&(!best||eA*EhA>best.EA))best={L0:L,EA:eA*EhA,LA:eA*LhA,EB:eB*EhB};}
 const A=turnsBack(r0,a,best.EA,best.LA,0),P=turnsBack(r0,a,1,best.L0,1);
 return {a,r0,gain:(100*res.eff).toFixed(2)+'%',rph:photonOrbits(a).rPro.toFixed(4),rmb:(2-a+2*Math.sqrt(1-a)).toFixed(4),
  photonA_escapes:A===null,A_turns_back_at:A===null?'-':A.toFixed(4),parent_can_come_from_infinity:P===null,wald:(50*(Math.sqrt(2/r0)-1)).toFixed(2)+'%'};}
const rows=[['labs.json headline',0.998,1.07],['page default',0.990,1.18],['button a=0.80',0.8,1.68],['button a=0.998',0.998,1.14],['a=0.998, r0 slider min',0.998,1.10],['a=0.9',0.9,1.50],['a=0.5',0.5,1.94],['script row',0.998,1.12]];
console.table(Object.fromEntries(rows.map(([n,a,r])=>[n,check(a,r)])));
let tot=0,bad=0,badP=0;
for(let ai=25;ai<=499;ai++){const a=ai*0.002,rp=1+Math.sqrt(1-a*a),mn=+Math.min(1.94,Math.max(1.07,rp+0.04)).toFixed(2);
 for(let k=0;;k++){const r0=+(mn+0.01*k).toFixed(2);if(r0>1.96)break;const c=check(a,r0);if(!c)continue;tot++;if(!c.photonA_escapes)bad++;if(!c.photonA_escapes||!c.parent_can_come_from_infinity)badP++;}}
console.log(`slider grid: ${tot} settings display a gain; photon A cannot escape in ${bad} (${(100*bad/tot).toFixed(1)}%); photon A or the incoming particle impossible in ${badP} (${(100*badP/tot).toFixed(1)}%)`);

// run: node lab-audit/batch-79-87/checks/lab87_vicsek.js [path/to/project]   (flock stepper is taken from the page)
const fs=require('fs'),os=require('os');
const h=fs.readFileSync((process.argv[2]||os.homedir()+'/Desktop/neonantigrav')+'/labs/vicsek_active_matter_viz.html','utf8');
let src=h.slice(h.indexOf('const VC_N'),h.indexOf('function drawVicsek'));
let seed=7;Math.random=()=>((seed=(seed*48271)%2147483647)/2147483647);
console.log('page agent count:',src.match(/VC_N = (\d+)/)[1]);
function make(patch=s=>s){return new Function(patch(src)+`;return {set(m,e,r){vcMode=m;vcEta=e;if(r)vcR=r},scatterSwarm,stepVicsek,th:vcTh,x:vcX,y:vcY,get(){return [vcPhiNow,vcMrotNow,vcFano]}}`)();}
const avg=(s,n)=>{const a=[0,0,0];for(let k=0;k<n;k++){s.stepVicsek();s.get().forEach((v,i)=>a[i]+=v/n);}return a.map(v=>+v.toFixed(3));};
for(const eta of [0,0.35,2.2,4.8,5.4]){const s=make();s.set('torus',eta);s.scatterSwarm();for(let k=0;k<1500;k++)s.stepVicsek();console.log('page flock eta',eta,'[Phi, Mrot, Fano]',avg(s,500));}
// control: same page code with the birds not moving
for(const eta of [0.35]){const s=make(t=>t.replace("0.14 : 0.18","0 : 0"));s.set('torus',eta);s.scatterSwarm();for(let k=0;k<1500;k++)s.stepVicsek();console.log('control v0=0 eta',eta,avg(s,500));}
// vortex mill: as shipped, with random initial headings, and without the added ring force
for(const [name,patch,rand] of [['as shipped',s=>s,false],['random initial headings',s=>s,true],['ring force removed',s=>s.replace('-0.55 * (r - 2.8)','0'),false]]){
 let res=[],sense=[];for(let t=0;t<12;t++){const s=make(patch);s.set('mill',0.25);s.scatterSwarm();if(rand)for(let i=0;i<180;i++)s.th[i]=Math.random()*2*Math.PI;for(let k=0;k<800;k++)s.stepVicsek();res.push(avg(s,200)[1]);
  let c=0;for(let i=0;i<180;i++){const rx=s.x[i]-5,ry=s.y[i]-5;c+=(rx*Math.sin(s.th[i])-ry*Math.cos(s.th[i]))/Math.hypot(rx,ry);}sense.push(Math.sign(c));}
 console.log('mill',name,'M_rot per run',res.map(v=>v.toFixed(2)).join(' '),'| rotation sense',sense.join(','));}
// nematic isolated force: contour integral
for(const q of [.5,-.5]){let fx=0,fy=0,M=512;for(let k=0;k<M;k++){const p=2*Math.PI*k/M,nx=Math.cos(q*p),ny=Math.sin(q*p),ds=2*Math.PI/M;fx-=((nx*nx-.5)*Math.cos(p)+nx*ny*Math.sin(p))*ds;fy-=(nx*ny*Math.cos(p)+(ny*ny-.5)*Math.sin(p))*ds;}console.log('q',q,'force',fx.toFixed(6),fy.toFixed(6));}

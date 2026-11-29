// Serve a scratch copy of labs/ shared/ on 127.0.0.1:8873, open any page from it, evaluate this file in the console.
(async()=>{const out={};
for(const f of ['knot_bz','topo_insulator','foucault_geodesic','black_hole_optics','maxwell_vortex','hydrogen_lrl','caustic_arago']){
 const fr=document.createElement('iframe');fr.style.cssText='position:fixed;left:0;top:0;width:1200px;height:760px';document.body.appendChild(fr);
 await new Promise(r=>{fr.onload=r;fr.src='/labs/'+f+'_viz.html'});const w=fr.contentWindow,d=w.document,err=[];
 w.addEventListener('error',e=>err.push(e.message));const ce=w.console.error;w.console.error=(...a)=>{err.push(a.join(' '));ce(...a)};
 const wait=()=>new Promise(r=>setTimeout(r,120));await wait();const bad=new Set();const scan=()=>{const m=d.body.innerText.match(/.{0,30}(NaN|undefined|Infinity).{0,10}/);if(m)bad.add(m[0])};
 for(const b of d.querySelectorAll('button')){b.click();await wait();scan()}
 for(const s of d.querySelectorAll('input[type=range]'))for(const v of [s.min,s.max]){s.value=v;s.dispatchEvent(new w.Event('input',{bubbles:true}));await wait();scan()}
 out[f]={buttons:d.querySelectorAll('button').length,sliders:d.querySelectorAll('input[type=range]').length,errors:err,bad:[...bad],
  canvas:[...d.querySelectorAll('canvas')].map(c=>{const r=c.getBoundingClientRect();return c.id+' '+Math.round(r.width)+'x'+Math.round(r.height)})};
 if(f==='black_hole_optics'){const sizes=[];for(const[W,H]of[[1200,760],[900,700],[420,800]]){fr.style.width=W+'px';fr.style.height=H+'px';await wait();const r=d.getElementById('bhCanvas').getBoundingClientRect();const a=Math.floor(r.width)/Math.floor(r.height);sizes.push({view:W+'x'+H,canvas:Math.round(r.width)+'x'+Math.round(r.height),circleStretch:+(a/Math.max(1,.88*a)).toFixed(3)})}out[f].shadow=sizes}
 fr.remove();}
return out})()

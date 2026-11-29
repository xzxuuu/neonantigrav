// Serve a scratch copy of the project on 127.0.0.1:8879, open any lab page from it, evaluate this file in the console.
// Audio is removed from each frame before anything is clicked.
(async()=>{const out={};
for(const f of ['retrocity_palindrome','adscft_holography','chladni_cymatics','musical_tuning_tonnetz','wavelet_gabor_scattering','replicator_ess_dynamics','may_ecosystem_rmt','vicsek_active_matter']){
 const fr=document.createElement('iframe');fr.style.cssText='position:fixed;left:0;top:0;width:1200px;height:900px';document.body.appendChild(fr);
 await new Promise(r=>{fr.onload=r;fr.src='/labs/'+f+'_viz.html'});const w=fr.contentWindow,d=w.document,err=[],nonfin={},bad=new Set();
 w.AudioContext=undefined;w.webkitAudioContext=undefined;
 w.addEventListener('error',e=>err.push(e.message));const ce=w.console.error;w.console.error=(...a)=>{err.push(a.join(' '));ce(...a)};
 const P=w.CanvasRenderingContext2D.prototype;
 for(const m of ['moveTo','lineTo','arc','ellipse','fillRect','strokeRect','fillText','quadraticCurveTo','drawImage','rect']){const o=P[m];P[m]=function(...a){if(a.some(v=>typeof v==='number'&&!Number.isFinite(v)))nonfin[this.canvas.id+'.'+m]=(nonfin[this.canvas.id+'.'+m]||0)+1;return o.apply(this,a)}}
 const wait=(t=90)=>new Promise(r=>setTimeout(r,t));await wait(300);
 const scan=()=>{const m=d.body.innerText.match(/.{0,30}(NaN|undefined|Infinity).{0,10}/);if(m)bad.add(m[0])};
 let nb=0,ns=0;const tabs=[...d.querySelectorAll('.tab-btn')];
 for(const t of tabs){t.click();await wait(200);scan();
  const vis=e=>e.getClientRects().length>0;
  for(const b of [...d.querySelectorAll('button:not(.tab-btn)')].filter(vis)){b.click();nb++;await wait();scan()}
  for(const s of [...d.querySelectorAll('input[type=range]')].filter(vis))for(const v of [s.min,s.max]){s.value=v;s.dispatchEvent(new w.Event('input',{bubbles:true}));ns++;await wait();scan()}
  for(const c of [...d.querySelectorAll('canvas')].filter(vis)){const r=c.getBoundingClientRect();for(const [fx,fy] of [[.3,.5],[.75,.6],[.02,.02]]){c.dispatchEvent(new w.MouseEvent('click',{bubbles:true,clientX:r.left+r.width*fx,clientY:r.top+r.height*fy}));await wait();scan()}}
 }
 out[f]={tabs:tabs.length,buttonClicks:nb,sliderEnds:ns/1,errors:[...new Set(err)],nonFinite:nonfin,badText:[...bad]};
 fr.remove();}
return out})()

// Browser pass: serve the project root, open a lab, then run in its console:  await fetch('/_sweep.js').then(r=>r.text()).then(eval)
// (copy this file to <served root>/_sweep.js). Presses every button, sets every slider to both ends, clicks canvases,
// and records script errors, NaN/undefined/Infinity text and non-finite canvas coordinates.
(async()=>{
const errs=[],bad={},txt=new Set();
addEventListener('error',e=>errs.push(e.message));addEventListener('unhandledrejection',e=>errs.push(String(e.reason)));
const ce=console.error;console.error=(...a)=>{errs.push(a.join(' '));ce(...a);};
const P=CanvasRenderingContext2D.prototype;
for(const m of ['moveTo','lineTo','arc','fillRect','strokeRect','quadraticCurveTo','bezierCurveTo','fillText','rect','drawImage','createLinearGradient','createRadialGradient']){
 const f=P[m];P[m]=function(...a){if(a.some(v=>typeof v==='number'&&!Number.isFinite(v))){const k=m+'@'+(this.canvas.id||'offscreen');bad[k]=(bad[k]||0)+1;}return f.apply(this,a);};}
const wait=ms=>new Promise(r=>setTimeout(r,ms));
const scan=tag=>{const m=document.body.innerText.match(/.{0,40}(NaN|undefined|Infinity).{0,20}/g);if(m)m.forEach(s=>txt.add(tag+': '+s));};
const vis=e=>e.offsetParent!==null;
let nb=0,ns=0;scan('load');
const tabs=[...document.querySelectorAll('[data-tab]')];
for(const t of (tabs.length?tabs:[null])){
 if(t){t.click();await wait(250);scan('tab '+t.dataset.tab);}
 for(const b of [...document.querySelectorAll('button')].filter(b=>vis(b)&&!b.dataset.tab)){b.click();nb++;await wait(120);scan('button '+b.textContent.trim().slice(0,30));}
 for(const s of [...document.querySelectorAll('input[type=range]')].filter(vis)){const v0=s.value;
  for(const v of [s.min,s.max,v0]){s.value=v;s.dispatchEvent(new Event('input',{bubbles:true}));s.dispatchEvent(new Event('change',{bubbles:true}));await wait(150);scan('slider '+s.id+'='+v);}ns++;}
 for(const c of [...document.querySelectorAll('canvas')].filter(vis)){const r=c.getBoundingClientRect();
  for(const [fx,fy] of [[.5,.5],[.3,.4],[.7,.6]])c.dispatchEvent(new PointerEvent('pointerdown',{clientX:r.left+fx*r.width,clientY:r.top+fy*r.height,bubbles:true}));await wait(80);}
}
const canv=[...document.querySelectorAll('canvas')].map(c=>c.id+':'+c.width+'x'+c.height);
return JSON.stringify({page:location.pathname,buttons:nb,sliders:ns,errors:[...new Set(errs)].slice(0,8),nonFiniteDraws:bad,badText:[...txt].slice(0,8),canvases:canv.length});
})()

// Browser pass. Serve a COPY of the repo and run:  node lab-audit/quantum/checks/browser_exercise.js <copyDir>
// then  python3 -m http.server 8871 --bind 127.0.0.1 --directory <copyDir>  and open /harness.html;
// results appear in window.RESULTS after the page title changes to "done".
const fs = require('fs'), path = require('path'), dir = process.argv[2];
const d = JSON.parse(fs.readFileSync('data/labs.json', 'utf8'));
const files = [7,8,9,10,11,12,54,60,84,91,96].map(n => [n, d.labs.find(l => l.num === n).file]);
const hook = `<script>window.__errs=[];window.__bad=new Set();
addEventListener('error',e=>__errs.push(String(e.message)));addEventListener('unhandledrejection',e=>__errs.push(String(e.reason)));
const ce=console.error;console.error=(...a)=>{__errs.push(a.join(' '));ce(...a)};
const ft=CanvasRenderingContext2D.prototype.fillText;CanvasRenderingContext2D.prototype.fillText=function(t,...r){if(/NaN|undefined|Infinity/.test(String(t))||r.slice(0,2).some(v=>!Number.isFinite(v)))__bad.add('canvas:'+t);return ft.call(this,t,...r)};</script>`;
fs.mkdirSync(path.join(dir, 'labs_h'), { recursive: true });
for (const [, f] of files) {
  const s = fs.readFileSync(path.join(dir, 'labs', f), 'utf8');
  fs.writeFileSync(path.join(dir, 'labs_h', f), /<head[^>]*>/.test(s) ? s.replace(/<head[^>]*>/, m => m + hook) : hook + s);
}
fs.writeFileSync(path.join(dir, 'harness.html'), `<!doctype html><title>running</title><body><script>
const files=${JSON.stringify(files)}, sleep=ms=>new Promise(r=>setTimeout(r,ms)); window.RESULTS=[];
(async()=>{ for(const [num,f] of files){
  const fr=document.createElement('iframe'); fr.style.cssText='width:1100px;height:800px'; document.body.appendChild(fr);
  await new Promise(r=>{fr.onload=r; fr.src='labs_h/'+f}); await sleep(500);
  const w=fr.contentWindow, doc=fr.contentDocument; let actions=0;
  const scan=ctx=>{const t=doc.body.innerText; const m=t.match(/.{0,30}(NaN|undefined|Infinity).{0,30}/); if(m) w.__bad.add(ctx+': '+m[0]);};
  const act=async(label,fn)=>{ actions++; try{fn()}catch(e){w.__errs.push(label+': '+e.message)} await sleep(40); scan(label); };
  const visible=el=>el.getClientRects().length>0;
  const ev=(el,type,o={})=>el.dispatchEvent(new w[type.startsWith('pointer')?'PointerEvent':'MouseEvent'](type,{bubbles:true,...o}));
  const sliders=async tag=>{ for(const s of doc.querySelectorAll('input[type=range]')) if(visible(s)) for(const v of [s.min,s.max,(+s.min+ +s.max)/2]) await act(tag+' '+s.id+'='+v,()=>{s.value=v;s.dispatchEvent(new w.Event('input',{bubbles:true}));s.dispatchEvent(new w.Event('change',{bubbles:true}));}); };
  const buttons=[...doc.querySelectorAll('button')]; const tabs=buttons.filter(b=>/tab/i.test((b.className||'')+b.id+(b.dataset.tab||'')));
  const clicked=new Set();
  for(const tab of (tabs.length?tabs:[null])){
    if(tab){ await act('tab '+tab.textContent.trim(),()=>tab.click()); clicked.add(tab); }
    await sliders('before');
    for(const b of [...doc.querySelectorAll('button')]) if(visible(b)&&!tabs.includes(b)){ clicked.add(b); await act('btn '+b.textContent.trim().slice(0,30),()=>b.click()); }
    await sliders('after');
    for(const c of doc.querySelectorAll('canvas')) if(visible(c)){ const r=c.getBoundingClientRect(); for(const [fx,fy] of [[0.5,0.5],[0.02,0.02],[0.98,0.98],[0.25,0.5]]) await act('canvas '+c.id,()=>{const o={clientX:r.left+fx*r.width,clientY:r.top+fy*r.height,pointerId:1}; for(const t of ['pointerdown','mousedown','pointermove','pointerup','mouseup','click']){try{ev(c,t,o)}catch(e){w.__errs.push(e.message)}}}); }
    await sleep(300); scan('end');
  }
  RESULTS.push({num,buttons:buttons.length,clicked:clicked.size,actions,errors:[...new Set(w.__errs)].slice(0,6),bad:[...w.__bad].slice(0,6)});
  fr.remove();
} document.title='done'; })();
</script>`);

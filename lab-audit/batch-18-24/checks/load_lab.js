// Run a lab page's inline script in node with a stub DOM. Run from repo root.
// const L = require('./load_lab')('labs/x.html', ['fnName','varName'], {sliderId: value});
const fs=require('fs'), vm=require('vm');
module.exports=function(file, expose=[], values={}){
  const html=fs.readFileSync(file,'utf8');
  const scripts=[...html.matchAll(/<script(?![^>]*src=)[^>]*>([\s\S]*?)<\/script>/g)].map(m=>m[1]);
  const log={text:[], errors:[]};
  const els={}, raf=[], timers=[];
  const ctx2d=()=>new Proxy({},{get(t,p){ if(p in t) return t[p];
    if(p==='createImageData'||p==='getImageData') return (a,b,c,d)=>{const w=c??a,h=d??b;return {width:w,height:h,data:new Uint8ClampedArray(w*h*4)}};
    if(p==='measureText') return s=>({width:6*String(s).length});
    if(p==='createLinearGradient'||p==='createRadialGradient') return ()=>({addColorStop(){}});
    if(p==='fillText'||p==='strokeText') return s=>log.text.push(String(s));
    return ()=>{};}, set(t,p,v){t[p]=v;return true}});
  function el(id){
    const h={};
    const attrs={};
    const m=/^[\w-]+$/.test(id)&&html.match(new RegExp('<[^>]*\\bid="'+id+'"[^>]*>'));
    if(m) for(const a of m[0].matchAll(/([\w-]+)="([^"]*)"/g)) attrs[a[1]]=a[2];
    const c=ctx2d();
    return {id, attrs, handlers:h, value:values[id]??attrs.value??'', min:attrs.min, max:attrs.max,
      textContent:'', innerHTML:'', innerText:'', checked:false, style:{}, dataset:{}, width:600, height:400, clientWidth:600, clientHeight:400,
      classList:{add(){},remove(){},toggle(){},contains(){return false}},
      getContext:()=>c, getBoundingClientRect:()=>({left:0,top:0,width:600,height:400}),
      addEventListener(t,f){(h[t]=h[t]||[]).push(f)}, setPointerCapture(){}, releasePointerCapture(){},
      setAttribute(k,v){attrs[k]=v}, getAttribute(k){return attrs[k]}, appendChild(){}, querySelectorAll:()=>[], querySelector:()=>null,
      dispatchEvent(){}, fire(t,ev={}){ev.target=this;ev.preventDefault=()=>{};(h[t]||[]).forEach(f=>f(ev)); if(this['on'+t]) this['on'+t](ev)}};
  }
  const get=id=>els[id]||(els[id]=el(id));
  // pseudo-lists for class / data-attribute selectors
  const qsa=sel=>{ const out=[];
    for(const m of html.matchAll(/<button[^>]*>/g)){ const a={}; for(const k of m[0].matchAll(/([\w-]+)="([^"]*)"/g)) a[k[1]]=k[2];
      const cls=(a.class||'').split(/\s+/); const s=sel.replace(/^button/,'');
      if((s.startsWith('.')&&cls.includes(s.slice(1)))||(s.startsWith('[data-')&&a[s.slice(1,-1)]!==undefined)){
        const e=get(a.id||('btn:'+m[0])); for(const k in a) if(k.startsWith('data-')) e.dataset[k.slice(5)]=a[k]; out.push(e);} }
    return out; };
  const win={devicePixelRatio:1, addEventListener(){}, innerWidth:1200, innerHeight:800, matchMedia:()=>({matches:false,addEventListener(){}})};
  const sandbox={window:win, console:{log(){},warn(){},error:(...a)=>log.errors.push(a.join(' '))}, Math, Date, Float32Array, Float64Array, Uint8Array, Uint8ClampedArray, Int8Array, Int32Array, Array, Object, JSON, Number, String, Set, Map, Infinity, NaN, parseInt, parseFloat, isFinite, isNaN,
    document:{getElementById:get, querySelectorAll:qsa, querySelector:s=>qsa(s)[0]||null, createElement:()=>el('_off'), documentElement:el('_root'), addEventListener(){}, body:el('_body')},
    getComputedStyle:()=>({getPropertyValue:()=>''}), requestAnimationFrame:f=>{raf.push(f);return raf.length}, cancelAnimationFrame(){},
    setTimeout:f=>{timers.push(f);return 1}, setInterval:f=>{timers.push(f);return 1}, clearTimeout(){}, clearInterval(){}, performance:{now:()=>Date.now()},
    ResizeObserver:class{observe(){}}, MutationObserver:class{observe(){}}};
  sandbox.globalThis=sandbox; win.document=sandbox.document;
  vm.createContext(sandbox);
  let src=scripts.join('\n;\n');
  const exp=`\n;globalThis.__x={${expose.map(n=>`get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',')}};\n`;
  // inject before the closing of the outer IIFE if present
  const i=Math.max(src.lastIndexOf('})();'), src.lastIndexOf('}());'));
  if(i>=0 && /^\s*\(\s*(\(\)\s*=>|function)/.test(src.replace(/^(\s|\/\/.*\n|\/\*[\s\S]*?\*\/|['"]use strict['"];)*/,''))) src=src.slice(0,i)+exp+src.slice(i); else src=src+exp.replace(/^/,'');
  vm.runInContext(src, sandbox, {filename:file});
  return {x:sandbox.__x, els, get, log, raf, timers, sandbox,
    frame(n=1){ for(let k=0;k<n;k++){ const q=raf.splice(0); q.forEach(f=>f(16*k)); timers.forEach(f=>{}); } },
    badText(){ const all=[...log.text, ...Object.values(els).flatMap(e=>[e.textContent,e.innerHTML,e.innerText])]; return [...new Set(all.filter(s=>/NaN|undefined|Infinity/.test(String(s))))]; } };
};

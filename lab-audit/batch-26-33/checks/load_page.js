// Run a lab page's inline script in node with a stub DOM; `expose` is code appended inside the script scope.
const fs=require('fs'),vm=require('vm');
module.exports=function(file,expose,{iife=false}={}){
  const html=fs.readFileSync(file,'utf8'); let js=[...html.matchAll(/<script(?![^>]*src)[^>]*>([\s\S]*?)<\/script>/g)].map(m=>m[1]).pop();
  const inputs={}; for(const m of html.matchAll(/<input[^>]*id="([^"]+)"[^>]*>/g)){const v=m[0].match(/value="([^"]*)"/); inputs[m[1]]=v?v[1]:''}
  const ctx2d=new Proxy({},{get:(t,k)=>k in t?t[k]:(k==='createLinearGradient'?()=>({addColorStop(){}}):k==='measureText'?()=>({width:0}):k==='createImageData'?((w,h)=>({data:new Uint8ClampedArray(w*h*4)})):()=>{}),set:(t,k,v)=>(t[k]=v,true)});
  const els={}; const el=id=>els[id]||(els[id]={id,value:inputs[id]??'',textContent:'',innerHTML:'',style:{},className:'',width:0,height:0,listeners:{},
    classList:{add(){},remove(){},toggle(){},contains:()=>false},addEventListener(t,f){this.listeners[t]=f},getContext:()=>ctx2d,setPointerCapture(){},
    getBoundingClientRect:()=>({left:0,top:0,width:480,height:270}),querySelectorAll:()=>[],appendChild(){}});
  const win={devicePixelRatio:1,addEventListener(){},matchMedia:()=>({matches:false,addEventListener(){}})};
  const sandbox={console,Math,Float32Array,Float64Array,Int8Array,Int32Array,Uint8Array,Uint8ClampedArray,window:win,
    document:{getElementById:el,querySelectorAll:()=>[],documentElement:el('html'),createElement:()=>el('tmp'+Math.random())},
    getComputedStyle:()=>({getPropertyValue:()=>''}),requestAnimationFrame:()=>0,cancelAnimationFrame(){},setTimeout:()=>0,setInterval:()=>0,performance:{now:()=>0}};
  sandbox.globalThis=sandbox; vm.createContext(sandbox);
  if(iife){const i=js.lastIndexOf('})();'); js=js.slice(0,i)+expose+'\n'+js.slice(i);} else js=js+'\n'+expose;
  vm.runInContext(js,sandbox); return {api:sandbox.__api,els};
};

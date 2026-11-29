// Paste into the console on labs/ot_voronoi_viz.html (served over http). Counts bright pixels and NaN draw calls.
const $=id=>document.getElementById(id),c=$('otCanvas'),s=$('tSlider');let nan=0,calls=0;
const a=CanvasRenderingContext2D.prototype.arc;CanvasRenderingContext2D.prototype.arc=function(...p){if(this.canvas===c){calls++;if(Number.isNaN(p[0]))nan++}return a.apply(this,p)};
const lit=()=>{const d=c.getContext('2d').getImageData(0,Math.round(c.height*.12),c.width,Math.round(c.height*.88)).data;let n=0;for(let i=0;i<d.length;i+=4){const x=Math.max(d[i],d[i+1],d[i+2]),y=Math.min(d[i],d[i+1],d[i+2]);if(x>170&&x-y>90)n++}return n};
if($('btnPlayOT').textContent==='❚❚')$('btnPlayOT').click();
for(const rand of [false,true]){if(rand)$('btnRandOT').click();nan=calls=0;s.value='0.5';s.dispatchEvent(new Event('input'));console.log(rand?'Rand':'optimal',{brightPixels:lit(),arcCalls:calls,nanCalls:nan});}

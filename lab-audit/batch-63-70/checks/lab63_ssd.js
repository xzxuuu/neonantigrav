// Lab 63 page SSD tab: selective-copy numbers over resample seeds. Slider value 0.002 snaps to 0.003 (min .001, step .002), so .003 is used. run: node lab63_ssd.js
function mb(s){let a=s>>>0;return()=>{a|=0;a=(a+0x6D2B79F5)|0;let t=Math.imul(a^(a>>>15),1|a);t=(t+Math.imul(t^(t>>>7),61|t))^t;return((t^(t>>>14))>>>0)/4294967296}}
function stream(seed){const r=mb(seed),g=()=>Math.sqrt(-2*Math.log(Math.max(1e-9,r())))*Math.cos(2*Math.PI*r());
 for(let t=0;t<28;t++)g(); for(let i=0;i<28*8*2;i++)g(); const s=[];for(let t=0;t<90;t++)s[t]=.85*g();s[12]=2.75;return s}
// page draws B, C before x: order is B(224), C(224), x(28), stream(90) - same count of draws either way
function run(s,dn){let hs=0,hl=0;const al=Math.exp(-.08);for(let t=0;t<90;t++){const a=Math.exp(-(t===12?3.2:dn));hs=a*hs+(1-a)*s[t];hl=al*hl+(1-al)*s[t]}return[hs,hl]}
const g=[];for(let k=0;k<20;k++){const[a,b]=run(stream(6301+137*k),.003);g.push([a,Math.abs(b-2.75)/Math.max(.01,Math.abs(a-2.75))])}
console.log('default seed: recall',g[0][0].toFixed(2),'gain',g[0][1].toFixed(1));
console.log('20 resamples recall range',Math.min(...g.map(x=>x[0])).toFixed(2),Math.max(...g.map(x=>x[0])).toFixed(2),'gain range',Math.min(...g.map(x=>x[1])).toFixed(1),Math.max(...g.map(x=>x[1])).toFixed(1));

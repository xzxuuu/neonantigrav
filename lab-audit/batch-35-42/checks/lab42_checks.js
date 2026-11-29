// Lab 42: page's encoder/syndrome/Venn geometry, plus the numbers. Run: node lab42_checks.js <path/to/shannon_hamming_viz.html>
const src=require('fs').readFileSync(process.argv[2],'utf8');const cut=(a,b)=>src.slice(src.indexOf(a),src.indexOf(b));
const api=new Function(`${cut('const C_CENTERS','let bits')}${cut('function encode4','function newRandomMessage')}return{encode4,computeSyndrome,C_CENTERS,NODE_POS,C_RAD};`)();
const words=[];for(let m=0;m<16;m++)words.push(api.encode4(m&1,m>>1&1,m>>2&1,m>>3&1));
let ok=0,two=0,cover=new Set();for(const w of words){for(let f=-1;f<7;f++){const r=w.slice();if(f>=0)r[f]^=1;cover.add(r.join(''));const p=api.computeSyndrome(r).pos;if(p)r[p-1]^=1;ok+=r.join()===w.join();}
 for(let i=0;i<7;i++)for(let j=i+1;j<7;j++){const r=w.slice();r[i]^=1;r[j]^=1;const p=api.computeSyndrome(r).pos;if(p)r[p-1]^=1;two+=[2,4,5,6].every(k=>r[k]===w[k]);}}
let dm=9;for(let i=0;i<16;i++)for(let j=0;j<i;j++)dm=Math.min(dm,words[i].filter((b,k)=>b!==words[j][k]).length);
console.log('single-error recovery',ok,'/128; ball cover',cover.size,'; d_min',dm,'; double errors with data still right',two,'/336');
const mem=api.NODE_POS.map(([x,y])=>api.C_CENTERS.filter(c=>Math.hypot(x-c.x,y-c.y)<api.C_RAD).map(c=>c.name).join(''));console.log('node circle membership (pos 1..7):',mem.join(' '));
const H=p=>-p*Math.log2(p)-(1-p)*Math.log2(1-p);let a=.001,b=.49;for(let i=0;i<80;i++){const m=(a+b)/2;1-H(m)>4/7?a=m:b=m;}console.log('wall p',a.toFixed(6));
for(const p of [.01,.05,.1,.2,.4]){const u=1-(1-p)**4,h=1-(1-p)**7-7*p*(1-p)**6;console.log(`p=${p}: uncoded block err ${u.toFixed(5)} Hamming ${h.toFixed(5)} ratio ${(u/h).toFixed(2)}`);}

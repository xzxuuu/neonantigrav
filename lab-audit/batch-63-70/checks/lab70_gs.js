// Lab 70: page Gray-Scott presets run with the page's own stepper; reports activity and whether the field still changes. run from project root: node lab70_gs.js
const h=require('fs').readFileSync('labs/turing_morpho_viz.html','utf8');
const a=h.indexOf('const GS_N = 96'),b=h.indexOf('const gsCanvas = document');
const src=h.slice(a,b).replace(/const gsOff[\s\S]*?(?=function seedGS)/,'');
const f=new Function(src+`return function(p){gsF=GS_PRESETS[p].F;gsK=GS_PRESETS[p].k;seedGS(true);const out=[];let prev;for(const n of[780,2000,3000,6000]){stepGS(n);let act=0,m=0;for(const v of gsV){if(v>.16)act++;m+=v}m/=gsV.length;let s=0;for(const v of gsV)s+=(v-m)**2;const snap=Float32Array.from(gsV);stepGS(100);let d=0;for(let i=0;i<snap.length;i++)d+=Math.abs(gsV[i]-snap[i]);out.push('step '+(gsStep-100)+': active '+(100*act/9216).toFixed(1)+'% std '+Math.sqrt(s/9216).toFixed(3)+' meanchange/100 '+(d/9216).toFixed(4))}return p+'\\n  '+out.join('\\n  ')}`)();
for(const p of['spots','stripes','mitosis','coral','waves'])console.log(f(p));
// linear stability of the uniform (1,0) state the patterns grow from: Jacobian diag(-F, -(F+k))
console.log('uniform state U=1,V=0 eigenvalues: -F, -(F+k) < 0 for every preset and every k: no diffusion-driven instability from it');

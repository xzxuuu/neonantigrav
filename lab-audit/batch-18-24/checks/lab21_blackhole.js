// node lab-audit/batch-18-24/checks/lab21_blackhole.js
const load=require('./load_lab');
const L=load('labs/black_hole_optics_viz.html',['traceRay','renderBlackHole','drawGeodesics','imgData','tiltDeg','userB','B_CRIT']);
const x=L.x, bc=3*Math.sqrt(3);
// own asymptotic deflection: alpha = 2*int_0^u0 du/sqrt(1/b^2-u^2+2u^3) - pi, substitution u=u0(1-t^2)
function alpha(b){let lo=0,hi=1/3;for(let i=0;i<80;i++){const m=(lo+hi)/2;(m*m-2*m*m*m<1/b/b)?lo=m:hi=m}const u0=lo,N=200000;let s=0;
 for(let i=0;i<N;i++){const t=(i+.5)/N,u=u0*(1-t*t),f=(u0*u0-2*u0**3)-(u*u-2*u**3);s+=2*u0*t/Math.sqrt(f)/N}return 2*s-Math.PI}
console.log('own integrator sanity: alpha(1000)=',alpha(1000).toFixed(6),'4/b+15pi/4b^2=',(4e-3+15*Math.PI/4e6).toFixed(6));
for(const b of [5.20,5.22,5.5,6,7,8.5]){x.userB=b;x.drawGeodesics();console.log('b',b,'page:',L.get('rayReadout').textContent,'| true asymptotic deflection',(alpha(b)*180/Math.PI).toFixed(1),'deg');}
const wrong=[];for(let i=220;i<=850;i++){const b=i/100;if(x.traceRay(b,1).captured!==(b<bc))wrong.push(b)}console.log('slider values mis-classified captured/escaped:',wrong);
// right panel: brightness left/right of the disk, shadow extent, painted contributions
function render(t){x.tiltDeg=t;x.renderBlackHole();return x.imgData.data}
for(const t of [8,72,82]){const d=render(t);let Lf=0,Rt=0;for(let py=0;py<112;py++)for(let px=0;px<112;px++){const k=(py*112+px)*4,v=d[k]+d[k+1]+d[k+2];px<56?Lf+=v:Rt+=v}
 console.log('tilt',t,'summed brightness left/right =',(Lf/Rt).toFixed(2),'(screen right = side whose gas moves TOWARD camera)');}
const d=render(8);const dark=(px,py)=>{const k=(py*112+px)*4;return d[k]===4&&d[k+1]===5};
let w=0,h=0;for(let i=0;i<112;i++){if(dark(i,56))w++;if(dark(56,i))h++}
console.log('tilt 8 shadow-dark pixels across row',w,'column',h,'(buffer px)');
const a=600/400;console.log('stub canvas 600x400: M per screen px horiz',(28.4/600).toFixed(4),'vert',(28.4/Math.max(1,a*.88)/400).toFixed(4));
console.log('errors',L.log.errors,'bad',L.badText());
// variants of the page renderer: what do the painted ring term and the 1.45 boost / 2nd crossings contribute?
const fs=require('fs'),vm=require('vm');const src=fs.readFileSync('labs/black_hole_optics_viz.html','utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
let body=src.slice(src.indexOf('const BH_RES'),src.indexOf('bSlider.addEventListener'));
function variant(edit,t){const code=edit(body)+';renderBlackHole();OUT.push(Array.from(imgData.data));';const OUT=[];
 vm.runInNewContext(code,{OUT,Math,B_CRIT:bc,tiltDeg:t,bhCanvas:{},prep:()=>({ctx:{clearRect(){},drawImage(){}},w:400,h:400}),document:{createElement:()=>({getContext:()=>({createImageData:(a,b)=>({data:new Uint8ClampedArray(a*b*4)}),putImageData(){}})})}});return OUT[0];}
const base=variant(s=>s,72), diff=v=>base.reduce((n,q,i)=>n+(i%4===0&&Math.abs(q-v[i])>8),0);
console.log('tilt 72 pixels changed by removing painted rim glow:',diff(variant(s=>s.replace('const g = Math.exp','const g = 0*Math.exp'),72)));
let n2=0;vm.runInNewContext(body.replace('crosses++;','crosses++; if(crosses===2) C.n++;')+';renderBlackHole()',{C:(n2={n:0}),Math,B_CRIT:bc,tiltDeg:72,bhCanvas:{},prep:()=>({ctx:{clearRect(){},drawImage(){}},w:400,h:400}),document:{createElement:()=>({getContext:()=>({createImageData:(a,b)=>({data:new Uint8ClampedArray(a*b*4)}),putImageData(){}})})}});
console.log('pixels with a 2nd disk crossing at tilt 72:',n2.n,'of',112*112);
const flip=variant(s=>s.replace('1.0 + 0.72 * vDotK','1.0 - 0.72 * vDotK'),72);let L1=0,R1=0;for(let i=0;i<flip.length;i+=4){const v=flip[i]+flip[i+1]+flip[i+2];((i/4)%112<56)?L1+=v:R1+=v}
console.log('same render with Doppler sign corrected: left/right =',(L1/R1).toFixed(2));

// run: node lab-audit/batch-79-87/checks/lab86_may.js [path/to/project]   (eigensolver and gLV code are taken from the page)
const fs=require('fs'),os=require('os');
const root=process.argv[2]||os.homedir()+'/Desktop/neonantigrav';
const h=fs.readFileSync(root+'/labs/may_ecosystem_rmt_viz.html','utf8');
const cut=(a,b)=>h.slice(h.indexOf(a),h.indexOf(b));
let seed=1;const rnd=()=>((seed=(seed*48271)%2147483647)/2147483647);Math.random=rnd;
eval(cut('function randn()','// Exact real asymmetric')+cut('function realMatrixEigvals','let activeTab'));
function M(S,G,rho){const C=.5,sig=G/Math.sqrt(S*C),c1=Math.sqrt(.5*(1+rho)),c2=Math.sqrt(.5*(1-rho));
 const A=Array.from({length:S},()=>new Float64Array(S));for(let i=0;i<S;i++){A[i][i]=-1;for(let j=i+1;j<S;j++)if(Math.random()<C){const a=randn(),b=randn();A[i][j]=sig*(c1*a+c2*b);A[j][i]=sig*(c1*a-c2*b);}}return A;}
// solver sanity: trace, and sum of squares of eigenvalues against tr(A^2)
let worst=0,nbad=0;for(let t=0;t<300;t++){const S=18+2*(t%22),A=M(S,.4+1.35*rnd(),-.85+1.7*rnd()),e=realMatrixEigvals(A);
 let tr=0,tr2=0;for(let i=0;i<S;i++){tr+=A[i][i];for(let j=0;j<S;j++)tr2+=A[i][j]*A[j][i];}
 const s=e.reduce((a,v)=>a+v.re,0),s2=e.reduce((a,v)=>a+v.re*v.re-v.im*v.im,0);const d=Math.max(Math.abs(s-tr),Math.abs(s2-tr2));worst=Math.max(worst,d);if(e.length!==S||d>1e-6)nbad++;}
console.log('eigensolver: worst trace/tr(A^2) error',worst.toExponential(2),'bad',nbad,'of 300');
console.log('P(stable), 200 draws, S=44:  Gamma | rho=+.65 / 0 / -.65   vs page curve');
const page=(g,r)=>{const gc=1/(1+r);return 1/(1+Math.exp(14*(g-gc)/Math.max(.5,gc)));};
for(const g of [.4,.6,.8,1.0,1.2,1.6,2.0,2.4,2.86,3.2]){let out=[];for(const r of [.65,0,-.65]){let n=0;for(let t=0;t<200;t++)if(realMatrixEigvals(M(44,g,r)).every(v=>v.re<0))n++;out.push((n/200).toFixed(2)+' (page '+page(g,r).toFixed(2)+')');}console.log(g,out.join(' | '));}
// gLV with the page's own integrator
const src=cut('function glvRhs','function drawGLV');
for(const sg of [.8,1.5,1.8,2.0,3.2,3.8]){let hitCap=0,osc=0,unb=0;const R=40;
 for(let t=0;t<R;t++){const GL_S=24;let glN=new Float64Array(GL_S),glHist=[];const mu=-8/GL_S,sig=sg/Math.sqrt(GL_S);
  const glA=Array.from({length:GL_S},(_,i)=>{const r=new Float64Array(GL_S);for(let j=0;j<GL_S;j++)if(i!==j)r[j]=mu+sig*randn();return r;});
  for(let i=0;i<GL_S;i++)glN[i]=.25+Math.random()*1.1;eval(src);let cap=false,w=[];
  for(let s=0;s<12000;s++){stepGLV();if(Math.max(...glN)>=8)cap=true;if(s>=10000&&s%20===0)w.push(Array.from(glN));}
  let v=0;for(let i=0;i<24;i++){const x=w.map(a=>a[i]),m=x.reduce((a,b)=>a+b)/x.length;v+=Math.sqrt(x.reduce((a,b)=>a+(b-m)**2,0)/x.length);}
  if(cap)hitCap++; if(v/24>1e-3)osc++;}
 console.log('sigma_g',sg,': runs hitting the N=8 clamp',hitCap+'/'+R,'| still fluctuating at t~600-720',osc+'/'+R);}
// 2D LV orbits leaving the page's clamp window
const orbit=(a,g,x,y)=>{let mx=0,my=0;const H=(x,y)=>.4*x-g*Math.log(x)+.6*y-a*Math.log(y),H0=H(x,y);
 for(let k=0;k<20000;k++){const f=(u,v)=>[a*u-.6*u*v,.4*u*v-g*v],d=.002,p=f(x,y),q=f(x+d/2*p[0],y+d/2*p[1]),r=f(x+d/2*q[0],y+d/2*q[1]),s=f(x+d*r[0],y+d*r[1]);x+=d/6*(p[0]+2*q[0]+2*r[0]+s[0]);y+=d/6*(p[1]+2*q[1]+2*r[1]+s[1]);mx=Math.max(mx,x);my=Math.max(my,y);}return [mx.toFixed(2),my.toFixed(2)];};
for(const [a,g] of [[1.2,.8],[2,1.6],[2,.4],[.5,1.6]])for(const s of [[3.2,1.4],[2.5,2.2],[4.2,1.0]]){const m=orbit(a,g,...s);if(+m[0]>6.4||+m[1]>5.4)console.log('alpha',a,'gamma',g,'seed',s,'true orbit max x,y',m.join(','),'> clamp (6.4, 5.4)');}

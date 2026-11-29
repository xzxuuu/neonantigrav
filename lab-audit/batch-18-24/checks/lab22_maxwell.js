// node lab-audit/batch-18-24/checks/lab22_maxwell.js
const load=require('./load_lab');
const L=load('labs/maxwell_vortex_viz.html',['buildScene','stepFDTD','drawOAM','Ez','Hx','Hy','invEps','wall','ell','tFdtd','N']);
const x=L.x,N=84,mid=42;
function phasor(w,warm){x.buildScene(x.__sc);for(let i=0;i<warm;i++)x.stepFDTD();const re=new Float64Array(N*N),im=new Float64Array(N*N);const P=Math.round(40*2*Math.PI/w);
 for(let k=0;k<P;k++){x.stepFDTD();const t=x.tFdtd,E=x.Ez;for(let i=0;i<N*N;i++){re[i]+=E[i]*Math.cos(w*t)*2/P;im[i]+=E[i]*Math.sin(w*t)*2/P}}return{re,im}}
const I=(p,X,Y)=>{const i=Y*N+X;return p.re[i]**2+p.im[i]**2};
for(const l of [0,1,2,3]){x.__sc='vortex';x.ell=l;const p=phasor(0.28,600);const out=[];
 for(const r of [10,20,30]){let tot=0,prev=null,first,M=720;for(let k=0;k<=M;k++){const th=2*Math.PI*k/M,i=Math.round(mid+r*Math.sin(th))*N+Math.round(mid+r*Math.cos(th));const a=Math.atan2(p.im[i],p.re[i]);if(prev!==null){let d=a-prev;d-=2*Math.PI*Math.round(d/2/Math.PI);tot+=d}prev=a}out.push(Math.round(tot/2/Math.PI))}
 console.log('vortex ell',l,'|phase winding| of driven field at r=10,20,30:',out.map(Math.abs).join(','),' centre |E|^2 / ring max:',(I(p,42,42)/Math.max(...[...Array(40)].map((_,k)=>I(p,42+k,42)))).toExponential(1));}
// lens: on-axis intensity beyond the lens, with vs without glass
x.__sc='lens';const wl=phasor(0.28,600);x.__sc='slit';
const origB=x.buildScene;
const profile=p=>[45,50,55,60,65].map(X=>`x=${X}: axis ${I(p,X,42).toFixed(3)} off(±20) ${((I(p,X,22)+I(p,X,62))/2).toFixed(3)}`).join('; ');
console.log('lens   ',profile(wl));
{x.buildScene('lens');x.invEps.fill(1);const re=new Float64Array(N*N),im=new Float64Array(N*N);for(let i=0;i<600;i++)x.stepFDTD();const P=Math.round(40*2*Math.PI/.28);
 for(let k=0;k<P;k++){x.stepFDTD();for(let i=0;i<N*N;i++){re[i]+=x.Ez[i]*Math.cos(.28*x.tFdtd)*2/P;im[i]+=x.Ez[i]*Math.sin(.28*x.tFdtd)*2/P}}console.log('no lens',profile({re,im}));}
// whispering gallery: where is the energy, and how does it ring down against the same pulse train with no disk
x.__sc='whisper';const wp=phasor(0.32,1500);const bins=[0,0,0,0,0,0],cnt=[0,0,0,0,0,0];
for(let Y=0;Y<N;Y++)for(let X=0;X<N;X++){const r=Math.hypot(X-mid,Y-mid);if(r<24){const b=Math.floor(r/4);bins[b]+=I(wp,X,Y);cnt[b]++}}
console.log('whisper mean |E|^2 by radius (disk r=19):',bins.map((v,i)=>`${4*i}-${4*i+4}: ${(v/cnt[i]).toFixed(3)}`).join('  '));
const inside=()=>{let s=0;for(let Y=0;Y<N;Y++)for(let X=0;X<N;X++)if(Math.hypot(X-mid,Y-mid)<19)s+=x.Ez[Y*N+X]**2/x.invEps[Y*N+X]+x.Hx[Y*N+X]**2+x.Hy[Y*N+X]**2;return s};
x.buildScene('whisper');for(let i=0;i<1500;i++)x.stepFDTD();
// source off: continue with the page's update equations only
const S=.5,src=require('fs').readFileSync('labs/maxwell_vortex_viz.html','utf8');
const damp=(X,Y)=>{const e=Math.min(X,Y,N-1-X,N-1-Y);return e<7?1-.055*((7-e)/7)**2:1};
function free(){const E=x.Ez,Hx=x.Hx,Hy=x.Hy;for(let y=0;y<N-1;y++)for(let X=0;X<N-1;X++){const i=y*N+X;Hx[i]=damp(X,y)*(Hx[i]-S*(E[i+N]-E[i]));Hy[i]=damp(X,y)*(Hy[i]+S*(E[i+1]-E[i]))}
 for(let y=1;y<N-1;y++)for(let X=1;X<N-1;X++){const i=y*N+X;E[i]=damp(X,y)*(E[i]+S*x.invEps[i]*((Hy[i]-Hy[i-1])-(Hx[i]-Hx[i-N])))}}
const e0=inside();const dec=[];for(let k=1;k<=600;k++){free();if(k%150===0)dec.push(`${k}: ${(inside()/e0).toFixed(3)}`)}console.log('whisper energy in disk after source off (steps):',dec.join('  '));
// footer figure vs the page's own solver: total field energy while running
x.ell=1;x.buildScene('vortex');const tot=()=>{let s=0;for(let i=0;i<N*N;i++)s+=.5*(x.Ez[i]**2/x.invEps[i]+x.Hx[i]**2+x.Hy[i]**2);return s};
const en=[];for(let k=1;k<=800;k++){x.stepFDTD();if(k%200===0)en.push(tot().toFixed(2))}console.log('page vortex-scene field energy at steps 200..800:',en.join(', '));
for(const l of [0,1,2,3]){x.ell=l;x.drawOAM();console.log('OAM ell',l,'readout:',L.get('oamReadout').textContent)}
console.log('errors',L.log.errors,'bad',L.badText());

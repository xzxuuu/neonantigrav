// Runs the page's own split-operator solver and Wigner renderer headlessly.
const s=require('fs').readFileSync('labs/tunneling_wigner_viz.html','utf8');
const cut=(a,b)=>s.slice(s.indexOf(a),s.indexOf(b));
const solver=cut('const N = 128;','const tunCanvas =');
const T=new Function(solver+`; return {run(e,tmax){eps=e;initWavepacket();let max=0,at=0,min=1;
  const pR=()=>{let p=0;for(let i=0;i<N;i++) if(xs[i]>=0) p+=(psiR[i]**2+psiI[i]**2)*dx; return p;};
  let E=0;{const r=Float64Array.from(psiR),im=Float64Array.from(psiI);for(let i=0;i<N;i++)E+=V[i]*r[i]**2*dx;
    fft(r,im,false);for(let i=0;i<N;i++)E+=0.5*ks[i]**2*(r[i]**2+im[i]**2)*dx/N;}
  const p0=pR();
  while(simTime<tmax){stepSchrodinger(1);const p=pR();if(p>max){max=p;at=simTime;}}
  let n=0;for(let i=0;i<N;i++)n+=(psiR[i]**2+psiI[i]**2)*dx;
  return {eps:e,E:E.toFixed(3),initR:p0.toExponential(2),maxPR:(100*max).toFixed(2)+'%',atTime:at.toFixed(1),norm:n.toFixed(10)};}}`)();
for(const e of [0,0.01,0.25,0.3,-0.25]) console.log(JSON.stringify(T.run(e,60)));
// Wigner metrics from the page's renderer
const wig=cut('function laguerre','let wigMetrics =');
const W=new Function(`const GRID=160,imgData={data:new Uint8ClampedArray(160*160*4)},offCtx={putImageData(){}};let wigMode,coh,fockN;`+wig+
  `;return (m,c,n)=>{wigMode=m;coh=c;fockN=n;return renderWignerTexture();}`)();
for(const c of [1,0.5,0]) console.log('cat v='+c, JSON.stringify(W('cat',c,1)));
for(const n of [0,1,2,3]) console.log('fock '+n, JSON.stringify(W('fock',1,n)));

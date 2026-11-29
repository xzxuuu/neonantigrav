// node lab-audit/batch-18-24/checks/lab22_winding.js : azimuthal content of the page's driven vortex field
const L=require('./load_lab')('labs/maxwell_vortex_viz.html',['buildScene','stepFDTD','Ez','ell','tFdtd']);const x=L.x,N=84,w=.28;
for(const l of [1,2,3])for(const warm of [100,2000]){x.ell=l;x.buildScene('vortex');for(let i=0;i<warm;i++)x.stepFDTD();const re=new Float64Array(N*N),im=new Float64Array(N*N),P=Math.round(40*2*Math.PI/w);
 for(let k=0;k<P;k++){x.stepFDTD();const t=x.tFdtd;for(let i=0;i<N*N;i++){re[i]+=x.Ez[i]*Math.cos(w*t)*2/P;im[i]+=x.Ez[i]*Math.sin(w*t)*2/P}}
 const bil=(a,X,Y)=>{const i=Math.floor(X),j=Math.floor(Y),f=X-i,g=Y-j;return a[j*N+i]*(1-f)*(1-g)+a[j*N+i+1]*f*(1-g)+a[(j+1)*N+i]*(1-f)*g+a[(j+1)*N+i+1]*f*g};
 const rows=[];for(const r of [8,12,16,20,24,28,32]){const M=256,m=[];for(let q=-6;q<=6;q++){let a=0,b=0;for(let k=0;k<M;k++){const th=2*Math.PI*k/M,X=42+r*Math.cos(th),Y=42+r*Math.sin(th),R=bil(re,X,Y),I=bil(im,X,Y);a+=R*Math.cos(q*th)+I*Math.sin(q*th);b+=I*Math.cos(q*th)-R*Math.sin(q*th)}m.push([q,a*a+b*b])}
  const tot=m.reduce((s,v)=>s+v[1],0),best=m.slice().sort((u,v)=>v[1]-u[1])[0];rows.push(`r${r}: m=${best[0]} (${Math.round(100*best[1]/tot)}%)`)}
 console.log('ell',l,'warm',warm,rows.join(' '));}

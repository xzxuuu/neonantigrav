// node lab-audit/batch-18-24/checks/lab20_foucault.js
const load=require('./load_lab');
const L=load('labs/foucault_geodesic_viz.html',['latDeg','updateFoucUI','drawFoucault','dayPhase','traceGeodesics','updateGeoUI','geoPaths','surfMode','hCurv']);
const x=L.x;
// own parallel transport on S2: dv/dphi = -(v.dn/dphi) n ; angle measured N->E (clockwise from above)
function own(lat){const la=lat*Math.PI/180,c=Math.cos(la),s=Math.sin(la);const n=p=>[c*Math.cos(p),c*Math.sin(p),s],dn=p=>[-c*Math.sin(p),c*Math.cos(p),0];
 const f=(p,v)=>{const d=dn(p),k=v[0]*d[0]+v[1]*d[1]+v[2]*d[2];return n(p).map(a=>-k*a)};let v=[-s,0,c],N=20000,h=2*Math.PI/N,tot=0,prev=0;
 for(let i=0;i<N;i++){const p=i*h,k1=f(p,v),k2=f(p+h/2,v.map((a,j)=>a+h/2*k1[j])),k3=f(p+h/2,v.map((a,j)=>a+h/2*k2[j])),k4=f(p+h,v.map((a,j)=>a+h*k3[j]));
  v=v.map((a,j)=>a+h/6*(k1[j]+2*k2[j]+2*k3[j]+k4[j]));const q=p+h,E=[-Math.sin(q),Math.cos(q),0],No=[-s*Math.cos(q),-s*Math.sin(q),c];
  const a=Math.atan2(v[0]*E[0]+v[1]*E[1]+v[2]*E[2],v[0]*No[0]+v[1]*No[1]+v[2]*No[2]);let d=a-prev;d-=2*Math.PI*Math.round(d/(2*Math.PI));tot+=d;prev=a}
 return tot*180/Math.PI;}
for(const lat of [90,48.9,0,-33.9,-90]){x.latDeg=lat;x.updateFoucUI();x.dayPhase=2*Math.PI-1e-9;L.log.text.length=0;x.drawFoucault();
 console.log('lat',lat,'readout',L.get('foucStat').textContent,'| dial',L.log.text.join(' / '),'| own transport N->E total',own(lat).toFixed(3),'deg');}
const K=(mode,H,X,Y)=>{ if(mode==='hill'){const e=Math.exp(-(X*X+Y*Y)/2),fx=-X*H*e,fy=-Y*H*e;return H*H*e*e*(1-X*X-Y*Y)/(1+fx*fx+fy*fy)**2} const c=.14*H;return -4*c*c/(1+4*c*c*(X*X+Y*Y))**2};
for(const mode of ['hill','saddle'])for(const H of [0,0.05,0.5,1.2,1.8,2.4]){x.surfMode=mode;x.hCurv=H;x.traceGeodesics();x.updateGeoUI();
 const P=x.geoPaths, ends=P.map(p=>p[p.length-1]);
 const crossed=P.filter((p,i)=>i!==6&&p.some(q=>q[1]*p[0][1]<0)).length;
 const spread=p=>{const at=P.map(r=>{const i=r.findIndex(q=>q[0]>=2.5);return i<0?null:r[i][1]});return [at[5]===null||at[7]===null?null:+(at[7]-at[5]).toFixed(2), at[0]===null||at[12]===null?null:+(at[12]-at[0]).toFixed(2)]};
 console.log(mode,'H',H,L.get('geoStat').textContent,'| separation at x=2.5 [inner pair(0.55), outer pair(3.30)]',JSON.stringify(spread()),'| rays crossing axis',crossed,
  '| K at (1.5,0)',K(mode,H,1.5,0).toFixed(4));}
console.log('errors',L.log.errors,'bad',L.badText());

// Lab 67 checks, re-implementing the page's maths. run: node lab67.js
const xy=[[.72,-.58],[.86,-.30],[.50,-.78],[.44,-.42],[-.74,-.56],[-.86,-.26],[-.48,-.74],[-.45,-.36],[-.72,.56],[-.86,.28],[-.46,.76],[-.44,.40],[.72,.56],[.84,.28],[.48,.78],[.46,.38]];
const proc=(deg,t=1)=>{const r=deg*Math.PI/180,src=xy.map(([x,y],i)=>{const nx=x+Math.sin(i*12.9898+deg)*.045,ny=y+Math.cos(i*78.233+deg)*.045;return[Math.cos(r)*nx-Math.sin(r)*ny,Math.sin(r)*nx+Math.cos(r)*ny]});
 let n=0,d=0;for(let i=0;i<16;i+=2){const[a,b]=src[i],[u,v]=xy[i];n+=a*v-b*u;d+=a*u+b*v}const ph=Math.atan2(n,d),c=Math.cos(ph*t),s=Math.sin(ph*t);let hits=0,cs=0;
 for(let i=1;i<16;i+=2){const p=[c*src[i][0]-s*src[i][1],s*src[i][0]+c*src[i][1]];const ds=xy.map(q=>Math.hypot(p[0]-q[0],p[1]-q[1]));if(ds.indexOf(Math.min(...ds))===i)hits++;cs+=(p[0]*xy[i][0]+p[1]*xy[i][1])/Math.hypot(...p)/Math.hypot(...xy[i])}
 return{hits,cos:+(cs/8).toFixed(4),angle:+(Math.abs(ph)*180/Math.PI).toFixed(1)}};
console.log('page default 127deg:',proc(127),' (language buttons do not enter this computation)');
const H=[];for(let a=45;a<315;a++)H.push(proc(a).hits);console.log('all New-Basis angles, held-out hits min/max',Math.min(...H),Math.max(...H));
// niqqud
const attn=(target,L=6)=>{const S=[[1,0,0,0,0,0],[0,0,1,0,0,0],[0,0,0,0,1,0]],nz=v=>{const n=Math.hypot(...v);return v.map(x=>x/n)},dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),sm=a=>{const m=Math.max(...a),e=a.map(x=>Math.exp(x-m)),t=e.reduce((p,q)=>p+q);return e.map(x=>x/t)};
 let h=[1,0,1,0,1,0].map(v=>v/Math.sqrt(3));const ctx=[0,1,2].map(k=>{const v=[.04,.05,.04,.05,.04,.05];v[target*2]=.96;v[target*2+1]=(k-1)*.2;return nz(v)});ctx.push(nz([.1,.6,.1,.6,.1,.5]));
 const post=v=>{const p=sm(S.map(s=>dot(s,v)/.16));return[-p.reduce((a,x)=>a+x*Math.log2(x),0),p]};
 for(let l=0;l<L;l++){const KV=[h,...ctx],w=sm(KV.map(k=>dot(k,h)*3.2));const dl=h.map((_,i)=>KV.reduce((s,v,j)=>s+w[j]*v[i],0));h=nz(h.map((v,i)=>v+.85*dl[i]))}return post(h)};
for(const t of[0,1,2]){const[e,p]=attn(t);console.log('sense',t,'H6=',e.toFixed(4),'erased %',(100*(1-e/Math.log2(3))).toFixed(1),'P',p[t].toFixed(4))}
console.log('layer0 H',attn(0,0)[0].toFixed(3),'| labs.json says >98% erased; 100*(1-0.089/1.585)=',(100*(1-.089/1.585)).toFixed(1));
// zipf
for(const a of[1.15,1.35,1.75]){const K=20000,p=[0];let S=0;for(let k=1;k<=K;k++){p[k]=k**-a;S+=p[k]}const rem=(K+.5)**(1-a)/(a-1),Ns=[10,25,60,150,400,1000,2500,6000];const L=Ns.map(N=>{let s=rem;for(let k=N+1;k<=K;k++)s+=p[k];return s/(S+rem)});
 const x=Ns.map(Math.log),y=L.map(Math.log),m=v=>v.reduce((q,w)=>q+w)/v.length,mx=m(x),my=m(y);const sl=x.reduce((q,v,i)=>q+(v-mx)*(y[i]-my),0)/x.reduce((q,v)=>q+(v-mx)**2,0);
 const res=x.reduce((q,v,i)=>q+(y[i]-my-sl*(v-mx))**2,0),tot=y.reduce((q,v)=>q+(v-my)**2,0);console.log('alpha',a,'fit beta',(-sl).toFixed(4),'theory',(a-1).toFixed(2),'R2',(1-res/tot).toFixed(6),'min L',Math.min(...L).toExponential(2),'(chart floor 10^-4.2)')}

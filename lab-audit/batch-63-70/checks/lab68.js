// Lab 68 checks (independent HH re-implementation). run: node lab68.js
const vt=(x,y)=>{const r=x/y;return Math.abs(r)<1e-6?y*(1-r/2):x/Math.expm1(r)};
const R=V=>[.1*vt(-(V+40),10),4*Math.exp(-(V+65)/18),.07*Math.exp(-(V+65)/20),1/(Math.exp(-(V+35)/10)+1),.01*vt(-(V+55),10),.125*Math.exp(-(V+65)/80)];
const F=(s,I)=>{const[V,m,h,n]=s,r=R(V);return[I-120*m**3*h*(V-50)-36*n**4*(V+77)-.3*(V+54.387),r[0]*(1-m)-r[1]*m,r[2]*(1-h)-r[3]*h,r[4]*(1-n)-r[5]*n]};
const ss=()=>{const r=R(-65);return[-65,r[0]/(r[0]+r[1]),r[2]/(r[2]+r[3]),r[4]/(r[4]+r[5])]};
function sim(If,T,dt=.01){let s=ss(),pk=[],max=-99,p2=-99,p1=-65;for(let k=0;k<T/dt;k++){const t=k*dt,a=(x,y,c)=>x.map((v,i)=>v+c*y[i]),k1=F(s,If(t)),k2=F(a(s,k1,dt/2),If(t+dt/2)),k3=F(a(s,k2,dt/2),If(t+dt/2)),k4=F(a(s,k3,dt),If(t+dt));s=s.map((v,i)=>v+dt/6*(k1[i]+2*k2[i]+2*k3[i]+k4[i]));if(p1>0&&p1>=p2&&p1>s[0])pk.push(t);p2=p1;p1=s[0];max=Math.max(max,s[0])}return{pk,max}}
console.log('1 ms pulse peak V:',[6,6.5,6.8,6.9,7,7.5].map(I=>I+':'+sim(t=>t>=5&&t<=6?I:0,25).max.toFixed(1)).join('  '));
for(const I2 of[12,28,100]){console.log('paired 5 ms, 2nd pulse amplitude',I2,'spikes',sim(t=>(t>=5&&t<=6)?12:(t>=10&&t<=11)?I2:0,30).pk.length)}
const hz=(I,skip)=>{const p=sim(t=>t>=4?I:0,500).pk.filter(t=>t>=skip);return p.length>3?(1000*(p.length-1)/(p.at(-1)-p[0])).toFixed(1):'no train ('+p.length+')'};
console.log('sustained step current, steady rate (t>100 ms):',[5,6,6.2,6.3,6.5,7,8,9,9.7,10].map(I=>I+':'+hz(I,100)).join('  '));
// page cable
function cable(D,actions,{N=96,dx=.055,dt=.0025,T=9,ttx=false}={}){const s=ss();const V=Array(N).fill(s[0]),m=Array(N).fill(s[1]),h=Array(N).fill(s[2]),n=Array(N).fill(s[3]);let sl=actions.includes('L')?.9:0,sr=actions.includes('R')?.9:0,t=0,p25=-1,p70=-1,vel=null;const a=Math.round(25*N/96),b=Math.round(70*N/96),ns=Math.max(1,Math.round(4*N/96));
 const lap=new Float64Array(N);for(let k=0;k<T/dt;k++){t+=dt;for(let i=0;i<N;i++)lap[i]=((i<N-1?V[i+1]-V[i]:0)+(i>0?V[i-1]-V[i]:0))/dx/dx;
 for(let i=0;i<N;i++){let I=0;if(sl>0&&i<ns)I+=130;if(sr>0&&i>=N-ns)I+=130;const v=V[i],r=R(v);const io=(ttx?0:120)*m[i]**3*h[i]*(v-50)+36*n[i]**4*(v+77)+.3*(v+54.387);V[i]=v+dt*(D*lap[i]+I-io);m[i]+=dt*(r[0]*(1-m[i])-r[1]*m[i]);h[i]+=dt*(r[2]*(1-h[i])-r[3]*h[i]);n[i]+=dt*(r[4]*(1-n[i])-r[5]*n[i])}
 sl=Math.max(0,sl-dt);sr=Math.max(0,sr-dt);if(p25<0&&V[a]>0)p25=t;if(p25>=0&&p70<0&&V[b]>0&&t>p25+.2){p70=t;vel=(b-a)*dx/(p70-p25)*10}}return{vel,max:Math.max(...V)}}
console.log('page cable, Fire Left, D=0.34: speed',cable(.34,'L').vel?.toFixed(2),'| refined dx/2:',cable(.34,'L',{N:192,dx:.0275,dt:.0008}).vel?.toFixed(2));
console.log('page cable after Clear Axon then Head-On Collision: displayed speed',cable(.34,'LR').vel?.toFixed(1),'m/s');
console.log('D ends:',[.14,.5].map(D=>D+':'+cable(D,'L',{T:14}).vel?.toFixed(2)).join('  '),' sqrt-law predicts',(cable(.34,'L').vel*Math.sqrt(.14/.34)).toFixed(2),(cable(.34,'L').vel*Math.sqrt(.5/.34)).toFixed(2));
// FHN
for(const I of[0,.25,.5,1.15,1.25]){let v=-.8;for(let i=0;i<60;i++)v-=(v-v**3/3-(v+.7)/.8+I)/(1-v*v-1.25);const tr=1-v*v-.064,det=-(1-v*v)*.064+.08;let x=-1.1,y=-.4,lo=9,hi=-9;for(let k=0;k<20000;k++){const dv=x-x**3/3-y+I,dw=(x+.7-.8*y)/12.5;x+=.02*dv;y+=.02*dw;if(k>10000){lo=Math.min(lo,x);hi=Math.max(hi,x)}}console.log('FHN I',I,'v*',v.toFixed(3),'w*',((v+.7)/.8).toFixed(3),'trJ',tr.toFixed(3),'eig complex',tr*tr<4*det,'late v amplitude',(hi-lo).toFixed(2))}
const vu=Math.sqrt(1-.064);console.log('upper Hopf (depolarisation block starts) I =',((vu+.7)/.8-(vu-vu**3/3)).toFixed(3),'; page slider max 1.25');

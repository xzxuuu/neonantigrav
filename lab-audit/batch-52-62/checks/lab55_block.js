// Lab 55: page's Wolff + majority blocking, ensemble averaged, and at larger L. Run from the project root: node <this file>
const fs=require('fs');const src=fs.readFileSync('labs/rg_flow_viz.html','utf8');
const body=src.slice(src.indexOf('function wolffUpdates'),src.indexOf('function drawLattice'));
function make(L){const sh=Math.log2(L);
 return new Function('L','let spins=new Int8Array(L*L).fill(1);let temp=2.269185;'+body.replace(/>> 6/g,'>> '+sh).replace(/<< 6/g,'<< '+sh).replace(/& 63/g,'& '+(L-1)).replace(/\+ 63/g,'+ '+(L-1))+
 'return {w:wolffUpdates,cg:coarseGrain,me:measureLattice,get s(){return spins},reset:()=>spins.fill(1),setT:t=>temp=t};')(L);}
function levels(S,L){let a=S.s,n=L,out=[];for(let k=0;k<4;k++){out.push(S.me(a,n));if(k<3){a=S.cg(a,n);n>>=1;}}return out;}
for(const L of [64,128,256]){const S=make(L);const T=2.269185;S.setT(T);S.w(2000);const N=L===256?1500:3000;const acc=[0,0,0,0],am=[0,0,0,0];
 for(let i=0;i<N;i++){S.w(10);const l=levels(S,L);l.forEach((m,k)=>{acc[k]+=m.corr/N;am[k]+=m.mag/N;});}
 console.log(`L=${L} T_c  C(b=1,2,4,8)`,acc.map(v=>v.toFixed(3)).join(' '),' |m|',am.map(v=>v.toFixed(3)).join(' '));}
// "Equilibrate" button: start all-up, page's fixed cluster counts
const S=make(64);
for(const T of [2.45,2.95,3.30]){S.setT(T);const n=T<2.1?60:T<2.5?200:1200;let a=0,b=0,R=100;
 for(let r=0;r<R;r++){S.reset();S.w(n);a+=S.me(S.s,64).mag/R;}
 for(let r=0;r<R;r++){S.reset();S.w(n*20);b+=S.me(S.s,64).mag/R;}
 console.log(`T=${T}: mean |m| right after Equilibrate ${a.toFixed(3)}, with 20x more clusters ${b.toFixed(3)}`);}

// Lab 62: page's trainer vs an exact (Jacobi) Hessian eigenvalue; page's ridge formula and Monte Carlo. Run from the project root: node <this file>
const fs=require('fs');const s=fs.readFileSync('labs/scaling_eos_viz.html','utf8');
const cut=(a,b)=>s.slice(s.indexOf(a),s.indexOf(b));
const E=new Function('function drawEoS(){}const document={querySelectorAll:()=>[]};'+cut('const EOS_H = 6','  const eosSharpCanvas')+
 'return {st:eosState,reset:resetEoS,step:eosTrainOneStep,grad:mlpForwardLossGrad,P:EOS_P};')();
function eigs(A){const n=A.length;for(let sw=0;sw<60;sw++){let off=0;for(let p=0;p<n;p++)for(let q=p+1;q<n;q++)off+=A[p][q]**2;if(off<1e-18)break;
 for(let p=0;p<n;p++)for(let q=p+1;q<n;q++){if(Math.abs(A[p][q])<1e-14)continue;const th=(A[q][q]-A[p][p])/(2*A[p][q]),t=Math.sign(th||1)/(Math.abs(th)+Math.sqrt(th*th+1)),c=1/Math.sqrt(t*t+1),sn=t*c;
 for(let k=0;k<n;k++){const a=A[k][p],b=A[k][q];A[k][p]=c*a-sn*b;A[k][q]=sn*a+c*b;}for(let k=0;k<n;k++){const a=A[p][k],b=A[q][k];A[p][k]=c*a-sn*b;A[q][k]=sn*a+c*b;}}}return A.map((r,i)=>r[i]);}
function exact(){const n=E.P,h=1e-5,H=[];for(let i=0;i<n;i++){const a=Float64Array.from(E.st.theta),b=Float64Array.from(E.st.theta);a[i]+=h;b[i]-=h;const gp=E.grad(a).grad,gm=E.grad(b).grad;H.push(Array.from(gp,(v,j)=>(v-gm[j])/(2*h)));}
 for(let i=0;i<n;i++)for(let j=0;j<i;j++)H[i][j]=H[j][i]=(H[i][j]+H[j][i])/2;return Math.max(...eigs(H));}
const shown=()=>E.st.histLam[E.st.histLam.length-1];
for(const eta of [0.2,0.125,0.1]){E.reset(eta);console.log(`\neta=${eta} (wall ${2/eta}); initial shown ${shown().toFixed(2)} exact ${exact().toFixed(2)}`);
 let err=[],tail=[],over=0,n=0;for(let t=1;t<=720;t++){E.step();if(t%2===0){n++;if(shown()>1.25*2/eta)over++;if(t>360)tail.push(shown());}
  if(t%40===0){const ex=exact();err.push(Math.abs(shown()-ex)/ex);if(t%120===0)console.log(`  step ${t}: shown ${shown().toFixed(2)} exact ${ex.toFixed(2)} loss ${E.st.histLoss.at(-1).toFixed(4)}`);}}
 const m=tail.reduce((a,b)=>a+b)/tail.length;
 console.log(`  steps 362-720: mean shown ${m.toFixed(2)} = ${(m*eta/2).toFixed(2)} x wall, range ${Math.min(...tail).toFixed(2)}-${Math.max(...tail).toFixed(2)}; max rel. error of readout vs exact ${(100*Math.max(...err)).toFixed(1)}%; readings >1.25x wall ${over}/${n}`);}
console.log('\n"Halve eta Live" from eta=0.2 at various steps:');
for(const at of [36,70,150,300]){E.reset(0.2);for(let t=0;t<at;t++)E.step();const b=shown();E.st.eta=0.1;for(let t=0;t<12;t++)E.step();const c=shown();for(let t=0;t<188;t++)E.step();const d=shown();for(let t=0;t<550;t++)E.step();
 console.log(`  at step ${at}: before ${b.toFixed(2)}, 12 steps after ${c.toFixed(2)}, 200 after ${d.toFixed(2)}, 750 after ${shown().toFixed(2)} (new wall 20), exact ${exact().toFixed(2)}`);}
const R=new Function(cut('function exactRidgeRisk','  // Live Monte Carlo points')+'return exactRidgeRisk;')();
console.log('\ntheory at gamma .98: ridgeless',R(.98,.5,0).toFixed(3),'ridge',R(.98,.5,.1).toFixed(3),'ratio',(R(.98,.5,0)/R(.98,.5,.1)).toFixed(1),' | at 1.02 ratio',(R(1.02,.5,0)/R(1.02,.5,.1)).toFixed(1));

// Lab 57: run the page's own arena and Sinkhorn code headless, many replicates. Run from the project root: node <this file>
const fs=require('fs');const s=fs.readFileSync('labs/schrodinger_bridge_viz.html','utf8');
const cut=(a,b)=>s.slice(s.indexOf(a),s.indexOf(b));
const stubs="const document={getElementById:()=>({}),querySelectorAll:()=>[]};";
const A=new Function(stubs+cut('const NX = 42','  function resize(c)')+`
return {set(o){obsMode=o.obs??obsMode;arenaEps=o.eps??arenaEps;ctrlOn=o.ctrl??ctrlOn;targetX=o.tx??targetX;targetY=o.ty??targetY;},
solve:solveColeHopf2D,run(R){let alive=0,hit=0,up=0,lo=0,N=0;for(let r=0;r<R;r++){resetAgents();const side=new Array(agents.length).fill(0);
 while(simStep<N_STEPS){stepAgents();agents.forEach((g,i)=>{if(!side[i]&&g.alive&&g.x>0.80)side[i]=g.y>0.5?1:-1;});}
 agents.forEach((g,i)=>{N++;if(g.alive){alive++;if(Math.hypot(g.x-targetX,g.y-targetY)<0.20)hit++;}if(side[i]>0)up++;if(side[i]<0)lo++;});}
 return {survive:+(100*alive/N).toFixed(1),hit:+(100*hit/N).toFixed(1),throughUpper:+(100*up/N).toFixed(1),throughLower:+(100*lo/N).toFixed(1)};}};`)();
const rows={};
for(const [name,o] of [['slit eps .08 HJB (default)',{obs:'slit',eps:.08,ctrl:true,tx:1.28,ty:.5}],['slit .08 control off',{ctrl:false}],
 ['slit .03 HJB',{eps:.03,ctrl:true}],['slit .14 HJB',{eps:.14}],['pillar .08 HJB',{obs:'pillar',eps:.08}],['S-bend .08 HJB',{obs:'maze'}],
 ['control OFF, target clicked to (0.30,0.50)',{obs:'slit',ctrl:false,tx:.30,ty:.5}],['control OFF, target (0.45,0.50)',{tx:.45}]]){A.set(o);A.solve();rows[name]=A.run(60);}
console.table(rows);
const B=new Function(stubs+"let xGrid;"+cut('const M_GRID = 81','  function rebuildBridge()').replace('const xGrid =','xGrid =')+'return {getMarginals,solveSinkhorn1D,exact1DW2,x:()=>xGrid};')();
for(const sc of ['bimodal','shift','swap']){const {p0,p1}=B.getMarginals(sc),x=B.x();
 for(const eps of [0.02,0.18,1.0]){const r=B.solveSinkhorn1D(p0,p1,eps,85),ref=B.solveSinkhorn1D(p0,p1,eps,4000);
  const rowErr=r.pi.reduce((t,row,i)=>t+Math.abs(row.reduce((a,b)=>a+b)-p0[i]),0);
  // share of independently drawn path pairs that cross (x0 order differs from x1 order)
  const cdf=[];let acc=0;r.pi.forEach((row,i)=>row.forEach((w,j)=>{acc+=w;cdf.push([acc,x[i],x[j]]);}));
  const draw=()=>{const u=Math.random()*acc;let lo=0,hi=cdf.length-1;while(lo<hi){const m=(lo+hi)>>1;cdf[m][0]<u?lo=m+1:hi=m;}return cdf[lo];};
  let c=0;for(let k=0;k<20000;k++){const a=draw(),b=draw();if((a[1]-b[1])*(a[2]-b[2])<0)c++;}
  console.log(`${sc.padEnd(8)} eps=${eps}: page cost ${r.cost.toFixed(3)} (4000 its ${ref.cost.toFixed(3)}), W2^2 ${B.exact1DW2(p0,p1).toFixed(3)}, row-marginal L1 err ${rowErr.toExponential(1)}, crossing endpoint pairs ${(c/200).toFixed(1)}%`);}}
// cost-vs-eps chart uses 50 iterations; slider values near the bottom for the merge scenario
{const {p0,p1}=B.getMarginals('swap');console.log('swap chart point eps=.02 (50 its):',B.solveSinkhorn1D(p0,p1,0.02,50).cost.toFixed(3));
 for(const e of [0.02,0.04,0.06,0.08])console.log(`swap eps=${e}: readout ${B.solveSinkhorn1D(p0,p1,e,85).cost.toFixed(3)} converged ${B.solveSinkhorn1D(p0,p1,e,6000).cost.toFixed(3)} floor shown ${B.exact1DW2(p0,p1).toFixed(3)}`);}

// Lab 57: wall deaths under HJB control as dt and grid are refined (theory: the h-transformed process never hits the wall).
// Run from the project root: node <this file>
const fs=require('fs');const s=fs.readFileSync('labs/schrodinger_bridge_viz.html','utf8');
const body=s.slice(s.indexOf('const NX = 42'),s.indexOf('  function resize(c)'));
for(const [nx,ny,steps,R] of [[42,28,150,40],[42,28,1500,40],[83,55,600,20],[165,109,2400,5]]){
 const code=body.replace('NX = 42, NY = 28',`NX = ${nx}, NY = ${ny}`).replace('N_STEPS = 150',`N_STEPS = ${steps}`).replace(/Float32Array\(NX \* NY\)/g,'Float64Array(NX * NY)');
 const A=new Function("const document={getElementById:()=>({}),querySelectorAll:()=>[]};"+code+`return {solve:solveColeHopf2D,run(R){let a=0,h=0,n=0;for(let r=0;r<R;r++){resetAgents();while(simStep<N_STEPS)stepAgents();for(const g of agents){n++;if(g.alive){a++;if(Math.hypot(g.x-targetX,g.y-targetY)<.2)h++;}}}return [100*a/n,100*h/n];}};`)();
 A.solve();const [a,h]=A.run(R);console.log(`grid ${nx}x${ny}, ${steps} steps: survive ${a.toFixed(1)}%  hit ${h.toFixed(1)}%`);}
